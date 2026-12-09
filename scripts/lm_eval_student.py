"""Run lm-evaluation-harness tasks against a Bottleneck-MoE student.

The student is a custom ``nn.Module`` + ``student.pt`` bundle, not a
HuggingFace ``AutoModelForCausalLM`` directory, so we expose it through a
small ``lm_eval.api.model.LM`` adapter.  Only the student is evaluated;
the original Qwen path is used solely as the tokenizer source.
"""

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.compression import load_student

try:
    from lm_eval import simple_evaluate
    from lm_eval.api.model import LM
except ImportError as exc:  # pragma: no cover - depends on eval machine
    raise ImportError(
        "lm-eval is required: pip install lm-eval (ideally in a separate env)"
    ) from exc


def _parse_limit(value: Optional[str]):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return float(value)


def _to_jsonable(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return str(obj)


class StudentLM(LM):
    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        batch_size: int,
        max_length: int,
        use_moe: bool,
        rank: int = 0,
        world_size: int = 1,
    ):
        try:
            super().__init__()
        except TypeError:
            pass
        self._rank = int(rank)
        self._world_size = max(1, int(world_size))
        self._model = model
        self._tokenizer = tokenizer
        self.tokenizer = tokenizer
        self._device = device
        self._batch_size = max(1, int(batch_size))
        self._max_length = int(max_length)
        self._use_moe = bool(use_moe)

        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        self._pad_token_id = int(pad_id if pad_id is not None else 0)

    def _progress(self, iterable, total: int, desc: str, disable: bool = False):
        return tqdm(
            iterable,
            total=total,
            desc=f"[rank {self._rank}/{self._world_size}] {desc}",
            position=self._rank,
            leave=False,
            dynamic_ncols=True,
            mininterval=2.0,
            disable=disable,
        )

    # ---- distributed primitives -------------------------------------
    def all_gather(self, tensor):
        if self._world_size <= 1:
            return tensor
        tensor = tensor.contiguous()
        gathered = [torch.empty_like(tensor) for _ in range(self._world_size)]
        dist.all_gather(gathered, tensor)
        if tensor.dim() == 0:
            return torch.stack(gathered)
        return torch.cat(gathered)

    def gather_object(self, obj, dst=0):
        if self._world_size <= 1:
            return [obj]
        gathered = [None] * self._world_size
        dist.all_gather_object(gathered, obj)
        return gathered if self._rank == dst else None

    def barrier(self) -> None:
        if self._world_size > 1 and dist.is_initialized():
            dist.barrier()

    # ---- required LM properties -------------------------------------
    @property
    def eot_token_id(self):
        return self._tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def max_gen_toks(self):
        return 256

    @property
    def device(self):
        return self._device

    @property
    def tokenizer_name(self):
        return str(self._tokenizer.name_or_path)

    def tok_encode(self, string: str, add_special_tokens: bool = True, **kwargs):
        return self._tokenizer.encode(
            string, add_special_tokens=add_special_tokens, **kwargs
        )

    def tok_decode(self, tokens, **kwargs):
        return self._tokenizer.decode(tokens, skip_special_tokens=True)

    # ---- model plumbing ---------------------------------------------
    @torch.no_grad()
    def _model_call(self, inps: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        inps = inps.to(self._device)
        if attention_mask is None:
            attention_mask = torch.ones_like(inps)
        attention_mask = attention_mask.to(self._device)
        outputs = self._model(
            input_ids=inps,
            attention_mask=attention_mask,
            use_moe=self._use_moe,
        )
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        return logits.float()

    def _prepare_pair(self, context: str, continuation: str):
        # Match HFLM._encode_pair: strip trailing spaces from the context,
        # prepend them to the continuation, then derive the continuation
        # tokens by slicing the tokenized whole string.  This keeps BPE
        # boundary merges identical to the reference scoring.
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]
        whole_tokens = self.tok_encode(context + continuation)
        context_len = min(len(self.tok_encode(context)), len(whole_tokens))
        context_tokens = whole_tokens[:context_len]
        continuation_tokens = whole_tokens[context_len:]

        if len(continuation_tokens) > self._max_length:
            continuation_tokens = continuation_tokens[-self._max_length :]
        if len(context_tokens) + len(continuation_tokens) > self._max_length:
            context_tokens = context_tokens[
                -(self._max_length - len(continuation_tokens)) :
            ]

        if len(context_tokens) == 0:
            context_tokens = [self.eot_token_id] if self.eot_token_id is not None else []
            if len(context_tokens) + len(continuation_tokens) > self._max_length:
                continuation_tokens = continuation_tokens[
                    : self._max_length - len(context_tokens)
                ]

        input_ids = context_tokens + continuation_tokens
        return input_ids, len(context_tokens), continuation_tokens

    def _score_batch(self, prepared: List[Tuple[List[int], int, List[int]]]):
        max_len = max(len(ids) for ids, _, _ in prepared)
        if max_len == 0:
            return [(0.0, True) for _ in prepared]
        input_ids = torch.full(
            (len(prepared), max_len), self._pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((len(prepared), max_len), dtype=torch.long)
        for row, (ids, _, _) in enumerate(prepared):
            input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, : len(ids)] = 1

        logits = self._model_call(input_ids, attention_mask)
        results = []
        for row, (_, context_len, continuation_tokens) in enumerate(prepared):
            if len(continuation_tokens) == 0:
                results.append((0.0, True))
                continue
            start = context_len - 1
            end = start + len(continuation_tokens)
            selected = logits[row, start:end, :]
            log_probs = torch.log_softmax(selected, dim=-1)
            targets = torch.tensor(continuation_tokens, device=log_probs.device)
            token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            is_greedy = bool((selected.argmax(dim=-1) == targets).all().item())
            results.append((float(token_log_probs.sum().item()), is_greedy))
        return results

    # ---- lm-eval API ------------------------------------------------
    def loglikelihood(self, requests, disable_tqdm: bool = False):
        results = []
        starts = range(0, len(requests), self._batch_size)
        total = math.ceil(len(requests) / self._batch_size)
        iterator = self._progress(starts, total, "loglikelihood", disable_tqdm)
        for start in iterator:
            batch = requests[start : start + self._batch_size]
            prepared = [
                self._prepare_pair(*request.args) for request in batch
            ]
            results.extend(self._score_batch(prepared))
        return results

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        results = []
        iterator = self._progress(requests, len(requests), "loglikelihood_rolling", disable_tqdm)
        for request in iterator:
            text = request.args[0]
            tokens = self.tok_encode(text)
            if len(tokens) == 0:
                results.append(0.0)
                continue

            total = 0.0
            prev_token = None
            chunk_size = max(1, self._max_length - 1)
            for start in range(0, len(tokens), chunk_size):
                chunk = tokens[start : start + chunk_size]
                if prev_token is None:
                    context = (
                        [self.eot_token_id] if self.eot_token_id is not None else []
                    )
                else:
                    context = [prev_token]
                if len(context) == 0:
                    context = [chunk[0]]
                    score_tokens = chunk[1:]
                else:
                    score_tokens = chunk
                if not score_tokens:
                    prev_token = chunk[-1]
                    continue
                input_ids = torch.tensor(
                    [context + chunk], dtype=torch.long, device=self._device
                )
                attention_mask = torch.ones_like(input_ids)
                logits = self._model_call(input_ids, attention_mask)
                selected = logits[0, len(context) - 1 : len(context) - 1 + len(score_tokens)]
                log_probs = torch.log_softmax(selected, dim=-1)
                targets = torch.tensor(score_tokens, device=log_probs.device)
                total += float(
                    log_probs.gather(-1, targets.unsqueeze(-1)).sum().item()
                )
                prev_token = chunk[-1]
            results.append(total)
        return results

    @torch.no_grad()
    def generate_until(self, requests, *args, **kwargs):
        global_gen_kwargs = {}
        if args and isinstance(args[0], dict):
            global_gen_kwargs = args[0]
        if isinstance(kwargs.get("gen_kwargs"), dict):
            global_gen_kwargs = kwargs["gen_kwargs"]
        results = []
        iterator = self._progress(requests, len(requests), "generate_until", kwargs.get("disable_tqdm", False))
        for request in iterator:
            context = request.args[0]
            request_gen_kwargs = (
                request.args[1] if len(request.args) > 1 and isinstance(request.args[1], dict) else {}
            )
            gen_kwargs = dict(global_gen_kwargs)
            gen_kwargs.update(request_gen_kwargs)

            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            max_new = int(gen_kwargs.get("max_gen_toks", 256))
            do_sample = bool(gen_kwargs.get("do_sample", False))
            temperature = float(gen_kwargs.get("temperature", 1.0))
            top_p = float(gen_kwargs.get("top_p", 1.0))

            context_tokens = self.tok_encode(context)
            if not context_tokens and self.eot_token_id is not None:
                context_tokens = [self.eot_token_id]
            input_ids = torch.tensor([context_tokens], dtype=torch.long, device=self._device)

            generated: List[int] = []
            for _ in range(max_new):
                if input_ids.shape[1] >= self._max_length:
                    break
                attention_mask = torch.ones_like(input_ids)
                logits = self._model_call(input_ids, attention_mask)[0, -1, :]
                if do_sample and temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    if top_p < 1.0:
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                        cumulative = torch.cumsum(sorted_probs, dim=-1)
                        cutoff = cumulative > top_p
                        cutoff[..., 1:] = cutoff[..., :-1].clone()
                        cutoff[..., 0] = False
                        sorted_probs[cutoff] = 0.0
                        probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs)
                        probs = probs / probs.sum()
                    next_token = int(torch.multinomial(probs, 1).item())
                else:
                    next_token = int(torch.argmax(logits).item())
                generated.append(next_token)
                if next_token == self.eot_token_id:
                    break
                input_ids = torch.cat(
                    [input_ids, torch.tensor([[next_token]], device=self._device)], dim=1
                )
                text = self.tok_decode(generated)
                if any(stop and stop in text for stop in until):
                    break

            text = self.tok_decode(generated)
            for stop in until:
                if stop and stop in text:
                    text = text.split(stop)[0]
            results.append(text)
        return results


def _init_distributed(device_arg: str):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available() and (
        device_arg.startswith("cuda") or device_arg == "auto"
    )
    if world_size > 1:
        if use_cuda:
            torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    if world_size > 1 and use_cuda:
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device(device_arg)
    return device, rank, world_size


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a Bottleneck-MoE student with lm-evaluation-harness."
    )
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--student-dir", type=str, required=True)
    parser.add_argument("--tasks", type=str, default="hellaswag")
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "bfloat16", "float16"],
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-path", type=str, default="lm_eval_student")
    return parser.parse_args()


def main():
    args = parse_args()
    device, rank, world_size = _init_distributed(args.device)
    dtype = getattr(torch, args.dtype)
    torch.set_grad_enabled(False)
    print(
        f"[lm-eval] rank={rank}/{world_size} device={device} "
        f"batch_per_rank={args.batch_size} max_length={args.max_length}",
        flush=True,
    )

    student, _, _, _ = load_student(args.student_dir, device=device, dtype=dtype)
    student.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    lm = StudentLM(
        model=student,
        tokenizer=tokenizer,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        use_moe=not args.no_moe,
        rank=rank,
        world_size=world_size,
    )

    task_list = [task.strip() for task in args.tasks.split(",") if task.strip()]
    results = simple_evaluate(
        model=lm,
        tasks=task_list,
        num_fewshot=args.num_fewshot,
        limit=_parse_limit(args.limit),
    )

    if results is not None:
        os.makedirs(args.output_path, exist_ok=True)
        with open(os.path.join(args.output_path, "results.json"), "w") as handle:
            json.dump(results, handle, indent=2, default=_to_jsonable)
        with open(os.path.join(args.output_path, "run_config.json"), "w") as handle:
            json.dump(vars(args), handle, indent=2)

        try:
            from lm_eval.utils import make_table

            print(make_table(results))
        except Exception:
            print(json.dumps(results.get("results", {}), indent=2, default=_to_jsonable))

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
