import argparse
import math
import os
import sys

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.compression import load_student
from bottleneck_moe.data import build_lm_dataloader, load_tokenizer
from bottleneck_moe.distributed import (
    all_reduce_sum,
    destroy_distributed,
    init_distributed,
    is_distributed,
    is_main_process,
)
from bottleneck_moe.tracking import start_tracking


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quick post-training sanity check: teacher vs student "
        "next-token loss/PPL on a small subset. For real benchmark numbers "
        "use scripts/run_lm_eval.sh (lm-evaluation-harness)."
    )
    parser.add_argument("--teacher", type=str, required=True)
    parser.add_argument("--student-dir", type=str, default=None)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text-key", type=str, default="text")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--sync-every", type=int, default=50)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, dataloader, device, use_moe, max_batches=None, sync_every=50):
    model.eval()
    loss_sum = torch.zeros(1, device=device, dtype=torch.float64)
    token_sum = torch.zeros(1, device=device, dtype=torch.float64)
    reduced_loss = torch.zeros(1, device=device, dtype=torch.float64)
    reduced_tokens = torch.zeros(1, device=device, dtype=torch.float64)
    sync_every = max(1, int(sync_every))
    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if hasattr(model, "config") and hasattr(model.config, "num_experts"):
            kwargs["use_moe"] = use_moe
        outputs = model(**kwargs)
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
        tokens = (labels[:, 1:] != -100).sum().to(torch.float64)
        loss_sum += loss.detach().to(torch.float64) * tokens
        token_sum += tokens
        if is_distributed() and (batch_idx + 1) % sync_every == 0:
            all_reduce_sum(loss_sum)
            all_reduce_sum(token_sum)
            reduced_loss += loss_sum
            reduced_tokens += token_sum
            loss_sum.zero_()
            token_sum.zero_()
    if is_distributed():
        all_reduce_sum(loss_sum)
        all_reduce_sum(token_sum)
    reduced_loss += loss_sum
    reduced_tokens += token_sum
    average_loss = float(
        reduced_loss.item() / max(reduced_tokens.item(), 1.0)
    )
    return average_loss, math.exp(average_loss)


def main():
    args = parse_args()
    rank, world_size, local_rank = init_distributed()
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    dtype = getattr(torch, args.dtype)
    use_moe = not args.no_moe
    tracker = start_tracking(config=vars(args), group="BottleneckMoE", job_type="eval")

    tokenizer = load_tokenizer(args.teacher, trust_remote_code=args.trust_remote_code)
    dataloader, _ = build_lm_dataloader(
        args.dataset,
        tokenizer,
        seq_len=args.seq_len,
        split=args.split,
        text_key=args.text_key,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_proc=args.num_proc,
        shuffle=False,
        drop_last=False,
        streaming=args.streaming,
        rank=rank,
        world_size=world_size,
        shuffle_buffer=args.shuffle_buffer,
    )

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    teacher_loss, teacher_ppl = evaluate(
        teacher,
        dataloader,
        device,
        use_moe=False,
        max_batches=args.max_batches,
        sync_every=args.sync_every,
    )
    if is_main_process():
        print("teacher", teacher_loss, teacher_ppl, flush=True)
        tracker.log(
            {"teacher_loss": teacher_loss, "teacher_ppl": teacher_ppl},
            step=0,
        )

    if args.student_dir is not None:
        student, _, _, _ = load_student(
            args.student_dir,
            device=device,
            dtype=torch.float32,
        )
        student_loss, student_ppl = evaluate(
            student,
            dataloader,
            device,
            use_moe=use_moe,
            max_batches=args.max_batches,
            sync_every=args.sync_every,
        )
        if is_main_process():
            print("student", student_loss, student_ppl, flush=True)
            tracker.log(
                {"student_loss": student_loss, "student_ppl": student_ppl},
                step=1,
            )

    tracker.finish()
    destroy_distributed()


if __name__ == "__main__":
    main()
