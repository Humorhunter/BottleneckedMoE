import argparse
import json
import os
import sys
import time
from contextlib import nullcontext

import torch
from transformers import AutoModelForCausalLM

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DEEPSPEED_CONFIG = os.path.join(
    REPO_ROOT, "scripts", "deepspeed", "stage2_zero2.json"
)

sys.path.insert(0, REPO_ROOT)

from bottleneck_moe.data import (  # noqa: E402
    build_lm_dataloader,
    count_non_padding_tokens,
    dataloader_stats,
    load_tokenizer,
)
from bottleneck_moe.distributed import (  # noqa: E402
    barrier,
    destroy_distributed,
    init_distributed,
    is_distributed,
    is_main_process,
)
from bottleneck_moe.tracking import start_tracking  # noqa: E402


def import_deepspeed():
    try:
        import deepspeed
    except ImportError as exc:
        raise RuntimeError(
            "DeepSpeed is enabled for teacher training. Install it with "
            "`pip install deepspeed`, or pass `--no-deepspeed` to use DDP."
        ) from exc
    return deepspeed


def load_deepspeed_config(path, args, world_size):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"DeepSpeed config not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    config["train_micro_batch_size_per_gpu"] = args.batch_size
    config["gradient_accumulation_steps"] = 1
    config["train_batch_size"] = args.batch_size * max(1, world_size)
    config.setdefault("bf16", {})["enabled"] = bool(args.bf16)
    config.setdefault("fp16", {})["enabled"] = False

    optimizer = config.setdefault("optimizer", {})
    optimizer["type"] = "AdamW"
    optimizer_params = optimizer.setdefault("params", {})
    optimizer_params["lr"] = args.lr
    optimizer_params["weight_decay"] = args.weight_decay
    config["gradient_clipping"] = args.max_grad_norm
    config["zero_allow_untested_optimizer"] = True

    zero_config = config.setdefault("zero_optimization", {})
    if zero_config.get("stage", 2) == 3:
        raise ValueError(
            "Teacher training currently supports DeepSpeed ZeRO-2 only."
        )
    return config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text-key", type=str, default="text")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "bfloat16", "float16"],
    )
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--deepspeed-config", type=str, default=DEFAULT_DEEPSPEED_CONFIG)
    parser.add_argument("--no-deepspeed", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rank, world_size, local_rank = init_distributed()
    device = (
        torch.device("cuda", local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    tracker = start_tracking(
        config=vars(args),
        group="BottleneckMoE",
        job_type="teacher_stage2",
    )
    autocast_dtype = getattr(torch, args.dtype)

    model = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=torch.float32,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    model.config.use_cache = False

    tokenizer = load_tokenizer(args.teacher, trust_remote_code=args.trust_remote_code)
    dataloader, sampler = build_lm_dataloader(
        args.dataset,
        tokenizer,
        seq_len=args.seq_len,
        split=args.split,
        text_key=args.text_key,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_proc=args.num_proc,
        shuffle=True,
        drop_last=True,
        streaming=args.streaming,
        rank=rank,
        world_size=world_size,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
    )

    data_stats = dataloader_stats(
        dataloader,
        seq_len=args.seq_len,
        world_size=world_size,
        grad_accum=1,
    )
    tokens_per_step = data_stats["tokens_per_step"]
    tokens_per_epoch = data_stats["tokens_per_epoch"]
    if is_main_process():
        non_padding_tokens = count_non_padding_tokens(dataloader.dataset)
        padding_tokens = (
            data_stats["dataset_tokens"] - non_padding_tokens
            if non_padding_tokens >= 0 and data_stats["dataset_tokens"] >= 0
            else -1
        )
        print(
            "[teacher][data] "
            f"dataset_sequences={data_stats['dataset_sequences']} "
            f"dataset_tokens={data_stats['dataset_tokens']} "
            f"non_padding_tokens={non_padding_tokens} "
            f"padding_tokens={padding_tokens} "
            f"batches_per_epoch={data_stats['batches_per_epoch']} "
            f"optimizer_steps_per_epoch={data_stats['optimizer_steps_per_epoch']} "
            f"tokens_per_step={tokens_per_step} "
            f"tokens_per_epoch={tokens_per_epoch}",
            flush=True,
        )
        print(
            f"[teacher] model={args.teacher} output={args.output_dir}",
            flush=True,
        )
        if data_stats["optimizer_steps_per_epoch"] > 0:
            planned_steps = (
                data_stats["optimizer_steps_per_epoch"] * max(1, args.epochs)
            )
            if args.max_steps is not None and args.max_steps > 0:
                planned_steps = min(planned_steps, args.max_steps)
            planned_tokens = planned_steps * tokens_per_step
            print(
                "[teacher][data] "
                f"planned_optimizer_steps={planned_steps} "
                f"planned_tokens={planned_tokens}",
                flush=True,
            )

    use_deepspeed = not args.no_deepspeed
    if use_deepspeed:
        deepspeed = import_deepspeed()
        ds_config = load_deepspeed_config(
            args.deepspeed_config,
            args,
            world_size,
        )
        model_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        model, optimizer, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model_parameters,
            config=ds_config,
        )
        if is_main_process():
            print(
                "[teacher][deepspeed] "
                f"config={args.deepspeed_config} "
                f"stage={ds_config['zero_optimization'].get('stage', 2)} "
                f"micro_batch={args.batch_size} "
                f"world_size={world_size}",
                flush=True,
            )
    else:
        if is_distributed():
            ddp_kwargs = {"find_unused_parameters": False}
            if device.type == "cuda":
                ddp_kwargs["device_ids"] = [local_rank]
                ddp_kwargs["output_device"] = local_rank
            model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    model.train()
    warmup_steps = max(0, args.warmup_steps)
    if args.max_steps is not None and args.max_steps > 0:
        warmup_steps = min(warmup_steps, args.max_steps)

    global_step = 0
    log_step = 0
    peak_memory_gb = 0.0
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in dataloader:
            if args.max_steps is not None and global_step >= args.max_steps:
                break
            step_start = time.perf_counter()
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            autocast_context = (
                nullcontext()
                if use_deepspeed
                else torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=(
                        args.dtype != "float32"
                        and args.bf16
                        and device.type == "cuda"
                    ),
                )
            )
            with autocast_context:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                )
                loss = outputs.loss

            if warmup_steps > 0:
                warmup_scale = min(
                    1.0, float(global_step + 1) / float(warmup_steps)
                )
            else:
                warmup_scale = 1.0
            for group in optimizer.param_groups:
                group["lr"] = args.lr * warmup_scale

            if use_deepspeed:
                model.backward(loss)
                grad_norm = model.get_global_grad_norm()
                if grad_norm is None:
                    grad_norm = torch.zeros((), device=device)
                model.step()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.max_grad_norm
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_time = time.perf_counter() - step_start
            if device.type == "cuda":
                peak_memory_gb = max(
                    peak_memory_gb,
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3),
                )
            tokens_per_sec = tokens_per_step / max(step_time, 1e-9)

            steps_per_epoch = data_stats["optimizer_steps_per_epoch"]
            epoch_progress = (
                epoch + (global_step % steps_per_epoch + 1) / steps_per_epoch
                if steps_per_epoch > 0
                else float(epoch)
            )
            if global_step % args.log_every == 0 and is_main_process():
                print(
                    "step",
                    global_step,
                    "epoch",
                    epoch,
                    "loss",
                    round(float(loss.detach()), 6),
                    flush=True,
                )
                tracker.log(
                    {
                        "loss": float(loss.detach()),
                        "lr": args.lr * warmup_scale,
                        "tokens/seen": (global_step + 1) * tokens_per_step,
                        "lr/warmup_scale": warmup_scale,
                        "grad_norm": float(grad_norm),
                        "step_time_s": step_time,
                        "tokens_per_sec": tokens_per_sec,
                        "peak_memory_gb": peak_memory_gb,
                        "epoch": epoch,
                        **(
                            {"tokens/epoch": tokens_per_epoch}
                            if tokens_per_epoch > 0
                            else {}
                        ),
                        **(
                            {"epoch_progress": epoch_progress}
                            if steps_per_epoch > 0
                            else {}
                        ),
                    },
                    step=log_step,
                )
                log_step += 1
            global_step += 1
        if args.max_steps is not None and global_step >= args.max_steps:
            break

    barrier()
    if is_main_process():
        raw_model = model.module if hasattr(model, "module") else model
        os.makedirs(args.output_dir, exist_ok=True)
        output_path = os.path.join(args.output_dir, "teacher.pt")
        torch.save(raw_model.state_dict(), output_path)
        print(f"[teacher] saved {output_path}", flush=True)
    tracker.finish()
    barrier()
    destroy_distributed()


if __name__ == "__main__":
    main()
