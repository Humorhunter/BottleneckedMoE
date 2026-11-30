import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.compression import load_student
from bottleneck_moe.data import build_lm_dataloader, load_tokenizer
from bottleneck_moe.distributed import init_distributed
from bottleneck_moe.lr_finder import lr_range_test
from bottleneck_moe.tracking import start_tracking


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-dir", type=str, required=True)
    parser.add_argument("--teacher", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text-key", type=str, default="text")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--max-lr", type=float, default=1e-2)
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--layers", type=str, default="")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--train-attn", action="store_true")
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--smooth-beta", type=float, default=0.9)
    parser.add_argument("--divergence-factor", type=float, default=2.0)
    parser.add_argument("--loss-tolerance", type=float, default=0.05)
    parser.add_argument("--update-ratio-limit", type=float, default=0.05)
    parser.add_argument("--output-json", type=str, default="lr_recommendations.json")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_device(device_name: str, local_rank: int) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def parse_layers(spec: str, num_layers: int):
    if not spec:
        return list(range(num_layers))
    selected = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            selected.update(range(int(start), int(end) + 1))
        else:
            selected.add(int(part))
    return sorted(idx for idx in selected if 0 <= idx < num_layers)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    _, world_size, local_rank = init_distributed()
    if world_size != 1:
        raise SystemExit("lr_range_test.py is single-process; run it without torchrun")
    device = resolve_device(args.device, local_rank)
    teacher_dtype = getattr(torch, args.dtype)
    use_moe = not args.no_moe
    tracker = start_tracking(
        config=vars(args),
        group="BottleneckMoE",
        job_type="lr_test",
        experiment_name="lr_range_test",
    )

    student, config, _, _ = load_student(args.student_dir, device=device, dtype=torch.float32)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=teacher_dtype,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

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
        shuffle=args.shuffle,
        drop_last=True,
        streaming=args.streaming,
        rank=0,
        world_size=1,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
    )

    layers = parse_layers(args.layers, config.num_hidden_layers)
    print(f"running lr range test on layers {layers} ({len(layers)} total)", flush=True)

    results = []
    log_step = 0
    for layer_idx in layers:
        result = lr_range_test(
            student,
            teacher,
            dataloader,
            layer_idx,
            device,
            config=config,
            min_lr=args.min_lr,
            max_lr=args.max_lr,
            num_steps=args.num_steps,
            weight_decay=args.weight_decay,
            use_moe=use_moe,
            bf16=args.bf16,
            train_attn=args.train_attn,
            tracker=tracker,
            log_step_offset=log_step,
            smooth_beta=args.smooth_beta,
            divergence_factor=args.divergence_factor,
            loss_tolerance=args.loss_tolerance,
            update_ratio_limit=args.update_ratio_limit,
        )
        results.append(result)
        log_step += len(result.lrs)
        print(
            "layer",
            layer_idx,
            "recommended_lr",
            f"{result.recommended_lr:.3e}",
            "min_loss_lr",
            f"{result.min_loss_lr:.3e}",
            "max_safe_lr",
            f"{result.max_safe_lr:.3e}",
            flush=True,
        )
        torch.cuda.empty_cache()

    output = {
        "min_lr": args.min_lr,
        "max_lr": args.max_lr,
        "num_steps": args.num_steps,
        "recommended": {str(r.layer_idx): r.recommended_lr for r in results},
        "details": {str(r.layer_idx): r.to_dict() for r in results},
    }
    output_path = os.path.abspath(args.output_json)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    for idx, result in enumerate(results):
        tracker.log(
            {
                "summary/recommended_lr": result.recommended_lr,
                "summary/min_loss_lr": result.min_loss_lr,
                "summary/max_safe_lr": result.max_safe_lr,
                "summary/layer": result.layer_idx,
            },
            step=idx,
        )

    print(f"wrote recommendations to {output_path}", flush=True)
    tracker.finish()


if __name__ == "__main__":
    main()
