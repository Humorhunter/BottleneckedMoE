import argparse
import os
import sys

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.calibration import (
    CalibrationStats,
    collect_calibration_stats,
    collect_closed_loop_layer_stats,
)
from bottleneck_moe.compression import (
    build_student_from_teacher,
    fit_all_block_projections,
    fit_block_projection,
    get_decoder_layers,
    infer_student_config,
    initialize_student_embeddings,
    initialize_student_layer,
    save_student,
    select_group_indices,
)
from bottleneck_moe.data import build_lm_dataloader, load_tokenizer
from bottleneck_moe.distributed import (
    barrier,
    destroy_distributed,
    init_distributed,
    is_distributed,
    is_main_process,
)
from bottleneck_moe.modeling import BottleneckMoEForCausalLM
from bottleneck_moe.tracking import start_tracking


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text-key", type=str, default="text")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-batches", type=int, default=64)
    parser.add_argument("--keep-groups", type=int, required=True)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--group-target", type=str, default="block", choices=["block", "attn"])
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--fit-block-batches", type=int, default=16)
    parser.add_argument("--skip-fit-block", action="store_true")
    parser.add_argument("--closed-loop", action="store_true")
    parser.add_argument("--use-narrow-oproj", action="store_true")
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-save-stats", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    rank, world_size, local_rank = init_distributed()
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    dtype = getattr(torch, args.dtype)
    use_moe = not args.no_moe
    tracker = start_tracking(config=vars(args), group="BottleneckMoE", job_type="prepare")

    tokenizer = load_tokenizer(args.teacher, trust_remote_code=args.trust_remote_code)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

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
        drop_last=True,
        streaming=args.streaming,
        rank=rank,
        world_size=world_size,
        shuffle_buffer=args.shuffle_buffer,
    )

    config = infer_student_config(
        teacher.config,
        keep_groups=args.keep_groups,
        num_experts=args.num_experts,
        num_experts_per_tok=args.top_k,
        use_narrow_oproj=args.use_narrow_oproj,
    )

    if args.closed_loop:
        student = BottleneckMoEForCausalLM(config)
        student.to(device=device, dtype=torch.float32)
        initialize_student_embeddings(student, teacher)
        teacher_layers = get_decoder_layers(teacher)
        group_indices = []
        group_errors = []
        layer_stats_all = []
        for layer_idx in range(config.num_hidden_layers):
            layer_stats = collect_closed_loop_layer_stats(
                teacher,
                student,
                dataloader,
                layer_idx,
                max_batches=args.num_batches,
                device=device,
                use_moe=use_moe,
            )
            if is_distributed():
                layer_stats.reduce()
            groups, errors = select_group_indices(
                layer_stats,
                keep_groups=args.keep_groups,
                target=args.group_target,
                ridge=args.ridge,
                device=device,
            )
            initialize_student_layer(
                student.model.layers[layer_idx],
                teacher_layers[layer_idx],
                layer_stats,
                layer_stats.layers[0],
                config,
                groups[0],
                device=device,
            )
            if not args.skip_fit_block:
                fit_block_projection(
                    student,
                    teacher,
                    dataloader,
                    layer_idx,
                    device,
                    ridge=args.ridge,
                    max_batches=args.fit_block_batches,
                    closed_loop=True,
                    use_moe=use_moe,
                    distributed=is_distributed(),
                )
            group_indices.append(groups[0])
            group_errors.append(errors[0])
            layer_stats_all.append(layer_stats.layers[0])
            if is_main_process():
                print("layer", layer_idx, "groups", groups[0], flush=True)
            tracker.log(
                {"layer": layer_idx, "group_error": float(errors[0])},
                step=layer_idx,
            )
        stats = CalibrationStats(
            layers=layer_stats_all,
            hidden_size=config.hidden_size,
            num_layers=config.num_hidden_layers,
            num_heads=teacher.config.num_attention_heads,
            num_kv_heads=teacher.config.num_key_value_heads,
            head_dim=config.head_dim,
            intermediate_size=config.intermediate_size,
        )
    else:
        stats = collect_calibration_stats(
            teacher,
            dataloader,
            max_batches=args.num_batches,
            device=device,
        )
        if is_distributed():
            stats.reduce()
        group_indices, group_errors = select_group_indices(
            stats,
            keep_groups=args.keep_groups,
            target=args.group_target,
            ridge=args.ridge,
            device=device,
        )
        student = build_student_from_teacher(teacher, stats, config, group_indices, device=device)
        student.to(device=device, dtype=torch.float32)
        if not args.skip_fit_block:
            fit_all_block_projections(
                student,
                teacher,
                dataloader,
                device,
                ridge=args.ridge,
                max_batches=args.fit_block_batches,
                use_moe=use_moe,
                distributed=is_distributed(),
            )

    extra = {
        "group_errors": group_errors,
        "keep_groups": args.keep_groups,
        "teacher": args.teacher,
        "closed_loop": args.closed_loop,
        "use_moe": use_moe,
    }
    barrier()
    if is_main_process():
        save_student(student, config, group_indices, args.output_dir, extra=extra)
        if not args.no_save_stats:
            stats.save(os.path.join(args.output_dir, "calibration_stats.pt"))
        print("hidden_size", config.hidden_size)
        print("bottleneck_size", config.attention_hidden_size)
        print("intermediate_size", config.intermediate_size)
        print("num_experts", config.num_experts)
        print("group_indices", group_indices)
        tracker.log(
            {
                "hidden_size": config.hidden_size,
                "bottleneck_size": config.attention_hidden_size,
                "intermediate_size": config.intermediate_size,
                "num_experts": config.num_experts,
            },
            step=config.num_hidden_layers,
        )
    tracker.finish()
    barrier()
    destroy_distributed()


if __name__ == "__main__":
    main()
