import argparse
import contextlib
import gc
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.compression import (
    fit_all_block_projections,
    get_decoder_layers,
    load_student,
    save_student,
    teacher_layer_forward,
)
from bottleneck_moe.data import (
    build_lm_dataloader,
    count_non_padding_tokens,
    dataloader_stats,
    load_tokenizer,
)
from bottleneck_moe.distributed import (
    barrier,
    destroy_distributed,
    init_distributed,
    is_distributed,
    is_main_process,
)
from bottleneck_moe.losses import masked_mse_loss
from bottleneck_moe.modeling import make_causal_mask
from bottleneck_moe.tracking import start_tracking


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-dir", type=str, required=True)
    parser.add_argument("--teacher", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text-key", type=str, default="text")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--epochs-per-layer",
        type=int,
        default=1,
        help="number of passes over the dataset; all layers are updated on every pass",
    )
    parser.add_argument(
        "--max-steps-per-layer",
        type=int,
        default=None,
        help="max optimizer steps per pass (all layers share the pass)",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-json", type=str, default="")
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--fit-block-batches", type=int, default=16)
    parser.add_argument("--skip-fit-block", action="store_true")
    parser.add_argument("--train-attn", action="store_true")
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_device(device_name: str, local_rank: int) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def log_memory(prefix: str) -> None:
    print(
        prefix,
        "allocated_GiB",
        round(torch.cuda.memory_allocated() / 2**30, 2),
        "reserved_GiB",
        round(torch.cuda.memory_reserved() / 2**30, 2),
        "max_GiB",
        round(torch.cuda.max_memory_allocated() / 2**30, 2),
        flush=True,
    )


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rank, world_size, local_rank = init_distributed()
    device = resolve_device(args.device, local_rank)
    teacher_dtype = getattr(torch, args.dtype)
    use_moe = not args.no_moe
    tracker = start_tracking(config=vars(args), group="BottleneckMoE", job_type="stage1")

    student, config, group_indices, _ = load_student(
        args.student_dir,
        device=device,
        dtype=torch.float32,
    )
    num_layers = config.num_hidden_layers

    lr_map = {}
    if args.lr_json:
        with open(args.lr_json, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        recommended = payload.get("recommended", payload)
        lr_map = {int(key): float(value) for key, value in recommended.items()}
        if is_main_process():
            print(f"loaded per-layer lr from {args.lr_json}: {lr_map}", flush=True)

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=teacher_dtype,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher_base = getattr(teacher, "model", teacher)
    teacher_layers = get_decoder_layers(teacher)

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
        grad_accum=args.grad_accum_steps,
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
            "[stage1][data] "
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
        if data_stats["optimizer_steps_per_epoch"] > 0:
            steps_per_pass = data_stats["optimizer_steps_per_epoch"]
            if (
                args.max_steps_per_layer is not None
                and args.max_steps_per_layer > 0
            ):
                steps_per_pass = min(steps_per_pass, args.max_steps_per_layer)
            planned_steps = steps_per_pass * max(1, args.epochs_per_layer)
            planned_tokens = planned_steps * tokens_per_step
            print(
                "[stage1][data] "
                f"planned_optimizer_steps={planned_steps} "
                f"planned_tokens={planned_tokens}",
                flush=True,
            )

    if not args.skip_fit_block:
        if is_main_process():
            print("[stage1] fitting block projections before the carry pass", flush=True)
        fit_all_block_projections(
            student,
            teacher,
            dataloader,
            device,
            ridge=args.ridge,
            max_batches=args.fit_block_batches,
            closed_loop=True,
            use_moe=use_moe,
            distributed=is_distributed(),
        )

    for parameter in student.parameters():
        parameter.requires_grad_(False)
    for layer in student.model.layers:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
        if not args.train_attn:
            for parameter in layer.self_attn.parameters():
                parameter.requires_grad_(False)

    ddp_kwargs = {"find_unused_parameters": not use_moe}
    if device.type == "cuda":
        ddp_kwargs["device_ids"] = [local_rank]
        ddp_kwargs["output_device"] = local_rank
    train_layers = []
    for layer in student.model.layers:
        if is_distributed():
            train_layers.append(
                torch.nn.parallel.DistributedDataParallel(layer, **ddp_kwargs)
            )
        else:
            train_layers.append(layer)

    optimizers = []
    trainable_params = []
    layer_lrs = []
    for layer_idx, layer in enumerate(train_layers):
        params = [parameter for parameter in layer.parameters() if parameter.requires_grad]
        layer_lr = lr_map.get(layer_idx, args.lr) * args.lr_scale
        optimizers.append(
            torch.optim.AdamW(
                params,
                lr=layer_lr,
                weight_decay=args.weight_decay,
            )
        )
        trainable_params.append(params)
        layer_lrs.append(layer_lr)
    if is_main_process():
        print(
            "per-layer lr:",
            {index: f"{value:.3e}" for index, value in enumerate(layer_lrs)},
            flush=True,
        )

    student.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    accum_steps = max(1, args.grad_accum_steps)
    use_bf16 = args.bf16 and device.type == "cuda"
    autocast_dtype = torch.bfloat16
    student_mask_dtype = autocast_dtype if use_bf16 else torch.float32
    epochs = max(1, args.epochs_per_layer)
    max_steps = args.max_steps_per_layer
    warmup_steps = max(0, args.warmup_steps)
    if max_steps is not None and max_steps > 0:
        warmup_steps = min(warmup_steps, max_steps)

    global_step = 0
    log_step = 0

    for epoch in range(epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        micro_step = 0
        step_in_epoch = 0
        layer_loss_sum = [0.0] * num_layers

        for batch in dataloader:
            if max_steps is not None and step_in_epoch >= max_steps:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            fast_causal = attention_mask is None or bool(attention_mask.all().item())

            with torch.no_grad():
                student_hidden = student.model.embed_tokens(input_ids)
                teacher_hidden = teacher_base.embed_tokens(input_ids)
            student_hidden = student_hidden.detach()
            position_ids = student.model.get_position_ids(student_hidden)
            student_position_embeddings = student.model.rotary_emb(
                student_hidden, position_ids
            )
            if use_bf16:
                student_position_embeddings = tuple(
                    embedding.to(autocast_dtype)
                    for embedding in student_position_embeddings
                )
            with torch.no_grad():
                teacher_position_embeddings = teacher_base.rotary_emb(
                    teacher_hidden, position_ids
                )
            if fast_causal:
                teacher_mask = None
                student_mask = None
            else:
                teacher_mask = make_causal_mask(
                    attention_mask,
                    teacher_dtype,
                    device,
                    student_hidden.shape[1],
                )
                student_mask = make_causal_mask(
                    attention_mask,
                    student_mask_dtype,
                    device,
                    student_hidden.shape[1],
                )

            is_boundary = (micro_step + 1) % accum_steps == 0

            with contextlib.ExitStack() as stack:
                if is_distributed() and not is_boundary:
                    for wrapped in train_layers:
                        if hasattr(wrapped, "no_sync"):
                            stack.enter_context(wrapped.no_sync())
                current_teacher = teacher_hidden
                current_student = student_hidden
                for layer_idx in range(num_layers):
                    with torch.no_grad():
                        teacher_next = teacher_layer_forward(
                            teacher,
                            teacher_layers[layer_idx],
                            current_teacher,
                            teacher_mask,
                            position_ids,
                            position_embeddings=teacher_position_embeddings,
                        )
                    with torch.autocast(
                        device_type=device.type,
                        dtype=autocast_dtype,
                        enabled=use_bf16,
                    ):
                        student_next, _, _, aux_losses = train_layers[layer_idx](
                            current_student,
                            student_position_embeddings,
                            student_mask,
                            use_moe=use_moe,
                        )
                        loss = masked_mse_loss(
                            student_next, teacher_next, attention_mask
                        )
                        if aux_losses is not None:
                            loss = loss + config.router_aux_loss_coef * aux_losses["balance"]
                            loss = loss + config.router_z_loss_coef * aux_losses["z"]
                    (loss / accum_steps).backward()
                    layer_loss_sum[layer_idx] += loss.detach()
                    current_teacher = teacher_next
                    current_student = student_next.detach()

            micro_step += 1
            del (
                batch,
                input_ids,
                attention_mask,
                student_hidden,
                teacher_hidden,
                current_teacher,
                current_student,
                teacher_next,
                student_next,
                loss,
                aux_losses,
            )

            if not is_boundary:
                continue

            if warmup_steps > 0:
                warmup_scale = min(
                    1.0, float(global_step + 1) / float(warmup_steps)
                )
            else:
                warmup_scale = 1.0
            for layer_idx in range(num_layers):
                for group in optimizers[layer_idx].param_groups:
                    group["lr"] = layer_lrs[layer_idx] * warmup_scale
                torch.nn.utils.clip_grad_norm_(
                    trainable_params[layer_idx], args.max_grad_norm
                )
                optimizers[layer_idx].step()
                optimizers[layer_idx].zero_grad(set_to_none=True)

            step_in_epoch += 1
            epoch_progress = (
                epoch + step_in_epoch / data_stats["optimizer_steps_per_epoch"]
                if data_stats["optimizer_steps_per_epoch"] > 0
                else float(epoch)
            )
            if global_step % args.log_every == 0:
                layer_average = [
                    float(value) / accum_steps for value in layer_loss_sum
                ]
                total_loss = sum(layer_average) / num_layers
                if is_main_process():
                    print(
                        "step",
                        global_step,
                        "epoch",
                        epoch,
                        "epoch_progress",
                        f"{epoch_progress:.4f}",
                        "loss",
                        round(total_loss, 6),
                        "layers",
                        [round(value, 4) for value in layer_average],
                        "warmup",
                        round(warmup_scale, 4),
                        "lr0",
                        f"{layer_lrs[0] * warmup_scale:.3e}",
                        flush=True,
                    )
                    payload = {
                        "loss": total_loss,
                        "epoch": epoch,
                        "tokens/seen": (global_step + 1) * tokens_per_step,
                        "lr/warmup_scale": warmup_scale,
                        "lr/mean": sum(layer_lrs) * warmup_scale / len(layer_lrs),
                    }
                    if tokens_per_epoch > 0:
                        payload["tokens/epoch"] = tokens_per_epoch
                    if data_stats["optimizer_steps_per_epoch"] > 0:
                        payload["epoch_progress"] = epoch_progress
                    for layer_idx, value in enumerate(layer_average):
                        payload[f"loss/layer_{layer_idx}"] = value
                    for layer_idx, base_lr in enumerate(layer_lrs):
                        payload[f"lr/layer_{layer_idx}"] = base_lr * warmup_scale
                    tracker.log(payload, step=log_step)
                    log_step += 1
            if device.type == "cuda" and (
                global_step < 3 or global_step % 1000 == 0
            ):
                if is_main_process():
                    log_memory(f"[mem] step {global_step}")
            global_step += 1
            layer_loss_sum = [0.0] * num_layers

            if args.save_every and global_step % args.save_every == 0:
                barrier()
                if is_main_process():
                    save_student(student, config, group_indices, args.output_dir)
                    print("saved step", global_step, flush=True)
                barrier()

        if micro_step % accum_steps != 0:
            for layer_idx in range(num_layers):
                optimizers[layer_idx].zero_grad(set_to_none=True)

        if is_main_process():
            save_student(student, config, group_indices, args.output_dir)
            print("saved epoch", epoch, "step", global_step, flush=True)
        barrier()
        if max_steps is not None and step_in_epoch >= max_steps:
            break

    if device.type == "cuda" and is_main_process():
        log_memory("[mem] final")
    if is_main_process():
        save_student(student, config, group_indices, args.output_dir)
    tracker.finish()
    barrier()
    destroy_distributed()


if __name__ == "__main__":
    main()
