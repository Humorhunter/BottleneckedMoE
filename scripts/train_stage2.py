import argparse
import os
import sys

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.compression import load_student, save_student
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
from bottleneck_moe.losses import masked_kl_div, masked_mse_loss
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
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--hidden-decay", type=float, default=1.0)
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rank, world_size, local_rank = init_distributed()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    teacher_dtype = getattr(torch, args.dtype)
    use_moe = not args.no_moe
    tracker = start_tracking(config=vars(args), group="BottleneckMoE", job_type="stage2")

    student, config, group_indices, _ = load_student(
        args.student_dir,
        device=device,
        dtype=torch.float32,
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=teacher_dtype,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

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
            "[stage2][data] "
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
            planned_steps = (
                data_stats["optimizer_steps_per_epoch"] * max(1, args.epochs)
            )
            if args.max_steps is not None and args.max_steps > 0:
                planned_steps = min(planned_steps, args.max_steps)
            planned_tokens = planned_steps * tokens_per_step
            print(
                "[stage2][data] "
                f"planned_optimizer_steps={planned_steps} "
                f"planned_tokens={planned_tokens}",
                flush=True,
            )

    model = student
    if is_distributed():
        ddp_kwargs = {"find_unused_parameters": not use_moe}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        model = torch.nn.parallel.DistributedDataParallel(student, **ddp_kwargs)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    student.train()
    warmup_steps = max(0, args.warmup_steps)
    if args.max_steps is not None and args.max_steps > 0:
        warmup_steps = min(warmup_steps, args.max_steps)
    global_step = 0
    log_step = 0
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in dataloader:
            if args.max_steps is not None and global_step >= args.max_steps:
                break
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with torch.no_grad():
                teacher_outputs = teacher(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=args.bf16 and device.type == "cuda",
            ):
                student_outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_moe=use_moe,
                    output_hidden_states=True,
                )
                loss = student_outputs["loss"]

                teacher_logits = teacher_outputs.logits.float()
                student_logits = student_outputs["logits"].float()
                temperature = args.temperature
                kl_loss = masked_kl_div(
                    student_logits,
                    teacher_logits,
                    attention_mask,
                    temperature,
                )
                loss = loss + args.alpha * kl_loss

                hidden_mse_term = torch.zeros((), device=device)
                student_hidden = student_outputs["hidden_states"]
                teacher_hidden = teacher_outputs.hidden_states
                for layer_idx in range(1, len(student_hidden)):
                    weight = args.hidden_decay ** layer_idx
                    student_layer = (
                        student_outputs["last_hidden_state"]
                        if layer_idx == len(student_hidden) - 1
                        else student_hidden[layer_idx]
                    )
                    hidden_loss = masked_mse_loss(
                        student_layer,
                        teacher_hidden[layer_idx],
                        attention_mask,
                    )
                    hidden_mse_term = (
                        hidden_mse_term + args.beta * weight * hidden_loss.detach()
                    )
                    loss = loss + args.beta * weight * hidden_loss

                router_balance_term = torch.zeros((), device=device)
                router_z_term = torch.zeros((), device=device)
                for aux_losses in student_outputs["aux_losses"]:
                    if aux_losses is not None:
                        loss = loss + config.router_aux_loss_coef * aux_losses["balance"]
                        loss = loss + config.router_z_loss_coef * aux_losses["z"]
                        router_balance_term = (
                            router_balance_term + aux_losses["balance"].detach()
                        )
                        router_z_term = router_z_term + aux_losses["z"].detach()

            if warmup_steps > 0:
                warmup_scale = min(
                    1.0, float(global_step + 1) / float(warmup_steps)
                )
            else:
                warmup_scale = 1.0
            for group in optimizer.param_groups:
                group["lr"] = args.lr * warmup_scale

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if (
                global_step % args.log_every == 0
                or (warmup_steps > 0 and global_step < warmup_steps)
            ) and is_main_process():
                print(
                    "epoch",
                    epoch,
                    "step",
                    global_step,
                    "loss",
                    float(loss.detach()),
                    "lm",
                    float(student_outputs["loss"].detach()),
                    "kl",
                    float(kl_loss.detach()),
                    "hidden",
                    float(hidden_mse_term.detach()),
                    "aux",
                    float(
                        config.router_aux_loss_coef * router_balance_term
                        + config.router_z_loss_coef * router_z_term
                    ),
                    "gnorm",
                    float(grad_norm),
                    "warmup",
                    round(warmup_scale, 4),
                    flush=True,
                )
                tracker.log(
                    {
                        "loss": float(loss.detach()),
                        "lr": args.lr * warmup_scale,
                        "tokens/seen": (global_step + 1) * tokens_per_step,
                        "lr/warmup_scale": warmup_scale,
                        "lm_loss": float(student_outputs["loss"].detach()),
                        "kl_loss": float(kl_loss.detach()),
                        "hidden_mse": float(hidden_mse_term.detach()),
                        "router_balance": float(
                            config.router_aux_loss_coef * router_balance_term
                        ),
                        "router_z": float(
                            config.router_z_loss_coef * router_z_term
                        ),
                        "grad_norm": float(grad_norm),
                        "epoch": epoch,
                        **(
                            {"tokens/epoch": tokens_per_epoch}
                            if tokens_per_epoch > 0
                            else {}
                        ),
                        **(
                            {
                                "epoch_progress": (
                                    epoch
                                    + (global_step % data_stats["optimizer_steps_per_epoch"] + 1)
                                    / data_stats["optimizer_steps_per_epoch"]
                                )
                            }
                            if data_stats["optimizer_steps_per_epoch"] > 0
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
        raw_model = model.module if is_distributed() else model
        save_student(raw_model, config, group_indices, args.output_dir)
    tracker.finish()
    barrier()
    destroy_distributed()


if __name__ == "__main__":
    main()
