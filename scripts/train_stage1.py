import argparse
import contextlib
import gc
import json
import os
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.compression import (
    LayerHiddenCapture,
    fit_block_projection,
    load_student,
    save_student,
)
from bottleneck_moe.data import build_lm_dataloader, load_tokenizer
from bottleneck_moe.distributed import (
    barrier,
    destroy_distributed,
    init_distributed,
    is_distributed,
    is_main_process,
)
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
    parser.add_argument("--epochs-per-layer", type=int, default=1)
    parser.add_argument("--max-steps-per-layer", type=int, default=None)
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
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_device(device_name: str, local_rank: int) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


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

    log_step = 0
    for layer_idx in range(config.num_hidden_layers):
        for parameter in student.parameters():
            parameter.requires_grad_(False)
        layer = student.model.layers[layer_idx]
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
        if not args.train_attn:
            for parameter in layer.self_attn.parameters():
                parameter.requires_grad_(False)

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

        train_layer = layer
        if is_distributed():
            ddp_kwargs = {"find_unused_parameters": not use_moe}
            if device.type == "cuda":
                ddp_kwargs["device_ids"] = [local_rank]
                ddp_kwargs["output_device"] = local_rank
            train_layer = torch.nn.parallel.DistributedDataParallel(layer, **ddp_kwargs)
        trainable = [parameter for parameter in train_layer.parameters() if parameter.requires_grad]
        layer_lr = lr_map.get(layer_idx, args.lr) * args.lr_scale
        optimizer = torch.optim.AdamW(
            trainable,
            lr=layer_lr,
            weight_decay=args.weight_decay,
        )
        if is_main_process():
            print("layer", layer_idx, "lr", f"{layer_lr:.3e}", flush=True)
        student.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        teacher_capture = LayerHiddenCapture(teacher, layer_idx)
        global_step = 0
        accum_steps = max(1, args.grad_accum_steps)
        for epoch in range(args.epochs_per_layer):
            if sampler is not None:
                sampler.set_epoch(epoch + layer_idx * args.epochs_per_layer)
            micro_step = 0
            running_loss = 0.0
            pending = 0
            for batch in dataloader:
                if args.max_steps_per_layer is not None and global_step >= args.max_steps_per_layer:
                    break
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                with torch.no_grad():
                    teacher(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    teacher_hidden = teacher_capture.output
                    prefix = student.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_moe=use_moe,
                        stop_layer=layer_idx,
                    )
                    hidden_states = prefix["last_hidden_state"]

                position_ids = student.model.get_position_ids(hidden_states)
                position_embeddings = student.model.rotary_emb(hidden_states, position_ids)
                causal_mask = make_causal_mask(
                    attention_mask,
                    hidden_states.dtype,
                    hidden_states.device,
                    hidden_states.shape[1],
                )

                is_boundary = (micro_step + 1) % accum_steps == 0
                sync_context = (
                    train_layer.no_sync()
                    if (is_distributed() and not is_boundary and hasattr(train_layer, "no_sync"))
                    else contextlib.nullcontext()
                )
                with sync_context:
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=args.bf16 and device.type == "cuda",
                    ):
                        next_hidden, _, _, aux_losses = train_layer(
                            hidden_states,
                            position_embeddings,
                            causal_mask,
                            use_moe=use_moe,
                        )
                        loss = F.mse_loss(next_hidden.float(), teacher_hidden.float())
                        if aux_losses is not None:
                            loss = loss + config.router_aux_loss_coef * aux_losses["balance"]
                            loss = loss + config.router_z_loss_coef * aux_losses["z"]
                    (loss / accum_steps).backward()

                running_loss += float(loss.detach())
                pending += 1
                micro_step += 1

                if is_boundary:
                    torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if global_step % args.log_every == 0 and is_main_process():
                        avg_loss = running_loss / pending
                        print(
                            "layer",
                            layer_idx,
                            "epoch",
                            epoch,
                            "step",
                            global_step,
                            "loss",
                            avg_loss,
                            flush=True,
                        )
                        tracker.log(
                            {
                                "loss": avg_loss,
                                "lr": layer_lr,
                                "layer": layer_idx,
                                "epoch": epoch,
                            },
                            step=log_step,
                        )
                        log_step += 1
                    global_step += 1
                    running_loss = 0.0
                    pending = 0

            if pending > 0:
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if global_step % args.log_every == 0 and is_main_process():
                    avg_loss = running_loss / pending
                    print(
                        "layer",
                        layer_idx,
                        "epoch",
                        epoch,
                        "step",
                        global_step,
                        "loss",
                        avg_loss,
                        flush=True,
                    )
                    tracker.log(
                        {
                            "loss": avg_loss,
                            "lr": layer_lr,
                            "layer": layer_idx,
                            "epoch": epoch,
                        },
                        step=log_step,
                    )
                    log_step += 1
                global_step += 1
            if args.max_steps_per_layer is not None and global_step >= args.max_steps_per_layer:
                break

        teacher_capture.close()
        del train_layer
        trainable = None
        optimizer = None
        teacher_hidden = None
        hidden_states = None
        next_hidden = None
        loss = None
        aux_losses = None
        prefix = None
        batch = None
        input_ids = None
        attention_mask = None
        position_embeddings = None
        causal_mask = None
        gc.collect()
        torch.cuda.empty_cache()
        if device.type == "cuda" and is_main_process():
            print(
                "[mem] layer",
                layer_idx,
                "allocated_GiB",
                round(torch.cuda.memory_allocated() / 2**30, 2),
                "reserved_GiB",
                round(torch.cuda.memory_reserved() / 2**30, 2),
                "max_GiB",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                flush=True,
            )
        barrier()
        if is_main_process():
            save_student(student, config, group_indices, args.output_dir)
            print("saved layer", layer_idx, flush=True)
        barrier()

    if is_main_process():
        save_student(student, config, group_indices, args.output_dir)
    tracker.finish()
    barrier()
    destroy_distributed()


if __name__ == "__main__":
    main()
