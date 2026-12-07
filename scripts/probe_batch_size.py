import argparse
import gc
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.compression import (
    get_decoder_layers,
    load_student,
    teacher_layer_forward,
)
from bottleneck_moe.losses import masked_kl_div, masked_mse_loss


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find the largest safe per-GPU micro batch by running real training steps."
    )
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--student-dir", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--train-attn", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--max-batch", type=int, default=128)
    parser.add_argument("--safety", type=float, default=0.9)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--output", default="")
    return parser.parse_args()


def make_batch(batch_size, seq_len, vocab_size, device):
    input_ids = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_len),
        device=device,
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    return input_ids, labels, attention_mask


def stage1_step(
    batch_size,
    args,
    student,
    teacher,
    config,
    train_layers,
    optimizers,
    device,
):
    use_bf16 = args.bf16 and device.type == "cuda"
    input_ids, _, attention_mask = make_batch(
        batch_size, args.seq_len, config.vocab_size, device
    )
    teacher_base = getattr(teacher, "model", teacher)
    teacher_layers = get_decoder_layers(teacher)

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
            embedding.to(torch.bfloat16)
            for embedding in student_position_embeddings
        )
    with torch.no_grad():
        teacher_position_embeddings = teacher_base.rotary_emb(
            teacher_hidden, position_ids
        )

    current_teacher = teacher_hidden
    current_student = student_hidden
    for layer_idx in range(config.num_hidden_layers):
        with torch.no_grad():
            teacher_next = teacher_layer_forward(
                teacher,
                teacher_layers[layer_idx],
                current_teacher,
                None,
                position_ids,
                position_embeddings=teacher_position_embeddings,
            )
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            student_next, _, _, aux_losses = train_layers[layer_idx](
                current_student,
                student_position_embeddings,
                None,
                use_moe=not args.no_moe,
            )
            loss = masked_mse_loss(student_next, teacher_next, attention_mask)
            if aux_losses is not None:
                loss = loss + config.router_aux_loss_coef * aux_losses["balance"]
                loss = loss + config.router_z_loss_coef * aux_losses["z"]
        loss.backward()
        current_teacher = teacher_next
        current_student = student_next.detach()

    for optimizer, parameters in zip(optimizers, train_layers):
        torch.nn.utils.clip_grad_norm_(parameters.parameters(), args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


def stage2_step(
    batch_size,
    args,
    student,
    teacher,
    config,
    optimizer,
    device,
):
    use_bf16 = args.bf16 and device.type == "cuda"
    input_ids, labels, attention_mask = make_batch(
        batch_size, args.seq_len, config.vocab_size, device
    )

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
        enabled=use_bf16,
    ):
        student_outputs = student(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_moe=not args.no_moe,
            output_hidden_states=True,
        )
        loss = student_outputs["loss"]
        teacher_logits = teacher_outputs.logits.float()
        student_logits = student_outputs["logits"].float()
        loss = loss + 0.5 * masked_kl_div(
            student_logits,
            teacher_logits,
            attention_mask,
            1.0,
        )
        student_hidden = student_outputs["hidden_states"]
        teacher_hidden = teacher_outputs.hidden_states
        for layer_idx in range(1, len(student_hidden)):
            student_layer = (
                student_outputs["last_hidden_state"]
                if layer_idx == len(student_hidden) - 1
                else student_hidden[layer_idx]
            )
            loss = loss + 0.1 * masked_mse_loss(
                student_layer,
                teacher_hidden[layer_idx],
                attention_mask,
            )
        for aux_losses in student_outputs["aux_losses"]:
            if aux_losses is not None:
                loss = loss + config.router_aux_loss_coef * aux_losses["balance"]
                loss = loss + config.router_z_loss_coef * aux_losses["z"]

    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def main():
    args = parse_args()
    if args.min_batch < 1:
        raise SystemExit("--min-batch must be >= 1")
    if args.max_batch < args.min_batch:
        raise SystemExit("--max-batch must be >= --min-batch")
    if not 0.0 < args.safety <= 1.0:
        raise SystemExit("--safety must be in (0, 1]")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; use --device cpu only for smoke tests")

    device = torch.device(args.device)
    if device.type == "cuda":
        device_index = device.index if device.index is not None else 0
        torch.cuda.set_device(device_index)
        device = torch.device("cuda", device_index)

    torch.manual_seed(42)
    student, config, _, _ = load_student(
        args.student_dir,
        device=device,
        dtype=torch.float32,
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=getattr(torch, args.dtype),
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    if args.stage == "stage1":
        for parameter in student.parameters():
            parameter.requires_grad_(False)
        for layer in student.model.layers:
            for parameter in layer.parameters():
                parameter.requires_grad_(True)
            if not args.train_attn:
                for parameter in layer.self_attn.parameters():
                    parameter.requires_grad_(False)
        train_layers = list(student.model.layers)
        optimizers = [
            torch.optim.AdamW(
                [parameter for parameter in layer.parameters() if parameter.requires_grad],
                lr=1e-4,
            )
            for layer in train_layers
        ]
        zero_grad = lambda: [
            optimizer.zero_grad(set_to_none=True) for optimizer in optimizers
        ]

        def step(batch_size):
            stage1_step(
                batch_size,
                args,
                student,
                teacher,
                config,
                train_layers,
                optimizers,
                device,
            )
    else:
        for parameter in student.parameters():
            parameter.requires_grad_(True)
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4)
        zero_grad = lambda: optimizer.zero_grad(set_to_none=True)

        def step(batch_size):
            stage2_step(
                batch_size,
                args,
                student,
                teacher,
                config,
                optimizer,
                device,
            )

    student.train()
    tested = []
    last_oom = None

    def attempt(batch_size):
        nonlocal last_oom
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            step(batch_size)
            ok = True
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            ok = False
            last_oom = batch_size
            zero_grad()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if device.type == "cuda":
            peak_gib = torch.cuda.max_memory_allocated() / 2**30
        else:
            peak_gib = 0.0
        tested.append(
            {
                "batch_size": batch_size,
                "ok": ok,
                "peak_gib": round(float(peak_gib), 3),
            }
        )
        print(
            f"[batch-probe] batch={batch_size} ok={ok} peak_gib={peak_gib:.3f}",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return ok

    good = 0
    candidate = args.min_batch
    while candidate <= args.max_batch:
        if attempt(candidate):
            good = candidate
            if candidate == args.max_batch:
                break
            candidate = min(candidate * 2, args.max_batch)
        else:
            break

    if good == 0:
        raise SystemExit(
            f"even batch={args.min_batch} failed; lower --seq-len or use a smaller model"
        )

    if good < args.max_batch and last_oom is not None:
        low = good + 1
        high = last_oom - 1
        while low <= high:
            mid = (low + high) // 2
            if attempt(mid):
                good = mid
                low = mid + 1
            else:
                high = mid - 1

    recommended = max(1, int(good * args.safety))
    payload = {
        "stage": args.stage,
        "device": str(device),
        "dtype": args.dtype,
        "bf16": args.bf16,
        "seq_len": args.seq_len,
        "min_batch": args.min_batch,
        "max_batch": args.max_batch,
        "safety": args.safety,
        "max_safe_batch": good,
        "recommended_batch_size": recommended,
        "tested": tested,
    }
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    print(
        f"[batch-probe] max_safe={good} recommended={recommended} "
        f"safety={args.safety}",
        flush=True,
    )


if __name__ == "__main__":
    main()
