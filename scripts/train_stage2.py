import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.compression import load_student, save_student
from bottleneck_moe.data import build_dataloader, build_lm_dataset, load_tokenizer
from bottleneck_moe.distributed import (
    barrier,
    destroy_distributed,
    init_distributed,
    is_distributed,
    is_main_process,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-dir", type=str, required=True)
    parser.add_argument("--teacher", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text-key", type=str, default="text")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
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
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rank, world_size, local_rank = init_distributed()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    teacher_dtype = getattr(torch, args.dtype)
    use_moe = not args.no_moe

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
    dataset = build_lm_dataset(
        args.dataset,
        tokenizer,
        seq_len=args.seq_len,
        split=args.split,
        name=args.dataset_name,
        text_key=args.text_key,
        max_samples=args.max_samples,
    )
    sampler = None
    if is_distributed():
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
    dataloader = build_dataloader(
        dataset,
        tokenizer,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        num_workers=args.num_workers,
        drop_last=True,
        sampler=sampler,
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
    global_step = 0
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
                kl_loss = F.kl_div(
                    F.log_softmax(student_logits / temperature, dim=-1),
                    F.softmax(teacher_logits / temperature, dim=-1),
                    reduction="batchmean",
                ) * temperature * temperature
                loss = loss + args.alpha * kl_loss

                student_hidden = student_outputs["hidden_states"]
                teacher_hidden = teacher_outputs.hidden_states
                for layer_idx in range(1, len(student_hidden)):
                    weight = args.hidden_decay ** layer_idx
                    hidden_loss = F.mse_loss(
                        student_hidden[layer_idx].float(),
                        teacher_hidden[layer_idx].float(),
                    )
                    loss = loss + args.beta * weight * hidden_loss

                for aux_losses in student_outputs["aux_losses"]:
                    if aux_losses is not None:
                        loss = loss + config.router_aux_loss_coef * aux_losses["balance"]
                        loss = loss + config.router_z_loss_coef * aux_losses["z"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if global_step % args.log_every == 0 and is_main_process():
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
                    flush=True,
                )
            global_step += 1
        if args.max_steps is not None and global_step >= args.max_steps:
            break

    barrier()
    if is_main_process():
        raw_model = model.module if is_distributed() else model
        save_student(raw_model, config, group_indices, args.output_dir)
    barrier()
    destroy_distributed()


if __name__ == "__main__":
    main()
