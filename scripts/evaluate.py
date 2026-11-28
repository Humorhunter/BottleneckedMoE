import argparse
import math
import os
import sys

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.compression import load_student
from bottleneck_moe.data import build_dataloader, build_lm_dataset, load_tokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, required=True)
    parser.add_argument("--student-dir", type=str, default=None)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text-key", type=str, default="text")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, dataloader, device, use_moe, max_batches=None):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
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
        tokens = (labels[:, 1:] != -100).sum().item()
        total_loss += float(loss) * tokens
        total_tokens += tokens
    average_loss = total_loss / max(total_tokens, 1)
    return average_loss, math.exp(average_loss)


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    use_moe = not args.no_moe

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
    dataloader = build_dataloader(
        dataset,
        tokenizer,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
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
    )
    print("teacher", teacher_loss, teacher_ppl)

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
        )
        print("student", student_loss, student_ppl)


if __name__ == "__main__":
    main()
