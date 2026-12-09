import torch
import torch.nn.functional as F


class _ChunkedKLDiv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        student_logits,
        teacher_logits,
        attention_mask,
        temperature,
        chunk_tokens,
        denominator,
    ):
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                "student_logits and teacher_logits must have the same shape: "
                f"{tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}"
            )
        if student_logits.dim() < 2:
            raise ValueError("KL logits must have shape [..., vocab_size]")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        vocab_size = student_logits.shape[-1]
        num_tokens = student_logits.numel() // vocab_size
        mask = attention_mask.reshape(-1)
        if mask.numel() != num_tokens:
            raise ValueError(
                "attention_mask must match the number of logits tokens: "
                f"{mask.numel()} vs {num_tokens}"
            )

        if chunk_tokens is None or chunk_tokens <= 0:
            chunk_tokens = num_tokens
        chunk_tokens = max(1, min(int(chunk_tokens), max(num_tokens, 1)))

        ctx.save_for_backward(student_logits, teacher_logits, mask)
        ctx.temperature = float(temperature)
        ctx.chunk_tokens = chunk_tokens
        ctx.denominator = float(denominator)

        student_2d = student_logits.reshape(num_tokens, vocab_size)
        teacher_2d = teacher_logits.reshape(num_tokens, vocab_size)
        total_kl = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, num_tokens, chunk_tokens):
                end = min(start + chunk_tokens, num_tokens)
                student_chunk = student_2d[start:end].float()
                teacher_chunk = teacher_2d[start:end].float()
                if temperature != 1.0:
                    student_chunk = student_chunk / temperature
                    teacher_chunk = teacher_chunk / temperature
                student_log_probs = F.log_softmax(student_chunk, dim=-1)
                teacher_probs = F.softmax(teacher_chunk, dim=-1)
                token_kl = F.kl_div(
                    student_log_probs,
                    teacher_probs,
                    reduction="none",
                ).sum(dim=-1)
                total_kl = total_kl + (token_kl * mask[start:end]).sum()
        return total_kl * (temperature * temperature) / denominator

    @staticmethod
    def backward(ctx, grad_output):
        student_logits, teacher_logits, mask = ctx.saved_tensors
        temperature = ctx.temperature
        denominator = ctx.denominator
        vocab_size = student_logits.shape[-1]
        num_tokens = student_logits.numel() // vocab_size

        grad = torch.empty(
            student_logits.shape,
            dtype=student_logits.dtype,
            device=student_logits.device,
        )
        grad_2d = grad.view(num_tokens, vocab_size)
        student_2d = student_logits.reshape(num_tokens, vocab_size)
        teacher_2d = teacher_logits.reshape(num_tokens, vocab_size)
        scale = grad_output * temperature / denominator
        with torch.no_grad():
            for start in range(0, num_tokens, ctx.chunk_tokens):
                end = min(start + ctx.chunk_tokens, num_tokens)
                student_chunk = student_2d[start:end].float()
                teacher_chunk = teacher_2d[start:end].float()
                if temperature != 1.0:
                    student_chunk = student_chunk / temperature
                    teacher_chunk = teacher_chunk / temperature
                student_probs = F.softmax(student_chunk, dim=-1)
                teacher_probs = F.softmax(teacher_chunk, dim=-1)
                chunk_grad = (student_probs - teacher_probs) * (
                    mask[start:end].unsqueeze(-1) * scale
                )
                grad_2d[start:end].copy_(chunk_grad.to(grad.dtype))
        return grad, None, None, None, None, None


def masked_mse_loss(prediction, target, attention_mask=None):
    diff = (prediction.float() - target.float()) ** 2
    if attention_mask is None:
        return diff.mean()
    mask = attention_mask.to(device=diff.device, dtype=diff.dtype).unsqueeze(-1)
    denominator = (mask.sum() * diff.shape[-1]).clamp_min(1.0)
    return (diff * mask).sum() / denominator


def masked_kl_div(
    student_logits,
    teacher_logits,
    attention_mask=None,
    temperature=1.0,
    chunk_tokens=256,
):
    if student_logits.dim() < 2:
        raise ValueError("KL logits must have shape [..., vocab_size]")
    vocab_size = student_logits.shape[-1]
    num_tokens = student_logits.numel() // vocab_size
    if attention_mask is None:
        mask = torch.ones(
            num_tokens,
            device=student_logits.device,
            dtype=torch.float32,
        )
    else:
        mask = attention_mask.reshape(-1).to(
            device=student_logits.device,
            dtype=torch.float32,
        )
    denominator = max(student_logits.shape[0], 1)
    return _ChunkedKLDiv.apply(
        student_logits,
        teacher_logits,
        mask,
        float(temperature),
        chunk_tokens,
        float(denominator),
    )
