import torch
import torch.nn.functional as F


def masked_mse_loss(prediction, target, attention_mask=None):
    diff = (prediction.float() - target.float()) ** 2
    if attention_mask is None:
        return diff.mean()
    mask = attention_mask.to(device=diff.device, dtype=diff.dtype).unsqueeze(-1)
    denominator = (mask.sum() * diff.shape[-1]).clamp_min(1.0)
    return (diff * mask).sum() / denominator


def masked_kl_div(student_logits, teacher_logits, attention_mask=None, temperature=1.0):
    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits.float() / temperature, dim=-1)
    token_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    token_kl = token_kl * (temperature * temperature)
    if attention_mask is None:
        return token_kl.sum() / max(token_kl.shape[0], 1)
    mask = attention_mask.to(device=token_kl.device, dtype=token_kl.dtype)
    return (token_kl * mask).sum() / max(mask.shape[0], 1)
