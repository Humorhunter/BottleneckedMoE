import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from .compression import LayerHiddenCapture
from .losses import masked_mse_loss
from .modeling import make_causal_mask


@dataclass
class LRRangeResult:
    layer_idx: int
    lrs: List[float]
    losses: List[float]
    grad_norms: List[float]
    update_ratios: List[float]
    smooth_losses: List[float]
    recommended_lr: float
    min_loss_lr: float
    max_safe_lr: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "lrs": self.lrs,
            "losses": self.losses,
            "grad_norms": self.grad_norms,
            "update_ratios": self.update_ratios,
            "smooth_losses": self.smooth_losses,
            "recommended_lr": self.recommended_lr,
            "min_loss_lr": self.min_loss_lr,
            "max_safe_lr": self.max_safe_lr,
        }


def _ema(values: List[float], beta: float) -> List[float]:
    out: List[float] = []
    prev: Optional[float] = None
    for value in values:
        if not math.isfinite(value):
            prev = float("inf")
        elif prev is None or not math.isfinite(prev):
            prev = value
        else:
            prev = beta * prev + (1.0 - beta) * value
        out.append(prev)
    return out


def _recommend(
    lrs: List[float],
    losses: List[float],
    update_ratios: List[float],
    beta: float,
    divergence_factor: float,
    loss_tolerance: float,
    update_ratio_limit: float,
):
    smooth = _ema(losses, beta)
    finite = [(i, v) for i, v in enumerate(smooth) if math.isfinite(v)]
    if not finite:
        fallback = lrs[0] if lrs else 0.0
        return smooth, fallback, fallback, fallback

    min_idx = min(finite, key=lambda item: item[1])[0]
    min_val = smooth[min_idx]

    divergence_idx = None
    for i in range(min_idx + 1, len(smooth)):
        value = smooth[i]
        if not math.isfinite(value) or value > min_val * divergence_factor:
            divergence_idx = i
            break
    max_safe_idx = divergence_idx - 1 if divergence_idx is not None else len(smooth) - 1
    max_safe_idx = max(max_safe_idx, min_idx)

    candidates = []
    for i in range(min_idx, max_safe_idx + 1):
        if not math.isfinite(smooth[i]):
            continue
        if smooth[i] > min_val * (1.0 + loss_tolerance):
            continue
        ratio = update_ratios[i] if i < len(update_ratios) else float("inf")
        if math.isfinite(ratio) and ratio > update_ratio_limit:
            continue
        candidates.append(i)
    recommended_idx = max(candidates) if candidates else min_idx
    return smooth, lrs[recommended_idx], lrs[min_idx], lrs[max_safe_idx]


@torch.no_grad()
def _step_metrics(params, prev):
    numerator = torch.sqrt(sum(((p.detach() - q) ** 2).sum() for p, q in zip(params, prev)))
    denominator = torch.sqrt(sum((q ** 2).sum() for q in prev)) + 1e-12
    return (numerator / denominator).item()


def lr_range_test(
    student,
    teacher,
    dataloader,
    layer_idx: int,
    device: torch.device,
    config=None,
    min_lr: float = 1e-6,
    max_lr: float = 1e-2,
    num_steps: int = 40,
    weight_decay: float = 0.0,
    use_moe: bool = True,
    bf16: bool = False,
    train_attn: bool = False,
    tracker=None,
    log_step_offset: int = 0,
    smooth_beta: float = 0.9,
    divergence_factor: float = 2.0,
    loss_tolerance: float = 0.05,
    update_ratio_limit: float = 0.05,
) -> LRRangeResult:
    """Exponential LR sweep on a single student layer.

    Records raw loss, grad norm and update ratio (||dtheta|| / ||theta||) per step,
    then recommends the largest LR that is still within ``loss_tolerance`` of the
    minimum smoothed loss and below the update-ratio limit (i.e. fast but stable).
    """
    config = config if config is not None else student.config
    teacher.eval()
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    layer = student.model.layers[layer_idx]
    for parameter in layer.parameters():
        parameter.requires_grad_(True)
    if not train_attn:
        for parameter in layer.self_attn.parameters():
            parameter.requires_grad_(False)
    student.train()

    trainable = [p for p in layer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=min_lr, weight_decay=weight_decay)
    snapshot = {name: tensor.detach().clone() for name, tensor in layer.state_dict().items()}
    teacher_capture = LayerHiddenCapture(teacher, layer_idx)

    num_steps = max(1, int(num_steps))
    ratio = (max_lr / min_lr) ** (1.0 / max(1, num_steps - 1))
    lrs: List[float] = []
    losses: List[float] = []
    grad_norms: List[float] = []
    update_ratios: List[float] = []

    iterator = iter(dataloader)
    step = 0
    while step < num_steps:
        try:
            batch = next(iterator)
        except StopIteration:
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

        lr = min_lr * (ratio ** step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        prev = [p.detach().clone() for p in trainable]

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=bf16 and device.type == "cuda",
        ):
            next_hidden, _, _, aux_losses = layer(
                hidden_states,
                position_embeddings,
                causal_mask,
                use_moe=use_moe,
            )
            loss = masked_mse_loss(next_hidden, teacher_hidden, attention_mask)
            if aux_losses is not None:
                loss = loss + config.router_aux_loss_coef * aux_losses["balance"]
                loss = loss + config.router_z_loss_coef * aux_losses["z"]

        lr_value = float(lr)
        lrs.append(lr_value)
        if not torch.isfinite(loss):
            losses.append(float("inf"))
            grad_norms.append(float("inf"))
            update_ratios.append(float("inf"))
            if tracker is not None:
                tracker.log(
                    {
                        "lr": lr_value,
                        "loss": float("inf"),
                        "grad_norm": float("inf"),
                        "update_ratio": float("inf"),
                        "layer": layer_idx,
                    },
                    step=log_step_offset + step,
                )
            break

        loss.backward()
        grad_tensors = [p.grad for p in trainable if p.grad is not None]
        grad_norm = (
            torch.sqrt(sum((g.detach().float() ** 2).sum() for g in grad_tensors)).item()
            if grad_tensors
            else 0.0
        )
        del grad_tensors
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        update_ratio = _step_metrics(trainable, prev)
        loss_value = float(loss.detach())
        del prev

        losses.append(loss_value)
        grad_norms.append(grad_norm)
        update_ratios.append(update_ratio)
        if tracker is not None:
            tracker.log(
                {
                    "lr": lr_value,
                    "loss": loss_value,
                    "grad_norm": grad_norm,
                    "update_ratio": update_ratio,
                    "layer": layer_idx,
                },
                step=log_step_offset + step,
            )
        step += 1

    layer.load_state_dict(snapshot)
    del snapshot
    teacher_capture.close()

    if not lrs:
        return LRRangeResult(layer_idx, [], [], [], [], [], min_lr, min_lr, min_lr)

    smooth, recommended_lr, min_loss_lr, max_safe_lr = _recommend(
        lrs,
        losses,
        update_ratios,
        beta=smooth_beta,
        divergence_factor=divergence_factor,
        loss_tolerance=loss_tolerance,
        update_ratio_limit=update_ratio_limit,
    )
    return LRRangeResult(
        layer_idx=layer_idx,
        lrs=lrs,
        losses=losses,
        grad_norms=grad_norms,
        update_ratios=update_ratios,
        smooth_losses=smooth,
        recommended_lr=recommended_lr,
        min_loss_lr=min_loss_lr,
        max_safe_lr=max_safe_lr,
    )
