import itertools
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .config import BottleneckMoEConfig
from .distributed import all_reduce_sum
from .modeling import BottleneckMoEForCausalLM, make_causal_mask


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    base = getattr(model, "model", model)
    for name in ("layers", "decoder", "h"):
        if hasattr(base, name):
            return getattr(base, name)
    raise AttributeError("could not find decoder layers on model")


class LayerHiddenCapture:
    """Capture only one decoder layer's input/output hidden states.

    Using ``output_hidden_states=True`` materializes all layers' hidden states
    (28x extra memory for Qwen3-0.6B). This hook keeps just the layer we need.
    """

    def __init__(self, teacher: torch.nn.Module, layer_idx: int) -> None:
        self.layer = get_decoder_layers(teacher)[layer_idx]
        self.input: Optional[torch.Tensor] = None
        self.output: Optional[torch.Tensor] = None
        self._pre_handle = self.layer.register_forward_pre_hook(self._pre_hook)
        self._forward_handle = self.layer.register_forward_hook(self._forward_hook)

    def _pre_hook(self, module, args):
        self.input = args[0] if args else None

    def _forward_hook(self, module, args, output):
        self.output = output[0] if isinstance(output, tuple) else output

    def close(self) -> None:
        self._pre_handle.remove()
        self._forward_handle.remove()
        self.input = None
        self.output = None


def teacher_layer_forward(
    teacher: torch.nn.Module,
    teacher_layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    causal_mask: Optional[torch.Tensor],
    position_ids: torch.Tensor,
    position_embeddings: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    teacher_base = getattr(teacher, "model", teacher)
    teacher_dtype = next(teacher_layer.parameters()).dtype
    inputs = hidden_states.to(teacher_dtype)
    if position_embeddings is None:
        position_embeddings = teacher_base.rotary_emb(inputs, position_ids)
    if isinstance(position_embeddings, tuple):
        position_embeddings = tuple(
            embedding.to(teacher_dtype) for embedding in position_embeddings
        )
    mask = causal_mask.to(teacher_dtype) if causal_mask is not None else None
    output = teacher_layer(
        inputs,
        attention_mask=mask,
        position_embeddings=position_embeddings,
        use_cache=False,
    )
    return output[0] if isinstance(output, tuple) else output


def infer_student_config(
    teacher_config,
    keep_groups: int,
    num_experts: int,
    num_experts_per_tok: int,
    use_narrow_oproj: bool = False,
) -> BottleneckMoEConfig:
    hidden_size = teacher_config.hidden_size
    num_heads = teacher_config.num_attention_heads
    num_kv_heads = teacher_config.num_key_value_heads
    head_dim = getattr(teacher_config, "head_dim", hidden_size // num_heads)
    num_key_value_groups = num_heads // num_kv_heads
    intermediate_size = teacher_config.intermediate_size
    if num_heads % num_kv_heads != 0:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    if keep_groups < 1 or keep_groups > num_kv_heads:
        raise ValueError("keep_groups must be in [1, num_key_value_heads]")
    if intermediate_size % num_experts != 0:
        raise ValueError("intermediate_size must be divisible by num_experts")
    return BottleneckMoEConfig(
        vocab_size=teacher_config.vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=teacher_config.num_hidden_layers,
        num_attention_heads=keep_groups * num_key_value_groups,
        num_key_value_heads=keep_groups,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        rms_norm_eps=getattr(teacher_config, "rms_norm_eps", 1e-6),
        rope_theta=getattr(teacher_config, "rope_theta", 10000.0),
        max_position_embeddings=getattr(teacher_config, "max_position_embeddings", 32768),
        attention_bias=getattr(teacher_config, "attention_bias", False),
        mlp_bias=getattr(teacher_config, "mlp_bias", False),
        tie_word_embeddings=getattr(teacher_config, "tie_word_embeddings", False),
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        use_narrow_oproj=use_narrow_oproj,
        pad_token_id=getattr(teacher_config, "pad_token_id", 0) or 0,
        eos_token_id=getattr(teacher_config, "eos_token_id", 0) or 0,
    )


def _group_indices(
    groups: Sequence[int],
    num_key_value_groups: int,
    head_dim: int,
) -> torch.Tensor:
    indices = []
    for group in groups:
        start = group * num_key_value_groups * head_dim
        end = (group + 1) * num_key_value_groups * head_dim
        indices.append(torch.arange(start, end))
    return torch.cat(indices)


def select_group_indices(
    stats,
    keep_groups: int,
    target: str = "block",
    ridge: float = 1e-4,
    device: Optional[torch.device] = None,
) -> Tuple[List[List[int]], List[float]]:
    num_kv_heads = stats.num_kv_heads
    num_key_value_groups = stats.num_heads // num_kv_heads
    head_dim = stats.head_dim
    candidates = list(itertools.combinations(range(num_kv_heads), keep_groups))
    selected: List[List[int]] = []
    errors: List[float] = []
    if device is None:
        device = torch.device("cpu")

    for layer in stats.layers:
        group_gram = layer.group_gram.to(device)
        if target == "attn":
            cross = layer.group_cross_attn.to(device)
            target_gram = layer.attn_gram.to(device)
        elif target == "block":
            cross = layer.group_cross_block.to(device)
            target_gram = layer.block_gram.to(device)
        else:
            raise ValueError("target must be 'block' or 'attn'")

        best_error = None
        best_groups = None
        for candidate in candidates:
            indices = _group_indices(candidate, num_key_value_groups, head_dim).to(device)
            sub_gram = group_gram[indices][:, indices]
            sub_cross = cross[indices]
            system = sub_gram.clone()
            system.diagonal().add_(ridge)
            weights = torch.linalg.solve(system, sub_cross)
            residual = torch.trace(target_gram) - (weights * sub_cross).sum()
            error = residual.item()
            if best_error is None or error < best_error:
                best_error = error
                best_groups = candidate

        selected.append(list(best_groups))
        errors.append(float(best_error))

    return selected, errors


def compress_ffn_weights(
    teacher_layer,
    stats,
    layer_stats,
    groups: Sequence[int],
    ridge: float = 1e-4,
    device: Optional[torch.device] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    if device is None:
        device = torch.device("cpu")
    num_key_value_groups = stats.num_heads // stats.num_kv_heads
    head_dim = stats.head_dim
    hidden_size = stats.hidden_size
    bottleneck_size = len(groups) * num_key_value_groups * head_dim
    indices = _group_indices(groups, num_key_value_groups, head_dim).to(device)

    group_gram = layer_stats.group_gram.to(device)
    cross = layer_stats.group_cross_ffnin.to(device)
    sub_gram = group_gram[indices][:, indices]
    sub_cross = cross[indices]
    system = sub_gram.clone()
    system.diagonal().add_(ridge)
    mapping = torch.linalg.solve(system, sub_cross)

    teacher_gate = teacher_layer.mlp.gate_proj.weight.detach().float().to(device)
    teacher_up = teacher_layer.mlp.up_proj.weight.detach().float().to(device)
    teacher_down = teacher_layer.mlp.down_proj.weight.detach().float().to(device)
    gate_weight = teacher_gate @ mapping.T
    up_weight = teacher_up @ mapping.T

    count = max(layer_stats.count, 1)
    mean = layer_stats.ffn_out_sum.to(device).float() / count
    covariance = layer_stats.ffn_out_gram.to(device).float() / count - mean[:, None] @ mean[None, :]
    _, eigenvectors = torch.linalg.eigh(covariance)
    rank = min(bottleneck_size, hidden_size)
    projection = eigenvectors[:, -rank:].T
    if rank < bottleneck_size:
        padding = torch.zeros(
            bottleneck_size - rank,
            hidden_size,
            dtype=projection.dtype,
            device=projection.device,
        )
        projection = torch.cat([projection, padding], dim=0)
    down_weight = projection @ teacher_down

    result: Dict[str, Optional[torch.Tensor]] = {
        "gate_weight": gate_weight,
        "up_weight": up_weight,
        "down_weight": down_weight,
        "mapping": mapping,
        "projection": projection,
        "gate_bias": None,
        "up_bias": None,
        "down_bias": None,
    }

    if getattr(teacher_layer.mlp, "gate_proj", None) is not None and teacher_layer.mlp.gate_proj.bias is not None:
        result["gate_bias"] = teacher_layer.mlp.gate_proj.bias.detach().float().to(device)
    if getattr(teacher_layer.mlp, "up_proj", None) is not None and teacher_layer.mlp.up_proj.bias is not None:
        result["up_bias"] = teacher_layer.mlp.up_proj.bias.detach().float().to(device)
    if getattr(teacher_layer.mlp, "down_proj", None) is not None and teacher_layer.mlp.down_proj.bias is not None:
        result["down_bias"] = projection @ teacher_layer.mlp.down_proj.bias.detach().float().to(device)

    return result


def _select_rows(weight: torch.Tensor, num_heads: int, head_dim: int, keep_heads: Sequence[int]) -> torch.Tensor:
    reshaped = weight.reshape(num_heads, head_dim, weight.shape[-1])
    return reshaped[list(keep_heads)].reshape(-1, weight.shape[-1])


def _select_vector(vector: torch.Tensor, num_heads: int, head_dim: int, keep_heads: Sequence[int]) -> torch.Tensor:
    reshaped = vector.reshape(num_heads, head_dim)
    return reshaped[list(keep_heads)].reshape(-1)


def initialize_student_embeddings(student: BottleneckMoEForCausalLM, teacher: torch.nn.Module) -> None:
    teacher_base = getattr(teacher, "model", teacher)
    with torch.no_grad():
        student.model.embed_tokens.weight.copy_(teacher_base.embed_tokens.weight.detach().float())
        student.model.norm.weight.copy_(teacher_base.norm.weight.detach().float())
        student.lm_head.weight.copy_(teacher.lm_head.weight.detach().float())


def initialize_student_layer(
    student_layer,
    teacher_layer,
    stats,
    layer_stats,
    config: BottleneckMoEConfig,
    groups: Sequence[int],
    device: Optional[torch.device] = None,
) -> None:
    num_heads = stats.num_heads
    num_kv_heads = stats.num_kv_heads
    head_dim = stats.head_dim
    num_key_value_groups = num_heads // num_kv_heads
    query_heads = [
        group * num_key_value_groups + inner
        for group in groups
        for inner in range(num_key_value_groups)
    ]
    kv_heads = list(groups)

    with torch.no_grad():
        student_layer.input_layernorm.weight.copy_(
            teacher_layer.input_layernorm.weight.detach().float()
        )
        student_layer.self_attn.q_proj.weight.copy_(
            _select_rows(
                teacher_layer.self_attn.q_proj.weight.detach().float(),
                num_heads,
                head_dim,
                query_heads,
            )
        )
        student_layer.self_attn.k_proj.weight.copy_(
            _select_rows(
                teacher_layer.self_attn.k_proj.weight.detach().float(),
                num_kv_heads,
                head_dim,
                kv_heads,
            )
        )
        student_layer.self_attn.v_proj.weight.copy_(
            _select_rows(
                teacher_layer.self_attn.v_proj.weight.detach().float(),
                num_kv_heads,
                head_dim,
                kv_heads,
            )
        )
        if config.attention_bias:
            student_layer.self_attn.q_proj.bias.copy_(
                _select_vector(
                    teacher_layer.self_attn.q_proj.bias.detach().float(),
                    num_heads,
                    head_dim,
                    query_heads,
                )
            )
            student_layer.self_attn.k_proj.bias.copy_(
                _select_vector(
                    teacher_layer.self_attn.k_proj.bias.detach().float(),
                    num_kv_heads,
                    head_dim,
                    kv_heads,
                )
            )
            student_layer.self_attn.v_proj.bias.copy_(
                _select_vector(
                    teacher_layer.self_attn.v_proj.bias.detach().float(),
                    num_kv_heads,
                    head_dim,
                    kv_heads,
                )
            )

        if hasattr(teacher_layer.self_attn, "q_norm"):
            student_layer.self_attn.q_norm.weight.copy_(
                teacher_layer.self_attn.q_norm.weight.detach().float()
            )
        if hasattr(teacher_layer.self_attn, "k_norm"):
            student_layer.self_attn.k_norm.weight.copy_(
                teacher_layer.self_attn.k_norm.weight.detach().float()
            )

        compressed = compress_ffn_weights(
            teacher_layer,
            stats,
            layer_stats,
            groups,
            device=device,
        )
        student_layer.mlp.gate_proj.copy_(compressed["gate_weight"])
        student_layer.mlp.up_proj.copy_(compressed["up_weight"])
        student_layer.mlp.down_proj.copy_(compressed["down_weight"])
        if config.mlp_bias:
            student_layer.mlp.gate_bias.copy_(compressed["gate_bias"])
            student_layer.mlp.up_bias.copy_(compressed["up_bias"])
            student_layer.mlp.down_bias.copy_(compressed["down_bias"])

        query_columns = [
            head * head_dim + inner
            for head in query_heads
            for inner in range(head_dim)
        ]
        o_proj = teacher_layer.self_attn.o_proj.weight.detach().float()
        block_init = o_proj[:, query_columns]
        student_layer.block_proj.weight.copy_(block_init)

        if config.use_narrow_oproj:
            student_layer.self_attn.o_proj.weight.copy_(
                torch.eye(config.attention_hidden_size)
            )


def build_student_from_teacher(
    teacher: torch.nn.Module,
    stats,
    config: BottleneckMoEConfig,
    group_indices: Sequence[Sequence[int]],
    device: Optional[torch.device] = None,
) -> BottleneckMoEForCausalLM:
    student = BottleneckMoEForCausalLM(config)
    teacher_layers = get_decoder_layers(teacher)
    initialize_student_embeddings(student, teacher)
    for layer_idx, groups in enumerate(group_indices):
        initialize_student_layer(
            student.model.layers[layer_idx],
            teacher_layers[layer_idx],
            stats,
            stats.layers[layer_idx],
            config,
            groups,
            device=device,
        )
    return student


@torch.no_grad()
@torch.no_grad()
def fit_block_projection(
    student: BottleneckMoEForCausalLM,
    teacher: torch.nn.Module,
    dataloader,
    layer_idx: int,
    device: torch.device,
    ridge: float = 1e-4,
    max_batches: Optional[int] = None,
    closed_loop: bool = True,
    use_moe: bool = True,
    distributed: bool = False,
) -> torch.Tensor:
    was_training = student.training
    student.eval()
    hidden_size = student.config.hidden_size
    bottleneck_size = student.config.attention_hidden_size
    gram = torch.zeros(bottleneck_size, bottleneck_size, dtype=torch.float32, device=device)
    cross = torch.zeros(bottleneck_size, hidden_size, dtype=torch.float32, device=device)

    capture = LayerHiddenCapture(teacher, layer_idx)
    try:
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            with torch.no_grad():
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
            with torch.no_grad():
                _, _, bottleneck, _ = student.model.layers[layer_idx](
                    hidden_states,
                    position_embeddings,
                    causal_mask,
                    use_moe=use_moe,
                )
                teacher(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            teacher_next = capture.output
            if closed_loop:
                target = teacher_next - hidden_states
            else:
                target = teacher_next - capture.input
            bottleneck = bottleneck.reshape(-1, bottleneck_size).float()
            target = target.reshape(-1, hidden_size).float()
            if attention_mask is not None:
                valid_mask = attention_mask.reshape(-1).bool()
                bottleneck = bottleneck[valid_mask]
                target = target[valid_mask]
            gram += bottleneck.T @ bottleneck
            cross += bottleneck.T @ target
    finally:
        capture.close()

    if distributed:
        all_reduce_sum(gram)
        all_reduce_sum(cross)

    system = gram.clone()
    system.diagonal().add_(ridge)
    weights = torch.linalg.solve(system, cross)
    student.model.layers[layer_idx].block_proj.weight.copy_(
        weights.T.to(
            device=student.model.layers[layer_idx].block_proj.weight.device,
            dtype=student.model.layers[layer_idx].block_proj.weight.dtype,
        )
    )
    student.train(was_training)
    return weights


def fit_all_block_projections(
    student: BottleneckMoEForCausalLM,
    teacher: torch.nn.Module,
    dataloader,
    device: torch.device,
    ridge: float = 1e-4,
    max_batches: Optional[int] = None,
    closed_loop: bool = True,
    use_moe: bool = True,
    distributed: bool = False,
) -> None:
    for layer_idx in range(student.config.num_hidden_layers):
        fit_block_projection(
            student,
            teacher,
            dataloader,
            layer_idx,
            device,
            ridge=ridge,
            max_batches=max_batches,
            closed_loop=closed_loop,
            use_moe=use_moe,
            distributed=distributed,
        )


def save_student(
    student: BottleneckMoEForCausalLM,
    config: BottleneckMoEConfig,
    group_indices: Sequence[Sequence[int]],
    output_dir: str,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    payload = {
        "config": config.to_dict(),
        "group_indices": [list(groups) for groups in group_indices],
        "state_dict": {key: value.detach().cpu() for key, value in student.state_dict().items()},
    }
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, os.path.join(output_dir, "student.pt"))


def load_student(
    student_dir: str,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[BottleneckMoEForCausalLM, BottleneckMoEConfig, List[List[int]], Dict[str, object]]:
    payload = torch.load(os.path.join(student_dir, "student.pt"), map_location="cpu")
    config = BottleneckMoEConfig.from_dict(payload["config"])
    student = BottleneckMoEForCausalLM(config)
    student.load_state_dict(payload["state_dict"])
    if device is not None:
        student.to(device=device, dtype=dtype)
    return student, config, payload["group_indices"], payload.get("extra", {})
