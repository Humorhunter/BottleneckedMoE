from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from .compression import LayerHiddenCapture, get_decoder_layers, teacher_layer_forward
from .distributed import all_reduce_sum
from .modeling import make_causal_mask


@dataclass
class LayerCalibrationStats:
    group_gram: torch.Tensor
    group_cross_block: torch.Tensor
    group_cross_attn: torch.Tensor
    group_cross_ffnin: torch.Tensor
    block_gram: torch.Tensor
    attn_gram: torch.Tensor
    ffn_out_gram: torch.Tensor
    ffn_out_sum: torch.Tensor
    count: int

    @classmethod
    def empty(
        cls,
        group_size: int,
        hidden_size: int,
        device: torch.device = torch.device("cpu"),
    ) -> "LayerCalibrationStats":
        return cls(
            group_gram=torch.zeros(group_size, group_size, dtype=torch.float32, device=device),
            group_cross_block=torch.zeros(group_size, hidden_size, dtype=torch.float32, device=device),
            group_cross_attn=torch.zeros(group_size, hidden_size, dtype=torch.float32, device=device),
            group_cross_ffnin=torch.zeros(group_size, hidden_size, dtype=torch.float32, device=device),
            block_gram=torch.zeros(hidden_size, hidden_size, dtype=torch.float32, device=device),
            attn_gram=torch.zeros(hidden_size, hidden_size, dtype=torch.float32, device=device),
            ffn_out_gram=torch.zeros(hidden_size, hidden_size, dtype=torch.float32, device=device),
            ffn_out_sum=torch.zeros(hidden_size, dtype=torch.float32, device=device),
            count=0,
        )


@dataclass
class CalibrationStats:
    layers: List[LayerCalibrationStats]
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int

    def save(self, path: str) -> None:
        payload = {
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "layers": [
                {
                    "group_gram": layer.group_gram.cpu(),
                    "group_cross_block": layer.group_cross_block.cpu(),
                    "group_cross_attn": layer.group_cross_attn.cpu(),
                    "group_cross_ffnin": layer.group_cross_ffnin.cpu(),
                    "block_gram": layer.block_gram.cpu(),
                    "attn_gram": layer.attn_gram.cpu(),
                    "ffn_out_gram": layer.ffn_out_gram.cpu(),
                    "ffn_out_sum": layer.ffn_out_sum.cpu(),
                    "count": layer.count,
                }
                for layer in self.layers
            ],
        }
        torch.save(payload, path)

    def reduce(self) -> "CalibrationStats":
        for layer in self.layers:
            all_reduce_sum(layer.group_gram)
            all_reduce_sum(layer.group_cross_block)
            all_reduce_sum(layer.group_cross_attn)
            all_reduce_sum(layer.group_cross_ffnin)
            all_reduce_sum(layer.block_gram)
            all_reduce_sum(layer.attn_gram)
            all_reduce_sum(layer.ffn_out_gram)
            all_reduce_sum(layer.ffn_out_sum)
            count = torch.tensor(
                [float(layer.count)],
                dtype=torch.float32,
                device=layer.group_gram.device,
            )
            all_reduce_sum(count)
            layer.count = int(count.item())
        return self

    @classmethod
    def load(cls, path: str) -> "CalibrationStats":
        payload = torch.load(path, map_location="cpu")
        layers = [LayerCalibrationStats(**layer) for layer in payload["layers"]]
        return cls(
            layers=layers,
            hidden_size=payload["hidden_size"],
            num_layers=payload["num_layers"],
            num_heads=payload["num_heads"],
            num_kv_heads=payload["num_kv_heads"],
            head_dim=payload["head_dim"],
            intermediate_size=payload["intermediate_size"],
        )


def _select_tokens(tensor: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
    flat = tensor.reshape(-1, tensor.shape[-1])
    if valid_mask is None:
        return flat
    return flat[valid_mask]


def collect_calibration_stats(
    teacher: torch.nn.Module,
    dataloader,
    max_batches: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> CalibrationStats:
    teacher.eval()
    if device is None:
        device = next(teacher.parameters()).device

    config = teacher.config
    hidden_size = config.hidden_size
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", hidden_size // num_heads)
    num_layers = config.num_hidden_layers
    intermediate_size = config.intermediate_size
    group_size = num_heads * head_dim
    kv_group_size = group_size // num_kv_heads
    num_key_value_groups = num_heads // num_kv_heads

    stats = [
        LayerCalibrationStats.empty(group_size, hidden_size, device=device)
        for _ in range(num_layers)
    ]

    layers = get_decoder_layers(teacher)
    captured: Dict[int, Dict[str, torch.Tensor]] = {
        layer_idx: {} for layer_idx in range(num_layers)
    }
    handles = []

    for layer_idx, layer in enumerate(layers):
        def make_pre_hook(idx: int, key: str):
            def hook(module, args):
                captured[idx][key] = args[0].detach()

            return hook

        def make_forward_hook(idx: int, key: str):
            def hook(module, args, output):
                captured[idx][key] = output.detach()

            return hook

        handles.append(
            layer.self_attn.o_proj.register_forward_pre_hook(make_pre_hook(layer_idx, "attn_pre"))
        )
        handles.append(
            layer.self_attn.o_proj.register_forward_hook(make_forward_hook(layer_idx, "attn_post"))
        )
        handles.append(layer.mlp.register_forward_pre_hook(make_pre_hook(layer_idx, "ffn_in")))
        handles.append(layer.mlp.register_forward_hook(make_forward_hook(layer_idx, "ffn_out")))

    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)

                outputs = teacher(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                hidden_states = outputs.hidden_states
                valid_mask = None
                if attention_mask is not None:
                    valid_mask = attention_mask.reshape(-1).bool()

                for layer_idx in range(num_layers):
                    group_output = captured[layer_idx]["attn_pre"]
                    batch_size, seq_len, _ = group_output.shape
                    group_output = group_output.reshape(
                        batch_size,
                        seq_len,
                        num_kv_heads,
                        num_key_value_groups * head_dim,
                    ).reshape(batch_size, seq_len, group_size)

                    block_target = hidden_states[layer_idx + 1] - hidden_states[layer_idx]
                    attn_target = captured[layer_idx]["attn_post"]
                    ffn_input = captured[layer_idx]["ffn_in"]
                    ffn_output = captured[layer_idx]["ffn_out"]

                    group_tokens = _select_tokens(group_output, valid_mask).float()
                    block_tokens = _select_tokens(block_target, valid_mask).float()
                    attn_tokens = _select_tokens(attn_target, valid_mask).float()
                    ffn_input_tokens = _select_tokens(ffn_input, valid_mask).float()
                    ffn_output_tokens = _select_tokens(ffn_output, valid_mask).float()

                    layer_stats = stats[layer_idx]
                    layer_stats.group_gram += group_tokens.T @ group_tokens
                    layer_stats.group_cross_block += group_tokens.T @ block_tokens
                    layer_stats.group_cross_attn += group_tokens.T @ attn_tokens
                    layer_stats.group_cross_ffnin += group_tokens.T @ ffn_input_tokens
                    layer_stats.block_gram += block_tokens.T @ block_tokens
                    layer_stats.attn_gram += attn_tokens.T @ attn_tokens
                    layer_stats.ffn_out_gram += ffn_output_tokens.T @ ffn_output_tokens
                    layer_stats.ffn_out_sum += ffn_output_tokens.sum(dim=0)
                    layer_stats.count += group_tokens.shape[0]
    finally:
        for handle in handles:
            handle.remove()

    return CalibrationStats(
        layers=stats,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
    )


def collect_closed_loop_layer_stats(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    dataloader,
    layer_idx: int,
    max_batches: Optional[int] = None,
    device: Optional[torch.device] = None,
    use_moe: bool = True,
) -> CalibrationStats:
    teacher.eval()
    student.eval()
    if device is None:
        device = next(teacher.parameters()).device

    config = teacher.config
    hidden_size = config.hidden_size
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", hidden_size // num_heads)
    intermediate_size = config.intermediate_size
    group_size = num_heads * head_dim
    num_key_value_groups = num_heads // num_kv_heads
    layer_stats = LayerCalibrationStats.empty(group_size, hidden_size, device=device)

    teacher_layer = get_decoder_layers(teacher)[layer_idx]
    captured: Dict[str, torch.Tensor] = {}
    handles = []

    def pre_hook(key: str):
        def hook(module, args):
            captured[key] = args[0].detach()

        return hook

    def forward_hook(key: str):
        def hook(module, args, output):
            captured[key] = output.detach()

        return hook

    handles.append(
        teacher_layer.self_attn.o_proj.register_forward_pre_hook(pre_hook("attn_pre"))
    )
    handles.append(
        teacher_layer.self_attn.o_proj.register_forward_hook(forward_hook("attn_post"))
    )
    handles.append(teacher_layer.mlp.register_forward_pre_hook(pre_hook("ffn_in")))
    handles.append(teacher_layer.mlp.register_forward_hook(forward_hook("ffn_out")))
    hidden_capture = LayerHiddenCapture(teacher, layer_idx)

    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)

                prefix = student.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_moe=use_moe,
                    stop_layer=layer_idx,
                )
                hidden_states = prefix["last_hidden_state"]
                position_ids = student.model.get_position_ids(hidden_states)
                causal_mask = make_causal_mask(
                    attention_mask,
                    hidden_states.dtype,
                    hidden_states.device,
                    hidden_states.shape[1],
                )
                teacher(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                teacher_next = hidden_capture.output
                teacher_layer_forward(
                    teacher,
                    teacher_layer,
                    hidden_states,
                    causal_mask,
                    position_ids,
                )
                block_target = teacher_next - hidden_states
                group_output = captured["attn_pre"]
                batch_size, seq_len, _ = group_output.shape
                group_output = group_output.reshape(
                    batch_size,
                    seq_len,
                    num_kv_heads,
                    num_key_value_groups * head_dim,
                ).reshape(batch_size, seq_len, group_size)
                attn_target = captured["attn_post"]
                ffn_input = captured["ffn_in"]
                ffn_output = captured["ffn_out"]

                valid_mask = None
                if attention_mask is not None:
                    valid_mask = attention_mask.reshape(-1).bool()
                group_tokens = _select_tokens(group_output, valid_mask).float()
                block_tokens = _select_tokens(block_target, valid_mask).float()
                attn_tokens = _select_tokens(attn_target, valid_mask).float()
                ffn_input_tokens = _select_tokens(ffn_input, valid_mask).float()
                ffn_output_tokens = _select_tokens(ffn_output, valid_mask).float()

                layer_stats.group_gram += group_tokens.T @ group_tokens
                layer_stats.group_cross_block += group_tokens.T @ block_tokens
                layer_stats.group_cross_attn += group_tokens.T @ attn_tokens
                layer_stats.group_cross_ffnin += group_tokens.T @ ffn_input_tokens
                layer_stats.block_gram += block_tokens.T @ block_tokens
                layer_stats.attn_gram += attn_tokens.T @ attn_tokens
                layer_stats.ffn_out_gram += ffn_output_tokens.T @ ffn_output_tokens
                layer_stats.ffn_out_sum += ffn_output_tokens.sum(dim=0)
                layer_stats.count += group_tokens.shape[0]
    finally:
        hidden_capture.close()
        for handle in handles:
            handle.remove()

    return CalibrationStats(
        layers=[layer_stats],
        hidden_size=hidden_size,
        num_layers=1,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
    )
