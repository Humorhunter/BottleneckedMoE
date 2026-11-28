from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BottleneckMoEConfig


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 32768, base: float = 1000000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("rotary dimension must be even")
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq[None, :, None].float().to(position_ids.device)
        inv_freq = inv_freq.expand(position_ids.shape[0], -1, 1)
        position_ids = position_ids[:, None, :].float()
        freqs = (inv_freq @ position_ids).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


def make_causal_mask(
    attention_mask: Optional[torch.Tensor],
    dtype: torch.dtype,
    device: torch.device,
    seq_len: int,
) -> Optional[torch.Tensor]:
    if attention_mask is None:
        return None
    if attention_mask.dim() == 4:
        return attention_mask.to(device=device, dtype=dtype)
    if attention_mask.dim() != 2:
        raise ValueError("attention_mask must be None, 2D, or 4D")
    min_value = torch.finfo(dtype).min / 2
    causal = torch.full((seq_len, seq_len), min_value, dtype=dtype, device=device)
    causal = torch.triu(causal, diagonal=1)
    causal = causal.unsqueeze(0).unsqueeze(0)
    padding = (1.0 - attention_mask.to(device=device, dtype=dtype))[:, None, None, :]
    return causal + padding * min_value


class BottleneckAttention(nn.Module):
    def __init__(self, config: BottleneckMoEConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.o_proj = None
        if config.use_narrow_oproj:
            self.o_proj = nn.Linear(
                self.num_heads * self.head_dim,
                self.num_heads * self.head_dim,
                bias=False,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            batch_size, seq_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            batch_size, seq_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        if attention_mask is None:
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                is_causal=True,
                scale=self.scaling,
            )
        else:
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                scale=self.scaling,
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(
            batch_size, seq_len, self.num_heads * self.head_dim
        )
        if self.o_proj is not None:
            attn_output = self.o_proj(attn_output)
        return attn_output


class BottleneckFFN(nn.Module):
    def __init__(self, config: BottleneckMoEConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.attention_hidden_size
        self.intermediate_size = config.intermediate_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        if self.intermediate_size % self.num_experts != 0:
            raise ValueError("intermediate_size must be divisible by num_experts")
        self.expert_size = self.intermediate_size // self.num_experts

        self.gate_proj = nn.Parameter(torch.empty(self.intermediate_size, self.hidden_size))
        self.up_proj = nn.Parameter(torch.empty(self.intermediate_size, self.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(self.hidden_size, self.intermediate_size))
        self.gate_bias = None
        self.up_bias = None
        self.down_bias = None
        if config.mlp_bias:
            self.gate_bias = nn.Parameter(torch.zeros(self.intermediate_size))
            self.up_bias = nn.Parameter(torch.zeros(self.intermediate_size))
            self.down_bias = nn.Parameter(torch.zeros(self.hidden_size))

        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.act_fn = nn.SiLU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.gate_proj, std=0.02)
        nn.init.normal_(self.up_proj, std=0.02)
        nn.init.normal_(self.down_proj, std=0.02)
        nn.init.normal_(self.router.weight, std=0.02)

    def _expert_forward(self, hidden_states: torch.Tensor, expert_idx: int) -> torch.Tensor:
        start = expert_idx * self.expert_size
        end = start + self.expert_size
        gate_bias = None if self.gate_bias is None else self.gate_bias[start:end]
        up_bias = None if self.up_bias is None else self.up_bias[start:end]
        gate = F.linear(hidden_states, self.gate_proj[start:end], gate_bias)
        up = F.linear(hidden_states, self.up_proj[start:end], up_bias)
        intermediate = self.act_fn(gate) * up
        return F.linear(intermediate, self.down_proj[:, start:end])

    def dense_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = F.linear(hidden_states, self.gate_proj, self.gate_bias)
        up = F.linear(hidden_states, self.up_proj, self.up_bias)
        intermediate = self.act_fn(gate) * up
        return F.linear(intermediate, self.down_proj, self.down_bias)

    def sum_experts_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = None
        for expert_idx in range(self.num_experts):
            expert_output = self._expert_forward(hidden_states, expert_idx)
            output = expert_output if output is None else output + expert_output
        if self.down_bias is not None:
            output = output + self.down_bias
        return output

    def _aux_losses(
        self,
        router_logits: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        probabilities = F.softmax(router_logits.float(), dim=-1)
        one_hot = F.one_hot(topk_indices, self.num_experts).float()
        tokens_per_expert = one_hot.sum(dim=-2).reshape(-1, self.num_experts).mean(dim=0)
        mean_probability = probabilities.reshape(-1, self.num_experts).mean(dim=0)
        balance_loss = self.num_experts * (tokens_per_expert * mean_probability).sum()
        z_loss = torch.logsumexp(router_logits.float(), dim=-1).pow(2).mean()
        return {"balance": balance_loss, "z": z_loss}

    def forward(
        self,
        hidden_states: torch.Tensor,
        use_moe: bool = True,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if not use_moe or self.num_experts == 1:
            return self.dense_forward(hidden_states), None

        batch_size, seq_len, hidden_size = hidden_states.shape
        router_logits = self.router(hidden_states)
        routing_probabilities = F.softmax(router_logits, dim=-1)
        topk_weights, topk_indices = torch.topk(
            routing_probabilities, self.top_k, dim=-1
        )
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        flat_hidden = hidden_states.reshape(-1, hidden_size)
        flat_indices = topk_indices.reshape(-1, self.top_k)
        flat_weights = topk_weights.reshape(-1, self.top_k)
        output = torch.zeros_like(flat_hidden)

        for expert_idx in range(self.num_experts):
            token_indices, slot_indices = torch.where(flat_indices == expert_idx)
            if token_indices.numel() == 0:
                continue
            expert_input = flat_hidden[token_indices]
            expert_output = self._expert_forward(expert_input, expert_idx)
            expert_weights = flat_weights[token_indices, slot_indices].unsqueeze(-1)
            output.index_add_(0, token_indices, expert_output * expert_weights)

        if self.down_bias is not None:
            output = output + self.down_bias
        output = output.view(batch_size, seq_len, hidden_size)
        return output, self._aux_losses(router_logits, topk_indices)


class BottleneckBlock(nn.Module):
    def __init__(self, config: BottleneckMoEConfig):
        super().__init__()
        self.config = config
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = BottleneckAttention(config)
        self.post_attention_layernorm = RMSNorm(
            config.attention_hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = BottleneckFFN(config)
        self.block_proj = nn.Linear(
            config.attention_hidden_size,
            config.hidden_size,
            bias=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        use_moe: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        residual = hidden_states
        attn_output = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            attention_mask,
        )
        ffn_output, aux_losses = self.mlp(
            self.post_attention_layernorm(attn_output),
            use_moe=use_moe,
        )
        bottleneck = attn_output + ffn_output
        hidden_states = residual + self.block_proj(bottleneck)
        return hidden_states, attn_output, bottleneck, aux_losses


class BottleneckMoEModel(nn.Module):
    def __init__(self, config: BottleneckMoEConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [BottleneckBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

    def get_position_ids(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        position_ids = torch.arange(seq_len, device=hidden_states.device)
        return position_ids.unsqueeze(0).expand(batch_size, -1)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_moe: bool = True,
        output_hidden_states: bool = False,
        stop_layer: Optional[int] = None,
    ) -> Dict[str, object]:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds must be provided")
            inputs_embeds = self.embed_tokens(input_ids)

        batch_size, seq_len, _ = inputs_embeds.shape
        position_ids = self.get_position_ids(inputs_embeds)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        causal_mask = make_causal_mask(
            attention_mask,
            inputs_embeds.dtype,
            inputs_embeds.device,
            seq_len,
        )

        hidden_states = inputs_embeds
        all_hidden_states: Optional[List[torch.Tensor]] = [hidden_states] if output_hidden_states else None
        all_aux_losses: List[Optional[Dict[str, torch.Tensor]]] = []

        num_layers = self.config.num_hidden_layers if stop_layer is None else stop_layer
        for layer_idx in range(num_layers):
            hidden_states, _, _, aux_losses = self.layers[layer_idx](
                hidden_states,
                position_embeddings,
                causal_mask,
                use_moe=use_moe,
            )
            if all_hidden_states is not None:
                all_hidden_states.append(hidden_states)
            all_aux_losses.append(aux_losses)

        if stop_layer is not None:
            return {
                "last_hidden_state": hidden_states,
                "hidden_states": all_hidden_states,
                "aux_losses": all_aux_losses,
            }

        last_hidden_state = self.norm(hidden_states)
        return {
            "last_hidden_state": last_hidden_state,
            "hidden_states": all_hidden_states,
            "aux_losses": all_aux_losses,
        }


class BottleneckMoEForCausalLM(nn.Module):
    def __init__(self, config: BottleneckMoEConfig):
        super().__init__()
        self.config = config
        self.model = BottleneckMoEModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_moe: bool = True,
        output_hidden_states: bool = False,
        stop_layer: Optional[int] = None,
    ) -> Dict[str, object]:
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_moe=use_moe,
            output_hidden_states=output_hidden_states,
            stop_layer=stop_layer,
        )

        logits = None
        loss = None
        if stop_layer is None:
            logits = self.lm_head(outputs["last_hidden_state"])
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

        outputs["logits"] = logits
        outputs["loss"] = loss
        return outputs
