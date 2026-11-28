from dataclasses import asdict, dataclass, fields
from typing import Any, Dict


@dataclass
class BottleneckMoEConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    num_experts: int = 8
    num_experts_per_tok: int = 2
    use_narrow_oproj: bool = False
    router_aux_loss_coef: float = 0.01
    router_z_loss_coef: float = 0.001
    pad_token_id: int = 0
    eos_token_id: int = 0

    @property
    def attention_hidden_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def expert_size(self) -> int:
        return self.intermediate_size // self.num_experts

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "BottleneckMoEConfig":
        valid = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in valid})
