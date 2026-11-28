import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bottleneck_moe.config import BottleneckMoEConfig
from bottleneck_moe.modeling import BottleneckMoEForCausalLM


def main():
    torch.manual_seed(0)
    config = BottleneckMoEConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    model = BottleneckMoEForCausalLM(config)
    input_ids = torch.randint(0, config.vocab_size, (2, 8))
    outputs = model(
        input_ids=input_ids,
        labels=input_ids,
        output_hidden_states=True,
    )
    print("logits", tuple(outputs["logits"].shape))
    print("loss", float(outputs["loss"]))
    print("hidden", len(outputs["hidden_states"]))
    print("aux", outputs["aux_losses"][0] is not None)

    hidden = torch.randn(2, 8, config.attention_hidden_size)
    mlp = model.model.layers[0].mlp
    dense = mlp.dense_forward(hidden)
    summed = mlp.sum_experts_forward(hidden)
    print("dense_expert_max_diff", float((dense - summed).abs().max()))

    layer = model.model.layers[0]
    position_ids = model.model.get_position_ids(hidden)
    position_embeddings = model.model.rotary_emb(hidden, position_ids)
    next_hidden, attn_output, bottleneck, aux_losses = layer(
        hidden,
        position_embeddings,
        None,
        use_moe=True,
    )
    print("block", tuple(next_hidden.shape), tuple(attn_output.shape), tuple(bottleneck.shape))

    narrow_config = BottleneckMoEConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        use_narrow_oproj=True,
    )
    narrow_model = BottleneckMoEForCausalLM(narrow_config)
    narrow_outputs = narrow_model(input_ids=input_ids)
    print("narrow_logits", tuple(narrow_outputs["logits"].shape))


if __name__ == "__main__":
    main()
