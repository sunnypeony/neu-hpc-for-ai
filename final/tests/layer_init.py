"""Decoder layer weight initialization shared by generate_decoder_layer_test.py and generate_model_test.py."""
import torch

from tests.moe_inputs import init_moe

# The projection weights are scaled up from the default init so that the attention and MLP outputs are not small next to
# the residual (RMS ratio sublayer / residual between 0.42 and 2.4 in every decoder layer case); otherwise a sublayer error
# would hide under the tolerance.
PROJ_SCALE = 2.5


def projections(layer):
    """The seven nn.Linear projections of a Qwen3DecoderLayer."""
    return [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
            layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]


def init_decoder_layer(layer):
    """Random norm weights instead of the default all-ones, so that each norm's own weight is tested; projection weights
    (PyTorch default nn.Linear init) times PROJ_SCALE."""
    hidden_size = layer.input_layernorm.weight.shape[0]
    head_dim = layer.self_attn.q_norm.weight.shape[0]
    layer.input_layernorm.weight.data = torch.randn(hidden_size)
    layer.post_attention_layernorm.weight.data = torch.randn(hidden_size)
    layer.self_attn.q_norm.weight.data = torch.randn(head_dim)
    layer.self_attn.k_norm.weight.data = torch.randn(head_dim)
    for projection in projections(layer):
        projection.weight.data *= PROJ_SCALE


def init_moe_decoder_layer(layer):
    """Qwen3MoeDecoderLayer: the norms and attention projections as in init_decoder_layer, the MoE block by
    moe_inputs.init_moe."""
    hidden_size = layer.input_layernorm.weight.shape[0]
    head_dim = layer.self_attn.q_norm.weight.shape[0]
    layer.input_layernorm.weight.data = torch.randn(hidden_size)
    layer.post_attention_layernorm.weight.data = torch.randn(hidden_size)
    layer.self_attn.q_norm.weight.data = torch.randn(head_dim)
    layer.self_attn.k_norm.weight.data = torch.randn(head_dim)
    attention = layer.self_attn
    for projection in [attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj]:
        projection.weight.data *= PROJ_SCALE
    init_moe(layer.mlp)
