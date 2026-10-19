"""Generate Qwen3DecoderLayer test cases with random bf16 weights and store them in SQLite.
Inputs hidden_states, position_ids, attention_mask; the expected output is the layer output hidden_states.

Usage: python generate_decoder_layer_test.py decoder_layer_test.db
"""
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

import db
from attention_inputs import MASKS, additive_mask, padding_mask, position_ids_for, scale_pad

# Qwen3-4B; Qwen3-0.6B (from its config.json); a small configuration with hidden_size != q heads * head_dim, groups = 2,
# and hidden_size and intermediate_size not multiples of the tiles.
MODULE_ARGS = [
    {"hidden_size": 2560, "intermediate_size": 9728, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
     "rope_theta": 1e6},
    {"hidden_size": 1024, "intermediate_size": 3072, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
     "rope_theta": 1e6},
    {"hidden_size": 200, "intermediate_size": 328, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
     "rope_theta": 1e4},
]
# Every scalar the layer computation uses besides the sizes above (all layers global attention, default RoPE).
COMMON_MODULE_ARGS = {"rms_norm_eps": 1e-6, "hidden_act": "silu", "attention_bias": False, "use_sliding_window": False,
                      "use_cache": False, "layer_idx": 0}
# The projection weights are scaled up from the default init so that the attention and MLP outputs are not small next to
# the residual (RMS ratio sublayer / residual between 0.42 and 2.4 in every case); otherwise a sublayer error would hide
# under the tolerance.
PROJ_SCALE = 2.5

torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    for sizes in MODULE_ARGS:
        args = sizes | COMMON_MODULE_ARGS
        config_args = {name: value for name, value in args.items() if name != "layer_idx"}
        config = Qwen3Config(**config_args, attn_implementation="eager")
        layer = Qwen3DecoderLayer(config, layer_idx=args["layer_idx"])
        # Random norm weights instead of the default all-ones, so that each norm's own weight is tested.
        layer.input_layernorm.weight.data = torch.randn(args["hidden_size"])
        layer.post_attention_layernorm.weight.data = torch.randn(args["hidden_size"])
        layer.self_attn.q_norm.weight.data = torch.randn(args["head_dim"])
        layer.self_attn.k_norm.weight.data = torch.randn(args["head_dim"])
        projections = [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
                       layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]
        for projection in projections:
            projection.weight.data *= PROJ_SCALE
        layer = layer.to(torch.bfloat16)
        rope = Qwen3RotaryEmbedding(config)

        module = db.Module(class_name="Qwen3DecoderLayer", weights=save(layer.state_dict()))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        for seq_len, lengths in MASKS:
            batch = len(lengths)
            attention_mask = padding_mask(seq_len, lengths)
            position_ids = position_ids_for(attention_mask)
            hidden_states = scale_pad(torch.randn(batch, seq_len, args["hidden_size"]), attention_mask, 1)
            with torch.no_grad():
                position_embeddings = rope(hidden_states, position_ids)
                output = layer(hidden_states, additive_mask(attention_mask), position_ids,
                               use_cache=False, position_embeddings=position_embeddings)
            inputs = {"hidden_states": hidden_states, "position_ids": position_ids, "attention_mask": attention_mask}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save({"0": output})))
            num_cases += 1

        session.add(module)
    session.commit()

print(f"wrote {len(MODULE_ARGS)} modules, {num_cases} cases to {sys.argv[1]}")
