"""Generate Qwen3DecoderLayer test cases with random bf16 weights and store them in SQLite.
Inputs hidden_states, position_ids, attention_mask; the expected output is the layer output hidden_states.

Usage (from final/): python -m tests.generate_decoder_layer_test build/decoder_layer_test.db
"""
import copy
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers import Qwen3Config, Qwen3MoeConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeDecoderLayer

from schema import db
from tests.attention_inputs import MASKS, additive_mask, padding_mask, position_ids_for, scale_pad
from tests.layer_init import init_decoder_layer, init_moe_decoder_layer
from tests.moe_inputs import MOE_LAYER_ARGS, MOE_MASKS, draw_without_near_ties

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

torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    for sizes in MODULE_ARGS:
        args = sizes | COMMON_MODULE_ARGS
        config_args = {name: value for name, value in args.items() if name != "layer_idx"}
        config = Qwen3Config(**config_args, attn_implementation="eager")
        layer = Qwen3DecoderLayer(config, layer_idx=args["layer_idx"])
        init_decoder_layer(layer)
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

    # Qwen3MoeDecoderLayer (final Stage 6, after the dense modules so that their draws are unchanged): the MLP is the
    # sparse MoE block (HF experts_implementation "eager"); a case is drawn again while a valid token's router is a near
    # tie (tests/moe_inputs.py layer_near_ties, against an fp32 copy of the layer).
    args = MOE_LAYER_ARGS | COMMON_MODULE_ARGS
    config_args = {name: value for name, value in args.items() if name != "layer_idx"}
    config = Qwen3MoeConfig(**config_args, attn_implementation="eager", experts_implementation="eager")
    layer = Qwen3MoeDecoderLayer(config, layer_idx=args["layer_idx"])
    init_moe_decoder_layer(layer)
    layer = layer.to(torch.bfloat16)
    layer_fp32 = copy.deepcopy(layer).float()
    rope = Qwen3RotaryEmbedding(config)
    module = db.Module(class_name="Qwen3MoeDecoderLayer", weights=save(layer.state_dict()))
    for name, value in args.items():
        module.args.append(db.ModuleArg(name=name, value=value))
    draws = []
    for seq_len, lengths in MOE_MASKS:
        batch = len(lengths)
        attention_mask = padding_mask(seq_len, lengths)
        position_ids = position_ids_for(attention_mask)
        case = {}

        def draw():
            case["hidden_states"] = scale_pad(torch.randn(batch, seq_len, args["hidden_size"]), attention_mask, 1)
            with torch.no_grad():
                x = case["hidden_states"].float()
                layer_fp32(x, additive_mask(attention_mask).float(), position_ids, use_cache=False,
                           position_embeddings=rope(x, position_ids))
                position_embeddings = rope(case["hidden_states"], position_ids)
                return layer(case["hidden_states"], additive_mask(attention_mask), position_ids, use_cache=False,
                             position_embeddings=position_embeddings)

        output, n = draw_without_near_ties([layer.mlp], [layer_fp32.mlp], args["num_experts_per_tok"], attention_mask != 0,
                                           draw)
        draws.append(n)
        inputs = {"hidden_states": case["hidden_states"], "position_ids": position_ids, "attention_mask": attention_mask}
        module.cases.append(db.TestCase(inputs=save(inputs), outputs=save({"0": output})))
        num_cases += 1
    session.add(module)
    session.commit()

print(f"wrote {len(MODULE_ARGS) + 1} modules, {num_cases} cases to {sys.argv[1]} (MoE draws per case {draws})")
