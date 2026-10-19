"""Generate attention test cases at two levels and store them in SQLite:
  eager_attention_forward: the fused attention alone (inputs query, key, value, attention_mask);
  Qwen3Attention: the whole module (inputs hidden_states, position_ids, attention_mask), random bf16 weights.

Usage (from week7_qwen3_4B_cuTile/): python -m tests.generate_attention_test build/attention_test.db
"""
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3RotaryEmbedding, eager_attention_forward

from schema import db
from tests.attention_inputs import MASKS, additive_mask, padding_mask, position_ids_for, scale_pad

# eager_attention_forward: (q heads, kv heads, head_dim) of Qwen3-4B, Qwen3-0.6B, and a groups=1 configuration.
CORE_SIZES = [(32, 8, 128), (16, 8, 128), (4, 4, 64)]
# Qwen3Attention: Qwen3-4B, and a small configuration with hidden_size != q heads * head_dim and groups = 2.
MODULE_ARGS = [
    {"hidden_size": 2560, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rope_theta": 1e6},
    {"hidden_size": 200, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "rope_theta": 1e4},
]
# Every scalar the module computation uses besides the sizes above (all layers global attention, default RoPE).
COMMON_MODULE_ARGS = {"rms_norm_eps": 1e-6, "attention_bias": False, "use_sliding_window": False, "layer_idx": 0}
torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    for num_heads, num_kv_heads, head_dim in CORE_SIZES:
        # dropout is fixed to 0 by the runner, so it is not stored.
        args = {"num_key_value_groups": num_heads // num_kv_heads, "scaling": head_dim ** -0.5}
        fake_module = SimpleNamespace(num_key_value_groups=args["num_key_value_groups"], training=False)

        module = db.Module(class_name="eager_attention_forward", weights=save({}))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        for seq_len, lengths in MASKS:
            batch = len(lengths)
            attention_mask = padding_mask(seq_len, lengths)
            query = torch.randn(batch, num_heads, seq_len, head_dim).to(torch.bfloat16)
            key = scale_pad(torch.randn(batch, num_kv_heads, seq_len, head_dim), attention_mask, 2)
            value = scale_pad(torch.randn(batch, num_kv_heads, seq_len, head_dim), attention_mask, 2)
            attn_output, attn_weights = eager_attention_forward(fake_module, query, key, value, additive_mask(attention_mask),
                                                                scaling=args["scaling"], dropout=0.0)
            inputs = {"query": query, "key": key, "value": value, "attention_mask": attention_mask}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save({"0": attn_output})))
            num_cases += 1

        session.add(module)

    for sizes in MODULE_ARGS:
        args = sizes | COMMON_MODULE_ARGS
        config_args = {name: value for name, value in args.items() if name != "layer_idx"}
        config = Qwen3Config(**config_args, attn_implementation="eager")
        attention = Qwen3Attention(config, layer_idx=args["layer_idx"])
        # Random norm weights instead of the default all-ones, so that multiplying by them is tested.
        attention.q_norm.weight.data = torch.randn(args["head_dim"])
        attention.k_norm.weight.data = torch.randn(args["head_dim"])
        attention = attention.to(torch.bfloat16)
        rope = Qwen3RotaryEmbedding(config)

        module = db.Module(class_name="Qwen3Attention", weights=save(attention.state_dict()))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        for seq_len, lengths in MASKS:
            batch = len(lengths)
            attention_mask = padding_mask(seq_len, lengths)
            position_ids = position_ids_for(attention_mask)
            hidden_states = scale_pad(torch.randn(batch, seq_len, args["hidden_size"]), attention_mask, 1)
            with torch.no_grad():
                position_embeddings = rope(hidden_states, position_ids)
                attn_output, attn_weights = attention(hidden_states, position_embeddings, additive_mask(attention_mask))
            inputs = {"hidden_states": hidden_states, "position_ids": position_ids, "attention_mask": attention_mask}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save({"0": attn_output})))
            num_cases += 1

        session.add(module)
    session.commit()

print(f"wrote {len(CORE_SIZES) + len(MODULE_ARGS)} modules, {num_cases} cases to {sys.argv[1]}")
