"""Generate Qwen3Attention test cases with a KV cache (HF DynamicCache) and store them in SQLite. Each case runs HF twice
on the same cache: a first forward over the cached_len prompt tokens fills the cache, then the stored second forward
takes q_len new tokens. Stored inputs: the second forward's hidden_states and position_ids, the 2-d attention_mask over
all kv_len = cached_len + q_len slots, and the cached past_key (after k_norm and RoPE) / past_value
(batch, kv_heads, cached_len, head_dim). Stored outputs: the attention output "0" and the new K/V written to the cache,
"key" / "value" (batch, kv_heads, q_len, head_dim). Random bf16 weights.

Usage (from week_07/): python -m tests.generate_kv_attention_test build/kv_attention_test.db
"""
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers import DynamicCache, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3RotaryEmbedding

from schema import db
from tests.attention_inputs import additive_mask, cached_additive_mask, padding_mask, position_ids_for, scale_pad

# The two Qwen3Attention configurations of generate_attention_test.py: Qwen3-4B, and a small configuration with
# hidden_size != q heads * head_dim and groups = 2.
MODULE_ARGS = [
    {"hidden_size": 2560, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rope_theta": 1e6},
    {"hidden_size": 200, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "rope_theta": 1e4},
]
COMMON_MODULE_ARGS = {"rms_norm_eps": 1e-6, "attention_bias": False, "use_sliding_window": False, "layer_idx": 0}
# (cached_len, q_len, valid length of each row over kv_len = cached_len + q_len); rows are left padded, the padding is in
# the cached part. Decode (q_len 1) after short, padded and > 3 KV tiles caches, including a row whose cached part is all
# padding (valid length 1); q_len > 1 after exactly one KV tile; a row with an all-padding cache and q_len 37;
# q_len 70 > one query tile after 250 cached; q_len = cached_len with three different paddings.
KV_CASES = [(7, 1, [8]), (36, 1, [37, 20]), (199, 1, [200, 60, 1]), (64, 5, [69, 30]), (150, 37, [187, 37]),
            (250, 70, [320, 100]), (19, 19, [38, 25, 19])]
torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    for sizes in MODULE_ARGS:
        args = sizes | COMMON_MODULE_ARGS
        config_args = {name: value for name, value in args.items() if name != "layer_idx"}
        config = Qwen3Config(**config_args, attn_implementation="eager")
        attention = Qwen3Attention(config, layer_idx=args["layer_idx"])
        attention.q_norm.weight.data = torch.randn(args["head_dim"])
        attention.k_norm.weight.data = torch.randn(args["head_dim"])
        attention = attention.to(torch.bfloat16)
        rope = Qwen3RotaryEmbedding(config)

        module = db.Module(class_name="Qwen3Attention+cache", weights=save(attention.state_dict()))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        for cached_len, q_len, lengths in KV_CASES:
            batch = len(lengths)
            attention_mask = padding_mask(cached_len + q_len, lengths)
            position_ids = position_ids_for(attention_mask)
            hidden_states = scale_pad(torch.randn(batch, cached_len + q_len, args["hidden_size"]), attention_mask, 1)
            cache = DynamicCache(config=config)
            with torch.no_grad():
                first = hidden_states[:, :cached_len]
                attention(first, rope(first, position_ids[:, :cached_len]), additive_mask(attention_mask[:, :cached_len]),
                          past_key_values=cache)
                past_key = cache.layers[args["layer_idx"]].keys.clone()
                past_value = cache.layers[args["layer_idx"]].values.clone()
                second = hidden_states[:, cached_len:]
                attn_output, _ = attention(second, rope(second, position_ids[:, cached_len:]),
                                           cached_additive_mask(attention_mask, q_len), past_key_values=cache)
            inputs = {"hidden_states": second.contiguous(), "position_ids": position_ids[:, cached_len:].contiguous(),
                      "attention_mask": attention_mask, "past_key": past_key, "past_value": past_value}
            outputs = {"0": attn_output, "key": cache.layers[args["layer_idx"]].keys[:, :, cached_len:].contiguous(),
                       "value": cache.layers[args["layer_idx"]].values[:, :, cached_len:].contiguous()}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save(outputs)))
            num_cases += 1

        session.add(module)
    session.commit()

print(f"wrote {len(MODULE_ARGS)} modules, {num_cases} cases to {sys.argv[1]}")
