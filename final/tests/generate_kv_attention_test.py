"""Generate Qwen3Attention test cases with a KV cache (HF DynamicCache) and store them in SQLite. Each case runs HF twice
on the same cache (tests/kv_attention_inputs.py): a first forward over the cached_len prompt tokens fills the cache, then
the stored second forward takes q_len new tokens. Stored inputs: the second forward's hidden_states and position_ids, the
2-d attention_mask over all kv_len = cached_len + q_len slots, and the cached past_key (after k_norm and RoPE) / past_value
(batch, kv_heads, cached_len, head_dim). Stored outputs: the attention output "0" and the new K/V written to the cache,
"key" / "value" (batch, kv_heads, q_len, head_dim). Random bf16 weights.

Usage (from final/): python -m tests.generate_kv_attention_test build/kv_attention_test.db
"""
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session

from schema import db
from tests.kv_attention_inputs import kv_modules

torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    modules = kv_modules()
    for args, config, attention, cases in modules:
        module = db.Module(class_name="Qwen3Attention+cache", weights=save(attention.state_dict()))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))
        for case in cases:
            inputs = {name: case[name] for name in ("hidden_states", "position_ids", "attention_mask", "past_key", "past_value")}
            outputs = {"0": case["out"], "key": case["key"], "value": case["value"]}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save(outputs)))
            num_cases += 1
        session.add(module)
    session.commit()

print(f"wrote {len(modules)} modules, {num_cases} cases to {sys.argv[1]}")
