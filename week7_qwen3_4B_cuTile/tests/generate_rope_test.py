"""Generate rotary position embedding test cases (Qwen3RotaryEmbedding followed by apply_rotary_pos_emb) and store them in SQLite.

Usage (from week7_qwen3_4B_cuTile/): python -m tests.generate_rope_test build/rope_test.db
"""
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

from schema import db

# (head_dim, rope_theta, q heads, k heads): Qwen3-4B, and a second configuration so that a hard-coded
# head_dim or theta fails.
MODULE_SIZES = [(128, 1e6, 32, 8), (64, 1e4, 4, 2)]
# position_ids of every case, shape (batch, seq_len):
# a single token at a large position (close to Qwen3-4B's max_position_embeddings = 40960, where fp32 angle errors show),
# plain arange, rows starting at different positions (left padding / continuation), and a mix including near-max positions.
POSITION_IDS = [
    torch.tensor([[40000]]),
    torch.arange(7).reshape(1, 7),
    torch.stack([torch.arange(5), torch.arange(5) + 3]),
    torch.stack([torch.arange(33), torch.arange(33) + 17, torch.arange(33) + 40927]),
]

torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    for head_dim, rope_theta, num_heads, num_kv_heads in MODULE_SIZES:
        args = {"head_dim": head_dim, "rope_theta": rope_theta}
        config = Qwen3Config(**args)
        rope = Qwen3RotaryEmbedding(config)

        # No learnable parameters: inv_freq is a non-persistent buffer, rebuilt from head_dim and rope_theta.
        module = db.Module(class_name="Qwen3RotaryEmbedding", weights=save({}))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        for position_ids in POSITION_IDS:
            batch, seq_len = position_ids.shape
            q = torch.randn(batch, num_heads, seq_len, head_dim).to(torch.bfloat16)
            k = torch.randn(batch, num_kv_heads, seq_len, head_dim).to(torch.bfloat16)
            cos, sin = rope(q, position_ids)
            q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin)
            inputs = {"q": q, "k": k, "position_ids": position_ids}
            outputs = {"0": q_embed, "1": k_embed}
            module.cases.append(db.TestCase(inputs=save(inputs), outputs=save(outputs)))
            num_cases += 1

        session.add(module)
    session.commit()

print(f"wrote {len(MODULE_SIZES)} modules, {num_cases} cases to {sys.argv[1]}")
