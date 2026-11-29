"""Generate Qwen3MoeSparseMoeBlock test cases with random bf16 weights (HF experts_implementation "eager") and store them
in SQLite. A token whose router is a near tie (tests/moe_inputs.py) is drawn again until no token of the case is one.

Usage (from final/): python -m tests.generate_moe_test build/moe_test.db
"""
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

from schema import db
from tests.attention_inputs import padding_mask, scale_pad
from tests.moe_inputs import init_moe, near_ties, router_logits_hook

# Small configurations (16 experts / top 4 with renormalization, 8 / top 2 without) and Qwen3-30B-A3B's hidden 2048,
# 128 experts, top 8, renormalization, with moe_intermediate_size 512 instead of 768: the 768 module's weights
# (1.21e9 bytes) exceed SQLite's 1e9-byte blob limit (SQLITE_MAX_LENGTH, not settable higher from Python).
MODULE_ARGS = [
    {"hidden_size": 64, "moe_intermediate_size": 48, "num_experts": 16, "num_experts_per_tok": 4, "norm_topk_prob": True},
    {"hidden_size": 32, "moe_intermediate_size": 16, "num_experts": 8, "num_experts_per_tok": 2, "norm_topk_prob": False},
    {"hidden_size": 2048, "moe_intermediate_size": 512, "num_experts": 128, "num_experts_per_tok": 8, "norm_topk_prob": True},
]
# (batch, seq_len, valid lengths or None): 1, 7, 64 and 300 tokens; 600 tokens (small configurations: 128 x 128 grouped
# tiles, kernels/moe.cuh with_moe_tiles) / 2048 tokens (30B-A3B sizes, 128 x 128 tiles); a left-padded batch (pad tokens
# scaled by PAD_SCALE, computed and compared like the others: the block has no mask).
SHAPES = [(1, 1, None), (1, 7, None), (1, 64, None), (2, 150, None), (3, 40, [40, 25, 3])]
LARGE = {64: (2, 300, None), 32: (2, 300, None), 2048: (1, 2048, None)}

torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0
redrawn = 0

with Session(engine) as session:
    for sizes in MODULE_ARGS:
        args = sizes | {"hidden_act": "silu"}
        config = Qwen3MoeConfig(**args, experts_implementation="eager")
        block = Qwen3MoeSparseMoeBlock(config)
        init_moe(block)
        block = block.to(torch.bfloat16)
        module = db.Module(class_name="Qwen3MoeSparseMoeBlock", weights=save(block.state_dict()))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))
        for batch, seq_len, lengths in SHAPES + [LARGE[args["hidden_size"]]]:
            x = torch.randn(batch, seq_len, args["hidden_size"])
            mask = padding_mask(seq_len, lengths) if lengths else torch.ones(batch, seq_len, dtype=torch.int64)
            while True:
                xb = scale_pad(x, mask, 1)
                logits = []
                hook = router_logits_hook(block, logits)
                with torch.no_grad():
                    y = block(xb)
                hook.remove()
                ties = near_ties(logits[0], args["num_experts_per_tok"]).view(batch, seq_len)
                if not ties.any():
                    break
                redrawn += int(ties.sum())
                x[ties] = torch.randn(int(ties.sum()), args["hidden_size"])
            # Only x is stored: the pad tokens are compared like the others (no pad-row policy in tests/runner.py).
            module.cases.append(db.TestCase(inputs=save({"x": xb}), outputs=save({"0": y})))
            num_cases += 1
        session.add(module)
    session.commit()

print(f"wrote {len(MODULE_ARGS)} modules, {num_cases} cases to {sys.argv[1]} ({redrawn} near-tie tokens drawn again)")
