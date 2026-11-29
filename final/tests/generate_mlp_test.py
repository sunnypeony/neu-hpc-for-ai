"""Generate Qwen3MLP test cases with random bf16 weights and store them in SQLite.

Usage (from final/): python -m tests.generate_mlp_test build/mlp_test.db
"""
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

from schema import db

# (hidden_size, intermediate_size): tile-aligned, not tile-aligned, several K tiles with a tail, Qwen3-4B.
MODULE_SIZES = [(64, 128), (40, 104), (136, 328), (2560, 9728)]
# (batch, seq_len) for every module. m = batch * seq_len selects the tiles (kernels/linear.cuh, kernels/mlp.cuh).
# Aligned sizes (64, 128), (2560, 9728) (ALIGN16): 32 x 16 for m = 1..99, 128 x 128 for 140, both kernels.
# Unaligned sizes (40, 104), (136, 328) (Stage 3 tiles): linear_kernel (down_proj) BM 1, 2, 4, 4, 8, 16 for m = 1, 2, 3, 4,
# 7, 10, 32 x 16 for 24 and 99, 128 x 128 for 140; gate_up_silu_kernel BM 1, 2 for m = 1, 2, 16 x 16 for 3..10, 32 x 16 for
# 24 and 99, 128 x 128 for 140.
INPUT_SHAPES = [(1, 1), (2, 1), (1, 3), (2, 2), (1, 7), (2, 5), (4, 6), (3, 33), (2, 70)]

torch.manual_seed(0)
engine = db.connect(sys.argv[1])

with Session(engine) as session:
    for hidden_size, intermediate_size in MODULE_SIZES:
        # Every scalar the computation uses, including hidden_act which would otherwise come from a default.
        args = {"hidden_size": hidden_size, "intermediate_size": intermediate_size, "hidden_act": "silu"}
        config = Qwen3Config(**args)
        mlp = Qwen3MLP(config).to(torch.bfloat16)

        module = db.Module(class_name="Qwen3MLP", weights=save(mlp.state_dict()))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        for batch, seq_len in INPUT_SHAPES:
            x = torch.randn(batch, seq_len, hidden_size, dtype=torch.bfloat16)
            with torch.no_grad():
                y = mlp(x)
            module.cases.append(db.TestCase(inputs=save({"x": x}), outputs=save({"0": y})))

        session.add(module)
    session.commit()

print(f"wrote {len(MODULE_SIZES)} modules x {len(INPUT_SHAPES)} cases to {sys.argv[1]}")
