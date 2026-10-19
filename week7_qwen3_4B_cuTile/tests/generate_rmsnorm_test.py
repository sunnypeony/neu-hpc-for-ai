"""Generate Qwen3RMSNorm test cases with random bf16 weights and store them in SQLite.

Usage (from week7_qwen3_4B_cuTile/): python -m tests.generate_rmsnorm_test build/rmsnorm_test.db
"""
import sys

import torch
from safetensors.torch import save
from sqlalchemy.orm import Session
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from schema import db

# (hidden_size, eps): q_norm / k_norm (head_dim), smaller than one tile and not a multiple of it,
# several tiles with a tail and a different eps, Qwen3-4B input/post-attention/final norm.
MODULE_SIZES = [(128, 1e-6), (40, 1e-6), (1000, 1e-5), (2560, 1e-6)]
# (batch, seq_len) for every module.
INPUT_SHAPES = [(1, 1), (1, 7), (2, 5), (3, 33)]
# q heads and kv heads of Qwen3-4B; the head_dim module gets 4-d input (batch, seq_len, num_heads, 128).
NUM_HEADS = [32, 8]
# Modules that also get a case with input scaled by 1e-3, so that mean(x^2) is comparable to eps.
SMALL_INPUT_SIZES = [1000, 2560]

torch.manual_seed(0)
engine = db.connect(sys.argv[1])
num_cases = 0

with Session(engine) as session:
    for hidden_size, eps in MODULE_SIZES:
        args = {"hidden_size": hidden_size, "eps": eps}
        norm = Qwen3RMSNorm(**args)
        # Random weight instead of the default all-ones, so that multiplying by weight is tested.
        norm.weight.data = torch.randn(hidden_size)
        norm = norm.to(torch.bfloat16)

        module = db.Module(class_name="Qwen3RMSNorm", weights=save(norm.state_dict()))
        for name, value in args.items():
            module.args.append(db.ModuleArg(name=name, value=value))

        shapes = []
        for batch, seq_len in INPUT_SHAPES:
            if hidden_size == 128:
                for num_heads in NUM_HEADS:
                    shapes.append((batch, seq_len, num_heads, hidden_size))
            else:
                shapes.append((batch, seq_len, hidden_size))
        inputs = [torch.randn(shape).to(torch.bfloat16) for shape in shapes]
        if hidden_size in SMALL_INPUT_SIZES:
            inputs.append((torch.randn(2, 5, hidden_size) * 1e-3).to(torch.bfloat16))

        for x in inputs:
            with torch.no_grad():
                y = norm(x)
            module.cases.append(db.TestCase(inputs=save({"hidden_states": x}), outputs=save({"0": y})))
            num_cases += 1

        session.add(module)
    session.commit()

print(f"wrote {len(MODULE_SIZES)} modules, {num_cases} cases to {sys.argv[1]}")
