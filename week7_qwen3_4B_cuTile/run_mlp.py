"""Run the CUDA Tile Qwen3MLP on every Qwen3MLP test case in the database and compare with the stored outputs.

Usage: python run_mlp.py mlp_test.db libqwen3_mlp.so
"""
import ctypes
import sys

import torch
from safetensors.torch import load
from sqlalchemy import select
from sqlalchemy.orm import Session

import db

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)).
# bf16 keeps 8 significant bits, so one rounding moves a value by up to 2^-8 relative.
# The CUDA side keeps silu(gate) * up in fp32 and rounds once, while HF rounds gate, up, silu and the
# product to bf16 separately; replaying the CUDA numerics on CPU puts the error at about 2^-5.5 of that
# scale. TOL = 2^-5 (4 bf16 ulps) covers this. The mean(|expected|) term keeps the bound meaningful for
# outputs near zero, whose error comes from the size of the summed terms rather than the result itself.
TOL = 2.0 ** -5

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_mlp.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3
lib.qwen3_mlp.restype = ctypes.c_int


def run_case(module_args, weights, inputs):
    """Module-specific part: move tensors to the GPU, call the CUDA implementation, return outputs keyed like the database."""
    hidden = module_args["hidden_size"]
    inter = module_args["intermediate_size"]
    gate_w = weights["gate_proj.weight"].cuda()
    up_w = weights["up_proj.weight"].cuda()
    down_w = weights["down_proj.weight"].cuda()
    x = inputs["x"].cuda()
    m = x.numel() // hidden
    h = torch.empty(m, inter, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)
    err = lib.qwen3_mlp(x.data_ptr(), gate_w.data_ptr(), up_w.data_ptr(), down_w.data_ptr(),
                        h.data_ptr(), out.data_ptr(), m, hidden, inter)
    assert err == 0, f"CUDA error {err}"
    return {"0": out.cpu()}


engine = db.connect(sys.argv[1])
passed = 0
total = 0
overall_max_err = 0.0
with Session(engine) as session:
    cases = session.scalars(select(db.TestCase).join(db.Module).where(db.Module.class_name == "Qwen3MLP").order_by(db.TestCase.id))
    for case in cases:
        module_args = {arg.name: arg.value for arg in case.module.args}
        inputs = load(case.inputs)
        expected = load(case.outputs)
        actual = run_case(module_args, load(case.module.weights), inputs)
        ok = True
        max_err = 0.0
        for key in expected:
            e = expected[key].float()
            a = actual[key].float()
            err = (a - e).abs()
            ok = ok and bool((err <= TOL * (e.abs() + e.abs().mean())).all())
            max_err = max(max_err, err.max().item())
        passed += ok
        total += 1
        overall_max_err = max(overall_max_err, max_err)
        shape = tuple(inputs["x"].shape)
        print(f"case {case.id:3d}  module {case.module_id}  args {module_args}  x {shape}  "
              f"{'PASS' if ok else 'FAIL'}  max_abs_err {max_err:.3e}")

print(f"passed {passed} / {total}, max_abs_err {overall_max_err:.3e}, tolerance {TOL} * (|expected| + mean|expected|)")
sys.exit(0 if passed == total else 1)
