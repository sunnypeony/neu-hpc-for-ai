"""Run the CUDA Tile Qwen3MLP on every Qwen3MLP test case in the database and compare with the stored outputs.

Usage (from week7_qwen3_4B_cuTile/): python -m tests.run_mlp build/mlp_test.db build/libqwen3_mlp.so
"""
import ctypes
import sys

import torch

from tests.runner import run_tests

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


sys.exit(0 if run_tests(sys.argv[1], "Qwen3MLP", run_case, TOL) else 1)
