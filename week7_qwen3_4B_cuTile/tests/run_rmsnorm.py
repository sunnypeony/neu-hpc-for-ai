"""Run the CUDA Tile Qwen3RMSNorm on every Qwen3RMSNorm test case in the database and compare with the stored outputs.

Usage (from week7_qwen3_4B_cuTile/): python -m tests.run_rmsnorm build/rmsnorm_test.db build/libqwen3_rmsnorm.so
"""
import ctypes
import sys

import torch

from tests.runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)).
# HF rounds x * rstd to bf16 and then rounds weight * that to bf16 again; the CUDA side keeps
# x * rstd * weight in fp32 and rounds once. Replaying the CUDA numerics on CPU over all cases gives a
# worst ratio of 2^-7.11 (7.24e-3). TOL = 2^-6 leaves about 2x margin.
TOL = 2.0 ** -6

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_rmsnorm.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float]
lib.qwen3_rmsnorm.restype = ctypes.c_int


def run_case(module_args, weights, inputs):
    """Module-specific part: move tensors to the GPU, call the CUDA implementation, return outputs keyed like the database."""
    hidden = module_args["hidden_size"]
    eps = module_args["eps"]
    weight = weights["weight"].cuda()
    x = inputs["hidden_states"].cuda()
    rows = x.numel() // hidden
    out = torch.empty_like(x)
    err = lib.qwen3_rmsnorm(x.data_ptr(), weight.data_ptr(), out.data_ptr(), rows, hidden, eps)
    assert err == 0, f"CUDA error {err}"
    return {"0": out.cpu()}


sys.exit(0 if run_tests(sys.argv[1], "Qwen3RMSNorm", run_case, TOL) else 1)
