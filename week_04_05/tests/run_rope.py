"""Run the CUDA Tile rotary position embedding on every Qwen3RotaryEmbedding test case in the database and compare with the stored outputs.

Usage (from week7_qwen3_4B_cuTile/): python -m tests.run_rope build/rope_test.db build/libqwen3_rope.so
"""
import ctypes
import sys

import torch

from tests.runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)).
# HF rounds cos/sin to bf16 and rounds q * cos, rotate_half(q) * sin and their sum to bf16 separately; the CUDA side
# keeps cos/sin and the rotation in fp32 and rounds once. Both compute inv_freq and the angle in fp32 the same way.
# Replaying the CUDA numerics on CPU over all cases gives a worst ratio of 2^-6.24 (1.33e-2), in a 3x33 case at a
# small position; the near-max positions are no worse. TOL = 2^-5 leaves about 2.4x margin.
TOL = 2.0 ** -5

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_rope.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_float]
lib.qwen3_rope.restype = ctypes.c_int


def rope(x, positions, head_dim, theta):
    """x: (batch, heads, seq_len, head_dim) as stored (HF layout). The kernel takes (batch, seq_len, heads, head_dim)."""
    batch, heads, seq_len, _ = x.shape
    x_kernel = x.transpose(1, 2).contiguous().cuda()
    out = torch.empty_like(x_kernel)
    err = lib.qwen3_rope(x_kernel.data_ptr(), positions.data_ptr(), out.data_ptr(), batch * seq_len, heads, head_dim, theta)
    assert err == 0, f"CUDA error {err}"
    return out.transpose(1, 2).contiguous().cpu()


def run_case(module_args, weights, inputs):
    """Module-specific part: move tensors to the GPU, call the CUDA implementation once for q and once for k, return outputs keyed like the database."""
    head_dim = module_args["head_dim"]
    theta = module_args["rope_theta"]
    positions = inputs["position_ids"].cuda()
    q_out = rope(inputs["q"], positions, head_dim, theta)
    k_out = rope(inputs["k"], positions, head_dim, theta)
    return {"0": q_out, "1": k_out}


sys.exit(0 if run_tests(sys.argv[1], "Qwen3RotaryEmbedding", run_case, TOL) else 1)
