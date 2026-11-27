"""Run the CUDA Tile rotary position embedding on every Qwen3RotaryEmbedding test case in the database and compare with the stored outputs.

Usage (from final/): python -m tests.run_rope build/rope_test.db build/libqwen3_rope.so
"""
import ctypes
import sys

import torch

from server import model_lib
from tests.runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)).
# HF rounds cos/sin to bf16 and rounds q * cos, rotate_half(q) * sin and their sum to bf16 separately; the CUDA side
# keeps cos/sin and the rotation in fp32 and rounds once. Both compute inv_freq and the angle in fp32 the same way.
# Replaying the CUDA numerics on CPU over all cases gives a worst ratio of 2^-6.24 (1.33e-2), in a 3x33 case at a
# small position; the near-max positions are no worse. TOL = 2^-5 leaves about 2.4x margin.
TOL = 2.0 ** -5
# YaRN cases (Qwen3RotaryEmbedding+yarn, final Stage 2): HF's fp32 inv_freq (the kernel gets the same table from
# model_lib.yarn, bitwise equal) and the attention scaling 1.14018 applied to cos / sin in fp32; HF then rounds cos / sin
# and the rotation to bf16 as above, the kernel keeps fp32 and rounds once. CPU replay over the 6 cases (positions up to
# 131327): replay vs HF 2^-6.22 (case 11: head_dim 128, 64 positions across 40960, k output, head 4, position 40983,
# column 43), HF vs fp32 2^-6.24 (the same element), replay vs fp32 2^-8.32 (case 9: q, head 22, position 32767,
# column 123). TOL = 2^-5 as for plain RoPE (margin about 2.4x).
TOL_YARN = 2.0 ** -5

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_rope.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p, ctypes.c_float]
lib.qwen3_rope.restype = ctypes.c_int


def rope(x, positions, head_dim, theta, inv_freq, scale):
    """x: (batch, heads, seq_len, head_dim) as stored (HF layout). The kernel takes (batch, seq_len, heads, head_dim).
    inv_freq: the YaRN table on the GPU, or None for plain RoPE (scale 1)."""
    batch, heads, seq_len, _ = x.shape
    x_kernel = x.transpose(1, 2).contiguous().cuda()
    out = torch.empty_like(x_kernel)
    table = inv_freq.data_ptr() if inv_freq is not None else None
    err = lib.qwen3_rope(x_kernel.data_ptr(), positions.data_ptr(), out.data_ptr(), batch * seq_len, heads, head_dim, theta,
                         table, scale)
    assert err == 0, f"CUDA error {err}"
    return out.transpose(1, 2).contiguous().cpu()


def run_case(module_args, weights, inputs):
    """Module-specific part: move tensors to the GPU, call the CUDA implementation once for q and once for k, return outputs keyed like the database."""
    head_dim = module_args["head_dim"]
    theta = module_args["rope_theta"]
    inv_freq, scale = model_lib.yarn(head_dim, module_args) if "rope_type" in module_args else (None, 1.0)
    positions = inputs["position_ids"].cuda()
    q_out = rope(inputs["q"], positions, head_dim, theta, inv_freq, scale)
    k_out = rope(inputs["k"], positions, head_dim, theta, inv_freq, scale)
    return {"0": q_out, "1": k_out}


plain_ok = run_tests(sys.argv[1], "Qwen3RotaryEmbedding", run_case, TOL)
yarn_ok = run_tests(sys.argv[1], "Qwen3RotaryEmbedding+yarn", run_case, TOL_YARN)
sys.exit(0 if plain_ok and yarn_ok else 1)
