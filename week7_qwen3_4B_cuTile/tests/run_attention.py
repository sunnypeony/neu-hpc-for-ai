"""Run the CUDA Tile attention on every eager_attention_forward and Qwen3Attention test case in the database and compare
with the stored outputs.

Usage (from week7_qwen3_4B_cuTile/): python -m tests.run_attention build/attention_test.db build/libqwen3_attention.so
"""
import ctypes
import sys

import torch

from tests.runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)); expected pad-query rows are 0 (runner.py).
# HF rounds the scores, the softmax probabilities and the output to bf16 separately; the CUDA side keeps scores, the
# online softmax and the PV accumulation in fp32 and rounds once. Replaying the CUDA numerics on CPU over all cases:
# eager_attention_forward worst ratio 2^-3.58 (8.34e-2, 2x200 case); against an unrounded fp32 reference HF is at
# 2^-3.46 and the replay at 2^-8.10, so the error is HF's. TOL = 2^-3 leaves about 1.5x margin.
CORE_TOL = 2.0 ** -3
# Qwen3Attention: q and k are rounded to bf16 between kernels on both sides (after the projections, the norms and
# RoPE, at different points), and a sharp softmax amplifies that. CPU replay worst ratio 2^-3.08 (1.19e-1, 2x200 case);
# there HF and the replay deviate from the fp32 reference by similar amounts in opposite directions
# (HF vs fp32 2^-3.56, replay vs fp32 2^-3.03), so the error is not HF's alone and 2^-3 would leave only about 1.05x
# margin. TOL = 2^-2 leaves about 2.1x; the wrong-implementation checks (kv head h % Hkv, no causal mask) still give
# a smallest ratio of about 8x TOL.
MODULE_TOL = 2.0 ** -2

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_attention_core.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_float]
lib.qwen3_attention_core.restype = ctypes.c_int
lib.qwen3_attention.argtypes = [ctypes.c_void_p] * 16 + [ctypes.c_int] * 6 + [ctypes.c_float] * 3
lib.qwen3_attention.restype = ctypes.c_int


def run_core_case(module_args, weights, inputs):
    """eager_attention_forward with dropout 0 (runner policy). Stored query/key/value are (batch, heads, seq_len, head_dim);
    the kernel takes (batch, seq_len, heads, head_dim) and its output is HF's attn_output layout (batch, seq_len, q_heads, head_dim)."""
    batch, q_heads, seq_len, head_dim = inputs["query"].shape
    kv_heads = q_heads // module_args["num_key_value_groups"]
    scale = module_args["scaling"]
    q = inputs["query"].transpose(1, 2).contiguous().cuda()
    k = inputs["key"].transpose(1, 2).contiguous().cuda()
    v = inputs["value"].transpose(1, 2).contiguous().cuda()
    mask = inputs["attention_mask"].cuda()
    out = torch.empty_like(q)
    err = lib.qwen3_attention_core(q.data_ptr(), k.data_ptr(), v.data_ptr(), mask.data_ptr(), out.data_ptr(),
                                   batch, seq_len, q_heads, kv_heads, head_dim, scale)
    assert err == 0, f"CUDA error {err}"
    return {"0": out.cpu()}


def run_module_case(module_args, weights, inputs):
    """Qwen3Attention: move tensors to the GPU, allocate the scratch buffers, call the CUDA implementation."""
    hidden = module_args["hidden_size"]
    q_heads = module_args["num_attention_heads"]
    kv_heads = module_args["num_key_value_heads"]
    head_dim = module_args["head_dim"]
    eps = module_args["rms_norm_eps"]
    theta = module_args["rope_theta"]
    scale = head_dim ** -0.5  # Qwen3Attention.scaling
    w = {name: t.cuda() for name, t in weights.items()}
    x = inputs["hidden_states"].cuda()
    positions = inputs["position_ids"].cuda()
    mask = inputs["attention_mask"].cuda()
    batch, seq_len, _ = x.shape
    tokens = batch * seq_len
    q = torch.empty(tokens, q_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    q_tmp = torch.empty_like(q)
    attn = torch.empty_like(q)
    k = torch.empty(tokens, kv_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    k_tmp = torch.empty_like(k)
    v = torch.empty_like(k)
    out = torch.empty_like(x)
    err = lib.qwen3_attention(x.data_ptr(), w["q_proj.weight"].data_ptr(), w["k_proj.weight"].data_ptr(),
                              w["v_proj.weight"].data_ptr(), w["o_proj.weight"].data_ptr(),
                              w["q_norm.weight"].data_ptr(), w["k_norm.weight"].data_ptr(),
                              positions.data_ptr(), mask.data_ptr(),
                              q.data_ptr(), k.data_ptr(), v.data_ptr(), q_tmp.data_ptr(), k_tmp.data_ptr(),
                              attn.data_ptr(), out.data_ptr(),
                              batch, seq_len, hidden, q_heads, kv_heads, head_dim, eps, theta, scale)
    assert err == 0, f"CUDA error {err}"
    return {"0": out.cpu()}


core_ok = run_tests(sys.argv[1], "eager_attention_forward", run_core_case, CORE_TOL)
module_ok = run_tests(sys.argv[1], "Qwen3Attention", run_module_case, MODULE_TOL)
sys.exit(0 if core_ok and module_ok else 1)
