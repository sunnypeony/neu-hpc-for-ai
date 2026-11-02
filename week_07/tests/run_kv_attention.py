"""Run the CUDA Tile Qwen3Attention with a KV cache on every Qwen3Attention+cache test case in the database and compare
the attention output and the new K/V written to the cache with the stored outputs.

Usage (from week_07/): python -m tests.run_kv_attention build/kv_attention_test.db build/libqwen3_kv_attention.so
"""
import ctypes
import sys

import torch

from tests.runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)) for "0", "key" and "value".
# Same rounding points as Qwen3Attention (q/k/v after the projections, the norms and RoPE; scores, online softmax and PV
# in fp32, rounded once), the cached K/V are HF's own. CPU replay of the kernel numerics over all cases, worst ratios:
# replay vs HF 2^-4.19 (5.47e-2, output "0", 2x70 new tokens after 250 cached, Qwen3-4B sizes, row 1 token 59 column 2100);
# HF vs fp32 2^-4.26 (5.22e-2, same case, row 1 token 42 column 492); replay vs fp32 2^-4.77 (3.66e-2, 2x37 after 150,
# row 1 token 2 column 2193), below 2 x HF vs fp32. New K: replay vs HF 2^-4.67, new V: 2^-8.00. TOL = 2^-3 leaves
# about 2.3x margin.
TOL = 2.0 ** -3
# The cache is allocated with MAX_LEN_EXTRA slots more than kv_len, so that max_len != kv_len is exercised.
MAX_LEN_EXTRA = 3

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_kv_attention.argtypes = [ctypes.c_void_p] * 18 + [ctypes.c_int] * 8 + [ctypes.c_float] * 3
lib.qwen3_kv_attention.restype = ctypes.c_int


def run_case(module_args, weights, inputs):
    """Copy past_key / past_value into slots 0 .. cached_len - 1 of a (batch, kv_heads, max_len, head_dim) cache, run the
    q_len new tokens at start = cached_len, return the output and the new cache slots."""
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
    batch, q_len, _ = x.shape
    cached_len = inputs["past_key"].shape[2]
    max_len = cached_len + q_len + MAX_LEN_EXTRA
    mask = torch.zeros(batch, max_len, dtype=torch.int64, device="cuda")
    mask[:, :cached_len + q_len] = inputs["attention_mask"].cuda()
    k_cache = torch.zeros(batch, kv_heads, max_len, head_dim, dtype=torch.bfloat16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    k_cache[:, :, :cached_len] = inputs["past_key"].cuda()
    v_cache[:, :, :cached_len] = inputs["past_value"].cuda()
    tokens = batch * q_len
    q = torch.empty(tokens, q_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    q_tmp = torch.empty_like(q)
    attn = torch.empty_like(q)
    k = torch.empty(tokens, kv_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    k_tmp = torch.empty_like(k)
    v = torch.empty_like(k)
    out = torch.empty_like(x)
    err = lib.qwen3_kv_attention(x.data_ptr(), w["q_proj.weight"].data_ptr(), w["k_proj.weight"].data_ptr(),
                                 w["v_proj.weight"].data_ptr(), w["o_proj.weight"].data_ptr(),
                                 w["q_norm.weight"].data_ptr(), w["k_norm.weight"].data_ptr(),
                                 positions.data_ptr(), mask.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
                                 q.data_ptr(), k.data_ptr(), v.data_ptr(), q_tmp.data_ptr(), k_tmp.data_ptr(),
                                 attn.data_ptr(), out.data_ptr(),
                                 batch, q_len, cached_len, max_len, hidden, q_heads, kv_heads, head_dim, eps, theta, scale)
    assert err == 0, f"CUDA error {err}"
    new = slice(cached_len, cached_len + q_len)
    return {"0": out.cpu(), "key": k_cache[:, :, new].cpu(), "value": v_cache[:, :, new].cpu()}


sys.exit(0 if run_tests(sys.argv[1], "Qwen3Attention+cache", run_case, TOL) else 1)
