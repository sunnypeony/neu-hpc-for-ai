"""Run the CUDA Tile Qwen3Attention with a paged KV cache on every Qwen3Attention+paged test case in the database and
compare the attention output and the new K/V written to the pool (read back through the block table) with the stored
outputs.

Usage (from week_07/): python -m tests.run_paged_attention build/paged_attention_test.db build/libqwen3_paged_attention.so
"""
import ctypes
import sys

import torch

from tests.runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)) for "0", "key" and "value".
# The same cases, HF reference and kernel numerics (rounding points, fp32 scores / online softmax / PV) as
# run_kv_attention.py; only the grouping of keys into KV tiles differs (blocks of valid tokens instead of cache slots
# with left padding), which the CPU replay does not model (it computes the softmax in one piece). The replay ratios are
# therefore those of run_kv_attention.py: replay vs HF 2^-4.19, HF vs fp32 2^-4.26, replay vs fp32 2^-4.77; TOL = 2^-3.
TOL = 2.0 ** -3
KV_BLOCK = 64  # kernels/attention.cuh KV_BLOCK

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_paged_attention.argtypes = [ctypes.c_void_p] * 20 + [ctypes.c_int] * 8 + [ctypes.c_float] * 3
lib.qwen3_paged_attention.restype = ctypes.c_int


def run_case(module_args, weights, inputs):
    """Run the q_len new tokens of every row against the stored pools and block table; return the output and the new K/V
    read back from the pools at the rows' logical slots (position ids)."""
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
    q_mask = inputs["q_mask"].cuda()
    block_table = inputs["block_table"].cuda()
    seq_lens = inputs["seq_lens"].cuda()
    k_pool = inputs["k_pool"].cuda()
    v_pool = inputs["v_pool"].cuda()
    batch, q_len, _ = x.shape
    num_blocks = k_pool.shape[0]
    max_blocks = block_table.shape[1]
    tokens = batch * q_len
    q = torch.empty(tokens, q_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    q_tmp = torch.empty_like(q)
    attn = torch.empty_like(q)
    k = torch.empty(tokens, kv_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    k_tmp = torch.empty_like(k)
    v = torch.empty_like(k)
    out = torch.empty_like(x)
    err = lib.qwen3_paged_attention(x.data_ptr(), w["q_proj.weight"].data_ptr(), w["k_proj.weight"].data_ptr(),
                                    w["v_proj.weight"].data_ptr(), w["o_proj.weight"].data_ptr(),
                                    w["q_norm.weight"].data_ptr(), w["k_norm.weight"].data_ptr(),
                                    positions.data_ptr(), q_mask.data_ptr(), block_table.data_ptr(), seq_lens.data_ptr(),
                                    k_pool.data_ptr(), v_pool.data_ptr(),
                                    q.data_ptr(), k.data_ptr(), v.data_ptr(), q_tmp.data_ptr(), k_tmp.data_ptr(),
                                    attn.data_ptr(), out.data_ptr(),
                                    batch, q_len, num_blocks, max_blocks, hidden, q_heads, kv_heads, head_dim, eps, theta, scale)
    assert err == 0, f"CUDA error {err}"
    slots = inputs["position_ids"]
    blocks = torch.gather(inputs["block_table"].long(), 1, slots // KV_BLOCK)
    new = {name: pool.cpu()[blocks, :, slots % KV_BLOCK].permute(0, 2, 1, 3) for name, pool in (("key", k_pool), ("value", v_pool))}
    return {"0": out.cpu(), "key": new["key"], "value": new["value"]}


sys.exit(0 if run_tests(sys.argv[1], "Qwen3Attention+paged", run_case, TOL) else 1)
