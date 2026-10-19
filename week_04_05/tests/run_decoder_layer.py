"""Run the CUDA Tile Qwen3DecoderLayer on every Qwen3DecoderLayer test case in the database and compare with the stored outputs.

Usage (from week7_qwen3_4B_cuTile/): python -m tests.run_decoder_layer build/decoder_layer_test.db build/libqwen3_decoder_layer.so
"""
import ctypes
import sys

import torch

from tests.runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)) over valid rows; pad rows are not
# compared but must be finite (runner.py).
# The layer chains the attention path and the MLP with their bf16 roundings between kernels, so the error is that of
# the two modules plus two residual additions. CPU replay of the CUDA numerics over all cases, worst ratios:
# replay vs HF 2^-4.41 (4B, 2x300 case); HF vs unrounded fp32 2^-4.68 and replay vs fp32 2^-5.07, so the replay is
# no further from fp32 than HF is. TOL = 2^-3 leaves about 2.7x margin; the wrong-implementation checks
# (post_attention_layernorm with input_layernorm's weight, second residual adding x) give a smallest ratio of 10x TOL.
TOL = 2.0 ** -3

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_decoder_layer.argtypes = [ctypes.c_void_p] * 25 + [ctypes.c_int] * 7 + [ctypes.c_float] * 3
lib.qwen3_decoder_layer.restype = ctypes.c_int


def run_case(module_args, weights, inputs):
    """Move tensors to the GPU, allocate the scratch buffers, call the CUDA implementation."""
    hidden = module_args["hidden_size"]
    inter = module_args["intermediate_size"]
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
    normed = torch.empty_like(x)
    sublayer = torch.empty_like(x)
    h1 = torch.empty_like(x)
    q = torch.empty(tokens, q_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    q_tmp = torch.empty_like(q)
    attn = torch.empty_like(q)
    k = torch.empty(tokens, kv_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    k_tmp = torch.empty_like(k)
    v = torch.empty_like(k)
    mlp_h = torch.empty(tokens, inter, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)
    err = lib.qwen3_decoder_layer(x.data_ptr(), w["input_layernorm.weight"].data_ptr(),
                                  w["post_attention_layernorm.weight"].data_ptr(),
                                  w["self_attn.q_proj.weight"].data_ptr(), w["self_attn.k_proj.weight"].data_ptr(),
                                  w["self_attn.v_proj.weight"].data_ptr(), w["self_attn.o_proj.weight"].data_ptr(),
                                  w["self_attn.q_norm.weight"].data_ptr(), w["self_attn.k_norm.weight"].data_ptr(),
                                  w["mlp.gate_proj.weight"].data_ptr(), w["mlp.up_proj.weight"].data_ptr(),
                                  w["mlp.down_proj.weight"].data_ptr(),
                                  positions.data_ptr(), mask.data_ptr(),
                                  normed.data_ptr(), sublayer.data_ptr(), h1.data_ptr(),
                                  q.data_ptr(), k.data_ptr(), v.data_ptr(), q_tmp.data_ptr(), k_tmp.data_ptr(),
                                  attn.data_ptr(), mlp_h.data_ptr(), out.data_ptr(),
                                  batch, seq_len, hidden, inter, q_heads, kv_heads, head_dim, eps, theta, scale)
    assert err == 0, f"CUDA error {err}"
    return {"0": out.cpu()}


sys.exit(0 if run_tests(sys.argv[1], "Qwen3DecoderLayer", run_case, TOL) else 1)
