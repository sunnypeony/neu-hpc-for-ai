"""Run the CUDA Tile Qwen3DecoderLayer on every Qwen3DecoderLayer test case in the database and compare with the stored outputs.

Usage (from final/): python -m tests.run_decoder_layer build/decoder_layer_test.db build/libqwen3_decoder_layer.so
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
# Qwen3MoeDecoderLayer (final Stage 6): TOL_MOE, derivation in PROGRESS.md (Stage 6 output).
TOL_MOE = 2.0 ** -3

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_decoder_layer.argtypes = ([ctypes.c_void_p] * 25 + [ctypes.c_int] * 7 + [ctypes.c_float] * 3 + [ctypes.c_int] * 5
                                    + [ctypes.c_void_p] * 2)
lib.qwen3_decoder_layer.restype = ctypes.c_int
lib.qwen3_moe_ws_i32.argtypes = [ctypes.c_int] * 3
lib.qwen3_moe_ws_i32.restype = ctypes.c_longlong
lib.qwen3_moe_ws_bf16.argtypes = [ctypes.c_int] * 5
lib.qwen3_moe_ws_bf16.restype = ctypes.c_longlong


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
    # Qwen3MoeDecoderLayer: the router and stacked expert weights in the places of gate_proj, up_proj, down_proj.
    moe = "num_experts" in module_args
    if moe:
        experts = module_args["num_experts"]
        top_k = module_args["num_experts_per_tok"]
        moe_inter = module_args["moe_intermediate_size"]
        mlp_w = [w["mlp.gate.weight"], w["mlp.experts.gate_up_proj"], w["mlp.experts.down_proj"]]
        ws_i32 = torch.empty(lib.qwen3_moe_ws_i32(tokens, experts, top_k), dtype=torch.int32, device="cuda")
        ws_bf16 = torch.empty(lib.qwen3_moe_ws_bf16(tokens, experts, top_k, hidden, moe_inter), dtype=torch.bfloat16,
                              device="cuda")
        moe_args = [1, experts, top_k, moe_inter, int(module_args["norm_topk_prob"]), ws_i32.data_ptr(), ws_bf16.data_ptr()]
    else:
        mlp_w = [w["mlp.gate_proj.weight"], w["mlp.up_proj.weight"], w["mlp.down_proj.weight"]]
        moe_args = [0, 0, 0, 0, 0, None, None]
    err = lib.qwen3_decoder_layer(x.data_ptr(), w["input_layernorm.weight"].data_ptr(),
                                  w["post_attention_layernorm.weight"].data_ptr(),
                                  w["self_attn.q_proj.weight"].data_ptr(), w["self_attn.k_proj.weight"].data_ptr(),
                                  w["self_attn.v_proj.weight"].data_ptr(), w["self_attn.o_proj.weight"].data_ptr(),
                                  w["self_attn.q_norm.weight"].data_ptr(), w["self_attn.k_norm.weight"].data_ptr(),
                                  *[t.data_ptr() for t in mlp_w],
                                  positions.data_ptr(), mask.data_ptr(),
                                  normed.data_ptr(), sublayer.data_ptr(), h1.data_ptr(),
                                  q.data_ptr(), k.data_ptr(), v.data_ptr(), q_tmp.data_ptr(), k_tmp.data_ptr(),
                                  attn.data_ptr(), mlp_h.data_ptr(), out.data_ptr(),
                                  batch, seq_len, hidden, inter, q_heads, kv_heads, head_dim, eps, theta, scale, *moe_args)
    assert err == 0, f"CUDA error {err}"
    return {"0": out.cpu()}


dense_ok = run_tests(sys.argv[1], "Qwen3DecoderLayer", run_case, TOL)
moe_ok = run_tests(sys.argv[1], "Qwen3MoeDecoderLayer", run_case, TOL_MOE)
sys.exit(0 if dense_ok and moe_ok else 1)
