"""Run the CUDA Tile Qwen3ForCausalLM forward on every Qwen3ForCausalLM test case in the database and compare the logits
with the stored ones.

Usage: python run_model.py model_test.db libqwen3_model.so
"""
import ctypes
import sys

import torch

from runner import run_tests

# Tolerance policy: |actual - expected| <= TOL * (|expected| + mean(|expected|)) over valid rows; pad rows are not
# compared but must be finite (runner.py).
# Three decoder layers, the final norm and lm_head, with the bf16 roundings between kernels. CPU replay of the CUDA
# numerics over all cases, worst ratios: replay vs HF 2^-3.10 (small configuration, 2x200 case); HF vs unrounded fp32
# 2^-3.33 and replay vs fp32 2^-3.82, so the replay is no further from fp32 than HF is. 2^-3 would leave only 1.08x
# margin; TOL = 2^-2 leaves about 2.2x. The wrong-implementation checks (every layer with layer 0's weights, no final
# norm) give a smallest ratio of 11.9x TOL.
TOL = 2.0 ** -2

lib = ctypes.CDLL(sys.argv[2])
lib.qwen3_model.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.POINTER(ctypes.c_void_p)] * 11 + [ctypes.c_void_p] * 15
                            + [ctypes.c_int] * 9 + [ctypes.c_float] * 3)
lib.qwen3_model.restype = ctypes.c_int


def layer_pointers(w, name, num_layers):
    """Host array of the device pointers of weight model.layers.<i>.<name>.weight, one per layer."""
    pointers = [w[f"model.layers.{i}.{name}.weight"].data_ptr() for i in range(num_layers)]
    return (ctypes.c_void_p * num_layers)(*pointers)


def run_case(module_args, weights, inputs):
    """Move tensors to the GPU, allocate the scratch buffers, call the CUDA implementation."""
    hidden = module_args["hidden_size"]
    inter = module_args["intermediate_size"]
    q_heads = module_args["num_attention_heads"]
    kv_heads = module_args["num_key_value_heads"]
    head_dim = module_args["head_dim"]
    vocab = module_args["vocab_size"]
    num_layers = module_args["num_hidden_layers"]
    eps = module_args["rms_norm_eps"]
    theta = module_args["rope_theta"]
    scale = head_dim ** -0.5  # Qwen3Attention.scaling
    w = {name: t.cuda() for name, t in weights.items()}
    embed_w = w["model.embed_tokens.weight"]
    # With tie_word_embeddings, lm_head uses the embedding weight (one tensor in HF, stored once).
    lm_head_w = embed_w if module_args["tie_word_embeddings"] else w["lm_head.weight"]
    input_ids = inputs["input_ids"].cuda()
    positions = inputs["position_ids"].cuda()
    mask = inputs["attention_mask"].cuda()
    batch, seq_len = input_ids.shape
    tokens = batch * seq_len
    hidden_a = torch.empty(batch, seq_len, hidden, dtype=torch.bfloat16, device="cuda")
    hidden_b = torch.empty_like(hidden_a)
    normed = torch.empty_like(hidden_a)
    sublayer = torch.empty_like(hidden_a)
    h1 = torch.empty_like(hidden_a)
    q = torch.empty(tokens, q_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    q_tmp = torch.empty_like(q)
    attn = torch.empty_like(q)
    k = torch.empty(tokens, kv_heads * head_dim, dtype=torch.bfloat16, device="cuda")
    k_tmp = torch.empty_like(k)
    v = torch.empty_like(k)
    mlp_h = torch.empty(tokens, inter, dtype=torch.bfloat16, device="cuda")
    logits = torch.empty(batch, seq_len, vocab, dtype=torch.bfloat16, device="cuda")
    err = lib.qwen3_model(input_ids.data_ptr(), positions.data_ptr(), mask.data_ptr(), embed_w.data_ptr(),
                          layer_pointers(w, "input_layernorm", num_layers),
                          layer_pointers(w, "post_attention_layernorm", num_layers),
                          layer_pointers(w, "self_attn.q_proj", num_layers), layer_pointers(w, "self_attn.k_proj", num_layers),
                          layer_pointers(w, "self_attn.v_proj", num_layers), layer_pointers(w, "self_attn.o_proj", num_layers),
                          layer_pointers(w, "self_attn.q_norm", num_layers), layer_pointers(w, "self_attn.k_norm", num_layers),
                          layer_pointers(w, "mlp.gate_proj", num_layers), layer_pointers(w, "mlp.up_proj", num_layers),
                          layer_pointers(w, "mlp.down_proj", num_layers),
                          w["model.norm.weight"].data_ptr(), lm_head_w.data_ptr(),
                          hidden_a.data_ptr(), hidden_b.data_ptr(), normed.data_ptr(), sublayer.data_ptr(), h1.data_ptr(),
                          q.data_ptr(), k.data_ptr(), v.data_ptr(), q_tmp.data_ptr(), k_tmp.data_ptr(), attn.data_ptr(),
                          mlp_h.data_ptr(), logits.data_ptr(),
                          batch, seq_len, hidden, inter, q_heads, kv_heads, head_dim, vocab, num_layers, eps, theta, scale)
    assert err == 0, f"CUDA error {err}"
    return {"logits": logits.cpu()}


sys.exit(0 if run_tests(sys.argv[1], "Qwen3ForCausalLM", run_case, TOL) else 1)
