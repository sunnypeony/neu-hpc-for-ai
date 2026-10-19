"""ctypes binding of qwen3_model.cu, shared by run_model.py and server.py: load the library and call the forward with
weights given by HF state_dict name."""
import ctypes

import torch


def load(path):
    """Load libqwen3_model.so and declare the argument types of qwen3_model."""
    lib = ctypes.CDLL(path)
    lib.qwen3_model.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.POINTER(ctypes.c_void_p)] * 11 + [ctypes.c_void_p] * 15
                                + [ctypes.c_int] * 9 + [ctypes.c_float] * 3)
    lib.qwen3_model.restype = ctypes.c_int
    return lib


def layer_pointers(w, name, num_layers):
    """Host array of the device pointers of weight model.layers.<i>.<name>.weight, one per layer."""
    pointers = [w[f"model.layers.{i}.{name}.weight"].data_ptr() for i in range(num_layers)]
    return (ctypes.c_void_p * num_layers)(*pointers)


def forward(lib, args, w, input_ids, positions, mask):
    """Qwen3ForCausalLM forward. args: the config scalars (module_arg / config.json names); w: GPU bf16 weights by state_dict
    name; input_ids, positions, mask: (batch, seq_len) int64 on the GPU. Allocates the scratch buffers for this (batch,
    seq_len) and returns the bf16 logits (batch, seq_len, vocab) on the GPU."""
    hidden = args["hidden_size"]
    inter = args["intermediate_size"]
    q_heads = args["num_attention_heads"]
    kv_heads = args["num_key_value_heads"]
    head_dim = args["head_dim"]
    vocab = args["vocab_size"]
    num_layers = args["num_hidden_layers"]
    eps = args["rms_norm_eps"]
    theta = args["rope_theta"]
    scale = head_dim ** -0.5  # Qwen3Attention.scaling
    embed_w = w["model.embed_tokens.weight"]
    # With tie_word_embeddings, lm_head uses the embedding weight (one tensor in HF).
    lm_head_w = embed_w if args["tie_word_embeddings"] else w["lm_head.weight"]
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
    return logits
