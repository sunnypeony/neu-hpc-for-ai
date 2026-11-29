"""ctypes binding of qwen3_model.cu, shared by run_model.py and server.py: load the library and call the forward with
weights given by HF state_dict name."""
import ctypes
import math

import torch


def load(path):
    """Load libqwen3_model.so and declare the argument types of qwen3_model."""
    lib = ctypes.CDLL(path)
    lib.qwen3_model.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.POINTER(ctypes.c_void_p)] * 11 + [ctypes.c_void_p] * 15
                                + [ctypes.c_int] * 9 + [ctypes.c_float] * 3 + [ctypes.c_void_p, ctypes.c_float])
    lib.qwen3_model.restype = ctypes.c_int
    lib.qwen3_model_kv.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.POINTER(ctypes.c_void_p)] * 11 + [ctypes.c_void_p] * 2
                                   + [ctypes.POINTER(ctypes.c_void_p)] * 2 + [ctypes.c_void_p] * 13 + [ctypes.c_int] * 11
                                   + [ctypes.c_float] * 3 + [ctypes.c_void_p, ctypes.c_float])
    lib.qwen3_model_kv.restype = ctypes.c_int
    lib.qwen3_model_paged.argtypes = ([ctypes.c_void_p] * 6 + [ctypes.POINTER(ctypes.c_void_p)] * 11 + [ctypes.c_void_p] * 2
                                      + [ctypes.POINTER(ctypes.c_void_p)] * 2 + [ctypes.c_void_p] * 15 + [ctypes.c_int] * 11
                                      + [ctypes.c_float] * 3 + [ctypes.c_void_p, ctypes.c_float])
    lib.qwen3_model_paged.restype = ctypes.c_int
    return lib


def yarn(head_dim, rope_scaling):
    """YaRN inv_freq (head_dim / 2 fp32 values on the GPU) and attention scaling, with the operations and dtypes of HF
    transformers 5.20.1 _compute_yarn_parameters (no attention_factor / mscale given).
    rope_scaling: {"rope_type": "yarn", "factor", "original_max_position_embeddings", "rope_theta"}, optionally
    "beta_fast" / "beta_slow" / "truncate" (HF's defaults 32 / 1 / True)."""
    base = rope_scaling["rope_theta"]
    factor = rope_scaling["factor"]
    original = rope_scaling["original_max_position_embeddings"]
    beta_fast = rope_scaling.get("beta_fast", 32)
    beta_slow = rope_scaling.get("beta_slow", 1)
    truncate = rope_scaling.get("truncate", True)
    attention_scaling = 0.1 * math.log(factor) + 1.0

    def correction_dim(rotations):
        return (head_dim * math.log(original / (rotations * 2 * math.pi))) / (2 * math.log(base))

    low = correction_dim(beta_fast)
    high = correction_dim(beta_slow)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    low = max(low, 0)
    high = min(high, head_dim - 1)
    pos_freqs = base ** (torch.arange(0, head_dim, 2).to(dtype=torch.float) / head_dim)
    extrapolation = 1.0 / pos_freqs
    interpolation = 1.0 / (factor * pos_freqs)
    ramp = torch.clamp((torch.arange(head_dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    extrapolation_factor = 1 - ramp
    inv_freq = interpolation * (1 - extrapolation_factor) + extrapolation * extrapolation_factor
    return inv_freq.cuda(), attention_scaling


def rope_args(args):
    """The trailing rope arguments of the qwen3_model* entry points: the inv_freq pointer (None = plain RoPE) and the
    attention scaling, from args["rope"] = (inv_freq, scaling) when set (model_lib.yarn), else plain RoPE."""
    inv_freq, scaling = args.get("rope", (None, 1.0))
    return [inv_freq.data_ptr() if inv_freq is not None else None, scaling]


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
                          batch, seq_len, hidden, inter, q_heads, kv_heads, head_dim, vocab, num_layers, eps, theta, scale,
                          *rope_args(args))
    assert err == 0, f"CUDA error {err}"
    return logits


def kv_cache(args, batch, max_len):
    """The KV cache of a batch: per layer one K and one V (batch, kv_heads, max_len, head_dim) bf16 on the GPU."""
    shape = (batch, args["num_key_value_heads"], max_len, args["head_dim"])
    k = [torch.zeros(shape, dtype=torch.bfloat16, device="cuda") for _ in range(args["num_hidden_layers"])]
    v = [torch.zeros(shape, dtype=torch.bfloat16, device="cuda") for _ in range(args["num_hidden_layers"])]
    return k, v


def layer_weights(w, num_layers):
    """The 11 host arrays of per-layer weight pointers, in the order of the qwen3_model* entry points."""
    names = ["input_layernorm", "post_attention_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
             "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    return [layer_pointers(w, name, num_layers) for name in names]


def step_buffers(args, batch, q_len):
    """Scratch buffers of one step of q_len new tokens per row (hidden_a, hidden_b, normed, sublayer, h1, q, k, v, q_tmp,
    k_tmp, attn, mlp_h) and the logits (batch, vocab) of the last position, in the order of the qwen3_model_kv /
    qwen3_model_paged entry points."""
    hidden_a = torch.empty(batch, q_len, args["hidden_size"], dtype=torch.bfloat16, device="cuda")
    q = torch.empty(batch * q_len, args["num_attention_heads"] * args["head_dim"], dtype=torch.bfloat16, device="cuda")
    k = torch.empty(batch * q_len, args["num_key_value_heads"] * args["head_dim"], dtype=torch.bfloat16, device="cuda")
    mlp_h = torch.empty(batch * q_len, args["intermediate_size"], dtype=torch.bfloat16, device="cuda")
    logits = torch.empty(batch, args["vocab_size"], dtype=torch.bfloat16, device="cuda")
    return [hidden_a] + [torch.empty_like(hidden_a) for _ in range(4)] + [q, k, torch.empty_like(k), torch.empty_like(q),
                                                                          torch.empty_like(k), torch.empty_like(q), mlp_h, logits]


# kernels/attention.cuh DECODE_MAX_SPLITS: the most KV splits of a decode attention.
DECODE_MAX_SPLITS = 64


def decode_buffers(args, batch):
    """Scratch of the split-KV decode attention (launch_paged_decode), shared by the layers: the partial outputs o_part
    (batch, DECODE_MAX_SPLITS, q_heads, head_dim) and their log-sum-exp lse (batch, DECODE_MAX_SPLITS, q_heads), fp32."""
    o_part = torch.empty(batch, DECODE_MAX_SPLITS, args["num_attention_heads"], args["head_dim"], device="cuda")
    lse = torch.empty(batch, DECODE_MAX_SPLITS, args["num_attention_heads"], device="cuda")
    return [o_part, lse]


def model_scalars(args):
    """hidden, inter, q_heads, kv_heads, head_dim, vocab, num_layers, eps, theta, scale, rope inv_freq, rope scaling (the
    trailing arguments)."""
    head_dim = args["head_dim"]
    return [args["hidden_size"], args["intermediate_size"], args["num_attention_heads"], args["num_key_value_heads"], head_dim,
            args["vocab_size"], args["num_hidden_layers"], args["rms_norm_eps"], args["rope_theta"], head_dim ** -0.5,
            *rope_args(args)]


def head_weights(args, w):
    """embed_tokens, model.norm and lm_head (embed_tokens when tied) weight pointers."""
    embed_w = w["model.embed_tokens.weight"]
    lm_head_w = embed_w if args["tie_word_embeddings"] else w["lm_head.weight"]
    return embed_w.data_ptr(), w["model.norm.weight"].data_ptr(), lm_head_w.data_ptr()


def pointers(tensors):
    """Host array of the device pointers of a list of tensors (one per layer)."""
    return (ctypes.c_void_p * len(tensors))(*[t.data_ptr() for t in tensors])


def forward_kv(lib, args, w, k_caches, v_caches, input_ids, positions, mask, start):
    """One step of Qwen3ForCausalLM with a KV cache (qwen3_model_kv): the q_len new tokens of every row, input_ids and
    positions (batch, q_len) int64 on the GPU, are written to cache slots start .. start + q_len - 1 and attend to slots
    0 .. start + q_len - 1 under mask (batch, max_len) int64 on the GPU. Returns the bf16 logits (batch, vocab) of the last
    position of every row on the GPU."""
    batch, q_len = input_ids.shape
    embed_w, norm_w, lm_head_w = head_weights(args, w)
    buffers = step_buffers(args, batch, q_len)
    scalars = model_scalars(args)
    err = lib.qwen3_model_kv(input_ids.data_ptr(), positions.data_ptr(), mask.data_ptr(), embed_w,
                             *layer_weights(w, args["num_hidden_layers"]), norm_w, lm_head_w,
                             pointers(k_caches), pointers(v_caches), *[t.data_ptr() for t in buffers],
                             batch, q_len, start, mask.shape[1], *scalars)
    assert err == 0, f"CUDA error {err}"
    return buffers[-1]


def kv_pool(args, num_blocks, block_size):
    """The paged KV cache: per layer one K and one V block pool (num_blocks, kv_heads, block_size, head_dim) bf16 on the
    GPU, views of one allocation (num_layers, 2, num_blocks, ...)."""
    pool = torch.zeros(args["num_hidden_layers"], 2, num_blocks, args["num_key_value_heads"], block_size, args["head_dim"],
                       dtype=torch.bfloat16, device="cuda")
    return list(pool[:, 0]), list(pool[:, 1])


def forward_paged(lib, args, w, k_pools, v_pools, input_ids, positions, q_mask, block_table, seq_lens):
    """One step of Qwen3ForCausalLM with a paged KV cache (qwen3_model_paged): the valid (q_mask) new tokens of every row,
    input_ids, positions, q_mask (batch, q_len) int64 on the GPU, are written to the row's blocks (block_table (batch,
    max_blocks) int32) at logical slot = position, then attend to the row's first seq_lens (batch,) int32 slots. Returns
    the bf16 logits (batch, vocab) of the last position of every row on the GPU. Decode steps (q_len 1) also allocate
    the split-KV scratch (decode_buffers)."""
    batch, q_len = input_ids.shape
    embed_w, norm_w, lm_head_w = head_weights(args, w)
    buffers = step_buffers(args, batch, q_len)
    # The decode partials; prefill (q_len > 1) does not use them.
    partials = decode_buffers(args, batch) if q_len == 1 else [None, None]
    scalars = model_scalars(args)
    err = lib.qwen3_model_paged(input_ids.data_ptr(), positions.data_ptr(), q_mask.data_ptr(), block_table.data_ptr(),
                                seq_lens.data_ptr(), embed_w, *layer_weights(w, args["num_hidden_layers"]), norm_w, lm_head_w,
                                pointers(k_pools), pointers(v_pools), *[t.data_ptr() for t in buffers],
                                *[t.data_ptr() if t is not None else None for t in partials],
                                batch, q_len, k_pools[0].shape[0], block_table.shape[1], *scalars)
    assert err == 0, f"CUDA error {err}"
    return buffers[-1]
