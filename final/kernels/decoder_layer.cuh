// Qwen3DecoderLayer: the residual add kernel and the whole-layer call sequence, in the order of HF Qwen3DecoderLayer.forward:
//   h1  = x + self_attn(input_layernorm(x))
//   out = h1 + mlp(post_attention_layernorm(h1))
// Shared by qwen3_decoder_layer.cu and qwen3_model.cu. The norms reuse rmsnorm.cuh, the attention path attention.cuh and
// the MLP mlp.cuh. All tensors are bf16 row-major; x, out: (batch, seq_len, hidden); positions, mask: (batch, seq_len) int64.
#pragma once
#include "attention.cuh"
#include "mlp.cuh"
#include "moe.cuh"

constexpr int ADD_BN = 1024;  // elements per block

// y = a + b over n elements, summed in fp32 and rounded to bf16 once (HF adds two bf16 tensors, which rounds the same way).
// Grid: ceil(n / ADD_BN).
__tile_global__ void add_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ y, int n) {
    a = ct::assume_aligned(a, 16_ic);
    b = ct::assume_aligned(b, 16_ic);
    y = ct::assume_aligned(y, 16_ic);
    auto a_view = ct::partition_view{ct::tensor_span{a, ct::extents{n}}, ct::shape<ADD_BN>{}};
    auto b_view = ct::partition_view{ct::tensor_span{b, ct::extents{n}}, ct::shape<ADD_BN>{}};
    auto y_view = ct::partition_view{ct::tensor_span{y, ct::extents{n}}, ct::shape<ADD_BN>{}};
    int i = ct::bid().x;
    auto sum = ct::element_cast<float>(a_view.load_masked(i)) + ct::element_cast<float>(b_view.load_masked(i));
    y_view.store_masked(ct::element_cast<bf16>(sum), i);
}

inline void launch_add(const bf16* a, const bf16* b, bf16* y, int n) {
    int grid = (n + ADD_BN - 1) / ADD_BN;
    add_kernel<<<grid, 1>>>(a, b, y, n);
}

// The layer around an attention call sequence: attention(normed, sublayer) reads the input_layernorm output and writes the
// attention output; the rest is the same for every KV layout. tokens = rows of x (batch * seq_len or batch * q_len).
// moe_layer (Qwen3MoeDecoderLayer, final Stage 6): the MLP is the sparse MoE block (moe.cuh launch_qwen3_moe) with
// gate_w = the router weight, up_w = the experts' gate_up and down_w = the experts' down; otherwise Qwen3MLP. With
// moe.ep_layer (expert parallelism, final Stage 9) the MoE layer is that call (moe_ep.cuh) instead.
template <class Attention>
inline void launch_decoder_layer_with(const bf16* x, const bf16* input_norm_w, const bf16* post_norm_w,
                                      const bf16* gate_w, const bf16* up_w, const bf16* down_w,
                                      bf16* normed, bf16* sublayer, bf16* h1, bf16* mlp_h, bf16* out,
                                      int tokens, int hidden, int inter, float eps, Attention attention,
                                      bool moe_layer, const Moe& moe) {
    launch_rmsnorm(x, input_norm_w, normed, tokens, hidden, eps);
    attention(normed, sublayer);
    launch_add(x, sublayer, h1, tokens * hidden);
    launch_rmsnorm(h1, post_norm_w, normed, tokens, hidden, eps);
    if (moe_layer && moe.ep_layer) {
        moe.ep_layer(normed, gate_w, up_w, down_w, sublayer, tokens, hidden, moe);
    } else if (moe_layer) {
        launch_qwen3_moe(normed, gate_w, up_w, down_w, sublayer, tokens, hidden, moe);
    } else {
        launch_qwen3_mlp(normed, gate_w, up_w, down_w, mlp_h, sublayer, tokens, hidden, inter);
    }
    launch_add(h1, sublayer, out, tokens * hidden);
}

// Caller-allocated scratch buffers:
//   normed, sublayer, h1: (batch, seq_len, hidden). normed holds input_layernorm and then post_attention_layernorm output;
//   sublayer holds the attention output and then the MLP output; h1 is the residual after attention.
//   q, q_tmp, attn: (batch, seq_len, q_heads * head_dim); k, k_tmp, v: (batch, seq_len, kv_heads * head_dim) (attention.cuh).
//   mlp_h: (batch, seq_len, inter) (mlp.cuh).
inline void launch_qwen3_decoder_layer(const bf16* x, const bf16* input_norm_w, const bf16* post_norm_w,
                                       const bf16* q_w, const bf16* k_w, const bf16* v_w, const bf16* o_w,
                                       const bf16* q_norm_w, const bf16* k_norm_w,
                                       const bf16* gate_w, const bf16* up_w, const bf16* down_w,
                                       const long long* positions, const long long* mask,
                                       bf16* normed, bf16* sublayer, bf16* h1,
                                       bf16* q, bf16* k, bf16* v, bf16* q_tmp, bf16* k_tmp, bf16* attn, bf16* mlp_h, bf16* out,
                                       int batch, int seq_len, int hidden, int inter, int q_heads, int kv_heads, int head_dim,
                                       float eps, Rope rope, float scale, bool moe_layer = false, const Moe& moe = Moe{}) {
    launch_decoder_layer_with(x, input_norm_w, post_norm_w, gate_w, up_w, down_w, normed, sublayer, h1, mlp_h, out,
                              batch * seq_len, hidden, inter, eps, [&](const bf16* in, bf16* attn_out) {
        launch_qwen3_attention(in, q_w, k_w, v_w, o_w, q_norm_w, k_norm_w, positions, mask, q, k, v, q_tmp, k_tmp, attn,
                               attn_out, batch, seq_len, hidden, q_heads, kv_heads, head_dim, eps, rope, scale);
    }, moe_layer, moe);
}

// Qwen3DecoderLayer with a contiguous KV cache (launch_qwen3_attention_kv): the same sequence for the q_len new tokens of
// each row; k_cache, v_cache: this layer's cache (batch, kv_heads, max_len, head_dim); mask: (batch, max_len); positions:
// (batch, q_len). Scratch buffers as in launch_qwen3_decoder_layer with seq_len = q_len.
inline void launch_qwen3_decoder_layer_kv(const bf16* x, const bf16* input_norm_w, const bf16* post_norm_w,
                                          const bf16* q_w, const bf16* k_w, const bf16* v_w, const bf16* o_w,
                                          const bf16* q_norm_w, const bf16* k_norm_w,
                                          const bf16* gate_w, const bf16* up_w, const bf16* down_w,
                                          const long long* positions, const long long* mask, bf16* k_cache, bf16* v_cache,
                                          bf16* normed, bf16* sublayer, bf16* h1,
                                          bf16* q, bf16* k, bf16* v, bf16* q_tmp, bf16* k_tmp, bf16* attn, bf16* mlp_h, bf16* out,
                                          int batch, int q_len, int start, int max_len, int hidden, int inter, int q_heads,
                                          int kv_heads, int head_dim, float eps, Rope rope, float scale,
                                          bool moe_layer = false, const Moe& moe = Moe{}) {
    launch_decoder_layer_with(x, input_norm_w, post_norm_w, gate_w, up_w, down_w, normed, sublayer, h1, mlp_h, out,
                              batch * q_len, hidden, inter, eps, [&](const bf16* in, bf16* attn_out) {
        launch_qwen3_attention_kv(in, q_w, k_w, v_w, o_w, q_norm_w, k_norm_w, positions, mask, k_cache, v_cache,
                                  q, k, v, q_tmp, k_tmp, attn, attn_out,
                                  batch, q_len, start, max_len, hidden, q_heads, kv_heads, head_dim, eps, rope, scale);
    }, moe_layer, moe);
}

// Qwen3DecoderLayer with a paged KV cache (launch_qwen3_attention_paged); k_pool, v_pool: this layer's pools;
// positions, q_mask: (batch, q_len). Scratch buffers as in launch_qwen3_decoder_layer with seq_len = q_len, and the decode
// partials o_part, lse (launch_qwen3_attention_paged).
inline void launch_qwen3_decoder_layer_paged(const bf16* x, const bf16* input_norm_w, const bf16* post_norm_w,
                                             const bf16* q_w, const bf16* k_w, const bf16* v_w, const bf16* o_w,
                                             const bf16* q_norm_w, const bf16* k_norm_w,
                                             const bf16* gate_w, const bf16* up_w, const bf16* down_w,
                                             const long long* positions, const long long* q_mask, const int* block_table,
                                             const int* seq_lens, bf16* k_pool, bf16* v_pool,
                                             bf16* normed, bf16* sublayer, bf16* h1,
                                             bf16* q, bf16* k, bf16* v, bf16* q_tmp, bf16* k_tmp, bf16* attn, bf16* mlp_h, bf16* out,
                                             float* o_part, float* lse, int batch, int q_len, int num_blocks, int max_blocks, int hidden, int inter,
                                             int q_heads, int kv_heads, int head_dim, float eps, Rope rope, float scale,
                                             bool moe_layer = false, const Moe& moe = Moe{}) {
    launch_decoder_layer_with(x, input_norm_w, post_norm_w, gate_w, up_w, down_w, normed, sublayer, h1, mlp_h, out,
                              batch * q_len, hidden, inter, eps, [&](const bf16* in, bf16* attn_out) {
        launch_qwen3_attention_paged(in, q_w, k_w, v_w, o_w, q_norm_w, k_norm_w, positions, q_mask, block_table, seq_lens,
                                     k_pool, v_pool, q, k, v, q_tmp, k_tmp, attn, attn_out, o_part, lse, batch, q_len,
                                     num_blocks, max_blocks, hidden, q_heads, kv_heads, head_dim, eps, rope, scale);
    }, moe_layer, moe);
}
