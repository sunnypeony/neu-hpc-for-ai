// Qwen3ForCausalLM forward (Qwen3Model followed by lm_head): the embedding kernel and the whole-model call sequence, in
// the order of HF Qwen3Model.forward and Qwen3ForCausalLM.forward:
//   x = embed_tokens(input_ids);  x = layer_i(x) for each decoder layer;  logits = lm_head(norm(x))
// Shared by qwen3_model.cu and qwen3_generate.cu. The decoder layers reuse decoder_layer.cuh, the final norm rmsnorm.cuh
// and lm_head linear.cuh. All tensors are bf16 row-major except input_ids, positions, mask: (batch, seq_len) int64.
// logits: (batch, seq_len, vocab), for every position (HF logits_to_keep = 0).
#pragma once
#include "decoder_layer.cuh"

constexpr int EMBED_BD = 256;  // columns per block

// out[t, :] = w[ids[t], :]. w: (vocab, hidden), out: (tokens, hidden). The view's block shape is (1, EMBED_BD), so block
// index (id, db) covers row id, columns db * EMBED_BD onward (partition view mapping). A copy; no rounding.
// Grid: (tokens, ceil(hidden / EMBED_BD)).
__tile_global__ void embedding_kernel(const long long* __restrict__ ids, const bf16* __restrict__ w, bf16* __restrict__ out,
                                      int tokens, int vocab, int hidden) {
    w = ct::assume_aligned(w, 16_ic);
    out = ct::assume_aligned(out, 16_ic);
    auto w_view = ct::partition_view{ct::tensor_span{w, ct::extents{vocab, hidden}}, ct::shape<1, EMBED_BD>{}};
    auto out_view = ct::partition_view{ct::tensor_span{out, ct::extents{tokens, hidden}}, ct::shape<1, EMBED_BD>{}};
    int t = ct::bid().x;
    int db = ct::bid().y;
    int id = ids[t];
    out_view.store_masked(w_view.load_masked(id, db), t, db);
}

inline void launch_embedding(const long long* ids, const bf16* w, bf16* out, int tokens, int vocab, int hidden) {
    dim3 grid(tokens, (hidden + EMBED_BD - 1) / EMBED_BD);
    embedding_kernel<<<grid, 1>>>(ids, w, out, tokens, vocab, hidden);
}

// Whether layer i's MLP is the sparse MoE block (moe.cuh Moe; false for a dense model).
inline bool is_moe_layer(const Moe& moe, int i) {
    return moe.layer_is_moe && moe.layer_is_moe[i];
}

// The Moe of layer i (its layer index for router_record).
inline Moe moe_at(Moe moe, int i) {
    moe.layer = i;
    return moe;
}

// Per-layer weights are host arrays of num_layers device pointers, one array per weight kind. An MoE layer (is_moe_layer)
// reads its router, experts gate_up and experts down weights from the gate_w, up_w and down_w arrays.
// With tie_word_embeddings the caller passes embed_w as lm_head_w.
// Caller-allocated scratch buffers:
//   hidden_a, hidden_b: (batch, seq_len, hidden). The embedding writes hidden_a; the layers alternate between the two, each
//   reading one and writing the other, so after an odd number of layers the result is in hidden_b.
//   normed, sublayer, h1, q, k, v, q_tmp, k_tmp, attn, mlp_h: the decoder layer's buffers (decoder_layer.cuh), reused by
//   every layer; normed then holds the final norm output.
inline void launch_qwen3_model(const void* input_ids, const void* positions, const void* mask, const void* embed_w,
                               const void* const* input_norm_w, const void* const* post_norm_w,
                               const void* const* q_w, const void* const* k_w, const void* const* v_w, const void* const* o_w,
                               const void* const* q_norm_w, const void* const* k_norm_w,
                               const void* const* gate_w, const void* const* up_w, const void* const* down_w,
                               const void* norm_w, const void* lm_head_w,
                               void* hidden_a, void* hidden_b, void* normed, void* sublayer, void* h1,
                               void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* mlp_h, void* logits,
                               int batch, int seq_len, int hidden, int inter, int q_heads, int kv_heads, int head_dim,
                               int vocab, int num_layers, float eps, Rope rope, float scale, const Moe& moe = Moe{}) {
    int tokens = batch * seq_len;
    bf16* x = (bf16*)hidden_a;
    bf16* y = (bf16*)hidden_b;
    launch_embedding((const long long*)input_ids, (const bf16*)embed_w, x, tokens, vocab, hidden);
    for (int i = 0; i < num_layers; i++) {
        launch_qwen3_decoder_layer(x, (const bf16*)input_norm_w[i], (const bf16*)post_norm_w[i],
                                   (const bf16*)q_w[i], (const bf16*)k_w[i], (const bf16*)v_w[i], (const bf16*)o_w[i],
                                   (const bf16*)q_norm_w[i], (const bf16*)k_norm_w[i],
                                   (const bf16*)gate_w[i], (const bf16*)up_w[i], (const bf16*)down_w[i],
                                   (const long long*)positions, (const long long*)mask,
                                   (bf16*)normed, (bf16*)sublayer, (bf16*)h1,
                                   (bf16*)q, (bf16*)k, (bf16*)v, (bf16*)q_tmp, (bf16*)k_tmp, (bf16*)attn, (bf16*)mlp_h, y,
                                   batch, seq_len, hidden, inter, q_heads, kv_heads, head_dim, eps, rope, scale,
                                   is_moe_layer(moe, i), moe_at(moe, i));
        bf16* done = y;
        y = x;
        x = done;
    }
    launch_rmsnorm(x, (const bf16*)norm_w, (bf16*)normed, tokens, hidden, eps);
    launch_linear((const bf16*)normed, (const bf16*)lm_head_w, (bf16*)logits, tokens, vocab, hidden);
}

// out[b, :] = x[b, q_len - 1, :]. x: (batch, q_len, hidden), out: (batch, hidden). A copy; no rounding.
// Grid: (batch, ceil(hidden / EMBED_BD)).
__tile_global__ void last_token_kernel(const bf16* __restrict__ x, bf16* __restrict__ out, int batch, int q_len, int hidden) {
    x = ct::assume_aligned(x, 16_ic);
    out = ct::assume_aligned(out, 16_ic);
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{batch, q_len, hidden}}, ct::shape<1, 1, EMBED_BD>{}};
    auto out_view = ct::partition_view{ct::tensor_span{out, ct::extents{batch, hidden}}, ct::shape<1, EMBED_BD>{}};
    int b = ct::bid().x;
    int db = ct::bid().y;
    out_view.store_masked(ct::reshape<ct::shape<1, EMBED_BD>>(x_view.load_masked(b, q_len - 1, db)), b, db);
}

inline void launch_last_token(const bf16* x, bf16* out, int batch, int q_len, int hidden) {
    dim3 grid(batch, (hidden + EMBED_BD - 1) / EMBED_BD);
    last_token_kernel<<<grid, 1>>>(x, out, batch, q_len, hidden);
}

// One step for the q_len new tokens of every row, logits of the last position only: embedding, layer(i, x, y) for every
// layer (reads x, writes y), then the last row of every sequence -> final norm -> lm_head. Shared by the KV layouts.
// input_ids: (batch, q_len) int64; logits: (batch, vocab); sublayer also holds the gathered last rows.
template <class Layer>
inline void launch_model_last_with(const void* input_ids, const void* embed_w, const void* norm_w, const void* lm_head_w,
                                   void* hidden_a, void* hidden_b, void* normed, void* sublayer, void* logits,
                                   int batch, int q_len, int hidden, int vocab, int num_layers, float eps, Layer layer) {
    bf16* x = (bf16*)hidden_a;
    bf16* y = (bf16*)hidden_b;
    launch_embedding((const long long*)input_ids, (const bf16*)embed_w, x, batch * q_len, vocab, hidden);
    for (int i = 0; i < num_layers; i++) {
        layer(i, x, y);
        bf16* done = y;
        y = x;
        x = done;
    }
    launch_last_token(x, (bf16*)sublayer, batch, q_len, hidden);
    launch_rmsnorm((const bf16*)sublayer, (const bf16*)norm_w, (bf16*)normed, batch, hidden, eps);
    launch_linear((const bf16*)normed, (const bf16*)lm_head_w, (bf16*)logits, batch, vocab, hidden);
}

// Qwen3ForCausalLM with a contiguous KV cache, one step for the q_len new tokens of every row: prefill (start = 0, q_len =
// the padded prompt length) or decode (start = the number of filled slots, q_len = 1). input_ids, positions: (batch, q_len)
// int64; mask: (batch, max_len) int64 over the cache slots; k_caches, v_caches: host arrays of num_layers device pointers,
// each (batch, kv_heads, max_len, head_dim). The layers write the new K/V to slots start .. start + q_len - 1.
// logits: (batch, vocab), for the last position of every row only (final norm and lm_head on those rows only).
// Scratch buffers as in launch_qwen3_model with seq_len = q_len.
inline void launch_qwen3_model_kv(const void* input_ids, const void* positions, const void* mask, const void* embed_w,
                                  const void* const* input_norm_w, const void* const* post_norm_w,
                                  const void* const* q_w, const void* const* k_w, const void* const* v_w, const void* const* o_w,
                                  const void* const* q_norm_w, const void* const* k_norm_w,
                                  const void* const* gate_w, const void* const* up_w, const void* const* down_w,
                                  const void* norm_w, const void* lm_head_w, void* const* k_caches, void* const* v_caches,
                                  void* hidden_a, void* hidden_b, void* normed, void* sublayer, void* h1,
                                  void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* mlp_h, void* logits,
                                  int batch, int q_len, int start, int max_len, int hidden, int inter, int q_heads, int kv_heads,
                                  int head_dim, int vocab, int num_layers, float eps, Rope rope, float scale,
                                  const Moe& moe = Moe{}) {
    launch_model_last_with(input_ids, embed_w, norm_w, lm_head_w, hidden_a, hidden_b, normed, sublayer, logits,
                           batch, q_len, hidden, vocab, num_layers, eps, [&](int i, bf16* x, bf16* y) {
        launch_qwen3_decoder_layer_kv(x, (const bf16*)input_norm_w[i], (const bf16*)post_norm_w[i],
                                      (const bf16*)q_w[i], (const bf16*)k_w[i], (const bf16*)v_w[i], (const bf16*)o_w[i],
                                      (const bf16*)q_norm_w[i], (const bf16*)k_norm_w[i],
                                      (const bf16*)gate_w[i], (const bf16*)up_w[i], (const bf16*)down_w[i],
                                      (const long long*)positions, (const long long*)mask, (bf16*)k_caches[i], (bf16*)v_caches[i],
                                      (bf16*)normed, (bf16*)sublayer, (bf16*)h1,
                                      (bf16*)q, (bf16*)k, (bf16*)v, (bf16*)q_tmp, (bf16*)k_tmp, (bf16*)attn, (bf16*)mlp_h, y,
                                      batch, q_len, start, max_len, hidden, inter, q_heads, kv_heads, head_dim, eps, rope, scale,
                                      is_moe_layer(moe, i), moe_at(moe, i));
    });
}

// Qwen3ForCausalLM with a paged KV cache, one step: prefill (q_len = the padded prompt length, q_mask the prompt mask) or
// decode (q_len = 1, q_mask all 1). input_ids, positions, q_mask: (batch, q_len) int64; block_table: (batch, max_blocks)
// int32; seq_lens: (batch,) int32, tokens stored per row after this step; k_pools, v_pools: host arrays of num_layers device
// pointers, each (num_blocks, kv_heads, KV_BLOCK, head_dim). logits: (batch, vocab) of the last position of every row.
// o_part, lse: the decode partials of launch_qwen3_attention_paged, shared by the layers.
inline void launch_qwen3_model_paged(const void* input_ids, const void* positions, const void* q_mask, const void* block_table,
                                     const void* seq_lens, const void* embed_w,
                                     const void* const* input_norm_w, const void* const* post_norm_w,
                                     const void* const* q_w, const void* const* k_w, const void* const* v_w, const void* const* o_w,
                                     const void* const* q_norm_w, const void* const* k_norm_w,
                                     const void* const* gate_w, const void* const* up_w, const void* const* down_w,
                                     const void* norm_w, const void* lm_head_w, void* const* k_pools, void* const* v_pools,
                                     void* hidden_a, void* hidden_b, void* normed, void* sublayer, void* h1,
                                     void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* mlp_h, void* logits,
                                     void* o_part, void* lse,
                                     int batch, int q_len, int num_blocks, int max_blocks, int hidden, int inter, int q_heads,
                                     int kv_heads, int head_dim, int vocab, int num_layers, float eps, Rope rope, float scale,
                                     const Moe& moe = Moe{}) {
    launch_model_last_with(input_ids, embed_w, norm_w, lm_head_w, hidden_a, hidden_b, normed, sublayer, logits,
                           batch, q_len, hidden, vocab, num_layers, eps, [&](int i, bf16* x, bf16* y) {
        launch_qwen3_decoder_layer_paged(x, (const bf16*)input_norm_w[i], (const bf16*)post_norm_w[i],
                                         (const bf16*)q_w[i], (const bf16*)k_w[i], (const bf16*)v_w[i], (const bf16*)o_w[i],
                                         (const bf16*)q_norm_w[i], (const bf16*)k_norm_w[i],
                                         (const bf16*)gate_w[i], (const bf16*)up_w[i], (const bf16*)down_w[i],
                                         (const long long*)positions, (const long long*)q_mask, (const int*)block_table,
                                         (const int*)seq_lens, (bf16*)k_pools[i], (bf16*)v_pools[i],
                                         (bf16*)normed, (bf16*)sublayer, (bf16*)h1,
                                         (bf16*)q, (bf16*)k, (bf16*)v, (bf16*)q_tmp, (bf16*)k_tmp, (bf16*)attn, (bf16*)mlp_h, y,
                                         (float*)o_part, (float*)lse, batch, q_len, num_blocks, max_blocks, hidden, inter, q_heads, kv_heads, head_dim,
                                         eps, rope, scale, is_moe_layer(moe, i), moe_at(moe, i));
    });
}
