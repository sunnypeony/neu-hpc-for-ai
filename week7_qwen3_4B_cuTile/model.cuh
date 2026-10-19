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

// Per-layer weights are host arrays of num_layers device pointers, one array per weight kind.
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
                               int vocab, int num_layers, float eps, float theta, float scale) {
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
                                   batch, seq_len, hidden, inter, q_heads, kv_heads, head_dim, eps, theta, scale);
        bf16* done = y;
        y = x;
        x = done;
    }
    launch_rmsnorm(x, (const bf16*)norm_w, (bf16*)normed, tokens, hidden, eps);
    launch_linear((const bf16*)normed, (const bf16*)lm_head_w, (bf16*)logits, tokens, vocab, hidden);
}
