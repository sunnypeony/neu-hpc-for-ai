// Qwen3Attention in CUDA Tile C++, two entry points:
//   qwen3_attention_core: the fused attention alone (HF eager_attention_forward with dropout 0);
//   qwen3_attention: the whole module, q/k/v_proj -> q_norm/k_norm -> RoPE -> fused attention -> o_proj.
// The kernel and the call sequence are in attention.cuh (shared with qwen3_decoder_layer.cu).
#include "attention.cuh"

// Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_attention_core(const void* q, const void* k, const void* v, const void* mask, void* out,
                                    int batch, int seq_len, int q_heads, int kv_heads, int head_dim, float scale) {
    launch_attention((const bf16*)q, (const bf16*)k, (const bf16*)v, (const long long*)mask, (bf16*)out,
                     batch, seq_len, q_heads, kv_heads, head_dim, scale);
    return finish_launches();
}

// Buffers as in launch_qwen3_attention. Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_attention(const void* x, const void* q_w, const void* k_w, const void* v_w, const void* o_w,
                               const void* q_norm_w, const void* k_norm_w, const void* positions, const void* mask,
                               void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* out,
                               int batch, int seq_len, int hidden, int q_heads, int kv_heads, int head_dim,
                               float eps, float theta, float scale) {
    launch_qwen3_attention((const bf16*)x, (const bf16*)q_w, (const bf16*)k_w, (const bf16*)v_w, (const bf16*)o_w,
                           (const bf16*)q_norm_w, (const bf16*)k_norm_w, (const long long*)positions, (const long long*)mask,
                           (bf16*)q, (bf16*)k, (bf16*)v, (bf16*)q_tmp, (bf16*)k_tmp, (bf16*)attn, (bf16*)out,
                           batch, seq_len, hidden, q_heads, kv_heads, head_dim, eps, Rope{theta, nullptr, 1.0f}, scale);
    return finish_launches();
}
