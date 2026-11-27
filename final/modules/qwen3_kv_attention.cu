// Qwen3Attention with a KV cache in CUDA Tile C++: q/k/v_proj -> q_norm/k_norm -> RoPE -> store the new K/V in the cache ->
// fused attention over the cache -> o_proj. The kernels and the call sequence are in attention.cuh.
#include "attention.cuh"

// Arguments as in launch_qwen3_attention_kv. Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_kv_attention(const void* x, const void* q_w, const void* k_w, const void* v_w, const void* o_w,
                                  const void* q_norm_w, const void* k_norm_w, const void* positions, const void* mask,
                                  void* k_cache, void* v_cache,
                                  void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* out,
                                  int batch, int q_len, int start, int max_len, int hidden, int q_heads, int kv_heads,
                                  int head_dim, float eps, float theta, float scale) {
    launch_qwen3_attention_kv((const bf16*)x, (const bf16*)q_w, (const bf16*)k_w, (const bf16*)v_w, (const bf16*)o_w,
                              (const bf16*)q_norm_w, (const bf16*)k_norm_w, (const long long*)positions, (const long long*)mask,
                              (bf16*)k_cache, (bf16*)v_cache, (bf16*)q, (bf16*)k, (bf16*)v, (bf16*)q_tmp, (bf16*)k_tmp,
                              (bf16*)attn, (bf16*)out, batch, q_len, start, max_len, hidden, q_heads, kv_heads, head_dim,
                              eps, Rope{theta, nullptr, 1.0f}, scale);
    return finish_launches();
}
