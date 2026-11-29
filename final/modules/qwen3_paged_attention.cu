// Qwen3Attention with a paged KV cache in CUDA Tile C++: q/k/v_proj -> q_norm/k_norm -> RoPE -> store the valid new K/V in
// the row's blocks -> fused attention over the row's blocks (decode: split-KV + merge) -> o_proj. The kernels and the call
// sequence are in attention.cuh.
#include "attention.cuh"

// Arguments as in launch_qwen3_attention_paged. Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_paged_attention(const void* x, const void* q_w, const void* k_w, const void* v_w, const void* o_w,
                                     const void* q_norm_w, const void* k_norm_w, const void* positions, const void* q_mask,
                                     const void* block_table, const void* seq_lens, void* k_pool, void* v_pool,
                                     void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* out,
                                     void* o_part, void* lse, int batch, int q_len, int num_blocks, int max_blocks, int hidden,
                                     int q_heads, int kv_heads, int head_dim, float eps, float theta, float scale) {
    launch_qwen3_attention_paged((const bf16*)x, (const bf16*)q_w, (const bf16*)k_w, (const bf16*)v_w, (const bf16*)o_w,
                                 (const bf16*)q_norm_w, (const bf16*)k_norm_w, (const long long*)positions,
                                 (const long long*)q_mask, (const int*)block_table, (const int*)seq_lens,
                                 (bf16*)k_pool, (bf16*)v_pool, (bf16*)q, (bf16*)k, (bf16*)v, (bf16*)q_tmp, (bf16*)k_tmp,
                                 (bf16*)attn, (bf16*)out, (float*)o_part, (float*)lse, batch, q_len, num_blocks, max_blocks,
                                 hidden, q_heads, kv_heads, head_dim, eps, Rope{theta, nullptr, 1.0f}, scale);
    return finish_launches();
}
