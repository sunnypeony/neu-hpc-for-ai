// Qwen3DecoderLayer in CUDA Tile C++; the residual add kernel and the call sequence are in decoder_layer.cuh
// (shared with qwen3_model.cu).
#include "decoder_layer.cuh"

// Buffers as in launch_qwen3_decoder_layer; is_moe: Qwen3MoeDecoderLayer with an MoE MLP (gate_w = router, up_w = experts
// gate_up, down_w = experts down; moe_ws_* of qwen3_moe_ws_* elements; dense: 0 and null pointers). Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_decoder_layer(const void* x, const void* input_norm_w, const void* post_norm_w,
                                   const void* q_w, const void* k_w, const void* v_w, const void* o_w,
                                   const void* q_norm_w, const void* k_norm_w,
                                   const void* gate_w, const void* up_w, const void* down_w,
                                   const void* positions, const void* mask,
                                   void* normed, void* sublayer, void* h1,
                                   void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* mlp_h, void* out,
                                   int batch, int seq_len, int hidden, int inter, int q_heads, int kv_heads, int head_dim,
                                   float eps, float theta, float scale,
                                   int is_moe, int num_experts, int top_k, int moe_inter, int norm_topk, void* moe_ws_i32,
                                   void* moe_ws_bf16) {
    launch_qwen3_decoder_layer((const bf16*)x, (const bf16*)input_norm_w, (const bf16*)post_norm_w,
                               (const bf16*)q_w, (const bf16*)k_w, (const bf16*)v_w, (const bf16*)o_w,
                               (const bf16*)q_norm_w, (const bf16*)k_norm_w,
                               (const bf16*)gate_w, (const bf16*)up_w, (const bf16*)down_w,
                               (const long long*)positions, (const long long*)mask,
                               (bf16*)normed, (bf16*)sublayer, (bf16*)h1,
                               (bf16*)q, (bf16*)k, (bf16*)v, (bf16*)q_tmp, (bf16*)k_tmp, (bf16*)attn, (bf16*)mlp_h, (bf16*)out,
                               batch, seq_len, hidden, inter, q_heads, kv_heads, head_dim, eps, Rope{theta, nullptr, 1.0f}, scale,
                               is_moe != 0, Moe{nullptr, num_experts, top_k, moe_inter, norm_topk != 0, (int*)moe_ws_i32,
                                                (bf16*)moe_ws_bf16, nullptr, 0});
    return finish_launches();
}

// Scratch sizes of the MoE block in elements (moe.cuh moe_ws_i32 / moe_ws_bf16).
extern "C" long long qwen3_moe_ws_i32(int tokens, int num_experts, int top_k) {
    return moe_ws_i32(tokens, num_experts, top_k);
}

extern "C" long long qwen3_moe_ws_bf16(int tokens, int num_experts, int top_k, int hidden, int inter) {
    return moe_ws_bf16(tokens, num_experts, top_k, hidden, inter);
}
