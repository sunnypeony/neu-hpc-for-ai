// Qwen3ForCausalLM forward (Qwen3Model followed by lm_head) in CUDA Tile C++: the extern "C" entry point for ctypes
// (model_lib.py). The embedding kernel and the call sequence are in model.cuh.
#include "model.cuh"

// The Moe of the trailing entry-point arguments.
static Moe moe_of(const void* layer_is_moe, int num_experts, int top_k, int moe_inter, int norm_topk, void* ws_i32,
                  void* ws_bf16, void* router_record) {
    return Moe{(const int*)layer_is_moe, num_experts, top_k, moe_inter, norm_topk != 0, (int*)ws_i32, (bf16*)ws_bf16,
               (bf16*)router_record, 0};
}

// Arguments as in launch_qwen3_model (model.cuh); theta, rope_inv_freq and rope_scale form its Rope (rope.cuh:
// rope_inv_freq = nullptr and rope_scale = 1 for plain RoPE); the trailing arguments form its Moe (moe.cuh: layer_is_moe
// a host array of num_layers int flags, nullptr for a dense model; moe_ws_i32 / moe_ws_bf16 of qwen3_moe_ws_i32 /
// qwen3_moe_ws_bf16 elements for the step's tokens; router_record: nullptr, or (num_layers, tokens, num_experts) bf16 for
// the router logits of every MoE layer, tests only). Every entry point returns a cudaError_t value; 0 means success.
extern "C" int qwen3_model(const void* input_ids, const void* positions, const void* mask, const void* embed_w,
                           const void* const* input_norm_w, const void* const* post_norm_w,
                           const void* const* q_w, const void* const* k_w, const void* const* v_w, const void* const* o_w,
                           const void* const* q_norm_w, const void* const* k_norm_w,
                           const void* const* gate_w, const void* const* up_w, const void* const* down_w,
                           const void* norm_w, const void* lm_head_w,
                           void* hidden_a, void* hidden_b, void* normed, void* sublayer, void* h1,
                           void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* mlp_h, void* logits,
                           int batch, int seq_len, int hidden, int inter, int q_heads, int kv_heads, int head_dim,
                           int vocab, int num_layers, float eps, float theta, float scale,
                           const void* rope_inv_freq, float rope_scale,
                           const void* layer_is_moe, int num_experts, int top_k, int moe_inter, int norm_topk,
                           void* moe_ws_i32, void* moe_ws_bf16, void* router_record) {
    launch_qwen3_model(input_ids, positions, mask, embed_w, input_norm_w, post_norm_w, q_w, k_w, v_w, o_w, q_norm_w, k_norm_w,
                       gate_w, up_w, down_w, norm_w, lm_head_w, hidden_a, hidden_b, normed, sublayer, h1,
                       q, k, v, q_tmp, k_tmp, attn, mlp_h, logits,
                       batch, seq_len, hidden, inter, q_heads, kv_heads, head_dim, vocab, num_layers, eps,
                       Rope{theta, (const float*)rope_inv_freq, rope_scale}, scale,
                       moe_of(layer_is_moe, num_experts, top_k, moe_inter, norm_topk, moe_ws_i32, moe_ws_bf16, router_record));
    return finish_launches();
}

// Arguments as in launch_qwen3_model_kv (model.cuh). Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_model_kv(const void* input_ids, const void* positions, const void* mask, const void* embed_w,
                              const void* const* input_norm_w, const void* const* post_norm_w,
                              const void* const* q_w, const void* const* k_w, const void* const* v_w, const void* const* o_w,
                              const void* const* q_norm_w, const void* const* k_norm_w,
                              const void* const* gate_w, const void* const* up_w, const void* const* down_w,
                              const void* norm_w, const void* lm_head_w, void* const* k_caches, void* const* v_caches,
                              void* hidden_a, void* hidden_b, void* normed, void* sublayer, void* h1,
                              void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* mlp_h, void* logits,
                              int batch, int q_len, int start, int max_len, int hidden, int inter, int q_heads, int kv_heads,
                              int head_dim, int vocab, int num_layers, float eps, float theta, float scale,
                              const void* rope_inv_freq, float rope_scale,
                              const void* layer_is_moe, int num_experts, int top_k, int moe_inter, int norm_topk,
                              void* moe_ws_i32, void* moe_ws_bf16, void* router_record) {
    launch_qwen3_model_kv(input_ids, positions, mask, embed_w, input_norm_w, post_norm_w, q_w, k_w, v_w, o_w, q_norm_w,
                          k_norm_w, gate_w, up_w, down_w, norm_w, lm_head_w, k_caches, v_caches, hidden_a, hidden_b, normed,
                          sublayer, h1, q, k, v, q_tmp, k_tmp, attn, mlp_h, logits,
                          batch, q_len, start, max_len, hidden, inter, q_heads, kv_heads, head_dim, vocab, num_layers, eps,
                          Rope{theta, (const float*)rope_inv_freq, rope_scale}, scale,
                          moe_of(layer_is_moe, num_experts, top_k, moe_inter, norm_topk, moe_ws_i32, moe_ws_bf16, router_record));
    return finish_launches();
}

// Arguments as in launch_qwen3_model_paged (model.cuh). Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_model_paged(const void* input_ids, const void* positions, const void* q_mask, const void* block_table,
                                 const void* seq_lens, const void* embed_w,
                                 const void* const* input_norm_w, const void* const* post_norm_w,
                                 const void* const* q_w, const void* const* k_w, const void* const* v_w, const void* const* o_w,
                                 const void* const* q_norm_w, const void* const* k_norm_w,
                                 const void* const* gate_w, const void* const* up_w, const void* const* down_w,
                                 const void* norm_w, const void* lm_head_w, void* const* k_pools, void* const* v_pools,
                                 void* hidden_a, void* hidden_b, void* normed, void* sublayer, void* h1,
                                 void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* mlp_h, void* logits,
                                 void* o_part, void* lse, int batch, int q_len, int num_blocks, int max_blocks, int hidden, int inter, int q_heads,
                                 int kv_heads, int head_dim, int vocab, int num_layers, float eps, float theta, float scale,
                                 const void* rope_inv_freq, float rope_scale,
                              const void* layer_is_moe, int num_experts, int top_k, int moe_inter, int norm_topk,
                              void* moe_ws_i32, void* moe_ws_bf16, void* router_record) {
    launch_qwen3_model_paged(input_ids, positions, q_mask, block_table, seq_lens, embed_w, input_norm_w, post_norm_w,
                             q_w, k_w, v_w, o_w, q_norm_w, k_norm_w, gate_w, up_w, down_w, norm_w, lm_head_w, k_pools, v_pools,
                             hidden_a, hidden_b, normed, sublayer, h1, q, k, v, q_tmp, k_tmp, attn, mlp_h, logits,
                             o_part, lse, batch, q_len, num_blocks, max_blocks, hidden, inter, q_heads, kv_heads, head_dim, vocab,
                             num_layers, eps, Rope{theta, (const float*)rope_inv_freq, rope_scale}, scale,
                             moe_of(layer_is_moe, num_experts, top_k, moe_inter, norm_topk, moe_ws_i32, moe_ws_bf16, router_record));
    return finish_launches();
}

// Scratch sizes of the MoE layers in elements (moe.cuh moe_ws_i32 / moe_ws_bf16) for tokens tokens of one step.
extern "C" long long qwen3_moe_ws_i32(int tokens, int num_experts, int top_k) {
    return moe_ws_i32(tokens, num_experts, top_k);
}

extern "C" long long qwen3_moe_ws_bf16(int tokens, int num_experts, int top_k, int hidden, int inter) {
    return moe_ws_bf16(tokens, num_experts, top_k, hidden, inter);
}
