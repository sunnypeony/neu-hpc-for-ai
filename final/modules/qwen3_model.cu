// Qwen3ForCausalLM forward (Qwen3Model followed by lm_head) in CUDA Tile C++: the extern "C" entry point for ctypes
// (model_lib.py). The embedding kernel and the call sequence are in model.cuh.
#include "model.cuh"
#include "moe_ep.cuh"

// The Moe of the trailing entry-point arguments; ep_size > 1: expert parallelism (final Stage 9, moe_ep.cuh) with the
// NCCL communicator ep_comm (qwen3_ep_init), this rank's expert slices and the exchange buffers for ep_rows rows.
static Moe moe_of(const void* layer_is_moe, int num_experts, int top_k, int moe_inter, int norm_topk, void* ws_i32,
                  void* ws_bf16, void* router_record, void* ep_comm, int ep_size, int ep_rank, void* ep_i32, void* ep_bf16,
                  long long ep_rows) {
    return Moe{(const int*)layer_is_moe, num_experts, top_k, moe_inter, norm_topk != 0, (int*)ws_i32, (bf16*)ws_bf16,
               (bf16*)router_record, 0, ep_size > 1 ? launch_qwen3_moe_ep : nullptr, ep_comm, ep_size, ep_rank,
               (int*)ep_i32, (bf16*)ep_bf16, ep_rows};
}

// Arguments as in launch_qwen3_model (model.cuh); theta, rope_inv_freq and rope_scale form its Rope (rope.cuh:
// rope_inv_freq = nullptr and rope_scale = 1 for plain RoPE); the trailing arguments form its Moe (moe.cuh: layer_is_moe
// a host array of num_layers int flags, nullptr for a dense model; moe_ws_i32 / moe_ws_bf16 of qwen3_moe_ws_i32 /
// qwen3_moe_ws_bf16 elements for the step's tokens; router_record: nullptr, or (num_layers, tokens, num_experts) bf16 for
// the router logits of every MoE layer, tests only; ep_*: expert parallelism, ep_size 1 for one GPU, see moe_of).
// Every entry point returns a cudaError_t value; 0 means success.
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
                           void* moe_ws_i32, void* moe_ws_bf16, void* router_record,
                           void* ep_comm, int ep_size, int ep_rank, void* ep_i32, void* ep_bf16, long long ep_rows) {
    launch_qwen3_model(input_ids, positions, mask, embed_w, input_norm_w, post_norm_w, q_w, k_w, v_w, o_w, q_norm_w, k_norm_w,
                       gate_w, up_w, down_w, norm_w, lm_head_w, hidden_a, hidden_b, normed, sublayer, h1,
                       q, k, v, q_tmp, k_tmp, attn, mlp_h, logits,
                       batch, seq_len, hidden, inter, q_heads, kv_heads, head_dim, vocab, num_layers, eps,
                       Rope{theta, (const float*)rope_inv_freq, rope_scale}, scale,
                       moe_of(layer_is_moe, num_experts, top_k, moe_inter, norm_topk, moe_ws_i32, moe_ws_bf16, router_record,
                                  ep_comm, ep_size, ep_rank, ep_i32, ep_bf16, ep_rows));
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
                              void* moe_ws_i32, void* moe_ws_bf16, void* router_record,
                           void* ep_comm, int ep_size, int ep_rank, void* ep_i32, void* ep_bf16, long long ep_rows) {
    launch_qwen3_model_kv(input_ids, positions, mask, embed_w, input_norm_w, post_norm_w, q_w, k_w, v_w, o_w, q_norm_w,
                          k_norm_w, gate_w, up_w, down_w, norm_w, lm_head_w, k_caches, v_caches, hidden_a, hidden_b, normed,
                          sublayer, h1, q, k, v, q_tmp, k_tmp, attn, mlp_h, logits,
                          batch, q_len, start, max_len, hidden, inter, q_heads, kv_heads, head_dim, vocab, num_layers, eps,
                          Rope{theta, (const float*)rope_inv_freq, rope_scale}, scale,
                          moe_of(layer_is_moe, num_experts, top_k, moe_inter, norm_topk, moe_ws_i32, moe_ws_bf16, router_record,
                                  ep_comm, ep_size, ep_rank, ep_i32, ep_bf16, ep_rows));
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
                              void* moe_ws_i32, void* moe_ws_bf16, void* router_record,
                           void* ep_comm, int ep_size, int ep_rank, void* ep_i32, void* ep_bf16, long long ep_rows) {
    launch_qwen3_model_paged(input_ids, positions, q_mask, block_table, seq_lens, embed_w, input_norm_w, post_norm_w,
                             q_w, k_w, v_w, o_w, q_norm_w, k_norm_w, gate_w, up_w, down_w, norm_w, lm_head_w, k_pools, v_pools,
                             hidden_a, hidden_b, normed, sublayer, h1, q, k, v, q_tmp, k_tmp, attn, mlp_h, logits,
                             o_part, lse, batch, q_len, num_blocks, max_blocks, hidden, inter, q_heads, kv_heads, head_dim, vocab,
                             num_layers, eps, Rope{theta, (const float*)rope_inv_freq, rope_scale}, scale,
                             moe_of(layer_is_moe, num_experts, top_k, moe_inter, norm_topk, moe_ws_i32, moe_ws_bf16, router_record,
                                  ep_comm, ep_size, ep_rank, ep_i32, ep_bf16, ep_rows));
    return finish_launches();
}

// Scratch sizes of the MoE layers in elements (moe.cuh moe_ws_i32 / moe_ws_bf16) for tokens tokens of one step.
extern "C" long long qwen3_moe_ws_i32(int tokens, int num_experts, int top_k) {
    return moe_ws_i32(tokens, num_experts, top_k);
}

extern "C" long long qwen3_moe_ws_bf16(int tokens, int num_experts, int top_k, int hidden, int inter) {
    return moe_ws_bf16(tokens, num_experts, top_k, hidden, inter);
}

// Expert parallelism (final Stage 9): the NCCL unique id (128 bytes, created by rank 0), the communicator of rank of ranks
// (returns an ncclResult_t, 0 on success), and the maximum of n host ints over the ranks.
extern "C" void qwen3_ep_unique_id(void* id) {
    ep_unique_id(id);
}

extern "C" int qwen3_ep_init(const void* id, int ranks, int rank, void** comm) {
    return ep_init(id, ranks, rank, comm);
}

extern "C" int qwen3_ep_allreduce_max(void* comm, int* values, int n) {
    return ep_allreduce_max(comm, values, n);
}

// Exchange buffer sizes in elements (moe_ep.cuh) for up to rows received rows.
extern "C" long long qwen3_moe_ep_i32(long long rows, int num_experts) {
    return moe_ep_i32(rows, num_experts);
}

extern "C" long long qwen3_moe_ep_bf16(long long rows, int hidden, int inter) {
    return moe_ep_bf16(rows, hidden, inter);
}

// An empty forward of an expert-parallel rank (no tokens of its own in this forward): every MoE layer's exchanges in
// layer order (moe_ep.cuh with tokens 0), so that the ranks with tokens can run their forward. Arguments as the
// router / experts weight arrays (gate_w, up_w, down_w of qwen3_model*) and the trailing Moe arguments.
extern "C" int qwen3_model_moe_idle(const void* const* gate_w, const void* const* up_w, const void* const* down_w,
                                    int hidden, int num_layers, const void* layer_is_moe, int num_experts, int top_k,
                                    int moe_inter, int norm_topk, void* moe_ws_i32, void* moe_ws_bf16, void* ep_comm,
                                    int ep_size, int ep_rank, void* ep_i32, void* ep_bf16, long long ep_rows) {
    Moe moe = moe_of(layer_is_moe, num_experts, top_k, moe_inter, norm_topk, moe_ws_i32, moe_ws_bf16, nullptr, ep_comm,
                     ep_size, ep_rank, ep_i32, ep_bf16, ep_rows);
    for (int i = 0; i < num_layers; i++) {
        if (is_moe_layer(moe, i)) {
            launch_qwen3_moe_ep(nullptr, (const bf16*)gate_w[i], (const bf16*)up_w[i], (const bf16*)down_w[i], nullptr, 0,
                                hidden, moe_at(moe, i));
        }
    }
    return finish_launches();
}
