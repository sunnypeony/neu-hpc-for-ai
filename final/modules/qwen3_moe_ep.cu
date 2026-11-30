// Expert-parallel Qwen3MoeSparseMoeBlock (final Stage 9) for the EP module test: one process per GPU, NCCL between them.
// The call sequence is in moe_ep.cuh (the single-GPU kernels in moe.cuh).
#include "moe_ep.cuh"

// x, out: this rank's (tokens, hidden) (tokens may be 0); router_w (num_experts, hidden); gate_up_w / down_w: the rank's
// expert slices (num_experts / ranks, 2 * inter, hidden) / (num_experts / ranks, hidden, inter); ws_i32 / ws_bf16:
// qwen3_moe_ws_* elements for tokens; ep_i32 / ep_bf16: qwen3_moe_ep_* elements for ep_rows received rows; comm:
// qwen3_ep_init. Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_moe_ep(const void* x, const void* router_w, const void* gate_up_w, const void* down_w, void* out,
                            void* ws_i32, void* ws_bf16, void* ep_i32, void* ep_bf16, void* comm, int tokens, long long ep_rows,
                            int hidden, int inter, int num_experts, int top_k, int norm_topk, int ranks, int rank) {
    Moe moe{nullptr, num_experts, top_k, inter, norm_topk != 0, (int*)ws_i32, (bf16*)ws_bf16, nullptr, 0,
            launch_qwen3_moe_ep, comm, ranks, rank, (int*)ep_i32, (bf16*)ep_bf16, ep_rows};
    launch_qwen3_moe_ep((const bf16*)x, (const bf16*)router_w, (const bf16*)gate_up_w, (const bf16*)down_w, (bf16*)out,
                        tokens, hidden, moe);
    return finish_launches();
}

extern "C" void qwen3_ep_unique_id(void* id) {
    ep_unique_id(id);
}

extern "C" int qwen3_ep_init(const void* id, int ranks, int rank, void** comm) {
    return ep_init(id, ranks, rank, comm);
}

extern "C" long long qwen3_moe_ws_i32(int tokens, int num_experts, int top_k) {
    return moe_ws_i32(tokens, num_experts, top_k);
}

extern "C" long long qwen3_moe_ws_bf16(int tokens, int num_experts, int top_k, int hidden, int inter) {
    return moe_ws_bf16(tokens, num_experts, top_k, hidden, inter);
}

extern "C" long long qwen3_moe_ep_i32(long long rows, int num_experts) {
    return moe_ep_i32(rows, num_experts);
}

extern "C" long long qwen3_moe_ep_bf16(long long rows, int hidden, int inter) {
    return moe_ep_bf16(rows, hidden, inter);
}
