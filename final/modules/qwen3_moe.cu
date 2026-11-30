// Qwen3MoeSparseMoeBlock in CUDA Tile C++: router -> softmax / top-k -> permutation -> grouped expert SwiGLU -> combine.
// The kernels and the call sequence are in moe.cuh.
#include "moe.cuh"

// x, out: (tokens, hidden); router_w (num_experts, hidden); gate_up_w (num_experts, 2 * inter, hidden); down_w
// (num_experts, hidden, inter); ws_i32 / ws_bf16: scratch of moe_ws_i32 / moe_ws_bf16 elements. Returns a cudaError_t
// value; 0 means success.
extern "C" int qwen3_moe(const void* x, const void* router_w, const void* gate_up_w, const void* down_w, void* out,
                         void* ws_i32, void* ws_bf16, int tokens, int hidden, int inter, int num_experts, int top_k,
                         int norm_topk) {
    Moe moe{nullptr, num_experts, top_k, inter, norm_topk != 0, (int*)ws_i32, (bf16*)ws_bf16, nullptr, 0};
    launch_qwen3_moe((const bf16*)x, (const bf16*)router_w, (const bf16*)gate_up_w, (const bf16*)down_w, (bf16*)out,
                     tokens, hidden, moe);
    return finish_launches();
}

// Scratch sizes in elements (moe.cuh moe_ws_i32 / moe_ws_bf16).
extern "C" long long qwen3_moe_ws_i32(int tokens, int num_experts, int top_k) {
    return moe_ws_i32(tokens, num_experts, top_k);
}

extern "C" long long qwen3_moe_ws_bf16(int tokens, int num_experts, int top_k, int hidden, int inter) {
    return moe_ws_bf16(tokens, num_experts, top_k, hidden, inter);
}
