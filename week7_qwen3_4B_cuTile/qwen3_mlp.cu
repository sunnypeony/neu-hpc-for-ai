// Qwen3MLP in CUDA Tile C++; the kernel and the call sequence are in mlp.cuh (shared with qwen3_decoder_layer.cu).
#include "mlp.cuh"

// Returns a cudaError_t value; 0 means success. h is a caller-allocated (m, inter) bf16 scratch buffer.
extern "C" int qwen3_mlp(const void* x, const void* gate_w, const void* up_w, const void* down_w,
                         void* h, void* out, int m, int hidden, int inter) {
    launch_qwen3_mlp((const bf16*)x, (const bf16*)gate_w, (const bf16*)up_w, (const bf16*)down_w, (bf16*)h, (bf16*)out,
                     m, hidden, inter);
    return finish_launches();
}
