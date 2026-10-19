// Qwen3RMSNorm in CUDA Tile C++; the kernel is in rmsnorm.cuh (shared with qwen3_attention.cu for q_norm / k_norm).
#include "rmsnorm.cuh"

// Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_rmsnorm(const void* x, const void* weight, void* out, int rows, int hidden, float eps) {
    launch_rmsnorm((const bf16*)x, (const bf16*)weight, (bf16*)out, rows, hidden, eps);
    return finish_launches();
}
