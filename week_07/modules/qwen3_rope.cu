// Qwen3 rotary position embedding in CUDA Tile C++; the kernel is in rope.cuh (shared with qwen3_attention.cu).
#include "rope.cuh"

// Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_rope(const void* x, const void* positions, void* out, int tokens, int heads, int head_dim, float theta) {
    launch_rope((const bf16*)x, (const long long*)positions, (bf16*)out, tokens, heads, head_dim, theta);
    return finish_launches();
}
