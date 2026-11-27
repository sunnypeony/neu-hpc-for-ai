// Qwen3 rotary position embedding in CUDA Tile C++; the kernel is in rope.cuh (shared with qwen3_attention.cu).
#include "rope.cuh"

// inv_freq (head_dim / 2 floats on the GPU) and scale: rope scaling (YaRN); nullptr and 1 for plain RoPE.
// Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_rope(const void* x, const void* positions, void* out, int tokens, int heads, int head_dim, float theta,
                          const void* inv_freq, float scale) {
    launch_rope((const bf16*)x, (const long long*)positions, (bf16*)out, tokens, heads, head_dim,
                Rope{theta, (const float*)inv_freq, scale});
    return finish_launches();
}
