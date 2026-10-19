// Includes and helpers shared by every qwen3_<module>.cu and the kernel headers.
// Tile code cannot call into another translation unit (CHEATSHEET section 1), so kernels are shared as headers.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "cuda_tile.h"

namespace ct = cuda::tiles;
using namespace ct::literals;
using bf16 = __nv_bfloat16;

// Called after the launches of an extern "C" entry point. Returns a cudaError_t value; 0 means success.
inline int finish_launches() {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    return cudaDeviceSynchronize();
}
