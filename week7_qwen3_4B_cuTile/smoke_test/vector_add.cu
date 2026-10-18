// Toolchain smoke test: a bf16 vector add tile kernel exported to Python through ctypes.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "cuda_tile.h"

namespace ct = cuda::tiles;
using namespace ct::literals;

constexpr int TILE = 1024;

__tile_global__ void vector_add_kernel(const __nv_bfloat16* __restrict__ a,
                                       const __nv_bfloat16* __restrict__ b,
                                       __nv_bfloat16* __restrict__ c,
                                       int n) {
    a = ct::assume_aligned(a, 16_ic);
    b = ct::assume_aligned(b, 16_ic);
    c = ct::assume_aligned(c, 16_ic);
    auto a_view = ct::partition_view{ct::tensor_span{a, ct::extents{n}}, ct::shape<TILE>{}};
    auto b_view = ct::partition_view{ct::tensor_span{b, ct::extents{n}}, ct::shape<TILE>{}};
    auto c_view = ct::partition_view{ct::tensor_span{c, ct::extents{n}}, ct::shape<TILE>{}};
    auto i = ct::bid().x;
    auto a_tile = a_view.load_masked(i);
    auto b_tile = b_view.load_masked(i);
    c_view.store_masked(a_tile + b_tile, i);
}

// Returns a cudaError_t value; 0 means success.
extern "C" int vector_add(const void* a, const void* b, void* c, int n) {
    int grid = (n + TILE - 1) / TILE;
    vector_add_kernel<<<grid, 1>>>((const __nv_bfloat16*)a, (const __nv_bfloat16*)b, (__nv_bfloat16*)c, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    return cudaDeviceSynchronize();
}
