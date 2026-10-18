// Qwen3RMSNorm in CUDA Tile C++:  out = weight * x / sqrt(mean(x^2) + eps), over the last dimension.
// x, out: (rows, hidden) row-major bf16; weight: (hidden,) bf16. Any input whose last dimension is hidden
// is viewed as (rows, hidden), e.g. (batch, seq_len, hidden) or the q_norm / k_norm input (batch, seq_len, heads, head_dim).
// Precision: sum of squares in fp32, x * rstd * weight in fp32, rounded to bf16 once.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "cuda_tile.h"

namespace ct = cuda::tiles;
using namespace ct::literals;
using bf16 = __nv_bfloat16;

constexpr int BR = 16;   // rows per block
constexpr int BD = 256;  // columns per tile; a row longer than BD is covered by several tiles

// Grid: ceil(rows / BR). Pass 1 sums x^2 over the column tiles of each row, pass 2 scales and stores.
__tile_global__ void rmsnorm_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ y,
                                    int rows, int hidden, float eps) {
    x = ct::assume_aligned(x, 16_ic);
    w = ct::assume_aligned(w, 16_ic);
    y = ct::assume_aligned(y, 16_ic);
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{rows, hidden}}, ct::shape<BR, BD>{}};
    auto w_view = ct::partition_view{ct::tensor_span{w, ct::extents{hidden}}, ct::shape<BD>{}};
    auto y_view = ct::partition_view{ct::tensor_span{y, ct::extents{rows, hidden}}, ct::shape<BR, BD>{}};
    int br = ct::bid().x;
    int num_d = (hidden + BD - 1) / BD;

    auto sum_sq = ct::zeros<ct::tile<float, ct::shape<BR, 1>>>();
    for (auto db : ct::irange(0, num_d)) {
        auto x_tile = ct::element_cast<float>(x_view.load_masked(br, db));
        sum_sq = sum_sq + ct::sum(x_tile * x_tile, 1_ic);
    }
    auto rstd = ct::rsqrt(sum_sq / static_cast<float>(hidden) + eps);

    for (auto db : ct::irange(0, num_d)) {
        auto x_tile = ct::element_cast<float>(x_view.load_masked(br, db));
        auto w_tile = ct::reshape<ct::shape<1, BD>>(ct::element_cast<float>(w_view.load_masked(db)));
        y_view.store_masked(ct::element_cast<bf16>(x_tile * rstd * w_tile), br, db);
    }
}

// Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_rmsnorm(const void* x, const void* weight, void* out, int rows, int hidden, float eps) {
    int grid = (rows + BR - 1) / BR;
    rmsnorm_kernel<<<grid, 1>>>((const bf16*)x, (const bf16*)weight, (bf16*)out, rows, hidden, eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    return cudaDeviceSynchronize();
}
