// y = x @ w^T  (nn.Linear without bias). x: (m, k), w: (n, k), y: (m, n), all bf16 row-major; fp32 accumulation,
// rounded to bf16 once. Used by Qwen3MLP (down_proj) and Qwen3Attention (q/k/v/o_proj).
#pragma once
#include "common.cuh"

constexpr int LINEAR_BM = 32;  // rows (tokens) per block
constexpr int LINEAR_BN = 64;  // output features per block
constexpr int LINEAR_BK = 64;  // reduction step

// Grid: (ceil(m / LINEAR_BM), ceil(n / LINEAR_BN)).
__tile_global__ void linear_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ y,
                                   int m, int n, int k) {
    x = ct::assume_aligned(x, 16_ic);
    w = ct::assume_aligned(w, 16_ic);
    y = ct::assume_aligned(y, 16_ic);
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{m, k}}, ct::shape<LINEAR_BM, LINEAR_BK>{}};
    auto w_view = ct::partition_view{ct::tensor_span{w, ct::extents{n, k}}, ct::shape<LINEAR_BN, LINEAR_BK>{}};
    auto y_view = ct::partition_view{ct::tensor_span{y, ct::extents{m, n}}, ct::shape<LINEAR_BM, LINEAR_BN>{}};
    auto [bm, bn, bz] = ct::bid();

    auto acc = ct::zeros<ct::tile<float, ct::shape<LINEAR_BM, LINEAR_BN>>>();
    int num_k = (k + LINEAR_BK - 1) / LINEAR_BK;
    for (auto kb : ct::irange(0, num_k)) {
        auto x_tile = x_view.load_masked(bm, kb);
        auto w_tile = w_view.load_masked(bn, kb);
        acc = ct::mma(x_tile, ct::transpose(w_tile), acc);
    }
    y_view.store_masked(ct::element_cast<bf16>(acc), bm, bn);
}

inline void launch_linear(const bf16* x, const bf16* w, bf16* y, int m, int n, int k) {
    dim3 grid((m + LINEAR_BM - 1) / LINEAR_BM, (n + LINEAR_BN - 1) / LINEAR_BN);
    linear_kernel<<<grid, 1>>>(x, w, y, m, n, k);
}
