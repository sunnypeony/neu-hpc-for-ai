// y = x @ w^T  (nn.Linear without bias). x: (m, k), w: (n, k), y: (m, n), all bf16 row-major; fp32 accumulation,
// rounded to bf16 once. Used by Qwen3MLP (down_proj) and Qwen3Attention (q/k/v/o_proj).
#pragma once
#include "common.cuh"

// Prefill tiles (m > LINEAR_DECODE_M): rows (tokens), output features and reduction step per block.
constexpr int LINEAR_BM = 32;
constexpr int LINEAR_BN = 64;
constexpr int LINEAR_BK = 64;
// Decode tiles (m <= LINEAR_DECODE_M, a few rows): the kernel streams the weights, so a block takes few output features
// (more blocks: e.g. 64 instead of 16 for k_proj, 608 instead of 152 for gate/up) and a long reduction step (larger
// weight loads per iteration). The row tile is 16 for m <= 16 and 32 up to LINEAR_DECODE_M.
constexpr int LINEAR_DECODE_M = 32;
constexpr int DECODE_BN = 16;
constexpr int DECODE_BK = 512;

// Grid: (ceil(m / BM), ceil(n / BN)).
template <int BM, int BN, int BK>
__tile_global__ void linear_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ y,
                                   int m, int n, int k) {
    x = ct::assume_aligned(x, 16_ic);
    w = ct::assume_aligned(w, 16_ic);
    y = ct::assume_aligned(y, 16_ic);
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{m, k}}, ct::shape<BM, BK>{}};
    auto w_view = ct::partition_view{ct::tensor_span{w, ct::extents{n, k}}, ct::shape<BN, BK>{}};
    auto y_view = ct::partition_view{ct::tensor_span{y, ct::extents{m, n}}, ct::shape<BM, BN>{}};
    auto [bm, bn, bz] = ct::bid();

    auto acc = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();
    int num_k = (k + BK - 1) / BK;
    for (auto kb : ct::irange(0, num_k)) {
        auto x_tile = x_view.load_masked(bm, kb);
        auto w_tile = w_view.load_masked(bn, kb);
        acc = ct::mma(x_tile, ct::transpose(w_tile), acc);
    }
    y_view.store_masked(ct::element_cast<bf16>(acc), bm, bn);
}

template <int BM, int BN, int BK>
inline void launch_linear_tiles(const bf16* x, const bf16* w, bf16* y, int m, int n, int k) {
    dim3 grid((m + BM - 1) / BM, (n + BN - 1) / BN);
    linear_kernel<BM, BN, BK><<<grid, 1>>>(x, w, y, m, n, k);
}

inline void launch_linear(const bf16* x, const bf16* w, bf16* y, int m, int n, int k) {
    if (m <= 16) {
        launch_linear_tiles<16, DECODE_BN, DECODE_BK>(x, w, y, m, n, k);
    } else if (m <= LINEAR_DECODE_M) {
        launch_linear_tiles<32, DECODE_BN, DECODE_BK>(x, w, y, m, n, k);
    } else {
        launch_linear_tiles<LINEAR_BM, LINEAR_BN, LINEAR_BK>(x, w, y, m, n, k);
    }
}
