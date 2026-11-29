// y = x @ w^T  (nn.Linear without bias). x: (m, k), w: (n, k), y: (m, n), all bf16 row-major; fp32 accumulation,
// rounded to bf16 once. Used by Qwen3MLP (down_proj) and Qwen3Attention (q/k/v/o_proj).
#pragma once
#include "common.cuh"
#include <type_traits>

// Tile configurations (BM rows x BN output features x BK reduction step), all measured or compiled in Stage 0 Step 11 /
// Stage 3 (benchmark/slowdown_analysis.md, PROGRESS.md), chosen by the row count m and the ALIGN16 path (with_align16
// below). Every linear_kernel instantiation has STACK 0 (cuobjdump -res-usage).
// ALIGN16 (n, k multiples of 16; every Qwen3 shape), Stage 3c:
// - m <= 127: 32 x 16 x 64; the tiles with BM <= 16 emit no tensor instructions and were 2.3-8.0x slower than 32 x 16 x 64
//   at m = 1-16 (PROGRESS.md, Stage 3c output)
// - m >= 128: 128 x 128 x 64 (E5)
// Otherwise (unaligned module test sizes), the Stage 3 tiles:
// - m = 1: 1 x 16 x 64 (E4: 4x the blocks of the 64-wide tile)
// - 2 <= m <= 16: BM = the smallest power of two >= m, 16 x 64
// - 17 <= m <= 127: 32 x 16 x 64 (several row tiles)
// - m >= 128: 128 x 128 x 64 (E5)
// The reduction step is 64 everywhere, so every configuration adds the same fp32 partial sums in the same k order.
constexpr int LINEAR_BK = 64;
constexpr int LINEAR_LARGE_M = 128;

template <int BM_, int BN_, int BK_>
struct LinearTiles {
    static constexpr int BM = BM_, BN = BN_, BK = BK_;
};

// Calls launch(LinearTiles<BM, BN, BK>{}) with the linear_kernel configuration for m rows (see above).
template <bool ALIGN16, typename Launch>
inline void with_linear_tiles(int m, Launch&& launch) {
    if constexpr (ALIGN16) {
        if (m < LINEAR_LARGE_M) {
            launch(LinearTiles<32, 16, LINEAR_BK>{});
        } else {
            launch(LinearTiles<128, 128, LINEAR_BK>{});
        }
    } else if (m <= 1) {
        launch(LinearTiles<1, 16, LINEAR_BK>{});
    } else if (m <= 2) {
        launch(LinearTiles<2, 16, LINEAR_BK>{});
    } else if (m <= 4) {
        launch(LinearTiles<4, 16, LINEAR_BK>{});
    } else if (m <= 8) {
        launch(LinearTiles<8, 16, LINEAR_BK>{});
    } else if (m <= 16) {
        launch(LinearTiles<16, 16, LINEAR_BK>{});
    } else if (m < LINEAR_LARGE_M) {
        launch(LinearTiles<32, 16, LINEAR_BK>{});
    } else {
        launch(LinearTiles<128, 128, LINEAR_BK>{});
    }
}

// ALIGN16: n and k are multiples of 16 (every Qwen3 shape). Then the rows of x, w and y start on 16-byte boundaries, and
// with assume_divisible the compiler loads and stores the (still masked) tiles with TMA (UTMALDG / UTMASTG); otherwise
// it uses per-thread loads. Stage 3b diagnostic, Modal H200: prefill 16-21x, decode 1.5-2.5x, results bitwise equal.
// Calls launch(std::bool_constant<n % 16 == 0 && k % 16 == 0>{}).
template <typename Launch>
inline void with_align16(int n, int k, Launch&& launch) {
    if (n % 16 == 0 && k % 16 == 0) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}

// Grid: (ceil(m / BM), ceil(n / BN)).
template <int BM, int BN, int BK, bool ALIGN16>
__tile_global__ void linear_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ y,
                                   int m, int n, int k) {
    x = ct::assume_aligned(x, 16_ic);
    w = ct::assume_aligned(w, 16_ic);
    y = ct::assume_aligned(y, 16_ic);
    if constexpr (ALIGN16) {
        n = ct::assume_divisible(n, 16_ic);
        k = ct::assume_divisible(k, 16_ic);
    }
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

inline void launch_linear(const bf16* x, const bf16* w, bf16* y, int m, int n, int k) {
    with_align16(n, k, [&](auto align16) {
        constexpr bool A = decltype(align16)::value;
        with_linear_tiles<A>(m, [&](auto tiles) {
            using T = decltype(tiles);
            dim3 grid((m + T::BM - 1) / T::BM, (n + T::BN - 1) / T::BN);
            linear_kernel<T::BM, T::BN, T::BK, A><<<grid, 1>>>(x, w, y, m, n, k);
        });
    });
}
