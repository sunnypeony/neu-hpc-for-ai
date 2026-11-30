// y = x @ w^T  (nn.Linear without bias). x: (m, k), w: (n, k), y: (m, n), all bf16 row-major; fp32 accumulation,
// rounded to bf16 once. Used by Qwen3MLP (down_proj) and Qwen3Attention (q/k/v/o_proj).
#pragma once
#include "common.cuh"
#include <type_traits>

// Tile configurations (BM rows x BN output features x BK reduction step), all measured or compiled in Stage 0 Step 11 /
// Stage 3 (benchmark/slowdown_analysis.md, PROGRESS.md), chosen by the row count m and the ALIGN16 path (with_align16
// below). Every linear_kernel instantiation has STACK 0 (cuobjdump -res-usage).
// ALIGN16 (n, k multiples of 16; every Qwen3 shape):
// - m <= 127 (BM 32, Stage 3c: the tiles with BM <= 16 emit no tensor instructions and were 2.3-8.0x slower at m = 1-16),
//   BN x BK by the output width n (final Stage 16, decode sweep at m = 1, 8, 32, PROGRESS.md Stage 16 output; the fastest,
//   or the smaller tile within 5 %): n <= 1024: 32 x 16 x 256; 1024 < n < 4096 (o_proj, down_proj): 32 x 32 x 128;
//   n >= 4096 (q_proj, lm_head): 32 x 64 x 64. Up to 3.0x faster than Stage 3c's 32 x 16 x 64 (lm_head at m = 1); outputs
//   bitwise equal for every tile (the k chunks are accumulated in the same order)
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

// Calls launch(LinearTiles<BM, BN, BK>{}) with the linear_kernel configuration for m rows and n outputs (see above).
template <bool ALIGN16, typename Launch>
inline void with_linear_tiles(int m, int n, Launch&& launch) {
    if constexpr (ALIGN16) {
        if (m < LINEAR_LARGE_M && n <= 1024) {
            launch(LinearTiles<32, 16, 256>{});
        } else if (m < LINEAR_LARGE_M && n < 4096) {
            launch(LinearTiles<32, 32, 128>{});
        } else if (m < LINEAR_LARGE_M) {
            launch(LinearTiles<32, 64, 64>{});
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
        with_linear_tiles<A>(m, n, [&](auto tiles) {
            using T = decltype(tiles);
            dim3 grid((m + T::BM - 1) / T::BM, (n + T::BN - 1) / T::BN);
            linear_kernel<T::BM, T::BN, T::BK, A><<<grid, 1>>>(x, w, y, m, n, k);
        });
    });
}

// Fused q_proj / k_proj / v_proj for decode (final Stage 16): one launch over the nq + 2 * nkv output features of the three
// weights, column block bn of q (bn < nq / BN), k or v; each output element as linear_kernel computes it (bitwise equal to
// three launches). One launch of (nq + 2 nkv) / BN column blocks instead of k_proj's and v_proj's nkv / BN, which were below
// one wave of SMs. ALIGN16 shapes with nq and nkv multiples of BN. Grid: (ceil(m / BM), (nq + 2 * nkv) / BN).
template <int BM, int BN, int BK>
__tile_global__ void qkv_linear_kernel(const bf16* __restrict__ x, const bf16* __restrict__ wq, const bf16* __restrict__ wk,
                                       const bf16* __restrict__ wv, bf16* __restrict__ q, bf16* __restrict__ k,
                                       bf16* __restrict__ v, int m, int nq, int nkv, int kdim) {
    nq = ct::assume_divisible(nq, 16_ic);
    nkv = ct::assume_divisible(nkv, 16_ic);
    kdim = ct::assume_divisible(kdim, 16_ic);
    int bm = ct::bid().x;
    int bn = ct::bid().y;
    int q_blocks = nq / BN;
    int kv_blocks = nkv / BN;
    bool in_q = bn < q_blocks;
    bool in_k = !in_q && bn < q_blocks + kv_blocks;
    const bf16* w = ct::assume_aligned(in_q ? wq : (in_k ? wk : wv), 16_ic);
    bf16* y = ct::assume_aligned(in_q ? q : (in_k ? k : v), 16_ic);
    int n = in_q ? nq : nkv;
    int col = in_q ? bn : (in_k ? bn - q_blocks : bn - q_blocks - kv_blocks);
    x = ct::assume_aligned(x, 16_ic);
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{m, kdim}}, ct::shape<BM, BK>{}};
    auto w_view = ct::partition_view{ct::tensor_span{w, ct::extents{n, kdim}}, ct::shape<BN, BK>{}};
    auto y_view = ct::partition_view{ct::tensor_span{y, ct::extents{m, n}}, ct::shape<BM, BN>{}};
    auto acc = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();
    for (auto kb : ct::irange(0, (kdim + BK - 1) / BK)) {
        acc = ct::mma(x_view.load_masked(bm, kb), ct::transpose(w_view.load_masked(col, kb)), acc);
    }
    y_view.store_masked(ct::element_cast<bf16>(acc), bm, col);
}

// q / k / v projections of m rows: the fused launch for decode (ALIGN16, m < LINEAR_LARGE_M, nq and nkv multiples of 64),
// three launch_linear otherwise.
inline void launch_qkv_linear(const bf16* x, const bf16* wq, const bf16* wk, const bf16* wv, bf16* q, bf16* k, bf16* v,
                              int m, int nq, int nkv, int kdim) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    if (m < LINEAR_LARGE_M && nq % BN == 0 && nkv % BN == 0 && kdim % 16 == 0) {
        dim3 grid((m + BM - 1) / BM, (nq + 2 * nkv) / BN);
        qkv_linear_kernel<BM, BN, LINEAR_BK><<<grid, 1>>>(x, wq, wk, wv, q, k, v, m, nq, nkv, kdim);
    } else {
        launch_linear(x, wq, q, m, nq, kdim);
        launch_linear(x, wk, k, m, nkv, kdim);
        launch_linear(x, wv, v, m, nkv, kdim);
    }
}
