// Qwen3MLP:  out = down_proj(silu(gate_proj(x)) * up_proj(x)). Shared by qwen3_mlp.cu and qwen3_decoder_layer.cu.
// x: (m, hidden), gate/up weights: (inter, hidden), down weight: (hidden, inter), all bf16 row-major.
// m = batch * seq_len; the MLP acts on each token independently, so batch and sequence are flattened.
// Matmuls accumulate in fp32; h = silu(gate) * up is rounded to bf16 once, like the HF bf16 module's input to down_proj.
// down_proj uses linear_kernel from linear.cuh.
#pragma once
#include "linear.cuh"

// h = silu(x @ wg^T) * (x @ wu^T). x: (m, hidden), wg/wu: (inter, hidden), h: (m, inter). Same tiling as linear_kernel
// (the configuration for m from with_gate_up_tiles; ALIGN16 as in linear_kernel, n = inter, k = hidden).
// Grid: (ceil(m / BM), ceil(inter / BN)).
template <int BM, int BN, int BK, bool ALIGN16>
__tile_global__ void gate_up_silu_kernel(const bf16* __restrict__ x, const bf16* __restrict__ wg,
                                         const bf16* __restrict__ wu, bf16* __restrict__ h,
                                         int m, int inter, int hidden) {
    x = ct::assume_aligned(x, 16_ic);
    wg = ct::assume_aligned(wg, 16_ic);
    wu = ct::assume_aligned(wu, 16_ic);
    h = ct::assume_aligned(h, 16_ic);
    if constexpr (ALIGN16) {
        inter = ct::assume_divisible(inter, 16_ic);
        hidden = ct::assume_divisible(hidden, 16_ic);
    }
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{m, hidden}}, ct::shape<BM, BK>{}};
    auto wg_view = ct::partition_view{ct::tensor_span{wg, ct::extents{inter, hidden}}, ct::shape<BN, BK>{}};
    auto wu_view = ct::partition_view{ct::tensor_span{wu, ct::extents{inter, hidden}}, ct::shape<BN, BK>{}};
    auto h_view = ct::partition_view{ct::tensor_span{h, ct::extents{m, inter}}, ct::shape<BM, BN>{}};
    auto [bm, bn, bz] = ct::bid();

    auto gate = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();
    auto up = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();
    int num_k = (hidden + BK - 1) / BK;
    for (auto kb : ct::irange(0, num_k)) {
        auto x_tile = x_view.load_masked(bm, kb);
        auto wg_tile = wg_view.load_masked(bn, kb);
        auto wu_tile = wu_view.load_masked(bn, kb);
        gate = ct::mma(x_tile, ct::transpose(wg_tile), gate);
        up = ct::mma(x_tile, ct::transpose(wu_tile), up);
    }
    auto silu = gate / (1.0f + ct::exp(-gate));
    h_view.store_masked(ct::element_cast<bf16>(silu * up), bm, bn);
}

// gate_up_silu_kernel configurations for m rows. ALIGN16: m <= 127: 32 x 32 x 128 (final Stage 16 decode sweep: 1.4-1.7x
// faster than Stage 3c's 32 x 16 x 64 at m = 1-32, outputs bitwise equal; Stage 3c: BM <= 16 emits no tensor
// instructions), m >= 128: 128 x 128 x 64. Otherwise the Stage 3 tiles
// (the two accumulators spill at 4 x 16 and 8 x 16, so 3 <= m <= 16 uses 16 x 16): m = 1: 1 x 16 x 64; m = 2: 2 x 16 x 64; 3 <= m <= 16: 16 x 16 x 64; 17 <= m <= 127: 32 x 16 x 64; m >= 128:
// 128 x 128 x 64. STACK 0 except 128 x 128 x 64 (512 bytes per thread; known limitation, kept because E5 measured it
// 2.26x faster than the 32 x 64 x 64 tile on P4K).
template <bool ALIGN16, typename Launch>
inline void with_gate_up_tiles(int m, Launch&& launch) {
    if constexpr (ALIGN16) {
        if (m < LINEAR_LARGE_M) {
            launch(LinearTiles<32, 32, 128>{});
        } else {
            launch(LinearTiles<128, 128, LINEAR_BK>{});
        }
    } else if (m <= 1) {
        launch(LinearTiles<1, 16, LINEAR_BK>{});
    } else if (m <= 2) {
        launch(LinearTiles<2, 16, LINEAR_BK>{});
    } else if (m <= 16) {
        launch(LinearTiles<16, 16, LINEAR_BK>{});
    } else if (m < LINEAR_LARGE_M) {
        launch(LinearTiles<32, 16, LINEAR_BK>{});
    } else {
        launch(LinearTiles<128, 128, LINEAR_BK>{});
    }
}

// h is a caller-allocated (m, inter) bf16 scratch buffer.
inline void launch_qwen3_mlp(const bf16* x, const bf16* gate_w, const bf16* up_w, const bf16* down_w, bf16* h, bf16* out,
                             int m, int hidden, int inter) {
    with_align16(inter, hidden, [&](auto align16) {
        constexpr bool A = decltype(align16)::value;
        with_gate_up_tiles<A>(m, [&](auto tiles) {
            using T = decltype(tiles);
            dim3 grid((m + T::BM - 1) / T::BM, (inter + T::BN - 1) / T::BN);
            gate_up_silu_kernel<T::BM, T::BN, T::BK, A><<<grid, 1>>>(x, gate_w, up_w, h, m, inter, hidden);
        });
    });
    launch_linear(h, down_w, out, m, hidden, inter);
}
