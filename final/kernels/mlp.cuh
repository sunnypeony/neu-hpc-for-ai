// Qwen3MLP:  out = down_proj(silu(gate_proj(x)) * up_proj(x)). Shared by qwen3_mlp.cu and qwen3_decoder_layer.cu.
// x: (m, hidden), gate/up weights: (inter, hidden), down weight: (hidden, inter), all bf16 row-major.
// m = batch * seq_len; the MLP acts on each token independently, so batch and sequence are flattened.
// Matmuls accumulate in fp32; h = silu(gate) * up is rounded to bf16 once, like the HF bf16 module's input to down_proj.
// down_proj uses linear_kernel from linear.cuh.
#pragma once
#include "linear.cuh"

// h = silu(x @ wg^T) * (x @ wu^T). x: (m, hidden), wg/wu: (inter, hidden), h: (m, inter). Same tiling as linear_kernel
// (prefill or decode tiles, chosen by m in launch_qwen3_mlp).
// Grid: (ceil(m / BM), ceil(inter / BN)).
template <int BM, int BN, int BK>
__tile_global__ void gate_up_silu_kernel(const bf16* __restrict__ x, const bf16* __restrict__ wg,
                                         const bf16* __restrict__ wu, bf16* __restrict__ h,
                                         int m, int inter, int hidden) {
    x = ct::assume_aligned(x, 16_ic);
    wg = ct::assume_aligned(wg, 16_ic);
    wu = ct::assume_aligned(wu, 16_ic);
    h = ct::assume_aligned(h, 16_ic);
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

template <int BM, int BN, int BK>
inline void launch_gate_up_silu(const bf16* x, const bf16* gate_w, const bf16* up_w, bf16* h, int m, int hidden, int inter) {
    dim3 grid((m + BM - 1) / BM, (inter + BN - 1) / BN);
    gate_up_silu_kernel<BM, BN, BK><<<grid, 1>>>(x, gate_w, up_w, h, m, inter, hidden);
}

// h is a caller-allocated (m, inter) bf16 scratch buffer.
inline void launch_qwen3_mlp(const bf16* x, const bf16* gate_w, const bf16* up_w, const bf16* down_w, bf16* h, bf16* out,
                             int m, int hidden, int inter) {
    if (m <= 16) {
        launch_gate_up_silu<16, DECODE_BN, DECODE_BK>(x, gate_w, up_w, h, m, hidden, inter);
    } else if (m <= LINEAR_DECODE_M) {
        launch_gate_up_silu<32, DECODE_BN, DECODE_BK>(x, gate_w, up_w, h, m, hidden, inter);
    } else {
        launch_gate_up_silu<LINEAR_BM, LINEAR_BN, LINEAR_BK>(x, gate_w, up_w, h, m, hidden, inter);
    }
    launch_linear(h, down_w, out, m, hidden, inter);
}
