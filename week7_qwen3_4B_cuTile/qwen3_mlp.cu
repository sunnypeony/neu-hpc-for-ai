// Qwen3MLP in CUDA Tile C++:  out = down_proj(silu(gate_proj(x)) * up_proj(x))
// x: (m, hidden), gate/up weights: (inter, hidden), down weight: (hidden, inter), all bf16 row-major.
// m = batch * seq_len; the MLP acts on each token independently, so batch and sequence are flattened.
// Matmuls accumulate in fp32; h = silu(gate) * up is rounded to bf16 once, like the HF bf16 module's input to down_proj.
// down_proj uses linear_kernel from linear.cuh (shared with qwen3_attention.cu).
#include "linear.cuh"

// h = silu(x @ wg^T) * (x @ wu^T). x: (m, hidden), wg/wu: (inter, hidden), h: (m, inter). Same tiling as linear_kernel.
// Grid: (ceil(m / LINEAR_BM), ceil(inter / LINEAR_BN)).
__tile_global__ void gate_up_silu_kernel(const bf16* __restrict__ x, const bf16* __restrict__ wg,
                                         const bf16* __restrict__ wu, bf16* __restrict__ h,
                                         int m, int inter, int hidden) {
    x = ct::assume_aligned(x, 16_ic);
    wg = ct::assume_aligned(wg, 16_ic);
    wu = ct::assume_aligned(wu, 16_ic);
    h = ct::assume_aligned(h, 16_ic);
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{m, hidden}}, ct::shape<LINEAR_BM, LINEAR_BK>{}};
    auto wg_view = ct::partition_view{ct::tensor_span{wg, ct::extents{inter, hidden}}, ct::shape<LINEAR_BN, LINEAR_BK>{}};
    auto wu_view = ct::partition_view{ct::tensor_span{wu, ct::extents{inter, hidden}}, ct::shape<LINEAR_BN, LINEAR_BK>{}};
    auto h_view = ct::partition_view{ct::tensor_span{h, ct::extents{m, inter}}, ct::shape<LINEAR_BM, LINEAR_BN>{}};
    auto [bm, bn, bz] = ct::bid();

    auto gate = ct::zeros<ct::tile<float, ct::shape<LINEAR_BM, LINEAR_BN>>>();
    auto up = ct::zeros<ct::tile<float, ct::shape<LINEAR_BM, LINEAR_BN>>>();
    int num_k = (hidden + LINEAR_BK - 1) / LINEAR_BK;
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

// Returns a cudaError_t value; 0 means success. h is a caller-allocated (m, inter) bf16 scratch buffer.
extern "C" int qwen3_mlp(const void* x, const void* gate_w, const void* up_w, const void* down_w,
                         void* h, void* out, int m, int hidden, int inter) {
    dim3 grid_up((m + LINEAR_BM - 1) / LINEAR_BM, (inter + LINEAR_BN - 1) / LINEAR_BN);
    gate_up_silu_kernel<<<grid_up, 1>>>((const bf16*)x, (const bf16*)gate_w, (const bf16*)up_w, (bf16*)h,
                                        m, inter, hidden);
    launch_linear((const bf16*)h, (const bf16*)down_w, (bf16*)out, m, hidden, inter);
    return finish_launches();
}
