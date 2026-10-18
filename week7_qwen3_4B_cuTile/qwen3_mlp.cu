// Qwen3MLP in CUDA Tile C++:  out = down_proj(silu(gate_proj(x)) * up_proj(x))
// x: (m, hidden), gate/up weights: (inter, hidden), down weight: (hidden, inter), all bf16 row-major.
// m = batch * seq_len; the MLP acts on each token independently, so batch and sequence are flattened.
// Matmuls accumulate in fp32; h = silu(gate) * up is rounded to bf16 once, like the HF bf16 module's input to down_proj.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "cuda_tile.h"

namespace ct = cuda::tiles;
using namespace ct::literals;
using bf16 = __nv_bfloat16;

constexpr int BM = 32;  // rows (tokens) per block
constexpr int BN = 64;  // output features per block
constexpr int BK = 64;  // reduction step

// Reusable: y = x @ w^T  (nn.Linear without bias). x: (m, k), w: (n, k), y: (m, n).
// Grid: (ceil(m / BM), ceil(n / BN)).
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

// h = silu(x @ wg^T) * (x @ wu^T). x: (m, hidden), wg/wu: (inter, hidden), h: (m, inter).
// Grid: (ceil(m / BM), ceil(inter / BN)).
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

// Returns a cudaError_t value; 0 means success. h is a caller-allocated (m, inter) bf16 scratch buffer.
extern "C" int qwen3_mlp(const void* x, const void* gate_w, const void* up_w, const void* down_w,
                         void* h, void* out, int m, int hidden, int inter) {
    dim3 grid_up((m + BM - 1) / BM, (inter + BN - 1) / BN);
    gate_up_silu_kernel<<<grid_up, 1>>>((const bf16*)x, (const bf16*)gate_w, (const bf16*)up_w, (bf16*)h,
                                        m, inter, hidden);
    dim3 grid_down((m + BM - 1) / BM, (hidden + BN - 1) / BN);
    linear_kernel<<<grid_down, 1>>>((const bf16*)h, (const bf16*)down_w, (bf16*)out, m, hidden, inter);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    return cudaDeviceSynchronize();
}
