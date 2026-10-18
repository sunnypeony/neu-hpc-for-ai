// Qwen3 rotary position embedding (default RoPE type) in CUDA Tile C++, applied to one tensor (q or k).
// x, out: (tokens, heads, head_dim) row-major bf16, where tokens = batch * seq_len, i.e. the (batch, seq_len, heads, head_dim)
// layout after q_proj / k_proj, view and q_norm / k_norm, before the transpose. positions: (tokens,) int64.
// Pairing as in HF rotate_half: dimension i and i + head_dim/2 share the angle p * w_i, w_i = 1 / theta^(2i / head_dim):
//   out[i]            = x[i] * cos - x[i + head_dim/2] * sin
//   out[i + head_dim/2] = x[i + head_dim/2] * cos + x[i] * sin
// Precision: inv_freq, angle, cos/sin and the rotation in fp32, rounded to bf16 once.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "cuda_tile.h"

namespace ct = cuda::tiles;
using namespace ct::literals;
using bf16 = __nv_bfloat16;

constexpr int BH = 8;   // heads per block
constexpr int BD = 64;  // columns of each half per tile; a half longer than BD is covered by several tiles

// Grid: (tokens, ceil(heads / BH)). Each block rotates BH heads of one token; x is viewed as (tokens, heads, 2, half)
// so that block index 0 / 1 on the third dimension selects the first / second half of head_dim.
__tile_global__ void rope_kernel(const bf16* __restrict__ x, const long long* __restrict__ positions, bf16* __restrict__ y,
                                 int tokens, int heads, int head_dim, float theta) {
    x = ct::assume_aligned(x, 16_ic);
    y = ct::assume_aligned(y, 16_ic);
    int half = head_dim / 2;
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{tokens, heads, 2, half}}, ct::shape<1, BH, 1, BD>{}};
    auto y_view = ct::partition_view{ct::tensor_span{y, ct::extents{tokens, heads, 2, half}}, ct::shape<1, BH, 1, BD>{}};
    int t = ct::bid().x;
    int hb = ct::bid().y;
    float p = static_cast<float>(positions[t]);
    int num_d = (half + BD - 1) / BD;

    for (auto db : ct::irange(0, num_d)) {
        auto i = db * BD + ct::iota<ct::tile<int, ct::shape<1, BD>>>();
        auto exponent = ct::element_cast<float>(2 * i) / static_cast<float>(head_dim);
        auto inv_freq = 1.0f / ct::pow(ct::full<ct::tile<float, ct::shape<1, BD>>>(theta), exponent);
        auto angle = p * inv_freq;
        auto c = ct::cos(angle);
        auto s = ct::sin(angle);

        auto x1 = ct::element_cast<float>(ct::reshape<ct::shape<BH, BD>>(x_view.load_masked(t, hb, 0, db)));
        auto x2 = ct::element_cast<float>(ct::reshape<ct::shape<BH, BD>>(x_view.load_masked(t, hb, 1, db)));
        auto y1 = x1 * c - x2 * s;
        auto y2 = x2 * c + x1 * s;
        y_view.store_masked(ct::reshape<ct::shape<1, BH, 1, BD>>(ct::element_cast<bf16>(y1)), t, hb, 0, db);
        y_view.store_masked(ct::reshape<ct::shape<1, BH, 1, BD>>(ct::element_cast<bf16>(y2)), t, hb, 1, db);
    }
}

// Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_rope(const void* x, const void* positions, void* out, int tokens, int heads, int head_dim, float theta) {
    dim3 grid(tokens, (heads + BH - 1) / BH);
    rope_kernel<<<grid, 1>>>((const bf16*)x, (const long long*)positions, (bf16*)out, tokens, heads, head_dim, theta);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    return cudaDeviceSynchronize();
}
