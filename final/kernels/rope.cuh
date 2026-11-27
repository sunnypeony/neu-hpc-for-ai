// Qwen3 rotary position embedding (default RoPE type), applied to one tensor (q or k).
// x, y: (tokens, heads, head_dim) row-major bf16, where tokens = batch * seq_len, i.e. the (batch, seq_len, heads, head_dim)
// layout after q_proj / k_proj, view and q_norm / k_norm, before the transpose. positions: (tokens,) int64.
// Pairing as in HF rotate_half: dimension i and i + head_dim/2 share the angle p * w_i, w_i = 1 / theta^(2i / head_dim):
//   y[i]              = x[i] * cos - x[i + head_dim/2] * sin
//   y[i + head_dim/2] = x[i + head_dim/2] * cos + x[i] * sin
// Precision: inv_freq, angle, cos/sin and the rotation in fp32, rounded to bf16 once.
// Rope scaling (YaRN): the caller passes inv_freq (head_dim / 2 fp32 values, HF's _compute_yarn_parameters) and the
// attention scaling applied to cos and sin in fp32 (HF multiplies its fp32 cos / sin by it before rounding them to bf16).
// Plain RoPE: inv_freq = nullptr (computed in the kernel as theta^(-2i / head_dim)) and scale 1.
#pragma once
#include "common.cuh"

// RoPE parameters passed through the call sequences: theta, and for rope scaling the inv_freq table (device, head_dim / 2
// floats) and the attention scaling. Rope{theta, nullptr, 1.0f} is plain RoPE.
struct Rope {
    float theta;
    const float* inv_freq;
    float scale;
};

constexpr int ROPE_BH = 8;   // heads per block
constexpr int ROPE_BD = 64;  // columns of each half per tile; a half longer than ROPE_BD is covered by several tiles

// Grid: (tokens, ceil(heads / ROPE_BH)). Each block rotates ROPE_BH heads of one token; x is viewed as (tokens, heads, 2, half)
// so that block index 0 / 1 on the third dimension selects the first / second half of head_dim.
__tile_global__ void rope_kernel(const bf16* __restrict__ x, const long long* __restrict__ positions, bf16* __restrict__ y,
                                 int tokens, int heads, int head_dim, float theta, const float* __restrict__ inv_freq_table,
                                 float scale) {
    x = ct::assume_aligned(x, 16_ic);
    y = ct::assume_aligned(y, 16_ic);
    int half = head_dim / 2;
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{tokens, heads, 2, half}}, ct::shape<1, ROPE_BH, 1, ROPE_BD>{}};
    auto y_view = ct::partition_view{ct::tensor_span{y, ct::extents{tokens, heads, 2, half}}, ct::shape<1, ROPE_BH, 1, ROPE_BD>{}};
    int t = ct::bid().x;
    int hb = ct::bid().y;
    float p = static_cast<float>(positions[t]);
    int num_d = (half + ROPE_BD - 1) / ROPE_BD;

    for (auto db : ct::irange(0, num_d)) {
        auto i = db * ROPE_BD + ct::iota<ct::tile<int, ct::shape<1, ROPE_BD>>>();
        auto exponent = ct::element_cast<float>(2 * i) / static_cast<float>(head_dim);
        auto inv_freq = 1.0f / ct::pow(ct::full<ct::tile<float, ct::shape<1, ROPE_BD>>>(theta), exponent);
        if (inv_freq_table != nullptr) {
            auto table_view = ct::partition_view{ct::tensor_span{inv_freq_table, ct::extents{half}}, ct::shape<ROPE_BD>{}};
            inv_freq = ct::reshape<ct::shape<1, ROPE_BD>>(table_view.load_masked(db));
        }
        auto angle = p * inv_freq;
        auto c = ct::cos(angle) * scale;
        auto s = ct::sin(angle) * scale;

        auto x1 = ct::element_cast<float>(ct::reshape<ct::shape<ROPE_BH, ROPE_BD>>(x_view.load_masked(t, hb, 0, db)));
        auto x2 = ct::element_cast<float>(ct::reshape<ct::shape<ROPE_BH, ROPE_BD>>(x_view.load_masked(t, hb, 1, db)));
        auto y1 = x1 * c - x2 * s;
        auto y2 = x2 * c + x1 * s;
        y_view.store_masked(ct::reshape<ct::shape<1, ROPE_BH, 1, ROPE_BD>>(ct::element_cast<bf16>(y1)), t, hb, 0, db);
        y_view.store_masked(ct::reshape<ct::shape<1, ROPE_BH, 1, ROPE_BD>>(ct::element_cast<bf16>(y2)), t, hb, 1, db);
    }
}

inline void launch_rope(const bf16* x, const long long* positions, bf16* y, int tokens, int heads, int head_dim, Rope rope) {
    dim3 grid(tokens, (heads + ROPE_BH - 1) / ROPE_BH);
    rope_kernel<<<grid, 1>>>(x, positions, y, tokens, heads, head_dim, rope.theta, rope.inv_freq, rope.scale);
}
