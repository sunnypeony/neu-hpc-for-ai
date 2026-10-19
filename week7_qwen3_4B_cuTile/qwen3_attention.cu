// Qwen3Attention in CUDA Tile C++, two entry points:
//   qwen3_attention_core: the fused attention alone (HF eager_attention_forward with dropout 0);
//   qwen3_attention: the whole module, q/k/v_proj -> q_norm/k_norm -> RoPE -> fused attention -> o_proj.
// The projections, norms and RoPE reuse linear.cuh, rmsnorm.cuh and rope.cuh (the same kernels as qwen3_mlp.cu,
// qwen3_rmsnorm.cu and qwen3_rope.cu). All tensors are bf16 row-major in the (batch, seq_len, heads, head_dim) layout
// that the projections produce, so no transpose is needed anywhere; attention_mask is the 2-d (batch, seq_len) int64
// mask, 1 for valid tokens and 0 for (left) padding.
#include <cfloat>

#include "linear.cuh"
#include "rmsnorm.cuh"
#include "rope.cuh"

constexpr int ATTN_BR = 64;  // queries per block
constexpr int ATTN_BC = 64;  // keys per KV tile

// Fused attention: QK^T, scaling, causal + padding mask, online softmax and PV in one kernel; no seq_len x seq_len
// buffer exists in global memory. q, out: (batch, seq_len, q_heads, D); k, v: (batch, seq_len, kv_heads, D); mask: (batch, seq_len).
// Grid: (ceil(seq_len / ATTN_BR), q_heads, batch). Each block owns ATTN_BR queries of one head and loops over all KV tiles.
// GQA: q head h reads kv head h / (q_heads / kv_heads), as HF repeat_kv does, without materializing the repeat.
// A query with no allowed key (a left-pad query) gets l = 0 and outputs 0.
// Precision: scores, softmax and the PV accumulation in fp32, rounded to bf16 once.
template <int D>
__tile_global__ void attention_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
                                      const long long* __restrict__ mask, bf16* __restrict__ out,
                                      int batch, int seq_len, int q_heads, int kv_heads, float scale) {
    using scores_tile = ct::tile<float, ct::shape<ATTN_BR, ATTN_BC>>;
    using rows_tile = ct::tile<float, ct::shape<ATTN_BR, 1>>;
    using out_tile = ct::tile<float, ct::shape<ATTN_BR, D>>;
    q = ct::assume_aligned(q, 16_ic);
    k = ct::assume_aligned(k, 16_ic);
    v = ct::assume_aligned(v, 16_ic);
    out = ct::assume_aligned(out, 16_ic);
    auto q_view = ct::partition_view{ct::tensor_span{q, ct::extents{batch, seq_len, q_heads, D}}, ct::shape<1, ATTN_BR, 1, D>{}};
    auto k_view = ct::partition_view{ct::tensor_span{k, ct::extents{batch, seq_len, kv_heads, D}}, ct::shape<1, ATTN_BC, 1, D>{}};
    auto v_view = ct::partition_view{ct::tensor_span{v, ct::extents{batch, seq_len, kv_heads, D}}, ct::shape<1, ATTN_BC, 1, D>{}};
    auto mask_view = ct::partition_view{ct::tensor_span{mask, ct::extents{batch, seq_len}}, ct::shape<1, ATTN_BC>{}};
    auto out_view = ct::partition_view{ct::tensor_span{out, ct::extents{batch, seq_len, q_heads, D}}, ct::shape<1, ATTN_BR, 1, D>{}};
    int qb = ct::bid().x;
    int h = ct::bid().y;
    int b = ct::bid().z;
    int kv_h = h / (q_heads / kv_heads);
    int num_kv = (seq_len + ATTN_BC - 1) / ATTN_BC;

    auto q_tile = ct::reshape<ct::shape<ATTN_BR, D>>(q_view.load_masked(b, qb, h, 0));
    auto q_idx = qb * ATTN_BR + ct::iota<ct::tile<int, ct::shape<ATTN_BR, 1>>>();
    auto m = ct::full<rows_tile>(-FLT_MAX);
    auto l = ct::zeros<rows_tile>();
    auto acc = ct::zeros<out_tile>();

    for (auto kb : ct::irange(0, num_kv)) {
        auto k_tile = ct::reshape<ct::shape<ATTN_BC, D>>(k_view.load_masked(b, kb, kv_h, 0));
        auto v_tile = ct::reshape<ct::shape<ATTN_BC, D>>(v_view.load_masked(b, kb, kv_h, 0));
        // Keys past seq_len load mask 0, so the padding test also drops them.
        auto key_valid = mask_view.load_masked(b, kb) != 0;
        auto k_idx = kb * ATTN_BC + ct::iota<ct::tile<int, ct::shape<1, ATTN_BC>>>();
        auto allowed = (k_idx <= q_idx) & key_valid;

        auto scores = ct::mma(q_tile, ct::transpose(k_tile), ct::zeros<scores_tile>()) * scale;
        scores = ct::select(allowed, scores, ct::full<scores_tile>(-FLT_MAX));
        auto new_m = ct::max(m, ct::reduce_max(scores, 1_ic));
        auto alpha = ct::exp(m - new_m);
        // Masked keys get p = 0 explicitly: in a fully masked row new_m is -FLT_MAX and exp(scores - new_m) would be 1.
        auto p = ct::select(allowed, ct::exp(scores - new_m), ct::zeros<scores_tile>());
        acc = acc * alpha + ct::matmul(p, ct::element_cast<float>(v_tile));
        l = l * alpha + ct::sum(p, 1_ic);
        m = new_m;
    }

    auto o = ct::select(l > 0.0f, acc / l, ct::zeros<out_tile>());
    out_view.store_masked(ct::reshape<ct::shape<1, ATTN_BR, 1, D>>(ct::element_cast<bf16>(o)), b, qb, h, 0);
}

// head_dim is a tile dimension and must be known at compile time: 128 (Qwen3) or 64.
inline void launch_attention(const bf16* q, const bf16* k, const bf16* v, const long long* mask, bf16* out,
                             int batch, int seq_len, int q_heads, int kv_heads, int head_dim, float scale) {
    dim3 grid((seq_len + ATTN_BR - 1) / ATTN_BR, q_heads, batch);
    if (head_dim == 64) {
        attention_kernel<64><<<grid, 1>>>(q, k, v, mask, out, batch, seq_len, q_heads, kv_heads, scale);
    } else {
        attention_kernel<128><<<grid, 1>>>(q, k, v, mask, out, batch, seq_len, q_heads, kv_heads, scale);
    }
}

// Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_attention_core(const void* q, const void* k, const void* v, const void* mask, void* out,
                                    int batch, int seq_len, int q_heads, int kv_heads, int head_dim, float scale) {
    launch_attention((const bf16*)q, (const bf16*)k, (const bf16*)v, (const long long*)mask, (bf16*)out,
                     batch, seq_len, q_heads, kv_heads, head_dim, scale);
    return finish_launches();
}

// x: (batch, seq_len, hidden); positions, mask: (batch, seq_len) int64; out: (batch, seq_len, hidden).
// Caller-allocated scratch buffers: q, q_tmp, attn: (batch, seq_len, q_heads * head_dim); k, k_tmp, v: (batch, seq_len, kv_heads * head_dim).
// The projections write q, k; the norms write q_tmp, k_tmp; RoPE writes back into q, k.
// Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_attention(const void* x, const void* q_w, const void* k_w, const void* v_w, const void* o_w,
                               const void* q_norm_w, const void* k_norm_w, const void* positions, const void* mask,
                               void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* out,
                               int batch, int seq_len, int hidden, int q_heads, int kv_heads, int head_dim,
                               float eps, float theta, float scale) {
    int tokens = batch * seq_len;
    int q_dim = q_heads * head_dim;
    int kv_dim = kv_heads * head_dim;
    launch_linear((const bf16*)x, (const bf16*)q_w, (bf16*)q, tokens, q_dim, hidden);
    launch_linear((const bf16*)x, (const bf16*)k_w, (bf16*)k, tokens, kv_dim, hidden);
    launch_linear((const bf16*)x, (const bf16*)v_w, (bf16*)v, tokens, kv_dim, hidden);
    launch_rmsnorm((const bf16*)q, (const bf16*)q_norm_w, (bf16*)q_tmp, tokens * q_heads, head_dim, eps);
    launch_rmsnorm((const bf16*)k, (const bf16*)k_norm_w, (bf16*)k_tmp, tokens * kv_heads, head_dim, eps);
    launch_rope((const bf16*)q_tmp, (const long long*)positions, (bf16*)q, tokens, q_heads, head_dim, theta);
    launch_rope((const bf16*)k_tmp, (const long long*)positions, (bf16*)k, tokens, kv_heads, head_dim, theta);
    launch_attention((const bf16*)q, (const bf16*)k, (const bf16*)v, (const long long*)mask, (bf16*)attn,
                     batch, seq_len, q_heads, kv_heads, head_dim, scale);
    launch_linear((const bf16*)attn, (const bf16*)o_w, (bf16*)out, tokens, hidden, q_dim);
    return finish_launches();
}
