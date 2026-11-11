// Qwen3Attention: the fused attention kernels and the whole-module call sequences
// q/k/v_proj -> q_norm/k_norm -> RoPE -> fused attention -> o_proj, without a KV cache (attention_kernel), with a
// contiguous one (kv_store_kernel + kv_attention_kernel) and with a paged one (paged_store_kernel + paged_attention_kernel).
// Shared by qwen3_attention.cu, qwen3_kv_attention.cu, qwen3_paged_attention.cu and decoder_layer.cuh.
// The projections, norms and RoPE reuse linear.cuh, rmsnorm.cuh and rope.cuh. All tensors are bf16 row-major in the
// (batch, seq_len, heads, head_dim) layout that the projections produce, so no transpose is needed anywhere;
// attention_mask is the 2-d (batch, seq_len) int64 mask, 1 for valid tokens and 0 for (left) padding.
#pragma once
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

// KV cache layout (one K and one V per layer): (batch, kv_heads, max_len, D) bf16; slot s of row b holds the key/value of
// the token at column s of the left-padded sequence (pad slots included, masked by mask). K is stored after k_norm and RoPE.

// cache[b, h, start + i, :] = x[b, i, h, :]. x: (batch, q_len, kv_heads, D), the layout the projections produce.
// Grid: (q_len, kv_heads, batch), one D-vector per block. A copy; no rounding.
template <int D>
__tile_global__ void kv_store_kernel(const bf16* __restrict__ x, bf16* __restrict__ cache,
                                     int batch, int q_len, int kv_heads, int start, int max_len) {
    x = ct::assume_aligned(x, 16_ic);
    cache = ct::assume_aligned(cache, 16_ic);
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{batch, q_len, kv_heads, D}}, ct::shape<1, 1, 1, D>{}};
    auto cache_view = ct::partition_view{ct::tensor_span{cache, ct::extents{batch, kv_heads, max_len, D}}, ct::shape<1, 1, 1, D>{}};
    int i = ct::bid().x;
    int h = ct::bid().y;
    int b = ct::bid().z;
    cache_view.store_masked(x_view.load_masked(b, i, h, 0), b, h, start + i, 0);
}

// Fused attention over a KV cache, the same algorithm and precision as attention_kernel: the q_len new queries are at slots
// kv_len - q_len .. kv_len - 1 (prefill: q_len = kv_len; decode: q_len = 1); query i may see key slot s when
// s <= kv_len - q_len + i and mask[b, s] != 0. q, out: (batch, q_len, q_heads, D); k_cache, v_cache: (batch, kv_heads,
// max_len, D) with slots < kv_len filled; mask: (batch, max_len). Grid: (ceil(q_len / ATTN_BR), q_heads, batch).
template <int D>
__tile_global__ void kv_attention_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k_cache,
                                         const bf16* __restrict__ v_cache, const long long* __restrict__ mask,
                                         bf16* __restrict__ out, int batch, int q_len, int kv_len, int max_len,
                                         int q_heads, int kv_heads, float scale) {
    using scores_tile = ct::tile<float, ct::shape<ATTN_BR, ATTN_BC>>;
    using rows_tile = ct::tile<float, ct::shape<ATTN_BR, 1>>;
    using out_tile = ct::tile<float, ct::shape<ATTN_BR, D>>;
    q = ct::assume_aligned(q, 16_ic);
    k_cache = ct::assume_aligned(k_cache, 16_ic);
    v_cache = ct::assume_aligned(v_cache, 16_ic);
    out = ct::assume_aligned(out, 16_ic);
    auto q_view = ct::partition_view{ct::tensor_span{q, ct::extents{batch, q_len, q_heads, D}}, ct::shape<1, ATTN_BR, 1, D>{}};
    auto k_view = ct::partition_view{ct::tensor_span{k_cache, ct::extents{batch, kv_heads, max_len, D}}, ct::shape<1, 1, ATTN_BC, D>{}};
    auto v_view = ct::partition_view{ct::tensor_span{v_cache, ct::extents{batch, kv_heads, max_len, D}}, ct::shape<1, 1, ATTN_BC, D>{}};
    auto mask_view = ct::partition_view{ct::tensor_span{mask, ct::extents{batch, max_len}}, ct::shape<1, ATTN_BC>{}};
    auto out_view = ct::partition_view{ct::tensor_span{out, ct::extents{batch, q_len, q_heads, D}}, ct::shape<1, ATTN_BR, 1, D>{}};
    int qb = ct::bid().x;
    int h = ct::bid().y;
    int b = ct::bid().z;
    int kv_h = h / (q_heads / kv_heads);
    int num_kv = (kv_len + ATTN_BC - 1) / ATTN_BC;

    auto q_tile = ct::reshape<ct::shape<ATTN_BR, D>>(q_view.load_masked(b, qb, h, 0));
    auto q_slot = (kv_len - q_len) + qb * ATTN_BR + ct::iota<ct::tile<int, ct::shape<ATTN_BR, 1>>>();
    auto m = ct::full<rows_tile>(-FLT_MAX);
    auto l = ct::zeros<rows_tile>();
    auto acc = ct::zeros<out_tile>();

    for (auto kb : ct::irange(0, num_kv)) {
        auto k_tile = ct::reshape<ct::shape<ATTN_BC, D>>(k_view.load_masked(b, kv_h, kb, 0));
        auto v_tile = ct::reshape<ct::shape<ATTN_BC, D>>(v_view.load_masked(b, kv_h, kb, 0));
        auto key_valid = mask_view.load_masked(b, kb) != 0;
        auto k_slot = kb * ATTN_BC + ct::iota<ct::tile<int, ct::shape<1, ATTN_BC>>>();
        // k_slot <= q_slot also keeps the slots >= kv_len out (q_slot < kv_len).
        auto allowed = (k_slot <= q_slot) & key_valid;

        auto scores = ct::mma(q_tile, ct::transpose(k_tile), ct::zeros<scores_tile>()) * scale;
        scores = ct::select(allowed, scores, ct::full<scores_tile>(-FLT_MAX));
        auto new_m = ct::max(m, ct::reduce_max(scores, 1_ic));
        auto alpha = ct::exp(m - new_m);
        auto p = ct::select(allowed, ct::exp(scores - new_m), ct::zeros<scores_tile>());
        acc = acc * alpha + ct::matmul(p, ct::element_cast<float>(v_tile));
        l = l * alpha + ct::sum(p, 1_ic);
        m = new_m;
    }

    auto o = ct::select(l > 0.0f, acc / l, ct::zeros<out_tile>());
    out_view.store_masked(ct::reshape<ct::shape<1, ATTN_BR, 1, D>>(ct::element_cast<bf16>(o)), b, qb, h, 0);
}

inline void launch_kv_store(const bf16* x, bf16* cache, int batch, int q_len, int kv_heads, int head_dim, int start, int max_len) {
    dim3 grid(q_len, kv_heads, batch);
    if (head_dim == 64) {
        kv_store_kernel<64><<<grid, 1>>>(x, cache, batch, q_len, kv_heads, start, max_len);
    } else {
        kv_store_kernel<128><<<grid, 1>>>(x, cache, batch, q_len, kv_heads, start, max_len);
    }
}

inline void launch_kv_attention(const bf16* q, const bf16* k_cache, const bf16* v_cache, const long long* mask, bf16* out,
                                int batch, int q_len, int kv_len, int max_len, int q_heads, int kv_heads, int head_dim,
                                float scale) {
    dim3 grid((q_len + ATTN_BR - 1) / ATTN_BR, q_heads, batch);
    if (head_dim == 64) {
        kv_attention_kernel<64><<<grid, 1>>>(q, k_cache, v_cache, mask, out, batch, q_len, kv_len, max_len, q_heads, kv_heads, scale);
    } else {
        kv_attention_kernel<128><<<grid, 1>>>(q, k_cache, v_cache, mask, out, batch, q_len, kv_len, max_len, q_heads, kv_heads, scale);
    }
}

// Paged KV cache: a block pool per layer for K and one for V, each (num_blocks, kv_heads, KV_BLOCK, D) bf16, holding only
// valid tokens (no padding); K after k_norm and RoPE. Row b's token at logical slot s (= its position id) is in physical
// block block_table[b, s / KV_BLOCK] at offset s % KV_BLOCK. block_table: (batch, max_blocks) int32; seq_lens: (batch,)
// int32, the tokens stored for row b after this step's writes.
// KV_BLOCK = ATTN_BC: one KV tile of the attention loop is one physical block, loaded by one tile load.
constexpr int KV_BLOCK = ATTN_BC;

// Writes the valid new tokens: x[b, i] (q_mask[b, i] != 0) goes to logical slot positions[b, i] of row b.
// x: (batch, q_len, kv_heads, D); positions, q_mask: (batch, q_len) int64. Grid: (q_len, kv_heads, batch). A copy.
template <int D>
__tile_global__ void paged_store_kernel(const bf16* __restrict__ x, bf16* __restrict__ pool, const int* __restrict__ block_table,
                                        const long long* __restrict__ positions, const long long* __restrict__ q_mask,
                                        int batch, int q_len, int kv_heads, int num_blocks, int max_blocks) {
    x = ct::assume_aligned(x, 16_ic);
    pool = ct::assume_aligned(pool, 16_ic);
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{batch, q_len, kv_heads, D}}, ct::shape<1, 1, 1, D>{}};
    auto pool_view = ct::partition_view{ct::tensor_span{pool, ct::extents{num_blocks, kv_heads, KV_BLOCK, D}}, ct::shape<1, 1, 1, D>{}};
    int i = ct::bid().x;
    int h = ct::bid().y;
    int b = ct::bid().z;
    if (q_mask[b * q_len + i] != 0) {
        int slot = positions[b * q_len + i];
        int block = block_table[b * max_blocks + slot / KV_BLOCK];
        pool_view.store_masked(x_view.load_masked(b, i, h, 0), block, h, slot % KV_BLOCK, 0);
    }
}

// Fused attention over a paged KV cache: QK^T, scaling, mask, online softmax and PV in one kernel, one KV tile = one block
// of the row's block table. Query (b, i) at logical position positions[b, i] may see logical key slot s when
// s <= positions[b, i] and s < seq_lens[b]; a query with q_mask 0 (left padding of a prefill) sees nothing and outputs 0.
// Causal skip: the KV loop stops after the block of the largest position among the query block's valid queries (and never
// beyond seq_lens[b]); a query block of left padding only reads no KV block.
// Precision: scores, running max, exponentials, l and the PV accumulator in fp32; p is rounded to bf16 for the PV MMA
// (bf16 operands, fp32 accumulator); the output is rounded to bf16 once. (An fp32 PV made the compiler spill 6336 bytes
// of stack per thread, final Stage 0 Step 11.)
// q, out: (batch, q_len, q_heads, D); k_pool, v_pool: this layer's pools. Grid: (ceil(q_len / ATTN_BR), q_heads, batch).
template <int D>
__tile_global__ void paged_attention_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k_pool,
                                            const bf16* __restrict__ v_pool, const int* __restrict__ block_table,
                                            const int* __restrict__ seq_lens, const long long* __restrict__ positions,
                                            const long long* __restrict__ q_mask, bf16* __restrict__ out,
                                            int batch, int q_len, int num_blocks, int max_blocks, int q_heads, int kv_heads,
                                            float scale) {
    using scores_tile = ct::tile<float, ct::shape<ATTN_BR, KV_BLOCK>>;
    using rows_tile = ct::tile<float, ct::shape<ATTN_BR, 1>>;
    using out_tile = ct::tile<float, ct::shape<ATTN_BR, D>>;
    q = ct::assume_aligned(q, 16_ic);
    k_pool = ct::assume_aligned(k_pool, 16_ic);
    v_pool = ct::assume_aligned(v_pool, 16_ic);
    out = ct::assume_aligned(out, 16_ic);
    auto q_view = ct::partition_view{ct::tensor_span{q, ct::extents{batch, q_len, q_heads, D}}, ct::shape<1, ATTN_BR, 1, D>{}};
    auto k_view = ct::partition_view{ct::tensor_span{k_pool, ct::extents{num_blocks, kv_heads, KV_BLOCK, D}}, ct::shape<1, 1, KV_BLOCK, D>{}};
    auto v_view = ct::partition_view{ct::tensor_span{v_pool, ct::extents{num_blocks, kv_heads, KV_BLOCK, D}}, ct::shape<1, 1, KV_BLOCK, D>{}};
    auto pos_view = ct::partition_view{ct::tensor_span{positions, ct::extents{batch, q_len}}, ct::shape<1, ATTN_BR>{}};
    auto q_mask_view = ct::partition_view{ct::tensor_span{q_mask, ct::extents{batch, q_len}}, ct::shape<1, ATTN_BR>{}};
    auto out_view = ct::partition_view{ct::tensor_span{out, ct::extents{batch, q_len, q_heads, D}}, ct::shape<1, ATTN_BR, 1, D>{}};
    int qb = ct::bid().x;
    int h = ct::bid().y;
    int b = ct::bid().z;
    int kv_h = h / (q_heads / kv_heads);
    int seq_len = seq_lens[b];

    auto q_tile = ct::reshape<ct::shape<ATTN_BR, D>>(q_view.load_masked(b, qb, h, 0));
    auto q_pos = ct::element_cast<int>(ct::reshape<ct::shape<ATTN_BR, 1>>(pos_view.load_masked(b, qb)));
    // Rows past q_len load q_mask 0 (zero padding), so they are not valid.
    auto q_valid = ct::reshape<ct::shape<ATTN_BR, 1>>(q_mask_view.load_masked(b, qb)) != 0;
    // Keys visible to some valid query of the block: slots 0 .. last_pos (-1: no valid query), never past seq_len.
    int last_pos{ct::reduce_max(ct::select(q_valid, q_pos, ct::full<ct::tile<int, ct::shape<ATTN_BR, 1>>>(-1)), 0_ic)};
    int visible = last_pos + 1 < seq_len ? last_pos + 1 : seq_len;
    int num_kv = (visible + KV_BLOCK - 1) / KV_BLOCK;
    auto m = ct::full<rows_tile>(-FLT_MAX);
    auto l = ct::zeros<rows_tile>();
    auto acc = ct::zeros<out_tile>();

    for (auto j : ct::irange(0, num_kv)) {
        int block = block_table[b * max_blocks + j];
        auto k_tile = ct::reshape<ct::shape<KV_BLOCK, D>>(k_view.load_masked(block, kv_h, 0, 0));
        auto v_tile = ct::reshape<ct::shape<KV_BLOCK, D>>(v_view.load_masked(block, kv_h, 0, 0));
        auto k_slot = j * KV_BLOCK + ct::iota<ct::tile<int, ct::shape<1, KV_BLOCK>>>();
        auto allowed = (k_slot <= q_pos) & (k_slot < seq_len) & q_valid;

        auto scores = ct::mma(q_tile, ct::transpose(k_tile), ct::zeros<scores_tile>()) * scale;
        scores = ct::select(allowed, scores, ct::full<scores_tile>(-FLT_MAX));
        auto new_m = ct::max(m, ct::reduce_max(scores, 1_ic));
        auto alpha = ct::exp(m - new_m);
        auto p = ct::select(allowed, ct::exp(scores - new_m), ct::zeros<scores_tile>());
        // l sums the fp32 p; PV uses p rounded to bf16.
        acc = ct::mma(ct::element_cast<bf16>(p), v_tile, acc * alpha);
        l = l * alpha + ct::sum(p, 1_ic);
        m = new_m;
    }

    auto o = ct::select(l > 0.0f, acc / l, ct::zeros<out_tile>());
    out_view.store_masked(ct::reshape<ct::shape<1, ATTN_BR, 1, D>>(ct::element_cast<bf16>(o)), b, qb, h, 0);
}

inline void launch_paged_store(const bf16* x, bf16* pool, const int* block_table, const long long* positions,
                               const long long* q_mask, int batch, int q_len, int kv_heads, int head_dim, int num_blocks,
                               int max_blocks) {
    dim3 grid(q_len, kv_heads, batch);
    if (head_dim == 64) {
        paged_store_kernel<64><<<grid, 1>>>(x, pool, block_table, positions, q_mask, batch, q_len, kv_heads, num_blocks, max_blocks);
    } else {
        paged_store_kernel<128><<<grid, 1>>>(x, pool, block_table, positions, q_mask, batch, q_len, kv_heads, num_blocks, max_blocks);
    }
}

inline void launch_paged_attention(const bf16* q, const bf16* k_pool, const bf16* v_pool, const int* block_table,
                                   const int* seq_lens, const long long* positions, const long long* q_mask, bf16* out,
                                   int batch, int q_len, int num_blocks, int max_blocks, int q_heads, int kv_heads,
                                   int head_dim, float scale) {
    dim3 grid((q_len + ATTN_BR - 1) / ATTN_BR, q_heads, batch);
    if (head_dim == 64) {
        paged_attention_kernel<64><<<grid, 1>>>(q, k_pool, v_pool, block_table, seq_lens, positions, q_mask, out,
                                                batch, q_len, num_blocks, max_blocks, q_heads, kv_heads, scale);
    } else {
        paged_attention_kernel<128><<<grid, 1>>>(q, k_pool, v_pool, block_table, seq_lens, positions, q_mask, out,
                                                 batch, q_len, num_blocks, max_blocks, q_heads, kv_heads, scale);
    }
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

// q/k/v_proj -> q_norm/k_norm -> RoPE over tokens rows of x (tokens, hidden); positions: (tokens,) int64.
// The projections write q, k; the norms write q_tmp, k_tmp; RoPE writes back into q, k; v is v_proj's output.
inline void launch_qkv(const bf16* x, const bf16* q_w, const bf16* k_w, const bf16* v_w, const bf16* q_norm_w,
                       const bf16* k_norm_w, const long long* positions, bf16* q, bf16* k, bf16* v, bf16* q_tmp, bf16* k_tmp,
                       int tokens, int hidden, int q_heads, int kv_heads, int head_dim, float eps, float theta) {
    int q_dim = q_heads * head_dim;
    int kv_dim = kv_heads * head_dim;
    launch_linear(x, q_w, q, tokens, q_dim, hidden);
    launch_linear(x, k_w, k, tokens, kv_dim, hidden);
    launch_linear(x, v_w, v, tokens, kv_dim, hidden);
    launch_rmsnorm(q, q_norm_w, q_tmp, tokens * q_heads, head_dim, eps);
    launch_rmsnorm(k, k_norm_w, k_tmp, tokens * kv_heads, head_dim, eps);
    launch_rope(q_tmp, positions, q, tokens, q_heads, head_dim, theta);
    launch_rope(k_tmp, positions, k, tokens, kv_heads, head_dim, theta);
}

// x: (batch, seq_len, hidden); positions, mask: (batch, seq_len) int64; out: (batch, seq_len, hidden).
// Caller-allocated scratch buffers: q, q_tmp, attn: (batch, seq_len, q_heads * head_dim); k, k_tmp, v: (batch, seq_len, kv_heads * head_dim).
inline void launch_qwen3_attention(const bf16* x, const bf16* q_w, const bf16* k_w, const bf16* v_w, const bf16* o_w,
                                   const bf16* q_norm_w, const bf16* k_norm_w, const long long* positions, const long long* mask,
                                   bf16* q, bf16* k, bf16* v, bf16* q_tmp, bf16* k_tmp, bf16* attn, bf16* out,
                                   int batch, int seq_len, int hidden, int q_heads, int kv_heads, int head_dim,
                                   float eps, float theta, float scale) {
    int tokens = batch * seq_len;
    launch_qkv(x, q_w, k_w, v_w, q_norm_w, k_norm_w, positions, q, k, v, q_tmp, k_tmp, tokens, hidden, q_heads, kv_heads,
               head_dim, eps, theta);
    launch_attention(q, k, v, mask, attn, batch, seq_len, q_heads, kv_heads, head_dim, scale);
    launch_linear(attn, o_w, out, tokens, hidden, q_heads * head_dim);
}

// Qwen3Attention with a KV cache: the q_len new tokens of each row (x: (batch, q_len, hidden), positions: (batch, q_len))
// go to slots start .. start + q_len - 1 of k_cache, v_cache ((batch, kv_heads, max_len, head_dim)), then attend to slots
// 0 .. start + q_len - 1 under mask (batch, max_len). Prefill: start = 0, q_len = the padded prompt length; decode: q_len = 1.
// Scratch buffers as in launch_qwen3_attention with seq_len = q_len.
inline void launch_qwen3_attention_kv(const bf16* x, const bf16* q_w, const bf16* k_w, const bf16* v_w, const bf16* o_w,
                                      const bf16* q_norm_w, const bf16* k_norm_w, const long long* positions, const long long* mask,
                                      bf16* k_cache, bf16* v_cache,
                                      bf16* q, bf16* k, bf16* v, bf16* q_tmp, bf16* k_tmp, bf16* attn, bf16* out,
                                      int batch, int q_len, int start, int max_len, int hidden, int q_heads, int kv_heads,
                                      int head_dim, float eps, float theta, float scale) {
    int tokens = batch * q_len;
    launch_qkv(x, q_w, k_w, v_w, q_norm_w, k_norm_w, positions, q, k, v, q_tmp, k_tmp, tokens, hidden, q_heads, kv_heads,
               head_dim, eps, theta);
    launch_kv_store(k, k_cache, batch, q_len, kv_heads, head_dim, start, max_len);
    launch_kv_store(v, v_cache, batch, q_len, kv_heads, head_dim, start, max_len);
    launch_kv_attention(q, k_cache, v_cache, mask, attn, batch, q_len, start + q_len, max_len, q_heads, kv_heads, head_dim, scale);
    launch_linear(attn, o_w, out, tokens, hidden, q_heads * head_dim);
}

// Qwen3Attention with a paged KV cache: the valid new tokens of each row (x: (batch, q_len, hidden); positions, q_mask:
// (batch, q_len)) are written to the row's blocks at their logical slots, then every query attends to the row's first
// seq_lens[b] slots. Prefill: q_len = the padded prompt length, q_mask the prompt mask; decode: q_len = 1, q_mask all 1.
// Scratch buffers as in launch_qwen3_attention with seq_len = q_len.
inline void launch_qwen3_attention_paged(const bf16* x, const bf16* q_w, const bf16* k_w, const bf16* v_w, const bf16* o_w,
                                         const bf16* q_norm_w, const bf16* k_norm_w, const long long* positions,
                                         const long long* q_mask, const int* block_table, const int* seq_lens,
                                         bf16* k_pool, bf16* v_pool,
                                         bf16* q, bf16* k, bf16* v, bf16* q_tmp, bf16* k_tmp, bf16* attn, bf16* out,
                                         int batch, int q_len, int num_blocks, int max_blocks, int hidden, int q_heads,
                                         int kv_heads, int head_dim, float eps, float theta, float scale) {
    int tokens = batch * q_len;
    launch_qkv(x, q_w, k_w, v_w, q_norm_w, k_norm_w, positions, q, k, v, q_tmp, k_tmp, tokens, hidden, q_heads, kv_heads,
               head_dim, eps, theta);
    launch_paged_store(k, k_pool, block_table, positions, q_mask, batch, q_len, kv_heads, head_dim, num_blocks, max_blocks);
    launch_paged_store(v, v_pool, block_table, positions, q_mask, batch, q_len, kv_heads, head_dim, num_blocks, max_blocks);
    launch_paged_attention(q, k_pool, v_pool, block_table, seq_lens, positions, q_mask, attn, batch, q_len, num_blocks,
                           max_blocks, q_heads, kv_heads, head_dim, scale);
    launch_linear(attn, o_w, out, tokens, hidden, q_heads * head_dim);
}
