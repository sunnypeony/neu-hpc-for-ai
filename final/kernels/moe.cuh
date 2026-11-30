// Qwen3MoeSparseMoeBlock (Qwen3-30B-A3B): the router, the token permutation, the grouped expert projections and the
// combine, in the order of HF transformers 5.20.1 Qwen3MoeTopKRouter + Qwen3MoeExperts (experts_implementation "eager"):
//   logits = x @ router^T (bf16);  probs = softmax(logits) in fp32;  the top_k largest probs, divided by their sum when
//   norm_topk_prob, rounded to bf16 (the weights);  for every expert, h = silu(gate) * up and y = h @ down^T over its
//   tokens, multiplied by the weight (bf16);  out = 0 + the tokens' expert outputs in ascending expert order, each add
//   rounded to bf16 (HF's index_add_ into a bf16 buffer, one expert at a time).
// Shared by qwen3_moe.cu and decoder_layer.cuh. x, out: (tokens, hidden) bf16; router weight (num_experts, hidden);
// experts gate_up (num_experts, 2 * inter, hidden) (gate rows first, HF's Qwen3MoeExperts.gate_up_proj) and down
// (num_experts, hidden, inter), bf16 row-major. hidden and inter must be multiples of 16.
// Launches per call: router linear, topk, route, gather, gate_up, down, combine (7, whatever the number of experts).
#pragma once
#include <cfloat>

#include "linear.cuh"

constexpr int MOE_TOPK_BR = 16;    // tokens per topk CTA
constexpr int MOE_ROUTE_C = 32;    // assignments per CTA of the route count / scatter kernels
constexpr int MOE_ROUTE_S = 16;    // chunks per step of the route scan kernel
constexpr int MOE_ROUTE_G = 32;    // tiles per step of the route scan kernel's tile table
constexpr int MOE_ROW_BD = 256;    // columns per gather / combine CTA
constexpr int MOE_MAX_EXPERTS = 128;  // the router tile width (a power of two >= num_experts)

// The MoE parameters of a model (host side; dense models: layer_is_moe = nullptr). layer_is_moe: host array of num_layers
// flags (HF: layer not in mlp_only_layers and (layer + 1) % decoder_sparse_step == 0). An MoE layer reads its router
// weight from the layer's gate_w pointer, the stacked experts gate_up from up_w and down from down_w.
// ws_i32 / ws_bf16: scratch (moe_workspace sizes below), shared by the layers. router_record (tests only, final Stage 6
// L rule; nullptr otherwise): (num_layers, tokens, num_experts) bf16, receives every MoE layer's router logits; layer: the
// layer of this call (set by the model call sequences, moe_at).
// Expert parallelism (final Stage 9, moe_ep.cuh; ep_layer = nullptr: the single-GPU block): ep_layer is the MoE layer
// call (launch_qwen3_moe_ep, set only by the libraries that link NCCL), ep_comm the ncclComm_t of the ep_size ranks, ep_rank
// this rank (it holds experts [ep_rank, ep_rank + 1) * num_experts / ep_size, so the layer's up_w / down_w are the
// rank's slices), ep_i32 / ep_bf16 the exchange buffers for up to ep_rows received rows (moe_ep_i32 / moe_ep_bf16).
struct Moe;
using MoeLayer = void (*)(const bf16* x, const bf16* router_w, const bf16* gate_up_w, const bf16* down_w, bf16* out,
                          int tokens, int hidden, const Moe& moe);
struct Moe {
    const int* layer_is_moe;
    int num_experts;
    int top_k;
    int inter;
    bool norm_topk;
    int* ws_i32;
    bf16* ws_bf16;
    bf16* router_record;
    int layer;
    MoeLayer ep_layer;
    void* ep_comm;
    int ep_size;
    int ep_rank;
    int* ep_i32;
    bf16* ep_bf16;
    long long ep_rows;
};

// Grouped tiles: m-tiles of at most BM rows of one expert's segment (permuted rows tile_row .. tile_end - 1).
template <int BM>
inline int moe_max_tiles(int assignments, int num_experts) {
    int active = assignments < num_experts ? assignments : num_experts;
    return (assignments + BM - 1) / BM + active;
}

// Scratch sizes (elements) for tokens tokens. ws_i32: ids (tokens, top_k), weights (tokens, top_k) fp32, pos, perm
// (tokens * top_k each), the tile table (3 x moe_max_tiles<32>), the tile count and the counts per expert
// (MOE_MAX_EXPERTS) and the route chunk table (moe_route_chunks(tokens * top_k) x MOE_MAX_EXPERTS). ws_bf16: router logits (tokens,
// num_experts), the permuted inputs xp and expert outputs yp (tokens * top_k, hidden) and hp (tokens * top_k, inter).
inline long long moe_ws_i32(int tokens, int num_experts, int top_k) {
    long long s = (long long)tokens * top_k;
    return 4 * s + 3LL * moe_max_tiles<32>(s, num_experts) + 4 + MOE_MAX_EXPERTS
           + ((s + MOE_ROUTE_C - 1) / MOE_ROUTE_C) * MOE_MAX_EXPERTS;
}

inline long long moe_ws_bf16(int tokens, int num_experts, int top_k, int hidden, int inter) {
    long long s = (long long)tokens * top_k;
    return (long long)tokens * num_experts + s * (2LL * hidden + inter);
}

// Softmax over the experts in fp32, top_k, renormalization; outputs per token the selected experts in ascending expert
// order (ids, int) and their weights (fp32 holding the bf16-rounded value). A tie between probabilities picks the lower
// expert (max_element). logits: (tokens, num_experts) bf16. Grid: ceil(tokens / MOE_TOPK_BR).
template <int EP>
__tile_global__ void moe_topk_kernel(const bf16* __restrict__ logits, int* __restrict__ ids, float* __restrict__ weights,
                                     int tokens, int num_experts, int top_k, int norm_topk) {
    using probs_tile = ct::tile<float, ct::shape<MOE_TOPK_BR, EP>>;
    using index_tile = ct::tile<int, ct::shape<1, EP>>;
    auto logits_view = ct::partition_view{ct::tensor_span{logits, ct::extents{tokens, num_experts}}, ct::shape<MOE_TOPK_BR, EP>{}};
    auto ids_view = ct::partition_view{ct::tensor_span{ids, ct::extents{tokens, top_k}}, ct::shape<MOE_TOPK_BR, 1>{}};
    auto weights_view = ct::partition_view{ct::tensor_span{weights, ct::extents{tokens, top_k}}, ct::shape<MOE_TOPK_BR, 1>{}};
    int br = ct::bid().x;
    auto expert = ct::iota<index_tile>();
    auto x = ct::element_cast<float>(logits_view.load_masked(br, 0));
    x = ct::select(expert < num_experts, x, ct::full<probs_tile>(-FLT_MAX));
    auto e = ct::exp(x - ct::reduce_max(x, 1_ic));
    auto probs = e / ct::sum(e, 1_ic);

    // The top_k largest, one max_element at a time; a taken expert drops to -1.
    auto work = probs;
    auto selected = probs < 0.0f;
    for (auto r : ct::irange(0, top_k)) {
        auto hit = expert == ct::element_cast<int>(ct::max_element(work, 1_ic));
        selected = selected | hit;
        work = ct::select(hit, ct::full<probs_tile>(-1.0f), work);
    }
    auto top = ct::select(selected, probs, ct::zeros<probs_tile>());
    auto w = norm_topk ? top / ct::sum(top, 1_ic) : top;
    w = ct::element_cast<float>(ct::element_cast<bf16>(w));

    // Output slot r = the selected expert of rank r + 1 in ascending expert order.
    using int_tile = ct::tile<int, ct::shape<MOE_TOPK_BR, EP>>;
    auto rank = ct::partial_sum(ct::select(selected, ct::ones<int_tile>(), ct::zeros<int_tile>()), 1_ic);
    auto expert_2d = expert + ct::zeros<int_tile>();
    for (auto r : ct::irange(0, top_k)) {
        auto slot = selected & (rank == r + 1);
        auto slot_id = ct::sum(ct::select(slot, expert_2d, ct::zeros<int_tile>()), 1_ic);
        auto slot_w = ct::sum(ct::select(slot, w, ct::zeros<probs_tile>()), 1_ic);
        ids_view.store_masked(slot_id, br, r);
        weights_view.store_masked(slot_w, br, r);
    }
}

// The route step: groups the assignments (token t, slot r) = a = t * top_k + r by expert, in assignment order within an
// expert: counts per expert, segment offsets, pos[a] = permuted row of a, perm[row] = its token; and the grouped tile
// table: tile g covers permuted rows tile_row[g] .. min(tile_row[g] + BM, tile_end[g]) - 1 of expert tile_expert[g];
// num_tiles[0]; counts_out[e] = the assignments of expert e (e < num_experts; used by the expert-parallel layer).
// Three kernels over chunks of MOE_ROUTE_C assignments (final Stage 17; Stage 6 had one CTA with 256 x 128 one-hot steps,
// STACK 2016), no atomics: count (one CTA per chunk: the chunk's counts per expert into the chunk table), scan (one CTA:
// totals, offsets, tile table, and every chunk's first row per expert = offset + the expert's assignments in earlier
// chunks, in place in the chunk table), scatter (one CTA per chunk: row = the chunk's first row + rank within the chunk).
// The chunk table: (chunks, EP) int, chunks = ceil(assignments / MOE_ROUTE_C).
template <int EP>
__tile_global__ void moe_count_kernel(const int* __restrict__ ids, int* __restrict__ chunk_table, int assignments, int chunks) {
    using experts_tile = ct::tile<int, ct::shape<1, EP>>;
    using chunk_tile = ct::tile<int, ct::shape<MOE_ROUTE_C, 1>>;
    using onehot_tile = ct::tile<int, ct::shape<MOE_ROUTE_C, EP>>;
    auto ids_view = ct::partition_view{ct::tensor_span{ids, ct::extents{assignments}}, ct::shape<MOE_ROUTE_C>{}};
    auto table_view = ct::partition_view{ct::tensor_span{chunk_table, ct::extents{chunks, EP}}, ct::shape<1, EP>{}};
    int c = ct::bid().x;
    auto expert = ct::iota<experts_tile>();
    auto lane = ct::iota<chunk_tile>();
    auto id = ct::reshape<ct::shape<MOE_ROUTE_C, 1>>(ids_view.load_masked(c));
    auto onehot = ct::select((id == expert) & (c * MOE_ROUTE_C + lane < assignments), ct::ones<onehot_tile>(),
                             ct::zeros<onehot_tile>());
    table_view.store(ct::sum(onehot, 0_ic), c, 0);
}

// One CTA. Grid: 1.
template <int EP, int BM>
__tile_global__ void moe_scan_kernel(int* __restrict__ chunk_table, int* __restrict__ tile_expert, int* __restrict__ tile_row,
                                     int* __restrict__ tile_end, int* __restrict__ num_tiles, int* __restrict__ counts_out,
                                     int chunks, int num_experts) {
    using experts_tile = ct::tile<int, ct::shape<1, EP>>;
    using group_tile = ct::tile<int, ct::shape<MOE_ROUTE_G, 1>>;
    using owner_tile = ct::tile<int, ct::shape<MOE_ROUTE_G, EP>>;
    auto table_view = ct::partition_view{ct::tensor_span{chunk_table, ct::extents{chunks, EP}}, ct::shape<MOE_ROUTE_S, EP>{}};
    auto expert = ct::iota<experts_tile>();
    int steps = (chunks + MOE_ROUTE_S - 1) / MOE_ROUTE_S;

    auto counts = ct::zeros<experts_tile>();
    for (auto s : ct::irange(0, steps)) {
        counts = counts + ct::sum(table_view.load_masked(s, 0), 0_ic);
    }
    auto offsets = ct::partial_sum(counts, 1_ic) - counts;
    auto tiles = (counts + (BM - 1)) / BM;
    auto tiles_end = ct::partial_sum(tiles, 1_ic);
    int total{ct::sum(tiles, 1_ic)};
    num_tiles[0] = total;
    ct::store_masked(counts_out + expert, counts, expert < num_experts);

    // Tile g belongs to the expert whose tile range contains it.
    auto lane = ct::iota<group_tile>();
    for (auto c : ct::irange(0, (total + MOE_ROUTE_G - 1) / MOE_ROUTE_G)) {
        auto g = c * MOE_ROUTE_G + lane;
        auto owner = ct::select((g >= tiles_end - tiles) & (g < tiles_end), ct::ones<owner_tile>(), ct::zeros<owner_tile>());
        auto e = ct::sum(owner * expert, 1_ic);
        auto first_tile = ct::sum(owner * (tiles_end - tiles), 1_ic);
        auto start = ct::sum(owner * offsets, 1_ic);
        auto end = start + ct::sum(owner * counts, 1_ic);
        auto valid = g < total;
        ct::store_masked(tile_expert + g, e, valid);
        ct::store_masked(tile_row + g, start + (g - first_tile) * BM, valid);
        ct::store_masked(tile_end + g, end, valid);
    }

    // Each chunk's first permuted row per expert, in place of its counts.
    auto running = offsets;
    for (auto s : ct::irange(0, steps)) {
        auto block = table_view.load_masked(s, 0);
        table_view.store_masked(ct::partial_sum(block, 0_ic) - block + running, s, 0);
        running = running + ct::sum(block, 0_ic);
    }
}

// pos[a] and perm[pos[a]] for the chunk's assignments. Grid: chunks.
template <int EP>
__tile_global__ void moe_scatter_kernel(const int* __restrict__ ids, const int* __restrict__ chunk_table, int* __restrict__ pos,
                                        int* __restrict__ perm, int assignments, int top_k, int chunks) {
    using experts_tile = ct::tile<int, ct::shape<1, EP>>;
    using chunk_tile = ct::tile<int, ct::shape<MOE_ROUTE_C, 1>>;
    using onehot_tile = ct::tile<int, ct::shape<MOE_ROUTE_C, EP>>;
    auto ids_view = ct::partition_view{ct::tensor_span{ids, ct::extents{assignments}}, ct::shape<MOE_ROUTE_C>{}};
    auto pos_view = ct::partition_view{ct::tensor_span{pos, ct::extents{assignments}}, ct::shape<MOE_ROUTE_C>{}};
    auto table_view = ct::partition_view{ct::tensor_span{chunk_table, ct::extents{chunks, EP}}, ct::shape<1, EP>{}};
    int c = ct::bid().x;
    auto expert = ct::iota<experts_tile>();
    auto a = c * MOE_ROUTE_C + ct::iota<chunk_tile>();
    auto id = ct::reshape<ct::shape<MOE_ROUTE_C, 1>>(ids_view.load_masked(c));
    auto onehot = ct::select((id == expert) & (a < assignments), ct::ones<onehot_tile>(), ct::zeros<onehot_tile>());
    auto row = ct::sum(onehot * (ct::partial_sum(onehot, 0_ic) - 1 + table_view.load(c, 0)), 1_ic);
    pos_view.store_masked(ct::reshape<ct::shape<MOE_ROUTE_C>>(row), c);
    ct::store_masked(perm + row, a / top_k, a < assignments);
}

inline int moe_route_chunks(long long assignments) {
    return (int)((assignments + MOE_ROUTE_C - 1) / MOE_ROUTE_C);
}

// The three route launches (assignments > 0); chunk_table: moe_route_chunks(assignments) x MOE_MAX_EXPERTS ints.
template <int BM>
inline void launch_moe_route(const int* ids, int* pos, int* perm, int* tile_expert, int* tile_row, int* tile_end, int* num_tiles,
                             int* counts, int* chunk_table, int assignments, int top_k, int num_experts) {
    int chunks = moe_route_chunks(assignments);
    moe_count_kernel<MOE_MAX_EXPERTS><<<chunks, 1>>>(ids, chunk_table, assignments, chunks);
    moe_scan_kernel<MOE_MAX_EXPERTS, BM><<<1, 1>>>(chunk_table, tile_expert, tile_row, tile_end, num_tiles, counts, chunks,
                                                   num_experts);
    moe_scatter_kernel<MOE_MAX_EXPERTS><<<chunks, 1>>>(ids, chunk_table, pos, perm, assignments, top_k, chunks);
}

// xp[row] = x[perm[row]]. A copy. Grid: (assignments, ceil(hidden / MOE_ROW_BD)).
__tile_global__ void moe_gather_kernel(const bf16* __restrict__ x, const int* __restrict__ perm, bf16* __restrict__ xp,
                                       int tokens, int assignments, int hidden) {
    x = ct::assume_aligned(x, 16_ic);
    xp = ct::assume_aligned(xp, 16_ic);
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{tokens, hidden}}, ct::shape<1, MOE_ROW_BD>{}};
    auto xp_view = ct::partition_view{ct::tensor_span{xp, ct::extents{assignments, hidden}}, ct::shape<1, MOE_ROW_BD>{}};
    int row = ct::bid().x;
    int db = ct::bid().y;
    xp_view.store_masked(x_view.load_masked(perm[row], db), row, db);
}

// Grouped h = silu(xp @ wg^T) * (xp @ wu^T) over the tiles of the tile table, as gate_up_silu_kernel (fp32 accumulation,
// h rounded to bf16 once). gate_up: (num_experts, 2 * inter, hidden). Grid: (max tiles, ceil(inter / BN)); CTAs past
// num_tiles do nothing.
template <int BM, int BN, int BK>
__tile_global__ void moe_gate_up_kernel(const bf16* __restrict__ xp, const bf16* __restrict__ gate_up, bf16* __restrict__ hp,
                                        const int* __restrict__ tile_expert, const int* __restrict__ tile_row,
                                        const int* __restrict__ tile_end, const int* __restrict__ num_tiles,
                                        int inter, int hidden) {
    inter = ct::assume_divisible(inter, 16_ic);
    hidden = ct::assume_divisible(hidden, 16_ic);
    int g = ct::bid().x;
    int bn = ct::bid().y;
    if (g < num_tiles[0]) {
        int e = tile_expert[g];
        int row = tile_row[g];
        int rows = tile_end[g] - row;
        const bf16* x_rows = ct::assume_aligned(xp + (long long)row * hidden, 16_ic);
        const bf16* wg = ct::assume_aligned(gate_up + (long long)e * 2 * inter * hidden, 16_ic);
        const bf16* wu = ct::assume_aligned(wg + (long long)inter * hidden, 16_ic);
        bf16* h_rows = ct::assume_aligned(hp + (long long)row * inter, 16_ic);
        auto x_view = ct::partition_view{ct::tensor_span{x_rows, ct::extents{rows, hidden}}, ct::shape<BM, BK>{}};
        auto wg_view = ct::partition_view{ct::tensor_span{wg, ct::extents{inter, hidden}}, ct::shape<BN, BK>{}};
        auto wu_view = ct::partition_view{ct::tensor_span{wu, ct::extents{inter, hidden}}, ct::shape<BN, BK>{}};
        auto h_view = ct::partition_view{ct::tensor_span{h_rows, ct::extents{rows, inter}}, ct::shape<BM, BN>{}};
        auto gate = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();
        auto up = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();
        for (auto kb : ct::irange(0, (hidden + BK - 1) / BK)) {
            auto x_tile = x_view.load_masked(0, kb);
            gate = ct::mma(x_tile, ct::transpose(wg_view.load_masked(bn, kb)), gate);
            up = ct::mma(x_tile, ct::transpose(wu_view.load_masked(bn, kb)), up);
        }
        auto silu = gate / (1.0f + ct::exp(-gate));
        h_view.store_masked(ct::element_cast<bf16>(silu * up), 0, bn);
    }
}

// Grouped yp = hp @ down[e]^T over the tile table, as linear_kernel. down: (num_experts, hidden, inter).
// Grid: (max tiles, ceil(hidden / BN)).
template <int BM, int BN, int BK>
__tile_global__ void moe_down_kernel(const bf16* __restrict__ hp, const bf16* __restrict__ down, bf16* __restrict__ yp,
                                     const int* __restrict__ tile_expert, const int* __restrict__ tile_row,
                                     const int* __restrict__ tile_end, const int* __restrict__ num_tiles,
                                     int hidden, int inter) {
    inter = ct::assume_divisible(inter, 16_ic);
    hidden = ct::assume_divisible(hidden, 16_ic);
    int g = ct::bid().x;
    int bn = ct::bid().y;
    if (g < num_tiles[0]) {
        int e = tile_expert[g];
        int row = tile_row[g];
        int rows = tile_end[g] - row;
        const bf16* h_rows = ct::assume_aligned(hp + (long long)row * inter, 16_ic);
        const bf16* w = ct::assume_aligned(down + (long long)e * hidden * inter, 16_ic);
        bf16* y_rows = ct::assume_aligned(yp + (long long)row * hidden, 16_ic);
        auto h_view = ct::partition_view{ct::tensor_span{h_rows, ct::extents{rows, inter}}, ct::shape<BM, BK>{}};
        auto w_view = ct::partition_view{ct::tensor_span{w, ct::extents{hidden, inter}}, ct::shape<BN, BK>{}};
        auto y_view = ct::partition_view{ct::tensor_span{y_rows, ct::extents{rows, hidden}}, ct::shape<BM, BN>{}};
        auto acc = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();
        for (auto kb : ct::irange(0, (inter + BK - 1) / BK)) {
            acc = ct::mma(h_view.load_masked(0, kb), ct::transpose(w_view.load_masked(bn, kb)), acc);
        }
        y_view.store_masked(ct::element_cast<bf16>(acc), 0, bn);
    }
}

// out[t] = sum over the token's slots r (ascending expert order) of bf16(yp[pos[t, r]] * weight[t, r]), each add rounded
// to bf16, starting from 0 (HF's index_add_ order). Grid: (tokens, ceil(hidden / MOE_ROW_BD)).
__tile_global__ void moe_combine_kernel(const bf16* __restrict__ yp, const int* __restrict__ pos,
                                        const float* __restrict__ weights, bf16* __restrict__ out,
                                        int tokens, int assignments, int top_k, int hidden) {
    using row_tile = ct::tile<float, ct::shape<1, MOE_ROW_BD>>;
    yp = ct::assume_aligned(yp, 16_ic);
    out = ct::assume_aligned(out, 16_ic);
    auto yp_view = ct::partition_view{ct::tensor_span{yp, ct::extents{assignments, hidden}}, ct::shape<1, MOE_ROW_BD>{}};
    auto out_view = ct::partition_view{ct::tensor_span{out, ct::extents{tokens, hidden}}, ct::shape<1, MOE_ROW_BD>{}};
    int t = ct::bid().x;
    int db = ct::bid().y;
    auto acc = ct::zeros<row_tile>();
    for (auto r : ct::irange(0, top_k)) {
        int a = t * top_k + r;
        float w = weights[a];
        auto y = ct::element_cast<float>(ct::element_cast<bf16>(ct::element_cast<float>(yp_view.load_masked(pos[a], db)) * w));
        acc = ct::element_cast<float>(ct::element_cast<bf16>(acc + y));
    }
    out_view.store_masked(ct::element_cast<bf16>(acc), t, db);
}

// The scratch of a call for tokens tokens, carved from moe.ws_i32 / moe.ws_bf16 (layout of moe_ws_i32 / moe_ws_bf16).
struct MoeScratch {
    int* ids;
    float* weights;
    int* pos;
    int* perm;
    int* tile_expert;
    int* tile_row;
    int* tile_end;
    int* num_tiles;
    int* counts;
    int* chunk_table;
    bf16* logits;
    bf16* xp;
    bf16* yp;
    bf16* hp;
};

inline MoeScratch moe_scratch(const Moe& moe, int tokens, int hidden) {
    long long assignments = (long long)tokens * moe.top_k;
    int max_tiles = moe_max_tiles<32>(assignments, moe.num_experts);
    MoeScratch w;
    w.ids = moe.ws_i32;
    w.weights = (float*)(w.ids + assignments);
    w.pos = w.ids + 2 * assignments;
    w.perm = w.ids + 3 * assignments;
    w.tile_expert = w.ids + 4 * assignments;
    w.tile_row = w.tile_expert + max_tiles;
    w.tile_end = w.tile_row + max_tiles;
    w.num_tiles = w.tile_end + max_tiles;
    w.counts = w.num_tiles + 1;
    w.chunk_table = w.counts + MOE_MAX_EXPERTS;
    w.logits = moe.ws_bf16;
    w.xp = w.logits + (long long)tokens * moe.num_experts;
    w.yp = w.xp + assignments * hidden;
    w.hp = w.yp + assignments * hidden;
    return w;
}

// Grouped tiles: 32 x 64 x 64 (HMMA; final Stage 16 decode sweep at 1-32 rows per expert: 1.9x (gate_up) and 2.5x (down)
// faster than Stage 6's 32 x 16 x 64, outputs bitwise equal) while the experts average fewer than 128 rows, else
// 128 x 128 x 64 (as the prefill linear tiles).
template <typename Launch>
inline void with_moe_tiles(long long assignments, int num_experts, Launch&& launch) {
    if (assignments < 128LL * num_experts) {
        launch(LinearTiles<32, 64, LINEAR_BK>{});
    } else {
        launch(LinearTiles<128, 128, LINEAR_BK>{});
    }
}

// x, out: (tokens, hidden); router_w, gate_up_w, down_w: this layer's weights (see top).
inline void launch_qwen3_moe(const bf16* x, const bf16* router_w, const bf16* gate_up_w, const bf16* down_w, bf16* out,
                             int tokens, int hidden, const Moe& moe) {
    int experts = moe.num_experts;
    int top_k = moe.top_k;
    int assignments = tokens * top_k;
    MoeScratch w = moe_scratch(moe, tokens, hidden);
    int* ids = w.ids;
    float* weights = w.weights;
    int* pos = w.pos;
    int* perm = w.perm;
    int* tile_expert = w.tile_expert;
    int* tile_row = w.tile_row;
    int* tile_end = w.tile_end;
    int* num_tiles = w.num_tiles;
    int* counts = w.counts;
    bf16* logits = w.logits;
    bf16* xp = w.xp;
    bf16* yp = w.yp;
    bf16* hp = w.hp;

    launch_linear(x, router_w, logits, tokens, experts, hidden);
    if (moe.router_record) {
        long long size = (long long)tokens * experts;
        cudaMemcpyAsync(moe.router_record + moe.layer * size, logits, size * sizeof(bf16), cudaMemcpyDeviceToDevice);
    }
    moe_topk_kernel<MOE_MAX_EXPERTS><<<(tokens + MOE_TOPK_BR - 1) / MOE_TOPK_BR, 1>>>(logits, ids, weights, tokens, experts,
                                                                                    top_k, moe.norm_topk);
    with_moe_tiles(assignments, experts, [&](auto tiles) {
        using T = decltype(tiles);
        int grid_tiles = moe_max_tiles<T::BM>(assignments, experts);
        launch_moe_route<T::BM>(ids, pos, perm, tile_expert, tile_row, tile_end, num_tiles, counts, w.chunk_table,
                                assignments, top_k, experts);
        moe_gather_kernel<<<dim3(assignments, (hidden + MOE_ROW_BD - 1) / MOE_ROW_BD), 1>>>(x, perm, xp, tokens,
                                                                                            assignments, hidden);
        dim3 gate_up_grid(grid_tiles, (moe.inter + T::BN - 1) / T::BN);
        moe_gate_up_kernel<T::BM, T::BN, T::BK><<<gate_up_grid, 1>>>(xp, gate_up_w, hp, tile_expert, tile_row, tile_end,
                                                                      num_tiles, moe.inter, hidden);
        dim3 down_grid(grid_tiles, (hidden + T::BN - 1) / T::BN);
        moe_down_kernel<T::BM, T::BN, T::BK><<<down_grid, 1>>>(hp, down_w, yp, tile_expert, tile_row, tile_end, num_tiles,
                                                                hidden, moe.inter);
    });
    moe_combine_kernel<<<dim3(tokens, (hidden + MOE_ROW_BD - 1) / MOE_ROW_BD), 1>>>(yp, pos, weights, out, tokens,
                                                                                   assignments, top_k, hidden);
}
