// Expert-parallel Qwen3MoeSparseMoeBlock (final Stage 9, Part 3): ep_size ranks, one GPU each, rank r holds the experts
// [ep_first_expert(r), ep_first_expert(r + 1)) (contiguous ranges whose sizes differ by at most one, final Stage 15; for K
// dividing E this is [r * E / K, (r + 1) * E / K), vLLM's linear placement) and all other weights. Per MoE layer, on every
// rank (also with 0 tokens, which only takes part in the exchanges):
//   1. router, top-k and the route step on the rank's own tokens (moe.cuh kernels); the route step orders the (token,
//      slot) assignments by expert, which also groups them by destination rank (contiguous expert ranges), and counts
//      them per expert; the gather copies the rows in that order;
//   2. counts exchange: every rank sends each peer the counts of the peer's experts (grouped ncclSend / ncclRecv, the
//      Part 2 pattern); nothing is copied to the host (final Stage 18: no host synchronization in the layer);
//   3. dispatch: every transfer has a size known on the host before the forward: cap = ep_rows / ranks = (the largest token
//      count of the forward over the ranks) x top_k rows, a bound on the rows any rank sends to any peer. The rows for each
//      peer (a contiguous range of the expert-ordered rows, ep_offsets_kernel) are packed into slot p of a padded send
//      buffer (ep_pack_kernel), and every rank sends each peer cap rows and receives cap rows from each source into slot
//      source x cap; within a slot the rows are ordered by local expert and only the first (received count) are valid;
//   4. local experts: ep_tiles_kernel builds the grouped tile table of the received (source, expert) segments on the device
//      from the received counts; the moe.cuh grouped gate_up / down kernels run with an upper-bound grid
//      (moe_max_tiles(ranks x cap rows, ranks x local segments)) whose CTAs past the tile count exit at once;
//   5. combine: the results go back in the same padded layout (each source gets slot p with its rows in the order it sent
//      them), ep_pack_kernel unpacks them into the permuted order, and moe_combine_kernel sums each token's top_k weighted
//      outputs as on one GPU (ascending expert id, bf16 after each add).
// Each row's expert result does not depend on the other rows of its tile, so K > 1 computes the same values as one GPU
// up to the tile configuration of the grouped kernels. Included only by the libraries that link NCCL
// (qwen3_model.cu, qwen3_moe_ep.cu); decoder_layer.cuh calls it through Moe::ep_layer.
#pragma once
#include <nccl.h>
#include <cstring>
#include <vector>

#include "moe.cuh"

// The first expert of rank r of ranks: the first E % K ranks hold ceil(E / K) experts, the others floor(E / K) (for
// E = 128, K = 3: 43, 43, 42). The same ranges serve the weight slicing (model_lib.Ep.experts), the dispatch and the combine.
inline int ep_first_expert(int experts, int ranks, int r) {
    return r * (experts / ranks) + (r < experts % ranks ? r : experts % ranks);
}

constexpr int MOE_EP_MAX_PEERS = 16;   // the peer offset tile (ranks + 1 <= 16)
constexpr int MOE_EP_SEGMENTS = 256;   // the segment tile of ep_tiles_kernel (ranks x local experts <= E + ranks - 1)

// Exchange buffers for rows = ranks x cap rows: ep_i32: received counts (K x this rank's experts <= 2 E), the tile table
// (3 x (ceil(rows / 32) + 2 E)), the tile count and the peer offsets (MOE_EP_MAX_PEERS); ep_bf16: received inputs (rows,
// hidden), h (rows, inter), outputs (rows, hidden), and the padded send / combine-receive buffer (rows, hidden).
inline long long moe_ep_tiles(long long rows, int num_experts) {
    return (rows + 31) / 32 + 2LL * num_experts;
}

inline long long moe_ep_i32(long long rows, int num_experts) {
    return 2LL * num_experts + 3LL * moe_ep_tiles(rows, num_experts) + 1 + MOE_EP_MAX_PEERS;
}

inline long long moe_ep_bf16(long long rows, int hidden, int inter) {
    return rows * (3LL * hidden + inter);
}

// peer_off[k] (k = 0 .. ranks) = the expert-ordered row where peer k's experts start (peer_off[ranks] = the assignments):
// the counts of the experts before ep_first_expert(k). counts: (experts) int. Grid: 1.
template <int EP>
__tile_global__ void ep_offsets_kernel(const int* __restrict__ counts, int* __restrict__ peer_off, int experts, int ranks) {
    using peers_tile = ct::tile<int, ct::shape<MOE_EP_MAX_PEERS, 1>>;
    using table_tile = ct::tile<int, ct::shape<MOE_EP_MAX_PEERS, EP>>;
    auto expert = ct::iota<ct::tile<int, ct::shape<1, EP>>>();
    auto k = ct::iota<peers_tile>();
    int rest = experts % ranks;
    auto first = k * (experts / ranks) + ct::select(k < rest, k, ct::full<peers_tile>(rest));
    auto c = ct::load_masked(counts + expert, expert < experts, 0) + ct::zeros<table_tile>();
    auto off = ct::sum(ct::select(expert < first, c, ct::zeros<table_tile>()), 1_ic);
    ct::store_masked(peer_off + k, off, k <= ranks);
}

// PACK: dst[p x cap + r - peer_off[p]] = src[r] for the expert-ordered row r of peer p; else the reverse. Grid: (rows,
// ceil(hidden / MOE_ROW_BD)), rows = this rank's assignments.
template <bool PACK>
__tile_global__ void ep_pack_kernel(const bf16* __restrict__ src, bf16* __restrict__ dst, const int* __restrict__ peer_off,
                                    int rows, int cap, int ranks, int hidden) {
    using peers_tile = ct::tile<int, ct::shape<1, MOE_EP_MAX_PEERS>>;
    src = ct::assume_aligned(src, 16_ic);
    dst = ct::assume_aligned(dst, 16_ic);
    auto src_view = ct::partition_view{ct::tensor_span{src, ct::extents{PACK ? rows : ranks * cap, hidden}},
                                       ct::shape<1, MOE_ROW_BD>{}};
    auto dst_view = ct::partition_view{ct::tensor_span{dst, ct::extents{PACK ? ranks * cap : rows, hidden}},
                                       ct::shape<1, MOE_ROW_BD>{}};
    int r = ct::bid().x;
    int db = ct::bid().y;
    auto k = ct::iota<peers_tile>();
    auto offs = ct::load_masked(peer_off + k, k <= ranks, 0);
    int p{ct::sum(ct::select((k >= 1) & (k < ranks) & (offs <= r), ct::ones<peers_tile>(), ct::zeros<peers_tile>()), 1_ic)};
    int slot = p * cap + r - peer_off[p];
    dst_view.store_masked(src_view.load_masked(PACK ? r : slot, db), PACK ? slot : r, db);
}

// The grouped tile table of the received rows: segment i = (source i / local, local expert i % local) has recv_counts[i]
// rows starting at source x cap + the source's earlier segments; tile g covers rows tile_row[g] .. min(tile_row[g] + BM,
// tile_end[g]) - 1 of local expert tile_expert[g]; num_tiles[0]. Grid: 1.
template <int BM>
__tile_global__ void ep_tiles_kernel(const int* __restrict__ recv_counts, int* __restrict__ tile_expert, int* __restrict__ tile_row,
                                     int* __restrict__ tile_end, int* __restrict__ num_tiles, int ranks, int local, int cap) {
    using seg_tile = ct::tile<int, ct::shape<1, MOE_EP_SEGMENTS>>;
    using group_tile = ct::tile<int, ct::shape<MOE_ROUTE_G, 1>>;
    using owner_tile = ct::tile<int, ct::shape<MOE_ROUTE_G, MOE_EP_SEGMENTS>>;
    auto i = ct::iota<seg_tile>();
    auto c = ct::load_masked(recv_counts + i, i < ranks * local, 0);
    auto source = i / local;
    auto expert = i - source * local;
    auto before = ct::partial_sum(c, 1_ic) - c;
    auto source_start = ct::zeros<seg_tile>();
    for (auto k : ct::irange(0, ranks)) {
        int total_k{ct::sum(ct::select(source == k, c, ct::zeros<seg_tile>()), 1_ic)};
        source_start = source_start + ct::select(source > k, ct::full<seg_tile>(total_k), ct::zeros<seg_tile>());
    }
    auto start = source * cap + before - source_start;
    auto tiles = (c + (BM - 1)) / BM;
    auto tiles_end = ct::partial_sum(tiles, 1_ic);
    int total{ct::sum(tiles, 1_ic)};
    num_tiles[0] = total;
    auto lane = ct::iota<group_tile>();
    for (auto step : ct::irange(0, (total + MOE_ROUTE_G - 1) / MOE_ROUTE_G)) {
        auto g = step * MOE_ROUTE_G + lane;
        auto owner = ct::select((g >= tiles_end - tiles) & (g < tiles_end), ct::ones<owner_tile>(), ct::zeros<owner_tile>());
        auto first_tile = ct::sum(owner * (tiles_end - tiles), 1_ic);
        auto row = ct::sum(owner * start, 1_ic);
        auto valid = g < total;
        ct::store_masked(tile_expert + g, ct::sum(owner * expert, 1_ic), valid);
        ct::store_masked(tile_row + g, row + (g - first_tile) * BM, valid);
        ct::store_masked(tile_end + g, row + ct::sum(owner * c, 1_ic), valid);
    }
}

// Grouped send / receive with every peer (self included): send[p] elements from send_buf + send_off[p] * width to p,
// recv[p] from p into recv_buf + recv_off[p] * width (offsets in rows of width elements).
template <typename T>
inline void ep_exchange(const T* send_buf, const std::vector<long long>& send, T* recv_buf, const std::vector<long long>& recv,
                        long long width, ncclDataType_t type, ncclComm_t comm) {
    int ranks = (int)send.size();
    long long send_off = 0;
    long long recv_off = 0;
    ncclGroupStart();
    for (int p = 0; p < ranks; p++) {
        ncclSend(send_buf + send_off * width, send[p] * width, type, p, comm, 0);
        ncclRecv(recv_buf + recv_off * width, recv[p] * width, type, p, comm, 0);
        send_off += send[p];
        recv_off += recv[p];
    }
    ncclGroupEnd();
}

// x, out: (tokens, hidden) (tokens may be 0); router_w (E, hidden); gate_up_w / down_w: this rank's expert slices
// (local, 2 * inter, hidden) / (local, hidden, inter), local = its number of experts (ep_first_expert).
inline void launch_qwen3_moe_ep(const bf16* x, const bf16* router_w, const bf16* gate_up_w, const bf16* down_w, bf16* out,
                                int tokens, int hidden, const Moe& moe) {
    int experts = moe.num_experts;
    int top_k = moe.top_k;
    int ranks = moe.ep_size;
    int first = ep_first_expert(experts, ranks, moe.ep_rank);
    int local = ep_first_expert(experts, ranks, moe.ep_rank + 1) - first;
    int inter = moe.inter;
    ncclComm_t comm = (ncclComm_t)moe.ep_comm;
    long long assignments = (long long)tokens * top_k;
    MoeScratch w = moe_scratch(moe, tokens, hidden);
    long long cap = moe.ep_rows / ranks;
    long long rows = ranks * cap;
    int* recv_counts = moe.ep_i32;
    long long max_tiles = moe_ep_tiles(rows, experts);
    int* tile_expert = recv_counts + 2 * experts;
    int* tile_row = tile_expert + max_tiles;
    int* tile_end = tile_row + max_tiles;
    int* num_tiles = tile_end + max_tiles;
    int* peer_off = num_tiles + 1;
    bf16* rx = moe.ep_bf16;
    bf16* rh = rx + rows * hidden;
    bf16* ry = rh + rows * inter;
    bf16* slots = ry + rows * hidden;
    int row_blocks = (hidden + MOE_ROW_BD - 1) / MOE_ROW_BD;

    // 1. route and pack.
    if (tokens > 0) {
        launch_linear(x, router_w, w.logits, tokens, experts, hidden);
        moe_topk_kernel<MOE_MAX_EXPERTS><<<(tokens + MOE_TOPK_BR - 1) / MOE_TOPK_BR, 1>>>(w.logits, w.ids, w.weights, tokens,
                                                                                        experts, top_k, moe.norm_topk);
        launch_moe_route<32>(w.ids, w.pos, w.perm, w.tile_expert, w.tile_row, w.tile_end, w.num_tiles, w.counts,
                             w.chunk_table, assignments, top_k, experts);
        moe_gather_kernel<<<dim3(assignments, row_blocks), 1>>>(x, w.perm, w.xp, tokens, assignments, hidden);
        ep_offsets_kernel<MOE_MAX_EXPERTS><<<1, 1>>>(w.counts, peer_off, experts, ranks);
        ep_pack_kernel<true><<<dim3(assignments, row_blocks), 1>>>(w.xp, slots, peer_off, assignments, cap, ranks, hidden);
    } else {
        cudaMemsetAsync(w.counts, 0, experts * sizeof(int));
    }

    // 2. counts: each peer gets the counts of its own experts (its range of w.counts, consecutive ranges), each rank
    // receives local counts from every peer (recv_counts[p * local + j]: peer p's rows for local expert j).
    std::vector<long long> peer_experts(ranks);
    for (int p = 0; p < ranks; p++) {
        peer_experts[p] = ep_first_expert(experts, ranks, p + 1) - ep_first_expert(experts, ranks, p);
    }
    std::vector<long long> per_peer(ranks, local);
    ep_exchange(w.counts, peer_experts, recv_counts, per_peer, 1, ncclInt32, comm);

    // 3. dispatch: cap rows to and from every peer.
    std::vector<long long> slot(ranks, cap);
    ep_exchange(slots, slot, rx, slot, hidden, ncclBfloat16, comm);

    // 4. local experts over the (source, expert) segments of the received rows; the grid is the bound for rows rows.
    with_moe_tiles(rows, local, [&](auto tiles) {
        using T = decltype(tiles);
        ep_tiles_kernel<T::BM><<<1, 1>>>(recv_counts, tile_expert, tile_row, tile_end, num_tiles, ranks, local, (int)cap);
        // At most ceil(rows / BM) full tiles plus one partial tile per non-empty segment (at most min(segments, rows)).
        int grid_tiles = moe_max_tiles<T::BM>(rows, ranks * local);
        moe_gate_up_kernel<T::BM, T::BN, T::BK><<<dim3(grid_tiles, (inter + T::BN - 1) / T::BN), 1>>>(
            rx, gate_up_w, rh, tile_expert, tile_row, tile_end, num_tiles, inter, hidden);
        moe_down_kernel<T::BM, T::BN, T::BK><<<dim3(grid_tiles, (hidden + T::BN - 1) / T::BN), 1>>>(
            rh, down_w, ry, tile_expert, tile_row, tile_end, num_tiles, hidden, inter);
    });

    // 5. combine: the slots back to their sources, unpacked into the permuted order, then the single-GPU combine.
    ep_exchange(ry, slot, slots, slot, hidden, ncclBfloat16, comm);
    if (tokens > 0) {
        ep_pack_kernel<false><<<dim3(assignments, row_blocks), 1>>>(slots, w.yp, peer_off, assignments, cap, ranks, hidden);
        moe_combine_kernel<<<dim3(tokens, row_blocks), 1>>>(w.yp, w.pos, w.weights, out, tokens, assignments, top_k, hidden);
    }
}

// NCCL setup of the expert-parallel ranks (the extern "C" wrappers of qwen3_model.cu and qwen3_moe_ep.cu).
inline void ep_unique_id(void* id) {
    ncclGetUniqueId((ncclUniqueId*)id);
}

inline int ep_init(const void* id, int ranks, int rank, void** comm) {
    ncclUniqueId unique;
    memcpy(&unique, id, sizeof(unique));
    return ncclCommInitRank((ncclComm_t*)comm, ranks, unique, rank);
}

// values[0 .. n) = their maximum over the ranks (host ints; the wave's has-work flag and token counts).
inline int ep_allreduce_max(void* comm, int* values, int n) {
    int* d = nullptr;
    cudaMalloc(&d, n * sizeof(int));
    cudaMemcpy(d, values, n * sizeof(int), cudaMemcpyHostToDevice);
    ncclAllReduce(d, d, n, ncclInt32, ncclMax, (ncclComm_t)comm, 0);
    cudaMemcpy(values, d, n * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d);
    return cudaGetLastError();
}
