// Expert-parallel Qwen3MoeSparseMoeBlock (final Stage 9, Part 3): ep_size ranks, one GPU each, rank r holds the experts
// [ep_first_expert(r), ep_first_expert(r + 1)) (contiguous ranges whose sizes differ by at most one, final Stage 15; for K
// dividing E this is [r * E / K, (r + 1) * E / K), vLLM's linear placement) and all other weights. Per MoE layer, on every
// rank (also with 0 tokens, which only takes part in the exchanges):
//   1. router, top-k and the route step on the rank's own tokens (moe.cuh kernels); the route step orders the (token,
//      slot) assignments by expert, which also groups them by destination rank (contiguous expert ranges), and counts
//      them per expert; the gather copies the rows in that order;
//   2. counts exchange: every rank sends each peer the counts of the peer's experts (grouped ncclSend / ncclRecv, the
//      Part 2 pattern); both count arrays are copied to the host;
//   3. dispatch: the rows for each peer (a contiguous range) to it; received rows are ordered by source rank, then by
//      local expert (the counts give each row's expert);
//   4. local experts: the grouped tile table of the received (source, expert) segments is built on the host and the
//      moe.cuh grouped gate_up / down kernels run on the received rows with the rank's expert slices;
//   5. combine: the results go back in the same layout (each source gets its rows in the order it sent them, i.e. its
//      permuted order), and moe_combine_kernel sums each token's top_k weighted outputs as on one GPU (ascending
//      expert id, bf16 after each add).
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

// Exchange buffers for up to rows received rows: ep_i32: received counts (K x this rank's experts <= 2 E), the tile table (3 x
// moe_max_tiles<32>(rows, E)) and the tile count; ep_bf16: received inputs (rows, hidden), h (rows, inter), outputs
// (rows, hidden).
inline long long moe_ep_i32(long long rows, int num_experts) {
    return 2LL * num_experts + 3LL * moe_max_tiles<32>(rows, num_experts) + 1;
}

inline long long moe_ep_bf16(long long rows, int hidden, int inter) {
    return rows * (2LL * hidden + inter);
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
    int* recv_counts = moe.ep_i32;
    int max_tiles = moe_max_tiles<32>(moe.ep_rows, experts);
    int* tile_expert = recv_counts + 2 * experts;
    int* tile_row = tile_expert + max_tiles;
    int* tile_end = tile_row + max_tiles;
    int* num_tiles = tile_end + max_tiles;
    bf16* rx = moe.ep_bf16;
    bf16* rh = rx + moe.ep_rows * hidden;
    bf16* ry = rh + moe.ep_rows * inter;

    if (tokens > 0) {
        launch_linear(x, router_w, w.logits, tokens, experts, hidden);
        moe_topk_kernel<MOE_MAX_EXPERTS><<<(tokens + MOE_TOPK_BR - 1) / MOE_TOPK_BR, 1>>>(w.logits, w.ids, w.weights, tokens,
                                                                                        experts, top_k, moe.norm_topk);
        moe_route_kernel<MOE_MAX_EXPERTS, 32><<<1, 1>>>(w.ids, w.pos, w.perm, w.tile_expert, w.tile_row, w.tile_end,
                                                       w.num_tiles, w.counts, assignments, top_k, experts);
        moe_gather_kernel<<<dim3(assignments, (hidden + MOE_ROW_BD - 1) / MOE_ROW_BD), 1>>>(x, w.perm, w.xp, tokens,
                                                                                            assignments, hidden);
    } else {
        cudaMemsetAsync(w.counts, 0, experts * sizeof(int));
    }

    // 2. counts: each peer gets the counts of its own experts (its range of w.counts, consecutive ranges), each rank
    // receives local counts from every peer (theirs[p * local + j]: peer p's rows for local expert j).
    std::vector<long long> peer_experts(ranks);
    for (int p = 0; p < ranks; p++) {
        peer_experts[p] = ep_first_expert(experts, ranks, p + 1) - ep_first_expert(experts, ranks, p);
    }
    std::vector<long long> per_peer(ranks, local);
    ep_exchange(w.counts, peer_experts, recv_counts, per_peer, 1, ncclInt32, comm);
    std::vector<int> mine(experts);
    std::vector<int> theirs(ranks * local);
    cudaMemcpy(mine.data(), w.counts, experts * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(theirs.data(), recv_counts, ranks * local * sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<long long> send(ranks, 0);
    std::vector<long long> recv(ranks, 0);
    for (int p = 0; p < ranks; p++) {
        for (int e = ep_first_expert(experts, ranks, p); e < ep_first_expert(experts, ranks, p + 1); e++) {
            send[p] += mine[e];
        }
        for (int j = 0; j < local; j++) {
            recv[p] += theirs[p * local + j];
        }
    }
    long long received = 0;
    for (int p = 0; p < ranks; p++) {
        received += recv[p];
    }

    // 3. dispatch.
    ep_exchange(w.xp, send, rx, recv, hidden, ncclBfloat16, comm);

    // 4. local experts over the (source, expert) segments of the received rows.
    if (received > 0) {
        with_moe_tiles(received, local, [&](auto tiles) {
            using T = decltype(tiles);
            std::vector<int> table_expert;
            std::vector<int> table_row;
            std::vector<int> table_end;
            long long start = 0;
            for (int p = 0; p < ranks; p++) {
                for (int j = 0; j < local; j++) {
                    long long count = theirs[p * local + j];
                    for (long long row = start; row < start + count; row += T::BM) {
                        table_expert.push_back(j);
                        table_row.push_back((int)row);
                        table_end.push_back((int)(start + count));
                    }
                    start += count;
                }
            }
            int n = (int)table_expert.size();
            cudaMemcpy(tile_expert, table_expert.data(), n * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(tile_row, table_row.data(), n * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(tile_end, table_end.data(), n * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(num_tiles, &n, sizeof(int), cudaMemcpyHostToDevice);
            moe_gate_up_kernel<T::BM, T::BN, T::BK><<<dim3(n, (inter + T::BN - 1) / T::BN), 1>>>(
                rx, gate_up_w, rh, tile_expert, tile_row, tile_end, num_tiles, inter, hidden);
            moe_down_kernel<T::BM, T::BN, T::BK><<<dim3(n, (hidden + T::BN - 1) / T::BN), 1>>>(
                rh, down_w, ry, tile_expert, tile_row, tile_end, num_tiles, hidden, inter);
        });
    }

    // 5. combine: back to the sources in their permuted order, then the single-GPU combine.
    ep_exchange(ry, recv, w.yp, send, hidden, ncclBfloat16, comm);
    if (tokens > 0) {
        moe_combine_kernel<<<dim3(tokens, (hidden + MOE_ROW_BD - 1) / MOE_ROW_BD), 1>>>(w.yp, w.pos, w.weights, out, tokens,
                                                                                       assignments, top_k, hidden);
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
