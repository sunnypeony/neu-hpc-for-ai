// Two-GPU mock of the MoE all-to-all of docs/assignment/ figure 1: routing, permutation, dispatch all-to-all, mock
// experts, combine all-to-all, un-permutation and scale. One MPI process per GPU; the NCCL id is broadcast through MPI.
// Gather / scatter on one GPU with ct::gather_scatter_view; tokens move between GPUs with grouped ncclSend / ncclRecv.
#include <cstdio>
#include <string>
#include <mpi.h>
#include <nccl.h>
#include "cuda_tile.h"

namespace ct = cuda::tiles;
using namespace ct::literals;
constexpr int T = 8;  // tile rows: at least the tokens on a worker (3 local, up to 6 received)
constexpr int H = 8;  // values per token
constexpr int N = 3;  // tokens per worker
using rows = ct::tile<int, ct::shape<T>>;

// Hard-wired tokens and top-1 routing of the figure: worker w holds tokens 3w .. 3w + 2 and experts 2w, 2w + 1.
const char* NAME[6] = {"Today", "is", "hot", "I", "feel", "happy"};
const int EXPERT[6] = {3, 3, 1, 2, 0, 3};
const float GATE[6] = {0.5f, 0.75f, 0.25f, 1.5f, 2.0f, 1.25f};
float token(int g, int j) { return 10.0f * (g + 1) + j; }

// dst[k] = src[idx[k]] for the T rows; idx[k] = n (out of bounds) gives a zero row.
__tile_global__ void gather_kernel(const float* src, const int* idx, float* dst, int n) {
    auto src_view = ct::gather_scatter_view{ct::tensor_span{src, ct::extents{n, H}}, ct::shape<T, H>{}, 0_ic};
    auto dst_view = ct::partition_view{ct::tensor_span{dst, ct::extents{T, H}}, ct::shape<T, H>{}};
    dst_view.store(src_view.load_masked(ct::load(idx + ct::iota<rows>()), 0), 0, 0);
}

// Mock experts, in place: x[k] = (expert[k] + 1) * x[k].
__tile_global__ void expert_kernel(float* x, const int* expert) {
    auto x_view = ct::partition_view{ct::tensor_span{x, ct::extents{T, H}}, ct::shape<T, H>{}};
    auto factor = ct::element_cast<float>(ct::load(expert + ct::iota<rows>())) + 1.0f;
    x_view.store(x_view.load(0, 0) * ct::reshape<ct::shape<T, 1>>(factor), 0, 0);
}

// Un-permutation and scale: dst[idx[k]] = gate[k] * src[k]; rows with idx[k] = n (out of bounds) are dropped.
__tile_global__ void scatter_kernel(const float* src, const int* idx, const float* gate, float* dst, int n) {
    auto src_view = ct::partition_view{ct::tensor_span{src, ct::extents{T, H}}, ct::shape<T, H>{}};
    auto dst_view = ct::gather_scatter_view{ct::tensor_span{dst, ct::extents{n, H}}, ct::shape<T, H>{}, 0_ic};
    auto scale = ct::reshape<ct::shape<T, 1>>(ct::load(gate + ct::iota<rows>()));
    dst_view.store_masked(src_view.load(0, 0) * scale, ct::load(idx + ct::iota<rows>()), 0);
}

// All-to-all between the two workers: count[p] rows of width values go to / come from worker p, in worker order.
void all_to_all(const void* send, const int* send_count, void* recv, const int* recv_count, int width, ncclDataType_t type, ncclComm_t comm) {
    ncclGroupStart();
    for (int p = 0, s = 0, r = 0; p < 2; s += send_count[p], r += recv_count[p], p++) {
        ncclSend((const char*)send + 4 * s * width, send_count[p] * width, type, p, comm, 0);
        ncclRecv((char*)recv + 4 * r * width, recv_count[p] * width, type, p, comm, 0);
    }
    ncclGroupEnd();
    cudaDeviceSynchronize();
}

// Prints one column of the figure: worker 0 gathers both lines and prints them in order.
void show(int rank, const char* stage, const std::string& line) {
    char mine[128] = {}, both[2][128];
    snprintf(mine, sizeof(mine), "%-13s %s", stage, line.c_str());
    MPI_Gather(mine, 128, MPI_CHAR, both, 128, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("worker 0 %s\nworker 1 %s\n", both[0], both[1]);
}

template <class X> X* device(const X* host, int n) {
    X* d;
    cudaMalloc(&d, n * sizeof(X));
    cudaMemcpy(d, host, n * sizeof(X), cudaMemcpyHostToDevice);
    return d;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    cudaSetDevice(rank);
    ncclUniqueId id;
    if (rank == 0) ncclGetUniqueId(&id);
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    ncclCommInitRank(&comm, 2, id, rank);

    // Routing: the gate's top-1 expert and weight are hard-wired.
    float x[T * H] = {}, zero[T * H] = {}, out[T * H];
    std::string line;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < H; j++) x[i * H + j] = token(3 * rank + i, j);
        line += std::string(NAME[3 * rank + i]) + "->e" + std::to_string(EXPERT[3 * rank + i]) + " ";
    }
    show(rank, "routing", line);

    // Permutation: local tokens in expert order (hence destination-worker order), gathered on the GPU.
    int perm[T], gid[T] = {}, expert[T] = {}, send_count[2] = {}, recv_count[2], ones[2] = {1, 1};
    float gate[T] = {};
    int k = 0;
    for (int e = 0; e < 4; e++)
        for (int i = 0; i < N; i++)
            if (EXPERT[3 * rank + i] == e) {
                perm[k] = i, gid[k] = 3 * rank + i, expert[k] = e, gate[k] = GATE[3 * rank + i];
                send_count[e / 2]++, k++;
            }
    for (; k < T; k++) perm[k] = N;
    float *d_x = device(x, T * H), *d_perm_x = device(zero, T * H), *d_recv_x = device(zero, T * H), *d_comb = device(zero, T * H);
    float *d_out = device(zero, T * H), *d_gate = device(gate, T);
    int *d_perm = device(perm, T), *d_gid = device(gid, T), *d_expert = device(expert, T), *d_recv_gid = device(gid, T);
    int *d_recv_expert = device(expert, T), *d_send_count = device(send_count, 2), *d_recv_count = device(send_count, 2);
    gather_kernel<<<1, 1>>>(d_x, d_perm, d_perm_x, N);
    line = "";
    for (int i = 0; i < N; i++) line += std::string(NAME[gid[i]]) + " ";
    show(rank, "permutation", line);

    // Dispatch all-to-all: the counts first, then the tokens with their ids and experts.
    all_to_all(d_send_count, ones, d_recv_count, ones, 1, ncclInt32, comm);
    cudaMemcpy(recv_count, d_recv_count, sizeof(recv_count), cudaMemcpyDeviceToHost);
    all_to_all(d_perm_x, send_count, d_recv_x, recv_count, H, ncclFloat, comm);
    all_to_all(d_gid, send_count, d_recv_gid, recv_count, 1, ncclInt32, comm);
    all_to_all(d_expert, send_count, d_recv_expert, recv_count, 1, ncclInt32, comm);
    int recv_gid[T], recv_expert[T];
    cudaMemcpy(recv_gid, d_recv_gid, sizeof(recv_gid), cudaMemcpyDeviceToHost);
    cudaMemcpy(recv_expert, d_recv_expert, sizeof(recv_expert), cudaMemcpyDeviceToHost);
    line = "";
    for (int i = 0; i < recv_count[0] + recv_count[1]; i++) line += std::string(NAME[recv_gid[i]]) + "->e" + std::to_string(recv_expert[i]) + " ";
    show(rank, "dispatch", line);

    // Mock experts, combine all-to-all (the reverse exchange), un-permutation and scale.
    expert_kernel<<<1, 1>>>(d_recv_x, d_recv_expert);
    all_to_all(d_recv_x, recv_count, d_comb, send_count, H, ncclFloat, comm);
    line = "";
    for (int i = 0; i < N; i++) line += "e(" + std::string(NAME[gid[i]]) + ") ";
    show(rank, "combine", line);
    scatter_kernel<<<1, 1>>>(d_comb, d_perm, d_gate, d_out, N);
    cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost);
    int bad = 0;
    line = "";
    for (int i = 0; i < N; i++) {
        int g = 3 * rank + i;
        for (int j = 0; j < H; j++) bad += out[i * H + j] != GATE[g] * (EXPERT[g] + 1) * token(g, j);
        line += std::string(NAME[g]) + "=" + std::to_string((int)out[i * H]) + " ";
    }
    show(rank, "scale", line + (bad ? "MISMATCH" : "matches CPU"));
    int total;
    MPI_Allreduce(&bad, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    ncclCommDestroy(comm);
    MPI_Finalize();
    return total != 0;
}
