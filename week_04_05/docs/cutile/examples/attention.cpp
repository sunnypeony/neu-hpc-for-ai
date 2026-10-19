#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuda_tile.h"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

namespace ct = cuda::tiles;
using namespace ct::literals;

template<int Br, int Bc, int D>
__tile_global__ void flash_attention_forward_kernel(const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v, __half* __restrict__ o, int n, float scale) {
    using f32_scores = ct::tile<float, ct::shape<Br, Bc>>;
    using f32_rows = ct::tile<float, ct::shape<Br, 1>>;
    using f32_out = ct::tile<float, ct::shape<Br, D>>;
    using i32_keys = ct::tile<int, ct::shape<1, Bc>>;

    q = ct::assume_aligned(q, 16_ic);
    k = ct::assume_aligned(k, 16_ic);
    v = ct::assume_aligned(v, 16_ic);
    o = ct::assume_aligned(o, 16_ic);

    auto q_view = ct::partition_view{ct::tensor_span{q, ct::extents{n, D}}, ct::shape<Br, D>{}};
    auto k_view = ct::partition_view{ct::tensor_span{k, ct::extents{n, D}}, ct::shape<Bc, D>{}};
    auto v_view = ct::partition_view{ct::tensor_span{v, ct::extents{n, D}}, ct::shape<Bc, D>{}};
    auto o_view = ct::partition_view{ct::tensor_span{o, ct::extents{n, D}}, ct::shape<Br, D>{}};

    int qb = static_cast<int>(ct::bid().x);
    int num_kv_tiles = (n + Bc - 1) / Bc;

    auto q_tile = q_view.load_masked(qb, 0);
    auto m = ct::full<f32_rows>(-FLT_MAX);
    auto l = ct::zeros<f32_rows>();
    auto acc = ct::zeros<f32_out>();

    for (auto kb : ct::irange(0, num_kv_tiles)) {
        auto k_tile = k_view.load_masked(kb, 0);
        auto v_tile = v_view.load_masked(kb, 0);
        auto scores = ct::mma(q_tile, ct::transpose(k_tile), ct::zeros<f32_scores>());
        scores = scores * scale;

        auto key_indices = kb * Bc + ct::iota<i32_keys>();
        auto key_mask = key_indices < n;
        scores = ct::select(key_mask, scores, ct::full<f32_scores>(-FLT_MAX));

        auto block_m = ct::reduce_max(scores, 1_ic);
        auto new_m = ct::max(m, block_m);
        auto alpha = ct::exp(m - new_m);
        auto p = ct::exp(scores - new_m);
        auto block_l = ct::sum(p, 1_ic);
        auto v_f32 = ct::element_cast<float>(v_tile);

        acc = acc * alpha + ct::matmul(p, v_f32);
        l = l * alpha + block_l;
        m = new_m;
    }

    o_view.store_masked(ct::element_cast<__half>(acc / l), qb, 0);
}

template<int Br, int Bc, int D>
cudaError_t flash_attention_forward_impl(const __half* q, const __half* k, const __half* v, __half* o, int n, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    int grid = (n + Br - 1) / Br;
    float scale = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(D)));
    flash_attention_forward_kernel<Br, Bc, D><<<grid, 1, 0, stream>>>(q, k, v, o, n, scale);
    return cudaGetLastError();
}

int main() {
    constexpr int n = 128;
    constexpr int d = 64;

    std::vector<__half> hq(n * d);
    std::vector<__half> hk(n * d);
    std::vector<__half> hv(n * d);
    std::vector<__half> ho(n * d);

    for (int i = 0; i < n * d; ++i) {
        hq[i] = __float2half(0.01f * static_cast<float>((i % 17) - 8));
        hk[i] = __float2half(0.01f * static_cast<float>((i % 13) - 6));
        hv[i] = __float2half(0.01f * static_cast<float>((i % 11) - 5));
    }

    __half* q;
    __half* k;
    __half* v;
    __half* o;

    cudaMalloc(&q, n * d * sizeof(__half));
    cudaMalloc(&k, n * d * sizeof(__half));
    cudaMalloc(&v, n * d * sizeof(__half));
    cudaMalloc(&o, n * d * sizeof(__half));

    cudaMemcpy(q, hq.data(), n * d * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(k, hk.data(), n * d * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(v, hv.data(), n * d * sizeof(__half), cudaMemcpyHostToDevice);

    cudaError_t err =  flash_attention_forward_impl<64, 64, 64>(q, k, v, o, n, 0);

    if (err != cudaSuccess) {
        std::printf("launch error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        std::printf("kernel error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaMemcpy(ho.data(), o, n * d * sizeof(__half), cudaMemcpyDeviceToHost);

    for (int i = 0; i < 8; ++i) std::printf("%f\n", __half2float(ho[i]));

    cudaFree(q);
    cudaFree(k);
    cudaFree(v);
    cudaFree(o);

    return 0;
}