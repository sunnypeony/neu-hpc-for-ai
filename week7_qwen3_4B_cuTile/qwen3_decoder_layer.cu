// Qwen3DecoderLayer in CUDA Tile C++, in the order of HF Qwen3DecoderLayer.forward:
//   h1  = x + self_attn(input_layernorm(x))
//   out = h1 + mlp(post_attention_layernorm(h1))
// The norms reuse rmsnorm.cuh, the attention path attention.cuh and the MLP mlp.cuh (the same code as qwen3_rmsnorm.cu,
// qwen3_attention.cu and qwen3_mlp.cu). The residual additions are a separate tile kernel, add_kernel.
// All tensors are bf16 row-major; x, out: (batch, seq_len, hidden); positions, mask: (batch, seq_len) int64.
#include "attention.cuh"
#include "mlp.cuh"

constexpr int ADD_BN = 1024;  // elements per block

// y = a + b over n elements, summed in fp32 and rounded to bf16 once (HF adds two bf16 tensors, which rounds the same way).
// Grid: ceil(n / ADD_BN).
__tile_global__ void add_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ y, int n) {
    a = ct::assume_aligned(a, 16_ic);
    b = ct::assume_aligned(b, 16_ic);
    y = ct::assume_aligned(y, 16_ic);
    auto a_view = ct::partition_view{ct::tensor_span{a, ct::extents{n}}, ct::shape<ADD_BN>{}};
    auto b_view = ct::partition_view{ct::tensor_span{b, ct::extents{n}}, ct::shape<ADD_BN>{}};
    auto y_view = ct::partition_view{ct::tensor_span{y, ct::extents{n}}, ct::shape<ADD_BN>{}};
    int i = ct::bid().x;
    auto sum = ct::element_cast<float>(a_view.load_masked(i)) + ct::element_cast<float>(b_view.load_masked(i));
    y_view.store_masked(ct::element_cast<bf16>(sum), i);
}

inline void launch_add(const bf16* a, const bf16* b, bf16* y, int n) {
    int grid = (n + ADD_BN - 1) / ADD_BN;
    add_kernel<<<grid, 1>>>(a, b, y, n);
}

// Caller-allocated scratch buffers:
//   normed, sublayer, h1: (batch, seq_len, hidden). normed holds input_layernorm and then post_attention_layernorm output;
//   sublayer holds the attention output and then the MLP output; h1 is the residual after attention.
//   q, q_tmp, attn: (batch, seq_len, q_heads * head_dim); k, k_tmp, v: (batch, seq_len, kv_heads * head_dim) (attention.cuh).
//   mlp_h: (batch, seq_len, inter) (mlp.cuh).
// Returns a cudaError_t value; 0 means success.
extern "C" int qwen3_decoder_layer(const void* x, const void* input_norm_w, const void* post_norm_w,
                                   const void* q_w, const void* k_w, const void* v_w, const void* o_w,
                                   const void* q_norm_w, const void* k_norm_w,
                                   const void* gate_w, const void* up_w, const void* down_w,
                                   const void* positions, const void* mask,
                                   void* normed, void* sublayer, void* h1,
                                   void* q, void* k, void* v, void* q_tmp, void* k_tmp, void* attn, void* mlp_h, void* out,
                                   int batch, int seq_len, int hidden, int inter, int q_heads, int kv_heads, int head_dim,
                                   float eps, float theta, float scale) {
    int tokens = batch * seq_len;
    launch_rmsnorm((const bf16*)x, (const bf16*)input_norm_w, (bf16*)normed, tokens, hidden, eps);
    launch_qwen3_attention((const bf16*)normed, (const bf16*)q_w, (const bf16*)k_w, (const bf16*)v_w, (const bf16*)o_w,
                           (const bf16*)q_norm_w, (const bf16*)k_norm_w, (const long long*)positions, (const long long*)mask,
                           (bf16*)q, (bf16*)k, (bf16*)v, (bf16*)q_tmp, (bf16*)k_tmp, (bf16*)attn, (bf16*)sublayer,
                           batch, seq_len, hidden, q_heads, kv_heads, head_dim, eps, theta, scale);
    launch_add((const bf16*)x, (const bf16*)sublayer, (bf16*)h1, tokens * hidden);
    launch_rmsnorm((const bf16*)h1, (const bf16*)post_norm_w, (bf16*)normed, tokens, hidden, eps);
    launch_qwen3_mlp((const bf16*)normed, (const bf16*)gate_w, (const bf16*)up_w, (const bf16*)down_w, (bf16*)mlp_h,
                     (bf16*)sublayer, tokens, hidden, inter);
    launch_add((const bf16*)h1, (const bf16*)sublayer, (bf16*)out, tokens * hidden);
    return finish_launches();
}
