# CUDA Tile C++ 速查表

## 出处记号（按可信度排序）
- **[E✓:xxx]**：课程示例，并且 notebook 里有编译运行输出（A10 GPU、CUDA 13.4.59、驱动 580.95.05、`-arch=sm_80`）
  - `add`、`flash_attention`、`bid`：`examples/hpc-for-ai-week-4-cuda-tile.ipynb` 中的同名 .cu
  - `attention`：`examples/attention.cpp`，与 notebook 中有输出的 flash_attention 是同一个 kernel（见第 10 节）
- **[S:xxx]**：`nvidia-samples/xxx.cu`，NVIDIA 官方示例
- **[E:xxx]**：课程 notebook 中的代码，但没有编译输出（`tensor_span`、`partition_view`、`load_masked`、`full`、`iota`、`reshape`、`select`、`permute`、`mma` 等单元）
- **[H:行号]**：`cuda_tile.h`（CUDA 13.4.92，`include/crt/cuda_tile.h`）。签名可信，但写法没有编译验证
- **[R:xxx]**：NVIDIA/cuda-samples `cpp/9_CUDA_Tile/xxx` 的 README / CMakeLists
- **[D:xxx]**：NVIDIA 在线文档，只看到了搜索摘要
- **⚠**：只有 [H] 或 [D] 支持，示例中没有出现，第一次使用时要在 Modal 上验证

---

## 1. 环境要求

| 项目 | 要求 | 出处 |
|---|---|---|
| CUDA Toolkit | **13.3 或更高**（课程实测用 13.4.59） | [R:*/README.md] [D:Programming Guide 2.4] [E✓:nb cell 1] |
| 驱动 | **R580 或更高**（课程实测 580.95.05） | [R:tileVectorAdd/README.md] [E✓:nb cell 1] |
| GPU 架构 | **最低 sm_80**。课程在 A10（sm_86）上用 `-arch=sm_80` 编译并运行成功 | [D:general_principles] [R:*/CMakeLists.txt] [E✓:add] |
| C++ 标准 | **C++20**（GCC ≥ 11） | [H:52-54] [R:tileVectorAdd/CMakeLists.txt] |
| nvcc 开关 | `--enable-tile` | [R] [D] [E✓] |
| 特殊限制 | `__nv_bfloat16` 的 `atomic_add` 需要 sm_90+ | [H:3779-3784] |

- **课程实测的编译命令：`nvcc --enable-tile -std=c++20 -arch=sm_80 add.cu -o add`** [E✓:add] [E✓:flash_attention]
- **陷阱**：不写 `-arch` 时 nvcc 默认目标是 sm_75，不生成 tile 代码，编译能通过，但 kernel 在运行时启动失败 [D:general_principles]
- **陷阱**：T4 是 sm_75，不能运行 tile kernel。课程另一个 notebook（`cuda-matrix-multiplication-...ipynb`）用的 T4 + CUDA 12.8 环境只适合 SIMT，**不能用于本作业**
- **陷阱**：GCC 在 -O1 及以上会开启 `_FORTIFY_SOURCE`，导致 tile kernel 里的 `printf` 无法编译。需要加 `-Xcompiler=-U_FORTIFY_SOURCE -Xcompiler=-D_FORTIFY_SOURCE=0` [R:9_CUDA_Tile/CMakeLists.txt]
- Modal 镜像：需要 CUDA **devel** 镜像（`nvidia/cuda:*devel*`），因为只挂 GPU 不会提供 nvcc [E:cuda-matrix-multiplication notebook cell 1]。本作业需要 13.3 以上的 devel 镜像
- 编译成共享库：`nvcc --enable-tile -std=c++20 -arch=sm_80 -shared -Xcompiler -fPIC x.cu -o libx.so`。⚠ `-shared -fPIC` 是普通 nvcc 用法，没有 tile 相关的资料
- 选 Modal GPU 的参考：A10G = sm_86（课程用过的同代卡），A100 = sm_80，L40S = sm_89，H100 = sm_90。⚠ 这是通用常识

---

## 2. kernel 定义

```cpp
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuda_tile.h"
#include <cfloat>                 // FLT_MAX

namespace ct = cuda::tiles;
using namespace ct::literals;     // 引入 16_ic 这类编译期整型字面量

template<int Br, int Bc, int D>
__tile_global__ void kernel(const __half* __restrict__ q, ..., __half* __restrict__ o, int n, float scale) {
    q = ct::assume_aligned(q, 16_ic);
    ...
}
```
（以上来自 [E✓:attention]）

- 用 `__tile_global__` 代替 `__global__`。CUDA 对 launch grid 中的**每个 block 执行一次**该函数，不提供线程概念 [E:nb cell 7] [S:helloTile] [D:Programming Guide 2.4]
- 可以做成模板 kernel，形状作为编译期参数 [E✓:attention] [S:tileLayerNorm]
- `__restrict__` 承诺指针之间不重叠，编译器可以更激进地优化 [E:nb cell 7] [S:tileVectorAdd]
- 对齐假设：`p = ct::assume_aligned(p, 16_ic);` [E✓:attention]，也可写成 `assume_aligned<16>(p)` [S:tileLayerNorm]。必须使用返回值；假设不成立时行为未定义 [S:tileMatmul 注释]
- 整除假设：`auto M = ct::assume_divisible(_M, 16_ic);` [S:tileMatmul]
- 索引：
  - `ct::bid()` 对应 blockIdx，`ct::num_blocks()` 对应 gridDim，支持 `.x/.y/.z` [E✓:bid]
  - 也可以 `auto [x, y, z] = ct::bid();` [S:tileTranspose]
  - 在 int 上下文中使用时写 `int qb = static_cast<int>(ct::bid().x);` [E✓:attention]
- kernel 内可以直接按标量读写全局内存：`c[i] = ct::add(a[i], b[i]);` [E✓:add]。也可以用 `printf` [S:helloTile]
- 可选的优化提示：`[[ using cutile : hint(0, occupancy=1), hint(0, num_cta_in_cga=2) ]]` [S:tileBmm]

---

## 3. tensor_span 与 partition_view

```cpp
auto q_view = ct::partition_view{ct::tensor_span{q, ct::extents{n, D}}, ct::shape<Br, D>{}};   // [E✓:attention]
ct::tensor_span y{&x[0], ct::extents{2, 4_ic}};              // 第 1 维运行时，第 2 维编译期   [E:tensor_span]
ct::partition_view p{x_tensor, ct::shape(2_ic, 2_ic)};       // 也可写 ct::shape<2,2>{}       [E:partition_view]
auto t = p.load(1, 2);                                       // 取第 (1,2) 块                 [E:partition_view]
using ExtND = ct::extents<uint32_t, N, D>;                   // 全编译期 extents             [S:tileLayerNorm]
auto a_layout = ct::layout_right_mapping{ct::extents{Q, M, K}};                                 // [S:tileBmm]
```

- `tensor_span` 是多维数组的视图，默认行优先 [E:nb cell 14] [H:3701]
- extents 可以混合运行时值（`n`）和编译期常量（`4_ic`、模板参数 `D`），编译期维度让编译器能做特化 [E:nb cell 14] [E✓:attention]
- `partition_view` 把 span 切成固定形状的块，rank 必须和 span 相同 [H:3797-3799]
- **load/store 的参数是块坐标，不是元素偏移** [E:partition_view 图示] [S:tileVectorAdd]
- **tile 每一维必须是 2 的幂**，每维以及总元素数都 ≤ 2^24 [H:944-961]。span 的 extents 不受这个限制（attention 中的 `n` 可以是任意值）[E✓:attention]
- 另有 `layout_left`、`layout_strided`、`strided_view`、`gather_scatter_view`，都是 ⚠ [H:3314, 3361, 4297, 4901]

---

## 4. 加载与存储（含越界处理）

```cpp
auto q_tile = q_view.load_masked(qb, 0);                     // 越界元素填 0               [E✓:attention]
o_view.store_masked(ct::element_cast<__half>(acc / l), qb, 0);   // 越界元素丢弃          [E✓:attention]
auto r = p.load_masked(ct::view_padding_nan_t{}, 0, 2);      // 越界元素填 NaN             [E:load_masked]
auto t = view.load(i, j);  view.store(t, i, j);              // 整块必须在范围内           [S:tileMatmul]
```

- `load_masked` 默认填 0 [S:tileMatmul 注释] [H:3730]。其他填充值 `view_padding_{zero,negative_zero,positive_inf,negative_inf,nan}_t{}` 作为第一个参数传入 [E:load_masked] [H:3734-3739]，只能用于浮点 tile [H:3770]
- 只有在 host 保证整除时才用不带 mask 的 `load`/`store` [S:tileMatmul]
- 访存提示：`[[ using cutile : hint(0, latency=4) ]]` 写在赋值语句前 [S:tileLayerNorm]
- 指针 tile 方式（gather/scatter）[S:tileSpMV]：
  ```cpp
  auto lane = ct::iota<ct::tile<int, ct::shape<ROWS>>>();
  auto v    = ct::load_masked(ptr + base + lane, valid_mask, 0);
  ct::store_masked(out + idx_tile, value_tile, valid_mask);
  ```

---

## 5. 构造与逐元素运算

```cpp
auto m   = ct::full<f32_rows>(-FLT_MAX);                     // [E✓:attention]
auto l   = ct::zeros<f32_rows>();                            // [E✓:attention]
auto idx = kb * Bc + ct::iota<ct::tile<int, ct::shape<1, Bc>>>();   // 标量 int 与 tile 混合  [E✓:attention]
scores   = scores * scale;                                   // 标量 float * tile               [E✓:attention]
auto alpha = ct::exp(m - new_m);                             // [E✓:attention]
auto new_m = ct::max(m, block_m);                            // 逐元素 max                      [E✓:attention]
auto v32 = ct::element_cast<float>(v_tile);                  // 类型转换                        [E✓:attention]
auto r   = ct::rsqrt(var + eps_tile);                        // [S:tileLayerNorm]
```

- `iota` 按行优先展开整个 tile：`shape<2,4>` 得到 `[[0,1,2,3],[4,5,6,7]]` [E:iota]
- **广播**：大小为 1 的维度会自动扩展。
  - attention 中 `(Br,1)` 的 `m`/`l`/`alpha` 直接与 `(Br,Bc)` 的 scores、`(Br,D)` 的 acc 运算；`(1,Bc)` 的 key mask 与 `(Br,Bc)` 运算 [E✓:attention]
  - 也可显式写 `ct::broadcast<ct::shape<H,D>>(row)` [S:tileRope]
- 浮点和整型标量都可以直接与 tile 运算 [E✓:attention]。layernorm 示例在循环外先用 `ct::full` 构造常量 tile，是为了让编译器把它提到循环外 [S:tileLayerNorm 注释]
- 比较运算得到 bool tile：`key_indices < n` [E✓:attention]、`(x % 2) == 0` [E:select]
- **条件选择**：`ct::select(cond, a, b)`，cond 可以广播 [E✓:attention] [E:select]
- 其他数学函数：`exp2`、`log`、`sqrt`、`tanh`、`pow`、`min`、`abs`、`fma` 等 ⚠ [H:2428-2484, 3066-3145]。只支持 `__half`、`__nv_bfloat16`、`float`、`double` 元素 [H:971-975]
- 具名算术 `ct::add(a, b)` 可用于标量 [E✓:add]
- 形状操作：
  - `ct::reshape<ct::shape<...>>(t)` [S:tileLayerNorm]，或 `ct::reshape(x, ct::shape{4_ic, 2_ic})` [E:reshape]
  - `ct::transpose(t)` 交换**前两维** [E✓:attention] [S:tileTranspose] [H:2830-2841]
  - `ct::permute(x, ct::dimension_map{2_ic, 0_ic, 1_ic})`：输出第 i 维 = 输入第 map[i] 维。`(4,2,2)` → `(2,4,2)`；只改变索引方式，不改变数据 [E:permute] [H:1841, 2800-2824]
  - ⚠ `ct::cat<Dim>(a, b)`、`ct::extract(...)` [H:3028, 3061]
- SiLU（Qwen3MLP 需要）可以组合实现：`x / (1 + ct::exp(-x))`。所用运算都在 [E✓] 中出现过，但这个组合本身尚未验证

---

## 6. 归约

```cpp
auto block_m = ct::reduce_max(scores, 1_ic);                 // (Br,Bc) → (Br,1)   [E✓:attention]
auto block_l = ct::sum(p, 1_ic);                             // (Br,Bc) → (Br,1)   [E✓:attention]
auto s2d     = ct::sum<1>(x);                                // 模板参数写法        [S:tileLayerNorm]
```

- **归约后 rank 不变，被归约的维度变成 1** [H:2494-2508]。保留 `(Br,1)` 的形状正好便于广播回 `(Br,Bc)` [E✓:attention]。要得到 1 维结果时再 `reshape` [S:tileLayerNorm]
- 其他归约 ⚠：`reduce_min`、`prod`、`max_element`（argmax）、`min_element`、`all_of`、`any_of`、`partial_sum`（前缀和）[H:2508-2675]

---

## 7. 矩阵乘

```cpp
auto scores = ct::mma(q_tile, ct::transpose(k_tile), ct::zeros<f32_scores>());   // half×half → float 累加  [E✓:attention]
acc = acc * alpha + ct::matmul(p, v_f32);                                         // float×float → float    [E✓:attention]

auto acc = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();                       // 标准 GEMM 循环          [S:tileMatmul]
for (auto k : ct::irange(0, nk)) {
    acc = ct::mma(a_view.load_masked(pid_m, k), b_view.load_masked(k, pid_n), acc);
}
```

- `mma(x, y, acc)` 计算 `x @ y + acc`，**结果类型与 acc 相同**；支持 2D 和 3D（批量）[E:mma] [H:2922]
- `matmul(x, y)` 直接返回新 tile，不需要累加器 [E✓:attention] [H:2993]
- **元素类型组合** [H:2860-2885]：
  - `__half` / fp8 输入 → acc 为 `__half` 或 `float` [E✓:attention] [S:tileMatmul]
  - **`__nv_bfloat16` / tf32 / `float` 输入 → acc 只能是 `float`**（float×float 已在 [E✓:attention] 和 [E:mma] 中出现）
  - 两个输入的底层浮点类型必须相同。attention 中先把 `v` 转成 float，再和 float 的 `p` 做 matmul [E✓:attention]
- `matmul` 的结果类型：`__half` 输入 → `__half`；bf16/tf32/float 输入 → `float` [H:2955-2968]
- 计算 Q·Kᵀ：把按行存的 K 块 `(Bc,D)` 做 `transpose` 得到 `(D,Bc)` [E✓:attention]
- 批量 mma 用 3D tile `(BQ,BM,BK) x (BQ,BK,BN)` [S:tileBmm]
- 循环既可以用 `ct::irange(0, n)` [E✓:attention] [S:tileMatmul]，也可以用普通 for [S:tileMatmul matmul_naive]

---

## 8. kernel 启动

```cpp
add<<<4, 1>>>(a, b, c);                                      // [E✓:add]
show_bid<<<dim3(4, 3, 2), 1>>>(d_out);                       // 3D grid       [E✓:bid]
kernel<Br, Bc, D><<<grid, 1, 0, stream>>>(q, k, v, o, n, scale);   // 带 stream  [E✓:attention]
vectorAdd<<<num_blocks>>>(...);                              // 省略 block 维度 [S:tileVectorAdd]
cudaError_t err = cudaGetLastError();                        // 启动错误       [E✓:attention]
err = cudaDeviceSynchronize();                               // 执行错误       [E✓:attention]
```

- **block 维度必须为 1**（tile kernel 不暴露线程），可以省略 [E✓:bid 注释] [S:helloTile]
- 典型 grid：`(n + Br - 1) / Br`，最后一块用 masked 访问处理 [E✓:attention]
- 可以在 host 端写一个模板包装函数，计算 grid 和 scale 后启动并返回 `cudaGetLastError()` [E✓:attention `flash_attention_forward_impl`]。导出给 Python 时，在外面再包一层 `extern "C"` 函数 ⚠（常规 CUDA 写法，ctypes 调用）
- persistent kernel 写法：grid 等于 SM 数量，kernel 内用 `ct::irange(bid, total, num_blocks)` 循环 [S:tileLayerNorm] [S:tileBmm]

---

## 9. flash attention 模式（[E✓:attention]，以后 attention 模块的起点）

```
grid = ceil(n / Br)，每个 block 负责一个 Q 块
m = -FLT_MAX, l = 0, acc = 0                      (Br,1) (Br,1) (Br,D)
for kb in irange(0, ceil(n/Bc)):
    s = mma(q, transpose(k), 0) * scale           (Br,Bc) float
    s = select(key_idx < n, s, -FLT_MAX)          屏蔽越界 key
    m_new = max(m, reduce_max(s, 1))
    alpha = exp(m - m_new);  p = exp(s - m_new)
    acc = acc * alpha + matmul(p, float(v));  l = l * alpha + sum(p, 1);  m = m_new
o = half(acc / l)
```

- 用 `-FLT_MAX` 而不是 −inf 做屏蔽值，这样一整行都被屏蔽时，`exp(m - m_new)` 不会出现 inf−inf=NaN
- 这个示例**只处理了单个序列、单个头**，只有 key 长度屏蔽，**没有 causal mask、batch、padding mask、GQA**，也没有用 `exp2` 优化。Qwen3 的 attention 需要在这个基础上扩展
- notebook 里的注释写着 “applying causal mask”，但代码实际做的是 key 越界屏蔽（`key_indices < n`），不是 causal

---

## 10. 课程示例的已知问题
- notebook `hpc-for-ai-week-4-cuda-tile.ipynb` 第 5 单元的 flash_attention.cu 在循环中写了 `O_acc = O_acc * alpha + ...`，但 `O_acc` 没有声明，这份代码无法编译。第 6 单元有运行输出，说明输出来自修改前的另一个版本。`examples/attention.cpp` 改成了 `acc`，是正确版本
- notebook 第 25、27、29、31 单元（reshape、select、permute、mma）没有 `%%writefile`，也没有输出；第 11、13、15、17、19、21、23 单元只写了文件，没有编译。这些标为 [E]

---

## 11. 对 Qwen3 实现的直接影响
- **bf16**：示例里都没有 bf16 的 kernel。头文件显示 bf16 输入的 mma 必须用 float 累加。阶段 2 冒烟测试时应同时验证一个 bf16 的 load、mma、store 流程；如果不行，就退回 fp16 或 fp32
- **tile 维度必须是 2 的幂**：head_dim=128 可以直接用；hidden=2560、intermediate=9728 都能被 128/256 整除，用 128 或 256 宽的 tile 沿 K 循环
- **attention**：在 [E✓:attention] 的基础上补上 batch 和 head 维度（可以按 `bid().y/.z` 分配，或用 3D/4D 的 span）、causal mask（`select(q_idx >= k_idx, ...)`）、padding mask，以及 GQA（多个 Q 头共用一个 KV 头的索引映射）
