# CUDA Tile C++ 速查表

## 出处记号
- **[S:xxx]**：`docs/cutile/nvidia-samples/xxx.cu`，NVIDIA 官方示例，能编译运行的写法（最可信）
- **[H:行号]**：`cuda_tile.h`，CUDA 13.4.92 的 `include/crt/cuda_tile.h`（获取方式见 README.md）。API 签名可信，但示例里没用过的写法**未经编译验证**
- **[R:xxx]**：NVIDIA/cuda-samples 中 `cpp/9_CUDA_Tile/xxx/README.md` 或 `CMakeLists.txt`
- **[D:xxx]**：NVIDIA 在线文档。本环境无法访问 docs.nvidia.com，只经搜索引擎摘要确认，**未读全文**
- ⚠ 表示只来自头文件或文档，示例中没有出现，第一次使用时需要在 Modal 上验证

---

## 1. 环境要求

| 项目 | 要求 | 出处 |
|---|---|---|
| CUDA Toolkit | **13.3 或更高**（13.3 是首个包含 CUDA Tile C++ 的版本；当前 PyPI 上最新为 13.4.92） | [R:*/README.md "Prerequisites"]、[D:Programming Guide 2.4]、[D:general_principles] |
| 驱动 | **R580 或更高** | [R:tileVectorAdd/README.md] |
| GPU 架构 | **最低 sm_80**（Ampere）。低于 sm_80 的目标不生成 tile 代码 | [D:general_principles]；示例 CMake 用 `SAMPLE_DISALLOW_ARCHS 75` 排除 sm_75 [R:*/CMakeLists.txt] |
| C++ 标准 | **C++20**（host 和 device 都要；GCC ≥ 11） | [H:52-54]、[R:tileVectorAdd/CMakeLists.txt]、[D:general_principles] |
| nvcc 开关 | `--enable-tile` | [R:*/CMakeLists.txt]、[D:general_principles] |
| 特殊限制 | `__nv_bfloat16` 的 `atomic_add` 需要 sm_90+ | [H:3779-3784] |

- 文档给出的编译命令：`nvcc --enable-tile -std=c++20 -arch sm_80 main.cu` [D:general_principles]
- **陷阱**：不写 `-arch` 时 nvcc 默认目标是 sm_75，不生成 tile 代码，**编译能通过，但 kernel 启动在运行时失败** [D:general_principles]。务必显式写 `-arch`（A100 用 `sm_80`，H100 用 `sm_90`）。
- **陷阱**：GCC 在 -O1 及以上自动开启 `_FORTIFY_SOURCE`，会让 tile kernel 里的 `printf` 无法编译。需要加 `-Xcompiler=-U_FORTIFY_SOURCE -Xcompiler=-D_FORTIFY_SOURCE=0` [R:9_CUDA_Tile/CMakeLists.txt]
- 编译成共享库：`nvcc --enable-tile -std=c++20 -arch sm_90 -shared -Xcompiler -fPIC qwen3_mlp.cu -o libmlp.so`。⚠ `-shared -fPIC` 是普通 nvcc 用法，没有找到 tile 相关的文档或示例
- 选 Modal GPU 的参考：A100 = sm_80，L40S = sm_89，H100 = sm_90，B200 = sm_100。⚠ 这是通用常识，不是来自 tile 文档

---

## 2. kernel 定义

```cpp
#include "cuda_tile.h"
#include "cuda_fp16.h"            // 使用 __half 时需要；bf16 用 cuda_bf16.h（⚠ 示例里没有用到 bf16）

namespace ct = cuda::tiles;

__tile_global__ void vectorAdd(__half* __restrict__ a, __half* __restrict__ b,
                               __half* __restrict__ c, std::size_t n) {
  using namespace ct::literals;   // 引入 16_ic 这类编译期整型字面量
  a = ct::assume_aligned(a, 16_ic);
  ...
}
```

- 用 `__tile_global__` 代替 `__global__` [S:helloTile] [S:tileVectorAdd] [D:Programming Guide 2.4]
- 一个 tile kernel 实例负责**一整个 block**，不存在 threadIdx，由编译器把 tile 运算映射到线程上 [D:Programming Guide 2.4]
- kernel 可以是模板，把形状写成编译期参数（NTTP），编译器能折叠常量 [S:tileLayerNorm] [S:tileBmm] [S:tileRope]
- `extern "C" __tile_global__ void f(...)` 可以使用 [tileMatmulAutotuner/matmul.cu，未复制进本目录]
- kernel 前可以加优化提示：`[[ using cutile : hint(0, occupancy=1), hint(0, num_cta_in_cga=2) ]]` [S:tileBmm]；也可写成 `[[cutile::hint(0, occupancy = OCCUPANCY)]]` [S:tileSpMV]
- 指针参数建议加 `__restrict__`，再用 `ct::assume_aligned` 声明对齐。两种写法：`assume_aligned(p, 16_ic)` [S:tileVectorAdd] 或 `assume_aligned<16>(p)` [S:tileLayerNorm]。返回值必须使用；如果假设不成立，行为未定义 [S:tileMatmul 注释] [H:1960-1962]
- 维度可整除的假设：`auto M = ct::assume_divisible(_M, 16_ic);` [S:tileMatmul]
- block 索引：`ct::bid()` 返回 `uint3`，可写 `ct::bid().x` 或 `auto [x, y, z] = ct::bid();`。grid 大小：`ct::num_blocks().x` [S:tileTranspose] [S:tileBmm] [H:1993-2001]
- kernel 内可以 `printf`，可以直接解引用标量指针（`*x = 200;`），可以读写普通全局内存 [S:helloTile]
- tile kernel 和普通 SIMT kernel 可以在同一个 .cu 文件里，通过全局内存交换数据 [S:helloTile]

---

## 3. tensor_span 与 partition_view

```cpp
// 运行时形状、行优先
ct::tensor_span a_span{a, ct::extents{n, m}};                          // [S:tileTranspose]
auto view_a = ct::partition_view{a_span, ct::shape<CHUNK_N, CHUNK_M>{}};
auto view_v = ct::partition_view{v_span, ct::shape{1024_ic}};          // 用字面量写形状 [S:tileVectorAdd]

// 编译期形状
using ExtND = ct::extents<uint32_t, N, D>;                             // [S:tileLayerNorm]
auto pX = ct::partition_view(ct::tensor_span{X, ExtND{}}, ct::shape<BLOCK_N, BLOCK_D>{});

// 显式写 layout mapping
auto a_layout = ct::layout_right_mapping{ct::extents{Q, M, K}};        // [S:tileBmm]
auto pA = ct::partition_view{ct::tensor_span{a_ptr, a_layout}, ct::shape<BQ, BM, BK>{}};
```

- `tensor_span` 表示“指针 + 各维长度 + 布局”。默认布局是行优先（`layout_right`，最后一维连续）[H:3701]。另有 `layout_left` 和带任意步长的 `layout_strided` [H:3314, H:3361-3415] ⚠ 示例中未使用
- `partition_view` 把 span 均匀切成固定大小的 tile 网格。tile 形状的 rank 必须等于 span 的 rank [H:3797-3799] [D:partition_view]
- **load/store 的参数是 tile 网格坐标（第几块），不是元素偏移。** 例如 `view.load(1, 2)` 取第 (1,2) 块 [S:tileVectorAdd] [D:partition_view 示例]
- **tile 每一维必须是 2 的幂**；每维以及总元素数都 ≤ 2^24 [H:944-961]。形状不是 2 的幂时（如 hidden=2560），要取更大的 2 的幂 tile 配合 masked 加载，或按能整除的 2 的幂分块（2560 = 20 × 128）
- 用 `const T*` 构造的 span 只能读，不能 store [H:3793]
- 不需要维度时可用大小为 1 的维度，再 `reshape` 掉。例如 RoPE 用 `ct::shape<1, BLOCK_QH, 1, BLOCK_HD>` 取 4 维张量的一个切片 [S:tileRope]
- 其他视图（⚠ 示例中未使用）：
  - `ct::strided_view{span, shape, strides[, offsets]}`：自定义块步长 [H:4297]
  - `ct::gather_scatter_view<Span, Shape, Dim>`：第 Dim 维用整型 tile 作为索引 [H:4901]

---

## 4. tile 的加载与存储（含越界处理）

### 4.1 通过 partition_view（常用）
```cpp
auto t = view.load(i, j);          // 不做越界检查：前提是整块都在范围内      [S:tileMatmul matmul]
auto t = view.load_masked(i, j);   // 越界元素填 0，不访存                    [S:tileVectorAdd] [S:tileMatmul matmul_naive]
view.store(t, i, j);               // 前提是整块都在范围内                    [S:tileMatmul]
view.store_masked(t, i, j);        // 越界元素被丢弃                          [S:tileVectorAdd] [S:tileTranspose]
```
- 什么时候用不带 mask 的版本：只有在保证整除时（例如 host 端先检查 `M % TILE_M == 0`）才用 `load`/`store`，编译器会据此省掉边界处理 [S:tileMatmul 注释]。拿不准就用 `_masked`
- `load_masked` 的默认 padding 为 0 [S:tileMatmul 注释 “default zero padding”] [H:3730-3731]
- 其他 padding ⚠（只在头文件中出现）：`ct::view_padding::{zero, negative_zero, positive_inf, negative_inf, nan}`；非 zero 只能用于浮点 tile [H:3703-3770]。两种写法：
  ```cpp
  auto s = view.load_masked<ct::view_padding::negative_inf>(i, j);      // [H:3867 模板参数版本]
  auto s = view.load_masked(ct::view_padding_negative_inf_t{}, i, j);   // [H:3879, H:3737]
  ```
  在 attention 中，越界的 key 位置可以用 −inf 填充，这样 softmax 后为 0
- 访存提示：语句前加 `[[ using cutile : hint(0, latency=4) ]]` [S:tileLayerNorm]，或 `[[ cutile::hint(0, latency=5) ]]` [S:tileMatmul]；`hint(0, allow_tma=false)` [S:tileLayerNorm]
- tile 变量可以先声明后赋值，以便在赋值语句上挂提示：`TileT x; [[...]] x = view.load(...);` [S:tileMatmul] [S:tileLayerNorm]

### 4.2 通过指针 tile（gather/scatter，适合不规则访问）
```cpp
auto lane  = ct::iota<ct::tile<int, ct::shape<ROWS>>>();             // 0..ROWS-1        [S:tileSpMV]
auto valid = (row_base + lane) < num_rows;                           // bool tile
auto v     = ct::load_masked(ptr + row_base + lane, valid, 0);       // 指针 + 整型 tile = 指针 tile；mask 为 false 处取 0
ct::store_masked(out + idx_tile, value_tile, valid);                 // [S:tileSpMV]
```
- 签名：`load(ptrs)`、`load_masked(ptrs, mask[, padding])`、`store(ptrs, v)`、`store_masked(ptrs, v, mask)` [H:2706-2774]
- 实现 padding mask 时（如 batch 中长短不一的序列），可以先构造 bool tile 再配合 `select` 使用（见第 5 节）

---

## 5. 逐元素运算
```cpp
auto c = a + b;                                   // [S:tileVectorAdd]
auto y = (x - mean_col) * rstd_col;               // (N,D) 与 (N,1) 隐式广播 [S:tileLayerNorm]
auto r = ct::rsqrt(var + eps_tile);               // [S:tileLayerNorm]
auto f = ct::element_cast<float>(x_tile);         // 类型转换，常用于 half→float 计算再转回 [S:tileLayerNorm]
auto e = ct::full<ct::tile<float, ct::shape<BN>>>(1e-5f);   // 填充常量 [S:tileLayerNorm]
auto z = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();   // [S:tileMatmul]
```
- 广播规则：大小为 1 的维度可以自动扩展。layernorm 先把 `(BN,)` reshape 成 `(BN,1)`，再与 `(BN,BD)` 运算 [S:tileLayerNorm]。也可以显式写 `ct::broadcast<ct::shape<H, D>>(row)` [S:tileRope]，或 `ct::broadcast(t, ct::shape<R,C>{})` [S:tileSpMV]
- 标量和 tile 混合运算：整型已在示例中出现（`offset + (k + col_tile) * ROWS + row_tile`）[S:tileSpMV]。浮点标量 ⚠ 头文件允许（标量可推导为 rank-0 tile [H:1589]），但示例为了循环外提改用 `ct::full` [S:tileLayerNorm 注释]
- 数学函数：`ct::exp`、`exp2`、`log`、`log2`、`sqrt`、`rsqrt`、`pow`、`tanh`、`sin`、`cos`、`abs`、`max(a,b)`、`min(a,b)`、`fma` [H:2428-2484, H:3066-3145]。只支持 `__half`、`__nv_bfloat16`、`float`、`double` 元素 [H:971-975]。示例中只用到了 `rsqrt`，其余为 ⚠
- 比较运算 `< <= > >= == !=` 返回 bool tile；`&` `&&` `||` `!` 可以组合 mask [H:2339-2426] [S:tileSpMV 用 `&`]
- 条件选择 ⚠：`ct::select(cond, a, b)`，cond 可以广播 [H:3033]。可用于把 mask 外的分数设为 −inf
- 形状操作：
  - `ct::reshape<ct::shape<...>>(t)`：元素总数不变 [S:tileLayerNorm] [S:tileRope]
  - `ct::transpose(t)`：交换**前两维** [S:tileTranspose] [H:2830-2841]
  - ⚠ `ct::permute(t, ct::dimension_map<0,2,1>{})`：输出第 i 维 = 输入第 map[i] 维 [H:1841, H:2800-2824]
  - ⚠ `ct::cat<Dim>(a, b)` [H:3028]、`ct::extract(t, ct::shape<...>{}, i...)` [H:3061]
- ⚠ 拼接 SiLU（Qwen3MLP 需要）：`x / (1 + exp(-x))`，或 `x * (1/(1+exp(-x)))`，只用到上面列出的运算

---

## 6. 归约
```cpp
auto s2d = ct::sum<1>(x);                         // (BN,BD) → (BN,1)    [S:tileLayerNorm]
auto s1d = ct::reshape<ct::shape<BN>>(s2d);       // 去掉大小为 1 的维度
auto rs  = ct::sum(acc, 1_ic);                    // 另一种写法         [S:tileSpMV]
```
- **归约后 rank 不变，被归约的维度变成 1** [H:2494-2508]，这是示例中总要接 `reshape` 的原因 [S:tileLayerNorm] [S:tileSpMV]
- 其他归约 ⚠：`reduce_max<D>`、`reduce_min<D>`、`prod<D>`、`max_element<D>`（argmax）、`min_element<D>`、`all_of`、`any_of`、`partial_sum<D>`（前缀和）[H:2508-2675]
- online softmax 需要的组合 ⚠：`m = reduce_max<1>(s)`，`p = exp(s - m)`，`l = sum<1>(p)`，都按上面签名推出，尚未编译验证

---

## 7. 矩阵乘
```cpp
auto acc = ct::zeros<ct::tile<float, ct::shape<BM, BN>>>();
int nk = (K + BK - 1) / BK;
for (auto k : ct::irange(0, nk)) {                // tile 友好的循环 [S:tileMatmul]；普通 for 也可以 [S:tileMatmul matmul_naive]
  auto a = a_view.load_masked(pid_m, k);          // (BM,BK) __half
  auto b = b_view.load_masked(k, pid_n);          // (BK,BN) __half
  acc = ct::mma(a, b, acc);                       // acc += a @ b，fp16 输入、fp32 累加 [S:tileMatmul]
}
c_view.store_masked(acc, pid_m, pid_n);
```
- `ct::mma(a, b, acc)` 返回新的 acc，需要赋值回去 [S:tileMatmul] [H:2922]
- rank-3 批量版本：`(BQ,BM,BK) x (BQ,BK,BN) + (BQ,BM,BN)`，a/b 的批维可以为 1 [S:tileBmm] [H:2891-2903]
- **元素类型组合** [H:2860-2885]：
  - `__half` / fp8 输入 → 累加器为 `__half` 或 `float`
  - **`__nv_bfloat16` / tf32 / `float` 输入 → 累加器只能是 `float`**
  - `double` → `double`；int8 → int32
  - 两个输入的底层浮点类型必须相同
- 输出想要半精度：先 `ct::element_cast<T>(acc)` 再 store [S:tileBmm]
- ⚠ `ct::matmul(a, b)` 直接返回结果 tile；`__half` 输入时结果是 `__half`，bf16/float 输入时是 `float` [H:2955-2993]
- 计算 Q·Kᵀ：K 块 `(BN, D)` 用 `ct::transpose` 得到 `(D, BN)` 再做 mma [S:tileTranspose 展示了 transpose 用法]。⚠ mma 与 transpose 组合在示例中没有出现
- 线程块调度：grouped ordering 提升 L2 复用；persistent kernel 用 `ct::irange(bid, total_tiles, num_blocks)` 遍历 [S:tileBmm]

---

## 8. kernel 启动
```cpp
vectorAdd<<<num_blocks>>>(d_a, d_b, d_c, N);                      // 只写 grid      [S:tileVectorAdd]
transpose<<<dim3(nbn, nbm)>>>(d_a, d_b, n, m);                    // 2D grid        [S:tileTranspose]
matmul<<<grid, 1>>>(d_C, d_A, d_B, M, N, K);                      // 第二个参数必须为 1 [S:tileMatmul]
kernel<T, BN, BD, ...><<<dim3(NUM_SMS, 1, 1)>>>(...);             // 模板 kernel    [S:tileLayerNorm]
checkCudaErrors(cudaGetLastError());                              // 检查启动错误
checkCudaErrors(cudaDeviceSynchronize());                         // 检查执行错误   [S:helloTile]
```
- **每个 block 的线程数必须是 1**，可以省略不写 [S:helloTile 注释]
- grid 通常为 `ceil(元素数 / tile 大小)`，最后一块用 masked 加载/存储处理 [S:tileVectorAdd]
- persistent 写法：grid 等于 SM 数量，kernel 内用 grid-stride 的 `irange` 循环 [S:tileLayerNorm] [S:tileBmm]
- 内存管理（`cudaMalloc`、`cudaMemcpy`）和普通 CUDA 一样 [S:*]
- ⚠ 给 Python 调用：在 .cu 里写一个 `extern "C"` 的 host 函数，在其中用 `<<<>>>` 启动 kernel，编译为 `.so` 后用 ctypes 调用。这是常规 CUDA 做法，不是 tile 文档的内容

---

## 9. 对 Qwen3 实现的直接影响
- bf16 权重可以用 mma（fp32 累加）。但示例全部是 fp16/float，**bf16 路径需要先写一个最小 kernel 在 Modal 上验证**
- tile 维度必须是 2 的幂：head_dim=128 可以；hidden=2560、intermediate=9728 都能被 128 整除，可以用 128 或 256 宽的 tile 沿 K 循环
- flash attention 需要 `reduce_max`、`exp`、`select`、`transpose` + `mma`，这些都是 ⚠ 条目，stage-1 之前应先写最小测试 kernel 确认
