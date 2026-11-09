# CUDA Tile C++ 速查表

## 出处记号（按可信度排序）
- **[E✓:xxx]**：课程示例，并且 notebook 里有编译运行输出（A10、CUDA 13.4.59、驱动 580.95.05、`-arch=sm_80`）
  - `add`、`flash_attention`、`bid`：`examples/hpc-for-ai-week-4-cuda-tile.ipynb` 中的同名 .cu
  - `attention`：`examples/attention.cpp`，是修正后的 flash_attention（见第 11 节）
- **[O:xxx]**：NVIDIA 官方文档，全文在 `official/` 下（2026-10-17 抓取，13.4 版）
  - `PG2.4`：`official/programming-guide/writing-tile-kernels.md`
  - `PG1.2.2.3`：`official/programming-guide/tile-programming-in-cuda.md`
  - `PG5.3.10.8`：`official/programming-guide/restrictions-in-tile-code.md`
  - `PG5.4`：`official/programming-guide/cpp-language-extensions-tile-excerpts.md`（只摘录了 tile 相关的句子）
  - `nvcc`：`official/nvcc/tile-compilation-in-cuda.md`
  - 其他名字指 `official/api-reference/<名字>.md`，例如 [O:partition_view]
- **[S:xxx]**：`nvidia-samples/xxx.cu`，NVIDIA 官方示例
- **[E:xxx]**：课程 notebook 中的代码，但没有编译输出
- **[H:行号]**：`cuda_tile.h`（13.4.92）。只用于官方文档没写到的细节
- **⚠**：没有任何示例运行过；如果只有 [O] 支持，第一次使用时要在 Modal 上验证

---

## 1. 环境要求

| 项目 | 要求 | 出处 |
|---|---|---|
| CUDA Toolkit | **13.3 起支持**。**建议用 13.4**：`strided_view`、`gather_scatter_view`、`max_element/min_element`、`partition_view` 的原子成员函数、bf16 的 `atomic_add`、`exp/tanh` 的 rounding mode、tile 代码中的 `switch`，都是 13.4 才加入的 | [O:general_principles] [O:release_notes] [O:PG2.4] |
| 驱动 | R580 或更高（课程实测 580.95.05） | [R:tileVectorAdd/README.md] [E✓:nb cell 1] |
| GPU 架构 | **最低 sm_80**，更低的架构不生成 tile 代码。课程在 A10（sm_86）上用 `-arch=sm_80` 跑通 | [O:general_principles] [O:nvcc] [E✓:add] |
| C++ 标准 | `cuda_tile.h`（包括 `ct::tile`）**需要 C++20**；tile kernel 本身可以用任何标准编写 | [O:general_principles] [O:nvcc] |
| nvcc 开关 | `--enable-tile`（nvcc 页面写成 `-enable-tile`，两种写法都可以；默认关闭） | [O:general_principles] [O:nvcc] |
| 头文件 | 只需 `#include "cuda_tile.h"`，它不依赖标准库和其他 CUDA 头文件。使用 `__half` 需要 `cuda_fp16.h`，使用 `__nv_bfloat16` 需要 `cuda_bf16.h` | [O:general_principles "Header and Namespace" / "Scalars"] |

- 官方编译命令：`nvcc --enable-tile -std=c++20 -arch sm_80 main.cu` [O:general_principles]；课程实测：`nvcc --enable-tile -std=c++20 -arch=sm_80 add.cu -o add` [E✓:add]
- **陷阱**：不写 `-arch` 时默认目标是 sm_75，**不生成 tile 代码，编译能通过，但启动时报运行时错误**（可以用 `cudaGetLastError()` 捕获）[O:general_principles] [O:nvcc]
- **陷阱**：用 `-rdc=true` 分离编译时，tile 代码仍然按整个程序编译，**不能引用其他编译单元里的函数或变量**；`__tile__`/`__tile_global__` 函数体必须和声明在同一个编译单元 [O:nvcc] [O:PG5.3.10.8]
- `-tile-only` / `-simt-only`：只生成其中一种代码。调用被跳过生成的 kernel 会报运行时错误 [O:nvcc]
- **陷阱**：T4 是 sm_75，不能运行 tile 代码。课程矩阵乘 notebook 的 T4 + CUDA 12.8 环境不能用于本作业
- **陷阱**：GCC 在 -O1 及以上开启 `_FORTIFY_SOURCE`，tile kernel 里的 `printf` 会编译失败，需要加 `-Xcompiler=-U_FORTIFY_SOURCE -Xcompiler=-D_FORTIFY_SOURCE=0` [R:9_CUDA_Tile/CMakeLists.txt]
- Modal 镜像需要用 CUDA **devel** 镜像（只挂 GPU 不会提供 nvcc）[E:cuda-matrix-multiplication notebook cell 1]，版本 ≥ 13.3，建议 13.4
- 编译成共享库：`nvcc --enable-tile -std=c++20 -arch=sm_80 -shared -Xcompiler -fPIC x.cu -o libx.so`。⚠ 文档没有提到 `-shared`；但 [O:nvcc] 说明 tile 代码会作为独立的 fatbinary 嵌入宿主目标文件，按理与 `.so` 兼容。阶段 2 冒烟测试时要验证
- Modal GPU 选择（⚠ 通用常识）：A10G = sm_86，A100 = sm_80，L40S = sm_89，H100 = sm_90。在 sm_80 上，`num_cta_in_cga` 提示只能取 1 [O:optimization_hints]

---

## 2. 执行模型（写 kernel 前要先理解）
- tile kernel **每个 block 执行一次**；程序员写的是整个 block 的代码，编译器决定 block 内用多少线程 [O:PG1.2.2.3] [O:PG2.4 §2.4.1-2.4.2]
- block 内**只有一条控制流**，不存在 warp divergence。**标量运算（索引、循环边界）由一个线程执行**，tile 运算由全部线程并行执行 [O:PG1.2.2.3]
- tile 是**不可变的值**：每个运算都产生新 tile，复制开销很小；编译器决定 tile 放在寄存器还是 shared memory 等位置 [O:PG1.2.2.3] [O:tile]
- **tile 不能作为 kernel 参数**，只能在 tile 代码内部创建和使用 [O:PG1.2.2.3]
- **tile 的每一维必须是 2 的幂，并且在编译期已知**；每维有实现定义的上限（13.4.92 头文件中是 2^24）[O:PG1.2.2.3] [O:general_principles "tile compatible shape"] [H:944-961]
- 内存模型：每个 block 相当于一个线程；一个 API 调用产生的多个内存操作可能并行执行。**用普通 `ct::store` 让多个元素写同一地址属于数据竞争（UB）** [O:general_principles "Memory Model"]

---

## 3. kernel 与函数的定义

```cpp
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuda_tile.h"
#include <cfloat>

namespace ct = cuda::tiles;
using namespace ct::literals;

template<int Br, int Bc, int D>
__tile_global__ void kernel(const __half* __restrict__ q, ..., __half* __restrict__ o, int n, float scale) {
    q = ct::assume_aligned(q, 16_ic);
    ...
}

__tile__ float helper(float x, float y) { return x + y; }   // tile 函数，相当于 __device__   [O:PG2.4 §2.4.1]
```
（kernel 部分来自 [E✓:attention]）

- `__tile_global__` 是 tile kernel 的入口；`__tile__` 用来标注可以从 tile 代码调用的函数 [O:PG2.4 §2.4.1]
- **`__device__` 函数不能从 tile 代码调用，`__tile__` 函数也不能从 SIMT 代码调用**；但两种 kernel 可以放在同一个 .cu 文件里 [O:PG2.4 §2.4.1 Note]
- 数组和标量参数的传法和 SIMT 一样 [O:PG2.4]；**kernel 参数不能是按值传递的 struct/class/union**，结构体要拆成指针加标量 [O:PG5.3.10.8]
- **tile 代码中不支持**（摘自 [O:PG5.3.10.8]）：
  - 在 `for`/`while`/`do` 循环或 `switch` 里 `return`
  - `goto`、递归、可变参数 `...`、虚函数、函数指针
  - `new`/`delete`、128 位类型、在设备端启动 kernel
  - 直接访问 `__half::__x`
- 不能使用 `blockIdx`/`threadIdx`/`gridDim`，要用 `ct::bid()`/`ct::num_blocks()`；`__cluster_dims__` 不能用于 tile kernel；`__grid_constant__` 会被忽略；`assert()` 可以用 [O:PG5.4]
- 模板 kernel，形状作为编译期参数 [E✓:attention] [S:tileLayerNorm]
- `__restrict__`：对 tile 的访存性能“至关重要”；如果指针实际有重叠，行为未定义 [O:PG2.4 §2.4.12.1]
- `ct::assume_aligned(p, 16_ic)`：**TMA 需要这个对齐保证**。`cudaMalloc` 返回的指针满足 16 字节对齐；**对它做偏移后的指针（例如某一层的权重切片）也必须保持 16 字节对齐，否则 UB** [O:PG2.4 §2.4.12.2] [E✓:attention]
- 整除假设：`ct::assume_divisible(x, 16_ic)` [S:tileMatmul] [O:assumptions]
- block 索引：`ct::bid()` 返回 `uint3`，`ct::num_blocks()` 返回 `dim3`，用 `.x/.y/.z` 访问 [O:PG2.4 §2.4.3] [E✓:bid]；也可以 `auto [x, y, z] = ct::bid();` [O:PG2.4 gemm]
- 可以直接按标量读写全局内存：`c[i] = ct::add(a[i], b[i]);` [E✓:add] [O:general_principles]；可以 `printf` [S:helloTile]
- 控制流：普通 `if`/`else` 和循环都可以，条件是标量 [O:PG2.4 §2.4.7]；`switch` 从 13.4 开始支持 [O:release_notes]

---

## 4. tensor_span 与 partition_view

```cpp
auto q_view = ct::partition_view{ct::tensor_span{q, ct::extents{n, D}}, ct::shape<Br, D>{}};    // [E✓:attention]
auto shape2d = ct::extents{8_ic, length};          // 8 是编译期常量，length 是运行时值   [O:PG2.4 §2.4.5.2]
auto v = ct::partition_view{ct::tensor_span{in, ct::extents{N}}, ct::shape{128_ic}};            // [O:PG2.4 edge_safe]
auto t = p.load(1, 2);                             // 取第 (1,2) 块                      [O:partition_view]
auto a_layout = ct::layout_right_mapping{ct::extents{Q, M, K}};                                   // [S:tileBmm]
```

- `tensor_span` = 原始指针 + `extents`；`partition_view` 把 span 切成固定大小的块，提供 `.load(idx...)` / `.store(tile, idx...)` [O:PG2.4 §2.4.6.1.1]
- `ct::extents` / `ct::shape` 有两种写法：NTTP 形式（`ct::extents<uint32_t, 4, 8>`）和花括号形式。**花括号形式可以混合编译期常量（`_ic`）和运行时值** [O:PG2.4 §2.4.5.2]
- **索引是块坐标，不是元素偏移**：块 `(i,j)` 覆盖元素 `(i*S0 + j0, j*S1 + j1)` [O:partition_view "partition view mapping"] [O:PG2.4 Figure 19]
- span 的 extents 可以是任意值，只有 tile 形状需要是 2 的幂 [E✓:attention] [O:PG2.4 edge_safe]
- 用 `const T*` 构造的 span 只能读，不能 store [O:tensor_span `storeable_tensor_span`]
- 其他视图：`ct::strided_view`（块之间有步长，可以留空隙或重叠）、`ct::gather_scatter_view`（某一维用索引 tile 选取），都需要 13.4 [O:PG2.4 §2.4.6.1] [O:release_notes]
- 其他布局：`layout_left`、`layout_right_padded`、`layout_left_padded`、`layout_strided` [O:layout_mappings]。⚠ 示例中都没有用到

---

## 5. 加载与存储（含越界处理）

```cpp
auto q_tile = q_view.load_masked(qb, 0);                          // 越界元素填 0              [E✓:attention]
o_view.store_masked(ct::element_cast<__half>(acc / l), qb, 0);    // 越界写入被丢弃            [E✓:attention]
auto r = p.load_masked(ct::view_padding_nan_t{}, 0, 2);           // 越界元素填 NaN            [O:partition_view] [E:load_masked]
auto s = p.load_masked<ct::view_padding::negative_inf>(i, j);     // 模板参数写法              [O:partition_view 签名] ⚠
auto t = view.load(i, j);  view.store(t, i, j);                   // 整块必须在范围内          [O:PG2.4 §2.4.6.1.3]
```

- **不带 mask 的 `load`/`store` 遇到部分越界的块是 UB**。带 mask 的版本可以用在任何块上，包括完全在范围内的块 [O:PG2.4 §2.4.6.1.3] [O:partition_view]
- **重要：完全越界的块，即使用 masked 版本也是 UB** [O:PG2.4 §2.4.6.1.3] [O:partition_view Note]。grid 必须严格等于 `ceil(n / tile)`；不能为了“对齐”多启动 block
- padding 取值：`view_padding_{zero, negative_zero, positive_inf, negative_inf, nan}_t{}`，默认是 zero；非 zero 的填充只能用于 basic 浮点元素类型（`__half`、bf16、float、double）[O:constant_wrappers_and_flags] [O:partition_view]
- 访存提示必须挂在**表达式语句**上：先声明 `ct::tile<...> x;`，再写 `[[ cutile::hint(0, latency=8) ]] x = view.load(i);`。**挂在 `auto x = view.load(...)` 这种声明上会被忽略** [O:optimization_hints] [O:PG2.4 §2.4.11.1]。`latency` 取值 1–10 [O:PG2.4 §2.4.11.3.3]
- 结构化访存优先用 `partition_view`，它可以降级到 TMA，比逐元素 gather 快很多 [O:PG2.4 §2.4.12.3]
- 指针 tile 方式（gather/scatter）[O:PG2.4 §2.4.6.2] [S:tileSpMV]：
  ```cpp
  auto offsets = 8 * bx + ct::iota<i32x8>();       // 标量 + 整型 tile
  auto mask    = offsets < N;
  auto tile    = ct::load_masked(arr + offsets, mask, 0);   // 指针 + 整型 tile = 指针 tile
  ct::store_masked(out + offsets, tile, mask);
  ```
  - C++ 版本**不会自动做边界检查**，需要自己构造 mask [O:PG2.4 §2.4.6.2.1]
  - **`load_masked(ptrs, mask)` 不给 padding 时，被屏蔽的元素值是未指定的**；需要确定值时要显式传 padding [O:memory_operations]
  - 指针 tile 的元素只能是指向数值类型的指针，不能是指向 struct 的指针，也不能是多级指针 [O:general_principles "Pointer Scalars"]

---

## 6. 构造与逐元素运算

```cpp
auto m   = ct::full<f32_rows>(-FLT_MAX);                       // [E✓:attention]
auto z   = ct::zeros<T>();   auto o = ct::ones<T>();            // [O:PG2.4 §2.4.4]
auto idx = kb * Bc + ct::iota<ct::tile<int, ct::shape<1, Bc>>>();   // [E✓:attention]
scores   = scores * scale;                                     // float 标量 × float tile    [E✓:attention]
auto z2  = 2.0f * x + y;                                       // [O:PG2.4 §2.4.8.2]
auto alpha = ct::exp(m - new_m);   auto mx = ct::max(m, block_m);   // [E✓:attention]
auto v32 = ct::element_cast<float>(v_tile);                     // [E✓:attention] [O:tile_operations]
```

- `iota` 按**行优先**展开整个 tile [O:tile_operations]
- **广播按 NumPy 规则** [O:PG2.4 §2.4.8.1] [O:general_principles]：
  - 标量会复制到每个元素
  - 长度为 1 的维度会拉伸
  - **低 rank 的操作数与高 rank 的操作数按尾部维度对齐**（例如 `(8,2)` 与 `(4,1,2)` 得到 `(4,8,2)`）
  - 两边对应维度都不是 1 且不相等时 ill-formed
  - attention 中 `(Br,1)` 与 `(Br,Bc)`/`(Br,D)` 的运算就是靠这个规则 [E✓:attention]
- **标量和 tile 混合运算的类型规则（很重要）** [O:PG2.4 §2.4.8.2] [O:general_principles "Arithmetic Conversions"]：
  - 结果的元素类型**取 tile 的元素类型**；如果标量需要窄化才能转成这个类型，表达式就 **ill-formed**
  - 例如 `int_tile + 2.5` ill-formed；**`float_tile * 2.0`（double 字面量）也 ill-formed**，要写成 `2.0f`
  - **`half_tile * scale` 或 `bf16_tile * scale`（`float scale`）同样 ill-formed**，要先 `element_cast<float>` 再计算 [推论自 O:general_principles]
  - 整型 → 浮点的窄化是允许的（例如 `int` 标量 × `float` tile）
  - `__half` 和 `__nv_bfloat16` 之间没有公共类型，混合运算 ill-formed
  - 比较运算不偏向任何一方：`2.0 == int_tile` 是合法的
- **整数运算不做整型提升**，有符号溢出是 UB [O:undefined_behavior_annex]
- 比较运算得到 bool tile；`&`、`&&`、`||`、`!` 可以组合 mask [O:arithmetic_operations] [E✓:attention]
- **`ct::select(cond, lhs, rhs)`：lhs 和 rhs 必须是同一类型 `T`**（不能直接传标量，要用 `ct::full<T>(v)`），cond 会广播 [O:tile_operations] [E✓:attention]
- 数学函数：`exp`、`exp2`、`log`、`log2`、`sqrt`、`rsqrt`、`pow`、`sin/cos/tan`、`sinh/cosh/tanh`、`ceil/floor`、`atan2` [O:math_operations]；`max`、`min`、`abs`、`fma`、`mulhi` [O:arithmetic_operations]
  - 支持 `__half`、`__nv_bfloat16`、`float`、`double`（basic floating point）[O:general_principles "Scalars"]
  - **不要显式写模板参数**（例如 `ct::exp<float>(x)`）：13.4 改变了模板参数顺序，这种写法会编译失败 [O:math_operations] [O:release_notes]
  - `ct::exp(x, ct::rounding_mode_constant<ct::rounding_mode::round_approximate>{})` 是更快的近似版本，**只支持 float**（13.4+）[O:math_operations] ⚠
  - 数学函数的精度和 NaN 行为“尚未完整规定”，不一定遵循 IEEE 754 [O:math_operations]
- 形状操作 [O:tile_operations]：
  - `ct::reshape(x, ct::shape{4_ic, 2_ic})` 或 `ct::reshape<ct::shape<4,2>>(x)`，按行优先重排
  - `ct::transpose(x)`：**交换前两维**，其余维度不变（等价于 `permute<1,0,2,...>`）[E✓:attention]
  - `ct::permute(x, ct::dimension_map{2_ic, 0_ic, 1_ic})` [O:PG2.4 §2.4.9.3]
  - `ct::broadcast(x, ct::shape{4_ic, 4_ic})`
  - `ct::cat<0>(a, b)` 或 `ct::cat(a, b, 0_ic)` [O:PG2.4 §2.4.5.2]
  - `ct::extract`
- SiLU（Qwen3MLP 需要）可以组合实现：`x / (1.0f + ct::exp(-x))`，x 为 float tile。组合本身尚未验证 ⚠

---

## 7. 归约与扫描

```cpp
auto block_m = ct::reduce_max(scores, 1_ic);       // (Br,Bc) → (Br,1)   [E✓:attention]
auto block_l = ct::sum(p, 1_ic);                   // (Br,Bc) → (Br,1)   [E✓:attention] [O:PG2.4 §2.4.9.2]
auto s2d     = ct::sum<1>(x);                      // NTTP 写法           [S:tileLayerNorm]
```

- **C++ 的归约总是保留被归约的维度（长度变为 1），rank 不变** [O:PG2.4 §2.4.9.2] [O:reductions_and_scans]
- **归约的运算在元素类型 E 中进行**（`op: E×E→E`）。对 `__half`/bf16 tile 求和会以半精度累加，所以**先 `element_cast<float>` 再归约** [O:reductions_and_scans "Definitions"]
- 归约的结合顺序未指定，浮点结果可能和参考实现有微小差异 [O:reductions_and_scans]
- 其他归约：`reduce_min`、`prod`、`all_of`、`any_of`、`reduce_bitand/or/xor`、`partial_sum`/`partial_prod`（扫描）、`max_element`/`min_element`（argmax/argmin，13.4+）[O:reductions_and_scans]

---

## 8. 矩阵乘

```cpp
auto scores = ct::mma(q_tile, ct::transpose(k_tile), ct::zeros<f32_scores>());   // half×half + float acc   [E✓:attention]
acc = acc * alpha + ct::matmul(p, v_f32);                                         // float×float → float      [E✓:attention]

auto acc = ct::full<f32_acc>(0.0f);                                               // 标准 GEMM 循环           [O:PG2.4 §2.4.9.1]
std::size_t num_k = (K + tk - 1) / tk;
for (auto k : ct::irange(std::size_t{0}, num_k)) {
    acc = ct::mma(aView.load_masked(bx, k), bView.load_masked(k, by), acc);
}
cView.store_masked(acc, bx, by);
```

- `mma(lhs, rhs, acc)` 计算 `lhs @ rhs + acc`，**返回类型与 acc 相同**；`matmul(lhs, rhs)` 没有累加器。两者都支持 rank 2 和 rank 3（批量）[O:matrix_multiplication]
- **mma 的元素类型组合**（官方表格，[O:matrix_multiplication]）：

  | lhs / rhs 元素类型 | acc 元素类型 |
  |---|---|
  | 8 位整数 | 32 位有符号整数 |
  | `__nv_fp8_e4m3`、`__nv_fp8_e5m2`、`__half` | `__half` 或 `float` |
  | **`__nv_bfloat16`、`__nv_tf32`、`float`** | **只能 `float`** |
  | `double` | `double` |

  lhs 和 rhs 必须是相同转换等级的浮点类型（或者位宽相同的整数）
- **matmul 的结果类型**：fp8/`__half` → `__half`；bf16/tf32/float → `float`；不能自定义。**需要其他结果类型时，用 mma 配合全零累加器** [O:matrix_multiplication Note]
- 形状：rank 2 为 `(N,K)×(K,M)+(N,M)`；rank 3 为 `(A,N,K)×(B,K,M)+(C,N,M)`，其中 A、B 要么等于 C，要么等于 1 [O:matrix_multiplication]
- mma/matmul 的数值行为（误差界、舍入方式）“目前没有规定” [O:matrix_multiplication]
- 推荐做法：**无论输入是什么精度，都用 FP32 累加，store 前再转换类型**；K 方向的尾块用 `load_masked` 补零，M/N 方向的边缘块用 `store_masked` 丢弃越界部分 [O:PG2.4 §2.4.9.1]
- 计算 Q·Kᵀ：把 K 块 `(Bc,D)` 用 `transpose` 转成 `(D,Bc)` [E✓:attention]

---

## 9. 循环

- `for (auto k : ct::irange(lo, hi[, step]))`：**step 必须 > 0**。**只有用 range-for 遍历 `ct::irange` 时**，编译器才能做流水线等优化 [O:PG2.4 §2.4.7.1] [O:integer_range]
- 迭代在 lo、hi 的整数类型 T 中进行，所以 lo 和 hi 的类型要一致，例如 `ct::irange(std::size_t{0}, num_k)` [O:PG2.4 gemm] [O:integer_range]
- persistent kernel：grid 等于 SM 数量，在 kernel 内用 `ct::irange(bid, total, num_blocks)` 遍历 [S:tileLayerNorm] [S:tileBmm]

---

## 10. kernel 启动

```cpp
add<<<4, 1>>>(a, b, c);                                          // [E✓:add]
show_bid<<<dim3(4, 3, 2), 1>>>(d_out);                           // [E✓:bid]
kernel<Br, Bc, D><<<grid, 1, 0, stream>>>(q, k, v, o, n, scale);   // [E✓:attention]
int num_blocks = (N + tile_size - 1) / tile_size;                // [O:PG2.4 §2.4.2.1]
```

- **第二个参数（block 维度）必须是 1** [O:PG2.4 §2.4.2]，也可以省略 [S:helloTile]
- 也可以用 `cudaLaunchKernel` / `cudaLaunchKernelEx` 启动，配置同样是 `grid, 1` [O:PG2.4 §2.4.2]
- kernel 启动是异步的；检查错误：先 `cudaGetLastError()`（启动错误，包括 tile 代码没有生成），再 `cudaDeviceSynchronize()`（执行错误）[O:nvcc] [E✓:attention]
- host 端可以写一个模板包装函数，计算 grid 后启动 kernel [E✓:attention `flash_attention_forward_impl`]。导出给 Python 时，在外面再包一层 `extern "C"` 函数，用 ctypes 调用 ⚠

---

## 11. flash attention 模式（[E✓:attention]，attention 模块的起点）

```
grid = ceil(n / Br)，每个 block 负责一个 Q 块
m = -FLT_MAX, l = 0, acc = 0                      (Br,1) (Br,1) (Br,D) float
for kb in irange(0, ceil(n/Bc)):
    s = mma(q, transpose(k), 0) * scale           (Br,Bc) float
    s = select(key_idx < n, s, full(-FLT_MAX))    屏蔽越界 key（select 的两个分支类型必须相同）
    m_new = max(m, reduce_max(s, 1))
    alpha = exp(m - m_new);  p = exp(s - m_new)
    acc = acc * alpha + matmul(p, float(v));  l = l * alpha + sum(p, 1);  m = m_new
o = half(acc / l)
```

- 用 `-FLT_MAX` 而不用 −inf：如果整行都被屏蔽，`exp(m - m_new)` 不会出现 inf−inf=NaN
- 这个示例只覆盖单序列、单头，只屏蔽越界 key；**没有 causal mask、batch、padding mask、GQA**
- 课程示例的问题：
  - notebook 第 5 单元使用了未声明的 `O_acc`，无法编译；`attention.cpp` 已改正为 `acc`
  - notebook 中 “applying causal mask” 的注释是错的，代码做的是 key 越界屏蔽
  - notebook 第 25/27/29/31 单元没有 `%%writefile`，也没有输出；第 11–23 单元只写了文件，没有编译。这些标为 [E]

---

## 12. 对 Qwen3 实现的直接影响
- **bf16**：bf16 是 basic floating point 类型，算术、数学函数和 mma 都支持（mma 需要 float 累加）[O:general_principles] [O:matrix_multiplication]。但课程和官方示例都**没有运行过 bf16 kernel**，阶段 2 冒烟测试应包含 bf16 的加载、mma、存储。另外要注意：**half/bf16 tile 与 float 标量混合运算是 ill-formed**，需要统一转换成 float 再计算
- **tile 维度必须是 2 的幂**：head_dim=128 可以直接用；hidden=2560、intermediate=9728 都能被 128/256 整除，用 128 或 256 宽的 tile 沿 K 方向循环
- **grid 大小不能超过 `ceil(n/tile)`**：完全越界的块即使用 masked 访问也是 UB
- **kernel 参数只能是指针和标量**：不能按值传结构体
- **权重切片指针必须保持 16 字节对齐**：因为使用了 `assume_aligned(…, 16_ic)`
- **归约前先转成 float**：`sum`/`reduce_max` 在元素类型中计算
- **attention**：在 [E✓:attention] 的基础上补充以下内容
  - batch 和 head 维度：用 `bid().y/.z` 分配，或使用 3D/4D 的 span
  - causal mask：`select(q_idx >= k_idx, s, full(-FLT_MAX))`
  - padding mask
  - GQA 的 KV 头映射
