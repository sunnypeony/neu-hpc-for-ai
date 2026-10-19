# CUDA Tile C++ API 摘要

来源：`cuda_tile.h`（`nvidia-cuda-crt==13.4.92`，`include/crt/cuda_tile.h`）。`Hxxxx` 表示该头文件的行号。
这里只记录签名和约束，用自己的话描述。**官方 API 文档全文已在 `official/api-reference/`，语义以官方文档为准**；本文件保留作为带头文件行号的快速索引。
命名空间：`cuda::tiles`（实际是 `cuda::tiles::inline __1`，H74），惯用别名 `namespace ct = cuda::tiles;`。

## 0. 编译前提
- 必须 C++20：头文件开头检查 `__cpp_concepts`，否则 `#error`（H52-54）。
- 头文件入口：`#include "cuda_tile.h"`（转发到 `crt/cuda_tile.h`）。
- 支持的元素类型前向声明：`__half`、`__nv_bfloat16`、`__nv_fp8_e5m2`、`__nv_fp8_e4m3`、`__nv_tf32`（H77-81）。使用 `__half` / `__nv_bfloat16` 的算术需要另外包含 `cuda_fp16.h` / `cuda_bf16.h`（示例中包含了 `cuda_fp16.h`）。

## 1. 形状、extents、整型常量
| API | 说明 | 位置 |
|---|---|---|
| `ct::extents<IndexType, Exts...>` | 类似 `std::extents`，可混合静态/动态维度；CTAD：`ct::extents{n, m}` | H742 |
| `ct::shape<Exts...>` | `= extents<uint32_t, Exts...>`，用作 tile 形状 | H963 |
| tile 形状约束（`tile_shape`） | 每维必须是 **2 的幂**，每维 ≤ 16777216，总元素 ≤ 16777216 | H944-961 |
| `ct::integral_constant<V>` / 字面量 `123_ic` | 编译期整型常量，`using namespace ct::literals;` | H318, H379-391 |
| `ct::strides`, `ct::offsets` | 步长 / 偏移描述 | H795, H847 |

## 2. tile 类型与构造
| API | 说明 | 位置 |
|---|---|---|
| `ct::tile<E, Shape>` | tile 值类型；标量可推导为 `tile<E, shape<>>`（rank-0） | H1566, H1589 |
| `ct::full<TileT>(v)` | 全部填 v | H2099 |
| `ct::zeros<TileT>()` / `ct::ones<TileT>()` | 全 0 / 全 1 | H2102, H2105 |
| `ct::iota<IntTileT>()` | 0,1,2,…（整型 tile） | H2702 |
| `ct::element_cast<E>(t)` | 逐元素类型转换 | H2856 |
| `ct::element_bitcast<E>(t)` | 位转换 | H2488 |

## 3. 块索引与循环
| API | 说明 | 位置 |
|---|---|---|
| `ct::bid()` | 返回 `uint3`，当前 block 在 grid 中的索引 | H1993 |
| `ct::num_blocks()` | 返回 `dim3`，grid 大小 | H2001 |
| `ct::irange(begin, end[, step])` | tile 友好的结构化循环 | H2043 |

## 4. 编译器假设（优化提示，违反即 UB）
`assume_aligned<A>(ptr)` / `assume_aligned(ptr, 16_ic)`、`assume_divisible`、`assume_bounded`、`assume_bounded_above/below`、`assume_divisible_strided`、`assume_aligned_strided`、`assume_blocked`（H1881-1987）。全部 `[[nodiscard]]`，必须使用返回值。

## 5. 逐元素运算
- 算术：`+ - * / %`，一元 `+ -`；具名版本 `add/sub/mul/div` 可带 rounding mode（H2200-2317）。
- 整数：`remainder`、`ceildiv`、`floordiv`、`mulhi`；位运算 `& | ^ ~ << >>`（H2319-2410, H2492）。
- 比较：`< <= > >= == !=` → bool tile（H2339-2379）；逻辑 `&& || !`（H2412-2426）。
- `max(a,b)` / `min(a,b)`，可选 NaN 传播模式（H2428-2464）；`fma(a,b,acc)`（H2479）；`abs`（H2484）。
- 数学函数（仅 `__half`/`__nv_bfloat16`/`float`/`double`，H971-975）：`exp`、`exp2`、`log`、`log2`、`sqrt`、`rsqrt`、`pow`、`tanh`、`sin/cos/tan`、`sinh/cosh`、`ceil/floor`、`atan2`（H3066-3145）；`isnan`、`isinf`（H2108-2111）。
- `select(cond, a, b)`：逐元素三元选择，cond 可广播到 a 的形状（H3033）。
- 二元运算的广播：两边形状按“维度为 1 可扩展”规则互相广播（`mutual_broadcast`, H1522）。

## 6. 形状变换
| API | 说明 | 位置 |
|---|---|---|
| `ct::reshape<Shape>(t)` / `ct::reshape(t, Shape{})` | 元素总数必须相同 | H2846 |
| `ct::broadcast<Shape>(t)` / `ct::broadcast(t, Shape{})` | 显式广播 | H2851 |
| `ct::transpose(t)` | 交换**前两维**：`shape<N,M,rest...>` → `shape<M,N,rest...>`（rank<2 时原样返回）；rank-3 批量转置要用 `permute` | H2830-2841 |
| `ct::permute(t, dimension_map)` | 任意维度置换 | H2824 |
| `ct::cat<Dim>(a, b)` | 沿 Dim 拼接，两者类型须相同 | H3028 |
| `ct::extract(t, Shape{}, idx...)` | 取子 tile，Shape 每维须整除原 tile | H3061 |

## 7. 归约与扫描
- `sum<D>(t)` / `sum(t, D_ic)`、`prod`、`reduce_max`、`reduce_min`、`reduce_bitand/or/xor`。
  **结果形状保持 rank，第 D 维变为 1**（`reduction_shape`，H2494-2508）。
- `max_element<D>` / `min_element<D>`：沿 D 的 argmax/argmin（H2546-2556）。
- `partial_sum` / `partial_prod`：前缀扫描，可选方向 `scan_direction::forward/backward`（H2627-2675）。
- `all_of` / `any_of`：bool 归约（H2563, H2569）。

## 8. 矩阵乘
- `ct::mma(a, b, acc)` → 返回新 acc（H2922）。
  - rank-2：`(M,K) x (K,N) + (M,N)`；rank-3：`(B,M,K) x (B,K,N) + (B,M,N)`，a/b 的批维可为 1（H2891-2903）。
  - 元素组合（H2860-2885）：
    - fp8 / `__half` 输入 → `__half` 或 `float` 累加
    - `__nv_tf32` / `__nv_bfloat16` / `float` 输入 → **只能 `float` 累加**
    - `double` → `double`；8 位整数 → `int32`
- `ct::matmul(a, b)` → 新 tile（H2993）；结果元素：fp8/`__half`→`__half`，tf32/bf16/float→`float`，double→double，int8→int32（H2955-2968）。

## 9. 指针 tile 的 gather/scatter 访存
指针 + 整型 tile 得到“指针 tile”（H2122-2128），然后：
| API | 说明 | 位置 |
|---|---|---|
| `ct::load(ptrs)` | 逐元素加载 | H2706 |
| `ct::load_masked(ptrs, mask[, padding])` | mask 为 false 的元素不访存，取 padding；不给 padding 时值未指定（[official/api-reference/memory_operations.md](official/api-reference/memory_operations.md)） | H2712, H2722 |
| `ct::store(ptrs, value)` / `ct::store_masked(ptrs, value, mask)` | 逐元素存储 | H2766, H2774 |
| `atomic_load/store[_masked]`、`atomic_add/sub/min/max/and/or/xor/xchg/compare_exchange[_masked]` | 原子操作；`atomic_add` 支持 int32/64、float、double、`__half`，`__nv_bfloat16` 需 sm_90+ | H3779-3784 |

## 10. tensor_span 与 layout
- `ct::tensor_span<T, Extents, Layout = layout_right, Accessor>`（H3639）。CTAD：
  - `ct::tensor_span{ptr, ct::extents{...}}` → 行优先（`layout_right`）（H3701）
  - `ct::tensor_span{ptr, mapping}`，mapping 如 `ct::layout_right_mapping{ct::extents{...}}`（H3700, H3179）
- 其他 layout：`layout_left`（列优先，H3314）、`layout_strided<Strides>` / `layout_strided_mapping<Extents, Strides>`（任意步长，H3361-3415）。
- `const T*` 构造的 span 不可 store（`storeable_tensor_span`，H3793）。

## 11. 视图（view）
所有视图的 `load/store` 参数都是**分块坐标**（第几个 tile），参数个数 = rank。
- `ct::partition_view<Span, TileShape>`（H3797-）：把 span 均匀切成 TileShape 大小的块，rank 必须相同。
  - `load(idx...)`：无越界处理
  - `load_masked<Padding = view_padding::zero>(idx...)` 或 `load_masked(view_padding_constant<P>{}, idx...)`：越界元素填 padding
  - `store(tile, idx...)` / `store_masked(tile, idx...)`：后者丢弃越界元素
  - 原子：`atomic_load[_masked]`、`atomic_store`、`atomic_add/sub` 等
  - 可加提示：`latency`、`allow_tma`
- `ct::view_padding`（H3703）：`zero`（默认）、`negative_zero`、`positive_inf`、`negative_inf`、`nan`；非 zero 只能用于浮点 tile（H3770）。
  别名：`view_padding_zero_t`、`view_padding_negative_inf_t` 等（H3734-3739）。
- `ct::strided_view{span, Shape{}, strides[, offsets]}`（H4297）：带自定义块步长/偏移的视图，接口同上。
- `ct::gather_scatter_view<Span, Shape, Dim>`（H4901）：第 Dim 维用整型 tile 作索引（gather），其余维为分块坐标。

## 12. 优化提示（attribute）
`[[ using cutile : hint(0, key=value), ... ]]` 或 `[[ cutile::hint(0, key=value) ]]`，可放在 kernel 声明前或语句前。示例中出现的 key：`latency`、`allow_tma`、`occupancy`、`num_cta_in_cga`（见 nvidia-samples）。
