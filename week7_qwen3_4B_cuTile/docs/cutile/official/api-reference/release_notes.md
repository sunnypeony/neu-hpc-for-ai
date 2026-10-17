<!-- 来源：https://docs.nvidia.com/cuda/cuda-tile-cpp-api-reference/release_notes.html
     抓取日期：2026-10-17。内容版权归 NVIDIA 所有，此处仅为课程作业离线参考。 -->

# Release Notes

## CUDA 13.4

### New Features

- New ct::strided_view type for performing structured memory accesses over chunks of data separated by a stride.

- New ct::gather_scatter_view type for performing non-adjacent memory access to chunks of data along a gather-scatter dimension.

- New ct::partition_view type member functions: `atomic_and()`, `atomic_or()`, `atomic_xor()`, `atomic_max()`, `atomic_min()`, `atomic_add()`, `atomic_sub()`.

- New ct::max_element() and ct::min_element() functions.

- Tile argument constraint for ct::isinf() and ct::isnan() changed from to `basic_floating_point_tile` to `floating_point_tile` (more floating point types now supported).

- ct::atomic_sub() and ct::atomic_add() now support tile with element type `__nv_bfloat16`, when targeting architecture \>= sm_90.

- Added explicit rounding mode template parameter to ct::exp() and ct::tanh(). Supported modes are [round full](general_principles.md#term-Round-Full) and [round approximate](general_principles.md#term-Round-Approximate).

- New ct::strides type for representing stride values in layout mappings and ct::strided_view. Associated APIs include ct::strides_like, ct::dynamic_stride, and ct::strides_equal().

- ct::layout_strided_mapping now accepts ct::strides in addition to ct::extents when specifying stride values.

- The bitwise complement, left shift, and right shift APIs now support tiles of `bool`. For details, see ct::operator~(), ct::operator\<\<(), and ct::operator\>\>().

- Switch statements are now supported in tile code. See the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html#restrictions-in-tile-code) for limitations.

### Compatibility Notes

- The addition of the rounding mode template parameter changes the template signature of ct::exp() and ct::tanh(). The first template parameter is now `rounding_mode` rather than the tile element type. Code that explicitly specified the tile element type as a template argument in CUDA 13.3, such as `ct::exp<double>(0.0)`, will no longer compile. Users should rely on template argument deduction instead, e.g. `ct::exp(tile)`.

## CUDA 13.3

- Initial release
