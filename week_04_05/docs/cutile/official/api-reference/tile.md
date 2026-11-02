<!-- 来源：https://docs.nvidia.com/cuda/cuda-tile-cpp-api-reference/tile.html
     抓取日期：2026-10-17。内容版权归 NVIDIA 所有，此处仅为课程作业离线参考。 -->

# Tile

The ct::tile type represents an immutable multi-dimensional array of [scalars](general_principles.md#scalar) with a statically known [shape](general_principles.md#term-tile-shape). Tiles have value semantics.

Example

The following code builds a tile containing the following elements:

\\\begin{split}\begin{pmatrix} 0 & 1 \\ 2 & 3 \end{pmatrix}\end{split}\\

The tile can be copied and the two copies remain independent. There is typically no performance overhead for copying tiles even if the tile contains a large number of elements.

``` cpp
namespace ct = ::cuda::tiles;
using i32x2x2 = ct::tile<int, ct::shape<2, 2>>;

auto x = ct::iota<i32x2x2>();

// Performs a deep copy of 'x' to 'y'.
auto y = x;
```

## cuda::tiles::tile

template\<ct::scalar E, ct::tile_shape S\>  
struct tile final;    
A specializations \\T\\ of ct::tile satisfies the following requirements:

- `std::copyable<T>` 1

- `std::is_nothrow_move_constructible_v<T>` 2

- `std::is_nothrow_move_assignable_v<T>` 2

- `std::is_nothrow_swappable_v<T>` 2

All specializations of ct::tile are trivially copyable. 3

The object size of a specialization `ct::tile<E, S>` is the product of the object size of \\E\\ and the [shape size](general_principles.md#term-extents-size) of \\S\\. The alignment of `ct::tile<E, S>` is the alignment of \\E\\.

The program is ill-formed if \\E\\ or \\S\\ are cv-qualified.

The values of a tile are the possible combinations of the values of \\E\\ that may be arranged into a shape specified by \\S\\. The value representation of the tile (for example, the in memory arrangement of elements) is unspecified.

Exposition Only Member

unsigned char \_\_data\[/\* see below \*/\];    

For the purposes of defining the implicitly generated special member functions, the tile type contains an exposition only member \_\_data. The number of elements of \_\_data and its alignment are equal to the object size and alignment of the tile as specified in ct::tile.

Unless constructed through the default constructor, objects 4 of type \\E\\ exist in the storage of \_\_data and such objects are appropriately copied, moved or destroyed when the relevant special member function is invoked.

Member Aliases

using shape_type = S;    
Indicates the [tile shape](general_principles.md#term-tile-shape) of \\T\\.

using element_type = E;    
Indicates the [element type](general_principles.md#term-tile-element-type) of \\T\\.

using rank_type = typename S::rank_type;    
Indicates type used for indexing the dimensions of \\T\\.

using index_type = typename S::index_type;    
Indicates the `index_type` of the [tile shape](general_principles.md#term-tile-shape) \\S\\.

Default Constructor

tile() = default;    
Constructs an instance of \\T\\ whose elements are uninitialized. The only valid operation on the constructed object is destruction or overwrite by copy or move assignment. All other operations generate undefined behavior.

Conversions from Tile Like

template\<ct::tile_like O\>  
requires ct::tile_convertible_to\<O, tile\>  
\_\_tile\_\_ explicit(!ct::non_narrowing_tile_convertible_to\<O, tile\>) tile(O other) noexcept;    
Constructs an instance of \\T\\ from a [tile like](general_principles.md#tile-like) object `other` which is [tile convertible](general_principles.md#term-tile-conversion) to \\T\\. The constructed tile’s value is the value produced by the (possibly narrowing) [tile conversion](general_principles.md#term-tile-conversion) of `other` to \\T\\.

Example

In the following example, the first tile is constructed from a [scalar](general_principles.md#scalar) and the second tile is constructed from the conversion of another tile.

``` cpp
namespace ct = ::cuda::tiles;
ct::tile<int, ct::shape<>> x{2};

auto y = ct::full<ct::tile<int, ct::shape<4, 4>>>(2);

// Tile conversion from integers to floats
ct::tile<float, ct::shape<4, 4>> z{y};
```

Conversions to Scalars

template\<ct::scalar O\>  
requires ct::scalar_convertible_to\<E, O\> && /\* atomic constraint \*/  
\_\_tile\_\_ explicit(!ct::non_narrowing_scalar_convertible_to\<E, O\>) operator O() noexcept;    
Converts the [singleton tiles](general_principles.md#term-singleton-tile) \\T\\ to the [scalar](general_principles.md#scalar) type \\O\\. The value of the resulting object is the [scalar conversion](general_principles.md#term-scalar-conversion) of the unique element of the source tile. The atomic constraint validates that the [tile size](general_principles.md#term-tile-size) of \\T\\ is \\1\\.

Example

The following example converts a two dimensional singleton tile to a scalar of differing [element type](general_principles.md#term-tile-element-type).

``` cpp
namespace ct = ::cuda::tiles;
using f32x1x1 = ct::tile<float, ct::shape<1, 1>>;
f32x1x1 x = ct::full<f32x1x1>(2.0f);

double y{x}; // Performs scalar conversion
```

Deduction Guide

template\<ct::scalar O\>  
tile(O) -\> tile\<remove-cv-t\<O\>, ct::shape\<\>\>;    

Deduction guide which enables CTAD from [scalar](general_principles.md#scalar) arguments.

Example

The following example invokes the [tile conversion](general_principles.md#term-tile-conversion) constructor to produce a tile of type `ct::tile<int, ct::shape<>>`.

``` cpp
namespace ct = ::cuda::tiles;
ct::tile x{2};
```

Footnotes

1  
See § 18.6 \[concepts.object\] of ISO/IEC 14882:2024

2(1,2,3)  
See § 21.3.3 \[meta.type.synop\] of ISO/IEC 14882:2024

3  
See § 6.8.1 \[basic.types.general\] of ISO/IEC 14882:2024

4  
See § 6.7.2 \[intro.object\] of ISO/IEC 14882:2024
