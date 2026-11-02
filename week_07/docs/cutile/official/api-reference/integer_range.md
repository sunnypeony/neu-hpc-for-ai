<!-- 来源：https://docs.nvidia.com/cuda/cuda-tile-cpp-api-reference/integer_range.html
     抓取日期：2026-10-17。内容版权归 NVIDIA 所有，此处仅为课程作业离线参考。 -->

# Integer Range

ct::irange is a forward range representing an increasing sequence of integers separated by a step. The range is constructed with a lower bound \\L\\, exclusive upper bound \\U\\, and a step \\S \> 0\\. The range sweeps through the following values in increasing order:

\\\\ L + i \cdot S \quad \| \quad i \in \mathbb{Z} \quad i \geq 0 \quad L + i \cdot S \< U \\\\

A ct::irange provides the compiler with structured information about the loop iteration bounds which may be used to better optimize the code.

Example

The following code prints the values from the sequence \\(5, 7, 9, 11)\\. The lower bound is \\5\\, upper bound is \\12\\ and step is \\2\\.

``` cpp
namespace ct = ::cuda::tiles;
for (auto idx : ct::irange(5, 12, 2)) {
  printf("%i\n", idx);
}
```

## irange-sentinel

template\<ct::integral T\>  
struct irange-sentinel    
Exposition only sentinel type corresponding to ct::irange-iterator. It models the end position of a ct::irange.

The program is ill-formed if \\T\\ is cv-qualified.

Exposition Only Members

T \_\_end    
Exposition only member variable modeling the upper bound of a ct::irange. This member exists for the purposes of describing the implicitly defined special member functions.

Default Construction

constexpr irange-sentinel() noexcept = default    
Constructs an instance of ct::irange-sentinel in a valid but unspecified state. The behavior is undefined if any operation other than destruction or copy/move assignment is performed on such an object.

Construction From End

\_\_tile\_\_ \_\_host\_\_ \_\_device\_\_ constexpr irange-sentinel(T end) noexcept    
Direct-list-initializes \_\_end from end.

## cuda::tiles::irange_iterator

template\<ct::integral T\>  
struct irange_iterator    
Forward iterator of a ct::irange. The integer results and step computation is performed in the integral type T.

The program is ill-formed if T is const qualified.

Exposition Only Members

The following members exist for the purposes of describing the implicitly defined special member functions.

T \_\_current    
Exposition only member variable modeling the current value of the iterator yielded by a dereference.

T \_\_step    
Exposition only member modeling the value to add to this iterator during an increment.

Member Aliases

using difference_type = int64_t  
  
using value_type = T    

Default Construction

constexpr irange_iterator() noexcept = default    
Constructs this object in a valid but unspecified state. The behavior is undefined if any operation other than destruction or copy/move assignment is performed on such an object.

Construction From Current and Step

\_\_tile\_\_ \_\_host\_\_ \_\_device\_\_ constexpr irange_iterator(T current, T step) noexcept    
Direct-list-initializes \_\_current from current and \_\_step from step.

Dereference

\_\_tile\_\_ \_\_host\_\_ \_\_device\_\_ constexpr T operator\*() const noexcept    
Yields \_\_current.

Pre-Increment

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr irange_iterator &operator++() noexcept    
Advances \_\_current by \_\_step as if by \_\_current += \_\_step. Yields reference to \*this.

Post-Increment

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr irange_iterator operator++(int) noexcept    
Advances \_\_current by \_\_step as if by \_\_current += \_\_step. Yields a copy of the iterator prior to the increment operation.

Iterator Comparison

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr bool operator==(irange_iterator const &other) const noexcept    
Compares the \_\_current value of \*this and other for equality. The behavior is undefined if other was derived from a different ct::irange instance than \*this.

Note

`operator!=` is available by rewritten operator candidates.

Sentinel Comparison

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr bool operator==(irange-sentinel\<T\> const &other) const noexcept    
Returns `true` if \_\_current is not less than `other.__end`.

Note

`operator!=` is available by rewritten operator candidates.

## cuda::tiles::irange

template\<ct::integral T\>  
struct irange    
Forward range modeling an increasing sequence of integers separated by a step. For an example, see the introduction.

The program is ill-formed if T is const qualified.

Exposition Only Members

The following exposition only members exist for the purposes of describing the implicitly defined special member functions.

T \_\_lb    
Exposition only member variable modeling the inclusive lower bound of the range.

T \_\_ub    
Exposition only member variable modeling the exclusive upper bound of the range.

T \_\_step    
Exposition only member variable modeling the step size of the range.

Aliases

using iterator = irange_iterator\<T\>  
  
using const_iterator = irange_iterator\<T\>    

Construction From Bounds and Step

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr irange(T lb, T ub, T step = 1) noexcept    
Direct-list-initializes \_\_ub from `ub`, \_\_lb from `lb` and \_\_step from `step`. Let \\N\\ denote the largest value representable by T. The behavior is undefined if any of the following conditions hold after the initialization of members:

1.  \_\_step \<= 0

2.  \_\_ub \> N - \_\_step + 1.

Example

The following iteration sweeps through the sequence \\(-10, -9, -8, -7)\\. The step is not explicitly specified and defaults to \\1\\.

``` cpp
namespace ct = ::cuda::tiles;
for (auto idx : ct::irange(-10, -6)) {
  printf("%i\n", idx);
}
```

begin

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr iterator begin() const noexcept    
Yields iterator{\_\_lb, \_\_step}.

end

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr irange-sentinel\<T\> end() const noexcept    
Yields irange-sentinel\<T\>{\_\_ub}.

empty

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr bool empty() const noexcept    
Determines if iteration over this range would yield zero elements.

Example

The following code yields `true` in both calls `empty()` because the lower bound is greater than or equal to the upper bound.

``` cpp
namespace ct = ::cuda::tiles;
ct::irange x(20, 10);
auto r0 = x.empty();

ct::irange y(20, 20);
auto r1 = y.empty();
```

size

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr iterator::difference_type size() const noexcept    
Determines the number of elements this range would produce during iteration. This value direct-initializes the return type, possibly triggering overflow.

lower_bound

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr T lower_bound() const noexcept    
Yields \_\_lb.

upper_bound

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr T upper_bound() const noexcept    
Yields \_\_ub.

step

\_\_host\_\_ \_\_device\_\_ \_\_tile\_\_ constexpr T step() const noexcept    
Yields \_\_step.

Deduction Guides

template\<typename U1, typename U2\>  
irange(U1, U2) -\> ct::irange\<ct::arithmetic_tile_conversion_t\<U1, U2\>\>;  
  
template\<typename U1, typename U2, typename U3\>  
irange(U1, U2, U3) -\> ct::irange\<ct::arithmetic_tile_conversion_t\<ct::arithmetic_tile_conversion_t\<U1, U2\>, U3\>\>;    
Deduction guides enabling CTAD from integer arguments.
