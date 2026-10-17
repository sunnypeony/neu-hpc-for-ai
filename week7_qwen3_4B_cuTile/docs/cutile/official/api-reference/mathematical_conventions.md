<!-- 来源：https://docs.nvidia.com/cuda/cuda-tile-cpp-api-reference/mathematical_conventions.html
     抓取日期：2026-10-17。内容版权归 NVIDIA 所有，此处仅为课程作业离线参考。 -->

# Mathematical Conventions

When using mathematical notation in this reference document, the following conventions are observed:

- A sequence \\s = (x_0, x_1, \ldots, x_k)\\ uses zero-based indexing: \\s(i) = x_i\\.

- An empty product (a product over a sequence of length zero) is understood to have value \\1\\.

- An empty sum (a sum over a sequence of length zero) is understood to have value \\0\\.

- A computation described using mathematical notation is understood to occur in infinite precision and is not an evaluation in the C++ abstract machine. When discussing C++ expressions that are evaluated with C++ semantics, this is specifically noted and the expression is typeset as inline code.

- When an [integral scalar](general_principles.md#term-Integral-Scalars) object is typeset in mathematical notation, the value corresponds to the [numeric value](general_principles.md#term-Numeric-Value) of the object.
