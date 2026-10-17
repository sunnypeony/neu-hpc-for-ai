<!-- 来源：https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html (5.3.10.8 Restrictions in Tile Code)
     抓取日期：2026-10-17。内容版权归 NVIDIA 所有，此处仅为课程作业离线参考。 -->

### 5.3.10.8. Restrictions in Tile Code#

Functions annotated with `__tile__` or `__tile_global__` have the following additional restrictions:

- The language constructs below are unsupported in tile code:

  - Return statements inside `do`, `while` or `for` loops, or inside switch statements.

  - Continue statements inside switch statements when the `continue` is not enclosed in a loop under the switch.

  - Case/default labels inside a nested if or loop block of the switch body.

  - Virtual function invocations.

  - Goto statements.

  - Expressions yielding a function pointer, function reference, pointer to member variable, or pointer to member function.

  - Function pointer and pointer to member function invocations.

  - Pointer to member variable accesses.

  - 128-bit integer or floating point types.

  - Types containing bitfields.

  - Types exceeding 16 MB in size.

  - Types with virtual base classes or virtual functions.

  - Dynamic memory allocation or deallocation with non-placement operator `new` or `delete`.

- A `__tile__` or `__tile_global__` function must have a function body in the same translation unit in which it is declared.

- Annotating a virtual function with `__tile__` is unsupported.

- A `__tile_global__` or `__tile__` function may not have a variable number of arguments using the C ellipsis syntax `...`.

- A `__tile_global__` or `__tile__` function may not be directly or indirectly recursive.

- For `__tile_global__` functions, the function parameters may not be pass-by-value classes, structs, or unions.

- Tile code may not perform device-side kernel launches and tile kernels may not be launched from device side kernel invocations.

- Direct access to the `__x` member variable of `__half`, `__nv_bfloat16` and related extended floating point types is unsupported in tile code.
