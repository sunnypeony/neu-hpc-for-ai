<!-- 来源：https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
     抓取日期：2026-10-17。内容版权归 NVIDIA 所有，此处仅为课程作业离线参考。
     本文件只摘录与 tile 代码相关的句子，按所在小节分组；其余 SIMT 内容见原网页。 -->

# 5.4 C/C++ Language Extensions：tile 相关摘录


## 5.4.1.1. Execution Space Specifiers

- The execution space specifiers __host__ , __device__ , __tile__ , __global__ , and __tile_global__ indicate whether a function executes in the host, SIMT, or tile context.
- Constraints for __global__ and __tile_global__ functions: Must return void. / Cannot be a member of a class, struct, or union. / Requires an execution configuration as described in Kernel Configuration. / Does not support recursion. / Refer to __global__ function parameters for additional restrictions.
- Calls to a __global__ and __tile_global__ function are asynchronous. They return to the host thread before the device completes execution.

## 5.4.1.2. Memory Space Specifiers

- The memory space specifiers __device__ , __tile__ , __managed__ , __constant__ , and __shared__ indicate the storage location of a variable on the device.
- __device__ , __tile__ and __constant__ variables can be accessed from the host using the CUDA Runtime API functions cudaGetSymbolAddress() , cudaGetSymbolSize() , cudaMemcpyToSymbol() , and cudaMemcpyFromSymbol() .

## 5.4.1.2.3. __tile__ Variables

- The __tile__ memory space specifier is similar to __device__ . Variables marked with __tile__ are allocated in device global memory and can be accessed by CUDA Runtime API functions. Unlike __device__ variables, a __tile__ variable is directly accessible from tile code.
- In general, __device__ variables may not be directly accessed by name from __tile__ or __tile_global__ code and __tile__ variables may not be directly accessed by name from __device__ or __global__ code. However, both variables are allocated in device global memory and pointers to that memory may be accessed in either context.
- A __tile__ variable may not contain a subobject of pointer or reference type. For example:

## 5.4.1.3. Inlining Specifiers

- These specifiers are mutually exclusive. These specifiers are ignored when applied to __tile__ functions.

## 5.4.1.5. __grid_constant__ Parameters

- The __grid_constant__ annotation is ignored in __tile_global__ function parameters.

## 5.4.2.1. Host Compiler Type Extensions

- The 128-bit integer and floating point types are not supported in tile code.

## 5.4.2.2. Built-in Variables

- These variables are not supported in tile code. To retrieve the block ID or grid size in tile code, use the cuda::tiles::bid() and cuda::tiles::num_blocks() APIs.

## 5.4.3. Kernel Configuration

- Any call to a __global__ or __tile_global__ function must specify an execution configuration for that call. This execution configuration defines the dimensions of the grid and blocks that will be used to execute the function on the device, as well as the associated stream .
- block_dim is of type dim3 and specifies the dimension and size of each block, such that block_dim.x * block_dim.y * block_dim.z equals the number of threads per block. For __tile_global__ kernels, the block_dim must be 1 because the compiler will decide how many threads to schedule when launching the tile kernel.

## 5.4.3.1. Thread Block Cluster

- The default form of __cluster_dims__() specifies that a kernel is to be launched as a grid cluster. If a cluster dimension is not specified, the user can specify it at launch time. Failing to specify a dimension at launch time will result in a launch-time error. The __cluster_dims__ attribute may not be specified on __tile_global__ kernels because the compiler decides how to schedule tile kernels across clusters.

## 5.4.5. Atomic Functions

- （SIMT 原子函数 atomicAdd 等）They are not supported in tile code.
- （cuda::tiles 原子 API）They are allowed only in tile code.

## 5.4.9. Compiler Optimization Hints

- The built-in functions are always available in SIMT device code, but are not supported in Tile code.

## 5.4.10.1. Assertion

- The assert() macro is available in both __device__ and __tile__ code.
