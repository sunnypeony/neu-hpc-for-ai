# CUDA Tile C++ 参考资料

本目录是本作业写 CUDA Tile kernel 时的 API 依据（见 CLAUDE.md：“API 用法以 docs/cutile/ 和本项目中已经编译通过的 .cu 文件为准”）。

| 文件 | 内容 | 来源 |
|---|---|---|
| `CHEATSHEET.md` | 常用写法速查，每条注明出处 | 下列各类来源 |
| `API_REFERENCE.md` | 按类别整理的 API 签名摘要 | `cuda_tile.h`（CUDA 13.4.92） |
| `nvidia-samples/*.cu` | NVIDIA 官方 CUDA Tile 示例（原样复制，BSD-3 许可，见 `nvidia-samples/LICENSE`） | NVIDIA/cuda-samples `cpp/9_CUDA_Tile/`，commit `5443602`（2026-09-09） |
| `examples/attention.cpp` | 课程 flash attention 前向示例（单序列、单头、fp16）；kernel 与 notebook 中有运行输出的版本一致，本文件本身未见运行记录 | 课程 |
| `examples/hpc-for-ai-week-4-cuda-tile.ipynb` | 课程 CUDA Tile 入门 notebook（add、bid、tensor_span、partition_view、load_masked、select、permute、mma 等），在 A10 + CUDA 13.4 上运行 | 课程 |
| `examples/cuda-matrix-multiplication-modal-cuda-c-checkpoints.ipynb` | 课程 SIMT CUDA 矩阵乘 notebook（Modal，T4，CUDA 12.8），**不涉及 tile**；参考价值在于 Modal 需要 CUDA devel 镜像 | 课程 |

## 来源与可信度

1. **`cuda_tile.h` 头文件**（最权威）：来自 PyPI 包 `nvidia-cuda-crt==13.4.92`，路径 `nvidia/cu13/include/crt/cuda_tile.h`（5493 行）。
   该头文件是 NVIDIA 专有许可，**没有放进仓库**；`API_REFERENCE.md` 中的行号指向这个版本。复现方法：
   ```
   pip download --no-deps nvidia-cuda-crt==13.4.92 -d wheels
   python -m zipfile -e wheels/nvidia_cuda_crt-13.4.92-*.whl crt
   ```
2. **课程示例**（`examples/`）和 **NVIDIA 官方示例**（`nvidia-samples/`）：能编译运行的真实写法。CHEATSHEET 中 [E✓] 表示课程中有运行输出。
3. **官方在线文档**：本次 stage-0 所在环境的网络策略拒绝访问 `docs.nvidia.com`，**无法抓取全文**。只通过搜索引擎摘要确认了以下要点（已写入 CHEATSHEET 并标注）：
   - CUDA Tile C++ API Reference：https://docs.nvidia.com/cuda/cuda-tile-cpp-api-reference/
     （子页面：`general_principles.html`、`api_reference.html`、`partition_view.html` 等）
   - CUDA Programming Guide 2.4 Writing Tile Kernels：
     https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-tile-kernels.html
   - nvcc：Tile Compilation in CUDA：
     https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/tile-compilation-in-cuda.html

## 待补

- 官方在线文档全文：需要在环境网络设置中放行 `docs.nvidia.com` 后再抓取，届时用它核对 `CHEATSHEET.md` 中标注“仅头文件”的条目。
