# CUDA Tile C++ 参考资料

本目录是本作业写 CUDA Tile kernel 时的 API 依据（见 CLAUDE.md：“API 用法以 docs/cutile/ 和本项目中已经编译通过的 .cu 文件为准”）。

| 文件 | 内容 | 来源 |
|---|---|---|
| `CHEATSHEET.md` | 常用写法速查，每条注明出处 | 下列各类来源 |
| `official/api-reference/*.md` | **CUDA Tile C++ API Reference 全文**（25 页，13.4 版） | https://docs.nvidia.com/cuda/cuda-tile-cpp-api-reference/ |
| `official/programming-guide/writing-tile-kernels.md` | Programming Guide 2.4 Writing Tile Kernels 全文（C++/Python 对照） | CUDA Programming Guide |
| `official/programming-guide/tile-programming-in-cuda.md` | Programming Guide 1.2.2.3 Tile Programming in CUDA（执行模型） | CUDA Programming Guide |
| `official/programming-guide/restrictions-in-tile-code.md` | Programming Guide 5.3.10.8 Restrictions in Tile Code | CUDA Programming Guide |
| `official/programming-guide/cpp-language-extensions-tile-excerpts.md` | Programming Guide 5.4 C/C++ Language Extensions 中与 tile 相关的句子摘录 | CUDA Programming Guide |
| `official/nvcc/tile-compilation-in-cuda.md` | nvcc 文档 Tile Compilation in CUDA | nvcc 文档 |
| `API_REFERENCE.md` | 按类别整理的 API 签名摘要，附头文件行号 | `cuda_tile.h`（CUDA 13.4.92） |
| `nvidia-samples/*.cu` | NVIDIA 官方 CUDA Tile 示例（原样复制，BSD-3 许可，见 `nvidia-samples/LICENSE`） | NVIDIA/cuda-samples `cpp/9_CUDA_Tile/`，commit `5443602`（2026-09-09） |
| `examples/attention.cpp` | 课程 flash attention 前向示例（单序列、单头、fp16）；kernel 与 notebook 中有运行输出的版本一致，本文件本身未见运行记录 | 课程 |
| `examples/hpc-for-ai-week-4-cuda-tile.ipynb` | 课程 CUDA Tile 入门 notebook（add、bid、tensor_span、partition_view、load_masked、select、permute、mma 等），在 A10 + CUDA 13.4 上运行 | 课程 |
| `examples/cuda-matrix-multiplication-modal-cuda-c-checkpoints.ipynb` | 课程 SIMT CUDA 矩阵乘 notebook（Modal，T4，CUDA 12.8），**不涉及 tile**；参考价值在于 Modal 需要 CUDA devel 镜像 | 课程 |

## 来源与可信度（从高到低）

1. **课程示例中有运行输出的代码**（CHEATSHEET 中标 [E✓]）。
2. **NVIDIA 官方文档**（`official/`）：2026-10-17 用 curl 抓取，用 pandoc 转成 markdown。每个文件开头注明了原始 URL。
   - 转换时去掉了页内交叉引用链接，跨页链接改成指向本目录下的 `.md` 文件；数学公式保留 LaTeX 原文；表格单元格内的列表压平成了逗号分隔。
   - 图片没有下载，链接保留原样。
   - 内容版权归 NVIDIA 所有，仅作为课程作业的离线参考。
3. **NVIDIA 官方示例**（`nvidia-samples/`）。
4. **`cuda_tile.h` 头文件**：来自 PyPI 包 `nvidia-cuda-crt==13.4.92`（`nvidia/cu13/include/crt/cuda_tile.h`，5493 行）。它是 NVIDIA 专有许可，**没有放进仓库**；`API_REFERENCE.md` 中的行号指向这个版本。复现方法：
   ```
   pip download --no-deps nvidia-cuda-crt==13.4.92 -d wheels
   python -m zipfile -e wheels/nvidia_cuda_crt-13.4.92-*.whl crt
   ```

## 官方文档中发现的问题
- `official/api-reference/optimization_hints.md` 开头的示例写的是 `num_cta_per_cga=4`，而同一页的 Hint Kinds 和 Programming Guide 写的都是 `num_cta_in_cga`。以 `num_cta_in_cga` 为准（官方示例 tileBmm 也是这样写的）。
