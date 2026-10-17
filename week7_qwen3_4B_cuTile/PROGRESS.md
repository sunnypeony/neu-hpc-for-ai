# 进度

基线分支：`week7_qwen3_4B_cuTile`。所有代码在 `week7_qwen3_4B_cuTile/` 下。
状态取值：未开始 / 进行中 / 已提 PR / 已 merge。

| 阶段 | 分支 | 内容 | PR | 状态 |
|---|---|---|---|---|
| 0 | week7-stage-0-setup | CUDA Tile 参考资料（docs/cutile/）、项目骨架、环境检查 | [#5](https://github.com/sunnypeony/neu-hpc-for-ai/pull/5) | 已 merge |
| 1 | week7-stage-1-schema | `db.py`：SQLite schema + SQLAlchemy 模型，所有模块共用 | | 未开始 |
| 2 | week7-stage-2-mlp | 第一步：Modal 上的 vector add 冒烟测试，确定工具链并写进 CLAUDE.md；然后实现 Qwen3MLP 四件套，作为后续模块的模板 | | 未开始 |
| 3 | week7-stage-3-rmsnorm | Qwen3RMSNorm（含 q_norm / k_norm） | | 未开始 |
| 4 | week7-stage-4-rope | Rotary embedding | | 未开始 |
| 5 | week7-stage-5-attention | Qwen3Attention：单个融合 flash attention kernel（GQA、causal + padding mask、online softmax） | | 未开始 |
| 6 | week7-stage-6-decoder-layer | Qwen3DecoderLayer（含残差连接） | | 未开始 |
| 7 | week7-stage-7-model | Qwen3Model + lm_head 的批量前向（embedding、最后一层 norm、lm_head）；先用 Qwen3-0.6B 真实权重，再用 Qwen3-4B | | 未开始 |
| 8 | week7-stage-8-generate | 批量生成：KV cache、prefill + decode 循环、greedy 解码；与 HF `generate` 的输出比对 | | 未开始 |

（阶段 3 之后的拆分是建议，可按需调整。阶段 8 是否属于作业范围需要确认，见“待解决”。）

## 阶段 0 产出
- `docs/cutile/`：CUDA Tile 参考资料
  - `CHEATSHEET.md`：常用写法速查，每条注明出处
  - `official/`：官方文档全文（API Reference 25 页、Programming Guide 的 tile 章节、nvcc 的 tile 编译页面）
  - `nvidia-samples/`：NVIDIA 官方示例
  - `examples/`：课程示例
  - `API_REFERENCE.md`：头文件 API 索引
- 项目骨架：`.gitignore`、`requirements.txt`、`PROGRESS.md`
- 环境检查（云端容器，2026-10-17）：
  - Python 3.13.16；sqlalchemy 2.1.4 和 modal 1.6.2 由 pip 安装
  - torch、transformers、safetensors 未安装（PyPI 上可安装）
  - modal 未认证；`gh` 的 token 无效（GitHub 操作改用 MCP 工具）
  - 没有 GPU，也没有 nvcc

## 重要决定
- 阶段 0：CUDA Tile API 依据为 `docs/cutile/`，可信度从高到低：课程示例 > 官方文档全文 `official/` > NVIDIA 官方示例 > `cuda_tile.h` 13.4.92。见 `docs/cutile/CHEATSHEET.md`
- 阶段 0：工具链建议使用 CUDA 13.4（多项 API 是 13.4 才加入的）
- 阶段 0：课程实测可用的工具链是 A10 + CUDA 13.4.59 + 驱动 580 + `nvcc --enable-tile -std=c++20 -arch=sm_80`；阶段 2 冒烟测试时在 Modal 上确认
- 阶段 0：从官方文档中确认、影响后续实现的规则（详见 CHEATSHEET 第 12 节）：
  - grid 不能超过 `ceil(n/tile)`：完全越界的块即使用 masked 访问也是 UB
  - half/bf16 tile 与 float 标量混合运算是 ill-formed，要先转成 float
  - `sum`/`reduce_max` 在元素类型中计算，归约前先转成 float
  - kernel 参数只能是指针和标量，不能按值传 struct
  - 权重切片指针要保持 16 字节对齐
- 阶段 0：PR #4（把 CLAUDE.md 移到仓库根目录的方案）与“只在 `week7_qwen3_4B_cuTile/` 内工作”的约定冲突，已关闭，未合并

## 待解决
- Modal 认证（`modal token new` 或设置 MODAL_TOKEN_ID / MODAL_TOKEN_SECRET）
- 数据类型（bf16 / fp16 / fp32）与误差容差；目前没有任何 bf16 tile kernel 的运行示例
- 阶段 2 冒烟测试需要验证的未确认事项：
  - `nvcc -shared -Xcompiler -fPIC` 编译出含 tile 代码的 `.so` 后，能否被 ctypes 调用
  - bf16 的加载、mma、存储流程
  - CHEATSHEET 中其余标 ⚠ 的写法
- 阶段 8（KV cache + 生成循环）是否在作业要求内：CLAUDE.md 只写了“批量推理引擎”和端到端测试，没有明确要求生成
