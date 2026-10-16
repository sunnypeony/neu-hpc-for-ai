# 进度

基线分支：`week7_qwen3_4B_cuTile`。代码目录：`week7_qwen3_4B_cuTile/`。

| 阶段 | 分支 | 内容 | 状态 |
|---|---|---|---|
| 0 | stage-0-setup | 仓库调查、环境检查、CLAUDE.md / PROGRESS.md | 完成 |
| 1 | stage-1-mlp | db.py（schema）+ Qwen3MLP 四件套，作为模板 | 未开始 |
| 2 | stage-2-rmsnorm | Qwen3RMSNorm（含 q_norm/k_norm） | 未开始 |
| 3 | stage-3-rope | Rotary embedding | 未开始 |
| 4 | stage-4-attention | Qwen3Attention：单个融合 flash attention kernel（GQA、causal + padding mask） | 未开始 |
| 5 | stage-5-decoder-layer | Qwen3DecoderLayer | 未开始 |
| 6 | stage-6-model | 完整 Qwen3Model + lm_head，批量推理 | 未开始 |

（阶段 2 之后的拆分是建议，可按需调整。）

## stage-0 结论
- 仓库中没有 SQLite schema、SQLAlchemy 模型、Qwen3MLP 模板文件、.cu 文件或 docs/cutile/，全部需要新建。
- 本地无 GPU/nvcc；torch、transformers 未安装（PyPI 可用）；sqlalchemy、modal 已 pip 安装；modal 未认证；gh CLI token 无效（用 GitHub MCP）。

## 待解决
- 提供 CUDA Tile C++ 文档/示例到 docs/cutile/
- 配置 Modal 认证
- 确认目标模型配置（Qwen3-4B：hidden 2560、intermediate 9728、36 层、32 Q 头 / 8 KV 头、head_dim 128）与 dtype（建议 fp32 参考 + bf16/fp16 实现，容差待定）
