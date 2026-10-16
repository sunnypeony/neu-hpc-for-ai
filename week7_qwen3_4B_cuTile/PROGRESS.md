# 进度

基线分支：`week7_qwen3_4B_cuTile`。所有代码在 `week7_qwen3_4B_cuTile/` 下。
状态取值：未开始 / 进行中 / 已提 PR / 已 merge。

| 阶段 | 分支 | 内容 | 状态 |
|---|---|---|---|
| 0 | week7-stage-0-setup | CUDA Tile 参考资料（docs/cutile/）、项目骨架、环境检查 | 已提 PR |
| 1 | week7-stage-1-schema | `db.py`：SQLite schema + SQLAlchemy 模型，所有模块共用 | 未开始 |
| 2 | week7-stage-2-mlp | 第一步：Modal 上的 vector add 冒烟测试，确定工具链并写进 CLAUDE.md；然后实现 Qwen3MLP 四件套，作为后续模块的模板 | 未开始 |
| 3 | week7-stage-3-rmsnorm | Qwen3RMSNorm（含 q_norm / k_norm） | 未开始 |
| 4 | week7-stage-4-rope | Rotary embedding | 未开始 |
| 5 | week7-stage-5-attention | Qwen3Attention：单个融合 flash attention kernel（GQA、causal + padding mask、online softmax） | 未开始 |
| 6 | week7-stage-6-decoder-layer | Qwen3DecoderLayer | 未开始 |
| 7 | week7-stage-7-model | Qwen3Model + lm_head 批量推理；先用 Qwen3-0.6B 真实权重，再用 Qwen3-4B | 未开始 |

（阶段 3 之后的拆分是建议，可按需调整。）

## 重要决定
- 阶段 0：CUDA Tile API 依据为 `docs/cutile/`（课程示例 > NVIDIA 官方示例 > `cuda_tile.h` 13.4.92 > 在线文档摘要），见 `docs/cutile/CHEATSHEET.md`
- 阶段 0：课程实测可用的工具链是 A10 + CUDA 13.4.59 + 驱动 580 + `nvcc --enable-tile -std=c++20 -arch=sm_80`；阶段 2 冒烟测试时在 Modal 上确认

## 待解决
- 官方在线文档全文：环境网络策略拒绝访问 docs.nvidia.com，放行后再抓取，并核对 CHEATSHEET 中标 ⚠ 的条目
- Modal 认证（`modal token new` 或 MODAL_TOKEN_ID / MODAL_TOKEN_SECRET）
- 数据类型（bf16 / fp16 / fp32）与误差容差；bf16 tile kernel 尚无示例
