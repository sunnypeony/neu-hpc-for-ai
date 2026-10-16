# 进度

基线分支：`week7_qwen3_4B_cuTile`。所有代码在 `week7_qwen3_4B_cuTile/` 下。

| 阶段 | 分支 | 内容 | 状态 |
|---|---|---|---|
| 0 | week7-stage-0-setup | CUDA Tile 参考资料（docs/cutile/）、项目骨架、环境检查 | 完成（课程示例 docs/cutile/examples/ 待用户提供） |
| 1 | week7-stage-1-mlp | `db.py`（SQLite schema）+ Qwen3MLP 四件套，作为后续模块模板；先用最小 kernel 验证 bf16 mma 等未验证 API | 未开始 |
| 2 | week7-stage-2-rmsnorm | Qwen3RMSNorm（含 q_norm / k_norm） | 未开始 |
| 3 | week7-stage-3-rope | Rotary embedding | 未开始 |
| 4 | week7-stage-4-attention | Qwen3Attention：单个融合 flash attention kernel（GQA、causal + padding mask、online softmax） | 未开始 |
| 5 | week7-stage-5-decoder-layer | Qwen3DecoderLayer | 未开始 |
| 6 | week7-stage-6-model | Qwen3Model + lm_head，批量推理 | 未开始 |

（阶段 2 之后的拆分是建议，可按需调整。）

## 待解决
- 课程示例代码：放入 `docs/cutile/examples/`
- 官方在线文档全文：环境网络策略拒绝访问 docs.nvidia.com，需要放行后再抓取，并核对 CHEATSHEET 中标 ⚠ 的条目
- Modal 认证（`modal token new` 或 MODAL_TOKEN_ID / MODAL_TOKEN_SECRET）
- 确认数据类型（bf16 / fp16 / fp32）与误差容差
