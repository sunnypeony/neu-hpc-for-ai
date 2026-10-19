# 阶段 10 benchmark 结果

`modal run modal_benchmark.py`（2026-10-19）的输出。输入为随机 token ids，无 padding；生成为 prompt 长度 128、固定 32 个新 token（两边都禁用 eos 提前停止），本实现无 KV cache，HF 为 `generate(do_sample=False, use_cache=False)`。tokens/s = batch × 32 / 总耗时。

GPU: NVIDIA A100-SXM4-80GB; model Qwen/Qwen3-4B, bf16; HF attn_implementation 'sdpa'; median of 3 runs after 1 warm-up

| batch | seq_len | 本实现 (ms) | HF (ms) | 本实现 / HF |
|---|---|---|---|---|
| 1 | 128 | 207.2 | 45.4 | 4.56 |
| 1 | 512 | 729.9 | 45.7 | 15.96 |
| 1 | 2048 | 4287.5 | 116.7 | 36.75 |
| 4 | 128 | 602.5 | 47.5 | 12.69 |
| 4 | 512 | 2518.7 | 110.6 | 22.76 |
| 4 | 2048 | 18968.9 | 428.2 | 44.30 |
| 16 | 128 | 2077.7 | 109.6 | 18.95 |
| 16 | 512 | 11955.6 | 410.3 | 29.14 |
| 16 | 2048 | 75796.0 | 1667.7 | 45.45 |

| batch | 本实现总耗时 (s) | 本实现 tokens/s | HF 总耗时 (s) | HF tokens/s | 本实现 / HF（耗时） |
|---|---|---|---|---|---|
| 1 | 7.48 | 4.3 | 1.38 | 23.2 | 5.41 |
| 4 | 23.16 | 5.5 | 1.37 | 93.4 | 16.91 |
| 16 | 81.95 | 6.2 | 3.74 | 137.0 | 21.93 |
