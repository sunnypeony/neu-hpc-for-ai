# Stage 10 benchmark results

Output of `modal run -m modal_jobs.modal_benchmark` (2026-10-19). Inputs are random token ids without padding; generation uses a prompt length of 128 and a fixed 32 new tokens (early stopping at eos disabled on both sides), this implementation has no KV cache, and HF uses `generate(do_sample=False, use_cache=False)`. tokens/s = batch × 32 / total time.

GPU: NVIDIA A100-SXM4-80GB; model Qwen/Qwen3-4B, bf16; HF attn_implementation 'sdpa'; median of 3 runs after 1 warm-up

| batch | seq_len | this implementation (ms) | HF (ms) | this implementation / HF |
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

| batch | this implementation total time (s) | this implementation tokens/s | HF total time (s) | HF tokens/s | this implementation / HF (time) |
|---|---|---|---|---|---|
| 1 | 7.48 | 4.3 | 1.38 | 23.2 | 5.41 |
| 4 | 23.16 | 5.5 | 1.37 | 93.4 | 16.91 |
| 16 | 81.95 | 6.2 | 3.74 | 137.0 | 21.93 |
