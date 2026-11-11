# Weekly long-context report

Measurement definition: `CLAUDE.md`, section "Weekly long-context measurement".

| Date | Commit | vLLM TTFT | vLLM ITL | Our TTFT | Our ITL | TTFT ratio (ours / vLLM) | ITL ratio | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-09 | 17c89df | 10621.8 ms (p50 10624.1, max 10631.9) | 7.970 ms (p50 7.969, max 7.973) | > 3542 s (no first token at the 1-hour Modal timeout) | not measured | > 333 | n/a | H200; vLLM 1 warm-up + 3 requests, YaRN 4.0625, `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`; ours `full`, no YaRN, 1 request, timed out in prefill; lower bound > 3542 s; extrapolated ~5903 s from the sweep (TTFT = a·n^k fitted on 16384 / 32768, k = 1.91; PROGRESS.md Stage 0 step 10) |
| 2026-11-11 | ae80559 | 10621.8 ms (2026-11-09 run, vLLM unchanged) | 7.970 ms (2026-11-09 run) | 124217.4 ms | 216.430 ms | 11.7 | 27.2 | H200; after final Stage 1 (paged attention bf16 PV + causal skip); ours `full`, no YaRN, 1 request, no warm-up, prefill forward 123676 ms, request latency 179.4 s |
