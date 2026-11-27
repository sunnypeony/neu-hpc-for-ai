# Weekly long-context report

Measurement definition: `CLAUDE.md`, section "Weekly long-context measurement".

| Date | Commit | vLLM TTFT | vLLM ITL | Our TTFT | Our ITL | TTFT ratio (ours / vLLM) | ITL ratio | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-09 | 17c89df | 10621.8 ms (p50 10624.1, max 10631.9) | 7.970 ms (p50 7.969, max 7.973) | > 3542 s (no first token at the 1-hour Modal timeout) | not measured | > 333 | n/a | H200; vLLM 1 warm-up + 3 requests, YaRN 4.0625, `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`; ours `full`, no YaRN, 1 request, timed out in prefill; lower bound > 3542 s; extrapolated ~5903 s from the sweep (TTFT = a·n^k fitted on 16384 / 32768, k = 1.91; PROGRESS.md Stage 0 step 10) |
| 2026-11-11 | 3ea3c11 | 10621.8 ms (2026-11-09 run, vLLM unchanged) | 7.970 ms (2026-11-09 run) | 124170.5 ms (p50 124210.9, max 124223.1) | 217.219 ms (p50 217.203, max 217.343) | 11.7 | 27.3 | H200; after final Stage 1 (paged attention bf16 PV + causal skip; kernels as in ae80559); ours `full`, no YaRN (timing valid, text past 32768 positions not), 1 warm-up + 3 measured requests, 0 errors, usage 131072 / 256 per request; prefill forwards 123560-123687 ms; decode steps 216-245 ms (mean 217.1); request latency 179.6 s (avg). Supersedes a 1-request run of the same kernels (TTFT 124217 ms, ITL 216.43 ms) |
| 2026-11-27 | 9881995 | 10621.8 ms (2026-11-09 run, vLLM unchanged) | 7.970 ms (2026-11-09 run) | 50297.1 ms (p50 50221.1, max 50542.9) | 165.142 ms (p50 165.114, max 165.237) | 4.7 | 20.7 | H200; after final Stage 3 (measured linear / gate_up_silu tiles); 1 warm-up + 3 requests; ours without YaRN (Stage 2 not in this branch) |
