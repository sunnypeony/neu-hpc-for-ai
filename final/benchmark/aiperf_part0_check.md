# Stage 5 Part 0 check: AIPerf W1–W6 (Qwen3-4B, H200)

Measured 2026-11-19 on Modal H200 with `modal_jobs/modal_vllm_aiperf.py` and `modal_jobs/modal_server_aiperf.py` (workloads in
`modal_jobs/aiperf_common.py`), code at `0e6a374` (the head of `final`: Stage 1 attention fix C1 / C2; Stages 2–4 not done).
Same method as `week_07/benchmark/aiperf_results.md`: AIPerf 0.13.0, completions endpoint with streaming, synthetic prompts (ISL
stddev 0), `--extra-inputs '{"ignore_eos": true, "temperature": 0}'`, tokenizer Qwen/Qwen3-4B, random seed 0, warm-up
max(4, concurrency) requests (W6: 4). One container per service and workload, configurations one after another with the
server started once; the 12 runs (6 workloads × 2 services) ran in parallel in separate containers. Raw outputs in
`build/aiperf/` (not committed).

Part 0 target: TTFT and ITL within 10x of vLLM for any workload. **Not met**: ITL is 19.5–39.7x of vLLM in every
configuration and TTFT 10.8–677x (the closest: W1 ISL 128, TTFT 10.8x).

## Single-request end-to-end latency

One request at a time (concurrency 1), measured end to end: from sending the request to receiving the last token
(AIPerf `request_latency`), not split into TTFT and ITL. Output 128 tokens (ignore_eos), 32 measured requests per row
(W1 and W2 c1, the same runs as the tables below). End-to-end speed = output tokens / request latency.

| input → output | ours: latency avg / p50 / min / max (ms) | vLLM: latency avg / p50 / min / max (ms) | ratio (avg) | ours tok/s | vLLM tok/s |
|---|---|---|---|---|---|
| 128 → 128 (W1) | 13897.0 / 13896.5 / 13881.7 / 13915.6 | 443.3 / 441.4 / 439.7 / 454.1 | **31.3x** | 9.2 | 288.6 |
| 512 → 128 (W1) | 14191.3 / 14187.9 / 14178.8 / 14222.4 | 450.0 / 448.7 / 447.7 / 459.5 | **31.5x** | 9.0 | 284.4 |
| 2048 → 128 (W1) | 15351.1 / 15338.2 / 15310.7 / 15438.6 | 479.5 / 479.0 / 477.9 / 487.3 | **32.0x** | 8.3 | 266.9 |
| 512 → 128 (W2 c1) | 14153.3 / 14148.0 / 14132.6 / 14199.0 | 451.1 / 450.3 / 448.6 / 457.1 | **31.4x** | 9.0 | 283.7 |

A single request is about 31–32x slower end to end than on vLLM, so it is also outside 10x. The spread between
requests is under 1 % on both services. Of our 13.9–15.4 s, the prefill (TTFT) takes 0.16 / 0.41 / 1.37 s and the 127
decode steps the rest (about 108–110 ms each); for vLLM 15–39 ms and 3.4–3.5 ms. To reach 10x end to end on these
requests (about 4.4–4.8 s), the decode step has to go below about 34 ms at ISL 128 / 512 and 27 ms at ISL 2048, if the prefill stays as it is.

## Services

| service | command |
|---|---|
| vLLM 0.32.0 | `vllm serve Qwen/Qwen3-4B --port 8000 --dtype bfloat16 --max-model-len 4096 --seed 0 --no-enable-prefix-caching` (other settings default; "GPU KV cache size: 862,720 tokens") |
| ours (full) | `python -m server.http_server build/libqwen3_model.so Qwen/Qwen3-4B --mode full --max-batch-size 32 --port 8000 --log-steps --num-kv-blocks 6400` |

Our flags are week_07's (6400 blocks = 56.25 GiB, fits the H200's 140 GiB); at most 640 blocks were in use (W5), so the pool
was never the limit, `--max-batch-size 32` was.

## Workloads

| workload | setting | requests per configuration |
|---|---|---|
| W1 | concurrency 1; ISL 128 / 512 / 2048, OSL 128 | 32 |
| W2 | ISL 512, OSL 128; concurrency 1, 4, 8, 16, 32 | max(32, 4 × concurrency) |
| W3 | concurrency 8; (ISL 2048, OSL 32) and (ISL 128, OSL 512) | 32 |
| W4 | concurrency 8; ISL 512; OSL mean 256, stddev 128 | 32 |
| W5 | concurrency 32; ISL 1024 (week_07 decision), OSL 256 | 128 |
| W6 | ISL 512, OSL 128; Poisson rates 0.1, 0.2, 0.3, 0.4, 10, 20, 40, 80 req/s, **the same for both services** | 64 (the default) |

W6 rates: week_07 gave the two services different rates (ours 0.1–0.4, vLLM 10–80); here both run the union of the two
sets, so every rate has a ratio. With 64 requests a vLLM run at 10–80 req/s lasts only a few seconds (week_07 used 512 for
vLLM); treat those vLLM rows as short bursts.

## Results

TTFT, ITL and request latency in ms; output tok/s and req/s as reported by AIPerf; `run (s)` is the wall time of the
AIPerf run (including warm-up). Ratio tables: ours / vLLM for latencies, vLLM / ours for output throughput. Every
configuration: 0 errors, exit 0.

### W1 single request (concurrency 1; ISL 128 / 512 / 2048, OSL 128)

| config | service | requests | errors | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | request latency avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|---|---|
| isl128 | vLLM | 32 | 0 | 25 | 15.0 / 13.7 / 27.1 | 3.37 / 3.37 / 3.45 | 443 / 441 / 454 | 287.1 | 2.244 |
| isl128 | ours (full) | 32 | 0 | 507 | 162.8 / 162.8 / 164.2 | 108.14 / 108.14 / 108.29 | 13897 / 13897 / 13915 | 9.2 | 0.072 |
| isl512 | vLLM | 32 | 0 | 24 | 17.0 / 15.8 / 26.8 | 3.41 / 3.41 / 3.44 | 450 / 449 / 459 | 282.9 | 2.211 |
| isl512 | ours (full) | 32 | 0 | 517 | 413.0 / 413.0 / 413.8 | 108.52 / 108.47 / 109.10 | 14191 / 14188 / 14222 | 9.0 | 0.070 |
| isl2048 | vLLM | 32 | 0 | 26 | 39.0 / 38.5 / 46.4 | 3.47 / 3.47 / 3.50 | 479 / 479 / 487 | 265.4 | 2.074 |
| isl2048 | ours (full) | 32 | 0 | 559 | 1371.3 / 1370.9 / 1375.2 | 110.16 / 110.03 / 111.41 | 15351 / 15338 / 15427 | 8.3 | 0.065 |

Ours / vLLM (throughput: vLLM / ours):

| config | TTFT avg | TTFT p50 | ITL avg | request latency avg | output tok/s |
|---|---|---|---|---|---|
| isl128 | 10.8x | 11.9x | 32.1x | 31.3x | 31.2x |
| isl512 | 24.4x | 26.1x | 31.8x | 31.5x | 31.4x |
| isl2048 | 35.2x | 35.6x | 31.8x | 32.0x | 31.9x |

### W2 concurrency sweep (ISL 512, OSL 128)

| config | service | requests | errors | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | request latency avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|---|---|
| c1 | vLLM | 32 | 0 | 26 | 17.7 / 17.3 / 21.1 | 3.41 / 3.41 / 3.45 | 451 / 450 / 457 | 281.9 | 2.203 |
| c1 | ours (full) | 32 | 0 | 517 | 413.5 / 413.4 / 414.8 | 108.21 / 108.15 / 108.80 | 14153 / 14148 / 14196 | 9.0 | 0.071 |
| c4 | vLLM | 32 | 0 | 13 | 42.3 / 38.6 / 68.7 | 3.52 / 3.53 / 3.53 | 490 / 486 / 514 | 1039.2 | 8.119 |
| c4 | ours (full) | 32 | 0 | 148 | 1343.1 / 1363.4 / 1612.2 | 113.63 / 112.25 / 120.90 | 15771 / 15859 / 15880 | 32.4 | 0.254 |
| c8 | vLLM | 32 | 0 | 11 | 66.5 / 66.6 / 78.8 | 3.65 / 3.63 / 3.81 | 530 / 527 / 541 | 1923.7 | 15.029 |
| c8 | ours (full) | 32 | 0 | 94 | 2491.2 / 2775.4 / 2777.9 | 119.29 / 117.10 / 134.80 | 17638 / 17646 / 17650 | 58.0 | 0.453 |
| c16 | vLLM | 64 | 0 | 12 | 108.0 / 119.6 / 139.5 | 4.01 / 3.98 / 4.41 | 617 / 616 / 630 | 3300.8 | 25.791 |
| c16 | ours (full) | 64 | 0 | 111 | 4863.7 / 5440.9 / 5446.7 | 127.06 / 122.54 / 158.76 | 20998 / 20998 / 21022 | 97.5 | 0.762 |
| c32 | vLLM | 128 | 0 | 13 | 192.1 / 179.7 / 253.5 | 4.79 / 4.84 / 5.79 | 801 / 801 / 815 | 5073.1 | 39.648 |
| c32 | ours (full) | 128 | 0 | 155 | 12327.7 / 12708.7 / 12715.6 | 137.65 / 134.62 / 230.34 | 29805 / 29807 / 29817 | 137.4 | 1.073 |

Ours / vLLM (throughput: vLLM / ours):

| config | TTFT avg | TTFT p50 | ITL avg | request latency avg | output tok/s |
|---|---|---|---|---|---|
| c1 | 23.3x | 23.9x | 31.7x | 31.4x | 31.2x |
| c4 | 31.8x | 35.3x | 32.2x | 32.2x | 32.0x |
| c8 | 37.4x | 41.7x | 32.7x | 33.3x | 33.2x |
| c16 | 45.0x | 45.5x | 31.7x | 34.0x | 33.9x |
| c32 | 64.2x | 70.7x | 28.7x | 37.2x | 36.9x |

### W3 prefill-heavy against decode-heavy (concurrency 8)

| config | service | requests | errors | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | request latency avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|---|---|
| isl128-osl512 | vLLM | 32 | 0 | 20 | 46.5 / 43.5 / 59.8 | 3.76 / 3.75 / 3.82 | 1969 / 1963 / 1998 | 2074.0 | 4.052 |
| isl128-osl512 | ours (full) | 32 | 0 | 313 | 714.5 / 618.2 / 932.2 | 118.02 / 117.97 / 118.39 | 61026 / 61073 / 61114 | 67.1 | 0.131 |
| isl2048-osl32 | vLLM | 32 | 0 | 12 | 186.9 / 199.0 / 250.5 | 5.80 / 5.48 / 9.60 | 367 / 363 / 382 | 692.7 | 21.648 |
| isl2048-osl32 | ours (full) | 32 | 0 | 90 | 11079.6 / 12452.6 / 12465.3 | 164.54 / 120.19 / 474.07 | 16172 / 16178 / 16190 | 15.8 | 0.494 |

Ours / vLLM (throughput: vLLM / ours):

| config | TTFT avg | TTFT p50 | ITL avg | request latency avg | output tok/s |
|---|---|---|---|---|---|
| isl128-osl512 | 15.4x | 14.2x | 31.4x | 31.0x | 30.9x |
| isl2048-osl32 | 59.3x | 62.6x | 28.4x | 44.1x | 43.9x |

### W4 very different output lengths (concurrency 8, ISL 512, OSL 256 ± 128)

| config | service | requests | errors | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | request latency avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|---|---|
| osl256-std128 | vLLM | 32 | 0 | 16 | 45.0 / 32.1 / 87.5 | 4.13 / 4.14 / 4.34 | 1052 / 1066 / 1922 | 1677.7 | 6.871 |
| osl256-std128 | ours (full) | 32 | 0 | 208 | 1050.6 / 616.1 / 2795.8 | 132.86 / 134.69 / 139.08 | 33467 / 33836 / 61516 | 52.7 | 0.216 |

Ours / vLLM (throughput: vLLM / ours):

| config | TTFT avg | TTFT p50 | ITL avg | request latency avg | output tok/s |
|---|---|---|---|---|---|
| osl256-std128 | 23.4x | 19.2x | 32.2x | 31.8x | 31.8x |

### W5 long sequences, high concurrency (ISL 1024, OSL 256, concurrency 32)

| config | service | requests | errors | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | request latency avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|---|---|
| isl1024-osl256-c32 | vLLM | 128 | 0 | 19 | 310.4 / 317.0 / 479.4 | 5.68 / 5.66 / 6.52 | 1758 / 1756 / 1791 | 4646.6 | 18.152 |
| isl1024-osl256-c32 | ours (full) | 128 | 0 | 316 | 21573.8 / 24684.9 / 25282.8 | 156.00 / 143.20 / 225.89 | 61352 / 61372 / 61692 | 133.5 | 0.521 |

Ours / vLLM (throughput: vLLM / ours):

| config | TTFT avg | TTFT p50 | ITL avg | request latency avg | output tok/s |
|---|---|---|---|---|---|
| isl1024-osl256-c32 | 69.5x | 77.9x | 27.5x | 34.9x | 34.8x |

### W6 Poisson arrival rate (ISL 512, OSL 128, 64 requests per rate)

| config | service | requests | errors | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | request latency avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|---|---|
| rate0.1 | vLLM | 64 | 0 | 708 | 19.2 / 18.8 / 26.5 | 3.54 / 3.54 / 3.62 | 469 / 468 / 488 | 12.6 | 0.099 |
| rate0.1 | ours (full) | 64 | 0 | 733 | 459.8 / 450.6 / 630.9 | 116.59 / 113.98 / 135.95 | 15264 / 14985 / 17728 | 12.4 | 0.097 |
| rate0.2 | vLLM | 64 | 0 | 358 | 19.3 / 18.2 / 27.8 | 3.54 / 3.53 / 3.66 | 469 / 467 / 490 | 25.2 | 0.197 |
| rate0.2 | ours (full) | 64 | 0 | 384 | 490.1 / 468.6 / 868.9 | 125.95 / 121.42 / 154.72 | 16483 / 15867 / 20084 | 24.2 | 0.189 |
| rate0.3 | vLLM | 64 | 0 | 242 | 19.7 / 18.4 / 29.1 | 3.56 / 3.54 / 3.76 | 472 / 468 / 496 | 37.8 | 0.296 |
| rate0.3 | ours (full) | 64 | 0 | 268 | 531.6 / 489.1 / 1093.4 | 133.69 / 126.93 / 172.23 | 17507 / 16662 / 22320 | 35.4 | 0.277 |
| rate0.4 | vLLM | 64 | 0 | 184 | 20.1 / 18.4 / 29.5 | 3.56 / 3.54 / 3.76 | 473 / 468 / 497 | 50.4 | 0.394 |
| rate0.4 | ours (full) | 64 | 0 | 210 | 556.7 / 496.7 / 1192.5 | 141.52 / 134.55 / 187.17 | 18527 / 17544 / 24228 | 46.2 | 0.361 |
| rate10 | vLLM | 64 | 0 | 16 | 32.9 / 28.8 / 58.3 | 4.36 / 4.14 / 5.69 | 587 / 558 / 758 | 1174.2 | 9.173 |
| rate10 | ours (full) | 64 | 0 | 82 | 22212.9 / 19493.7 / 38718.5 | 163.07 / 156.73 / 230.16 | 42920 / 46404 / 56620 | 136.8 | 1.069 |
| rate20 | vLLM | 64 | 0 | 13 | 38.8 / 32.5 / 72.0 | 5.15 / 4.90 / 6.40 | 693 / 655 / 850 | 2178.0 | 17.018 |
| rate20 | ours (full) | 64 | 0 | 82 | 23031.0 / 20310.5 / 40191.8 | 168.80 / 165.04 / 229.50 | 44466 / 44585 / 57838 | 137.6 | 1.075 |
| rate40 | vLLM | 64 | 0 | 11 | 50.7 / 48.7 / 87.1 | 6.38 / 6.59 / 7.81 | 861 / 907 / 1040 | 3746.4 | 29.283 |
| rate40 | ours (full) | 64 | 0 | 82 | 26154.0 / 20942.3 / 41439.6 | 145.52 / 142.96 / 231.98 | 44633 / 50014 / 59165 | 136.4 | 1.066 |
| rate80 | vLLM | 64 | 0 | 10 | 71.4 / 59.1 / 149.8 | 7.23 / 7.44 / 9.29 | 989 / 1009 / 1219 | 5501.5 | 42.986 |
| rate80 | ours (full) | 64 | 0 | 82 | 26898.6 / 21323.5 / 42215.1 | 141.22 / 139.64 / 232.14 | 44831 / 44790 / 59582 | 136.6 | 1.067 |

Ours / vLLM (throughput: vLLM / ours):

| config | TTFT avg | TTFT p50 | ITL avg | request latency avg | output tok/s |
|---|---|---|---|---|---|
| rate0.1 | 24.0x | 24.0x | 32.9x | 32.6x | 1.0x |
| rate0.2 | 25.4x | 25.8x | 35.6x | 35.1x | 1.0x |
| rate0.3 | 27.0x | 26.6x | 37.5x | 37.1x | 1.1x |
| rate0.4 | 27.7x | 27.0x | 39.7x | 39.2x | 1.1x |
| rate10 | 674.7x | 677.0x | 37.4x | 73.1x | 8.6x |
| rate20 | 593.3x | 624.7x | 32.8x | 64.2x | 15.8x |
| rate40 | 515.9x | 430.4x | 22.8x | 51.9x | 27.5x |
| rate80 | 376.8x | 361.0x | 19.5x | 45.3x | 40.3x |

## Summary

| workload | TTFT ratio (avg) | ITL ratio (avg) | request latency ratio (avg) | output throughput ratio |
|---|---|---|---|---|
| W1 | 10.8–35.2x | 31.8–32.1x | 31.3–32.0x | 31.2–31.9x |
| W2 | 23.3–64.2x | 28.7–32.7x | 31.4–37.2x | 31.2–36.9x |
| W3 | 15.4x (decode-heavy), 59.3x (prefill-heavy) | 31.4x, 28.4x | 31.0x, 44.1x | 30.9x, 43.9x |
| W4 | 23.4x | 32.2x | 31.8x | 31.8x |
| W5 | 69.5x | 27.5x | 34.9x | 34.8x |
| W6 0.1–0.4 req/s | 24.0–27.7x | 32.9–39.7x | 32.6–39.2x | 1.0–1.1x (both keep up) |
| W6 10–80 req/s | 377–675x | 19.5–37.4x | 45.3–73.1x | 8.6–40.3x (ours saturated at 1.07 req/s) |

- Decode: our ITL is 108 ms at one sequence (W1, nearly independent of ISL 128–2048) and 138–156 ms at 32 (W2 c32, W5);
  vLLM's is 3.4–5.7 ms. Since outputs are 128–512 tokens, the request latency ratio follows the ITL ratio (about 31–37x)
  wherever requests do not queue.
- Prefill: TTFT at one request 163 / 413 / 1371 ms for ISL 128 / 512 / 2048 (vLLM 15 / 17 / 39 ms): 10.8x → 35.2x,
  growing with ISL (the linear kernels, C4). With concurrency the TTFT ratio grows further (64x at W2 c32, 69.5x at W5),
  because new requests wait for whole-batch prefills and our decode steps are slower.
- Saturation: ours 1.07 req/s (W2 c32 and W6 10–80, ISL 512 / OSL 128, batch 32), vLLM not saturated at 43 req/s with
  64 requests. At 10–80 req/s our TTFT is queueing (p50 about 20 s).
- Against week_07 (H100, before the Stage 1 attention fix): our full ITL at W1 ISL 512 131.7 → 108.5 ms, W2 c32 output
  throughput 41.2 → 137.4 tok/s, W5 25.0 → 133.5 tok/s; vLLM is about the same (W2 c32 5103 → 5073 tok/s).
- What remains for 10x is in `benchmark/slowdown_analysis.md`: the decode linear grid (C5) and decode attention
  parallelism (C7, C3) for ITL, the prefill linear tiles (C4) for TTFT.
