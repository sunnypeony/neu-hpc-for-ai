# Stage 5 AIPerf results (Qwen3-4B, H100)

Measured 2026-11-02 on Modal H100 (80 GB) with `modal_jobs/modal_server_aiperf.py` and `modal_jobs/modal_vllm_aiperf.py`
(workloads in `modal_jobs/aiperf_common.py`). Every run: AIPerf 0.13.0, completions endpoint with streaming, synthetic
prompts (ISL stddev 0), `--extra-inputs '{"ignore_eos": true, "temperature": 0}'`, tokenizer Qwen/Qwen3-4B, random
seed 0, warm-up max(4, concurrency) requests. Raw outputs (AIPerf summaries, server step logs, plots) are in `build/`
(not committed).

## Services

| service | command |
|---|---|
| vLLM 0.32.0 | `vllm serve Qwen/Qwen3-4B --port 8000 --dtype bfloat16 --max-model-len 4096 --seed 0 --no-enable-prefix-caching` (other settings default, e.g. gpu_memory_utilization 0.9) |
| ours (baseline, kv, paged, full) | `python -m server.http_server build/libqwen3_model.so Qwen/Qwen3-4B --mode <mode> --max-batch-size 32 --port 8000 --log-steps --num-kv-blocks 6400` |

`--num-kv-blocks 6400`: after the 4B weights are loaded 71.11 GiB of 79.17 GiB are free (weights 7.55 GiB); a block is
64 tokens × 36 layers × K and V × 8 KV heads × 128 × 2 bytes = 9 MiB, so 6400 blocks = 56.25 GiB, leaving about 15 GiB for
the prefill scratch buffers of a 32-request batch (kv mode allocates its own contiguous cache per batch instead).

## Workloads and what was run

| workload | purpose | setting | requests per configuration |
|---|---|---|---|
| W1 | prefill cost; decode time per token against context | concurrency 1; ISL 128 / 512 / 2048, OSL 128 | 32 (baseline: 32 / 8 / 2) |
| W2 | throughput against latency; batching efficiency | ISL 512, OSL 128; concurrency 1, 4, 8, 16, 32 | max(32, 4 × concurrency) (baseline: c1 8, c4 32; c8–c32 not run) |
| W3 | prefill-heavy against decode-heavy | concurrency 8; (ISL 2048, OSL 32) and (ISL 128, OSL 512) | 32 (baseline not run) |
| W4 | very different output lengths | concurrency 8; ISL 512; OSL mean 256, stddev 128 | 32 (baseline not run) |
| W5 | KV memory utilization | concurrency 32; **ISL 1024** (instead of 2048), OSL 256 | 128 (baseline not run) |
| W6 | Poisson arrivals: saturation and queueing | ISL 512, OSL 128; ours 0.1 / 0.2 / 0.3 / 0.4 req/s, vLLM 10 / 20 / 40 / 80 req/s | ours 64, vLLM 512 (baseline not run) |

Deviations agreed before the runs (human decision): baseline only runs W1 and W2 c1 / c4 (a Qwen3-4B baseline decode step
recomputes the whole sequence: 0.56 s for 1 × 512 tokens, 17.8 s for 32 × 512, 113 s for 32 × 2048, so W2 c8–c32, W3, W4
and W5 would take many hours and W6 never reaches a steady state); W5 uses ISL 1024 (our 32 × 2048 prefill takes about
108 s). Baseline configurations above about 15 minutes have fewer requests (W1 ISL 512: 8, ISL 2048: 2, W2 c1: 8), never
below 2 × concurrency; W2 c4 kept 32 requests (48 min). The W6 rates of our server bracket full's W2 saturation
(0.322 req/s at c32); vLLM had not saturated at c32 (39.9 req/s), so it gets its own rates, with 512 requests so that a
run lasts longer than a few seconds. The `run (s)` column below is the wall time of the AIPerf run of each configuration.

## Results

TTFT and ITL in ms, throughputs as reported by AIPerf (output tokens/s, requests/s).

### W1 single request

| config | service | requests | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|
| isl128 | vLLM | 32 | 32 | 13.4 / 13.0 / 21.8 | 4.3 / 4.3 / 4.3 | 229.3 | 1.791 |
| isl128 | baseline | 32 | 1131 | 180.6 / 180.3 / 186.3 | 244.0 / 243.9 / 245.9 | 4.1 | 0.032 |
| isl128 | kv | 32 | 555 | 173.3 / 173.2 / 173.9 | 117.9 / 117.9 / 118.8 | 8.4 | 0.066 |
| isl128 | paged | 32 | 552 | 172.4 / 172.4 / 173.2 | 117.5 / 117.4 / 118.4 | 8.5 | 0.066 |
| isl128 | full | 32 | 552 | 171.9 / 171.9 / 172.6 | 117.2 / 117.2 / 118.2 | 8.5 | 0.066 |
| isl512 | vLLM | 32 | 29 | 16.0 / 15.5 / 25.1 | 4.3 / 4.3 / 4.3 | 226.0 | 1.765 |
| isl512 | baseline | 8 | 1030 | 563.0 / 563.0 / 563.7 | 665.2 / 665.1 / 665.3 | 1.5 | 0.012 |
| isl512 | kv | 32 | 632 | 528.4 / 528.4 / 528.9 | 132.6 / 132.6 / 133.3 | 7.4 | 0.058 |
| isl512 | paged | 32 | 630 | 526.6 / 526.7 / 527.2 | 132.3 / 132.2 / 133.0 | 7.4 | 0.058 |
| isl512 | full | 32 | 628 | 524.8 / 524.7 / 527.0 | 131.7 / 131.7 / 132.7 | 7.4 | 0.058 |
| isl2048 | vLLM | 32 | 30 | 39.1 / 38.8 / 44.5 | 4.4 / 4.4 / 4.4 | 213.8 | 1.670 |
| isl2048 | baseline | 2 | 2752 | 3296.0 / 3296.0 / 3310.1 | 3584.2 / 3584.2 / 3595.5 | 0.3 | 0.002 |
| isl2048 | kv | 32 | 996 | 3155.5 / 3155.3 / 3156.8 | 191.7 / 191.6 / 192.7 | 4.7 | 0.036 |
| isl2048 | paged | 32 | 1000 | 3100.9 / 3100.8 / 3103.5 | 193.2 / 193.2 / 194.5 | 4.6 | 0.036 |
| isl2048 | full | 32 | 999 | 3104.4 / 3099.8 / 3161.2 | 192.3 / 192.2 / 193.3 | 4.7 | 0.036 |

### W2 concurrency sweep

| config | service | requests | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|
| c1 | vLLM | 32 | 25 | 14.1 / 13.6 / 22.2 | 3.5 / 3.5 / 3.6 | 274.5 | 2.145 |
| c1 | baseline | 8 | 1032 | 565.7 / 565.7 / 567.9 | 665.6 / 665.6 / 665.6 | 1.5 | 0.012 |
| c1 | kv | 32 | 686 | 528.5 / 528.6 / 529.3 | 143.9 / 143.9 / 144.7 | 6.8 | 0.053 |
| c1 | paged | 32 | 631 | 525.1 / 525.1 / 525.9 | 131.8 / 131.8 / 132.6 | 7.4 | 0.058 |
| c1 | full | 32 | 644 | 528.9 / 528.6 / 536.6 | 134.2 / 134.2 / 135.1 | 7.3 | 0.057 |
| c4 | vLLM | 32 | 12 | 34.1 / 33.8 / 44.0 | 3.7 / 3.7 / 3.7 | 1017.3 | 7.948 |
| c4 | baseline | 32 | 2856 | 115708.2 / 87119.6 / 230967.5 | 1517.1 / 1798.8 / 1812.5 | 1.6 | 0.013 |
| c4 | kv | 32 | 378 | 20228.8 / 20235.0 / 23035.2 | 160.4 / 165.9 / 166.8 | 12.4 | 0.097 |
| c4 | paged | 32 | 361 | 19018.8 / 18711.3 / 22754.1 | 155.9 / 163.8 / 164.7 | 13.0 | 0.101 |
| c4 | full | 32 | 231 | 1684.0 / 1559.5 / 2116.4 | 180.5 / 181.4 / 182.6 | 20.8 | 0.163 |
| c8 | vLLM | 32 | 10 | 58.9 / 63.8 / 71.2 | 3.8 / 3.8 / 4.0 | 1875.2 | 14.650 |
| c8 | kv | 32 | 265 | 22334.6 / 21912.5 / 33593.3 | 224.5 / 235.9 / 237.2 | 19.7 | 0.154 |
| c8 | paged | 32 | 254 | 20897.7 / 20333.1 / 32982.9 | 219.0 / 231.3 / 232.8 | 20.6 | 0.161 |
| c8 | full | 32 | 183 | 3376.0 / 3735.2 / 3740.4 | 249.0 / 246.9 / 270.3 | 29.2 | 0.229 |
| c16 | vLLM | 64 | 11 | 107.0 / 113.1 / 133.3 | 4.1 / 4.0 / 4.7 | 3238.8 | 25.307 |
| c16 | kv | 64 | 376 | 27489.3 / 26528.3 / 55710.1 | 359.5 / 373.7 / 377.8 | 27.7 | 0.216 |
| c16 | paged | 64 | 363 | 25949.1 / 24934.3 / 54662.2 | 351.3 / 365.8 / 368.1 | 28.7 | 0.224 |
| c16 | full | 64 | 289 | 5962.7 / 7533.6 / 7543.4 | 392.0 / 380.0 / 420.3 | 36.7 | 0.287 |
| c32 | vLLM | 128 | 12 | 169.1 / 181.7 / 240.0 | 5.0 / 4.9 / 5.8 | 5103.1 | 39.883 |
| c32 | kv | 128 | 592 | 36046.8 / 34798.2 / 99061.8 | 634.2 / 649.9 / 653.6 | 34.9 | 0.273 |
| c32 | paged | 128 | 576 | 34431.4 / 33180.1 / 97212.1 | 620.5 / 636.1 / 639.9 | 35.9 | 0.281 |
| c32 | full | 128 | 504 | 16083.0 / 16567.4 / 16586.3 | 655.2 / 651.1 / 772.1 | 41.2 | 0.322 |

Plot (not committed): `build/plots/w2_throughput_latency.png` (ITL avg and TTFT p50 against output throughput, log-log).

Run-to-run variation, W2 c8 repeated 3 times in one container: vLLM output throughput 1556.4 / 1572.4 / 1573.0 tok/s
(1.1% spread), ITL 4.6 / 4.5 / 4.5 ms, TTFT avg 74.4 / 70.4 / 71.5 ms (5.7%); full 29.4 / 29.4 / 29.5 tok/s (0.3%), ITL
247.9 / 247.9 / 247.1 ms, TTFT avg 3360 / 3358 / 3339 ms (0.6%). Between containers the spread is larger: vLLM's c8 in the
W2 sweep (another container) reached 1875.2 tok/s, about 20% above the repeats; full's sweep c8 29.2 tok/s (0.7% below).
Every configuration was measured once, in one container per service and workload, so differences of a few percent
between services or modes (and up to about 20% for vLLM) are not significant; only the larger differences discussed below
are.

### W3 prefill-heavy against decode-heavy

| config | service | requests | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|
| isl2048-osl32 | vLLM | 32 | 16 | 175.2 / 189.1 / 240.4 | 6.9 / 6.5 / 11.1 | 653.2 | 20.413 |
| isl2048-osl32 | kv | 32 | 258 | 32865.4 / 32793.0 / 43463.8 | 493.3 / 536.4 / 536.5 | 5.2 | 0.162 |
| isl2048-osl32 | paged | 32 | 253 | 32591.3 / 32544.5 / 42762.4 | 482.4 / 523.5 / 524.2 | 5.2 | 0.164 |
| isl2048-osl32 | full | 32 | 230 | 23814.6 / 26712.9 / 26726.3 | 657.9 / 564.8 / 1309.8 | 5.8 | 0.181 |
| isl128-osl512 | vLLM | 32 | 19 | 31.0 / 29.7 / 38.9 | 4.5 / 4.5 / 4.6 | 1747.7 | 3.415 |
| isl128-osl512 | kv | 32 | 837 | 64545.5 / 76958.4 / 100805.0 | 172.6 / 177.5 / 203.8 | 24.6 | 0.048 |
| isl128-osl512 | paged | 32 | 668 | 15181.8 / 831.7 / 66555.6 | 205.0 / 209.1 / 216.3 | 33.2 | 0.065 |
| isl128-osl512 | full | 32 | 533 | 944.2 / 1020.7 / 1050.5 | 204.7 / 204.2 / 211.3 | 38.8 | 0.076 |

### W4 very different output lengths

| config | service | requests | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|
| osl256-std128 | vLLM | 32 | 16 | 41.0 / 28.8 / 81.5 | 4.9 / 4.9 / 5.1 | 1428.5 | 5.851 |
| osl256-std128 | kv | 32 | 686 | 60902.7 / 56193.5 / 126180.1 | 237.0 / 247.6 / 268.0 | 14.8 | 0.061 |
| osl256-std128 | paged | 32 | 544 | 43818.2 / 49186.2 / 93335.5 | 210.8 / 218.5 / 236.4 | 18.9 | 0.077 |
| osl256-std128 | full | 32 | 387 | 1405.4 / 766.9 / 3720.1 | 265.0 / 273.6 / 281.9 | 27.3 | 0.112 |

### W5 long sequences, high concurrency

| config | service | requests | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|
| isl1024-osl256-c32 | vLLM | 128 | 21 | 290.0 / 304.9 / 475.8 | 7.0 / 7.0 / 7.8 | 3911.2 | 15.279 |
| isl1024-osl256-c32 | kv | 128 | 1914 | 96749.6 / 84538.6 / 327868.4 | 1035.0 / 1129.4 / 1199.8 | 21.5 | 0.084 |
| isl1024-osl256-c32 | paged | 128 | 1819 | 84484.6 / 79441.5 / 321427.8 | 1076.2 / 1105.9 / 1106.0 | 22.7 | 0.089 |
| isl1024-osl256-c32 | full | 128 | 1651 | 35040.4 / 39125.8 / 39387.6 | 1149.3 / 1133.0 / 1269.5 | 25.0 | 0.098 |

KV memory utilization from the step log (tokens of the running sequences stored / slots allocated; kv: batch × max_len of
the contiguous cache of each batch; paged, full: used blocks × 64), over all steps of the run:

| mode | W5 average | W5 peak | W5 minimum | W4 average | W4 minimum |
|---|---|---|---|---|---|
| kv | 0.900 | 0.999 | 0.800 | 0.538 | 0.120 |
| paged | 0.973 | 1.000 | 0.942 | 0.955 | 0.891 |
| full | 0.973 | 1.000 | 0.942 | 0.953 | 0.891 |

W5's lengths are all equal (synthetic ISL with stddev 0, ignore_eos), so the contiguous cache wastes only the slots of rows
that finished one step earlier and the padding of slightly different prompt token counts; W4's output lengths differ, and
the kv cache keeps the slots of finished rows and the slots up to the longest max_tokens of the batch. At most 640 of the 6400
blocks were in use (W5): the pool was never the limit, `--max-batch-size 32` was.

### W6 Poisson arrival rate

| config | service | requests | run (s) | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | output tok/s | req/s |
|---|---|---|---|---|---|---|---|
| rate0.1 | kv | 64 | 761 | 12817.0 / 11560.1 / 32844.9 | 180.0 / 166.6 / 249.0 | 12.1 | 0.095 |
| rate0.1 | paged | 64 | 754 | 12401.3 / 9745.0 / 33445.4 | 173.3 / 153.7 / 271.8 | 12.2 | 0.095 |
| rate0.1 | full | 64 | 742 | 614.8 / 598.9 / 961.2 | 198.7 / 166.8 / 319.2 | 12.2 | 0.096 |
| rate0.2 | kv | 64 | 411 | 15659.0 / 14799.9 / 39144.6 | 250.5 / 222.9 / 387.8 | 23.2 | 0.181 |
| rate0.2 | paged | 64 | 411 | 16238.4 / 15172.8 / 40206.6 | 250.3 / 223.7 / 387.3 | 23.3 | 0.182 |
| rate0.2 | full | 64 | 400 | 719.3 / 656.4 / 1584.8 | 293.9 / 259.1 / 463.3 | 23.5 | 0.184 |
| rate0.3 | kv | 64 | 337 | 32023.8 / 35738.1 / 59559.5 | 333.1 / 348.8 / 388.2 | 29.0 | 0.226 |
| rate0.3 | paged | 64 | 336 | 31708.9 / 34839.9 / 62126.0 | 326.9 / 343.6 / 411.4 | 29.2 | 0.228 |
| rate0.3 | full | 64 | 292 | 894.3 / 757.1 / 2052.2 | 487.5 / 547.8 / 648.2 | 33.0 | 0.258 |
| rate0.4 | kv | 64 | 304 | 38271.7 / 32064.8 / 79220.3 | 434.5 / 493.8 / 516.1 | 32.6 | 0.254 |
| rate0.4 | paged | 64 | 311 | 38169.2 / 31827.1 / 80438.5 | 449.2 / 517.4 / 527.2 | 32.4 | 0.253 |
| rate0.4 | full | 64 | 262 | 5717.6 / 1281.3 / 29838.4 | 643.9 / 679.3 / 754.6 | 36.9 | 0.289 |
| rate10 | vLLM | 512 | 65 | 36.2 / 32.4 / 73.0 | 5.4 / 5.3 / 7.1 | 1225.9 | 9.580 |
| rate20 | vLLM | 512 | 36 | 39.8 / 35.8 / 66.9 | 6.5 / 6.5 / 8.0 | 2422.2 | 18.931 |
| rate40 | vLLM | 512 | 23 | 53.9 / 55.0 / 79.7 | 9.6 / 9.7 / 11.9 | 4705.6 | 36.776 |
| rate80 | vLLM | 512 | 17 | 94.6 / 90.5 / 193.7 | 21.0 / 22.4 / 26.5 | 8316.8 | 64.988 |

Plot (not committed): `build/plots/w6_rate_latency.png` (achieved rate and TTFT p50 / p99 against the offered rate).

## Bottleneck breakdown

nsys (full mode, Qwen3-4B, W2 c8, 15 s of steady decode with 8 sequences, 49 decode steps; analysis script not committed):

| per decode step | ms |
|---|---|
| step period (first kernel to first kernel of the next step) | 232.45 |
| kernel execution (our kernels, union of intervals) | 229.19 |
| gaps between our kernels (launch) | 1.07 |
| last kernel to the next step's first kernel (host: argmax copy, Python scheduling, building the next inputs) | 2.19 |

617 kernels per step (one `cudaLaunchKernel` each, 2.56 ms of CPU time in total, overlapped with the GPU); the host waits
227 ms per step in `cudaDeviceSynchronize`. Kernels by total time in the window:

| kernel | share | per launch | launches per step |
|---|---|---|---|
| `paged_attention_kernel` | 43.8% | 3515 µs | 36 (one per layer) |
| `linear_kernel` | 40.5% | 648 µs | 180 (q, k, v, o, down per layer + lm_head) |
| `gate_up_silu_kernel` | 14.3% | 1146 µs | 36 |
| `rmsnorm_kernel` | 1.2% | 24 µs | 145 |
| `add_kernel`, `rope_kernel`, `paged_store_kernel`, others | < 0.3% together | | |

Step log, iterations with only a decode (no prefill): `iter − time` (time spent outside the step) is 0.45–0.62 ms in full
mode (c4–c32), 0.47–2.39 ms in kv, 0.66–2.46 ms in paged, 1.55 ms in baseline; e.g. full c8: step 246.0 ms, iteration
246.5 ms.

## Analysis

### 1. Performance in realistic conditions (W2, W6)

- Concurrency sweep: at c1 vLLM delivers 274.5 output tok/s against our 7.3 (full; 38×); at c32 5103.1 against 41.2 (124×).
  vLLM's ITL stays at 3.5–5.0 ms from c1 to c32, ours grows from 134 ms to 655 ms: a decode step of our kernels costs
  roughly 120 ms + 17 ms per sequence in the batch, so batching raises our throughput only 5.6× from c1 to c32 (vLLM 18.6×).
- Arrival rate: full keeps up with 0.1–0.3 req/s (achieved 0.096 / 0.184 / 0.258) and saturates near 0.29 req/s: at 0.4
  req/s TTFT p50 is 1.3 s and p99 29.8 s (queueing), ITL 644 ms. vLLM keeps up with 40 req/s (36.8 achieved, TTFT p50
  55 ms) and saturates between 40 and 80 req/s (65.0 achieved at 80, TTFT p99 194 ms, ITL 21 ms). The sustainable request
  rate differs by about 200×. kv and paged (static batches) have TTFT p50 of 9.7–35.7 s already at 0.1–0.3 req/s.

### 2. Root cause of the bottleneck (W1, W3, nsys, step log)

- It is the kernels, not the overhead around them. nsys: 229 of 232 ms of a decode step are kernel execution; launch gaps
  are 1 ms and host work 2 ms; the step log agrees (0.5 ms outside the step in full mode). The fixed per-step cost assumed in
  Stage 2 (on Qwen3-0.6B) is itself kernel time: even one sequence needs 117 ms per token (W1 ISL 128).
- Decode (memory-bound for a real engine): reading the 8 GB of weights once per step takes about 2.4 ms at the H100's
  3.35 TB/s; our c1 step takes 117 ms (about 50× that), vLLM 4.3 ms. The two largest kernels in the nsys window:
  `paged_attention_kernel` (44%, 3.5 ms per layer at 8 sequences of about 600 tokens): a decode query is computed with
  the 64-row query tile of the prefill kernel (1 valid row), one block per (head, sequence); `linear_kernel` (41%,
  648 µs average): with 8 rows of input the grid has only ceil(n / 64) blocks of 32 × 64 outputs (e.g. 64 blocks for
  q_proj on 132 SMs), each streaming the weights with a 32-row MMA of which 8 rows are used.
- Decode time grows with context: ITL 117 / 132 / 192 ms at ISL 128 / 512 / 2048 (W1, full), vLLM 4.3 / 4.3 / 4.4: the
  attention kernel's share grows with the number of KV tiles.
- Prefill (compute-bound): TTFT 172 / 525 / 3104 ms for 128 / 512 / 2048 tokens (W1, full), vLLM 13 / 16 / 39 ms. At 2048
  tokens that is about 14.7 TFLOP in 3.1 s, roughly 5 TFLOP/s, well under 1% of the H100's bf16 peak: the linear kernel's
  32 × 64 tiles with a 64-deep K step do not reach tensor-core throughput.
- W3: the prefill-heavy run (2048 in / 32 out, c8) has TTFT 23.8–32.9 s, because a batch of 8 × 2048-token prefills takes
  about 28 s and every request waits for it; the decode-heavy run (128 / 512) has ITL 173–205 ms with TTFT under 1 s in
  full. Both are far from vLLM (175 ms and 31 ms TTFT, 6.9 and 4.5 ms ITL), on both sides: our prefill and our decode
  kernels are both inefficient.

### 3. Gain of each optimization (baseline → kv → paged → full)

- baseline → kv (KV cache): ITL from 665 to 133 ms at ISL 512 (5.0×) and from 3584 to 192 ms at ISL 2048 (18.7×) in W1,
  from 1517 to 160 ms at c4 (W2); output throughput at c4 1.6 → 12.4 tok/s (7.8×). TTFT is unchanged (W1 ISL 512: 563 →
  528 ms), since the prefill is the same computation. Cause: a decode step runs one token per row instead of the whole
  sequence, so its cost no longer grows with the sequence (baseline: the full forward over 512 + t tokens).
- kv → paged (block pool): per-token latency is the same within a few percent (W1 132.6 / 132.3 ms; W2 c32 634 / 621 ms).
  - The gain of paging itself is memory: KV memory utilization goes from 0.538 to 0.955 average in W4 (and from 0.900 to
    0.973 in W5, whose lengths are all equal). With the same KV memory, paged could therefore hold about 1.75× as many
    sequences (0.955 / 0.538 ≈ 1.78). This does not show as throughput here: with `--max-batch-size 32` at most 640 of the
    6400 blocks were ever in use, so the batch size, not the KV memory, was the limit, and the memory saved was never
    needed.
  - The throughput gains where lengths differ — W4 14.8 → 18.9 tok/s (+28%), W3 decode-heavy 24.6 → 33.2 (+35%), with TTFT
    there dropping (W3 64.5 → 15.2 s avg) — come mainly from a scheduling detail of the paged mode, not from paging: its
    decode step runs only the rows still generating (Stage 3), so a static batch whose rows finish at different times gets
    cheaper steps, while kv keeps computing the finished rows until the batch ends.
- paged → full (continuous batching): TTFT drops by an order of magnitude where requests wait for a batch: W2 c4 19.0 →
  1.7 s, c8 20.9 → 3.4 s, W4 43.8 → 1.4 s, W6 at 0.2 req/s p50 15.2 → 0.66 s; throughput W2 c4 13.0 → 20.8 tok/s (+60%),
  c32 35.9 → 41.2 (+15%), W4 18.9 → 27.3 (+44%), W6 saturation about 0.25 → 0.29 req/s. Cause: the decode batch stays full
  (98–99% of the decode steps run all 4 / 8 / 32 sequences, against alternating 1 / 3, 1 / 7, 1 / 31 in kv and paged) and a new
  request starts at the next iteration instead of after the whole batch. The cost: ITL goes up (c8 219 → 249 ms, W6 0.3
  req/s 327 → 488 ms) because the steps carry more sequences and every admitted prefill (2–8 s here) stalls the decoding
  sequences for that iteration.

## Bottlenecks and directions for improvement (not implemented)

The nsys profile puts 99% of a decode step in three kernels. The changes below follow from it; they are outside the three
optimizations of this assignment (KV cache, PagedAttention, continuous batching) and were not implemented.

- Decode attention (`paged_attention_kernel`, 44% of a decode step, 3.5 ms per layer at 8 sequences): a decode query is
  processed with the prefill kernel's 64-row query tile, of which 1 row is valid, and one block (one CTA) handles one
  (head, sequence) pair over all its KV blocks. Directions: a decode variant whose query tile holds the q heads of one
  GQA group (4 for Qwen3-4B) instead of 64 positions, so the K/V tile loaded for a KV head serves all its query heads at
  once; and splitting the KV range of long sequences over several CTAs with a final reduction of the partial softmax
  results (split-KV / flash-decoding), so that a small batch still fills the 132 SMs.
- Linear layers in decode (`linear_kernel`, 41%, and `gate_up_silu_kernel`, 14%): with 8 input rows the 32 × 64 output tiles
  use 8 of 32 MMA rows and the grid has only ceil(n / 64) CTAs (64 for q_proj), each streaming its weight columns along K.
  Decode is memory-bound (8 GB of weights per step, about 2.4 ms at 3.35 TB/s against 117 ms measured at one sequence):
  directions are a decode tile with few rows and many output columns, more CTAs per weight matrix (split-K with a
  reduction) so that the whole GPU streams the weights, and wider loads.
- Prefill (compute-bound, roughly 5 TFLOP/s, under 1% of the H100's bf16 peak): larger output tiles (e.g. 128 × 128) with
  a deeper K pipeline, so that the tensor cores are fed; and a chunked prefill mixed with decodes in one forward, which
  would also remove the decode stalls that every admitted prefill causes in full mode.

## Measurement conditions

- vLLM runs with prefix caching disabled (`--no-enable-prefix-caching`; AIPerf's synthetic prompts share prefixes), other
  settings default (chunked prefill and CUDA graphs on, its own memory utilization 0.9).
- Baseline was measured only on W1 and W2 c1 / c4, with fewer requests on its long configurations (W1 ISL 512: 8, ISL
  2048: 2, W2 c1: 8): its decode step recomputes the whole sequence (17.8 s for 32 × 512 tokens, 113 s for 32 × 2048 on
  Qwen3-4B), so W2 c8–c32, W3, W4, W5 and W6 would take many hours each (approved by the user before the runs).
- Our scheduling is FCFS with head-of-line blocking (a request that does not fit stops the admission of those behind it),
  with no preemption; prefills are not chunked and are not mixed with decodes in one forward.
- AIPerf's output sequence length counts tokens by re-tokenizing the returned text; the server's `usage.completion_tokens`
  is exact (ignore_eos), so the two can differ by one or two tokens per request.
- One H100 container per service and workload; configurations of a workload run one after another in the same container,
  with the server started once (the first configuration includes no extra warm-up beyond AIPerf's).
