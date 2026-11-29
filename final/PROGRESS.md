# Progress

Final project of the HPC course: vLLM-level performance without PyTorch on the `week_07` Qwen3 CUDA Tile inference server
(dense Qwen3-4B, then Qwen3-30B-A3B on one and on K H200 GPUs), measured with AIPerf against vLLM on Modal H200.
Assignment text and figures: `docs/assignment/` (`Final_project.md` unchanged; its two embedded images
`Pasted image 20261108231646.png` and `Pasted image 20261108231711.png` are `figure1_moe_all_to_all.webp` and
`figure2_vllm_v1_process_architecture.webp`, saved byte for byte as they were attached).

Based on `week_07` at commit `5cb2fce0a0630be14f18e8de23f983556ce372d8` ("Merge pull request #30 from sunnypeony/week_07-stage-6-docs",
the head of the `week_07` branch). The main branch `final` was created at that commit; `final/` is a copy of the tracked files of `week_07/`
at that commit, without `week_07/PROGRESS.md`, `week_07/benchmark/aiperf_results.md` and `week_07/benchmark/benchmark_results.md`.
The history of the earlier stages is in `week_04_05/PROGRESS.md` and `week_07/PROGRESS.md`.
Status values: Not started / In progress / PR opened / Merged.

| Stage | Branch | Content | PR | Status |
|---|---|---|---|---|
| 0 | final-stage-0-setup | Setup: copy `week_07/` to `final/`, rules, H200 regression, first 128K vLLM / ours baseline, TTFT sweep, slowdown analysis | [#31](https://github.com/sunnypeony/neu-hpc-for-ai/pull/31) | Merged |
| 1 | final-stage-1-attention | Attention kernel fix (C1, C2) | [#33](https://github.com/sunnypeony/neu-hpc-for-ai/pull/33) | Merged |
| 2 | final-stage-2-yarn | YaRN and long-context correctness | [#34](https://github.com/sunnypeony/neu-hpc-for-ai/pull/34) | Merged |
| 3 | final-stage-3-linear | Linear kernels (C4, C5) | [#35](https://github.com/sunnypeony/neu-hpc-for-ai/pull/35) | Merged |
| 3b | final-stage-3b-loads | TMA loads in the linear kernels (`assume_divisible`) | [#36](https://github.com/sunnypeony/neu-hpc-for-ai/pull/36) | Merged |
| 3c | final-stage-3c-decode-tiles | Decode tiles with tensor cores (32 x 16 x 64 for m <= 32) | [#37](https://github.com/sunnypeony/neu-hpc-for-ai/pull/37) | PR opened |
| 4 |  | Split-KV decode attention (C7, C3) |  | Not started |
| 5 |  | Part 0 check on every workload (10x) |  | Not started |
| 6 |  | MoE module |  | Not started |
| 7 |  | MoE model and server (single H200) |  | Not started |
| 8 |  | All-to-all mock (Part 2) |  | Not started |
| 9 |  | DP + EP (Part 3) |  | Not started |
| 10 |  | Multi-GPU measurements (Part 3) |  | Not started |
| 11 |  | vLLM process architecture (Part 5) |  | Not started |
| 12 |  | Part 4 optimization (3x) |  | Not started |
| 13 |  | Documentation and submission |  | Not started |

## Stage 0 output
- Branches: `final` created from `origin/week_07` (`5cb2fce`) and pushed without new commits; `final-stage-0-setup` from `final`
- Commit 1: plain copy of `git ls-files week_07` into `final/` (same layout); `diff -r week_07 final` at that commit shows only the three
  excluded files. `week_04_05/` and `week_07/` not modified
- `CLAUDE.md`: new Goal, `final/` directory scope, H200 toolchain (sm_90 and compile commands unchanged), `final` Git rules, NCCL rule,
  "Weekly long-context measurement", "Pending decisions"; history notes now say "week_04_05 Stage N" / "week_07 Stage N"
- Renames: Modal apps `week07-*` -> `final-*`; `WORKDIR` `/root/week_07` -> `/root/final`; Volume `week7-hf-cache` -> `final-hf-cache`;
  `GPU = "H200"`; "Run from week_07/" / "Usage (from week_07/)" -> `final/` in every docstring; "Modal H100" -> "Modal H200" in docstrings
- Weekly 128K workload: `aiperf_common.WORKLOADS["long128k"]` (ISL 131072, OSL 256, concurrency 1, 3 requests, 1 warm-up; `config()` takes
  `warmup`, `workload()` a `warmup` override); `modal_vllm_aiperf.py` takes `--max-model-len`, `--yarn` (`--hf-overrides` with
  `rope_parameters`, the form of vLLM 0.32.0's `docs/features/context_extension.md`) and `--allow-long-max-model-len`
  (`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`); `modal_server_aiperf.py` takes `--warmup` and `--timeout` (Modal timeout of the run)
- vLLM 0.32.0 source (tag `v0.32.0`, `vllm/config/model.py` `_get_and_verify_max_len`): for `rope_type` yarn the derived max length is
  `max_position_embeddings` of the config **without** the factor (40960 for Qwen3-4B), so `--max-model-len 131328` (and even 131072) is expected
  to need `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`; the YaRN cos/sin cache has `original_max_position_embeddings × factor` = 131072 positions
  (`yarn_scaling_rope.py`), so the last 256 positions of a 131072 + 256 sequence lie beyond it (to be checked in the run)
- `modal_vllm_aiperf.py` prints vLLM's startup log; `aiperf_command` leaves out `--warmup-request-count` when the warm-up count is 0 (AIPerf
  0.13.0 rejects 0; without the flag it runs no warm-up phase)
- H200 regression (step 4), Modal H200 (vLLM reports 139.79 GiB device memory), 2026-11-09, all databases regenerated in the container;
  no `.cu` / `.cuh` changed; H100 values from `week_07/PROGRESS.md`:
  - Modules, identical to the H100 (pass count and max abs error): MLP 16 / 16 (3.906e-3), RMSNorm 22 / 22 (6.250e-2), RoPE 8 / 8 (3.125e-2),
    `eager_attention_forward` 15 / 15 (1.953e-2), `Qwen3Attention` 10 / 10 (9.766e-3), `Qwen3DecoderLayer` 15 / 15 (1.250e-1),
    `Qwen3ForCausalLM` 10 / 10 (2.500), `Qwen3Attention+cache` 14 / 14 (6.250e-2), `Qwen3Attention+paged` 14 / 14 (6.250e-2)
  - Server, Qwen3-0.6B: D PASS in every mode, ours vs fp32 2.346e-1 (H100 the same), HF bf16 vs fp32 2.676e-1 (H100 2.529e-1), ratio 0.877
    (H100 0.928): only the HF bf16 reference changed. E 4 / 4 (baseline, kv, paged; prompt 1 near tie as on the H100), full 7 / 7 (requests 0, 1,
    5, 6 near ties, as on the H100). L worst: baseline / kv step 26 0.949, paged step 27 0.972, full request 0 step 19 1.234 (all as on the H100).
    Peak memory 1.56 GiB baseline, 1.51 kv, 1.95 paged / full
  - Server, Qwen3-4B: D PASS, ratio 0.444 in every mode (H100 0.444); E 4 / 4 identical to HF (baseline, kv, paged), full 7 / 7 with request 6
    (110-token prompt) a near tie at step 25, gap 0.375 (H100: all 7 identical); L worst: baseline / kv step 27 1.207, paged step 13 1.240 (as on
    the H100), **full request 6 step 30 1.479** (H100 request 6 step 8 1.290; limit 2). Peak memory 7.72 / 7.66 / 8.22 / 8.22 GiB (as on the H100)
  - `modal_generate` Qwen3-0.6B: F 13 / 13, G 4 / 4 (prompt 1 near tie, as on the H100)
  - `modal_http` Qwen3-0.6B: H 23 / 23 in baseline, kv, paged, full, paged with 4 blocks (3 `admission:` lines) and full with 4 blocks (73);
    **paged with `--num-kv-blocks 2`: the first 13 checks pass, then HTTP 400 and exit 1**: the block-boundary group (added at the end of
    week_07 Stage 3, after its 2-block run) has a 110-token prompt with max_tokens 32 that needs 3 blocks, more than the whole pool, which the
    server rejects by design (CLAUDE.md "Admission in paged mode"); week_07 never ran this test version with 2 blocks. Not changed
- vLLM 128K (step 5): `vllm serve Qwen/Qwen3-4B --port 8000 --dtype bfloat16 --max-model-len 131328 --seed 0 --no-enable-prefix-caching
  --hf-overrides '{"rope_parameters": {"rope_type": "yarn", "factor": 4.0625, "original_max_position_embeddings": 32768, "rope_theta": 1000000}}'`
  with `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`:
  - Without the env var vLLM refuses: "User-specified max_model_len (131328) is greater than the derived max_model_len
    (max_position_embeddings=40960.0 or model_max_length=None in model's config.json)" (the YaRN factor is not applied to this bound)
  - With factor 4.0 (as first specified) vLLM starts, the prefill of the 131072 tokens runs (about 11 s), and the first decode step
    (`num_computed_tokens=[131072]`, position 131072, one past the 32768 × 4 = 131072-entry YaRN cos/sin table) fails with
    "CUDA error: device-side assert triggered"; EngineDeadError, all 3 measured requests fail. User decision: factor 4.0625 (133120 positions)
  - vLLM startup with factor 4.0625: "non-default args: {... 'max_model_len': 131328, 'hf_overrides': {'rope_parameters': {'rope_type': 'yarn',
    'factor': 4.0625, ...}}, 'enable_prefix_caching': False}", the warning above, "GPU KV cache size: 862,256 tokens, Maximum concurrency for
    131,328 tokens per request: 6.57x"; no log line names the RoPE type beyond the non-default args
  - 1 warm-up + 3 measured requests, 0 errors; usage prompt_tokens 131072 and completion_tokens 256 for every request (AIPerf ISL 131072,
    usage_prompt_tokens_diff 0 %); TTFT avg 10621.8 / p50 10624.1 / max 10631.9 ms; ITL avg 7.970 / p50 7.969 / max 7.973 ms; request latency
    avg 12654.2 / p50 12656.2 / max 12663.9 ms; output token throughput 20.2 tokens/s (125.5 tokens/s per user during decode)
- Our server 128K (step 6), `--mode full --max-batch-size 1 --num-kv-blocks 2100 --log-steps`, 1 measured request, no warm-up, Modal timeout
  3600 s (no YaRN: positions beyond 32K are numerically wrong, expected): the request was sent at 23:44:12; at 00:43:14 it had no first token
  and the Modal function hit its timeout ("FunctionTimeoutError: ... hit its timeout of 3600s"). TTFT > 3542 s, no ITL. The server reported no
  error before the timeout (no OOM: the model and the 2100-block pool, 18.5 GiB, were allocated before the port opened); the step log stayed in
  the container (only returned when a configuration finishes), so where the prefill time goes is not known. Not changed- Step 10, TTFT scaling sweep (2026-11-10, Modal H200, Qwen3-4B): `aiperf_common.WORKLOADS["sweep"]`, the weekly measurement's configuration
  (same vLLM flags: YaRN 4.0625, max_model_len 131328, `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`, prefix caching off; streaming, temperature 0, ignore_eos,
  concurrency 1) with input 4096 / 8192 / 16384 / 32768 and output 16 tokens, 1 request per length, no warm-up; ours `full`, one server start,
  `--max-batch-size 1 --num-kv-blocks 2100 --log-steps`, Modal timeout 14400 s for the four lengths (each watched against the 1-hour limit; none
  came near it). Every request succeeded on both servers; usage prompt / completion tokens equal the lengths (n / 16) on both.
  Code: `modal_server_aiperf.py` sends the server's output line by line to the container's stdout as well as SERVER_LOG (`PYTHONUNBUFFERED=1`,
  a tee thread), `--timeout` defaults to 1 hour for `long128k` / `sweep` (`aiperf_common.LONG_TIMEOUTS`, other workloads 8 hours);
  `Server.log_now` prints `HH:MM:SS.mmm prefill start|end ...` at once around the prefill forward of `Scheduler.prefill` (with `--log-steps`).
  Qwen3-0.6B `full` server test after the change: D, E, L PASS

  | Input | Our TTFT (ms) | Our ITL (ms) | vLLM TTFT (ms) | vLLM ITL (ms) | TTFT ratio | ITL ratio |
  |---|---|---|---|---|---|---|
  | 4096 | 8837.7 | 271.570 | 96.6 | 3.586 | 91.4 | 75.7 |
  | 8192 | 30415.1 | 427.512 | 169.7 | 3.726 | 179.2 | 114.7 |
  | 16384 | 111280.2 | 739.387 | 375.5 | 3.842 | 296.3 | 192.5 |
  | 32768 | 418128.7 | 1364.058 | 1016.8 | 4.186 | 411.2 | 325.9 |

  - Fit TTFT = a · n^k on 16384 and 32768: ours k = 1.910 (a = 9.95e-4 ms), extrapolated TTFT at 131072 = **5903 s** (consistent with the
    > 3542 s lower bound of the 128K run). Check of the method on vLLM: its fit gives k = 1.437 and 7.5 s at 131072 against the measured
    10.6 s, so a two-point fit underestimates when the quadratic (attention) share keeps growing; ours is already close to n^2, so its
    extrapolation is less affected, but it is still an estimate, not a measurement
  - Prefill log lines of our server (start, end with the time from the start of `Scheduler.prefill` to the forward's return; the forward ends
    with `cudaDeviceSynchronize`):
    `02:44:58.810 prefill start seqs 1 tokens 4096` / `02:45:07.591 prefill end ... forward 8781.82 ms`;
    `02:45:18.178 ... tokens 8192` / `02:45:48.553 ... forward 30377.95 ms`;
    `02:46:01.352 ... tokens 16384` / `02:47:52.560 ... forward 111213.14 ms`;
    `02:48:10.372 ... tokens 32768` / `02:55:08.366 ... forward 418005.58 ms`.
    TTFT − prefill = 56, 37, 67, 123 ms (HTTP, tokenization, scheduling, streaming the first token): the TTFT is the prefill forward
  - Our ITL grows with the context (272 → 1364 ms per token, roughly linear in n; not profiled, the cause is for Stage 2); vLLM's ITL grows
    only from 3.6 to 4.2 ms
- Step 11, slowdown analysis (2026-11-10, Modal H200, Qwen3-4B, batch 1; tables in `benchmark/slowdown_analysis.md`; no kernel
  change on this branch, experiments on uncommitted scratch copies, scripts not committed):
  - nsys forwards match the step log within 5 % (P4K 8541 ms / 8782, P32K 403.5 s / 418.0, D4K 267.1 / 271, D32K 1362.0 / 1364);
    about 1 ms of idle GPU per forward; `paged_attention_kernel` is 70.6 % (P4K), 93.8 % (P32K), 60.1 % (D4K), 92.2 % (D32K)
  - Lower bounds (H200 989.4 TFLOP/s bf16 dense, 4.8 TB/s): attention 1183–1274× from its bound in every case, linear kernels
    62–242×
  - ncu (with `--clock-control none`; locking the clocks fails on Modal): `paged_attention_kernel<128>` has 6336 B of stack per
    thread (cuobjdump) and moves 228 GB of local loads / 142 GB of local stores per P4K launch, tensor pipe 0.08 %; the linear
    kernels also spill (128 B stack, 12.5 % occupancy, `hmma` only); decode linear grids are 16–64 CTAs (0.06–0.24 waves)
  - Single-change experiments: E1 bf16 PV with `ct::mma` (stack 0) 118× on prefill attention, 44.5× on decode attention
    (P32K prefill 418 → 28.1 s, D32K step 1364 → 137 ms); E2 causal skip 1.94–1.97×; E3 1-row decode query tile 35× at D32K
    (also stack 0); E4 decode linear BM 1 / BN 16 2.5–2.6× (D4K step 271 → 219 ms); E5 128 × 128 × 64 tiles 2.3–4.1× on the
    prefill linear kernels (P4K 8782 → 6910 ms) but decode +13 %. Every affected module test still passes; worst ratios
    unchanged or within 2.5 % (paged 5.455e-2 → 5.588e-2 with E1)
  - Conclusion: "fp32 PV + register spill" is confirmed and is a defect (C1); the prefill linear tiles (C4) and the decode
    linear grid (C5) are defects; the missing causal skip (C2, 2×) is an expected cost of the design; reaching 10× of vLLM
    at 131072 needs C1, C4, C5 and the decode-attention parallelism C7 (which depends on Pending decision P3)

## Stage 1 output
- Decisions recorded in CLAUDE.md: P3 decided (split-KV with a separate reduction kernel allowed for decode; the attention
  hard requirement rewritten), P4 decided (long-context correctness: HF eager up to 32768 positions, HF sdpa logits at
  about 40K, no HF reference at 131072); P1, P2, P5, P6, P7 keep their numbers. New stage table above
- `kernels/attention.cuh`, `paged_attention_kernel` only: PV as `ct::mma(ct::element_cast<bf16>(p), v_tile, acc * alpha)`
  (C1; scores, running max, exponentials, l and acc stay fp32); causal skip (C2): the KV loop ends after the block of the
  largest position among the query block's valid queries (`ct::reduce_max` over the q_mask-selected positions, -1 when the
  block is padding only, then a singleton-tile to scalar conversion), never past seq_lens; comments updated.
  `attention_kernel` and `kv_attention_kernel` unchanged
- Module test: `tests/kv_attention_inputs.py` `PAGED_CASES` (own generator) and `kv_case()` (the old loop body, also for
  cached_len 0); `tests/generate_paged_attention_test.py` adds them with their own block-table generator and stores
  q_mask = the new tokens' attention mask; `tests/runner.py` pad-row policy for `Qwen3Attention+paged` (pad queries: "0"
  expected 0, key / value not compared). Checked on the CPU: the kv database is byte-identical to the one of `final`, the
  14 old paged cases are byte-identical, 12 cases added (26 in total). Added cases, both configurations: decode at
  contexts 64 (rows 65 / 33) and 128 (row 129), whose new token starts a new block; prefills of 100, 130 / 20 (row 1: query
  block 0 is padding only), 64 / 63 and 193 / 129 / 5 (q_len 193 = 3 blocks + 1 row; row 2: query blocks 0-2 padding only)
- TOL derivation (CPU replay of the kernel numerics with p rounded to bf16 before PV, online over the 64-slot blocks with the
  running max, l from the fp32 p; analysis script not committed), with the test's metric (`tests/runner.py`: pad query rows of
  "0" taken as 0 and kept in mean|expected|), over the 26 cases:
  - replay vs HF 2^-3.67 (7.84e-2): output "0", case 13 (Qwen3-4B sizes, prefill 193 / 129 / 5), row 1, token 138 (position 74), column 1955
  - HF vs fp32 2^-3.53 (8.65e-2): output "0", case 26 (small sizes, prefill 193 / 129 / 5), row 1, token 70 (position 6), column 37
  - replay vs fp32 2^-3.76 (7.36e-2): output "0", case 13, row 1, token 67 (position 3), column 1562; below 2 x HF vs fp32
  - TOL = 2^-3 kept (smallest power of two above 2^-3.67; margin 1.6x). The worst cases are the left-padded prefills: their zero
    pad rows lower mean|expected|; over the valid rows only the three ratios are 2^-4.19 / 2^-4.26 / 2^-4.56 (case 6 / 6 / 13).
    An earlier version of this derivation used the valid rows only; the GPU test showed the difference (below)
  - The replay reproduces the GPU test per case (case 11 7.806e-2, 24 5.901e-2, 26 6.821e-2 equal; case 13 7.845e-2 vs 7.886e-2);
    GPU vs replay over the valid rows at most 9.7e-3 (case 13)
- Module test worst ratio (GPU, metric of `tests/runner.py`, TOL 2^-3 = 0.125):

  | Kernel | 14 Stage 0 cases | 12 new cases | all 26 |
  |---|---|---|---|
  | before (Stage 0 kernel, fp32 PV, no causal skip) | 5.455e-2 (case 6) | 8.009e-2 (case 13) | 8.009e-2 |
  | after (this stage) | 5.531e-2 (case 6) | 7.886e-2 (case 13) | 7.886e-2 |

  (Stage 0 recorded 5.455e-2 on its 14 cases.)
- Module test cases (26: the 7 KV_CASES and 6 PAGED_CASES in each of the two configurations; ids 1-13 Qwen3-4B sizes
  (hidden 2560, 32 / 8 heads, head_dim 128), 14-26 small sizes (hidden 200, 4 / 2 heads, head_dim 64), same list):

  | id | kind | batch | context (cached) | q_len | valid length per row (of context + q_len) | padding per row (where) | added |
  |---|---|---|---|---|---|---|---|
  | 1 / 14 | decode | 1 | 7 | 1 | 8 | 0 | Stage 0 |
  | 2 / 15 | decode | 2 | 36 | 1 | 37 / 20 | 0 / 17 (cached part) | Stage 0 |
  | 3 / 16 | decode | 3 | 199 | 1 | 200 / 60 / 1 | 0 / 140 / 199 (cached part) | Stage 0 |
  | 4 / 17 | chunk after a cache | 2 | 64 | 5 | 69 / 30 | 0 / 39 (cached part) | Stage 0 |
  | 5 / 18 | chunk after a cache | 2 | 150 | 37 | 187 / 37 | 0 / 150 (cached part) | Stage 0 |
  | 6 / 19 | chunk after a cache | 2 | 250 | 70 | 320 / 100 | 0 / 220 (cached part) | Stage 0 |
  | 7 / 20 | chunk after a cache | 3 | 19 | 19 | 38 / 25 / 19 | 0 / 13 / 19 (cached part) | Stage 0 |
  | 8 / 21 | decode, new token at slot 64 (new block) | 2 | 64 | 1 | 65 / 33 | 0 / 32 (cached part) | Stage 1 |
  | 9 / 22 | decode, new token at slot 128 (new block) | 1 | 128 | 1 | 129 | 0 | Stage 1 |
  | 10 / 23 | prefill, not a multiple of 64 | 1 | 0 | 100 | 100 | 0 | Stage 1 |
  | 11 / 24 | prefill, row 1: query block 0 padding only | 2 | 0 | 130 | 130 / 20 | 0 / 110 (queries) | Stage 1 |
  | 12 / 25 | prefill | 2 | 0 | 64 | 64 / 63 | 0 / 1 (queries) | Stage 1 |
  | 13 / 26 | prefill, 3 blocks + 1 row; row 2: query blocks 0-2 padding only | 3 | 0 | 193 | 193 / 129 / 5 | 0 / 64 / 188 (queries) | Stage 1 |

  Batches with different prompt lengths: 11 / 24, 12 / 25, 13 / 26 (prefill), and 2-7 / 15-20 (different valid lengths over the cache)
- `server/test_http.py` takes the pool size (`modal_jobs/modal_http.py` passes `--num-kv-blocks`): a request that needs more
  blocks than the whole pool must get HTTP 400; the others are checked as before
- Earlier attempts were blocked by the Modal spend limit. The results below are from 2026-11-11 (Modal H200, new workspace), code at
  `3ea3c11` (kernels as in `ae80559`), all databases regenerated in the container
- Build and resource usage (`cuobjdump -res-usage build/libqwen3_model.so`): `paged_attention_kernel<128>` REG 168, **STACK 0**
  (Stage 0: REG 255, STACK 6336), SHARED 66752; `<64>` REG 168, STACK 0, SHARED 66808
- Regression (Modal H200; Stage 0 values from the Stage 0 output above):

  | Test | Stage 1 | Stage 0 |
  |---|---|---|
  | MLP / RMSNorm / RoPE | 16 / 16 (3.906e-3) / 22 / 22 (6.250e-2) / 8 / 8 (3.125e-2) | same |
  | `eager_attention_forward` / `Qwen3Attention` | 15 / 15 (1.953e-2) / 10 / 10 (9.766e-3) | same |
  | `Qwen3DecoderLayer` / `Qwen3ForCausalLM` | 15 / 15 (1.250e-1) / 10 / 10 (2.500) | same |
  | `Qwen3Attention+cache` | 14 / 14 (6.250e-2) | same |
  | `Qwen3Attention+paged` | **26 / 26** (6.250e-2; worst ratio 7.886e-2) | 14 / 14 (6.250e-2; 5.455e-2) |
  | 0.6B baseline / kv: D, E, L | 0.877, 4 / 4 (prompt 1 near tie), L step 26 0.949 (both) | same |
  | 0.6B paged: D, E, L | 0.877, 4 / 4 (prompt 1 near tie), **L step 4 0.906** | 0.877, 4 / 4, L step 27 0.972 |
  | 0.6B full: D, E, L | 0.877, 7 / 7 (requests 0, 1, 5, 6 near ties), L request 0 step 19 1.233 | 0.877, 7 / 7 (same), 1.234 |
  | 4B baseline / kv: D, E, L | 0.444, 4 / 4 identical, L step 27 1.207 (both) | same |
  | 4B paged: D, E, L | 0.444, 4 / 4 (**prompt 1 near tie at step 23, gap 0**), **L step 4 1.079** | 0.444, 4 / 4 identical, L step 13 1.240 |
  | 4B full: D, E, L | 0.444, 7 / 7 (**request 5 near tie at step 21, gap 0.125**; request 6 at step 25, gap 0.375), **L request 1 step 0 1.495** | 0.444, 7 / 7 (request 6, gap 0.375), L request 6 step 30 1.479 |
  | Peak memory 0.6B / 4B | 1.56 / 1.51 / 1.95 / 1.95; 7.72 / 7.66 / 8.22 / 8.22 GiB | same |
  | F / G (0.6B) | 13 / 13, 4 / 4 (prompt 1 near tie) | same |
  | H (0.6B) baseline, kv, paged, full | 23 / 23 each | same |
  | H paged, 4 blocks / full, 4 blocks | 23 / 23 (3 / 71 `admission:` lines) | 23 / 23 |
  | H paged, 2 blocks | **23 / 23**: the 110-token boundary prompt and staggered request 6 need 3 blocks and get the expected HTTP 400 | 13 checks pass, then the unexpected 400 failed the test |

  baseline and kv (other kernels) are unchanged in every number; paged and full change only where they use this kernel, and every
  L ratio stays below 2 (our error vs fp32 at most 2 x HF bf16 vs fp32)
- nsys (scratch copy of the code, same method as Stage 0 Step 11; one forward per case):

  | Case | Forward | `paged_attention_kernel` (36 launches) | share | per launch / lower bound | Stage 0 kernel |
  |---|---|---|---|---|---|
  | P4K | 2539.8 ms | **28.22 ms** | 1.1 % | 784 µs / 139 µs (compute) = 5.6x | 6029.3 ms (1205x) |
  | P32K | 26544.9 ms | 1535.5 ms | 5.8 % | 42.65 ms / 8.89 ms = 4.8x | 378524 ms (1183x) |
  | D4K | 110.47 ms | 3.92 ms | 3.5 % | 109 µs / 3.5 µs (memory) = 31x | 160.4 ms |
  | D32K | 134.48 ms | **28.05 ms** | 20.9 % | 779 µs / 28 µs = 28x | 1255.4 ms (1247x) |

  Expectations (from E1, E2): P4K attention about 26 ms per forward: measured 28.22 ms (+8.5 %); decode slope about 0.86 µs per
  context token: (28.05 − 3.92) ms / (32769 − 4097) tokens = **0.842 µs** (−2 %), constant 0.47 ms. Both within 20 %. The prefill is
  now dominated by gate_up_silu and the linear kernels (P4K 37.5 % + 59.6 %; C4), the decode by the linear kernels (C5)
- Step log, `sweep` (Qwen3-4B, `full`, same configuration as Stage 0 Step 10; vLLM from Stage 0):

  | Input | Our TTFT (ms) | Our ITL (ms) | vLLM TTFT | vLLM ITL | TTFT ratio | ITL ratio | Stage 0 TTFT / ITL (ms) |
  |---|---|---|---|---|---|---|---|
  | 4096 | 2706.2 | 115.181 | 96.6 | 3.586 | 28.0 | 32.1 | 8837.7 / 271.570 |
  | 8192 | 5706.1 | 118.645 | 169.7 | 3.726 | 33.6 | 31.8 | 30415.1 / 427.512 |
  | 16384 | 13363.5 | 124.904 | 375.5 | 3.842 | 35.6 | 32.5 | 111280.2 / 739.387 |
  | 32768 | 27495.0 | 138.596 | 1016.8 | 4.186 | 27.0 | 33.1 | 418128.7 / 1364.058 |

  Prefill lines: `23:23:45.379 prefill start seqs 1 tokens 4096` / `23:23:48.012 prefill end ... forward 2634.82 ms`;
  `23:23:56.141 ... 8192` / `23:24:01.802 ... forward 5663.94 ms`; `23:24:10.143 ... 16384` / `23:24:23.433 ... forward 13295.34 ms`;
  `23:24:31.461 ... 32768` / `23:24:58.819 ... forward 27369.42 ms` (TTFT − prefill 71, 42, 68, 126 ms).
  Decode fit over the 56 decode steps of the four lengths (contexts 4097-32782): **111.45 ms + 0.8165 µs per context token**
  (Stage 0: 115.3 ms + 38.1 µs); the 128K run's decode steps (context 131073-131327) average 217.1 ms, where the fit predicts
  218.6 ms (−0.7 %). An earlier sweep of the same code (other session, 2026-11-11) gave TTFT 2644.9 / 5573.4 / 12955.2 / 26787.8 ms
- Weekly 128K measurement (`long128k` exactly as in CLAUDE.md: 1 warm-up + 3 measured requests; they fit in the 1-hour timeout,
  727 s for the three): 0 errors, usage 131072 / 256 per request; TTFT 124170.5 ms (p50 124210.9, max 124223.1), ITL 217.219 ms
  (p50 217.203, max 217.343), request latency 179.6 s; 11.7x / 27.3x of vLLM (row in `benchmark/weekly_report.md`). No YaRN on our
  side: the timing is valid, the text past 32768 positions is not. (The other session's run had 1 measured request and no warm-up:
  TTFT 124217 ms, ITL 216.43 ms; replaced by this run)
- ncu of the new `paged_attention_kernel<128>` (layer 0, `--set full --clock-control none`, as in Stage 0 Step 11.3):

  | Case | Grid (CTAs) | CTAs / SM (limit) | Waves | Threads / CTA | Regs | Local ld / st | Spill instr. | Achieved occupancy | DRAM (read) | Tensor pipe (hmma / gmma inst.) | Top stalls | Time |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | P4K | 64×32 = 2048 | 1 (registers, shared memory) | 15.5 | 384 | 168 | 0 / 0 | 0 / 0 | 9.7 % | 91 GB/s (64) | 18.4 % (0.93 % / 1.87 %) | long_scoreboard 1.38, selected 1.00, wait 0.81 | 789 µs |
  | D32K | 32 | 1 | 0.24 | 384 | 168 | 0 / 0 | 0 / 0 | 9.8 % | 176 GB/s (172) | 5.0 % (1.00 % / 2.00 %) | long_scoreboard 1.38, selected 1.00, wait 0.76 | 782 µs |

  (Stage 0: 256 threads, 255 registers, 228 GB / 142 GB of local memory per P4K launch, tensor pipe 0.08 %.) The kernel now uses
  wgmma (`gmma`), which Stage 0 never saw. Remaining distance: P4K 5.6x from its compute bound with one CTA of 12 warps per SM
  (the register file and the 66.7 KB of shared memory allow no second CTA) and the tensor pipe 18 % busy; D32K 28x from its memory
  bound with 32 CTAs on 132 SMs (0.24 waves) at 176 GB/s, each CTA reading its kv head's 32768 keys alone, with a 64-row query tile
  of which 1 row is valid: C7 and C3, Stage 4
- Stage 1 work (C1, C2) is complete; the remaining gap to 10x is the linear kernels (C4, C5; Stage 3) and decode attention (C7, Stage 4)

## Stage 2 output
- HF reference (transformers 5.20.1, `modeling_rope_utils._compute_yarn_parameters`, `Qwen3RotaryEmbedding`), with the override
  `{"rope_type": "yarn", "factor": 4.0625, "original_max_position_embeddings": 32768, "rope_theta": 1000000}`:
  - pos_freqs = base ** (arange(0, d, 2).float() / d) (fp32); extrapolation = 1 / pos_freqs, interpolation = 1 / (factor * pos_freqs);
    correction dims find_correction_dim(r) = d ln(original / (2 pi r)) / (2 ln base) for r = beta_fast 32 and beta_slow 1 (defaults),
    `truncate` default True: low = floor, high = ceil, clamped to [0, d - 1]; ramp = clamp((i - low) / (high - low), 0, 1) over
    i = 0 .. d/2 - 1 (fp32); inv_freq = interpolation * ramp + extrapolation * (1 - ramp) (fp32): i <= low keeps the original frequency,
    i >= high is divided by factor
  - Qwen3-4B (d 128, base 1e6): correction dims 23.596 / 39.651 -> low 23, high 40 (as expected); inv_freq ratio plain / YaRN 1 for
    i <= 23, 1.0464 at 24, 1.5498 at 31, 3.4424 at 39, 4.0625 from 40. Small test configuration (d 64, base 1e4): 17.70 / 29.74 -> 17, 30
  - attention scaling 0.1 ln(factor) + 1 = 1.1401798547655857 (as expected; attention_factor, mscale, mscale_all_dim not given)
  - fields read: rope_parameters (rope_type, rope_theta, factor, original_max_position_embeddings, beta_fast, beta_slow, truncate,
    attention_factor, mscale, mscale_all_dim, partial_rotary_factor), head_dim; max_position_embeddings only when factor is None.
    40960 (or 131072) changes nothing: HF only warns that max_position_embeddings / original (1.25) differs from factor;
    `dynamic_rope_update` acts only on "dynamic" / "longrope", not on yarn
  - precision: inv_freq fp32; angle = position.float() * inv_freq (fp32); cos / sin fp32, times the attention scaling (fp32), then
    rounded to bf16; apply_rotary_pos_emb in bf16 (q * cos and rotate_half(q) * sin rounded, then their sum). Our kernel: the same
    fp32 inv_freq table (bitwise equal, `model_lib.yarn`), fp32 angle, cos / sin times the scaling in fp32, rotation in fp32, one bf16
    rounding (the plain RoPE kernel's precision since week_04_05; the difference is covered by the TOL derivation)
- Implementation: `kernels/rope.cuh` `Rope {theta, inv_freq, scale}`; `rope_kernel` loads the inv_freq table when given (else the old
  in-kernel theta^(-2i/d)) and multiplies cos / sin by scale; `Rope` replaces `theta` in `launch_qkv` and every attention / layer / model
  call sequence; `qwen3_model`, `qwen3_model_kv`, `qwen3_model_paged`, `qwen3_rope` take (inv_freq, scale); the other module wrappers and
  `engine/qwen3_generate.cu` pass plain RoPE; `model_lib.yarn()` / `rope_args()`; `Server(rope_scaling=...)`, `--rope-scaling` in
  `http_server.py`, `test_server.py` (4th argument), `modal_server.py`, `modal_server_aiperf.py`, `modal_common.server_command`
- Plain RoPE unchanged bitwise (scratch check, Stage 1 library built from `final` next to the new one): RoPE kernel outputs (d 128 and 64,
  positions 0-299, 40900-40999, 131071, 131327) and the logits of a 150-token paged prefill, 3 decode steps and a baseline forward on
  Qwen3-0.6B and Qwen3-4B: all `torch.equal`
- RoPE module test: `Qwen3RotaryEmbedding` 8 / 8 (3.125e-2, unchanged; the 8 cases byte-identical to Stage 1's database), new class
  `Qwen3RotaryEmbedding+yarn` 6 / 6 (max abs error 3.125e-2): Qwen3-4B sizes and d 64 / base 1e4, positions 0, 1, 2, 32766-32769,
  40959-40961, 65536, 131071, 131072, 131326, 131327; a batch of 3 with left padding (pad position 0) before 32763-32772, 40955-40960 and
  131312-131327; 64 positions 40928-40991. Module arguments: head_dim, rope_theta, rope_type, factor, original_max_position_embeddings,
  beta_fast, beta_slow, truncate (no schema change: the existing bool / int / real / text columns)
- TOL derivation `Qwen3RotaryEmbedding+yarn` (CPU replay of the kernel numerics, analysis script not committed): replay vs HF 2^-6.22
  (case 11: d 128, positions 40928-40991, output k, head 4, position 40983, column 43), HF vs fp32 2^-6.24 (the same element), replay vs
  fp32 2^-8.32 (case 9: q, head 22, position 32767, column 123); below 2 x HF vs fp32; TOL = 2^-5 as for plain RoPE (margin 2.4x)
- End-to-end with `--rope-scaling` (HF eager with the same override), Modal H200: all PASS

  | Model, mode | D (ours / HF bf16) | E (near ties: step, gap) | L worst | Peak memory |
  |---|---|---|---|---|
  | 0.6B baseline / kv | 0.796 | 4 / 4 (prompts 0, 1, 3: steps 7, 24, 12; gaps 0, 0.0625, 0.0625) | step 4, 1.102 | 1.56 / 1.51 GiB |
  | 0.6B paged | 0.796 | 4 / 4 (prompts 1, 3: gaps 0, 0.0625) | step 22, 1.055 | 1.95 GiB |
  | 0.6B full | 0.796 | 7 / 7 (requests 1, 3, 4, 5: gaps 0, 0.0625, 0, 0.125) | request 3 step 4, 1.168 | 1.95 GiB |
  | 4B paged | 0.603 | 4 / 4 identical | step 17, 1.218 | 8.22 GiB |
  | 4B full | 0.603 | 7 / 7 (requests 4, 5: gaps 0.125, 0.25) | request 3 step 17, 1.378 | 8.22 GiB |

  (YaRN changes the model at every position: the attention scaling 1.14 and the interpolated low frequencies, so these numbers are not
  comparable with the plain-RoPE ones.)
- Regression without rope scaling: identical to Stage 1 in every number (table below)

  | Test | Stage 2 | Stage 1 |
  |---|---|---|
  | MLP / RMSNorm / RoPE | 16 / 16 (3.906e-3) / 22 / 22 (6.250e-2) / 8 / 8 (3.125e-2) | same |
  | `eager_attention_forward` / `Qwen3Attention` / `Qwen3DecoderLayer` / `Qwen3ForCausalLM` | 15 / 15 (1.953e-2) / 10 / 10 (9.766e-3) / 15 / 15 (1.250e-1) / 10 / 10 (2.500) | same |
  | `Qwen3Attention+cache` / `Qwen3Attention+paged` | 14 / 14 (6.250e-2) / 26 / 26 (6.250e-2) | same |
  | 0.6B baseline / kv / paged / full: D, E, L | 0.877; 4 / 4, 4 / 4, 4 / 4, 7 / 7 (same near ties); L 0.949 / 0.949 / 0.906 / 1.233 | same |
  | 4B baseline / kv / paged / full: D, E, L | 0.444; 4 / 4, 4 / 4, 4 / 4 (prompt 1 near tie), 7 / 7 (requests 5, 6); L 1.207 / 1.207 / 1.079 / 1.495 | same |
  | Peak memory | 1.56 / 1.51 / 1.95 / 1.95; 7.72 / 7.66 / 8.22 / 8.22 GiB | same |
  | F / G | 13 / 13, 4 / 4 | same |
  | H baseline, kv, paged, full, paged 4 blocks, full 4 blocks | 23 / 23 each | same |
  | H paged 2 blocks | 23 / 23 (2 expected HTTP 400) | same |
- About 40K (`server/test_long_context.py`, `modal_jobs/modal_long_context.py --test long`): Qwen3-4B, full mode, batch 1, needle prompt
  of exactly 40960 tokens, 17 new tokens (the last prompt position and 16 decode steps; ignore_eos so that every step exists).
  HF sdpa fp32 and bf16 with the override (rope_type yarn, attention_scaling 1.1401798547655857 confirmed on the loaded models), batch 1,
  no attention mask. Peak GPU memory: ours 16.07 GiB, HF fp32 sdpa 21.18 GiB, HF bf16 sdpa 16.23 GiB (fp32 fits and runs with sdpa).
  L: ratio at the last prompt position 0.262, decode steps 0.33-0.94 except step 16 1.645; worst 1.645 (limit 2): PASS.
  E: identical to HF bf16 greedy (17 tokens): PASS. Both answer "The secret passphrase mentioned in the text above is
  **violet-anchor-73**". Our prefill of 40960 tokens: 33.6 s
- 131072 needle (`server/test_needle.py`, `modal_long_context.py --test needle`; `test_inputs.needle_prompt`: filler of generated
  sentences, "The secret passphrase is violet-anchor-73." at 25 % of the filler, the question at the end, chat template with
  thinking disabled, exactly 131072 tokens; 64 tokens, greedy, ignore_eos off); usage prompt_tokens 131072 on both servers:
  - ours, full, `--rope-scaling`: "The secret passphrase is **violet-anchor-73**." (14 tokens, eos): PASS
  - vLLM 0.32.0 (the weekly flags: YaRN 4.0625, max_model_len 131328): the same text, ids identical:
    [785, 6234, 75493, 374, 3070, 85, 30912, 75445, 12, 22, 18, 334, 13, 151645]; no divergence
  - ours without `--rope-scaling` (information only): "The\n\nThe\n\nThe\n\n the\n\nThe station, the\n\nThe..." (64 tokens, no answer)
- Weekly 128K with YaRN (`long128k`, `--rope-scaling`, 1 warm-up + 3 measured requests, 728 s): 0 errors, usage 131072 / 256;
  TTFT 124478.4 ms (p50 124505.0, max 124524.4), ITL 217.860 ms (p50 217.951, max 218.134); 11.7x / 27.3x of vLLM; +0.25 % / +0.29 %
  against Stage 1 without YaRN (124170.5 / 217.219 ms): only `rope_kernel` changed (a table load and two multiplications), and it is
  under 0.1 % of a forward. Row in `benchmark/weekly_report.md`; the earlier rows are marked "ours without YaRN"
- Pad-row policy of `tests/runner.py` (Step 8, report only, unchanged):
  - attention classes (`eager_attention_forward`, `Qwen3Attention`; any class with an `attention_mask` input other than those below):
    expected pad rows set to 0, the actual compared on every row, pad rows kept in mean|expected|
  - `Qwen3Attention+paged` (Stage 1): output "0" as the attention classes (pad rows set to 0 and kept in mean|expected|, via `q_mask`);
    key / value: pad tokens are dropped (they are never stored)
  - `Qwen3DecoderLayer`, `Qwen3ForCausalLM`: pad rows dropped from the comparison (not in mean|expected|), but must be finite
  - `Qwen3Attention+cache`: no policy (every output row is a valid new token)
  - MLP, RMSNorm, RoPE (both classes): no attention mask, no policy
  - Consistency: the attention outputs ("0" of the three attention classes) follow one rule, as do the layer / model outputs, but the
    two rules differ in whether pad rows count in mean|expected|. With many pad rows the attention rule lowers the mean and so raises
    the ratios (Stage 1: worst paged ratio 7.89e-2 with the pad rows, 5.5e-2 without). The paged key / value rule matches the layer /
    model rule (dropped). Not changed

## Stage 3 output
- First attempt (`73269f7`, decode tiles BN 16 / BK 512 for m <= 32, committed without measurement) reverted (`9ebdcce`). Measured on
  Modal H200 (2026-11-26, same command `modal_server_aiperf` `full`, `sweep --only isl4096-osl16`, `--max-batch-size 1 --num-kv-blocks 2100`,
  step log; two containers, both NVIDIA H200): `final` `0e6a374` ITL 111.23 ms, TTFT 2660.1 ms; `73269f7` ITL **411.47 ms** (3.70x), TTFT
  3098.2 ms. Cause: its m <= 16 instantiations spill, `linear_kernel<16, 16, 512>` STACK 4376 and `gate_up_silu_kernel<16, 16, 512>` STACK
  10376 (`<32, 16, 512>` 0 / 104; `final`'s 32 x 64 x 64: 128 / 32)
- Tiles (only instantiations measured or compiled before; BK 64 everywhere, so the k summation order is that of Stage 0):
  - `linear_kernel` (`with_linear_tiles`, kernels/linear.cuh): m = 1: 1 x 16 x 64 (E4); 2 <= m <= 16: BM = smallest power of two >= m,
    16 x 64; 17 <= m <= 127: 32 x 16 x 64; m >= 128: 128 x 128 x 64 (E5)
  - `gate_up_silu_kernel` (`with_gate_up_tiles`, kernels/mlp.cuh): m = 1: 1 x 16; m = 2: 2 x 16; 3 <= m <= 16: 16 x 16 (4 x 16 and 8 x 16
    spill, STACK 40 / 56); 17 <= m <= 127: 32 x 16; m >= 128: 128 x 128 (all x 64)
  - The 32 x 64 x 64 instantiations are removed
- Resource usage (`cuobjdump -res-usage`, libqwen3_model.so and libqwen3_mlp.so identical), REG / STACK / SHARED:

  | Tiles | `linear_kernel` | `gate_up_silu_kernel` |
  |---|---|---|
  | 1 x 16 x 64 | 220 / 0 / 5120 | 218 / 0 / 5120 |
  | 2 x 16 x 64 | 178 / 0 / 5120 | 178 / 0 / 5376 |
  | 4 x 16 x 64 | 222 / 0 / 5120 | — |
  | 8 x 16 x 64 | 166 / 0 / 4352 | — |
  | 16 x 16 x 64 | 255 / 0 / 5632 | 222 / 0 / 7680 |
  | 32 x 16 x 64 | 212 / 0 / 20480 | 244 / 0 / 18432 |
  | 128 x 128 x 64 | 242 / 0 / 99328 | 255 / **512** / 99368 |

  Known limitation: `gate_up_silu_kernel<128, 128, 64>` keeps 512 bytes of stack per thread (accepted: E5 measured it 2.26x faster than
  the 32 x 64 x 64 kernel on P4K)
- MLP test shapes (batch, seq_len): (1, 1), (2, 1), (1, 3), (2, 2), (1, 7), (2, 5), (4, 6), (3, 33), (2, 70), m = 1, 2, 3, 4, 7, 10, 24,
  99, 140: every instantiation of both kernels
- TOL derivation (CPU replay: fp32 sums of 64-wide k chunks in order, one bf16 rounding per kernel, h rounded to bf16; fp32 reference in
  float64 without intermediate rounding; ratio max |a − e| / (|e| + mean|e|)):
  - `Qwen3MLP` (36 cases): replay vs HF 2.590e-2 (case 9: hidden 64 / inter 128, m 140, position 7083); HF vs fp32 2.499e-2 (same case and
    position); replay vs fp32 9.186e-3 (case 33: 2560 / 9728, m 10, position 18934). replay vs fp32 < 2 x HF vs fp32; TOL stays 2^-5
    (3.125e-2 > 2.590e-2)
  - linear (`nn.Linear` without bias, no module test of its own; sizes 2560→4096, 2560→1024, 4096→2560, 9728→2560, 40→104, m = 1, 2,
    3, 7, 10, 24, 99, 140; 40 cases): replay vs HF 4.973e-3 (2560→4096, m 99, position 231910); HF vs fp32 3.153e-3 (2560→4096, m 99,
    position 370222); replay vs fp32 3.153e-3 (same). The attention / layer / model tests that use it keep their TOL
- Regression (Modal H200, 2026-11-26/27, databases regenerated): MLP **36 / 36** (3.906e-3; Stage 1 16 / 16, 3.906e-3);
  `eager_attention_forward` 15 / 15 (1.953e-2), `Qwen3Attention` 10 / 10 (9.766e-3), `Qwen3DecoderLayer` 15 / 15 (1.250e-1),
  `Qwen3ForCausalLM` 10 / 10 (2.500), `Qwen3Attention+cache` 14 / 14 (6.250e-2), `Qwen3Attention+paged` 26 / 26 (6.250e-2): max errors
  equal to Stage 1. Server D / E / L, all PASS:

  | Model / mode | D | E | L worst |
  |---|---|---|---|
  | 0.6B baseline / kv / paged / full | 0.877 each | 4 / 4, 4 / 4, 4 / 4, 7 / 7 (near ties as before; kv adds prompt 0 at step 26, gap 0.125) | step 26 0.949 / step 16 0.947 / step 5 0.913 / request 4 step 19 1.366 |
  | 4B baseline / kv / paged / full | 0.444 each | 4 / 4, 4 / 4, 4 / 4, 7 / 7 (full: request 4 near tie at step 9, gap 0.125) | step 27 1.207 / step 13 1.069 / step 24 1.031 / request 6 step 30 1.631 |

- `sweep` (Qwen3-4B, `full`, `--max-batch-size 1 --num-kv-blocks 2100`, step log; vLLM from Stage 0; Stage 2 did not rerun the sweep, the
  previous numbers are Stage 1's, whose kernels Stage 2 changed only in `rope_kernel`):

  | Input | Our TTFT (ms) | Our ITL (ms) | TTFT ratio | ITL ratio | Stage 1 TTFT / ITL (ms) |
  |---|---|---|---|---|---|
  | 4096 | 5667.7 | 60.133 | 58.7 | 16.8 | 2706.2 / 115.181 |
  | 8192 | 1773.2 | 63.447 | 10.4 | 17.0 | 5706.1 / 118.645 |
  | 16384 | 3722.5 | 70.364 | 9.9 | 18.3 | 13363.5 / 124.904 |
  | 32768 | 8157.0 | 85.783 | 8.0 | 20.5 | 27495.0 / 138.596 |

  Prefill forwards 5602.1 / 1723.3 / 3644.0 / 8021.3 ms. The 4096 prefill is the first request of the container (no warm-up in `sweep`)
  and is about 4.5 s slower than its share of the 8192 one; not investigated (the 128K warm-up prefill is only 0.6 s slower than the measured
  ones). Decode fit over the 56 decode steps (contexts 4097-32782): **56.19 ms + 0.869 µs per context token** (Stage 1: 111.45 ms + 0.8165 µs)
- Weekly 128K before the merge with Stage 2 (no YaRN; replaced by the run after the merge below): TTFT 50297.1 ms, ITL 165.142 ms
- AIPerf W1-W6 (Qwen3-4B, week_07 Stage 5 configuration: ours `full --max-batch-size 32 --num-kv-blocks 6400 --log-steps`, vLLM 0.32.0
  `--max-model-len 4096 --no-enable-prefix-caching`; W6 rerun after the merge, see below; every run exit 0; every configuration had warm-up requests, max(4, concurrency), 4 for W6):

  | Workload | Configuration | Our TTFT (ms) | vLLM TTFT (ms) | TTFT ratio | Our ITL (ms) | vLLM ITL (ms) | ITL ratio | Output tok/s ours / vLLM |
  |---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 186.0 | 12.3 | 15.2 | 57.25 | 3.368 | 17.0 | 17.2 / 289.7 |
  | W1 | isl512 | 228.3 | 15.2 | 15.0 | 57.52 | 3.408 | 16.9 | 17.0 / 284.2 |
  | W1 | isl2048 | 510.8 | 37.5 | 13.6 | 59.09 | 3.468 | 17.0 | 16.0 / 266.8 |
  | W2 | c1 | 227.2 | 15.2 | 14.9 | 57.15 | 3.382 | 16.9 | 17.1 / 286.6 |
  | W2 | c4 | 528.1 | 34.1 | 15.5 | 44.11 | 3.488 | 12.6 | 83.5 / 1068.9 |
  | W2 | c8 | 734.3 | 66.4 | 11.1 | 47.44 | 3.616 | 13.1 | 151.2 / 1938.5 |
  | W2 | c16 | 1779.2 | 100.2 | 17.8 | 63.45 | 3.946 | 16.1 | 208.0 / 3389.9 |
  | W2 | c32 | 3423.0 | 172.7 | 19.8 | 66.58 | 4.760 | 14.0 | 344.6 / 5244.8 |
  | W3 | isl2048-osl32 | 3165.1 | 193.2 | 16.4 | 59.48 | 5.554 | 10.7 | 51.0 / 692.8 |
  | W3 | isl128-osl512 | 370.1 | 69.7 | 5.3 | 45.39 | 3.560 | 12.7 | 173.7 / 2158.5 |
  | W4 | osl256-std128 | 447.0 | 39.4 | 11.3 | 50.58 | 3.877 | 13.0 | 137.5 / 1790.7 |
  | W5 | isl1024-osl256-c32 | 6544.3 | 301.0 | 21.7 | 71.94 | 5.415 | 13.3 | 328.9 / 4855.4 |

  Part 0 (10x) is not met: ITL is 10.7-17.0x on W1-W5, TTFT 11.1-21.7x except W3 isl128-osl512 (5.3x)
- Merge of `final` (Stage 2, YaRN, PR #34) into this branch (`22c4ff5`, merge commit): conflicts only in PROGRESS.md (stage table; Stage 2
  output kept before Stage 3 output) and benchmark/weekly_report.md (final's rows, then this stage's); no code conflict, kernels unchanged
- After the merge (Modal H200, 2026-11-27, databases regenerated):
  - Module tests: MLP 36 / 36 (3.906e-3), RMSNorm 22 / 22 (6.250e-2), `Qwen3RotaryEmbedding` 8 / 8 and `+yarn` 6 / 6 (3.125e-2),
    `eager_attention_forward` 15 / 15 (1.953e-2), `Qwen3Attention` 10 / 10 (9.766e-3), `Qwen3DecoderLayer` 15 / 15 (1.250e-1),
    `Qwen3ForCausalLM` 10 / 10 (2.500), `+cache` 14 / 14 (6.250e-2), `+paged` 26 / 26 (6.250e-2): all pass
  - D / E / L, all PASS:

    | Model / mode | D | E (near ties: gap) | L worst | Peak memory |
    |---|---|---|---|---|
    | 0.6B baseline / kv / paged / full | 0.877 | 4 / 4, 4 / 4, 4 / 4, 7 / 7 (gaps 0-0.125) | 0.949 / 0.947 / 0.913 / 1.366 | 1.56 / 1.51 / 1.95 / 1.95 GiB |
    | 4B baseline / kv / paged / full | 0.444 | 4 / 4, 4 / 4, 4 / 4 identical; full 7 / 7 (requests 4, 6: 0.125, 0.375) | 1.207 / 1.069 / 1.031 / 1.631 | 7.72 / 7.66 / 8.22 / 8.22 GiB |
    | 0.6B YaRN baseline / kv / paged / full | 0.796 | 4 / 4, 4 / 4, 4 / 4, 7 / 7 (gaps 0-0.125) | 1.102 / 1.085 / 1.066 / 1.249 | same |
    | 4B YaRN baseline / kv / paged / full | 0.603 | 4 / 4, 4 / 4, 4 / 4 identical; full 7 / 7 (requests 4, 5: 0.125, 0.25) | 1.521 / 1.192 / 1.155 / 1.233 | same |

  - 40K (`modal_long_context --test long`, YaRN): L PASS (last prompt position 0.262, worst decode step 15 1.311; Stage 2: worst 1.645);
    E first failed: divergence at decode step 7, HF top1 − top2 gap exactly 0.5000, not below `NEAR_TIE = 0.5`; HF "... text above is
    **violet-anchor-73**", ours "... text is **violet-anchor-73**." (Stage 2: identical to HF); both contain the needle. Step 7, top 2
    (' above' 3403 / ' is' 374): HF bf16 generate 36.75 / 36.25 (gap 0.5000), HF bf16 single forward 36.75 / 36.50 (gap 0.25), HF fp32
    37.3000 / 37.1526 (gap 0.1474, picks ' above'), ours 37.0 / 37.0 (exact tie, argmax takes the lower id ' is'); max|ours − fp32|
    0.4322 against 0.8746 for HF bf16, L ratio 0.494. After the near-tie boundary decision below: **E PASS (near tie)**, L unchanged
  - Needle 131072 (ours, full, YaRN): "The secret passphrase is **violet-anchor-73**.", ids identical to Stage 2 and to vLLM: PASS
  - Weekly 128K with YaRN (`long128k`, 1 warm-up + 3 measured, 380 s): 0 errors; TTFT **50502.7 ms** (p50 50499.0, max 50566.1), ITL
    **165.659 ms** (p50 165.451, max 166.211); 4.8x / 20.8x of vLLM (Stage 2: 124478.4 / 217.860 ms, 11.7x / 27.3x). Prefill forwards
    49.92-49.95 s (warm-up 50.40 s); 1020 decode steps average 165.42 ms. Row in `benchmark/weekly_report.md` (replaces the no-YaRN row)
  - W6 at equal rates on both servers (64 requests per rate, 4 warm-up). Rates chosen below our W2 c32 throughput of 2.694 req/s (the
    saturation with `--max-batch-size 32`; week_07's 0.1-0.4 req/s came from the old saturation near 0.29 req/s): 0.5, 1.0, 1.5, 2.0 req/s.
    Achieved / offered shows that 2.0 is **not** sustained (achieved 1.625, TTFT p99 2480 ms: queueing; decode steps of a Poisson-fed batch
    are slower per request than W2's full batches); 0.5-1.5 are (TTFT p99 at most 596 ms; achieved below offered also for vLLM, from the
    64-request Poisson tail)

    | Rate (req/s) | Our TTFT (ms) | vLLM TTFT (ms) | TTFT ratio | Our ITL (ms) | vLLM ITL (ms) | ITL ratio | Achieved req/s ours / vLLM |
    |---|---|---|---|---|---|---|---|
    | 0.5 | 262.6 (p99 466.0) | 22.0 | 11.9 | 51.91 | 3.404 | 15.3 | 0.473 / 0.492 |
    | 1.0 | 291.5 (p99 530.3) | 22.2 | 13.1 | 61.29 | 3.446 | 17.8 | 0.909 / 0.981 |
    | 1.5 | 316.8 (p99 596.0) | 23.8 | 13.3 | 79.79 | 3.473 | 23.0 | 1.285 / 1.466 |
    | 2.0 (not sustained) | 499.7 (p99 2480.5) | 24.4 | 20.5 | 88.09 | 3.515 | 25.1 | 1.625 / 1.947 |

  - The 40 `nn.Linear` cases of the TOL derivation are a one-off analysis script (not committed, as CLAUDE.md requires for analysis
    scripts); there is no `linear` module test
  - W1-W6 had warm-up requests (AIPerf `--warmup-request-count` max(4, concurrency); server logs: W1 isl128 36 prefilled sequences for 32
    measured, W2 c32 160 for 128), so their TTFT averages do not contain a cold first request
- Stage 3 work (C4, C5) is done with the measured tiles; the remaining gap: decode linear kernels (batch-1 decode step 56 ms against
  vLLM's 3.4 ms) and decode attention (C7, Stage 4)

## Stage 3b output
- Diagnostic (2026-11-27, Modal H200, uncommitted harness): the reference CUDA Tile examples in `docs/cutile/` are
  `nvidia-samples/tileMatmul.cu` (`matmul_naive`, `matmul`), `nvidia-samples/tileBmm.cu` (`persistent_bmm_kernel`), `examples/attention.cpp`
  (`flash_attention_forward_kernel`); the course notebook has only a 2 x 4 `ct::mma` demo. The reference `matmul` (32 x 64 x 64, unmasked
  loads, `assume_divisible(M, N, K, 16)`, latency hints) was 3.3-4.3x faster than our prefill `linear_kernel<128, 128, 64>` and compiled to
  TMA (`UTMALDG` / `UTMASTG`, mbarrier pipeline), ours to per-thread `LDG` + `STS` + `BAR.SYNC`. Variants of our kernel showed that the
  divisibility of the dimensions, not the unmasked loads, enables TMA: masked loads with `assume_divisible(n, 16)` and `assume_divisible(k, 16)`
  (the row strides are then 16-byte multiples) compile to TMA and were the fastest variant (all unmasked + padded m: same speed in prefill,
  slower in decode). User decision: variant C (masked loads, assume_divisible), no padding of m, no latency hints
- Change: `linear_kernel` and `gate_up_silu_kernel` take a template flag `ALIGN16`; with it, `n` and `k` (`inter`, `hidden`) pass through
  `ct::assume_divisible(..., 16_ic)` (`docs/cutile/official/api-reference/assumptions.md`); loads and stores stay masked, tiles and W layout as
  in Stage 3. `with_align16(n, k, launch)` (kernels/linear.cuh) launches the ALIGN16 instantiation when `n % 16 == 0 && k % 16 == 0` and the
  Stage 3 one otherwise. Every Qwen3-0.6B / 4B projection and lm_head (vocab 151936) is aligned
- Paths taken by the module tests: ALIGN16 for MLP (64, 128) and (2560, 9728), and every projection of the Qwen3-4B / 0.6B configurations
  (attention, +cache, +paged, decoder layer, model layers); Stage 3 path for MLP (40, 104) and (136, 328), every projection of the small
  configuration (hidden 200, q 256, kv 128, inter 328) and the model test's lm_head (vocab 1000)
- Resource usage and SASS (`cuobjdump -res-usage` / `-sass`, libqwen3_model.so and libqwen3_mlp.so identical; SASS counts are static
  instruction counts):

  | Instantiation | ALIGN16 = false (Stage 3) REG / STACK / SHARED, SASS | ALIGN16 = true REG / STACK / SHARED, SASS |
  |---|---|---|
  | `linear_kernel<1, 16, 64>` | 220 / 0 / 5120, LDG, no tensor | 255 / 0 / 9336, UTMALDG 2, UTMASTG 1, no tensor |
  | `linear_kernel<2, 16, 64>` | 178 / 0 / 5120, LDG, no tensor | 255 / 0 / 9368, UTMALDG, no tensor |
  | `linear_kernel<4, 16, 64>` | 222 / 0 / 5120, LDG, no tensor | 255 / 0 / 9432, UTMALDG, no tensor |
  | `linear_kernel<8, 16, 64>` | 166 / 0 / 4352, LDG, no tensor | 255 / 0 / 10576, UTMALDG, no tensor |
  | `linear_kernel<16, 16, 64>` | 255 / 0 / 5632, LDG, no tensor | 255 / 0 / 11840, UTMALDG, no tensor |
  | `linear_kernel<32, 16, 64>` | 212 / 0 / 20480, LDG, HMMA | 255 / 0 / 55560, UTMALDG, HMMA |
  | `linear_kernel<128, 128, 64>` | 242 / 0 / 99328, LDG, HGMMA | 255 / 0 / 197784, UTMALDG, HGMMA |
  | `gate_up_silu_kernel<1, 16, 64>` | 218 / 0 / 5120, LDG, no tensor | 255 / 0 / 10360, UTMALDG 3, no tensor |
  | `gate_up_silu_kernel<2, 16, 64>` | 178 / 0 / 5376, LDG, no tensor | 255 / 0 / 10392, UTMALDG, no tensor |
  | `gate_up_silu_kernel<16, 16, 64>` | 222 / 0 / 7680, LDG, no tensor | 255 / 0 / 13928, UTMALDG, no tensor |
  | `gate_up_silu_kernel<32, 16, 64>` | 244 / 0 / 18432, LDG, HMMA | 255 / 0 / 55592, UTMALDG, HMMA |
  | `gate_up_silu_kernel<128, 128, 64>` | 255 / **512** / 99368, LDG, HGMMA | 255 / **512** / 181376, UTMALDG, HGMMA |

  Every ALIGN16 instantiation uses TMA; STACK 0 except `gate_up_silu_kernel<128, 128, 64>` (512, as in Stage 3). Instantiations with
  BM <= 16 emit no tensor instructions in either path
- Benchmark (uncommitted harness, Modal H200, warmed up, CUDA events, 8 rotating copies of W; outputs bitwise equal across all kernels), µs:

  | (m, n, k) | Stage 3 | Stage 3b | speedup | reference `matmul` |
  |---|---|---|---|---|
  | (4096, 4096, 2560) | 1983.5 | **122.9** (699 TFLOP/s) | 16.1x | 596.6 |
  | (4096, 2560, 9728) | 5710.2 | **275.7** (740 TFLOP/s) | 20.7x | 1300.7 |
  | (1, 4096, 2560) | 110.2 | **76.3** (275 GB/s) | 1.44x | n/a (M % 32) |
  | (1, 1024, 2560) | 98.4 | **39.2** (134 GB/s) | 2.51x | n/a |
  | (1, 2560, 9728) | 404.3 | **272.9** (183 GB/s) | 1.48x | n/a |

- Correctness (Modal H200, 2026-11-28, databases regenerated): every module test passes with the max errors of Stage 3 (MLP 36 / 36
  3.906e-3, RMSNorm 22 / 22, RoPE 8 / 8 and +yarn 6 / 6, `eager_attention_forward` 15 / 15, `Qwen3Attention` 10 / 10, `Qwen3DecoderLayer`
  15 / 15, `Qwen3ForCausalLM` 10 / 10, +cache 14 / 14, +paged 26 / 26). D / E / L in the four modes on both models, with and without
  `--rope-scaling`: every number equal to Stage 3 (D 0.877 / 0.444 / 0.796 / 0.603; L worst 0.949 / 0.947 / 0.913 / 1.366, 1.207 / 1.069 /
  1.031 / 1.631, YaRN 1.102 / 1.085 / 1.066 / 1.249, 1.521 / 1.192 / 1.155 / 1.233; the same near ties). 40K: L worst step 15 1.311 (same),
  E PASS (near tie at step 7; HF bf16 generate gap 0.25 this run, 0.5 in Stage 3: HF's own run-to-run variation); needle PASS. The
  summation order is unchanged (k chunks of 64 in order), so no TOL derivation (ratios unchanged)
- `sweep` (`--rope-scaling` this time; vLLM from Stage 0):

  | Input | Our TTFT (ms) | Our ITL (ms) | TTFT ratio | ITL ratio | Stage 3 TTFT / ITL (ms, no YaRN) |
  |---|---|---|---|---|---|
  | 4096 | 256.1 | 41.473 | 2.7 | 11.6 | 5667.7 / 60.133 |
  | 8192 | 487.0 | 44.924 | 2.9 | 12.1 | 1773.2 / 63.447 |
  | 16384 | 1130.2 | 51.760 | 3.0 | 13.5 | 3722.5 / 70.364 |
  | 32768 | 2901.0 | 65.494 | 2.9 | 15.6 | 8157.0 / 85.783 |

  Prefill forwards 199.2 / 451.2 / 1066.8 / 2769.3 ms (Stage 3: 5602.1 / 1723.3 / 3644.0 / 8021.3; the 4096 first-request delay of Stage 3
  is gone). Decode fit (56 steps, contexts 4097-32782): **37.88 ms + 0.838 µs per context token** (Stage 3: 56.19 ms + 0.869 µs)
- Weekly 128K with YaRN (`long128k`, 1 warm-up + 3 measured, 280 s): 0 errors; TTFT **29631.8 ms** (p50 29590.6, max 29757.3), ITL
  **148.274 ms** (p50 148.260, max 148.384); 2.8x / 18.6x of vLLM (Stage 3: 50502.7 / 165.659 ms, 4.8x / 20.8x). Prefill forwards
  28.89-29.00 s (warm-up 29.13 s); 1020 decode steps average 147.9 ms. Row in `benchmark/weekly_report.md`
- AIPerf W1-W6 (Qwen3-4B, `full --max-batch-size 32 --num-kv-blocks 6400`, plain RoPE as in Stage 3; W6 at the Stage 3 rates 0.5-2.0 req/s;
  vLLM numbers from Stage 3; every run exit 0, warm-up as in Stage 3):

  | Workload | Configuration | Our TTFT (ms) | vLLM TTFT | TTFT ratio | Our ITL (ms) | vLLM ITL | ITL ratio | Output tok/s ours / vLLM (W6: req/s) | Stage 3 TTFT / ITL (ms) |
  |---|---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 22.2 | 12.3 | 1.8 | 38.41 | 3.368 | 11.4 | 26.1 / 289.7 | 186.0 / 57.25 |
  | W1 | isl512 | 36.0 | 15.2 | 2.4 | 38.65 | 3.408 | 11.3 | 25.9 / 284.2 | 228.3 / 57.52 |
  | W1 | isl2048 | 98.9 | 37.5 | 2.6 | 39.96 | 3.468 | 11.5 | 24.7 / 266.8 | 510.8 / 59.09 |
  | W2 | c1 | 36.7 | 15.2 | 2.4 | 39.14 | 3.382 | 11.6 | 25.6 / 286.6 | 227.2 / 57.15 |
  | W2 | c4 | 118.8 | 34.1 | 3.5 | 36.95 | 3.488 | 10.6 | 106.3 / 1068.9 | 528.1 / 44.11 |
  | W2 | c8 | 170.7 | 66.4 | 2.6 | 47.53 | 3.616 | 13.1 | 164.9 / 1938.5 | 734.3 / 47.44 |
  | W2 | c16 | 345.0 | 100.2 | 3.4 | 65.24 | 3.946 | 16.5 | 237.2 / 3389.9 | 1779.2 / 63.45 |
  | W2 | c32 | 690.4 | 172.7 | 4.0 | 24.56 | 4.760 | 5.2 | 1073.9 / 5244.8 | 3423.0 / 66.58 |
  | W3 | isl2048-osl32 | 640.9 | 193.2 | 3.3 | 51.57 | 5.554 | 9.3 | 114.2 / 692.8 | 3165.1 / 59.48 |
  | W3 | isl128-osl512 | 98.7 | 69.7 | 1.4 | 46.72 | 3.560 | 13.1 | 170.8 / 2158.5 | 370.1 / 45.39 |
  | W4 | osl256-std128 | 105.7 | 39.4 | 2.7 | 47.55 | 3.877 | 12.3 | 151.5 / 1790.7 | 447.0 / 50.58 |
  | W5 | isl1024-osl256-c32 | 1339.9 | 301.0 | 4.5 | 29.06 | 5.415 | 5.4 | 935.3 / 4855.4 | 6544.3 / 71.94 |
  | W6 | 0.5 req/s | 55.1 (p99 92.1) | 22.0 | 2.5 | 40.74 | 3.404 | 12.0 | 0.479 / 0.492 | 262.6 / 51.91 |
  | W6 | 1.0 req/s | 57.2 (p99 105.9) | 22.2 | 2.6 | 44.65 | 3.446 | 13.0 | 0.918 / 0.981 | 291.5 / 61.29 |
  | W6 | 1.5 req/s | 61.3 (p99 108.9) | 23.8 | 2.6 | 47.70 | 3.473 | 13.7 | 1.302 / 1.466 | 316.8 / 79.79 |
  | W6 | 2.0 req/s | 65.4 (p99 127.0) | 24.4 | 2.7 | 53.40 | 3.515 | 15.2 | 1.625 / 1.947 | 499.7 / 88.09 |

  TTFT is now within 10x of vLLM on every workload (1.4-4.5x); ITL is not (5.2-16.5x). W6 2.0 req/s is still not sustained (achieved 1.625).
- Decode step time by batch size (step log, W2, median): 1: 38.7 ms, 4: 36.6, 8: 46.9, 16: 64.4, **32: 23.6** (Stage 3: 57.0 / 43.0 /
  45.2 / 61.9 / 65.0). Steps of 32 sequences are faster than steps of 1-16: the BM 32 and 128 tiles use tensor instructions (HMMA /
  HGMMA), the BM 1-16 tiles none (SASS above), so the decode tiles for m < 32 compute without tensor cores. Not changed in this stage
  (tile values are fixed for Stage 3b); an open item

## Stage 3c output
- Benchmark first (2026-11-29, Modal H200, uncommitted harness, ALIGN16, CUDA events over 1000 launches after warm-up, 8 rotating
  weight copies), µs, current tile → 32 x 16 x 64:

  | m | linear (4096, 2560) | linear (1024, 2560) | linear (2560, 9728) | gate_up (inter 9728, hidden 2560) |
  |---|---|---|---|---|
  | 1 | 1 x 16: 76.25 → **23.43** (3.25x) | 39.61 → **10.89** (3.64x) | 273.14 → **64.34** (4.25x) | 1 x 16: 315.21 → **68.07** (4.63x) |
  | 2 | 2 x 16: 52.49 → **22.34** (2.35x) | 28.10 → **10.87** (2.59x) | 180.28 → **63.05** (2.86x) | 2 x 16: 201.34 → **65.85** (3.06x) |
  | 4 | 4 x 16: 58.86 → **23.84** (2.47x) | 30.95 → **10.87** (2.85x) | 200.62 → **63.24** (3.17x) | 16 x 16: 382.26 → **67.51** (5.66x) |
  | 8 | 8 x 16: 86.59 → **20.41** (4.24x) | 48.33 → **10.87** (4.44x) | 311.70 → **59.78** (5.21x) | 16 x 16: 382.37 → **63.82** (5.99x) |
  | 16 | 16 x 16: 131.87 → **20.21** (6.53x) | 67.14 → **10.86** (6.18x) | 478.88 → **59.65** (8.03x) | 16 x 16: 382.54 → **63.91** (5.99x) |
  | 32 | 32 x 16: 20.17 → 20.16 (1.00x) | 10.87 → 10.88 | 59.65 → 59.66 | 32 x 16: 64.00 → 64.02 |

  32 x 16 x 64 is faster or equal for every m <= 32 (max |difference| of the outputs: 0-4 in linear, 1 bf16 ulp (256 at ~3e4) in
  gate_up), so step 2 applies
- Change: on the ALIGN16 path `with_linear_tiles<true>` and `with_gate_up_tiles<true>` choose 32 x 16 x 64 for m <= 127 and 128 x 128 x 64
  for m >= 128 (the tile choice now takes the path as a template parameter; `with_align16` is called first). The unaligned path keeps the
  Stage 3 tiles (only the ALIGN16 path was in scope). Removed: the ALIGN16 instantiations with BM 1, 2, 4, 8, 16 of both kernels
- Remaining instantiations (libqwen3_model.so = libqwen3_mlp.so), REG / STACK / SHARED, SASS:

  | Instantiation | ALIGN16 = true | ALIGN16 = false (unaligned test sizes only) |
  |---|---|---|
  | `linear_kernel<32, 16, 64>` | 255 / 0 / 55560, UTMALDG, HMMA | 212 / 0 / 20480, LDG, HMMA |
  | `linear_kernel<128, 128, 64>` | 255 / 0 / 197784, UTMALDG, HGMMA | 242 / 0 / 99328, LDG, HGMMA |
  | `linear_kernel<1 / 2 / 4 / 8 / 16, 16, 64>` | — (removed) | 220 / 178 / 222 / 166 / 255, STACK 0, LDG, no tensor |
  | `gate_up_silu_kernel<32, 16, 64>` | 255 / 0 / 55592, UTMALDG, HMMA | 244 / 0 / 18432, LDG, HMMA |
  | `gate_up_silu_kernel<128, 128, 64>` | 255 / **512** / 181376, UTMALDG, HGMMA | 255 / **512** / 99368, LDG, HGMMA |
  | `gate_up_silu_kernel<1 / 2 / 16, 16, 64>` | — (removed) | 218 / 178 / 222, STACK 0, LDG, no tensor |

- Paths of the module tests: ALIGN16 32 x 16 for m <= 127 and 128 x 128 for m = 140 for MLP (64, 128) and (2560, 9728) and every
  Qwen3-4B / 0.6B projection; Stage 3 tiles for MLP (40, 104), (136, 328), the hidden-200 configuration and the model test's lm_head
  (vocab 1000). MLP test shapes unchanged (comment updated): they still reach every remaining instantiation
- Correctness (Modal H200, 2026-11-29, databases regenerated): every module test passes with the max errors of Stage 3b (MLP 36 / 36
  3.906e-3, RMSNorm 22 / 22, RoPE 8 / 8 and +yarn 6 / 6, `eager_attention_forward` 15 / 15, `Qwen3Attention` 10 / 10, `Qwen3DecoderLayer`
  15 / 15, `Qwen3ForCausalLM` 10 / 10, +cache 14 / 14, +paged 26 / 26). D / E / L, all PASS; D unchanged; changes against Stage 3b:

  | Model / mode | E (same / near ties, gaps) | L worst (Stage 3b) |
  |---|---|---|
  | 0.6B baseline / kv / paged / full | 3, 3, 3, 3 same; near ties 0-0.125 | 0.949 (0.949) / 0.949 (0.947) / 0.906 (0.913) / 1.233 (1.366) |
  | 4B baseline / kv / paged / full | 4, 4, 3 same (paged prompt 1 near tie, gap 0), 5 same (gaps 0.125, 0.375) | 1.207 (1.207) / 1.207 (1.069) / 1.079 (1.031) / 1.495 (1.631) |
  | 0.6B YaRN baseline / kv / paged / full | 1, 1, 2, 3 same; gaps 0-0.125 | 1.102 (1.102) / 1.102 (1.085) / 1.055 (1.066) / 1.168 (1.249) |
  | 4B YaRN baseline / kv / paged / full | 4, 4, 4, 5 same (gaps 0.125, 0.25) | 1.521 (1.521) / 1.521 (1.192) / 1.218 (1.155) / 1.378 (1.233) |

  The decode steps of kv / paged / full now give the same L worst values as in Stage 1 / 2 (kv = baseline again, 4B paged 1.079, full
  1.495, YaRN 0.6B full 1.168, 4B paged 1.218, 4B full 1.378): the decode projections run the same 32-row HMMA tiles as the Stage 1 / 2
  32 x 64 tiles. 40K: L worst step 16 1.645 (Stage 2: 1.645; Stage 3 / 3b: step 15 1.311), **E identical to HF** (no divergence); needle PASS
- TOL derivation (CPU replay as in Stage 3: fp32 sums of 64-wide k chunks in order, one bf16 rounding per kernel; the replay does not
  depend on the tile shape): `Qwen3MLP` replay vs HF 2.590e-2 (case 9, m 140, position 7083), HF vs fp32 2.499e-2 (same), replay vs fp32
  9.186e-3 (case 33, m 10, position 18934): identical to Stage 3, TOL stays 2^-5. The one-off linear cases (not a module test) gave replay
  vs HF 4.311e-3 (2560→4096, m 140, position 23556; Stage 3: 4.973e-3, m 99), HF vs fp32 and replay vs fp32 3.153e-3 (unchanged): the
  replay is the same computation, so the change is in HF's CPU bf16 reference between the two runs
- `sweep` (`--rope-scaling`; vLLM from Stage 0):

  | Input | Our TTFT (ms) | Our ITL (ms) | TTFT ratio | ITL ratio | Stage 3b TTFT / ITL (ms) |
  |---|---|---|---|---|---|
  | 4096 | 249.7 | 15.700 | 2.6 | 4.4 | 256.1 / 41.473 |
  | 8192 | 442.5 | 19.163 | 2.6 | 5.1 | 487.0 / 44.924 |
  | 16384 | 1087.4 | 26.051 | 2.9 | 6.8 | 1130.2 / 51.760 |
  | 32768 | 2852.3 | 39.916 | 2.8 | 9.5 | 2901.0 / 65.494 |

  Prefill forwards 194.6 / 407.6 / 1024.5 / 2734.5 ms. Decode fit (56 steps, contexts 4097-32782): **12.14 ms + 0.839 µs per context
  token** (Stage 3b: 37.88 ms + 0.838 µs): the constant part fell by 25.7 ms, the per-token part (decode attention, C7) is unchanged
- Weekly 128K with YaRN (`long128k`, 1 warm-up + 3 measured, 250 s): 0 errors; TTFT **29587.7 ms** (p50 29600.8, max 29628.4), ITL
  **121.024 ms** (p50 121.016, max 121.199); 2.8x / 15.2x of vLLM (Stage 3b: 29631.8 / 148.274 ms). 1020 decode steps average 120.8 ms,
  of which the fit's per-token part is 110 ms: decode attention (C7, Stage 4) is now the dominant cost
- AIPerf W1-W6 (as in Stage 3b; vLLM from Stage 3; every run exit 0):

  | Workload | Configuration | Our TTFT (ms) | vLLM TTFT | TTFT ratio | Our ITL (ms) | vLLM ITL | ITL ratio | Output tok/s ours / vLLM (W6: req/s) | Stage 3b TTFT / ITL (ms) |
  |---|---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 19.5 | 12.3 | 1.6 | 12.47 | 3.368 | 3.7 | 79.7 / 289.7 | 22.2 / 38.41 |
  | W1 | isl512 | 33.0 | 15.2 | 2.2 | 12.83 | 3.408 | 3.8 | 76.9 / 284.2 | 36.0 / 38.65 |
  | W1 | isl2048 | 94.6 | 37.5 | 2.5 | 14.15 | 3.468 | 4.1 | 67.6 / 266.8 | 98.9 / 39.96 |
  | W2 | c1 | 34.2 | 15.2 | 2.2 | 13.00 | 3.382 | 3.8 | 75.8 / 286.6 | 36.7 / 39.14 |
  | W2 | c4 | 88.3 | 34.1 | 2.6 | 13.45 | 3.488 | 3.9 | 284.6 / 1068.9 | 118.8 / 36.95 |
  | W2 | c8 | 157.4 | 66.4 | 2.4 | 15.59 | 3.616 | 4.3 | 477.9 / 1938.5 | 170.7 / 47.53 |
  | W2 | c16 | 334.1 | 100.2 | 3.3 | 19.87 | 3.946 | 5.0 | 714.5 / 3389.9 | 345.0 / 65.24 |
  | W2 | c32 | 529.7 | 172.7 | 3.1 | 25.67 | 4.760 | 5.4 | 1078.8 / 5244.8 | 690.4 / 24.56 |
  | W3 | isl2048-osl32 | 638.3 | 193.2 | 3.3 | 19.93 | 5.554 | 3.6 | 203.1 / 692.8 | 640.9 / 51.57 |
  | W3 | isl128-osl512 | 70.0 | 69.7 | 1.0 | 15.32 | 3.560 | 4.3 | 518.4 / 2158.5 | 98.7 / 46.72 |
  | W4 | osl256-std128 | 75.2 | 39.4 | 1.9 | 16.15 | 3.877 | 4.2 | 441.1 / 1790.7 | 105.7 / 47.55 |
  | W5 | isl1024-osl256-c32 | 1180.8 | 301.0 | 3.9 | 28.90 | 5.415 | 5.3 | 957.3 / 4855.4 | 1339.9 / 29.06 |
  | W6 | 0.5 req/s | 39.4 (p99 47.6) | 22.0 | 1.8 | 13.36 | 3.404 | 3.9 | 0.487 / 0.492 | 55.1 / 40.74 |
  | W6 | 1.0 req/s | 38.3 (p99 51.3) | 22.2 | 1.7 | 13.96 | 3.446 | 4.1 | 0.962 / 0.981 | 57.2 / 44.65 |
  | W6 | 1.5 req/s | 40.9 (p99 61.6) | 23.8 | 1.7 | 15.00 | 3.473 | 4.3 | 1.423 / 1.466 | 61.3 / 47.70 |
  | W6 | 2.0 req/s | 42.0 (p99 63.6) | 24.4 | 1.7 | 15.71 | 3.515 | 4.5 | 1.873 / 1.947 | 65.4 / 53.40 |

  Every W1-W6 configuration is within 10x of vLLM in TTFT (1.0-3.9x) and ITL (3.6-5.4x); W6 2.0 req/s is now sustained (1.873 achieved,
  p99 TTFT 63.6 ms). The weekly 128K ITL (15.2x) is still above 10x
- Decode step time by batch size (median over the W1-W6 step logs): 1: 12.7 ms, 2: 12.8, 4: 13.2, 8: 15.0, 16: 18.9, 24: 25.9, 32: 26.4
  (Stage 3b: 38.6 / 27.3 / 36.4 / 46.6 / 64.4 / — / 26.9); the step time now grows with the batch

## Important decisions
- Stage 0: the copied `README.md` (week_07's) is left unchanged until the documentation stage (as week_07 did with week_04_05's README); it
  still describes week_07 (H100, `week7-hf-cache`, `benchmark/aiperf_results.md`)
- Stage 0 (user decision): YaRN factor 4.0625 instead of 4.0 for the weekly measurement, so that the 131072 + 256 positions lie inside the
  YaRN table (32768 × 4.0625 = 133120); the factor is not in the professor's assignment, 4.0 was the Qwen3 model-card value
- Stage 0: the 128K workload is a new entry of the existing `aiperf_common.WORKLOADS`, run by the existing AIPerf scripts (no new script)
- Stage 3 (user decision): a generation divergence whose HF top1 − top2 gap is exactly `NEAR_TIE` is a near tie: `compare_generation` accepts `gap <= NEAR_TIE` (was `<`), NEAR_TIE stays 0.5, messages say "at most 0.5", CLAUDE.md rule "below or equal to"; evidence (40K step 7) in the `NEAR_TIE` comment of `server/test_inputs.py` and in the Stage 3 output. Other tests not rerun (the change only accepts more cases); README.md (week_07's, unchanged until the documentation stage) still says "below"
- Stage 3c: on the ALIGN16 path, 32 x 16 x 64 for every m <= 127 in both kernels (benchmark: faster or equal at every m <= 32); the BM 1-16 ALIGN16 instantiations removed; the unaligned path keeps the Stage 3 tiles
- Stage 3b (user decision): variant C — masked loads with `assume_divisible(n, 16)` / `assume_divisible(k, 16)` under a template flag `ALIGN16`, chosen by `with_align16` when `n % 16 == 0 && k % 16 == 0`, Stage 3 kernel otherwise; no padding of m, no latency hints, tiles and W layout unchanged
- Stage 3 (user decision): linear and gate_up_silu tiles only from configurations already measured or compiled (E4, E5, Stage 3 res-usage); `gate_up_silu_kernel<128, 128, 64>` accepted with STACK 512

## Open items
- Our server's 128K TTFT is 11.7x and ITL 27.2x of vLLM after Stage 1 (Stage 0: no first token within 1 hour); the remaining causes
  are in `benchmark/slowdown_analysis.md` (C4, C5, C7)
- Stage 3c: W1-W6 are within 10x of vLLM (TTFT 1.0-3.9x, ITL 3.6-5.4x); the weekly 128K ITL is 15.2x (decode attention, C7: about 110 of the 121 ms of a step at 131K context)
