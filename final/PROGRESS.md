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
| 1 | final-stage-1-attention | Attention kernel fix (C1, C2) |  | In progress |
| 2 |  | YaRN and long-context correctness |  | Not started |
| 3 |  | Linear kernels (C4, C5) |  | Not started |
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
- TOL derivation (CPU replay with p rounded to bf16 before PV, online over the 64-slot blocks; analysis script not
  committed): replay vs HF 2^-4.19 (case 6, row 1, token 59, column 2100), HF vs fp32 2^-4.26 (case 6, row 1, token 42,
  column 492), replay vs fp32 2^-4.56 (case 13, row 1, position 3, column 1562; below 2 x HF vs fp32); TOL = 2^-3 unchanged
- `server/test_http.py` takes the pool size (`modal_jobs/modal_http.py` passes `--num-kv-blocks`): a request that needs more
  blocks than the whole pool must get HTTP 400; the others are checked as before
- Earlier attempts were blocked by the Modal spend limit; the runs below are from 2026-11-11 (Modal H200), all databases regenerated
  in the container, no source change after commit `ae80559`
- Build and resource usage (`cuobjdump --dump-resource-usage` of `libqwen3_paged_attention.so` / `libqwen3_model.so`):
  `paged_attention_kernel<128>` REG 168, **STACK 0** (Stage 0: 6336 B), SHARED 66752 B; `<64>` REG 168, STACK 0. `attention_kernel` and
  `kv_attention_kernel` (unchanged) still have STACK 7000 (`<128>`) / 3448 (`<64>`)
- Module tests: `Qwen3Attention+paged` 26 / 26, max abs error 6.250e-2 (the 14 old cases as in Stage 0, every new case <= 6.250e-2);
  `Qwen3Attention+cache` 14 / 14 (6.250e-2), `eager_attention_forward` 15 / 15 (1.953e-2), `Qwen3Attention` 10 / 10 (9.766e-3),
  `Qwen3ForCausalLM` 10 / 10 (2.500): identical to Stage 0
- Server (D, E, L), paged and full:
  - Qwen3-0.6B paged: D ratio 0.877, E 4 / 4 (prompt 1 near tie), L worst step 4 0.906; full: D 0.877, E 7 / 7 (requests 0, 1, 5, 6 near
    ties), L worst request 0 step 19 1.233 (Stage 0 1.234)
  - Qwen3-4B paged: D ratio 0.444, E 4 / 4 (prompt 1 near tie), L worst step 4 1.079 (Stage 0 step 13 1.240); full: D 0.444, E 7 / 7
    (requests 5, 6 near ties), L worst request 1 step 0 1.495 (Stage 0 request 6 step 30 1.479; limit 2). Peak memory 8.22 GiB as before
- HTTP test H, Qwen3-0.6B: PASS in paged, full, paged with 4 blocks and **paged with 2 blocks** (the 110-token boundary prompt and
  staggered request 6 need 3 blocks and get the expected HTTP 400; this closes the Stage 0 open item)
- TTFT sweep (Qwen3-4B, `full`, same configuration as Stage 0 step 10; vLLM values from Stage 0, vLLM unchanged):

  | Input | Our TTFT (ms) | Our ITL (ms) | TTFT ratio | ITL ratio | Stage 0 TTFT / now | Stage 0 ITL / now |
  |---|---|---|---|---|---|---|
  | 4096 | 2644.9 | 111.821 | 27.4 | 31.2 | 3.3 | 2.4 |
  | 8192 | 5573.4 | 115.194 | 32.8 | 30.9 | 5.5 | 3.7 |
  | 16384 | 12955.2 | 121.977 | 34.5 | 31.7 | 8.6 | 6.1 |
  | 32768 | 26787.8 | 135.823 | 26.3 | 32.4 | 15.6 | 10.0 |

  Prefill forwards 2589 / 5535 / 12887 / 26667 ms. TTFT = a · n^k on 16384 / 32768 gives k = 1.048 (Stage 0 1.910): the prefill is now
  dominated by the linear-in-n work (the linear kernels, C4), not by attention. ITL is almost flat in the context (112 -> 136 ms):
  the decode linear grid (C5) dominates
- Weekly 128K measurement (`long128k`, `--max-batch-size 1 --num-kv-blocks 2100 --requests 1 --warmup 0`, no YaRN on our side as in
  Stage 0): 1 request, 0 errors, ISL 131072 / OSL 256; **TTFT 124217 ms** (prefill forward 123676 ms), **ITL 216.43 ms**, request latency
  179.4 s; 11.7x / 27.2x of vLLM (row in `benchmark/weekly_report.md`). Decode steps at 131K context 215-217 ms
- Stage 1 work (C1, C2) is complete; the remaining gap to 10x is the linear kernels (C4, C5; Stage 3) and decode attention (C7, Stage 4)

## Important decisions
- Stage 0: the copied `README.md` (week_07's) is left unchanged until the documentation stage (as week_07 did with week_04_05's README); it
  still describes week_07 (H100, `week7-hf-cache`, `benchmark/aiperf_results.md`)
- Stage 0 (user decision): YaRN factor 4.0625 instead of 4.0 for the weekly measurement, so that the 131072 + 256 positions lie inside the
  YaRN table (32768 × 4.0625 = 133120); the factor is not in the professor's assignment, 4.0 was the Qwen3 model-card value
- Stage 0: the 128K workload is a new entry of the existing `aiperf_common.WORKLOADS`, run by the existing AIPerf scripts (no new script)

## Open items
- Our server's 128K TTFT is 11.7x and ITL 27.2x of vLLM after Stage 1 (Stage 0: no first token within 1 hour); the remaining causes
  are in `benchmark/slowdown_analysis.md` (C4, C5, C7)
