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
| 3c | final-stage-3c-decode-tiles | Decode tiles with tensor cores (32 x 16 x 64 for m <= 32) | [#37](https://github.com/sunnypeony/neu-hpc-for-ai/pull/37) | Merged |
| 4 | final-stage-4-split-kv | Split-KV decode attention (C7, C3) | [#38](https://github.com/sunnypeony/neu-hpc-for-ai/pull/38) | Merged |
| 5 |  | Part 0 check on every workload (10x) |  | Done (covered by the Stage 3c and 4 measurements) |
| 6 | final-stage-6-moe | Qwen3-30B-A3B on one GPU (Part 1): MoE module, model and server correctness | [#41](https://github.com/sunnypeony/neu-hpc-for-ai/pull/41) | Merged |
| 7a | final-stage-7a-vllm-moe | vLLM baselines for Qwen3-30B-A3B (one and two H200) | [#42](https://github.com/sunnypeony/neu-hpc-for-ai/pull/42) | Merged |
| 7 | final-stage-7-moe-aiperf | AIPerf for Part 1 (our Qwen3-30B-A3B server vs vLLM, one H200) | [#43](https://github.com/sunnypeony/neu-hpc-for-ai/pull/43) | Merged |
| 8 | final-stage-8-a2a-mock | All-to-all mock (Part 2) | [#39](https://github.com/sunnypeony/neu-hpc-for-ai/pull/39) | Merged |
| 9 | final-stage-9-dp-ep | DP + EP of Qwen3-30B-A3B over K GPUs (Part 3) | [#44](https://github.com/sunnypeony/neu-hpc-for-ai/pull/44) | Merged |
| 10 | final-stage-10-multigpu-aiperf | Multi-GPU measurements (Part 3, Part 5) | [#46](https://github.com/sunnypeony/neu-hpc-for-ai/pull/46) | Merged |
| 11 | final-stage-11-process-arch | vLLM process architecture (Part 5), dense DP | [#40](https://github.com/sunnypeony/neu-hpc-for-ai/pull/40) | Merged |
| 12 |  | Part 4 optimization (3x) |  | Done through Stages 16-19 (Part 4 not met: README section 5, Part 4) |
| 13 | final-stage-13-docs | Documentation and submission preparation (README, CLAUDE.md TOL convention, this table) | [#45](https://github.com/sunnypeony/neu-hpc-for-ai/pull/45) | Merged |
| 14 | final-stage-14-checks | Implementation checks, single-command measurement | [#47](https://github.com/sunnypeony/neu-hpc-for-ai/pull/47) | Merged |
| 15 | final-stage-15-any-k | Expert parallelism for any K from 1 to 8 | [#48](https://github.com/sunnypeony/neu-hpc-for-ai/pull/48) | Merged |
| 16 | final-stage-16-decode-gemm | Decode matrix-multiplication tiles, fused q / k / v (Part 4) | [#51](https://github.com/sunnypeony/neu-hpc-for-ai/pull/51) | Merged |
| 17 | final-stage-17-route | Part 4 gap table; parallel MoE route kernels | [#49](https://github.com/sunnypeony/neu-hpc-for-ai/pull/49) | Merged |
| 18 | final-stage-18-ep-nosync | No-sync expert-parallel exchange (experiment) | [#50](https://github.com/sunnypeony/neu-hpc-for-ai/pull/50) | Experiment, not merged (recorded through session B's docs PR) |
| 19 | final-stage-19-final-numbers | Final Part 4 measurement and documentation | [#52](https://github.com/sunnypeony/neu-hpc-for-ai/pull/52) | PR opened |

## Pending decisions (open at Stage 13) and what was done in their absence
- P1 (whether Part 4's "any workload" includes Qwen3-30B-A3B and multi-GPU configurations): Part 4 was not attempted; the
  ratios are reported for both models (README section 5), and Part 4 is not met for either
- P2 (whether "without using PyTorch" forbids importing torch in the server at run time): the server imports torch for
  tensor allocation, host / device copies, argmax of the logits and loading the safetensors; every model computation runs in
  our CUDA Tile kernels through ctypes (`server/model_lib.py`). Not changed
- P6 (whether profiling scripts, nsys / ncu, are an allowed exception to "no extra infrastructure"): the profiling and
  experiment harnesses stayed uncommitted (`tmp_analysis/`, gitignored); their results are recorded in this file
- P7 (the submission format): not decided; the `final/` folder and the commit of the `final` branch are the deliverable as
  prepared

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

## Stage 4 output
- Step 1, bottleneck (2026-11-29, Modal H200, code of `final` at e24954b, uncommitted harness: one decode step of Qwen3-4B with
  `--rope-scaling` through `model_lib.forward_paged` at batch 1, nsys with `--capture-range=cudaProfilerApi` around the 6th step):

  | Context | Step (nsys kernel sum) | `paged_attention_kernel` (36 launches) | share |
  |---|---|---|---|
  | 4096 | 14.07 ms | 3.883 ms | 27.6 % |
  | 32768 | 38.06 ms | 27.896 ms | 73.3 % |
  | 131072 | 119.54 ms | 109.202 ms | 91.4 % |

  ncu of one 131072 launch (`--clock-control none`): grid 32 CTAs (0.24 waves on 132 SMs), 384 threads, REG 168, 65.7 KB static
  shared, theoretical occupancy 18.75 % (achieved 9.8 %), DRAM 192 GB/s (4 % of peak), tensor (HMMA pipe) 21.6 % of active cycles,
  3.05 ms. Attention is the main cost at 131072, as expected
- Step 2, TMA (`cuobjdump -sass`): `paged_attention_kernel` **already loads Q / K / V with TMA** (`<128>`: UTMALDG 6, HGMMA 12;
  `<64>`: UTMALDG 3), the 11 LDG are the scalar block-table / seq_lens loads and the int64 position / q_mask tiles. head_dim and
  KV_BLOCK are template constants and every stride of the Q / pool / output views is a product of them, so the compiler already
  knows the 16-byte divisibility; the remaining runtime values (batch, q_len, q_heads = 32 / 4, kv_heads = 8 / 2, num_blocks)
  are not multiples of 16, so no valid `assume_divisible` declaration is left to add. No change to `paged_attention_kernel`
  (bitwise identical by construction, time unchanged); the new kernels get TMA the same way (below)
- Step 3, experiments (uncommitted harness `split_bench.cu`, Modal H200, Qwen3-4B shapes: 32 / 8 heads, head_dim 128; random
  bf16 pools, random block tables, enough rotating copies of the pool and block table to exceed 400 MB per timing loop; CUDA
  events; every variant checked against `paged_attention_kernel`, max |diff| 6.1e-5 at 32 splits)
  - Round A, batch 1, context 131072, 32 splits (chunk 64 blocks + 1 block in split 31); KV bytes 537 MB:

    | Grouping, tile rows | split + merge (µs) | split only (µs) | DRAM (split) | REG / STACK | SASS |
    |---|---|---|---|---|---|
    | current `paged_attention_kernel` (64 rows, 1 valid) | 3031.3 | — | 177 GB/s | 168 / 0 | HGMMA, UTMALDG |
    | per query head, 1 row | 1361.4 | 1357.2 | 396 GB/s | 255 / 16 | no tensor, LDG |
    | per query head, 16 rows | 623.2 | 616.6 | 871 GB/s | 255 / 0 | HMMA, UTMALDG |
    | per query head, 32 rows | 821.2 | 813.3 | 660 GB/s | 255 / 8 | HMMA, UTMALDG (Q only) |
    | per KV head (4 query heads), 4 rows | 695.5 | 679.6 | 790 GB/s | 255 / 1040 | no tensor, LDL / STL |
    | **per KV head, 16 rows** | **171.0** | **167.7** | **3202 GB/s** | 255 / **0** | **HMMA, UTMALDG** |
    | per KV head, 32 rows | 224.5 | 211.8 | 2535 GB/s | 255 / 8 | HMMA, LDG |

    Chosen: one CTA per KV head with a 16-row query tile (fastest, STACK 0; 17.7x the current kernel at this point)
  - Round B, per KV head / 16 rows, split + merge time in µs (all rows at the same context; current = `paged_attention_kernel`):

    | Context | Batch | current | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | rule |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 4096 | 1 | 106.9 | 90.0 | 49.1 | 28.9 | 19.0 | **16.5** | 19.6 | 26.8 | 51.5 | 16 (best) |
    | 4096 | 8 | 205.9 | 88.0 | **49.6** | 56.1 | 64.4 | 82.3 | 106.2 | 162.6 | 320.7 | 2 (best) |
    | 4096 | 32 | 770.7 | **171.1** | 181.2 | 197.8 | 223.2 | 280.9 | 390.5 | 622.1 | 1255.3 | 1 (best) |
    | 32768 | 1 | 769.2 | 661.1 | 338.4 | 172.2 | 85.2 | **49.8** | 55.8 | 64.3 | 87.5 | 16 (best) |
    | 32768 | 8 | 1453.3 | 602.6 | **305.9** | 312.0 | 321.2 | 336.7 | 365.5 | 413.3 | 535.9 | 2 (best) |
    | 32768 | 32 | 5503.5 | **1194.0** | 1204.4 | 1228.9 | 1255.1 | 1302.4 | 1406.6 | 1603.3 | 2089.9 | 1 (best) |
    | 131072 | 1 | 3002.7 | 2617.9 | 1322.7 | 628.1 | 304.5 | **158.9** | 164.9 | 174.6 | 196.3 | 16 (best) |
    | 131072 | 8 | 5648.9 | 2361.0 | **1184.5** | 1191.0 | 1198.9 | 1214.0 | 1246.5 | 1295.9 | 1419.0 | 2 (best) |
    | 131072 | 32 | 21745.0 | **4703.6** | 4723.6 | 4770.5 | 4765.2 | 4832.0 | 4871.2 | 5075.2 | 5618.3 | 1 (best) |

    The best cell is always the split count that fills one wave of 132 SMs: batch × kv_heads × splits = 128 (batch 1, 8) or the
    smallest above it (batch 32: 256 CTAs at 1 split). Batch 32 at 131072 reaches 3.65 TB/s. Extra check at short contexts
    (batch 1, 2, 4; contexts 128-2048, 15 more cells): splits beyond the KV length cost almost nothing while they fit in one
    wave, so the minimum is one KV block per split. **Rule** (`decode_splits`): the largest power of two with batch × kv_heads ×
    splits ≤ SM count and splits ≤ max_blocks, at least 1 (at most 64); chunk = ceil(max_blocks / splits). It picks the
    measured best in all 9 cells above and is within 10 % in all 15 short-context cells (worst: context 128, batch 2, 2 splits
    10.8 µs vs 10.5 µs best, +3 %; context 128 batch 1 10.2 vs 10.0). Raw short-context cells (µs, splits 1 / 2 / 4 / 8 / 16):
    128: b1 10.1 / 10.2 / 10.0 / 10.1 / 10.3, b2 11.1 / 10.8 / 10.5 / 11.2 / 15.3, b4 10.9 / 10.3 / 10.3 / 15.5 / 25.2;
    256: b1 12.6 / 10.5 / 10.2 / 10.1 / 10.3, b2 13.0 / 10.9 / 10.2 / 10.5 / 15.4, b4 13.5 / 11.6 / 11.0 / 15.7 / 25.3;
    512: b1 17.8 / 13.0 / 10.9 / 10.2 / 10.5, b2 18.3 / 13.5 / 11.9 / 11.2 / 15.6, b4 18.6 / 14.3 / 12.8 / 16.4 / 25.5;
    1024: b1 28.0 / 18.3 / 13.8 / 11.6 / 11.4, b2 28.7 / 18.7 / 14.4 / 12.6 / 16.4, b4 29.1 / 19.2 / 16.7 / 20.1 / 26.5;
    2048: b1 48.2 / 28.6 / 18.8 / 14.5 / 12.9, b2 49.3 / 29.4 / 19.3 / 16.7 / 20.0, b4 50.2 / 29.2 / 20.8 / 27.4 / 32.8
- Step 4, implementation (`kernels/attention.cuh`): `split_decode_kernel<D>` (grid (splits, kv_heads, batch), `DECODE_ROWS` = 16;
  q / partial-output views start at the KV head's first query head, `groups` valid rows; same numerics as `paged_attention_kernel`:
  fp32 scores, max, exponentials, l and acc, p rounded to bf16 for the PV MMA; writes o = acc / l and lse = m + log l in fp32,
  o 0 and lse -FLT_MAX for a chunk past seq_len), `merge_decode_kernel<D, ST>` (grid (q_heads, batch); ST = the power of two ≥
  splits, 1-64), `decode_splits` (SM count from `cudaDevAttrMultiProcessorCount`, cached), `launch_paged_decode`;
  `launch_qwen3_attention_paged` takes it for q_len = 1. **The merge always runs, also for one split** (one code path; at one split
  w = 1 and the output is acc / l rounded once, as before). Prefill unchanged. Scratch: `model_lib.decode_buffers(args, batch)`
  allocates per decode step, next to `step_buffers` in `forward_paged` (from torch's caching allocator), `o_part` (batch, 64,
  q_heads, head_dim) and `lse` (batch, 64, q_heads) fp32: 1 MiB + 8 KiB per row for Qwen3-4B (32 MiB at batch 32), 0.5 MiB per
  row for Qwen3-0.6B; prefill steps pass null pointers. The two pointers go through the paged call sequences and the
  `qwen3_model_paged` / `qwen3_paged_attention` entry points (CLAUDE.md "Split-KV decode attention")
- Resource usage and SASS (`libqwen3_model.so`, static counts): `split_decode_kernel<128>` REG 255, **STACK 0**, SHARED 114304,
  HMMA 160, UTMALDG 14, UTMASTG 4; `<64>` REG 255, STACK 0, SHARED 58872, HMMA 80, UTMALDG 4; `merge_decode_kernel<128 / 64, 1-64>`
  REG 255, STACK 0, SHARED 2192-36120, UTMALDG, no tensor (none needed); `paged_attention_kernel` unchanged (REG 168, STACK 0)
- Step 5, correctness (Modal H200, 2026-11-29, databases regenerated in the container):
  - New paged module test cases (`tests/kv_attention_inputs.py` `DECODE_CASES`, own generators, appended after the PAGED_CASES, so the
    26 earlier cases are unchanged; ids now 1-16 Qwen3-4B sizes and 17-32 small sizes; the old small-size ids 14-26 are now 17-29).
    The cache of these cases is built with the module's own k_proj / k_norm / RoPE / v_proj (HF's eager prefill over 10000 tokens
    is too slow on the CPU) and one HF forward appends the new token; checked bitwise against `kv_case` (HF prefill) on [70, 30],
    [129], [200, 3, 64] in both configurations. Splits for 132 SMs (4B / small):

    | id | valid lengths | max_blocks | splits, chunk (4B) | splits, chunk (small) | covers |
    |---|---|---|---|---|---|
    | 14 / 30 | [8193] | 129 | 16, 9 (split 14: 3 blocks, 15 empty) | 64, 3 (splits 43-63 empty) | > 1 split, context not a multiple of the chunk, context ≥ 8192 |
    | 15 / 31 | [10000, 300] | 157 | 8, 20 | 32, 5 | row 1 shorter than one chunk (4B), its splits 1-7 / 1-31 past seq_len, ≥ 8192 |
    | 16 / 32 | [9000, 4500, 40] | 141 | 4, 36 | 16, 9 | row 1 ends inside split 2 / 8, row 2 < 1 block, ≥ 8192 |

    The earlier decode cases now also take the split path: ids 1-3, 8, 9 (17-19, 24, 25) with 1, 1, 4, 2, 2 splits (small: 1, 1, 4,
    2, 2), e.g. [200, 60, 1] with 4 splits of 1 block (rows 1-2 have empty splits)
  - TOL derivation (CPU replay: HF's bf16 q / k / v and o_proj, attention with the kernels' numerics — `paged_attention_kernel` for
    prefill, the same splits, online softmax per chunk, partial o / lse and the merge for decode; fp32 reference: the whole module
    in fp32 from the same hidden states, no intermediate rounding; metric of `tests/runner.py`), 32 cases:
    - replay vs HF **2^-3.86 (6.91e-2)**: case 13 (prefill 193 / 129 / 5), row 0, token 13, column 1820
    - HF vs fp32 **2^-3.53 (8.65e-2)**: case 29 (small, prefill 193 / 129 / 5), row 1, token 70, column 37 (the Stage 1 worst)
    - replay vs fp32 **2^-3.70 (7.71e-2)**: case 13, row 1, token 66, column 1716; below 2 x HF vs fp32
    - decode cases only: replay vs HF 5.70e-2 (case 16, row 2: the 40-token row, column 2301), HF vs fp32 5.98e-2 (case 15, row 1,
      column 0), replay vs fp32 4.61e-2 (case 15, row 1, column 1208)
    - **TOL = 2^-3 kept** (margin 1.8x). GPU vs HF worst 7.845e-2 (case 13, prefill, as in Stage 1); decode cases GPU vs HF at most
      5.92e-2 (case 16)
  - Module tests (same max errors as Stage 3c): MLP 36 / 36 (3.906e-3), RMSNorm 22 / 22, RoPE 8 / 8 and +yarn 6 / 6,
    `eager_attention_forward` 15 / 15, `Qwen3Attention` 10 / 10, `Qwen3DecoderLayer` 15 / 15, `Qwen3ForCausalLM` 10 / 10, +cache
    14 / 14, **+paged 32 / 32** (6.250e-2)
  - D / E / L, all PASS; D unchanged everywhere (0.877 / 0.444, YaRN 0.796 / 0.603); baseline and kv identical to Stage 3c in every
    number (0.6B L 0.949, YaRN 1.102; 4B L 1.207, YaRN 1.521; same E). paged / full against Stage 3c:

    | Model / mode | E (same / near ties, gaps) | L worst (Stage 3c) |
    |---|---|---|
    | 0.6B paged / full | 3 same + prompt 1 (gap 0.125) / 4 same + requests 0, 1, 6 (0.125 each) | 0.881 (0.906) / request 3 step 3 1.276 (1.233) |
    | 4B paged / full | 4 same (Stage 3c: prompt 1 near tie) / 4 same + requests 4, 5, 6 (0.125, 0.125, 0.375) | 1.079 (1.079) / request 1 step 0 1.495 (1.495) |
    | 0.6B YaRN paged / full | 1 same (gaps 0, 0, 0.0625) / 2 same (gaps 0, 0, 0.0625, 0, 0.125) | 0.783 (1.055) / 0.981 (1.168) |
    | 4B YaRN paged / full | 4 same / 5 same + requests 4, 5 (0.125, 0.25) | 1.005 (1.218) / request 3 step 16 1.526 (1.378) |

  - 40K (YaRN): L PASS, worst decode step 15 1.311 (Stage 3c: step 16 1.645); E PASS with a near tie at step 7, gap 0.5 (Stage 3c:
    identical to HF; the same step as Stage 3 / 3b). Needle (131072, decodes at 131072-131085): "The secret passphrase is
    **violet-anchor-73**." PASS
- Step 6, performance (Modal H200, 2026-11-29, code at the Stage 4 commit; vLLM numbers from Stage 0 / 3):
  - `sweep` (`--rope-scaling`):

    | Input | Our TTFT (ms) | Our ITL (ms) | TTFT ratio | ITL ratio | Stage 3c TTFT / ITL (ms) |
    |---|---|---|---|---|---|
    | 4096 | 261.8 | 13.328 | 2.7 | 3.7 | 249.7 / 15.700 |
    | 8192 | 468.5 | 13.349 | 2.8 | 3.6 | 442.5 / 19.163 |
    | 16384 | 1107.8 | 13.795 | 3.0 | 3.6 | 1087.4 / 26.051 |
    | 32768 | 2927.9 | 14.572 | 2.9 | 3.5 | 2852.3 / 39.916 |

    Prefill forwards 198.7 / 430.6 / 1029.9 / 2771.8 ms (prefill unchanged; TTFT within run-to-run variation). Decode fit (56 steps,
    contexts 4097-32782): **12.85 ms + 0.041 µs per context token** (Stage 3c: 12.14 ms + 0.839 µs): the per-token cost fell 20x
  - Weekly 128K with YaRN (`long128k`, 1 warm-up + 3 measured): 0 errors; TTFT **29440.5 ms** (p50 29419.3, max 29537.5), ITL
    **18.258 ms** (p50 18.161, max 18.465); **2.8x / 2.3x of vLLM** (Stage 3c: 29587.7 / 121.024 ms, 2.8x / 15.2x). Prefill forwards
    28.86-29.07 s; 1016 decode steps at contexts 131073-131326 average 18.07 ms (fit above: 12.85 + 5.4 = 18.2 ms at 131072).
    Row in `benchmark/weekly_report.md`
  - AIPerf W1-W6 (Qwen3-4B, `full --max-batch-size 32 --num-kv-blocks 6400 --log-steps`, plain RoPE; W6 at the Stage 3 rates; vLLM
    from Stage 3; every run exit 0, 0 errors):

    | Workload | Configuration | Our TTFT (ms) | vLLM TTFT | TTFT ratio | Our ITL (ms) | vLLM ITL | ITL ratio | Output tok/s ours / vLLM (W6: req/s) | Stage 3c TTFT / ITL (ms) |
    |---|---|---|---|---|---|---|---|---|---|
    | W1 | isl128 | 20.0 | 12.3 | 1.6 | 12.29 | 3.368 | 3.6 | 80.9 / 289.7 | 19.5 / 12.47 |
    | W1 | isl512 | 33.7 | 15.2 | 2.2 | 12.37 | 3.408 | 3.6 | 79.6 / 284.2 | 33.0 / 12.83 |
    | W1 | isl2048 | 96.0 | 37.5 | 2.6 | 12.48 | 3.468 | 3.6 | 76.0 / 266.8 | 94.6 / 14.15 |
    | W2 | c1 | 33.8 | 15.2 | 2.2 | 12.28 | 3.382 | 3.6 | 80.2 / 286.6 | 34.2 / 13.00 |
    | W2 | c4 | 81.1 | 34.1 | 2.4 | 13.13 | 3.488 | 3.8 | 292.1 / 1068.9 | 88.3 / 13.45 |
    | W2 | c8 | 165.0 | 66.4 | 2.5 | 14.14 | 3.616 | 3.9 | 520.7 / 1938.5 | 157.4 / 15.59 |
    | W2 | c16 | 301.2 | 100.2 | 3.0 | 16.65 | 3.946 | 4.2 | 846.5 / 3389.9 | 334.1 / 19.87 |
    | W2 | c32 | 587.7 | 172.7 | 3.4 | 19.75 | 4.76 | 4.1 | 1320.8 / 5244.8 | 529.7 / 25.67 |
    | W3 | isl2048-osl32 | 634.4 | 193.2 | 3.3 | 17.07 | 5.554 | 3.1 | 219.4 / 692.8 | 638.3 / 19.93 |
    | W3 | isl128-osl512 | 69.2 | 69.7 | 1.0 | 14.47 | 3.56 | 4.1 | 548.5 / 2158.5 | 70.0 / 15.32 |
    | W4 | osl256-std128 | 70.8 | 39.4 | 1.8 | 15.07 | 3.877 | 3.9 | 472.1 / 1790.7 | 75.2 / 16.15 |
    | W5 | isl1024-osl256-c32 | 1132.0 | 301.0 | 3.8 | 21.33 | 5.415 | 3.9 | 1245.4 / 4855.4 | 1180.8 / 28.90 |
    | W6 | 0.5 req/s | 39.2 (p99 56.2) | 22.0 | 1.8 | 12.95 | 3.404 | 3.8 | 0.488 / 0.492 | 39.4 / 13.36 |
    | W6 | 1.0 req/s | 38.9 (p99 51.3) | 22.2 | 1.8 | 13.37 | 3.446 | 3.9 | 0.963 / 0.981 | 38.3 / 13.96 |
    | W6 | 1.5 req/s | 41.3 (p99 57.1) | 23.8 | 1.7 | 14.02 | 3.473 | 4.0 | 1.426 / 1.466 | 40.9 / 15.00 |
    | W6 | 2.0 req/s | 41.5 (p99 61.0) | 24.4 | 1.7 | 14.53 | 3.515 | 4.1 | 1.877 / 1.947 | 42.0 / 15.71 |

    Every configuration within 10x of vLLM: TTFT 1.0-3.8x, ITL 3.1-4.2x (Stage 3c: 3.6-5.4x). The ITL gains grow with batch and
    context (W5 28.90 → 21.33 ms, W2 c32 25.67 → 19.75 ms); single short requests gain ~0.2-1.7 ms. W6 2.0 req/s sustained (1.877)
  - Decode step time by batch size (median over the W1-W6 step logs): 1: 12.2 ms, 2: 12.3, 4: 12.8, 8: 13.9, 16: 16.0, 32: 19.3
    (Stage 3c: 12.7 / 12.8 / 13.2 / 15.0 / 18.9 / 26.4)

## Stage 6 output
- Step 1, HF reference (transformers 5.20.1, `modeling_qwen3_moe.py` / `modular_qwen3_moe.py`; Qwen/Qwen3-30B-A3B at
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`):
  - Classes: `Qwen3MoeSparseMoeBlock` (block), `Qwen3MoeTopKRouter` (router, `gate.weight` (E, H)), `Qwen3MoeExperts`
    (`gate_up_proj` (E, 2I, H), gate rows first, `down_proj` (E, H, I)); `Qwen3MoeDecoderLayer` uses the block when the layer
    is not in `mlp_only_layers` and `(layer + 1) % decoder_sparse_step == 0`, else `Qwen3MoeMLP(intermediate_size)`
  - Config: hidden 2048, 48 layers, 32 heads, 4 KV heads, head_dim 128, 128 experts, top 8, moe_intermediate_size 768,
    norm_topk_prob true, decoder_sparse_step 1, mlp_only_layers [], intermediate_size 6144 (unused), tie_word_embeddings
    false, rope_theta 1e6, no rope scaling, max_position_embeddings 40960, vocab 151936
  - Computation: logits = F.linear(x, gate) in bf16; probs = softmax(logits, dtype=float32); torch.topk(probs, 8);
    divided by their fp32 sum; cast to bf16. Eager experts: per expert hit (ascending id), gate / up = chunk(F.linear(x,
    gate_up)) bf16, h = silu(gate) * up (bf16 ops), y = F.linear(h, down) bf16, y * weight (bf16), `index_add_` into a bf16
    zeros buffer: the 8 contributions summed in ascending expert order, each add rounded to bf16
  - **HF's default experts implementation is `grouped_mm`** (`get_correct_experts_implementation`), not the loop above;
    every MoE reference here uses `experts_implementation="eager"` (as attention uses eager)
  - Checkpoint: per-expert tensors `mlp.experts.<e>.gate_proj / up_proj / down_proj.weight` (18867 tensors); HF's conversion
    mapping concatenates them into the stacked layout; ours stacks once at load (`model_lib.stack_experts`)
- Step 2, kernels (`kernels/moe.cuh`, `launch_qwen3_moe`, 7 launches per MoE layer whatever the number of experts; CLAUDE.md
  "MoE"): router `launch_linear` -> `moe_topk_kernel` -> `moe_route_kernel` (one CTA, no atomics) -> `moe_gather_kernel`
  (explicit permuted copy, simpler than gather views) -> `moe_gate_up_kernel` / `moe_down_kernel` (grouped GEMMs over a tile
  table; 32 x 16 x 64 below 128 rows per expert on average, else 128 x 128 x 64) -> `moe_combine_kernel` (HF's bf16 order).
  Res-usage / SASS (`libqwen3_moe.so`, static counts):

  | Kernel | REG / STACK / SHARED | SASS |
  |---|---|---|
  | `moe_topk_kernel<128>` | 122 / 0 / 9216 | no tensor (not needed) |
  | `moe_route_kernel<128, 32 / 128>` | 255 / **2016** / 136224 | LDL 179 / STL 313 (spills) |
  | `moe_gather_kernel`, `moe_combine_kernel` | 16 / 0 / 0, 80 / 0 / 0 | LDG / STG |
  | `moe_gate_up_kernel<32, 16, 64>` | 255 / 0 / 55848 | HMMA 32, UTMALDG 3 |
  | `moe_gate_up_kernel<128, 128, 64>` | 255 / **512** / 181632 | HGMMA 32, LDL / STL (as the dense `gate_up_silu_kernel<128, 128, 64>`) |
  | `moe_down_kernel<32, 16, 64>` | 255 / 0 / 55912 | HMMA 20, UTMALDG 2 |
  | `moe_down_kernel<128, 128, 64>` | 255 / 0 / 198040 | HGMMA 16, UTMALDG 2 |

  The route kernel's assignments per step (`MOE_ROUTE_C`) is 256: with 64 or 128 (to cut the spill) nvcc did not finish
  in 20+ minutes, twice, with about 1 s of CPU time (stuck, not compiling); 256 compiles in 20 s. Open question
- Step 3, module tests (Modal H200, databases regenerated):
  - `Qwen3MoeSparseMoeBlock` (new four files): **18 / 18**, max abs error 2.56e+2 (a left-padded case: pad tokens x 100,
    outputs about 1e4). Configurations: hidden 64 / 48 / 16 experts top 4 renormalized; 32 / 16 / 8 top 2 not
    renormalized; 2048 / **512** / 128 top 8 renormalized (30B-A3B except moe_intermediate_size 512: the 768 module's
    weights, 1.21e9 bytes, exceed SQLite's 1e9-byte blob limit, which Python cannot raise). Tokens 1, 7, 64, 300, a
    left-padded (3, 40) batch, and 600 / 2048 (128 x 128 tiles)
  - Router near ties (`tests/moe_inputs.py`): block test, a token whose HF top_k-th - (top_k + 1)-th router logit gap is at
    most 2 bf16 ulps is drawn again (both implementations round the same fp32 sum, so their logits are within 1 ulp; 968
    tokens drawn again). Decoder layer / model tests: also when the gap is at most 2 x the token's largest |HF bf16 - HF
    fp32| router logit (fp32 copy of the same weights): the first runs with the 2-ulp rule failed 1 / 4 (layer) and 2 / 4
    (model); the router logits inside a layer differ between HF bf16 and fp32 by 26-163 ulps (99th percentile) and HF bf16
    and fp32 chose different experts at 2 of 459 tokens. Model test cases shortened to at most 27 valid tokens (the 37 /
    40-token cases found no draw without a near tie in 5000)
  - TOL derivation (`Qwen3MoeSparseMoeBlock`, CPU replay of the kernels' numerics vs HF eager vs unrounded fp32 block):
    replay vs HF **2^-4.09 (5.88e-2)** case 12, token 47, column 1; HF vs fp32 **2^0.65 (1.57)** and replay vs fp32
    **2^0.64 (1.55)** both case 17, token 83 (a x100 pad token, the fp32 block chooses other experts there; replay and HF
    agree); without the two padded cases HF vs fp32 at most 4.80e-2, replay vs fp32 4.86e-2. **TOL = 2^-3**
  - `Qwen3MoeDecoderLayer` 4 / 4 (6.25e-2), `Qwen3MoeForCausalLM` 4 / 4 (8.75e-1), with the dense TOLs (2^-3, 2^-2; no
    separate derivation)
  - Every dense module test as in Stage 4: MLP 36 / 36, RMSNorm 22 / 22, RoPE 8 / 8 and +yarn 6 / 6, eager_attention_forward
    15 / 15, Qwen3Attention 10 / 10, +cache 14 / 14, +paged 32 / 32, Qwen3DecoderLayer 15 / 15, Qwen3ForCausalLM 10 / 10
    (same max errors; the dense cases are drawn before the MoE ones, so their databases are unchanged)
- Step 4: the MoE switch is a trailing default argument of every decoder layer / model call sequence (dense callers
  unchanged); the server chooses the model by the checkpoint's config.json (`num_experts`): `Server` stacks the experts at
  load, `model_lib.layer_weights` / `moe_args` pass the MoE weights and scratch; `--rope-scaling` as for the dense model.
  `server/test_server.py` mode full in phases (`modal_server.py --phase ours|hf_bf16|hf_fp32|compare`, results in the
  Volume); `test_inputs.hf_model` loads MoE models with `experts_implementation="eager"`
- Step 5, Qwen3-30B-A3B end to end (`full`, plain RoPE, each phase in its own H200 container; peak GPU memory ours 57.6 GiB,
  HF bf16 57.0 GiB, HF fp32 113.9 GiB):
  - **D PASS**: ours vs fp32 1.299, HF bf16 vs fp32 0.892, ratio 1.456 (limit 2)
  - **E PASS** 7 / 7: requests 2-6 identical; requests 0 and 1 near ties at step 7 (gaps 0.25, 0.125)
  - **L FAIL**: **5 steps** over the limit 2 (the first compare printed only the worst; an earlier note here said "every
    other step at most 1.61", which held for request 6 only): request 0 steps 0 / 9 (2.079 / 2.254), request 1 step 2
    (3.060), request 5 step 23 (3.302), request 6 step 28 (3.972, the worst)
  - **User decision (L rule for MoE models, CLAUDE.md "Router near-tie rule for L of MoE models")**: a step over the
    limit is accepted when, at its position, some layer has a near tie in our router logits (2-bf16-ulp margin) and our
    expert set there differs from HF fp32's. `compare` rerun (stored logits reused; the router logits of ours, HF fp32 and
    HF bf16 captured in the compare container, one model after another, on each affected request's prompt + our tokens;
    ours from one baseline forward, which can differ in the last bits from the batched decode step):
    - accepted: request 0 step 0 (layers 17, 36, 43, 45), request 0 step 9 (layers 3, 21, 22, 24, 25, 28, 29, 37, 44, 47),
      request 1 step 2 (layer 31), request 6 step 28 (layers 19, 20, 21, 32, 40)
    - **not accepted: request 5 step 23** (position 86): 13 layers have near ties in our logits there, but in every one our
      set equals HF fp32's. At the earlier positions of request 5, however, 80 of the 87 positions (prompt and steps 1-22)
      have layers with a near tie and our set != HF fp32's (e.g. step 15: layers 6, 11, 14, 28, 37, 41, 43, 45; step 16:
      9 layers); those choices reach step 23 through the KV cache (uncommitted analysis)
    - Result of the first rule: L still FAIL (4 of 5 steps accepted)
  - **User decision (rule extended)**: a step over the limit is also accepted when an earlier position of the same
    request (prompt or earlier step) has a layer with a router near tie (same margin) where our experts differ from HF
    fp32's. Reason: a token's keys and values depend on the experts chosen at its own position, so an expert flip at an
    earlier position changes every later step through the KV cache (request 5 step 23 has no flip at its own position but
    79 of its 86 earlier positions have one). For MoE models L is a sanity check under router flips; the strict numerical
    check of the MoE computation is the module test `Qwen3MoeSparseMoeBlock` (near-tie tokens excluded, TOL derivation)
  - `compare` rerun with the extended rule: **D PASS (1.456), E PASS (7 / 7), L PASS**, all 5 steps accepted:

    | Request, step (position) | ratio | flip layers at the position | earlier positions with flips | accepted by |
    |---|---|---|---|---|
    | 0, 0 (14) | 2.079 | 17, 36, 43, 45 | 13 of 14 | its position |
    | 0, 9 (23) | 2.254 | 3, 21, 22, 24, 25, 28, 29, 37, 44, 47 | 22 of 23 | its position |
    | 1, 2 (4) | 3.060 | 31 | 4 of 4 | its position |
    | 5, 23 (86) | 3.302 | none | 79 of 86 | an earlier position |
    | 6, 28 (137) | 3.972 | 19, 20, 21, 32, 40 | 130 of 137 | its position |

    The first earlier position is position 0 in every request: the first token has a near tie with a different expert set
    in 26-32 of the 48 layers
  - Evidence for request 6 step 28 (position 137), top_k-th / (top_k + 1)-th router logits and expert sets:

    | Layer | ours | HF bf16 | HF fp32 |
    |---|---|---|---|
    | 36 | -3.1562 / -3.1562 (tie), [0, 14, 25, 42, 46, 52, 73, 87] | -3.1562 / -3.1562 (tie), same set | -3.1452 / -3.1762, same set |
    | 40 | -3.1719 / -3.1719 (tie), [44, 45, 60, **75**, 78, 79, 108, 110] | -3.1719 / -3.1719 (tie), [44, 45, 60, 78, 79, **80**, 108, 110] | -3.1619 / -3.1783, [44, 45, 60, 78, 79, **80**, 108, 110] |

    In layer 40 the three logits of experts 75 / 80 tie in bf16; ours takes the lower index (75), HF bf16 and fp32 take 80.
    Layers 19, 20, 21, 32 also have our near ties with a different set than HF fp32 (e.g. layer 19: ours 13, HF 20)
  - Needle 131072 with `--rope-scaling` (our server, full, 2100 blocks): answer "violet-anchor-73", **PASS** (prefill
    47.5 s; one CUDA caching-allocator OOM warning for a 10.2 GB request during the prefill, retried successfully)
- Step 6, smoke: AIPerf W1 isl512 on our server (Qwen3-30B-A3B, `full --max-batch-size 32 --num-kv-blocks 2000`): 32
  requests, 0 errors, TTFT 143.3 ms (p50 143.4), ITL 19.837 ms (p50 19.818), 48.0 output tokens/s. No vLLM run (Stage 7)
- Dense regression of the split `server/test_server.py` (Modal H200, after the MoE changes): Qwen3-4B `full` (phase all, one
  container) D 0.444, E 4 same + requests 4, 5, 6 near ties (0.125, 0.125, 0.375), L worst request 1 step 0 1.495; Qwen3-0.6B
  baseline / kv / paged D 0.877, E 3 same + prompt 1 near tie (0.125), L worst step 26 0.949 / step 26 0.949 / step 16 0.881:
  every number as in Stage 4
- Time per kernel (nsys, one step of Qwen3-30B-A3B at batch 1, plain RoPE, after warm-up; `cuda_gpu_kern_sum`):

  | Kernel (48 MoE layers) | prefill 512 tokens (ms, share of the MoE kernels) | decode at context 512 (ms, share) |
  |---|---|---|
  | `moe_down_kernel<32, 16, 64>` | 43.650 (34.8 %) | 2.081 (19.9 %) |
  | `moe_route_kernel` | **40.683 (32.5 %)** | **5.668 (54.1 %)** |
  | `moe_gate_up_kernel<32, 16, 64>` | 37.142 (29.6 %) | 1.861 (17.8 %) |
  | `moe_combine_kernel` | 2.267 (1.8 %) | 0.311 (3.0 %) |
  | `moe_gather_kernel` | 0.998 (0.8 %) | 0.057 (0.5 %) |
  | `moe_topk_kernel` | 0.556 (0.4 %) | 0.506 (4.8 %) |
  | MoE kernels / whole step | 125.3 of 139.2 ms (90.0 %) | 10.5 of 17.2 ms (60.9 %) |

  The route kernel (one CTA, STACK 2016) takes a third of the MoE time in the prefill (0.85 ms per layer for 4096
  assignments) and more than half in decode (118 µs per layer for 8 assignments: its fixed cost). Both steps use the
  32 x 16 x 64 grouped tiles (4096 assignments < 128 x 128 experts), so the 128 x 128 `moe_gate_up_kernel` (STACK 512) is
  not in these steps; it runs from 16384 assignments per step (prefills of 2048+ tokens). Reported, not optimized in this
  stage

## Stage 9 output
- Step 1, NCCL in the engine cores: NCCL is called from C++ in the model library (`kernels/moe_ep.cuh`, entry points
  `qwen3_ep_unique_id`, `qwen3_ep_init`, `qwen3_ep_allreduce_max` of `modules/qwen3_model.cu`) through ctypes; the model
  library and the EP test library link `-lnccl` (`modal_common.NCCL_MODULES`). Rank 0's engine core creates the unique id
  and sends it to the coordinator, which publishes it on its `waves` socket until every engine core is ready; each engine
  core calls `ncclCommInitRank` on its GPU before loading the model (log: "NCCL rank e of K"). K = 1 and dense models create
  no communicator
- Step 2, expert-parallel MoE layer (`launch_qwen3_moe_ep`, through `Moe::ep_layer` so that only the NCCL libraries include
  it): router / top-k / route / gather on the rank's own tokens (the Stage 6 kernels; the route step's expert order groups
  the rows by destination rank; it now also stores the counts per expert), counts exchange (grouped ncclSend / ncclRecv of
  each peer's experts' counts, copied to the host), dispatch of the rows (the counts give each received row's expert, so no
  separate id array is sent), the Stage 6 grouped gate_up / down kernels on the received rows with a tile table built on
  the host, the results sent back in the sender's permuted order and the Stage 6 combine (ascending expert id, bf16 after
  each add). A rank with 0 tokens runs every exchange with zero counts. Exchange buffers per forward for K x (largest token
  count of the forward over the ranks) x top_k rows. **No new kernel**; `moe_route_kernel` gained a counts output (REG 255 /
  STACK 2016 / SHARED 136224 as in Stage 6)
- Step 3, lock step (waves through the coordinator, as in vLLM; protocol in CLAUDE.md "Data-parallel server"):
  - every iteration of a wave on every rank: take arrived requests; admission (`Scheduler.admit`); NCCL max all-reduce of
    (has work, prefill tokens, decode tokens); stop when has work is 0 on every rank (all ranks see it at the same
    iteration); prefill forward if any rank prefills, decode forward if any rank decodes, a rank without tokens running an
    empty forward (`qwen3_model_moe_idle`: only every MoE layer's exchanges, in layer order)
  - waves: idle engine cores wait for a request or a ("start", n); a request makes the engine core report load > 0, and the
    coordinator starts wave n + 1 when no wave runs. At the end rank 0 sends ("done", n); if a load > 0 was reported
    meanwhile (a request that arrived while the wave ended: that engine core had already passed its last all-reduce and
    picks the request up when idle), the coordinator starts the next wave at once. A stale "start" (number not newer than
    the engine core's last finished wave) is ignored, so no rank enters a wave alone; a spurious wave (from a stale load)
    ends after one all-reduce with no work
  - no deadlock: the forward sequence of an iteration depends only on the all-reduced numbers, so every rank enters the
    same collectives in the same order. Dense models keep Stage 11's independent engine cores (no waves)
  - API servers break load ties round-robin (from index % K, then the engine core after the last chosen one)
- Step 4, correctness (Modal H200):
  - EP module test (`modules/qwen3_moe_ep.cu`, `tests/run_moe_ep.py`, `modal_jobs/modal_moe_ep.py`, Stage 6 database and
    generator): **K = 2: 18 / 18, K = 4: 18 / 18**, max abs errors identical to the single-GPU test (2.56e+2 in the padded
    case, otherwise 1.95e-3 - 3.13e-2), MoE TOL 2^-3. Splits: weights 1..K (even case ids) or K - 1..1, 0 (odd: the last
    rank has no tokens), e.g. K = 2 [1, 0], [3, 4], [683, 1365]; K = 4 [1, 0, 0, 0], [33, 21, 10, 0], [206, 409, 614, 819]
  - Qwen3-30B-A3B through the load balancer, **K = 2: test H PASS** (24 requests, 13 / 11 per engine core; HF bf16 loaded
    next to engine core 0 after `Server` releases torch's cached memory once the experts are stacked: the first run
    OOM'd there). 4 waves; e.g. wave 1 with loads [0, 1] (one request alone: engine core 0 ran its empty forwards), the
    mixed max_tokens and staggered groups finishing at different times; step logs: engine core 0 6 empty prefills / 62
    empty decodes / 149 decodes, engine core 1 6 / 24 / 187; no hang. **K = 4: test H PASS** (24 requests, 6 / 5 / 8 / 5)
  - K = 1 through the same code: Stage 6's ours phase rerun + compare: D 1.456, E 7 / 7, L PASS (5 steps over the limit, 5
    accepted): identical to Stage 6
  - Dense Qwen3-4B at K = 2 (Stage 11 architecture): test H PASS (24 requests, 14 / 10 per engine core)
- Step 5, smoke: AIPerf W2 c8 on Qwen3-30B-A3B at K = 2 (`modal_dp_server.py --k 2 --workload-name W2 --only c8
  --max-batch-size 32 --num-kv-blocks 2000`): 32 requests, 0 request errors, TTFT 396.9 ms (p50 404.5), ITL 33.58 ms
  (p50 33.39), 219.4 output tokens/s, 19 / 21 requests per engine core. AIPerf exited 1 with "ProducerReaped": its
  optional `server_metrics_manager` (the server metrics scraper) missed heartbeats and was reaped; the request metrics are
  complete (32 / 32) but AIPerf marks the export DEGRADED. Not investigated (for Stage 10)

## Stage 15 output (expert parallelism for any K from 1 to 8)
- Branch `final-stage-15-any-k` from `final` at fad378a (Stage 13 merged); PR to `final`. The stage table is left for the merge
- Change: the experts of rank r are the contiguous range [ep_first_expert(r), ep_first_expert(r + 1)),
  `ep_first_expert(E, K, r) = r * (E / K) + min(r, E % K)`: the first E % K ranks hold one expert more (128 at K = 3: 43, 43,
  42; K = 5: 26 x 3, 25 x 2; K = 6: 22 x 2, 21 x 4; K = 7: 19 x 4, 18 x 3). For K dividing 128 the ranges are Stage 9's
  [r * 128 / K, (r + 1) * 128 / K). The same function in `kernels/moe_ep.cuh` (dispatch: a peer gets the counts and rows of
  its own range of the route step's expert order; receive: K x local counts) and `server/model_lib.py` (`Ep.experts`, the
  weight slicing; `tests/run_moe_ep.py` slices the same way). The received-counts buffer is 2 E ints (K x ceil(E / K) <=
  2 E). No kernel change; no change to K = 1 (no EP) or the dense paths
- Tests (Modal H200, 2026-11-30):
  - EP module test at **K = 3** (`modal_moe_ep --k 3`, `gpu="H200:3"`): **18 / 18**, max abs errors per case equal to the
    K = 2 run and to the single-GPU test (overall 2.56e+2, the padded case); splits include ranks with no tokens ([1, 0, 0],
    [43, 21, 0], [80, 40, 0]) and uneven expert ranges also in the small configurations (16 experts: 6 / 5 / 5; 8: 3 / 3 / 2)
  - EP module test at **K = 2** again: **18 / 18**, the same splits and errors as Stage 9
  - Qwen3-30B-A3B through the load balancer at **K = 3**: **test H PASS** (24 requests, 9 / 8 / 7 per engine core; NCCL ranks
    0-2)
  - AIPerf W2 c32 at K = 3 (`modal_dp_server --k 3 --workload-name W2 --only c32 --max-batch-size 32 --num-kv-blocks 1088`):
    exit 0, 128 requests, 0 errors, TTFT 920.4 ms (p50 979.3), ITL 44.56 ms (p50 44.04), 621.5 output tok/s, 50 / 55 / 55
    requests per engine core. Stage 10 at c32: K = 2 568.1, K = 4 678.5 tok/s
- Docs: README (the K deviation removed; the uneven split stated), CLAUDE.md (the expert ranges)

## Stage 16 output (decode matrix multiplications, Part 4)
- Branch `final-stage-16-decode-gemm` from `final` at 4b02271; PR to `final`. No change to `moe_route_kernel` or `server/`
  (session B). The stage table is left for the merge
- Step 1, tile sweep (uncommitted harness `gemm_bench.cu`, Modal H200, ALIGN16 / TMA path, BM 32, the existing kernel
  templates; 9 BN x BK variants, BN 16 / 32 / 64, BK 64 / 128 / 256; enough rotating weight copies to exceed 400 MB; MoE
  kernels with 8 active experts of m rows each). **Every variant STACK 0** (REG 255). **Every variant's output is bitwise
  equal to the Stage 3c tile 32 x 16 x 64** for every kernel and shape at m = 1 and 32 (the k chunks accumulate in the same
  order), so the tile choice changes no number of any test and no TOL derivation. Time (µs) at m = 1 / 8 / 32, current
  tile (16 x 64) -> chosen (BN x BK):

  | Kernel, shape | 16 x 64 (Stage 3c) | chosen | chosen time | GB/s (m = 1) |
  |---|---|---|---|---|
  | linear 4B q_proj (4096 x 2560) | 23.5 / 20.3 / 20.1 | 64 x 64 | 12.1 / 12.1 / 12.2 | 1734 |
  | linear 4B k / v (1024 x 2560) | 10.9 / 10.9 / 10.9 | 16 x 256 (n <= 1024) | 8.1 / 8.2 / 8.0 | 644 |
  | linear 4B o_proj (2560 x 4096) | 30.4 / 28.3 / 28.1 | 32 x 128 | 14.5 / 13.3 / 13.3 | 1442 |
  | linear 4B down (2560 x 9728) | 63.8 / 59.5 / 59.7 | 32 x 128 | 29.4 / 26.6 / 26.6 | 1694 |
  | linear 4B lm_head (151936 x 2560) | 781.5 / 638.4 / 633.7 | 64 x 64 | 265.5 / 217.0 / 210.3 | 2930 |
  | gate_up 4B (9728, 2560) | 66.3 / 62.6 / 61.0 | 32 x 128 | 42.4 / 38.7 / 35.0 | 2348 |
  | linear 30B q_proj (4096 x 2048) | 20.0 / 17.5 / 17.5 | 64 x 64 | 10.5 / 10.5 / 10.6 | 1604 |
  | linear 30B o_proj (2048 x 4096) | 18.0 / 15.5 / 15.5 | 32 x 128 | 13.2 / 13.1 / 13.1 | 1274 |
  | linear 30B lm_head | 580.2 / 531.5 / 532.1 | 64 x 64 | 197.4 / 172.5 / 174.1 | 3152 |
  | moe_gate_up 30B (8 experts, 768 x 2048) | 39.6 / 39.4 / 37.9 | 64 x 64 | 21.4 / 20.6 / 19.4 | 2347 |
  | moe_down 30B (8 experts, 2048 x 768) | 42.3 / 41.0 / 40.5 | 64 x 64 | 16.9 / 14.6 / 14.3 | 1489 |

  Picks (fastest, or the smaller tile within 5 %): `linear_kernel` by output width n: n <= 1024 32 x 16 x 256, 1024 < n <
  4096 32 x 32 x 128, n >= 4096 32 x 64 x 64 (e.g. q_proj 64 x 128 was 11.6 against 64 x 64's 12.1 µs, within 5 %);
  `gate_up_silu_kernel` 32 x 32 x 128 (64 x 64 within 5 % at m = 1 but 7-13 % slower at m = 8 / 32); `moe_gate_up_kernel` /
  `moe_down_kernel` 32 x 64 x 64. Full sweep with every variant in the harness output (not committed)
- Step 2, fused q / k / v: k_proj and v_proj had nkv / 16 = 64 (4B) and 32 (30B) CTAs, below one wave of 132 SMs. One
  launch over the three weights (`qkv_linear_kernel<32, 64, 64>`, n = nq + 2 nkv; it reads the three weight pointers, so no
  weight copy and no change to `server/`, where the load-time stacking would have been): **13.8 µs (4B, n 6144) and 11.0 µs
  (30B, n 5120) at m = 1, against 28.3 / 24.3 µs for the three best separate launches** (45.3 / 38.4 µs with the Stage 3c
  tile); outputs bitwise equal. Used for decode (m < 128, nq and nkv multiples of 64); prefill keeps three launches.
  Res-usage / SASS: `qkv_linear_kernel<32, 64, 64>` REG 255 / STACK 0, HMMA 32, UTMALDG 2; `linear_kernel<32, 64, 64>`,
  `<32, 32, 128>`, `<32, 16, 256>`, `gate_up_silu_kernel<32, 32, 128>`, `moe_gate_up_kernel<32, 64, 64>`, `moe_down_kernel<32,
  64, 64>`: STACK 0, HMMA, UTMALDG
- Step 3, correctness (Modal H200): every module test with the max errors of Stage 6 / 9 (MLP 36 / 36, RMSNorm 22 / 22,
  RoPE 8 / 8 + yarn 6 / 6, attention 15 / 15 + 10 / 10, +cache 14 / 14, +paged 32 / 32, decoder layer 15 / 15 + MoE 4 / 4,
  model 10 / 10 + MoE 4 / 4, MoE block 18 / 18, EP K = 2 18 / 18). D / E / L full: Qwen3-4B D 0.444, E with the same near
  ties (0.125, 0.125, 0.375), L worst 1.495; Qwen3-30B-A3B (phases, stored HF): D 1.456, E 7 / 7, L PASS (the same 5 steps
  accepted). All identical to before (bitwise-equal kernels); no TOL derivation (no summation order changed)
- Step 4, measurements (Modal H200, 2026-11-30; ours `full --max-batch-size 32`, 6400 / 1088 KV blocks, plain RoPE; vLLM
  0.32.0 rerun the same day for W1-W6 of both models to have the request latencies; every configuration of both servers 0
  errors):
  - Decode fit (Qwen3-4B `sweep`, YaRN, 56 steps, contexts 4097-32782): **9.66 ms + 0.029 µs per context token** (Stage 4:
    12.85 ms + 0.041 µs). Sweep TTFT 279.8 / 430.9 / 1069.5 / 2914.3 ms, ITL 10.43 / 9.65 / 10.18 / 10.82 ms at 4K-32K
  - Decode step median by batch (W1-W6 step logs): Qwen3-4B 1: 9.0 ms, 8: 11.2, 32: 16.6 (Stage 4: 12.2 / 13.9 / 19.3);
    Qwen3-30B-A3B 1: 16.4, 8: 23.6, 32: 32.2 (Stage 7: 19.45 / 33.98 / 50.51)
  - Qwen3-4B, request latency (end to end) next to vLLM:

  | Workload | Config | Ours req. latency avg / p50 / p99 (ms) | vLLM req. latency avg / p50 / p99 | latency ratio (avg) | Ours TTFT / ITL (avg) | vLLM TTFT / ITL | TTFT, ITL ratio | errors ours / vLLM |
  |---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 1224.3 / 1224.6 / 1305.7 | 438.2 / 437.5 / 449.9 | **2.79** | 21.3 / 9.47 | 13.2 / 3.35 | 1.6, 2.8 | 0 / 0 |
  | W1 | isl512 | 1208.4 / 1207.7 / 1226.7 | 445.1 / 444.9 / 446.3 | **2.72** | 33.3 / 9.25 | 15.3 / 3.38 | 2.2, 2.7 | 0 / 0 |
  | W1 | isl2048 | 1301.5 / 1296.7 / 1349.2 | 475.3 / 475.4 / 477.4 | **2.74** | 96.2 / 9.49 | 37.8 / 3.45 | 2.5, 2.8 | 0 / 0 |
  | W2 | c1 | 1237.9 / 1233.6 / 1310.0 | 445.3 / 444.9 / 449.5 | **2.78** | 33.5 / 9.48 | 16.1 / 3.38 | 2.1, 2.8 | 0 / 0 |
  | W2 | c4 | 1358.5 / 1359.1 / 1364.9 | 480.1 / 480.4 / 482.9 | **2.83** | 84.1 / 10.04 | 36.1 / 3.50 | 2.3, 2.9 | 0 / 0 |
  | W2 | c8 | 1610.9 / 1618.1 / 1629.0 | 519.2 / 518.1 / 522.0 | **3.10** | 145.3 / 11.54 | 60.3 / 3.61 | 2.4, 3.2 | 0 / 0 |
  | W2 | c16 | 2059.9 / 2060.4 / 2064.2 | 614.2 / 614.4 / 624.9 | **3.35** | 321.9 / 13.69 | 117.6 / 3.91 | 2.7, 3.5 | 0 / 0 |
  | W2 | c32 | 2773.5 / 2776.9 / 2806.1 | 783.5 / 781.9 / 796.3 | **3.54** | 563.9 / 17.40 | 178.2 / 4.77 | 3.2, 3.6 | 0 / 0 |
  | W3 | isl2048-osl32 | 1065.2 / 1063.1 / 1072.7 | 349.5 / 348.5 / 356.4 | **3.05** | 628.8 / 14.08 | 177.3 / 5.55 | 3.5, 2.5 | 0 / 0 |
  | W3 | isl128-osl512 | 5969.9 / 5939.3 / 6076.1 | 1834.0 / 1833.1 / 1837.8 | **3.26** | 54.8 / 11.58 | 36.2 / 3.52 | 1.5, 3.3 | 0 / 0 |
  | W4 | osl256-std128 | 3346.7 / 3399.3 / 6199.6 | 994.7 / 1005.4 / 1823.4 | **3.36** | 76.6 / 13.40 | 39.1 / 3.92 | 2.0, 3.4 | 0 / 0 |
  | W5 | isl1024-osl256-c32 | 5961.6 / 5964.4 / 6063.0 | 1688.7 / 1691.8 / 1707.8 | **3.53** | 1265.2 / 18.42 | 297.8 / 5.46 | 4.2, 3.4 | 0 / 0 |
  | W6 | rate0.5 | 1239.9 / 1215.8 / 1403.6 | 548.9 / 497.2 / 1235.2 | **2.26** | 36.1 / 9.48 | 29.6 / 4.09 | 1.2, 2.3 | 0 / 0 |
  | W6 | rate1 | 1305.5 / 1266.2 / 1548.4 | 540.2 / 505.1 / 977.4 | **2.42** | 37.0 / 9.99 | 32.5 / 4.00 | 1.1, 2.5 | 0 / 0 |
  | W6 | rate1.5 | 1362.9 / 1308.6 / 1666.5 | 516.3 / 480.0 / 948.4 | **2.64** | 37.4 / 10.44 | 29.4 / 3.83 | 1.3, 2.7 | 0 / 0 |
  | W6 | rate2 | 1438.9 / 1347.0 / 1814.0 | 518.1 / 507.4 / 620.6 | **2.78** | 37.9 / 11.03 | 32.6 / 3.82 | 1.2, 2.9 | 0 / 0 |
  latency ratio range 2.26 (W6 rate0.5) - 3.54 (W2 c32)

    **End-to-end latency ratio 2.26-3.54**: within 3x on W1, W2 c1-c4 and W6 (all rates); above 3x on W2 c8-c32 (3.10-3.54),
    W3 (3.05, 3.26), W4 (3.36), W5 (3.53)
  - Qwen3-30B-A3B (one H200), request latency next to vLLM:

  | Workload | Config | Ours req. latency avg / p50 / p99 (ms) | vLLM req. latency avg / p50 / p99 | latency ratio (avg) | Ours TTFT / ITL (avg) | vLLM TTFT / ITL | TTFT, ITL ratio | errors ours / vLLM |
  |---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 2147.5 / 2147.6 / 2166.9 | 490.2 / 490.2 / 491.6 | **4.38** | 43.1 / 16.57 | 18.7 / 3.71 | 2.3, 4.5 | 0 / 0 |
  | W1 | isl512 | 2222.5 / 2220.2 / 2244.1 | 497.3 / 497.1 / 499.1 | **4.47** | 91.6 / 16.78 | 23.6 / 3.73 | 3.9, 4.5 | 0 / 0 |
  | W1 | isl2048 | 2398.8 / 2395.9 / 2417.5 | 546.7 / 545.1 / 564.7 | **4.39** | 274.8 / 16.73 | 63.7 / 3.80 | 4.3, 4.4 | 0 / 0 |
  | W2 | c1 | 2183.5 / 2182.1 / 2199.0 | 497.4 / 497.4 / 498.8 | **4.39** | 90.5 / 16.48 | 23.7 / 3.73 | 3.8, 4.4 | 0 / 0 |
  | W2 | c4 | 2817.7 / 2805.6 / 2894.9 | 866.3 / 736.1 / 1753.5 | **3.25** | 264.1 / 20.11 | 194.8 / 5.29 | 1.4, 3.8 | 0 / 0 |
  | W2 | c8 | 3462.4 / 3441.1 / 3555.5 | 942.5 / 945.3 / 959.7 | **3.67** | 490.6 / 23.41 | 97.4 / 6.66 | 5.0, 3.5 | 0 / 0 |
  | W2 | c16 | 4502.2 / 4473.5 / 4605.7 | 1154.8 / 1160.2 / 1183.5 | **3.90** | 953.1 / 27.95 | 141.6 / 7.98 | 6.7, 3.5 | 0 / 0 |
  | W2 | c32 | 5992.8 / 6023.2 / 6067.8 | 1480.4 / 1474.7 / 1582.4 | **4.05** | 1617.4 / 34.46 | 203.9 / 10.05 | 7.9, 3.4 | 0 / 0 |
  | W3 | isl2048-osl32 | 2728.2 / 2723.2 / 2767.7 | 480.4 / 480.9 / 493.6 | **5.68** | 1787.0 / 30.39 | 222.4 / 8.33 | 8.0, 3.6 | 0 / 0 |
  | W3 | isl128-osl512 | 12561.7 / 12608.0 / 12684.0 | 3534.9 / 3543.1 / 3583.8 | **3.55** | 150.1 / 24.29 | 77.9 / 6.77 | 1.9, 3.6 | 0 / 0 |
  | W4 | osl256-std128 | 6656.3 / 6806.5 / 12183.3 | 1895.6 / 1952.2 / 3482.4 | **3.51** | 203.9 / 26.50 | 68.7 / 7.48 | 3.0, 3.5 | 0 / 0 |
  | W5 | isl1024-osl256-c32 | 12459.5 / 12437.9 / 12586.9 | 3027.4 / 3029.9 / 3175.5 | **4.12** | 3754.2 / 34.14 | 307.6 / 10.67 | 12.2, 3.2 | 0 / 0 |
  | W6 | rate1 | 3207.7 / 2909.3 / 4377.9 | 608.2 / 570.2 / 944.3 | **5.27** | 110.2 / 24.39 | 45.3 / 4.43 | 2.4, 5.5 | 0 / 0 |
  | W6 | rate2 | 3970.7 / 3665.0 / 5359.4 | 727.6 / 675.7 / 1173.4 | **5.46** | 126.6 / 30.28 | 58.2 / 5.27 | 2.2, 5.7 | 0 / 0 |
  | W6 | rate2.5 | 4332.8 / 4103.3 / 5674.5 | 1184.8 / 721.5 / 3284.8 | **3.66** | 132.0 / 33.08 | 237.6 / 7.46 | 0.6, 4.4 | 0 / 0 |
  | W6 | rate3 | 4834.7 / 4619.0 / 6184.3 | 853.9 / 751.9 / 1359.9 | **5.66** | 146.2 / 36.93 | 64.9 / 6.21 | 2.3, 5.9 | 0 / 0 |
  latency ratio range 3.25 (W2 c4) - 5.68 (W3 isl2048-osl32)

    **End-to-end latency ratio 3.25-5.68**; ITL 3.2-5.9x (Stage 7: 4.7-10.7x), TTFT up to 12.2x (W5, queued prefills)
  - Reading: the decode step at batch 1 fell 26 % (4B, 12.2 -> 9.0 ms) and 16 % (30B, 19.5 -> 16.4 ms). Part 4 (3x) is met
    for Qwen3-4B only at low load (W1, W2 c1 / c4, W6) and not for Qwen3-30B-A3B. What remains for 4B: ITL 2.3-3.6x (9.0 ms
    against vLLM's 3.35 ms at batch 1) and TTFT at high concurrency (no chunked prefill); for 30B the MoE kernels (route
    kernel, Stage 6 nsys) and the same prefill queueing
- Results in `build/aiperf/ours-full-Qwen3-4B/`, `ours-full-Qwen3-30B-A3B/`, `vllm-Qwen3-4B/`, `vllm-Qwen3-30B-A3B/`,
  `ours-full-yarn-Qwen3-4B/sweep/` (not committed)

## Stage 19 output (final Part 4 measurement and documentation)
- Branch `final-stage-19-final-numbers` from `final` at f664d83 (Stages 16 #51 and 17 #49 merged); PR [#52](https://github.com/sunnypeony/neu-hpc-for-ai/pull/52) to `final`. Measurement
  and documentation only: no kernel or server change
- Step 1, Qwen3-30B-A3B on one H200, W1-W6 (Modal H200, 2026-11-30; `modal_server_aiperf --mode full --log-steps
  --max-batch-size 32 --num-kv-blocks 1088`, W6 at 1, 2, 2.5, 3 req/s). vLLM: Stage 16's same-day runs (2026-11-30, in this
  container's `build/aiperf/vllm-Qwen3-30B-A3B/`). Every run exit 0, 0 errors. Request latency avg / p99 (ms), TTFT / ITL avg
  (ms); **cells above 3x bold and marked ⚠**:

  | Workload | Config | Ours latency | vLLM latency | Ratio avg | Ratio p99 | Ours TTFT / ITL | vLLM TTFT / ITL | Errors |
  |---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 1477 / 1492 | 490 / 492 | **3.01** ⚠ | **3.03** ⚠ | 31.0 / 11.38 | 18.7 / 3.71 | 0 |
  | W1 | isl512 | 1513 / 1559 | 497 / 499 | **3.04** ⚠ | **3.12** ⚠ | 51.7 / 11.51 | 23.6 / 3.73 | 0 |
  | W1 | isl2048 | 1589 / 1601 | 547 / 565 | 2.91 | 2.83 | 125.0 / 11.53 | 63.7 / 3.80 | 0 |
  | W2 | c1 | 1501 / 1506 | 497 / 499 | **3.02** ⚠ | **3.02** ⚠ | 50.8 / 11.42 | 23.7 / 3.73 | 0 |
  | W2 | c4 | 1992 / 2046 | 866 / 1753 | 2.30 | 1.17 | 130.5 / 14.66 | 194.8 / 5.29 | 0 |
  | W2 | c8 | 2476 / 2527 | 943 / 960 | 2.63 | 2.63 | 213.4 / 17.82 | 97.4 / 6.66 | 0 |
  | W2 | c16 | 3237 / 3286 | 1155 / 1183 | 2.80 | 2.78 | 371.1 / 22.57 | 141.6 / 7.98 | 0 |
  | W2 | c32 | 4108 / 4185 | 1480 / 1582 | 2.78 | 2.64 | 724.7 / 26.65 | 203.9 / 10.05 | 0 |
  | W3 | isl2048-osl32 | 1400 / 1417 | 480 / 494 | 2.91 | 2.87 | 735.8 / 21.44 | 222.4 / 8.33 | 0 |
  | W3 | isl128-osl512 | 10169 / 10313 | 3535 / 3584 | 2.88 | 2.88 | 104.6 / 19.70 | 77.9 / 6.77 | 0 |
  | W4 | osl256-std128 | 4935 / 9006 | 1896 / 3482 | 2.60 | 2.59 | 104.8 / 19.84 | 68.7 / 7.48 | 0 |
  | W5 | isl1024-osl256-c32 | 8919 / 8991 | 3027 / 3175 | 2.95 | 2.83 | 1467.6 / 29.23 | 307.6 / 10.67 | 0 |
  | W6 | rate1 | 2073 / 2875 | 608 / 944 | **3.41** ⚠ | **3.04** ⚠ | 63.6 / 15.82 | 45.3 / 4.43 | 0 |
  | W6 | rate2 | 2477 / 3479 | 728 / 1173 | **3.40** ⚠ | 2.97 | 66.5 / 18.99 | 58.2 / 5.27 | 0 |
  | W6 | rate2.5 | 2815 / 3856 | 1185 / 3285 | 2.38 | 1.17 | 68.4 / 21.63 | 237.6 / 7.46 | 0 |
  | W6 | rate3 | 2854 / 3794 | 854 / 1360 | **3.34** ⚠ | 2.79 | 68.8 / 21.94 | 64.9 / 6.21 | 0 |

  - Range 2.30 (W2 c4) - 3.41 (W6 1 req/s) (Stage 17: 3.32-6.91; Stage 7: 4.16-10.26). vLLM's W2 c4 and W6 2.5 req/s runs
    have a TTFT tail (p99 1754 / 3285 ms), so those two ratios are low
  - decode step median by batch (step log; batch: ms, steps): 1: 11.2 (21057), 2: 13.0 (1902), 4: 14.5 (2288), 8: 18.3
    (4538), 16: 21.9 (696), 32: 27.1 (1900). Stage 17: 14.17 / 17.07 / 20.75 / 28.06 / 35.76 / 44.14; Stage 16 (before 17):
    16.4 / - / - / 23.6 / - / 32.2 at 1 / 8 / 32
- Step 2, weekly 128K on Qwen3-4B (`--rope-scaling` YaRN 4.0625, `--max-batch-size 1 --num-kv-blocks 2100`, 1 warm-up + 3):
  TTFT 29538.3 ms (2.8x), ITL 15.280 ms (1.9x, was 18.258 at Stage 4), request latency 33434.8 ms (vLLM 12654 ms: 2.64x);
  prefill forwards 28905-28942 ms, decode steps mean 15.05 ms; 0 errors. Row added to `benchmark/weekly_report.md`.
  Qwen3-4B W1-W6: Stage 16's numbers stand (Stage 17 does not touch the dense path)
- Step 3, Qwen3-30B-A3B at K = 2 (user: PR #50 / Stage 18 is not merged and will not be; it is recorded as an experiment through
  a separate docs PR from session B). On `final` f664d83 (Stages 16 and 17): `modal_dp_server --k 2 --max-batch-size 32
  --num-kv-blocks 1088`, through the load balancer; vLLM DP 2 + EP on two H200 (`modal_vllm_aiperf --gpus 2`) rerun the
  same day (2026-11-30). W6 at 1, 2, 2.5, 3 req/s. All runs exit 0, 0 errors. Request latency avg / p99 (ms), TTFT / ITL avg
  (ms); **cells above 3x bold and marked ⚠**:

  | Workload | Config | Ours latency | vLLM 2 x H200 latency | Ratio avg | Ratio p99 | Ours TTFT / ITL | vLLM TTFT / ITL | Errors ours / vLLM |
  |---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 2255 / 2358 | 668 / 691 | **3.38** ⚠ | **3.41** ⚠ | 35.9 / 17.47 | 31.8 / 5.01 | 0 / 0 |
  | W1 | isl512 | 2227 / 2509 | 669 / 680 | **3.33** ⚠ | **3.69** ⚠ | 50.8 / 17.14 | 31.3 / 5.03 | 0 / 0 |
  | W1 | isl2048 | 2304 / 2568 | 741 / 746 | **3.11** ⚠ | **3.44** ⚠ | 125.0 / 17.16 | 96.9 / 5.08 | 0 / 0 |
  | W2 | c1 | 2298 / 2713 | 667 / 673 | **3.44** ⚠ | **4.03** ⚠ | 51.1 / 17.70 | 30.1 / 5.02 | 0 / 0 |
  | W2 | c4 | 2811 / 3452 | 917 / 939 | **3.07** ⚠ | **3.68** ⚠ | 123.1 / 21.17 | 120.8 / 6.27 | 0 / 0 |
  | W2 | c8 | 3002 / 3149 | 1004 / 1034 | 2.99 | **3.05** ⚠ | 170.1 / 22.30 | 137.6 / 6.82 | 0 / 0 |
  | W2 | c16 | 3366 / 3457 | 1113 / 1135 | **3.02** ⚠ | **3.05** ⚠ | 280.2 / 24.30 | 171.1 / 7.42 | 0 / 0 |
  | W2 | c32 | 4032 / 4094 | 1256 / 1278 | **3.21** ⚠ | **3.20** ⚠ | 385.4 / 28.72 | 214.1 / 8.21 | 0 / 0 |
  | W3 | isl2048-osl32 | 1265 / 1325 | 414 / 426 | **3.05** ⚠ | **3.11** ⚠ | 520.0 / 24.05 | 185.5 / 7.39 | 0 / 0 |
  | W3 | isl128-osl512 | 11208 / 11298 | 3449 / 3535 | **3.25** ⚠ | **3.20** ⚠ | 99.5 / 21.74 | 49.4 / 6.65 | 0 / 0 |
  | W4 | osl256-std128 | 5598 / 10237 | 2189 / 4165 | 2.56 | 2.46 | 87.8 / 22.68 | 111.6 / 8.52 | 0 / 0 |
  | W5 | isl1024-osl256-c32 | 8089 / 8253 | 2585 / 2710 | **3.13** ⚠ | **3.05** ⚠ | 811.4 / 28.55 | 306.7 / 8.94 | 0 / 0 |
  | W6 | rate1 | 2687 / 3198 | 817 / 1791 | **3.29** ⚠ | 1.79 | 63.2 / 20.66 | 77.4 / 5.83 | 0 / 0 |
  | W6 | rate2 | 3268 / 5215 | 928 / 1522 | **3.52** ⚠ | **3.43** ⚠ | 92.3 / 25.01 | 66.9 / 6.78 | 0 / 0 |
  | W6 | rate2.5 | 3322 / 4352 | 1012 / 1694 | **3.28** ⚠ | 2.57 | 73.6 / 25.59 | 71.3 / 7.41 | 0 / 0 |
  | W6 | rate3 | 3485 / 4210 | 1063 / 1871 | **3.28** ⚠ | 2.25 | 73.1 / 26.87 | 75.9 / 7.77 | 0 / 0 |

  - Range 2.56 (W4) - 3.52 (W6 2 req/s); 14 / 16 above 3x in the average (Stage 17: 3.37-4.94x, all above; Stage 18's
    experiment: 3.43-4.68x)
  - decode step per rank (step log median, ms, steps): 1: 14.49 (22982), 2: 16.70 (6133), 4: 18.34 (8108), 8: 20.80 (1364),
    16: 24.62 (3795); idle rank's empty forwards: decode 14.10 ms, prefill 41.39 ms. One GPU: 11.2 at batch 1
  - at W2 c1 the engine core's iteration is 15.1 ms (step 14.5 ms) and AIPerf's ITL 17.5 ms; one GPU: iteration 11.45 ms,
    ITL 11.42 ms. The 2.4 ms is between the engine core and the client (API server, load balancer); not broken down further
  - prefill share: W1 2.2-5.4 %, W2 c1-c32 2.2 / 4.2 / 5.9 / 8.6 / 13.3 %, W3 46.8 % (isl2048-osl32) / 0.7 %, W4 2.9 %, W5
    12.6 %, W6 3.9-6.6 %
  - causes (README): the batch-1 step is 3.3 ms above one GPU (two expert exchanges and the per-layer host synchronization
    per MoE layer, lock step), the API / load-balancer path, and the whole-prefill stalls. Stage 18's finding: the per-layer
    host synchronization remains; removing it needs the expert kernels to loop over tiles, because launching them on an
    upper-bound grid costs more than the synchronization at medium batch (+1.65 ms `moe_down`, +0.57 ms `moe_gate_up` per
    48 layers at 16 tokens per rank, ~2 ms per decode step at batch 8-16)
- Step 4, README section 5 "Part 4": one table of avg / p99 ratios for Qwen3-4B, 30B one GPU and K = 2, plus the weekly 128K;
  the configurations meeting 3x and the measured causes. Prefill share of each run (time in prefill steps / all steps, from
  the step logs; mean decode batch):

  ```
  Qwen3-4B W1 isl128: prefill share 1.6 % decode mean batch 1.0
  Qwen3-4B W1 isl2048: prefill share 6.7 % decode mean batch 1.0
  Qwen3-4B W1 isl512: prefill share 2.4 % decode mean batch 1.0
  Qwen3-4B W2 c1: prefill share 2.5 % decode mean batch 1.0
  Qwen3-4B W2 c16: prefill share 16.0 % decode mean batch 15.9
  Qwen3-4B W2 c32: prefill share 23.7 % decode mean batch 31.8
  Qwen3-4B W2 c4: prefill share 6.6 % decode mean batch 4.0
  Qwen3-4B W2 c8: prefill share 10.5 % decode mean batch 7.9
  Qwen3-4B W3 isl128-osl512: prefill share 1.0 % decode mean batch 8.0
  Qwen3-4B W3 isl2048-osl32: prefill share 67.8 % decode mean batch 7.8
  Qwen3-4B W4 osl256-std128: prefill share 8.3 % decode mean batch 6.4
  Qwen3-4B W5 isl1024-osl256-c32: prefill share 22.6 % decode mean batch 31.9
  Qwen3-4B W6 rate0.5: prefill share 3.3 % decode mean batch 1.3
  Qwen3-4B W6 rate1.5: prefill share 4.9 % decode mean batch 2.2
  Qwen3-4B W6 rate1: prefill share 4.1 % decode mean batch 1.7
  Qwen3-4B W6 rate2: prefill share 5.9 % decode mean batch 2.7
  Qwen3-30B-A3B W1 isl128: prefill share 2.7 % decode mean batch 1.0
  Qwen3-30B-A3B W1 isl2048: prefill share 7.4 % decode mean batch 1.0
  Qwen3-30B-A3B W1 isl512: prefill share 3.2 % decode mean batch 1.0
  Qwen3-30B-A3B W2 c1: prefill share 3.2 % decode mean batch 1.0
  Qwen3-30B-A3B W2 c16: prefill share 12.6 % decode mean batch 15.9
  Qwen3-30B-A3B W2 c32: prefill share 18.6 % decode mean batch 31.8
  Qwen3-30B-A3B W2 c4: prefill share 7.0 % decode mean batch 4.0
  Qwen3-30B-A3B W2 c8: prefill share 9.0 % decode mean batch 7.9
  Qwen3-30B-A3B W3 isl128-osl512: prefill share 1.0 % decode mean batch 8.0
  Qwen3-30B-A3B W3 isl2048-osl32: prefill share 57.6 % decode mean batch 7.8
  Qwen3-30B-A3B W4 osl256-std128: prefill share 5.9 % decode mean batch 6.4
  Qwen3-30B-A3B W5 isl1024-osl256-c32: prefill share 17.6 % decode mean batch 31.9
  Qwen3-30B-A3B W6 rate1: prefill share 5.8 % decode mean batch 2.1
  Qwen3-30B-A3B W6 rate2.5: prefill share 10.8 % decode mean batch 5.2
  Qwen3-30B-A3B W6 rate2: prefill share 8.8 % decode mean batch 3.8
  Qwen3-30B-A3B W6 rate3: prefill share 12.5 % decode mean batch 6.3
  ```

  - Qwen3-4B (above 3x at W2 c8-c32, W3, W4, W5): the dense decode step is 3.1-3.5x of vLLM's ITL from batch 8 on (11.2 /
    16.6 ms at batch 8 / 32 against 3.61 / 4.77 ms), and prefills stall the decodes (10.5-23.7 % of the step time at W2
    c8-c32, 22.6 % at W5, 67.8 % at W3 isl2048-osl32)
  - Qwen3-30B-A3B (above 3x at W1 isl128 / isl512, W2 c1, W6 1 / 2 / 3 req/s): batch 1, the decode step (11.2 ms against
    3.73 ms, 3.0x); W6, the whole-prefill stalls of Poisson arrivals (ITL 15.8-21.9 ms against 13.0-18.3 ms decode steps at
    batch 2-8). At medium batch the MoE expert kernels are within 3x (2.7x at batch 8 and 32): **this differs from the
    expected cause** (medium-batch MoE expert kernels); no per-kernel breakdown was taken in this stage
- **Part 4 is not met**: 9 / 16 Qwen3-4B, 6 / 16 Qwen3-30B-A3B one-GPU and 14 / 16 K = 2 configurations are above 3x in
  the average; the weekly 128K meets it (2.64x)

## Important decisions
- Stage 0: the copied `README.md` (week_07's) is left unchanged until the documentation stage (as week_07 did with week_04_05's README); it
  still describes week_07 (H100, `week7-hf-cache`, `benchmark/aiperf_results.md`)
- Stage 0 (user decision): YaRN factor 4.0625 instead of 4.0 for the weekly measurement, so that the 131072 + 256 positions lie inside the
  YaRN table (32768 × 4.0625 = 133120); the factor is not in the professor's assignment, 4.0 was the Qwen3 model-card value
- Stage 0: the 128K workload is a new entry of the existing `aiperf_common.WORKLOADS`, run by the existing AIPerf scripts (no new script)
- Stage 3 (user decision): a generation divergence whose HF top1 − top2 gap is exactly `NEAR_TIE` is a near tie: `compare_generation` accepts `gap <= NEAR_TIE` (was `<`), NEAR_TIE stays 0.5, messages say "at most 0.5", CLAUDE.md rule "below or equal to"; evidence (40K step 7) in the `NEAR_TIE` comment of `server/test_inputs.py` and in the Stage 3 output. Other tests not rerun (the change only accepts more cases); README.md (week_07's, unchanged until the documentation stage) still says "below"
- Stage 16: decode tiles from a measured sweep (bitwise-equal outputs), `linear_kernel` by output width, fused q / k / v
  launch for decode reading the three weights (no load-time stacking: `server/` was out of scope)
- Stage 15: expert parallelism for any K from 1 to 8 with contiguous expert ranges whose sizes differ by at most one (the
  first 128 mod K ranks hold one more); K dividing 128 unchanged
- Stage 6 (user decisions): L of MoE models accepts a step over the limit when, at its position or an earlier position of
  the same request, a layer has a router near tie in our logits and our experts there differ from HF fp32's (KV-cache
  dependence); for MoE models L is a sanity check, the MoE module test the strict check (CLAUDE.md)
- Stage 6: MoE references use HF `experts_implementation="eager"`; router near-tie cases are drawn again (2-ulp rule for
  the block, the HF bf16 / fp32 drift rule inside layers); the 30B-A3B-size module case uses moe_intermediate_size 512
  (SQLite blob limit); the MoE design: explicit permuted copy, one-CTA route kernel, 7 launches per layer
- Stage 4: decode (q_len = 1) of the paged / full modes uses split-KV attention: one CTA per (split, KV head, row) with a 16-row query tile (Round A), splits = the largest power of two with batch × kv_heads × splits ≤ SM count and splits ≤ max_blocks (Round B); the merge always runs (also for one split); scratch allocated per decode step (`model_lib.decode_buffers`, batch × 64 splits); `paged_attention_kernel` (prefill) unchanged: its loads already use TMA, so no `assume_divisible` was added (Step 2)
- Stage 3c: on the ALIGN16 path, 32 x 16 x 64 for every m <= 127 in both kernels (benchmark: faster or equal at every m <= 32); the BM 1-16 ALIGN16 instantiations removed; the unaligned path keeps the Stage 3 tiles
- Stage 3b (user decision): variant C — masked loads with `assume_divisible(n, 16)` / `assume_divisible(k, 16)` under a template flag `ALIGN16`, chosen by `with_align16` when `n % 16 == 0 && k % 16 == 0`, Stage 3 kernel otherwise; no padding of m, no latency hints, tiles and W layout unchanged
- Stage 3 (user decision): linear and gate_up_silu tiles only from configurations already measured or compiled (E4, E5, Stage 3 res-usage); `gate_up_silu_kernel<128, 128, 64>` accepted with STACK 512

## Open items
- Stage 9: AIPerf "ProducerReaped" (server_metrics_manager) in the W2 c8 run at K = 2; the request metrics are complete
- Stage 6: for MoE models L is a sanity check under router flips (all 5 steps over the limit accepted by the router
  near-tie rule); the strict check is the MoE module test. `moe_route_kernel` STACK 2016 (smaller steps hang nvcc), 33 % of the MoE kernel
  time in a 512-token prefill and 54 % in decode; `moe_gate_up_kernel<128, 128, 64>` STACK 512
- Stage 19: Part 4 not met (README section 5, Part 4). Removing the per-layer host synchronization of the expert exchange
  needs grouped expert kernels that loop over tiles (Stage 18)
- Our server's 128K TTFT is 11.7x and ITL 27.2x of vLLM after Stage 1 (Stage 0: no first token within 1 hour); the remaining causes
  are in `benchmark/slowdown_analysis.md` (C4, C5, C7)
- Stage 4: the weekly 128K is now within 10x of vLLM (TTFT 2.8x, ITL 2.3x) and W1-W6 too (TTFT 1.0-3.8x, ITL 3.1-4.2x). The decode step
  at batch 1 is 12.85 ms + 0.041 µs per context token: the constant part (linear / MLP kernels, about 12 ms at batch 1) now dominates the ITL;
  the 128K TTFT (29.4 s, 2.8x) is the prefill attention

## Stage 11 output (Part 5: vLLM V1 process architecture, dense model, DP only)
- Branch `final-stage-11-process-arch` from `final` at 0eec6ff, PR [#40](https://github.com/sunnypeony/neu-hpc-for-ai/pull/40) to `final`; status: PR opened. Stage 8 (PR #39) was not yet
  merged into `final` when the branch was made; this stage uses none of its code. The stage table is left for the merge
- Decision P5 (user, recorded in CLAUDE.md): with TP = 1 the model runs inside the engine core process (as vLLM with TP = 1); no
  separate GPU worker process
- Processes as built (`server/dp_launch.py`, 2K + 2 processes under the launcher; K = 1: 4, K = 2: 6):

  ```
  client ──HTTP──> [lb] dp_load_balancer (:8000, round-robin, responses passed through)
                     ├──HTTP──> [api0] dp_api_server (:8001) ─┐  ZMQ PUSH→PULL, full mesh: requests (api, id, prompt ids, max_tokens, ignore_eos)
                     └──HTTP──> [api1] dp_api_server (:8002) ─┼──────────> [engine0] dp_engine_core (GPU 0: Server + Scheduler, full mode)
                                    ^         ^               └──────────> [engine1] dp_engine_core (GPU 1)
                                    │         └─ ZMQ PUSH→PULL, full mesh: token events (id, token, finish_reason), one per token
                                    └─ ZMQ PUB→SUB: list of loads <── [coordinator] dp_coordinator <── ZMQ PUSH→PULL: (engine, load)
  ```

  The API server reuses `http_server.create_app` (request / response handling, streaming, `TextStream`) unchanged, with its
  engine queue replaced by `Engines.put` (tokenize, send to the lowest load: the coordinator's list + requests sent since);
  the engine core reuses `Server` and `Scheduler` unchanged. No existing server file was modified
- Round 1 → round 2 (one fix): in round 1 the engine core sent the token events of an iteration after the whole
  `Scheduler.step()` (prefill + decode), so a new request's first token waited one decode step: TTFT at W2 c1 47.9 ms against
  35.2 ms for the single-process server. Round 2 sends each token as soon as the Scheduler emits it: 33.9 ms. The tables below are round 2
- Correctness, test H (`server/test_http.py`, Qwen3-4B, pool 256, `--max-batch-size 4`) against the load balancer, Modal H200, 2026-11-29:
  K = 1: H PASS, 23 / 23 checks (6 accepted near ties); K = 2: H PASS, 23 / 23 (the same 6 near ties).
  Requests per engine core at K = 2 (from their `[engine<e>] request` log lines): engine0 15, engine1 9; both engine cores
  logged prefill and decode steps. (Round 1: K = 1 and K = 2 also H PASS, K = 2 split 17 / 7.) Also K = 2 on Qwen3-0.6B: H PASS (15 / 9)
- Performance, AIPerf W2 (ISL 512, OSL 128, Qwen3-4B, `--max-batch-size 32 --num-kv-blocks 6400` per engine core, `--log-steps`),
  every configuration exit 0, 0 errors. "Single" is the single-process server (`modal_server_aiperf --mode full`, same flags) run
  the same day on the same image; Stage 4's numbers are in the Stage 4 output. TTFT / ITL in ms (averages), output tok/s:

  | Concurrency | Single TTFT / ITL / tok/s | K = 1 TTFT / ITL / tok/s | K = 2 TTFT / ITL / tok/s | K = 2 / single tok/s |
  |---|---|---|---|---|
  | c1 | 35.2 / 12.86 / 76.6 | 33.9 / 11.93 / 82.5 | 35.9 / 12.07 / 81.4 | 1.06 |
  | c4 | 87.9 / 13.09 / 292.0 | 83.2 / 12.35 / 309.3 | 50.1 / 12.26 / 316.6 | 1.08 |
  | c8 | 164.5 / 13.98 / 527.0 | 157.0 / 13.02 / 564.6 | 83.5 / 12.70 / 600.3 | 1.14 |
  | c16 | 324.9 / 16.43 / 848.0 | 260.2 / 15.11 / 937.3 | 162.6 / 13.34 / 1098.0 | 1.29 |
  | c32 | 657.2 / 18.66 / 1350.6 | 494.4 / 16.84 / 1550.5 | 272.6 / 15.31 / 1800.6 | 1.33 |

  Step logs (median decode step time, median batch; requests per engine core incl. warm-up):

  | Concurrency | Single | K = 1 | K = 2 engine0 | K = 2 engine1 |
  |---|---|---|---|---|
  | c1 | 12.26 ms, 1 | 11.90 ms, 1 | 11.97 ms, 1 (36 requests) | idle (0) |
  | c4 | 12.78 ms, 4 | 12.19 ms, 4 | 12.04 ms, 2 (20) | 11.97 ms, 2 (16) |
  | c8 | 13.64 ms, 8 | 12.83 ms, 8 | 12.57 ms, 4 (23) | 12.39 ms, 4 (17) |
  | c16 | 15.87 ms, 16 | 14.49 ms, 16 | 12.94 ms, 8 (40) | 13.09 ms, 8 (40) |
  | c32 | 18.09 ms, 32 | 15.52 ms, 32 | 14.53 ms, 16 (77) | 14.68 ms, 16 (83) |

  - K = 1 against the single-process server: no regression; TTFT equal or lower, ITL 0.7-1.8 ms lower, throughput 7-15 % higher.
    In the single-process server the uvicorn event loop, tokenization and the per-token detokenization (`TextStream`) run in
    the same Python process as the engine thread and contend for the GIL; the step log shows the engine's own step (inputs,
    forward, logits to the host) slower there (18.09 against 15.52 ms at batch 32). Moving them to the API server process is
    the reason vLLM V1 separates the two. The extra hops (load balancer, ZMQ) cost less than that
  - K = 2: higher throughput from c4 up (1.33x at c32) and much lower TTFT at c ≥ 4 (prefills split over two GPUs). Not 2x at a
    fixed concurrency: AIPerf keeps c requests in flight, so throughput ≈ c / request latency, and with c split over two engine
    cores each decode step only gets shorter by the step's (small) batch dependence (14.5 ms at 16 against 15.5 ms at 32). The
    capacity doubles (2 × 32 sequences), which needs a concurrency above 32 to show. At c1 the second engine core is idle: with one request in
    flight both loads are 0 at every arrival and the tie goes to engine core 0
- Results in `build/aiperf/ours-dp1-Qwen3-4B/W2/`, `ours-dp2-Qwen3-4B/W2/`, `ours-full-Qwen3-4B/W2/` (not committed)
## Stage 8 output (Part 2: two-GPU all-to-all mock)
- Branch `final-stage-8-a2a-mock` (from `final` at 0eec6ff), PR [#39](https://github.com/sunnypeony/neu-hpc-for-ai/pull/39) to `final`; status: PR opened. Developed in parallel with Stage 6; this
  stage only adds `multigpu/a2a_mock.cu` and `modal_jobs/modal_a2a_mock.py`, the NCCL / Open MPI layer of the Modal image
  (`modal_jobs/modal_common.py`) and CLAUDE.md lines. The stage table above is left to the next stage that edits it (avoids a merge
  conflict with the parallel session)
- The "Week 5 - HPC for AI: MPI with CUDA" notebook is not in the repository; its process model is used as specified: one MPI process
  per GPU, NCCL unique id from rank 0 broadcast with `MPI_Bcast`, `ncclCommInitRank`
- Order of the stages: the figure's (dispatch, experts, combine); the assignment text says "combine and then dispatch"
- `multigpu/a2a_mock.cu` (145 lines): figure 1 exactly. Worker 0 holds "Today", "is", "hot" and experts 0, 1; worker 1 holds "I",
  "feel", "happy" and experts 2, 3; hard-wired top-1 routing Today→3, is→3, hot→1, I→2, feel→0, happy→3, gate weights 0.5, 0.75,
  0.25, 1.5, 2.0, 1.25; token g (0..5) is the fp32 vector 10 (g + 1) + j, j = 0..7. Permutation: stable order by expert (hence by
  destination worker) as a host index list, rows gathered by `gather_kernel` (`ct::gather_scatter_view` load along dim 0, 8-row tile,
  unused rows indexed out of bounds → zero); counts exchanged with a grouped `ncclSend` / `ncclRecv` per peer (self included); dispatch
  all-to-all of the rows, their token ids and expert ids; mock experts `expert_kernel` e(x) = (expert + 1) x (CUDA Tile, in place);
  combine all-to-all (the reverse counts); un-permutation and scale in `scatter_kernel` (`ct::gather_scatter_view` masked store to the
  original rows, times the gate weight). Every worker checks all 8 values of its 3 outputs for exact equality with gate (e + 1) x
  computed on the CPU (all values are exact in fp32); `MPI_Allreduce` of the mismatches → exit status 0 iff both workers match
- Result (2026-11-29, Modal `gpu="H200:2"`, `modal run -m modal_jobs.modal_a2a_mock`, exit status 0):

  ```
  worker 0 routing       Today->e3 is->e3 hot->e1
  worker 1 routing       I->e2 feel->e0 happy->e3
  worker 0 permutation   hot Today is
  worker 1 permutation   feel I happy
  worker 0 dispatch      hot->e1 feel->e0
  worker 1 dispatch      Today->e3 is->e3 I->e2 happy->e3
  worker 0 combine       e(hot) e(Today) e(is)
  worker 1 combine       e(feel) e(I) e(happy)
  worker 0 scale         Today=20 is=60 hot=15 matches CPU
  worker 1 scale         I=180 feel=100 happy=300 matches CPU
  ```

  Negative check (temporary edit, not committed: the CPU expectation of "is" with gate 1.75): worker 0 prints MISMATCH and the local
  `modal run` exits with 1
- Image regression: `modal run -m modal_jobs.modal_rmsnorm` on the image with the new layer passes 22 / 22 (max_abs_err 6.25e-02, as before)

## vLLM baselines for Qwen3-30B-A3B (Stage 7a / 10a)
- Branch `final-stage-7a-vllm-moe` from `final` at e3c8010, PR [#42](https://github.com/sunnypeony/neu-hpc-for-ai/pull/42) to `final`; status: PR opened. vLLM only; our MoE server (Stage 6)
  will run the same workloads later. The stage table is left for the merge
- Configurations (vLLM 0.32.0, AIPerf 0.13.0, 2026-11-29/30, Modal, `--max-model-len 4096 --no-enable-prefix-caching`, other defaults):
  - Single GPU: `Qwen/Qwen3-30B-A3B` on one H200 (`modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-30B-A3B
    --workload-name W1,W2,W3,W4,W5`). Weights 56.88 GiB, KV cache 68.81 GiB = 751,584 tokens
  - Two GPUs, DP 2 + EP (`... --gpus 2`: `gpu="H200:2"`, `--data-parallel-size 2 --enable-expert-parallel`, TP 1, flags from
    vLLM 0.32.0 `docs/serving/data_parallel_deployment.md` and `expert_parallel_deployment.md` "Single Node Deployment"). Startup log:
    `Defaulting api_server_count to data_parallel_size (2)`; `Started DP Coordinator process`; engine cores `EngineCore_DP0` /
    `EngineCore_DP1`; `rank 0 in world size 2 is assigned as DP rank 0, ... TP rank 0, ETP rank 0, EP rank 0`; workers
    `Worker_DP0_EP0` / `Worker_DP1_EP1`; `Using AgRsAll2AllManager all2all manager` (the default `allgather_reducescatter`);
    `[EP Rank 0/2] Expert parallelism is enabled. Expert placement strategy: linear. Local/global number of experts: 64/128`
    (only rank 0 logs it; linear placement gives rank 1 experts 64-127); `Using TritonExperts MoE backend`; weights 29.88 GiB
    per GPU, KV cache 1,039,712 tokens per DP rank
  - Checkpoint: vLLM loads `revision=main`, which was commit `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` when it was downloaded
    into the `final-hf-cache` Volume (2026-11-29); our server should load the same commit for a like-for-like comparison
- Workloads W1-W5 of `aiperf_common.WORKLOADS` unchanged (W6 left out until our server's capacity on this model is known); every
  configuration exit 0, 0 errors. Summaries in `build/aiperf/vllm-Qwen3-30B-A3B/` and `build/aiperf/vllm-dp2ep-Qwen3-30B-A3B/` (not committed)
- Single H200:

  | Workload | Configuration | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | Output tok/s | Req/s | Errors |
  |---|---|---|---|---|---|---|
  | W1 | isl128 | 19.7 / 19.3 / 26.0 | 3.718 / 3.716 / 3.750 | 259.0 | 2.023 | 0 |
  | W1 | isl512 | 25.2 / 25.0 / 28.8 | 3.759 / 3.752 / 3.844 | 253.4 | 1.981 | 0 |
  | W1 | isl2048 | 65.9 / 65.4 / 74.6 | 3.815 / 3.815 / 3.839 | 231.7 | 1.811 | 0 |
  | W2 | c1 | 25.4 / 24.9 / 33.4 | 3.754 / 3.751 / 3.801 | 253.8 | 1.985 | 0 |
  | W2 | c4 | 69.9 / 68.3 / 82.2 | 5.370 / 5.333 / 5.590 | 678.9 | 5.307 | 0 |
  | W2 | c8 | 245.5 / 88.4 / 781.8 | 6.928 / 6.683 / 10.513 | 907.9 | 7.094 | 0 |
  | W2 | c16 | 160.2 / 163.4 / 182.0 | 8.114 / 8.082 / 8.697 | 1715.7 | 13.409 | 0 |
  | W2 | c32 | 190.4 / 184.2 / 280.2 | 10.377 / 10.422 / 10.869 | 2708.0 | 21.164 | 0 |
  | W3 | isl2048-osl32 | 228.2 / 237.9 / 298.3 | 8.460 / 8.227 / 11.798 | 518.7 | 16.226 | 0 |
  | W3 | isl128-osl512 | 79.4 / 74.6 / 95.9 | 6.988 / 7.007 / 7.090 | 1120.5 | 2.188 | 0 |
  | W4 | osl256-std128 | 71.4 / 66.6 / 92.1 | 7.614 / 7.806 / 8.302 | 936.1 | 3.835 | 0 |
  | W5 | isl1024-osl256-c32 | 328.0 / 335.0 / 563.1 | 10.886 / 10.828 / 11.663 | 2633.6 | 10.291 | 0 |

  W2 c8 has a TTFT tail in this run (p99 781.8 ms, avg 245.5 ms against p50 88.4 ms; ITL and throughput in line). Rerun 3 times
  (`--workload-name W2 --only c8 --repeat 3`, `W2/c8-r1..r3`): TTFT avg / p50 / p99 125.2 / 110.2 / 174.9, 167.7 / 159.2 / 268.9,
  128.2 / 131.8 / 160.0 ms; ITL avg 6.820, 6.967, 7.008 ms; 1027.3, 967.0, 998.3 tok/s. The tail did not reproduce; use the
  reruns for c8's TTFT
- Two H200, DP 2 + EP:

  | Workload | Configuration | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | Output tok/s | Req/s | Errors |
  |---|---|---|---|---|---|---|
  | W1 | isl128 | 29.5 / 29.1 / 34.9 | 5.053 / 5.053 / 5.135 | 190.1 | 1.485 | 0 |
  | W1 | isl512 | 31.4 / 29.9 / 46.6 | 5.062 / 5.056 / 5.152 | 189.1 | 1.477 | 0 |
  | W1 | isl2048 | 98.9 / 98.6 / 106.4 | 5.122 / 5.117 / 5.187 | 170.3 | 1.331 | 0 |
  | W2 | c1 | 30.3 / 29.7 / 36.7 | 5.065 / 5.069 / 5.140 | 189.5 | 1.481 | 0 |
  | W2 | c4 | 94.1 / 105.6 / 202.0 | 6.219 / 6.381 / 6.828 | 577.3 | 4.511 | 0 |
  | W2 | c8 | 103.5 / 114.1 / 146.0 | 6.732 / 6.532 / 7.429 | 1064.9 | 8.327 | 0 |
  | W2 | c16 | 165.0 / 187.6 / 222.1 | 7.609 / 7.593 / 8.354 | 1802.5 | 14.085 | 0 |
  | W2 | c32 | 193.0 / 222.2 / 288.8 | 8.938 / 8.941 / 10.255 | 3070.2 | 23.993 | 0 |
  | W3 | isl2048-osl32 | 204.8 / 213.9 / 300.4 | 8.040 / 6.856 / 12.252 | 559.5 | 17.501 | 0 |
  | W3 | isl128-osl512 | 51.8 / 49.8 / 92.9 | 6.695 / 6.690 / 6.803 | 1177.4 | 2.300 | 0 |
  | W4 | osl256-std128 | 105.2 / 99.1 / 140.1 | 8.234 / 8.444 / 9.312 | 851.0 | 3.486 | 0 |
  | W5 | isl1024-osl256-c32 | 305.5 / 276.7 / 402.8 | 9.857 / 10.085 / 11.323 | 2899.4 | 11.328 | 0 |

- Reading: the model fits on one H200, so DP 2 + EP pays for the expert all-to-all (allgather / reduce-scatter in every MoE
  layer) and the lock-step forwards of the two ranks: at concurrency 1 ITL is 5.05-5.12 ms against 3.72-3.82 ms on one GPU
  (1.35x slower) and TTFT 1.2-1.5x higher. With more requests in flight it pulls ahead: W2 c32 3070.2 against 2708.0 tok/s (1.13x),
  ITL 8.94 against 10.38 ms; W5 2899.4 against 2633.6 tok/s (1.10x); W2 c8 1064.9 against 907.9-1027.3. W4 is lower on two GPUs
  (851.0 against 936.1 tok/s), likely because its 8 requests with spread output lengths leave small per-rank batches (not
  investigated)

## Stage 7 output (Part 1: our Qwen3-30B-A3B server vs vLLM on one H200)
- Branch `final-stage-7-moe-aiperf` from `final` at 18810c2 (Stage 6 PR #41 and Stage 7a PR #42 merged), PR [#43](https://github.com/sunnypeony/neu-hpc-for-ai/pull/43) to `final`; status: PR
  opened. Measurement only: no change to `kernels/`, `modules/`, `tests/`, `server/` or the Modal scripts. The stage table is left for the merge
- Checkpoint: `Qwen/Qwen3-30B-A3B` is already pinned to `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` in `server.REVISIONS` (Stage 6),
  the commit vLLM loaded in Stage 7a; no change needed
- Our server: `modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-30B-A3B --mode full --log-steps --workload-name <W>
  --max-batch-size 32 --num-kv-blocks 1088` (one H200, plain RoPE; each workload in its own container, 2026-11-30)
  - KV pool: the longest W1-W5 sequence is W1 isl2048 + 128 = 2176 tokens = `blocks_for(2176)` = 34 blocks; 32 x 34 = **1088
    blocks**. Per token 48 layers x 2 (K, V) x 4 KV heads x 128 x 2 bytes = 96 KiB, 6 MiB per 64-token block: **6.375 GiB** (config
    from the pinned snapshot's `config.json`). Weights about 57 GiB (Stage 6 peak 57.6 GiB without the pool)
- vLLM: the Stage 7a single-GPU runs (W1-W5) and a new W6 run at the same rates (`modal_vllm_aiperf --model Qwen/Qwen3-30B-A3B
  --workload-name W6 --rates 1,2,2.5,3`, same image and flags as Stage 7a)
- W6 rates: our W2 c32 throughput on this model is **3.865 req/s**; rates **1, 2, 2.5, 3 req/s** (26-78 % of it; Stage 3 used up to
  74 %), 64 requests each, Poisson arrivals, ISL 512 / OSL 128, run on both servers
- Every configuration of both servers exit 0, 0 errors. TTFT / ITL avg / p50 / p99 in ms; ratios ours / vLLM of the averages:

  | Workload | Configuration | Ours TTFT avg / p50 / p99 (ms) | vLLM TTFT | TTFT ratio (avg) | Ours ITL avg / p50 / p99 (ms) | vLLM ITL | ITL ratio (avg) | Output tok/s ours / vLLM | Req/s ours / vLLM | Errors ours / vLLM |
  |---|---|---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 67.5 / 67.4 / 70.1 | 19.7 / 19.3 / 26.0 | 3.4 | 19.836 / 19.758 / 20.552 | 3.718 / 3.716 / 3.750 | 5.3 | 49.4 / 259.0 | 0.386 / 2.023 | 0 / 0 |
  | W1 | isl512 | 142.4 / 142.4 / 144.0 | 25.2 / 25.0 / 28.8 | 5.6 | 19.829 / 19.765 / 20.548 | 3.759 / 3.752 / 3.844 | 5.3 | 48.1 / 253.4 | 0.376 / 1.981 | 0 / 0 |
  | W1 | isl2048 | 272.3 / 272.2 / 274.4 | 65.9 / 65.4 / 74.6 | 4.1 | 19.863 / 19.860 / 20.039 | 3.815 / 3.815 / 3.839 | 5.2 | 45.8 / 231.7 | 0.358 / 1.811 | 0 / 0 |
  | W2 | c1 | 142.1 / 141.9 / 144.1 | 25.4 / 24.9 / 33.4 | 5.6 | 19.431 / 19.425 / 19.600 | 3.754 / 3.751 / 3.801 | 5.2 | 49.0 / 253.8 | 0.383 / 1.985 | 0 / 0 |
  | W2 | c4 | 411.9 / 494.7 / 500.9 | 69.9 / 68.3 / 82.2 | 5.9 | 26.653 / 26.328 / 29.643 | 5.370 / 5.333 / 5.590 | 5.0 | 134.7 / 678.9 | 1.053 / 5.307 | 0 / 0 |
  | W2 | c8 | 542.1 / 594.6 / 600.1 | 245.5 / 88.4 / 781.8 | 2.2 | 32.616 / 31.883 / 36.194 | 6.928 / 6.683 / 10.513 | 4.7 | 218.4 / 907.9 | 1.707 / 7.094 | 0 / 0 |
  | W2 | c16 | 1012.2 / 1158.8 / 1163.4 | 160.2 / 163.4 / 182.0 | 6.3 | 42.742 / 41.376 / 49.480 | 8.114 / 8.082 / 8.697 | 5.3 | 317.7 / 1715.7 | 2.483 / 13.409 | 0 / 0 |
  | W2 | c32 | 1952.9 / 2010.8 / 2022.0 | 190.4 / 184.2 / 280.2 | 10.3 | 49.794 / 49.967 / 64.092 | 10.377 / 10.422 / 10.869 | 4.8 | 494.6 / 2708.0 | 3.865 / 21.164 | 0 / 0 |
  | W3 | isl2048-osl32 | 1790.0 / 2000.9 / 2012.7 | 228.2 / 237.9 / 298.3 | 7.8 | 39.462 / 32.632 / 87.837 | 8.460 / 8.227 / 11.798 | 4.7 | 84.8 / 518.7 | 2.653 / 16.226 | 0 / 0 |
  | W3 | isl128-osl512 | 278.1 / 303.5 / 307.5 | 79.4 / 74.6 / 95.9 | 3.5 | 35.745 / 35.841 / 37.103 | 6.988 / 7.007 / 7.090 | 5.1 | 220.8 / 1120.5 | 0.431 / 2.188 | 0 / 0 |
  | W4 | osl256-std128 | 271.7 / 173.4 / 633.9 | 71.4 / 66.6 / 92.1 | 3.8 | 36.719 / 37.547 / 39.310 | 7.614 / 7.806 / 8.302 | 4.8 | 194.8 / 936.1 | 0.798 / 3.835 | 0 / 0 |
  | W5 | isl1024-osl256-c32 | 3833.1 / 3950.3 / 3966.8 | 328.0 / 335.0 / 563.1 | 11.7 | 53.162 / 52.660 / 66.949 | 10.886 / 10.828 / 11.663 | 4.9 | 470.8 / 2633.6 | 1.839 / 10.291 | 0 / 0 |
  | W6 | rate1 | 182.4 / 166.1 / 419.9 | 48.9 / 31.8 / 100.3 | 3.7 | 36.782 / 32.463 / 56.524 | 4.489 / 4.188 / 7.325 | 8.2 | 119.6 / 125.1 | 0.935 / 0.978 | 0 / 0 |
  | W6 | rate2 | 223.3 / 172.7 / 563.4 | 65.5 / 67.6 / 134.3 | 3.4 | 54.074 / 50.158 / 73.515 | 5.476 / 4.859 / 9.323 | 9.9 | 222.3 / 247.9 | 1.737 / 1.937 | 0 / 0 |
  | W6 | rate2.5 | 297.1 / 201.2 / 1115.2 | 64.0 / 64.9 / 130.5 | 4.6 | 62.899 / 63.429 / 80.581 | 5.856 / 5.179 / 9.857 | 10.7 | 265.9 / 308.4 | 2.078 / 2.410 | 0 / 0 |
  | W6 | rate3 | 532.0 / 267.4 / 2729.5 | 75.4 / 71.1 / 149.4 | 7.1 | 69.811 / 74.645 / 80.922 | 6.618 / 6.130 / 10.992 | 10.5 | 303.8 / 367.5 | 2.374 / 2.871 | 0 / 0 |

  vLLM's W2 c8 row is the Stage 7a run with its TTFT tail; against the three Stage 7a reruns (TTFT avg 125.2 / 167.7 / 128.2 ms)
  our c8 TTFT ratio is 3.2-4.3 and the ITL ratio 4.7-4.8
- Our decode step time by batch size (step log `step decode`, median over every W1-W5 configuration):

  | Batch | Steps | Median (ms) | p10 / p90 (ms) |
  |---|---|---|---|
  | 1 | 18448 | 19.45 | 19.13 / 19.96 |
  | 2 | 99 | 23.17 | 22.27 / 24.63 |
  | 4 | 1187 | 25.77 | 24.76 / 27.22 |
  | 8 | 4306 | 33.98 | 31.73 / 36.57 |
  | 16 | 630 | 41.18 | 39.29 / 43.50 |
  | 32 | 1900 | 50.51 | 46.87 / 54.49 |

  (Qwen3-4B after Stage 4: 12.2 ms at batch 1, 19.3 ms at 32. Stage 6's nsys: the MoE kernels are 61 % of a decode step at context 512)
- Reading:
  - ITL is 4.7-5.3x vLLM's on every closed-loop workload: the decode step itself (19.5 ms at batch 1 against vLLM's 3.7 ms ITL,
    50.5 ms at batch 32 against 10.4 ms). TTFT is 2.2-7.8x on W1-W4 and **above 10x at high concurrency with long prompts**: W2
    c32 10.3x (1952.9 against 190.4 ms) and W5 11.7x (3833.1 against 328.0 ms), where the queued prompts' prefills (W1: 142 ms
    for one 512-token prompt, 272 ms for 2048) wait behind each other in our one-prefill-batch-per-iteration scheduler
  - W6: ITL 8.2-10.7x vLLM's, worse than the closed-loop ratio, because every arrival costs a whole prefill (median 138-140 ms,
    1.0-1.2 requests per prefill) in the iteration that also decodes the running batch, so every running sequence's next token
    waits for it. Step log at rate 3: 59 prefills x 140 ms over 568 decode iterations = 14.6 ms per iteration, the gap between the
    mean iteration (54.4 ms) and the median decode step (39.2 ms, batch 11). vLLM interleaves prefill chunks with decode
    (chunked prefill), so its ITL stays near its decode step. Request throughput at the offered rates: ours 0.935 / 1.737 / 2.078
    / 2.374, vLLM 0.978 / 1.937 / 2.410 / 2.871 req/s (completed requests over the run time, so our longer latencies lower it)
  - Part 1 sets no ratio target; for Part 0's 10x (P1: whether Part 4's "any workload" includes this model is still pending), W2
    c32 and W5 TTFT and W6 ITL at 2.5 and 3 req/s are above 10x. Candidate work (not done here): the MoE decode kernels
    (`moe_route_kernel`, the grouped GEMM tiles) and chunked prefill in `Scheduler`
- Results in `build/aiperf/ours-full-Qwen3-30B-A3B/W1..W6/` and `build/aiperf/vllm-Qwen3-30B-A3B/W6/` (not committed)

## Stage 10 output (Part 3 / Part 5 measurements: our K-GPU Qwen3-30B-A3B server vs vLLM)
- Branch `final-stage-10-multigpu-aiperf` from `final` at bcd70e3 (Stages 7 and 9 merged), PR [#46](https://github.com/sunnypeony/neu-hpc-for-ai/pull/46) to `final`; status: PR opened. Measurement only: no
  change to `kernels/`, `modules/`, `tests/`, `server/`; changes in `modal_jobs/` (below). The stage table is left for the merge
- Step 1, Stage 9's AIPerf "ProducerReaped" exit: **not CPU starvation**
  - CPU: the Modal container's cgroup quota is 18 CPUs at `gpu="H200:2"` (`cpu.cfs_quota_us` 1800000, `os.cpu_count()` 18;
    `nproc` prints 2 because of `OMP_NUM_THREADS`), 20 at `H200:4`, 86 at `H200:8` (`cpu=32` at `H200:2` gives 48). During the
    smoke configuration (K = 2, W2 c8) the two engine cores use about one CPU each (their wave loops spin), the API servers
    about 0.15 each, AIPerf's processes (dataset manager, record processors, workers) under 0.5 each: 2-8 CPUs in all, far
    below the quota. Measured with a scratch copy of `modal_dp_server.run` sampling `ps` every 5 s (not committed)
  - Cause, AIPerf 0.13.0 (`controller/system_controller.py` `_on_service_reaped`): our server has no Prometheus `/metrics`
    ("Server metrics disabled - no Prometheus endpoints reachable") and there is no DCGM exporter, so the optional
    `server_metrics_manager` and `gpu_telemetry_manager` go idle, stop heartbeating and are dropped after 2 missed ticks
    ("missed heartbeats on 2 consecutive ticks; dropping it"). The server metrics manager is a result producer: if it is
    reaped before it has delivered its (empty) results, AIPerf records a `ProducerReaped` error and exits 1; otherwise "the
    export is unaffected" and it exits 0. A race. The drop appears in almost every earlier run against our server (Stage 7
    W1-W6, Stage 11) and the GPU telemetry drop against vLLM too, all exit 0; only Stage 9's c8 lost the race
  - Change: `aiperf_common.aiperf_command` passes `--no-server-metrics --no-gpu-telemetry` (both servers; only the request
    metrics are used, they are unchanged). No `cpu=` change. The Stage 9 smoke configuration (`--k 2 --workload-name W2 --only
    c8 --max-batch-size 32 --num-kv-blocks 2000`) then exits 0 (0 errors, 19 / 21 requests per engine core)
  - Also in `modal_jobs/`: workload `W2hi` (c64, c128; ISL 512 / OSL 128 as W2) in `aiperf_common.WORKLOADS`;
    `modal_dp_server.py` takes `--rates` (W6) and several comma-separated workloads per server start
- Runs (Modal, 2026-11-30; Qwen3-30B-A3B at `ad44e777...` as in Stage 7; ours `modal_dp_server --k K --max-batch-size 32
  --num-kv-blocks 1088` per engine core (the Stage 7 pool, 6.375 GiB), `--log-steps`): ours K = 1 and K = 2 W1-W6 + W2hi, K = 4
  and K = 8 W2 + W2hi (one run each); vLLM 2 x H200 (DP 2 + EP) W6 + W2hi, 1 x H200 W2hi (W1-W5 of vLLM from Stage 7a). W6 at
  the Stage 7 rates 1, 2, 2.5, 3 req/s. **Every configuration of every run exit 0, 0 errors**
- Part 3 table: ours through the load balancer at K = 2 and K = 1, vLLM on two H200; TTFT / ITL avg / p50 / p99 (ms); ratios
  of the averages (TTFT, ITL, output tok/s); Stage 7's single-process server (one H200) for reference:

  | Workload | Config | Ours K=2 TTFT | Ours K=2 ITL | Ours K=1 TTFT | Ours K=1 ITL | vLLM 2 GPU TTFT | vLLM 2 GPU ITL | tok/s K=2 / K=1 / vLLM2 | K2/vLLM2 TTFT, ITL, tok/s | K2/K1 TTFT, ITL, tok/s | Stage 7 single-process TTFT / ITL / tok/s | errors K2/K1/v2 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 58.5 / 57.1 / 81.5 | 24.26 / 24.29 / 25.56 | 70.7 / 70.4 / 77.4 | 19.73 / 19.52 / 21.87 | 29.5 / 29.1 / 34.9 | 5.05 / 5.05 / 5.14 | 40.7 / 49.6 / 190.1 | 1.98, 4.80, 0.21 | 0.83, 1.23, 0.82 | 67.5 / 19.84 / 49.4 | 0/0/0 |
  | W1 | isl512 | 119.7 / 118.1 / 143.3 | 24.54 / 24.53 / 25.13 | 143.6 / 143.7 / 145.4 | 19.25 / 19.24 / 19.39 | 31.4 / 29.9 / 46.6 | 5.06 / 5.06 / 5.15 | 39.5 / 49.4 / 189.1 | 3.82, 4.85, 0.21 | 0.83, 1.27, 0.80 | 142.4 / 19.83 / 48.1 | 0/0/0 |
  | W1 | isl2048 | 336.1 / 335.8 / 360.6 | 24.83 / 24.86 / 25.50 | 274.4 / 273.9 / 279.8 | 19.49 / 19.40 / 20.15 | 98.9 / 98.6 / 106.4 | 5.12 / 5.12 / 5.19 | 36.7 / 46.5 / 170.3 | 3.40, 4.85, 0.22 | 1.22, 1.27, 0.79 | 272.3 / 19.86 / 45.8 | 0/0/0 |
  | W2 | c1 | 128.6 / 119.2 / 199.1 | 27.93 / 26.17 / 41.80 | 145.9 / 145.7 / 149.3 | 19.84 / 19.80 / 20.21 | 30.3 / 29.7 / 36.7 | 5.06 / 5.07 / 5.14 | 34.8 / 48.0 / 189.5 | 4.24, 5.51, 0.18 | 0.88, 1.41, 0.73 | 142.1 / 19.43 / 49.0 | 0/0/0 |
  | W2 | c4 | 311.4 / 356.0 / 408.5 | 31.58 / 31.40 / 33.75 | 410.3 / 491.8 / 504.7 | 26.89 / 26.21 / 29.97 | 94.1 / 105.6 / 202.0 | 6.22 / 6.38 / 6.83 | 118.3 / 133.7 / 577.3 | 3.31, 5.08, 0.21 | 0.76, 1.17, 0.89 | 411.9 / 26.65 / 134.7 | 0/0/0 |
  | W2 | c8 | 390.5 / 406.9 / 452.2 | 35.05 / 34.69 / 37.69 | 534.5 / 583.9 / 600.9 | 32.33 / 31.62 / 35.85 | 103.5 / 114.1 / 146.0 | 6.73 / 6.53 / 7.43 | 211.3 / 220.4 / 1064.9 | 3.77, 5.21, 0.20 | 0.73, 1.08, 0.96 | 542.1 / 32.62 / 218.4 | 0/0/0 |
  | W2 | c16 | 630.1 / 656.4 / 685.3 | 40.01 / 39.99 / 44.22 | 993.9 / 1044.5 / 1065.3 | 40.51 / 39.95 / 47.52 | 165.0 / 187.6 / 222.1 | 7.61 / 7.59 / 8.35 | 358.2 / 333.3 / 1802.5 | 3.82, 5.26, 0.20 | 0.63, 0.99, 1.07 | 1012.2 / 42.74 / 317.7 | 0/0/0 |
  | W2 | c32 | 1139.9 / 1165.2 / 1206.8 | 47.72 / 47.70 / 55.72 | 1718.0 / 1885.6 / 2037.8 | 47.83 / 47.41 / 60.43 | 193.0 / 222.2 / 288.8 | 8.94 / 8.94 / 10.25 | 568.1 / 524.7 / 3070.2 | 5.90, 5.34, 0.19 | 0.66, 1.00, 1.08 | 1952.9 / 49.79 / 494.6 | 0/0/0 |
  | W3 | isl2048-osl32 | 1314.4 / 1386.6 / 1626.5 | 39.03 / 35.00 / 72.99 | 1748.3 / 1951.4 / 1986.0 | 40.79 / 33.83 / 87.79 | 204.8 / 213.9 / 300.4 | 8.04 / 6.86 / 12.25 | 101.2 / 84.6 / 559.5 | 6.42, 4.85, 0.18 | 0.75, 0.96, 1.20 | 1790.0 / 39.46 / 84.8 | 0/0/0 |
  | W3 | isl128-osl512 | 203.4 / 213.1 / 245.1 | 36.63 / 36.50 / 37.92 | 268.1 / 291.2 / 313.8 | 33.44 / 33.68 / 34.27 | 51.8 / 49.8 / 92.9 | 6.69 / 6.69 / 6.80 | 216.4 / 235.9 / 1177.4 | 3.93, 5.47, 0.18 | 0.76, 1.10, 0.92 | 278.1 / 35.74 / 220.8 | 0/0/0 |
  | W4 | osl256-std128 | 203.0 / 139.1 / 425.0 | 37.29 / 37.79 / 39.44 | 260.2 / 165.4 / 601.9 | 34.90 / 35.60 / 37.33 | 105.2 / 99.1 / 140.1 | 8.23 / 8.44 / 9.31 | 192.2 / 205.3 / 851.0 | 1.93, 4.53, 0.23 | 0.78, 1.07, 0.94 | 271.7 / 36.72 / 194.8 | 0/0/0 |
  | W5 | isl1024-osl256-c32 | 2222.4 / 2280.5 / 2321.7 | 47.70 / 47.48 / 55.52 | 3762.0 / 3867.4 / 3919.6 | 47.10 / 46.53 / 60.57 | 305.5 / 276.7 / 402.8 | 9.86 / 10.08 / 11.32 | 568.9 / 519.0 / 2899.4 | 7.28, 4.84, 0.20 | 0.59, 1.01, 1.10 | 3833.1 / 53.16 / 470.8 | 0/0/0 |
  | W6 | rate1 | 150.9 / 138.2 / 280.1 | 37.24 / 34.83 / 50.61 | 178.5 / 164.2 / 346.9 | 34.61 / 30.78 / 53.87 | 81.6 / 37.8 / 637.1 | 5.99 / 5.27 / 13.67 | 119.1 / 119.5 / 125.0 | 1.85, 6.22, 0.95 | 0.85, 1.08, 1.00 | 182.4 / 36.78 / 119.6 | 0/0/0 |
  | W6 | rate2 | 171.0 / 141.3 / 375.2 | 48.01 / 45.90 / 60.61 | 273.8 / 242.5 / 642.2 | 61.51 / 61.42 / 80.08 | 80.5 / 102.4 / 170.0 | 7.19 / 6.21 / 12.54 | 222.7 / 220.9 / 246.5 | 2.12, 6.68, 0.90 | 0.62, 0.78, 1.01 | 223.3 / 54.07 / 222.3 | 0/0/0 |
  | W6 | rate2.5 | 173.8 / 144.4 / 388.6 | 52.52 / 51.07 / 66.89 | 401.9 / 259.0 / 1881.1 | 68.51 / 68.28 / 85.54 | 79.1 / 98.0 / 170.4 | 7.75 / 6.42 / 13.95 | 269.2 / 261.2 / 306.6 | 2.20, 6.78, 0.88 | 0.43, 0.77, 1.03 | 297.1 / 62.90 / 265.9 | 0/0/0 |
  | W6 | rate3 | 193.7 / 160.4 / 438.3 | 56.01 / 57.33 / 69.64 | 693.8 / 322.4 / 3174.5 | 72.28 / 76.82 / 83.45 | 91.9 / 104.7 / 188.4 | 8.51 / 6.89 / 16.76 | 311.0 / 297.8 / 365.4 | 2.11, 6.58, 0.85 | 0.28, 0.77, 1.04 | 532.0 / 69.81 / 303.8 | 0/0/0 |

- Scaling, W2 + W2hi (ours `--max-batch-size 32` per engine core): output tok/s (TTFT avg / ITL avg ms):

  | Concurrency | ours K=1 | ours K=2 | ours K=4 | ours K=8 | vLLM 1 GPU | vLLM 2 GPU |
  |---|---|---|---|---|---|---|
  | c1 | 48.0 (146 / 19.84) | 34.8 (129 / 27.93) | 40.7 (106 / 23.90) | 43.1 (101 / 22.58) | 253.8 (25 / 3.75) | 189.5 (30 / 5.06) |
  | c4 | 133.7 (410 / 26.89) | 118.3 (311 / 31.58) | 134.8 (232 / 28.04) | 144.4 (188 / 26.41) | 678.9 (70 / 5.37) | 577.3 (94 / 6.22) |
  | c8 | 220.4 (535 / 32.33) | 211.3 (390 / 35.05) | 230.8 (288 / 32.61) | 252.2 (237 / 30.04) | 907.9 (246 / 6.93) | 1064.9 (104 / 6.73) |
  | c16 | 333.3 (994 / 40.51) | 358.2 (630 / 40.01) | 401.5 (479 / 36.33) | 452.1 (359 / 32.78) | 1715.7 (160 / 8.11) | 1802.5 (165 / 7.61) |
  | c32 | 524.7 (1718 / 47.83) | 568.1 (1140 / 47.72) | 678.5 (703 / 41.91) | 752.4 (682 / 37.36) | 2708.0 (190 / 10.38) | 3070.2 (193 / 8.94) |
  | c64 | 457.8 (8984 / 61.22) | 915.5 (1780 / 56.26) | 1090.7 (1010 / 50.99) | 1176.7 (1015 / 46.64) | 3744.9 (333 / 14.55) | 4971.3 (363 / 10.06) |
  | c128 | 454.4 (24329 / 65.89) | 914.3 (8984 / 62.10) | 1147.2 (3162 / 73.82) | 1522.2 (2299 / 59.60) | 5808.1 (395 / 19.00) | 7768.7 (375 / 13.58) |

- Step logs (all configurations of each run; decode step median by batch size, number of steps; empty forwards of the idle
  ranks, `step idle`):

  - K = 1: decode step median ms by batch (steps): 1: 19.37 (19221), 2: 22.18 (675), 4: 26.23 (1809), 8: 32.79 (4469), 16: 40.23 (709), 32: 47.48 (5849)
  - K = 2: decode step median ms by batch (steps): 1: 22.10 (20700), 2: 27.15 (4753), 4: 31.52 (9350), 8: 35.90 (1603), 16: 43.30 (3898), 32: 48.15 (3791)
    - idle prefill: 465 empty forwards, median 109.45 ms, p10 / p90 107.76 / 189.85 ms
    - idle decode: 19173 empty forwards, median 21.29 ms, p10 / p90 21.08 / 21.94 ms
  - K = 4: decode step median ms by batch (steps): 1: 21.50 (6122), 2: 28.58 (4189), 4: 32.91 (2554), 8: 38.15 (1904), 16: 45.16 (2525), 32: 50.13 (1516)
    - idle prefill: 280 empty forwards, median 94.75 ms, p10 / p90 93.11 / 628.64 ms
    - idle decode: 15707 empty forwards, median 20.62 ms, p10 / p90 20.35 / 23.74 ms
  - K = 8: decode step median ms by batch (steps): 1: 24.16 (14373), 2: 31.10 (3310), 4: 33.98 (2034), 8: 41.72 (5091), 16: 47.61 (1407), 32: 47.23 (253)
    - idle prefill: 679 empty forwards, median 90.60 ms, p10 / p90 85.25 / 545.57 ms
    - idle decode: 39895 empty forwards, median 19.99 ms, p10 / p90 19.69 / 23.55 ms

- Reading:
  - **Ours K = 2 against vLLM on two H200**: ITL 4.5-5.5x (corrected after the merge: was 4.5-6.8x, which merged the W6 range), TTFT 1.9-7.3x, output throughput 0.18-0.23x on W1-W5; on W6 the
    throughput follows the offered rate (0.85-0.95x) and ITL is 6.2-6.8x. The gap is our per-step cost: our decode step at
    batch 1 is 22 ms against vLLM's 5 ms ITL
  - **Ours K = 2 against K = 1** (same architecture): at low concurrency K = 2 is slower per token (ITL 1.23-1.41x at W1 and
    W2 c1): every decode step adds the expert exchanges (counts, dispatch, combine per MoE layer: the batch-1 step is 22.1 ms
    against 19.4 ms), and both ranks run every step in lock step. TTFT is lower from c4 on (0.59-0.76x on W2 c4-c32, W3, W5:
    prefills of different requests run on different ranks). At c16-c32 ITL is equal and throughput 1.07-1.10x; at c64 and c128
    K = 2 doubles K = 1 (915 against 458 tok/s) **with the cap of 32 sequences per engine core**: K = 1 queues everything
    above 32 (TTFT 9.0 s and 24.3 s). **Corrected by the addendum below: with `--max-batch-size 128` the gain is only 1.18x
    (c64) and 1.31x (c128); most of the doubling was the cap, not the second GPU.** W6: the arrivals' prefills are split over two ranks (rate 3: TTFT 194 against 694 ms, ITL 56.0 against 72.3 ms)
  - **K = 1 against Stage 7's single process**: close on W1-W5, ITL 0.89-1.03x of Stage 7's (e.g. W2 c32 TTFT 1718 against
    1953 ms, ITL 47.8 against 49.8 ms, 525 against 495 tok/s); W6 at 3 req/s TTFT 694 against 532 ms (p50 322 against 267),
    ITL 72.3 against 69.8 ms
  - **Scaling** (c128, cap 32 per engine core): 454 / 914 / 1147 / 1522 tok/s at K = 1 / 2 / 4 / 8 (2.0x, 2.5x, 3.3x of K = 1;
    these ratios include K = 1's cap: with cap 128, K = 1 reaches 969 tok/s at c128, see the addendum). From K = 2 on, more
    ranks mostly lower the batch per rank (c128 is 64 / 32 / 16 sequences per rank) while every rank pays the exchanges of the
    whole group: the batch-1 step is 2-5 ms above K = 1 (19.4 / 22.1 / 21.5 / 24.2 ms) and the slowest rank sets every step. vLLM: 5808
    on one GPU, 7769 on two (1.34x); our K = 8 reaches 0.26x of vLLM's single GPU at c128
  - **Empty forwards of idle ranks**: at K = 2, 19173 empty decodes (median 21.3 ms) and 465 empty prefills (median 109.5 ms);
    K = 4 15707 / 280 (20.6 / 94.8 ms), K = 8 39895 / 679 (20.0 / 90.6 ms). An empty forward only runs the exchanges, but it
    waits in them for the busy ranks, so its time is the busy ranks' step time (a decode step at small batch, a 512-token
    prefill), not its own cost. At K = 2, 19173 of the 63268 rank-steps of decode (30 %) are empty: an idle GPU in lock step
- Results in `build/aiperf/ours-dp1|dp2|dp4|dp8-Qwen3-30B-A3B/`, `vllm-Qwen3-30B-A3B/W2hi/`, `vllm-dp2ep-Qwen3-30B-A3B/W6|W2hi/`
  (not committed)
- Addendum, batch-size cap at high concurrency (Modal, 2026-11-30; W2hi only, Qwen3-30B-A3B, same flags as above except
  `--max-batch-size 128 --num-kv-blocks 1280` per engine core: 128 sequences x `blocks_for(512 + 128)` = 10 blocks = 1280 blocks,
  6 MiB each = **7.5 GiB** per engine core). Both runs exit 0, 0 errors. The cap-32 rows are the runs above (kept locally in
  `W2hi-mbs32/`):

    | K | Concurrency | Cap | Output tok/s | Req/s | TTFT avg / p50 / p99 (ms) | ITL avg / p50 / p99 (ms) | Errors |
    |---|---|---|---|---|---|---|---|
    | 1 | c64 | 32 | 457.8 | 3.577 | 8983.7 / 10031.5 / 10913.3 | 61.22 / 60.03 / 71.16 | 0 |
    | 1 | c64 | 128 | 737.8 | 5.765 | 3063.0 / 3702.0 / 3987.1 | 63.14 / 57.78 / 85.09 | 0 |
    | 1 | c128 | 32 | 454.4 | 3.551 | 24329.5 / 27308.8 / 29121.9 | 65.89 / 66.06 / 72.32 | 0 |
    | 1 | c128 | 128 | 969.3 | 7.575 | 5161.3 / 6357.9 / 8181.5 | 91.96 / 81.80 / 127.65 | 0 |
    | 2 | c64 | 32 | 915.5 | 7.155 | 1780.1 / 2095.9 / 2328.0 | 56.26 / 53.46 / 68.20 | 0 |
    | 2 | c64 | 128 | 869.0 | 6.792 | 1772.5 / 2117.1 / 2381.2 | 60.10 / 57.76 / 72.54 | 0 |
    | 2 | c128 | 32 | 914.3 | 7.145 | 8984.1 / 10015.0 / 11409.4 | 62.10 / 61.60 / 69.42 | 0 |
    | 2 | c128 | 128 | 1271.3 | 9.935 | 2435.2 / 2921.2 / 4915.5 | 81.79 / 76.87 / 97.61 | 0 |

    - c64: K2/K1 throughput, cap 32 2.00, cap 128 1.18; cap 128 / cap 32: K=1 1.61, K=2 0.95
    - c128: K2/K1 throughput, cap 32 2.01, cap 128 1.31; cap 128 / cap 32: K=1 2.13, K=2 1.39

  - Decode step from the step log (cap 128; median over steps with batch b-2..b): K = 1 **56.53 ms at batch 64** (631 steps),
    **70.63 ms at batch 128** (622 steps); K = 2 (at most 64 per rank at c128) 59.93 ms at batch 64 (1238 rank-steps), 48.98 ms
    at 32. (Cap 32: 47.5 ms at batch 32.)
  - Prefill: with a cap of 128 the arrivals of a closed loop are admitted together, so prefills are large: K = 1 up to 84
    sequences x 512 tokens in one forward (4.8 s), K = 2 34-63 sequences per rank (2.2-4.0 s). Every running sequence waits
    for them, which is why ITL grows with the cap (K = 1 c128 91.96 against 65.89 ms; K = 2 c128 81.79 against 62.10 ms) while
    TTFT falls (K = 1 c128 5.2 s against 24.3 s)
  - **The K = 2 / K = 1 gain does not remain**: 1.18x at c64 and 1.31x at c128 with cap 128, against 2.00x and 2.01x with cap
    32. K = 1 gains 1.61x (c64) and 2.13x (c128) from the larger cap; K = 2 gains 0.95x and 1.39x (c64 with cap 32 already had
    32 per rank, so the cap changes only how many are admitted per prefill). What K = 2 adds over K = 1 at the same cap is
    the split of the prefill and decode work over two GPUs minus the expert exchanges and the lock step (the batch-64 step is
    59.9 ms at K = 2 against 56.5 ms at K = 1)
  - The Stage 10 reading above is corrected in place (the K = 2 / K = 1 and scaling bullets). The K = 4 / 8 scaling runs
    used cap 32 and were not rerun

## Stage 14 output (implementation checks, single-command measurement)
- Branch `final-stage-14-checks` from `final` at fad378a, PR [#47](https://github.com/sunnypeony/neu-hpc-for-ai/pull/47) to `final`; status: PR opened. No kernel change. The stage table is left for the merge
- The "Check Implementation" items, the 962-line example and the 3072 / 1024 measurement are taken from the Stage 14
  instructions; `docs/assignment/Final_project.md` does not contain them
- 1a, no SIMT kernels: `grep` over `kernels/`, `modules/`, `engine/`, `multigpu/`: 23 kernel definitions, all `__tile_global__`
  (kernels/attention.cuh 7: attention, kv_store, kv_attention, paged_store, paged_attention, split_decode, merge_decode;
  moe.cuh 6: topk, route, gather, gate_up, down, combine; model.cuh 2: embedding, last_token; linear, gate_up_silu, rmsnorm,
  rope, add; multigpu/a2a_mock.cu 3: gather, expert, scatter), 0 plain `__global__`; no `threadIdx`, `blockIdx`, `blockDim`,
  `gridDim`, `__shared__`, `__syncthreads`, `__device__`, atomics, `__shfl`, `warpSize`, cooperative groups. Exception: the
  server's greedy choice is torch `logits.argmax(-1)` on the GPU (`Scheduler.emit` and the static-batch loops), one
  `at::native::reduce_kernel<..., ArgMaxOps>` per step; `engine/qwen3_generate.cu` takes the argmax on the host. At load
  time only: torch stacks the MoE experts on the GPU (`model_lib.stack_experts`)
- 1b, no per-token weight copies (Modal H200, nsys 2026.3.1 `--capture-range=cudaProfilerApi -t cuda` around 4 `Scheduler.step()`
  decode steps, 4 sequences at contexts 87-90, after a prefill and 4 warm-up steps; scratch harness, not committed):
  - Qwen3-4B: 20 host-to-device copies (5 per step) totalling 0.001 MB, 4 device-to-host (the argmax ids, 2.5 µs each), 4
    memsets. Kernels: the Tile kernels of the decode step (linear 50.1 % of the kernel time, gate_up_silu 21.3 %, rmsnorm
    20.5 %, add, split_decode, rope, paged_store, merge_decode, embedding, last_token) and torch's argmax reduce (4
    instances, 0.1 %)
  - Qwen3-30B-A3B: the same 20 / 4 / 4 operations, 0.001 MB host to device. Kernels: moe_down 23.4 %, moe_route 22.9 %,
    moe_gate_up 21.0 %, linear 14.0 %, rmsnorm 10.1 %, ..., torch's argmax reduce (4 instances, 0.0 %)
  - The 5 copies per step are `input_ids`, positions, `q_mask` (4 x 1 int64 each), the block table (4 x 2 int32) and
    `seq_lens` (4 int32): 144 bytes per step from the shapes. The weights stay on the GPU from load time
- 1c, line counts (no change): `kernels/*.cuh` 1680 (attention 533, moe 367, model 183, moe_ep 171, decoder_layer 119, linear
  102, mlp 82, rope 64, rmsnorm 40, common 19), `modules/qwen3_model.cu` 145, `engine/` 446 (qwen3_generate.cu 275,
  test_generate.py 108, tokenizer.h 39, qwen3_tokenize.cpp 24), `server/model_lib.py` 362: 2633 in all, against the
  assignment's example of 962 lines (ours also has the KV-cache / paged / split-KV attention, YaRN and the MoE and
  expert-parallel layers)
- 2, single-command measurement: workload `single` in `aiperf_common.WORKLOADS` (one request after one warm-up, ISL 3072, OSL
  1024, concurrency 1, `ignore_eos`, temperature 0), selectable in `modal_server_aiperf.py` and `modal_vllm_aiperf.py`;
  `aiperf_common.save` (the last step of every AIPerf script) prints the TTFT / ITL (avg / p50 / p99) and output tok/s
  table. vLLM runs with `--max-model-len 8192` (3072 + 1024 is exactly its default 4096). Results (Modal H200, 2026-11-30,
  Qwen3-4B; both exit 0, 0 errors, ISL 3072 / OSL 1024 as measured by AIPerf):

  | | TTFT (ms) | ITL (ms) | Output tok/s |
  |---|---|---|---|
  | Ours (`full --max-batch-size 32 --num-kv-blocks 6400`) | 139.9 | 12.663 | 78.2 |
  | vLLM 0.32.0 | 55.5 | 3.542 | 277.7 |
  | Ratio ours / vLLM | 2.52 | 3.58 | 0.28 |

  Consistent with Stage 4's W1 isl2048 (TTFT 2.6x, ITL 3.6x)

## Stage 17 output (Part 4 gap table; parallel MoE route kernel)
- Branch `final-stage-17-route` from `final` at 4b02271, PR [#49](https://github.com/sunnypeony/neu-hpc-for-ai/pull/49) to `final`; status: PR opened. The stage table is left for the merge. Session A's
  decode-tile changes (linear and MoE expert kernels) are not touched: only the route step of `kernels/moe.cuh` and its call
  in `kernels/moe_ep.cuh` change
- Part 4 (the professor's latest instruction, recorded in CLAUDE.md): end-to-end latency within 3x of vLLM for any workload,
  both Qwen3-4B and Qwen3-30B-A3B, multi-GPU at K = 2; the metric is AIPerf's request latency. P1 is decided (removed from the
  pending list)
- Step 1, gap table before this stage (existing AIPerf summaries, no new runs). Request latency ours / vLLM; **cells above 3x
  are bold and marked ⚠**. The Qwen3-4B summaries of Stage 4 and vLLM's W1-W6 are not in this session's `build/aiperf/`
  (other sessions' containers), so their average latency is derived as TTFT + (OSL - 1) x ITL from the PROGRESS.md tables
  (on the 93 measured Qwen3-30B-A3B configurations the formula is within 0.8 % of AIPerf's request latency, mean 0.02 %);
  p99 cannot be derived. W4's OSL is its mean, 256:

  **Qwen3-4B, one H200 (Stage 4 ours, vLLM from Stage 0 / 3; avg request latency derived = TTFT + (OSL - 1) x ITL from the PROGRESS.md tables, p99 not available)**

  | Workload | Configuration | OSL | Ours latency (ms) | vLLM latency (ms) | Ratio avg |
  |---|---|---|---|---|---|
  | W1 | isl128 | 128 | 1581 | 440 | **3.59** ⚠ |
  | W1 | isl512 | 128 | 1605 | 448 | **3.58** ⚠ |
  | W1 | isl2048 | 128 | 1681 | 478 | **3.52** ⚠ |
  | W2 | c1 | 128 | 1593 | 445 | **3.58** ⚠ |
  | W2 | c4 | 128 | 1749 | 477 | **3.67** ⚠ |
  | W2 | c8 | 128 | 1961 | 526 | **3.73** ⚠ |
  | W2 | c16 | 128 | 2416 | 601 | **4.02** ⚠ |
  | W2 | c32 | 128 | 3096 | 777 | **3.98** ⚠ |
  | W3 | isl2048-osl32 | 32 | 1164 | 365 | **3.18** ⚠ |
  | W3 | isl128-osl512 | 512 | 7463 | 1889 | **3.95** ⚠ |
  | W4 | osl256-std128 (OSL mean) | 256 | 3914 | 1028 | **3.81** ⚠ |
  | W5 | isl1024-osl256-c32 | 256 | 6571 | 1682 | **3.91** ⚠ |
  | W6 | 0.5 req/s | 128 | 1684 | 454 | **3.71** ⚠ |
  | W6 | 1.0 req/s | 128 | 1737 | 460 | **3.78** ⚠ |
  | W6 | 1.5 req/s | 128 | 1822 | 465 | **3.92** ⚠ |
  | W6 | 2.0 req/s | 128 | 1887 | 471 | **4.01** ⚠ |
  | weekly | 128K in / 256 out (YaRN) | 256 | 34096 | 12654 | 2.69 |
  | single (Stage 14, measured) | 3072 in / 1024 out | 1024 | 13094 | 3679 | **3.56** ⚠ |

  **Qwen3-30B-A3B, one H200 (Stage 7 ours single process; vLLM Stage 7a, W6 Stage 7); measured request latency**

  | Workload | Configuration | Ours avg / p99 (ms) | vLLM avg / p99 (ms) | Ratio avg | Ratio p99 |
  |---|---|---|---|---|---|
  | W1 | isl128 | 2587 / 2679 | 492 / 498 | **5.26** ⚠ | **5.38** ⚠ |
  | W1 | isl512 | 2660 / 2754 | 502 / 513 | **5.30** ⚠ | **5.37** ⚠ |
  | W1 | isl2048 | 2794 / 2816 | 550 / 559 | **5.08** ⚠ | **5.04** ⚠ |
  | W2 | c1 | 2609 / 2625 | 502 / 510 | **5.20** ⚠ | **5.15** ⚠ |
  | W2 | c4 | 3796 / 3957 | 751 / 778 | **5.05** ⚠ | **5.08** ⚠ |
  | W2 | c8 | 4683 / 4819 | 1125 / 1620 | **4.16** ⚠ | 2.97 |
  | W2 | c16 | 6440 / 6659 | 1190 / 1223 | **5.41** ⚠ | **5.44** ⚠ |
  | W2 | c32 | 8275 / 8399 | 1508 / 1620 | **5.49** ⚠ | **5.18** ⚠ |
  | W3 | isl2048-osl32 | 3012 / 3030 | 490 / 512 | **6.14** ⚠ | **5.92** ⚠ |
  | W3 | isl128-osl512 | 18544 / 19127 | 3650 / 3718 | **5.08** ⚠ | **5.14** ⚠ |
  | W4 | osl256-std128 | 9231 / 16879 | 1930 / 3540 | **4.78** ⚠ | **4.77** ⚠ |
  | W5 | isl1024-osl256-c32 | 17387 / 17512 | 3103 / 3273 | **5.60** ⚠ | **5.35** ⚠ |
  | W6 | rate1 | 4853 / 7339 | 619 / 1001 | **7.84** ⚠ | **7.33** ⚠ |
  | W6 | rate2 | 7090 / 9595 | 761 / 1255 | **9.32** ⚠ | **7.64** ⚠ |
  | W6 | rate2.5 | 8283 / 10449 | 808 / 1316 | **10.26** ⚠ | **7.94** ⚠ |
  | W6 | rate3 | 9398 / 11998 | 916 / 1465 | **10.26** ⚠ | **8.19** ⚠ |

  **Qwen3-30B-A3B, K = 2 (Stage 10 ours through the load balancer; vLLM DP 2 + EP on two H200, Stage 7a / 10); measured request latency**

  | Workload | Configuration | Ours avg / p99 (ms) | vLLM avg / p99 (ms) | Ratio avg | Ratio p99 |
  |---|---|---|---|---|---|
  | W1 | isl128 | 3139 / 3304 | 671 / 683 | **4.68** ⚠ | **4.83** ⚠ |
  | W1 | isl512 | 3236 / 3310 | 674 / 692 | **4.80** ⚠ | **4.78** ⚠ |
  | W1 | isl2048 | 3488 / 3570 | 749 / 756 | **4.66** ⚠ | **4.72** ⚠ |
  | W2 | c1 | 3674 / 5448 | 673 / 684 | **5.46** ⚠ | **7.96** ⚠ |
  | W2 | c4 | 4321 / 4464 | 884 / 962 | **4.89** ⚠ | **4.64** ⚠ |
  | W2 | c8 | 4840 / 4997 | 958 / 1003 | **5.05** ⚠ | **4.98** ⚠ |
  | W2 | c16 | 5711 / 5777 | 1131 / 1156 | **5.05** ⚠ | **5.00** ⚠ |
  | W2 | c32 | 7198 / 7318 | 1328 / 1390 | **5.42** ⚠ | **5.26** ⚠ |
  | W3 | isl2048-osl32 | 2523 / 2713 | 454 / 508 | **5.56** ⚠ | **5.34** ⚠ |
  | W3 | isl128-osl512 | 18923 / 19521 | 3473 / 3539 | **5.45** ⚠ | **5.52** ⚠ |
  | W4 | osl256-std128 | 9278 / 16900 | 2123 / 3973 | **4.37** ⚠ | **4.25** ⚠ |
  | W5 | isl1024-osl256-c32 | 14385 / 14455 | 2819 / 3019 | **5.10** ⚠ | **4.79** ⚠ |
  | W6 | rate1 | 4880 / 6566 | 841 / 1816 | **5.80** ⚠ | **3.62** ⚠ |
  | W6 | rate2 | 6268 / 7827 | 993 / 1701 | **6.31** ⚠ | **4.60** ⚠ |
  | W6 | rate2.5 | 6842 / 8632 | 1063 / 1902 | **6.44** ⚠ | **4.54** ⚠ |
  | W6 | rate3 | 7306 / 8990 | 1173 / 2246 | **6.23** ⚠ | **4.00** ⚠ |

  Every configuration is above 3x except the weekly 128K (2.69x) and one p99 cell (30B one-GPU W2 c8, 2.97x, against vLLM's
  Stage 7a run with a TTFT tail). The latencies are dominated by the decode steps (128-1024 output tokens)
- Step 2, `moe_route_kernel` (one CTA, 256 x 128 one-hot steps, REG 255 / STACK 2016 / SHARED 136224) replaced by three
  kernels over chunks of `MOE_ROUTE_C` = 32 assignments, no atomics (`launch_moe_route<BM>`, used by `launch_qwen3_moe` and
  the expert-parallel layer): `moe_count_kernel` (grid = chunks: each chunk's counts per expert into a chunk table, chunks x
  128 int, new scratch at the end of `moe_ws_i32`), `moe_scan_kernel` (one CTA over the small chunk table in steps of 16
  chunks: totals, offsets, counts, tile count, tile table in steps of 32 tiles, then each chunk's first row per expert in
  place), `moe_scatter_kernel` (grid = chunks: row = the chunk's first row + rank within the chunk; pos, perm). Within an
  expert the rows stay in assignment order, so the permutation is the same as before
  - Resource usage (`cuobjdump -res-usage`): count REG 40 / **STACK 0** / SHARED 1536; scan REG 157 / **STACK 0** / SHARED
    19968; scatter REG 104 / **STACK 0** / SHARED 17408. A scratch benchmark with only the route kernels compiles in 23 s
  - Same permutation, scratch benchmark (not committed: Stage 6's kernel copied verbatim next to `launch_moe_route`, random
    top-8 of 128 routing, Modal H200): pos, perm, counts, tile count and tile table **identical** in all 8 cases (1, 7, 32,
    100, 512, 2047, 3000, 4096 tokens; BM 32, and 128 where `with_moe_tiles` picks it). Time (CUDA events, 200 back-to-back calls):

    | Case | Assignments | BM | Stage 6 kernel (µs) | New (3 kernels, µs) | Speed-up |
    |---|---|---|---|---|---|
    | 30B decode, batch 1 | 8 | 32 | 64.4 | 9.0 | 7.2x |
    | 30B decode, batch 32 | 256 | 32 | 64.5 | 13.0 | 5.0x |
    | 30B prefill, 512 tokens | 4096 | 32 | 793.8 | 33.5 | 23.7x |
    | 30B prefill, 4096 tokens | 32768 | 128 | 6273.4 | 202.0 | 31.1x |

    In the model the Stage 6 kernel took 117 µs per layer at batch 4 (Stage 14's nsys), 48 layers per step
- Step 3, correctness (Modal H200): `Qwen3MoeSparseMoeBlock` **18 / 18** (max abs error 2.56e+2, as Stage 6); EP module test K = 2
  **18 / 18** (same errors); `Qwen3DecoderLayer` 15 / 15 and `Qwen3MoeDecoderLayer` **4 / 4**; `Qwen3ForCausalLM` 10 / 10 and
  `Qwen3MoeForCausalLM` **4 / 4**; Qwen3-30B-A3B `full` phases ours + compare (HF references from the Volume): **D PASS**
  (ours / HF bf16 1.456, as Stage 6 / 9), **E PASS** 7 / 7, **L PASS** (5 steps over 2, all accepted by the router rule: the same
  steps as Stage 6); test H at K = 2 **PASS** (24 / 24 checks, 11 / 13 requests per engine core)
- Step 4, Qwen3-30B-A3B W1-W6 with request latency (Modal H200, 2026-11-30; one H200: `modal_server_aiperf --mode full
  --max-batch-size 32 --num-kv-blocks 1088`, as Stage 7; K = 2: `modal_dp_server --k 2`, same flags, as Stage 10; W6 at 1, 2,
  2.5, 3 req/s; vLLM from Stage 7a / 7 / 10). Every configuration exit 0, 0 errors. "Before" is the Stage 7 / Stage 10 run
  (kept locally in `*-before17/`); **cells above 3x bold and marked ⚠**:

  **Qwen3-30B-A3B, one H200 (single-process `full`): request latency avg / p99 (ms), TTFT / ITL avg (ms)**

  | Workload | Config | Ours Stage 17 latency | Before (Stage 7 / 10) | vLLM | Ratio avg | Ratio p99 | Before ratio avg | Ours TTFT / ITL | Before TTFT / ITL | Errors |
  |---|---|---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 1904 / 2015 | 2587 / 2679 | 492 / 498 | **3.87** ⚠ | **4.05** ⚠ | 5.26 | 55.7 / 14.55 | 67.5 / 19.84 | 0 |
  | W1 | isl512 | 1918 / 1929 | 2660 / 2754 | 502 / 513 | **3.82** ⚠ | **3.76** ⚠ | 5.30 | 102.7 / 14.30 | 142.4 / 19.83 | 0 |
  | W1 | isl2048 | 1972 / 2002 | 2794 / 2816 | 550 / 559 | **3.58** ⚠ | **3.58** ⚠ | 5.08 | 125.8 / 14.54 | 272.3 / 19.86 | 0 |
  | W2 | c1 | 1927 / 1975 | 2609 / 2625 | 502 / 510 | **3.84** ⚠ | **3.87** ⚠ | 5.20 | 104.0 / 14.36 | 142.1 / 19.43 | 0 |
  | W2 | c4 | 3000 / 3174 | 3796 / 3957 | 751 / 778 | **3.99** ⚠ | **4.08** ⚠ | 5.05 | 285.4 / 21.38 | 411.9 / 26.65 | 0 |
  | W2 | c8 | 3733 / 3857 | 4683 / 4819 | 1125 / 1620 | **3.32** ⚠ | 2.38 | 4.16 | 272.9 / 27.25 | 542.1 / 32.62 | 0 |
  | W2 | c16 | 5028 / 5219 | 6440 / 6659 | 1190 / 1223 | **4.22** ⚠ | **4.27** ⚠ | 5.41 | 451.3 / 36.04 | 1012.2 / 42.74 | 0 |
  | W2 | c32 | 6247 / 6398 | 8275 / 8399 | 1508 / 1620 | **4.14** ⚠ | **3.95** ⚠ | 5.49 | 824.3 / 42.71 | 1952.9 / 49.79 | 0 |
  | W3 | isl2048-osl32 | 1698 / 1738 | 3012 / 3030 | 490 / 512 | **3.46** ⚠ | **3.40** ⚠ | 6.14 | 741.3 / 30.89 | 1790.0 / 39.46 | 0 |
  | W3 | isl128-osl512 | 14934 / 15273 | 18544 / 19127 | 3650 / 3718 | **4.09** ⚠ | **4.11** ⚠ | 5.08 | 198.3 / 28.84 | 278.1 / 35.74 | 0 |
  | W4 | osl256-std128 | 7423 / 13566 | 9231 / 16879 | 1930 / 3540 | **3.85** ⚠ | **3.83** ⚠ | 4.78 | 171.0 / 29.74 | 271.7 / 36.72 | 0 |
  | W5 | isl1024-osl256-c32 | 13451 / 13745 | 17387 / 17512 | 3103 / 3273 | **4.34** ⚠ | **4.20** ⚠ | 5.60 | 1563.3 / 46.63 | 3833.1 / 53.16 | 0 |
  | W6 | rate1 | 3286 / 5099 | 4853 / 7339 | 619 / 1001 | **5.31** ⚠ | **5.09** ⚠ | 7.84 | 121.7 / 24.92 | 182.4 / 36.78 | 0 |
  | W6 | rate2 | 4657 / 6582 | 7090 / 9595 | 761 / 1255 | **6.12** ⚠ | **5.24** ⚠ | 9.32 | 140.0 / 35.58 | 223.3 / 54.07 | 0 |
  | W6 | rate2.5 | 5535 / 7521 | 8283 / 10449 | 808 / 1316 | **6.85** ⚠ | **5.72** ⚠ | 10.26 | 151.2 / 42.39 | 297.1 / 62.90 | 0 |
  | W6 | rate3 | 6333 / 8108 | 9398 / 11998 | 916 / 1465 | **6.91** ⚠ | **5.53** ⚠ | 10.26 | 177.7 / 48.47 | 532.0 / 69.81 | 0 |
  - decode step median (Stage 17): 1: 14.17, 2: 17.07, 4: 20.75, 8: 28.06, 16: 35.76, 32: 44.14
  - decode step median (before): 1: 19.45, 2: 23.17, 4: 25.77, 8: 33.98, 16: 41.18, 32: 50.51

  **Qwen3-30B-A3B, K = 2 (load balancer; vLLM DP 2 + EP): request latency avg / p99 (ms), TTFT / ITL avg (ms)**

  | Workload | Config | Ours Stage 17 latency | Before (Stage 7 / 10) | vLLM | Ratio avg | Ratio p99 | Before ratio avg | Ours TTFT / ITL | Before TTFT / ITL | Errors |
  |---|---|---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 2585 / 2840 | 3139 / 3304 | 671 / 683 | **3.85** ⚠ | **4.16** ⚠ | 4.68 | 51.6 / 19.95 | 58.5 / 24.26 | 0 |
  | W1 | isl512 | 2626 / 2768 | 3236 / 3310 | 674 / 692 | **3.90** ⚠ | **4.00** ⚠ | 4.80 | 79.1 / 20.06 | 119.7 / 24.54 | 0 |
  | W1 | isl2048 | 2756 / 3092 | 3488 / 3570 | 749 / 756 | **3.68** ⚠ | **4.09** ⚠ | 4.66 | 183.8 / 20.26 | 336.1 / 24.83 | 0 |
  | W2 | c1 | 2674 / 2971 | 3674 / 5448 | 673 / 684 | **3.97** ⚠ | **4.34** ⚠ | 5.46 | 82.7 / 20.41 | 128.6 / 27.93 | 0 |
  | W2 | c4 | 3456 / 3538 | 4321 / 4464 | 884 / 962 | **3.91** ⚠ | **3.68** ⚠ | 4.89 | 200.7 / 25.64 | 311.4 / 31.58 | 0 |
  | W2 | c8 | 4055 / 4132 | 4840 / 4997 | 958 / 1003 | **4.23** ⚠ | **4.12** ⚠ | 5.05 | 224.9 / 30.16 | 390.5 / 35.05 | 0 |
  | W2 | c16 | 4660 / 4794 | 5711 / 5777 | 1131 / 1156 | **4.12** ⚠ | **4.15** ⚠ | 5.05 | 300.3 / 34.33 | 630.1 / 40.01 | 0 |
  | W2 | c32 | 5757 / 5986 | 7198 / 7318 | 1328 / 1390 | **4.34** ⚠ | **4.31** ⚠ | 5.42 | 475.7 / 41.60 | 1139.9 / 47.72 | 0 |
  | W3 | isl2048-osl32 | 1528 / 1597 | 2523 / 2713 | 454 / 508 | **3.37** ⚠ | **3.14** ⚠ | 5.56 | 596.4 / 30.08 | 1314.4 / 39.03 | 0 |
  | W3 | isl128-osl512 | 15595 / 15740 | 18923 / 19521 | 3473 / 3539 | **4.49** ⚠ | **4.45** ⚠ | 5.45 | 148.0 / 30.23 | 203.4 / 36.63 | 0 |
  | W4 | osl256-std128 | 7649 / 14005 | 9278 / 16900 | 2123 / 3973 | **3.60** ⚠ | **3.52** ⚠ | 4.37 | 127.9 / 30.94 | 203.0 / 37.29 | 0 |
  | W5 | isl1024-osl256-c32 | 11744 / 12019 | 14385 / 14455 | 2819 / 3019 | **4.17** ⚠ | **3.98** ⚠ | 5.10 | 890.4 / 42.57 | 2222.4 / 47.70 | 0 |
  | W6 | rate1 | 3738 / 4936 | 4880 / 6566 | 841 / 1816 | **4.44** ⚠ | 2.72 | 5.80 | 96.8 / 28.68 | 150.9 / 37.24 | 0 |
  | W6 | rate2 | 4669 / 5934 | 6268 / 7827 | 993 / 1701 | **4.70** ⚠ | **3.49** ⚠ | 6.31 | 105.5 / 35.94 | 171.0 / 48.01 | 0 |
  | W6 | rate2.5 | 5246 / 6366 | 6842 / 8632 | 1063 / 1902 | **4.94** ⚠ | **3.35** ⚠ | 6.44 | 116.3 / 40.40 | 173.8 / 52.52 | 0 |
  | W6 | rate3 | 5590 / 7082 | 7306 / 8990 | 1173 / 2246 | **4.76** ⚠ | **3.15** ⚠ | 6.23 | 124.2 / 43.04 | 193.7 / 56.01 | 0 |
  - decode step median (Stage 17): 1: 16.57, 2: 21.58, 4: 25.88, 8: 30.41, 16: 37.56
  - decode step median (before): 1: 22.08, 2: 27.26, 4: 31.54, 8: 36.04, 16: 43.32

  - The batch-1 decode step falls by 5.3 ms (19.45 to 14.17 ms one GPU, 22.08 to 16.57 ms per rank at K = 2): the route
    kernel's 48 x (117 - ~9) µs. TTFT falls most where prefills are long (W5 one GPU 3833 to 1563 ms, W3 isl2048 1790 to
    741 ms): the Stage 6 kernel took 0.79 ms per layer at 512 tokens and 6.3 ms at 4096
  - **Part 4 is still not met**: request latency 3.3-4.3x of vLLM on W1-W5 at one GPU (was 4.2-6.1x) and 3.4-4.5x at K = 2
    (was 4.4-5.6x); W6 5.3-6.9x at one GPU (was 7.8-10.3x), 4.4-4.9x at K = 2 (was 5.8-6.4x). Only two p99 cells are below
    3x (one GPU W2 c8 2.38 against vLLM's tail run; K = 2 W6 rate 1, 2.72). The remaining gap is the decode step (14.2 ms at
    batch 1 against vLLM's 3.7 ms ITL; session A's decode tiles) and, for W6, the whole-prefill stalls (no chunked prefill)
- Qwen3-4B was not rerun (no change to its code path in this stage)

## Stage 18 output (experiment, not to be merged: expert-parallel exchange without a host synchronization per layer)
- Branch `final-stage-18-ep-nosync` from `final` at cd49df0 (Stage 17 merged), PR [#50](https://github.com/sunnypeony/neu-hpc-for-ai/pull/50) to `final`; status: **closed without merging** (user
  decision); the code stays on that branch, this section reaches `final` through branch `final-stage-18-record`, PR [#53](https://github.com/sunnypeony/neu-hpc-for-ai/pull/53). The stage table
  is left for the merge. Session A's expert GEMM tiles (`moe_gate_up_kernel`, `moe_down_kernel`, `with_moe_tiles`) are not changed (only
  called). **Result: an experiment, not merged** (follow-up below): faster at 1-4 tokens per rank, ~2 ms slower per decode
  step at 8-16, and the cause (the upper-bound grid) cannot be removed without changing the grouped expert kernels
- Correction to Stage 17: its test H at K = 2 has **23 / 23** checks (11 / 13 requests per engine core), not "24 / 24": that
  count included the final `H PASS` summary line (test H has 23 checks, as in Stage 11)
- Step 1, `launch_qwen3_moe_ep` (`kernels/moe_ep.cuh`): the two `cudaMemcpy` of the counts to the host and the four copies of
  the host-built tile table per MoE layer (Stage 9) are gone; the only host copies left in the forward are the per-iteration
  all-reduce of the wave loop. Design:
  - every transfer is sized from cap = `ep_rows` / K = (the largest token count of the forward over the ranks, already in
    the wave's all-reduce) x top_k rows per peer, the same on every rank; the counts exchange is unchanged (sizes known);
  - `ep_offsets_kernel` (one CTA) computes each peer's first row in the expert-ordered rows from the counts, `ep_pack_kernel`
    packs the rows for peer p into slot p of a padded send buffer; every rank sends cap rows to and receives cap rows from
    every peer (slot source x cap; only the first received-count rows of a slot are valid);
  - `ep_tiles_kernel` (one CTA, a 256-wide segment tile, the route scan's owner search) builds the tile table of the
    received (source, local expert) segments on the device; the grouped kernels run on an upper-bound grid whose CTAs past
    the tile count exit (their existing `g < num_tiles` check);
  - the results return in the same slots and `ep_pack_kernel<false>` unpacks them into the permuted order before the
    unchanged combine. Buffers: `moe_ep_bf16` gains the padded slot buffer (rows x hidden), `moe_ep_i32` a tile table for
    ceil(rows / 32) + 2E tiles and the peer offsets
  - Exchanged bytes per MoE layer at K = 2 (hidden 2048, bf16; one slot = cap x 4 KiB; counts 64 ints = 256 B per peer):

    | Per-rank tokens | cap (rows) | Slot per peer, each direction | Rows to the other GPU, dispatch + combine | Stage 17 with uniform routing (about cap / 2 rows each way) |
    |---|---|---|---|---|
    | decode 1 | 8 | 32 KiB | 64 KiB | about 32 KiB |
    | decode 32 | 256 | 1 MiB | 2 MiB | about 1 MiB |
    | prefill 512 | 4096 | 16 MiB | 32 MiB | about 16 MiB |
    | prefill 4096 | 32768 | 128 MiB | 256 MiB | about 128 MiB |

    The padding sends K x the expected rows (2x at K = 2) to the other GPU; the slot to itself is a local copy by NCCL
- Grid bound, two rounds: round A used ceil(K x cap / BM) + K x local tiles: 129 tiles at decode batch 1 (6192 `gate_up` and
  16512 `down` CTAs per layer, nearly all exiting at once) and a **slower** batch-1 decode step (19.41 ms per rank against
  Stage 17's 16.60). Round B uses `moe_max_tiles(K x cap, K x local)` = ceil(rows / BM) + min(segments, rows) (an empty
  segment has no tile): 17 tiles at batch 1. Values are unchanged by the grid (round A's measurement is not repeated here;
  its W1-W5 ratios were 3.8-4.8x)
- Step 2, correctness (Modal H200, round B code where noted): EP module test **K = 2 18 / 18 with every case's max abs error
  identical to Stage 17** (rounds A and B), **K = 3 18 / 18** (43 / 43 / 42 experts; round A); test H at K = 2 **PASS** 23 / 23
  (11 / 13 requests per engine core; round A); K = 1 unchanged: Qwen3-30B-A3B `full` ours + compare **D PASS** 1.456, **E PASS**
  7 / 7, **L PASS** (5 over, 5 accepted), identical to Stages 6 / 9 / 17 (round A; K = 1 does not use the EP layer)
- Step 3, K = 2 measurements (round B; `modal_dp_server --k 2 --max-batch-size 32 --num-kv-blocks 1088`, W6 at 1, 2, 2.5,
  3 req/s; all 16 configurations exit 0, 0 errors; 504 / 508 requests per engine core). Request latency against vLLM DP 2 + EP
  on two H200 and against Stage 17; **cells above 3x bold and marked ⚠**:

  | Workload | Config | Stage 18 latency avg / p99 (ms) | Stage 17 | vLLM 2 x H200 | Ratio avg | Ratio p99 | Stage 17 ratio avg | Stage 18 TTFT / ITL | Stage 17 TTFT / ITL | Errors |
  |---|---|---|---|---|---|---|---|---|---|---|
  | W1 | isl128 | 2454 / 2602 | 2585 / 2840 | 671 / 683 | **3.66** ⚠ | **3.81** ⚠ | 3.85 | 51.1 / 18.92 | 51.6 / 19.95 | 0 |
  | W1 | isl512 | 2453 / 2565 | 2626 / 2768 | 674 / 692 | **3.64** ⚠ | **3.70** ⚠ | 3.90 | 60.2 / 18.85 | 79.1 / 20.06 | 0 |
  | W1 | isl2048 | 2619 / 3090 | 2756 / 3092 | 749 / 756 | **3.50** ⚠ | **4.09** ⚠ | 3.68 | 146.0 / 19.48 | 183.8 / 20.26 | 0 |
  | W2 | c1 | 2422 / 2548 | 2674 / 2971 | 673 / 684 | **3.60** ⚠ | **3.73** ⚠ | 3.97 | 59.1 / 18.61 | 82.7 / 20.41 | 0 |
  | W2 | c4 | 3246 / 3583 | 3456 / 3538 | 884 / 962 | **3.67** ⚠ | **3.73** ⚠ | 3.91 | 139.6 / 24.46 | 200.7 / 25.64 | 0 |
  | W2 | c8 | 4042 / 4148 | 4055 / 4132 | 958 / 1003 | **4.22** ⚠ | **4.13** ⚠ | 4.23 | 193.2 / 30.31 | 224.9 / 30.16 | 0 |
  | W2 | c16 | 5118 / 5159 | 4660 / 4794 | 1131 / 1156 | **4.52** ⚠ | **4.46** ⚠ | 4.12 | 321.2 / 37.77 | 300.3 / 34.33 | 0 |
  | W2 | c32 | 6188 / 6290 | 5757 / 5986 | 1328 / 1390 | **4.66** ⚠ | **4.52** ⚠ | 4.34 | 515.9 / 44.67 | 475.7 / 41.60 | 0 |
  | W3 | isl2048-osl32 | 1555 / 1623 | 1528 / 1597 | 454 / 508 | **3.43** ⚠ | **3.19** ⚠ | 3.37 | 596.1 / 30.98 | 596.4 / 30.08 | 0 |
  | W3 | isl128-osl512 | 15261 / 15386 | 15595 / 15740 | 3473 / 3539 | **4.39** ⚠ | **4.35** ⚠ | 4.49 | 115.0 / 29.64 | 148.0 / 30.23 | 0 |
  | W4 | osl256-std128 | 7817 / 14301 | 7649 / 14005 | 2123 / 3973 | **3.68** ⚠ | **3.60** ⚠ | 3.60 | 116.7 / 31.63 | 127.9 / 30.94 | 0 |
  | W5 | isl1024-osl256-c32 | 12474 / 12745 | 11744 / 12019 | 2819 / 3019 | **4.43** ⚠ | **4.22** ⚠ | 4.17 | 888.6 / 45.44 | 890.4 / 42.57 | 0 |
  | W6 | rate1 | 3568 / 4832 | 3738 / 4936 | 841 / 1816 | **4.24** ⚠ | 2.66 | 4.44 | 82.6 / 27.45 | 96.8 / 28.68 | 0 |
  | W6 | rate2 | 4476 / 5656 | 4669 / 5934 | 993 / 1701 | **4.51** ⚠ | **3.33** ⚠ | 4.70 | 88.3 / 34.56 | 105.5 / 35.94 | 0 |
  | W6 | rate2.5 | 4969 / 6165 | 5246 / 6366 | 1063 / 1902 | **4.68** ⚠ | **3.24** ⚠ | 4.94 | 91.4 / 38.41 | 116.3 / 40.40 | 0 |
  | W6 | rate3 | 5291 / 6426 | 5590 / 7082 | 1173 / 2246 | **4.51** ⚠ | 2.86 | 4.76 | 92.9 / 40.94 | 124.2 / 43.04 | 0 |

  - Decode step per rank (step log median, ms, by batch): Stage 18 1: **15.33**, 2: 20.25, 4: 25.58, 8: 32.50, 16: 39.51;
    Stage 17 1: 16.60, 2: 21.49, 4: 25.86, 8: 30.39, 16: 37.55 (one GPU after Stage 17: 14.17 at batch 1). Empty forwards of
    idle ranks: decode 14.48 ms (Stage 17 15.76), prefill 49.64 ms (69.13)
  - Reading: removing the per-layer host synchronization saves 1.3 ms per decode step at batch 1 (16.60 to 15.33 ms; 1.16 ms
    above one GPU remain: the exchanges and the four small kernels per layer) and helps up to batch 4, and prefill TTFT
    (W2 c4 200.7 to 139.6 ms, W3 isl128-osl512 148.0 to 115.0 ms); at batch 8-16 per rank the step is ~2 ms **slower** than
    Stage 17: the padded slots double the rows sent to the other GPU and the grid bound grows with the padded rows. Request
    latency: better on W1, W2 c1-c4, W3, W6 (e.g. W2 c1 3.97x to 3.60x, W6 3 req/s 4.76x to 4.51x), worse on W2 c16 / c32,
    W4, W5 (W2 c32 4.34x to 4.66x)
  - **Part 4 at K = 2 is not met**: request latency 3.4-4.7x of vLLM on W1-W5 and 4.2-4.7x on W6 (p99 below 3x only on W6 1
    and 3 req/s). The decode step itself (15.3 ms at batch 1 against vLLM's 5 ms ITL on two GPUs) remains the main gap
  - Possible next step (not done): choose per forward between this path and Stage 17's synchronized path by the host-known
    bound (e.g. padded for small cap, exact sizes above), so that large batches do not pay for the padding
- Results in `build/aiperf/ours-dp2-Qwen3-30B-A3B/` (round B), `...-stage18a/` (round A), `...-stage17/` (not committed)
- Follow-up (time-boxed): where the batch 8-16 regression goes. Scratch benchmark (not committed): 48 expert-parallel MoE
  layers back to back with one synchronization (`launch_qwen3_moe_ep`, 30B shapes: 128 experts, hidden 2048, inter 768, top 8,
  random weights), built against `final`'s (Stage 17) and this branch's `moe_ep.cuh`, two ranks on 2 H200, nsys of 3 steps
  (rank 0, per step of 48 layers):

  | | Stage 17, 16 tokens / rank | Stage 18, 16 tokens / rank | Difference | Stage 17, 1 token | Stage 18, 1 token |
  |---|---|---|---|---|---|
  | Wall time, 48 layers (no profiler) | 41.74 ms | 43.33 ms | **+1.6 ms** | 11.53 ms | 9.62 ms |
  | `moe_down` (48 launches) | 18116 µs | 19767 µs | **+1651** | 1345 | 1691 |
  | `moe_gate_up` (48) | 16427 µs | 17001 µs | **+574** | 1227 | 1412 |
  | NCCL kernels (144) | 2016 µs | 3216 µs | +1200 | 4440 | 5404 |
  | `ep_tiles` + `ep_pack` x 2 + `ep_offsets` (192 launches) | - | 762 µs | +762 | - | 405 |
  | Host copies (96 D2H + 192 H2D) | 393 µs | 0 | -393 | 383 | 0 |
  | GPU idle (span - busy) | 4130 µs | 1901 µs | -2229 | 4036 | 1087 |

  - The 2 ms is mostly the **upper-bound grid** of the grouped expert kernels, not the padded traffic: at 16 tokens per
    rank the bound is ceil(256 / 32) + min(128 segments, 256) = 136 tiles against about 81 non-empty segments (about 128
    received rows over 128 (source, expert) segments), so about 55 extra tile rows x 128 column blocks (`down`) / 48
    (`gate_up`) = about 7000 / 2600 extra CTAs per layer that start and exit; their cost (+1651 / +574 µs per step) follows
    the 128 : 48 column ratio. NCCL time also grows (+1.2 ms; it includes waiting for the peer), and the four new kernels
    add 0.76 ms; the removed host synchronization saves 2.6 ms (idle and copies). At 1 token the saving wins (-1.9 ms)
  - Not fixable within the follow-up's limits: the tile count exists only on the device, `min(segments, rows)` is already
    the tightest bound the host knows, and a tighter launch needs a change to the grouped kernels (e.g. a persistent loop
    over tiles; session A's kernels). Merging the four small kernels would save at most their 0.4-0.8 ms
  - Option for the user (not done): select the path per forward from the host-known cap: this no-sync path while the largest
    per-rank token count is at most 4 (where it was faster: 15.33 against 16.60 ms at batch 1), Stage 17's exact path above
