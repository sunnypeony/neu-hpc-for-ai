# Progress

Follow-up assignment of `week_04_05`: KV cache, PagedAttention and continuous batching on the Qwen3 CUDA Tile inference engine,
measured on an H100 with AIPerf against vLLM (Qwen/Qwen3-4B; development with Qwen/Qwen3-0.6B).

Based on `week_04_05` at commit `e4877bc4a2d2de03f8e86c26fbd084196be588a1` ("Merge pull request #21 from sunnypeony/week_04_05-stage-13-rename",
the head of the `week_04_05` branch). The main branch `week_07` was created at that commit; `week_07/` is a plain copy of `week_04_05/` at that commit.
The history of the earlier stages is in `week_04_05/PROGRESS.md`.
Status values: Not started / In progress / PR opened / Merged.

| Stage | Branch | Content | PR | Status |
|---|---|---|---|---|
| 0 | week_07-stage-0-setup | Environment and rules: copy `week_04_05/` to `week_07/`, update CLAUDE.md, switch to H100 / sm_90 and rerun the regression tests, vLLM + AIPerf smoke test (Qwen3-0.6B) | [#23](https://github.com/sunnypeony/neu-hpc-for-ai/pull/23) | Merged |
| 1 | week_07-stage-1-server | OpenAI-compatible HTTP server and the `baseline` mode; our server connected to AIPerf | [#25](https://github.com/sunnypeony/neu-hpc-for-ai/pull/25) | Merged |
| 2 | week_07-stage-2-kv | KV cache (`kv` mode) | [#26](https://github.com/sunnypeony/neu-hpc-for-ai/pull/26) | Merged |
| 3 | week_07-stage-3-paged | PagedAttention (`paged` mode) | [#27](https://github.com/sunnypeony/neu-hpc-for-ai/pull/27) | Merged |
| 4 | week_07-stage-4-full | Continuous batching (`full` mode) | [#28](https://github.com/sunnypeony/neu-hpc-for-ai/pull/28) | Merged |
| 5 | week_07-stage-5-aiperf | AIPerf measurements (Qwen3-4B, H100): vLLM and our server in every mode | [#29](https://github.com/sunnypeony/neu-hpc-for-ai/pull/29) | Merged |
| 6 | week_07-stage-6-docs | Documentation (README rewritten, results corrections) and submission | [#30](https://github.com/sunnypeony/neu-hpc-for-ai/pull/30) | Final submission (this PR) |

## Stage 0 output
- Branches: `week_07` created from `origin/week_04_05` (`e4877bc`) and pushed without new commits; `week_07-stage-0-setup` from `week_07`
- `week_07/`: plain copy (`cp -r`) of `week_04_05/`; `week_04_05/` not modified. This file replaces the copied `PROGRESS.md`; the copied `README.md` is
  left unchanged until Stage 6
- `CLAUDE.md`: new goal, `week_07` directory and Git rules, the four server modes, hard requirements, OpenAI-compatible server, the per-step log exception,
  H100 / sm_90 toolchain and the vLLM / AIPerf configuration
- `modal_jobs/modal_common.py`: `GPU = "H100"`, `-arch=sm_90` for libraries and executables, `WORKDIR = "/root/week_07"`; `compile_and_run` regenerates the
  test database in the container before the test; the local `build/` is no longer uploaded
- `modal_jobs/modal_benchmark.py`: uses `modal_common.GPU` instead of `A100-80GB`
- `modal_jobs/modal_<module>.py`, `modal_server.py`, `modal_generate.py`: app names `week07-qwen3-*`; docstrings updated; usage lines in docstrings say `week_07/`
- `modal_jobs/modal_vllm_aiperf.py`: new; vLLM image, `vllm serve` + `aiperf profile` in the same H100 container, outputs to `build/aiperf/vllm-<model>/`
- H100 regression (step 3), run on Modal H100 on 2026-11-02 from a cloud session (all commands from `week_07/`, databases regenerated in the container):
  - sm_90 compilation of every module, `qwen3_generate` and `qwen3_tokenize`: no errors, no changes to any `.cu` / `.cuh`
  - Single modules, all identical to the A10 records (pass count and max absolute error), except `Qwen3ForCausalLM`: MLP 16 / 16 (3.906e-3),
    RMSNorm 22 / 22 (6.250e-2), RoPE 8 / 8 (3.125e-2), `eager_attention_forward` 15 / 15 (1.953e-2), `Qwen3Attention` 10 / 10 (9.766e-3),
    `Qwen3DecoderLayer` 15 / 15 (1.250e-1), `Qwen3ForCausalLM` 10 / 10 (**2.500**, A10: 2.625; TOL unchanged 2^-2)
  - `modal_server` (Qwen3-0.6B): D PASS — this implementation vs fp32 2.346e-1 (A10 3.180e-1), HF bf16 vs fp32 2.529e-1 (A10 2.639e-1), ratio 0.928
    (A10 1.205); peak GPU memory HF fp32 2.31 GiB, HF bf16 1.29 GiB, this implementation 1.56 GiB. **E 3 / 4 — FAIL** (A10 4 / 4)
  - `modal_generate` (Qwen3-0.6B): F 13 / 13 PASS. **G 3 / 4 — FAIL** (A10 4 / 4)
  - The E and G failure is the same prompt `'北京是中国的'`: first divergence at generated step 3, where the HF top1 − top2 logit gap is 0.125 (a near tie;
    about one bf16 rounding step at that logit size). Our output on the H100 (server and `qwen3_generate` agree) is
    `'首都，也是中国最大的城市。北京的面积是160000平方公里…'`; HF bf16 on the H100 gives `'首都，也是世界著名的旅游城市…'`.
    To find which side changed, the unchanged `week_04_05` server test was rerun on an A10 (`week_04_05/` not modified; run only):
    HF and ours on the A10 both give `'首都，也是中国最大的城市…'`, identical to our H100 output. So our implementation produces the same tokens on both
    GPUs and the HF bf16 reference (cuBLAS/torch kernels, GPU dependent) flipped at the near tie on the H100. Resolved by the near-tie rule (decision below)
  - Rerun after the near-tie rule: `modal_server` D PASS (same numbers), **E 4 / 4 PASS** (prompt 1 "near tie", gap 0.125 < 0.5, the other 3 identical);
    `modal_generate` F 13 / 13, **G 4 / 4 PASS** (prompt 1 "near tie", gap 0.125, the other 3 identical)
- vLLM + AIPerf smoke test (step 4), Qwen3-0.6B, H100, vLLM 0.32.0, AIPerf 0.13.0, input 128 / output 64 tokens, concurrency 4, 32 requests:
  all 32 requests completed, 0 errors, output length 64 for every request (usage). TTFT avg 30.41 ms (p50 29.64, p99 41.37);
  ITL avg 2.179 ms (p50 2.178, p99 2.354); output token throughput 1505.2 tokens/s; request throughput 23.54 requests/s;
  request latency avg 167.6 ms; benchmark duration 1.36 s. Output files in `build/aiperf/vllm-Qwen3-0.6B/` (not committed)
- Reference results compared against (`week_04_05` Stage 11 rerun, 2026-10-19, A10): MLP 16 / 16 (max absolute error 3.906e-3), RMSNorm 22 / 22 (6.250e-2),
  RoPE 8 / 8 (3.125e-2), `eager_attention_forward` 15 / 15 (1.953e-2), `Qwen3Attention` 10 / 10 (9.766e-3), `Qwen3DecoderLayer` 15 / 15 (1.250e-1),
  `Qwen3ForCausalLM` 10 / 10 (2.625); `modal_server` 0.6B D this implementation vs fp32 3.180e-1, HF bf16 vs fp32 2.639e-1, ratio 1.205, E 4 / 4;
  `modal_generate` 0.6B F 13 / 13, G 4 / 4

## Stage 1 output
- `server/http_server.py`: OpenAI-compatible server (FastAPI + uvicorn), `/health`, `/v1/completions` (stream and not), baseline mode (see CLAUDE.md "Server")
- `server/server.py`: `generate_ids` gains per-row `max_new_tokens` / `ignore_eos` and an `on_step` callback; unchanged behaviour without them (tests D / E
  give the same numbers as Stage 0); the forward (`model_lib.forward`, the kernels) is not changed
- `server/test_http.py` + `modal_jobs/modal_http.py`: test H; `server/test_inputs.py`: the Stage 0 measurement added to the NEAR_TIE comment (value 0.5 unchanged)
- `modal_jobs/aiperf_common.py` (new, AIPerf command shared), `modal_jobs/modal_vllm_aiperf.py` (uses it), `modal_jobs/modal_server_aiperf.py` (new),
  `modal_jobs/modal_common.py` (fastapi, uvicorn, AIPerf venv in our image; `server_command()`)
- Tests on Modal H100 (2026-11-02):
  - E, Qwen3-0.6B: D PASS (ratio 0.928, same as Stage 0), E 4 / 4 (prompt 1 near tie at step 3, gap 0.125, as in Stage 0)
  - H, Qwen3-0.6B (`--max-batch-size 4`, 9 concurrent requests): 9 / 9 PASS. Against HF on each prompt alone: prompt 0 (stream and not) near tie at
    step 26 (gap 0.125), prompt 1 (stream and not) near tie at step 3 (gap 0.125), prompts 2 and 3 identical; every text equals decode(ids);
    the ignore_eos request (chat prompt, eos at step 2 otherwise) produced exactly 32 tokens
  - E, Qwen3-4B: D PASS (ours vs fp32 1.259e-1, HF bf16 vs fp32 2.837e-1, ratio 0.444), E 4 / 4 all identical (no divergence, so no near-tie data);
    peak GPU memory HF fp32 15.18 GiB, HF bf16 7.72 GiB, this implementation 7.72 GiB
- AIPerf, Qwen3-0.6B, same workload as the Stage 0 vLLM run (input 128 / output 64, concurrency 4, 32 requests, warm-up 4, seed 0), our server baseline
  `--max-batch-size 4` vs vLLM 0.32.0:

  | | ours baseline | vLLM |
  |---|---|---|
  | TTFT avg / p50 / p99 (ms) | 3872.9 / 3421.5 / 5987.0 | 30.41 / 29.64 / 41.37 |
  | ITL avg / p50 / p99 (ms) | 83.01 / 93.07 / 95.15 | 2.179 / 2.178 / 2.354 |
  | Output throughput (tokens/s) | 27.5 | 1505.2 |
  | Request throughput (requests/s) | 0.431 | 23.54 |
  | Request latency avg (ms) | 9096.3 | 167.6 |

  Output length: `usage.completion_tokens` 64 for every request (min = max = 64) on both servers, so ignore_eos works; AIPerf's own
  `output_sequence_length` (it re-tokenizes the returned text) is 63.94 avg (min 62) on both, `osl_mismatch_count` 0. Output files in
  `build/aiperf/ours-baseline-Qwen3-0.6B/` (not committed)
- vLLM rerun after moving the AIPerf command to `aiperf_common.py` (same command): exit 0; TTFT 20.34 ms, ITL 1.638 ms, 2044.2 tokens/s,
  31.97 requests/s, usage 64 tokens per request. The vLLM column above is the Stage 0 run; this small workload (1.4 s) varies by about 30%
  between runs

## Stage 2 output
- Kernels (no change to linear, rmsnorm, rope, mlp or the existing attention kernel; `launch_qwen3_attention` only moved its first 7 launches into
  `launch_qkv`, same launches in the same order): `kv_store_kernel`, `kv_attention_kernel`, `launch_qwen3_attention_kv` (attention.cuh),
  `launch_qwen3_decoder_layer_kv` (decoder_layer.cuh), `last_token_kernel`, `launch_qwen3_model_kv` (model.cuh), `qwen3_model_kv` (qwen3_model.cu)
- Module test `Qwen3Attention+cache` (HF Qwen3Attention eager + DynamicCache, two forwards): 2 modules (Qwen3-4B sizes, small 200/4/2/64) × 7 cases
  (cached_len, q_len, row lengths): (7, 1, [8]), (36, 1, [37, 20]), (199, 1, [200, 60, 1]), (64, 5, [69, 30]), (150, 37, [187, 37]), (250, 70, [320, 100]),
  (19, 19, [38, 25, 19]); the cache is allocated with 3 slots more than kv_len. 14 / 14 PASS, max abs error 6.250e-2, TOL 2^-3
- TOL derivation (CPU replay of the kernel numerics, unrounded fp32 reference; analysis script not committed), worst ratios over all cases and outputs:
  - replay vs HF 2^-4.19 (5.47e-2): output "0", case 6 (Qwen3-4B sizes, 2 × 70 new tokens after 250 cached), row 1, token 59, column 2100
  - HF vs fp32 2^-4.26 (5.22e-2): output "0", case 6, row 1, token 42, column 492
  - replay vs fp32 2^-4.77 (3.66e-2): output "0", case 5 (2 × 37 after 150), row 1, token 2, column 2193; below 2 × HF vs fp32
  - per output: new K replay vs HF 2^-4.67 (case 4), HF vs fp32 2^-4.73, replay vs fp32 2^-5.66; new V 2^-8.00, 2^-8.32, 2^-8.32
  - TOL = 2^-3 (margin about 2.3x)
- Server: `--mode kv`, `--log-steps` (baseline and kv); `Server.generate_ids_kv`; `test_server.py` takes the mode and adds test L (logits of every step)
- Tests on Modal H100 (2026-11-02):
  - Regression, all identical to Stage 1: MLP 16/16 (3.906e-3), RMSNorm 22/22 (6.250e-2), RoPE 8/8 (3.125e-2), eager_attention_forward 15/15 (1.953e-2),
    Qwen3Attention 10/10 (9.766e-3), Qwen3DecoderLayer 15/15 (1.250e-1), Qwen3ForCausalLM 10/10 (2.500); baseline D ratio 0.928, E 4/4 (prompt 1 near tie
    at step 3, gap 0.125); F 13/13, G 4/4; H (baseline) 13/13
  - kv, Qwen3-0.6B: D 0.928, E 4/4 (same as baseline, prompt 1 near tie at step 3); L PASS, worst step 26 ratio 0.949. Every L line (per-step
    max|ours − fp32|) is identical to the baseline run's to the printed 4 decimals; H (kv) 13/13
  - H now also sends a batch with max_tokens [5, 12, 20, 1] after a blocking request (the step log shows it ran as one batch of 4): 5, 12, 2 (eos), 1
    tokens, ids match HF (prompt 1 near tie at step 3), in both modes
  - kv, Qwen3-4B: D 0.444, E 4/4 all identical to HF, L PASS, worst step 27 ratio 1.207; peak GPU memory of this implementation 7.66 GiB
- AIPerf (Qwen3-0.6B, same workload as Stage 1, `--max-batch-size 4`, `--log-steps`):

  | | ours baseline | ours kv | vLLM (Stage 0) |
  |---|---|---|---|
  | TTFT avg / p50 / p99 (ms) | 3876.6 / 3419.9 / 5991.5 | 2531.9 / 2571.9 / 2761.1 | 30.41 / 29.64 / 41.37 |
  | ITL avg / p50 / p99 (ms) | 83.13 / 93.23 / 95.35 | 41.36 / 42.07 / 43.00 | 2.179 / 2.178 / 2.354 |
  | Output throughput (tokens/s) | 27.5 | 49.0 | 1505.2 |
  | Request throughput (requests/s) | 0.430 | 0.766 | 23.54 |

  usage.completion_tokens 64 for every request in both modes. Step log: 18 batches in each mode (32 + 4 warm-up requests), sizes strictly alternating
  1, 3, 1, 3, …; baseline prefill 61.4 ms avg, decode 72.5 ms avg (46.8–117.1, growing with the sequence); kv prefill 53.4 ms, decode 40.3 ms avg
  (38.6–42.5, flat). In the HTTP test (batch 4, ~24-token prompts) a kv decode step is about 35 ms against 38–44 ms for baseline: at these lengths
  the step time hardly depends on the sequence length. (Stage 2 read this as a fixed per-step cost; the Stage 5 nsys profile shows that a step is
  about 99% kernel execution time (229 of 232 ms on Qwen3-4B, launch gaps 1 ms, host 2 ms): the "fixed" part is the kernels' cost at small
  batch and short context, not overhead around them)
- KV cache memory, Qwen3-0.6B (28 layers, 8 KV heads, head_dim 128): 112 KiB per token slot; for batch 4 × (128 + 64) slots: 84 MiB (88,080,384 bytes)

## Stage 3 output
- Block size 64 tokens (`KV_BLOCK = ATTN_BC`). Reason: the attention kernels iterate over KV tiles of ATTN_BC = 64 keys; with a block of the same
  size one KV tile is exactly one physical block, contiguous (kv_heads, 64, head_dim) in the pool, read with one partition-view tile load at
  block index (block, kv_head, 0, 0); no gather inside a tile and no change to the tile shapes or the precision of the kv kernel. Smaller blocks
  would need either a gather of several blocks per tile or smaller KV tiles (a different online-softmax grouping and more loop iterations);
  larger ones waste more of each sequence's last block (on average 32 slots, 3.5 MiB for Qwen3-0.6B)
- Kernels: `paged_store_kernel`, `paged_attention_kernel`, `launch_qwen3_attention_paged`; the layer and last-position model sequences now share
  `launch_decoder_layer_with` / `launch_model_last_with` (lambdas), with the same launches in the same order for baseline and kv
- Module test `Qwen3Attention+paged`: the Stage 2 cases and HF reference (`tests/kv_attention_inputs.py`; the regenerated kv database is
  byte-identical to the Stage 2 generator's); block tables from `torch.Generator().manual_seed(1)`, rows' blocks in random order, 5 unused blocks,
  every slot without a cached token filled with 100 × randn. 14 / 14 PASS, max abs error 6.250e-2, TOL 2^-3
- TOL: same inputs, HF outputs and kernel rounding points as `Qwen3Attention+cache`, so the CPU replay (which computes the softmax in one piece and
  does not depend on the tiling) gives the Stage 2 ratios: replay vs HF 2^-4.19 (output "0", case 6, row 1, token 59, column 2100), HF vs fp32
  2^-4.26 (case 6, row 1, token 42, column 492), replay vs fp32 2^-4.77 (case 5, row 1, token 2, column 2193); TOL = 2^-3
- paged kernel vs kv kernel on the same cases: new K and V identical in every case; attention output identical in every row without left padding
  and in 8 of the 11 padded rows; max difference 9.77e-4 (case 5 row 1 and case 6 row 1, Qwen3-4B sizes, 150 and 220 pad slots; 4.88e-4 in case 13
  row 1), about one bf16 step at those values. Cause: the kv kernel's KV tiles are aligned to cache slots including the left padding, the paged
  kernel's to valid tokens, so the online softmax groups keys differently (and the keys sit at different lanes of a tile), which changes the fp32
  rounding of the max / sum / PV accumulation
- Server: `--mode paged`, `--num-kv-blocks` (default 256), admission rule, `kv_blocks` in the step log, `admission:` log line
- Tests on Modal H100 (2026-11-02):
  - Regression: every module test, D / E / L and H in baseline and kv, F / G: output identical to Stage 2 line by line
  - paged, Qwen3-0.6B: D 0.928, E 4/4 identical to kv (prompt 1 near tie at step 3), H 13/13 identical to kv (including the mixed max_tokens batch);
    L PASS, worst step 27 ratio 0.972. L matches kv exactly at steps 0, 1, 4, 6 and differs slightly from step 2 on: from step 2 the row that ended
    at eos (row 2, the only row without padding) is no longer in the step, so the per-step maximum comes from the padded rows, where paged and kv
    differ by the tile grouping above (not verified row by row)
  - Few blocks: H with `--num-kv-blocks 2` (every request needs 1 block): 13 / 13 PASS, ids as with 256 blocks; the log shows 4 `admission:` lines
    ("2 admitted; next request waits for KV blocks (needs 1, 0 free); 6 / 4 / 2 / 2 waiting"), batches of 2, and blocks released as rows finish
    (e.g. `decode seqs 2 ... kv_blocks 1`)
  - Block boundaries (added before the merge of #27): H now also sends 3 prompts of exactly 60, 64 and 110 tokens (`test_inputs.boundary_prompts`,
    the first tokens of `BOUNDARY_TEXT`) at once with max_tokens 32; each must keep its length, cross a block boundary during decode and match HF on
    the prompt alone. All three PASS in baseline, kv, paged (256 blocks) and paged with `--num-kv-blocks 4`, same statuses in every run: 60 tokens
    identical to HF; 64 and 110 tokens near ties at steps 17 and 22 (HF top1 − top2 = 0, an exact tie in HF); blocks 1 → 2, 1 → 2, 2 → 3; at admission
    they need 2, 2 and 3 blocks. With 4 blocks the step log shows: the 60-token request alone (it arrived first): prefill kv_blocks 1, 4 decode steps
    at 1, then 2 from decode step 5 (slot 64), 0 when it finished; then `admission: 1 admitted; next request waits for KV blocks (needs 3, 2 free);
    1 waiting` (the 110-token request waits while the 64-token one runs): prefill 1, 2 from the first decode step, 0 at the end; then the 110-token
    request: prefill 2, 18 decode steps at 2, 3 from decode step 19 (slot 128), 0 at the end
  - paged, Qwen3-4B: D 0.444, E 4/4 identical to HF, L PASS, worst step 13 ratio 1.240; peak GPU memory 8.22 GiB (kv 7.66 GiB; the 64-block pool is
    576 MiB)
- AIPerf (Qwen3-0.6B, Stage 1 workload, `--num-kv-blocks 256`, `--log-steps`):

  | | baseline | kv | paged | vLLM |
  |---|---|---|---|---|
  | TTFT avg / p50 / p99 (ms) | 3876.6 / 3419.9 / 5991.5 | 2531.9 / 2571.9 / 2761.1 | 2548.6 / 2596.7 / 2752.7 | 30.41 / 29.64 / 41.37 |
  | ITL avg / p50 / p99 (ms) | 83.13 / 93.23 / 95.35 | 41.36 / 42.07 / 43.00 | 41.39 / 41.93 / 42.90 | 2.179 / 2.178 / 2.354 |
  | Output throughput (tokens/s) | 27.5 | 49.0 | 48.8 | 1505.2 |
  | Request throughput (requests/s) | 0.430 | 0.766 | 0.763 | 23.54 |

  (baseline and kv from Stage 2, vLLM from Stage 0.) paged: 18 batches, 1 and 3 alternating as before, prefill 54.0 ms, decode 40.3 ms avg, at most
  9 blocks in use (3 × 3), no admission waits; usage 64 tokens for every request
- Block pool memory: Qwen3-0.6B 7 MiB per block (64 tokens × 112 KiB), 256 blocks 1.75 GiB (1,879,048,192 bytes); Qwen3-4B 9 MiB per block
  (36 layers), 64 blocks (test_server) 576 MiB

## Stage 4 output
- `server.Sequence`, `server.Scheduler` (admission, prefill, decode, finish per iteration), `http_server.run_continuous`, `--mode full`;
  `Server.log_line`; no kernel change, baseline / kv / paged code paths unchanged (`log_step` now prints through `log_line`, same text)
- `test_server.py` mode full: 7 requests (4 test prompts with max_tokens 32, 12, 32, 20; the 60 / 64 / 110-token block-boundary prompts with 32),
  request k joins before iteration 3k, batch 4, 64 blocks; `test_http.py`: a staggered-arrival group (the same 7 prompts, one every 0.4 s)
- Tests on Modal H100 (2026-11-02):
  - Regression: every module test, D / E / L in baseline, kv, paged, F / G identical to Stage 3; H in the three static modes identical to Stage 3
    up to the new staggered group, which passes 7 / 7 in each
  - full, Qwen3-0.6B, staggered offline test: D 0.928; E 7 / 7: requests 0 (near tie at step 26, gap 0.125), 1 (near tie at step 3, 0.125),
    5 and 6 (near ties at steps 17 and 22, gap 0, as in Stage 3), the others identical to HF; request 2 ends at eos after 2 tokens, request 1 at
    max_tokens 12, request 3 at 20; L PASS, worst request 0 step 19, ratio 1.234. The step log shows every request joining while others decode
    (`prefill seqs 1 ... running 1 / 2 / 3`), decode batches of 1–4, blocks growing at the boundaries and released at the end
  - full, HTTP (256 blocks): H 23 / 23 PASS (9 concurrent, the mixed-max_tokens group, the boundary group, the staggered group), 14 prefill lines
    with running > 0, e.g.
    `step prefill seqs 1 time 121.73 ms kv_blocks 1 running 0` / `step decode seqs 1 ...` / `step prefill seqs 3 time 39.99 ms kv_blocks 4
    running 1` / `step decode seqs 4 ...` / `step prefill seqs 1 time 40.39 ms kv_blocks 4 running 3`
  - full, few blocks (`--num-kv-blocks 4`): H 23 / 23 PASS; 104 `admission:` lines in 4 waiting periods, e.g. the 110-token request (needs 3,
    2 not reserved) waits at the head of the queue (FCFS, the 64-token request behind it waits too); when the running sequence ends
    (`decode seqs 1 ... kv_blocks 0`) the next iteration admits it (`prefill seqs 1 ... kv_blocks 2 running 0`)
  - full, Qwen3-4B, staggered offline test: D 0.444, E 7 / 7 all identical to HF, L PASS, worst request 6 (110-token prompt) step 8, ratio 1.290
- AIPerf (Qwen3-0.6B, Stage 1 workload, `--log-steps`):

  | | baseline | kv | paged | full | vLLM |
  |---|---|---|---|---|---|
  | TTFT avg / p50 / p99 (ms) | 3876.6 / 3419.9 / 5991.5 | 2531.9 / 2571.9 / 2761.1 | 2548.6 / 2596.7 / 2752.7 | 112.4 / 114.5 / 144.1 | 30.41 / 29.64 / 41.37 |
  | ITL avg / p50 / p99 (ms) | 83.13 / 93.23 / 95.35 | 41.36 / 42.07 / 43.00 | 41.39 / 41.93 / 42.90 | 44.80 / 45.08 / 45.62 | 2.179 / 2.178 / 2.354 |
  | Output throughput (tokens/s) | 27.5 | 49.0 | 48.8 | 87.1 | 1505.2 |
  | Request throughput (requests/s) | 0.430 | 0.766 | 0.763 | 1.362 | 23.54 |

  full: 576 decode steps, sequences per step {4: 558 (96.9%), 2: 18}; 18 prefills of 2 sequences each (running before: 0 nine times, 2 nine
  times): AIPerf's 4 concurrent requests pair up, two finishing in the same step and their successors arriving together; decode 44.1 ms,
  prefill 55.4 ms avg, at most 12 blocks in use; usage 64 tokens for every request

## Stage 5 output
- Workloads W1–W6 and the runner in `modal_jobs/aiperf_common.py`; `modal_server_aiperf.py` / `modal_vllm_aiperf.py` take a workload
  (`--workload-name`, `--only`, `--requests`, `--repeat`, `--rates`); vLLM `--no-enable-prefix-caching`; step log `iter`, `kv_tokens`,
  `kv_slots`; only the AIPerf summaries and the gzipped server log are brought back per configuration
- Services: vLLM 0.32.0 `vllm serve Qwen/Qwen3-4B --port 8000 --dtype bfloat16 --max-model-len 4096 --seed 0 --no-enable-prefix-caching`;
  ours `python -m server.http_server build/libqwen3_model.so Qwen/Qwen3-4B --mode <baseline|kv|paged|full> --max-batch-size 32 --port 8000
  --log-steps --num-kv-blocks 6400` (6400 × 9 MiB = 56.25 GiB of the 71.11 GiB free after loading the weights)
- Results, requests and run times of every configuration, nsys and log breakdown, analysis: `benchmark/aiperf_results.md` (measured 2026-11-02)
- Pilot on Qwen3-4B before the runs (one-off timing script, not committed): baseline forward b1 L512 0.56 s, b32 L512 17.8 s, b32 L2048 113 s;
  full decode step b1 115 ms, b8 235 ms, b32 612 ms; prefill b32 × 2048 108 s; nsys present in the image
- Headline numbers: W2 c32 output 41.2 tok/s (full) against 5103 (vLLM); full saturates near 0.29 req/s, vLLM between 40 and 80 req/s; a
  decode step of 8 sequences is 232 ms, of which 229 ms kernel time (attention 44%, linear 41%, gate_up 14%), launch gaps 1 ms, host 2 ms
- Run-to-run variation (W2 c8, 3 runs in one container): vLLM output throughput 1.1%, full 0.3%; between containers vLLM differed by about 20%

## Important decisions
- Stage 0: the test databases are generated inside the Modal container (`modal_common.compile_and_run`) instead of locally, so that "regenerate on the H100"
  is part of every module test; the generators still run HF on the CPU, so the expected outputs should be identical to the `week_04_05` ones. The workflow
  (generator / `.cu` / runner / Modal script) is unchanged; only where the generator runs changed
- Stage 0: every Modal script, including the `week_04_05` benchmark, uses the H100, because sm_90 binaries cannot run on the A100 (sm_80)
- Stage 0: Modal app names changed from `week7-qwen3-*` to `week07-qwen3-*` so they are not confused with the `week_04_05` apps; the checkpoint cache
  Volume `week7-hf-cache` is shared with `week_04_05` (same checkpoints, no re-download)
- Stage 0: vLLM `0.32.0` (released 2026-10-18) and AIPerf `0.13.0` (released 2026-09-24), the latest releases at the time; AIPerf is in its own venv in the
  vLLM image because both pin many shared dependencies (transformers, pydantic, …)
- Stage 0: AIPerf sends `temperature: 0` in addition to `ignore_eos: true`, so vLLM decodes greedily like our server (vLLM would otherwise apply the
  sampling defaults of the Qwen3 `generation_config.json`); with `ignore_eos` the output length is fixed either way
- Stage 0: smoke-test workload: input 128 tokens, output 64 tokens (stddev 0), concurrency 4, 32 requests + 4 warm-up requests, random seed 0
- Stage 0 (human decision, option b): generation comparisons (E, G, and the per-mode comparisons of later stages) accept a divergence from HF when
  HF's top1 − top2 logit gap at the first divergent step is below `NEAR_TIE = 0.5`, and compare only up to that step (`server/test_inputs.compare_generation`).
  Threshold: the top logits of Qwen3 are about 16–64, where one bf16 step is 0.125–0.25; HF bf16 and this implementation round independently, so 2 of the
  larger steps (0.5) is taken as a tie. The observed flip (0.125) is 4× below it. G still requires identical text when the ids are identical
- Stage 1: the HTTP server is a new file `server/http_server.py` using `Server` from `server/server.py` (weights, tokenizer, forward); the baseline
  generation loop stays in `Server.generate_ids`, extended with optional per-row `max_new_tokens` / `ignore_eos` and `on_step` (rather than a copy of
  the loop in the server), so tests D / E exercise the same loop as the HTTP server
- Stage 1: FastAPI 0.146.0 + uvicorn 0.54.0 (SSE through `StreamingResponse`); the engine runs in one thread, requests talk to it through a
  `queue.Queue` (waiting requests) and a per-request `asyncio.Queue` (tokens)
- Stage 1: streamed text is computed by decoding all tokens so far (skip_special_tokens) and sending the new suffix, held back while it ends in U+FFFD
- Stage 1: the streaming response sends the usage event only when `stream_options.include_usage` is set (AIPerf always sets it)
- Stage 1: the AIPerf workload, command and install are in `modal_jobs/aiperf_common.py`; the vLLM run is unchanged (same command, same image layers)
- Stage 2: one model-level call sequence `launch_qwen3_model_kv` serves both prefill (start 0, q_len = padded prompt length) and decode (q_len 1);
  the attention kernel with cache is a new kernel (`kv_attention_kernel`), the baseline one is not touched, so baseline results stay bitwise identical
- Stage 2: the cache write is a separate copy kernel (`kv_store_kernel`, after RoPE), so linear / rmsnorm / rope stay unchanged
- Stage 2: decode step t sets mask slot prompt_len + t − 1 to 1 for every row, finished rows included (they get pad tokens, as in baseline)
- Stage 2: test L compares the logits our generation loop computed (recorded in the test by wrapping `model_lib.forward_kv` / `Server.forward`) with
  one HF fp32 and one HF bf16 forward over prompt + our tokens; rows are compared up to and including their first eos
- Stage 2: the mixed-max_tokens batch in H is formed by sending one blocking request first; the step log is the evidence that the 4 ran together
- Stage 3: the prefill keeps the left-padded (batch, prompt_len) layout for the computation (as kv), but only valid tokens are written to the pool
  (`q_mask`); a pad query sees no key and outputs 0. Logical slot = position id, so the position id is also the write slot and the causal bound
- Stage 3: decode steps run only the rows still generating (finished rows leave the step and release their blocks at once); the result keeps the
  (batch, steps) shape with pad for finished rows, as baseline and kv
- Stage 3: admission reserves blocks_for(prompt + max_tokens) per request (worst case), allocates lazily (prefill, then one block per boundary)
- Stage 3: the layer / model call sequences were folded into lambda-taking bodies instead of a third copy
- Stage 3: the block-boundary prompts are cut from one fixed text to exact token counts at test time (the tokenizer is not available locally)
- Stage 4: the scheduler is a class in `server/server.py` driven by `step()`, so the HTTP engine thread (arrivals from the request queue)
  and the offline test (arrivals at fixed iterations, reproducible) run the same code; admission counts reservations of running sequences
  (worst case prompt + max_tokens), so a running sequence can always get its next block
- Stage 4: a newly admitted sequence is prefilled and then decoded in the same iteration (step 3 includes it), as instructed
- Stage 4: requests are tokenized with `tokenizer.encode` per request; the prefill pads the admitted ones on the left (pad slots are not stored)
- Stage 5 (approved by the user after the pilot): baseline runs only W1 and W2 c1 / c4; W5 uses ISL 1024 instead of 2048; W6 rates from full's W2
  saturation (ours 0.1–0.4 req/s), vLLM its own (10–80 req/s, 512 requests per rate)
- Stage 5: baseline configurations above about 15 minutes run fewer requests (W1 ISL 512: 8, ISL 2048: 2, W2 c1: 8), never below 2 × concurrency
- Stage 5: `--num-kv-blocks 6400` (56.25 GiB), about 15 GiB left for the prefill scratch buffers of a 32-request batch
- Stage 5: the AIPerf results brought back from Modal are only the summaries (a large function result is downloaded from a CDN host that the
  session's network blocked at first)
- Stage 6 (user decision): the Modal scripts are not merged into one Modal App; each module keeps its own `modal_jobs/modal_<module>.py`, as in
  the professor's template
- Stage 6: documentation only (README rewritten, `benchmark/aiperf_results.md` corrections, PROGRESS.md); no code or test changed; one final
  regression of E / L / H in all four modes on Qwen3-0.6B

## Open items
- None
