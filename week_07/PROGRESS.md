# Progress

Follow-up assignment of `week_04_05`: KV cache, PagedAttention and continuous batching on the Qwen3 CUDA Tile inference engine,
measured on an H100 with AIPerf against vLLM (Qwen/Qwen3-4B; development with Qwen/Qwen3-0.6B).

Based on `week_04_05` at commit `e4877bc4a2d2de03f8e86c26fbd084196be588a1` ("Merge pull request #21 from sunnypeony/week_04_05-stage-13-rename",
the head of the `week_04_05` branch). The main branch `week_07` was created at that commit; `week_07/` is a plain copy of `week_04_05/` at that commit.
The history of the earlier stages is in `week_04_05/PROGRESS.md`.
Status values: Not started / In progress / PR opened / Merged.

| Stage | Branch | Content | PR | Status |
|---|---|---|---|---|
| 0 | week_07-stage-0-setup | Environment and rules: copy `week_04_05/` to `week_07/`, update CLAUDE.md, switch to H100 / sm_90 and rerun the regression tests, vLLM + AIPerf smoke test (Qwen3-0.6B) | [#23](https://github.com/sunnypeony/neu-hpc-for-ai/pull/23) | PR opened |
| 1 | | OpenAI-compatible HTTP server and the `baseline` mode; our server connected to AIPerf | | Not started |
| 2 | | KV cache (`kv` mode) | | Not started |
| 3 | | PagedAttention (`paged` mode) | | Not started |
| 4 | | Continuous batching (`full` mode) | | Not started |
| 5 | | AIPerf measurements (Qwen3-4B, H100): vLLM and our server in every mode | | Not started |
| 6 | | Documentation (README rewritten) and submission | | Not started |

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

## Open items
- None
