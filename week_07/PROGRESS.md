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
- H100 regression (step 3) and vLLM + AIPerf smoke test (step 4): **not run yet**. The cloud session that prepared this stage could not reach Modal
  (`api.modal.com` was refused by the session's network policy), so nothing has been compiled or run on an H100. Commands to run:
  `modal run -m modal_jobs.modal_<module>` for mlp, rmsnorm, rope, attention, decoder_layer, model; `modal run -m modal_jobs.modal_server --model Qwen/Qwen3-0.6B`;
  `modal run -m modal_jobs.modal_generate --model Qwen/Qwen3-0.6B`; `modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-0.6B`
- Reference results to compare against (`week_04_05` Stage 11 rerun, 2026-10-19, A10): MLP 16 / 16 (max absolute error 3.906e-3), RMSNorm 22 / 22 (6.250e-2),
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
