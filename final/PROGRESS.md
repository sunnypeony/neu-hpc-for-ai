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
| 0 | final-stage-0-setup | Setup: copy `week_07/` to `final/`, rules, H200 regression, first 128K vLLM / ours baseline | [#31](https://github.com/sunnypeony/neu-hpc-for-ai/pull/31) (draft) | In progress |
| 1 | | Long-context correctness (YaRN, last-position lm_head, long prefill memory) | | Not started |
| 2 | | Profiling | | Not started |
| 3 | | Part 0 optimization (10x) | | Not started |
| 4 | | MoE module | | Not started |
| 5 | | MoE model and server (single H200) | | Not started |
| 6 | | All-to-all mock (Part 2) | | Not started |
| 7 | | DP + EP (Part 3) | | Not started |
| 8 | | Multi-GPU measurements (Part 3) | | Not started |
| 9 | | vLLM process architecture (Part 5) | | Not started |
| 10 | | Part 4 optimization (3x) | | Not started |
| 11 | | Documentation and submission | | Not started |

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
- **Blocked**: the H200 regression (step 4) and the 128K runs (steps 5, 6) were not run: `modal app list` gives "Token has expired" with the
  `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` of this session's environment. Nothing was measured; `benchmark/weekly_report.md` has no row yet

## Important decisions
- Stage 0: the copied `README.md` (week_07's) is left unchanged until the documentation stage (as week_07 did with week_04_05's README); it
  still describes week_07 (H100, `week7-hf-cache`, `benchmark/aiperf_results.md`)
- Stage 0: the 128K workload is a new entry of the existing `aiperf_common.WORKLOADS`, run by the existing AIPerf scripts (no new script)

## Open items
- Steps 4–6 of Stage 0 (H200 regression, vLLM and our server at 128K) after the Modal token is renewed
