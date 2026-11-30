# Project rules

## Goal
Final project of the HPC course, built on the `week_07` Qwen3 inference server (CUDA Tile C++ kernels,
`baseline / kv / paged / full` modes). The goal is vLLM-level performance without PyTorch, measured with
AIPerf against vLLM on the same GPU:
- Weekly: report TTFT and ITL of a single 131072-token sequence on Qwen/Qwen3-4B vs vLLM on H200
  (see "Weekly long-context measurement").
- Part 0: TTFT and ITL of Qwen3-4B within 10x of vLLM for any workload (H200).
- Part 1: implement Qwen3-30B-A3B (Qwen3MLP replaced by the sparse MoE block; reference
  `modeling_qwen3_moe.py` / `modular_qwen3_moe.py` of HF transformers) with the same test-generation
  workflow; fork the server; AIPerf vs vLLM on a single H200.
- Part 2: two-GPU mock of MoE all-to-all (routing, permutation, dispatch all-to-all, mock experts,
  combine all-to-all, un-permutation, scale) with CUDA Tile gather-scatter on one GPU and NCCL across GPUs,
  as in `docs/assignment/` figure 1.
- Part 3: data parallelism + expert parallelism of Qwen3-30B-A3B over K H200 GPUs (K = 1..8); AIPerf vs
  vLLM on two H200 and vs our single H200.
- Part 4: end-to-end latency within 3x of vLLM for any workload (the professor's latest instruction, final Stage 17): the
  metric is AIPerf's request latency (avg and p99), ours / vLLM, for both Qwen/Qwen3-4B and Qwen/Qwen3-30B-A3B, single
  GPU and at K = 2 (vLLM DP 2 + EP on two H200). Pending decision P1 is decided accordingly.
  Final status (Stage 19): not met; the final ratios and their measured causes are in README section 5, "Part 4".
- Part 5: vLLM V1 multi-process architecture for one node with K GPUs, TP = 1, DP = EP = K: K API servers,
  K engine cores, a DP coordinator, and an HTTP load balancer across the API servers
  (`docs/assignment/` figure 2).
Development may use Qwen/Qwen3-0.6B; the dense measurements use Qwen/Qwen3-4B.

## Repository and directory scope
- This repository contains several course assignments. Everything for this project is in the `final/` folder
  (a copy of `week_07/` at the start of the project, see PROGRESS.md); the assignment text and figures are in `docs/assignment/`
- Only add or modify files inside `final/`; do not change the folders of other assignments or the files at the repository root
- `week_04_05/` and `week_07/` are read-only: never modify them
- All commands (test generation, compilation, Modal runs) use `final/` as the working directory
- Modal scripts mount only the `final/` folder, not the whole repository

## CUDA Tile C++ reference material (important)
- CUDA Tile C++ is a new API added only in CUDA 13.3; your training data very likely has no accurate knowledge of it
- Before writing any CUDA Tile code, first read the official documentation and course examples in `docs/cutile/`
- API usage follows `docs/cutile/` and the .cu files of this project that already compile
- When unsure whether an API exists or how to use it, do not guess: check the documentation first; if it is not there, list the question in the handoff report
- When compilation fails, put the full error output in the handoff report; do not switch to non-CUDA Tile code just to make it compile

## Toolchain
- Compilation and execution both happen on Modal GPUs (there is no local GPU)
- The Modal image, CUDA version, GPU model and compile command follow the configuration validated by Stage 0 step 4 of this project (H200 regression),
  recorded below in this section; it is the `week_07` configuration (validated by week_07 Stage 0 on the H100, 2026-11-02; itself the `week_04_05`
  configuration of its Stage 2 vector add smoke test, 2026-10-18, with the GPU changed to H100 and the target architecture to sm_90) with the GPU changed
  to H200. H200 is Hopper (sm_90) like the H100, so the target architecture stays `-arch=sm_90` and the compile commands are unchanged
- Validation status (Stage 0 of this project, 2026-11-09, Modal H200): every module, `qwen3_generate` and `qwen3_tokenize` compile with
  `-arch=sm_90` with no source change; all module tests (max errors identical to the H100), tests D, E and L in the four modes on Qwen3-0.6B and
  Qwen3-4B, F and G, and H in the four modes (also paged and full with 4 blocks) pass (E, G and H with the near-tie rule below);
  vLLM + AIPerf run at 128K (Qwen3-4B, YaRN 4.0625)
- Configuration:
  - Modal image: `modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")`,
    pip installs `torch==2.14.1` (ships its own CUDA 13.0 runtime), `safetensors==0.8.0`, `sqlalchemy>=2.0`, `numpy`
  - CUDA version: 13.4 (image 13.4.3, nvcc V13.4.92); driver 610.57.04
  - GPU: Modal `gpu="H200"` (`modal_common.GPU`, sm_90) for every Modal script; `week_07` used `H100` (sm_90); `week_04_05` used `A10` (sm_86) and, for the
    benchmark, `A100-80GB` (sm_80)
  - Compile command:
    `nvcc --enable-tile -std=c++20 -arch=sm_90 -shared -Xcompiler -fPIC -Ikernels modules/qwen3_<module>.cu -o build/libqwen3_<module>.so`
    plus `-lnccl` for the libraries with the expert-parallel MoE layer, `model` and `moe_ep` (final Stage 9,
    `modal_common.NCCL_MODULES`; NCCL as installed for Stage 8 below)
  - The `.so` is called through ctypes; the `extern "C"` wrapper functions return `cudaError_t` (0 means success)
  - `sqlite3.sqlite_version` in the image is 3.44.2 (≥ 3.37)
- Compile command for executables (week_04_05 Stage 9: `engine/qwen3_generate.cu`, `engine/qwen3_tokenize.cpp`) (`modal_jobs/modal_common.compile_program`):
  `nvcc --enable-tile -std=c++20 -arch=sm_90 -Ikernels engine/<x> -o build/<x without extension> -I/opt/tokenizers-cpp/include -I/opt/nlohmann
  -L/opt/tokenizers-cpp/rust/target/release -ltokenizers_c -ldl -lpthread -lm`
- The C++ tokenizer and the JSON library are fetched at pinned versions when the Modal image is built (`modal_jobs/modal_common.py`) and are not committed to the repository:
  - mlc-ai/tokenizers-cpp, commit `c586c52f93f7b060753bd2388eb96a105cb7374d`, cloned to `/opt/tokenizers-cpp`;
    with Rust 1.97.0 installed by rustup, run `cargo generate-lockfile`, `cargo update -p tokenizers --precise 0.21.4`,
    `cargo build --release` in `rust/` to get the static library `libtokenizers_c.a`; programs use its C API (`include/tokenizers_c.h`) through `engine/tokenizer.h`
  - The single header `json.hpp` of nlohmann/json v3.11.3 (GitHub release), placed at `/opt/nlohmann/nlohmann/json.hpp`
  - The executables do not depend on Python at run time (the tokenizer library is linked statically)
- Multi-GPU programs (final Stage 8, `multigpu/a2a_mock.cu`): one MPI process per GPU (`cudaSetDevice(rank)`), the NCCL unique id
  created by rank 0 and broadcast with `MPI_Bcast`, then `ncclCommInitRank`. The image installs, pinned (`modal_common.NCCL`,
  `modal_common.OPENMPI`), `libnccl2` / `libnccl-dev` 2.32.3-1+cuda13.4 (the version the base image already ships, held) and
  `openmpi-bin` / `libopenmpi-dev` 4.1.6-7ubuntu2 (Open MPI 4.1.6, Ubuntu 24.04), in a layer after the AIPerf install. Compile command
  (`modal_common.MPI_FLAGS`): `nvcc --enable-tile -std=c++20 -arch=sm_90 multigpu/a2a_mock.cu -o build/a2a_mock
  -I/usr/lib/x86_64-linux-gnu/openmpi/include -lmpi -lnccl`; run: `mpirun --allow-run-as-root --oversubscribe -np 2 build/a2a_mock`.
  Modal: `modal_jobs/modal_a2a_mock.py` uses `gpu="H200:2"` (two H200 in one container), the same image and `TIMEOUT`
- The `week_04_05` benchmark `modal_jobs/modal_benchmark.py` also uses `modal_common.GPU` (H200): sm_90 binaries do not run on an A100
- Our image (week_07 Stage 1) also pip installs `fastapi==0.146.0`, `uvicorn==0.54.0`, `uv`, and `aiperf==0.13.0` in the venv `/opt/aiperf` (same as the vLLM image)
- vLLM and AIPerf (week_07 Stage 0, `modal_jobs/modal_vllm_aiperf.py`): vLLM has its own Modal image (base `nvidia/cuda:13.4.3-devel-ubuntu24.04`,
  `vllm==0.32.0` installed with uv), not mixed with our image; `aiperf==0.13.0` is installed in a separate venv (`/opt/aiperf`) of that image;
  `vllm serve` and `aiperf profile` run in the same H200 container and AIPerf connects to `localhost`; from week_07 Stage 5 vLLM runs with
  `--no-enable-prefix-caching`;
  AIPerf uses the completions endpoint with streaming, `--extra-inputs '{"ignore_eos": true, "temperature": 0}'` and `--tokenizer` set to the same Qwen3 model;
  per configuration the AIPerf summaries (`profile_export_aiperf.json` / `.csv`), the gzipped server log of the run and `run.txt` (requests,
  seconds, exit status) are copied to `build/aiperf/<server>-<model>/<workload>/<configuration>/` (not committed; only the summaries are brought
  back so the Modal function result stays small)
- vLLM on Qwen3-30B-A3B (final Stage 7a): one H200 as above; two H200 (`modal_vllm_aiperf.py --gpus 2`, `gpu="H200:2"`) with
  `--data-parallel-size 2 --enable-expert-parallel` (TP 1, vLLM 0.32.0 `docs/serving/expert_parallel_deployment.md` "Single Node
  Deployment"; all-to-all backend default `allgather_reducescatter`, 64 of the 128 experts per GPU); `--workload-name` takes several
  workloads separated by commas (one vLLM start); results in `build/aiperf/vllm-Qwen3-30B-A3B/` and `build/aiperf/vllm-dp2ep-Qwen3-30B-A3B/`
- Using the modal client in a cloud session (through an HTTPS proxy) requires `pip install 'modal[api-proxy-support]'`

## Workflow (every module follows this process)
1. `tests/generate_<module>_test.py`: run the HF module with random weights and write to SQLite according to the schema (`build/<module>_test.db`)
2. `modules/qwen3_<module>.cu`: the CUDA Tile C++ implementation, compiled into a shared library (`build/libqwen3_<module>.so`)
3. `tests/run_<module>.py`: call the shared library and compare with the expected outputs in the database
4. `modal_jobs/modal_<module>.py`: generate the database, compile and run the test on a Modal GPU (from week_07 Stage 0 the database is
   generated in the Modal container by `modal_common.compile_and_run`, which deletes and regenerates `build/<module>_test.db` before the test; the local
   `build/` is not uploaded)
- Directories (week_04_05 Stage 11): the files of a new module go into: reusable kernels and call sequences in `kernels/<module>.cuh`, the `extern "C"` wrapper in
  `modules/qwen3_<module>.cu`, the generator and the runner in `tests/` (`generate_<module>_test.py`, `run_<module>.py`; input construction shared by
  generators also goes in `tests/`), the Modal script in `modal_jobs/modal_<module>.py`; the schema and the SQLAlchemy models are in `schema/`,
  the inference server in `server/`, the C++ tokenizer and the self-contained programs in `engine/`, benchmarks in `benchmark/`,
  multi-GPU programs (MPI + NCCL, final Stage 8) in `multigpu/`; compiled artifacts (`.so`, executables)
  and generated `.db` files all go in `build/` (ignored by `.gitignore`, not committed)
- How to run: all commands use `final/` as the working directory; run `mkdir -p build` before running commands
  (`build/` is ignored by `.gitignore` and does not exist after a fresh checkout, so the generators cannot create `build/<module>_test.db`;
  on the remote side `modal_common.compile_module` / `compile_program` create it before compiling); Python scripts are always run with `python -m <directory>.<file name>`
  (e.g. `python -m tests.run_mlp build/mlp_test.db build/libqwen3_mlp.so`, `modal run -m modal_jobs.modal_mlp`),
  imports across directories start from the assignment root (e.g. `from schema import db`, `from tests.runner import run_tests`), and `sys.path` is not modified;
  `.cu` files include kernel headers with `#include "<x>.cuh"`, and nvcc gives the directory with `-Ikernels`; the remote working directory on Modal is the uploaded
  `final/` (`modal_common.WORKDIR`), and remote compiled artifacts also go into its `build/`
- The schema and the SQLAlchemy models are produced by week_04_05 Stage 1 and shared by all modules; no separate table is created for a single module
- Qwen3MLP is the first module implemented; later modules use the four MLP files as the structural template and reuse code as much as possible
- Shared files (week_04_05 Stage 3):
  - `tests/run_<module>.py` contains only TOL (with its derivation comment), the ctypes declarations and `run_case()`, then calls `runner.run_tests`
    and passes the result out with `sys.exit` (one file may test several class_names in turn, such as the two-level attention test);
    reading the database, comparison (including the shape check and the pad-row policy chosen by class_name), per-case output and the summary are all in `tests/runner.py`
  - `modal_jobs/modal_<module>.py` only defines the app and calls `modal_common.compile_and_run("<module>")`; the remote function returns the exit status of the test,
    and the local entrypoint does `raise SystemExit(...)`, so the exit status of the local `modal run` is the test result;
    the image, GPU, timeout and nvcc command are all in `modal_jobs/modal_common.py`
  - Shared kernels (week_04_05 Stage 5): tile code cannot be called across compilation units, so reusable kernels go in headers in `kernels/` and are `#include`d by each `modules/qwen3_<module>.cu`:
    `kernels/common.cuh` (includes, `bf16`, `finish_launches()`), `kernels/linear.cuh`, `kernels/rmsnorm.cuh`, `kernels/rope.cuh`;
    from week_04_05 Stage 6 also `kernels/attention.cuh` (the fused attention kernel and the call sequence of Qwen3Attention) and `kernels/mlp.cuh` (`gate_up_silu_kernel` and the call sequence of Qwen3MLP);
    from week_04_05 Stage 7 also `kernels/decoder_layer.cuh` (the residual addition `add_kernel` and the call sequence of Qwen3DecoderLayer `launch_qwen3_decoder_layer`, shared by `modules/qwen3_decoder_layer.cu` and `modules/qwen3_model.cu`)
  - Shared ctypes (week_04_05 Stage 8): `server/model_lib.py` (the ctypes declarations of `modules/qwen3_model.cu` in `load()`, and `forward()`, which assembles the weight pointers by state_dict name and
    allocates the scratch buffers), shared by `tests/run_model.py` and `server/server.py`; the error measure `runner.worst_ratio` is shared by `runner.run_tests`
    and `server/test_server.py`
  - Inference server (week_04_05 Stage 8): `server/server.py`, `server/test_server.py`, `modal_jobs/modal_server.py`; `modal_jobs/modal_common.py` additionally has `compile_module()`,
    `run_script()` and the Modal Volume that caches checkpoints (`final-hf-cache`, mounted as `HF_HOME`; `week_07` used `week7-hf-cache`)
  - Self-contained C++ programs (week_04_05 Stage 9): `kernels/model.cuh` (`embedding_kernel` and the call sequence of Qwen3ForCausalLM `launch_qwen3_model`,
    shared by `modules/qwen3_model.cu` and `engine/qwen3_generate.cu`; `modules/qwen3_model.cu` keeps only the `extern "C"` wrapper), `engine/tokenizer.h` (tokenizer
    loading, encode, decode, shared by `engine/qwen3_generate.cu` and `engine/qwen3_tokenize.cpp`), `engine/qwen3_generate.cu`, `engine/qwen3_tokenize.cpp`,
    `engine/test_generate.py`, `modal_jobs/modal_generate.py`; `server/test_inputs.py` (test prompts, block-boundary prompts, `MAX_NEW_TOKENS`, HF reference model) is shared by `server/test_server.py`
    and `engine/test_generate.py`; `modal_jobs/modal_common.py` additionally has `compile_program()`
  - Data-parallel server (final Stage 11): `server/dp_launch.py`, `server/dp_load_balancer.py`, `server/dp_api_server.py`,
    `server/dp_coordinator.py`, `server/dp_engine_core.py`, `server/dp_ipc.py`, `modal_jobs/modal_dp_server.py` (see "Data-parallel server")
  - Expert parallelism (final Stage 9): `kernels/moe_ep.cuh` (`launch_qwen3_moe_ep`, NCCL helpers), the EP entry points of
    `modules/qwen3_model.cu` (`qwen3_ep_unique_id`, `qwen3_ep_init`, `qwen3_ep_allreduce_max`, `qwen3_model_moe_idle`,
    `qwen3_moe_ep_i32` / `_bf16`; the model entry points take 6 more trailing ep arguments), `model_lib.Ep` / `ep_*` /
    `moe_idle`, `Scheduler.admit`; EP module test `modules/qwen3_moe_ep.cu`, `tests/run_moe_ep.py`, `modal_jobs/modal_moe_ep.py`
    (the Stage 6 database and generator, K processes, uneven token splits)
  - HTTP server (week_07 Stage 1): `server/http_server.py` (the OpenAI-compatible server and its engine thread, see "Server"),
    `server/test_http.py` (test H), `modal_jobs/modal_http.py`; `Server.generate_ids` (`server/server.py`) is the generation loop of the baseline mode,
    shared by `server.generate` (tests D / E), the benchmark and the HTTP server: per-row `max_new_tokens` and `ignore_eos` and an `on_step` callback,
    with the week_04_05 behaviour when they are not given
  - AIPerf (week_07 Stage 1): `modal_jobs/aiperf_common.py` (the AIPerf install, `aiperf_command()`, the workload, `wait_ready()`, saving the
    output files), shared by `modal_jobs/modal_vllm_aiperf.py` and `modal_jobs/modal_server_aiperf.py`, which differ only in the image and how the
    server is started; `modal_common.server_command()` starts our server (shared by `modal_server_aiperf.py` and `modal_http.py`)
  - KV cache (week_07 Stage 2): in `kernels/attention.cuh` `kv_store_kernel`, `kv_attention_kernel` (fused attention over the cache,
    q_len <= kv_len), `launch_qkv` (q/k/v_proj, norms, RoPE, shared by both attention call sequences) and `launch_qwen3_attention_kv`;
    `launch_qwen3_decoder_layer_kv` in `kernels/decoder_layer.cuh`; `last_token_kernel` and `launch_qwen3_model_kv` (prefill and decode steps,
    lm_head on the last position only) in `kernels/model.cuh`, `extern "C" qwen3_model_kv` in `modules/qwen3_model.cu`, `model_lib.kv_cache()` /
    `model_lib.forward_kv()`, `Server.generate_ids_kv`; module test four files `tests/generate_kv_attention_test.py`,
    `modules/qwen3_kv_attention.cu`, `tests/run_kv_attention.py`, `modal_jobs/modal_kv_attention.py` (class_name `Qwen3Attention+cache`, no
    pad-row policy in `runner.py`); `attention_inputs.cached_additive_mask`. KV layout per layer: K and V (batch, kv_heads, max_len, head_dim) bf16,
    K after k_norm and RoPE, allocated per batch with longest prompt + largest max_tokens slots; left-padded slots are masked
  - Paged KV cache (week_07 Stage 3): in `kernels/attention.cuh` `KV_BLOCK` (= `ATTN_BC` = 64), `paged_store_kernel`,
    `paged_attention_kernel` (fused, online softmax, reads K/V through the block table and per-row `seq_lens`, causal by position id;
    from final Stage 4 prefill only, see "Split-KV decode attention") and `launch_qwen3_attention_paged`; `launch_decoder_layer_with` (decoder_layer.cuh) and `launch_model_last_with` (model.cuh) are the shared bodies
    of the layer / last-position model call sequences, taking the attention / layer as a lambda (baseline, kv and paged keep their launch order);
    `launch_qwen3_decoder_layer_paged`, `launch_qwen3_model_paged`, `extern "C" qwen3_model_paged`; `model_lib.kv_pool()` / `forward_paged()`
    (with `step_buffers()`, `layer_weights()`, `head_weights()`, `model_scalars()`, `pointers()` shared with `forward_kv()`); `server.KVBlocks`
    (pools + free list), `server.blocks_for`, `Server.generate_ids_paged`; module test four files `tests/generate_paged_attention_test.py`,
    `modules/qwen3_paged_attention.cu`, `tests/run_paged_attention.py`, `modal_jobs/modal_paged_attention.py` (class_name `Qwen3Attention+paged`);
    `tests/kv_attention_inputs.py` (configurations, cases and the HF DynamicCache reference, shared by the kv and paged generators).
    Pool layout per layer: K and V (num_blocks, kv_heads, KV_BLOCK, head_dim) bf16, views of one (num_layers, 2, num_blocks, ...) allocation; only
    valid tokens are stored, logical slot = position id; block table (rows, max_blocks) int32
  - Continuous batching (week_07 Stage 4): `server.Sequence` (one request: prompt ids, max_tokens, ignore_eos, emit callback, block table,
    context, reservation) and `server.Scheduler` (iteration-level scheduling on `server.kv_blocks`, `step()` = admission, prefill, decode, finish),
    used by `http_server.run_continuous` (with `sequence_of`) and by the staggered-arrival test of `server/test_server.py` (mode full); no new kernel
    (prefill and decode go through `model_lib.forward_paged`); `Server.log_line` (one step-log line, `Server.log_step` uses it)
  - AIPerf measurements (week_07 Stage 5): workloads `smoke`, `W1`–`W6` (`aiperf_common.WORKLOADS`, `workload()`; W6 rates given at
    run time) and `aiperf_common.run_configs()` (every configuration of a workload in one server container), used by both AIPerf scripts
    (`--workload-name`, `--only`, `--requests`, `--repeat`, `--rates`; ours also `--max-batch-size`, `--num-kv-blocks`); week_07's results in
    `week_07/benchmark/aiperf_results.md` (not copied); step log fields `iter` (iteration start to start) and `kv_tokens` / `kv_slots` (`Server.begin_iteration`,
    `end_iterations`, `kv_log`)
  - Rope scaling (final Stage 2): `kernels/rope.cuh` `Rope {theta, inv_freq, scale}` replaces `theta` in every call sequence
    (`launch_rope`, `launch_qkv`, the attention / decoder layer / model call sequences); `rope_kernel` takes theta, an inv_freq
    table (head_dim / 2 fp32 values on the GPU; `nullptr` = plain RoPE, inv_freq computed in the kernel as before) and the
    attention scaling applied to cos and sin in fp32 (1 for plain RoPE). The `extern "C"` entry points `qwen3_model`,
    `qwen3_model_kv`, `qwen3_model_paged` and `qwen3_rope` take two more trailing arguments (inv_freq pointer, scaling); the
    other module wrappers pass plain RoPE. `model_lib.yarn()` (HF's `_compute_yarn_parameters`, same ops and dtypes, bitwise
    equal inv_freq) and `model_lib.rope_args()` (from `args["rope"]`, set by `Server(rope_scaling=...)`);
    `test_inputs.hf_model(..., rope_scaling, attn_implementation)`; module test class `Qwen3RotaryEmbedding+yarn` in the RoPE
    files (every value HF's YaRN computation reads stored as a module argument); long-context tests `server/test_long_context.py`
    (about 40K vs HF sdpa), `server/test_needle.py` (131072, no HF reference), `modal_jobs/modal_long_context.py`, and the
    needle prompt generator `test_inputs.needle_prompt`
  - Split-KV decode attention (final Stage 4): in `kernels/attention.cuh` `split_decode_kernel` (grid (splits, kv_heads,
    batch); one CTA runs the fused online-softmax attention of a KV head's `groups` query heads, rows of a `DECODE_ROWS` = 16
    row query tile, over a chunk of `chunk` KV blocks read through the block table, and writes the normalized partial
    output and its log-sum-exp in fp32; a chunk past seq_len gives o 0 and lse -FLT_MAX), `merge_decode_kernel` (grid
    (q_heads, batch); w_i = exp(lse_i - max lse), sum w_i o_i / sum w_i, rounded to bf16 once), `decode_splits` (the split
    rule: the largest power of two with batch × kv_heads × splits ≤ the SM count and splits ≤ max_blocks, at least 1, at
    most `DECODE_MAX_SPLITS` = 64; chunk = ceil(max_blocks / splits)) and `launch_paged_decode` (split + merge, also for
    one split). `launch_qwen3_attention_paged` uses it for decode (q_len = 1) and `paged_attention_kernel` for prefill;
    baseline and kv are unchanged. Scratch: `o_part` (batch, DECODE_MAX_SPLITS, q_heads, head_dim) and `lse` (batch,
    DECODE_MAX_SPLITS, q_heads) fp32, allocated per decode step by `model_lib.decode_buffers` (called from
    `forward_paged` next to `step_buffers`) and passed as two more pointers through `launch_qwen3_attention_paged`,
    `launch_qwen3_decoder_layer_paged`, `launch_qwen3_model_paged`, `extern "C" qwen3_model_paged` (after `logits`) and
    `qwen3_paged_attention` (after `out`); `tests/kv_attention_inputs.py` `DECODE_CASES` / `decode_cases()` (long decodes,
    cache built with the module's own projections) in the paged module test
  - MoE (final Stage 6, Qwen3-30B-A3B): `kernels/moe.cuh` with the `Moe` parameters (host struct: per-layer flags, num_experts,
    top_k, moe intermediate size, norm_topk, int32 / bf16 scratch) and `launch_qwen3_moe`, 7 launches per layer whatever the
    number of experts: router `launch_linear` (bf16 logits) -> `moe_topk_kernel` (fp32 softmax, top_k by `max_element`,
    renormalization, weights rounded to bf16, experts in ascending order) -> `moe_route_kernel` (one CTA, no atomics:
    counts, segment offsets, permuted row of every (token, slot), the grouped tile table) -> `moe_gather_kernel` (permuted
    copy of the inputs) -> `moe_gate_up_kernel` / `moe_down_kernel` (grouped GEMMs over the tile table, 32 x 64 x 64 (final Stage 16) or
    128 x 128 x 64 by `with_moe_tiles`) -> `moe_combine_kernel` (bf16(y * w) summed in ascending expert order, each add
    rounded to bf16: HF's eager `index_add_`). Expert weights in HF's stacked layout (`mlp.experts.gate_up_proj` (E, 2I, H),
    gate rows first, `mlp.experts.down_proj` (E, H, I)), built from the checkpoint's per-expert tensors at load time by
    `model_lib.stack_experts`. `launch_decoder_layer_with` takes `moe_layer` / `Moe` (trailing default arguments of every
    decoder layer and model call sequence: dense callers unchanged); an MoE layer passes its router, gate_up and down
    weights in the gate_w / up_w / down_w arrays. The `extern "C"` model entry points take 7 trailing arguments (flags host
    array, num_experts, top_k, moe_inter, norm_topk, two scratch pointers; `model_lib.moe_args`, sizes from
    `qwen3_moe_ws_i32` / `qwen3_moe_ws_bf16`), `qwen3_decoder_layer` the same with an `is_moe` flag. `model_lib.is_moe_layer`
    (mlp_only_layers, decoder_sparse_step). The server runs either model, chosen by the checkpoint's config.json
    (`num_experts`). Module test four files `tests/generate_moe_test.py`, `modules/qwen3_moe.cu`, `tests/run_moe.py`,
    `modal_jobs/modal_moe.py` (class_name `Qwen3MoeSparseMoeBlock`); MoE classes `Qwen3MoeDecoderLayer` /
    `Qwen3MoeForCausalLM` in the decoder layer and model tests; `tests/moe_inputs.py` (init, router near-tie rules).
    HF references of MoE models use `experts_implementation="eager"` (`test_inputs.hf_model`). `server/test_server.py` mode
    full runs in phases (`ours`, `hf_bf16`, `hf_fp32`, `compare`; `modal_server.py --phase`, results on the Volume)
  - Matrix-multiplication tiles (BM x BN x BK; final Stage 16 for decode, `kernels/linear.cuh` `with_linear_tiles`,
    `kernels/mlp.cuh` `with_gate_up_tiles`, `kernels/moe.cuh` `with_moe_tiles`): on the ALIGN16 (TMA) path with m < 128 rows
    `linear_kernel` 32 x 16 x 256 for n <= 1024 outputs, 32 x 32 x 128 for 1024 < n < 4096, 32 x 64 x 64 for n >= 4096;
    `gate_up_silu_kernel` 32 x 32 x 128; the MoE grouped kernels 32 x 64 x 64 (fewer than 128 rows per expert on average);
    prefill (m >= 128) 128 x 128 x 64 everywhere; the unaligned path keeps the Stage 3 tiles. Decode q / k / v projections
    run as one launch, `qkv_linear_kernel` 32 x 64 x 64 (`launch_qkv_linear`, used by `launch_qkv`; nq, nkv multiples of 64,
    no weight copy: it reads the three weights). Every tile gives bitwise the same outputs (the k chunks are accumulated in
    the same order), so the tile choice does not change any test number
  - Benchmark (week_04_05 Stage 10): `benchmark/benchmark.py`, `modal_jobs/modal_benchmark.py` (its results stay in `week_07/benchmark/benchmark_results.md`)
  - Shared by generators (week_04_05 Stage 6): `tests/attention_inputs.py` (the list of padding cases, 2D/4D masks, position_ids); from week_04_05 Stage 7 also `tests/layer_init.py` (decoder layer weight initialization `PROJ_SCALE`, `init_decoder_layer`)
- TOL derivation (required for every module from week_04_05 Stage 6): in the CPU replay, with the same inputs and weights as the test, also compute
  an fp32 reference without any intermediate rounding. For each class_name report three worst ratios: replay vs HF, HF vs fp32,
  replay vs fp32, and state in which case and at which position each worst ratio occurs. TOL is set from the worst "replay vs HF" ratio.
  If "replay vs fp32" exceeds 2 times "HF vs fp32", find the cause first, then set TOL.
  The three ratios go into the handoff report and PROGRESS.md. Analysis scripts are not committed.
- TOL convention as used (recorded in final Stage 13, not re-derived): TOL is a power of two at or above the worst "replay vs
  HF" ratio. Where that ratio leaves a small margin to the smallest such power, TOL is one power higher; per the derivation
  comments of the runners this is the case for: `Qwen3RMSNorm` (2^-7.11, TOL 2^-6), `Qwen3RotaryEmbedding` (2^-6.24, TOL
  2^-5), `Qwen3RotaryEmbedding+yarn` (2^-6.22, TOL 2^-5), `Qwen3Attention` (2^-3.08, TOL 2^-2), `Qwen3Attention+cache`
  (2^-4.19, TOL 2^-3), `Qwen3DecoderLayer` (2^-4.41, TOL 2^-3), `Qwen3ForCausalLM` (2^-3.10, TOL 2^-2) and
  `Qwen3MoeSparseMoeBlock` (2^-4.09, TOL 2^-3). At the smallest power: `Qwen3MLP` (2^-5.27, 2^-5), `eager_attention_forward`
  (2^-3.58, 2^-3), `Qwen3Attention+paged` (2^-3.86, 2^-3). `Qwen3MoeDecoderLayer` and `Qwen3MoeForCausalLM` (final Stage 6)
  reuse the dense TOLs (2^-3, 2^-2) without their own derivation; the expert-parallel test (`tests/run_moe_ep.py`) uses
  the MoE block's TOL

## Hard requirements
- All model computation is done in our own CUDA Tile kernels (including kernels newly written or extended for this assignment);
  vLLM, FlashInfer, cuBLAS or torch must not be used for model computation
- NCCL may be used only for communication between GPUs; it does not do model computation
- Attention fuses QK^T, online softmax and PV in one kernel; no attention matrix is materialized.
  For decode, the KV may be split into chunks processed by separate CTAs (split-KV / flash-decoding), whose
  partial outputs and log-sum-exp values are merged by a separate reduction kernel. (Pending decision P3, decided in
  final Stage 1.)
- All modules support batching (a batch dimension + padding mask)
- Single-module tests use random weights; end-to-end tests first use the real Qwen/Qwen3-0.6B weights, and finally Qwen/Qwen3-4B
- When generating reference data, HF uses attn_implementation="eager"

## Inference and text generation
- Autoregressive text generation: take a text prompt as input, generate tokens one by one, and finally decode them into text;
  the generation method is greedy (argmax of the logits of the last position), until eos or max_new_tokens
- The server supports several modes:
  - `baseline`: the behaviour of `week_04_05` — static batch, left padding + attention mask, every step reruns a full forward over the complete
    sequence (prompt + tokens generated so far); once a sequence has generated eos, later steps are filled with pad and not counted in the result.
    Its code path stays unchanged; it is the "no optimization" reference
  - `kv`: KV cache (prefill, then decode steps that process only the new token)
  - `paged`: KV cache + PagedAttention (the KV cache stored in fixed-size blocks, a block table per sequence)
  - `full`: `paged` + continuous batching (sequences join and leave the running batch at every step)
- Every mode is compared with HF (`server/test_server.py <lib> <model> <mode>`: D, E and L; paged and full with a pool of 64 blocks; full on
  staggered arrivals, every request against HF on its prompt alone): the logits of every step (within tolerance; for one forward, the error of this implementation vs HF fp32 does not
  exceed 2 times that of HF bf16 vs fp32) and the token ids of `generate(do_sample=False)` (and the decoded text)
- Near-tie rule for generation comparisons (week_07 Stage 0): a divergence from HF is accepted when HF's top1 − top2 logit gap at the first divergent step
  is below or equal to `NEAR_TIE = 0.5` (`server/test_inputs.py`, with its derivation; equality accepted from final Stage 3), and the sequence is compared only up to that step; use
  `test_inputs.compare_generation` in every new generation test
- Router near-tie rule for L of MoE models (final Stage 6, user decisions): an L step whose ratio exceeds 2 is accepted when, at
  that position or at an earlier position of the same request (prompt or earlier step: its expert choices reach the step
  through the KV cache), some layer has a router near tie in our router logits (top_k-th and (top_k + 1)-th within the
  2-bf16-ulp margin of `tests/moe_inputs.py`) and our selected experts in that layer differ from HF fp32's; every accepted
  step is printed with the layers, the logit gaps and the expert sets at its position, and the number of such earlier
  positions and the first one (`server/test_server.py` `moe_accepted`; our router logits from one baseline forward over
  prompt + our tokens, HF's from hooks). Other steps keep the 2x rule; dense models unchanged. For MoE models L is a
  sanity check under router flips; the strict numerical check of the MoE computation is the MoE module test
  (`Qwen3MoeSparseMoeBlock`: near-tie tokens excluded, TOL from the CPU replay derivation)
- Long-context correctness: up to 32768 positions, compare with HF eager as for every other test; beyond
  32768 (where YaRN is active), compare the logits with HF `attn_implementation="sdpa"` at about 40K tokens;
  at 131072 tokens there is no HF reference: only the performance measurement and a check that the
  generated text is coherent. (Pending decision P4, decided in final Stage 1.)
- `qwen3_generate` (`engine/qwen3_generate.cu`) is the self-contained C++ inference program of `week_04_05` (baseline generation process)

## Server
- An OpenAI-compatible HTTP server implemented in Python (`server/http_server.py`, FastAPI + uvicorn); it uses the HF tokenizer
- Start: `python -m server.http_server build/libqwen3_model.so <model> --mode baseline|kv|paged|full --max-batch-size 4 --port 8000 [--log-steps]
  [--num-kv-blocks 256] [--rope-scaling '<json>']`; the model (and in paged and full modes the block pool of `--num-kv-blocks` blocks) is loaded
  before the port opens
- `--rope-scaling` (final Stage 2): YaRN in every mode, e.g. the weekly measurement's
  `{"rope_type": "yarn", "factor": 4.0625, "original_max_position_embeddings": 32768, "rope_theta": 1000000}` (the JSON vLLM gets as
  `rope_parameters`); default plain RoPE. `server/test_server.py` takes the same JSON as an optional 4th argument (applied to our
  server and to every HF reference), `modal_jobs/modal_server.py` and `modal_jobs/modal_server_aiperf.py` take `--rope-scaling`
- Modes: `baseline` (`Server.generate_ids`) and `kv` (`Server.generate_ids_kv`: one prefill over the padded prompts, then decode steps of one token per
  row at cache slot prompt_len + t, positions as in baseline) and `paged` (`Server.generate_ids_paged`: the KV cache in the block pool; prefill
  stores only the valid prompt tokens, blocks_for(prompt length) blocks per row; decode runs only the rows still generating and takes a new block
  when a row crosses a block boundary; a row's blocks are released as soon as it finishes); all use the static-batch scheduling below
- `--log-steps` (the per-step log exception of "Code style"): one line per step, `step prefill|decode seqs <rows still generating> time <ms>`,
  printed at the start of the next iteration with `iter <ms>` (the iteration's total time, start to start; kv, paged and full also print
  `kv_tokens` / `kv_slots`, the running sequences' stored tokens and the allocated slots);
  in baseline the first step is called prefill and the others decode, although every step recomputes the whole sequence; paged appends
  `kv_blocks <blocks in use at the end of the step>`, and prints `admission: ...` when a request waits for free blocks; full logs one prefill
  line (`seqs` = sequences admitted, `running <sequences already running>`) and one decode line (`seqs` = sequences decoded) per iteration
- Endpoints: `GET /health` (200 once the model is loaded); `POST /v1/completions`
- Fields of `/v1/completions` (only what AIPerf 0.13.0 sends and reads):
  - request: `prompt` (a single string), `max_tokens` (default 16), `stream`, `ignore_eos`, `stream_options.include_usage`;
    `model`, `temperature` and other sampling fields are accepted and ignored (always greedy)
  - response: `id`, `object: "text_completion"`, `created`, `model`, `choices[0]` (`index`, `text`, `logprobs: null`, `finish_reason`: `stop` at eos,
    `length` at `max_tokens`), `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`)
  - `stream: true`: SSE, one `data:` event per token with new text, a final event with `finish_reason`, a usage event (empty `choices`) when
    `include_usage`, then `data: [DONE]`; the concatenated texts equal `tokenizer.decode(all generated tokens, skip_special_tokens=True)`; text
    ending in an incomplete multi-byte character is held back until it is complete
  - `return_token_ids: true` (non-standard, tests only, AIPerf never sends it): the last choice also carries `token_ids` (every generated token)
- Static-batch scheduling (baseline and kv): when the engine thread is idle it takes up to `--max-batch-size` waiting requests (FIFO), runs
  `Server.generate_ids` on them (left padding + attention mask, a full forward over the whole sequence every step) until every request of the batch
  has finished (kv: the same batch through `Server.generate_ids_kv`), each at its own `max_tokens` / eos (unless `ignore_eos`), finished rows
  filled with pad; each new token is pushed to its request
  after every step; requests that arrive during a batch wait for the next batch
- Admission in paged mode: a request joins the batch only if the free blocks cover blocks_for(prompt tokens + max_tokens) for it and for the
  requests admitted before it; otherwise it (and everything after it, FIFO) stays in the queue for the next batch; no preemption. A request that
  needs more blocks than the whole pool gets HTTP 400
- Continuous batching (full, `server.Scheduler`, engine thread `http_server.run_continuous`): before every iteration the requests that arrived
  are queued; one iteration is
  1. admission: waiting requests in arrival order (FCFS) join while fewer than `--max-batch-size` are running and the blocks not reserved by
     running sequences cover the next request's blocks_for(prompt tokens + max_tokens); the first that does not fit stops the admission (no
     preemption, no skipping);
  2. prefill: the admitted requests in one left-padded batch (as paged), giving each its first token;
  3. decode: every running sequence, including the ones just prefilled, one token at its own position / context (block tables, seq_lens);
     a new block when a sequence crosses a block boundary;
  4. a sequence at eos (unless ignore_eos) or max_tokens leaves at once and its blocks are released.
  Every token is pushed to its request as soon as its step is done
- AIPerf talks to it (and to vLLM) through the completions endpoint with streaming (`modal_jobs/modal_server_aiperf.py`)

## Data-parallel server (Part 5, final Stage 11)
- The vLLM V1 process architecture of `docs/assignment/` figure 2 on one node, TP = 1, DP = K (K = 1..8; expert parallelism
  for Qwen3-30B-A3B is added by Stage 9), 2K + 2 processes started and supervised by the launcher `server/dp_launch.py`:
  - HTTP load balancer `server/dp_load_balancer.py` on `--port`: `/v1/completions` round-robin over the K API servers,
    responses (streamed or not) passed through unchanged (httpx); `/health` 200 when every API server answers 200
  - K API servers `server/dp_api_server.py` on `--port + 1 .. --port + K`: `http_server.create_app` (the same request /
    response handling, `TextStream` detokenization) with its engine queue replaced by ZMQ; each request is tokenized and sent
    to the engine core with the lowest load (the coordinator's latest list plus the requests sent since); the port opens once
    every engine core has loaded its model
  - one DP coordinator `server/dp_coordinator.py`: the engine cores report their load (waiting + running requests) when it
    changes; it publishes the list to the API servers at every report and every second; MoE waves see below (Stage 9)
  - K engine cores `server/dp_engine_core.py`, engine core e on GPU e (`CUDA_VISIBLE_DEVICES=e` set by the launcher): `server.Server`
    and the full mode's `server.Scheduler`; every token goes back to its API server as soon as it is emitted
  - Qwen3-30B-A3B with K > 1 (final Stage 9, Part 3): the engine cores are the DP + EP ranks: engine core e holds every
    non-expert weight (embedding, attention, norms, routers, lm_head) and the contiguous expert range [ep_first_expert(e),
    ep_first_expert(e + 1)) (any K from 1 to 8, final Stage 15: the first 128 mod K ranks hold one expert more, e.g. 43, 43,
    42 at K = 3; for K dividing 128 vLLM's linear placement [e * 128 / K, (e + 1) * 128 / K); `kernels/moe_ep.cuh` /
    `model_lib.ep_first_expert`, the same ranges for the weights (`model_lib.Ep`, `stack_experts(..., ep)`), the dispatch and
    the combine); NCCL from C++ through ctypes (no torch.distributed): rank 0
    creates the unique id (`qwen3_ep_unique_id`), sends it to the coordinator, which publishes it on the `waves` PUB socket;
    every engine core calls `ncclCommInitRank` (`qwen3_ep_init`) before loading the model. K = 1 creates no communicator.
    MoE layers: `launch_qwen3_moe_ep` (`kernels/moe_ep.cuh`, through `Moe::ep_layer`): router / top-k / route / gather on the
    rank's tokens (the route step's expert order groups the rows by destination rank), counts per expert exchanged
    (grouped `ncclSend` / `ncclRecv`, copied to the host), rows dispatched to their experts' ranks, the grouped expert
    kernels on the received rows (tile table built on the host), results sent back and combined as on one GPU (ascending
    expert id, bf16 after each add). Exchange buffers sized for K x (the largest token count of the forward over the ranks)
    x top_k rows (`model_lib.ep_buffers`)
  - Waves (lock step of the EP ranks; `dp_coordinator.py --waves`, set by the launcher for an MoE model with K > 1): when
    no wave runs and an engine core reports a load > 0, the coordinator publishes ("start", n + 1); every engine core then
    iterates in lock step: take arrived requests, admission, an NCCL max all-reduce of (has work, prefill tokens, decode
    tokens), then the prefill forward if any rank prefills and the decode forward if any rank decodes, a rank without
    tokens running an empty forward (only the MoE exchanges, `qwen3_model_moe_idle` / `model_lib.moe_idle`; `step idle`
    in the step log). When the all-reduced has-work flag is 0 all ranks leave the wave at the same iteration and rank 0
    sends ("done", n); a request that arrived meanwhile (reported load > 0) starts the next wave at once; an engine core joins
    only waves newer than its last finished one. Dense models and K = 1 keep the independent engine cores (no waves)
  - The API servers break load ties round-robin (final Stage 9)
  - ZMQ (`server/dp_ipc.py`, ipc sockets in a temporary directory, Python objects): API servers → engine cores PUSH / PULL full
    mesh, engine cores → API servers PUSH / PULL full mesh, engine cores → coordinator PUSH / PULL, coordinator → API servers PUB / SUB
- P5 (decided in final Stage 11): with TP = 1 the model runs inside the engine core process, as in vLLM with TP = 1; there is no
  separate GPU worker process
- Start (from `final/`): `python -m server.dp_launch build/libqwen3_model.so Qwen/Qwen3-4B --dp 2 --port 8000 --max-batch-size 32
  --num-kv-blocks 6400 [--log-steps] [--rope-scaling '<json>']`; Qwen3-30B-A3B over K GPUs with DP + EP (Stage 9):
  `python -m server.dp_launch build/libqwen3_model.so Qwen/Qwen3-30B-A3B --dp K ...` (the model kind comes from its config.json); it prints `ready` when the load balancer's `/health` answers
  200, stops every process on SIGTERM / SIGINT or when one exits, and prefixes every process's output with its name
  (`[lb]`, `[api<a>]`, `[coordinator]`, `[engine<e>]`; with `--log-steps` an engine core also logs every request it receives)
- Modal: `modal_jobs/modal_dp_server.py --k K` (`gpu="H200:K"` through `with_options`), test H (`--test`) or an AIPerf workload
  (`aiperf_common`) against the load balancer's port; results in `build/aiperf/ours-dp<K>-<model>/<workload>/`
- Packages (pinned in the image and `requirements.txt`): `pyzmq==27.1.0`, `httpx==0.28.1`

## Code style
- Short, plain, readable; one assignment per line; no extra defensive checks
- This is a controlled pipeline on data we generate ourselves; trust the data format and do not add redundant validation
- No extra infrastructure such as debugging, provenance tracking or experiment tracking, and no abstractions for hypothetical future needs
- Exception: the server may have an optional per-step log (prefill or decode, number of sequences in the batch, time of the step, number of KV blocks
  in use) to analyse performance bottlenecks

## Git
- The main branch of this project is `final` (not the repository default branch)
- Each stage starts a new branch from the latest `final`, named `final-stage-<N>-<name>`
  (for example `final-stage-0-setup`)
- The target (base) branch of a PR must be `final`, never the repository default branch
- Never push directly to `final`, `week_07` or the repository default branch
- `week_04_05/`, `week_07/` and the `week_04_05` / `week_07` branches are read-only
- Do not commit large files: model weights, generated .db databases, compiled artifacts (.so) and AIPerf outputs are all in .gitignore (`final/.gitignore`;
  .db files and compiled artifacts go in `build/`)

## Weekly long-context measurement
- Model Qwen/Qwen3-4B, YaRN factor 4.0625, original_max_position_embeddings 32768, on both vLLM and our server
  (32768 × 4.0625 = 133120 positions cover the 131072 + 256 = 131328 of the sequence; with factor 4.0, the Qwen3 model-card value,
  the table has 131072 positions and vLLM 0.32.0 fails at the first decode step, position 131072; user decision, final Stage 0).
- GPU: one H200 on Modal.
- Input exactly 131072 tokens, output exactly 256 tokens (ignore_eos, temperature 0), concurrency 1,
  streaming completions endpoint.
- vLLM: max_model_len 131328, prefix caching disabled, other defaults kept; pinned vLLM 0.32.0 and
  AIPerf 0.13.0.
- vLLM: 1 warmup + 3 measured requests. Our server: as many measured requests as the run time allows (at
  least 1).
- Record each run as a row in `benchmark/weekly_report.md`.

## Pending decisions
These are not decided. When a stage depends on one, stop and raise it in the handoff report; do not
choose a side.
- P2: whether "without using PyTorch" forbids importing torch in the server at run time (test generation
  and HF references use PyTorch either way).
- P6: whether profiling scripts (nsys / ncu) are an allowed exception to "no extra infrastructure".
- P7: the submission format of the final project (deadline, what to submit besides the `final/` link
  and commit hash).

## Progress record
- At the end of each stage, update `final/PROGRESS.md`:
  the stage status (Not started / In progress / PR opened / Merged) and important decisions

## Handoff report
At the end of each stage, you (Claude Code) fill in and output a handoff report in the following format.
Fill in every field; if an item does not apply, write "None".

```markdown
## Handoff report: Stage N - <name>
- Branch / PR: (branch name, PR link, base branch of the PR)
- Added/modified files: (one sentence per file)
- How to run: (concrete commands)
- Test results: passed X / total Y; max absolute error; tolerance used
- Test coverage: which batch sizes, sequence lengths, dtypes etc. are covered
- Deviations from the instructions: (what was not done as instructed, and why)
- Uncertainties / questions needing human judgment:
- Known limitations:
```
