# Project rules

## Goal
Implement a batched inference engine for Qwen3 in CUDA Tile C++ (an HPC course assignment), built from scratch.
Reference implementation: modeling_qwen3.py of HF transformers.
This assignment only requires correctness, not performance; performance optimization is left to later assignments.

## Repository and directory scope
- This repository contains several course assignments. Everything for this assignment is in the `week7_qwen3_4B_cuTile/` folder
- Only add or modify files inside `week7_qwen3_4B_cuTile/`; do not change the folders of other assignments or the files at the repository root
- All commands (test generation, compilation, Modal runs) use `week7_qwen3_4B_cuTile/` as the working directory
- Modal scripts mount only the `week7_qwen3_4B_cuTile/` folder, not the whole repository

## CUDA Tile C++ reference material (important)
- CUDA Tile C++ is a new API added only in CUDA 13.3; your training data very likely has no accurate knowledge of it
- Before writing any CUDA Tile code, first read the official documentation and course examples in `docs/cutile/`
- API usage follows `docs/cutile/` and the .cu files of this project that already compile
- When unsure whether an API exists or how to use it, do not guess: check the documentation first; if it is not there, list the question in the handoff report
- When compilation fails, put the full error output in the handoff report; do not switch to non-CUDA Tile code just to make it compile

## Toolchain
- Compilation and execution both happen on Modal GPUs (there is no local GPU)
- The Modal image, CUDA version, GPU model and compile command follow the configuration validated by the first step of Stage 2 (the vector add smoke test), recorded below in this section
- Configuration validated by the Stage 2 vector add smoke test (2026-10-18; the smoke test directory was removed in Stage 12 and can be found in the git history):
  - Modal image: `modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")`,
    pip installs `torch==2.14.1` (ships its own CUDA 13.0 runtime), `safetensors==0.8.0`, `sqlalchemy>=2.0`, `numpy`
  - CUDA version: 13.4 (image 13.4.3, nvcc V13.4.92); driver 610.57.04
  - GPU: Modal `gpu="A10"` (has been assigned both NVIDIA A10G and NVIDIA A10, both sm_86, both work)
  - Compile command:
    `nvcc --enable-tile -std=c++20 -arch=sm_80 -shared -Xcompiler -fPIC -Ikernels modules/qwen3_<module>.cu -o build/libqwen3_<module>.so`
  - The `.so` is called through ctypes; the `extern "C"` wrapper functions return `cudaError_t` (0 means success)
  - `sqlite3.sqlite_version` in the image is 3.44.2 (≥ 3.37)
- Compile command for executables (from Stage 9: `engine/qwen3_generate.cu`, `engine/qwen3_tokenize.cpp`) (`modal_jobs/modal_common.compile_program`):
  `nvcc --enable-tile -std=c++20 -arch=sm_80 -Ikernels engine/<x> -o build/<x without extension> -I/opt/tokenizers-cpp/include -I/opt/nlohmann
  -L/opt/tokenizers-cpp/rust/target/release -ltokenizers_c -ldl -lpthread -lm`
- The C++ tokenizer and the JSON library are fetched at pinned versions when the Modal image is built (`modal_jobs/modal_common.py`) and are not committed to the repository:
  - mlc-ai/tokenizers-cpp, commit `c586c52f93f7b060753bd2388eb96a105cb7374d`, cloned to `/opt/tokenizers-cpp`;
    with Rust 1.97.0 installed by rustup, run `cargo generate-lockfile`, `cargo update -p tokenizers --precise 0.21.4`,
    `cargo build --release` in `rust/` to get the static library `libtokenizers_c.a`; programs use its C API (`include/tokenizers_c.h`) through `engine/tokenizer.h`
  - The single header `json.hpp` of nlohmann/json v3.11.3 (GitHub release), placed at `/opt/nlohmann/nlohmann/json.hpp`
  - The executables do not depend on Python at run time (the tokenizer library is linked statically)
- For benchmarks (from Stage 10), only `modal_jobs/modal_benchmark.py` uses Modal `gpu="A100-80GB"` (sm_80, consistent with `-arch=sm_80`);
  the other module tests and the end-to-end tests still use `modal_common.GPU` (A10)
- Using the modal client in a cloud session (through an HTTPS proxy) requires `pip install 'modal[api-proxy-support]'`

## Workflow (every module follows this process)
1. `tests/generate_<module>_test.py`: run the HF module with random weights and write to SQLite according to the schema (`build/<module>_test.db`)
2. `modules/qwen3_<module>.cu`: the CUDA Tile C++ implementation, compiled into a shared library (`build/libqwen3_<module>.so`)
3. `tests/run_<module>.py`: call the shared library and compare with the expected outputs in the database
4. `modal_jobs/modal_<module>.py`: compile and run the test on a Modal GPU
- Directories (from Stage 11): the files of a new module go into: reusable kernels and call sequences in `kernels/<module>.cuh`, the `extern "C"` wrapper in
  `modules/qwen3_<module>.cu`, the generator and the runner in `tests/` (`generate_<module>_test.py`, `run_<module>.py`; input construction shared by
  generators also goes in `tests/`), the Modal script in `modal_jobs/modal_<module>.py`; the schema and the SQLAlchemy models are in `schema/`,
  the inference server in `server/`, the C++ tokenizer and the self-contained programs in `engine/`, benchmarks in `benchmark/`; compiled artifacts (`.so`, executables)
  and generated `.db` files all go in `build/` (ignored by `.gitignore`, not committed)
- How to run (from Stage 11): all commands use `week7_qwen3_4B_cuTile/` as the working directory; run `mkdir -p build` before running commands
  (`build/` is ignored by `.gitignore` and does not exist after a fresh checkout, so the generators cannot create `build/<module>_test.db`;
  on the remote side `modal_common.compile_module` / `compile_program` create it before compiling); Python scripts are always run with `python -m <directory>.<file name>`
  (e.g. `python -m tests.run_mlp build/mlp_test.db build/libqwen3_mlp.so`, `modal run -m modal_jobs.modal_mlp`),
  imports across directories start from the assignment root (e.g. `from schema import db`, `from tests.runner import run_tests`), and `sys.path` is not modified;
  `.cu` files include kernel headers with `#include "<x>.cuh"`, and nvcc gives the directory with `-Ikernels`; the remote working directory on Modal is the uploaded
  `week7_qwen3_4B_cuTile/` (`modal_common.WORKDIR`), and remote compiled artifacts also go into its `build/`
- The schema and the SQLAlchemy models are produced by Stage 1 and shared by all modules; no separate table is created for a single module
- Qwen3MLP is the first module implemented; later modules use the four MLP files as the structural template and reuse code as much as possible
- Shared files (from Stage 3):
  - `tests/run_<module>.py` contains only TOL (with its derivation comment), the ctypes declarations and `run_case()`, then calls `runner.run_tests`
    and passes the result out with `sys.exit` (one file may test several class_names in turn, such as the two-level attention test);
    reading the database, comparison (including the shape check and the pad-row policy chosen by class_name), per-case output and the summary are all in `tests/runner.py`
  - `modal_jobs/modal_<module>.py` only defines the app and calls `modal_common.compile_and_run("<module>")`; the remote function returns the exit status of the test,
    and the local entrypoint does `raise SystemExit(...)`, so the exit status of the local `modal run` is the test result;
    the image, GPU, timeout and nvcc command are all in `modal_jobs/modal_common.py`
  - Shared kernels (from Stage 5): tile code cannot be called across compilation units, so reusable kernels go in headers in `kernels/` and are `#include`d by each `modules/qwen3_<module>.cu`:
    `kernels/common.cuh` (includes, `bf16`, `finish_launches()`), `kernels/linear.cuh`, `kernels/rmsnorm.cuh`, `kernels/rope.cuh`;
    from Stage 6 also `kernels/attention.cuh` (the fused attention kernel and the call sequence of Qwen3Attention) and `kernels/mlp.cuh` (`gate_up_silu_kernel` and the call sequence of Qwen3MLP);
    from Stage 7 also `kernels/decoder_layer.cuh` (the residual addition `add_kernel` and the call sequence of Qwen3DecoderLayer `launch_qwen3_decoder_layer`, shared by `modules/qwen3_decoder_layer.cu` and `modules/qwen3_model.cu`)
  - Shared ctypes (from Stage 8): `server/model_lib.py` (the ctypes declarations of `modules/qwen3_model.cu` in `load()`, and `forward()`, which assembles the weight pointers by state_dict name and
    allocates the scratch buffers), shared by `tests/run_model.py` and `server/server.py`; the error measure `runner.worst_ratio` is shared by `runner.run_tests`
    and `server/test_server.py`
  - Inference server (from Stage 8): `server/server.py`, `server/test_server.py`, `modal_jobs/modal_server.py`; `modal_jobs/modal_common.py` additionally has `compile_module()`,
    `run_script()` and the Modal Volume that caches checkpoints (`week7-hf-cache`, mounted as `HF_HOME`)
  - Self-contained C++ programs (from Stage 9): `kernels/model.cuh` (`embedding_kernel` and the call sequence of Qwen3ForCausalLM `launch_qwen3_model`,
    shared by `modules/qwen3_model.cu` and `engine/qwen3_generate.cu`; `modules/qwen3_model.cu` keeps only the `extern "C"` wrapper), `engine/tokenizer.h` (tokenizer
    loading, encode, decode, shared by `engine/qwen3_generate.cu` and `engine/qwen3_tokenize.cpp`), `engine/qwen3_generate.cu`, `engine/qwen3_tokenize.cpp`,
    `engine/test_generate.py`, `modal_jobs/modal_generate.py`; `server/test_inputs.py` (test prompts, `MAX_NEW_TOKENS`, HF reference model) is shared by `server/test_server.py`
    and `engine/test_generate.py`; `modal_jobs/modal_common.py` additionally has `compile_program()`
  - Benchmark (from Stage 10): `benchmark/benchmark.py`, `benchmark/benchmark_results.md`, `modal_jobs/modal_benchmark.py`
  - Shared by generators (from Stage 6): `tests/attention_inputs.py` (the list of padding cases, 2D/4D masks, position_ids); from Stage 7 also `tests/layer_init.py` (decoder layer weight initialization `PROJ_SCALE`, `init_decoder_layer`)
- TOL derivation (required for every module from Stage 6): in the CPU replay, with the same inputs and weights as the test, also compute
  an fp32 reference without any intermediate rounding. For each class_name report three worst ratios: replay vs HF, HF vs fp32,
  replay vs fp32, and state in which case and at which position each worst ratio occurs. TOL is set from the worst "replay vs HF" ratio.
  If "replay vs fp32" exceeds 2 times "HF vs fp32", find the cause first, then set TOL.
  The three ratios go into the handoff report and PROGRESS.md. Analysis scripts are not committed.

## Hard requirements
- All model computation is done in CUDA Tile kernels; torch/cuBLAS must not be called for model computation
- Attention must be a single fused kernel (flash attention, online softmax)
- All modules support batching (a batch dimension + padding mask)
- Single-module tests use random weights; end-to-end tests first use the real Qwen/Qwen3-0.6B weights, and finally Qwen/Qwen3-4B
- When generating reference data, HF uses attn_implementation="eager"

## Inference and text generation
- No KV cache is implemented (a KV cache is a performance optimization, not needed for this assignment)
- Autoregressive text generation must be implemented: take a text prompt as input, generate tokens one by one, and finally decode them into text
- Generation method: for every generated token, rerun a full forward over the complete sequence (prompt + tokens generated so far),
  take the logits of the last position, choose the next token with greedy (argmax), and append it to the end of the sequence;
  until eos is reached or max_new_tokens is reached
- Without a KV cache there is no distinction between prefill and decode phases; every step is the same full forward
- `qwen3_generate` (`engine/qwen3_generate.cu`) is the self-contained C++ inference program and `server/server.py` is the Python inference server; both use the same generation process
- When sequences in a batch have different lengths, use left padding + an attention mask; once a sequence has generated eos,
  later steps are filled with pad and no longer counted in the result
- Two comparisons against HF: the logits of one forward (the error of this implementation vs HF fp32 does not exceed 2 times that of HF bf16 vs fp32),
  and the generation result of HF generate(do_sample=False, use_cache=False) (token ids and text)

## Code style
- Short, plain, readable; one assignment per line; no extra defensive checks
- This is a controlled pipeline on data we generate ourselves; trust the data format and do not add redundant validation
- No extra infrastructure such as debugging, provenance tracking or experiment tracking, and no abstractions for hypothetical future needs

## Git
- The main branch of this assignment is `week7_qwen3_4B_cuTile` (not the repository default branch)
- Each stage starts a new branch from the latest `week7_qwen3_4B_cuTile`, named `week7-stage-<N>-<name>`
  (for example `week7-stage-2-mlp`)
- The target (base) branch of a PR must be `week7_qwen3_4B_cuTile`, never the repository default branch
- Never push directly to `week7_qwen3_4B_cuTile` or the repository default branch
- Do not commit large files: model weights, generated .db databases and compiled artifacts (.so) are all in .gitignore (`week7_qwen3_4B_cuTile/.gitignore`;
  .db files and compiled artifacts go in `build/`)

## Progress record
- At the end of each stage, update `week7_qwen3_4B_cuTile/PROGRESS.md`:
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
