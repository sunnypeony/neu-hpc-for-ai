# Qwen3 batched inference in CUDA Tile C++

## 1. Overview

This folder is an HPC course assignment: a batched inference engine for Qwen3 (target model Qwen/Qwen3-4B), written from
scratch in CUDA Tile C++. The reference implementation is `modeling_qwen3.py` of HF transformers. The assignment asks
for correctness only, not performance.

What is done:
- Every module (Qwen3MLP, Qwen3RMSNorm, rotary embedding, fused attention, Qwen3Attention, Qwen3DecoderLayer,
  Qwen3ForCausalLM) has a single-module test with random weights against HF, and all cases pass.
- With the real Qwen3-0.6B and Qwen3-4B checkpoints, the logits of one forward are within the end-to-end criterion, and
  greedy generation gives the same token ids as HF `generate(do_sample=False, use_cache=False)`.
- A C++ tokenizer (the C API of the HF tokenizers Rust library) makes the generation program `qwen3_generate` fully
  self-contained: no Python at run time. Its output matches HF and the Python server.
- The performance has been measured against HF on an A100-80GB.

## 2. Architecture

```mermaid
flowchart TD
    schema["schema/<br/>schema.sql + SQLAlchemy models"]
    gen["tests/generate_#lt;module#gt;_test.py<br/>HF module, random weights (CPU)"]
    db[("build/#lt;module#gt;_test.db")]
    kernels["kernels/*.cuh<br/>tile kernels + call sequences"]
    modules["modules/qwen3_#lt;module#gt;.cu<br/>extern #quot;C#quot; wrappers"]
    so["build/libqwen3_#lt;module#gt;.so"]
    runner["tests/run_#lt;module#gt;.py + tests/runner.py<br/>ctypes call, compare with TOL"]
    modal["modal_jobs/modal_#lt;module#gt;.py<br/>compile + run on a Modal GPU"]

    schema --> gen --> db --> runner
    kernels --> modules --> so --> runner
    runner --> modal

    subgraph e2e_py["End-to-end: Python server"]
        hf_tok["HF tokenizer (Python)"]
        server["server/server.py<br/>Server.generate"]
        model_lib["server/model_lib.py (ctypes)"]
        libmodel["build/libqwen3_model.so"]
        hf_tok --> server --> model_lib --> libmodel
    end

    subgraph e2e_cpp["End-to-end: self-contained C++ engine"]
        cpp_tok["engine/tokenizer.h<br/>tokenizers-cpp C API"]
        generate["engine/qwen3_generate.cu<br/>build/qwen3_generate"]
        cpp_tok --> generate
    end

    kernels --> libmodel
    kernels --> generate
```

How the kernels compose:

```
rmsnorm.cuh   rope.cuh   linear.cuh
      \          |          /   \
       \         |         /     mlp.cuh (gate_up_silu_kernel + linear for down_proj)
        attention.cuh (projections, q_norm/k_norm, RoPE, fused attention, o_proj)
                 \              /
               decoder_layer.cuh (RMSNorm, attention, add_kernel, RMSNorm, MLP, add_kernel)
                         |
                     model.cuh (embedding_kernel, decoder layers, final RMSNorm, lm_head)
```

All headers include `common.cuh`. Reusable kernels live in headers because CUDA Tile code cannot call into another
compilation unit; each `modules/qwen3_<module>.cu` (and `engine/qwen3_generate.cu`) includes what it needs and keeps
only the `extern "C"` wrapper.

Key design decisions (from CLAUDE.md and PROGRESS.md):
- Weights and activations are bf16. Kernels compute internally in fp32 (matmuls accumulate in fp32) and round once when
  they write; tensors passed between kernels are bf16.
- Attention is a single fused kernel (flash attention with online softmax): GQA, the causal mask generated from the
  query/key indices inside the kernel, and the padding mask read from the 2-d `attention_mask`. Its layout is
  (batch, seq_len, heads, head_dim), so the module needs no transpose.
- Batches use left padding + an attention mask; position ids are built from the mask as HF generate does
  (`cumsum - 1`, pad positions 0). Only left padding is supported.
- No KV cache: every generation step reruns the full forward over the whole sequence and takes the argmax of the last
  position's logits (greedy). There is no prefill / decode split.
- Reference data is generated with HF `attn_implementation="eager"`.

## 3. Repository layout

All paths are relative to `week_04_05/`. Each Python directory also has an empty `__init__.py`, so scripts
run as `python -m <directory>.<file>` from this folder.

- Root
  - `README.md`: this file.
  - `CLAUDE.md`: project rules for the coding agent (scope, toolchain, workflow, hard requirements, TOL rule, Git rules,
    handoff report format).
  - `PROGRESS.md`: stage log, important decisions and recorded results.
  - `requirements.txt`: Python dependencies (torch, transformers, safetensors, sqlalchemy, numpy, modal).
  - `.gitignore`: ignores `build/`, databases, compiled artifacts and weights.
- `schema/`
  - `schema.sql`: the single source of the schema: tables `module`, `module_arg`, `test_case` (STRICT).
  - `db.py`: SQLAlchemy models matching `schema.sql`; `connect(path)` creates the database and enables foreign keys.
  - `check_db.py`: minimal write/read-back check of the schema and models.
- `kernels/`
  - `common.cuh`: includes, `bf16`, `finish_launches()`.
  - `linear.cuh`: `linear_kernel`, y = x Wᵀ with fp32 accumulation.
  - `rmsnorm.cuh`: `rmsnorm_kernel` over (rows, hidden).
  - `rope.cuh`: `rope_kernel`, rotary embedding in the (batch, seq, heads, head_dim) layout.
  - `attention.cuh`: the fused attention kernel and the Qwen3Attention call sequence.
  - `mlp.cuh`: `gate_up_silu_kernel` and the Qwen3MLP call sequence.
  - `decoder_layer.cuh`: `add_kernel` (residual) and the Qwen3DecoderLayer call sequence.
  - `model.cuh`: `embedding_kernel` and the Qwen3ForCausalLM call sequence `launch_qwen3_model`.
- `modules/` (one shared library each, `extern "C"` entry points returning `cudaError_t`)
  - `qwen3_mlp.cu`, `qwen3_rmsnorm.cu`, `qwen3_rope.cu`: entry points for the single modules.
  - `qwen3_attention.cu`: `qwen3_attention_core` (fused kernel only) and `qwen3_attention` (whole module).
  - `qwen3_decoder_layer.cu`: `qwen3_decoder_layer`.
  - `qwen3_model.cu`: `qwen3_model`, the full forward with the layer loop in C++.
- `tests/`
  - `generate_mlp_test.py`, `generate_rmsnorm_test.py`, `generate_rope_test.py`, `generate_attention_test.py`,
    `generate_decoder_layer_test.py`, `generate_model_test.py`: run the HF module with random weights on the CPU and
    write the cases into a database.
  - `run_mlp.py`, `run_rmsnorm.py`, `run_rope.py`, `run_attention.py`, `run_decoder_layer.py`, `run_model.py`: TOL,
    ctypes declarations and `run_case()` for each module.
  - `runner.py`: reads the cases, compares, prints per-case lines and the summary; `worst_ratio` error measure.
  - `attention_inputs.py`: padding cases (`MASKS`), 2-d/4-d masks, `position_ids_for`, pad scaling.
  - `layer_init.py`: decoder layer weight initialization (`PROJ_SCALE`, `init_decoder_layer`).
- `modal_jobs/`
  - `modal_common.py`: Modal image (CUDA image, pip packages, C++ tokenizer build), GPU, timeout, nvcc commands,
    `compile_module`, `compile_program`, `run_script`, `compile_and_run`, the `week7-hf-cache` Volume.
  - `modal_mlp.py`, `modal_rmsnorm.py`, `modal_rope.py`, `modal_attention.py`, `modal_decoder_layer.py`,
    `modal_model.py`: compile one module and run its test on a GPU.
  - `modal_server.py`: end-to-end server test (D, E), or `server.py` on one prompt.
  - `modal_generate.py`: tests of the C++ programs (F, G), or `qwen3_generate` on one prompt.
  - `modal_benchmark.py`: the benchmark on an A100-80GB.
- `server/`
  - `server.py`: the Python inference server (`Server`: checkpoint loading at a pinned revision, `forward`, `generate`,
    `generate_ids`); its command line generates 32 new tokens for the given prompts.
  - `model_lib.py`: ctypes binding of `qwen3_model.cu` (`load`, `forward`); used by `tests/run_model.py` and
    `server/server.py` (and through `Server` by `benchmark/benchmark.py`).
  - `test_server.py`: end-to-end tests D (logits) and E (generation) against HF.
  - `test_inputs.py`: the 4 test prompts, `MAX_NEW_TOKENS`, the HF reference model; shared by `test_server.py` and
    `engine/test_generate.py`.
- `engine/`
  - `tokenizer.h`: tokenizer loading, encode, decode on the tokenizers-cpp C API.
  - `qwen3_generate.cu`: the self-contained generation program `qwen3_generate <model_dir> <max_new_tokens> <prompt> ...`
    (reads config.json, generation_config.json, `*.safetensors`, tokenizer.json; prints one JSON line per prompt).
  - `qwen3_tokenize.cpp`: small encode/decode program for test F.
  - `test_generate.py`: tests F (tokenizer) and G (generation) against HF.
- `benchmark/`
  - `benchmark.py`: times one forward and generation, this implementation against HF, on Qwen/Qwen3-4B.
  - `benchmark_results.md`: the recorded result tables.
- `build/` (not committed): test databases, compiled `.so` files and executables.
- `docs/cutile/`: CUDA Tile reference material (`CHEATSHEET.md`, `API_REFERENCE.md`, full official documentation in
  `official/`, NVIDIA samples, course examples, `README.md`).

## 4. Reproducing the results

All commands run from `week_04_05/`. Compilation and all GPU work happen on Modal: image
`nvidia/cuda:13.4.3-devel-ubuntu24.04` with Python 3.12 (CUDA 13.4, nvcc V13.4.92), GPU `A10` for the module and
end-to-end tests, and `A100-80GB` for the benchmark only. The test databases are generated locally on the CPU and
uploaded with the folder.

Environment:
```
pip install -r requirements.txt
modal setup                              # log in to Modal (or set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET)
mkdir -p build                           # build/ is gitignored and missing after a fresh checkout
python -m schema.check_db                # expected: prints "ok"
```

Generate the test databases (local CPU):
```
python -m tests.generate_mlp_test build/mlp_test.db
python -m tests.generate_rmsnorm_test build/rmsnorm_test.db
python -m tests.generate_rope_test build/rope_test.db
python -m tests.generate_attention_test build/attention_test.db
python -m tests.generate_decoder_layer_test build/decoder_layer_test.db
python -m tests.generate_model_test build/model_test.db
```
Expected: each prints `wrote ... modules ... cases to build/<module>_test.db`. `decoder_layer_test.db` is about 252 MB
and `model_test.db` about 104 MB.

Single-module tests (compile `modules/qwen3_<module>.cu` and run `tests/run_<module>.py` on an A10):
```
modal run -m modal_jobs.modal_mlp
modal run -m modal_jobs.modal_rmsnorm
modal run -m modal_jobs.modal_rope
modal run -m modal_jobs.modal_attention
modal run -m modal_jobs.modal_decoder_layer
modal run -m modal_jobs.modal_model
```
Expected: every case prints `PASS`, the last line is `<class_name>: passed N / N, ...` (attention prints two such lines),
and the local exit status is 0. The numbers are in section 7.

End-to-end server tests (real checkpoints, downloaded at pinned revisions into the `week7-hf-cache` Volume):
```
modal run -m modal_jobs.modal_server --model Qwen/Qwen3-0.6B
modal run -m modal_jobs.modal_server --model Qwen/Qwen3-4B
modal run -m modal_jobs.modal_server --model Qwen/Qwen3-4B --prompt "北京是中国的"   # generate text for one prompt
```
Expected: the tests end with `Qwen/Qwen3-0.6B: D PASS, E PASS` (resp. `Qwen/Qwen3-4B: ...`) and exit status 0.

Self-contained C++ programs:
```
modal run -m modal_jobs.modal_generate --model Qwen/Qwen3-0.6B
modal run -m modal_jobs.modal_generate --model Qwen/Qwen3-4B
modal run -m modal_jobs.modal_generate --model Qwen/Qwen3-4B --prompt "北京是中国的"
```
Expected: the tests end with `<model>: F PASS, G PASS` and exit status 0. With `--prompt`, `qwen3_generate` prints one
JSON line (`prompt_ids`, `ids`, `text`); its `text` is the same as what `modal_server --prompt` prints for the same model
and prompt.

Benchmark (A100-80GB):
```
modal run -m modal_jobs.modal_benchmark
```
Expected: runs every configuration, prints two Markdown tables, exit status 0. Timings vary from run to run; the
recorded tables are in `benchmark/benchmark_results.md`.

## 5. Testing methodology

What a case stores. The schema has three tables: `module` (class name and the weights as a safetensors blob),
`module_arg` (every scalar the computation uses, one per row, including values HF would take from defaults, e.g.
`rms_norm_eps`, `rope_theta`, `head_dim`, `hidden_act`), and `test_case` (the forward's tensor inputs and the expected
outputs, both safetensors). dtypes and shapes come from the tensors themselves. This is enough to redo the same
computation on the CUDA side without HF: the weights, the configuration scalars and the inputs fully determine the
output. Several cases share one `module` row and so one copy of its weights. The tolerance, the device,
`attn_implementation="eager"` and which outputs are compared are fixed runner policies, not stored.

Comparison. `tests/runner.py` checks the shape first, then requires
`|actual - expected| <= TOL * (|expected| + mean|expected|)` for every element. For cases with an `attention_mask`, pad
rows follow a policy chosen by class name: the attention classes must output 0 in pad query rows; for
Qwen3DecoderLayer and Qwen3ForCausalLM pad rows are not compared but must be finite (a NaN there would leak into later
layers through 0 × NaN).

How TOL is chosen. Each module's cases are replayed on the CPU with the kernel's numerics (fp32 inside a kernel, bf16
between kernels), and the worst ratio `|replay - HF| / (|HF| + mean|HF|)` gives the TOL, taken as a power of 2 with
margin. From Stage 6 the replay also computes an fp32 reference without intermediate rounding, and three worst ratios
are reported: replay vs HF, HF vs fp32, replay vs fp32. If replay vs fp32 is more than 2 times HF vs fp32, the cause is
found before TOL is set. The ratios, and checks that deliberately wrong implementations fail by a wide margin, are
recorded in PROGRESS.md.

Weights. Single-module tests use random weights (with randn norm weights instead of all ones, and scaled projections
in the decoder layer and model tests so that sublayer errors are not hidden by the residual). End-to-end tests use the
real checkpoints, first Qwen/Qwen3-0.6B, then Qwen/Qwen3-4B, and compare against HF at run time (nothing is stored):
- D, logits of one forward on a left-padded batch of 4 prompts: worst ratio of this implementation vs HF fp32 must be at
  most 2 times that of HF bf16 vs HF fp32 (valid rows only).
- E, generation: the token ids of every sequence, up to and including its first eos, must equal those of HF bf16
  `generate(do_sample=False, use_cache=False)`.

The C++ programs have two more tests: F, the C++ tokenizer's encode and decode against the HF tokenizer on 13 texts;
G, `qwen3_generate` on the same 4 prompts against HF generate (prompt ids, new token ids and text).

Regenerating the databases. The HF expected outputs generated on the CPU are not guaranteed to be bitwise identical
across machines: inputs and weights are byte-identical, but a few elements may differ by 1 bf16 ulp. After
regenerating, the last digit of the max absolute error may change (Stage 8 saw 2.500 → 2.625 for `model_test.db`).
Regression comparisons should use the same database; pass/fail is decided by TOL.

## 6. Workflow guide: adding a module

The schema comes first. All modules share one schema (`schema/schema.sql`) and one set of SQLAlchemy models
(`schema/db.py`); no module gets its own table. The schema decouples test generation from the implementation: the
generator only needs HF, and the CUDA side only needs what the database stores.

A new module, say `<module>` for some `nn.Module`, takes four files, following the Qwen3MLP files as the template:
1. `tests/generate_<module>_test.py`: build the HF module with random weights, store its `state_dict` as the weights,
   every scalar its forward uses as `module_arg` rows, and for each input the forward's tensor arguments and outputs as
   a `test_case`. Run HF on the CPU with `attn_implementation="eager"` where it applies. Reuse
   `tests/attention_inputs.py` for padded inputs and `tests/layer_init.py` for decoder-layer weights.
2. `modules/qwen3_<module>.cu`: an `extern "C"` function returning `cudaError_t`. Put the kernels and the call sequence
   in `kernels/<module>.cuh` so that later modules can include them (tile code cannot be shared across compilation
   units); reuse the existing headers (`linear.cuh`, `rmsnorm.cuh`, `rope.cuh`, `attention.cuh`, `mlp.cuh`,
   `decoder_layer.cuh`). Scratch buffers are allocated by the Python caller.
3. `tests/run_<module>.py`: only the TOL with a comment on how it was derived, the ctypes declarations and
   `run_case(module_args, weights, inputs)`; then `sys.exit(0 if run_tests(db, class_name, run_case, TOL) else 1)`.
   Reading the database, comparison, pad-row policy and the summary are already in `tests/runner.py`.
4. `modal_jobs/modal_<module>.py`: define the app and call `compile_and_run("<module>")`; the image, GPU, nvcc command
   and paths are in `modal_jobs/modal_common.py`.

Then generate the database (`python -m tests.generate_<module>_test build/<module>_test.db`) and run
`modal run -m modal_jobs.modal_<module>`.

TOL. Derive it as in section 5: CPU replay of the kernel's numerics plus the unrounded fp32 reference, the three worst
ratios with the case and position where they occur, TOL from replay vs HF. Record the ratios in the handoff report and
PROGRESS.md; analysis scripts are not committed.

Branches and PRs. The main branch of the assignment is `week_04_05`. Each stage branches from its latest
state as `week_04_05-stage-<N>-<name>` and opens a PR with base `week_04_05`; nothing is pushed directly to it.
Databases, compiled artifacts and weights are never committed.

## 7. Results

Single-module tests (Modal A10, 2026-10-19, last rerun in Stage 11). The TOL applies to
`|actual - expected| / (|expected| + mean|expected|)` (`runner.worst_ratio`). "Worst ratio (CPU replay vs HF)" is the
worst value of that ratio between the CPU replay of the kernel's numerics and HF, the number from which TOL was
derived. The GPU test passes a case when the ratio is ≤ TOL for every element, and every case passes; the runner does
not print the ratio on the GPU (RoPE was measured once on the GPU and matched the CPU replay). Max abs error is for
reference only and is not compared with TOL directly: for example logits have large magnitudes, so the max absolute
error can exceed TOL while the ratio stays within TOL. The worst-case analysis behind each TOL is in PROGRESS.md.

| Module / class_name | Cases | Passed | Worst ratio (CPU replay vs HF) | Max abs error | TOL |
|---|---|---|---|---|---|
| Qwen3MLP | 16 | 16 | ≈ 2^-5.5 | 3.906e-3 | 2^-5 |
| Qwen3RMSNorm | 22 | 22 | 2^-7.11 | 6.250e-2 | 2^-6 |
| Qwen3RotaryEmbedding | 8 | 8 | 2^-6.24 | 3.125e-2 | 2^-5 |
| eager_attention_forward (fused kernel) | 15 | 15 | 2^-3.58 | 1.953e-2 | 2^-3 |
| Qwen3Attention | 10 | 10 | 2^-3.08 | 9.766e-3 | 2^-2 |
| Qwen3DecoderLayer | 15 | 15 | 2^-4.41 | 1.250e-1 | 2^-3 |
| Qwen3ForCausalLM | 10 | 10 | 2^-3.10 | 2.625 | 2^-2 |

End-to-end (Modal A10):

| Model | D: ours vs fp32 | D: HF bf16 vs fp32 | D ratio (limit 2) | E: generation vs HF | F: tokenizer | G: C++ generation vs HF |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 3.180e-1 | 2.639e-1 | 1.205 | 4 / 4 | 13 / 13 | 4 / 4 |
| Qwen3-4B | 1.846e-1 | 2.212e-1 | 0.835 | 4 / 4 | 13 / 13 | 4 / 4 |

In E and G the chat prompt reaches eos at step 2 (0.6B) and step 3 (4B); the other three prompts generate all 32 steps.
With `--prompt "北京是中国的"`, `qwen3_generate` and `server.py` produce the same text for both models.

Performance (from `benchmark/benchmark_results.md`): NVIDIA A100-SXM4-80GB, Qwen/Qwen3-4B, bf16, HF loaded with
defaults (`attn_implementation` `sdpa`). Inputs are random token ids without padding. Every configuration is run once to
warm up, then timed 3 times with a device synchronization before and after; the median is reported. The timing of this
implementation includes copying the inputs to the GPU and allocating the scratch buffers inside `Server.forward` (as in
every generation step); HF's inputs are already on the GPU and `model(input_ids)` uses its defaults (`use_cache=True`).
Both compute the logits of all positions.

One forward:

| batch | seq_len | ours (ms) | HF (ms) | ours / HF |
|---|---|---|---|---|
| 1 | 128 | 207.2 | 45.4 | 4.56 |
| 1 | 512 | 729.9 | 45.7 | 15.96 |
| 1 | 2048 | 4287.5 | 116.7 | 36.75 |
| 4 | 128 | 602.5 | 47.5 | 12.69 |
| 4 | 512 | 2518.7 | 110.6 | 22.76 |
| 4 | 2048 | 18968.9 | 428.2 | 44.30 |
| 16 | 128 | 2077.7 | 109.6 | 18.95 |
| 16 | 512 | 11955.6 | 410.3 | 29.14 |
| 16 | 2048 | 75796.0 | 1667.7 | 45.45 |

Generation of 32 new tokens from a 128-token prompt, eos disabled on both sides, no KV cache on either side
(this implementation `Server.generate_ids`, HF `generate(do_sample=False, use_cache=False)`); tokens/s = batch × 32 /
total time:

| batch | ours total (s) | ours tokens/s | HF total (s) | HF tokens/s | ours / HF (time) |
|---|---|---|---|---|---|
| 1 | 7.48 | 4.3 | 1.38 | 23.2 | 5.41 |
| 4 | 23.16 | 5.5 | 1.37 | 93.4 | 16.91 |
| 16 | 81.95 | 6.2 | 3.74 | 137.0 | 21.93 |

## 8. Known limitations

- No KV cache: every generation step recomputes the full sequence (a deliberate choice for this assignment).
- No performance optimization: one forward is 4.56× to 45.45× slower than HF, and generation 5.41× to 21.93× slower
  (`benchmark/benchmark_results.md`).
- At batch 16 × seq_len 2048 the number of logits elements exceeds 2^31: logits have shape [batch, seq_len, vocab], and
  Qwen3's `vocab_size` is 151936 (`config.json` of both pinned checkpoints, read by `server.py` and `qwen3_generate`), so
  16 × 2048 × 151936 = 4,978,638,848 > 2^31 = 2,147,483,648. Numerical correctness at that shape has not been verified
  (the benchmark only times it).
- The HF expected outputs regenerated on the CPU may differ by 1 bf16 ulp between machines (section 5).
- Only left padding is supported.
- Fixed model assumptions: all layers use global attention (no sliding window), no attention bias, default RoPE only
  (no `rope_scaling`).
- A wrong implementation that uses position ids 0..L-1 under left padding cannot be detected by the tests: under RoPE it
  is mathematically equivalent to the correct one and differs only in rounding.
- Some CUDA Tile patterns marked ⚠ in `docs/cutile/CHEATSHEET.md` remain unconfirmed (bf16 loads, `transpose`, mma
  and stores were verified in Stage 2).

## 9. Development process

The project followed the workflow of the professor's document and was developed with Claude Code in stages. Each stage
had its own branch and PR against the main branch `week_04_05` (renamed in Stage 13), and each PR was reviewed and merged by a person.
`CLAUDE.md` holds the project rules for the agent (workflow, hard requirements, TOL rule, Git rules, handoff report
format); `PROGRESS.md` is the stage log with the important decisions and recorded results.

| Stage | Name | PR |
|---|---|---|
| 0 | Setup: CUDA Tile reference material, project skeleton | [#5](https://github.com/sunnypeony/neu-hpc-for-ai/pull/5) |
| 1 | Schema | [#7](https://github.com/sunnypeony/neu-hpc-for-ai/pull/7) |
| 2 | Toolchain smoke test, Qwen3MLP (smoke test removed in Stage 12) | [#8](https://github.com/sunnypeony/neu-hpc-for-ai/pull/8) |
| 3 | Qwen3RMSNorm | [#9](https://github.com/sunnypeony/neu-hpc-for-ai/pull/9) |
| 4 | Rotary embedding | [#10](https://github.com/sunnypeony/neu-hpc-for-ai/pull/10) |
| 5 | Fused attention, Qwen3Attention | [#11](https://github.com/sunnypeony/neu-hpc-for-ai/pull/11) |
| 6 | Qwen3DecoderLayer | [#12](https://github.com/sunnypeony/neu-hpc-for-ai/pull/12) |
| 7 | Qwen3ForCausalLM | [#13](https://github.com/sunnypeony/neu-hpc-for-ai/pull/13) |
| 8 | Inference server, generation | [#14](https://github.com/sunnypeony/neu-hpc-for-ai/pull/14) |
| 9 | C++ tokenizer, self-contained generation program | [#15](https://github.com/sunnypeony/neu-hpc-for-ai/pull/15) |
| 10 | Benchmark | [#16](https://github.com/sunnypeony/neu-hpc-for-ai/pull/16) |
| 11 | Directory restructure | [#17](https://github.com/sunnypeony/neu-hpc-for-ai/pull/17) |
| 12 | Documentation | [#18](https://github.com/sunnypeony/neu-hpc-for-ai/pull/18) |
| 13 | Rename folder and branch to `week_04_05` | [#20](https://github.com/sunnypeony/neu-hpc-for-ai/pull/20) |
