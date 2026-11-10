# Qwen3 inference with KV cache, PagedAttention and continuous batching in CUDA Tile C++

## 1. Purpose

This folder is the follow-up assignment of [`week_04_05`](../week_04_05): the Qwen3 inference engine written from scratch in
CUDA Tile C++ there (every kernel our own, checked against HF transformers' `modeling_qwen3.py`) gets the three
optimizations of an LLM serving engine:

1. a **KV cache** (prefill once, then decode steps that compute only the new token),
2. **PagedAttention** (the KV cache in fixed-size blocks of a pool, a block table per sequence),
3. **continuous batching** (iteration-level scheduling: sequences join and leave the running batch at every step),

behind an OpenAI-compatible HTTP server, and measures them with [AIPerf](https://github.com/ai-dynamo/aiperf) on an H100
against vLLM, on Qwen/Qwen3-4B (development and correctness tests first on Qwen/Qwen3-0.6B).

All model computation stays in our own CUDA Tile kernels (no cuBLAS, FlashInfer, vLLM or torch ops for the model), and
attention, paged or not, is a single fused kernel with online softmax. `week_04_05/` is unchanged; this folder started as
a plain copy of it (see `PROGRESS.md` for the base commit and the history of every stage).

## 2. Architecture

### Four server modes

The server (`server/http_server.py`) runs one of four modes, each adding one optimization to the previous one. All four
generate greedily and are checked against HF in the same tests (section 4).

| mode | KV cache | scheduling | generation loop |
|---|---|---|---|
| `baseline` | none: every step reruns the full forward over prompt + generated tokens (the `week_04_05` engine, unchanged) | static batch | `Server.generate_ids` |
| `kv` | contiguous, per batch: K and V (batch, kv_heads, max_len, head_dim) per layer, max_len = longest prompt + largest max_tokens, left padding kept and masked | static batch | `Server.generate_ids_kv` |
| `paged` | block pool allocated once at start, only valid tokens stored, block table per sequence | static batch; finished rows leave the decode step and release their blocks at once | `Server.generate_ids_paged` |
| `full` | the paged pool | continuous batching | `server.Scheduler` |

Static batch (baseline, kv, paged): when the engine is idle it takes up to `--max-batch-size` waiting requests and runs
them until every one has finished (each at its own `max_tokens` or eos, unless `ignore_eos`); requests that arrive in the
meantime wait for the next batch. Every new token is streamed to its request after each step.

### Block pool, block table, admission

- Pool: per layer one K and one V pool of shape (num_blocks, kv_heads, 64, head_dim) bf16, views of one allocation made at
  server start (`--num-kv-blocks`). K is stored after k_norm and RoPE. A block holds 64 tokens (`KV_BLOCK = ATTN_BC`): one KV
  tile of the attention loop is exactly one physical block, read with one tile load, so no gather is needed inside a tile.
- Block table: one row per sequence with its physical blocks in logical order, plus the number of stored tokens
  (`seq_lens`). Token s of a sequence (s = its position id) is at block `table[s / 64]`, offset `s % 64`. The prefill
  allocates `ceil(prompt / 64)` blocks; a decode step that crosses a block boundary takes one more; a finished sequence
  releases all its blocks at once.
- Admission (paged and full): a request is admitted only if the blocks not yet reserved cover `ceil((prompt + max_tokens) /
  64)` for it (its worst case, reserved at admission), so a running sequence always gets its next block. Requests are taken
  in arrival order (FCFS); the first that does not fit stops the admission (head-of-line blocking); there is no preemption.
  A request that needs more blocks than the whole pool gets HTTP 400.

### The scheduling loop of the full mode

`server.Scheduler.step()` is one iteration; `http_server.run_continuous` calls it in a loop, queueing the requests that
arrived before each iteration:

1. admission: waiting requests in FCFS order while fewer than `--max-batch-size` are running and the block reservation fits;
2. prefill: the admitted requests in one left-padded batch (the paged prefill), giving each its first token;
3. decode: every running sequence (including the ones just prefilled) one token, each at its own position and context
   through the block tables and `seq_lens`;
4. a sequence that reached eos or its `max_tokens` leaves at once and releases its blocks.

### Kernels

```
rmsnorm.cuh   rope.cuh   linear.cuh
      \          |          /   \
       \         |         /     mlp.cuh (gate_up_silu_kernel + linear for down_proj)
        attention.cuh: launch_qkv (q/k/v_proj, q_norm/k_norm, RoPE), then one of
          attention_kernel        (baseline: the whole sequence, causal + padding mask)
          kv_store_kernel     +   kv_attention_kernel     (kv: contiguous cache, q_len <= kv_len)
          paged_store_kernel  +   paged_attention_kernel  (paged / full: block table, seq_lens, causal by position id)
        then o_proj
                 \              /
               decoder_layer.cuh: launch_decoder_layer_with (RMSNorm, attention, add, RMSNorm, MLP, add)
                         |
               model.cuh: launch_qwen3_model (baseline: logits of every position)
                          launch_model_last_with -> launch_qwen3_model_kv / launch_qwen3_model_paged
                          (one step for prefill or decode, final norm and lm_head on the last position only)
```

- `kv_attention_kernel` and `paged_attention_kernel` are the `week_04_05` fused attention kernel (flash attention with
  online softmax, fp32 scores / softmax / PV, rounded to bf16 once, GQA without materializing the repeat), changed only in
  where the keys come from: cache slots (kv) or the blocks of a block table (paged), with the query at the end of the
  sequence (q_len = prompt length for a prefill, 1 for a decode). `attention_kernel` and every other kernel of
  `week_04_05` (linear, rmsnorm, rope, mlp, add, embedding) are unchanged and shared by all modes.
- The copy kernels `kv_store_kernel` / `paged_store_kernel` write the new K and V to the cache after RoPE;
  `last_token_kernel` gathers each row's last position for lm_head.
- `launch_decoder_layer_with` / `launch_model_last_with` take the attention / layer as a lambda, so the layer and model
  sequences of the three KV layouts share one body (baseline keeps its exact launch order and its results bit for bit).
- Every `extern "C"` entry point is in `modules/` (`qwen3_model`, `qwen3_model_kv`, `qwen3_model_paged` in
  `modules/qwen3_model.cu`); `server/model_lib.py` calls them through ctypes.

### Directory layout

```
week_07/
  kernels/        CUDA Tile kernels and call sequences (headers; tile code cannot be shared across compilation units)
  modules/        extern "C" wrappers, one shared library per module (qwen3_<module>.cu)
  schema/         SQLite schema and SQLAlchemy models shared by every module test
  tests/          test generators (HF reference, random weights), runners, shared input construction, runner.py
  server/         server.py (Server, KVBlocks, Sequence, Scheduler), model_lib.py (ctypes), http_server.py (OpenAI-compatible),
                  test_server.py (D, E, L), test_http.py (H), test_inputs.py (prompts, NEAR_TIE, compare_generation)
  engine/         self-contained C++ generation program and C++ tokenizer (week_04_05, baseline generation)
  modal_jobs/     one Modal script per job (modal_<module>.py, modal_server.py, modal_http.py, modal_generate.py,
                  modal_server_aiperf.py, modal_vllm_aiperf.py); modal_common.py (image, GPU, compile), aiperf_common.py
                  (AIPerf install, workloads, runner)
  benchmark/      aiperf_results.md (Stage 5 results); benchmark.py / benchmark_results.md (week_04_05)
  docs/cutile/    CUDA Tile C++ reference material
  build/          compiled libraries, databases, AIPerf outputs, logs (gitignored)
  CLAUDE.md       project rules;  PROGRESS.md  stage history and decisions
```

## 3. Workflow: adding a module

Every module is implemented as four files around the shared schema (one schema for all modules, no table per module);
the Qwen3MLP files of `week_04_05` are the template:

1. `tests/generate_<module>_test.py`: build the HF module with random weights, store its `state_dict`, every scalar its
   forward uses (`module_arg`) and, per case, the forward's inputs and outputs (`test_case`). HF runs with
   `attn_implementation="eager"`. Shared input construction goes into `tests/` (`attention_inputs.py`, `layer_init.py`).
2. `modules/qwen3_<module>.cu`: an `extern "C"` function returning `cudaError_t`; the kernels and the call sequence go in
   `kernels/<module>.cuh` (or an existing header) so that other modules can include them. Scratch buffers are allocated by
   the Python caller.
3. `tests/run_<module>.py`: the TOL with its derivation, the ctypes declarations and `run_case(module_args, weights,
   inputs)`, then `runner.run_tests`; reading the database, comparison and the pad-row policy are in `tests/runner.py`.
4. `modal_jobs/modal_<module>.py`: define the app and call `modal_common.compile_and_run("<module>")`, which generates the
   database in the container, compiles the module and runs the test; the exit status of `modal run` is the result.

TOL: replay the cases on the CPU with the kernel's rounding points and compute an unrounded fp32 reference; report the
worst ratios replay vs HF, HF vs fp32 and replay vs fp32 (`|a - b| / (|b| + mean|b|)`) with the case and position of each;
TOL is a power of 2 above the worst replay vs HF ratio, after checking that replay vs fp32 is not more than 2 × HF vs fp32.

The two modules added in this assignment follow it:

- **KV attention** (`Qwen3Attention+cache`): `tests/generate_kv_attention_test.py` runs HF `Qwen3Attention` twice on one
  `DynamicCache` (a first forward fills the cache, the stored second forward takes q_len new tokens) and stores the second
  forward's inputs, the cached K/V, the attention output and the new K/V; `modules/qwen3_kv_attention.cu` wraps
  `launch_qwen3_attention_kv`; `tests/run_kv_attention.py` copies the cached K/V into a cache with extra slots and compares the
  output and the new cache entries; `modal_jobs/modal_kv_attention.py`. 14 cases (q_len 1 to 70, cached 7 to 250, different
  padding per row); TOL 2^-3 (replay vs HF 2^-4.19, HF vs fp32 2^-4.26, replay vs fp32 2^-4.77).
- **Paged attention** (`Qwen3Attention+paged`): the same cases and HF reference (`tests/kv_attention_inputs.py`, shared by
  both generators), with the cached K/V moved into a block pool through a random block table (physical blocks in random
  order, unused blocks, empty slots filled with large values, all stored in the database);
  `modules/qwen3_paged_attention.cu`, `tests/run_paged_attention.py` (reads the new K/V back through the block table),
  `modal_jobs/modal_paged_attention.py`. TOL 2^-3. On the same cases its new K/V equal the kv kernel's exactly and its output
  differs by at most 9.8e-4, only in left-padded rows (the KV tiles group the keys differently).

## 4. Reproducing the results

Environment: all compilation and GPU work runs on Modal, GPU `H100` (sm_90), image `nvidia/cuda:13.4.3-devel-ubuntu24.04`
with Python 3.12 (CUDA 13.4, nvcc V13.4.92), torch 2.14.1, transformers 5.20.1, FastAPI 0.146.0, uvicorn 0.54.0, AIPerf 0.13.0
in its own venv; vLLM 0.32.0 has its own image. Checkpoints are downloaded at pinned revisions into the `week7-hf-cache`
Volume. All commands run from `week_07/`:

```bash
pip install -r requirements.txt 'modal[api-proxy-support]'
```

```bash
modal setup
```

```bash
mkdir -p build
```

Module tests (each generates its database in the container, compiles `modules/qwen3_<module>.cu` with
`nvcc --enable-tile -std=c++20 -arch=sm_90 -shared -Xcompiler -fPIC -Ikernels` and runs `tests/run_<module>.py`):

```bash
for m in mlp rmsnorm rope attention decoder_layer model kv_attention paged_attention; do modal run -m modal_jobs.modal_$m; done
```

Expected: every case `PASS`, a final `<class_name>: passed N / N` line per class, exit status 0.

End-to-end tests against HF, per mode (`--mode baseline | kv | paged | full`):

```bash
modal run -m modal_jobs.modal_server --model Qwen/Qwen3-0.6B --mode full
```

```bash
modal run -m modal_jobs.modal_http --model Qwen/Qwen3-0.6B --mode full
```

- `modal_server` runs `server/test_server.py`: D (logits of one forward: our error against HF fp32 at most 2 × that of HF
  bf16), E (generated token ids against HF `generate(do_sample=False)`) and L (logits of every generation step, each step
  within 2 × the HF bf16 error). In full mode E and L run on staggered arrivals (request k joins at iteration 3k) and compare
  every request with HF on its prompt alone. Expected last line `Qwen/Qwen3-0.6B (<mode>): D PASS, E PASS, L PASS`.
- `modal_http` starts the HTTP server (`--max-batch-size 4`, `--log-steps`) and runs `server/test_http.py` (H): streaming
  and non-streaming requests, `ignore_eos`, different `max_tokens`, prompts that cross block boundaries, staggered
  arrivals; every request's ids against HF on its prompt alone and its text against `decode(ids)`. Add
  `--num-kv-blocks 4` for a small pool where requests wait for free blocks. Expected `Qwen/Qwen3-0.6B: H PASS`.
- Generation comparisons accept a divergence only at a near tie: HF's top1 − top2 logit gap at the first divergent step
  below `NEAR_TIE = 0.5` (`server/test_inputs.py`).
- With `--model Qwen/Qwen3-4B` the same tests run on the 4B checkpoint.

AIPerf (completions endpoint, streaming, `ignore_eos`, temperature 0, workloads W1–W6 in `modal_jobs/aiperf_common.py`;
results to `build/aiperf/<service>-<model>/<workload>/<configuration>/`):

```bash
modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-4B --workload-name W2
```

```bash
modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-4B --mode full --log-steps --max-batch-size 32 --num-kv-blocks 6400 --workload-name W2
```

- `--workload-name W1 … W5`; W6 also takes `--rates` (ours `0.1,0.2,0.3,0.4`, vLLM `10,20,40,80 --requests 512`);
  `--only <configuration>`, `--requests <n>` and `--repeat <n>` select, shorten or repeat configurations (baseline was run
  with `--only` / `--requests` on W1 and W2 c1 / c4 only, see `benchmark/aiperf_results.md`).
- vLLM runs as `vllm serve Qwen/Qwen3-4B --port 8000 --dtype bfloat16 --max-model-len 4096 --seed 0 --no-enable-prefix-caching`.
- Without `--workload-name` both scripts run the Qwen3-0.6B smoke workload of Stages 0–4 (ISL 128, OSL 64, concurrency 4).

## 5. Results

Qwen3-4B on one H100 (full tables, nsys and step-log breakdown and analysis in
[`benchmark/aiperf_results.md`](benchmark/aiperf_results.md)):

| | baseline | kv | paged | full | vLLM |
|---|---|---|---|---|---|
| W1 single request, ISL 512: TTFT / ITL (ms) | 563 / 665 | 528 / 133 | 527 / 132 | 525 / 132 | 16 / 4.3 |
| W2 c4: output tok/s | 1.6 | 12.4 | 13.0 | 20.8 | 1017 |
| W2 c32: output tok/s / ITL (ms) | not run | 34.9 / 634 | 35.9 / 621 | 41.2 / 655 | 5103 / 5.0 |
| W4 (OSL 256 ± 128, c8): TTFT avg (s) / output tok/s | not run | 60.9 / 14.8 | 43.8 / 18.9 | 1.4 / 27.3 | 0.04 / 1429 |
| W4 KV memory utilization (avg) | | 0.54 | 0.95 | 0.95 | |

- KV cache: decode no longer recomputes the sequence; ITL 5× lower at ISL 512 and 18.7× lower at ISL 2048.
- PagedAttention: KV memory utilization 0.54 → 0.95 when output lengths differ (about 1.75× more sequences in the same
  memory); the pool was never the limit at batch size 32, so this does not show as throughput by itself.
- Continuous batching: TTFT an order of magnitude lower where requests wait for a batch; throughput +15% to +60%.
- Against vLLM: 38× (c1) to 124× (c32) lower output throughput; full saturates near 0.29 req/s, vLLM between 40 and
  80 req/s. nsys: 99% of a decode step is kernel execution (decode attention 44%, linear 41%, gate_up 14%), not launch
  or Python overhead — the kernels written for correctness in `week_04_05` are the bottleneck.

Correctness (H100): every module test passes; in all four modes D, E, L and H pass on Qwen3-0.6B; on Qwen3-4B D, E and L
pass in kv, paged and full, and D and E in baseline (E with the near-tie rule; the divergences are at HF top1 − top2 gaps of
0 or 0.125).

## 6. Known limitations

- No preemption: admission reserves every request's worst case (prompt + max_tokens) of blocks.
- FCFS with head-of-line blocking: a request that does not fit stops the admission of the requests behind it.
- The prefill keeps the queries left-padded to the longest prompt of the batch (pad slots are not stored, but computed).
- Prefill and decode are two separate forwards in a full-mode iteration (no chunked prefill, no mixing); a large prefill
  stalls the decoding sequences for its duration.
- Baseline was not measured at high concurrency or with long sequences (W2 c8–c32, W3–W6): a baseline step recomputes the
  whole sequence (113 s for 32 × 2048 tokens on Qwen3-4B).
- The kernels are far from the hardware's limits (section 5); improving them is outside the three optimizations of this
  assignment (directions in `benchmark/aiperf_results.md`).
- Greedy decoding only; one prompt string per request; only the completions fields that AIPerf uses.
