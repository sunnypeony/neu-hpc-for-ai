# Qwen3 inference in CUDA Tile C++: final project

An LLM inference server for Qwen/Qwen3-4B (dense) and Qwen/Qwen3-30B-A3B (sparse MoE), written from scratch: every model
computation runs in our own CUDA Tile C++ kernels (no cuBLAS, FlashInfer, vLLM or torch ops for the model); NCCL only moves
tokens between GPUs. It serves an OpenAI-compatible completions endpoint, runs either as one process or in vLLM V1's
multi-process architecture with data and expert parallelism over K GPUs, and is measured with AIPerf against vLLM 0.32.0
on Modal H200 GPUs.

The folder started as a copy of `week_07/` (KV cache, PagedAttention, continuous batching; itself built on `week_04_05/`).
`PROGRESS.md` has every stage's details, measurements and decisions; `CLAUDE.md` the project rules; `docs/assignment/` the
assignment text and its two figures.

## 1. What is implemented

| Part | Content | Stages | Status |
|---|---|---|---|
| Weekly | TTFT / ITL of one 131072-token sequence (Qwen3-4B, YaRN) vs vLLM, a row per run in `benchmark/weekly_report.md` | 0-4 | latest: TTFT 2.8x, ITL 2.3x |
| 0 | Qwen3-4B within 10x of vLLM in TTFT and ITL on every workload | 1-4 (5: check) | met (W1-W6 and 128K, section 5) |
| 1 | Qwen3-30B-A3B: the sparse MoE block, model and server on one H200; AIPerf vs vLLM | 6, 7 (7a: vLLM) | correct (section 4); ratios in section 5 |
| 2 | Two-GPU mock of the MoE all-to-all (figure 1): routing, permutation, dispatch, mock experts, combine, un-permutation, scale | 8 | done, exact check on 2 H200 |
| 3 | DP + EP of Qwen3-30B-A3B over K H200 (any K from 1 to 8): experts split over the engine cores, tokens exchanged with NCCL | 9, 10 (measurements), 15 (any K) | correct at K = 1, 2, 3, 4; measured at K = 1, 2, 3, 4, 8 (section 5) |
| 4 | TTFT and ITL within 3x of vLLM for any workload | (12) | **not met** (section 7) |
| 5 | vLLM V1 process architecture on one node (figure 2): load balancer, K API servers, DP coordinator, K engine cores | 11 (DP), 9 (EP waves), 10 | done |

Performance work by stage (Qwen3-4B; details and the profiling that led to each in `PROGRESS.md` and
`benchmark/slowdown_analysis.md`): Stage 1 bf16 PV in the fused attention (removes a 6 KB register spill) and the causal
skip; Stage 2 YaRN; Stage 3 measured linear tiles; Stage 3b TMA loads (`assume_divisible`); Stage 3c tensor-core tiles for
decode; Stage 4 split-KV decode attention.

## 2. Build, test and run

Everything runs on Modal (there is no local GPU); every command is run from `final/`. A Modal job compiles the CUDA in the
container (`modal_jobs/modal_common.py`: image `nvidia/cuda:13.4.3-devel-ubuntu24.04`, `gpu="H200"`, `nvcc --enable-tile
-std=c++20 -arch=sm_90 -shared -Xcompiler -fPIC -Ikernels modules/qwen3_<module>.cu -o build/libqwen3_<module>.so`, plus
`-lnccl` for the libraries with the expert-parallel layer) and generates the test databases there; real checkpoints are
cached in the Modal Volume `final-hf-cache`. Install the client with `pip install 'modal[api-proxy-support]'`.

Module tests (random weights, one per module; the exit status is the result):

```
modal run -m modal_jobs.modal_mlp            # also: modal_rmsnorm, modal_rope, modal_attention, modal_kv_attention,
modal run -m modal_jobs.modal_moe            #       modal_paged_attention, modal_decoder_layer, modal_model
modal run -m modal_jobs.modal_moe_ep --k 2   # expert-parallel MoE block on 2 (or 4) GPUs
modal run -m modal_jobs.modal_a2a_mock       # Part 2 mock on 2 GPUs
```

End-to-end tests with real weights (D, E, L against HF; section 4):

```
modal run -m modal_jobs.modal_server --model Qwen/Qwen3-4B --mode full [--rope-scaling '<json>']
modal run -m modal_jobs.modal_server --model Qwen/Qwen3-30B-A3B --mode full --phase ours      # then hf_bf16, hf_fp32, compare
modal run -m modal_jobs.modal_http                                                         # test H (HTTP server)
modal run -m modal_jobs.modal_dp_server --k 2 --model Qwen/Qwen3-30B-A3B --test             # test H through the DP / EP server
modal run -m modal_jobs.modal_long_context --test needle --server ours --model Qwen/Qwen3-4B --rope-scaling '<json>'
```

The weekly measurement's YaRN JSON is `{"rope_type": "yarn", "factor": 4.0625, "original_max_position_embeddings": 32768,
"rope_theta": 1000000}`.

Single-process server (either model; the kind comes from the checkpoint's `config.json`):

```
python -m server.http_server build/libqwen3_model.so Qwen/Qwen3-4B --mode full --max-batch-size 32 --num-kv-blocks 6400 \
    --port 8000 [--log-steps] [--rope-scaling '<json>']
```

Modes `baseline` (no cache), `kv` (contiguous cache), `paged` (block pool) use static batches; `full` adds continuous
batching (`server.Scheduler`). Data-parallel server (Qwen3-4B) or DP + EP (Qwen3-30B-A3B) over K GPUs:

```
python -m server.dp_launch build/libqwen3_model.so Qwen/Qwen3-30B-A3B --dp K --port 8000 --max-batch-size 32 \
    --num-kv-blocks 2000 [--log-steps] [--rope-scaling '<json>']
```

AIPerf (results in `build/aiperf/`, not committed):

```
modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-4B --mode full --log-steps --workload-name W2 \
    --max-batch-size 32 --num-kv-blocks 6400                      # workloads smoke, W1-W6 (--rates for W6), long128k, sweep
modal run -m modal_jobs.modal_dp_server --k 2 --model Qwen/Qwen3-30B-A3B --workload-name W2 --max-batch-size 32 \
    --num-kv-blocks 2000
modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-4B --workload-name W2
```

## 3. Architecture

### Model and kernels

```
rmsnorm.cuh  rope.cuh (YaRN)  linear.cuh (ALIGN16: TMA, 32 x 16 x 64 decode / 128 x 128 x 64 prefill tiles)
                 |
attention.cuh: q/k/v_proj, q_norm / k_norm, RoPE, then
   attention_kernel                          baseline (no cache)
   kv_store_kernel + kv_attention_kernel     kv (contiguous cache)
   paged_store_kernel + paged_attention_kernel           paged / full prefill (block table, causal skip)
   split_decode_kernel + merge_decode_kernel             paged / full decode (split-KV, log-sum-exp merge)
mlp.cuh (dense):  gate_up_silu_kernel + linear
moe.cuh (MoE):    router linear, moe_topk, moe_route (one CTA), moe_gather, grouped moe_gate_up / moe_down, moe_combine
moe_ep.cuh (EP):  the same kernels with NCCL count exchange, dispatch and combine between the ranks
decoder_layer.cuh, model.cuh: the layer and model call sequences, one body for every KV layout
```

Attention fuses QK^T, online softmax and PV in one kernel; for decode the KV is split over CTAs and a second kernel merges
the partial outputs by log-sum-exp. The `extern "C"` entry points are in `modules/`; `server/model_lib.py` calls them
through ctypes. In the server torch allocates and copies tensors, loads the safetensors and takes the greedy argmax of the
logits (pending decision P2, PROGRESS.md); no model computation runs in torch.

### Process architecture as built (Part 5; figure 2: `docs/assignment/figure2_vllm_v1_process_architecture.webp`)

![vLLM V1 process architecture (assignment figure 2)](docs/assignment/figure2_vllm_v1_process_architecture.webp)

```
client ──HTTP──> [lb] dp_load_balancer (:8000, round-robin over the API servers, responses passed through)
                   ├──HTTP──> [api0] dp_api_server (:8001) ─┐   ZMQ PUSH→PULL, full mesh: requests
                   └──HTTP──> [api1] dp_api_server (:8002) ─┼──────────> [engine0] dp_engine_core (GPU 0: Server + Scheduler)
                                  ^         ^               └──────────> [engine1] dp_engine_core (GPU 1)
                                  │         └─ ZMQ PUSH→PULL, full mesh: token events, one per token
                                  └─ ZMQ PUB→SUB: loads <── [coordinator] dp_coordinator <── ZMQ PUSH→PULL: loads, "done"
                                                                  │
                                       MoE, K > 1: ZMQ PUB "waves" ──> engine cores (NCCL id, "start" of a wave)
                                       engine0 <══ NCCL (all-reduce, dispatch, combine) ══> engine1
```

2K + 2 processes under `server/dp_launch.py`, as figure 2 (K API servers, K engine cores, one DP coordinator, a load
balancer). Each API server reuses the HTTP app (`server/http_server.create_app`, tokenization, streaming,
detokenization) and sends a request to the least loaded engine core (ties round-robin). Each engine core runs the model
and the continuous-batching scheduler on its GPU; with TP = 1 there is no separate GPU worker process (decision P5).
For Qwen3-30B-A3B with K > 1 the engine cores are the DP + EP ranks: each holds all non-expert weights and a contiguous
range of the 128 experts (the ranges differ in size by at most one: 43, 43, 42 at K = 3; [r · 128 / K, (r + 1) · 128 / K)
when K divides 128); every MoE layer exchanges tokens with NCCL, so the ranks run their forwards in lock step,
in waves started by the coordinator (an NCCL all-reduce of "has work" at every iteration; a rank without tokens runs an
empty forward that only does the exchanges). Dense models keep independent engine cores.

## 4. Workflow (followed for every module)

1. **Test generation** (`tests/generate_<module>_test.py`): the HF module (transformers 5.20.1, `attn_implementation="eager"`,
   `experts_implementation="eager"` for MoE) with random weights; its `state_dict`, every scalar its forward reads and,
   per case, inputs and outputs go into SQLite (`schema/`, one schema for all modules). Cases cover padding, batch sizes,
   tile boundaries and the module's special paths (for example decode across KV splits, router near ties drawn again).
2. **CUDA Tile implementation**: reusable kernels and call sequences in `kernels/<module>.cuh`, the `extern "C"` wrapper in
   `modules/qwen3_<module>.cu`, compiled to `build/libqwen3_<module>.so`. Every CUDA Tile API used is checked against
   `docs/cutile/`; resource usage (`cuobjdump -res-usage`, STACK) and SASS (tensor instructions, TMA) are reported.
3. **Runner** (`tests/run_<module>.py`): calls the library on every case and compares through `tests/runner.py`:
   `|ours - HF| <= TOL · (|HF| + mean|HF|)`, with the pad-row policy of the class.
4. **Modal job** (`modal_jobs/modal_<module>.py`): generates the database, compiles and runs the runner on an H200; the
   exit status is the test result.
5. **TOL derivation**: a CPU replay of the kernels' numerics and an unrounded fp32 reference give three worst ratios
   (replay vs HF, HF vs fp32, replay vs fp32, with case and position); TOL is a power of two at or above the worst replay
   vs HF ratio (`CLAUDE.md` lists the classes where it is one power higher), and replay vs fp32 must not exceed 2x HF vs
   fp32 without an explained cause.
6. **End-to-end tests with real weights** (`server/test_server.py`, first Qwen3-0.6B, then Qwen3-4B and Qwen3-30B-A3B):
   D, the logits of one forward vs HF fp32 within 2x HF bf16's error; E, greedy generation identical to HF's or diverging
   only at a near tie (HF's top1 − top2 gap at most `NEAR_TIE = 0.5`); L, the logits of every generated step within 2x HF
   bf16's error vs fp32 (with the MoE router rule, section 6); H, the HTTP server and the DP / EP server against HF
   (`server/test_http.py`); long context: HF sdpa at about 40K, a needle test at 131072.

## 5. Results (Modal H200, AIPerf 0.13.0, vLLM 0.32.0; ratio = ours / vLLM)

### Weekly 128K (Qwen3-4B, YaRN 4.0625, input 131072, output 256, concurrency 1)

vLLM: TTFT 10621.8 ms, ITL 7.970 ms (2026-11-09).

| Date | Commit | Stage | Our TTFT | Our ITL | TTFT ratio | ITL ratio |
|---|---|---|---|---|---|---|
| 2026-11-09 | 17c89df | 0 (no YaRN) | > 3542 s (timeout) | — | > 333 | — |
| 2026-11-11 | 3ea3c11 | 1 (no YaRN) | 124170.5 ms | 217.219 ms | 11.7 | 27.3 |
| 2026-11-12 | 71efd53 | 2 | 124478.4 ms | 217.860 ms | 11.7 | 27.3 |
| 2026-11-27 | 22c4ff5 | 3 | 50502.7 ms | 165.659 ms | 4.8 | 20.8 |
| 2026-11-28 | 9fc7751 | 3b | 29631.8 ms | 148.274 ms | 2.8 | 18.6 |
| 2026-11-29 | ea9faba | 3c | 29587.7 ms | 121.024 ms | 2.8 | 15.2 |
| 2026-11-29 | 2108792 | 4 | 29440.5 ms | 18.258 ms | 2.8 | 2.3 |
| 2026-11-30 | f664d83 | 16 + 17 | 29538.3 ms | 15.280 ms | **2.8** | **1.9** |

### Part 0: Qwen3-4B, W1-W6 (after Stage 4; `full --max-batch-size 32 --num-kv-blocks 6400`, plain RoPE)

| Workload | Configuration | Our TTFT (ms) | vLLM TTFT | ratio | Our ITL (ms) | vLLM ITL | ratio |
|---|---|---|---|---|---|---|---|
| W1 | isl128 / 512 / 2048 | 20.0 / 33.7 / 96.0 | 12.3 / 15.2 / 37.5 | 1.6 / 2.2 / 2.6 | 12.29 / 12.37 / 12.48 | 3.368 / 3.408 / 3.468 | 3.6 / 3.6 / 3.6 |
| W2 | c1 / c4 / c8 / c16 / c32 | 33.8 / 81.1 / 165.0 / 301.2 / 587.7 | 15.2 / 34.1 / 66.4 / 100.2 / 172.7 | 2.2 / 2.4 / 2.5 / 3.0 / 3.4 | 12.28 / 13.13 / 14.14 / 16.65 / 19.75 | 3.382 / 3.488 / 3.616 / 3.946 / 4.760 | 3.6 / 3.8 / 3.9 / 4.2 / 4.1 |
| W3 | isl2048-osl32 / isl128-osl512 | 634.4 / 69.2 | 193.2 / 69.7 | 3.3 / 1.0 | 17.07 / 14.47 | 5.554 / 3.560 | 3.1 / 4.1 |
| W4 | osl256-std128 | 70.8 | 39.4 | 1.8 | 15.07 | 3.877 | 3.9 |
| W5 | isl1024-osl256-c32 | 1132.0 | 301.0 | 3.8 | 21.33 | 5.415 | 3.9 |
| W6 | 0.5 / 1.0 / 1.5 / 2.0 req/s | 39.2 / 38.9 / 41.3 / 41.5 | 22.0 / 22.2 / 23.8 / 24.4 | 1.8 / 1.8 / 1.7 / 1.7 | 12.95 / 13.37 / 14.02 / 14.53 | 3.404 / 3.446 / 3.473 / 3.515 | 3.8 / 3.9 / 4.0 / 4.1 |

Part 0 (within 10x) is met on every workload and on the 128K: TTFT 1.0-3.8x, ITL 2.3-4.2x.

**Single-command measurement** (Stage 14): one sequence of 3072 input and 1024 output tokens (`ignore_eos`, temperature 0,
concurrency 1, after one warm-up request), workload `single`; both AIPerf scripts print the TTFT / ITL table at the end:

```bash
modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-4B --mode full --workload-name single --max-batch-size 32 --num-kv-blocks 6400
```

```bash
modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-4B --workload-name single --max-model-len 8192
```

| Qwen3-4B, 3072 in / 1024 out | TTFT (ms) | ITL (ms) | Output tok/s |
|---|---|---|---|
| Ours (`full`, one H200) | 139.9 | 12.663 | 78.2 |
| vLLM 0.32.0 (one H200) | 55.5 | 3.542 | 277.7 |
| Ratio ours / vLLM | **2.52** | **3.58** | 0.28 |

### Part 1: Qwen3-30B-A3B on one H200 (Stage 7; `full --max-batch-size 32 --num-kv-blocks 1088`)

Stage 7's numbers, before Stages 16 and 17; the final request-latency ratios are in Part 4 below.

| Workload | Configuration | Our TTFT (ms) | vLLM TTFT | ratio | Our ITL (ms) | vLLM ITL | ratio |
|---|---|---|---|---|---|---|---|
| W1 | isl128 / 512 / 2048 | 67.5 / 142.4 / 272.3 | 19.7 / 25.2 / 65.9 | 3.4 / 5.6 / 4.1 | 19.84 / 19.83 / 19.86 | 3.718 / 3.759 / 3.815 | 5.3 / 5.3 / 5.2 |
| W2 | c1 / c4 / c8 / c16 / c32 | 142.1 / 411.9 / 542.1 / 1012.2 / 1952.9 | 25.4 / 69.9 / 245.5 / 160.2 / 190.4 | 5.6 / 5.9 / 2.2 / 6.3 / 10.3 | 19.43 / 26.65 / 32.62 / 42.74 / 49.79 | 3.754 / 5.370 / 6.928 / 8.114 / 10.377 | 5.2 / 5.0 / 4.7 / 5.3 / 4.8 |
| W3 | isl2048-osl32 / isl128-osl512 | 1790.0 / 278.1 | 228.2 / 79.4 | 7.8 / 3.5 | 39.46 / 35.75 | 8.460 / 6.988 | 4.7 / 5.1 |
| W4 | osl256-std128 | 271.7 | 71.4 | 3.8 | 36.72 | 7.614 | 4.8 |
| W5 | isl1024-osl256-c32 | 3833.1 | 328.0 | 11.7 | 53.16 | 10.886 | 4.9 |
| W6 | 1 / 2 / 2.5 / 3 req/s | 182.4 / 223.3 / 297.1 / 532.0 | 48.9 / 65.5 / 64.0 / 75.4 | 3.7 / 3.4 / 4.6 / 7.1 | 36.78 / 54.07 / 62.90 / 69.81 | 4.489 / 5.476 / 5.856 / 6.618 | 8.2 / 9.9 / 10.7 / 10.5 |

(vLLM's W2 c8 TTFT has a tail; against its three reruns our c8 TTFT ratio is 3.2-4.3.) Above 10x: W2 c32 and W5 TTFT, W6 ITL
at 2.5 and 3 req/s (no chunked prefill, section 7).

### Part 3: Qwen3-30B-A3B, DP + EP over K H200 (Stage 10)

Ours through the load balancer (`server/dp_launch.py`, `--max-batch-size 32 --num-kv-blocks 1088` per engine core), vLLM
0.32.0 with DP 2 + EP on two H200. TTFT / ITL averages in ms; ratios of the averages.

| Workload | Configuration | Ours K = 2 TTFT / ITL | vLLM 2 GPU TTFT / ITL | K=2 / vLLM: TTFT, ITL, tok/s | Ours K = 1 TTFT / ITL | K=2 / K=1: TTFT, ITL, tok/s |
|---|---|---|---|---|---|---|
| W1 | isl128 | 58.5 / 24.26 | 29.5 / 5.05 | 1.98, 4.80, 0.21 | 70.7 / 19.73 | 0.83, 1.23, 0.82 |
| W1 | isl512 | 119.7 / 24.54 | 31.4 / 5.06 | 3.82, 4.85, 0.21 | 143.6 / 19.25 | 0.83, 1.27, 0.80 |
| W1 | isl2048 | 336.1 / 24.83 | 98.9 / 5.12 | 3.40, 4.85, 0.22 | 274.4 / 19.49 | 1.22, 1.27, 0.79 |
| W2 | c1 | 128.6 / 27.93 | 30.3 / 5.06 | 4.24, 5.51, 0.18 | 145.9 / 19.84 | 0.88, 1.41, 0.73 |
| W2 | c4 | 311.4 / 31.58 | 94.1 / 6.22 | 3.31, 5.08, 0.21 | 410.3 / 26.89 | 0.76, 1.17, 0.89 |
| W2 | c8 | 390.5 / 35.05 | 103.5 / 6.73 | 3.77, 5.21, 0.20 | 534.5 / 32.33 | 0.73, 1.08, 0.96 |
| W2 | c16 | 630.1 / 40.01 | 165.0 / 7.61 | 3.82, 5.26, 0.20 | 993.9 / 40.51 | 0.63, 0.99, 1.07 |
| W2 | c32 | 1139.9 / 47.72 | 193.0 / 8.94 | 5.90, 5.34, 0.19 | 1718.0 / 47.83 | 0.66, 1.00, 1.08 |
| W3 | isl2048-osl32 | 1314.4 / 39.03 | 204.8 / 8.04 | 6.42, 4.85, 0.18 | 1748.3 / 40.79 | 0.75, 0.96, 1.20 |
| W3 | isl128-osl512 | 203.4 / 36.63 | 51.8 / 6.69 | 3.93, 5.47, 0.18 | 268.1 / 33.44 | 0.76, 1.10, 0.92 |
| W4 | osl256-std128 | 203.0 / 37.29 | 105.2 / 8.23 | 1.93, 4.53, 0.23 | 260.2 / 34.90 | 0.78, 1.07, 0.94 |
| W5 | isl1024-osl256-c32 | 2222.4 / 47.70 | 305.5 / 9.86 | 7.28, 4.84, 0.20 | 3762.0 / 47.10 | 0.59, 1.01, 1.10 |
| W6 | 1 / 2 / 2.5 / 3 req/s | 150.9 / 171.0 / 173.8 / 193.7, ITL 37.24 / 48.01 / 52.52 / 56.01 | 81.6 / 80.5 / 79.1 / 91.9, ITL 5.99 / 7.19 / 7.75 / 8.51 | TTFT 1.85-2.20, ITL 6.22-6.78, tok/s 0.85-0.95 | 178.5 / 273.8 / 401.9 / 693.8, ITL 34.61 / 61.51 / 68.51 / 72.28 | TTFT 0.28-0.85, ITL 0.77-1.08 |

Against vLLM on two H200, ours at K = 2 has ITL 4.5-5.5x, TTFT 1.9-7.3x and 0.18-0.23x of its output throughput on W1-W5
(our decode step at batch 1 is 22 ms against vLLM's 5 ms ITL). Against our K = 1, K = 2 lowers TTFT from c4 on (prefills of
different requests run on different ranks) but is slower per token at low concurrency (ITL 1.23-1.41x at W1 and W2 c1:
every step adds the expert exchanges, and both ranks run every step in lock step); at c16-c32 ITL is equal and throughput
1.07-1.10x.

**High concurrency and the batch cap**: with the 32-sequence cap per engine core, K = 2 looked 2x faster than K = 1 at c64
and c128 (915 against 458 tok/s), because K = 1 queued every request above 32 (TTFT 9.0 s and 24.3 s). With a cap of 128
(`--max-batch-size 128 --num-kv-blocks 1280`) the gain is **1.18x at c64 and 1.31x at c128**; the cap-128 K = 1 is the
single-GPU reference at high concurrency:

| W2hi (ISL 512, OSL 128) | K = 1, cap 128 | K = 2, cap 128 | K=2 / K=1 |
|---|---|---|---|
| c64: tok/s, TTFT / ITL (ms) | 737.8, 3063.0 / 63.14 | 869.0, 1772.5 / 60.10 | 1.18 |
| c128: tok/s, TTFT / ITL (ms) | 969.3, 5161.3 / 91.96 | 1271.3, 2435.2 / 81.79 | 1.31 |

**K = 3** (Stage 15, uneven expert split 43 / 43 / 42; W2 c32, cap 32): 621.5 tok/s, TTFT 920.4 ms, ITL 44.56 ms, 0 errors
(at c32: K = 1 524.7, K = 2 568.1, K = 4 678.5, K = 8 752.4 tok/s; vLLM 2 GPU 3070.2).

**Scaling at c128** (output tok/s): K = 1 (cap 128) 969, K = 2 (cap 128) 1271, K = 4 1147, K = 8 1522; vLLM 5808 on one H200
and 7769 on two (1.34x). K = 4 and K = 8 ran with the 32 cap, which does not bind at c128 (32 and 16 sequences per rank).
The scaling is flat because every rank pays the expert exchanges of the whole group, with a host synchronization per MoE
layer (the counts are copied to the host to size the dispatch), so the batch-1 decode step is 2-5 ms above K = 1's (19.4 /
22.1 / 21.5 / 24.2 ms at K = 1 / 2 / 4 / 8), and the ranks run in lock step: the slowest rank sets every step, and a rank
without work runs empty forwards that wait in the exchanges (at K = 2, 30 % of the decode rank-steps are empty). Our K = 8
reaches 0.26x of vLLM's single GPU at c128.

### Part 4: request latency within 3x of vLLM (final, Stage 19)

Metric: AIPerf request latency, ours / vLLM, average and p99; **cells above 3x bold and marked ⚠**. Code at `final`
f664d83 (Stages 16 and 17 merged). Qwen3-4B: Stage 16's runs (2026-11-30; Stage 17 does not touch the dense path),
`full --max-batch-size 32 --num-kv-blocks 6400`. Qwen3-30B-A3B on one H200: Stage 19's runs (2026-11-30), `full
--max-batch-size 32 --num-kv-blocks 1088`. Qwen3-30B-A3B at K = 2: Stage 19's runs (2026-11-30) through the load
balancer (`server/dp_launch.py`, same flags per engine core) against vLLM DP 2 + EP on two H200 run the same day. vLLM 0.32.0
on one H200: same-day runs of Stage 16. All runs 0 errors.

| Workload | Configuration | 4B avg | 4B p99 | 30B 1 GPU avg | 30B 1 GPU p99 | 30B K = 2 avg | 30B K = 2 p99 |
|---|---|---|---|---|---|---|---|
| W1 | isl128 | 2.79 | 2.90 | **3.01** ⚠ | **3.03** ⚠ | **3.38** ⚠ | **3.41** ⚠ |
| W1 | isl512 | 2.72 | 2.75 | **3.04** ⚠ | **3.12** ⚠ | **3.33** ⚠ | **3.69** ⚠ |
| W1 | isl2048 | 2.74 | 2.83 | 2.91 | 2.83 | **3.11** ⚠ | **3.44** ⚠ |
| W2 | c1 | 2.78 | 2.91 | **3.02** ⚠ | **3.02** ⚠ | **3.44** ⚠ | **4.03** ⚠ |
| W2 | c4 | 2.83 | 2.83 | 2.30 | 1.17 | **3.07** ⚠ | **3.68** ⚠ |
| W2 | c8 | **3.10** ⚠ | **3.12** ⚠ | 2.63 | 2.63 | 2.99 | **3.05** ⚠ |
| W2 | c16 | **3.35** ⚠ | **3.30** ⚠ | 2.80 | 2.78 | **3.02** ⚠ | **3.05** ⚠ |
| W2 | c32 | **3.54** ⚠ | **3.52** ⚠ | 2.78 | 2.64 | **3.21** ⚠ | **3.20** ⚠ |
| W3 | isl2048-osl32 | **3.05** ⚠ | **3.01** ⚠ | 2.91 | 2.87 | **3.05** ⚠ | **3.11** ⚠ |
| W3 | isl128-osl512 | **3.26** ⚠ | **3.31** ⚠ | 2.88 | 2.88 | **3.25** ⚠ | **3.20** ⚠ |
| W4 | osl256-std128 | **3.36** ⚠ | **3.40** ⚠ | 2.60 | 2.59 | 2.56 | 2.46 |
| W5 | isl1024-osl256-c32 | **3.53** ⚠ | **3.55** ⚠ | 2.95 | 2.83 | **3.13** ⚠ | **3.05** ⚠ |
| W6 | 4B 0.5 / 30B 1 req/s | 2.26 | 1.14 | **3.41** ⚠ | **3.04** ⚠ | **3.29** ⚠ | 1.79 |
| W6 | 4B 1 / 30B 2 req/s | 2.42 | 1.58 | **3.40** ⚠ | 2.97 | **3.52** ⚠ | **3.43** ⚠ |
| W6 | 4B 1.5 / 30B 2.5 req/s | 2.64 | 1.76 | 2.38 | 1.17 | **3.28** ⚠ | 2.57 |
| W6 | 4B 2 / 30B 3 req/s | 2.78 | 2.92 | **3.34** ⚠ | 2.79 | **3.28** ⚠ | 2.25 |
| weekly | 128K in / 256 out, YaRN, c1 (Qwen3-4B) | 2.64 | — | | | | |

The weekly row is the request latency of the Stage 19 run (33434.8 ms, 3 requests) against vLLM's 2026-11-09 run (12654 ms);
TTFT 2.8x, ITL 1.9x (weekly table above). Stage 18's no-sync exchange (PR #50) is an experiment and is not in
these numbers.

**Which configurations meet 3x**:
- Qwen3-4B: W1 (all three), W2 c1 and c4, W6 (all four rates) and the weekly 128K. Above 3x: W2 c8 / c16 / c32 (3.10 /
  3.35 / 3.54), W3 (3.05 / 3.26), W4 (3.36), W5 (3.53), both in avg and p99.
- Qwen3-30B-A3B on one GPU: W1 isl2048, W2 c4-c32, W3, W4, W5 and W6 at 2.5 req/s (avg); p99 also W6 at 2 and 3 req/s.
  Above 3x: W1 isl128 / isl512 and W2 c1 (3.01-3.04 avg, up to 3.12 p99) and W6 at 1, 2 and 3 req/s (3.34-3.41 avg; p99
  3.04 at 1 req/s). vLLM's W2 c4 and W6 2.5 req/s runs have a TTFT tail (its p99 1754 and 3285 ms), which makes those two
  ratios low.
- Qwen3-30B-A3B at K = 2: W2 c8 (2.99 avg) and W4 (2.56 avg, 2.46 p99); p99 also W6 at 1, 2.5 and 3 req/s. Above 3x: the
  other 14 configurations, 3.02-3.52 avg (W2 c1 3.44, W6 2 req/s 3.52). Stage 17's K = 2 run was 3.37-4.94x.
- **Part 4 is not met**: in the average, 9 of the 16 Qwen3-4B configurations, 6 of the 16 Qwen3-30B-A3B ones on one GPU and
  14 of the 16 at K = 2 are above 3x.

**Measured causes of the cells above 3x** (decode step medians from the server's step log, prefill share = time in prefill
steps / time in all steps of the run):

| | batch 1 | batch 8 | batch 32 |
|---|---|---|---|
| Qwen3-4B decode step (ms) / vLLM ITL at W2 c1, c8, c32 | 9.0 / 3.38 = 2.7 | 11.2 / 3.61 = 3.1 | 16.6 / 4.77 = 3.5 |
| Qwen3-30B-A3B decode step (ms) / vLLM ITL at W2 c1, c8, c32 | 11.2 / 3.73 = 3.0 | 18.3 / 6.66 = 2.7 | 27.1 / 10.05 = 2.7 |
| Qwen3-30B-A3B K = 2, decode step per rank (ms) / vLLM 2 GPU ITL at W2 c1, c16, c32 (batch 1, 8, 16 per rank) | 14.5 / 5.02 = 2.9 | 20.8 / 7.42 = 2.8 | 24.6 / 8.21 = 3.0 |

- **Qwen3-4B at higher concurrency (W2 c8-c32, W3, W4, W5)**: our decode step grows from 9.0 to 16.6 ms between batch 1 and
  32, vLLM's ITL only from 3.4 to 4.8 ms, so the dense decode step itself is 3.1-3.5x from batch 8 on. On top of it,
  prefills of new requests stall the running decodes (no chunked prefill): 10.5 / 16.0 / 23.7 % of the step time at W2 c8 /
  c16 / c32 is prefill, 22.6 % at W5 and 67.8 % at W3 isl2048-osl32; the TTFT ratio is 3.2 at W2 c32, 3.5 at W3 isl2048
  and 4.2 at W5.
- **Qwen3-30B-A3B at batch 1 (W1 isl128 / isl512, W2 c1)**: the decode step at batch 1, 11.2 ms against vLLM's 3.73 ms ITL
  (3.0x), sets the ratio (prefill share 2.7-3.2 %). At medium batch the MoE expert kernels are now within 3x (2.7x at batch
  8 and 32, after Stage 16's 32 x 64 x 64 tiles and Stage 17's route kernels); the decode step still grows 2.4x from batch
  1 to 32 (most experts active), against 2.7x for vLLM. No per-kernel breakdown was taken in this stage.
- **Qwen3-30B-A3B W6 (Poisson arrivals)**: our ITL is 15.8-21.9 ms against decode-step medians of 13.0-18.3 ms at batch 2-8
  (the mean decode batch of those runs is 2.1-6.3): each arrival's whole prefill stalls the running decodes (prefill share 5.8-12.5 %),
  and vLLM's chunked prefill keeps its ITL at 4.4-6.2 ms. The TTFT ratios are 1.1-1.4 (except 0.3 at 2.5 req/s, vLLM's
  tail run); the gap is in the decode phase.
- **Qwen3-30B-A3B at K = 2 (14 of 16 above 3x)**: the per-rank decode step is 14.5 ms at batch 1, 3.3 ms above one GPU's
  11.2 ms: the two expert exchanges per MoE layer and the per-layer host synchronization (the counts are copied to the host
  to size the dispatch and to build the tile table). The ranks run in lock step, and an idle rank's empty decode forward
  takes 14.1 ms. AIPerf's ITL (17.5 ms at W2 c1) is a further 2.4 ms above the engine core's iteration (15.1 ms): the path
  from the engine core through the API server and the load balancer, which K = 1's single-process server does not have
  (ITL 11.4 ms = its iteration). Prefills stall the decodes as on one GPU (prefill share 8.6 / 13.3 % at W2 c16 / c32, 12.6 %
  at W5, 46.8 % at W3 isl2048-osl32). **Stage 18 (PR #50, an experiment, not merged)** removed the host synchronization
  with padded per-peer slots and an upper-bound grid for the grouped expert kernels. That saved 1.3 ms per decode step at
  batch 1 but cost about 2 ms at batch 8-16 per rank: on the upper-bound grid, `moe_down` and `moe_gate_up` took +1.65 and
  +0.57 ms per 48 layers at 16 tokens per rank (nsys). The synchronization therefore remains. Removing it needs the expert
  kernels to loop over tiles (a grid sized to the GPU, each CTA taking tiles until the device-side tile count), because
  launching them on an upper-bound grid costs more than the synchronization at medium batch.

### Part 5: process architecture (Stages 11, 9, 10)

Every Part 3 number above was measured through the multi-process server: the HTTP load balancer, K API servers, the DP
coordinator and K engine cores (2K + 2 processes, section 3), with the coordinator's waves keeping the expert-parallel
engine cores in lock step; the K = 1 column is the same architecture with one API server and one engine core. On W1-W5
our K = 1 is within 0.89-1.03x of Stage 7's single-process server in ITL (W2 c32: 525 against 495 tok/s). For the dense
Qwen3-4B (Stage 11, DP only, W2 ISL 512 / OSL 128), output tokens/s at c1 / c4 / c8 / c16 / c32: single process 76.6 /
292.0 / 527.0 / 848.0 / 1350.6, K = 1 82.5 / 309.3 / 564.6 / 937.3 / 1550.5, K = 2 81.4 / 316.6 / 600.3 / 1098.0 / 1800.6
(K = 1 is faster than the single process: tokenization and detokenization leave the engine's process).

AIPerf ran with `--no-server-metrics --no-gpu-telemetry` from Stage 10 on (both servers; our server has no Prometheus
endpoint, and the optional collectors were once reaped mid-run, failing a run); only request metrics are used. vLLM's
Stage 7a W1-W5 runs were made with the collectors enabled.

## 6. Decisions and deviations

- **One server for both models, not a fork.** The assignment suggests forking the server for Qwen3-30B-A3B; the MoE layer
  differs only in the MLP, so the same call sequences take the MoE block as a trailing argument (dense paths unchanged
  bit for bit), and the server chooses the model from the checkpoint's `config.json` (`num_experts`). One code path to test
  and to optimize.
- **Any K from 1 to 8, with an uneven expert split** (Stage 15): rank r holds a contiguous range of the 128 experts; the
  first 128 mod K ranks hold one expert more (K = 3: 43, 43, 42; K = 5: 26, 26, 26, 25, 25; K = 6: 22, 22, 21, 21, 21, 21;
  K = 7: 19, 19, 19, 19, 18, 18, 18). The same ranges serve the weight slicing, the dispatch destinations and the combine.
  For K dividing 128 the ranges are vLLM's linear placement [r · 128 / K, (r + 1) · 128 / K), unchanged from Stage 9. A
  rank with one expert more is expected to receive about 2 % more rows at K = 3 if the router used the experts uniformly
  (not measured).
- **Split-KV decode attention** (pending decision P3, decided in Stage 1): one CTA per (split, KV head, row), partial
  outputs merged by log-sum-exp in a separate kernel. Without it decode attention had 32 CTAs on 132 SMs and made the 128K
  ITL 15.2x of vLLM; with it 2.3x. Attention itself stays fused (QK^T, softmax, PV in one kernel).
- **YaRN factor 4.0625 and 131072 + 256 tokens** (user decision, Stage 0): with the model card's factor 4.0 the YaRN table
  has 131072 positions and vLLM 0.32.0 fails at the first decode step (position 131072); 32768 x 4.0625 = 133120 positions
  cover the 131328 of the weekly sequence. Both servers use the same factor.
- **Near-tie rule for generation** (week_07 Stage 0, equality from final Stage 3): a divergence from HF's tokens is accepted
  when HF's top1 − top2 logit gap at the first divergent step is **at most** `NEAR_TIE = 0.5` (`server/test_inputs.py`);
  top logits of Qwen3 are 16-64, where one bf16 step is 0.125-0.25, so two independent roundings can swap two tokens that
  close.
- **MoE L rule** (user decisions, Stage 6): for MoE models an L step over the 2x limit is accepted when, at its position or
  an earlier one of the same request, a layer has a router near tie in our logits (2 bf16 ulps) and our experts differ from
  HF fp32's: with the real weights such ties occur at nearly every position, and a flipped expert changes every later
  token through the KV cache. For MoE models L is a sanity check; the strict check of the MoE computation is the MoE module
  test (near-tie tokens drawn again, TOL derived).
- **The model runs inside the engine core** (pending decision P5, decided in Stage 11): with TP = 1, as in vLLM, there is no
  separate GPU worker process.
- Other recorded decisions (PROGRESS.md "Important decisions"): HF MoE references with `experts_implementation="eager"`;
  the 30B-size MoE module case with moe_intermediate_size 512 (SQLite's 1e9-byte blob limit); TMA through
  `assume_divisible`; linear tiles only from measured configurations.

## 7. Known limitations

- **MoE expert kernel**: `moe_gate_up_kernel<128, 128, 64>` (prefill) spills 512 bytes (as the dense
  `gate_up_silu_kernel`). Stage 17 replaced the one-CTA `moe_route_kernel` (2016 bytes of stack) with count / scan /
  scatter kernels without stack.
- **No chunked prefill**: an iteration runs one prefill batch, then one decode step. A new request's whole prefill delays
  every running sequence's next token: Stage 7's W6 on Qwen3-30B-A3B has ITL 8.2-10.7x vLLM's (closed-loop workloads
  4.7-5.3x), and long queued prompts give W2 c32 / W5 TTFT above 10x. After Stages 16 and 17 the W6 ITL is 3.5-3.6x
  (Part 4).
- **Part 4 (3x of vLLM) is not met** (section 5, Part 4): request latency 2.26-3.54x for Qwen3-4B (9 of 16 configurations
  above 3x), 2.30-3.41x for Qwen3-30B-A3B on one GPU (6 of 16 above 3x), 2.56-3.52x at K = 2 (14 of 16 above 3x); the weekly 128K
  is 2.64x.
- **Tolerances**: TOL is one power of two above the smallest admissible one in several classes (RMSNorm, RoPE with and
  without YaRN, `Qwen3Attention`, `Qwen3Attention+cache`, `Qwen3DecoderLayer`, `Qwen3ForCausalLM`, `Qwen3MoeSparseMoeBlock`),
  and the MoE decoder layer / model classes reuse the dense TOLs without their own derivation (`CLAUDE.md`).
- **Flat multi-GPU scaling**: at c128, 969 / 1271 / 1147 / 1522 output tok/s at K = 1 / 2 / 4 / 8 (K = 1 and 2 with cap
  128): the per-layer host synchronization of the expert exchange and the lock step of the ranks (section 5).
- **Larger batch caps raise ITL**: with `--max-batch-size 128` a closed loop admits up to 84 sequences of 512 tokens in one
  prefill (4.8 s at K = 1); every running sequence waits for it (ITL at c128 92 ms against 66 ms with cap 32), since there
  is no chunked prefill.
- Single node only; TP = 1; the weekly measurement uses one sequence (concurrency 1).

## 8. Implementation checks

(Stage 14; the checks as set in the Stage 14 instructions, which are not in `docs/assignment/Final_project.md`.)

- **No SIMT kernels**: all 23 kernels in `kernels/`, `modules/`, `engine/` and `multigpu/` are CUDA Tile kernels
  (`__tile_global__`): 20 in `kernels/` (attention 7, MoE 6, model 2, linear, MLP, RMSNorm, RoPE, add) and 3 in
  `multigpu/a2a_mock.cu`; `modules/` and `engine/` only hold `extern "C"` wrappers and host code. There is no plain
  `__global__`, `__device__`, `threadIdx`, `blockIdx`, `blockDim`, `__shared__`, `__syncthreads`, atomic or warp
  shuffle anywhere in them. **Exception**: the Python server picks the greedy token with torch's `logits.argmax(-1)` on
  the GPU, one torch `reduce_kernel` per step (0.1 % of the decode kernel time of Qwen3-4B); `engine/qwen3_generate.cu`
  computes the argmax on the host. At load time only, torch also stacks the MoE experts on the GPU (`model_lib.stack_experts`).
- **Weights are not copied per token** (nsys, 4 decode steps of the `full` Scheduler at batch 4, contexts 87-90, one H200):

  | Model | Host-to-device copies | Bytes | Device-to-host | Memset | Kernels |
  |---|---|---|---|---|---|
  | Qwen3-4B | 20 (5 per step) | 0.001 MB in all (144 B per step from the tensor shapes) | 4 (the argmax ids) | 4 | Tile kernels + 1 torch argmax per step |
  | Qwen3-30B-A3B | 20 (5 per step) | 0.001 MB in all (144 B per step from the tensor shapes) | 4 | 4 | Tile kernels + 1 torch argmax per step |

  The 5 copies per step are the step inputs (`input_ids`, positions, `q_mask`, block table, `seq_lens`); the weights
  (8 GB / 57 GB) are loaded to the GPU once when the server starts.
- **Model code line counts** (the assignment's example: 962 lines):

  | Files | Lines |
  |---|---|
  | `kernels/*.cuh` (10 headers, including the MoE and expert-parallel layers) | 1680 |
  | `modules/qwen3_model.cu` | 145 |
  | `engine/` (`qwen3_generate.cu` 275, `qwen3_tokenize.cpp` 24, `tokenizer.h` 39, `test_generate.py` 108) | 446 |
  | `server/model_lib.py` | 362 |
  | Total | 2633 |
