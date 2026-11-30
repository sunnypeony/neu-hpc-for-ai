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
| 3 | DP + EP of Qwen3-30B-A3B over K H200 (K = 1, 2, 4, 8): experts split over the engine cores, tokens exchanged with NCCL | 9 (10: measurements) | correct at K = 1, 2, 4; measurements: Stage 10 |
| 4 | TTFT and ITL within 3x of vLLM for any workload | (12) | **not met** (section 7) |
| 5 | vLLM V1 process architecture on one node (figure 2): load balancer, K API servers, DP coordinator, K engine cores | 11 (DP), 9 (EP waves) | done |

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
For Qwen3-30B-A3B with K > 1 the engine cores are the DP + EP ranks: each holds all non-expert weights and experts
[r · 128 / K, (r + 1) · 128 / K); every MoE layer exchanges tokens with NCCL, so the ranks run their forwards in lock step,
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
| 2026-11-29 | 2108792 | 4 | 29440.5 ms | 18.258 ms | **2.8** | **2.3** |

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

### Part 1: Qwen3-30B-A3B on one H200 (Stage 7; `full --max-batch-size 32 --num-kv-blocks 1088`)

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

`[Stage 10: our TTFT / ITL / throughput at K = 1, 2, 4, 8 on the Stage 10 workloads, vs vLLM DP + EP on 2 H200 (Stage 7a /
10a baselines in PROGRESS.md) and vs our single H200 (Part 1 table), with the ratios]`

### Part 5: process architecture (Stage 11 dense DP; Stage 10)

Qwen3-4B, W2 (ISL 512, OSL 128), output tokens/s: single process 76.6 / 292.0 / 527.0 / 848.0 / 1350.6, K = 1 82.5 / 309.3 /
564.6 / 937.3 / 1550.5, K = 2 81.4 / 316.6 / 600.3 / 1098.0 / 1800.6 at c1 / c4 / c8 / c16 / c32 (Stage 11).
`[Stage 10: the measurements of the multi-process server at K > 1 and their ratios to vLLM]`

## 6. Decisions and deviations

- **One server for both models, not a fork.** The assignment suggests forking the server for Qwen3-30B-A3B; the MoE layer
  differs only in the MLP, so the same call sequences take the MoE block as a trailing argument (dense paths unchanged
  bit for bit), and the server chooses the model from the checkpoint's `config.json` (`num_experts`). One code path to test
  and to optimize.
- **K in {1, 2, 4, 8}** (the assignment says any K from one to eight): rank r holds the contiguous slice [r · 128 / K,
  (r + 1) · 128 / K) of the 128 experts (vLLM's linear placement), which needs K to divide 128; K = 3, 5, 6, 7 would need
  uneven slices and are not supported.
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

- **MoE route kernel**: `moe_route_kernel` (one CTA) spills 2016 bytes of stack per thread; with smaller steps nvcc did
  not finish in 20+ minutes. It takes 33 % of the MoE kernel time in a 512-token prefill and 54 % in decode (118 µs per
  layer for 8 assignments). `moe_gate_up_kernel<128, 128, 64>` spills 512 bytes (as the dense `gate_up_silu_kernel`).
- **No chunked prefill**: an iteration runs one prefill batch, then one decode step. A new request's whole prefill delays
  every running sequence's next token: Stage 7's W6 on Qwen3-30B-A3B has ITL 8.2-10.7x vLLM's (closed-loop workloads
  4.7-5.3x), and long queued prompts give W2 c32 / W5 TTFT above 10x.
- **Part 4 (3x of vLLM) is not met**: Qwen3-4B ITL is 3.1-4.2x (TTFT up to 3.8x), Qwen3-30B-A3B 4.7-10.7x.
- **Tolerances**: TOL is one power of two above the smallest admissible one in several classes (RMSNorm, RoPE with and
  without YaRN, `Qwen3Attention`, `Qwen3Attention+cache`, `Qwen3DecoderLayer`, `Qwen3ForCausalLM`, `Qwen3MoeSparseMoeBlock`),
  and the MoE decoder layer / model classes reuse the dense TOLs without their own derivation (`CLAUDE.md`).
- Single node only; TP = 1; the weekly measurement uses one sequence (concurrency 1).
