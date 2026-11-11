# neu-hpc-for-ai

Coursework for a Northeastern University course on high-performance computing for AI: from CPU multithreading to
writing every GPU kernel of an LLM inference engine, then turning it into a batched serving engine measured against vLLM.

Each assignment is in its own folder (`week_<NN>/` or `final/`) with a README that explains its design, workflow and how
to reproduce its results. This page is only the map.

## Contents

| Folder | Topic | What it is |
|---|---|---|
| [`week_01`](week_01) | CPU parallelism | Matrix multiplication in C, single-threaded vs. pthreads with tiling; correctness check and timing; built with `make`, run by GitHub Actions. |
| [`week_04_05`](week_04_05) | GPU kernels, LLM inference | A batched Qwen3 inference engine (Qwen3-0.6B / 4B) written from scratch in CUDA Tile C++: linear, RMSNorm, RoPE, fused flash attention, decoder layer, full model; every module tested against HF transformers; greedy generation from a Python server and a self-contained C++ program. |
| [`week_07`](https://github.com/sunnypeony/neu-hpc-for-ai/tree/week_07/week_07) | LLM serving optimizations | The `week_04_05` engine with a KV cache, PagedAttention and continuous batching behind an OpenAI-compatible HTTP server; benchmarked with AIPerf against vLLM on an H100 (Qwen3-4B), with an nsys breakdown of where the time goes. |
| [`final`](https://github.com/sunnypeony/neu-hpc-for-ai/tree/final/final) | Toward vLLM-level performance (in progress) | Builds on `week_07`: long-context (128K) serving, kernel optimization toward vLLM's latency, Qwen3-30B-A3B (MoE), expert / data parallelism across several H200 GPUs, and a vLLM V1-style multi-process server. |

## Topics

- CPU parallel programming: threads, work partitioning, cache-friendly tiling
- GPU programming with CUDA Tile C++: tile kernels, masked loads and stores, bf16 data with fp32 accumulation
- Transformer kernels: matmul, normalization, rotary embedding, fused attention with online softmax (also over a paged KV cache)
- LLM inference and serving: batching with padding masks, greedy generation, tokenization, KV cache, PagedAttention,
  continuous batching, an OpenAI-compatible streaming server
- Testing numerical code: reference data from HF transformers, tolerance derivation, end-to-end comparison of logits and tokens
- Performance measurement: AIPerf workloads (latency, throughput, arrival rates), profiling with nsys, comparison with vLLM
- (final) Mixture-of-experts models, all-to-all communication with NCCL, multi-GPU parallelism
- Cloud GPU workflow on Modal (A10, A100, H100, H200), so no local GPU is needed

## Is it useful to you?

- How a transformer forward pass maps onto hand-written GPU kernels: `week_04_05` README and its `kernels/` folder.
- How to test a hand-written kernel against PyTorch / HF with a derived tolerance: `week_04_05` README, "Testing methodology".
- How a KV cache, a paged KV cache and continuous batching fit together in a small serving engine, and what they gain:
  `week_07` README and `week_07/benchmark/aiperf_results.md`.
- A small, self-contained pthreads example: `week_01`.

Requirements: `week_01` needs only `gcc` and `make`. The other folders need Python, a Modal account and run on Modal GPUs
(CUDA 13.4 in the Modal image); see each folder's README.

## Branches

Each assignment is developed on a branch named after its folder (`week_01`, `week_04_05`, `week_07`, `final`), with one
branch and pull request per stage of the work. `main` holds this page, CI
(`.github/workflows/`, builds and runs `week_01`) and the merged assignments (`week_01`, `week_04_05`); the `week_07` and `final` links above point to their branches.
