# neu-hpc-for-ai

Assignments for a Northeastern University course on high-performance computing for AI. The work goes from CPU
multithreading to writing GPU kernels and a complete LLM inference engine.

Each assignment lives in its own `week_<NN>` folder with its own README, which explains the project, its workflow and
how to reproduce the results. This page only gives the map.

## Assignments

| Folder | Topic | What it contains |
|---|---|---|
| [`week_01`](week_01) | CPU parallelism | Single-threaded vs. multithreaded (pthreads) matrix multiplication in C, with tiling, correctness tests against the single-threaded result, and timing. Built with `make`; checked by GitHub Actions. |
| [`week_04_05`](https://github.com/sunnypeony/neu-hpc-for-ai/tree/week_04_05/week_04_05) | GPU kernels and LLM inference | A batched inference engine for Qwen3 (Qwen3-0.6B / Qwen3-4B) written from scratch in CUDA Tile C++: RMSNorm, RoPE, linear, a fused flash-attention kernel, decoder layer and full model; tests of every module against HF transformers; greedy text generation from a Python server and from a self-contained C++ program with a C++ tokenizer; a benchmark against HF. Runs on Modal GPUs. |

## Topics covered

- Parallel programming on the CPU: threads, work partitioning, cache-friendly tiling
- GPU programming with CUDA Tile C++ (tile kernels, masked loads/stores, fp32 accumulation in bf16 models)
- Transformer building blocks as kernels: matmul, normalization, rotary embedding, fused attention with online softmax
- LLM inference: batching with padding masks, autoregressive generation, tokenization
- Testing numerical code: reference outputs, tolerance derivation, end-to-end comparison with HF transformers
- Benchmarking against a reference implementation
- Cloud GPU workflow with Modal

## Is it useful to you?

- To see how a transformer forward pass maps onto GPU kernels, start with the `week_04_05` README and its
  `kernels/` folder.
- For a test-driven way to check a hand-written kernel against PyTorch / HF, see `week_04_05`'s testing methodology.
- For a small, self-contained pthreads example, see `week_01`.

Requirements differ per assignment: `week_01` needs only `gcc` and `make`; `week_04_05` needs Python, a Modal account
and CUDA 13.4 (run on Modal, no local GPU needed). See each folder's README.

## Repository layout

```
.github/workflows/   CI (builds and runs week_01)
week_01/             CPU matrix multiplication with pthreads
week_04_05/          Qwen3 inference engine in CUDA Tile C++ (on the week_04_05 branch)
```

Each assignment is developed on a branch named after its folder (`week_01`, `week_04_05`); `week_01` is merged into
`main`.
