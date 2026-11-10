## Assignment

Four weeks for this assignment.

Our goal is to achieve vLLM performance without using Pytorch.

Each week of the assignment, during class through private message to instructor, report how close you are to vllm on these metrics for a single sequence of 128K input tokens on Qwen3 dense:

time-to-first-token

inter-token-latency

#### Part 0: Optimize Qwen3 Dense

Optimize the first-time-token and inter-token latency your implementation so that it is within 10x of vllm for any workload.

#### Part 1: Single GPU

Implement the Qwen3-30B-A3B model in CUDA Tile C++. Use the same code-generation based method you used for the Qwen3-4B.

Note the Qwen3 MoE models are very similar to the Qwen3 dense models — the only difference is that the Qwen3MLP is replaced with Qwen3MoEExpert.

Thus, you should just need to code-generate a CUDA Tile C++ for Qwen3MoEExpert be able to reuse the rest of your code from Qwen3-4B, with some adjustments in the configuration parameters.

See the [modeling_qwen3_moe.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py) for the full implementation of the Qwen3-30B-A3B architecture.

See the [modular_qwen3_moe.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modular_qwen3_moe.py) to see how it differs from the Qwen3 dense architecture.

Hint: consider using CUDA Tile’s

gather_scatter_view

function. It may simplify the code.

Fork your current Qwen3 inference server and replace the Qwen3-4B model with the Qwen3-30B-A3B model.

Profile your Qwen3-30B-A3B inference server with AIPerf and compare its performance results with vLLM in a single H200 GPU.

#### Part 2: Multi GPU, All-to-All Mock

As an intermediate step, implement a mock of the all-to-all combine and then all-to-all dispatch across two GPUs.

Review the “Week 5 - HPC for AI: MPI with CUDA” notebook.

Implement the diagram below by hard wiring the tokens in the code and mocking the experts as some simple function of the token. Use the CUDA tile gather-scatter API with in a single GPU and then the NCCL all-to-all operation to move tokens to other GPUs. (Total ~100 lines).
![[Pasted image 20261108231646.png]]

### Part 3: Data Parallelism, Expert Parallelism

1. Implement data parallelism and expert parallelism in your Qwen3-30B-A3B inference server so that the experts of the model are distributed across `K` H200 GPUs where `K` is a number between one and eight.
2. Profile your Qwen3-30B-A3B inference server with AIPerf and compare its performance results with:
    1. vLLM across two H200 GPUs, and
    2. your inference server on a single H200 GPU

### Part 4: Performance

Optimize the first-time-token and inter-token latency your implementation so that it is within **3x** of vllm for **any workload**.

### Part 5: Matching vLLM architecture

Implement the vLLM multi-processing architecture for a single node with K GPUs where K is between 1-8. Data parallelism and expert parallelism is K. The goal is to stay close to the design below, except that `TP=1` for us:

- HTTP load balancer should distribute load across the `K` API servers.
![[Pasted image 20261108231711.png]]