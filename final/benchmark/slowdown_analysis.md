# Slowdown analysis (final Stage 0, Step 11)

Why our server is slow on Qwen/Qwen3-4B on one H200, measured on 2026-11-10 on Modal (`NVIDIA H200`, 143771 MiB, max SM clock
1980 MHz, 132 SMs). Code under test: `final-stage-0-setup` at `a444dc5` (no kernel change on the branch); the experiments E1–E5
were single changes on scratch copies (not committed). Batch 1, `full`-mode code path (`model_lib.forward_paged`).
Commands and the scratch scripts: see "How the numbers were produced" at the end.

Step-log reference (Step 10 sweep): prefill forward P4K 8.78 s, P32K 418 s; decode step D4K 271 ms, D32K 1364 ms.

## 11.1 Per-kernel time (nsys)

One forward per case: P4K / P32K = prefill of 4096 / 32768 tokens; D4K / D32K = one decode token at context 4096 / 32768
(seq_len 4097 / 32769). 616 launches per forward in every case (embedding, 17 per layer × 36, last_token, final norm, lm_head).
"Forward" = first kernel start to last kernel end; "gaps" = sum of the idle time between consecutive kernels.

| Case | Forward (nsys) | Step log | Difference | Kernel time | Gaps |
|---|---|---|---|---|---|
| P4K | 8541.0 ms | 8782 ms | −2.7 % | 8539.9 ms | 1.06 ms |
| P32K | 403518 ms | 418006 ms | −3.5 % | 403517 ms | 1.11 ms |
| D4K | 267.1 ms | 271 ms | −1.4 % | 266.2 ms | 0.92 ms |
| D32K | 1362.0 ms | 1364 ms | −0.1 % | 1361.1 ms | 0.91 ms |

All four are within 5 %. The step-log time also covers building the input tensors, the block allocation and the argmax
(`Scheduler.prefill` / `decode`), and the step-log P4K was the first request of its server (first launch of every kernel);
the profiling script warms up first. The P32K run is a different container than the Step 10 run; the remaining 3.5 % is not
explained further (run-to-run, not measured). The GPU is idle for about 1 ms per forward: the time is kernel time.

Per kernel (launches per forward, total time per forward, share of the forward). Kernels below 0.1 % in every case
(`rope`, `paged_store`, `add`, `embedding`, `last_token`, final norm) total under 0.1 % in prefill and 0.3 % in decode.

| Kernel | Launches | P4K ms | P4K % | P32K ms | P32K % | D4K ms | D4K % | D32K ms | D32K % |
|---|---|---|---|---|---|---|---|---|---|
| `paged_attention_kernel` | 36 | 6029.3 | 70.59 | 378524.4 | 93.81 | 160.44 | 60.07 | 1255.44 | 92.17 |
| `gate_up_silu_kernel` | 36 | 951.5 | 11.14 | 11052.5 | 2.74 | 18.91 | 7.08 | 18.91 | 1.39 |
| `linear_kernel` down_proj | 36 | 841.0 | 9.85 | 6657.7 | 1.65 | 37.58 | 14.07 | 37.54 | 2.76 |
| `linear_kernel` o_proj | 36 | 328.3 | 3.84 | 2835.6 | 0.70 | 15.59 | 5.83 | 15.59 | 1.14 |
| `linear_kernel` q_proj | 36 | 227.2 | 2.66 | 2752.6 | 0.68 | 9.80 | 3.67 | 9.80 | 0.72 |
| `linear_kernel` k_proj | 36 | 62.0 | 0.73 | 695.2 | 0.17 | 9.51 | 3.56 | 9.51 | 0.70 |
| `linear_kernel` v_proj | 36 | 61.9 | 0.72 | 695.4 | 0.17 | 9.52 | 3.56 | 9.50 | 0.70 |
| `linear_kernel` lm_head (m = 1) | 1 | 2.4 | 0.03 | 2.4 | 0.00 | 2.42 | 0.91 | 2.41 | 0.18 |
| `rmsnorm_kernel` (4 per layer + final) | 145 | 28.6 | 0.33 | 240.9 | 0.06 | 1.90 | 0.71 | 1.90 | 0.14 |

Decode step model: the non-attention kernels take 106.6 ms in both D4K and D32K; attention is 160.4 ms at 4097 tokens and
1255.4 ms at 32769, i.e. 3.9 ms + 0.0382 ms per context token. The per-token slope of the step log (0.0381 ms) is the
attention kernel.

## 11.2 Lower bound per kernel

Peaks (NVIDIA H200 Tensor Core GPU datasheet, SXM): bf16 dense tensor 989.4 TFLOP/s (the datasheet's 1979 TFLOP/s is with
sparsity), HBM3e 4.8 TB/s. The datasheet's SXM boost clock (1980 MHz) matches the max SM clock Modal's device reports; the
variant is not otherwise identified. Lower bound = max(FLOPs / 989.4e12, minimum bytes / 4.8e12) per launch.
Shapes: hidden 2560, q 32 × 128, kv 8 × 128, intermediate 9728; m = tokens of the step (1 in decode).

- linear (m, n, k): FLOPs 2mnk, bytes 2(mk + nk + mn); gate_up_silu: FLOPs 4·m·9728·2560, bytes 2(2560m + 2·9728·2560 + 9728m).
- Prefill attention (n tokens): causal FLOPs 4·128·32·n(n+1)/2; performed by the kernel (every query block over every KV tile)
  4·128·32·n²; minimum bytes q + out + K + V once = 2(2·4096n + 2·1024n); actually read: every (query block, q head) CTA
  reads its kv head's whole K and V (n/64 · 32 · 2 · 256n bytes).
- Decode attention (context c, seq_len s = c + 1): useful FLOPs 4·128·32·s; performed 4·128·64·32·s (64-row query tile, 1 valid);
  KV bytes once 2·s·1024·2; actually read 4× that (each of the 4 query heads of a kv head reads it again), plus q and out.

| Case | Kernel | µs / launch | FLOPs useful | FLOPs performed | Bytes min | Bytes read (est.) | Lower bound µs | Measured / LB |
|---|---|---|---|---|---|---|---|---|
| P4K | paged_attention | 167480 | 1.375e11 | 2.749e11 | 8.39e7 | 4.36e9 | 139.0 (compute) | **1205** |
| P4K | gate_up_silu | 26431 | 4.080e11 | 4.080e11 | 2.00e8 | 2.00e8 | 412.4 (compute) | 64 |
| P4K | linear down_proj | 23362 | 2.040e11 | = | 1.51e8 | = | 206.2 (compute) | **113** |
| P4K | linear o_proj | 9121 | 8.590e10 | = | 7.55e7 | = | 86.8 (compute) | **105** |
| P4K | linear q_proj | 6310 | 8.590e10 | = | 7.55e7 | = | 86.8 (compute) | 73 |
| P32K | paged_attention | 10514567 | 8.796e12 | 1.759e13 | 6.71e8 | 2.75e11 | 8890.6 (compute) | **1183** |
| P32K | gate_up_silu | 307013 | 3.264e12 | = | 9.05e8 | = | 3299.2 (compute) | 93 |
| P32K | linear down_proj | 184935 | 1.632e12 | = | 8.55e8 | = | 1649.6 (compute) | **112** |
| P32K | linear o_proj | 78767 | 6.872e11 | = | 3.36e8 | = | 694.6 (compute) | **113** |
| P32K | linear q_proj | 76460 | 6.872e11 | = | 3.36e8 | = | 694.6 (compute) | **110** |
| D4K | paged_attention | 4457 | 6.71e7 | 4.36e9 | 1.68e7 | 6.71e7 | 3.50 (memory) | **1274** |
| D4K | linear down_proj | 1044 | 4.98e7 | = | 4.98e7 | = | 10.38 (memory) | **101** |
| D4K | gate_up_silu | 525 | 9.96e7 | = | 9.96e7 | = | 20.76 (memory) | 25 |
| D4K | linear o_proj | 433 | 2.10e7 | = | 2.10e7 | = | 4.37 (memory) | 99 |
| D4K | linear q_proj | 272 | 2.10e7 | = | 2.10e7 | = | 4.37 (memory) | 62 |
| D4K | linear k_proj / v_proj | 264 | 5.24e6 | = | 5.25e6 | = | 1.09 (memory) | **242** |
| D32K | paged_attention | 34873 | 5.37e8 | 3.44e10 | 1.34e8 | 5.37e8 | 27.97 (memory) | **1247** |
| D32K | linear down_proj | 1043 | 4.98e7 | = | 4.98e7 | = | 10.38 (memory) | **100** |

Attention ratios use the useful (causal / one-row) FLOPs; against the performed FLOPs the prefill ratios halve (603 and 592)
and the decode ones are irrelevant (decode is memory-bound either way). Every attention launch is more than 1000× from its
bound; the linear kernels are 62–242×.

## 11.3 Hardware counters (ncu)

ncu 2026.3.1 reads the performance counters on Modal. The default run failed with "Failed to lock GPU clock frequencies!
Try locking the clocks externally ... or profile without fixed frequencies (see '--clock-control')"; the numbers below are
with ncu's `--clock-control none` (clocks not locked; ncu warns that results may be less consistent). `--set full`, first
layer of each case, no warm-up (ncu times the kernel only). Local memory = L1 local-memory sectors × 32 B per launch.
Achieved occupancy = active warps / 64 per SM.

| Case | Kernel | Grid (CTAs) | CTAs / SM (limit) | Waves | Threads / CTA | Regs / thread | Local ld / st (MB) | Spill instr. read / write | Achieved occupancy | DRAM | Tensor pipe active | Top stalls (cycles per issue) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P4K | paged_attention | 64×32 = 2048 | 1 | 15.5 | 256 | 255 | **228262 / 142372** | 1.78e9 / 1.05e9 | 9.3 % | 1316 GB/s (507 read) | 0.08 % | long_scoreboard 23.8, no_instruction 2.4, wait 1.1 |
| D32K | paged_attention | 1×32 = 32 | 1 | 0.24 | 256 | 255 | **28571 / 17813** | 2.23e8 / 1.31e8 | 9.4 % | 152 GB/s (5.5 read) | 0.04 % | long_scoreboard 9.4, no_instruction 1.4, wait 1.1 |
| D4K | paged_attention | 32 | 1 | 0.24 | 256 | 255 | 3622 / 2259 | 2.83e7 / 1.67e7 | 9.3 % | 151 GB/s (6.0 read) | 0.04 % | long_scoreboard 9.4, no_instruction 1.4, wait 1.1 |
| P4K | linear q_proj (m 4096) | 128×64 = 8192 | 2 | 31.0 | 128 | 255 | 4835 / 444 | 3.43e7 / 3.38e6 | 12.5 % | 15.6 GB/s | 2.13 % | long_scoreboard 5.8, wait 1.6, selected 1.0 |
| P4K | linear down_proj | 128×40 = 5120 | 2 | 19.4 | 128 | 255 | 12421 / 865 | 8.79e7 / 6.70e6 | 12.3 % | 76.6 GB/s | 1.28 % | long_scoreboard 11.4, wait 1.6, selected 1.0 |
| P4K | gate_up_silu | 128×152 = 19456 | 2 | 73.7 | 128 | 255 | 2951 / 81 | 2.30e7 / 6.23e5 | 12.5 % | 8.7 GB/s | 2.44 % | long_scoreboard 4.9, wait 1.6, selected 1.0 |
| D4K | linear q_proj (m 1) | 64 | 2 | 0.24 | 128 | 255 | 37.8 / 3.5 | 2.68e5 / 2.64e4 | 6.2 % | 77 GB/s | 0.38 % | long_scoreboard 9.2, wait 1.5, selected 1.0 |
| D4K | linear k_proj (m 1) | 16 | 2 | 0.06 | 128 | 255 | 9.5 / 0.9 | 6.69e4 / 6.59e3 | 6.2 % | 20 GB/s | 0.09 % | long_scoreboard 9.4, wait 1.5, selected 1.0 |
| D4K | linear down_proj (m 1) | 40 | 2 | 0.15 | 128 | 255 | 97.0 / 6.8 | 6.87e5 / 5.23e4 | 6.2 % | 52 GB/s | 0.24 % | long_scoreboard 9.1, wait 1.6, selected 1.0 |
| D4K | gate_up_silu (m 1) | 152 | 2 | 0.58 | 128 | 255 | 23.0 / 0.6 | 1.80e5 / 4.86e3 | 7.2 % | 200 GB/s | 0.97 % | long_scoreboard 8.6, wait 1.5, selected 1.0 |

DRAM = `dram__bytes.sum.per_second` (in parentheses `dram__bytes_read`). In the attention kernel most DRAM traffic is
writes: the kernel's own output is 33.6 MB (P4K) / 8 KB (decode) per launch, so the writes are spill stores that leave the
L2 (P4K about 0.81 TB/s, decode about 145 GB/s), while K / V are read from DRAM at only 5.5–6.0 GB/s in decode (the 4×
re-read by the query heads hits L2). The tensor instructions are `hmma` (mma.sync); `gmma` (wgmma) is 0.00 % in every kernel.

Build-time resource usage (`cuobjdump -res-usage build/libqwen3_model.so`; it reports the Tile cubin, `docs/cutile/` does not
document a compiler flag for it):

| Kernel | REG | STACK (bytes / thread) | SHARED |
|---|---|---|---|
| `paged_attention_kernel<128>` | 255 | **6336** | 75424 |
| `attention_kernel<128>`, `kv_attention_kernel<128>` | 168 | 7000 | 80568 |
| `linear_kernel` (32 × 64 × 64) | 255 | 128 | 17408 |
| `gate_up_silu_kernel` | 255 | 32 | 25600 |
| `rmsnorm_kernel` | 255 | 0 | 3232 |
| `rope_kernel` | 108 | 56 | 0 |
| E1 `paged_attention_kernel<128>` (bf16 PV) | 255 | **0** | 66616 |
| E3 `paged_attention_kernel<128, 1>` (1-row tile) | 255 | **0** | 36216 |
| E4 `linear_kernel<1, 16>` | 220 | 0 | 5120 |
| E5 `linear_kernel` (128 × 128 × 64) | 242 | 0 | 99328 |
| E5 `gate_up_silu_kernel` (128 × 128 × 64) | 255 | 512 | 99368 |

nsys reports `localMemoryPerThread` 0 for every kernel; the per-thread stack above is where the spills go.

## 11.4 Single-change experiments

Each change alone on the current code (scratch copies). Kernel time from nsys (per forward), step time from the step log
of a server run of the same copy (`--workload-name sweep --only isl<n>-osl16`), and the worst error ratio
max |a − e| / (|e| + mean|e|) of the affected module tests (TOL unchanged).

API check (`docs/cutile/`): `ct::mma` accepts bf16 operands with a float accumulator (matrix_multiplication.md,
mma_compatible); tile dimensions must be powers of two (general_principles.md, tile-programming-in-cuda.md), so the smallest
query tile and LINEAR_BM are 1; reading a scalar from a pointer in tile code is already used (`block_table[...]`).
Every change compiled.

| Exp | Change | Kernel time (nsys, per forward) | Step time (step log) | Module tests (worst ratio; baseline) |
|---|---|---|---|---|
| E1 | `paged_attention_kernel`: `acc = ct::mma(ct::element_cast<bf16>(p), v_tile, acc * alpha)` instead of `acc * alpha + ct::matmul(p, element_cast<float>(v_tile))` | P4K attention 6029.3 → **51.0 ms (118×)**; D32K 1255.4 → **28.2 ms (44.5×)**; forward P4K 8541 → 2607, D32K 1362 → 137.7 | prefill P4K 8782 → **2626 ms**, P32K 418.0 → **28.07 s**; decode D4K 271 → 112.6, D32K 1364 → **137.4 ms** | paged 14 / 14, 5.588e-2 (5.455e-2), TOL 0.125 |
| E2 | causal skip: KV loop ends at block `positions[last query of the block] / 64` | P4K attention 6029.3 → 3105.1 ms (1.94×); P32K 378524 → 192624 ms (1.97×); forward P32K 217.6 s | prefill P4K 5645 ms, P32K 216.5 s; decode D32K 1387 ms (+1.7 %) | paged 14 / 14, 5.455e-2 (same) |
| E3 | decode query tile BR = 1 (q_len = 1 only; template parameter) | D32K attention 1255.4 → **35.7 ms (35×)**; forward 144.8 ms | decode D32K 144.1 ms (first step 159.8); prefill unchanged (P32K 405.7 s) | paged 14 / 14, 5.436e-2 (5.455e-2) |
| E4 | decode linear: m = 1 launches `linear_kernel<BM = 1, BN = 16>`, grid ×4 | D4K q 9.80 → 3.93, k 9.51 → 3.61, v 9.52 → 3.62, o 15.59 → 6.12, down 37.58 → 14.57 ms (2.5–2.6×); forward 267.1 → 218.0 | decode D4K 271 → 219.3 ms; prefill unchanged | mlp 16 / 16 2.166e-2; attention 15 / 15 8.343e-2 and 10 / 10 1.185e-1; paged 14 / 14 5.455e-2 (all equal to baseline) |
| E5 | LINEAR_BM = LINEAR_BN = 128, LINEAR_BK = 64 (also used by `gate_up_silu_kernel`) | P4K gate_up 951.5 → 421.0 (2.26×), down 841.0 → 207.3 (4.06×), o 328.3 → 89.0, q 227.2 → 72.4, k / v 62.0 → 17.5; forward 8541 → 7072 | prefill P4K 8782 → 6910 ms; decode D4K 271 → **307 ms (+13 %)** | equal to baseline (as E4) |

Lower-bound ratios in the experiments (µs per launch / bound):

| Kernel, case | Baseline | Experiment |
|---|---|---|
| attention P4K | 1205 | E1 10.2 (1417 µs); E2 621 |
| attention P32K | 1183 | E2 602 |
| attention D32K | 1247 | E1 **28** (783 µs, 686 GB/s with the 4× re-read); E3 35 (992 µs) |
| linear down_proj P4K | 113 | E5 28 |
| gate_up_silu P4K | 64 | E5 28 |
| linear down_proj D4K | 101 | E4 39 |
| linear k_proj D4K | 242 | E4 92 |

## 11.5 Conclusion

| # | Cause | Evidence | Share of prefill (P4K / P32K) | Share of decode (D4K / D32K) | Measured / LB before → in experiment | Verdict |
|---|---|---|---|---|---|---|
| C1 | `paged_attention_kernel` spills: the 64 × 128 fp32 PV accumulator, the 64 × 64 fp32 p tile and the V tile converted to fp32 for `ct::matmul` do not fit in 255 registers; 6336 B of stack per thread | STACK 6336 → 0 with E1 and E3; ncu P4K 228 GB local loads + 142 GB local stores per launch (1.32 TB/s DRAM, about 0.81 TB/s of it spill writes), 1.78e9 spill reads, long_scoreboard the top stall, tensor pipe 0.08 %; E1 118× (P4K), 44.5× (D32K); E3 (spill also gone, fp32 PV kept) 35× at D32K | 70.6 % / 93.8 % | 60.1 % / 92.2 % | P4K 1205 → 10.2; D32K 1247 → 28 | **defect** |
| C2 | prefill attention does not skip the KV blocks above the causal diagonal (2× the useful FLOPs) | E2 1.94× / 1.97× on the kernel, error unchanged | about half of attention: ~34 % / ~46 % | none (decode sees every key) | 1205 → 621 | expected cost of the current design (2×, under the 10× rule) |
| C3 | decode uses the 64-row prefill query tile with 1 valid row (64× the useful FLOPs) | E3 35× at D32K, but E3 also removes the spill (STACK 0); E1 keeps the 64-row tile and is faster (28.2 vs 35.7 ms), so once the spill is gone the wasted FLOPs are not what limits decode | none | not separable from C1 | — | expected cost of the current design (its effect is hidden behind C1) |
| C4 | prefill `linear_kernel` / `gate_up_silu_kernel`: 32 × 64 tiles at 255 registers spill (128 / 32 B stack), 2 CTAs of 4 warps per SM (12.5 % occupancy), `hmma` only, tensor pipe 1.3–2.4 % | ncu P4K: 4.8–12.4 GB local loads per launch, long_scoreboard top stall; E5 (128 × 128 tiles, STACK 0 for linear) 2.3–4.1× | 28.9 % / 6.1 % | — | down_proj 113 → 28; gate_up 64 → 28 | **defect** (113× before; still 28× after E5) |
| C5 | decode `linear_kernel` (m = 1): grid of 16–64 CTAs on 132 SMs (0.06–0.24 waves), each CTA streams its weights with a 32-row MMA of which 1 row is valid; 20–77 GB/s | ncu waves 0.06–0.24, DRAM 20–77 GB/s, achieved occupancy 6.2 %; E4 (4× the CTAs) 2.5–2.6× | — | 30.7 % / 6.0 % (q, k, v, o, down) | k_proj 242 → 92; down 101 → 39 | **defect** |
| C6 | decode `gate_up_silu_kernel` (152 CTAs, 0.58 waves) | 200 GB/s, 25× | — | 7.1 % / 1.4 % | 25 | expected cost of the current design (25×, but no experiment isolated it) |
| C7 | decode attention parallelism: 32 CTAs (one per q head, 0.24 waves) each reading its kv head's whole KV; each KV byte is read by 4 query heads | ncu grid 32, 0.24 waves; after E1 still 28× from the KV-once bound at 686 GB/s with the 4× re-read | — | after C1: the remaining 28× of D32K attention | 1247 → 28 (E1) | not tested: removing it needs split-KV (Pending decision P3) or a GQA-grouped query tile |

**"fp32 PV + register spill": confirmed.** The kernel's build reports 6336 bytes of stack per thread; ncu measures
228 GB of local loads and 142 GB of local stores per P4K launch (52× the 4.36 GB of K / V the kernel reads with its
re-reads), with long-scoreboard stalls dominating and the tensor pipe idle. Computing PV on bf16 operands with the fp32 accumulator
(E1) removes the stack entirely and makes the kernel 118× faster in prefill and 44.5× in decode, with the module test's
worst ratio moving from 5.455e-2 to 5.588e-2 (TOL 0.125). E3 removes the spill the other way (a 1-row tile with the fp32
PV kept) and gains almost as much in decode, which shows that the spill, not the fp32 arithmetic, is the cost.

**What remains unexplained**

- After E1 the prefill attention is still 10.2× from its compute bound and decode attention 28× from its memory bound;
  the ncu counters of the E1 kernel (tensor pipe use, occupancy, local traffic) were not measured. Needed: ncu of E1 on P4K
  and D32K.
- The linear kernels after E5 are still 28× from the bound in prefill and 39–92× after E4 in decode; the tensor
  instructions are `hmma`, never `gmma` (wgmma) or TMA. Needed: ncu of E4 / E5, and whether the Tile compiler can emit
  wgmma / TMA here (`allow_tma` and other hints in `docs/cutile/official/api-reference/optimization_hints.md`).
- E5 makes decode 13 % slower (128-row tiles for m = 1); the prefill and decode tile choices interact.
- 2.7–3.5 % between the nsys forward and the step log in prefill (first-request costs in P4K; P32K not explained).

**What must be fixed to reach 10× of vLLM at 131072 tokens** (vLLM: TTFT 10.6 s, ITL 7.97 ms; so ≤ 106 s and ≤ 80 ms).
Estimates from the measured shares, assuming the linear time grows as n and the attention as n²:

- TTFT: with C1 fixed (E1), P32K is 28.07 s, of which about 25.0 s are the non-attention kernels (base P32K nsys) and about
  3.1 s attention; at 131072 that is about 100 s + 49 s ≈ 149 s. Fixing C1 **and** C4 (E5's 2.3–4.1× on the linear
  kernels, measured at P4K and assumed to hold at longer prompts) gives roughly 35 s + 49 s ≈ 84 s, inside 10×; C2 would
  halve the attention part.
- ITL: the non-attention part of a decode step is 106.6 ms, already above 80 ms, so C5 must be fixed (E4: 57 ms); the
  attention after C1 grows from 28.2 ms at 32K to about 113 ms at 128K, so C7 must also be fixed beyond C1.
- So: **C1, C4, C5 and C7** must be fixed; C7 depends on Pending decision P3 (split-KV) or on a GQA-grouped decode tile.

## How the numbers were produced

Scratch files (not committed), in a copy of `final/` at `a444dc5` (and one copy per experiment):

- `tests/prof_forward.py <lib> <model> <cases> [--no-warmup]`: loads Qwen3-4B as the server does (`checkpoint_dir`,
  `safetensors.load_file(device="cuda")`, `model_lib.kv_pool(args, 520, 64)`), warms up with a 64-token prefill and one decode
  step, then runs one `model_lib.forward_paged` per case inside an NVTX range named after the case: P<n> = prefill of n random
  token ids at positions 0..n−1; D<n> = one token at position n with seq_len n + 1 (block table 0..blocks−1; the pool content
  does not change the work).
- `tests/prof_nsys.py <sqlite>`: kernels inside each NVTX range from `CUPTI_ACTIVITY_KIND_KERNEL`, labelled by launch order
  (embedding; per layer input_layernorm, q/k/v_proj, q_norm, k_norm, rope q/k, paged_store k/v, paged_attention, o_proj, add,
  post_attention_layernorm, gate_up_silu, down_proj, add; last_token, final norm, lm_head); totals, shares and gaps.
- `modal_jobs/modal_prof.py`: Modal H200, image `modal_common.image`; compiles `modules/qwen3_model.cu` with the project's nvcc
  command, then runs one of the commands below.
- `runner.py` in the copies also prints the worst ratio (the comparison and TOL are unchanged).

Commands (from the copy's root; `<lib>` = `build/libqwen3_model.so`):

```
modal run -m modal_jobs.modal_prof --tool nsys --cases P4096,D4096,D32768
modal run -m modal_jobs.modal_prof --tool nsys --cases P32768
# in the container:
nsys profile -t cuda,nvtx -o build/prof --force-overwrite true python -m tests.prof_forward <lib> Qwen/Qwen3-4B <cases>
nsys export --type sqlite --force-overwrite true -o build/prof.sqlite build/prof.nsys-rep
python -m tests.prof_nsys build/prof.sqlite

modal run -m modal_jobs.modal_prof --tool ncu --cases P4096 --no-warmup \
    --ncu-args '--clock-control none -k "regex:paged_attention|linear_kernel|gate_up" --launch-count 7'   # also D4096, D32768
# in the container:
ncu --target-processes all --clock-control none -k "regex:paged_attention|linear_kernel|gate_up" --launch-count 7 \
    --set full --import-source no -o build/ncu -f python -m tests.prof_forward <lib> Qwen/Qwen3-4B <case> --no-warmup
ncu --import build/ncu.ncu-repz --page raw --csv

modal run -m modal_jobs.modal_prof --tool resusage          # cuobjdump -res-usage <lib>
modal run -m modal_jobs.modal_prof --tool test --module paged_attention   # also mlp, attention

# step log of an experiment copy:
modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-4B --mode full --log-steps --workload-name sweep \
    --only isl4096-osl16 --max-batch-size 1 --num-kv-blocks 2100     # also isl32768-osl16
```

The first ncu attempt without `--clock-control none` stopped at the first kernel with
`==ERROR== Failed to lock GPU clock frequencies! Try locking the clocks externally (e.g. using 'nvidia-smi --lock-gpu-clocks=tdp,tdp') or profile without fixed frequencies (see '--clock-control').`
