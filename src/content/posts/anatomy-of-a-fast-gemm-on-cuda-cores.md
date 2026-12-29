---
author: Sathvik Swaminathan
pubDatetime: 2026-10-20T05:00:00Z
title: Anatomy of a Fast GEMM on CUDA Cores
featured: true
draft: true
tags:
  - gpu
  - performance
  - memory-hierarchy
  - gemm
description: GPUs are equipped with a tremendous amount of compute and a tiered memory architecture. How data is placed and accessed across these tiers determines how much of that compute is actually used.
---

Matrix multiplication, the workload that dominates GPU time in deep learning, runs far slower than the hardware allows when written the straightforward way. The GPU doesn't lack compute; its cores sit idle, waiting for data to arrive.

GPUs have a tiered memory hierarchy, with each level slower than the one before it: the register file, shared memory (SMEM)/L1 cache, L2 cache, and global memory (GMEM, i.e. DRAM). The compute cores stall if data is fetched from the slower tiers too often, or if memory requests are slowed by inefficient access patterns such as shared-memory bank conflicts or uncoalesced global loads. The fix is to organize data across these tiers so that anything loaded into a faster tier is reused as many times as possible before it is evicted, and to arrange accesses so that they are conflict-free. That way, the compute cores are fed from the fastest tier with as few memory stalls as possible.

This post walks through these optimization techniques and the reasoning behind choosing tile sizes for the NVIDIA Tesla T4.

> **Note:** Tensor cores are out of scope here; the focus is entirely on kernels built on CUDA cores.

Throughout this post, we consider an FP32 matrix multiply `C = A × B`, where `A` is `M×K`, `B` is `K×N`, and `C` is `M×N`, with `M = N = K = 4096`.

One thing to settle before any of the arithmetic. The T4 is a passively cooled 70 W card, and GPU Boost moves its SM clock around to stay inside that envelope: dense kernels settle near `930 MHz` while lighter ones boost much higher. A throughput number that depends on which clock the card happened to pick is not a number you can reason with, so every kernel in the [Kernel Evaluation](#kernel-evaluation) section is benchmarked with the clock locked at **`900 MHz`**. To keep the paper analysis and the measurements on the same footing, every figure in this post is computed at `900 MHz` too.

At that clock, the peak FP32 throughput is

```text
40 SMs x 64 FP32 lanes per SM x 2 FLOPs per FMA x 0.9 GHz
= 2,560 lanes x 2 x 0.9 x 10⁹
= 4.608 x 10¹² FLOPs/sec
```

Here are the numbers that we will keep coming back to:

|                                          | T4                                 |
| ---------------------------------------- | ---------------------------------- |
| Architecture                             | Turing (`sm_75`)                   |
| SMs                                      | 40                                 |
| FP32 CUDA cores per SMSP                 | 16                                 |
| FP32 FMAs per SM per cycle               | 64                                 |
| Documented boost clock                   | 1.59 GHz                           |
| **Clock used throughout this post**      | **0.90 GHz**                       |
| Peak FP32 throughput at 0.90 GHz         | 4.608 TFLOPs/sec                   |
| DRAM                                     | 16 GB GDDR6                        |
| DRAM bandwidth                           | 320 GB/sec peak, ~220 GB/sec achieved |
| L2 cache                                 | 4 MB                               |
| Registers per SM                         | 65,536                             |
| Max shared memory per SM                 | 64 KB                              |
| Shared memory banks                      | 32, 4 bytes wide                   |
| Load/store units per SM                  | 16                                 |
| Shared memory bandwidth per SM           | ~64 bytes/cycle                    |
| Shared memory load latency, no conflicts | 19 cycles                          |
| L2 hit latency                           | ~188 cycles                        |
| L2 miss latency, TLB hit                 | ~296 cycles                        |
| Max threads per SM                       | 1024                               |

> **Sources:** NVIDIA's [Turing architecture whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf) and [T4 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf) for the documented specs; Jia, Maggioni, Smith and Scarpazza, [_Dissecting the NVidia Turing T4 GPU via Microbenchmarking_](https://arxiv.org/abs/1903.07486) (2019), Tables 3.1 and 3.4, for the measured ones.

## Table of contents

## Where the FLOPs come from

Every SM is divided into 4 subpartitions, known as SMSPs. Each SMSP has a warp scheduler that can issue one warp-wide instruction per cycle. A warp is a group of 32 threads, and each thread's position within its warp is called its lane (`0–31`). Each SMSP also has its own CUDA cores: 16 FP32 cores per SMSP on the T4.

The number of cores per SMSP decides how long a warp occupies them. A warp-wide FMA is 32 FMAs, one per lane. The T4's 16 cores need two cycles to retire it, so its scheduler can only issue an FP32 FMA every other cycle, and has to fill the gap with other work, or with another warp.

Each FP32 CUDA core executes the FMA (fused multiply-add) instruction:

```text
c = a * b + c
```

Each FMA counts as `2 FLOPs`: one multiplication and one addition. The cores are pipelined, so each one can complete one FMA, or `2 FLOPs`, every cycle.

Each SMSP therefore peaks at `2 FLOPs × 16 = 32 FLOPs` per cycle, and the whole SM at `4 × 32 FLOPs = 128 FLOPs`, or `64 FMAs`, per cycle.

## Arithmetic Intensity of Matrix Multiplication

In the FMA operation `c = a * b + c`, the accumulator `c` is already present in the register file. The threads only need to load their `a` and `b` values into the register file to execute the FMA.

Arithmetic intensity (AI) is the ratio of computation performed to data moved from memory.

$$
\text{Arithmetic Intensity} = \frac{\text{Number of arithmetic operations}}{\text{Bytes transferred from memory}}
$$

For a single FMA, the AI is `2 FLOPs / 8 bytes` = `0.25 FLOPs per byte`, or 2 loads per FMA. A higher AI helps keep the cores busy for longer.

Now, let's compute the AI for matrix multiplication. There are two ways of computing `C = A × B`:

### Inner Product

$$
C_{rc} = \sum_{k=0}^{K-1} A_{rk} B_{kc}
\qquad (0 \le r < M,\; 0 \le c < N)
$$

Computing each output of `C` requires `K` multiplies and `K` adds, resulting in `K` FMAs. So the whole GEMM requires `M × N × K` FMAs, or `2MNK` FLOPs.

To compute each output, the algorithm walks along the `k` axis of both `A` and `B`, loading `K` values of `A` and `K` values of `B`. Computing the next output requires loading the next set of `A` and `B` values. Therefore, for `K` FMAs, the algorithm loads `2K` FP32 values, resulting in an AI of `0.5` FMAs per load.

```c
__global__ void sgemm_naive_inner_product(int M, int N, int K,
                                          float* A, float* B, float* C)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += A[row * K + k] * B[k * N + col];

    C[row * N + col] = acc;
}
```

### Outer Product

$$
C = \sum_{k=0}^{K-1} A_{:,k} \, B_{k,:}
\qquad (A_{:,k} \in \mathbb{R}^{M},\; B_{k,:} \in \mathbb{R}^{N})
$$

Here we swap the order of traversal and compute a partial product for all the output elements of `C` in steps of `k`. In every `k` step, the `k`-th column of `A` and the `k`-th row of `B` are fetched to compute a partial product for all the output elements. After `K` steps, all the output elements are fully computed.

Therefore, for `M × N` partial products, this algorithm performs `M × N` FMAs while loading only `M` values of `A` and `N` values of `B`. This results in an AI of

$$
\frac{MN}{M+N}
$$

`M + N` needs to fit within the register budget. Under the constraint that `M + N` is a constant, this expression is maximized when `M = N`, resulting in an AI of `0.5 × M` FMAs for every load. This is why square tiles are typically chosen: they have a higher AI.

![Inner product loads a row of A and a column of B to produce one output element, while the outer product loads a column of A and a row of B to update every output element of C](./inner-vs-outer-product.png)

Since both `M` and `N` are typically large, the outer product has a far higher AI than the inner product due to higher data reuse.

## Register Tiling

How much AI does it take to saturate the CUDA cores?

As we will see later, CUDA threads load data from GMEM into SMEM, so every load into the register file is served by shared memory.

An SM sustains a peak throughput of `64` FMAs per cycle, and each FMA needs `2` FP32 operands. For a lane to issue an FMA, its operands must already be sitting in registers. But the T4 has only `16` load/store units per SM, `4` per SMSP, so its shared-memory pipe delivers only about `64 bytes` (`16` FP32 values) per cycle into the register file. If every FMA used unique operands, the SM would need `64 × 2 = 128` FP32 values every cycle. Those `16` loaded values must therefore be shared across all `64` FMAs, which pins the required arithmetic intensity at `64 FMAs / 16 loads = 4 FMAs` per load.

Note that this ratio is a property of the hardware per *cycle*, so lowering the clock to `900 MHz` does not move it. The FMA pipe and the shared-memory pipe slow down together.

![On the T4 an SM has 64 FP32 lanes and the shared-memory pipe hands over 16 values per cycle. Without reuse those 16 values feed only 8 FMAs and 56 of the 64 lanes sit idle, 12.5% of peak; at 4 FMAs per loaded value every lane stays busy](./required-arithmetic-intensity.png)

Now compare this against the outer product. A single `k` step needs `M` values of `A` and `N` values of `B` in the registers. Since `M` and `N` are both far too large to fit in the register file, every CUDA thread instead computes a small `m×n` tile of the output matrix and loads only `m + n` values. Assuming `m = n`, each thread computes an `m×m` output tile from `2m` loaded values, resulting in an AI of `m² / 2m = m/2`.

Therefore, for the outer product to sustain the SM's peak throughput,

`m / 2 = 4` → `m = 8`.

This means every thread must load at least `8` values of `A` and `8` values of `B` into its registers and compute an `8×8` output tile. The register budget for this is `2m = 16` registers for the inputs plus `m² = 64` registers for the accumulators, `80` registers per thread in total. This is well under the T4's limit of 255 registers per thread.

Every thread is now responsible for computing an `8×8` tile of the output matrix. This is referred to as a **thread tile (TM, TN)** (or a lane tile), and this technique is referred to as **register tiling**.

Here is what the kernel looks like from a single thread's perspective:

```c
for k:
    load a[0..7], b[0..7]
    64 FFMAs using a, b
```

![Arithmetic intensity grows as m over 2 with the thread tile size, crossing the required intensity of 4 at m equals 8, where a thread loads 8 values of A and 8 values of B to compute an 8 by 8 tile of 64 accumulators](./thread-tile-8x8.png)

> Here, we assumed that `M + N` is a constant. However, with `M = N = 8`, a thread uses far fewer registers than its budget allows. Choosing a bigger tile size within the register budget can also improve the issue-slot efficiency, which we will see in the [Reducing Overhead Slots](#reducing-overhead-slots) section.

## Issue Slot Efficiency

The previous section went over how to load data into registers to hit an SM's peak compute throughput. That only matters, however, if the warp scheduler actually has an FMA to issue whenever the FMA pipe is free; if it does not, register tiling does not help. There are two reasons an FMA may not be issued in a given issue slot:

| Issue slot    | What happens in that cycle                        | Example causes                                                      |
| ------------- | ------------------------------------------------- | ------------------------------------------------------------------- |
| Overhead slot | Something issued, but it wasn't an FFMA           | `LDS`, address math, loop branch, `__syncthreads`                   |
| Idle slot     | Nothing issued: every warp on the SMSP is stalled | Waiting for a load to return, shared-memory pipe congested, barrier |

It is therefore useful to quantify the fraction of FMA issue opportunities that actually carry an FMA, since that is the metric we want to maximize:

```text
issue-slot efficiency η = FFMAs issued / FFMAs that could have been issued
```

On the T4, an FFMA can only be issued every other cycle, so the most a scheduler can issue in `N` cycles is `N / 2`. Normalizing against that, `100%` means the FMA pipe is never left waiting.

This has an important consequence on the T4. The scheduler has a free issue slot every other cycle while the FMA pipe is still busy with the previous warp-wide FFMA. Overhead instructions such as `LDS`, branches, and integer address math (Turing has separate INT32 cores for this) can be issued in those free slots without taking anything away from the FMAs.

Overhead slots cannot be eliminated entirely: every thread still has to load its operands, compute addresses, advance the loop, and synchronize with its peers. Their cost can only be amortized by doing more compute per overhead instruction, which is exactly what a larger thread tile gives us.

### Eliminating Idle Slots

Idle slots, on the other hand, can be reduced by writing better kernel code.

Consider the code from the previous section:

```c
for k:
    load a[0..7], b[0..7]        // must come out of shared memory
    64 FFMAs using a, b          // must wait for the loads
```

How many load instructions that is depends on how the `8` values of `A` and the `8` values of `B` are laid out in shared memory. If they are contiguous, a thread can pull `4` of them at a time with a 16-byte vector load (`LDS.128`), so each set costs two instructions and the step costs `4` loads in total. If they are scattered, each value needs its own scalar `LDS.32` and the step costs `16`. Both move exactly the same `64 bytes` into the register file; what changes is how many issue slots are spent moving them, and how long the first FFMA has to wait. The next two sections are about arranging shared memory so that the vectorized form is available, so we will assume it here.

On the T4, a shared-memory load takes `19` cycles when there are no bank conflicts. Tracing one `k` step through the scheduler:

```text
cycle   0-3   : issue 4 LDS.128                       (4 overhead slots)
cycle   4-20  : nothing to issue: the first FFMA needs
                a0 and b0, and b[0..3] (issued at cycle 2)
                comes back at ~21                     (~17 idle slots)
cycle  21-148 : 64 FFMAs, one every other cycle       (128 cycles of FMA work)
-------------------------------------------------------------
~149 cycles for 64 FFMAs (128 at peak)  ->  η ≈ 86%
```

Had the same operands come in one float at a time, the `16` scalar loads would have pushed the first FFMA out to cycle `~27` and the whole step to `~155` cycles, for `η ≈ 83%`. The CUDA cores are idle during these idle slots, waiting for the data to be loaded.

> This trace follows a single warp, which is the worst case. With `4` warps per SMSP, the other three fill most of these idle slots, which is why they matter most when occupancy is low. `nvcc` also hoists the loads for step `k+1` above the FFMAs of step `k` when the `k` loop is fully unrolled, which closes the gap entirely, at the cost of a second set of operand registers. That trade is the subject of the next section.

### Reducing Overhead Slots

Why stop at a thread tile size of 8×8? An `m×n` tile needs at least `m·n + 2(m + n)` registers: `m·n` accumulators, plus two sets of `m + n` operands, because the compiler hoists step `k+1`'s loads above step `k`'s FFMAs once it unrolls the loop. On top of that come ~20–30 registers for addresses, loop counters and indices, and the hardware limit is 255 registers per thread. An 8×16 tile would need 176 registers before this overhead, still under the limit. A bigger tile has a higher arithmetic intensity, meaning we perform more FMAs per load instruction.

With vectorized loads, an `m×n` tile costs `m/4 + n/4` `LDS.128`s per `k` step for `m·n` FFMAs. On the T4 those loads fit in the free issue slots between the FFMAs, as long as there are fewer of them than there are FFMAs, and every tile below clears that by a wide margin. So the issue-slot ceiling is 100% for all of them, and what separates them is the register bill and the demand they place on shared memory.

| Tile  | FFMAs / k | `LDS.128` / k | FMAs per loaded float | Registers (acc + 2× operands) |
| ----- | --------- | ------------- | --------------------- | ----------------------------- |
| 4×4   | 16        | 2             | 2.0 ✗                 | 16 + 16 = 32                  |
| 8×8   | 64        | 4             | 4.0                   | 64 + 32 = 96                  |
| 8×16  | 128       | 6             | 5.3                   | 128 + 48 = 176                |
| 16×16 | 256       | 8             | 8.0                   | 256 + 64 = 320 > 255 ✗        |

So why not just use `4×4`? Because the issue slots are not the only constraint. As we saw in register tiling, the T4's shared memory can only keep up with the FMAs if every loaded value feeds at least `4` FMAs. A `4×4` tile only gives `2`, so the cores would wait on shared memory half the time. An `8×8` tile gives exactly `4`, which keeps the shared-memory pipe fully busy with no slack. An `8×16` tile gives `5.3` FMAs per load, leaving about 25% of the shared-memory bandwidth free for bank conflicts and for the stores that stage data into shared memory.

![Two panels. Registers per thread grow with the tile area, from 32 at 4 by 4 to 96 at 8 by 8 to 176 at 8 by 16 to 320 at 16 by 16, which overshoots the 255-register limit and spills to local memory. The issue-slot efficiency ceiling is 100% for every tile, because a k step costs only m over 4 plus n over 4 vector loads and those slip into the free slots between the FFMAs; what rules out 4 by 4 is shared memory, which gives only 2 FMAs per loaded float against the 4 required](./tile-size-tradeoff.png)

Moving from an 8×8 tile to an 8×16 tile buys some shared-memory headroom, but nothing in terms of issue slots, and costs 80 more registers per thread. A 16×16 tile doesn't fit at all: 320 registers is over the limit, so the compiler would spill registers into local memory, which is per-thread storage that lives in global memory. Every access to a spilled value then needs an extra instruction:

- `STL` (store local) when the value is evicted
- `LDL` (load local) when it is needed again

These instructions add overhead slots, and waiting for the `LDL`s to return adds idle slots. That's the very problem we are trying to avoid, so choosing 16×16 would be counterproductive.

To see why 8×16 might also be problematic, let's assume a thread block (CTA) computes a 128×128 block of the 4096×4096 output matrix (we will justify this choice in the [Block Tiling](#block-tiling) section). The number of threads needed per block is:

threads per CTA = outputs per CTA / outputs per thread

For an 8×8 tile that is 16,384 / 64 = 256 threads, and for an 8×16 tile it is 16,384 / 128 = 128 threads. Including the bookkeeping registers, an 8×8 tile needs about 128 registers per thread and an 8×16 tile about 200. The T4 has 65,536 registers per SM:

| Configuration     | Threads/CTA | Regs/thread | Regs/CTA | CTAs per SM (65,536 regs) | Warps/SM | Warps/SMSP |
| ----------------- | ----------- | ----------- | -------- | ------------------------- | -------- | ---------- |
| 8×8, CTA 128×128  | 256         | ~128        | 32,768   | 2                         | 16       | 4          |
| 8×16, CTA 128×128 | 128         | ~200        | 25,600   | 2                         | 8        | 2          |

> Every register count here is an estimate: the accumulators and operands are forced by the tile shape, but `ptxas` owns the bookkeeping and can land either side of it. That matters because `8×8` sits at exactly the budget for `2` CTAs per SM, so a handful of extra registers costs the second CTA — as the kernel evaluation measures.

The T4 can hold at most 1024 threads (32 warps) per SM, but neither configuration comes close to that limit. The register file runs out first.

While 8×16 adds shared-memory headroom, it does so at the cost of halving the occupancy. Each SMSP's warp scheduler would only have 2 warps to choose from. If a warp stalls, for example on a global load or at a barrier, the scheduler is more likely to have no other work to pick up, and the idle slots go up.

![With 4 warps per SMSP a stalled warp is always covered by another one, so every issue slot is filled; with only 2 warps per SMSP the same stall pattern leaves cycles where both warps are stalled and the issue slot goes idle](./warps-per-smsp.png)

So there are clear trade-offs in choosing the tile size. 8×8 is not a rule, and libraries often autotune tile sizes for each GPU and problem shape. For the rest of this blog, we will assume a thread tile size of 8×8.

## Warp Tiling

The loads we have seen so far are issued as warp-wide instructions by the whole warp to shared memory. Each one carries the addresses requested by all 32 threads, each of which is loading data for its own `8×8` tile. The effective bandwidth with which SMEM delivers this data to the warp depends on which tiles the 32 threads are computing. If they are grouped such that the load leads to a lot of bank conflicts, that again leads to idle slots, as the loads for step `k+1` can take longer than the compute in step `k`. This is what warp tiling addresses.

### Choosing the Lane Grid

Every one of the 32 threads in a warp computes a `TM × TN` = 8×8 thread tile of the output. A warp therefore computes 32 such thread tiles. How these 32 tiles are arranged within the output matrix determines which addresses are grouped into a warp's load instruction. This, in turn, determines whether the instruction is serviced by shared memory with bank conflicts, whether it can take advantage of broadcasts, and so on.

If bank conflicts occur, the load takes longer to deliver all the required data, resulting in idle slots. On the other hand, if there are no bank conflicts and the data is shared across threads such that it can be broadcast, the load delivers the data much more efficiently and its latency can often be overlapped with compute. The T4 has 32 shared-memory banks, each 4 bytes wide.

Therefore, the placement of these 32 thread tiles within a warp is critical for minimizing idle slots and increasing issue-slot efficiency.

Now, assume the thread block (CTA) containing this warp computes a `BM × BN` = 128×128 output tile (more details in the block tiling section). At 8×8 (`TM × TN`) per thread, the CTA needs `(BM · BN) / (TM · TN) = 16,384 / 64 = 256` threads, or 8 warps.

Within a warp, the 32 lanes can be laid out as any `LM × LN` grid with `LM · LN = 32`, which makes the warp responsible for a **warp tile** of `WM = TM · LM` rows by `WN = TN · LN` columns. Each (row, column) position in the `LM × LN` lane grid refers to the `TM × TN` (8×8) thread tile owned by a single lane.

Below are the different possible arrangements of `LM × LN`:

| Lane grid `LM × LN` | Warp tile `WM × WN` | Unique `A` (= `WM`) | Unique `B` (= `WN`) | Total unique floats (Unique `A` + Unique `B`) | FMAs per float |
| ------------------- | ------------------- | ------------------- | ------------------- | --------------------------------------------- | -------------- |
| 1×32                | 8×256               | 8                   | 256                 | 264                                           | 7.8 ✗          |
| 2×16                | 16×128              | 16                  | 128                 | 144                                           | 14.2           |
| 4×8                 | 32×64               | 32                  | 64                  | **96**                                        | **21.3**       |
| 8×4                 | 64×32               | 64                  | 32                  | **96**                                        | **21.3**       |
| 16×2                | 128×16              | 128                 | 16                  | 144                                           | 14.2           |
| 32×1                | 256×8               | 256                 | 8                   | 264                                           | 7.8 ✗          |

The `1×32` and `32×1` lane grids are not possible because the warp tile would be 8×256 or 256×8, and its 256-wide dimension exceeds the 128×128 CTA tile (`WN > BN` or `WM > BM`).

![The six lane grids drawn against the 128 by 128 CTA tile. Every arrangement issues the same 512 operand requests per k step, but the warp tile it implies changes how many of those addresses are distinct: 1 by 32 and 32 by 1 need a 256-wide warp tile and do not fit in the CTA at all, 2 by 16 and 16 by 2 pull 144 distinct floats, and the squarest feasible grids, 4 by 8 and 8 by 4, pull only 96](./warp-shape.png)

Among the remaining grids, `4×8` and `8×4` result in the fewest unique floats, allowing data to be broadcast while serving an `LDS` request from shared memory. Both also divide the CTA evenly: a 32×64 warp tile gives a 4×2 arrangement of the 8 warps, and a 64×32 warp tile gives a 2×4 arrangement.

The warp tile is the union of all 32 thread tiles assigned to a warp. Its dimensions are therefore:

```
(WM, WN) = (TM · LM, TN · LN)
```

Fewer unique floats is necessary but not sufficient. It sets how much data a warp needs per `k` step, but whether those floats can be read without bank conflicts depends on where each lane's 8 rows and 8 columns sit in shared memory. Note that a bank conflict can only occur between lanes of the _same_ instruction: a load reads either from the `A` tile or from the `B` tile, never both, so an `A` value and a `B` value in the same bank never conflict with each other.

### Laying Out a Lane's Eight Values

A vectorized load adds a constraint of its own. An `LDS.128` asks for `16 bytes` per lane, and a wavefront moves at most `128 bytes`, so shared memory serves the instruction in phases of 8 lanes, and the banks that matter are the ones touched within a phase.

With the `4×8` grid and contiguous thread tiles (lane `(lm, ln)` owns rows `8·lm … 8·lm + 7` and columns `8·ln … 8·ln + 7`), a lane's 8 columns of `B` arrive as two `LDS.128`s, at offsets `8·ln` and `8·ln + 4`. A phase covers `ln = 0 … 7`, so the first load touches word offsets 0, 8, 16, …, 56 and the second touches 4, 12, 20, …, 60. Those offsets span 64 floats, which wraps the 32 banks twice, so offsets 0 and 32 fall in the same bank, as do 8 and 40, and so on. Each request uses only 4 of the 32 banks and hits each of them twice: a 2-way bank conflict on every load of `B`.

The fix does not touch the 96 unique floats at all; it changes which 8 columns a lane owns. Instead of one contiguous run of 8, give each lane two 4-wide groups half a warp tile apart, at `4·ln` and `4·ln + WN/2`:

```c
const int n0 = warp_n * WN + lane_n * 4;
const int n1 = n0 + WN / 2;
```

Each `LDS.128` now walks offsets `4·ln` for `ln = 0 … 7`, which is `32` consecutive floats across the phase, spanning all `32` banks exactly once. The same split applies to `A` whenever the lane grid makes a warp read more rows of `A` than columns of `B`. The only thing it costs is the epilogue: a thread's 8 outputs are no longer 8 contiguous columns of `C`, so the accumulators have to be written back to the two column groups the thread actually owns.

> This is the documented half of the story. The kernel evaluation runs into an undocumented one: for _vectorized_ shared-memory loads the hardware appears to broadcast only within small groups of lanes rather than across the whole warp, which changes the lane grid chosen here.

Until now, we have assumed that the data required by the FMAs is already available in shared memory. In the next section we will see how it gets there.

> Every tiling level lowers the bandwidth demand on the memory level below it by reusing each fetched value across more FMAs. Register tiling and warp tiling both protect shared-memory bandwidth, from two sides: register tiling reduces how many values each thread requests per FMA, while warp tiling arranges the lanes so that serving those requests costs fewer wavefronts (via broadcast and conflict-free access). Next, we will look at block tiling, which reuses each global-memory load across the whole CTA through shared memory, cutting L2/DRAM traffic.

## Block Tiling

All the warps in an SM load their inputs from shared memory. At each `k` step, a single warp loads `WM` entries of the `k`-th column of `A` and `WN` entries of the `k`-th row of `B`. That is `WM + WN` floats per warp loaded from shared memory, and the SM hosts more than a single warp to hide latency. These values need to be staged into shared memory from global memory by the CTA before its warps can access them.

### Block Tile Dimension

Let's say a CTA is responsible for computing a `BM × BN` tile of the output matrix `C`. This means that at each `k` step, the CTA loads `BM` entries of column `k` of `A` and `BN` entries of row `k` of `B` from global memory into shared memory.

All the threads in this CTA then perform the outer product, loading `BM + BN` floats and computing `BM · BN` FMAs. Since every FMA is `2 FLOPs` and every float is `4 bytes`, this results in an AI of

$$
\text{AI} = \frac{2 \cdot BM \cdot BN}{4 \cdot (BM + BN)} = \frac{BM \cdot BN}{2 \cdot (BM + BN)} \ \text{FLOPs per byte}
$$

Since shared memory is limited, `BM + BN` has to stay within a budget. Under this constraint, the AI is maximized when `BM = BN = B`, resulting in an AI of `B / 4` FLOPs per byte.

The threads in a CTA can also choose to load `BM` entries of `A` and `BN` entries of `B` across multiple `k` steps at once, say `BK` of them. This does not affect the AI, since the FLOPs performed would be `BK` times higher and the floats loaded would also be `BK` times higher, canceling out in the AI equation. What it does achieve is fewer trips to GMEM, at the cost of a higher shared memory footprint. SMEM per CTA is then `BK · (BM + BN) · 4` bytes, and double that with double buffering.

#### Lower Limit for B

The lower limit for `B` is set by the condition that GMEM does not become the bottleneck. To be conservative, we assume that L2 does not help, and every byte loaded by a CTA comes from DRAM.

At the locked clock of `0.90 GHz`, with 40 SMs each performing `128 FLOPs` per cycle, the peak throughput is `40 × 128 × 0.9 GHz = 4.608 TFLOPs/sec`.

The other half of the ratio is the DRAM bandwidth, and here the datasheet number is the wrong one to use. `320 GB/sec` is the pin rate; the bandwidth a streaming kernel actually gets on a T4 is about `220 GB/sec`, which is what Jia et al. measure. Sizing a tile against the pin rate would set the bar too low and let a tile through that is DRAM-bound in practice, so we use the achieved figure.

To prevent DRAM transfers from being the bottleneck, we therefore need a minimum AI of

$$
\frac{4.608 \ \text{TFLOPs/sec}}{0.22 \ \text{TB/sec}} \approx 21 \ \text{FLOPs per byte}
$$

$$
\implies \frac{B}{4} \geq 21 \implies B \geq 84
$$

> The choice of bandwidth matters more than it looks. Against the `320 GB/sec` pin rate the target would be `14.4 FLOPs per byte` and `B ≥ 58`, which lets a `64×64` tile through at `16 FLOPs per byte`. Against the `220 GB/sec` the card actually delivers, `64×64` misses. We will check the achieved DRAM throughput in Nsight once we run the kernels and see which bar was the right one.

For a square block tile, `B` must therefore be at least `84`.

#### Upper Limit for B

Big tile sizes require more threads, and every thread requires registers for its accumulators, inputs and other bookkeeping.

As we saw earlier, a thread with an `8×8` thread tile requires about `128` registers and produces `64` outputs. A CTA with a `B×B` block tile produces `B²` outputs. Therefore,

$$
\text{threads per CTA} = \frac{B^2}{64}
$$

$$
\text{registers per CTA} = \frac{B^2}{64} \times 128 = 2B^2
$$

The T4 has `65,536` registers per SM, and the whole CTA must fit on a single SM. Therefore,

$$
2B^2 \leq 65{,}536 \implies B \leq \sqrt{32{,}768} \approx 181
$$

So for square block tiles, the final inequality becomes

$$
84 \leq B \leq 181
$$

`B` also needs to divide evenly into warp tiles of `32×64`, and powers of two keep the index math to shifts and masks. The only power of two in that range is `128`.

#### Candidates

Here is how the different block tile sizes compare against the `21 FLOPs per byte` target:

| CTA tile    | FLOPs/byte |    vs. 21 | Verdict                                       |
| ----------- | ---------: | --------: | --------------------------------------------- |
| 32×32       |        8.0 |     0.38× | DRAM-bound                                    |
| 64×64       |       16.0 |     0.76× | DRAM-bound without L2 help                    |
| 64×128      |       21.3 |     1.02× | clears it on paper, with no margin at all     |
| 96×128      |       27.4 |     1.30× | clears the target; awkward warp decomposition |
| **128×128** |   **32.0** | **1.52×** | **clears it, with headroom**                  |
| 256×128     |       42.7 |     2.03× | more margin, at a price (only 1 CTA per SM)   |
| 256×256     |       64.0 |     3.05× | cannot launch (exceeds the register file)     |

Notice that `64×128` lands at `1.02×`. It satisfies the inequality and nothing else: any L2 miss pattern worse than the model, or any clock above `900 MHz`, puts it straight back under.

`96×128` clears the target comfortably, so it is worth saying what is awkward about it. Not the warp layout: `192` threads is `6` warps, which tile the CTA as a `3×2` grid of `32×64` warp tiles. The problems are elsewhere. `4096 / 96` is not an integer, so the last row of tiles needs boundary handling; the index math needs divisions by `3` where a power of two needs only shifts; and `6` warps do not spread evenly over the `4` SMSPs.

Keep in mind that this assumes every byte comes from DRAM. In practice, CTAs that share rows of `A` or columns of `B` get some of their data from L2, which lowers the DRAM traffic further. The T4's L2 is only `4 MB`, so there is not much room to lean on it.

![Arithmetic intensity grows as B over 4 with the square block tile side, drawn for the T4 at 0.90 GHz. The floor is the 21 FLOPs per byte line, so B must be at least 84; the ceiling is B equals 181, above which the CTA needs more than the 65,536 registers of an SM and cannot be resident. 128 is the only power of two inside that window, landing at 32 FLOPs per byte. The ladder of candidate CTA tiles below scores each one against the target: 32 by 32 and 64 by 64 fall short, 64 by 128 sits on the line at 1.02 times, and 128 by 128 clears it at 1.52 times](./block-tile-bounds.png)

#### Is 128×128 the Best We Can Do?

The square tile argument assumed that shared memory was the budget. So let's check how much shared memory a `128×128` block tile actually uses. With `BK = 8` and double buffering:

$$
2 \times 8 \times (128 + 128) \times 4 \ \text{bytes} = 16 \ \text{KB per CTA}
$$

The register file allows `2` such CTAs per SM, so together they use `32 KB` of shared memory.

An SM has at most `64 KB` of shared memory (Turing splits a `96 KB` block between L1 and shared memory), so two CTAs use half of it. With `BK = 16`, each CTA uses `32 KB` and two CTAs fill all `64 KB`. With `BK = 32`, each CTA would use `64 KB`, and only one CTA would fit on the SM.

So at `BK = 8`, the budget that actually limits us is the register file. The register file limits the _area_ of the tile, `BM · BN` (the accumulators), and not `BM + BN`. For a fixed area, a square tile still has the highest AI, but nothing forces us to keep the area fixed. Let's look at bigger tiles: `256×128` and `256×256`.

##### 256×256

Plugging `BM = BN = 256` into the formulas above,

$$
\text{threads per CTA} = \frac{256 \times 256}{64} = 1024
$$

$$
\text{registers per CTA} = 1024 \times 128 = 131{,}072
$$

This is twice the size of the SM's register file.

##### 256×128

Plugging `BM = 256` and `BN = 128` into the formulas,

$$
\text{threads per CTA} = \frac{256 \times 128}{64} = 512
$$

$$
\text{registers per CTA} = 512 \times 128 = 65{,}536
$$

This uses exactly the whole register file. The CTA fits, but there is no room for a second CTA on the same SM. Its 16 warps are arranged as `8×2` warp tiles of `32×64`, and it uses only `2 × 8 × (256 + 128) × 4 bytes = 24 KB` of shared memory.

| Configuration | Threads/CTA | Regs/CTA | CTAs/SM | Warps/SM | Warps/SMSP | SMEM/SM | AI (FLOPs/byte) | DRAM traffic (4096³) |
| ------------- | ----------: | -------: | ------: | -------: | ---------: | ------: | --------------: | -------------------: |
| 128×128       |         256 |   32,768 |       2 |       16 |          4 |   32 KB |            32.0 |              4.29 GB |
| 256×128       |         512 |   65,536 |       1 |       16 |          4 |   24 KB |            42.7 |              3.22 GB |
| 256×256       |        1024 |  131,072 |     0 ✗ |        — |          — |       — |            64.0 |                    — |

Notice that both configurations have the same number of warps per SM, and therefore the same `4` warps per SMSP for the warp scheduler to choose from. The difference is that with `128×128`, those warps belong to two independent CTAs, while with `256×128` they all belong to one.

#### One Big CTA or Two Small Ones?

The warps in a CTA are tied together by `__syncthreads`. This is where having two CTAs per SM helps:

- **Barriers:** With two `128×128` CTAs, a `__syncthreads` stalls only the 8 warps of its own CTA. While they wait for the slowest warp, or for a global load that was not fully hidden, the 8 warps of the other CTA can keep issuing FFMAs. With a single `256×128` CTA, all 16 warps wait at the same barrier at every `k` tile, and the slowest warp holds up the whole SM.
- **Prologue and epilogue:** Every CTA starts by loading its first tile, with no compute to overlap it with, and ends by writing its output tile to `C`. With two CTAs per SM, one CTA is usually computing while the other is starting or finishing. With one CTA per SM, the SM sits idle during every prologue and epilogue.
- **Small problems:** Bigger tiles mean fewer CTAs. For a `1024×1024×1024` matrix multiply, `128×128` results in 64 CTAs, while `256×128` results in only 32 CTAs. Either way, 8 of the T4's 40 SMs are left with nothing to do. We will come back to this in the [Wave Quantization](#wave-quantization) section.

The pull in the other direction is contention. Two CTAs share one SM's shared memory, one L1, one set of load/store units and one register file, and they contend for all of them without coordinating: their `k` tiles drift out of phase, so both can hit the shared-memory pipe with their `STS` burst at the same moment. A single `256×128` CTA owns the whole SM and can schedule its own traffic, at the cost of having nothing to switch to when it stalls. We are trading contention for latency hiding, and on a GPU with four warps per SMSP to hide behind, latency hiding is usually the better buy.

![Schematic SM timelines for the two configurations, each of which puts 16 warps on an SM. With two 128 by 128 CTAs the barriers of CTA 0 and CTA 1 are independent and fall at different times, so whenever one CTA is waiting at a __syncthreads the other still has FFMAs to issue and the SM loses only its prologue. With one 256 by 128 CTA all 16 warps wait at the same barrier, so every barrier, along with the prologue and the epilogue, leaves the SM with nothing to issue. A panel below compares the DRAM bandwidth each configuration needs at 0.90 GHz: 128 by 128 asks for 143 GB/sec, about 65% of the 220 GB/sec the card sustains, against 107 GB/sec for 256 by 128](./one-cta-vs-two.png)

So when would `256×128` be worth giving up the second CTA? Only when the FLOPs-per-byte target no longer holds, which can happen in two ways:

- **The GEMM gets less DRAM bandwidth than we assumed.** At peak compute and `0.90 GHz`, the `4096³` GEMM takes about `30 ms`. Moving `4.29 GB` in that time, `128×128` needs about `143 GB/sec`, while `256×128` needs only `107 GB/sec`. `143 GB/sec` is about `65%` of the `220 GB/sec` the card sustains, so there is real margin here — but it is margin bought by the locked clock. At the full `1.59 GHz` boost the same tile would be asking for `253 GB/sec`, more than the card can deliver, and `256×128` would start to look necessary.

- **The compute rate is much higher.** The T4's FP16 tensor cores deliver about `65 TFLOPs/sec` at boost, or about `37 TFLOPs/sec` at `0.90 GHz`, which raises the target to roughly `170 FLOPs per byte`. No block tile reaches that from DRAM alone, so tensor-core kernels rely on L2 reuse and use the biggest tiles that fit, typically `128×256` or `256×128`.

Neither applies to our FP32 GEMM at the clock we are benchmarking at. So for the rest of this blog we will assume a block tile size of `128×128`, and check the achieved DRAM throughput in Nsight to confirm it.

> Block tiling lowers the bandwidth demand on global memory by reusing each value loaded into shared memory across the whole CTA. Shared memory decides how deep (`BK`) a block tile can be, but the register file decides how big (`BM × BN`) it can be. The register file runs out first, though shared memory is not far behind. Within this budget, `128×128` clears the DRAM target with some room to spare, so we spend the remaining budget on a second CTA per SM to hide latency, rather than on a bigger tile.

### K-Tiling

For a CTA to compute a `128×128` block tile of `C`, it needs `128` rows of all `4096` columns of `A` (a **slab** of `A`) and `128` columns of all `4096` rows of `B` (a slab of `B`). At `128 × 4096` FP32 values, each slab is `2 MB`, far more than the `64 KB` of shared memory an SM has. The threads of the CTA therefore load the slabs in _slices_: a slice of `A` is `128 × BK` values and a slice of `B` is `BK × 128` values, enough for `BK` steps of the outer product's rank-1 update. The CTA loops over `K / BK` such slices.

Here is what K-tiling looks like from a CTA's perspective:

```c
for k0 in 0, BK, 2·BK, …, K − BK:              // K / BK = 512 k tiles
    load A[rows of the CTA, k0 : k0+BK] → As      // LDG, then STS
    load B[k0 : k0+BK, cols of the CTA] → Bs      // LDG, then STS
    __syncthreads()                                // the whole slice is in SMEM
    for k in 0 .. BK−1:                            // BK rank-1 updates
        load a[0..7] from As[k], b[0..7] from Bs[k]    // 16 LDS
        64 FFMAs using a, b
    __syncthreads()                                // everyone is done with As, Bs
store acc to C
```

Every `k` tile needs two barriers. The first makes sure the slice has fully arrived before anyone reads it. The second makes sure every warp has finished reading it before anyone overwrites it with the next slice. Between them, the CTA does nothing while the next slice travels from global memory: the loads for `k` tile `t+1` can't start until every warp is done computing on `k` tile `t`.

![A CTA computing a 128 by 128 tile of C needs a 128 by 4096 slab of A and a 4096 by 128 slab of B, 2 MB each, far more than the 64 KB of shared memory a T4 SM has. The CTA therefore walks the k dimension in slices: at BK equals 8 it stages a 128 by 8 slice of A and an 8 by 128 slice of B, 8 KB in total, and loops 512 times. Each iteration loads the slice, waits at a barrier until the whole slice has arrived, runs 8 rank-1 updates on it, and waits at a second barrier until every warp has finished reading it, so the SM sits idle between the two barriers while the next slice travels from global memory](./k-tiling-slices.png)

#### Sector Efficiency

Before choosing `BK`, we need one more fact about how global memory is accessed.

Global memory isn't read one float at a time. The memory system moves data between DRAM, L2 and the SM in fixed-size chunks called **sectors**, each `32 bytes` (8 FP32 values). Sectors are grouped in fours into `128-byte` cache lines, but the sector is the smallest unit that actually moves: if a warp asks for a single byte, the whole `32-byte` sector containing it is moved.

When a warp issues a global load, the hardware collects the addresses of all 32 lanes, works out which sectors they touch, and moves each touched sector once. How well the lanes' addresses pack into sectors is measured by **sector efficiency**:

```text
sector efficiency = bytes the warp actually uses / bytes moved in whole sectors
```

Two extremes, for a warp loading one float per lane:

- **Consecutive addresses:** lanes `0–31` read floats `0–31`, `128 bytes` in total. That is exactly `4` sectors, every byte moved is used, and the efficiency is `100%`. This is a **coalesced** load.
- **Strided addresses:** each lane reads a float `128 bytes` away from its neighbor. The warp touches `32` different sectors, `1,024 bytes` are moved, and only `128` of them are used: an efficiency of `12.5%`.

A load with low sector efficiency wastes bandwidth at every tier it passes through. The unused part of a sector sometimes stays in L1 or L2 long enough for a later load to use it, but there is no guarantee, and even then the load needed more sectors, and more trips through the memory pipeline, for the same useful data. The rule of thumb is to make every warp's loads cover whole sectors and use every byte in them.

This is the property that sets the lower bound for `BK`.

#### Lower Bound for BK

`BK` doesn't change the arithmetic intensity: a `k` tile loads `(BM + BN) · BK` floats and performs `BM · BN · BK` FMAs, so `BK` cancels out. What it changes is the _shape_ of each slice, and therefore how well the slice's loads use their sectors.

`B` is easy. `B` is stored row-major, and each row of a `B` slice is `128` contiguous floats, or `512 bytes`: `16` full sectors, whatever `BK` is.

`A` is the problem. `A` is also stored row-major, but a slice of `A` takes only `BK` columns from each of its `128` rows, so each row contributes `BK` contiguous floats, `4 · BK` bytes, and the next row starts `4,096` floats away. Each row of the slice is therefore its own sector run:

- With `BK = 8`, each row is exactly `32 bytes`, one full sector. Sector efficiency is `100%`. This is referred to as a **coalesced global load**.
- With `BK = 4`, each row is `16 bytes`, half a sector. Half of every sector moved is thrown away, and efficiency drops to `50%`.

`BK = 8` also lines up with the loads each thread issues. A slice of `A` holds `128 × BK` floats, shared across `256` threads, so each thread loads `BK / 2` floats of `A`, and likewise `BK / 2` floats of `B`:

| `BK`  | Bytes per `A` row | `A` sector efficiency | Floats per thread per slab | Load per thread | `k` tiles (K = 4096) |
| ----- | ----------------- | --------------------- | -------------------------- | --------------- | -------------------- |
| 4     | 16                | 50%                   | 2                          | `LDG.64`        | 1024                 |
| **8** | **32**            | **100%**              | **4**                      | **`LDG.128`**   | **512**              |
| 16    | 64                | 100%                  | 8                          | 2 × `LDG.128`   | 256                  |

At `BK = 8`, every thread issues exactly one 16-byte vector load (`LDG.128`) per slab, two neighboring threads cover one full sector of an `A` row, and every byte moved is used.

![The 32-byte sector is the smallest unit the memory system moves. A warp whose 32 lanes read consecutive floats touches exactly 4 sectors and uses every byte of them, a coalesced load at 100% sector efficiency; a warp whose lanes are 128 bytes apart touches 32 separate sectors, moves 1,024 bytes and uses only 128 of them, 12.5% efficiency. This is what sets the lower bound on BK. B is stored row-major, so a row of a B slice is 128 contiguous floats, 16 full sectors, whatever BK is. A slice of A takes only BK columns from each of its 128 rows, and the next row starts 4,096 floats away, so each row is its own sector run: at BK equals 4 a row is 16 bytes and half of every sector moved is thrown away, while at BK equals 8 a row is exactly 32 bytes, one full sector, and the efficiency is back to 100%](./sector-efficiency.png)

So the lower bound is **`BK ≥ 8`**.

Just as the compiler overlaps a `k` step's FFMAs with the loads for the next one, the CTA can overlap its compute on the current slices of `A` and `B` (steps `[k0, k0 + BK)`) with the transfer of the next slices (steps `[k0 + BK, k0 + 2·BK)`). This is referred to as **SMEM double buffering**, and it doubles the shared memory cost.

```c
load slice 0 → As[0], Bs[0]
__syncthreads()
for t in 0 .. K/BK − 1:
    cur = t % 2,  nxt = 1 − cur
    if t + 1 < K/BK:
        issue LDGs for slice t+1 → staging registers     // don't wait for them
    for k in 0 .. BK−1:                                   // compute on As[cur], Bs[cur]
        load a[0..7] from As[cur][k], b[0..7] from Bs[cur][k]
        64 FFMAs using a, b
    STS staging registers → As[nxt], Bs[nxt]              // the LDGs are back by now
    __syncthreads()                                        // one barrier per k tile
store acc to C
```

The next slice has to pass through registers on its way to shared memory: an `LDG` brings it into registers, and an `STS` writes it to `As[nxt]` and `Bs[nxt]`. The `LDG`s are issued at the start of the `k` tile, and their results are only needed at the end, so the global-memory latency is overlapped with the `BK` rank-1 updates in between.

> On Ampere and later, `cp.async` copies from global memory to shared memory without going through registers.

SMEM double buffering doesn't just double the shared memory footprint, it also adds to the register budget per thread. Turing has no instruction for copying global memory directly into shared memory (`cp.async` arrived with Ampere), so every thread loads its share of the next slice into registers with `LDG`, and only writes it to shared memory with `STS` after computing on the current slice. A slice holds `128 × BK` floats of `A` and `BK × 128` floats of `B`, so with `256` threads per CTA each thread stages `BK / 2` floats of each, or **`BK` registers per thread**, live for the entire `k` tile. At `BK = 8`, that's `2,048` floats per slice and `8` floats per thread, issued as two `LDG.128` instructions (one for `A`, one for `B`). Luckily, the `8×8` thread tile leaves room for these: `64` accumulators, `32` operand registers, `8` staging registers and about `24` for bookkeeping come to about `128` registers per thread, exactly each CTA's half of the register file (`32,768` registers for `256` threads). But that leaves no slack for a deeper slice. Registers are allocated in chunks of `8` per thread, so going from `BK = 8` to `BK = 16` adds `8` more staging registers, takes the kernel to `136`, and pushes the CTA past its half of the register file, costing us the second CTA.

Is one `k` tile of compute enough to hide the load? One `k` tile of a `128×128` CTA at `BK = 8` is `128 × 128 × 8 = 131,072` FMAs. At `64` FMAs per cycle, that's `2,048` cycles for one CTA, or `4,096` cycles when two CTAs share the SM:

```text
cycle     0       : issue LDGs for slice t+1           (overhead, ~4 instructions)
cycle     0-4095  : BK rank-1 updates on slice t        (useful)
                    slice t+1's LDGs are back by ~190 on an L2 hit,
                    ~300 on an L2 miss, ~620 if the TLB misses too,
                    all long before the k tile ends
cycle  ~4096      : STS into As[nxt], Bs[nxt], barrier
-------------------------------------------------------------
global-memory latency fully hidden behind compute
```

#### Upper Bound for BK

A larger `BK` costs shared memory. With double buffering, the slices of a `128×128` CTA take

$$
\text{SMEM per CTA} = 2 \times BK \times (BM + BN) \times 4 \ \text{bytes} = 2\,\text{KB} \times BK
$$

But a CTA doesn't get the whole SM. We chose a `128×128` block tile precisely so that the register file holds `2` CTAs per SM, so that the second CTA can keep issuing FFMAs while the first waits at a barrier. Shared memory has to be split the same way: each CTA gets **half of the SM's shared memory**.

That is `64 KB / 2 = 32 KB` per CTA. Setting `2 KB × BK` against that budget:

$$
2\,\text{KB} \times BK \leq 32\,\text{KB} \implies BK \leq 16
$$

| `BK` | SMEM per CTA | Fits the 32 KB per CTA? | `k` tiles (K = 4096) |
| ---- | ------------ | ----------------------- | -------------------- |
| 8    | 16 KB        | ✓ (half used)           | 512                  |
| 16   | 32 KB        | ✓ (exactly full)        | 256                  |
| 32   | 64 KB        | ✗                       | 128                  |
| 64   | 128 KB       | ✗                       | 64                   |

`BK` should also divide `K` and keep the slice loads in whole `LDG.128`s, which in practice means a power of two. That leaves `BK ≤ 16`.

`BK = 16` only just fits: with double buffering, its two slices take exactly `32 KB`, the CTA's entire share of shared memory, with nothing left over. Shared memory alone would allow it, but the register file doesn't. As we saw with double buffering, each thread stages `BK` floats of the next slice in registers, so `BK = 16` adds `8` more registers per thread, pushes the CTA past its half of the register file, and costs us the second CTA.

So with two CTAs sharing each SM, the bounds are:

$$
8 \leq BK \leq 16
$$

`BK = 16` sits right at the edge of each CTA's share of both shared memory and the register file, so we will use **`BK = 8`** for the rest of this blog.

![Shared memory per CTA grows as 2 KB times BK with double buffering, and the floor at BK equals 8 is set by sector efficiency on the A slice. Each CTA gets half of the SM's 64 KB, so shared memory alone would allow BK equals 16 at exactly 32 KB with nothing to spare; the register file closes that door first, because each thread stages BK floats of the next slice and the extra 8 registers push the kernel from 128 to 136 registers per thread, past the CTA's half of the register file, costing the second CTA](./bk-window.png)

### A Transpose

Setting `BK = 8` lets every slice of `A` be loaded from global memory with `100%` sector efficiency. But the threads don't read `A` back out of shared memory in the same order they wrote it. `A` is stored row-major in GMEM, so a coalesced load brings in a few consecutive `k` values of each row. The outer product, on the other hand, needs a _column_ of `A` at every `k` step: each thread needs `8` values of `A`, one from each row of its thread tile.

If the slice is stored into SMEM in the same row-major order, `As[m][k]` sits at address `m · 8 + k`, and a thread's `8` values at step `k` are `8` floats apart. They can't be fetched with a single `LDS.128`, so each one needs its own `LDS.32`: `8` loads per `k` step instead of `2`. And across the warp, the lanes that own different rows read addresses `64` floats apart, all of which fall in the same bank.

That's a `4`-way bank conflict on every load of `A`, which raises the latency of each `LDS`, on top of the `4×` more load instructions. To fix this, `A` is typically **transposed** on its way from GMEM into SMEM, and stored as `As[k][m]` at address `k · 128 + m`. Column `k` of the `A` tile becomes row `k` of `As`, so a thread's `8` values are contiguous and come in with two `LDS.128`s. The lane groups now start `8` floats apart, in different banks, and the conflicts are gone. From the compute loop's point of view, `A` now looks exactly like `B`: one contiguous row per `k` step.

> That argument reads the source, and the hardware never sees the source. `ptxas` fully unrolls the `k` loop and is free to merge a thread's scalar reads across those steps into vector loads of its own, which changes which addresses share an instruction and therefore the conflicts. The kernel evaluation disassembles both versions to see what it actually did.

![Two 32-bank grids side by side, showing where one warp's A operands land under the 4 by 8 lane grid. Stored row-major as As at m k, address m times 8 plus k, the four lanes that own different rows read addresses 0, 64, 128 and 192 for a0 at k equals 0; all four are multiples of 32, so all four land in bank 0 and the load is serialized into 4 wavefronts, and because the 8 values a thread needs are 8 floats apart they also need 8 separate LDS.32 instructions. Stored transposed as As at k m, address k times 128 plus m, the same four lane groups start at 0, 8, 16 and 24, landing in banks 0, 8, 16 and 24, and each group's 8 values are contiguous, so one wavefront serves the request and 2 LDS.128 instructions replace the 8 LDS.32](./a-transpose-banks.png)

The global load stays exactly as it was, coalesced and row-wise. The transpose happens on the store:

```c
// global → registers: coalesced, row-wise
float4 a4 = LDG.128(A[m][k0 + kg : k0 + kg + 4])     // 4 consecutive k of one row m

// registers → shared memory: transposed
As[nxt][kg + 0][m] = a4.x                             // 4 separate STS.32,
As[nxt][kg + 1][m] = a4.y                             // one per row of As
As[nxt][kg + 2][m] = a4.z
As[nxt][kg + 3][m] = a4.w
```

Since the `4` values a thread loads are consecutive in `k`, after the transpose they belong to `4` different rows of `As`, and go out as `4 STS.32` instead of a single `STS.128`. That's a good trade: each value of `A` is written into SMEM once per `k` tile, but read at every `k` step. Per thread per `k` tile, that's `4 STS.32` on the write side against `16 LDS.128` on the read side.

The transposed stores do have one problem of their own. Within a warp, two neighboring threads load the two halves (`kg = 0` and `kg = 4`) of the same row `m`, and write into the same column `m` of `As`, `4` rows apart:

```text
(kg + j) · 128 + m    and    (kg + 4 + j) · 128 + m
```

These addresses are `512` floats apart, a multiple of `32`, so they fall in the same bank: a **2-way bank conflict** on every transposed store. The [Shared Memory Layout](#shared-memory-layout) section fixes this with padding or swizzling.

![The store side of the transpose. The 32 threads of a warp cover 16 rows m of the A slice, two threads per row, one holding the half of the row at kg equals 0 and the other the half at kg equals 4. On the first of the four transposed STS.32 instructions they write As at 0 and m and As at 4 and m, addresses m and 512 plus m. The two are 512 floats apart, a multiple of 32, so both land in bank m: the warp's 32 stores crowd into banks 0 through 15, two to a bank, leaving banks 16 through 31 untouched and serializing every transposed store into 2 wavefronts](./a-transpose-store-conflict.png)

## Shared Memory Layout

The transpose left us with a `2`-way bank conflict on every store into `As`. The cause is the row stride. `As` is `BK × BM`, so consecutive rows are `128` floats apart, and `128` is a multiple of `32`. Any two lanes writing the same column `m` of two different rows therefore land in the same bank, and the warp's `32` stores crowd into `16` banks instead of spreading over all `32`.

Nothing about the data forces this. It is purely an artifact of the stride being a multiple of the bank count, and there are two standard ways to break it: change the stride (**padding**), or change the mapping from logical to physical column (**swizzling**). Both leave the values a thread reads untouched; they only change where those values sit.

### Padding

Padding appends a few unused floats to every row, so that the stride is no longer a multiple of `32`:

```c
constexpr int APAD = 4;
__shared__ float As[2][BK][BM + APAD];
```

The address of `As[k][m]` becomes `k · (BM + APAD) + m`, so two lanes writing rows `k` and `k + 4` of the same column `m` are now `4 · (BM + APAD)` floats apart instead of `4 · BM`.

How much padding? The smallest value that breaks the conflict is `PAD = 1`. With a stride of `129` floats, rows `k` and `k + 4` are `4 × 129 = 516` floats apart, which is `4` banks rather than `0`. But a row is then `129 × 4 = 516 bytes`, which is not a multiple of `16`, so the start of a row is only 4-byte aligned for odd `k`, and `LDS.128` needs a 16-byte aligned address. Padding by `1` would buy back one wavefront on the store side and cost `4×` the instructions on the read side. That is the wrong trade, for the same reason the transpose itself was a good one: each value of `A` is stored once per `k` tile and read at every `k` step.

`PAD = 4` keeps the alignment. A row is `132` floats, or `528 bytes`, still a multiple of `16`, so every row of `As` starts 16-byte aligned and `LDS.128` works exactly as before. And rows `k` and `k + 4` are now `4 × 132 = 528` floats apart, which is `16 × 32 + 16`: `16` banks apart.

| Column `m` | Bank, stride 128, row `k` | row `k + 4` | Bank, stride 132, row `k` | row `k + 4` |
| ---------- | ------------------------- | ----------- | ------------------------- | ----------- |
| 0          | 0                         | 0 ✗         | 0                         | 16          |
| 1          | 1                         | 1 ✗         | 1                         | 17          |
| …          | …                         | …           | …                         | …           |
| 15         | 15                        | 15 ✗        | 15                        | 31          |

The cost is `BK × APAD × 4 = 128 bytes` per buffer, or `256 bytes` per CTA with double buffering, against the `16 KB` the slices already take. That is nothing at `2` CTAs per SM, where shared memory is not what limits occupancy anyway.

What padding does cost is index math. A padded buffer is `BK × (BM + APAD) × 4 = 4,224 bytes`, which is not a power of two, so selecting between the two buffers with a runtime index can no longer be a shift. It becomes an integer multiply, and on Turing an `IMAD` issues on the same pipe as an `FFMA`. Getting rid of those multiplies is worth a kernel of its own in the kernel evaluation.

### Swizzling

Swizzling leaves the tile exactly `BM` floats wide and permutes the columns instead. The physical column that a logical `(k, m)` lands at is `m` XOR-ed with a few bits taken from `k`:

```c
// logical As[k][m]  ->  physical As[k][m ^ (((k >> 2) & 1) << 4)]
```

For `k = 0…3` nothing moves. For `k = 4…7`, bit `4` of the column index flips, which slides the value `16` floats, and therefore `16` banks, sideways. That is precisely the offset padding bought, without spending a byte: rows `k` and `k + 4` of the same logical column `m` now sit at physical columns `m` and `m ^ 16`, which are `16` banks apart, and the `2`-way store conflict is gone.

The XOR has to be applied on both sides. A reader asking for `As[k][m]` must compute the same physical column, or it will read someone else's value. Two properties make that cheap:

- **It is its own inverse.** The same expression serves the store and the load, so there is one mapping to get right rather than two.
- **It preserves 4-float alignment.** Only bit `4` of `m` ever changes, and bits `0–1` are left alone, so an aligned group of `4` consecutive floats moves as a whole and stays aligned. `LDS.128` and `STS.128` still work.

The second property is what rules out XOR-ing with the low bits of `k` instead. Flipping bit `0` or `1` of `m` would scatter the four floats of a `float4` across the row and force everything back to scalar accesses.

|                       | Padding (`PAD = 4`)                                                      | Swizzling                                                 |
| --------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------- |
| Extra shared memory   | `256 bytes` per CTA                                                      | none                                                      |
| Store bank conflicts  | gone                                                                     | gone                                                      |
| `LDS.128` / `STS.128` | preserved                                                                | preserved                                                 |
| Index math            | none in the inner loop, but the buffer stride stops being a power of two | a shift, a mask and an XOR on every shared-memory address |

![Where the 32 lanes of one warp land on the 32 shared-memory banks on the first of the four transposed stores, under three layouts. At stride 128 the lanes crowd into banks 0 to 15, two to a bank, leaving banks 16 to 31 untouched and serializing the store into 2 wavefronts. Padding the rows to 132 floats moves the lanes writing row k equals 4 up by 16 banks, so all 32 banks serve exactly one lane and the store takes 1 wavefront. XOR-swizzling the column index achieves the same spread without spending a byte, at the cost of a shift, a mask and an XOR on every access](./smem-layout.png)

So which one? Padding costs shared memory and swizzling costs issue slots. Our `128×128` CTA at `BK = 8` is bound by the register file at `2` CTAs per SM, and its `16 KB` of slices leave shared memory with room to spare, so the `256 bytes` padding asks for are free. The arithmetic swizzling asks for is not: every shift, mask and XOR is an overhead slot, and as we saw in [Issue Slot Efficiency](#issue-slot-efficiency), those are exactly the slots we have been trying to give back to the FFMAs. **When shared memory is not what limits the occupancy, pad.** Swizzling earns its keep in the opposite case, when a deeper `BK` or a bigger tile has already spent the shared memory budget and there is nothing left over to pad with.

> Shared memory layout is the one optimization in this post that changes no arithmetic and moves no extra bytes. It only decides which bank each value lands in, and the entire benefit is wavefronts that are not replayed. We will use padding for the rest of this blog.

## Wave Quantization

Everything so far has been about keeping one SM busy. This section is about keeping all `40` of them busy.

A kernel launch is a bag of CTAs. The GPU does not run them all at once; it runs as many as fit, and starts a new one whenever a slot frees. How many fit is set by the smallest of four budgets — registers, shared memory, warps, and a hard cap on CTAs per SM — and for our kernel it is the register file, at `2` CTAs per SM. The number of CTAs the machine holds at any instant is therefore

$$
\text{slots} = \text{SMs} \times \text{CTAs per SM} = 40 \times 2 = 80
$$

and that set of `80` is called a **wave**.

Nothing in the hardware makes CTAs run in lockstep. They are dispatched independently, and a finished CTA is replaced immediately. But every CTA here does exactly the same amount of work, `K / BK = 512` `k` tiles, so they all take the same time `T`, finish together, and the next `80` start together. Equal-length CTAs _produce_ wave behaviour even though the scheduler never imposes it.

The tiling then fixes the CTA count. A `128×128` tile over a `4096×4096` output is a `32×32` grid:

```text
tiles  = (M / BM) x (N / BN)  =  (4096 / 128) x (4096 / 128)  =  32 x 32  =  1024
slots  = SMs x CTAs per SM    =  40 x 2                                   =    80
waves  = 1024 / 80                                                        =  12.8
```

Twelve point eight waves, on a machine that only runs whole ones:

```text
round  1 .. 12   80 CTAs each   =  960 tiles     all 80 slots busy
round     13     64 CTAs        =   64 tiles     64 slots busy, 16 IDLE
                                   ----
                                   1024
elapsed = 13 x T                work done = 12.8 x T
-------------------------------------------------------------
waste = (13 - 12.8) / 13 = 1.54%
```

The thirteenth round takes just as long as the first twelve. It has to: each of its `64` CTAs still walks the full `K`, so the round ends when the slowest of them ends, and `16` of the machine's `80` slots sit idle for its entire duration.

In general, for a launch of `W` waves,

$$
\text{efficiency} = \frac{W}{\lceil W \rceil}
$$

which is a sawtooth: worst just above an integer, and exactly `100%` on one. This is **quantization**, not inefficiency. No instruction is wasted and no byte is re-read; `1024` simply does not divide by `80`. Change the matrix to `5120³` (`1,600` tiles, exactly `20` waves) and the problem disappears without touching a line of code, which is also why benchmarking at a single size can flatter or punish a kernel for reasons that have nothing to do with the kernel.

At `4096³` the loss is `1.54%`, small enough to ignore through most of this post. It is the smaller problems that hurt. The `1024³` GEMM from the [One Big CTA or Two Small Ones?](#one-big-cta-or-two-small-ones) section is `8 × 8 = 64` CTAs, which is `0.8` of a single wave: the whole GEMM runs in one round with `16` of the `80` slots never used, an efficiency of `80%`.

None of the obvious knobs fix this:

- **Smaller tiles** give more, smaller CTAs and a finer quantum. But a `64×128` tile gives `2,048` tiles and, being half the size, twice as many slots, so it lands on `25.6` waves: the same `0.6` fractional part, for half the arithmetic intensity. Halving the tile moves the numerator and the denominator together.
- **More CTAs per SM** would widen the wave, but registers bind at `2`. Forcing `3` means `85` registers per thread, and the `64` accumulators alone need more than that.
- **Persistent CTAs**, launching exactly `80` and looping over tiles inside the kernel, remove the quantum entirely, but turn every tile transition into a software loop with its own prologue and make the `k`-loop bounds runtime values.

What is left is the one degree of freedom the others leave alone. The number of tiles is fixed, their size is fixed, and how many fit is fixed. What is not fixed is **how long the leftover CTAs take**.

### Split-K

Every output tile of `C` is a sum over `K`:

```text
C[tile] = sum over k = 0 .. K-1  of  A[tile_row][k] * B[k][tile_col]
```

A sum can be computed in pieces and added up. Cut the range of `k` into `S` pieces, give each piece its own CTA, and have the `S` CTAs add their partial sums into the same tile of `C`. Each of them does `1/S` of the work, so it takes `1/S` of the time. The same total arithmetic happens, and the FFMA count is unchanged, but it is now spread over `S` short CTAs instead of one long one.

That is exactly the lever the tail needs, and it only has to be pulled on the tail. The `960` tiles that already form twelve whole waves are left as they were; the `64` leftover tiles are split:

```text
BEFORE                                  AFTER
960 whole tiles  ->  12 rounds x T      960 whole tiles  ->  12 rounds x T
 64 whole tiles  ->   1 round  x T       64 tiles x 5    ->  320 CTAs
                      (16 slots idle)                    ->   4 rounds x T/5
                                                              (0 slots idle)
total: 13.0 T                           total: 12 + 4/5 = 12.8 T
```

Four full rounds of eighty CTAs, each round one fifth as long as a normal one. `12.8 T` of time for `12.8 T` of work, and no slot is ever idle.

#### Choosing the Split Factor

Five is not a tuning constant; it is forced. The requirement is that the split CTAs fill _whole_ waves, since otherwise we have moved the tail rather than removed it. With `left` leftover tiles cut into `S` pieces each, the CTA count is `left · S`, and that has to be a multiple of `slots`:

```text
find the smallest S >= 2  such that  (left x S) mod slots == 0
    64 x 2 = 128    128 / 80 = 1.6     no
    64 x 3 = 192    192 / 80 = 2.4     no
    64 x 4 = 256    256 / 80 = 3.2     no
    64 x 5 = 320    320 / 80 = 4.0     YES
```

The closed form is a gcd. Writing `g = gcd(slots, left)`, the smallest such multiplier is `slots / g`:

$$
S = \frac{\text{slots}}{\gcd(\text{slots},\ \text{left})} = \frac{80}{\gcd(80,\ 64)} = \frac{80}{16} = 5
$$

The grid becomes `960 + 64 × 5 = 1,280` CTAs, which is exactly `16 × 80`. Anything smaller than `5` leaves a tail again; anything larger fills whole waves too, but at the cost of more CTAs, more prologues and more atomics for no further gain.

Note that `S` depends on the machine, not just on the problem. `slots` is `2 × SMs`, so the same kernel on a card with a different SM count derives a different split factor. Hard-coding `5` would tie the kernel to the T4.

There is also a floor on how finely `K` may be cut, because every split CTA pays fixed costs no matter how little work it does: a prologue load that nothing hides, and an epilogue over all `TM × TN` accumulators. Below some number of `k` steps those costs dominate the compute they are amortized over. At `4096³` the pieces are `512 / 5 ≈ 102` `k` tiles each, comfortably above that floor, but for a small `K` the right answer is to not split at all and keep the `1.54%`.

Since `512` does not divide by `5`, the pieces are not all the same length: three get `102` `k` tiles and two get `103`. A round ends when its slowest member ends, so this costs about `1%` of a short round. Splitting the range by multiplying before dividing, `first = part · steps / S` and `last = (part + 1) · steps / S`, is what keeps the imbalance to one step and guarantees that every `k` step is covered exactly once.

#### What It Costs

Split-K is not free, and at this problem size it is close to not being worth it. Three things change.

**The epilogue becomes atomic.** `S` CTAs write the same tile of `C`, so they cannot simply store; they have to add. And there is no vector atomic, so the `16` `STG.128`s a whole CTA's thread issues become `64` scalar read-modify-writes. Each one touches `4 bytes` of a `32-byte` sector, so the sector efficiency of the epilogue falls from `100%` to `25%`. Across the `64` leftover tiles that is `64 × 128 × 128 × 5 ≈ 5.2 M` atomic adds.

Atomics also mean the tiles they target have to be zeroed before the kernel runs, since `atomicAdd` accumulates into whatever is already there. That is a separate `memset` over the leftover rows of `C`, `4 MiB` here, which Nsight Compute will not include when it times the kernel, so it has to be counted separately.

> The alternative reduction is to give each piece its own buffer and run a second kernel to sum them. That trades the atomics for a full extra `M × N` write and read per piece, plus a launch. At this scale the atomics are cheaper; when `M × N` is small, the workspace version wins.

**Five prologues instead of one.** Every CTA begins with a global load that no compute hides, because there is nothing in front of it to overlap with. Splitting a tile five ways pays that fixed cost five times.

**Index math.** The mapping from CTA to work is no longer a rectangle, so the grid has to be 1-D, and the tile's row and column are recovered with a division and a modulo by `N / BN`. The GPU has no integer-divide instruction; the compiler expands these into a reciprocal sequence on the XU pipe, which our kernels have not touched until now. It is a prologue-only cost, amortized over a hundred iterations, and it also costs a few registers.

Set those against the gain. The tail waste was `1.54%` of the runtime, and the mechanism that removes it spends a good part of that paying for itself — split-K is often described as if the waste were simply recovered, and at `4096³` it is not. The kernel evaluation puts numbers on both sides.

The ratio inverts as the problem gets smaller. The gain scales with the fractional part of the wave count, and the cost scales with the number of output elements the atomics touch. A tall-skinny GEMM, with small `M` and `N` and a large `K`, has few tiles, so the machine may not fill even one wave without splitting, and few output elements, so there are few atomics to pay for. That is the regime split-K was invented for, and a `4096³` square GEMM is close to its worst case.

![Two SM-slot timelines. As launched, 1,024 CTAs over 80 slots run as 12 full rounds of 80 plus a thirteenth round of 64, which still takes a full T while 16 of the 80 slots sit idle: 13.0 T elapsed for 12.8 T of work, 1.54% wasted. With split-K the 960 whole tiles are untouched and the 64 leftovers are each cut 5 ways along K, giving 4 full rounds of 80 CTAs that each run a fifth as long, with an atomicAdd epilogue instead of a vector store: 12.8 T elapsed for 12.8 T of work. Below, the arithmetic that forces the split factor: 64 times 2, 3 and 4 give 1.6, 2.4 and 3.2 waves, while 64 times 5 gives exactly 4](./split-k-waves.png)

> Wave quantization is the only loss in this post that has nothing to do with the memory hierarchy. Every byte is in the right tier and every issue slot is full; the machine is simply asked for `12.8` waves and can only run `13`. Split-K recovers it by making the leftover CTAs shorter rather than fewer, and pays for it in atomics. CUTLASS generalizes this into stream-K, which hands every CTA an equal share of the total `k` work instead of splitting only the tail.

## Kernel Evaluation

We evaluate each kernel by adding the optimizations described above one at a time and measuring how much each one improves throughput. Run on Google Collab T4 free tier.

### Benchmarking Methodology

- The T4 is a passively cooled 70 W card, and GPU Boost adjusts the SM clock to stay within its power and thermal limits. Dense kernels like cuBLAS settle at ~930 MHz, while lighter ones boost higher. To keep the comparison (`TFLOP/s`) fair, we lock all kernels at 900 MHz.

- Each kernel gets 3 warm-up launches before timing, so we measure it in steady state. The score is averaged across 20 iterations. Profiled runs with NCU launch 3 warm up runs and the Nsight metrics for the next run are reported.

- Kernels are compiled with nvcc -O3

- The T4's theoretical FP32 peak at 900 MHz is 4.608 TFLOPS.
```
40 SMs × 64 FP32 lanes per SM × 2 FLOPs per FMA × 0.9 GHz
= 2,560 lanes × 2 × 0.9 × 10⁹
= 4.608 × 10¹² FLOPs/sec
```

### cuBLAS -- The Baseline

Every kernel below is measured against cuBLAS on the same matrix and same clock. It reaches 4.44 TFLOP/s, 96.35% of the theoretical peak.

### Inner Product

The naive kernel below computes each element of `C` as the inner product of a row of `A` and a column of `B`.

```c
__global__ void kernel(int M, int N, int K, const float* A, const float* B,
                       float* C) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (col < N && row < M) {
    float sum = 0.0f;
    for (int i = 0; i < K; i++) sum += A[row * K + i] * B[i * N + col];
    C[row * N + col] = sum;
  }
}
```

The block size is fixed at 256 threads. The block's shape decides which element of `C` each thread computes. That in turn decides which parts of `A` and `B` a warp loads from global memory, and how efficiently it uses each sector it loads.

For `B`, a warp must load at least 8 consecutive FP32 values (one 32-byte sector) to reach 100% sector efficiency. So `blockDim.x` must be at least 8, and `blockDim.y` is then 256 / `blockDim.x`.

A warp consists of 32 consecutive linear thread IDs, computed as:

`int tid = threadIdx.y * blockDim.x + threadIdx.x;`

If `blockDim.x` is 32, every thread in a warp has the same `threadIdx.y`. The whole warp then reads the same element of `A`, and a single load is broadcast to all 32 threads. If `blockDim.x` is less than 32, a warp spans several rows of `A`, which sit 16 KB apart and so land in different cache lines. The L1 has to look each one up separately, and as the profiling below shows, it is that extra work inside the L1 — not extra DRAM traffic — that lowers throughput.

Below is the performance for each block shape (`blockDim.x` × `blockDim.y`):

| Block shape | Time (ms) | TFLOP/s |
| ----------- | --------- | ------- |
| 8 × 32      | 603.76    | 0.23    |
| 16 × 16     | 384.71    | 0.36    |
| 32 × 8      | 306.72    | 0.45    |

**Nsight Compute Analysis**

| Metric                                                        | 32 × 8        | 16 × 16       | 8 × 32         |
| ------------------------------------------------------------- | ------------- | ------------- | -------------- |
| TFLOP/s                                                       | **0.45**      | 0.36          | 0.23           |
| `gpu__time_duration.sum`                                      | 306.70 ms     | 384.69 ms     | 603.52 ms      |
| issue slot efficiency (FMA warp inst / issue slot)            | 0.20          | 0.16          | 0.10           |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` | 20.07%        | 16.00%        | 10.20%         |
| `l1tex__throughput.avg.pct_of_peak_sustained_elapsed`         | 77.84%        | 93.05%        | 98.89%         |
| wavefronts per global load request                            | 1.00          | 1.50          | 2.50           |
| `l1tex__data_pipe_lsu_wavefronts.sum`                         | 4,296,930,215 | 6,444,999,570 | 10,740,898,284 |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`             | 4,294,967,296 | 4,294,967,296 | 4,294,967,296  |
| `smsp__warp_issue_stalled_lg_throttle`                        | 70.91%        | 77.03%        | 86.72%         |
| `smsp__warp_issue_stalled_long_scoreboard`                    | 9.61%         | 7.52%         | 3.54%          |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed`          | 52.89%        | 28.00%        | 9.09%          |
| `lts__t_sector_hit_rate.pct`                                  | 22.62%        | 52.16%        | 90.14%         |
| `sm__warps_active.avg.pct_of_peak_sustained_active`           | 99.87%        | 99.89%        | 99.99%         |
| `launch__registers_per_thread`                                | 53            | 53            | 53             |

`l1tex__throughput.avg.pct_of_peak_sustained_elapsed` rises from 77.84% to 93.05% to 98.89% as performance drops, indicating that the L1 data pipe is saturating and is the bottleneck. `smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct` confirms this: it climbs from 70.91% to 77.03% to 86.72%, showing that warps increasingly stall because the global load queue into L1 is full.

The wavefronts-per-request row, computed as `l1tex__data_pipe_lsu_wavefronts.sum` / `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`, shows why. 16×16 and 8×32 need more wavefronts per request because each warp's loads are spread across more 128 B cache lines. With `blockDim.x = 32`, all threads in a warp share the same row, so the `A` load is a single broadcast address and the `B` load is one contiguous 128 B line, which costs one wavefront each. With 16×16 and 8×32, a warp spans 2 and 4 rows, so its `A` load touches 2 and 4 separate lines. The request count is identical across all three shapes — only the wavefronts each request costs changes.

The DRAM and L2 rows rule out the other explanation. If the slowdown came from extra memory traffic, DRAM throughput would rise as the shape got worse; instead it falls from 52.89% to 9.09% while the L2 hit rate climbs from 22.62% to 90.14%. The slower shapes are not fetching more from memory — they are spending longer inside the L1 to service the same requests. Occupancy is not the limiter either: all three shapes keep `sm__warps_active` at essentially 100%.

However, even at 32×8, FMA pipe utilization is only 20.07%, because `lg_throttle` remains at 70.91%. Block tiling addresses this: by reusing data loaded from global memory, it reduces the number of global loads needed per FMA.

### Register & Block Tiling

Here each CTA is responsible for one 128 × 128 output block of `C`, launched with 256 threads, with each computing the outer product of a 8x8 tile of `C`:

```c
dim3 block(256);
dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
```

First, each CTA advances its `A`, `B` and `C` pointers to the start of the data it owns:

```c
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;
```

Then every thread stages one `float4` of `A` and one `float4` of `B` into shared memory — a single vectorized load each, which is exactly enough to cover the 128 × 8 `A` tile and the 8 × 128 `B` tile across 256 threads:

```c
    const int a_row = tid / 2;          // 0..127
    const int a_col = (tid % 2) * 4;    // float4 start: 0 or 4 (covers 0..7)
    const int b_row = tid / 32;         // 0..7
    const int b_col = (tid % 32) * 4;   // float4 start: 0..124 (covers 0..127)

    for (int k0 = 0; k0 < K; k0 += BK) {
    // Load the 128x8 A tile and the 8x128 B tile, one float4 per thread each
    *reinterpret_cast<float4*>(&As[a_row][a_col]) =
        *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);

    *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
        *reinterpret_cast<const float4*>(&B[(k0 + b_row) * N + b_col]);

    __syncthreads();
```

With the tiles in shared memory, each thread pulls its slices of `A` and `B` into registers and accumulates the outer product:

```c
    for (int k = 0; k < BK; k++) {
      // A's slice is a column of As, so it comes in as TM scalar loads
      for (int m = 0; m < TM; m++) a[m] = As[ty * TM + m][k];

      // B's slice is contiguous along n, so it vectorises
      *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN]);
      *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN + 4]);

      // Rank-1 update of the 8x8 register tile
      for (int m = 0; m < TM; m++)
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }

    __syncthreads();
}
```

Once the `k` loop is done, the accumulators go back out to `C` in global memory, four floats at a time:

```c
  // Write the 8x8 register tile back to C
  for (int m = 0; m < TM; m++) {
    int row = ty * TM + m;
    for (int n = 0; n < TN; n += 4) {
      float4 out = make_float4(acc[m][n], acc[m][n + 1], acc[m][n + 2], acc[m][n + 3]);
      *reinterpret_cast<float4*>(&C[row * N + tx * TN + n]) = out;
    }
  }
```

This tiled kernel measures 3.01 TFLOP/s, a 6.7× improvement over the naive kernel.

Adding `#pragma unroll` to these loops is the standard next move. Unrolling lets the compiler see several iterations at once and reorder across them, overlapping independent work and covering load latency with compute. It also costs registers, because keeping more values live at once is exactly what the reordering depends on — and registers are the budget that decides how many CTAs fit on an SM.

**Nsight Compute Analysis**

| Metric                                                | unrolled | no unroll |
| ----------------------------------------------------- | -------- | --------- |
| TFLOP/s                                               | 2.67     | **3.01**  |
| `gpu__time_duration.sum`                              | 51.53 ms | 45.65 ms  |
| `launch__registers_per_thread`                        | 133      | 128       |
| `launch__occupancy_limit_registers` (CTAs/SM)         | 1        | 2         |
| `sm__warps_active.avg.pct_of_peak_sustained_active`   | 24.93%   | 49.26%    |
| `smsp__warp_issue_stalled_short_scoreboard`           | 1.76%    | 5.12%     |
| `smsp__warp_issue_stalled_long_scoreboard`            | 16.86%   | 11.29%    |
| `smsp__warp_issue_stalled_mio_throttle`               | 13.17%   | 31.75%    |
| `l1tex__throughput.avg.pct_of_peak_sustained_elapsed` | 85.43%   | 96.43%    |

With unrolling, `short_scoreboard`, the stall where a warp waits on a shared-memory load it just issued, falls from 5.12% to 1.76%, and each thread consumes 5 more registers.

A 256-thread CTA at 128 registers per thread occupies 32,768 registers, exactly half of a T4's 65,536-register file, so two CTAs fit per SM. At 133 registers the CTA needs 34,048, and the second one no longer fits, lowering the occupancy. Those extra warps are the only latency-hiding mechanism this kernel has. Each k step opens with a global load, a shared store, and a `__syncthreads()`, and nothing in the CTA can run ahead of that barrier. With two CTAs resident, the SM switches to the other one and keeps issuing through the stall. With one, there is nothing to switch to and the SM idles.

However, the unrolled kernel can be launched with `__launch_bounds__(256, 2)` which tells `ptxas` to run atleast 2 CTAs per SM and accordingly introduce optimizations to reduce the register usage. unrolled kernel with these bounds reports a throughput of 3.01 TFLOP/sec, the same as the no unroll version.

In this kernel, the busiest unit is the data stage of L1: both `l1tex__throughput.avg.pct_of_peak_sustained_elapsed` and `tpc__l1tex_data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_elapsed` are at 96.53%. With `mio_throttle` the top stall at 29.21%, the data stage is saturated by shared-memory traffic, either from too many `LDS`/`STS` instructions or from bank-conflict replays.

The share of shared-load wavefronts caused by bank conflicts is:

$$
\text{conflict share} = \frac{\text{bank-conflict wavefronts}}{\text{shared-load wavefronts}} = \frac{268{,}435{,}456}{671{,}088{,}640} = 40\%
$$

where the shared-load wavefronts are `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` and the bank-conflict wavefronts are `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`.

So 40% of all shared-load wavefronts are caused by bank-conflicts. The only data read from shared memory is `A` and `B`, so the conflicts must come from one or both of them.

**B.** Each thread reads its 8 columns of `B` as two `LDS.128`s at `Bs[k][tx*8]` and `Bs[k][tx*8 + 4]`. Within a quarter-warp (`tx = 0..7`), the word offsets are 0, 8, 16, …, 56, so lanes `tx` and `tx + 4` (0 and 4, 1 and 5, 2 and 6, 3 and 7) read different addresses in the same four banks. Every quarter-warp is therefore a 2-way bank conflict.

| tid |  tx | Bank (b[0]) | Bank (b[4]) |
| --: | --: | ----------: | ----------: |
|   0 |   0 |           0 |           4 |
|   1 |   1 |           8 |          12 |
|   2 |   2 |          16 |          20 |
|   3 |   3 |          24 |          28 |
|   4 |   4 |           0 |           4 |
|   5 |   5 |           8 |          12 |
|   6 |   6 |          16 |          20 |
|   7 |   7 |          24 |          28 |

**A.** In the source, each thread reads 8 values down a column of `As` (rows `ty*8` to `ty*8 + 7`) for every `k`. Threads with the same `ty` read the same rows, so the value is broadcast to them. A warp covers two values of `ty`, whose rows are 8 apart, i.e. 64 FP32s apart, which falls in the same banks. On paper that looks like a conflict. However, `BK` and `TM` are compile-time constants, so the compiler fully unrolls the `k` loop. The SASS shows that `ptxas` then merges the reads for `k = 0..3` (four consecutive FP32s in a row of `As`, 128 bits) into a single `LDS.128`, and likewise for `k = 4..7`. Shared memory serves 128-bit loads one quarter-warp (8 lanes) at a time, because one wavefront moves at most 128 bytes. Lanes 0–7 all share the same `ty`, so every quarter-warp reads a single address and gets it as a broadcast. The two rows that would collide are in different quarter-warps, so they never compete for a bank, and `A` causes no conflicts.

Transposing `A` was meant to prevent exactly this kind of conflict, but because of the compiler's vectorization there was none to remove. As a check, I transposed `A` anyway

### A Transpose

Here is `A` being transposed on its way from global memory into shared memory:

```c
    float4 a4 = *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);
    // 4 scalar STS instructions, where the untransposed A needed a single STS.128
    As[a_col + 0][a_row] = a4.x;
    As[a_col + 1][a_row] = a4.y;
    As[a_col + 2][a_row] = a4.z;
    As[a_col + 3][a_row] = a4.w;
```

> Note the asymmetry: the load from global memory is still vectorized, but the transpose forces the store into shared memory to be done one scalar at a time.

And here is the matching load of `A` into registers:

```c
    for (int k = 0; k < BK; k++) {
      // A's slice is now a row of As, so it vectorizes exactly like B's
      *reinterpret_cast<float4*>(&a[0]) = *reinterpret_cast<float4*>(&As[k][ty * TM]);
      *reinterpret_cast<float4*>(&a[4]) = *reinterpret_cast<float4*>(&As[k][ty * TM + 4]);
```

This kernel reaches 2.99 TFLOP/s, a touch below the previous kernel's 3.01 TFLOP/s.

**Nsight Compute Analysis**

| Metric                                                        | block tiled | A transposed |
| ------------------------------------------------------------- | ----------- | ------------ |
| TFLOP/s                                                       | **3.01**    | 2.99         |
| `gpu__time_duration.sum`                                      | 45.62 ms    | 45.93 ms     |
| issue slot efficiency (FMA warp inst / issue slot)            | 0.66        | 0.65         |
| `smsp__inst_executed_op_shared_st.sum`                        | 8,388,608   | 20,971,520   |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum`        | 33,554,432  | 50,331,648   |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum`    | 0           | 16,777,216   |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`    | 268,435,456 | 268,435,456  |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` | 66.75%      | 66.34%       |
| `smsp__warp_issue_stalled_mio_throttle`                       | 29.21%      | 37.35%       |
| `smsp__warp_issue_stalled_short_scoreboard`                   | 8.57%       | 6.61%        |
| `l1tex__throughput.avg.pct_of_peak_sustained_elapsed`         | 96.53%      | 97.93%       |
| `launch__registers_per_thread`                                | 128         | 125          |

`smsp__inst_executed_op_shared_st.sum` rises from 8,388,608 to 20,971,520, since the stores of `A` into shared memory are no longer vectorized: each thread now issues four scalar `STS`s plus one `STS.128` for `B`, where before it issued one of each. Issue slot efficiency dips accordingly, from 66% to 65%, and `mio_throttle` — already the top stall — climbs from 29.21% to 37.35% as the extra store instructions queue up in front of the data stage of L1.

Those stores also bring new bank conflicts with them: `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` goes from 0 to 16,777,216. Within a warp, the lanes with `a_col = 0` and `a_col = 4` write rows of `As` that sit 4 × 128 = 512 floats apart, which puts them in the same bank. Laying out all 32 lanes of a warp:

| tid | a_row | a_col | Word address | Bank |
| --: | ----: | ----: | -----------: | ---: |
|   0 |     0 |     0 |            0 |    0 |
|   1 |     0 |     4 |          512 |    0 |
|   2 |     1 |     0 |            1 |    1 |
|   3 |     1 |     4 |          513 |    1 |
|   4 |     2 |     0 |            2 |    2 |
|   5 |     2 |     4 |          514 |    2 |
|   6 |     3 |     0 |            3 |    3 |
|   7 |     3 |     4 |          515 |    3 |
|   8 |     4 |     0 |            4 |    4 |
|   9 |     4 |     4 |          516 |    4 |
|  10 |     5 |     0 |            5 |    5 |
|  11 |     5 |     4 |          517 |    5 |
|  12 |     6 |     0 |            6 |    6 |
|  13 |     6 |     4 |          518 |    6 |
|  14 |     7 |     0 |            7 |    7 |
|  15 |     7 |     4 |          519 |    7 |
|  16 |     8 |     0 |            8 |    8 |
|  17 |     8 |     4 |          520 |    8 |
|  18 |     9 |     0 |            9 |    9 |
|  19 |     9 |     4 |          521 |    9 |
|  20 |    10 |     0 |           10 |   10 |
|  21 |    10 |     4 |          522 |   10 |
|  22 |    11 |     0 |           11 |   11 |
|  23 |    11 |     4 |          523 |   11 |
|  24 |    12 |     0 |           12 |   12 |
|  25 |    12 |     4 |          524 |   12 |
|  26 |    13 |     0 |           13 |   13 |
|  27 |    13 |     4 |          525 |   13 |
|  28 |    14 |     0 |           14 |   14 |
|  29 |    14 |     4 |          526 |   14 |
|  30 |    15 |     0 |           15 |   15 |
|  31 |    15 |     4 |          527 |   15 |

The shared-load conflict count, meanwhile, is unchanged at 268,435,456 — confirming that none of the load conflicts ever came from `A`. All of them come from `B`.

### Eliminating A Transpose's and B's bank conflicts

#### A Transpose -- Padding

Padding each row of `As` with 4 extra floats shifts the banks touched by the odd tids (`a_col = 4`) over by 16.

```c
constexpr int APAD = 4;
__shared__ float As[BK][BM + APAD];
```

The word address becomes `a_col` * 132 + `a_row`:

| tid | a_row | a_col | Word address | Bank |
| --: | ----: | ----: | -----------: | ---: |
|   0 |     0 |     0 |            0 |    0 |
|   1 |     0 |     4 |          528 |   16 |
|   2 |     1 |     0 |            1 |    1 |
|   3 |     1 |     4 |          529 |   17 |
|   4 |     2 |     0 |            2 |    2 |
|   5 |     2 |     4 |          530 |   18 |
|   6 |     3 |     0 |            3 |    3 |
|   7 |     3 |     4 |          531 |   19 |
|   8 |     4 |     0 |            4 |    4 |
|   9 |     4 |     4 |          532 |   20 |
|  10 |     5 |     0 |            5 |    5 |
|  11 |     5 |     4 |          533 |   21 |
|  12 |     6 |     0 |            6 |    6 |
|  13 |     6 |     4 |          534 |   22 |
|  14 |     7 |     0 |            7 |    7 |
|  15 |     7 |     4 |          535 |   23 |
|  16 |     8 |     0 |            8 |    8 |
|  17 |     8 |     4 |          536 |   24 |
|  18 |     9 |     0 |            9 |    9 |
|  19 |     9 |     4 |          537 |   25 |
|  20 |    10 |     0 |           10 |   10 |
|  21 |    10 |     4 |          538 |   26 |
|  22 |    11 |     0 |           11 |   11 |
|  23 |    11 |     4 |          539 |   27 |
|  24 |    12 |     0 |           12 |   12 |
|  25 |    12 |     4 |          540 |   28 |
|  26 |    13 |     0 |           13 |   13 |
|  27 |    13 |     4 |          541 |   29 |
|  28 |    14 |     0 |           14 |   14 |
|  29 |    14 |     4 |          542 |   30 |
|  30 |    15 |     0 |           15 |   15 |
|  31 |    15 |     4 |          543 |   31 |

This kernel reports a throughput of 3.05 TFLOP/s.

**Nsight Compute Analysis**

| Metric                                                        | A transposed | + padded    |
| ------------------------------------------------------------- | ------------ | ----------- |
| TFLOP/s                                                       | 2.99         | **3.05**    |
| `gpu__time_duration.sum`                                      | 45.93 ms     | 45.04 ms    |
| issue slot efficiency (FMA warp inst / issue slot)            | 0.65         | 0.67        |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum`    | 16,777,216   | 0           |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`    | 268,435,456  | 268,435,456 |
| `smsp__inst_executed_op_shared_st.sum`                        | 20,971,520   | 20,971,520  |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` | 66.34%       | 67.65%      |
| `smsp__warp_issue_stalled_mio_throttle`                       | 37.35%       | 35.48%      |
| `smsp__warp_issue_stalled_short_scoreboard`                   | 6.61%        | 6.40%       |
| `l1tex__throughput.avg.pct_of_peak_sustained_elapsed`         | 97.93%       | 97.83%      |
| `launch__shared_mem_per_block_static`                         | 8,192 B      | 8,320 B     |

`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` has dropped to 0, which lifts issue slot efficiency to 67%. Note that the store _instruction_ count is unchanged at 20,971,520 — padding removes the replays, not the scalar stores themselves, so this recovers the conflict cost of the transpose but not its instruction cost.

The padding is not free either: `launch__shared_mem_per_block_static` grows from 8192 to 8320 bytes. That happens to be harmless here, since this kernel is bound by registers at 2 CTAs/SM and shared memory would still allow 4.

The load conflicts are untouched at 268,435,456, and `mio_throttle` is still the dominant stall at 35.48%. `B` is next.

#### Fixing B's conflicts

The trick is to make each `float4` request from shared memory into the `b` register tile span all 32 banks, rather than splitting those 32 banks across the two loads as the previous kernel did.

```c
const int n0 = tx * 4;
const int n1 = tx * 4 + BN / 2;
```

```c
*reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][n0]);
*reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][n1]);
```

Each quarter-warp now reads across all 32 banks, with no load conflicts:

| tid |  tx | Bank (b[0]) | Bank (b[4]) |
| --: | --: | ----------: | ----------: |
|   0 |   0 |           0 |           0 |
|   1 |   1 |           4 |           4 |
|   2 |   2 |           8 |           8 |
|   3 |   3 |          12 |          12 |
|   4 |   4 |          16 |          16 |
|   5 |   5 |          20 |          20 |
|   6 |   6 |          24 |          24 |
|   7 |   7 |          28 |          28 |

The `b` register tile now holds two `float4`s that are 64 `float`s apart instead of adjacent ones. The thread's 8 outputs therefore no longer correspond to 8 contiguous columns, so the epilogue has to write `acc` back to the matching columns of `C`:

```c
  for (int m = 0; m < TM; m++) {
    const int row = ty * TM + m;
    *reinterpret_cast<float4*>(&C[row * N + n0]) =
        make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
    *reinterpret_cast<float4*>(&C[row * N + n1]) =
        make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
  }
```

This kernel reports a throughput of 3.85 TFLOP/s.

**Nsight Compute Analysis**

| Metric                                                        | padded      | + conflict-free `B` |
| ------------------------------------------------------------- | ----------- | ------------------- |
| TFLOP/s                                                       | 3.05        | **3.85**            |
| `gpu__time_duration.sum`                                      | 45.04 ms    | 35.70 ms            |
| issue slot efficiency (FMA warp inst / issue slot)            | 0.67        | 0.84                |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` | 67.65%      | 85.23%              |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`    | 268,435,456 | 0                   |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`        | 671,088,640 | 402,653,184         |
| `smsp__inst_executed_op_shared_ld.sum`                        | 134,217,728 | 134,217,728         |
| Wavefronts per SMEM load                                      | 5           | 3                   |
| `l1tex__throughput.avg.pct_of_peak_sustained_elapsed`         | 97.83%      | 81.50%              |
| `smsp__warp_issue_stalled_mio_throttle`                       | 35.48%      | 6.00%               |
| `smsp__warp_issue_stalled_short_scoreboard`                   | 6.40%       | 1.76%               |
| `smsp__warp_issue_stalled_math_pipe_throttle`                 | 8.73%       | 23.95%              |
| `smsp__warp_issue_stalled_not_selected`                       | 9.65%       | 24.36%              |
| `smsp__warp_issue_stalled_long_scoreboard`                    | 10.84%      | 12.54%              |

`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` drops to 0, and issue slot efficiency jumps to 84%. `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` rises to 85% as well.

The wavefront row shows the mechanism directly. The number of shared-load _instructions_ does not move — 134,217,728 in both — but the wavefronts they cost fall from 671,088,640 to 402,653,184, exactly 5 per instruction down to 3. Those removed replays are what drains the L1 data stage: `l1tex__throughput` falls from 97.83% to 81.50%, and `mio_throttle` collapses from 35.48% to 6.00%. The kernel is no longer queued up behind shared memory.

Among the issue stalls, `math_pipe_throttle` and `not_selected` are now the highest, which is a healthy sign: the FMA pipe is busy, and there are more ready warps than issue slots. The next largest stall is `long_scoreboard` at 12.54%, i.e. warps waiting on the global loads of each BK slice. One way to reduce it is to double-buffer the BK slices from global into shared memory, so that loading the next slice overlaps with computing on the current one.

Before doing that, I want to test the effect of warp tiling and see if it offers any improvement given that this kernel has already eliminated bank conflicts. Warp tiling groups each warp's threads so that they share more of the same data, so the warp needs fewer distinct values from shared memory at each step, which minimizes the wavefronts required per load to shared memory.

### Warp Tiling

The warp tile and the lane grid inside it are both compile-time constants:

```c
constexpr int WM = 32, WN = 64;        // warp tile: 8 warps cover 128x128
constexpr int LM = 4, LN = 8;          // lane grid inside a warp: 32 lanes
constexpr int WARPS_N = BN / WN;       // 2 warps wide
constexpr int WARPS_M = BM / WM;       // 4 warps tall
```

The CTA's 8 warps are arranged as a 4 × 2 grid of 32 × 64 tiles, and the 32 lanes inside each warp as a 4 × 8 grid. A thread's 8 × 8 output tile is then addressed by the 8 rows starting at `m0`, and by two 4-wide column groups at `n0` and `n1`, kept `WN / 2` apart so that each `float4` load of `B` spans all 32 banks:

```c
const int warp_id = tid / 32;
// Warp's position in the 4x2 grid of 32x64 warp tiles.
const int warp_m = warp_id / WARPS_N;   // 0..3
const int warp_n = warp_id % WARPS_N;   // 0..1

// Lane's position in the 4x8 lane grid inside that warp tile.
const int lane_m = lane / LN;           // 0..3
const int lane_n = lane % LN;           // 0..7

// This thread's 8 rows, and its two column groups WN/2 apart.
const int m0 = warp_m * WM + lane_m * TM;
const int n0 = warp_n * WN + lane_n * 4;
const int n1 = n0 + WN / 2;
```

With those indices in hand, each thread pulls its own slices of `A` and `B` out of shared memory and accumulates the outer product as before:

```c
for (int k = 0; k < BK; k++) {
    // A: 8 contiguous rows. Across the warp this resolves to 4 distinct
    // addresses, 8 floats apart -- broadcast within a quarter-warp, and in
    // different banks across them.
    *reinterpret_cast<float4*>(&a[0]) = *reinterpret_cast<float4*>(&As[k][m0]);
    *reinterpret_cast<float4*>(&a[4]) = *reinterpret_cast<float4*>(&As[k][m0 + 4]);

    // B: two 4-wide groups 32 columns apart, inside the warp's 64-wide half.
    *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][n0]);
    *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][n1]);

    for (int m = 0; m < TM; m++)
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
```

The epilogue writes each thread's accumulators back to the two column groups it owns:

```c
for (int m = 0; m < TM; m++) {
    const int row = m0 + m;
    *reinterpret_cast<float4*>(&C[row * N + n0]) =
        make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
    *reinterpret_cast<float4*>(&C[row * N + n1]) =
        make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
}
```

This kernel reports a throughput of 3.69 TFLOP/s, slightly below the previous kernel's 3.85.

**Nsight Compute Analysis**

| Metric                                                        | conflict-free | warp tiled |
| ------------------------------------------------------------- | ------------- | ---------- |
| TFLOP/s                                                       | **3.85**      | 3.69        |
| issue slot efficiency                                         | 0.84          | 0.80        |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` | 85.23%        | 81.60%      |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`        | 402,653,184   | 402,653,184 |
| `smsp__inst_executed_op_shared_ld.sum`                        | 134,217,728   | 134,217,728 |
| Wavefronts per SMEM load                                      | 3             | 3           |
| `smsp__warp_issue_stalled_barrier`                            | 6.83%         | 9.43%       |
| `smsp__warp_issue_stalled_mio_throttle`                       | 6.00%         | 9.25%       |
| `smsp__warp_issue_stalled_math_pipe_throttle`                 | 23.95%        | 21.42%      |

Warp tiling did not change the wavefronts per load to shared memory, which stay at 3.

> This technique requires a change in the way it assigns the lane layout to minimize the wavefronts per load to shared memory when the loads are vectorized and not scalar. This will be discussed in a later section.

FMA pipe utilization falls from 85.23% to 81.60%, tracking the drop in issue slot efficiency from 84% to 80%. The two stalls that grew are `mio_throttle`, from 6.00% to 9.25%, and `barrier`, from 6.83% to 9.43%. A plausible reading is that remapping which lane owns which rows and columns changed the order in which shared-memory requests arrive, so some warps sat longer in the MIO queue, and because every warp has to meet at the same `__syncthreads()`, that queuing delay shows up again as time spent waiting at the barrier.

Next, we will look at how shared-memory double buffering helps overlap the latency to global memory.

### SMEM Double Buffering

The stall this kernel targets is `long_scoreboard`, i.e. warps waiting on the global loads that fill the next `BK` slice by ensuring the next slice is already in flight while the current one is still being multiplied.

This costs a second shared-memory buffer. One buffer holds the slice the CTA is computing on, the other receives the slice it will compute on next. Each iteration issues the global load for the next slice first and runs the current slice's FMAs behind it, so the latency to global memory overlaps with useful work instead of blocking it.

Three helpers carry the three steps: global to registers, registers to shared memory, and the register-tile outer product that consumes a buffer.

```c
  // Global -> registers. Issued early; the float4s stay live across a whole
  // compute_tile, which is the 8 registers this kernel is betting on.
  auto load_tile = [&](int k0, float4& a4, float4& b4) {
    a4 = *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);
    b4 = *reinterpret_cast<const float4*>(&B[(k0 + b_row) * N + b_col]);
  };

  // Registers -> shared, A transposed on the way in.
  auto store_tile = [&](int buf, float4 a4, float4 b4) {
    As[buf][a_col + 0][a_row] = a4.x;
    As[buf][a_col + 1][a_row] = a4.y;
    As[buf][a_col + 2][a_row] = a4.z;
    As[buf][a_col + 3][a_row] = a4.w;
    *reinterpret_cast<float4*>(&Bs[buf][b_row][b_col]) = b4;
  };

  // Byte-for-byte 04's inner loop, only indexed by buffer. Every call site
  // passes a literal, so `buf` folds away and the addressing costs nothing.
  auto compute_tile = [&](int buf) {
#pragma unroll
    for (int k = 0; k < BK; k++) {
      *reinterpret_cast<float4*>(&a[0]) =
          *reinterpret_cast<float4*>(&As[buf][k][ty * TM]);
      *reinterpret_cast<float4*>(&a[4]) =
          *reinterpret_cast<float4*>(&As[buf][k][ty * TM + 4]);
      *reinterpret_cast<float4*>(&b[0]) =
          *reinterpret_cast<float4*>(&Bs[buf][k][n0]);
      *reinterpret_cast<float4*>(&b[4]) =
          *reinterpret_cast<float4*>(&Bs[buf][k][n1]);

#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }
  };
```

The prologue fills buffer 0 with slice 0

```c
  float4 a4, b4;
  load_tile(0, a4, b4);
  store_tile(0, a4, b4);
  __syncthreads();
```

The main loop then overlaps the global latency of the next slice with the compute of the current one. `buf^ = 1` switches between both buffers every iteration to ensure `compute_tile` computes on the current tile.

```c
  int buf = 0;
  for (int k0 = BK; k0 < K; k0 += BK) {
    load_tile(k0, a4, b4);        // prefetch the next tile
    compute_tile(buf);            // use the current one
    store_tile(buf ^ 1, a4, b4);  // must be the OTHER buffer
    __syncthreads();
    buf ^= 1;
  }
  compute_tile(buf);              // last tile
```

```
iteration 0: compute FROM buffer 0    store INTO buffer 1
iteration 1: compute FROM buffer 1    store INTO buffer 0
iteration 2: compute FROM buffer 0    store INTO buffer 1
.
.
```

This kernel reports a throughput of 4.27 TFLOP/s, 96.17% of cuBLAS.

**Nsight Compute Analysis**

| Metric                                                        | conflict-free `B` | + double buffered |
| ------------------------------------------------------------- | ----------------- | ----------------- |
| TFLOP/s                                                       | 3.85              | **4.27**          |
| issue slot efficiency (FMA warp inst / issue slot)            | 0.84              | 0.93              |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` | 85.23%            | 94.73%            |
| `smsp__warp_issue_stalled_long_scoreboard`                    | 12.54%            | 0.03%             |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`    | 0                 | 63,813            |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum`    | 0                 | 38,781            |
| `l1tex__data_pipe_lsu_wavefronts.sum`                         | 523,778,214       | 522,317,704       |
| `launch__registers_per_thread`                                | 125               | 126               |
| `launch__shared_mem_per_block_static`                         | 8,320 B           | 16,640 B          |

`long_scoreboard` falls from 12.54% to 0.03%, which raises `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` from 85.23% to 94.73% and issue slot efficiency from 0.84 to 0.93. Holding two slices at once doubles `launch__shared_mem_per_block_static` from 8,320 to 16,640 bytes, but that costs no occupancy, as it is bound by the register cost here.

> However, this kernel did give rise to bank conflicts, which were previously 0: 63,813 on loads and 38,781 on stores. Since the layouts for `A` and `B` have already been fixed, I suspected it could be due to the overlap of `load_tile` and `store_tile`. I added a `__syncthreads()` after `compute_tile(buf)`, but this did not eliminate the conflicts. I did not chase this further because the additional wavefronts it causes are under 1%, and the cycles that eliminating those conflicts can save are less than 0.1%. But it does sound like an interesting result to investigate, as the source of these conflicts is not obvious to me.


#### Comparison with cuBLAS

| Metric                                                        | + double buffered | cuBLAS        |
| ------------------------------------------------------------- | ----------------- | ------------- |
| TFLOP/s                                                       | 4.27              | **4.44**      |
| issue slot efficiency                                         | 0.93              | 0.96          |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`        | 402,716,997       | 269,348,760   |
| `smsp__inst_executed_op_shared_ld.sum`                        | 134,217,728       | 134,905,856   |
| Wavefronts per SMEM load                                      | 3                 | 2             |
| `smsp__inst_executed_pipe_fma.sum`                            | 2,160,140,288     | 2,148,089,856 |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` | 94.73%            | 97.94%        |
| `smsp__warp_issue_stalled_math_pipe_throttle`                 | 27.47%            | 31.58%        |
| `smsp__warp_issue_stalled_mio_throttle`                       | 7.05%             | 2.07%         |
| `smsp__warp_issue_stalled_short_scoreboard`                   | 3.74%             | 0.34%         |
launch__waves_per_multiprocessor		12.8	12.8


The wavefronts per load is computed as `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` (the wavefronts for shared loads) ÷ `smsp__inst_executed_op_shared_ld.sum` (the shared load instructions).

- Our kernel experiences higher `mio_throttle` and `short_scoreboard` than the cuBLAS kernel. The source of this seems to be that our kernel incurs 3 wavefronts per load to shared memory, whereas cuBLAS only incurs 2. This indicates that in the cuBLAS kernel, the loads within a warp are combined such that they can be served in fewer wavefronts. We introduced warp tiling earlier in our kernel to address exactly this issue. However, it looks like for vectorized loads, data can be broadcast only among a group of 4 threads and not all 32 threads, as is the case for scalar loads. This is not officially documented, but there have been [discussions on forums](https://forums.developer.nvidia.com/t/how-to-calculate-the-bank-conflicts/374947) that expose this behaviour.

- Our kernel also executes more instructions through the FMA pipe than cuBLAS. Since for given matrix dimensions the number of FMA instructions is more or less fixed, there are instructions other than FMAs being executed on the FMA pipe by our kernel.

- `launch__waves_per_multiprocessor` is 12.8 across both kernels (minor bottleneck)

We will address these observations in the next sections.
 
### Revisitng Warp Tiling -- Pairs Layout

The forum discussions exposed that when a warp issues a vectorized load to shared memory, data is shared only across groups of four threads within that warp. This means it is not sufficient to minimize the unique data a shared-memory load pulls across the 32 threads of a warp, which is what the earlier warp tiling section did; we also need to minimize it across groups of 4 contiguous threads (tid 0..3, tid 4..7, and so on). We can stick with warp tiling, since it minimizes the number of unique values required across the whole warp, but we now also need to make sure that groups of 4 contiguous lanes within the warp access the least unique data from `A` and `B`.

This is exactly what the MAXAS layout achieves, also called the pairs layout, which originates from Scott Gray's [MAXAS SGEMM implementation](https://github.com/NervanaSystems/maxas/wiki/SGEMM). The idea behind it is that given a group of 4 contiguous thread IDs (tid 0..3 for example), we can assign them a 1×4 output of `C`, a 4×1, and so on — but the shape that minimizes the unique data to be loaded from shared memory is a 2×2 layout.

![Two 4 by 8 lane grids side by side, rows labelled A0 to A3 and columns labelled B0 to B7, each cell holding one of the 32 lane IDs of a warp. Under standard warp tiling the lanes are assigned row-major, so lanes 0 to 3 sit in a single row and need 1 unique A operand and 4 unique B operands. Under the MAXAS pairs layout the lanes are assigned down each column in pairs, so lanes 0 to 3 occupy a compact 2 by 2 region and need 2 unique A operands and 2 unique B operands](./lane-layouts.png)

This also makes a warp load more values of `A` and fewer values of `B` from shared memory than in the previous sections. Loading `A` with the same technique therefore runs into the risk of bank conflicts that `B` ran into earlier, and we will have to spread `A`'s data across all 32 banks as well.

The modification required to `tx` and `ty` to map to the pairs layout:

```c
  const int tx = ((tid >> 1) & 7) | ((tid >> 7) << 3);  // 0..15
  const int ty = (tid & 1) | (((tid >> 4) & 7) << 1);   // 0..15
```
For example, threads 0–3 map to:

| tid | tx (B) | ty (A) |
| --: | -----: | -----: |
|   0 |      0 |      0 |
|   1 |      0 |      1 |
|   2 |      1 |      0 |
|   3 |      1 |      1 |

To avoid bank conflicts on `A` and `B`:

```c
  const int n0 = tx * 4;
  const int n1 = tx * 4 + BN / 2;
  const int m0 = ty * 4;
  const int m1 = ty * 4 + BM / 2;
```

```c
  for (int k = 0; k < BK; k++) {
    *reinterpret_cast<float4*>(&a[0]) =
        *reinterpret_cast<float4*>(&As[buf][k][m0]);
    *reinterpret_cast<float4*>(&a[4]) =
        *reinterpret_cast<float4*>(&As[buf][k][m1]);
    *reinterpret_cast<float4*>(&b[0]) =
        *reinterpret_cast<float4*>(&Bs[buf][k][n0]);
    *reinterpret_cast<float4*>(&b[4]) =
        *reinterpret_cast<float4*>(&Bs[buf][k][n1]);
  }
```

And finally, since each of the threads loads different values of `A` and `B`, they will be computing different indices of `C`:

```c
  // Epilogue. acc rows 0-3 belong at m0, rows 4-7 at m1.
#pragma unroll
  for (int m = 0; m < TM; m++) {
    const int row = m < TM / 2 ? m0 + m : m1 + m - TM / 2;
    *reinterpret_cast<float4*>(&C[row * N + n0]) =
        make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
    *reinterpret_cast<float4*>(&C[row * N + n1]) =
        make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
  }
```

This kernel reports a throughput of 4.39 TFLOP/s.

**Nsight Compute Analysis**

| Metric                                                                   | double buffered | + pairs layout |
| ------------------------------------------------------------------------ | --------------- | -------------- |
| TFLOP/s                                                                  | 4.27            | **4.39**       |
| issue slot efficiency                                                    | 0.93            | 0.96           |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`                   | 402,716,997     | 268,479,454    |
| Wavefronts per SMEM load                                                 | 3               | 2              |
| `tpc__l1tex_data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_elapsed`  | 90.20%          | 69.03%         |

The pairs layout lowers the wavefronts per SMEM load to 2, matching cuBLAS, which in turn raises the issue slot efficiency to 96%.

### Eliminating additional FMA pipe instructions

For C = A × B with M = N = K = 4096, the multiply-accumulates required are 4096³ = 68,719,476,736. Counted once per warp rather than once per thread — divided by 32 — that is **2147.5M warp-level FFMA instructions**, and the problem fixes that number. cuBLAS reports ~2148M. The pairs-layout kernel reports 2160.1M: 12.6M more than the arithmetic calls for.

Those extra instructions are not FFMAs. They are integer multiplies computing addresses, and integer multiply runs on the *same* execution unit as floating-point multiply-add. Every one of them occupies a cycle an FFMA wanted. The SASS dump shows exactly three `IMAD`s in the main loop — one each in `load_tile`, `compute_tile` and `store_tile`, all of them address arithmetic.

All three can go, and the fix is the same in each case: replace an *index* that has to be scaled at runtime with a *pointer* that is only ever advanced. An add runs on the integer ALU, which is separate hardware from the FFMA unit and mostly idle here.

**`load_tile`: advance pointers instead of rebuilding addresses**

The old version rebuilt both addresses from `k0` every iteration, and `&B[(k0 + b_row) * N + b_col]` multiplies by `N` — a runtime argument the compiler cannot turn into a shift. Consecutive iterations differ by a constant, so form each address once and only add afterwards:

```c
const float* pA = &A[a_row * K + a_col];  // each thread points to its corresponding entries in  
const float* pB = &B[b_row * N + b_col];  // in the first BK slice of A and B in GMEM 
const long long stepB = static_cast<long long>(BK) * N; 

auto load_tile = [&](float4& a4, float4& b4) {
  a4 = *reinterpret_cast<const float4*>(pA);
  b4 = *reinterpret_cast<const float4*>(pB);
  pA += BK;
  pB += stepB;
};
```

**The buffer flip: one byte offset instead of two scaled indices**

`store_tile` and `compute_tile` work on alternating buffers every iteration. In the previous kernel that choice was carried by `buf`, a runtime index, so every shared-memory access had to scale it: `As[buf][k][m]` compiles to `base + buf × 4224 + …`. The `APAD` padding makes A's buffer 4224 bytes — 128 × 33, not a power of two — so that scaling cannot become a shift. It is a real `IMAD`, and it happens on both the read and the write side.

Declaring the two tiles as one struct fixes it:

```c
struct alignas(16) Tile {
  float A[BK][BM + APAD];  // transposed and padded: A[k][m]
  float B[BK][BN];         // B[k][n]
};
```

A and B now sit inside one object, so moving from buffer 0 to buffer 1 is the same byte distance for both of them — `sizeof(Tile)` — despite their different sizes. C++ guarantees it: struct fields are laid out contiguously in declaration order, and an array of structs is contiguous too. With separate `As[2]` and `Bs[2]` arrays there were two distances to track, 4224 and 4096; now there is one, and switching buffers is adding or subtracting a compile-time constant.

```c
__shared__ Tile tiles[2];
float* const wrA = &tiles[0].A[a_col][a_row]; // write buffer for A for Prologue: tile 0 into buffer 0
float* const wrB = &tiles[0].B[b_row][b_col]; // write buffer for B for Prologue: tile 0 into buffer 0
float* const rdA = &tiles[0].A[0][m0];        // read buffer for compute_tile for load into a[TM]
float* const rdB = &tiles[0].B[0][n0];        // read buffer for compute_tile for load into b[TN]
constexpr int FLIP = sizeof(Tile);
```

Those four pointers are `const`, and that is the optimisation rather than documentation: every per-thread offset — `a_col`, `a_row`, `m0`, `n0` — is folded in once, before the loop, and nothing has to be maintained across the loop's back edge. The only mutable state left is `off`, an `int` that alternates between `0` and `FLIP`.

Moving a pointer by a byte count needs one small helper, since adding to a `float*` advances by elements rather than bytes:

```c
// p moved by a byte offset. An add, where tiles[buf].A[k][m] needs a multiply.
template <typename T>
__device__ __forceinline__ T* at(T* p, int bytes) {
  return reinterpret_cast<T*>(reinterpret_cast<char*>(p) + bytes);
}
```

`store_tile` now takes `off` instead of `buf`, so selecting the buffer is an add rather than a scaled index, and the four row offsets are compile-time constants that land in the instruction's immediate field for free:

```c
  // Registers -> shared, A transposed on the way in. off is 0 or FLIP.
  auto store_tile = [&](int off, float4 a4, float4 b4) {
    float* const p = at(wrA, off);
    p[0 * (BM + APAD)] = a4.x;
    p[1 * (BM + APAD)] = a4.y;
    p[2 * (BM + APAD)] = a4.z;
    p[3 * (BM + APAD)] = a4.w;
    *reinterpret_cast<float4*>(at(wrB, off)) = b4;
  };
```

`compute_tile` does the same on the read side. Both bases are formed once at the top, so all 32 shared loads of the unrolled k-loop address off them with pure immediates:

```c
  auto compute_tile = [&](int off) {
    const float* const pa = at(rdA, off);
    const float* const pb = at(rdB, off);
#pragma unroll
    for (int k = 0; k < BK; k++) {
      *reinterpret_cast<float4*>(&a[0]) =
          *reinterpret_cast<const float4*>(&pa[k * (BM + APAD)]);
      *reinterpret_cast<float4*>(&a[4]) =
          *reinterpret_cast<const float4*>(&pa[k * (BM + APAD) + BM / 2]);
      *reinterpret_cast<float4*>(&b[0]) =
          *reinterpret_cast<const float4*>(&pb[k * BN]);
      *reinterpret_cast<float4*>(&b[4]) =
          *reinterpret_cast<const float4*>(&pb[k * BN + BN / 2]);
```

The main loop then flips the buffers by updating `off` alone — `FLIP - off` swings it between `0` and `sizeof(Tile)`, and the tile being written is always the one not being read:

```c
  int off = 0;
  for (int k0 = BK; k0 < K; k0 += BK) {
    load_tile(a4, b4);
    compute_tile(off);
    store_tile(FLIP - off, a4, b4);
    __syncthreads();
    off = FLIP - off;
  }
  compute_tile(off);  // last tile
```

This kernel reports a throughput of 4.43 TFLOP/sec, and `smsp__inst_executed_pipe_fma.sum` has dropped to 2147.5M warp instructions — matching the FFMA count the GEMM actually requires, with nothing left on the FMA pipe but the arithmetic itself.

### Split-K

The grid has 1024 tiles and the T4 runs 80 blocks at once, so without split-K, `launch__waves_per_multiprocessor` is 12.8. This leaves the last wave only partly full and wastes slots (see the Split-K section). cuBLAS also reports 12.8 waves. Since 12.8 is still considered good, filling the last wave brings only a small improvement. The benefit also varies with the matrix shape: when the block count divides evenly among the SM slots, every wave is already full.

To fill the last wave, the first 960 tiles (`n_full`), which make up 12 full waves, are computed as before. Each of the remaining 64 tiles is split along K among five blocks. This gives 320 blocks that fill 4 waves, each about a fifth as long. The total is now 1280 blocks and 16 waves, but the amount of work is still about 12.8 waves' worth.

`tile` says which tile of `C` a block works on, and `part` says which fifth of K it owns:

```c
  const int tid = threadIdx.x;
  const int block = blockIdx.x;
  const bool whole = block < n_full;
  const int tile = whole ? block : n_full + (block - n_full) / split;
  const int part = whole ? 0 : (block - n_full) % split;
  const int parts = whole ? 1 : split;
```

`first` and `last` give the block's range of `BK` slices. Since 512 isn't divisible by 5, some blocks get 102 slices and others 103:

```c
  // This block's range of K, in steps of BK.
  const int steps_total = K / BK;
  const int first = static_cast<int>(static_cast<long long>(part) * steps_total / parts);
  const int last = static_cast<int>(static_cast<long long>(part + 1) * steps_total / parts);
```

The pointers into `A` and `B` therefore start at slice `first`. The pointer into `C` depends only on the tile:

```c
  const int bx = tile % (N / BN);
  const int by = tile / (N / BN);
  A += static_cast<long long>(by) * BM * K + first * BK;
  B += static_cast<long long>(first) * BK * N + bx * BN;
  C += static_cast<long long>(by) * BM * N + bx * BN;
```

Five blocks update each split tile, so they must use `atomicAdd`. `launch()` zeroes these tiles beforehand. Whole blocks overwrite `C` directly:

```c
  if (whole) {
#pragma unroll
    for (int m = 0; m < TM; m++) {
      const int row = m < TM / 2 ? m0 + m : m1 + m - TM / 2;
      *reinterpret_cast<float4*>(&C[row * N + n0]) =
          make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
      *reinterpret_cast<float4*>(&C[row * N + n1]) =
          make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
    }
  } else {
#pragma unroll
    for (int m = 0; m < TM; m++) {
      const int row = m < TM / 2 ? m0 + m : m1 + m - TM / 2;
#pragma unroll
      for (int n = 0; n < TN; n++)
        atomicAdd(&C[row * N + (n < TN / 2 ? n0 + n : n1 + n - TN / 2)], acc[m][n]);
    }
  }
```

This kernel reaches 4.45 TFLOP/s, which is 0.45% faster than our previous kernel, 0.22% faster than cuBLAS, and 96.57% of the theoretical peak!

### Performance Summary

Every kernel below computes the same `4096³` FP32 GEMM, on the same T4, with the clock locked at 900 MHz. The baseline is the naive inner-product kernel at its best block shape (32 × 8).

| Kernel                           |  TFLOP/s | vs. naive | % of cuBLAS |
| -------------------------------- | -------: | --------: | ----------: |
| Inner product                    |     0.45 |     1.00× |       10.1% |
| Register & block tiling          |     3.01 |     6.69× |       67.8% |
| A transpose                      |     2.99 |     6.64× |       67.3% |
| &nbsp;&nbsp;+ padding            |     3.05 |     6.78× |       68.7% |
| &nbsp;&nbsp;+ conflict-free `B`  |     3.85 |     8.56× |       86.7% |
| Warp tiling                      |     3.69 |     8.20× |       83.1% |
| SMEM double buffering            |     4.27 |     9.49× |       96.2% |
| &nbsp;&nbsp;+ pairs layout       |     4.39 |     9.76× |       98.9% |
| &nbsp;&nbsp;+ pointer arithmetic |     4.43 |     9.84× |       99.8% |
| **&nbsp;&nbsp;+ split-K**        | **4.45** | **9.89×** |  **100.2%** |
| cuBLAS                           |     4.44 |     9.87× |      100.0% |

## Conclusion