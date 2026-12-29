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

This post walks through these optimization techniques and the reasoning behind choosing tile sizes for the NVIDIA Tesla T4. It also works through the same calculations for the H100, to show why different GPUs favor different tile sizes.

> **Note:** Tensor cores are out of scope here; the focus is entirely on kernels built on CUDA cores.

Throughout this post, we consider an FP32 matrix multiply `C = A × B`, where `A` is `M×K`, `B` is `K×N`, and `C` is `M×N`, with `M = N = K = 4096`.

Here are the numbers for both GPUs that we will keep coming back to:

|                                | T4                      | H100 SXM                |
| ------------------------------ | ----------------------- | ----------------------- |
| Architecture                   | Turing                  | Hopper                  |
| SMs                            | 40                      | 132                     |
| FP32 CUDA cores per SMSP       | 16                      | 32                      |
| FP32 FMAs per SM per cycle     | 64                      | 128                     |
| Boost clock                    | 1.59 GHz                | 1.98 GHz                |
| Peak FP32 throughput           | 8.1 TFLOPs/sec          | 67 TFLOPs/sec           |
| DRAM                           | 16 GB GDDR6, 320 GB/sec | 80 GB HBM3, 3.35 TB/sec |
| L2 cache                       | 4 MB                    | 50 MB                   |
| Registers per SM               | 65,536                  | 65,536                  |
| Max shared memory per SM       | 64 KB                   | 228 KB                  |
| Shared memory bandwidth per SM | ~64 bytes/cycle         | ~128 bytes/cycle        |
| Shared memory load latency     | ~22 cycles              | ~30 cycles              |
| Max threads per SM             | 1024                    | 2048                    |

> **TODO:** Cite a source for every number in this table (NVIDIA datasheets for the specs; Jia et al. 2019, _Dissecting the NVidia Turing T4 GPU via Microbenchmarking_, for the T4 microarchitecture numbers). Two to reconcile: Jia et al. measured the T4's no-conflict shared-memory latency at **19 cycles** (the table says ~22), and an L2 miss at about **296 cycles** (TLB hit). Either use their numbers or measure your own, and keep the traces in Eliminating Idle Slots consistent with whichever you pick.

## Table of contents

## Where the FLOPs come from

Every SM is divided into 4 subpartitions, known as SMSPs. Each SMSP has a warp scheduler that can issue one warp-wide instruction per cycle. A warp is a group of 32 threads, and each thread's position within its warp is called its lane (`0–31`). Each SMSP also has its own CUDA cores: 32 FP32 cores per SMSP on the H100, and 16 on the T4.

The number of cores per SMSP decides how long a warp occupies them. A warp-wide FMA is 32 FMAs, one per lane. The H100's 32 FP32 cores retire it in a single cycle, matching the scheduler's issue rate. The T4's 16 cores need two cycles per warp, so its scheduler can only issue an FP32 FMA every other cycle, and has to fill the gap with other work, or with another warp.

Each FP32 CUDA core executes the FMA (fused multiply-add) instruction:

```text
c = a * b + c
```

Each FMA counts as `2 FLOPs`: one multiplication and one addition. The cores are pipelined, so each one can complete one FMA, or `2 FLOPs`, every cycle.

On the T4, each SMSP therefore peaks at `2 FLOPs × 16 = 32 FLOPs` per cycle, and the whole SM at `4 × 32 FLOPs = 128 FLOPs`, or `64 FMAs`, per cycle.

On the H100, each SMSP peaks at `2 FLOPs × 32 = 64 FLOPs` per cycle, and the whole SM at `4 × 64 FLOPs = 256 FLOPs`, or `128 FMAs`, per cycle.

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

On the T4, an SM sustains a peak throughput of `64` FMAs per cycle, and each FMA needs `2` FP32 operands. For a lane to issue an FMA, its operands must already be sitting in registers. But the T4 has only 4 load/store units per SMSP (half of what Volta has), and its shared-memory pipe delivers only about `64 bytes` (`16` FP32 values) per cycle into the register file. If every FMA used unique operands, the SM would need `64 × 2 = 128` FP32 values every cycle. Those `16` loaded values must therefore be shared across all `64` FMAs, which pins the required arithmetic intensity at `64 FMAs / 16 loads = 4 FMAs` per load.

On an H100, an SM sustains `128` FMAs per cycle, which would need `128 × 2 = 256` FP32 values every cycle if there was no reuse. Its shared-memory pipe delivers about `128 bytes` (`32` FP32 values) per cycle, which pins the required arithmetic intensity at `128 FMAs / 32 loads = 4 FMAs` per load.

Interestingly, both GPUs land on the same number. The T4 has half the FP32 cores per SM, but it also has half the shared-memory bandwidth, so the ratio between the two stays the same.

![The same comparison drawn for both GPUs. On the T4 an SM has 64 FP32 lanes and the shared-memory pipe hands over 16 values per cycle: without reuse those 16 values feed only 8 FMAs and 56 lanes sit idle, while at 4 FMAs per loaded value all 64 lanes stay busy. On the H100 an SM has 128 lanes and the pipe hands over 32 values per cycle: without reuse they feed 16 FMAs and 112 lanes sit idle, and again 4 FMAs per loaded value fills every lane. Both GPUs idle 87.5% of their lanes without reuse and both land on the same required intensity of 4](./required-arithmetic-intensity.png)

Now compare this against the outer product. A single `k` step needs `M` values of `A` and `N` values of `B` in the registers. Since `M` and `N` are both far too large to fit in the register file, every CUDA thread instead computes a small `m×n` tile of the output matrix and loads only `m + n` values. Assuming `m = n`, each thread computes an `m×m` output tile from `2m` loaded values, resulting in an AI of `m² / 2m = m/2`.

Therefore, for the outer product to sustain the SM's peak throughput,

`m / 2 = 4` → `m = 8`.

This means every thread must load at least `8` values of `A` and `8` values of `B` into its registers and compute an `8×8` output tile. The register budget for this is `2m = 16` registers for the inputs plus `m² = 64` registers for the accumulators, `80` registers per thread in total. This is well under the 255-registers-per-thread limit, which is the same on both the T4 and the H100.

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

On an H100, an FFMA can be issued every cycle, so this is simply the fraction of cycles that issued an FMA. On the T4, an FFMA can only be issued every other cycle, so the most it can issue in `N` cycles is `N / 2`. Normalizing this way puts both GPUs on the same scale, where `100%` means the FMA pipe is never left waiting.

This difference has an important consequence. On an H100, every overhead slot is a cycle that could have issued an FFMA. On the T4, the scheduler has a free issue slot every other cycle while the FMA pipe is still busy with the previous warp-wide FFMA. Overhead instructions such as `LDS`, branches, and integer address math (Turing has separate INT32 cores for this) can be issued in those free slots without taking anything away from the FMAs.

Overhead slots cannot be eliminated entirely: every thread still has to load its operands, compute addresses, advance the loop, and synchronize with its peers. Their cost can only be amortized by doing more compute per overhead instruction, which is exactly what a larger thread tile gives us.

### Eliminating Idle Slots

Idle slots, on the other hand, can be reduced by writing better kernel code.

Consider the code from the previous section:

```c
for k:
    load a[0..7], b[0..7]        // 16 LDS
    64 FFMAs using a, b          // must wait for the loads
```

On the T4, a shared-memory load (`LDS`) takes about 22 clock cycles when there are no bank conflicts. Tracing one `k` step through the scheduler:

```text
cycle   0-15  : issue 16 LDS                          (16 overhead slots)
cycle  16-29  : nothing to issue: the first FFMA needs
                a0 and b0, and b0 (issued at cycle 8)
                comes back at ~30                     (~14 idle slots)
cycle  30-157 : 64 FFMAs, one every other cycle       (128 cycles of FMA work)
-------------------------------------------------------------
~158 cycles for 64 FFMAs (128 at peak)  ->  η ≈ 81%
```

On an H100, an `LDS` takes about 30 clock cycles, and one `k` step looks like this:

```text
cycle   0-15  : issue 16 LDS                          (16 overhead slots)
cycle  16-37  : nothing to issue: the first FFMA needs
                a0 and b0, and b0 (issued at cycle 8)
                comes back at ~38                     (~22 idle slots)
cycle  38-101 : 64 FFMAs                              (64 useful slots)
-------------------------------------------------------------
~102 cycles for 64 FFMAs  ->  η ≈ 63%
```

The CUDA cores are idle during these idle slots, waiting for the data to be loaded. The T4 loses fewer cycles here for two reasons: its `LDS` latency is lower, and every `k` step takes twice as many cycles of FMA work, so the same 16 `LDS` instructions are a smaller fraction of the total.

Register prefetching removes the idle slots.

> **TODO:** Add a sentence saying the traces follow a single warp, i.e. a worst case. With 4 warps per SMSP, other warps fill most of these idle slots, which is why prefetching matters most when occupancy is low. Also note that nvcc already hoists the loads for `k+1` above the FFMAs of `k` when the loop is fully unrolled (see `regtile` vs `regtile_serial` in the code), so mention the compiler does this on its own.

#### Register Prefetching

The idea is to issue the `LDS` instructions for step `k+1` _before_ running the FMAs for step `k`. When the loop reaches step `k+1`, its operands are already sitting in registers: the scheduler issues the `LDS` for step `k+2` and then immediately issues the FMAs.

```c
load a_next, b_next for k = 0
for k:
    a, b = a_next, b_next
    issue 16 LDS for k+1 → a_next, b_next
    64 FFMAs using a, b
```

On the T4, the 64 FMAs of step `k` take 128 cycles. The 16 `LDS` instructions for step `k+1` slip into the free issue slots between the FFMAs and land within about `31 + 22 = 53` cycles, so the memory load latency of step `k+1` is completely overlapped with the compute of step `k`.

```text
cycle 0: issue FFMA   → FP32 pipe busy cycles 0–1
cycle 1: issue LDS    → MIO; FP32 pipe still on the FFMA from cycle 0
cycle 2: issue FFMA   → FP32 pipe busy cycles 2–3
cycle 3: issue LDS    → MIO
...
```

Scheduler trace during step `k` on the T4:

```text
cycle   0-127 : 64 FFMAs for step k, on even cycles   (useful)
cycle   1-31  : 16 LDS for k+1, on odd cycles         (overhead, but in free slots)
                k+1's loads are back by ~53, well before cycle 128
-------------------------------------------------------------
128 cycles for 64 FFMAs  ->  η = 100%
```

On an H100, the 16 `LDS` instructions take up their own issue slots and land within about `15 + 30 = 45` cycles, while the 64 FMAs of step `k` take 64 cycles:

```text
cycle  0-15 : issue 16 LDS for k+1      (overhead)
cycle 16-79 : 64 FFMAs for step k       (useful)
              k+1's loads, issued 0-15, are back by ~45, well before cycle 80
-------------------------------------------------------------
80 cycles for 64 FFMAs  ->  η = 80%
```

Register prefetching raises η from ~81% to 100% on the T4, and from ~63% to 80% on the H100. This does not mean the T4 kernel will hit peak throughput: the trace only follows a single warp, and assumes the shared-memory pipe can keep up with all the warps on the SM, which, as we saw in register tiling, it only just can with an `8×8` tile.

Prefetching also comes at a cost. Each thread must now hold two sets of operands at once (the one it is computing with and the one it is prefetching), which increases the register budget from 80 to 96 registers per thread. This is referred to as **register double buffering**.

### Reducing Overhead Slots

Why stop at a thread tile size of 8×8? With register prefetching, an `m×n` tile needs at least `m·n + 2(m + n)` registers: `m·n` accumulators, plus two sets of `m + n` operands. On top of that come ~20–30 registers for addresses, loop counters and indices, and the hardware limit is 255 registers per thread. An 8×16 tile would need 176 registers before this overhead, still under the limit. A bigger tile has a higher arithmetic intensity, meaning we perform more FMAs per `LDS` instruction.

On an H100, fewer issue slots are then used up by `LDS`, which improves the issue-slot efficiency. On the T4, the `LDS` instructions already fit in the free slots between the FFMAs, as long as there are fewer `LDS` than FFMAs. Every tile below satisfies this, so the T4's ceiling is 100% for all of them.

| Tile  | FFMAs / k | LDS / k | Ceiling η (T4) | Ceiling η (H100) | Registers (acc + 2× operands) |
| ----- | --------- | ------- | -------------- | ---------------- | ----------------------------- |
| 4×4   | 16        | 8       | 100%           | 67%              | 16 + 16 = 32                  |
| 8×8   | 64        | 16      | 100%           | 80%              | 64 + 32 = 96                  |
| 8×16  | 128       | 24      | 100%           | 84%              | 128 + 48 = 176                |
| 16×16 | 256       | 32      | 100%           | 89%              | 256 + 64 = 320 > 255 ✗        |

So why not just use `4×4` on the T4? Because the issue slots are not the only constraint. As we saw in register tiling, the T4's shared memory can only keep up with the FMAs if every loaded value feeds at least `4` FMAs. A `4×4` tile only gives `2`, so the cores would wait on shared memory half the time. An `8×8` tile gives exactly `4`, which keeps the shared-memory pipe fully busy with no slack. An `8×16` tile gives `128 / 24 = 5.3` FMAs per load, leaving about 25% of the shared-memory bandwidth free for bank conflicts and for the stores that stage data into shared memory.

![Three panels. The first is shared by both GPUs: registers per thread grow with the tile area, from 32 at 4 by 4 to 96 at 8 by 8 to 176 at 8 by 16 to 320 at 16 by 16, which overshoots the 255-register limit and spills to local memory. The second panel is the T4, where the issue-slot efficiency ceiling is 100% for every tile because the LDS instructions fit in the free slots between the FFMAs; what rules out 4 by 4 there is shared memory, which only gets 2 FMAs per load against the 4 required. The third panel is the H100, where every LDS costs an FFMA issue slot, so the ceiling climbs from 67% to 80% to 84% to 89% and flattens out as the register bill grows](./tile-size-tradeoff.png)

On an H100, moving from an 8×8 tile to an 8×16 tile raises the issue-slot efficiency ceiling by only 4%, while consuming 80 more registers per thread. On the T4, it buys some shared-memory headroom, but nothing in terms of issue slots. A 16×16 tile doesn't fit on either GPU: 320 registers is over the limit, so the compiler would spill registers into local memory, which is per-thread storage that lives in global memory. Every access to a spilled value then needs an extra instruction:

- `STL` (store local) when the value is evicted
- `LDL` (load local) when it is needed again

These instructions add overhead slots, and waiting for the `LDL`s to return adds idle slots. That's the very problem we are trying to avoid, so choosing 16×16 would be counterproductive.

To see why 8×16 might also be problematic, let's assume a thread block (CTA) computes a 128×128 block of the 4096×4096 output matrix (we will justify this choice in the [Block Tiling](#block-tiling) section). The number of threads needed per block is:

threads per CTA = outputs per CTA / outputs per thread

For an 8×8 tile that is 16,384 / 64 = 256 threads, and for an 8×16 tile it is 16,384 / 128 = 128 threads. Including the bookkeeping registers, an 8×8 tile needs about 128 registers per thread and an 8×16 tile about 200. Both the T4 and the H100 have 65,536 registers per SM, so the numbers below are the same on both GPUs:

| Configuration     | Threads/CTA | Regs/thread | Regs/CTA | CTAs per SM (65,536 regs) | Warps/SM | Warps/SMSP |
| ----------------- | ----------- | ----------- | -------- | ------------------------- | -------- | ---------- |
| 8×8, CTA 128×128  | 256         | ~128        | 32,768   | 2                         | 16       | 4          |
| 8×16, CTA 128×128 | 128         | ~200        | 25,600   | 2                         | 8        | 2          |

The T4 can hold at most 1024 threads (32 warps) per SM, half of the H100's 2048, but neither configuration comes close to that limit. The register file runs out first.

While 8×16 slightly raises the efficiency ceiling on the H100 and adds shared-memory headroom on the T4, it does so at the cost of halving the occupancy. Each SMSP's warp scheduler would only have 2 warps to choose from. If a warp stalls, for example on a global load or at a barrier, the scheduler is more likely to have no other work to pick up, and the idle slots go up.

![With 4 warps per SMSP a stalled warp is always covered by another one, so every issue slot is filled; with only 2 warps per SMSP the same stall pattern leaves cycles where both warps are stalled and the issue slot goes idle](./warps-per-smsp.png)

So there are clear trade-offs in choosing the tile size. 8×8 is not a rule, and libraries often autotune tile sizes for each GPU and problem shape. For the rest of this blog, we will assume a thread tile size of 8×8.

### Register Bank Conflicts

> **TODO:** One or two lead-in paragraphs. Every tier we optimize has banks: the register file does too. Even with operands already in registers, an FFMA can be delayed if its source registers collide in a register bank. This is another source of idle slots that has nothing to do with memory.

#### How the Register File is Banked

> **TODO:** Explain the banking on Turing, citing the microbenchmarking paper (Jia et al., _Dissecting the NVidia Turing T4 GPU via Microbenchmarking_, 2019):
>
> - Register `Rn` lives in bank `n % 2` (2 banks, each 64 bits wide).
> - An FFMA reads 3 source registers. A conflict happens when all 3 fall in the same bank, and the instruction takes an extra cycle to read its operands.
> - The **operand reuse cache**: a `.reuse` flag on an operand keeps it cached for the next instruction in the same operand slot, so that read doesn't touch the register file at all.
> - Show one or two real SASS lines from `cuobjdump -sass`, e.g. `FFMA R10, R84.reuse, R92, R10`, and annotate the banks.
> - Say clearly that the H100's register file isn't publicly documented to the same level, so this section is T4-specific.

#### Why the Outer Product is Reuse-Friendly

> **TODO:** Explain why the 8×8 outer product suits the reuse cache. `a[i]` stays the same across the 8 FFMAs of a row (`acc[i][0..7] += a[i] * b[j]`), so the compiler can mark it `.reuse` and only `b[j]` and `acc[i][j]` are read from the register file. Note the catch: `LDS.128` writes 4 consecutive registers (`R4–R7`), so each fragment of `a` and `b` covers both banks. Where conflicts remain depends on which registers the compiler gives the accumulators.

#### Conflicts in the Compiled Kernels

> **TODO:** Show the static count of FFMAs whose 3 sources (after the reuse cache) are all in one bank, per kernel. With nvcc 13.0 I measured: `regtile`/`prefetch`/`warptile` 0%, `vectorized` ~4%, `swizzle`/`raster` ~2–3.5%, `dbuf`/`padding` ~13–15%. **Rerun with Colab's nvcc**, since this depends entirely on the compiler's register allocation.
>
> - Key point: the "most optimized" kernels got the worst allocation, purely as a side effect of `ptxas`. `dbuf` and `raster` have identical inner loops, yet for the 256 FFMAs per `k` tile where `a[i]` and `b[j]` share a bank, `ptxas` put the accumulator in the _other_ bank for 224 of them in `raster`, and in the _same_ bank for 198 of them in `dbuf`.
> - Explain why the accumulators are the only free choice: `LDS.128` fixes the banks of `a` and `b` (4 consecutive registers each), and although `STG.128` needs each `acc[i][0..3]` in 4 consecutive registers at the end, the compiler can move accumulators there for free by writing an FFMA's result to a different register than its accumulator input (e.g. `FFMA R109, R84, R90, R46`).
> - Caveats: these are static counts, not measured stalls. On the T4 the scheduler only issues an FFMA every other cycle, so a one-cycle read delay may be partly hidden; it likely matters more on the H100.
> - There's no direct Nsight counter for this that I know of. Check whether `smsp__warp_issue_stalled_dispatch_stall_per_warp_active.pct` moves between kernels, but don't claim it measures bank conflicts.
> - End by saying CUDA C gives no control over register allocation, and point forward to the SASS section.

## Warp Tiling

The `LDS` instructions we have seen so far are issued as warp-wide load instructions by the whole warp to shared memory. Each one carries the addresses requested by all 32 threads, each of which is loading data for its own `8×8` tile. The effective bandwidth with which SMEM delivers this data to the warp depends on which tiles the 32 threads are computing. If they are grouped such that the `LDS` leads to a lot of bank conflicts, that again leads to idle slots, as the `LDS` for step `k+1` can take longer than the compute in step `k`. This is what warp tiling addresses.

### Choosing the Lane Grid

Every one of the 32 threads in a warp computes a `TM × TN` = 8×8 thread tile of the output. A warp therefore computes 32 such thread tiles. How these 32 tiles are arranged within the output matrix determines which addresses are grouped into a warp's `LDS` instruction. This, in turn, determines whether the instruction is serviced by shared memory with bank conflicts, whether it can take advantage of broadcasts, and so on.

If bank conflicts occur, the `LDS` instruction takes longer to deliver all the required data, resulting in idle slots. On the other hand, if there are no bank conflicts and the data is shared across threads such that it can be broadcast, `LDS` can deliver the data much more efficiently and its latency can often be overlapped with compute. Both the T4 and the H100 have 32 shared-memory banks, each 4 bytes wide, so the analysis below holds for both.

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

Fewer unique floats is necessary but not sufficient. It sets how much data a warp needs per `k` step, but whether those floats can be read without bank conflicts depends on where each lane's 8 rows and 8 columns sit in shared memory. Note that a bank conflict can only occur between lanes of the _same_ instruction: an `LDS` reads either from the `A` tile or from the `B` tile, never both, so an `A` value and a `B` value in the same bank never conflict with each other.

With the `4×8` grid and contiguous thread tiles (lane `(lm, ln)` owns rows `8·lm … 8·lm + 7` and columns `8·ln … 8·ln + 7`), the `A` loads are conflict-free: the 8 lanes with the same `lm` read the same address (a broadcast), leaving 4 distinct addresses at offsets 0, 8, 16 and 24, which fall in 4 different banks. The `B` loads are not. The 4 lanes with the same `ln` share an address, leaving 8 distinct addresses at offsets 0, 8, 16, …, 56. Since the 64-wide warp tile spans two rows of 32 banks, offsets 0 and 32 land in the same bank, as do 8 and 40, and so on: a 2-way bank conflict on every `B` load. The [Vectorized Shared-Memory Loads](#vectorized-shared-memory-loads) section fixes this by changing how each lane's columns are laid out, without changing the 96 unique floats.

> **TODO:** Add a small figure for this: the 8 distinct `B` addresses of one `LDS` (offsets 0, 8, …, 56) drawn against the 32 banks, showing the pairs that collide. Confirm with `profile.py smem warptile`: the `LDS` wavefronts per instruction should be above the ideal for kernel 05.

### Vectorized Shared-Memory Loads

> **TODO:** Draft available in `gemm-remaining-sections-draft.md`. Points to cover:
>
> - The table separating `LDG` (global → registers), `STS` (registers → shared) and `LDS` (shared → registers), with their latencies.
> - What vectorization buys: `LDS.128` cuts the H100's 8×8 issue-slot ceiling loss (80% → 94%), which removes most of the case for 8×16. On the T4 it relieves the MIO queue.
> - Alignment and contiguity: why `A` must be transposed, and why `B`'s 8 values are split into two 4-wide chunks 32 floats apart.
> - Bank conflicts with `LDS.128`: the 4 phases of 8 lanes, a contiguous thread tile gives a 2-way conflict, the strided split is conflict-free.
> - Note that nvcc already emits `LDS.128` for kernels 03–05 on its own. The strided layout in kernel 06 is what removes the conflict. Measure with `profile.py smem warptile vectorized`.

> Every tiling level lowers the bandwidth demand on the memory level below it by reusing each fetched value across more FMAs. Register tiling and warp tiling both protect shared-memory bandwidth, from two sides: register tiling reduces how many values each thread requests per FMA, while warp tiling arranges the lanes so that serving those requests costs fewer wavefronts (via broadcast and conflict-free access). Next, we will look at block tiling, which reuses each global-memory load across the whole CTA through shared memory, cutting L2/DRAM traffic.

Until now, we have assumed that the data required by the FMAs is already available in shared memory. In the next section we will see how this is done.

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

The documented boost clock of the T4 is 1.59 GHz. With 40 SMs, each performing `128 FLOPs` per cycle, this results in a peak throughput of `40 × 128 × 1.59 GHz ≈ 8.1 TFLOPs/sec`. Its GDDR6 memory supports a bandwidth of `320 GB/sec`.

To prevent DRAM transfers from being the bottleneck, we need a minimum AI of

$$
\frac{8.1 \ \text{TFLOPs/sec}}{0.32 \ \text{TB/sec}} \approx 25 \ \text{FLOPs per byte}
$$

$$
\implies \frac{B}{4} \geq 25 \implies B \geq 100
$$

> The T4 is a 70 W card, and under a dense FP32 workload it often cannot hold its boost clock, which lowers the peak throughput and therefore the required AI. On the other hand, the achievable GDDR6 bandwidth is also lower than `320 GB/sec`, which pushes it back up. We will use `25 FLOPs per byte` as the target, and check both the actual clock and the achieved DRAM bandwidth in Nsight once we run the kernels.

The documented boost clock of the H100 SXM is 1.98 GHz, resulting in a peak throughput of `67 TFLOPs/sec`. HBM3 supports a bandwidth of `3.35 TB/sec`. The minimum AI is

$$
\frac{67 \ \text{TFLOPs/sec}}{3.35 \ \text{TB/sec}} = 20 \ \text{FLOPs per byte}
$$

$$
\implies \frac{B}{4} \geq 20 \implies B \geq 80
$$

> However, the H100's sustained clock rate is about 1.75 GHz to keep power consumption in check under dense FP32 workloads, resulting in a peak throughput of about `59 TFLOPs/sec`. This lowers the required AI to about `17.6 FLOPs per byte`. On the other hand, the achievable HBM bandwidth is also lower than `3.35 TB/sec`, which pushes it back up. We will use `20 FLOPs per byte` as a slightly conservative target.

Notice that the T4 actually needs a _higher_ arithmetic intensity than the H100. The H100 has about `8×` the FP32 compute of the T4, but about `10×` its memory bandwidth, so every byte from DRAM has to be stretched further on the T4.

For a square block tile, `B` must be at least `100` on the T4, and at least `80` on the H100.

#### Upper Limit for B

Big tile sizes require more threads, and every thread requires registers for its accumulators, inputs and other bookkeeping.

As we saw earlier, a thread with an `8×8` thread tile requires about `128` registers and produces `64` outputs. A CTA with a `B×B` block tile produces `B²` outputs. Therefore,

$$
\text{threads per CTA} = \frac{B^2}{64}
$$

$$
\text{registers per CTA} = \frac{B^2}{64} \times 128 = 2B^2
$$

Both the T4 and the H100 have `65,536` registers per SM, and the whole CTA must fit on a single SM. Therefore,

$$
2B^2 \leq 65{,}536 \implies B \leq \sqrt{32{,}768} \approx 181
$$

So for square block tiles, the final inequalities become

$$
\text{T4:} \quad 100 \leq B \leq 181
$$

$$
\text{H100:} \quad 80 \leq B \leq 181
$$

`B` also needs to divide evenly into warp tiles of `32×64`, and powers of two keep the index math to shifts and masks. The only power of two in either range is `128`. The window is narrower on the T4, but it still lands on the same tile.

#### Candidates

Here is how the different block tile sizes compare against the `25 FLOPs per byte` target on the T4 and the `20 FLOPs per byte` target on the H100:

| CTA tile    | FLOPs/byte | vs. 25 (T4) | vs. 20 (H100) | Verdict                                     |
| ----------- | ---------: | ----------: | ------------: | ------------------------------------------- |
| 32×32       |        8.0 |       0.32× |         0.40× | DRAM-bound on both                          |
| 64×64       |       16.0 |       0.64× |         0.80× | DRAM-bound without L2 help on both          |
| 64×128      |       21.3 |       0.85× |         1.07× | DRAM-bound on the T4; no margin on the H100 |
| 96×128      |       27.4 |       1.10× |         1.37× | clears both; awkward warp decomposition     |
| **128×128** |   **32.0** |   **1.28×** |     **1.60×** | **clears both, with headroom**              |
| 256×128     |       42.7 |       1.71× |         2.13× | more margin, at a price (only 1 CTA per SM) |
| 256×256     |       64.0 |       2.56× |         3.20× | cannot launch (exceeds the register file)   |

Notice that `64×128`, which nominally clears the target on the H100, falls short on the T4. And the headroom that `128×128` has is smaller on the T4 (`1.28×`) than on the H100 (`1.60×`).

> **TODO:** Answer this in a sentence or two. 96×128 needs 192 threads (6 warps), which tile it as 3×2 warp tiles of 32×64, so the warp layout itself works. The awkward parts are elsewhere: 4096 / 96 isn't an integer (so the last row of tiles needs boundary handling), the index math needs divisions by 3 instead of shifts, and 6 warps don't spread evenly over the 4 SMSPs.

Keep in mind that this assumes every byte comes from DRAM. In practice, CTAs that share rows of `A` or columns of `B` get some of their data from L2, which lowers the DRAM traffic further. The T4's L2 is only `4 MB` compared to the H100's `50 MB`, so we have less room to lean on it.

![Arithmetic intensity grows as B over 4 with the square block tile side, drawn once per GPU. On the T4 the floor is the 25 FLOPs per byte line, so B must be at least 100; on the H100 the floor is 20 FLOPs per byte and B need only reach 80. Both share the same ceiling: above B equals 181 the CTA needs more than the 65,536 registers of an SM and cannot be resident. 128 is the only power of two inside either window, landing at 32 FLOPs per byte. The ladder of candidate CTA tiles below scores each one against both targets: 32 by 32 and 64 by 64 fall short on both, 64 by 128 clears the H100 by 1.07 times but misses the T4 at 0.85 times, and 128 by 128 clears both with 1.28 times on the T4 and 1.60 times on the H100](./block-tile-bounds.png)

#### Is 128×128 the Best We Can Do?

The square tile argument assumed that shared memory was the budget. So let's check how much shared memory a `128×128` block tile actually uses. With `BK = 8` and double buffering:

$$
2 \times 8 \times (128 + 128) \times 4 \ \text{bytes} = 16 \ \text{KB per CTA}
$$

The register file allows `2` such CTAs per SM, so together they use `32 KB` of shared memory.

On the T4, an SM has at most `64 KB` of shared memory (Turing splits a `96 KB` block between L1 and shared memory), so two CTAs use half of it. Shared memory is much tighter here than on the H100. With `BK = 16`, each CTA uses `32 KB` and two CTAs fill all `64 KB`. With `BK = 32`, each CTA would use `64 KB`, and only one CTA would fit on the SM.

On an H100, the two CTAs use `32 KB` out of the `228 KB` available per SM. Even with `BK = 32`, each CTA uses only `64 KB`, or `128 KB` for two. Most of the shared memory is left unused.

So at `BK = 8`, the budget that actually limits us on both GPUs is the register file. The register file limits the _area_ of the tile, `BM · BN` (the accumulators), and not `BM + BN`. For a fixed area, a square tile still has the highest AI, but nothing forces us to keep the area fixed. Let's look at bigger tiles: `256×128` and `256×256`.

##### 256×256

Plugging `BM = BN = 256` into the formulas above,

$$
\text{threads per CTA} = \frac{256 \times 256}{64} = 1024
$$

$$
\text{registers per CTA} = 1024 \times 128 = 131{,}072
$$

This is twice the size of the SM's register file on both GPUs.

##### 256×128

Plugging `BM = 256` and `BN = 128` into the formulas,

$$
\text{threads per CTA} = \frac{256 \times 128}{64} = 512
$$

$$
\text{registers per CTA} = 512 \times 128 = 65{,}536
$$

This uses exactly the whole register file. The CTA fits, but there is no room for a second CTA on the same SM. Its 16 warps are arranged as `8×2` warp tiles of `32×64`, and it uses only `2 × 8 × (256 + 128) × 4 bytes = 24 KB` of shared memory.

Since both GPUs have the same register file, the table below holds for both. Only the shared memory available differs: `64 KB` per SM on the T4 and `228 KB` on the H100.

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
- **Small problems:** Bigger tiles mean fewer CTAs. For a `1024×1024×1024` matrix multiply, `128×128` results in 64 CTAs, while `256×128` results in only 32 CTAs. That leaves 8 of the T4's 40 SMs with nothing to do, and 100 of the H100's 132 SMs.

> TODO: also ,mention cotnention of reousrc4es across 2 CTAs on a SM as opposed to one CTA using all the SMs resources to itself

![Schematic SM timelines for the two configurations, which hold on both GPUs since each puts 16 warps on an SM. With two 128 by 128 CTAs, the barriers of CTA 0 and CTA 1 are independent and fall at different times, so whenever one CTA is waiting at a __syncthreads the other still has FFMAs to issue and the SM loses only its prologue. With one 256 by 128 CTA, all 16 warps wait at the same barrier, so every barrier, along with the prologue and the epilogue, leaves the SM with nothing to issue. A panel below compares the DRAM bandwidth each configuration needs: on the T4 128 by 128 asks for 254 GB/sec, about 80% of the 320 GB/sec GDDR6 peak, against 191 GB/sec for 256 by 128; on the H100 the same two configurations need 2.1 and 1.6 TB/sec out of 3.35 TB/sec, leaving plenty of margin](./one-cta-vs-two.png)

> **TODO:** Add an aside on how this trade-off changes on Hopper. Shared memory is one budget, spent either on depth (more pipeline stages per CTA, which hides memory latency; by Little's law, stages needed ≈ bytes per second needed × latency / bytes per stage) or on breadth (more CTAs per SM, which hides whole-CTA stalls: barriers, prologue, epilogue). The T4 kernels pick breadth because every `k` tile ends in a `__syncthreads`. Hopper GEMMs pick depth (typically one CTA per SM with 4+ stages), because warp specialization (a TMA producer warp and consumer warpgroups), per-stage mbarriers instead of CTA-wide barriers, persistent kernels and ping-pong consumer warpgroups provide what the second CTA was for. Keep it short and point to the Hopper post.

So when would `256×128` be worth giving up the second CTA? Only when the FLOPs-per-byte target no longer holds, which can happen in two ways:

- **The GEMM gets less DRAM bandwidth than we assumed.** At peak compute, the `4096³` GEMM takes about `17 ms` on the T4 and about `2 ms` on the H100. Moving `4.29 GB` in that time, `128×128` needs about `254 GB/sec` on the T4 and `2.1 TB/sec` on the H100. `256×128` needs only `191 GB/sec` and `1.6 TB/sec` respectively. On the H100, the GEMM has plenty of margin unless other kernels running at the same time eat into its share. On the T4, `254 GB/sec` is about `80%` of the `320 GB/sec` peak, which is close to what GDDR6 sustains in practice.

- **The compute rate is much higher.** FP16 tensor cores deliver about `65 TFLOPs/sec` on the T4 and about `989 TFLOPs/sec` on the H100, which raises the target to about `200` and `300 FLOPs per byte` respectively. No block tile reaches that from DRAM alone, so tensor-core kernels rely on L2 reuse and use the biggest tiles that fit, typically `128×256` or `256×128`.

On the H100, neither applies to our FP32 GEMM. On the T4, the first one is close to the edge, but the clock throttling we discussed earlier lowers the compute rate and therefore the bandwidth we need, and CTAs sharing rows of `A` and columns of `B` still get some of their data from L2. So for the rest of this blog we will assume a block tile size of `128×128`, and check the achieved DRAM throughput in Nsight to see how close to the edge we actually are.

> Block tiling lowers the bandwidth demand on global memory by reusing each value loaded into shared memory across the whole CTA. Shared memory decides how deep (`BK`) a block tile can be, but the register file decides how big (`BM × BN`) it can be. On both GPUs the register file runs out first, though on the T4 shared memory is not far behind. Within this budget, `128×128` clears the DRAM target on both GPUs, with plenty of room on the H100 and less on the T4, so we spend the remaining budget on a second CTA per SM to hide latency, rather than on a bigger tile.

### K-Tiling

For a CTA to compute a `128×128` block tile of `C`, it needs `128` rows of all `4096` columns of `A` (a **slab** of `A`) and `128` columns of all `4096` rows of `B` (a slab of `B`). At `128 × 4096` FP32 values, each slab is `2 MB`, far more than the shared memory an SM has on either the T4 or the H100. The threads of the CTA therefore load the slabs in _slices_: a slice of `A` is `128 × BK` values and a slice of `B` is `BK × 128` values, enough for `BK` steps of the outer product's rank-1 update. The CTA loops over `K / BK` such slices.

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

So on both the T4 and the H100, the lower bound is **`BK ≥ 8`**.

Just as with register prefetching, the CTA can overlap its compute on the current slices of `A` and `B` (steps `[k0, k0 + BK)`) with the transfer of the next slices (steps `[k0 + BK, k0 + 2·BK)`). This is referred to as **SMEM double buffering**, and it doubles the shared memory cost.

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

On the T4, the next slice has to pass through registers on its way to shared memory: an `LDG` brings it into registers, and an `STS` writes it to `As[nxt]` and `Bs[nxt]`. The `LDG`s are issued at the start of the `k` tile, and their results are only needed at the end, so the global-memory latency is overlapped with the `BK` rank-1 updates in between.

> On Ampere and later (A100, H100), `cp.async` copies from global memory to shared memory without going through registers.

On the T4, SMEM double buffering doesn't just double the shared memory footprint, it also adds to the register budget per thread. Turing has no instruction for copying global memory directly into shared memory (`cp.async` arrived with Ampere), so every thread loads its share of the next slice into registers with `LDG`, and only writes it to shared memory with `STS` after computing on the current slice. A slice holds `128 × BK` floats of `A` and `BK × 128` floats of `B`, so with `256` threads per CTA each thread stages `BK / 2` floats of each, or **`BK` registers per thread**, live for the entire `k` tile. At `BK = 8`, that's `2,048` floats per slice and `8` floats per thread, issued as two `LDG.128` instructions (one for `A`, one for `B`). Luckily, the `8×8` thread tile leaves room for these: `64` accumulators, `32` operand registers, `8` staging registers and about `24` for bookkeeping come to about `128` registers per thread, exactly each CTA's half of the register file (`32,768` registers for `256` threads). But that leaves no slack for a deeper slice. Registers are allocated in chunks of `8` per thread, so going from `BK = 8` to `BK = 16` adds `8` more staging registers, takes the kernel to `136`, and pushes the CTA past its half of the register file, costing us the second CTA.

Is one `k` tile of compute enough to hide the load? One `k` tile of a `128×128` CTA at `BK = 8` is `128 × 128 × 8 = 131,072` FMAs. On the T4, at `64` FMAs per cycle, that's `2,048` cycles for one CTA, or `4,096` cycles when two CTAs share the SM:

```text
cycle     0       : issue LDGs for slice t+1           (overhead, ~4 instructions)
cycle     0-4095  : BK rank-1 updates on slice t        (useful)
                    slice t+1's LDGs are back by ~300-600,
                    long before the k tile ends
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

- **T4:** `64 KB / 2 = 32 KB` per CTA
- **H100:** about `228 KB / 2 ≈ 113 KB` per CTA (Hopper reserves `1 KB` of shared memory per resident CTA for the system, which leaves `226 KB` to split between two)

Setting `2 KB × BK` against these budgets:

$$
\text{T4:} \quad 2\,\text{KB} \times BK \leq 32\,\text{KB} \implies BK \leq 16
$$

$$
\text{H100:} \quad 2\,\text{KB} \times BK \leq 113\,\text{KB} \implies BK \leq 56
$$

| `BK` | SMEM per CTA | Fits the T4's 32 KB per CTA? | Fits the H100's ~113 KB per CTA? | `k` tiles (K = 4096) |
| ---- | ------------ | ---------------------------- | -------------------------------- | -------------------- |
| 8    | 16 KB        | ✓ (half used)                | ✓                                | 512                  |
| 16   | 32 KB        | ✓ (exactly full)             | ✓                                | 256                  |
| 32   | 64 KB        | ✗                            | ✓                                | 128                  |
| 64   | 128 KB       | ✗                            | ✗                                | 64                   |

`BK` should also divide `K` and keep the slice loads in whole `LDG.128`s, which in practice means a power of two. That leaves `BK ≤ 16` on the T4 and `BK ≤ 32` on the H100.

On the T4, `BK = 16` only just fits: with double buffering, its two slices take exactly `32 KB`, the CTA's entire share of shared memory, with nothing left over. Shared memory alone would allow it, but the register file doesn't. As we saw with double buffering, each thread stages `BK` floats of the next slice in registers, so `BK = 16` adds `8` more registers per thread, pushes the CTA past its half of the register file, and costs us the second CTA.

The H100 has room to go deeper. Each CTA's `~113 KB` holds `BK = 32` (`64 KB`, or `65 KB` with padding) with plenty to spare, and a kernel that stages its slices with `cp.async` pays nothing in registers for the extra depth, so shared memory is the only limit.

A deeper `BK` is also worth more on the H100. Every `k` tile ends with a `__syncthreads` and some loop and address bookkeeping. As we saw in [Issue Slot Efficiency](#issue-slot-efficiency), on the T4 most of that bookkeeping slips into the free slots between FFMAs, but on the H100 every one of those instructions takes an issue slot from an FFMA. Going from `BK = 8` to `BK = 32` cuts the number of `k` tiles from `512` to `128`, so the H100 pays for its barriers and bookkeeping a quarter as often.

So with two CTAs sharing each SM, the bounds are:

$$
\text{T4:} \quad 8 \leq BK \leq 16 \qquad \text{H100:} \quad 8 \leq BK \leq 32
$$

On the T4, `BK = 16` sits right at the edge of each CTA's share of both shared memory and the register file, so we will use **`BK = 8`** for the rest of this blog. On the H100, `BK = 32` costs nothing in occupancy and is the better choice for a `cp.async` kernel.

![The window for BK, drawn once per GPU. Shared memory per CTA grows as 2 KB times BK with double buffering, and the floor at BK equals 8 is set by sector efficiency on the A slice. On the T4 each CTA gets half of the SM's 64 KB, so shared memory alone would allow BK equals 16 at exactly 32 KB, with nothing to spare; the register file closes that door first, because each thread stages BK floats of the next slice and the extra 8 registers push the kernel from 128 to 136 registers per thread and past the CTA's half of the register file, costing the second CTA. On the H100 each CTA gets about 113 KB, cp.async stages slices without touching registers, and BK equals 32 fits at 64 KB with room left over](./bk-window.png)

### A Transpose

Setting `BK = 8` lets every slice of `A` be loaded from global memory with `100%` sector efficiency. But the threads don't read `A` back out of shared memory in the same order they wrote it. `A` is stored row-major in GMEM, so a coalesced load brings in a few consecutive `k` values of each row. The outer product, on the other hand, needs a _column_ of `A` at every `k` step: each thread needs `8` values of `A`, one from each row of its thread tile.

If the slice is stored into SMEM in the same row-major order, `As[m][k]` sits at address `m · 8 + k`, and a thread's `8` values at step `k` are `8` floats apart. They can't be fetched with a single `LDS.128`, so each one needs its own `LDS.32`: `8` loads per `k` step instead of `2`. And across the warp, the lanes that own different rows read addresses `64` floats apart, all of which fall in the same bank.

That's a `4`-way bank conflict on every load of `A`, which raises the latency of each `LDS`, on top of the `4×` more load instructions. To fix this, `A` is typically **transposed** on its way from GMEM into SMEM, and stored as `As[k][m]` at address `k · 128 + m`. Column `k` of the `A` tile becomes row `k` of `As`, so a thread's `8` values are contiguous and come in with two `LDS.128`s. The lane groups now start `8` floats apart, in different banks, and the conflicts are gone. From the compute loop's point of view, `A` now looks exactly like `B`: one contiguous row per `k` step.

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

## Wave Quantization

> **TODO:** Explain how CTAs are scheduled in waves of (SMs × CTAs per SM): 80 on the T4, 264 on the H100. If the CTA count isn't a multiple of that, the last wave is partly empty.
>
> - 4096³ with `128×128` tiles: 1024 CTAs is 12.8 waves on the T4 (~98% efficient) and 3.88 waves on the H100 (~97%). Hardly matters.
> - 1024³: only 64 CTAs. That fills 80% of the T4's slots, and just 24% of the H100's. Most of the H100 sits idle.
> - Formula: efficiency = waves / ⌈waves⌉. Add a plot of efficiency vs matrix size for both GPUs (a sawtooth).
> - Measure: run the harness at a few sizes (e.g. 512, 1024, 1536, 2048, 4096) and compare TFLOPs/sec against the predicted efficiency.
> - Tie back to the "Small problems" bullet in One Big CTA or Two Small Ones?, and lead into split-K as the fix.

### Split-K

> **TODO:** Explain split-K: divide the `k` dimension into `S` slices, give each slice its own CTA (so `S×` more CTAs), and sum the partial `C` tiles at the end.
>
> - Two ways to reduce: `atomicAdd` into `C` (simple, but nondeterministic summation order), or write partials to a workspace and run a small reduction kernel.
> - Cost: each extra slice writes and reads a full `M×N` partial result, so it only pays off when `M×N` is small relative to `K`.
> - Example: 1024×1024×4096 on the H100 with `S = 4` gives 256 CTAs (~97% of one wave) instead of 64 (24%).
> - Measure: compare `S = 1, 2, 4, 8` on the H100-sized problem, or on the T4 with an even smaller `M×N` and a large `K`.
> - Mention stream-K (used by CUTLASS) as the more general version, and leave it for the Hopper post.

## Shared Memory Layout

> **TODO:** One-paragraph intro. Recall the 2-way conflict on the transposed stores into `As` (128-float rows, two lanes per row writing to the same bank) and introduce the two fixes: padding and swizzling.

### Padding

> **TODO:** Draft available. Points to cover:
>
> - `As[2][BK][BM + PAD]`. Why `PAD = 1` fixes the conflict but breaks `LDS.128` alignment (rows of 516 bytes).
> - `PAD = 4`: rows of 132 floats keep 16-byte alignment, and rows `k` and `k+4` are now 16 banks apart (`bank = (4k + m) mod 32`).
> - The bank table (stride 128 vs 132) and the cost: 256 bytes per CTA, negligible even on the T4.
> - Measure: STS wavefronts per instruction should drop from ~2 to 1 (`profile.py smem dbuf padding`).

### Swizzling

> **TODO:** Draft available. Points to cover:
>
> - XOR the column index with bits of the row index: physical column `m ^ ((k >> 2) << 4)`, i.e. rows 4–7 shift by 16 floats (16 banks).
> - Readers must apply the same XOR. Since only bit 4 changes, 4-float chunks move as a whole and stay aligned for `LDS.128`.
> - The comparison table (memory cost, conflicts, `LDS.128` compatibility, index math) and the figure with 128-wide, padded and swizzled tiles.
> - Why it matters later: Hopper's TMA writes dense tiles with no room for padding, and swizzles in hardware (32/64/128-byte patterns).

## Autotuning

> **TODO:** Intro. The post derived `8×8` and `128×128` from first principles, but several choices were close calls (`BK`, `8×8` vs `8×16`, `GROUP_M`, `128×128` vs `256×128`), and the best choice depends on the problem shape. Autotuning means compiling several configurations and picking the fastest by measurement. This section checks how well the paper analysis predicted the winner.

### The Search Space

> **TODO:** Describe the parameters and the constraints that prune them.
>
> - Parameters: `BM`, `BN` (64, 128, 256), `BK` (8, 16, 32), thread tile `TM×TN` (4×4, 8×8, 8×16), warp layout, `GROUP_M`, and split-K `S`.
> - Constraints from the post: registers per thread ≤ 255 (no spills), registers per CTA vs the 65,536 register file, shared memory per CTA vs the T4's 64 KB, and divisibility (warp tiles must tile the CTA tile).
> - Implementation: templated kernel, a list of valid configurations generated at compile time, and the harness timing each one. Mention how long the full sweep takes on the T4.

### Best Configurations on the T4

> **TODO:** Report the winners for a few shapes: a big square GEMM (4096³), a small one (1024³), and one or two inference-like skinny shapes (e.g. `M = 16` or `64` with `N = K = 4096`).
>
> - Table: shape, best configuration, TFLOPs/sec, and how far the post's default (`128×128`, `8×8`, `BK = 8`) is from the best.
> - Discuss where the first-principles analysis was right and where it was wrong. This is one of the most valuable paragraphs in the post.
> - Optional: compare against what cuBLAS picks (visible as the kernel name in `ncu`).

## Results

> **TODO:** Intro. Each optimization was motivated by a number computed on paper, so this section checks those numbers against the hardware. State up front which GPU the results are from. If the H100 numbers are only predictions, say so here.

### Nsight Measurements

> **TODO:** Draft available in `gemm-remaining-sections-draft.md`. Fill in:
>
> - The progression table (one row per kernel, with a link to its file): ms, TFLOPs/sec, % of peak, plus cuBLAS. Use `./gemm all 4096 20`. Compute % of peak with the _measured_ clock.
> - Prediction vs measurement for each key claim: real clock, DRAM bandwidth (~80% predicted for `128×128`), η per kernel, STS/LDS wavefronts per instruction, `long_scoreboard` drop from double buffering, L2 hit rate vs `GROUP_M`.
> - A short "what I got wrong" note for every claim that didn't hold, with your best explanation.
> - Mention that the profiles used `--clock-control none` and why.
> - One or two Nsight Compute screenshots (e.g. the memory chart or the source view with stalls).

## Going Below CUDA C: Fixing Register Bank Conflicts in SASS

> **TODO:** Intro. Register Bank Conflicts showed the problem; CUDA C can't fix it, because `ptxas` owns register allocation. This section edits the compiled SASS of the final kernel directly, using CuAssembler (which supports `sm_75`). Briefly say what SASS is, and why NVIDIA's own libraries still ship hand-tuned kernels.

### Reading the SASS

> **TODO:** The workflow and the diagnosis.
>
> - Compile to a cubin (`nvcc -cubin -arch=sm_75`), disassemble with CuAssembler into an editable `.cuasm` file, reassemble, and load the cubin from the harness with `cuModuleLoad` + `cuLaunchKernel`.
> - Walk through the inner loop of the final kernel: the `LDS.128`s, the 64 FFMAs per `k` step, `.reuse` flags, and the control codes (stall counts, yield, scoreboard barriers) at a high level.
> - Point at specific FFMAs with all 3 sources in one bank, using the conflict-counting script.

### Reordering FFMAs and Reuse Flags

> **TODO:** Explain the fix (study guide, section 6.4).
>
> - The fragment banks are fixed: `LDS.128` writes 4 consecutive registers, so `a[i]` is in bank `i mod 2` and `b[j]` in bank `j mod 2`.
> - Run each row's 8 FFMAs (`acc[i][0..7]`) back-to-back with `a[i]` in slot A and `.reuse` set. Only the first FFMA of the row then reads `a[i]` from the register file; the other 7 read just two registers and can't conflict.
> - Start each row with a `j` whose `b[j]` is in the other bank from `a[i]` (odd `j` for even `i`, and vice versa). Then none of the 64 FFMAs has all three sources in one bank.
> - Correctness rules: reorder only independent FFMAs within one `k` step, keep wait masks and stall counts on their positions, don't cross the `LDS` instructions, keep each row contiguous, check the loop-carried distance between steps, and avoid `.reuse` after a yield.
> - The rejected alternative (renaming accumulators into the other bank): `STG.128` needs each `acc[i][0..3]` in 4 consecutive registers, so a rename has to stay inside the loop and add `MOV`s afterwards. Inserting instructions is risky without control-flow support in the assembler. One paragraph on why you didn't do it this way.

### Before and After

> **TODO:** Show the result.
>
> - Conflict count before and after (from the script), and the correctness check against cuBLAS (hand-edited cubins can be silently wrong).
> - TFLOPs/sec and issue metrics (η, FMA pipe %, dispatch stalls) for nvcc's cubin vs the edited one.
> - If the gain is small on the T4, explain why (FFMA issue every other cycle, 4 warps per SMSP to hide delays) and what you'd expect on the H100. A small gain is still a valid result.

## Conclusion

> **TODO:** Draft available in `gemm-remaining-sections-draft.md`. Update it for the new sections:
>
> - One line per level of the hierarchy: register tiling, register prefetching and vectorized loads, warp tiling, block tiling, double buffering and padding/swizzling, rasterization and wave quantization, plus the SASS edit.
> - The final number: % of cuBLAS reached on the T4.
> - The CPU-engineer perspective: same answer (`8×8`, `128×128`) on two very different GPUs, but different margins.
> - What you got wrong along the way, in one or two sentences.
> - Lead-in to the next post: tensor cores on the T4.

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

> Note that `launch__waves_per_multiprocessor` is 12.8 across both kernels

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

