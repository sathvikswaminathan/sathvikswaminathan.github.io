# GEMM kernel ladder for *Anatomy of a Fast GEMM on CUDA Cores*

Each kernel isolates one optimization from the post. All numbers in the post
are meant to come from a **Tesla T4 (`sm_75`)**, which is what Colab's free
tier hands out.

**[GUIDE.md](GUIDE.md)** is the manual: how to add a kernel, the full T4
workflow, and an in-depth tour of Nsight and every metric collected here. This
file is the map and the cheat sheet.

```
cuda/
  harness.cuh          the only header a kernel includes: CUDA_CHECK,
                       ceil_div, the Kernel struct, REGISTER_KERNEL
  harness.cu           main(): cuBLAS reference, correctness check, timing,
                       `prof` mode, and the kernel registry
  kernels/
    00_naive.cu        naive inner product
    01_smem.cu         block tiling into SMEM, 1 output/thread
    02_regtile.cu      128x128 CTA, 8x8 thread tile (+ A-transpose and
                       unroll knobs, which give the "before" kernels)
    99_cublas.cu       cuBLAS SGEMM as a ladder entry: the target to beat,
                       timed through the same path as everything else
  standalone/
    naive_inner_product.cu   the single-file version, own main(), no harness
  new_kernel.sh        scaffolds a new kernels/*.cu
  Makefile             globs kernels/*.cu; adding a file is the whole change
  metrics.txt          the Nsight metric set, grouped by the claim it checks
  probe_env.py         checks nvcc / ncu / GPU counter permission on a runtime
  colab.sh             drives a Colab T4 runtime from your terminal
  reports/             profiler output lands here
```

## TL;DR

```bash
cd cuda
./colab.sh install          # one-time: installs the Colab CLI
./colab.sh up               # provision a free-tier T4
./colab.sh probe            # confirm nvcc + whether ncu's counters are readable
./colab.sh bench            # build and run the whole ladder at 4096^3
./colab.sh ncu regtile      # profile one kernel -> reports/regtile.ncu.csv
./colab.sh down             # STOP THE SESSION
```

## The baseline

Measured 2026-12-06 on a Colab free-tier **Tesla T4**, CUDA 13 toolkit,
`-arch=sm_75`, `./gemm cublas <size> 50`, `CUBLAS_PEDANTIC_MATH`:

| size | cuBLAS ms | **TFLOP/s** | % of peak |
|---|---|---|---|
| 1024 | 0.61 | 3.50 | 43% |
| 2048 | 4.45 | 3.86 | 48% |
| **4096** | **26.9 – 28.1** | **4.89 – 5.11** | **61 – 63%** |
| 8192 | 245 – 251 | 4.37 – 4.48 | 54% |

**4096³ → ~5.0 TFLOP/s is the number to beat.** Peak FP32 on a T4 is
2560 lanes × 2 flop × 1.575 GHz (the clock actually observed under load) =
8.06 TFLOP/s, so even cuBLAS only reaches ~62% of it.

### CUDA cores only — verified, not assumed

The baseline must not be a tensor-core number or the comparison is
meaningless. Two things enforce that:

1. `99_cublas.cu` sets `CUBLAS_PEDANTIC_MATH`, which forbids every
   precision-reducing shortcut: no TF32, no FP16/BF16 down-conversion, no
   tensor-core path. This matters most if you repoint `ARCH` at an Ampere or
   newer GPU, where the default math mode can quietly pick TF32 tensor cores.
2. Confirmed on the hardware:

```
$ ./colab.sh ncu-raw cublas 2048 -- --metrics sm__inst_executed_pipe_tensor.sum,...
  volta_sgemm_128x64_nn (16, 32, 2)x(128, 1, 1), CC 7.5
    sm__inst_executed_pipe_fma.sum                           268,890,112
    sm__inst_executed_pipe_tensor.sum                                  0   <--
    sm__sass_thread_inst_executed_op_ffma_pred_on.sum      8,594,128,896
```

Zero tensor-pipe instructions. And 8,594,128,896 FFMAs against an ideal
2048³ = 8,589,934,592 is 1.0005× — cuBLAS does essentially no redundant math,
so the FLOP count in the TFLOP/s figure is honest on both sides.

Switching `CUBLAS_DEFAULT_MATH` → `CUBLAS_PEDANTIC_MATH` changed nothing
measurable on the T4, which is the expected result: Turing's tensor cores are
FP16/INT8 only and sm_75 has no TF32 path, so SGEMM was always on the FP32
CUDA cores.

You are competing against **`volta_sgemm_128x64_nn`**: a 128×64 CTA tile, 128
threads per block, and a grid of (16, 32, **2**) — that z = 2 is a split-K of
2, which is why cuBLAS pulls ahead at 4096 where a plain 128×128 tile leaves
SMs idle.

### Measurement notes, because the spread is real

- Use **50 iterations at 4096**, not 10 or 20. At 10 iterations two timings of
  the identical cuBLAS call in the same process differed by 10%.
- The T4 is a 70 W passively cooled card and it is **thermally** limited, not
  power limited (it draws ~35 W of its 70 W budget here). On a freshly
  provisioned session, four back-to-back runs gave 5.05 → 5.01 → 4.98 → 4.89
  TFLOP/s as the card went 49 °C → 55 °C. A session that had already been
  working sat at 4.6–4.7 TFLOP/s at 58–64 °C.
- So: **re-measure the baseline in the same session, at the same point in the
  thermal curve, as the kernel you are comparing.** `./gemm all` does this for
  free — it times cuBLAS and your kernels back to back in one process. A
  number from yesterday's session is worth ±9%.
- `./gemm all` prints cuBLAS twice: the reference row (timed inside
  `harness.cu`) and the `cublas` ladder row (timed through the generic path).
  They should agree. If they do not, the harness is biased and no other row on
  the table means anything.

Ladder status at 4096³, 20 iterations, same session (a warm one — read the
`vs cuBLAS` column, not the absolute TFLOP/s):

| kernel | ms | TFLOP/s | vs cuBLAS | registers |
|---|---|---|---|---|
| naive | 263.6 | 0.52 | 11% | 52 |
| smem | 141.8 | 0.97 | 20% | 41 |
| regtile_notrans | 32.3 | 4.26 | 89% | 128 |
| regtile_serial | 32.8 | 4.19 | 88% | 114 |
| regtile | 32.8 | 4.19 | 88% | 108 |
| cublas | 28.9 | 4.76 | 100% | — |

Note the three `regtile` variants are within noise of each other, and
`regtile_notrans` is nominally the *fastest*. The A-transpose and
unrolling claims do not reproduce as written on this toolkit — see
[GUIDE.md §8](GUIDE.md#8-reading-the-numbers) for how to check that with
counters before the post asserts otherwise.

## Adding a kernel

```bash
./new_kernel.sh 03_prefetch "Software Pipelining"   # -> kernels/03_prefetch.cu
$EDITOR kernels/03_prefetch.cu                      # write the kernel body
./colab.sh solo 03_prefetch 4096 20                 # build + run just this one
./colab.sh run                                      # the whole ladder
```

A kernel file contains the `__global__` function, a `launch()` that does its
own grid/block math, and one `REGISTER_KERNEL` line. `main()` lives in
`harness.cu` and is linked in; the Makefile globs `kernels/*.cu`, so nothing
central is ever edited. Details and the rules that are easy to get wrong:
[GUIDE.md §2](GUIDE.md#2-adding-a-kernel).

## Commands

### Build

```bash
make                     # ./gemm: harness + every kernel
make bin/02_regtile      # one kernel as its own binary (fast iteration)
make solo                # all of them, one binary each
make naive               # the standalone single-file kernel
make list                # build and print the ladder
make ARCH=sm_90          # a different GPU
```

`-Xptxas -v` prints registers per thread and shared memory per block on every
build. `-lineinfo` is what lets `ncu` attribute stalls back to source lines.

### Run

```bash
./gemm list                # the ladder, kernel -> section of the post
./gemm all 4096 20         # everything, 4096^3, 20 timed iterations
./gemm regtile 4096 20     # one kernel
./gemm all 1024 50         # smaller problem, for the wave-quantization section
./gemm prof regtile 4096   # profiling mode: one launch, nothing else
./bin/02_regtile prof 2048 # solo binary: kernel name optional
```

Every kernel is checked against cuBLAS before it is timed. A kernel that prints
`FAIL` is not a result. Each kernel declares the CTA tile its sizes must be a
multiple of; the harness skips it for other sizes rather than reading out of
bounds.

### Colab

```bash
./colab.sh up / status / sessions / probe / down
./colab.sh sync | build [target] | list
./colab.sh run [args...]              # ./gemm all 4096 20 by default
./colab.sh solo 02_regtile [args...]  # one kernel file, its own binary
./colab.sh bench                      # tee'd into reports/
./colab.sh naive                      # the standalone kernel
```

### Nsight

```bash
./colab.sh nsight-install             # install ncu/nsys if the image lacks them
./colab.sh ncu regtile                # metrics.txt -> reports/regtile.ncu.csv
./colab.sh ncu-all                    # ... for every registered kernel
./colab.sh ncu-quick regtile          # SOL + stalls + scheduler, to stdout
./colab.sh ncu-rep regtile            # full .ncu-rep -> reports/, for the GUI
./colab.sh ncu-raw regtile -- --set full --section SourceCounters
./colab.sh nsys                       # timeline + stats, no counters needed
./colab.sh sass [gemm|02_regtile]     # SASS -> reports/
```

Every `ncu` subcommand runs `./gemm prof <kernel> <size>`, a mode that creates
no cuBLAS handle and does no warm-up or verification, so the profiled process
contains **exactly one kernel launch** and no `--launch-skip` is needed.

Check counter permission before planning around `ncu`: `RmProfilingAdminOnly:
1` means every run fails with `ERR_NVGPUCTRPERM` and it cannot be fixed from
inside the session. `./colab.sh probe` reports it. Full explanation, metric
reference, and per-kernel recipes: [GUIDE.md §5–7](GUIDE.md#5-nsight-from-zero).

## Still to write

Kernels `04_prefetch` through `10_raster` (register double buffering, warp
tiling, vectorized SMEM loads, SMEM double buffering, padding, swizzling,
rasterization), plus the split-K and autotuning variants.
