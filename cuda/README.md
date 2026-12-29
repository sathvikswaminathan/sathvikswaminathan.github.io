# GEMM kernel ladder — *Anatomy of a Fast GEMM on CUDA Cores*

Every kernel from the post, in the order it was built. Each one isolates a
single optimization, and all of them are timed through the same harness
against the same cuBLAS reference, so the rows of the post's summary table are
directly comparable.

Post: [Anatomy of a Fast GEMM on CUDA Cores](https://sathvikswaminathan.github.io/posts/anatomy-of-a-fast-gemm-on-cuda-cores/)

The target hardware is a **Tesla T4 (`sm_75`)**, which is what Google Colab's
free tier hands out. Nothing here is T4-specific except the tuning: `make
ARCH=sm_90` will build for another card, but the tile sizes were chosen for
the T4's register file and the numbers below will not reproduce.

```
cuda/
  colab.sh        drives a Colab T4 from your terminal: provision, sync,
                  build, run, lock clocks, profile, tear down
  Makefile        globs kernels/*.cu — adding a file is the whole change
  harness.cu      main(): cuBLAS reference, correctness check, timing, `prof`
  harness.cuh     the only header a kernel includes
  kernels/        the ladder, one optimization per file
  standalone/     single-file naive kernel, own main(), no harness
  metrics.txt     the Nsight metric set, grouped by the claim it checks
  probe_env.py    checks nvcc / ncu / counter permission on a runtime
  ncu_table.py    turns raw ncu CSV into the tables used in the post
  tools/          power_report.py, for the power-vs-throughput experiment
```

## The ladder

`TFLOP/s` is the number from the post: 4096³ FP32, T4 locked at 900 MHz, mean
of 20 timed launches. cuBLAS reaches 4.44 TFLOP/s on the same run.

| File | `./gemm` name | Post section | TFLOP/s | % cuBLAS |
| --- | --- | --- | ---: | ---: |
| `00_naive.cu` | `naive` | Inner Product | 0.45 | 10.1% |
| `01_reg_block_tiling.cu` | `reg_block_tiling` | Register & Block Tiling | 3.01 | 67.8% |
| `02_a_transpose.cu` | `a_transpose` | A Transpose | 2.99 | 67.3% |
| `03_a_transpose_no_conflicts.cu` | `a_transpose_no_conflicts` | …+ padding | 3.05 | 68.7% |
| `04_conflict_free.cu` | `conflict_free` | …+ conflict-free `B` | 3.85 | 86.7% |
| `05_warp_tiling.cu` | `warp_tiling` | Warp Tiling | 3.69 | 83.1% |
| `06_double_buffer_single_k0.cu` | `double_buffer_single_k0` | SMEM Double Buffering | 4.27 | 96.2% |
| `08_double_buffer_pairs.cu` | `double_buffer_pairs` | …+ pairs layout | 4.39 | 98.9% |
| `09_double_buffer_ptr.cu` | `double_buffer_ptr` | …+ pointer arithmetic | 4.43 | 99.8% |
| `10_double_buffer_balanced.cu` | `double_buffer_balanced` | …+ split-K | **4.45** | **100.2%** |
| `99_cublas.cu` | `cublas` | the baseline | 4.44 | 100.0% |

Two kernels are registered but sit outside the summary table:

- `naive_16x16` and `naive_8x32` in `00_naive.cu` — the block-shape sweep from
  the Inner Product section. Same kernel, different block shape.
- `07_double_buffer_double_k0.cu` — double buffering that stages two `k0`
  slices per iteration instead of one. The post's ladder continues from the
  single-`k0` version in `06`.

## Running it on Colab

`colab.sh` drives a free-tier runtime over the Colab CLI, so you build and run
from your own terminal instead of a notebook.

```bash
cd cuda
./colab.sh install                  # one-time: installs the Colab CLI via uv
./colab.sh up                       # provision a T4 session
./colab.sh probe                    # confirm nvcc, and whether ncu may read counters
COLAB_LOCK_SM=900 ./colab.sh bench  # the whole ladder at 4096^3, locked at 900 MHz
./colab.sh down                     # STOP THE SESSION — it bills idle time
```

`./colab.sh` with no arguments prints the full command list. The ones worth
knowing:

```bash
./colab.sh run [args...]            # build + ./gemm args   (default: all 4096 20)
./colab.sh solo 00_naive            # build + run ONE kernel as its own binary
./colab.sh list                     # the registered ladder
./colab.sh lock 900 / unlock        # pin the SM clock, or hand it back
./colab.sh clocks                   # current / max / supported / locked
```

Note the argument order for `solo`: the harness reads `argv[1]` as the kernel
selector, so it is `./colab.sh solo 00_naive all 4096 20`, not
`solo 00_naive 4096 20` (which looks for a kernel named "4096").

### Why the clock is locked

A T4 is a passively cooled 70 W card. It boosts to 1590 MHz and then sags
under a sustained GEMM, so an unlocked run measures the kernel and the clock
at once. 900 MHz is the highest clock that holds for the whole ladder at
4096³ — above it, cuBLAS alone throttles while the hand-written kernels hold,
which flatters every "vs cuBLAS" ratio in the table.

Locking is best effort. Every lock is read back from the driver, and the
harness samples the SM clock inside each row's own timed loop, so a lock that
was quietly undercut by the power cap shows up in the output rather than
silently biasing the result.

### Thermals move the numbers

The absolute TFLOP/s depend on where the card is on its thermal curve. Four
back-to-back runs on a fresh session gave 5.05 → 5.01 → 4.98 → 4.89 TFLOP/s as
it went 49 °C → 55 °C; a session that had been working sat lower still.

So **compare within a single run, not across sessions.** `./gemm all` times
cuBLAS and every kernel back to back in one process, which is exactly why the
ladder is run that way. A number from yesterday's session is worth ±9%.

## Running it anywhere else

The harness has no dependency on Colab. On any machine with CUDA and a GPU:

```bash
cd cuda
make                      # ./gemm — harness + every kernel
./gemm list               # the ladder
./gemm all 4096 20        # everything, 4096^3, 20 timed iterations
./gemm conflict_free 4096 20   # one kernel
make naive && ./naive     # the standalone single-file kernel
```

Every kernel is verified against cuBLAS before it is timed. A kernel that
prints `FAIL` is not a result. Each one declares the CTA tile its dimensions
must be a multiple of, and the harness skips it at other sizes rather than
reading out of bounds.

`make solo` builds `bin/<kernel>` for each kernel separately, which is the
fast way to iterate — recompiling one kernel beats recompiling the ladder.

## Profiling

Every `ncu` subcommand runs `./gemm prof <kernel> <size>`, a mode that creates
no cuBLAS handle and does no warm-up or verification, so the profiled process
contains **exactly one kernel launch** and no `--launch-skip` is needed.

```bash
./colab.sh ncu conflict_free        # metrics.txt -> reports/conflict_free.ncu.csv
./colab.sh ncu-all                  # ... for every registered kernel
./colab.sh ncu-quick conflict_free  # SOL + stalls + scheduler, to stdout
./colab.sh ncu-rep conflict_free    # full .ncu-rep for the Nsight GUI
./colab.sh sass gemm                # disassembly -> reports/
./colab.sh lsass 08_double_buffer_pairs   # SASS with source lines interleaved
```

`metrics.txt` is the metric set, with each group annotated by the claim in the
post it is meant to check. `./colab.sh ncu-check` validates every name in it
against the runtime's `ncu --query-metrics` — one bad name makes `ncu` exit
nonzero for every kernel.

Check counter permission before planning around `ncu`: `RmProfilingAdminOnly: 1`
means every run fails with `ERR_NVGPUCTRPERM` and it cannot be fixed from
inside the session. `./colab.sh probe` reports it.

## Adding a kernel

Drop a `.cu` into `kernels/`. It needs the `__global__` function, a `launch()`
that does its own grid/block math, and one `REGISTER_KERNEL` line. `main()`
lives in `harness.cu` and is linked in; the Makefile globs `kernels/*.cu`, so
nothing central is ever edited.
