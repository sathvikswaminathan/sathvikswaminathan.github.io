# Working guide: adding kernels, running on a T4, and reading Nsight

Everything in this directory exists to answer one question per kernel: *what
changed, and which counter proves it changed?* This file is the long-form
manual for that loop. `README.md` is the two-minute version.

- [1. How the harness is put together](#1-how-the-harness-is-put-together)
- [2. Adding a kernel](#2-adding-a-kernel)
- [3. Building and running](#3-building-and-running)
- [4. Running on a free-tier Colab T4](#4-running-on-a-free-tier-colab-t4)
- [5. Nsight from zero](#5-nsight-from-zero)
- [6. The metric set, line by line](#6-the-metric-set-line-by-line)
- [7. Profiling recipes per kernel](#7-profiling-recipes-per-kernel)
- [8. Reading the numbers](#8-reading-the-numbers)
- [9. Troubleshooting](#9-troubleshooting)
- [Appendix: T4 hardware constants](#appendix-t4-hardware-constants)

---

## 1. How the harness is put together

The main function is not in any kernel file. It lives once, in `harness.cu`,
and every binary in this directory links it.

```
cuda/
  harness.cuh        the ONLY header a kernel includes: CUDA_CHECK, ceil_div,
                     the Kernel struct, and REGISTER_KERNEL
  harness.cu         main(): argument parsing, allocation, the cuBLAS
                     reference, the correctness check, the timing loop, and
                     `prof` mode. Also defines the kernel registry.
  kernels/*.cu       one file per kernel: the __global__ function, a launcher
                     that does that kernel's own grid/block math, and one
                     REGISTER_KERNEL line. Nothing else.
                     99_cublas.cu is the exception that proves the rule: the
                     cuBLAS call wrapped in the same launcher signature, so
                     the target to beat is timed through the same path.
  standalone/        the single-file version from the top of the post, with
                     its own main() and no harness at all
  Makefile           globs kernels/*.cu; adding a file is the whole change
  new_kernel.sh      scaffolds a kernel file
  metrics.txt        the Nsight metric set, grouped by the claim it checks
  probe_env.py       checks nvcc / ncu / GPU counter permission on a runtime
  colab.sh           drives a Colab T4 runtime from your terminal
  reports/           profiler output lands here (gitignored)
```

### The contract

A kernel exposes exactly one thing to the harness: a launcher with the
signature

```cpp
void launch(int M, int N, int K, const float* A, const float* B, float* C);
```

Row-major, `A` is `M x K`, `B` is `K x N`, `C` is `M x N`, and the kernel
computes `C = A * B` (not `+=`). Everything else — block shape, tile sizes,
shared-memory layout, how many outputs a thread owns — is private to the file,
because the launcher is what turns those numbers into a grid. That is the whole
reason the harness can stay generic across kernels with completely different
tilings.

### Registration

Each file ends with one or more `REGISTER_KERNEL` lines:

```cpp
//              order  name       section           shape                align  launcher
REGISTER_KERNEL(22, "regtile", "Register Tiling", "128x128x8 CTA, 8x8/thread", 128,
                regtile::launch<true, true>);
```

| field | what it does |
|---|---|
| `order` | position in the ladder. The listing and the comparison table are sorted by it, because static-initializer order across translation units is not defined. Leave gaps (0, 10, 20, 21, 22) so a kernel can be slotted in later. |
| `name` | what you type: `./gemm regtile`, `./colab.sh ncu regtile`. |
| `section` | the section of the post this kernel belongs to. Printed by `./gemm list`. |
| `shape` | free-text tile parameters, for the listing. |
| `align` | sizes must be a multiple of this. None of the tiled kernels handle partial tiles, so the harness **skips** a kernel whose `align` does not divide the requested size rather than letting it read out of bounds. |
| launcher | the function pointer. Variadic tail, so a templated launcher whose argument list contains a comma does not get split into two macro arguments. |

Registration happens at static-initialization time: the `REGISTER_KERNEL` macro
declares a file-scope `bool` initialized by a call that pushes into the
registry. The Makefile globs `kernels/*.cu`, so a new file is linked in and
appears in the ladder without a single edit anywhere else.

One file may register several kernels. `02_regtile.cu` registers three, which
is how the "before" and "after" variants of one optimization stay in a single
file and share a single kernel body behind two template flags.

### Two kinds of binary

```
./gemm              harness.cu + every kernels/*.cu
./bin/02_regtile    harness.cu + kernels/02_regtile.cu only
```

`gemm` is for the comparison table: one cuBLAS reference run, every kernel
scored against it. `bin/<file>` is for iterating and for profiling — it
recompiles in seconds instead of rebuilding the ladder, and since its registry
holds one entry you can omit the kernel name (`./bin/02_regtile prof 2048`).

### `prof` mode

`./gemm prof <kernel> [size]` allocates, launches that kernel **once**, and
exits. No cuBLAS handle, no warm-up, no verification.

This exists because of how `ncu` picks a launch. In the normal path, the cuBLAS
reference, its two warm-ups and its `iters` timed calls all launch *before* any
ladder kernel, so `ncu --launch-skip 2` would profile cuBLAS, and the correct
skip count depends on `iters`. In `prof` mode the process contains exactly one
kernel launch, so every `ncu` command in this guide needs no `--launch-skip`
and no `--kernel-name` filter.

---

## 2. Adding a kernel

### The short version

```bash
./new_kernel.sh 03_prefetch "Software Pipelining"   # writes kernels/03_prefetch.cu
$EDITOR kernels/03_prefetch.cu                      # fill in the kernel body
./colab.sh solo 03_prefetch 4096 20                 # build + run just this one
./colab.sh run                                      # the whole ladder, in order
./colab.sh ncu prefetch                             # counters for it
```

The scaffold takes the ladder order from the numeric prefix (`03` → order 30),
names the namespace and the kernel after the rest of the filename, and fills in
the `REGISTER_KERNEL` line.

### The manual version

Create `kernels/NN_name.cu`:

```cpp
// NN_name -- what this changes and which claim it settles.
#include "../harness.cuh"

namespace name {

// Tiling parameters live here and nowhere else.
constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;
constexpr int NTHREADS = (BM * BN) / (TM * TN);

__global__ __launch_bounds__(NTHREADS) void kernel(int M, int N, int K,
                                                   const float* A,
                                                   const float* B, float* C) {
  ...
}

void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<<<grid, NTHREADS>>>(M, N, K, A, B, C);
}

}  // namespace name

REGISTER_KERNEL(30, "name", "Section", "128x128x8 CTA, 8x8/thread", 128,
                name::launch);
```

That is the entire change. No edit to `harness.cu`, `Makefile`, `colab.sh` or
any list.

### Rules that are easy to get wrong

- **Wrap the kernel in a namespace.** Every kernel file is its own translation
  unit now, and they are all linked into `gemm`. Two files with a file-scope
  `__global__ void kernel` would collide at link time. The namespace also keeps
  `BM`/`BK` from clashing.
- **`launch` must not be `static`** — `REGISTER_KERNEL` takes its address, and
  the registration runs in the same file, so `static` would work but makes the
  symbol invisible in SASS dumps and profiler output. Leave it with external
  linkage inside the namespace.
- **Set `align` to the real CTA tile**, i.e. `max(BM, BN, BK)` for a kernel
  with no bounds checks. Getting this wrong means silent out-of-bounds reads at
  some sizes rather than a clean skip.
- **`C = A*B`, not `+=`.** The harness memsets `C` before the correctness run,
  but `ncu` replays the kernel many times over the same buffers to collect all
  its metric passes. A kernel that accumulates into `C` produces different
  results on every replay pass, and the profiler's numbers stop meaning
  anything. (`split-K` kernels that genuinely need atomics have to zero `C`
  inside their own launcher.)
- **Keep the launcher cheap.** It runs inside the timing loop. No allocation,
  no `cudaMemset`, no synchronization unless the algorithm actually requires
  it, or you are timing that instead of the kernel.
- **If the kernel needs more than 48 KB of shared memory**, it needs an opt-in
  from the launcher (`cudaFuncSetAttribute` with
  `cudaFuncAttributeMaxDynamicSharedMemorySize`). On a T4 the per-block ceiling
  is 64 KB regardless.

### Registering several variants from one file

Use template parameters for the knob, and register each instantiation. This
keeps "before" and "after" honest — one kernel body, one flag:

```cpp
template <bool PADDED>
__global__ void kernel(...) { ... }

template <bool PADDED>
void launch(...) { kernel<PADDED><<<grid, NTHREADS>>>(...); }

REGISTER_KERNEL(40, "smem_conflict", "Bank Conflicts (before)", "...", 128,
                pad::launch<false>);
REGISTER_KERNEL(41, "smem_padded",  "Bank Conflicts",           "...", 128,
                pad::launch<true>);
```

The launcher's `<...>` contains a comma; that is fine, because
`REGISTER_KERNEL` takes the launcher as its variadic tail.

### Checking it landed

```bash
make list                 # or ./colab.sh list
```

```
ord  kernel             section                        shape                        align
0    naive              Inner Product                  32x8 block, 1 out/thread     1
10   smem               Block Tiling                   32x32x32 CTA, 1 out/thread   32
20   regtile_notrans    A Transpose (before)           128x128x8 CTA, 8x8/thread    128
21   regtile_serial     Eliminating Idle Slots (before) 128x128x8 CTA, 8x8/thread   128
22   regtile            Register Tiling                128x128x8 CTA, 8x8/thread    128
```

A kernel that prints `FAIL` in the benchmark table is not a result. Fix it
before you profile it — the counters of a wrong kernel are not interesting.

---

## 3. Building and running

```bash
make                     # ./gemm: harness + every kernel
make solo                # bin/<kernel> for every kernel file
make bin/02_regtile      # just that one
make naive               # the standalone single-file kernel
make list                # build and print the ladder
make ARCH=sm_90          # a different GPU (T4 is sm_75)
make clean
```

which is, for the ladder:

```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo -Xptxas -v -c kernels/02_regtile.cu -o kernels/02_regtile.o
nvcc -O3 -std=c++17 -arch=sm_75 harness.o kernels/*.o -o gemm -lcublas
```

Two flags matter beyond the obvious:

- `-Xptxas -v` prints **registers per thread** and **shared memory per block**
  for each kernel at compile time. These are the two occupancy budgets, and
  reading them costs nothing — you get them on every build, before you ever
  launch anything.
- `-lineinfo` embeds the line mapping that lets `ncu` attribute stalls back to
  source lines. Without it the source view in the Nsight GUI is empty. It does
  not affect optimization (unlike `-G`, which disables it entirely — never
  benchmark a `-G` build).

Running:

```bash
./gemm list                # the ladder
./gemm                     # everything, 4096^3, 20 timed iterations
./gemm all 4096 20         # same, explicit
./gemm regtile 4096 20     # one kernel
./gemm all 1024 50         # smaller problem, for the wave-quantization section
./gemm prof regtile 4096   # profiling mode: one launch, nothing else

./bin/02_regtile 4096 20   # the solo binary: same CLI, one kernel registered
./bin/02_regtile prof 2048 # name optional in a solo binary
```

Every kernel is checked against cuBLAS before it is timed. Timing excludes two
warm-up launches so the clocks have settled and the instruction cache is warm.

---

## 4. Running on a free-tier Colab T4

Free-tier Colab hands out a **Tesla T4** (`sm_75`, Turing). That is what every
number in the post is measured on. Two ways in.

### Path A — a plain notebook

Runtime → Change runtime type → **T4 GPU**. Then:

```python
!nvidia-smi
!nvcc --version
```

Get the sources onto the runtime (`git clone` your repo, or upload the `cuda/`
folder), then:

```python
%cd /content/blog/cuda
!make && ./gemm all 4096 20
```

The single-file version needs no harness at all:

```python
!make naive && ./naive
```

### Path B — drive the runtime from your terminal

`colab.sh` wraps the Google Colab CLI so you can edit locally and run remotely
without touching a browser after the first OAuth.

```bash
./colab.sh install        # uv tool install google-colab-cli (needs Python >= 3.12)
./colab.sh up             # provision a T4; first run opens a browser OAuth flow
./colab.sh probe          # GPU, nvcc, ncu, and the counter-permission check
```

Then the normal loop:

```bash
./colab.sh sync                  # push this directory to /content/gemm
./colab.sh build                 # sync + make (prints registers/thread, SMEM/block)
./colab.sh list                  # the ladder

./colab.sh run                   # ./gemm all 4096 20
./colab.sh run regtile 4096 20   # one kernel
./colab.sh solo 02_regtile       # build and run just that file's binary
./colab.sh bench                 # ./gemm all 4096 20, saved to reports/
./colab.sh naive                 # the standalone single-file kernel

./colab.sh down                  # STOP THE SESSION
```

`sync` ships the tree as one tarball — `harness.cu`, `harness.cuh`, all of
`kernels/`, `standalone/`, the `Makefile` and `metrics.txt` — because the build
needs them together. `build`/`run`/`solo` sync first, so editing a kernel
locally and re-running picks up the change.

Free-tier hours are the real budget. `./colab.sh sessions` before you walk
away; `./colab.sh down` when you are done.

### Knobs

| variable | default | meaning |
|---|---|---|
| `COLAB_SESSION` | `gemm` | session name |
| `COLAB_GPU` | `T4` | `T4`, `L4`, `A100`, `H100` (paid plans) |
| `ARCH` | `sm_75` | `-arch` passed to nvcc; `sm_90` for H100 |
| `COLAB_TIMEOUT` | `180` | idle timeout, seconds |
| `COLAB_REMOTE_DIR` | `/content/gemm` | where sources land |

```bash
COLAB_SESSION=gemm-h100 COLAB_GPU=H100 ARCH=sm_90 ./colab.sh up
```

### How the transport works

Everything goes through `colab exec` (Python on stdin) rather than `colab ssh`,
so no local ssh key is needed and it works non-interactively. Two details if
you extend the script:

- `colab exec --timeout` is an **idle** limit — how long output may stay
  silent, not a wall-clock cap. The remote wrapper streams stdout and stderr
  line by line and emits a heartbeat every ~25 s of silence, which is what
  keeps a long `nvcc` compile or an `ncu` replay from being killed mid-run.
- The remote command is base64'd before being embedded, so quoting survives,
  and the remote exit code is propagated so failures are not silent.

---

## 5. Nsight from zero

### The two tools, and which question each answers

| | Nsight **Systems** (`nsys`) | Nsight **Compute** (`ncu`) |
|---|---|---|
| scope | the whole process timeline | one kernel launch, in microscopic detail |
| answers | *where does the wall clock go?* — kernels vs memcpy vs CPU gaps, launch overhead, stream overlap | *why is this kernel slow?* — stalls, cache hits, bank conflicts, occupancy, issue efficiency |
| cost | a few percent overhead, one pass | replays the kernel many times; seconds to minutes per launch |
| needs HW counters | no | **yes** |

For this project `nsys` mostly confirms the harness is not lying about
durations. All the interesting claims — bank conflicts, stall reasons, sector
efficiency — are `ncu` territory.

### The permission problem, check this first

`ncu` reads GPU hardware performance counters, and on most cloud and
containerized GPUs that is admin-gated.

```bash
./colab.sh probe
# or, in a notebook:
!cat /proc/driver/nvidia/params | grep RmProfilingAdminOnly
!id
```

Two things decide the outcome, and you need both:

| `RmProfilingAdminOnly` | running as root? | result |
|---|---|---|
| `0` | either | `ncu` works |
| `1` | **yes** | `ncu` works — the restriction is *admin-only*, not *disabled* |
| `1` | no | every run fails with `ERR_NVGPUCTRPERM` |

**Colab reports `RmProfilingAdminOnly: 1` but runs you as uid 0, so `ncu`
works there.** Verified on a free-tier T4: counters collect fine. `probe` runs
a live `ncu` smoke test rather than guessing from the flag alone, and its
verdict is the one to trust.

If you do land somewhere with the flag set and no root, it cannot be fixed
from inside the session — it is a driver module parameter read at load time.
Use `nsys` for timings and move the counter work to a VM where you control the
driver (`options nvidia NVreg_RestrictProfilingToAdminUsers=0` in
`/etc/modprobe.d/nvidia.conf`, then reboot).

### Installing

Colab images sometimes ship `ncu`/`nsys` and sometimes do not, and when they do
it may be under `/opt/nvidia/nsight-compute/<version>/ncu` rather than on
`PATH`.

```bash
./colab.sh nsight-install    # finds them, or apt-installs them, and prints paths
```

```python
# the notebook equivalent
!which ncu nsys || ls /usr/local/cuda/bin | grep -E 'ncu|nsys'
!apt-get -qq update && apt-get -qq install -y nsight-compute nsight-systems
```

The `ncu` version must be at least as new as the driver's CUDA version for
Turing; the CUDA-12.x `ncu` is fine on a T4.

### How `ncu` actually collects data: kernel replay

The GPU has a limited number of hardware counter collection slots, far fewer
than the number of metrics you can ask for. `ncu` therefore splits the metric
list into **passes** and **replays the same kernel launch once per pass**,
saving and restoring the kernel's memory in between so each replay starts from
the same state.

Three consequences you will feel:

1. **Asking for more metrics costs linear time.** `--set full` at 4096³ is tens
   of minutes on a T4; `--set full` at 2048³ is a few minutes. The targeted
   `--metrics` list in `metrics.txt` is one or two passes.
2. **The kernel must be replay-safe** — same output every run, given the same
   inputs. `C = A*B` is. `C += A*B` is not. Neither is anything that reads a
   buffer it also writes.
3. **The reported duration is not a benchmark.** Use `./gemm` for timings and
   `ncu` for counters. They answer different questions, and `ncu`'s
   serialization and cache control perturb the former.

Useful flags around this:

- `--clock-control none` leaves the clocks alone. The default (`base`) locks
  them to base clock for reproducibility, which is great for comparing two
  profiles and bad for computing "% of peak", because you then have to compare
  against base clock. This project uses `none` and derives the real clock from
  `gpc__cycles_elapsed.avg.per_second` — a 70 W T4 does not hold its 1.59 GHz
  boost under a dense FP32 loop, and pretending otherwise inflates every
  percentage.
- `--cache-control all` (the default) flushes L1 and L2 before each replay, so
  every pass sees a cold cache. Use `--cache-control none` when you *want* the
  warm-cache behaviour of a steady-state loop.
- `--launch-count 1` profiles one launch. With `prof` mode that is the only
  launch in the process, so no `--launch-skip` is needed.
- `-k regtile` / `--kernel-name-base demangled` filter by kernel name, if you
  ever profile the normal path instead of `prof` mode.
- `--target-processes all` follows children; harmless here, necessary if you
  ever wrap the run in a shell.

### Metric naming

Nsight Compute metric names are structured, which makes them guessable once you
see the pattern:

```
   unit __ subunit_pipestage_quantity _ qualifiers . rollup . submetric
   l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
   smsp __ warp_issue_stalled_long_scoreboard _ per_warp_active . pct
```

- **unit**: `gpc` (graphics processing cluster), `sm` (streaming
  multiprocessor), `smsp` (SM sub-partition — a T4 SM has 4, each with its own
  warp scheduler), `l1tex` (the L1/texture/shared-memory unit), `lts` (an L2
  slice), `dram`, `gpu`.
- **rollup**: `.sum`, `.avg`, `.min`, `.max` across instances of that unit.
- **submetric**: `.pct_of_peak_sustained_elapsed` (against the whole kernel
  duration), `.pct_of_peak_sustained_active` (against cycles the unit was
  active), `.per_second`, `.peak_sustained`.

`elapsed` vs `active` is the distinction that trips people up: a unit that is
busy 100 % of the time it is active but only active 20 % of the kernel is at
20 % `elapsed`. For throughput ceilings you want `elapsed`; for "when this unit
runs, how close to its limit is it" you want `active`.

To see what your GPU supports:

```bash
ncu --query-metrics                 # every metric name
ncu --query-metrics-mode suffix --metrics l1tex__t_sectors   # the valid rollups
ncu --list-sets                     # basic / detailed / full / source
ncu --list-sections                 # SpeedOfLight, WarpStateStats, ...
```

### Sections and sets

A **section** is a curated page of metrics plus a layout. A **set** is a bundle
of sections.

| section | what it tells you |
|---|---|
| `SpeedOfLight` | the headline: compute throughput % and memory throughput % of peak. Where to start, always. |
| `SpeedOfLight_RooflineChart` | achieved FLOP/s vs arithmetic intensity against the roofline. |
| `ComputeWorkloadAnalysis` | per-pipe utilization (FMA, ALU, LSU, ...). Shows whether the FMA pipe is actually the bottleneck. |
| `MemoryWorkloadAnalysis` | the memory chart: requests → sectors → L1 → L2 → DRAM, with hit rates at each level. |
| `MemoryWorkloadAnalysis_Tables` | the shared-memory table, including **bank conflicts**. |
| `SchedulerStats` | warps per scheduler, eligible warps, issued instructions per cycle. |
| `WarpStateStats` | **the stall-reason histogram** — cycles each warp spent not issuing, by reason. The single most useful section for this ladder. |
| `InstructionStats` | executed instruction mix by opcode class. |
| `LaunchStats` | grid/block, registers per thread, static/dynamic SMEM, waves per SM. |
| `Occupancy` | theoretical vs achieved occupancy and what limits it. |
| `SourceCounters` | per-line sampling, needs `-lineinfo`. |

Sets: `basic` (default), `detailed` (adds WarpStateStats, SchedulerStats,
Occupancy, MemoryWorkloadAnalysis), `full` (everything, including roofline and
source), `source`.

### Output forms

```bash
ncu ... --csv                  # machine-readable, one row per metric
ncu ... --page details         # the human-readable section pages (default)
ncu ... --page raw             # every collected counter, ungrouped
ncu ... -f -o reports/regtile  # a .ncu-rep for the GUI; -f overwrites
ncu-ui reports/regtile.ncu-rep # open it (locally, after `./colab.sh ncu-rep`)
```

The GUI is worth it once per kernel: the source/SASS side-by-side view with
stall sampling attributed per line is the thing you cannot reproduce from CSV.

---

## 6. The metric set, line by line

`metrics.txt` is the project's standing metric list — one metric per line,
comments and blanks stripped by `colab.sh`. Every group exists to check a
specific claim.

### Duration and clock

```
gpu__time_duration.sum
gpc__cycles_elapsed.avg.per_second
sm__cycles_elapsed.avg
```

`gpu__time_duration.sum` is the denominator for every derived bandwidth and
FLOP rate below. `gpc__cycles_elapsed.avg.per_second` is the **achieved** clock
in Hz — divide by 1e9 for GHz and compare against the 1.59 GHz boost. On a 70 W
T4 under a dense FFMA loop, expect meaningfully less. Every "% of peak" in the
post is computed against this number, not against the spec sheet.

### Issue-slot efficiency

```
smsp__inst_executed_pipe_fma.sum
smsp__inst_executed.sum
smsp__cycles_elapsed.sum
smsp__issue_active.avg.pct_of_peak_sustained_active
sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active
sm__sass_thread_inst_executed_op_ffma_pred_on.sum
```

A T4 SM sub-partition has 16 FP32 lanes and issues a 32-thread warp
instruction over **two** cycles, so the FFMA pipe accepts at most one warp
instruction every other cycle. The ladder's efficiency metric is therefore

```
eta = smsp__inst_executed_pipe_fma.sum / (smsp__cycles_elapsed.sum / 2)
```

`eta = 1.0` means the FMA pipe never idled. `sm__pipe_fma_cycles_active...pct_of_peak_sustained_active`
is Nsight's own version of the same quantity; cross-check them.

`sm__sass_thread_inst_executed_op_ffma_pred_on.sum` counts FFMAs at thread
granularity. For an honest GEMM it should come out to exactly `M*N*K`, and
`2 * that / duration` should reproduce the TFLOP/s the harness printed. If it
is higher, the kernel is doing redundant work; if the rates disagree, something
in the timing is wrong.

### Where the idle slots go

```
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct
smsp__warp_issue_stalled_barrier_per_warp_active.pct
smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct
smsp__warp_issue_stalled_dispatch_stall_per_warp_active.pct
smsp__warp_issue_stalled_not_selected_per_warp_active.pct
```

These are the stall reasons, as a percentage of cycles a warp was resident but
not issuing. The ones that matter here:

| stall | meaning | the fix in this ladder |
|---|---|---|
| `long_scoreboard` | waiting on a **global/local memory** dependency (LDG). | tiling into SMEM, better reuse, prefetch |
| `short_scoreboard` | waiting on a **shared-memory or MIO** dependency (LDS). | unroll so the next LDS issues before the current FFMAs retire; double buffering |
| `barrier` | waiting at `__syncthreads()` for siblings. | fewer barriers, double buffering so you need one instead of two |
| `mio_throttle` | the memory-IO instruction queue is full — too many LDS/LDG in flight relative to math. | raise the register tile so each loaded value feeds more FMAs; vectorize to `LDS.128` |
| `dispatch_stall` | the pipe the instruction needs is busy. | usually benign at high eta; it means you are near the issue limit |
| `not_selected` | the warp was eligible but another won the round-robin. | **this is the good stall.** High `not_selected` with high eta means the scheduler has more work than slots. |

The per-kernel story the ladder is meant to show: `naive` is
`long_scoreboard`-dominated, `smem` moves it to `mio_throttle`/`barrier`,
`regtile_serial` is `short_scoreboard`-dominated, and `regtile` converts most
of it into `not_selected`.

### Shared-memory bank conflicts

```
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum
smsp__inst_executed_op_shared_ld.sum
smsp__inst_executed_op_shared_st.sum
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
```

Shared memory on a T4 has 32 banks of 4 bytes. A warp's shared access is
serviced in **wavefronts**; a conflict-free 32-lane access is one wavefront, an
n-way conflict costs n.

```
wavefronts per instruction = l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
                           / smsp__inst_executed_op_shared_ld.sum
```

`1.0` is conflict-free. (A `LDS.128` vector load is legitimately more than one
wavefront because it moves more data — compare like for like, or use the
`bank_conflicts` counters directly, which are zero when there is no conflict.)

This is the metric that separates `regtile_notrans` from `regtile`: storing the
A slice as `As[m][k]` makes the four lanes that own different rows hit the same
bank, a 4-way conflict on every load; `As[k][m]` makes them contiguous.

### Global memory coalescing

```
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum
l1tex__t_requests_pipe_lsu_mem_global_op_st.sum
```

A sector is 32 bytes. A warp instruction becomes one or more *requests*, each
of which touches some number of *sectors*.

```
sectors per request = sectors / requests
```

`4.0` is a perfectly coalesced 128-byte warp load. Higher means the warp is
touching more cache lines than it needs — the symptom of a strided or
transposed access pattern. This is the counter behind the "BK must be at least
8" argument: with `float4` loads, 32 lanes × 16 B = 512 B = 4 requests of 4
sectors each.

### DRAM traffic

```
dram__bytes_read.sum
dram__bytes_write.sum
dram__throughput.avg.pct_of_peak_sustained_elapsed
```

`(bytes_read + bytes_write) / gpu__time_duration.sum` is achieved bandwidth,
against ~320 GB/s of peak. For a 128×128 CTA tile at 4096³ the post predicts
roughly 254 GB/s of traffic — this is where that is checked. `dram__bytes_read`
also tells you the effective reuse factor: a GEMM that reads
`2 * M*K*4` bytes has perfect tile reuse; naive reads vastly more.

### L2 and occupancy

```
lts__t_sector_hit_rate.pct
sm__warps_active.avg.pct_of_peak_sustained_active
launch__registers_per_thread
launch__shared_mem_per_block_static
launch__occupancy_limit_registers
```

`lts__t_sector_hit_rate.pct` is the L2 hit rate, which is the thing CTA
rasterization (`GROUP_M`) is supposed to move: reordering which CTAs run
together changes how much of B is still in L2 when the next row of CTAs asks
for it.

`sm__warps_active...` is **achieved** occupancy. Compare it against the
theoretical limit from `launch__occupancy_limit_registers` and the register
count. For the 128×128 kernel the target is 2 CTAs per SM, 8 warps per SM, 2
warps per sub-partition — low by CUDA-tutorial standards and entirely fine,
because the register tile gives each warp enough independent FFMAs to hide
latency without more warps. Occupancy is a means, not a goal.

---

## 7. Profiling recipes per kernel

Every recipe below profiles through `./gemm prof <kernel> <size>`, which puts
exactly one kernel launch in the process.

### The standard sweep

```bash
./colab.sh ncu regtile            # metrics.txt at 4096 -> reports/regtile.ncu.csv
./colab.sh ncu smem 2048          # a different size
./colab.sh ncu-all                # every registered kernel, one CSV each
```

`ncu-all` reads the kernel names straight out of the `REGISTER_KERNEL` lines,
so a kernel you added five minutes ago is included automatically. Output lands
in `reports/<kernel>.ncu.csv`, one file per kernel, same metric set — which is
exactly the shape you want for a comparison table.

The underlying command, if you are in a notebook or an ssh session:

```bash
ncu --target-processes all --clock-control none --launch-count 1 \
    --metrics $(grep -vE '^[[:space:]]*(#|$)' metrics.txt | paste -sd,) \
    --csv ./gemm prof regtile 4096 > reports/regtile.ncu.csv
```

### Quick look, no files

```bash
./colab.sh ncu-quick regtile      # SOL + warp stalls + scheduler + occupancy + memory
```

```bash
ncu --set detailed --section WarpStateStats --section SchedulerStats \
    ./gemm prof regtile 4096
```

Start here when a kernel is unexpectedly slow. `SpeedOfLight` tells you whether
you are compute- or memory-limited; `WarpStateStats` tells you what the warps
were waiting for.

### Targeted questions

```bash
# bank conflicts only — fast, one pass
ncu --metrics \
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,\
smsp__inst_executed_op_shared_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    ./gemm prof regtile_notrans 4096

# coalescing only
ncu --metrics \
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum \
    ./gemm prof smem 4096

# DRAM bandwidth only
ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum \
    ./gemm prof naive 4096
```

Or through the wrapper, which passes anything after `--` straight to `ncu`:

```bash
./colab.sh ncu-raw regtile 4096 -- --set full --section SourceCounters
./colab.sh ncu-raw regtile -- --metrics dram__bytes_read.sum --csv
```

### The full report, for the GUI

```bash
./colab.sh ncu-rep regtile        # defaults to size 2048; --set full is slow
./colab.sh ncu-rep regtile 4096   # if you have the minutes
ncu-ui reports/regtile.ncu-rep    # locally
```

`--set full --import-source yes` is what produces the source/SASS view with
per-line stall attribution — the screenshots the Results section wants. It
defaults to 2048 because `--set full` replays the kernel once per metric pass
and 4096³ turns that into tens of minutes.

### Comparing two kernels

This is the whole point of the before/after pairs. Collect both with the same
metric set and diff:

```bash
./colab.sh ncu regtile_notrans
./colab.sh ncu regtile
# both in reports/, same rows, one column of values each
```

In the GUI, open one report and use **File → Add Baseline** with the other;
every metric then shows a delta against the baseline.

### Timeline, no counters needed

```bash
./colab.sh nsys                   # ./gemm all 4096 5 under nsys
nsys profile --stats=true -o reports/gemm ./gemm all 4096 5
nsys stats reports/gemm.nsys-rep  # re-print the summary tables later
```

Gives per-kernel durations, the memcpy breakdown and the CPU-side gaps, but no
counter metrics — no eta, no bank conflicts. This is the fallback when `probe`
reports the counters are locked.

### SASS

```bash
./colab.sh sass                   # the linked binary: every kernel -> reports/gemm.sass
./colab.sh sass 02_regtile        # just that translation unit
make gemm.sass                    # locally; cuobjdump -sass
make kernels/02_regtile.cfg.sass  # nvdisasm -c, with control flow
```

This is the input to the register-bank-conflict analysis and the CuAssembler
section. What to look for: the ratio of `FFMA` to `LDS`, whether the `LDS` for
step k+1 appears *above* the `FFMA`s of step k (software pipelining the
compiler did for you), and whether the loads are `LDS.128` or four `LDS.32`.

---

## 8. Reading the numbers

A workable order of operations when a kernel disappoints:

1. **Is it correct?** `pass` in the harness table. A `FAIL` kernel's counters
   are noise.
2. **Registers and SMEM**, from `-Xptxas -v` at build time. If registers per
   thread crossed a cliff (255, or whatever drops you below the CTA count you
   designed for), nothing downstream will make sense. Cross-check with
   `launch__registers_per_thread` and `launch__occupancy_limit_registers`.
3. **SpeedOfLight.** Compute % and memory % of peak. Both low is the
   interesting case — it means the kernel is latency-bound rather than
   throughput-bound, and the stall histogram is where to go next.
4. **WarpStateStats.** Pick the top stall reason and map it through the table
   in §6. `not_selected` at the top is the good outcome.
5. **The specific counter for the specific claim.** Bank conflicts for a layout
   change, sectors/request for an access-pattern change, `lts__t_sector_hit_rate`
   for a rasterization change, `dram__bytes_read` for a tiling change.
6. **Derive the rate yourself and check it against the harness.**
   `2 * M*N*K / gpu__time_duration` should match the TFLOP/s the benchmark
   printed, modulo the profiler's cold caches.

Useful sanity numbers for a T4, so you know when to be suspicious:

- Peak FP32 ≈ **8.1 TFLOP/s** at the 1.59 GHz boost clock
  (2560 lanes × 2 flop × 1.59 GHz). Under load the card sits at 1575 MHz, for
  a real ceiling of **8.06 TFLOP/s**. Compute it from
  `gpc__cycles_elapsed.avg.per_second` rather than the spec sheet.
- Peak DRAM ≈ **320 GB/s**.
- The ridge point is therefore around **25 FLOP/byte** — a naive GEMM at 0.5
  FLOP/byte is nowhere near it, and a 128×128 tile with an 8×8 register tile is
  comfortably past it.
- **cuBLAS SGEMM at 4096³ is ~5.0 TFLOP/s**, about 62% of peak (measured; see
  [README](README.md#the-baseline)). It picks `volta_sgemm_128x64_nn` — a
  128×64 tile with split-K 2 — and executes zero tensor-core instructions, so
  it is a fair CUDA-core comparison. The ladder's job is to close the gap to
  it, not to beat it.
- Thermals move this by ~9%: a cold T4 gives 5.05 TFLOP/s, the same card at
  64 °C gives 4.6. Always compare against a baseline measured in the same
  session, which is what `./gemm all` does by construction.

---

## 9. Troubleshooting

| symptom | cause / fix |
|---|---|
| `ERR_NVGPUCTRPERM` | Counters are admin-gated. Not fixable inside the session; see §5. Use `nsys`. |
| `ncu: command not found` | `./colab.sh nsight-install`, or look under `/opt/nvidia/nsight-compute/*/ncu`. |
| `./gemm` prints `needs a multiple of N` | The kernel's `align` does not divide the size. Run a compatible size, or add edge handling and lower `align`. |
| duplicate symbol at link time | Two kernel files with the same namespace, or a `__global__` at file scope. Wrap every kernel in its own namespace. |
| a new kernel does not appear in `list` | It is in `kernels/`, ends in `.cu`, and has a `REGISTER_KERNEL` line? Then `make clean && make` — the glob is evaluated when make starts. |
| `no kernels registered` | You linked `harness.cu` without any kernel file. |
| `undefined reference to kernel_registry()` | You compiled a kernel file without `harness.cu`. Use `make bin/<file>`, not `nvcc kernels/<file>.cu`. |
| ncu numbers that drift run to run | `--clock-control none` lets the clock float. That is deliberate (see §5) — derive % of peak from the measured clock, or switch to `--clock-control base` when comparing two profiles directly. |
| ncu takes forever | `--set full` replays per pass. Drop to `--metrics` from `metrics.txt`, or profile at 2048³. |
| Colab session dies mid-run | Free-tier idle/wall limits. `./colab.sh up` re-provisions; `build`/`run` re-sync automatically. |
| the timing table is implausibly fast | The kernel was optimized away or wrote nothing. Check the `check` column, and that `C` is actually written. |

---

## Appendix: T4 hardware constants

| | |
|---|---|
| chip / arch | TU104, Turing, compute capability **7.5** (`sm_75`) |
| SMs | 40 |
| FP32 lanes | 64 per SM (4 sub-partitions × 16), 2560 total |
| warp schedulers | 4 per SM, one per sub-partition |
| FFMA issue | one warp instruction per sub-partition every **2** cycles |
| boost clock | 1590 MHz (sustained is lower; it is a 70 W card) |
| peak FP32 | ≈ 8.1 TFLOP/s |
| memory | 16 GB GDDR6, ≈ 320 GB/s |
| L2 | 4 MB |
| L1 / shared | 96 KB unified per SM; shared capped at 64 KB per SM and per block |
| shared banks | 32 × 4 B |
| registers | 65536 × 32-bit per SM, max 255 per thread |
| max warps / SM | 32 (1024 threads), max 16 blocks per SM |
| sector size | 32 B |

Turing's 32-warp-per-SM ceiling is half of Volta's, which is why occupancy
numbers for the same kernel look different from what Ampere-era blog posts
report. Tensor cores exist on this chip but the post is explicitly about the
FP32 CUDA cores, so none of the kernels touch them.
