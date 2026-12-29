// main() for every kernel binary in this directory.
//
//   ./gemm                      run every registered kernel at 4096^3
//   ./gemm all 4096 20          every kernel, size 4096, 20 timed iterations
//   ./gemm regtile 4096 20      one kernel by name
//   ./gemm list                 print the ladder
//   ./gemm prof regtile 4096    profiling mode: warm-ups + ONE profiled launch
//   ./gemm soak regtile 4096 60 soak mode: that kernel alone for 60 seconds
//
// This file is linked into `gemm` (which also links every kernels/*.cu, so the
// registry holds the whole ladder) and into each solo binary `bin/<kernel>`
// (which links exactly one kernel, so the registry holds one entry and the
// kernel name can be omitted everywhere).
//
// `prof` exists because the normal path runs the cuBLAS reference, its
// warm-ups, and its timed loop *before* the ladder kernel ever launches, so
// counting launches to reach the kernel you want is hopeless. In `prof` mode
// no cuBLAS handle is created and nothing is verified: the process runs
// kWarmupLaunches warm-ups of the one kernel and then the launch to profile,
// so ncu needs no name filter and skips a fixed, known number of launches.
#include <cublas_v2.h>
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>

#include "harness.cuh"

#define CUBLAS_CHECK(call)                                                    \
  do {                                                                        \
    cublasStatus_t _s = (call);                                               \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                        \
      fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__,         \
              (int)_s);                                                       \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------
std::vector<Kernel>& kernel_registry() {
  static std::vector<Kernel> reg;
  return reg;
}

bool register_kernel(const Kernel& k) {
  kernel_registry().push_back(k);
  return true;
}

// Static initializers run in an unspecified order across translation units, so
// the ladder is sorted explicitly before anything is printed.
static const std::vector<Kernel>& ladder() {
  static bool sorted = false;
  std::vector<Kernel>& reg = kernel_registry();
  if (!sorted) {
    std::sort(reg.begin(), reg.end(), [](const Kernel& a, const Kernel& b) {
      if (a.order != b.order) return a.order < b.order;
      return strcmp(a.name, b.name) < 0;
    });
    sorted = true;
  }
  return reg;
}

static const Kernel* find_kernel(const std::string& name) {
  for (const Kernel& k : ladder())
    if (name == k.name) return &k;
  fprintf(stderr, "unknown kernel '%s'; try `list`\n", name.c_str());
  return nullptr;
}

// A size that is not a multiple of a kernel's CTA tile reads out of bounds
// rather than failing, because none of the tiled kernels handle partial tiles.
static bool size_ok(const Kernel& k, int M) { return M > 0 && M % k.align == 0; }

static bool is_int(const char* s) {
  if (!s || !*s) return false;
  for (const char* p = s; *p; p++)
    if (*p < '0' || *p > '9') return false;
  return true;
}

// ---------------------------------------------------------------------------
// cuBLAS reference. cuBLAS is column-major, so computing C = A*B for row-major
// data means asking it for C^T = B^T * A^T, which is the same bytes in memory.
// ---------------------------------------------------------------------------
static void cublas_sgemm(cublasHandle_t handle, int M, int N, int K,
                         const float* A, const float* B, float* C) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B,
                           N, A, K, &beta, C, N));
}

// ---------------------------------------------------------------------------
// Correctness. Values are small integers so the FP32 sums are exact up to the
// point where the magnitudes start to matter; a relative tolerance of 1e-4 is
// loose enough for a different summation order and tight enough to catch a
// kernel that drops or duplicates a tile.
// ---------------------------------------------------------------------------
static bool verify(const std::vector<float>& got, const std::vector<float>& ref,
                   int N, const char* name) {
  const float tol = 1e-4f;
  int bad = 0;
  for (size_t i = 0; i < got.size(); i++) {
    float d = fabsf(got[i] - ref[i]);
    float r = d / fmaxf(1.0f, fabsf(ref[i]));
    if (r > tol) {
      if (bad < 5) {
        fprintf(stderr, "  %s: mismatch at (%zu,%zu): got %.3f want %.3f\n",
                name, i / N, i % N, got[i], ref[i]);
      }
      bad++;
    }
  }
  if (bad)
    fprintf(stderr, "  %s: %d / %zu elements wrong\n", name, bad, got.size());
  return bad == 0;
}

// ---------------------------------------------------------------------------
// SM clock sampling.
//
// Unless something outside this process pinned the clock (`colab.sh lock`,
// or `nvidia-smi -lgc` where the runtime permits it), every row of the table
// was produced at whatever frequency the chip happened to be running at. A
// single clock figure for the whole process cannot express that: cuBLAS runs
// first, off a cold idle GPU and on boost clocks, and the ladder below it runs
// after minutes of sustained GEMM with the clocks sagged -- and cuBLAS is the
// row every other row is divided by. Sampling the clock inside each timed
// region separately, the cuBLAS reference included, keeps that difference
// visible rather than silently folding it into the comparison.
//
// This column is also how a lock gets audited. A 70 W T4 will accept a lock it
// cannot hold: the driver takes the request, the power cap undercuts it once
// the GEMM starts, and nothing says so. Identical SM MHz down the column is
// the evidence that the lock held; a spread means it did not, whatever
// nvidia-smi reported at the time.
//
// NVML is dlopen'd rather than linked. libnvidia-ml.so.1 ships with the
// driver, not with the CUDA toolkit, so linking it would make the build
// depend on the stub library being present. When it cannot be loaded the
// column just prints "-".
// ---------------------------------------------------------------------------
namespace clockmon {

using Device = void*;  // nvmlDevice_t is an opaque pointer.

enum { CLOCK_SM = 1, CLOCK_ID_CURRENT = 0 };

static int (*p_init)();
static int (*p_shutdown)();
static int (*p_by_pci)(const char*, Device*);
static int (*p_by_index)(unsigned, Device*);
static int (*p_clock)(Device, int, int, unsigned*);

static Device device = nullptr;

// Call once, before any timing. Returns false if NVML is unusable, after
// which every sample is silently skipped.
static bool init() {
  void* lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
  if (!lib) lib = dlopen("libnvidia-ml.so", RTLD_LAZY);
  if (!lib) return false;

  auto sym = [lib](const char* n) { return dlsym(lib, n); };
  p_init = (int (*)())sym("nvmlInit_v2");
  if (!p_init) p_init = (int (*)())sym("nvmlInit");
  p_shutdown = (int (*)())sym("nvmlShutdown");
  p_by_pci = (int (*)(const char*, Device*))sym("nvmlDeviceGetHandleByPciBusId_v2");
  p_by_index = (int (*)(unsigned, Device*))sym("nvmlDeviceGetHandleByIndex_v2");
  p_clock = (int (*)(Device, int, int, unsigned*))sym("nvmlDeviceGetClock");
  if (!p_init || !p_clock || (!p_by_pci && !p_by_index)) return false;
  if (p_init() != 0) return false;

  // NVML enumeration order is not CUDA's, so resolve by PCI bus id and fall
  // back to index 0 only if that fails (which on a one-GPU runtime is the
  // same device anyway).
  int cuda_dev = 0;
  char bus[64] = {0};
  if (p_by_pci && cudaGetDevice(&cuda_dev) == cudaSuccess &&
      cudaDeviceGetPCIBusId(bus, sizeof(bus), cuda_dev) == cudaSuccess) {
    if (p_by_pci(bus, &device) != 0) device = nullptr;
  }
  if (!device && p_by_index && p_by_index(0, &device) != 0) device = nullptr;
  if (!device) {
    if (p_shutdown) p_shutdown();
    return false;
  }
  return true;
}

struct Sample {
  unsigned median = 0, lo = 0, hi = 0;
  int n = 0;
  bool ok() const { return n > 0; }
};

// Polls the current SM clock on a side thread for the duration of a timed
// region. The polling is host-side and the region is GPU-bound, so it does
// not perturb what it measures.
class Sampler {
 public:
  void start() {
    samples_.clear();
    if (!device) return;
    stop_.store(false);
    worker_ = std::thread([this] {
      // Sample first, test the flag second, so even a region shorter than one
      // poll interval yields a reading.
      do {
        unsigned mhz = 0;
        if (p_clock(device, CLOCK_SM, CLOCK_ID_CURRENT, &mhz) == 0 && mhz)
          samples_.push_back(mhz);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      } while (!stop_.load());
    });
  }

  Sample stop() {
    if (worker_.joinable()) {
      stop_.store(true);
      worker_.join();
    }
    Sample s;
    if (samples_.empty()) return s;
    std::sort(samples_.begin(), samples_.end());
    s.n = int(samples_.size());
    s.lo = samples_.front();
    s.hi = samples_.back();
    s.median = samples_[samples_.size() / 2];
    return s;
  }

 private:
  std::thread worker_;
  std::atomic<bool> stop_{false};
  std::vector<unsigned> samples_;  // worker-only until join()
};

}  // namespace clockmon

// ---------------------------------------------------------------------------
// Timing. kWarmupLaunches launches run first and are not measured: they are
// issued and synced before the start event is recorded, so the clocks have
// settled and the instruction cache is warm by the time the timed region
// opens, and no warm-up can land inside it. Only the `iters` launches between
// the two events are timed, and the reported ms is their average.
// ---------------------------------------------------------------------------
struct Timing {
  float ms;
  double tflops;
  clockmon::Sample clk;
};

// Templated on the callable rather than taking a LaunchFn, so the cuBLAS
// reference -- whose launcher needs a handle, and so has to be a lambda -- is
// timed and clock-sampled by exactly the same code as the ladder kernels.
template <typename Launch>
static Timing time_launch(Launch&& launch, int M, int N, int K, const float* A,
                          const float* B, float* C, int iters) {
  for (int i = 0; i < kWarmupLaunches; i++) launch(M, N, K, A, B, C);
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  clockmon::Sampler clk;
  CUDA_CHECK(cudaEventRecord(start));
  clk.start();
  for (int i = 0; i < iters; i++) launch(M, N, K, A, B, C);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  clockmon::Sample s = clk.stop();

  float ms;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaGetLastError());

  ms /= iters;
  return {ms, 2.0 * M * N * K / (ms * 1e-3) / 1e12, s};
}

// "1395" / "1395*" when the clock moved by more than 5% inside the region
// (so the median is standing in for a range), "-" when NVML is unavailable.
static const char* clock_str(const clockmon::Sample& s) {
  static char buf[16];
  if (!s.ok()) return "-";
  bool spread = s.hi - s.lo > s.median / 20;
  snprintf(buf, sizeof(buf), "%u%s", s.median, spread ? "*" : "");
  return buf;
}

// Throughput divided by the clock that produced it: the clock-independent
// twin of the TFLOP/s column: the column to read when comparing two rows that
// ran at different frequencies, which is every run where the clock was not
// pinned, and every run where a pin was requested and the power cap undercut
// it. "-" when NVML gave us no clock to divide by.
static const char* per_ghz_str(double tflops, const clockmon::Sample& s) {
  static char buf[16];
  if (!s.ok() || !s.median) return "-";
  snprintf(buf, sizeof(buf), "%.2f", tflops / (s.median / 1000.0));
  return buf;
}

// ---------------------------------------------------------------------------
// Profiling mode: allocate, run the same kWarmupLaunches warm-ups the timed
// path runs, launch once more, exit. The only kernel in the process is the one
// being profiled, so ncu needs no name filter -- but it does need to skip the
// warm-ups to land on the last launch, which is the one in the same state as a
// timed iteration. colab.sh passes `--launch-skip` for exactly that reason.
// ---------------------------------------------------------------------------
static int profile_one(const Kernel& k, int M) {
  if (!size_ok(k, M)) {
    fprintf(stderr, "%s needs a size that is a multiple of %d; got %d\n", k.name,
            k.align, M);
    return 1;
  }
  int N = M, K = M;

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, size_t(M) * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, size_t(K) * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, size_t(M) * N * sizeof(float)));
  // Contents do not affect the counters, and memset keeps the host out of it.
  CUDA_CHECK(cudaMemset(dA, 0x3f, size_t(M) * K * sizeof(float)));
  CUDA_CHECK(cudaMemset(dB, 0x3f, size_t(K) * N * sizeof(float)));

  // Warm-ups first, then the launch to profile, so the counters are not taken
  // on a cold instruction cache or a clock still ramping.
  for (int i = 0; i < kWarmupLaunches; i++) k.launch(M, N, K, dA, dB, dC);
  CUDA_CHECK(cudaDeviceSynchronize());
  k.launch(M, N, K, dA, dB, dC);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  printf("profiled %s at %d^3 (%d warm-up launches, then launch %d -- "
         "profile it with --launch-skip %d --launch-count 1)\n",
         k.name, M, kWarmupLaunches, kWarmupLaunches + 1, kWarmupLaunches);
  return 0;
}

// `prof [kernel] [size]`. In a solo binary the registry has one entry, so the
// name may be omitted: `./bin/02_regtile prof 2048`.
static int prof_mode(int argc, char** argv) {
  const Kernel* k = nullptr;
  int M = 4096;
  int i = 2;
  if (i < argc && !is_int(argv[i])) {
    k = find_kernel(argv[i++]);
    if (!k) return 1;
  } else if (ladder().size() == 1) {
    k = &ladder()[0];
  } else {
    fprintf(stderr, "usage: prof <kernel> [size]   (this binary has %zu kernels)\n",
            ladder().size());
    return 1;
  }
  if (i < argc) M = atoi(argv[i]);
  return profile_one(*k, M);
}

// ---------------------------------------------------------------------------
// Soak mode: one kernel, back to back, for a fixed wall-clock duration, with
// nothing else on the GPU.
//
// This exists for the one question no counter answers: why two kernels that
// take the same number of SM cycles sustain different clocks. That is a power
// question, and power is measured from outside the process, by sampling the
// driver while the kernel runs. Neither of the other two modes gives a sampler
// anything to average over:
//
//   - the timed path runs cuBLAS, a device-to-host copy and a host-side
//     verification between rows, so the GPU idles at exactly the moments the
//     sampler is averaging, and every row's clock is contaminated by the row
//     before it;
//   - `prof` is one launch, ~20 ms at 4096^3, and `all 4096 20` is 0.4 s of
//     GPU time -- both far shorter than the seconds the driver takes to ramp
//     the clock up and then let the 70 W cap pull it back down. A number read
//     during the ramp is the ramp, not the steady state.
//
// So soak allocates once, warms up, and then launches the one kernel until the
// requested time is up. The process does nothing else: no reference, no copy,
// no verification. Its own output is the sustained clock and throughput; the
// power, temperature and throttle reasons alongside it come from nvidia-smi,
// which `./colab.sh power` runs against this mode.
//
// Launches are enqueued in batches rather than one at a time so that the gap
// between consecutive kernels is a queue pop rather than a host round trip --
// the GPU has to be continuously busy for the cap to bind. The elapsed time
// reported is GPU time accumulated from events, so the per-batch syncs do not
// inflate the ms and deflate the TFLOP/s.
// ---------------------------------------------------------------------------
inline constexpr int kSoakBatch = 8;  // launches enqueued between syncs

static int soak_one(const Kernel& k, int M, double seconds) {
  if (!size_ok(k, M)) {
    fprintf(stderr, "%s needs a size that is a multiple of %d; got %d\n", k.name,
            k.align, M);
    return 1;
  }
  int N = M, K = M;

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, size_t(M) * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, size_t(K) * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, size_t(M) * N * sizeof(float)));
  // Nothing is verified here, and the FFMA count does not depend on the
  // values. 0x3f3f3f3f is a finite normal float, so no operand is a
  // denormal or a NaN -- both of which can change how much energy the FMA
  // pipes draw, which is the quantity this mode exists to expose.
  CUDA_CHECK(cudaMemset(dA, 0x3f, size_t(M) * K * sizeof(float)));
  CUDA_CHECK(cudaMemset(dB, 0x3f, size_t(K) * N * sizeof(float)));
  CUDA_CHECK(cudaMemset(dC, 0, size_t(M) * N * sizeof(float)));

  for (int i = 0; i < kWarmupLaunches; i++) k.launch(M, N, K, dA, dB, dC);
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  clockmon::Sampler clk;
  clk.start();
  const auto t0 = std::chrono::steady_clock::now();
  double gpu_ms = 0.0;
  long long launches = 0;
  double wall = 0.0;
  do {
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < kSoakBatch; i++) k.launch(M, N, K, dA, dB, dC);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    gpu_ms += ms;
    launches += kSoakBatch;
    wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
               .count();
  } while (wall < seconds);
  clockmon::Sample s = clk.stop();
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));

  const double ms = gpu_ms / double(launches);
  const double tflops = 2.0 * M * N * K / (ms * 1e-3) / 1e12;
  printf("soak %s at %d^3: %lld launches, %.1f s wall (%.1f s on the GPU), "
         "%.2f ms each\n",
         k.name, M, launches, wall, gpu_ms / 1e3, ms);
  printf("  %.2f TFLOP/s at SM %s MHz  -> %s TF/GHz\n", tflops, clock_str(s),
         per_ghz_str(tflops, s));
  if (s.ok())
    printf("  SM clock %u MHz median over %d samples (min %u, max %u)\n",
           s.median, s.n, s.lo, s.hi);
  // One machine-readable line, so the power report can join these numbers to
  // the nvidia-smi log it sampled alongside them without reparsing the prose.
  printf("SOAK,%s,%d,%lld,%.3f,%.4f,%.4f,%u,%u,%u\n", k.name, M, launches, wall,
         ms, tflops, s.median, s.lo, s.hi);
  fflush(stdout);
  return 0;
}

// `soak [kernel] [size] [seconds]`. As in `prof`, a solo binary may omit the
// name. Seconds defaults to 60: long enough that a T4 has reached whatever
// clock the cap lets it hold, and short enough to run four of them per side.
static int soak_mode(int argc, char** argv) {
  const Kernel* k = nullptr;
  int M = 4096;
  double seconds = 60.0;
  int i = 2;
  if (i < argc && !is_int(argv[i])) {
    k = find_kernel(argv[i++]);
    if (!k) return 1;
  } else if (ladder().size() == 1) {
    k = &ladder()[0];
  } else {
    fprintf(stderr, "usage: soak <kernel> [size] [seconds]   (this binary has "
                    "%zu kernels)\n",
            ladder().size());
    return 1;
  }
  if (i < argc) M = atoi(argv[i++]);
  if (i < argc) seconds = atof(argv[i++]);
  if (M <= 0 || M % 8 != 0) {
    fprintf(stderr, "size must be a positive multiple of 8; got %d\n", M);
    return 1;
  }
  if (seconds <= 0) {
    fprintf(stderr, "seconds must be positive; got %s\n", argv[i - 1]);
    return 1;
  }
  clockmon::init();
  return soak_one(*k, M, seconds);
}

int main(int argc, char** argv) {
  if (ladder().empty()) {
    fprintf(stderr, "no kernels registered -- link at least one kernels/*.cu\n");
    return 1;
  }

  std::string which = argc > 1 ? argv[1] : "all";

  if (which == "list") {
    printf("%-4s %-18s %-30s %-28s %s\n", "ord", "kernel", "section", "shape",
           "align");
    for (const Kernel& k : ladder())
      printf("%-4d %-18s %-30s %-28s %d\n", k.order, k.name, k.section, k.shape,
             k.align);
    return 0;
  }

  if (which == "prof") return prof_mode(argc, argv);
  if (which == "soak") return soak_mode(argc, argv);

  int M = argc > 2 ? atoi(argv[2]) : 4096;
  int iters = argc > 3 ? atoi(argv[3]) : 20;
  int N = M, K = M;

  if (which != "all" && !find_kernel(which)) return 1;
  if (M <= 0 || M % 8 != 0) {
    fprintf(stderr, "size must be a positive multiple of 8; got %d\n", M);
    return 1;
  }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  // cudaDeviceProp::clockRate was removed in CUDA 13; the attribute query is
  // still there, so ask for it that way and keep this building on both.
  int clockKHz = 0;
  if (cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, 0) != cudaSuccess)
    clockKHz = 0;
  printf("GPU: %s  (sm_%d%d, %d SMs, %.2f GHz boost)\n", prop.name, prop.major,
         prop.minor, prop.multiProcessorCount, clockKHz / 1e6);
  printf("Problem: %d x %d x %d, %d warm-up + %d timed iterations "
         "(reported ms is the mean of the timed ones)\n\n",
         M, N, K, kWarmupLaunches, iters);

  // Per-row SM clock. The boost figure above is the nominal peak; the SM MHz
  // column is what each row actually ran at.
  bool have_clocks = clockmon::init();

  // Small integers keep the FP32 reference exact enough to compare against.
  std::vector<float> hA(size_t(M) * K), hB(size_t(K) * N);
  srand(0);
  for (auto& v : hA) v = float(rand() % 10);
  for (auto& v : hB) v = float(rand() % 10);

  float *dA, *dB, *dC, *dRef;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, size_t(M) * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dRef, size_t(M) * N * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  // cuBLAS reference, and the throughput ceiling every kernel is scored against.
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  cublas_sgemm(handle, M, N, K, dA, dB, dRef);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> ref(size_t(M) * N), got(size_t(M) * N);
  CUDA_CHECK(cudaMemcpy(ref.data(), dRef, ref.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  // The reference goes through the same timing and clock-sampling path as
  // every ladder kernel; the lambda is only there to bind the handle.
  Timing cublasT = time_launch(
      [&](int m, int n, int k, const float* a, const float* b, float* c) {
        cublas_sgemm(handle, m, n, k, a, b, c);
      },
      M, N, K, dA, dB, dC, iters);
  double cublasTflops = cublasT.tflops;

  printf("%-18s %10s %12s %9s %10s %8s  %s\n", "kernel", "ms", "TFLOP/s",
         "TF/GHz", "vs cuBLAS", "SM MHz", "check");
  printf("%-18s %10.2f %12.2f %9s %9.0f%% %8s  %s\n", "cuBLAS", cublasT.ms,
         cublasTflops, per_ghz_str(cublasTflops, cublasT.clk), 100.0,
         clock_str(cublasT.clk), "-");

  int failures = 0;
  for (const Kernel& k : ladder()) {
    if (which != "all" && which != k.name) continue;

    // Each kernel declares its own CTA tile, so a size that is fine for one
    // kernel can be out of bounds for another. Skip rather than corrupt.
    if (!size_ok(k, M)) {
      printf("%-18s %10s %12s %9s %10s %8s  needs a multiple of %d\n", k.name,
             "-", "-", "-", "-", "-", k.align);
      continue;
    }

    CUDA_CHECK(cudaMemset(dC, 0, size_t(M) * N * sizeof(float)));
    k.launch(M, N, K, dA, dB, dC);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(got.data(), dC, got.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    bool ok = verify(got, ref, N, k.name);
    if (!ok) failures++;

    Timing t = time_launch(k.launch, M, N, K, dA, dB, dC, iters);
    printf("%-18s %10.2f %12.2f %9s %9.0f%% %8s  %s\n", k.name, t.ms, t.tflops,
           per_ghz_str(t.tflops, t.clk), 100.0 * t.tflops / cublasTflops,
           clock_str(t.clk), ok ? "pass" : "FAIL");
    fflush(stdout);
  }

  // The "vs cuBLAS" column divides by a cuBLAS run that may have happened at
  // a different clock than the row above it, which on an unlocked GPU is the
  // first thing to suspect when a ratio looks off.
  if (have_clocks) {
    printf(
        "\nSM MHz: median sampled inside that row's timed loop (* = the clock "
        "moved\n"
        ">5%% within the row). cuBLAS was timed at %s MHz; rows clocked lower "
        "lose\n"
        "throughput to the clock, not only to the kernel.\n"
        "TF/GHz: TFLOP/s divided by that row's own SM MHz -- compare rows on\n"
        "this column, not on TFLOP/s, when their clocks differ.\n",
        clock_str(cublasT.clk));
  } else {
    printf(
        "\nSM MHz / TF/GHz: unavailable (NVML could not be loaded on this "
        "host).\n");
  }

  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  CUDA_CHECK(cudaFree(dRef));
  return failures ? 1 : 0;
}
