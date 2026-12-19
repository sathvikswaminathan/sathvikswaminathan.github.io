// main() for every kernel binary in this directory.
//
//   ./gemm                      run every registered kernel at 4096^3
//   ./gemm all 4096 20          every kernel, size 4096, 20 timed iterations
//   ./gemm regtile 4096 20      one kernel by name
//   ./gemm list                 print the ladder
//   ./gemm prof regtile 4096    profiling mode: ONE launch of ONE kernel
//
// This file is linked into `gemm` (which also links every kernels/*.cu, so the
// registry holds the whole ladder) and into each solo binary `bin/<kernel>`
// (which links exactly one kernel, so the registry holds one entry and the
// kernel name can be omitted everywhere).
//
// `prof` exists because the normal path runs the cuBLAS reference, its two
// warm-ups, and its timed loop *before* the ladder kernel ever launches, so
// `ncu --launch-skip N` lands on a cuBLAS kernel rather than ours. In `prof`
// mode no cuBLAS handle is created and no warm-up or verification runs, so the
// profiled process contains exactly one kernel launch and `ncu` needs no
// skipping or name filtering at all.
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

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
// Timing. Warm-up launches are excluded so the clocks have settled and the
// instruction cache is warm.
// ---------------------------------------------------------------------------
struct Timing {
  float ms;
  double tflops;
};

static Timing time_launch(LaunchFn launch, int M, int N, int K, const float* A,
                          const float* B, float* C, int iters) {
  for (int i = 0; i < 2; i++) launch(M, N, K, A, B, C);
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; i++) launch(M, N, K, A, B, C);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float ms;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaGetLastError());

  ms /= iters;
  return {ms, 2.0 * M * N * K / (ms * 1e-3) / 1e12};
}

// ---------------------------------------------------------------------------
// Profiling mode: allocate, launch the named kernel once, exit. The only
// kernel launch in the whole process is the one being profiled.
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

  k.launch(M, N, K, dA, dB, dC);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  printf("profiled %s at %d^3 (1 launch)\n", k.name, M);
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
  printf("Problem: %d x %d x %d, %d timed iterations\n\n", M, N, K, iters);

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

  // cuBLAS is timed here rather than through time_launch, because its launcher
  // needs the handle.
  for (int i = 0; i < 2; i++) cublas_sgemm(handle, M, N, K, dA, dB, dC);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t s, e;
  CUDA_CHECK(cudaEventCreate(&s));
  CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(s));
  for (int i = 0; i < iters; i++) cublas_sgemm(handle, M, N, K, dA, dB, dC);
  CUDA_CHECK(cudaEventRecord(e));
  CUDA_CHECK(cudaEventSynchronize(e));
  float cublasMs;
  CUDA_CHECK(cudaEventElapsedTime(&cublasMs, s, e));
  cublasMs /= iters;
  double cublasTflops = 2.0 * M * N * K / (cublasMs * 1e-3) / 1e12;

  printf("%-18s %10s %12s %10s  %s\n", "kernel", "ms", "TFLOP/s", "vs cuBLAS",
         "check");
  printf("%-18s %10.2f %12.2f %9.0f%%  %s\n", "cuBLAS", cublasMs, cublasTflops,
         100.0, "-");

  int failures = 0;
  for (const Kernel& k : ladder()) {
    if (which != "all" && which != k.name) continue;

    // Each kernel declares its own CTA tile, so a size that is fine for one
    // kernel can be out of bounds for another. Skip rather than corrupt.
    if (!size_ok(k, M)) {
      printf("%-18s %10s %12s %10s  needs a multiple of %d\n", k.name, "-", "-",
             "-", k.align);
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
    printf("%-18s %10.2f %12.2f %9.0f%%  %s\n", k.name, t.ms, t.tflops,
           100.0 * t.tflops / cublasTflops, ok ? "pass" : "FAIL");
    fflush(stdout);
  }

  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  CUDA_CHECK(cudaFree(dRef));
  return failures ? 1 : 0;
}
