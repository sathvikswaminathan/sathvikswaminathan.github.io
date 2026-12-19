// Harness for the GEMM kernel ladder.
//
//   ./gemm                      run every kernel at 4096^3
//   ./gemm all 4096 20          every kernel, size 4096, 20 timed iterations
//   ./gemm regtile 4096 20      one kernel by name
//   ./gemm list                 print the ladder
//   ./gemm prof regtile 4096    profiling mode: ONE launch of ONE kernel
//
// `prof` exists because the normal path runs the cuBLAS reference, its two
// warm-ups, and its timed loop *before* the ladder kernel ever launches, so
// `ncu --launch-skip N` lands on a cuBLAS kernel rather than ours. In `prof`
// mode no cuBLAS handle is created and no warm-up or verification runs, so the
// profiled process contains exactly one kernel launch and `ncu` needs no
// skipping or name filtering at all.
#include "common.cuh"
#include "kernels/00_naive.cuh"
#include "kernels/01_smem.cuh"
#include "kernels/02_regtile.cuh"

static const Kernel kLadder[] = {
    {"naive", "Inner Product", naive::launch},
    {"smem", "Block Tiling", smem::launch},
    {"regtile_notrans", "A Transpose (before)", regtile::launch<false, true>},
    {"regtile_serial", "Eliminating Idle Slots (before)", regtile::launch<true, false>},
    {"regtile", "Register Tiling", regtile::launch<true, true>},
};
static const int kNumKernels = sizeof(kLadder) / sizeof(kLadder[0]);

static const Kernel* find_kernel(const std::string& name) {
  for (int i = 0; i < kNumKernels; i++)
    if (name == kLadder[i].name) return &kLadder[i];
  fprintf(stderr, "unknown kernel '%s'; try `./gemm list`\n", name.c_str());
  return nullptr;
}

// None of the tiled kernels handle partial tiles, so a size that is not a
// multiple of the largest CTA tile reads out of bounds instead of failing.
static bool check_size(int M) {
  if (M > 0 && M % 128 == 0) return true;
  fprintf(stderr,
          "size must be a positive multiple of 128 (the largest CTA tile); "
          "got %d\n",
          M);
  return false;
}

// Profiling mode: allocate, launch the named kernel once, exit. The only
// kernel launch in the whole process is the one being profiled.
static int profile_one(const std::string& name, int M) {
  const Kernel* k = find_kernel(name);
  if (!k || !check_size(M)) return 1;
  int N = M, K = M;

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, size_t(M) * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, size_t(K) * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, size_t(M) * N * sizeof(float)));
  // Contents do not affect the counters, and memset keeps the host out of it.
  CUDA_CHECK(cudaMemset(dA, 0x3f, size_t(M) * K * sizeof(float)));
  CUDA_CHECK(cudaMemset(dB, 0x3f, size_t(K) * N * sizeof(float)));

  k->launch(M, N, K, dA, dB, dC);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  printf("profiled %s at %d^3 (1 launch)\n", k->name, M);
  return 0;
}

int main(int argc, char** argv) {
  std::string which = argc > 1 ? argv[1] : "all";

  if (which == "list") {
    for (int i = 0; i < kNumKernels; i++)
      printf("%-18s %s\n", kLadder[i].name, kLadder[i].section);
    return 0;
  }

  if (which == "prof") {
    if (argc < 3) {
      fprintf(stderr, "usage: ./gemm prof <kernel> [size]\n");
      return 1;
    }
    return profile_one(argv[2], argc > 3 ? atoi(argv[3]) : 4096);
  }

  int M = argc > 2 ? atoi(argv[2]) : 4096;
  int iters = argc > 3 ? atoi(argv[3]) : 20;
  int N = M, K = M;

  if (which != "all" && !find_kernel(which)) return 1;
  if (!check_size(M)) return 1;

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s  (sm_%d%d, %d SMs, %.2f GHz boost)\n", prop.name, prop.major,
         prop.minor, prop.multiProcessorCount, prop.clockRate / 1e6);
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

  // cuBLAS is timed here rather than through time_kernel, because its launcher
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
  for (int i = 0; i < kNumKernels; i++) {
    const Kernel& k = kLadder[i];
    if (which != "all" && which != k.name) continue;

    CUDA_CHECK(cudaMemset(dC, 0, size_t(M) * N * sizeof(float)));
    k.launch(M, N, K, dA, dB, dC);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(got.data(), dC, got.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    bool ok = verify(got, ref, M, N, k.name);
    if (!ok) failures++;

    Timing t = time_kernel(k, M, N, K, dA, dB, dC, iters);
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
