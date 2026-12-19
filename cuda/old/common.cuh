// Shared harness for the GEMM kernel ladder: allocation, cuBLAS reference,
// correctness check, and timing. Every kernel is a pure __global__ function
// plus a launcher, so the kernel files stay small enough to excerpt in the post.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t _e = (call);                                                  \
    if (_e != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
              cudaGetErrorString(_e));                                        \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

#define CUBLAS_CHECK(call)                                                    \
  do {                                                                        \
    cublasStatus_t _s = (call);                                               \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                        \
      fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)_s); \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

// A kernel in the ladder. `launch` does the grid/block math for one kernel so
// the harness does not need to know any of its tile parameters.
struct Kernel {
  const char* name;
  const char* section;  // the section of the post this kernel belongs to
  void (*launch)(int M, int N, int K, const float* A, const float* B, float* C);
};

// ---------------------------------------------------------------------------
// cuBLAS reference. cuBLAS is column-major, so computing C = A*B for row-major
// data means asking it for C^T = B^T * A^T, which is the same bytes in memory.
// ---------------------------------------------------------------------------
inline void cublas_sgemm(cublasHandle_t handle, int M, int N, int K,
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
inline bool verify(const std::vector<float>& got, const std::vector<float>& ref,
                   int M, int N, const char* name) {
  const float tol = 1e-4f;
  int bad = 0;
  for (size_t i = 0; i < got.size(); i++) {
    float d = fabsf(got[i] - ref[i]);
    float r = d / fmaxf(1.0f, fabsf(ref[i]));
    if (r > tol) {
      if (bad < 5) {
        fprintf(stderr, "  %s: mismatch at (%zu,%zu): got %.3f want %.3f\n", name,
                i / N, i % N, got[i], ref[i]);
      }
      bad++;
    }
  }
  if (bad) fprintf(stderr, "  %s: %d / %zu elements wrong\n", name, bad, got.size());
  return bad == 0;
}

// ---------------------------------------------------------------------------
// Timing. Warm-up launches are excluded so the clocks have settled and the
// instruction cache is warm; `ncu --launch-skip 2` skips the same two.
// ---------------------------------------------------------------------------
struct Timing {
  float ms;
  double tflops;
};

inline Timing time_kernel(const Kernel& k, int M, int N, int K, const float* A,
                          const float* B, float* C, int iters) {
  for (int i = 0; i < 2; i++) k.launch(M, N, K, A, B, C);
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; i++) k.launch(M, N, K, A, B, C);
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

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
