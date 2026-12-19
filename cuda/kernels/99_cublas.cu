// cuBLAS SGEMM, registered as a ladder entry so the target to beat goes
// through exactly the same warm-up, timing and verification path as every
// hand-written kernel. This is the number the whole ladder is scored against.
//
// Note that `./gemm all` prints cuBLAS twice: once as the reference row at the
// top (timed inside harness.cu, which also needs its own handle to produce the
// correctness reference) and once as this ladder entry at the bottom. They
// should agree to within noise. When they do not, the harness's generic timing
// path is biased and no other row on the table can be trusted either.
#include <cublas_v2.h>

#include "../harness.cuh"

namespace cublas_ref {

// Created on the first launch, which the harness always makes as a warm-up,
// so handle setup never lands inside the timed region.
static cublasHandle_t handle() {
  static cublasHandle_t h = [] {
    cublasHandle_t x;
    if (cublasCreate(&x) != CUBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "cublasCreate failed\n");
      exit(1);
    }
    // CUDA cores only. PEDANTIC forbids every precision-reducing shortcut:
    // no TF32, no FP16/BF16 down-conversion, no tensor-core path. On a T4
    // (sm_75) the tensor cores are FP16/INT8 only and there is no TF32 at all,
    // so SGEMM would land on the FP32 pipes regardless -- but this is the
    // comparison the whole post rests on, so it should not depend on a default,
    // and it must stay honest if ARCH is pointed at an Ampere or newer GPU
    // where DEFAULT_MATH can quietly pick TF32 tensor cores.
    //
    // Verify rather than trust: sm__inst_executed_pipe_tensor.sum must be 0.
    //   ./colab.sh ncu-raw cublas 2048 -- --metrics sm__inst_executed_pipe_tensor.sum
    cublasSetMathMode(x, CUBLAS_PEDANTIC_MATH);
    return x;
  }();
  return h;
}

// cuBLAS is column-major. Computing row-major C = A*B means asking it for
// C^T = B^T * A^T, which is the same bytes in memory with no transpose and no
// copy: swap the operands and pass N, M, K.
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t s = cublasSgemm(handle(), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                 &alpha, B, N, A, K, &beta, C, N);
  if (s != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "cublasSgemm failed: %d\n", (int)s);
    exit(1);
  }
}

}  // namespace cublas_ref

// order, name, section, shape, align, launcher. Order 1000 so it sorts last:
// the ladder climbs toward it. align 1 because cuBLAS handles any size.
REGISTER_KERNEL(1000, "cublas", "Reference (the target)", "library", 1,
                cublas_ref::launch);
