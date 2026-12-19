// Kernels 02/03 -- register tiling. A 128x128 CTA tile, BK = 8, and an 8x8
// thread tile so each loaded value feeds 4 FMAs, the ratio the T4's
// shared-memory pipe needs to keep all 64 FP32 lanes busy.
//
// Two template knobs, each isolating one claim in the post. Both register as
// their own ladder entry, which is how one file can contribute several
// kernels:
//
//   TRANS_A  false stores the A slice row-major as As[m][k]. A thread's 8
//            values at step k are then 8 floats apart: 8 separate LDS.32, and
//            the 4 lanes owning different rows hit the same bank (4-way
//            conflict). true stores it as As[k][m], which makes them
//            contiguous.                              Section: A Transpose.
//
//   UNROLL   false pins the k loop with `#pragma unroll 1`, so the LDS for
//            step k+1 cannot be hoisted above the FFMAs of step k and the
//            warp eats the full LDS latency every step. true lets nvcc fully
//            unroll, at which point it hoists the loads on its own -- i.e.
//            it already does the software pipelining of kernel 04.
//                                        Section: Eliminating Idle Slots.
#include "../harness.cuh"

namespace regtile {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;
constexpr int NTHREADS = (BM * BN) / (TM * TN);  // 256

template <bool TRANS_A, bool UNROLL>
__global__ __launch_bounds__(NTHREADS) void kernel(int M, int N, int K,
                                                   const float* A,
                                                   const float* B, float* C) {
  __shared__ float As[BK * BM];
  __shared__ float Bs[BK * BN];

  const int tid = threadIdx.x;

  // Position of this thread's 8x8 output tile inside the 128x128 CTA tile.
  const int threadRow = tid / (BN / TN);  // 0..15
  const int threadCol = tid % (BN / TN);  // 0..15

  // Each thread stages 4 floats of each slab per k tile, as one LDG.128.
  // A slice is 128 rows x 8 k, so two threads cover one row (one 32-byte
  // sector); B slice is 8 k x 128 cols, so 32 threads cover one row.
  const int innerRowA = tid / (BK / 4);
  const int innerColA = (tid % (BK / 4)) * 4;
  const int innerRowB = tid / (BN / 4);
  const int innerColB = (tid % (BN / 4)) * 4;

  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  float acc[TM][TN] = {{0.0f}};
  float regM[TM], regN[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    float4 a4 = *reinterpret_cast<const float4*>(&A[innerRowA * K + innerColA]);
    if constexpr (TRANS_A) {
      // 4 separate STS.32: the 4 consecutive k values land in 4 rows of As.
      As[(innerColA + 0) * BM + innerRowA] = a4.x;
      As[(innerColA + 1) * BM + innerRowA] = a4.y;
      As[(innerColA + 2) * BM + innerRowA] = a4.z;
      As[(innerColA + 3) * BM + innerRowA] = a4.w;
    } else {
      *reinterpret_cast<float4*>(&As[innerRowA * BK + innerColA]) = a4;
    }
    *reinterpret_cast<float4*>(&Bs[innerRowB * BN + innerColB]) =
        *reinterpret_cast<const float4*>(&B[innerRowB * N + innerColB]);
    __syncthreads();

    if constexpr (UNROLL) {
#pragma unroll
      for (int k = 0; k < BK; k++) {
#pragma unroll
        for (int i = 0; i < TM; i++)
          regM[i] = TRANS_A ? As[k * BM + threadRow * TM + i]
                            : As[(threadRow * TM + i) * BK + k];
#pragma unroll
        for (int j = 0; j < TN; j++) regN[j] = Bs[k * BN + threadCol * TN + j];
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
          for (int j = 0; j < TN; j++) acc[i][j] += regM[i] * regN[j];
      }
    } else {
#pragma unroll 1
      for (int k = 0; k < BK; k++) {
#pragma unroll
        for (int i = 0; i < TM; i++)
          regM[i] = TRANS_A ? As[k * BM + threadRow * TM + i]
                            : As[(threadRow * TM + i) * BK + k];
#pragma unroll
        for (int j = 0; j < TN; j++) regN[j] = Bs[k * BN + threadCol * TN + j];
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
          for (int j = 0; j < TN; j++) acc[i][j] += regM[i] * regN[j];
      }
    }
    __syncthreads();

    A += BK;
    B += BK * N;
  }

#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < TN; j++)
      C[(threadRow * TM + i) * N + threadCol * TN + j] = acc[i][j];
}

template <bool TRANS_A, bool UNROLL>
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<TRANS_A, UNROLL><<<grid, NTHREADS>>>(M, N, K, A, B, C);
}

}  // namespace regtile

// order, name, section, shape, align, launcher. The launcher's template
// arguments contain a comma, which is why REGISTER_KERNEL takes the launcher
// as its variadic tail.
REGISTER_KERNEL(20, "regtile_notrans", "A Transpose (before)",
                "128x128x8 CTA, 8x8/thread", 128,
                regtile::launch<false, true>);
REGISTER_KERNEL(21, "regtile_serial", "Eliminating Idle Slots (before)",
                "128x128x8 CTA, 8x8/thread", 128,
                regtile::launch<true, false>);
REGISTER_KERNEL(22, "regtile", "Register Tiling", "128x128x8 CTA, 8x8/thread",
                128, regtile::launch<true, true>);
