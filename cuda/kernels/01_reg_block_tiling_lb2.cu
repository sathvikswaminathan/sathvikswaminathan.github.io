// Kernel 01, ablation -- byte-for-byte identical to 01_reg_block_tiling.cu,
// pragmas and all, except that __launch_bounds__(256) becomes
// __launch_bounds__(256, 2). Section: Register & Block Tiling.
//
// This is the control that turns the unroll-vs-no-unroll comparison from a
// correlation into a cause. The two kernels in that pair emit the same
// instructions in the same order and differ only in register count -- 133 vs
// 128 -- which on a T4 is the difference between 1 and 2 resident CTAs per
// SM. The second launch_bounds argument is a minimum-CTAs-per-SM promise, so
// ptxas must fit 256 threads x 2 blocks into the 65,536-register file, i.e.
// 128 registers per thread. If the pragma version's deficit really is the
// occupancy cliff and not the unrolling itself, capping it here should
// recover the no-unroll kernel's time while keeping every pragma in place.
//
// Both tiles are 128x8 floats = 1024 = 256 threads x float4, so every global
// load and every shared store is a single vectorised instruction per thread.
// As keeps A's natural row-major layout (As[m][k]), which makes the store
// cheap but leaves the inner loop reading a column of As with stride BK -- 8
// scalar LDS per k step instead of 2 vector ones. That is the cost the A
// Transpose section measures and removes.
#include "../harness.cuh"

namespace reg_block_tiling_lb2 {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;

__global__ void __launch_bounds__(256, 2)
kernel(int M, int N, int K, const float* __restrict__ A,
       const float* __restrict__ B, float* __restrict__ C) {
  __shared__ float As[BM][BK];  // A tile, natural layout: As[m][k]
  __shared__ float Bs[BK][BN];  // B tile: Bs[k][n]

  const int tid = threadIdx.x;
  const int tx = tid % 16;      // thread's column in the 16x16 thread grid
  const int ty = tid / 16;      // thread's row

  // Move pointers to this block's tiles
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  // Global -> shared load mapping: 1024 floats per tile = 256 threads x float4
  const int a_row = tid / 2;          // 0..127
  const int a_col = (tid % 2) * 4;    // float4 start: 0 or 4 (covers 0..7)
  const int b_row = tid / 32;         // 0..7
  const int b_col = (tid % 32) * 4;   // float4 start: 0..124 (covers 0..127)

  float acc[TM][TN] = {};
  float a[TM], b[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    // Load the 128x8 A tile and the 8x128 B tile, one float4 per thread each
    *reinterpret_cast<float4*>(&As[a_row][a_col]) =
        *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);

    *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
        *reinterpret_cast<const float4*>(&B[(k0 + b_row) * N + b_col]);

    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; k++) {
      // A's slice is a column of As, so it comes in as TM scalar loads
#pragma unroll
      for (int m = 0; m < TM; m++) a[m] = As[ty * TM + m][k];

      // B's slice is contiguous along n, so it vectorises
      *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN]);
      *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN + 4]);

      // Rank-1 update of the 8x8 register tile
#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }

    __syncthreads();
  }

  // Write the 8x8 register tile back to C
#pragma unroll
  for (int m = 0; m < TM; m++) {
    int row = ty * TM + m;
#pragma unroll
    for (int n = 0; n < TN; n += 4) {
      float4 out = make_float4(acc[m][n], acc[m][n + 1], acc[m][n + 2], acc[m][n + 3]);
      *reinterpret_cast<float4*>(&C[row * N + tx * TN + n]) = out;
    }
  }
}

// 256 threads laid out 1D; the 16x16 thread grid is recovered inside the
// kernel. No bounds checks anywhere, which is what the align=128 registration
// below buys: the harness refuses sizes that are not a multiple of the CTA
// tile.
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(256);
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace reg_block_tiling_lb2

// order, name, section, shape, align, launcher
REGISTER_KERNEL(12, "reg_block_lb2", "Register & Block Tiling",
                "128x128x8 CTA, 8x8/thr, unroll+lb(2)", 128,
                reg_block_tiling_lb2::launch);
