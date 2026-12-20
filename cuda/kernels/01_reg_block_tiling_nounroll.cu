// Kernel 01, ablation -- byte-for-byte identical to 01_reg_block_tiling.cu
// except that every #pragma unroll has been removed. Section: Register &
// Block Tiling.
//
// The point of the pair is to isolate what the pragmas actually buy. The
// claim being tested is that unrolling is what keeps acc[8][8], a[8] and b[8]
// in registers: the register file is not addressable, so an array can only
// live there if every subscript is a compile-time constant, which is only
// true once the loops are unrolled.
//
// Note that removing the pragma is a request, not a prohibition. Every loop
// here has a constant trip count, so nvcc at -O3 is free to unroll them on
// its own and may well produce near-identical SASS. If it does, the honest
// conclusion is that the pragmas were load-bearing documentation rather than
// load-bearing codegen -- and `#pragma unroll 1`, which does prohibit
// unrolling, is the variant that shows the spill.
//
// MEASURED (T4, sm_75): neither of those predictions is what happens. The
// SASS *is* near-identical -- both kernels emit 512 FFMA, 32 LDS.U.128, 2
// LDG.E.128, 2 STS.128 and 2 BAR.SYNC per k tile, in the same pipelined
// order, with zero spills either way -- and the pragmas are still
// load-bearing codegen, just not in the instruction stream. They cost 5
// registers: 133 vs 128. A 256-thread CTA at 128 registers is exactly half
// of a T4's 65,536-register file, so 128 fits two CTAs per SM and 133 fits
// one. Occupancy halves (25.5% vs 49.4%), the un-prefetched LDG->STS->BAR
// chain in the loop head stops being covered by the other CTA, the LSU falls
// from 96% of peak to 85%, and the kernel needs 13.4% more cycles.
//
// 01_reg_block_tiling_lb2.cu is the control: the pragma version plus
// __launch_bounds__(256, 2), which forces 128 registers without changing a
// single instruction, recovers the whole difference. The full analysis,
// SASS listings and counters are in 01_reg_block_unroll_analysis.pdf.
#include "../harness.cuh"

namespace reg_block_tiling_nounroll {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;

__global__ void __launch_bounds__(256)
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

    for (int k = 0; k < BK; k++) {
      // A's slice is a column of As, so it comes in as TM scalar loads
      for (int m = 0; m < TM; m++) a[m] = As[ty * TM + m][k];

      // B's slice is contiguous along n, so it vectorises
      *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN]);
      *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN + 4]);

      // Rank-1 update of the 8x8 register tile
      for (int m = 0; m < TM; m++)
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }

    __syncthreads();
  }

  // Write the 8x8 register tile back to C
  for (int m = 0; m < TM; m++) {
    int row = ty * TM + m;
    for (int n = 0; n < TN; n += 4) {
      float4 out = make_float4(acc[m][n], acc[m][n + 1], acc[m][n + 2], acc[m][n + 3]);
      *reinterpret_cast<float4*>(&C[row * N + tx * TN + n]) = out;
    }
  }
}

void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(256);
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace reg_block_tiling_nounroll

// order, name, section, shape, align, launcher. Order 11 so it sorts directly
// after the unrolled version it is being compared against.
REGISTER_KERNEL(11, "reg_block_nounroll", "Register & Block Tiling",
                "128x128x8 CTA, 8x8/thr, no unroll", 128,
                reg_block_tiling_nounroll::launch);
