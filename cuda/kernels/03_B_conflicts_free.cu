// Kernel 01 -- block tiling into shared memory plus a register tile.
// A 128x128 CTA tile walks K in steps of BK=8. Each k step is staged in SMEM
// and then each of the 256 threads keeps an 8x8 block of C in registers, so a
// single pair of slices (8 floats of A, 8 floats of B) feeds 64 FFMAs instead
// of one. Section: Register & Block Tiling.
//
// Both tiles are 128x8 floats = 1024 = 256 threads x float4, so every global
// load and every shared store is a single vectorised instruction per thread.
// As keeps A's natural row-major layout (As[m][k]), which makes the store
// cheap but leaves the inner loop reading a column of As with stride BK -- 8
// scalar LDS per k step instead of 2 vector ones. That is the cost the A
// Transpose section measures and removes.
//
// LAUNCH BOUNDS. The second argument below is load-bearing and worth 12.9%.
//
// Left to itself, ptxas allocates 133 registers per thread for this kernel.
// At 256 threads that is 34,048 of a T4's 65,536-register file, so one CTA
// fits per SM: 8 warps, 24.96% occupancy. 128 registers is exactly half the
// file and fits two. The #pragma unroll directives in the k loop are what
// push it over the line -- 01_reg_block_tiling_nounroll.cu emits
// near-identical SASS at 128 registers and, uncapped, beats the uncapped
// pragma build by 12.9% on occupancy alone.
//
// The second argument to __launch_bounds__ is a minimum-CTAs-per-SM promise,
// so ptxas works back from 65,536 / (256 * 2) and re-allocates under a
// 128-register ceiling. That recovers the CTA without giving up the pragmas:
// 128 registers, 2 CTAs, 45.63 ms against 51.55 ms uncapped.
//
// 133 was never a floor. acc[8][8], a[8] and b[8] are 80 registers that must
// be live at once; with pointers, indices and load staging the real floor is
// near 105. The rest is scheduling slack -- ptxas hoists loads early so their
// latency is covered, and a load issued early holds its destination register
// longer. Its objective is per-thread ILP and it cannot see that a second CTA
// was within reach, so it spends the registers. Capping it buys them back by
// shortening live ranges (recomputing an address, sinking a load closer to
// its use), not by spilling: smsp__inst_executed.sum is bit-identical to the
// uncapped build at 2,370,560,000, and a spill would add LDL/LDS pairs to the
// inner loop. A tighter cap would not get off so lightly -- check
// `-Xptxas -v` for "bytes spill stores" whenever this number changes.
//
// Against reg_block_nounroll, which reaches 128 registers on its own, this
// kernel is 0.015% faster: it keeps unrolling's 25-million-instruction saving
// and they are now at equal occupancy. That is the measurement that says the
// instruction saving is worth nothing on its own, and the whole 12.9% was the
// second CTA.
#include "../harness.cuh"

namespace b_conflict_free {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;

// The ", 2" caps ptxas at 128 registers per thread so two CTAs stay resident.
// Drop it and it allocates 133, one CTA fits, and the kernel loses 12.9%.
// See LAUNCH BOUNDS above.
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

  // A thread's 8 columns are now two groups of 4, 64 apart, instead of 8
  // contiguous at tx*8. Both the b[] loads and the epilogue use this mapping.
  const int n0 = tx * 4;
  const int n1 = tx * 4 + BN / 2;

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
      *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][n0]);
      *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][n1]);

      // Rank-1 update of the 8x8 register tile. acc[m][n] for n < 4 belongs to
      // column n0 + n, and for n >= 4 to n1 + (n - 4); the epilogue undoes it.
#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }

    __syncthreads();
  }

  // Write the 8x8 register tile back to C, same split mapping as the b[] loads
#pragma unroll
  for (int m = 0; m < TM; m++) {
    const int row = ty * TM + m;
    *reinterpret_cast<float4*>(&C[row * N + n0]) =
        make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
    *reinterpret_cast<float4*>(&C[row * N + n1]) =
        make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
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

}  // namespace b_conflict_free

// order, name, section, shape, align, launcher
REGISTER_KERNEL(30, "b_conflict_free", "Shared Memory Layout",
                "128x128x8 CTA, 8x8 out/thread, split-B", 128,
                b_conflict_free::launch);
