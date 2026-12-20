// Kernel 04 -- register prefetch of the next k-tile. Section: Prefetching.
//
// Identical to 03_reg_block_warp_A_transpose.cu except for how the k loop is
// shaped. Kernel 03's loop body is:
//
//   global -> smem ; sync ; compute on smem ; sync
//
// The global loads sit at the top of the body with nothing to overlap them:
// the very next thing the block does is __syncthreads(), so every warp waits
// out the full L2/DRAM latency of its two float4 loads before any FFMA of
// that tile can issue. The math is ready to run and the SM is parked.
//
// The fix is to move the load one iteration earlier, into registers:
//
//   issue global load of tile k0+BK -> va, vb (no consumer yet)
//   compute the 8 k steps of tile k0 out of smem
//   sync ; store va, vb -> smem ; sync
//
// Because nothing reads va/vb until after the inner k loop, the compiler is
// free to hoist both LDG to the top of the body and the scoreboard wait down
// to the STS. The ~500 cycles of global latency now overlap with the 512 FFMA
// of the k loop instead of stalling in front of them. Shared memory is
// unchanged -- still one 8 KB buffer -- so this costs nothing but 8 registers
// (two float4) per thread and does not touch occupancy the way kernel 05's
// second smem buffer does.
//
// The sync count per iteration is the same as kernel 03 (two). What changes
// is only what the block is doing while the memory system works. Kernel 05
// takes the next step and removes one of the two syncs by double buffering
// shared memory.
#include "../harness.cuh"

namespace reg_block_warp_prefetch {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int WM = 32, WN = 64;           // warp tile
constexpr int TM = 8, TN = 8;             // register tile per lane
constexpr int WARPS_N = BN / WN;          // 2 warps across
constexpr int LANES_N = WN / TN;          // 8 lanes across (lane grid 4x8)

static_assert((BM / WM) * (BN / WN) == 8, "8 warps = 256 threads");
static_assert((WM / TM) * (WN / TN) == 32, "lane grid must be 32 lanes");

__global__ void __launch_bounds__(256)
kernel(int M, int N, int K, const float* __restrict__ A,
       const float* __restrict__ B, float* __restrict__ C) {
  __shared__ float As[BK][BM];  // A tile, transposed: As[k][m]
  __shared__ float Bs[BK][BN];  // B tile: Bs[k][n]

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;

  // Warp's position in the 4x2 grid of warp tiles
  const int warp_row = warp / WARPS_N;    // 0..3
  const int warp_col = warp % WARPS_N;    // 0..1

  // Lane's position in the 4x8 lane grid
  const int lane_row = lane / LANES_N;    // 0..3
  const int lane_col = lane % LANES_N;    // 0..7

  // Origin of this thread's 8x8 register tile within the CTA tile
  const int row0 = warp_row * WM + lane_row * TM;
  const int col0 = warp_col * WN + lane_col * TN;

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

  // The prefetch registers: one float4 of A (along k) and one of B (along n).
  float4 va, vb;

  // Prologue: pull tile 0 through the same registers the loop will use, so the
  // loop body only ever has to deal with "the tile already in smem" and "the
  // tile already in registers".
  va = *reinterpret_cast<const float4*>(&A[a_row * K + a_col]);
  vb = *reinterpret_cast<const float4*>(&B[b_row * N + b_col]);

  for (int k0 = 0; k0 < K; k0 += BK) {
    // Commit the tile that is sitting in registers (prefetched last iteration,
    // or by the prologue) into shared memory. A is scattered transposed down a
    // column of As; B goes in as one STS.128.
    As[a_col + 0][a_row] = va.x;
    As[a_col + 1][a_row] = va.y;
    As[a_col + 2][a_row] = va.z;
    As[a_col + 3][a_row] = va.w;
    *reinterpret_cast<float4*>(&Bs[b_row][b_col]) = vb;

    __syncthreads();

    // Issue the global loads for the *next* tile now. Nothing below reads
    // va/vb, so these two LDG retire in the shadow of the k loop's FFMA.
    const int k_next = k0 + BK;
    if (k_next < K) {
      va = *reinterpret_cast<const float4*>(&A[a_row * K + k_next + a_col]);
      vb = *reinterpret_cast<const float4*>(&B[(k_next + b_row) * N + b_col]);
    }

#pragma unroll
    for (int k = 0; k < BK; k++) {
      // Both slices are contiguous (A is transposed in smem), so both vectorise
      *reinterpret_cast<float4*>(&a[0]) = *reinterpret_cast<float4*>(&As[k][row0]);
      *reinterpret_cast<float4*>(&a[4]) = *reinterpret_cast<float4*>(&As[k][row0 + 4]);
      *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][col0]);
      *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][col0 + 4]);

      // Rank-1 update of the 8x8 register tile
#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }

    // Everyone is done reading this tile; the top of the next iteration will
    // overwrite the same buffer.
    __syncthreads();
  }

  // Write the 8x8 register tile back to C
#pragma unroll
  for (int m = 0; m < TM; m++) {
    int row = row0 + m;
#pragma unroll
    for (int n = 0; n < TN; n += 4) {
      float4 out = make_float4(acc[m][n], acc[m][n + 1], acc[m][n + 2], acc[m][n + 3]);
      *reinterpret_cast<float4*>(&C[row * N + col0 + n]) = out;
    }
  }
}

void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(256);
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace reg_block_warp_prefetch

// order, name, section, shape, align, launcher. Order 22: directly after the
// A-transpose kernel it is built from.
REGISTER_KERNEL(22, "reg_block_warp_prefetch", "Prefetching",
                "128x128x8 CTA, 32x64 warp, 4x8 lanes, 8x8/thr, A^T, reg prefetch",
                128, reg_block_warp_prefetch::launch);
