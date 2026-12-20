// Kernel 02 -- warp tiling. Section: Warp Tiling.
//
// Same 128x128x8 CTA tile and 8x8 register tile as 01_reg_block_tiling.cu,
// but threads are no longer laid out as a flat 16x16 grid over the CTA tile.
// Instead the CTA tile is split into eight 32x64 warp tiles (4 rows x 2 cols
// of warps), and inside each warp tile the 32 lanes form a 4x8 lane grid,
// each lane owning an 8x8 register tile:
//
//   CTA tile 128x128 = 4 x 2 warp tiles of 32x64
//   warp tile 32x64  = 4 x 8 lanes, each 8x8
//
// Why it helps: per k step, a warp in kernel 01 spans 2 thread rows x 16
// thread cols = 16 rows of A and 128 cols of B (144 distinct floats). A 32x64
// warp tile spans 32 rows of A and 64 cols of B (96 distinct floats), so each
// warp pulls fewer distinct bytes out of shared memory per k step.
//
// A stays in its natural layout As[m][k] here, so a[] is still TM scalar LDS
// per k step, and the 4 lane rows of a warp hit the same bank at different
// addresses (row stride 8 rows x BK = 64 floats = 0 mod 32 banks): a 4-way
// conflict. Kernel 03 fixes that by transposing A into shared memory.
#include "../harness.cuh"

namespace reg_block_warp_tiling {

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
  __shared__ float As[BM][BK];  // A tile, natural layout: As[m][k]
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
      for (int m = 0; m < TM; m++) a[m] = As[row0 + m][k];

      // B's slice is contiguous along n, so it vectorises
      *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][col0]);
      *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][col0 + 4]);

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

}  // namespace reg_block_warp_tiling

// order, name, section, shape, align, launcher.
REGISTER_KERNEL(20, "reg_block_warp_tiling", "Warp Tiling",
                "128x128x8 CTA, 32x64 warp, 4x8 lanes, 8x8/thr", 128,
                reg_block_warp_tiling::launch);
