// Kernel 03 -- warp tiling + A transposed in shared memory. Section: Warp
// Tiling.
//
// Identical to 02_reg_block_warp_tiling.cu except for the layout of the A
// tile in shared memory: As[k][m] instead of As[m][k].
//
// In kernel 02, a thread's 8 values of A for a given k are a column of
// As[m][k] -- 8 floats a full row (BK floats) apart -- so they need 8 scalar
// LDS, and the 4 lane rows of a warp collide on the same bank (4-way
// conflict). Transposed, those 8 values are contiguous in As[k][row0..row0+7]
// and come in as two LDS.128, exactly like b[]. Lanes that share a lane row
// read the same address (broadcast), so the reads are conflict-free.
//
// The cost moves to the store side: the global load of A is still one float4
// along k, which now has to be scattered into 4 scalar STS down a column of
// As. Even and odd tids write the same row of A (a_row = tid / 2) at k
// offsets 4 apart, which land in the same bank (row stride BM = 128 floats =
// 0 mod 32): a 2-way conflict. That is 4 stores per thread per 8 k steps,
// against 8 scalar loads per k step saved on the read side.
#include "../harness.cuh"

namespace reg_block_warp_A_transpose {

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

  for (int k0 = 0; k0 < K; k0 += BK) {
    // Load the 128x8 A tile with one float4 along k, scatter it transposed
    float4 va = *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);
    As[a_col + 0][a_row] = va.x;
    As[a_col + 1][a_row] = va.y;
    As[a_col + 2][a_row] = va.z;
    As[a_col + 3][a_row] = va.w;

    // Load the 8x128 B tile, one float4 per thread
    *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
        *reinterpret_cast<const float4*>(&B[(k0 + b_row) * N + b_col]);

    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; k++) {
      // Both slices are now contiguous, so both vectorise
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

}  // namespace reg_block_warp_A_transpose

// order, name, section, shape, align, launcher. Order 21 so it sorts directly
// after the warp-tiling kernel it modifies.
REGISTER_KERNEL(21, "reg_block_warp_A_transpose", "Warp Tiling",
                "128x128x8 CTA, 32x64 warp, 4x8 lanes, 8x8/thr, A^T in smem", 128,
                reg_block_warp_A_transpose::launch);
