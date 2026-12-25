// Kernel 02 -- 01's register/block tiling with the A tile transposed on its
// way into shared memory. Section: A Transpose.
//
// Everything outside the As layout is bit-for-bit 01: same 128x128x8 CTA tile,
// same 8x8 register tile, same 256 threads, same global load mapping, same
// epilogue. The only change is where a loaded value of A lands in SMEM and how
// the inner loop reads it back.
//
// WHY. 01 stores the A slice in its natural order, As[m][k] at m*8 + k. The
// outer product wants a *column* of that slice -- one value from each of the
// 8 rows of a thread's tile -- so the 8 values a thread needs at step k are 8
// floats apart. Two consequences, both on the read side:
//
//   - 8 scalar LDS.32 per k step instead of 2 LDS.128, because nothing a
//     thread wants is adjacent to anything else it wants;
//   - a 4-way bank conflict on each of them. The lanes that own different
//     rows of the tile are 8 rows apart, so their addresses differ by 64
//     floats, and 64 is a multiple of 32: four lane groups, one bank.
//
// Storing the slice as As[k][m] at k*128 + m turns column k of the tile into
// row k of As. A thread's 8 values become contiguous, so they arrive in two
// LDS.128, and the lane groups now start 8 floats apart -- banks 0, 8, 16, 24
// -- so one wavefront serves the request. From the compute loop's side A now
// looks exactly like B.
//
// THE TRADE. The global load does not change: still one coalesced LDG.128 per
// thread, 4 consecutive k of one row. But those 4 values belong to 4 different
// rows of the transposed As, so the single STS.128 of 01 becomes 4 STS.32.
// That is paid once per k tile and refunded at every k step: 4 STS.32 written
// against 16 LDS.128 read, per thread per tile.
//
// THE STORE'S OWN CONFLICT. Two neighbouring threads hold the two halves
// (a_col = 0 and a_col = 4) of the same row m and write into the same column m
// of As, 4 rows apart -- (kg + j)*128 + m and (kg + 4 + j)*128 + m, which are
// 512 floats apart. 512 is a multiple of 32, so both land in bank m: a 2-way
// conflict on every transposed store. The warp's 32 stores crowd into banks
// 0..15 and leave 16..31 idle. It is a fixed cost per k tile rather than a
// per-k-step one, which is why it is worth paying here and left to the Shared
// Memory Layout section to remove with padding or swizzling.
//
// LAUNCH BOUNDS. Kept from 01 and still load-bearing for the same reason: the
// ", 2" caps ptxas at 128 registers per thread so two CTAs stay resident on an
// SM. acc[8][8], a[8] and b[8] are 80 registers that must be live at once, so
// the cap is well above the real floor and buys the second CTA by shortening
// live ranges, not by spilling. Check `-Xptxas -v` for "bytes spill stores"
// if this is ever retuned.
#include "../harness.cuh"

namespace a_transpose_no_conflicts {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;
constexpr int APAD = 4;

__global__ void __launch_bounds__(256, 2)
kernel(int M, int N, int K, const float* __restrict__ A,
       const float* __restrict__ B, float* __restrict__ C) {
  __shared__ float As[BK][BM + APAD];  // A tile, TRANSPOSED: As[k][m]
  __shared__ float Bs[BK][BN];  // B tile: Bs[k][n]

  const int tid = threadIdx.x;
  const int tx = tid % 16;      // thread's column in the 16x16 thread grid
  const int ty = tid / 16;      // thread's row

  // Move pointers to this block's tiles
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  // Global -> shared load mapping, unchanged from 01: 1024 floats per tile =
  // 256 threads x float4. The A mapping still walks k within a row, which is
  // what keeps the global load coalesced; only the destination changes.
  const int a_row = tid / 2;          // 0..127
  const int a_col = (tid % 2) * 4;    // float4 start: 0 or 4 (covers 0..7)
  const int b_row = tid / 32;         // 0..7
  const int b_col = (tid % 32) * 4;   // float4 start: 0..124 (covers 0..127)

  float acc[TM][TN] = {};
  float a[TM], b[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    // A: one coalesced LDG.128 into registers, then 4 scalar stores that
    // scatter the 4 consecutive k values down 4 rows of As.

    float4 a4 = *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);
    As[a_col + 0][a_row] = a4.x;
    As[a_col + 1][a_row] = a4.y;
    As[a_col + 2][a_row] = a4.z;
    As[a_col + 3][a_row] = a4.w;
    

    // B is untouched: contiguous in n on both sides, so one float4 each way.
    *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
        *reinterpret_cast<const float4*>(&B[(k0 + b_row) * N + b_col]);

    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; k++) {
      // A's slice is now a row of As, so it vectorises exactly like B's
      *reinterpret_cast<float4*>(&a[0]) = *reinterpret_cast<float4*>(&As[k][ty * TM]);
      *reinterpret_cast<float4*>(&a[4]) = *reinterpret_cast<float4*>(&As[k][ty * TM + 4]);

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

// Identical launch geometry to 01, and the same align=128: no bounds checks
// anywhere, so the harness refuses sizes that are not a multiple of the CTA
// tile.
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(256);
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace a_transpose

// order, name, section, shape, align, launcher
REGISTER_KERNEL(20, "a_transpose_no_conflicts", "Removed store conflicts to A transpose",
                "128x128x8 CTA, 8x8 out/thread, As[k][m]", 128,
                a_transpose_no_conflicts::launch);
