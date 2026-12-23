// Kernel 05 -- warp tiling. Same 128x128x8 CTA tile and same 8x8 register tile
// per thread as 04; the only change is which 8x8 of C each thread owns, so
// that a warp's 32 lanes cover a compact 32x64 rectangle instead of a 16x128
// strip. Section: Warp Tiling.
//
// WHERE 04 LEFT IT. Fixing B's column mapping did what the counters said it
// would:
//
//                        02 a_transpose   04 conflict_free
//   time                    45.93 ms         35.70 ms      -22%
//   TFLOP/s                   2.99             3.85
//   shared-load wavefronts  671.1 M          402.7 M       exactly as predicted
//   shared-load conflicts   268.4 M                0
//   shared-store conflicts   16.8 M                0
//   store sector efficiency   50%             100%
//   mio_throttle                              6.00%        was the binding stall
//   math_pipe_throttle                       23.95%        now the top one
//
// But L1 is still at 81.5% of peak, and eta is 0.84 -- 16% of issue slots are
// still not FFMA. The LSU is no longer conflicted, it is simply moving more
// data than it has to.
//
// THE REMAINING WASTE IS THE WARP'S SHAPE. In 04 the 16x16 thread grid is
// walked linearly, so a warp is tid 0..31: two values of ty, all 16 of tx. Its
// 32 lanes therefore cover 16 rows x 128 columns of C. Per k step that warp
// must pull 16 distinct floats of A and all 128 of B out of shared memory --
// 144 floats to feed 2048 outputs.
//
// Nothing about the register tile requires that shape. 32 lanes x 64 outputs
// can be laid out as any rectangle, and the squarer it is the less of the two
// operands it needs. At WM x WN = 32 x 64 the same warp needs 32 floats of A
// and 64 of B: 96 floats for the same 2048 outputs, 1.5x less.
//
//   04:  16 x 128 warp tile -> 16 + 128 = 144 floats / warp / k step
//   05:  32 x  64 warp tile -> 32 +  64 =  96 floats / warp / k step
//
// The instruction count does not move -- a thread still issues 2 LDS.128 for A
// and 2 for B per k step, so smsp__inst_executed_op_shared_ld should stay at
// 134.2 M. What should move is wavefronts, which is what L1 is actually
// saturating on. If they track distinct data, 402.7 M * 96/144 = 268.4 M, and
// total L1 wavefronts fall to about 390 M.
//
// THE PREDICTION, AND WHY IT IS SOFTER THAN 04'S. 04's prediction was arithmetic
// on a conflict count. This one rests on how the LSU charges a broadcast, and
// the counters do not pin that down: in 04 a 2-distinct-address A load costs 2
// wavefronts while a 16-distinct-address B load costs 4, which is neither
// "one per quarter-warp pass" nor "one per 128 B of distinct data". So treat
// 268.4 M as the optimistic end.
//
// At 390 M total the L1 floor is 390 M / 20 / 0.9 GHz = 21.6 ms, well under the
// FMA floor of 35.70 ms * 85.23% = 30.4 ms. That is the point of this kernel:
// not to be fast on its own account but to get L1 far enough out of the way
// that FMA is unambiguously the constraint. Expect ~30-32 ms, ~4.4 TFLOP/s,
// math_pipe_throttle up, mio_throttle down toward nothing, and eta toward 0.95.
// If the time does not move, the LSU charges per lane rather than per distinct
// address and the 1.5x was never there to collect.
//
// THE LANE GRID. LM x LN = 4 x 8 lanes, each owning TM x TN = WM/LM x WN/LN =
// 8 x 8. The 4-wide-group split from 04 carries over unchanged: a lane's 8
// columns are two groups of 4, WN/2 = 32 apart, so the 8 lanes of a
// quarter-warp read 32 consecutive floats and cover all 32 banks once. A's 4
// distinct addresses are 8 floats apart, also distinct banks. Both sides stay
// conflict-free, which is the property 04 bought and this kernel must not
// spend.
//
// LAUNCH BOUNDS. Unchanged. 04 came in at 125 registers against the 128 cap,
// and this kernel adds a handful of index registers while removing none, so
// the margin is thin -- check `-Xptxas -v` for "bytes spill stores".
#include "../harness.cuh"

namespace warp_tiling {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int WM = 32, WN = 64;        // warp tile: 8 warps cover 128x128
constexpr int LM = 4, LN = 8;          // lane grid inside a warp: 32 lanes
constexpr int TM = WM / LM;            // 8 rows per thread
constexpr int TN = WN / LN;            // 8 columns per thread
constexpr int WARPS_N = BN / WN;       // 2 warps across
constexpr int APAD = 4;                // keeps the transposed stores off one bank

static_assert(LM * LN == 32, "lane grid must be one warp");
static_assert((BM / WM) * (BN / WN) == 8, "warp grid must cover the CTA tile");

__global__ void __launch_bounds__(256, 2)
kernel(int M, int N, int K, const float* __restrict__ A,
       const float* __restrict__ B, float* __restrict__ C) {
  __shared__ float As[BK][BM + APAD];  // transposed and padded: As[k][m]
  __shared__ float Bs[BK][BN];         // B tile: Bs[k][n]

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane = tid % 32;

  // Warp's position in the 4x2 grid of 32x64 warp tiles.
  const int warp_m = warp_id / WARPS_N;   // 0..3
  const int warp_n = warp_id % WARPS_N;   // 0..1

  // Lane's position in the 4x8 lane grid inside that warp tile.
  const int lane_m = lane / LN;           // 0..3
  const int lane_n = lane % LN;           // 0..7

  // This thread's 8 rows, and its two column groups WN/2 apart.
  const int m0 = warp_m * WM + lane_m * TM;
  const int n0 = warp_n * WN + lane_n * 4;
  const int n1 = n0 + WN / 2;

  // Move pointers to this block's tiles
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  // Global -> shared load mapping, unchanged from 01 onward: 1024 floats per
  // tile = 256 threads x float4, coalesced on both tiles. This is indexed off
  // the raw tid and is deliberately independent of the warp/lane mapping above
  // -- how a tile is filled has nothing to do with how it is read back.
  const int a_row = tid / 2;          // 0..127
  const int a_col = (tid % 2) * 4;    // float4 start: 0 or 4 (covers 0..7)
  const int b_row = tid / 32;         // 0..7
  const int b_col = (tid % 32) * 4;   // float4 start: 0..124 (covers 0..127)

  float acc[TM][TN] = {};
  float a[TM], b[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    // A: one coalesced LDG.128, then 4 scalar stores down 4 rows of As.
    float4 a4 = *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);
    As[a_col + 0][a_row] = a4.x;
    As[a_col + 1][a_row] = a4.y;
    As[a_col + 2][a_row] = a4.z;
    As[a_col + 3][a_row] = a4.w;

    // B: contiguous in n on both sides, one float4 each way.
    *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
        *reinterpret_cast<const float4*>(&B[(k0 + b_row) * N + b_col]);

    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; k++) {
      // A: 8 contiguous rows. Across the warp this resolves to 4 distinct
      // addresses, 8 floats apart -- broadcast within a quarter-warp, and in
      // different banks across them.
      *reinterpret_cast<float4*>(&a[0]) = *reinterpret_cast<float4*>(&As[k][m0]);
      *reinterpret_cast<float4*>(&a[4]) = *reinterpret_cast<float4*>(&As[k][m0 + 4]);

      // B: two 4-wide groups 32 columns apart, inside the warp's 64-wide half.
      *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][n0]);
      *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][n1]);

      // Rank-1 update. acc[m][n] is row m0 + m, column n0 + n for n < 4 and
      // n1 + (n - 4) for n >= 4.
#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }

    __syncthreads();
  }

  // Epilogue, same split mapping. A warp's 32 lanes write 4 rows x 32
  // contiguous floats per store: 4 x 128 B = 16 sectors for a 512 B request,
  // so 04's 100% store sector efficiency survives the reshape.
#pragma unroll
  for (int m = 0; m < TM; m++) {
    const int row = m0 + m;
    *reinterpret_cast<float4*>(&C[row * N + n0]) =
        make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
    *reinterpret_cast<float4*>(&C[row * N + n1]) =
        make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
  }
}

// Identical launch geometry to 01/02/04, and the same align=128: no bounds
// checks anywhere, so the harness refuses sizes that are not a multiple of the
// CTA tile.
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(256);
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace warp_tiling

// order, name, section, shape, align, launcher
REGISTER_KERNEL(50, "warp_tiling", "Warp Tiling",
                "128x128x8 CTA, 32x64 warp, 4x8 lanes, 8x8 out/thread", 128,
                warp_tiling::launch);
