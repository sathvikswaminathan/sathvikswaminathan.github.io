// Kernel 04 -- the bank conflicts, fixed where they actually are. Two changes
// over 02: B's columns are read as two 4-wide groups 64 apart instead of one
// 8-wide run, and As is padded to BM + 4. Section: Shared Memory Layout.
//
// WHAT THE PROFILE SAID. 02 transposed A to remove what the code reads like a
// 4-way conflict on A's loads. It removed nothing:
//
//                            01 (128 regs)   02 a_transpose
//   time                       45.62 ms        45.93 ms      +0.7%
//   shared-load wavefronts     671.1 M         671.1 M       same
//   shared-load conflicts      268.4 M         268.4 M       same
//   STS instructions             8.39 M         20.97 M      2.5x
//   shared-store wavefronts     33.6 M          50.3 M       +16.8 M
//   shared-store conflicts           0          16.8 M       new
//
// The load-conflict counter did not move by a single wavefront. Whatever those
// 268 M conflicts are, they are not A's, and they survive A being stored in
// either layout. All the transpose did was turn one STS.128 into four STS.32
// and invent 16.8 M store conflicts, which is the whole +0.7%.
//
// THEY ARE ALL B'S. Turing serves a 128-bit warp load in four quarter-warp
// passes of 8 threads. Under 01/02's mapping a thread reads Bs[k][tx*8] and
// Bs[k][tx*8 + 4], so within a pass the 8 threads start 8 floats apart: tx and
// tx + 4 differ by 32 floats and land in the same bank. Every bank is hit
// twice, each pass costs 2 wavefronts instead of 1, and a B load costs 8
// wavefronts of which 4 are conflicts. A's loads, meanwhile, resolve to 2
// distinct addresses across the warp (ty is 0 or 1) and broadcast.
//
//   per warp-k-step:  2 A x 2 wf  +  2 B x 8 wf  = 20 wf over 4 LDS = 5.00  ok
//   conflicts:                       2 B x 4     =  8 wf over 4 LDS = 2.00  ok
//
// which is exactly the measured 5.00 wavefronts and 2.00 conflicts per shared
// load instruction. The arithmetic only closes if A contributes zero.
//
// FIX 1 -- SPLIT B'S COLUMNS. A thread still owns 8 columns of C, but as two
// 4-wide groups 64 apart: tx*4 .. tx*4+3 and tx*4+64 .. tx*4+67. The 16
// threads of a thread-row still tile all 128 columns, just interleaved rather
// than blocked. Now consecutive threads read consecutive float4s, so a
// quarter-warp pass covers floats 0..31 -- all 32 banks, once each. One
// wavefront per pass, 4 per load, no conflicts. Expected: shared-load
// wavefronts 671.1 M -> 402.7 M.
//
// The epilogue uses the same mapping, which fixes a second thing for free. At
// tx*8 a warp's 32 lanes covered two rows of 128 columns per 128-bit store --
// 32 sectors per request against the 16 a full request needs, the 50% store
// sector efficiency in 02's profile. At tx*4 each half-warp writes 64
// contiguous floats, so a request is 16 sectors: 100%.
//
// FIX 2 -- PAD As. 02's transposed stores put the a_col = 0 and a_col = 4
// halves of row m four As-rows apart, 4 * 128 = 512 floats, a multiple of 32,
// so both hit bank m: 16.8 M conflicts, ~1.3 per A store. Padding the row
// stride to BM + 4 = 132 makes the gap 4 * 132 = 528 floats = 16 banks. Within
// a quarter-warp the 8 lanes then write banks 0..3 and 16..19, all distinct.
// 132 is still a multiple of 4, so every row base stays 16-byte aligned and
// the float4 reads of a[] are unaffected. Cost: 8 * 4 = 32 floats, 128 bytes
// of SMEM per CTA, which does not come close to the 2-CTA budget.
//
// Padding rather than reverting the transpose is a deliberate choice. The
// profile says A's layout is worth zero wavefronts either way, so it is
// decided on instruction count instead: transposed A reads as 2 LDS.128 per k
// step against the natural layout's 8 LDS.32, i.e. 4 shared loads per warp-k
// step instead of 10. Once padding removes the store conflicts that was the
// transpose's only real cost, so the cheaper inner loop is free. It is also
// the layout warp tiling needs later.
//
// EXPECTED. L1 wavefronts ~524 M against 809 M, an L1 floor near 29 ms against
// 44 ms, which puts it level with the 29.9 ms FMA floor -- co-limited rather
// than L1-bound. mio_throttle should collapse and math_pipe_throttle should
// become the top stall. Note that this is a prediction; the counters decide,
// as they did for 02.
//
// LAUNCH BOUNDS. Unchanged from 01/02 and still load-bearing: the ", 2" caps
// ptxas at 128 registers so two CTAs stay resident. The register working set
// is identical to 02 -- acc[8][8], a[8], b[8] -- so the cap should hold, but
// check `-Xptxas -v` for "bytes spill stores" anyway.
#include "../harness.cuh"

namespace conflict_free {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;

// Row stride of As. +4 keeps 16-byte alignment (132 % 4 == 0) while moving the
// two halves of a transposed store 16 banks apart instead of 0.
constexpr int APAD = 4;

__global__ void __launch_bounds__(256, 2)
kernel(int M, int N, int K, const float* __restrict__ A,
       const float* __restrict__ B, float* __restrict__ C) {
  __shared__ float As[BK][BM + APAD];  // transposed and padded: As[k][m]
  __shared__ float Bs[BK][BN];         // B tile: Bs[k][n]

  const int tid = threadIdx.x;
  const int tx = tid % 16;      // thread's column in the 16x16 thread grid
  const int ty = tid / 16;      // thread's row

  // This thread's two column groups in the 128-wide tile, 64 apart.
  const int n0 = tx * 4;
  const int n1 = tx * 4 + BN / 2;

  // Move pointers to this block's tiles
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  // Global -> shared load mapping, unchanged: 1024 floats per tile =
  // 256 threads x float4, coalesced on both tiles.
  const int a_row = tid / 2;          // 0..127
  const int a_col = (tid % 2) * 4;    // float4 start: 0 or 4 (covers 0..7)
  const int b_row = tid / 32;         // 0..7
  const int b_col = (tid % 32) * 4;   // float4 start: 0..124 (covers 0..127)

  float acc[TM][TN] = {};
  float a[TM], b[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    // A: one coalesced LDG.128, then 4 scalar stores down 4 rows of As. With
    // the padded stride the a_col = 0 and a_col = 4 lanes no longer collide.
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
      // A: contiguous along m, 2 distinct addresses per warp, broadcast.
      *reinterpret_cast<float4*>(&a[0]) = *reinterpret_cast<float4*>(&As[k][ty * TM]);
      *reinterpret_cast<float4*>(&a[4]) = *reinterpret_cast<float4*>(&As[k][ty * TM + 4]);

      // B: two 4-wide groups 64 columns apart. Consecutive threads now read
      // consecutive float4s, so a quarter-warp pass spans all 32 banks once.
      *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][n0]);
      *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][n1]);

      // Rank-1 update. acc[m][n] for n < 4 belongs to column n0 + n, and for
      // n >= 4 to column n1 + (n - 4); the epilogue undoes the split.
#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }

    __syncthreads();
  }

  // Epilogue, same split mapping. Each half-warp writes 64 contiguous floats
  // per store, so a request is 16 sectors rather than 32.
#pragma unroll
  for (int m = 0; m < TM; m++) {
    const int row = ty * TM + m;
    *reinterpret_cast<float4*>(&C[row * N + n0]) =
        make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
    *reinterpret_cast<float4*>(&C[row * N + n1]) =
        make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
  }
}

// Identical launch geometry to 01 and 02, and the same align=128: no bounds
// checks anywhere, so the harness refuses sizes that are not a multiple of the
// CTA tile.
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(256);
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace conflict_free

// order, name, section, shape, align, launcher
REGISTER_KERNEL(40, "conflict_free", "Shared Memory Layout",
                "128x128x8 CTA, 8x8 out/thread, split-B + padded As", 128,
                conflict_free::launch);
