// Kernel 06 -- double buffering. 04's thread mapping, unchanged, with two
// shared-memory buffers and the next tile's global load issued a full tile of
// FFMAs before it is needed. Section: Double Buffering.
//
// WHY NOT 05's MAPPING. Warp tiling was a miss and this kernel does not build
// on it:
//
//                          04 conflict_free   05 warp_tiling
//   time                       35.70 ms          37.28 ms     +4.4%
//   shared-load wavefronts     402.65 M          402.65 M     identical
//   wavefronts / LDS              3.0               3.0       identical
//   registers                     125               128       at the cap
//   local (spill) sectors           0             393 K       new
//   FMA pipe                     85.2%             81.6%
//   barrier / mio_throttle    6.8 / 6.0         9.5 / 9.2
//
// The prediction in 05's header was that a 32x64 warp footprint would move 96
// distinct floats per warp-k-step instead of 144 and that wavefronts would
// follow. They did not move by one. Turing charges a 128-bit warp load four
// quarter-warp passes whatever the warp's footprint, so a conflict-free B load
// costs 4 wavefronts and A's broadcast costs 2 regardless of how the lanes are
// arranged. Once 04 removed the conflicts there was nothing left for a smaller
// footprint to reduce at this tile size. The extra index math then cost 3
// registers, hit the 128 cap, and spilled. Warp tiling is still the right
// structure for mma.sync later, which works on warp tiles by construction; on
// CUDA cores at 128x128x8 it is a cost with no matching saving.
//
// WHERE 04 ACTUALLY STANDS. Not limited by one saturated unit any more:
//
//   FMA floor    29.9 ms   (85.2% of 35.70)
//   L1 floor     29.1 ms   (81.5%)
//   issue floor  16.6 ms
//   DRAM floor    ~8 ms
//
// FMA and L1 are co-limiters within a millisecond of each other, so the
// realistic ceiling without changing either workload is ~31-32 ms. The ~6 ms
// above the floors is latency, and the stall histogram says whose:
//
//   long_scoreboard  12.5%   waiting on the global tile loads
//   wait             11.9%
//   barrier           6.8%
//
// WHAT THIS KERNEL DOES. Both of the top two are structural in 04's loop. A
// tile's global load is issued, then immediately waited on, then stored to
// shared, then computed -- the LDG latency sits in the critical path with
// nothing to cover it. And each tile costs two __syncthreads: one after the
// stores so the tile is visible, one after the compute so the next tile's
// stores do not overwrite data still being read.
//
// Two buffers fix both. The store for tile i+1 goes to the buffer the compute
// is not reading, so the second barrier is unnecessary: one __syncthreads per
// tile instead of two. And the global load for tile i+1 is issued before the
// compute on tile i and not consumed until after it, so 64 FFMAs per thread
// sit between the LDG and its use.
//
//   04:  ldg -> sts -> sync -> compute -> sync
//   06:  ldg(i+1) -> compute(i) -> sts(i+1) -> sync
//
// THE REGISTER CLIFF, WHICH IS THE WHOLE QUESTION. The prefetched tile lives
// in registers across the entire compute loop: one float4 of A and one of B,
// 8 registers, on top of 04's 125. 133 is past the 128 that two CTAs per SM
// allow, which is the same cliff 01's header documents -- and 05 just
// demonstrated what ptxas does when it is squeezed at the cap, which is spill.
//
// So this file registers the kernel twice and lets the measurement decide:
//
//   double_buffer        __launch_bounds__(256, 2), capped at 128 registers.
//                        Two CTAs stay resident. Check for spills -- if ptxas
//                        has to find 8 registers it does not have, this is
//                        05's failure again and the number to look at is
//                        local (spill) sectors, not the time.
//   double_buffer_1cta   __launch_bounds__(256, 1), ptxas allocates freely,
//                        one CTA per SM, 24.96% occupancy. No spills, but half
//                        the warps to hide latency with. The bet is that the
//                        prefetch's ILP covers what the second CTA used to.
//
// Expect barrier to roughly halve and long_scoreboard to drop in whichever
// variant does not spill. The floors do not move -- this kernel changes no
// wavefront and no FFMA -- so ~31-32 ms is the target and anything below 29.9
// would mean one of the floors was measured wrong.
//
// NOT DONE HERE. The other lever is BK = 16: A's rows in the tile become 64 B
// so the global loads touch half as many lines, and there are half as many
// k-tiles, so half as many barriers again. Shared memory goes to ~16.6 KB per
// CTA single-buffered, which still allows 3 CTAs. That is a separate kernel
// because it changes the workload, and these two changes would otherwise
// confound each other. Note that double buffering already doubles shared
// memory here, so the two together are 33 KB per CTA and 2 CTAs would no
// longer fit.
#include "../harness.cuh"

namespace double_buffer {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;
constexpr int APAD = 4;  // keeps the transposed A stores off one bank

// MIN_CTAS is the second __launch_bounds__ argument: 2 caps ptxas at 128
// registers, 1 lets it allocate what it likes. See the register cliff above.
template <int MIN_CTAS>
__global__ void __launch_bounds__(256, MIN_CTAS)
kernel(int M, int N, int K, const float* __restrict__ A,
       const float* __restrict__ B, float* __restrict__ C) {
  // 2 x (8 x 132 + 8 x 128) floats = 16,640 B per CTA. Shared memory allows 3
  // CTAs per SM at that size, so it is still not the occupancy limiter.
  __shared__ float As[2][BK][BM + APAD];  // transposed and padded: As[buf][k][m]
  __shared__ float Bs[2][BK][BN];         // Bs[buf][k][n]

  const int tid = threadIdx.x;
  const int tx = tid % 16;
  const int ty = tid / 16;

  // 04's split columns: two 4-wide groups 64 apart, conflict-free on the read
  // and 100% sector efficiency on the store.
  const int n0 = tx * 4;
  const int n1 = tx * 4 + BN / 2;

  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  const int a_row = tid / 2;
  const int a_col = (tid % 2) * 4;
  const int b_row = tid / 32;
  const int b_col = (tid % 32) * 4;

  float acc[TM][TN] = {};
  float a[TM], b[TN];

  // Global -> registers. Issued early; the float4s stay live across a whole
  // compute_tile, which is the 8 registers this kernel is betting on.
  auto load_tile = [&](int k0, float4& a4, float4& b4) {
    a4 = *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);
    b4 = *reinterpret_cast<const float4*>(&B[(k0 + b_row) * N + b_col]);
  };

  // Registers -> shared, A transposed on the way in.
  auto store_tile = [&](int buf, float4 a4, float4 b4) {
    As[buf][a_col + 0][a_row] = a4.x;
    As[buf][a_col + 1][a_row] = a4.y;
    As[buf][a_col + 2][a_row] = a4.z;
    As[buf][a_col + 3][a_row] = a4.w;
    *reinterpret_cast<float4*>(&Bs[buf][b_row][b_col]) = b4;
  };

  // Byte-for-byte 04's inner loop, only indexed by buffer. Every call site
  // passes a literal, so `buf` folds away and the addressing costs nothing.
  auto compute_tile = [&](int buf) {
#pragma unroll
    for (int k = 0; k < BK; k++) {
      *reinterpret_cast<float4*>(&a[0]) =
          *reinterpret_cast<float4*>(&As[buf][k][ty * TM]);
      *reinterpret_cast<float4*>(&a[4]) =
          *reinterpret_cast<float4*>(&As[buf][k][ty * TM + 4]);
      *reinterpret_cast<float4*>(&b[0]) =
          *reinterpret_cast<float4*>(&Bs[buf][k][n0]);
      *reinterpret_cast<float4*>(&b[4]) =
          *reinterpret_cast<float4*>(&Bs[buf][k][n1]);

#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }
  };

  // Prologue: tile 0 into buffer 0. This one load is not covered by anything,
  // and it is 1 of K/BK = 512 tiles.
  float4 a4, b4;
  load_tile(0, a4, b4);
  store_tile(0, a4, b4);
  __syncthreads();

  // The loop is unrolled by two so the buffer index is a literal rather than a
  // flipping variable -- one fewer live register, and no dynamic shared
  // addressing, which matters at 125 of 128. K is a multiple of 128 (align),
  // so K/BK is always even and the two-phase body always lands cleanly.
  //
  // Iteration k0 computes the tile *before* k0 and prefetches the one at k0,
  // so the compute sits between the LDG and its consumer.
  for (int k0 = BK; k0 < K; k0 += 2 * BK) {
    load_tile(k0, a4, b4);
    compute_tile(0);
    store_tile(1, a4, b4);
    // The only barrier per tile. Buffer 0 is not touched again until after
    // this, so no second sync is needed to protect it.
    __syncthreads();

    if (k0 + BK < K) {
      load_tile(k0 + BK, a4, b4);
      compute_tile(1);
      store_tile(0, a4, b4);
      __syncthreads();
    } else {
      // Last tile: nothing left to prefetch, nothing left to protect.
      compute_tile(1);
    }
  }

  // Epilogue, unchanged from 04: 16 sectors per 512 B request, 100%.
#pragma unroll
  for (int m = 0; m < TM; m++) {
    const int row = ty * TM + m;
    *reinterpret_cast<float4*>(&C[row * N + n0]) =
        make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
    *reinterpret_cast<float4*>(&C[row * N + n1]) =
        make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
  }
}

template <int MIN_CTAS>
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(256);
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<MIN_CTAS><<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace double_buffer

// order, name, section, shape, align, launcher
REGISTER_KERNEL(60, "double_buffer", "Double Buffering",
                "128x128x8 CTA, 2 SMEM buffers, 2 CTA/SM", 128,
                double_buffer::launch<2>);
REGISTER_KERNEL(61, "double_buffer_1cta", "Double Buffering (sweep)",
                "128x128x8 CTA, 2 SMEM buffers, 1 CTA/SM", 128,
                double_buffer::launch<1>);
