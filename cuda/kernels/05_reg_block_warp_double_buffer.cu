// Kernel 05 -- register prefetch + shared-memory double buffering.
// Section: Prefetching.
//
// Kernel 04 hides the global latency but still pays two __syncthreads() per
// k-tile, because there is exactly one shared buffer and it has to be both
// drained (everyone finished reading tile i) and refilled (everyone finished
// writing tile i+1) before the next k loop can start:
//
//   store regs -> smem ; sync ; load regs ; compute ; sync
//
// With two buffers the write target is never the buffer being read, so the
// drain barrier disappears. One barrier per tile is enough:
//
//   compute on buf[cur] while the loads for tile i+1 are in flight
//   store regs -> buf[cur^1]      (nobody is reading buf[cur^1])
//   sync                          (publish buf[cur^1]; also retires buf[cur])
//   cur ^= 1
//
// The single sync does double duty: it makes the stores to buf[cur^1] visible,
// and it guarantees every warp has finished reading buf[cur] -- which is what
// makes buf[cur] safe to overwrite two iterations later.
//
// The price is shared memory: 2 x (BK*BM + BK*BN) x 4 B = 16 KB per block
// instead of 8 KB. On a T4 (64 KB smem per SM) that caps occupancy at 4 blocks
// by smem, which this kernel is nowhere near -- the 8x8 accumulator tile makes
// it register-bound long before that. On parts with a tighter smem budget,
// this is the trade that decides whether double buffering is worth it.
//
// Note also that the warps inside a block drift apart here: with one barrier
// per tile, a warp that gets ahead can be an entire k loop in front of a warp
// that fell behind, which is exactly the slack that lets the memory pipe stay
// busy.
#include "../harness.cuh"

namespace reg_block_warp_double_buffer {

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
  __shared__ float As[2][BK][BM];  // A tiles, transposed: As[buf][k][m]
  __shared__ float Bs[2][BK][BN];  // B tiles: Bs[buf][k][n]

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
  float4 va, vb;

  // Prologue: tile 0 goes straight into buffer 0.
  va = *reinterpret_cast<const float4*>(&A[a_row * K + a_col]);
  vb = *reinterpret_cast<const float4*>(&B[b_row * N + b_col]);
  As[0][a_col + 0][a_row] = va.x;
  As[0][a_col + 1][a_row] = va.y;
  As[0][a_col + 2][a_row] = va.z;
  As[0][a_col + 3][a_row] = va.w;
  *reinterpret_cast<float4*>(&Bs[0][b_row][b_col]) = vb;
  __syncthreads();

  int cur = 0;

  for (int k0 = 0; k0 < K; k0 += BK) {
    const int k_next = k0 + BK;
    const bool more = k_next < K;

    // Issue the next tile's global loads up front; their only consumer is the
    // STS below the k loop, so the latency overlaps the 512 FFMA that follow.
    if (more) {
      va = *reinterpret_cast<const float4*>(&A[a_row * K + k_next + a_col]);
      vb = *reinterpret_cast<const float4*>(&B[(k_next + b_row) * N + b_col]);
    }

#pragma unroll
    for (int k = 0; k < BK; k++) {
      // Both slices are contiguous (A is transposed in smem), so both vectorise
      *reinterpret_cast<float4*>(&a[0]) = *reinterpret_cast<float4*>(&As[cur][k][row0]);
      *reinterpret_cast<float4*>(&a[4]) = *reinterpret_cast<float4*>(&As[cur][k][row0 + 4]);
      *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[cur][k][col0]);
      *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[cur][k][col0 + 4]);

      // Rank-1 update of the 8x8 register tile
#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }

    if (more) {
      // Write into the buffer nobody is reading. No barrier needed before this.
      const int nxt = cur ^ 1;
      As[nxt][a_col + 0][a_row] = va.x;
      As[nxt][a_col + 1][a_row] = va.y;
      As[nxt][a_col + 2][a_row] = va.z;
      As[nxt][a_col + 3][a_row] = va.w;
      *reinterpret_cast<float4*>(&Bs[nxt][b_row][b_col]) = vb;

      // The one barrier per k-tile: publishes buf[nxt] and retires buf[cur].
      __syncthreads();
      cur = nxt;
    }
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

}  // namespace reg_block_warp_double_buffer

// order, name, section, shape, align, launcher. Order 23: one step past the
// register-prefetch kernel it extends.
REGISTER_KERNEL(23, "reg_block_warp_double_buffer", "Prefetching",
                "128x128x8 CTA, 32x64 warp, 4x8 lanes, 8x8/thr, A^T, 2x smem buf",
                128, reg_block_warp_double_buffer::launch);
