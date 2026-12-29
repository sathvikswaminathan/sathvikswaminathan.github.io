// double_buffer_single_k0 with maxas's lane layout. Same tile, same number of
// loads and FFMAs, same occupancy.
//
// HYPOTHESIS: with paired lanes every 128-bit shared load costs 2 wavefronts, the
// minimum, instead of the 3.0 average of the 16x2, 8x4 and 4x2 layouts.
// CHECK: SMEM wavefronts / inst (ld). Run lds_lanes.cu first; it tests the same
// layouts on their own.
#include "../harness.cuh"

namespace random_pairs {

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
  // Lane layout from maxas (Scott Gray's hand-written SGEMM). Neighbouring lanes
  // pair up on the same float4 of B and alternate between two float4s of A.
  // Per 16 lanes: 8 distinct float4s of B (128 B) and 2 of A.
  const int tx = ((tid >> 1) & 7) | ((tid >> 7) << 3);  // 0..15
  const int ty = (tid & 1) | (((tid >> 4) & 7) << 1);   // 0..15

  // Split columns AND split rows: two 4-wide groups 64 apart in each direction.
  const int n0 = tx * 4;
  const int n1 = tx * 4 + BN / 2;
  const int m0 = ty * 4;
  const int m1 = ty * 4 + BM / 2;

  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  const int a_row = tid / 2;
  const int a_col = (tid % 2) * 4;
  const int b_row = tid / 32;
  const int b_col = (tid % 32) * 4;

  float acc[TM][TN] = {};
  alignas(16) float a[TM], b[TN];

  const float* pA = A + a_row * K + a_col;
  const float* pB = B + b_row * N + b_col;
  const int strideA = BK;
  const int strideB = BK * N;

  // Global -> registers. One float4 of A and one of B per thread, per tile.
  auto load_tile = [&](float4& a4, float4& b4) {
    a4 = *reinterpret_cast<const float4*>(pA);
    b4 = *reinterpret_cast<const float4*>(pB);
    pA += strideA;
    pB += strideB;
  };

  // The two buffers are addressed through pointers rather than As[buf][k][m]:
  // the indexed form makes buf a runtime term in the address arithmetic, the
  // pointer form only ever takes adds. They start crossed over so the prologue
  // writes buffer 0 and the first swap leaves it as the read buffer.
  float* readAs = &As[1][0][0];
  float* writeAs = &As[0][0][0];
  float* readBs = &Bs[1][0][0];
  float* writeBs = &Bs[0][0][0];

  // After completing a tile, swap pointers:
  auto swap_buffers = [&]() {
    float* tmpA = readAs;
    readAs = writeAs;
    writeAs = tmpA;
    float* tmpB = readBs;
    readBs = writeBs;
    writeBs = tmpB;
  };

  // Registers -> shared, A transposed on the way in.
  auto store_tile = [&](float4 a4, float4 b4) {
    float* aCol = writeAs + a_col * (BM + APAD) + a_row;
    aCol[0 * (BM + APAD)] = a4.x;
    aCol[1 * (BM + APAD)] = a4.y;
    aCol[2 * (BM + APAD)] = a4.z;
    aCol[3 * (BM + APAD)] = a4.w;
    *reinterpret_cast<float4*>(writeBs + b_row * BN + b_col) = b4;
  };

  auto compute_tile = [&]() {
#pragma unroll
    for (int k = 0; k < BK; k++) {
      const float* aRow = readAs + k * (BM + APAD);
      const float* bRow = readBs + k * BN;

      *reinterpret_cast<float4*>(&a[0]) =
          *reinterpret_cast<const float4*>(aRow + m0);
      *reinterpret_cast<float4*>(&a[4]) =
          *reinterpret_cast<const float4*>(aRow + m1);
      *reinterpret_cast<float4*>(&b[0]) =
          *reinterpret_cast<const float4*>(bRow + n0);
      *reinterpret_cast<float4*>(&b[4]) =
          *reinterpret_cast<const float4*>(bRow + n1);

#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }
  };

  // Prologue: tile 0 into buffer 0. This one load is not covered by anything,
  // and it is 1 of K/BK = 512 tiles.
  float4 a4, b4;
  load_tile(a4, b4);
  store_tile(a4, b4);
  __syncthreads();
  swap_buffers();  // buffer 0 is now the read buffer

  // Double-buffered main loop. Each iteration computes the tile *before* k0
  // from one buffer while prefetching the tile at k0, so compute_tile sits
  // between the global load (LDG) and its first use in store_tile. That hides
  // the global memory latency behind the FFMAs.

  for (int k0 = BK; k0 < K; k0 += BK) {
    load_tile(a4, b4);    // prefetch the next tile
    compute_tile();       // use the current one
    store_tile(a4, b4);   // writeAs/writeBs are always the OTHER buffer
    __syncthreads();
    swap_buffers();
  }
  compute_tile();  // last tile

  // Epilogue. acc rows 0-3 belong at m0, rows 4-7 at m1.
#pragma unroll
  for (int m = 0; m < TM; m++) {
    const int row = m < TM / 2 ? m0 + m : m1 + m - TM / 2;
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

}  // namespace random_pairs

// order, name, section, shape, align, launcher
REGISTER_KERNEL(120, "random", "Double Buffering, paired lanes",
                "128x128x8 CTA, 2 SMEM buffers, 2 CTA/SM, paired lanes", 128,
                random_pairs::launch<2>);