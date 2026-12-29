// double_buffer_pairs with the per-tile address multiplies removed. Same lane
// layout, loads, stores and FFMAs.
//
// double_buffer_pairs runs 3 IMADs per warp per tile. They use the FMA pipe, so
// each one takes a slot an FFMA could have had: 2,160 M FMA-pipe instructions
// against cuBLAS's 2,148 M.
// CHECK: smsp__inst_executed_pipe_fma.sum should fall to about 2,152 M (one
// IMAD.WIDE survives: ptxas uses it to advance pB).
#include "../harness.cuh"

namespace double_buffer_ptr {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;
constexpr int APAD = 4;  // keeps the transposed A stores off one bank

struct alignas(16) Tile {
  float A[BK][BM + APAD];  // transposed and padded: A[k][m]
  float B[BK][BN];         // B[k][n]
};

// p moved by a byte offset. An add, where tiles[buf].A[k][m] needs a multiply.
template <typename T>
__device__ __forceinline__ T* at(T* p, int bytes) {
  return reinterpret_cast<T*>(reinterpret_cast<char*>(p) + bytes);
}

// MIN_CTAS is the second __launch_bounds__ argument: 2 caps ptxas at 128
// registers, 1 lets it allocate what it likes. See the register cliff above.
template <int MIN_CTAS>
__global__ void __launch_bounds__(256, MIN_CTAS)
kernel(int M, int N, int K, const float* __restrict__ A,
       const float* __restrict__ B, float* __restrict__ C) {
  // 2 x (8 x 132 + 8 x 128) floats = 16,640 B per CTA. Shared memory allows 3
  // CTAs per SM at that size, so it is still not the occupancy limiter.
  // A and B sit in one struct so both flip with the same offset.
  __shared__ Tile tiles[2];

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

  // Every address is formed once here and only moved by adds in the loop.
  const float* pA = &A[a_row * K + a_col];
  const float* pB = &B[b_row * N + b_col];
  const long long stepB = static_cast<long long>(BK) * N;

  float* const wrA = &tiles[0].A[a_col][a_row];
  float* const wrB = &tiles[0].B[b_row][b_col];
  float* const rdA = &tiles[0].A[0][m0];
  float* const rdB = &tiles[0].B[0][n0];
  constexpr int FLIP = sizeof(Tile);

  // Global -> registers. Issues the loads; does not wait for the data.
  auto load_tile = [&](float4& a4, float4& b4) {
    a4 = *reinterpret_cast<const float4*>(pA);
    b4 = *reinterpret_cast<const float4*>(pB);
    pA += BK;
    pB += stepB;
  };

  // Registers -> shared, A transposed on the way in. off is 0 or FLIP.
  auto store_tile = [&](int off, float4 a4, float4 b4) {
    float* const p = at(wrA, off);
    p[0 * (BM + APAD)] = a4.x;
    p[1 * (BM + APAD)] = a4.y;
    p[2 * (BM + APAD)] = a4.z;
    p[3 * (BM + APAD)] = a4.w;
    *reinterpret_cast<float4*>(at(wrB, off)) = b4;
  };

  auto compute_tile = [&](int off) {
    const float* const pa = at(rdA, off);
    const float* const pb = at(rdB, off);
#pragma unroll
    for (int k = 0; k < BK; k++) {
      *reinterpret_cast<float4*>(&a[0]) =
          *reinterpret_cast<const float4*>(&pa[k * (BM + APAD)]);
      *reinterpret_cast<float4*>(&a[4]) =
          *reinterpret_cast<const float4*>(&pa[k * (BM + APAD) + BM / 2]);
      *reinterpret_cast<float4*>(&b[0]) =
          *reinterpret_cast<const float4*>(&pb[k * BN]);
      *reinterpret_cast<float4*>(&b[4]) =
          *reinterpret_cast<const float4*>(&pb[k * BN + BN / 2]);

#pragma unroll
      for (int m = 0; m < TM; m++)
#pragma unroll
        for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
    }
  };

  // Prologue: tile 0 into buffer 0.
  float4 a4, b4;
  load_tile(a4, b4);
  store_tile(0, a4, b4);
  __syncthreads();

  // Compute the tile before k0 from one buffer while the tile at k0 is in
  // flight, then store that tile to the other buffer.
  int off = 0;
  for (int k0 = BK; k0 < K; k0 += BK) {
    load_tile(a4, b4);
    compute_tile(off);
    store_tile(FLIP - off, a4, b4);
    __syncthreads();
    off = FLIP - off;
  }
  compute_tile(off);  // last tile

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

}  // namespace double_buffer_ptr

// order, name, section, shape, align, launcher
REGISTER_KERNEL(90, "double_buffer_ptr", "Double Buffering, paired lanes, no index multiplies",
                "128x128x8 CTA, 2 SMEM buffers, 2 CTA/SM, paired lanes, pointer bumps", 128,
                double_buffer_ptr::launch<2>);