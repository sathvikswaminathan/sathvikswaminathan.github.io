// double_buffer_ptr plus a balanced last wave.
//
// 4096^3 is 1,024 tiles on 80 slots (40 SMs x 2 CTAs): 12.8 waves, so some SMs
// idle at the end and 1.5% of the run is lost. cuBLAS also launches 12.8 waves.
// Here the first 960 tiles fill 12 waves, and the last 64 are cut into 5 pieces
// along K: 320 short blocks, exactly 4 per slot.
//
// CHECK: sm__cycles_elapsed.avg against double_buffer_ptr (28.05 M) and cuBLAS
// (27.83 M). Balanced, the model says about 27.7 M.
// NOTE: launch() also zeroes the split tiles of C. ncu times the kernel alone, so
// compare end-to-end time with cuBLAS as well.
#include "../harness.cuh"

namespace double_buffer_balanced {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;
constexpr int APAD = 4;  // keeps the transposed A stores off one bank

struct alignas(16) Tile {
  float A[BK][BM + APAD];  // transposed and padded: A[k][m]
  float B[BK][BN];         // B[k][n]
};

// p moved by a byte offset. An add, where tiles[buf].A[k][m] needs a multiply.
template <typename T>
__device__ __forceinline__ T* at(T* p, long long bytes) {
  return reinterpret_cast<T*>((char*)p + bytes);
}

// Blocks 0 .. n_full-1 each compute one tile of C over all of K. The remaining
// tiles do not fill a wave, so each is cut into `split` blocks along K, and those
// blocks add their partial sums into C (zeroed by launch).
__global__ void __launch_bounds__(256, 2)
kernel(int N, int K, int n_full, int split, long long stepB,
       const float* __restrict__ A, const float* __restrict__ B, float* C) {
  // 16,640 B per CTA. A and B sit in one struct so both flip with one offset.
  __shared__ Tile tiles[2];

  const int tid = threadIdx.x;
  const int block = blockIdx.x;
  const bool whole = block < n_full;
  const int tile = whole ? block : n_full + (block - n_full) / split;
  const int part = whole ? 0 : (block - n_full) % split;
  const int parts = whole ? 1 : split;

  // This block's range of K, in steps of BK.
  const int steps_total = K / BK;
  const int first = static_cast<int>(static_cast<long long>(part) * steps_total / parts);
  const int last = static_cast<int>(static_cast<long long>(part + 1) * steps_total / parts);

  const int bx = tile % (N / BN);
  const int by = tile / (N / BN);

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

  A += static_cast<long long>(by) * BM * K + first * BK;
  B += static_cast<long long>(first) * BK * N + bx * BN;
  C += static_cast<long long>(by) * BM * N + bx * BN;

  const int a_row = tid / 2;
  const int a_col = (tid % 2) * 4;
  const int b_row = tid / 32;
  const int b_col = (tid % 32) * 4;

  float acc[TM][TN] = {};
  alignas(16) float a[TM], b[TN];

  // Every address is formed once here and only moved by adds in the loop.
  const float* pA = &A[a_row * K + a_col];
  const float* pB = &B[b_row * N + b_col];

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
    pB = at(pB, stepB);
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

  // Compute one tile from one buffer while the next tile is in flight, then
  // store that next tile to the other buffer.
  int off = 0;
  for (int left = last - first - 1; left > 0; left--) {
    load_tile(a4, b4);
    compute_tile(off);
    store_tile(FLIP - off, a4, b4);
    __syncthreads();
    off = FLIP - off;
  }
  compute_tile(off);  // last tile

  // Epilogue. acc rows 0-3 belong at m0, rows 4-7 at m1.
  if (whole) {
#pragma unroll
    for (int m = 0; m < TM; m++) {
      const int row = m < TM / 2 ? m0 + m : m1 + m - TM / 2;
      *reinterpret_cast<float4*>(&C[row * N + n0]) =
          make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
      *reinterpret_cast<float4*>(&C[row * N + n1]) =
          make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
    }
  } else {
#pragma unroll
    for (int m = 0; m < TM; m++) {
      const int row = m < TM / 2 ? m0 + m : m1 + m - TM / 2;
#pragma unroll
      for (int n = 0; n < TN; n++)
        atomicAdd(&C[row * N + (n < TN / 2 ? n0 + n : n1 + n - TN / 2)], acc[m][n]);
    }
  }
}

struct Plan {
  int n_full;  // tiles computed whole
  int split;   // blocks per leftover tile
  int blocks;  // total blocks to launch
};

// slots = blocks resident on the whole GPU. Cut the leftover tiles into the
// fewest pieces that fill whole waves, unless the pieces would get too short for
// their start-up cost to be worth it.
inline Plan make_plan(int n_tiles, int slots, int steps) {
  constexpr int MIN_STEPS = 32;
  const int n_full = n_tiles / slots * slots;
  const int left = n_tiles - n_full;
  if (left == 0) return {n_tiles, 1, n_tiles};
  int a = slots, g = left;  // gcd
  while (a % g) { const int t = a % g; a = g; g = t; }
  int split = slots / g;
  if (split > steps / MIN_STEPS) split = steps / MIN_STEPS;
  if (split < 2) return {n_tiles, 1, n_tiles};
  return {n_full, split, n_full + left * split};
}

// M and N are multiples of 128 (the align passed to REGISTER_KERNEL).
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);

  const int gn = N / BN;
  const int n_tiles = (M / BM) * gn;
  const Plan p = make_plan(n_tiles, 2 * sms, K / BK);

  // Zero the leftover tiles of C: the rest of a partly used block row, then the
  // full block rows below it.
  if (p.n_full < n_tiles) {
    const size_t pitch = static_cast<size_t>(N) * sizeof(float);
    int by = p.n_full / gn;
    const int bx = p.n_full % gn;
    if (bx) {
      cudaMemset2DAsync(C + static_cast<size_t>(by) * BM * N + bx * BN, pitch, 0,
                        static_cast<size_t>(gn - bx) * BN * sizeof(float), BM);
      by++;
    }
    if (by * BM < M)
      cudaMemsetAsync(C + static_cast<size_t>(by) * BM * N, 0, (M - by * BM) * pitch);
  }
  kernel<<<p.blocks, 256>>>(N, K, p.n_full, p.split,
                            static_cast<long long>(BK) * N * sizeof(float), A, B, C);
}

}  // namespace double_buffer_balanced

// order, name, section, shape, align, launcher
REGISTER_KERNEL(100, "double_buffer_balanced", "Double Buffering, balanced last wave",
                "128x128x8 CTA, 2 SMEM buffers, 2 CTA/SM, split-K tail", 128,
                double_buffer_balanced::launch);