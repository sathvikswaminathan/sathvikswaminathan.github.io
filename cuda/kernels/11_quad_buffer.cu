// double_buffer_balanced with four shared-memory buffers instead of two, and so
// one __syncthreads per two tiles instead of one per tile. Same lanes, loads,
// stores and FFMAs, and still one prefetched tile in registers.
//
// CHECK first: launch__occupancy_limit_shared_mem must be 2. The kernel needs all
// 64 KB of an SM's shared memory; at 1 it loses half its warps.
// CHECK then: barrier stall against double_buffer_balanced (4.58%), and
// sm__cycles_elapsed.avg against its 27.77 M.
#include "../harness.cuh"

namespace quad_buffer {

constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;
constexpr int SLOTS = 4;  // tiles held in shared memory

struct alignas(16) Tile {
  float A[BK][BM];  // transposed; rows k = 4..7 are stored at column m ^ 16
  float B[BK][BN];  // B[k][n]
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
  // 4 x 8,192 B = 32,768 B per CTA, so 2 CTAs use all 64 KB. That is why A is
  // not padded: 4 more floats per row would leave room for only 1 CTA.
  __shared__ Tile tiles[SLOTS];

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

  // a_col is 0 or 4. The m ^ 16 shift for k = 4..7 does the padding's job: it
  // puts the two groups of lanes in a storing warp on different banks.
  float* const wrA = &tiles[0].A[a_col][a_row ^ (a_col * 4)];
  float* const wrB = &tiles[0].B[b_row][b_col];
  float* const rdA = &tiles[0].A[0][m0];
  float* const rdA2 = &tiles[0].A[4][m0 ^ 16];
  float* const rdB = &tiles[0].B[0][n0];
  constexpr int MASK = SLOTS * sizeof(Tile) - 1;  // a power of two, minus one

  // Global -> registers. Issues the loads; does not wait for the data.
  auto load_tile = [&](float4& a4, float4& b4) {
    a4 = *reinterpret_cast<const float4*>(pA);
    b4 = *reinterpret_cast<const float4*>(pB);
    pA += BK;
    pB = at(pB, stepB);
  };

  // Registers -> shared, A transposed on the way in. off picks the slot.
  auto store_tile = [&](int off, float4 a4, float4 b4) {
    float* const p = at(wrA, off);
    p[0 * BM] = a4.x;
    p[1 * BM] = a4.y;
    p[2 * BM] = a4.z;
    p[3 * BM] = a4.w;
    *reinterpret_cast<float4*>(at(wrB, off)) = b4;
  };

  auto compute_tile = [&](int off) {
    const float* const pa = at(rdA, off);
    const float* const pa2 = at(rdA2, off);
    const float* const pb = at(rdB, off);
#pragma unroll
    for (int k = 0; k < BK; k++) {
      const float* const row = k < 4 ? pa + k * BM : pa2 + (k - 4) * BM;
      *reinterpret_cast<float4*>(&a[0]) =
          *reinterpret_cast<const float4*>(&row[0]);
      *reinterpret_cast<float4*>(&a[4]) =
          *reinterpret_cast<const float4*>(&row[BM / 2]);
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

  // Prologue: tiles 0 and 1 into slots 0 and 1.
  float4 a4, b4;
  load_tile(a4, b4);
  store_tile(0, a4, b4);
  load_tile(a4, b4);
  store_tile(sizeof(Tile), a4, b4);
  __syncthreads();

  // Tile t lives in slot t % 4. Iteration i computes tile i and stores tile
  // i + 2, so each slot is written two iterations before it is read and read two
  // iterations before it is overwritten. One barrier every second iteration
  // always falls in between.
  const int n = last - first;
  int off = 0;
  for (int i = 0; i < n - 2; i++) {
    load_tile(a4, b4);
    compute_tile(off);
    store_tile((off + 2 * static_cast<int>(sizeof(Tile))) & MASK, a4, b4);
    off = (off + static_cast<int>(sizeof(Tile))) & MASK;
    if (i & 1) __syncthreads();
  }
  __syncthreads();
  compute_tile(off);
  compute_tile((off + static_cast<int>(sizeof(Tile))) & MASK);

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

}  // namespace quad_buffer

// order, name, section, shape, align, launcher
REGISTER_KERNEL(66, "quad_buffer", "Four buffers, one barrier per two tiles",
                "128x128x8 CTA, 4 SMEM buffers, 2 CTA/SM, split-K tail", 128,
                quad_buffer::launch);