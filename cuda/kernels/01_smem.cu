// Kernel 01 -- block tiling into shared memory, still one output per thread.
// Each k tile is staged in SMEM and reused by all 32 threads of a row/column,
// so the arithmetic intensity rises from 0.5 to 16 FMAs per global load.
// There is no register tile yet: every FFMA still costs two LDS.
// Section: Block Tiling.
#include "../harness.cuh"

namespace smem {

constexpr int BM = 32, BN = 32, BK = 32;

__global__ void kernel(int M, int N, int K, const float* A, const float* B,
                       float* C) {
  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int tx = threadIdx.x;  // 0..BK-1 within a row of As, column of Bs/C
  const int ty = threadIdx.y;  // 0..BM-1 row of As/C
  const int row = blockIdx.y * BM + ty;
  const int col = blockIdx.x * BN + tx;

  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += BK) {
    As[ty][tx] = A[row * K + k0 + tx];    // coalesced: 32 consecutive k
    Bs[ty][tx] = B[(k0 + ty) * N + col];  // coalesced: 32 consecutive n
    __syncthreads();

    for (int k = 0; k < BK; k++) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  C[row * N + col] = acc;
}

void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(BK, BM);  // 32 x 32 = 1024 threads
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace smem

// order, name, section, shape, align, launcher
REGISTER_KERNEL(10, "smem", "Block Tiling", "32x32x32 CTA, 1 out/thread", 32,
                smem::launch);
