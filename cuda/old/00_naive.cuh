// Kernel 00 -- naive inner product. One thread per output element, every
// operand read straight from global memory. Section: Inner Product.
#pragma once
#include "../common.cuh"

namespace naive {

__global__ void kernel(int M, int N, int K, const float* A, const float* B,
                       float* C) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (col < N && row < M) {
    float sum = 0.0f;
    for (int i = 0; i < K; i++) sum += A[row * K + i] * B[i * N + col];
    C[row * N + col] = sum;
  }
}

inline void launch(int M, int N, int K, const float* A, const float* B,
                   float* C) {
  dim3 block(32, 8);
  dim3 grid(ceil_div(N, block.x), ceil_div(M, block.y));
  kernel<<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace naive
