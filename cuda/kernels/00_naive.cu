// Kernel 00 -- naive inner product. One thread per output element, every
// operand read straight from global memory. Section: Inner Product.
//
// The block shape is a template parameter so the same kernel can be registered
// at 32x8, 16x16 and 8x32. All three launch the same 256 threads and issue the
// same number of global requests; only how a warp is laid across the output
// tile changes, which is what decides the sector count per request.
#include "../harness.cuh"

namespace naive {

template <int BX, int BY>
__global__ void kernel(int M, int N, int K, const float* A, const float* B,
                       float* C) {
  int col = blockIdx.x * BX + threadIdx.x;
  int row = blockIdx.y * BY + threadIdx.y;

  if (col < N && row < M) {
    float sum = 0.0f;
    for (int i = 0; i < K; i++) sum += A[row * K + i] * B[i * N + col];
    C[row * N + col] = sum;
  }
}

template <int BX, int BY>
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(BX, BY);
  dim3 grid(ceil_div(N, BX), ceil_div(M, BY));
  kernel<BX, BY><<<grid, block>>>(M, N, K, A, B, C);
}

}  // namespace naive

// order, name, section, shape, align, launcher. The launcher's template
// arguments contain a comma, which is why REGISTER_KERNEL takes the launcher
// as its variadic tail.
REGISTER_KERNEL(0, "naive", "Inner Product", "32x8 block, 1 out/thread", 1,
                naive::launch<32, 8>);
REGISTER_KERNEL(1, "naive_16x16", "Block Shape (sweep)",
                "16x16 block, 1 out/thread", 1, naive::launch<16, 16>);
REGISTER_KERNEL(2, "naive_8x32", "Block Shape (sweep)",
                "8x32 block, 1 out/thread", 1, naive::launch<8, 32>);
