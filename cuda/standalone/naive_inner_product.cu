#include <stdio.h>
#include <stdlib.h>

__global__ void sgemm_naive_inner_product(int M, int N, int K, float* A, float*B, float* C)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if(col < N && row < M){
    float sum = 0;
    for (int i = 0; i < K; i++)
    {
      sum += A[row*K + i] * B[i*N + col];
    }
    C[row*N + col] = sum;
   }
}

int main()
{
  int M = 4096, N = 4096, K = 4096;
  float *hA, *hB, *hC;

  hA = (float*)malloc(M*K*sizeof(float));
  hB = (float*)malloc(K*N*sizeof(float));
  hC = (float*)malloc(M*N*sizeof(float));

  for (int i = 0; i < M*K; i++)
  {
    hA[i] = rand() % 10;
  }

  for (int i = 0; i < K*N; i++)
  {
    hB[i] = rand() % 10;
  }

  float *dA, *dB, *dC;

  cudaMalloc(&dA, M*K*sizeof(float));
  cudaMalloc(&dB, K*N*sizeof(float));
  cudaMalloc(&dC, M*N*sizeof(float));

  cudaMemcpy(dA, hA, M*K*sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB, K*N*sizeof(float), cudaMemcpyHostToDevice);

  dim3 block(32, 8);
  dim3 grid(N/block.x, M/block.y);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // warm-up
  for (int i = 0; i < 2; i++)
    sgemm_naive_inner_product<<<grid, block>>>(M, N, K, dA, dB, dC);
  cudaDeviceSynchronize();

  const int iters = 10;
  cudaEventRecord(start);
  for (int i = 0; i < iters; i++)
    sgemm_naive_inner_product<<<grid, block>>>(M, N, K, dA, dB, dC);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms;
  cudaEventElapsedTime(&ms, start, stop);
  ms /= iters;
  printf("avg time: %.2f ms, %.2f TFLOP/s\n", ms, 2.0 * M * N * K / (ms * 1e-3) / 1e12);
  cudaMemcpy(hC, dC, M*N*sizeof(float), cudaMemcpyDeviceToHost);

  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);

  free(hA);
  free(hB);
  free(hC);

  return 0;

}
