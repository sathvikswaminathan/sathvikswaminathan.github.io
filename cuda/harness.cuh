// The only header a kernel file needs to include.
//
// Everything that is the same for every kernel in the ladder -- allocation,
// the cuBLAS reference, the correctness check, the timing loop, argument
// parsing, and main() itself -- lives in harness.cu. A kernel file contains
// the __global__ function, a launcher that does that kernel's own grid/block
// math, and one REGISTER_KERNEL line. Nothing central has to be edited to add
// a kernel: the Makefile globs kernels/*.cu and each file registers itself at
// static-initialization time.
//
// Minimal kernel file:
//
//   #include "../harness.cuh"
//   namespace mykernel {
//   __global__ void kernel(int M, int N, int K, const float* A,
//                          const float* B, float* C) { ... }
//   void launch(int M, int N, int K, const float* A, const float* B,
//               float* C) {
//     dim3 block(32, 8);
//     dim3 grid(ceil_div(N, 32), ceil_div(M, 8));
//     kernel<<<grid, block>>>(M, N, K, A, B, C);
//   }
//   }  // namespace mykernel
//   REGISTER_KERNEL(10, "mykernel", "Some Section", "32x8 block", 32,
//                   mykernel::launch);
//
// See README.md for the long version.
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t _e = (call);                                                  \
    if (_e != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
              cudaGetErrorString(_e));                                        \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Launches thrown away before any measurement, so the clocks have settled and
// the instruction cache is warm by the time the timed loop starts. `prof` mode
// runs the same number before the launch ncu profiles, which is why colab.sh
// passes `--launch-skip` with this value: the profiled launch is then in the
// same state as a timed one. colab.sh reads the number straight out of this
// line, so keep the literal where it is.
inline constexpr int kWarmupLaunches = 3;

// Every launcher has this signature; the harness never sees a tile parameter.
using LaunchFn = void (*)(int M, int N, int K, const float* A, const float* B,
                          float* C);

struct Kernel {
  int order;            // position in the ladder; the listing is sorted by it
  const char* name;     // what you type: ./gemm <name>
  const char* section;  // the section of the post this kernel belongs to
  const char* shape;    // tile parameters, for `./gemm list`
  int align;            // sizes must be a multiple of this (the CTA tile)
  LaunchFn launch;      // does this kernel's own grid/block math
};

// Defined in harness.cu. The registry is a function-local static, so it is
// alive before any translation unit's static initializers run.
std::vector<Kernel>& kernel_registry();
bool register_kernel(const Kernel& k);

#define CUDA_HARNESS_CAT2(a, b) a##b
#define CUDA_HARNESS_CAT(a, b) CUDA_HARNESS_CAT2(a, b)

// Variadic in the last argument so a templated launcher with commas in its
// argument list -- regtile::launch<true, true> -- does not get split into two
// macro arguments.
#define REGISTER_KERNEL(order, name, section, shape, align, ...)              \
  static const bool CUDA_HARNESS_CAT(cuda_harness_reg_, __LINE__) =           \
      register_kernel(Kernel{(order), (name), (section), (shape), (align),    \
                             (__VA_ARGS__)})
