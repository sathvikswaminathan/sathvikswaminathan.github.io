#!/usr/bin/env bash
# Scaffold a new kernel file.
#
#   ./new_kernel.sh 03_prefetch "Software Pipelining"
#
# Writes kernels/03_prefetch.cu with the namespace, launcher and
# REGISTER_KERNEL line already filled in, so the only thing left to write is
# the kernel body. The ladder order is taken from the numeric prefix (03 -> 30)
# so files sort the way the post reads; pass a third argument to override it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

file="${1:?usage: ./new_kernel.sh <NN_name> [\"Section\"] [order]}"
file="${file%.cu}"
section="${2:-TODO Section}"

stem="${file#[0-9][0-9]_}"                      # 03_prefetch -> prefetch
prefix="${file%%_*}"                            # 03_prefetch -> 03
if [[ "$prefix" =~ ^[0-9]+$ ]]; then
  order="${3:-$((10#$prefix * 10))}"
else
  order="${3:?no NN_ prefix, so pass an explicit ladder order}"
  stem="$file"
fi
ns="${stem//[^a-zA-Z0-9_]/_}"

out="$HERE/kernels/$file.cu"
[ -e "$out" ] && { echo "$out already exists" >&2; exit 1; }

cat > "$out" <<'TEMPLATE'
// @FILE@ -- @SECTION@.
//
// TODO: one paragraph on what this kernel changes relative to the previous
// rung of the ladder, and which claim in the post it is meant to settle.
#include "../harness.cuh"

namespace @NS@ {

// Tiling parameters. These are the only numbers that differ between kernels;
// the harness never sees them -- launch() below turns them into a grid.
constexpr int BM = 128, BN = 128, BK = 8;   // CTA tile
constexpr int TM = 8, TN = 8;               // per-thread tile
constexpr int NTHREADS = (BM * BN) / (TM * TN);

__global__ __launch_bounds__(NTHREADS) void kernel(int M, int N, int K,
                                                   const float* A,
                                                   const float* B, float* C) {
  // TODO: the kernel.
  (void)M; (void)N; (void)K; (void)A; (void)B; (void)C;
}

void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<<<grid, NTHREADS>>>(M, N, K, A, B, C);
}

}  // namespace @NS@

// order, name, section, shape, align (sizes must be a multiple of the CTA
// tile -- the harness skips this kernel for sizes that are not), launcher.
REGISTER_KERNEL(@ORDER@, "@NS@", "@SECTION@", "128x128x8 CTA, 8x8/thread", 128,
                @NS@::launch);
TEMPLATE

sed -i "s|@NS@|$ns|g; s|@SECTION@|$section|g; s|@ORDER@|$order|g; s|@FILE@|$file|g" "$out"

echo "wrote kernels/$file.cu  (name: $ns, order: $order)"
echo "next:  make bin/$file && ./bin/$file 4096 20"
