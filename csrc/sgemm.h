#pragma once
// Host-side interface to the SGEMM kernels. Kept free of PyTorch headers so the
// kernels can also be built and called from plain CUDA C++.

#include <cuda_runtime.h>

// Kernel ids match the file numbers in csrc/kernels/.
enum SgemmKernel : int {
    kNaive = 1,
    kCoalesced = 2,
    kSmemTiling = 3,
    kBlocktiling1D = 4,
    kBlocktiling2D = 5,
    kVectorized = 6,
};

constexpr int kNumKernels = 6;

// Shape constraints: M, N and K must be multiples of these for the given kernel.
struct TileRequirement {
    int m, n, k;
};

TileRequirement sgemm_tile_requirement(int kernel);

// Computes C = A @ B for row-major A (MxK), B (KxN), C (MxN), all on the device.
// Returns the launch error, if any (does not synchronize).
cudaError_t launch_sgemm(int kernel, int M, int N, int K,
                         const float* A, const float* B, float* C,
                         cudaStream_t stream);
