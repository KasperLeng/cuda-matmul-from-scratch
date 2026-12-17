#pragma once
// Kernel 3: shared-memory tiling.
//
// Kernels 1 and 2 read every element of A and B from global memory (or L1/L2)
// once per output element that needs it: each A element is read N times and
// each B element M times.
//
// Here a block of TILE x TILE threads computes a TILE x TILE tile of C. It walks
// along K in steps of TILE. At each step the block cooperatively copies one
// TILE x TILE tile of A and one of B into shared memory (each thread copies one
// element of each), waits at a barrier, and then every thread does TILE FMAs
// reading only from shared memory. Each element loaded from global memory is
// now reused TILE times from fast on-chip memory.
//
// Loads stay coalesced: in a warp, threadIdx.x walks along a row of each tile.
// Bounds checks pad out-of-range elements with zeros, so any M, N, K works.
//
// The new bottleneck: every FMA still needs two shared-memory loads
// (As[ty][k] is a broadcast, Bs[k][tx] is conflict-free), so the kernel ends up
// limited by shared-memory instruction throughput rather than DRAM.

template <int TILE>
__global__ void __launch_bounds__(TILE * TILE)
sgemm_smem_tiling(int M, int N, int K,
                  const float* __restrict__ A,
                  const float* __restrict__ B,
                  float* __restrict__ C) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Cooperative load of one tile of A and one tile of B.
        As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + (k0 + tx)] : 0.0f;
        Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;
        __syncthreads();  // tile fully loaded before anyone reads it

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();  // everyone done reading before the tile is overwritten
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}
