#pragma once
// Kernel 1: naive SGEMM.
//
// One thread computes one element of C = A @ B (all row-major, A is MxK, B is KxN).
//
// The thread->element mapping is the "obvious" one if you think in matrix
// notation: threadIdx.x picks the ROW and threadIdx.y picks the COLUMN.
// That turns out to be the wrong choice on a GPU. The 32 threads of a warp
// have consecutive threadIdx.x values, so they work on 32 different rows of C:
//
//   A[row * K + k]  -> 32 different rows of A, 32 separate memory transactions
//   B[k * N + col]  -> every thread reads the same address (a broadcast)
//   C[row * N + col] -> 32 stores, each to a different row
//
// Kernel 2 fixes exactly this and nothing else.

__global__ void sgemm_naive(int M, int N, int K,
                            const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}
