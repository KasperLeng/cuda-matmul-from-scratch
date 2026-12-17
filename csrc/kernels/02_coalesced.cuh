#pragma once
// Kernel 2: global memory coalescing.
//
// Same algorithm as kernel 1. The only change is which index the fast-moving
// threadIdx.x controls: now it picks the COLUMN. Inside a warp the 32 threads
// share one row and cover 32 consecutive columns, so:
//
//   A[row * K + k]   -> all 32 threads read the same address (broadcast)
//   B[k * N + col]   -> 32 consecutive floats = one 128-byte line, one transaction
//   C[row * N + col] -> 32 consecutive floats, one transaction
//
// The hardware merges ("coalesces") a warp's accesses to consecutive addresses
// into as few memory transactions as possible. Swapping two lines is enough
// to cut global memory traffic per FMA dramatically.

__global__ void sgemm_coalesced(int M, int N, int K,
                                const float* __restrict__ A,
                                const float* __restrict__ B,
                                float* __restrict__ C) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}
