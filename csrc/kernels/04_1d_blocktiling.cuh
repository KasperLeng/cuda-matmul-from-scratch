#pragma once
// Kernel 4: 1D blocktiling (each thread computes a column of TM outputs).
//
// Kernel 3 does 1 FMA per 2 shared-memory loads. To raise that ratio, give
// each thread more work: a block computes a BM x BN tile of C using
// (BM * BN) / TM threads, and each thread computes TM vertically adjacent
// outputs. For each k it loads ONE value of B into a register and reuses it
// for TM FMAs against TM values of A:
//
//   per k, per thread: 1 + TM shared loads for TM FMAs   (kernel 3: 2 loads per FMA)
//
// Within a warp all threads share threadRow, so the A loads are broadcasts.
// The tiles along K are only BK wide, so each thread copies exactly one
// element of the A tile and one of the B tile per step.
//
// Requires M % BM == 0, N % BN == 0, K % BK == 0 (the Python wrapper zero-pads).

template <int BM, int BN, int BK, int TM>
__global__ void __launch_bounds__((BM * BN) / TM)
sgemm_1d_blocktiling(int M, int N, int K,
                     const float* __restrict__ A,
                     const float* __restrict__ B,
                     float* __restrict__ C) {
    constexpr int NUM_THREADS = (BM * BN) / TM;
    static_assert(BM * BK == NUM_THREADS, "each thread loads one element of the A tile");
    static_assert(BK * BN == NUM_THREADS, "each thread loads one element of the B tile");

    __shared__ float As[BM * BK];  // row-major BM x BK
    __shared__ float Bs[BK * BN];  // row-major BK x BN

    const int tid = threadIdx.x;

    // Where this thread's outputs sit inside the BM x BN tile.
    const int threadCol = tid % BN;
    const int threadRow = tid / BN;  // in units of TM rows

    // Which element of each tile this thread copies.
    const int aRow = tid / BK, aCol = tid % BK;
    const int bRow = tid / BN, bCol = tid % BN;

    // Move the pointers to this block's starting tiles.
    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float acc[TM] = {0.0f};

    for (int k0 = 0; k0 < K; k0 += BK) {
        As[aRow * BK + aCol] = A[aRow * K + aCol];
        Bs[bRow * BN + bCol] = B[bRow * N + bCol];
        __syncthreads();

        A += BK;
        B += BK * N;

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float b = Bs[k * BN + threadCol];  // reused TM times from a register
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                acc[i] += As[(threadRow * TM + i) * BK + k] * b;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        C[(threadRow * TM + i) * N + threadCol] = acc[i];
    }
}
