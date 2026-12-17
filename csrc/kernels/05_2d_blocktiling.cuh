#pragma once
// Kernel 5: 2D blocktiling (each thread computes a TM x TN sub-tile).
//
// Push the idea of kernel 4 further. A block of 256 threads computes a
// 128 x 128 tile of C, and each thread owns an 8 x 8 sub-tile. For each k it
// loads TM values of A and TN values of B into registers and does the
// TM x TN outer product:
//
//   per k, per thread: TM + TN = 16 shared loads for TM * TN = 64 FMAs
//
// Most of the work now happens between registers. The cost is register
// pressure (64 accumulators + 16 operands per thread), which lowers occupancy;
// a GEMM with this much reuse doesn't need high occupancy to stay busy.
//
// Tiles are larger than the number of threads, so each thread copies several
// elements of each tile per step, striding by NUM_THREADS / BK rows (A) and
// NUM_THREADS / BN rows (B). Both copies stay coalesced.
//
// Requires M % BM == 0, N % BN == 0, K % BK == 0 (the Python wrapper zero-pads).

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
sgemm_2d_blocktiling(int M, int N, int K,
                     const float* __restrict__ A,
                     const float* __restrict__ B,
                     float* __restrict__ C) {
    constexpr int NUM_THREADS = (BM * BN) / (TM * TN);
    constexpr int A_ROW_STRIDE = NUM_THREADS / BK;  // rows of the A tile copied per pass
    constexpr int B_ROW_STRIDE = NUM_THREADS / BN;  // rows of the B tile copied per pass
    static_assert(NUM_THREADS % BK == 0 && BM % A_ROW_STRIDE == 0, "A tile copy must divide evenly");
    static_assert(NUM_THREADS % BN == 0 && BK % B_ROW_STRIDE == 0, "B tile copy must divide evenly");

    __shared__ float As[BM * BK];  // row-major BM x BK
    __shared__ float Bs[BK * BN];  // row-major BK x BN

    const int tid = threadIdx.x;

    // Top-left corner of this thread's TM x TN sub-tile, in sub-tile units.
    const int threadCol = tid % (BN / TN);
    const int threadRow = tid / (BN / TN);

    const int aRow = tid / BK, aCol = tid % BK;
    const int bRow = tid / BN, bCol = tid % BN;

    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float acc[TM][TN] = {{0.0f}};
    float regM[TM];
    float regN[TN];

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int r = 0; r < BM; r += A_ROW_STRIDE) {
            As[(aRow + r) * BK + aCol] = A[(aRow + r) * K + aCol];
        }
#pragma unroll
        for (int r = 0; r < BK; r += B_ROW_STRIDE) {
            Bs[(bRow + r) * BN + bCol] = B[(bRow + r) * N + bCol];
        }
        __syncthreads();

        A += BK;
        B += BK * N;

#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + k];
#pragma unroll
            for (int j = 0; j < TN; ++j) regN[j] = Bs[k * BN + threadCol * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += regM[i] * regN[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
            C[(threadRow * TM + i) * N + threadCol * TN + j] = acc[i][j];
}
