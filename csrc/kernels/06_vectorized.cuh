#pragma once
// Kernel 6: vectorized memory access + transposed A tile.
//
// Same tiling as kernel 5, with three changes aimed at instruction count:
//
// 1. Global loads use float4 (one 128-bit LDG instead of four 32-bit ones).
//    The A tile (128 x 8 = 1024 floats) and the B tile (8 x 128) are each
//    exactly one float4 per thread.
// 2. The A tile is stored TRANSPOSED in shared memory (As[k][m]). In the inner
//    loop a thread then reads its TM values of A from consecutive addresses,
//    which the compiler can turn into 128-bit shared loads (LDS.128), just
//    like the TN values of B.
// 3. C is written with float4 stores.
//
// Requires M % BM == 0, N % BN == 0, K % BK == 0 and 16-byte-aligned pointers
// (PyTorch allocations are). The Python wrapper zero-pads other shapes.

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
sgemm_vectorized(int M, int N, int K,
                 const float* __restrict__ A,
                 const float* __restrict__ B,
                 float* __restrict__ C) {
    constexpr int NUM_THREADS = (BM * BN) / (TM * TN);
    static_assert(BM * BK == 4 * NUM_THREADS, "each thread loads one float4 of the A tile");
    static_assert(BK * BN == 4 * NUM_THREADS, "each thread loads one float4 of the B tile");
    static_assert(TM % 4 == 0 && TN % 4 == 0, "sub-tiles must be multiples of 4 for float4 access");

    alignas(16) __shared__ float As[BK * BM];  // TRANSPOSED: As[k * BM + m]
    alignas(16) __shared__ float Bs[BK * BN];  // row-major:  Bs[k * BN + n]

    const int tid = threadIdx.x;

    const int threadCol = tid % (BN / TN);
    const int threadRow = tid / (BN / TN);

    // Each thread copies one float4: A from row aRow, columns aCol..aCol+3;
    // B from row bRow, columns bCol..bCol+3.
    const int aRow = tid / (BK / 4);
    const int aCol = (tid % (BK / 4)) * 4;
    const int bRow = tid / (BN / 4);
    const int bCol = (tid % (BN / 4)) * 4;

    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float acc[TM][TN] = {{0.0f}};
    float regM[TM];
    float regN[TN];

    for (int k0 = 0; k0 < K; k0 += BK) {
        const float4 a4 = *reinterpret_cast<const float4*>(&A[aRow * K + aCol]);
        As[(aCol + 0) * BM + aRow] = a4.x;
        As[(aCol + 1) * BM + aRow] = a4.y;
        As[(aCol + 2) * BM + aRow] = a4.z;
        As[(aCol + 3) * BM + aRow] = a4.w;

        *reinterpret_cast<float4*>(&Bs[bRow * BN + bCol]) =
            *reinterpret_cast<const float4*>(&B[bRow * N + bCol]);
        __syncthreads();

        A += BK;
        B += BK * N;

#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) regM[i] = As[k * BM + threadRow * TM + i];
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
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
            *reinterpret_cast<float4*>(&C[(threadRow * TM + i) * N + threadCol * TN + j]) =
                make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
        }
    }
}
