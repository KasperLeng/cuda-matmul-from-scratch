// Launch configurations for every kernel live here, in one place.

#include "sgemm.h"

#include "kernels/01_naive.cuh"
#include "kernels/02_coalesced.cuh"
#include "kernels/03_smem_tiling.cuh"
#include "kernels/04_1d_blocktiling.cuh"
#include "kernels/05_2d_blocktiling.cuh"
#include "kernels/06_vectorized.cuh"

namespace {

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Tile sizes. Changing these is the first thing to try when tuning for a
// different GPU (see "Next steps" in the README).
namespace cfg3 { constexpr int TILE = 32; }
namespace cfg4 { constexpr int BM = 64, BN = 64, BK = 8, TM = 8; }
namespace cfg5 { constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8; }
namespace cfg6 { constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8; }

}  // namespace

TileRequirement sgemm_tile_requirement(int kernel) {
    switch (kernel) {
        case kBlocktiling1D: return {cfg4::BM, cfg4::BN, cfg4::BK};
        case kBlocktiling2D: return {cfg5::BM, cfg5::BN, cfg5::BK};
        case kVectorized:    return {cfg6::BM, cfg6::BN, cfg6::BK};
        default:             return {1, 1, 1};  // kernels 1-3 handle any shape
    }
}

cudaError_t launch_sgemm(int kernel, int M, int N, int K,
                         const float* A, const float* B, float* C,
                         cudaStream_t stream) {
    switch (kernel) {
        case kNaive: {
            // threadIdx.x -> row (deliberately uncoalesced, see the kernel)
            dim3 block(32, 32);
            dim3 grid(ceil_div(M, 32), ceil_div(N, 32));
            sgemm_naive<<<grid, block, 0, stream>>>(M, N, K, A, B, C);
            break;
        }
        case kCoalesced: {
            // threadIdx.x -> column
            dim3 block(32, 32);
            dim3 grid(ceil_div(N, 32), ceil_div(M, 32));
            sgemm_coalesced<<<grid, block, 0, stream>>>(M, N, K, A, B, C);
            break;
        }
        case kSmemTiling: {
            using namespace cfg3;
            dim3 block(TILE, TILE);
            dim3 grid(ceil_div(N, TILE), ceil_div(M, TILE));
            sgemm_smem_tiling<TILE><<<grid, block, 0, stream>>>(M, N, K, A, B, C);
            break;
        }
        case kBlocktiling1D: {
            using namespace cfg4;
            dim3 block((BM * BN) / TM);
            dim3 grid(N / BN, M / BM);
            sgemm_1d_blocktiling<BM, BN, BK, TM><<<grid, block, 0, stream>>>(M, N, K, A, B, C);
            break;
        }
        case kBlocktiling2D: {
            using namespace cfg5;
            dim3 block((BM * BN) / (TM * TN));
            dim3 grid(N / BN, M / BM);
            sgemm_2d_blocktiling<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(M, N, K, A, B, C);
            break;
        }
        case kVectorized: {
            using namespace cfg6;
            dim3 block((BM * BN) / (TM * TN));
            dim3 grid(N / BN, M / BM);
            sgemm_vectorized<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(M, N, K, A, B, C);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
