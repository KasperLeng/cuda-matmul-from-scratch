# CUDA matmul from scratch

An FP32 matrix multiply (SGEMM, `C = A @ B`) written in CUDA and optimized in six steps, from a naive kernel to a vectorized 2D-tiled one. At every step the kernel is

- **checked** against PyTorch (float64 reference and `torch.matmul`),
- **benchmarked** against cuBLAS with CUDA events, and
- **profiled** with Nsight Compute to find what limits it, which decides the next step.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/cuda-matmul-from-scratch/blob/main/notebooks/colab.ipynb)

## Results

<!-- RESULTS:START -->
_Run the notebook (or the commands below), then `python scripts/make_report.py` fills in this section with your GPU's numbers, the charts and the profiling table._
<!-- RESULTS:END -->

## The six steps

The core idea of the whole project is **data reuse**. A 4096³ matmul does 2·4096³ ≈ 137 GFLOP of work on only 3·4096²·4 B ≈ 201 MB of data, so each number fetched from DRAM could in principle feed hundreds of FLOPs. Every step below moves reuse one level closer to the arithmetic units: DRAM → shared memory → registers.

| Step | File | What changes | Global loads per FMA | Shared loads per FMA |
|---|---|---|---|---|
| 1. Naive | [`01_naive.cuh`](csrc/kernels/01_naive.cuh) | One thread per output; `threadIdx.x` picks the row | 2 (uncoalesced) | — |
| 2. Coalesced | [`02_coalesced.cuh`](csrc/kernels/02_coalesced.cuh) | `threadIdx.x` picks the column instead | 2 (coalesced) | — |
| 3. Shared-mem tiling | [`03_smem_tiling.cuh`](csrc/kernels/03_smem_tiling.cuh) | 32×32 tiles of A and B staged in shared memory | 1/16 | 2 |
| 4. 1D blocktiling | [`04_1d_blocktiling.cuh`](csrc/kernels/04_1d_blocktiling.cuh) | 64×64 block tile, each thread computes 8 outputs | 1/32 | 9/8 |
| 5. 2D blocktiling | [`05_2d_blocktiling.cuh`](csrc/kernels/05_2d_blocktiling.cuh) | 128×128 block tile, each thread computes an 8×8 sub-tile | 1/64 | 1/4 |
| 6. Vectorized | [`06_vectorized.cuh`](csrc/kernels/06_vectorized.cuh) | 128-bit loads/stores, A tile stored transposed | 1/64 | 1/4 (as 4× fewer instructions) |

"Loads per FMA" counts float loads issued per fused multiply-add. For kernels 1–2 many of those loads hit in L1/L2, which is exactly what coalescing helps with.

### 1. Naive

Each thread computes one element of C with a loop over K. The mapping `row = threadIdx.x` looks natural but puts the 32 threads of a warp on 32 different rows, so each warp-wide load of A touches 32 different cache lines and each store to C does the same.

**Profiler notes:** TODO (what Nsight Compute showed: memory vs compute throughput, global-load sectors per request)

### 2. Global memory coalescing

Swapping which index `threadIdx.x` controls (`col` instead of `row`) makes a warp read 32 *consecutive* floats of B (one 128-byte transaction) and broadcast a single value of A. Same math, same number of loads, far fewer memory transactions.

**Profiler notes:** TODO

### 3. Shared-memory tiling

A 32×32 thread block walks along K, copying a 32×32 tile of A and of B into shared memory per step, then each thread does 32 FMAs out of shared memory. Each value fetched from global memory is reused 32 times. Two `__syncthreads()` per step: one so no thread reads a half-loaded tile, one so no thread overwrites a tile others are still reading. The bottleneck moves to shared memory: every FMA still needs two shared loads.

**Profiler notes:** TODO

### 4. 1D blocktiling

Each thread computes 8 vertically adjacent outputs. Per step of k it loads one value of B into a register and reuses it for 8 FMAs, so shared loads per FMA drop from 2 to 9/8. More work per thread, fewer threads per output.

**Profiler notes:** TODO

### 5. 2D blocktiling

Each thread owns an 8×8 sub-tile of a 128×128 block tile. Per k it loads 8 values of A and 8 of B into registers and does all 64 products (an outer product). Shared loads per FMA drop to 1/4. The cost is ~120 registers per thread, which lowers occupancy; with this much instruction-level parallelism per thread, that is a good trade.

**Profiler notes:** TODO

### 6. Vectorized loads, transposed A tile

Same tiling as step 5. Global loads and the C stores use `float4` (one 128-bit instruction instead of four 32-bit ones), and the A tile is stored transposed in shared memory so each thread's 8 values of A are contiguous and load as two 128-bit shared loads. The PTX confirms it: the inner loop has 32 `ld.shared.v4` per tile step and no scalar shared loads.

**Profiler notes:** TODO

## Methodology

- **Correctness.** `tests/test_correctness.py` runs every kernel on square, rectangular and awkward shapes (e.g. 33×65×17) and compares against a float64 reference and against `torch.matmul`, with a tolerance that grows like √K (FP32 rounding). The benchmark also re-checks every kernel at every size before timing it.
- **Baseline.** `torch.matmul` on float32 with TF32 disabled, which calls cuBLAS SGEMM.
- **Timing.** Inputs and output are preallocated; each kernel is warmed up, then timed with CUDA events around a batch of back-to-back launches (~0.2 s), repeated 5 times; the median is reported. GFLOPS = 2·M·N·K / time.
- **Profiling.** One launch per kernel under `ncu --set full`, isolated with `cudaProfilerStart/Stop` (`--profile-from-start off`). ncu flushes caches and locks clocks to base between replays, so its durations are longer than the benchmark's; use it for *why*, and the benchmark for *how fast*.
- **Caveats.** Free Colab/Kaggle GPUs don't let you lock clocks, so expect a few percent run-to-run variation. Kernels 4–6 need dimensions that are multiples of their tiles (64/128 for M and N, 8 for K); `sgemm.matmul()` zero-pads other shapes. Only square sizes are benchmarked.

## Running it

**On Colab (free T4):** open `notebooks/colab.ipynb` with the badge above, choose *Runtime → Change runtime type → T4 GPU*, and run all cells. It builds the kernels, runs the tests, benchmarks, draws the charts, profiles every kernel and writes the results into this README.

**Anywhere with an NVIDIA GPU, PyTorch and the CUDA toolkit:**

```bash
pip install ninja pytest matplotlib
python -m pytest -q                      # correctness (first run compiles the kernels)
python bench/benchmark.py                # results/benchmark.csv
python scripts/plot_results.py           # results/*.png
bash profiling/profile_all.sh 4096       # results/ncu/*.ncu-rep + results/ncu_summary.md
python scripts/make_report.py            # writes the numbers into README.md
```

See [`docs/profiling.md`](docs/profiling.md) for how to read the Nsight Compute reports and what to look for at each step.

## Layout

```
csrc/kernels/0N_*.cuh     the six kernels, one per file, each with a header comment
csrc/sgemm.cu             launch configurations (grid, block, tile sizes)
csrc/bindings.cpp         PyTorch bindings with input checks
sgemm/__init__.py         Python API: sgemm.matmul(a, b, kernel), builds the extension on first use
tests/                    correctness tests (pytest)
bench/benchmark.py        timing vs cuBLAS
profiling/                Nsight Compute scripts and summarizer
scripts/                  charts and README report
notebooks/colab.ipynb     runs everything on a free GPU
```

## Next steps

- **Shared-memory bank conflicts.** The transposed store of A in step 6 and the strided B reads in step 5 conflict; padding or swizzling the shared arrays removes that.
- **Warptiling.** Add a level between block and thread tiles so each warp works on a contiguous sub-tile, improving register reuse and shared-memory access patterns.
- **Double buffering.** Load the next tile while computing on the current one (with `cp.async` on Ampere and newer).
- **Autotuning** BM/BN/BK/TM/TN per GPU instead of fixed values.
- **Tensor cores** via WMMA for FP16/BF16 inputs, which is how cuBLAS gets its biggest wins on modern GPUs.

## References

- Simon Boehm, [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM): the walkthrough this project follows.
- NVIDIA, [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) (coalescing, shared memory).
- NVIDIA, [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/).
- NVIDIA, [CUTLASS](https://github.com/NVIDIA/cutlass): production GEMM templates built on the same hierarchy.
