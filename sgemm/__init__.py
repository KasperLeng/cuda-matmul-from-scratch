"""Python entry point for the SGEMM kernels.

    import sgemm
    c = sgemm.matmul(a, b, kernel="vectorized")   # a, b: float32 CUDA tensors

The CUDA extension is compiled on first use with torch.utils.cpp_extension
(takes a minute or two the first time, then it is cached). torch is imported
lazily so the plotting/report scripts can import the kernel names without it.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSRC = ROOT / "csrc"

# Kernel name -> id (the id matches the file number in csrc/kernels/).
KERNELS = {
    "naive": 1,
    "coalesced": 2,
    "smem_tiling": 3,
    "blocktiling_1d": 4,
    "blocktiling_2d": 5,
    "vectorized": 6,
}

# The baseline: torch.matmul on float32 with TF32 disabled, which runs cuBLAS SGEMM.
BASELINE = "cublas"

ORDER = list(KERNELS) + [BASELINE]

LABELS = {
    "naive": "1. Naive",
    "coalesced": "2. Coalesced",
    "smem_tiling": "3. Shared-mem tiling",
    "blocktiling_1d": "4. 1D blocktiling",
    "blocktiling_2d": "5. 2D blocktiling",
    "vectorized": "6. Vectorized",
    "cublas": "cuBLAS",
}

_ext = None


def ext():
    """Builds (once) and returns the compiled extension module."""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        # SGEMM_VERBOSE_BUILD=1 shows the build log, including ptxas's per-kernel
        # register and shared-memory usage. The flags are the same either way, so
        # switching it on or off doesn't trigger a rebuild.
        verbose = os.environ.get("SGEMM_VERBOSE_BUILD") == "1"
        cuda_flags = [
            "-O3",
            "-lineinfo",     # lets Nsight Compute map SASS back to source lines
            "-Xptxas=-v",    # ptxas reports registers / smem / spills per kernel
        ]
        _ext = load(
            name="sgemm_ext",
            sources=[str(CSRC / "bindings.cpp"), str(CSRC / "sgemm.cu")],
            extra_include_paths=[str(CSRC)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=cuda_flags,
            verbose=verbose,
        )
    return _ext


def disable_tf32():
    """Makes the cuBLAS baseline true FP32. (TF32 only exists on Ampere and newer.)"""
    import torch

    # "highest" = plain FP32 math in torch.matmul (this is the default, but a
    # notebook or library may have changed it).
    torch.set_float32_matmul_precision("highest")


def _round_up(x, m):
    return ((x + m - 1) // m) * m


def matmul(a, b, kernel="vectorized"):
    """C = A @ B with one of our kernels (or kernel="cublas" for torch.matmul).

    Kernels 4-6 need dimensions that are multiples of their tile sizes; for
    other shapes the inputs are zero-padded and the result is sliced back.
    """
    import torch
    import torch.nn.functional as F

    if kernel == BASELINE:
        return torch.matmul(a, b)
    if kernel not in KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}; choose from {ORDER}")
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"cannot multiply {tuple(a.shape)} by {tuple(b.shape)}")

    kid = KERNELS[kernel]
    a = a.contiguous()
    b = b.contiguous()
    M, K = a.shape
    N = b.shape[1]
    m_mult, n_mult, k_mult = ext().tile_requirement(kid)
    Mp, Np, Kp = _round_up(M, m_mult), _round_up(N, n_mult), _round_up(K, k_mult)

    if (Mp, Np, Kp) == (M, N, K):
        return ext().sgemm(a, b, kid)

    a_p = F.pad(a, (0, Kp - K, 0, Mp - M))  # pad columns (K) then rows (M)
    b_p = F.pad(b, (0, Np - N, 0, Kp - K))  # pad columns (N) then rows (K)
    return ext().sgemm(a_p, b_p, kid)[:M, :N].contiguous()


def gpu_info():
    """A few facts about the current GPU, saved next to the benchmark results."""
    import torch

    p = torch.cuda.get_device_properties(0)
    return {
        "name": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "memory_gb": round(p.total_memory / 1024**3, 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
