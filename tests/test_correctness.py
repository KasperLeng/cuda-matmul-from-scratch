"""Every kernel must match PyTorch on square, rectangular and awkward shapes.

Run from the repo root:  python -m pytest -q
"""

import math

import pytest
import torch

import sgemm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

SHAPES = [
    (128, 128, 128),
    (256, 512, 128),   # M != N
    (512, 256, 1024),  # long K
    (1024, 1024, 1024),
    (1, 1, 1),
    (33, 65, 17),      # nothing divides evenly: kernels 4-6 go through padding
    (100, 300, 257),
    (129, 127, 8),
]


@pytest.fixture(scope="module", autouse=True)
def fp32_baseline():
    sgemm.disable_tf32()


def make_inputs(M, N, K):
    g = torch.Generator(device="cuda").manual_seed(M * 1_000_003 + N * 1009 + K)
    a = torch.rand(M, K, device="cuda", generator=g) * 2 - 1
    b = torch.rand(K, N, device="cuda", generator=g) * 2 - 1
    return a, b


def tolerance(K):
    # FP32 rounding error in a length-K dot product grows roughly like sqrt(K).
    # An indexing bug produces errors of order 1, far above this.
    return dict(rtol=1e-4, atol=1e-4 * math.sqrt(K) + 1e-5)


@pytest.mark.parametrize("M,N,K", SHAPES)
@pytest.mark.parametrize("kernel", list(sgemm.KERNELS))
def test_matches_pytorch(kernel, M, N, K):
    a, b = make_inputs(M, N, K)
    out = sgemm.matmul(a, b, kernel)
    torch.cuda.synchronize()

    assert out.shape == (M, N)
    assert torch.isfinite(out).all()

    exact = (a.double() @ b.double()).float()          # float64 reference
    torch.testing.assert_close(out, exact, **tolerance(K))

    cublas = torch.matmul(a, b)                         # what cuBLAS gives
    tol = tolerance(K)
    torch.testing.assert_close(out, cublas, rtol=2 * tol["rtol"], atol=2 * tol["atol"])


@pytest.mark.parametrize("kernel", list(sgemm.KERNELS))
def test_transposed_inputs(kernel):
    a, b = make_inputs(256, 256, 256)
    out = sgemm.matmul(a.t(), b.t(), kernel)  # non-contiguous views
    torch.testing.assert_close(out, (a.t().double() @ b.t().double()).float(), **tolerance(256))


def test_raw_kernel_rejects_unpadded_shape():
    a = torch.zeros(100, 64, device="cuda")
    b = torch.zeros(64, 128, device="cuda")
    with pytest.raises(RuntimeError, match="needs M"):
        sgemm.ext().sgemm(a, b, sgemm.KERNELS["vectorized"])


def test_rejects_wrong_dtype():
    a = torch.zeros(128, 128, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="float32"):
        sgemm.ext().sgemm(a, a, sgemm.KERNELS["naive"])


def test_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        sgemm.matmul(torch.zeros(4, 5, device="cuda"), torch.zeros(6, 4, device="cuda"), "naive")
