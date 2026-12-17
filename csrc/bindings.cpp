// PyTorch bindings: lets Python call the kernels on torch tensors.

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "sgemm.h"

namespace {

void check_inputs(const torch::Tensor& a, const torch::Tensor& b, int64_t kernel) {
    TORCH_CHECK(kernel >= 1 && kernel <= kNumKernels, "kernel id must be in [1, ", kNumKernels, "], got ", kernel);
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "inputs must be 2-D");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "inputs must be contiguous (row-major)");
    TORCH_CHECK(a.size(1) == b.size(0), "shape mismatch: (", a.size(0), "x", a.size(1), ") @ (",
                b.size(0), "x", b.size(1), ")");
    TORCH_CHECK(a.device() == b.device(), "inputs must be on the same device");

    const int64_t M = a.size(0), K = a.size(1), N = b.size(1);
    TORCH_CHECK(M > 0 && N > 0 && K > 0, "empty matrices are not supported");
    TORCH_CHECK(M * K < (1LL << 31) && K * N < (1LL << 31) && M * N < (1LL << 31),
                "matrices too large for 32-bit indexing");

    const TileRequirement req = sgemm_tile_requirement(static_cast<int>(kernel));
    TORCH_CHECK(M % req.m == 0 && N % req.n == 0 && K % req.k == 0, "kernel ", kernel,
                " needs M % ", req.m, " == 0, N % ", req.n, " == 0 and K % ", req.k,
                " == 0 (got M=", M, ", N=", N, ", K=", K, "). Use sgemm.matmul(), which pads.");
}

void run(const torch::Tensor& a, const torch::Tensor& b, torch::Tensor& c, int64_t kernel) {
    const c10::cuda::CUDAGuard guard(a.device());
    const int M = static_cast<int>(a.size(0));
    const int K = static_cast<int>(a.size(1));
    const int N = static_cast<int>(b.size(1));
    const cudaError_t err = launch_sgemm(static_cast<int>(kernel), M, N, K, a.data_ptr<float>(),
                                         b.data_ptr<float>(), c.data_ptr<float>(),
                                         c10::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess, "kernel launch failed: ", cudaGetErrorString(err));
}

}  // namespace

// c = a @ b, allocating c.
torch::Tensor sgemm(torch::Tensor a, torch::Tensor b, int64_t kernel) {
    check_inputs(a, b, kernel);
    auto c = torch::empty({a.size(0), b.size(1)}, a.options());
    run(a, b, c, kernel);
    return c;
}

// c = a @ b into a preallocated c (used by the benchmark so allocation is not timed).
void sgemm_out(torch::Tensor a, torch::Tensor b, torch::Tensor c, int64_t kernel) {
    check_inputs(a, b, kernel);
    TORCH_CHECK(c.is_cuda() && c.scalar_type() == torch::kFloat32 && c.is_contiguous() &&
                    c.device() == a.device(),
                "output must be a contiguous float32 tensor on the same device");
    TORCH_CHECK(c.dim() == 2 && c.size(0) == a.size(0) && c.size(1) == b.size(1), "output has the wrong shape");
    run(a, b, c, kernel);
}

std::tuple<int64_t, int64_t, int64_t> tile_requirement(int64_t kernel) {
    TORCH_CHECK(kernel >= 1 && kernel <= kNumKernels, "kernel id must be in [1, ", kNumKernels, "]");
    const TileRequirement r = sgemm_tile_requirement(static_cast<int>(kernel));
    return {r.m, r.n, r.k};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sgemm", &sgemm, "C = A @ B with the selected kernel", py::arg("a"), py::arg("b"), py::arg("kernel"));
    m.def("sgemm_out", &sgemm_out, "C = A @ B into a preallocated C", py::arg("a"), py::arg("b"),
          py::arg("c"), py::arg("kernel"));
    m.def("tile_requirement", &tile_requirement, "(m, n, k) multiples a kernel needs", py::arg("kernel"));
}
