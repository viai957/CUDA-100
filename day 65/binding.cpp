#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

cudaError_t swiglu_forward(const float *x, float *out, long long T, int H,
                           int num_sms, cudaStream_t stream);
cudaError_t swiglu_backward(const float *dout, const float *x, float *dx, long long T, int H,
                            int num_sms, cudaStream_t stream);

static void check_input(const torch::Tensor &t, const char *name)
{
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// x: (..., 2H) packed [gate | up]  ->  out: (..., H)
torch::Tensor swiglu_fwd(torch::Tensor x)
{
    check_input(x, "x");
    const int64_t two_h = x.size(-1);
    TORCH_CHECK(two_h % 2 == 0, "last dimension of x must be even (packed gate|up)");
    const int64_t H = two_h / 2;
    const int64_t T = x.numel() / two_h;

    const c10::cuda::CUDAGuard device_guard(x.device());
    auto sizes = x.sizes().vec();
    sizes.back() = H;
    auto out = torch::empty(sizes, x.options());

    const cudaError_t err = swiglu_forward(
        x.data_ptr<float>(), out.data_ptr<float>(), T, static_cast<int>(H),
        at::cuda::getCurrentDeviceProperties()->multiProcessorCount, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess, "swiglu_forward failed: ", cudaGetErrorString(err));
    return out;
}

// dout: (..., H), x: (..., 2H)  ->  dx: (..., 2H)
torch::Tensor swiglu_bwd(torch::Tensor dout, torch::Tensor x)
{
    check_input(dout, "dout");
    check_input(x, "x");
    const int64_t H = x.size(-1) / 2;
    TORCH_CHECK(x.size(-1) == 2 * H && dout.size(-1) == H && dout.numel() * 2 == x.numel(),
                "dout must be (..., H) for x of shape (..., 2H)");
    const int64_t T = x.numel() / (2 * H);

    const c10::cuda::CUDAGuard device_guard(x.device());
    auto dx = torch::empty_like(x);

    const cudaError_t err = swiglu_backward(
        dout.data_ptr<float>(), x.data_ptr<float>(), dx.data_ptr<float>(), T, static_cast<int>(H),
        at::cuda::getCurrentDeviceProperties()->multiProcessorCount, at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess, "swiglu_backward failed: ", cudaGetErrorString(err));
    return dx;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("forward", &swiglu_fwd, "Fused SwiGLU forward (CUDA)");
    m.def("backward", &swiglu_bwd, "Fused SwiGLU backward (CUDA)");
}
