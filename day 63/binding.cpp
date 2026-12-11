#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cmath>
#include <utility>
#include <vector>

#define MAX_EXPERTS 32

cudaError_t switch_moe_forward(const float *x,
                               const float *w_gate, const float *b_gate,
                               const float *w1, const float *b1,
                               const float *w2, const float *b2,
                               float *out, float *aux_loss,
                               float *probs, int *expert_index, float *gate, int *slot,
                               int *counts, float *terms,
                               float *expert_in, float *pre, float *hidden, float *expert_out,
                               int T, int D, int H, int E,
                               int capacity, cudaStream_t stream);

cudaError_t switch_moe_backward(const float *grad_out, const float *grad_aux,
                                const float *x, const float *w_gate, const float *w1, const float *w2,
                                const float *probs, const int *expert_index, const float *gate,
                                const int *slot, const int *counts,
                                const float *expert_in, const float *pre, const float *hidden,
                                const float *expert_out,
                                float *dx, float *dw_gate, float *db_gate,
                                float *dw1, float *db1, float *dw2, float *db2,
                                float *d_expert_out, float *d_pre, float *d_expert_in,
                                float *dgate, float *dlogits,
                                int T, int D, int H, int E,
                                int capacity, cudaStream_t stream);

static void check_input(const torch::Tensor &t, const char *name)
{
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// x: (..., D)   w_gate: (E, D)   b_gate: (E)
// w1: (E, H, D) b1: (E, H)       w2: (E, D, H)   b2: (E, D)
// Returns {out, aux_loss, expert_index, slot,                                  <- user-facing
//          probs, gate, counts, expert_in, pre, hidden, expert_out}            <- saved for backward
// A token was kept iff slot < capacity, where capacity = ceil(capacity_factor * T / E).
std::vector<torch::Tensor> switch_moe_fwd(torch::Tensor x,
                                          torch::Tensor w_gate, torch::Tensor b_gate,
                                          torch::Tensor w1, torch::Tensor b1,
                                          torch::Tensor w2, torch::Tensor b2,
                                          double capacity_factor)
{
    for (const auto &[t, name] : std::vector<std::pair<torch::Tensor, const char *>>{
             {x, "x"}, {w_gate, "w_gate"}, {b_gate, "b_gate"}, {w1, "w1"}, {b1, "b1"}, {w2, "w2"}, {b2, "b2"}})
        check_input(t, name);

    const int64_t D = x.size(-1);
    const int64_t T = x.numel() / D;
    const int64_t E = w_gate.size(0);
    const int64_t H = w1.size(1);

    TORCH_CHECK(E >= 1 && E <= MAX_EXPERTS, "num_experts must be in [1, ", MAX_EXPERTS, "]");
    TORCH_CHECK(w_gate.sizes() == torch::IntArrayRef({E, D}), "w_gate must be (E, D)");
    TORCH_CHECK(b_gate.sizes() == torch::IntArrayRef({E}), "b_gate must be (E)");
    TORCH_CHECK(w1.sizes() == torch::IntArrayRef({E, H, D}), "w1 must be (E, H, D)");
    TORCH_CHECK(b1.sizes() == torch::IntArrayRef({E, H}), "b1 must be (E, H)");
    TORCH_CHECK(w2.sizes() == torch::IntArrayRef({E, D, H}), "w2 must be (E, D, H)");
    TORCH_CHECK(b2.sizes() == torch::IntArrayRef({E, D}), "b2 must be (E, D)");
    TORCH_CHECK(capacity_factor > 0.0, "capacity_factor must be positive");

    const c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t capacity = static_cast<int64_t>(std::ceil(capacity_factor * T / E));

    const auto f32 = x.options();
    const auto i32 = x.options().dtype(torch::kInt32);

    auto out = torch::empty_like(x);
    auto aux_loss = torch::empty({}, f32);
    auto probs = torch::empty({T, E}, f32);
    auto expert_index = torch::empty({T}, i32);
    auto gate = torch::empty({T}, f32);
    auto slot = torch::empty({T}, i32);
    auto counts = torch::empty({E}, i32);
    auto terms = torch::empty({E}, f32);
    auto expert_in = torch::empty({E, capacity, D}, f32);
    auto pre = torch::empty({E, capacity, H}, f32);
    auto hidden = torch::empty({E, capacity, H}, f32);
    auto expert_out = torch::empty({E, capacity, D}, f32);

    const cudaError_t err = switch_moe_forward(
        x.data_ptr<float>(),
        w_gate.data_ptr<float>(), b_gate.data_ptr<float>(),
        w1.data_ptr<float>(), b1.data_ptr<float>(),
        w2.data_ptr<float>(), b2.data_ptr<float>(),
        out.data_ptr<float>(), aux_loss.data_ptr<float>(),
        probs.data_ptr<float>(), expert_index.data_ptr<int>(), gate.data_ptr<float>(),
        slot.data_ptr<int>(), counts.data_ptr<int>(), terms.data_ptr<float>(),
        expert_in.data_ptr<float>(), pre.data_ptr<float>(), hidden.data_ptr<float>(),
        expert_out.data_ptr<float>(),
        static_cast<int>(T), static_cast<int>(D), static_cast<int>(H), static_cast<int>(E),
        static_cast<int>(capacity), at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess, "switch_moe_forward failed: ", cudaGetErrorString(err));

    return {out, aux_loss, expert_index, slot, probs, gate, counts, expert_in, pre, hidden, expert_out};
}

// Returns {dx, dw_gate, db_gate, dw1, db1, dw2, db2}.
std::vector<torch::Tensor> switch_moe_bwd(torch::Tensor grad_out, torch::Tensor grad_aux,
                                          torch::Tensor x, torch::Tensor w_gate,
                                          torch::Tensor w1, torch::Tensor w2,
                                          torch::Tensor probs, torch::Tensor expert_index,
                                          torch::Tensor gate, torch::Tensor slot, torch::Tensor counts,
                                          torch::Tensor expert_in, torch::Tensor pre,
                                          torch::Tensor hidden, torch::Tensor expert_out)
{
    for (const auto &[t, name] : std::vector<std::pair<torch::Tensor, const char *>>{
             {grad_out, "grad_out"}, {grad_aux, "grad_aux"}, {x, "x"}, {w_gate, "w_gate"},
             {w1, "w1"}, {w2, "w2"}, {probs, "probs"}, {gate, "gate"}, {expert_in, "expert_in"},
             {pre, "pre"}, {hidden, "hidden"}, {expert_out, "expert_out"}})
        check_input(t, name);
    for (const auto &[t, name] : std::vector<std::pair<torch::Tensor, const char *>>{
             {expert_index, "expert_index"}, {slot, "slot"}, {counts, "counts"}})
    {
        TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous(),
                    name, " must be a contiguous int32 CUDA tensor");
    }
    TORCH_CHECK(grad_aux.numel() == 1, "grad_aux must be a scalar");
    TORCH_CHECK(grad_out.sizes() == x.sizes(), "grad_out must match x");

    const int64_t D = x.size(-1);
    const int64_t T = x.numel() / D;
    const int64_t E = w_gate.size(0);
    const int64_t H = w1.size(1);
    const int64_t capacity = expert_in.size(1);

    const c10::cuda::CUDAGuard device_guard(x.device());
    const auto f32 = x.options();

    auto dx = torch::empty_like(x);
    auto dw_gate = torch::empty_like(w_gate);
    auto db_gate = torch::empty({E}, f32);
    auto dw1 = torch::empty_like(w1);
    auto db1 = torch::empty({E, H}, f32);
    auto dw2 = torch::empty_like(w2);
    auto db2 = torch::empty({E, D}, f32);

    auto d_expert_out = torch::empty({E, capacity, D}, f32);
    auto d_pre = torch::empty({E, capacity, H}, f32);
    auto d_expert_in = torch::empty({E, capacity, D}, f32);
    auto dgate = torch::empty({T}, f32);
    auto dlogits = torch::empty({T, E}, f32);

    const cudaError_t err = switch_moe_backward(
        grad_out.data_ptr<float>(), grad_aux.data_ptr<float>(),
        x.data_ptr<float>(), w_gate.data_ptr<float>(), w1.data_ptr<float>(), w2.data_ptr<float>(),
        probs.data_ptr<float>(), expert_index.data_ptr<int>(), gate.data_ptr<float>(),
        slot.data_ptr<int>(), counts.data_ptr<int>(),
        expert_in.data_ptr<float>(), pre.data_ptr<float>(), hidden.data_ptr<float>(),
        expert_out.data_ptr<float>(),
        dx.data_ptr<float>(), dw_gate.data_ptr<float>(), db_gate.data_ptr<float>(),
        dw1.data_ptr<float>(), db1.data_ptr<float>(), dw2.data_ptr<float>(), db2.data_ptr<float>(),
        d_expert_out.data_ptr<float>(), d_pre.data_ptr<float>(), d_expert_in.data_ptr<float>(),
        dgate.data_ptr<float>(), dlogits.data_ptr<float>(),
        static_cast<int>(T), static_cast<int>(D), static_cast<int>(H), static_cast<int>(E),
        static_cast<int>(capacity), at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess, "switch_moe_backward failed: ", cudaGetErrorString(err));

    return {dx, dw_gate, db_gate, dw1, db1, dw2, db2};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("forward", &switch_moe_fwd, "Switch MoE forward, returns saved activations (CUDA)",
          pybind11::arg("x"), pybind11::arg("w_gate"), pybind11::arg("b_gate"),
          pybind11::arg("w1"), pybind11::arg("b1"), pybind11::arg("w2"), pybind11::arg("b2"),
          pybind11::arg("capacity_factor") = 1.25);
    m.def("backward", &switch_moe_bwd, "Switch MoE backward (CUDA)");
}
