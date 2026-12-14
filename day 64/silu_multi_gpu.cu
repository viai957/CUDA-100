// silu_multi_gpu.cu
//
// SiLU (x * sigmoid(x)) across multiple GPUs, two ways:
//   1. tensor parallel : every GPU already holds its shard and runs the kernel on it
//   2. online streaming: chunks arrive over time and are dealt round-robin to GPUs, with
//                        H2D / compute / D2H of different chunks overlapping on stream slots
//
// Build:  nvcc -O3 -std=c++17 -arch=native silu_multi_gpu.cu -o silu_multi_gpu
// Run:    ./silu_multi_gpu          (works with 1 or more GPUs; exits non-zero on mismatch)
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) {          \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),            \
                 __FILE__, __LINE__); std::exit(EXIT_FAILURE); } } while (0)

// ---------------------------------------------------------------- kernel
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// Grid-stride loop. Uses float4 loads/stores when both pointers are 16-byte aligned,
// then a scalar tail (or a fully scalar path if unaligned).
__global__ void silu_kernel(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    const size_t tid    = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const bool aligned  = ((reinterpret_cast<uintptr_t>(in) |
                            reinterpret_cast<uintptr_t>(out)) & 15) == 0;
    size_t done = 0;
    if (aligned) {
        const size_t n4 = n / 4;
        const float4* in4 = reinterpret_cast<const float4*>(in);
        float4* out4      = reinterpret_cast<float4*>(out);
        for (size_t i = tid; i < n4; i += stride) {
            float4 v = in4[i];
            v.x = silu(v.x); v.y = silu(v.y); v.z = silu(v.z); v.w = silu(v.w);
            out4[i] = v;
        }
        done = n4 * 4;
    }
    for (size_t i = done + tid; i < n; i += stride) out[i] = silu(in[i]);
}

static void launch_silu(const float* in, float* out, size_t n, cudaStream_t s, int num_sms) {
    if (n == 0) return;
    const int threads = 256;
    size_t blocks = ((n + 3) / 4 + threads - 1) / threads;
    blocks = std::min<size_t>(blocks, (size_t)num_sms * 8);
    silu_kernel<<<(unsigned)blocks, threads, 0, s>>>(in, out, n);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------- 1. tensor parallel
// Each GPU owns one shard (e.g. [tokens, hidden/TP] after a column-parallel linear).
struct Shard { int device; const float* in; float* out; size_t n; cudaStream_t stream; };

void silu_tensor_parallel(const std::vector<Shard>& shards) {
    for (const auto& sh : shards) {                 // enqueue on every GPU first...
        CUDA_CHECK(cudaSetDevice(sh.device));
        int sms;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, sh.device));
        launch_silu(sh.in, sh.out, sh.n, sh.stream, sms);
    }
    for (const auto& sh : shards) {                 // ...then wait, so all GPUs run at once
        CUDA_CHECK(cudaSetDevice(sh.device));
        CUDA_CHECK(cudaStreamSynchronize(sh.stream));
    }
}

// ---------------------------------------------------------------- 2. online streaming
// submit() can be called whenever new data arrives. Chunks are dealt round-robin to GPUs;
// each GPU has several stream "slots" so H2D, compute and D2H of different chunks overlap.
// Each chunk writes to its own output offset, so order is preserved.
// Host buffers must be pinned (cudaMallocHost or cudaHostRegister) and stay valid until sync().
class OnlineSiLU {
public:
    explicit OnlineSiLU(size_t max_chunk, int slots_per_gpu = 3) : max_chunk_(max_chunk) {
        int g; CUDA_CHECK(cudaGetDeviceCount(&g));
        for (int d = 0; d < g; ++d) {
            Gpu gpu; gpu.id = d;
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaDeviceGetAttribute(&gpu.sms, cudaDevAttrMultiProcessorCount, d));
            for (int k = 0; k < slots_per_gpu; ++k) {
                Slot s;
                CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
                CUDA_CHECK(cudaMalloc(&s.d_in,  max_chunk * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&s.d_out, max_chunk * sizeof(float)));
                gpu.slots.push_back(s);
            }
            gpus_.push_back(gpu);
        }
    }
    OnlineSiLU(const OnlineSiLU&) = delete;            // owns streams and device buffers
    OnlineSiLU& operator=(const OnlineSiLU&) = delete;
    ~OnlineSiLU() {
        sync();
        for (auto& gpu : gpus_) {
            cudaSetDevice(gpu.id);
            for (auto& s : gpu.slots) {
                cudaFree(s.d_in); cudaFree(s.d_out); cudaStreamDestroy(s.stream);
            }
        }
    }
    void submit(const float* h_in, float* h_out, size_t n) {
        while (n > 0) {
            const size_t m = std::min(n, max_chunk_);
            Gpu& gpu = gpus_[next_gpu_];
            next_gpu_ = (next_gpu_ + 1) % gpus_.size();
            Slot& s = gpu.slots[gpu.next_slot];
            gpu.next_slot = (gpu.next_slot + 1) % gpu.slots.size();

            CUDA_CHECK(cudaSetDevice(gpu.id));
            // Same stream => this H2D waits for the slot's previous D2H; buffer reuse is safe.
            CUDA_CHECK(cudaMemcpyAsync(s.d_in, h_in, m * sizeof(float),
                                       cudaMemcpyHostToDevice, s.stream));
            launch_silu(s.d_in, s.d_out, m, s.stream, gpu.sms);
            CUDA_CHECK(cudaMemcpyAsync(h_out, s.d_out, m * sizeof(float),
                                       cudaMemcpyDeviceToHost, s.stream));
            h_in += m; h_out += m; n -= m;
        }
    }
    void sync() {
        for (auto& gpu : gpus_) {
            CUDA_CHECK(cudaSetDevice(gpu.id));
            for (auto& s : gpu.slots) CUDA_CHECK(cudaStreamSynchronize(s.stream));
        }
    }
    int num_gpus() const { return (int)gpus_.size(); }

private:
    struct Slot { cudaStream_t stream; float* d_in; float* d_out; };
    struct Gpu  { int id; int sms; std::vector<Slot> slots; size_t next_slot = 0; };
    std::vector<Gpu> gpus_;
    size_t next_gpu_ = 0;
    size_t max_chunk_;
};

// ---------------------------------------------------------------- test harness
static bool check(const float* in, const float* out, size_t n, const char* tag) {
    double max_err = 0; size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = in[i], ref = x / (1.0 + std::exp(-x));
        double err = std::fabs((double)out[i] - ref);
        max_err = std::max(max_err, err);
        if (err > 1e-5 * (1.0 + std::fabs(ref))) ++bad;
    }
    std::printf("%-16s max abs err %.3e, mismatches %zu\n", tag, max_err, bad);
    return bad == 0;
}

int main() {
    int G; CUDA_CHECK(cudaGetDeviceCount(&G));
    std::printf("GPUs: %d\n", G);
    if (G == 0) { std::fprintf(stderr, "no CUDA devices found\n"); return EXIT_FAILURE; }

    const size_t N = (size_t(1) << 26) + 3;                 // odd size on purpose
    float *h_in, *h_out;
    CUDA_CHECK(cudaMallocHost(&h_in,  N * sizeof(float)));  // pinned => truly async copies
    CUDA_CHECK(cudaMallocHost(&h_out, N * sizeof(float)));
    std::srand(42);
    for (size_t i = 0; i < N; ++i) h_in[i] = 20.0f * (std::rand() / (float)RAND_MAX) - 10.0f;

    bool ok = true;

    // ---- online streaming: data arrives in uneven pieces
    {
        OnlineSiLU engine(size_t(1) << 20 /* 4 MB chunks */, 3);
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t off = 0;
        while (off < N) {
            size_t n = std::min(N - off, size_t(200000 + std::rand() % 800000));
            engine.submit(h_in + off, h_out + off, n);
            off += n;
        }
        engine.sync();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("online: %.2f ms, %.2f GB/s host<->device (in+out)\n",
                    ms, 2.0 * N * sizeof(float) / (ms * 1e6));
        ok &= check(h_in, h_out, N, "online");
    }

    // ---- tensor parallel: each GPU already holds its shard
    {
        std::fill(h_out, h_out + N, 0.0f);
        std::vector<Shard> shards(G);
        const size_t base = N / G, rem = N % G;
        size_t off = 0;
        for (int d = 0; d < G; ++d) {
            const size_t n = base + ((size_t)d < rem ? 1 : 0);
            CUDA_CHECK(cudaSetDevice(d));
            float *din, *dout; cudaStream_t s;
            CUDA_CHECK(cudaMalloc(&din,  n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dout, n * sizeof(float)));
            CUDA_CHECK(cudaStreamCreate(&s));
            CUDA_CHECK(cudaMemcpy(din, h_in + off, n * sizeof(float), cudaMemcpyHostToDevice));
            shards[d] = {d, din, dout, n, s};
            off += n;
        }
        silu_tensor_parallel(shards);                        // the only part TP actually runs
        off = 0;
        for (auto& sh : shards) {
            CUDA_CHECK(cudaSetDevice(sh.device));
            CUDA_CHECK(cudaMemcpy(h_out + off, sh.out, sh.n * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            off += sh.n;
            cudaFree(const_cast<float*>(sh.in)); cudaFree(sh.out);
            cudaStreamDestroy(sh.stream);
        }
        ok &= check(h_in, h_out, N, "tensor-parallel");
    }

    cudaFreeHost(h_in); cudaFreeHost(h_out);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
