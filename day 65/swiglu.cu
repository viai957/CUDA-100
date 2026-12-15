// Fused SwiGLU:  out = silu(gate) * up,   silu(g) = g * sigmoid(g)
//
// Packed layout, as produced by a fused gate/up projection:
//   x   : (T, 2H) row-major, x[t, :H] = gate, x[t, H:] = up
//   out : (T, H)
//
// Backward (s = sigmoid(g)):
//   d_up   = dout * silu(g)             = dout * g * s
//   d_gate = dout * up * silu'(g)       = dout * up * s * (1 + g * (1 - s))
//   dx     : (T, 2H) packed the same way as x
//
// Memory-bound, so the kernels are grid-stride loops with float4 accesses when H % 4 == 0
// and every pointer is 16-byte aligned (checked once on the host), scalar otherwise.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define THREADS 256
#define BLOCKS_PER_SM 16
#define CEILING(x, y) (((x) + (y) - 1) / (y))

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x * sigmoid_f(x); }

// ----------------------------------------------------------------------------- forward
template <bool VEC>
__global__ void swiglu_fwd_kernel(const float *__restrict__ x, float *__restrict__ out,
                                  const long long T, const int H)
{
    const long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;

    if (VEC)
    {
        const int H4 = H / 4;
        const long long total = T * H4;
        for (long long i = tid; i < total; i += stride)
        {
            const long long t = i / H4;
            const int h4 = (int)(i - t * H4);
            const float4 g = reinterpret_cast<const float4 *>(x + t * 2 * H)[h4];
            const float4 u = reinterpret_cast<const float4 *>(x + t * 2 * H + H)[h4];
            float4 o;
            o.x = silu_f(g.x) * u.x;
            o.y = silu_f(g.y) * u.y;
            o.z = silu_f(g.z) * u.z;
            o.w = silu_f(g.w) * u.w;
            reinterpret_cast<float4 *>(out + t * H)[h4] = o;
        }
    }
    else
    {
        const long long total = T * H;
        for (long long i = tid; i < total; i += stride)
        {
            const long long t = i / H;
            const int h = (int)(i - t * H);
            const float g = x[t * 2 * H + h];
            const float u = x[t * 2 * H + H + h];
            out[t * H + h] = silu_f(g) * u;
        }
    }
}

// ----------------------------------------------------------------------------- backward
__device__ __forceinline__ void swiglu_bwd_one(float g, float u, float dout, float &dg, float &du)
{
    const float s = sigmoid_f(g);
    du = dout * (g * s);
    dg = dout * u * s * (1.0f + g * (1.0f - s));
}

template <bool VEC>
__global__ void swiglu_bwd_kernel(const float *__restrict__ dout, const float *__restrict__ x,
                                  float *__restrict__ dx, const long long T, const int H)
{
    const long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;

    if (VEC)
    {
        const int H4 = H / 4;
        const long long total = T * H4;
        for (long long i = tid; i < total; i += stride)
        {
            const long long t = i / H4;
            const int h4 = (int)(i - t * H4);
            const float4 go = reinterpret_cast<const float4 *>(dout + t * H)[h4];
            const float4 g = reinterpret_cast<const float4 *>(x + t * 2 * H)[h4];
            const float4 u = reinterpret_cast<const float4 *>(x + t * 2 * H + H)[h4];
            float4 dg, du;
            swiglu_bwd_one(g.x, u.x, go.x, dg.x, du.x);
            swiglu_bwd_one(g.y, u.y, go.y, dg.y, du.y);
            swiglu_bwd_one(g.z, u.z, go.z, dg.z, du.z);
            swiglu_bwd_one(g.w, u.w, go.w, dg.w, du.w);
            reinterpret_cast<float4 *>(dx + t * 2 * H)[h4] = dg;
            reinterpret_cast<float4 *>(dx + t * 2 * H + H)[h4] = du;
        }
    }
    else
    {
        const long long total = T * H;
        for (long long i = tid; i < total; i += stride)
        {
            const long long t = i / H;
            const int h = (int)(i - t * H);
            float dg, du;
            swiglu_bwd_one(x[t * 2 * H + h], x[t * 2 * H + H + h], dout[t * H + h], dg, du);
            dx[t * 2 * H + h] = dg;
            dx[t * 2 * H + H + h] = du;
        }
    }
}

// ----------------------------------------------------------------------------- host launchers
static bool aligned16(const void *p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

static unsigned grid_for(long long elements, int num_sms)
{
    const long long wanted = CEILING(elements, (long long)THREADS);
    const long long cap = (long long)num_sms * BLOCKS_PER_SM;
    return (unsigned)(wanted < cap ? wanted : cap);
}

cudaError_t swiglu_forward(const float *x, float *out, const long long T, const int H,
                           const int num_sms, cudaStream_t stream)
{
    if (T == 0 || H == 0)
        return cudaSuccess;
    const bool vec = (H % 4 == 0) && aligned16(x) && aligned16(out);
    if (vec)
        swiglu_fwd_kernel<true><<<grid_for(T * (H / 4), num_sms), THREADS, 0, stream>>>(x, out, T, H);
    else
        swiglu_fwd_kernel<false><<<grid_for(T * H, num_sms), THREADS, 0, stream>>>(x, out, T, H);
    return cudaGetLastError();
}

cudaError_t swiglu_backward(const float *dout, const float *x, float *dx, const long long T, const int H,
                            const int num_sms, cudaStream_t stream)
{
    if (T == 0 || H == 0)
        return cudaSuccess;
    const bool vec = (H % 4 == 0) && aligned16(dout) && aligned16(x) && aligned16(dx);
    if (vec)
        swiglu_bwd_kernel<true><<<grid_for(T * (H / 4), num_sms), THREADS, 0, stream>>>(dout, x, dx, T, H);
    else
        swiglu_bwd_kernel<false><<<grid_for(T * H, num_sms), THREADS, 0, stream>>>(dout, x, dx, T, H);
    return cudaGetLastError();
}
