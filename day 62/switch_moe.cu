// Switch Transformer MoE layer (top-1 routing, expert capacity, aux loss) -- forward only.
//
// Pipeline (all fp32, row-major):
//   1. router_kernel        softmax(x @ Wg^T + bg), top-1 expert + gate prob   (1 warp / token)
//   2. assign_slots_kernel  rank of each token inside its expert (prefix scan) (1 block / expert)
//   3. dispatch_kernel      gather kept tokens into per-expert buffers         (1 block / token)
//   4. expert_gemm_kernel   h = GELU(X W1^T + b1);  y = h W2^T + b2            (batched over experts)
//   5. combine_kernel       out[t] = gate[t] * y[slot[t]]  (0 if token dropped)
//   6. aux_*_kernel         load-balancing loss  E * sum_i f_i * P_i
//
// Tokens beyond an expert's capacity are dropped (earliest tokens win), exactly like the
// PyTorch reference: slot = (cumsum(one_hot(expert)) - 1)[token] and keep = slot < capacity.

#include <cuda_runtime.h>
#include <math.h>

#define TILE 16
#define THREADS 256
#define WARP 32
#define MAX_EXPERTS 32 // router keeps one logit per lane

// ----------------------------------------------------------------------------- reductions
__device__ __forceinline__ float warpReduceSum(float val)
{
    for (int offset = WARP / 2; offset > 0; offset >>= 1)
        val += __shfl_xor_sync(0xffffffff, val, offset);
    return val; // every lane holds the total
}

__device__ __forceinline__ float warpReduceMax(float val)
{
    for (int offset = WARP / 2; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    return val;
}

// Result is valid in warp 0 (thread 0 in particular). Call at most once per kernel.
__device__ float blockReduceSum(float val)
{
    __shared__ float partial[WARP];
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;

    val = warpReduceSum(val);
    if (lane == 0)
        partial[warp] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP) ? partial[lane] : 0.0f;
    if (warp == 0)
        val = warpReduceSum(val);
    return val;
}

// ----------------------------------------------------------------------------- 1. router
// One warp per token. Lane e ends up holding the logit of expert e (E <= 32).
__global__ void router_kernel(const float *x, const float *w_gate, const float *b_gate,
                              float *probs, int *expert_index, float *gate,
                              const int T, const int D, const int E)
{
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    const int lane = threadIdx.x % WARP;
    if (token >= T) // warp-uniform: whole warps exit together
        return;

    const float *row = x + (size_t)token * D;

    float logit = -INFINITY;
    for (int e = 0; e < E; ++e)
    {
        float acc = 0.0f;
        for (int d = lane; d < D; d += WARP)
            acc += row[d] * w_gate[(size_t)e * D + d];
        acc = warpReduceSum(acc);
        if (lane == e)
            logit = acc + b_gate[e];
    }

    // softmax over the E valid lanes
    const float max_logit = warpReduceMax(logit);
    const float ex = (lane < E) ? expf(logit - max_logit) : 0.0f;
    const float p = ex / warpReduceSum(ex);

    // top-1 (lowest index wins ties)
    const float best = warpReduceMax(p);
    const unsigned winners = __ballot_sync(0xffffffff, lane < E && p == best);

    if (lane < E)
        probs[(size_t)token * E + lane] = p;
    if (lane == 0)
    {
        expert_index[token] = __ffs(winners) - 1;
        gate[token] = best;
    }
}

// ----------------------------------------------------------------------------- 2. slots
// One block per expert. Walks the tokens in order in chunks of blockDim.x, using a ballot
// per warp plus a block-level offset to give each token routed here its arrival rank.
__global__ void assign_slots_kernel(const int *expert_index, int *slot, int *counts, const int T)
{
    __shared__ int warp_total[THREADS / WARP];
    __shared__ int running;

    const int expert = blockIdx.x;
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int num_warps = blockDim.x / WARP;

    if (threadIdx.x == 0)
        running = 0;
    __syncthreads();

    for (int base = 0; base < T; base += blockDim.x)
    {
        const int token = base + threadIdx.x;
        const bool mine = token < T && expert_index[token] == expert;

        const unsigned ballot = __ballot_sync(0xffffffff, mine);
        const int rank_in_warp = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0)
            warp_total[warp] = __popc(ballot);
        __syncthreads();

        int warp_offset = 0;
        for (int w = 0; w < warp; ++w)
            warp_offset += warp_total[w];

        if (mine)
            slot[token] = running + warp_offset + rank_in_warp;
        __syncthreads(); // everyone has read warp_total / running

        if (threadIdx.x == 0)
        {
            int chunk_total = 0;
            for (int w = 0; w < num_warps; ++w)
                chunk_total += warp_total[w];
            running += chunk_total;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
        counts[expert] = running; // tokens routed here, before the capacity cut
}

// ----------------------------------------------------------------------------- 3. dispatch
__global__ void dispatch_kernel(const float *x, const int *expert_index, const int *slot,
                                float *expert_in, const int D, const int capacity)
{
    const int token = blockIdx.x;
    const int s = slot[token];
    if (s >= capacity) // dropped token
        return;

    const int e = expert_index[token];
    float *dst = expert_in + ((size_t)e * capacity + s) * D;
    const float *src = x + (size_t)token * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        dst[d] = src[d];
}

// ----------------------------------------------------------------------------- 4. experts
// Y[e] = act(A[e] @ W[e]^T + bias[e]) for the first min(counts[e], capacity) rows of each
// expert. A: (E, capacity, K)   W: (E, N, K) (nn.Linear layout)   Y: (E, capacity, N)
template <bool APPLY_GELU>
__global__ void expert_gemm_kernel(const float *A, const float *W, const float *bias, float *Y,
                                   const int *counts, const int capacity, const int K, const int N)
{
    const int e = blockIdx.z;
    const int rows = min(counts[e], capacity);
    const int row0 = blockIdx.y * TILE;
    const int col0 = blockIdx.x * TILE;
    if (row0 >= rows) // block-uniform, so the __syncthreads below stay safe
        return;

    const float *Ae = A + (size_t)e * capacity * K;
    const float *We = W + (size_t)e * N * K;

    __shared__ float As[TILE][TILE];
    __shared__ float Ws[TILE][TILE + 1]; // +1 avoids bank conflicts on the transposed read

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = row0 + ty;
    const int col = col0 + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE)
    {
        As[ty][tx] = (row < rows && k0 + tx < K) ? Ae[(size_t)row * K + k0 + tx] : 0.0f;
        Ws[ty][tx] = (col0 + ty < N && k0 + tx < K) ? We[(size_t)(col0 + ty) * K + k0 + tx] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Ws[tx][k];
        __syncthreads();
    }

    if (row < rows && col < N)
    {
        float v = acc + bias[(size_t)e * N + col];
        if (APPLY_GELU)
            v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f)); // exact GELU, as nn.GELU()
        Y[((size_t)e * capacity + row) * N + col] = v;
    }
}

// ----------------------------------------------------------------------------- 5. combine
__global__ void combine_kernel(const float *expert_out, const int *expert_index, const int *slot,
                               const float *gate, float *out, const int D, const int capacity)
{
    const int token = blockIdx.x;
    const int s = slot[token];
    const bool kept = s < capacity;

    const float g = kept ? gate[token] : 0.0f;
    const float *src = kept ? expert_out + ((size_t)expert_index[token] * capacity + s) * D : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        out[(size_t)token * D + d] = kept ? g * src[d] : 0.0f;
}

// ----------------------------------------------------------------------------- 6. aux loss
// terms[e] = f_e * P_e with f_e = counts[e] / T and P_e = mean_t probs[t, e]
__global__ void aux_terms_kernel(const float *probs, const int *counts, float *terms,
                                 const int T, const int E)
{
    const int e = blockIdx.x;
    float sum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x)
        sum += probs[(size_t)t * E + e];
    sum = blockReduceSum(sum);
    if (threadIdx.x == 0)
        terms[e] = ((float)counts[e] / (float)T) * (sum / (float)T);
}

__global__ void aux_finalize_kernel(const float *terms, float *aux_loss, const int E)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        float total = 0.0f;
        for (int e = 0; e < E; ++e)
            total += terms[e];
        *aux_loss = (float)E * total;
    }
}

// ----------------------------------------------------------------------------- host launcher
#define CEILING(x, y) (((x) + (y) - 1) / (y))

// Workspace pointers are allocated by the caller (see binding.cpp):
//   probs (T*E) f32 | expert_index (T) i32 | gate (T) f32 | slot (T) i32 | counts (E) i32
//   terms (E) f32   | expert_in (E*cap*D) | hidden (E*cap*H) | expert_out (E*cap*D)
cudaError_t switch_moe_forward(const float *x,
                               const float *w_gate, const float *b_gate,
                               const float *w1, const float *b1,
                               const float *w2, const float *b2,
                               float *out, float *aux_loss,
                               float *probs, int *expert_index, float *gate, int *slot,
                               int *counts, float *terms,
                               float *expert_in, float *hidden, float *expert_out,
                               const int T, const int D, const int H, const int E,
                               const int capacity, cudaStream_t stream)
{
    // 1. route
    router_kernel<<<CEILING(T * WARP, THREADS), THREADS, 0, stream>>>(
        x, w_gate, b_gate, probs, expert_index, gate, T, D, E);

    // 2. capacity slots
    assign_slots_kernel<<<E, THREADS, 0, stream>>>(expert_index, slot, counts, T);

    // 3. gather tokens per expert
    dispatch_kernel<<<T, THREADS, 0, stream>>>(x, expert_index, slot, expert_in, D, capacity);

    // 4. expert FFN: D -> H (GELU) -> D
    const dim3 block(TILE, TILE);
    const dim3 grid1(CEILING(H, TILE), CEILING(capacity, TILE), E);
    expert_gemm_kernel<true><<<grid1, block, 0, stream>>>(expert_in, w1, b1, hidden, counts, capacity, D, H);
    const dim3 grid2(CEILING(D, TILE), CEILING(capacity, TILE), E);
    expert_gemm_kernel<false><<<grid2, block, 0, stream>>>(hidden, w2, b2, expert_out, counts, capacity, H, D);

    // 5. scale by gate, un-permute
    combine_kernel<<<T, THREADS, 0, stream>>>(expert_out, expert_index, slot, gate, out, D, capacity);

    // 6. load-balancing loss
    aux_terms_kernel<<<E, THREADS, 0, stream>>>(probs, counts, terms, T, E);
    aux_finalize_kernel<<<1, WARP, 0, stream>>>(terms, aux_loss, E);

    return cudaGetLastError();
}
