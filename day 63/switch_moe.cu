// Switch Transformer MoE layer -- forward (saving activations) AND backward.
//
// Forward  (same pipeline as day 62, plus the pre-activation is kept for backward):
//   router -> capacity slots -> dispatch -> expert GEMM1 (+GELU) -> expert GEMM2 -> combine -> aux loss
//
// Backward, given grad_out (T, D) and grad_aux (scalar), for every kept token t with expert e:
//   dY       = gate[t] * grad_out[t]                 dgate[t] = <Y, grad_out[t]>      combine_backward_kernel
//   dW2[e]   = dY^T  @ hidden        db2[e] = sum_rows dY                              expert_weight_grad_kernel
//   dA       = (dY @ W2[e]) * gelu'(pre)                                               expert_gemm_nn_kernel<true>
//   dW1[e]   = dA^T  @ X             db1[e] = sum_rows dA                              expert_weight_grad_kernel
//   dXe      = dA @ W1[e]                                                              expert_gemm_nn_kernel<false>
// Router (softmax backward, plus the aux loss P_i term for every token):
//   dp[t,i]  = grad_aux * E * counts[i] / T^2 + (i == e && kept ? dgate[t] : 0)
//   dlogit   = p * (dp - <p, dp>)                                                      router_dlogits_kernel
//   dx[t]    = dXe(t) + dlogit[t] @ Wg ;  dWg = dlogit^T @ x ;  dbg = sum_t dlogit    dx_kernel, router_*_grad_kernel
// Dropped tokens get no expert gradient (their output is the constant 0) but still feed the aux loss.

#include <cuda_runtime.h>
#include <math.h>

#define TILE 16
#define THREADS 256
#define WARP 32
#define TOKEN_CHUNK 128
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

// Result is valid in warp 0 (thread 0 in particular). Call at most once per kernel,
// and only from code every thread of the block reaches.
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

// ============================================================================= FORWARD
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

    const float max_logit = warpReduceMax(logit);
    const float ex = (lane < E) ? expf(logit - max_logit) : 0.0f;
    const float p = ex / warpReduceSum(ex);

    const float best = warpReduceMax(p);
    const unsigned winners = __ballot_sync(0xffffffff, lane < E && p == best); // lowest index wins ties

    if (lane < E)
        probs[(size_t)token * E + lane] = p;
    if (lane == 0)
    {
        expert_index[token] = __ffs(winners) - 1;
        gate[token] = best;
    }
}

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
        __syncthreads();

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

__global__ void dispatch_kernel(const float *x, const int *expert_index, const int *slot,
                                float *expert_in, const int D, const int capacity)
{
    const int token = blockIdx.x;
    const int s = slot[token];
    if (s >= capacity)
        return;

    const int e = expert_index[token];
    float *dst = expert_in + ((size_t)e * capacity + s) * D;
    const float *src = x + (size_t)token * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        dst[d] = src[d];
}

// Y[e] = act(A[e] @ W[e]^T + bias[e]) for the first min(counts[e], capacity) rows of each expert.
// A: (E, capacity, K)   W: (E, N, K) (nn.Linear layout)   Y: (E, capacity, N)
// pre_activation (optional, may be nullptr) receives the value before GELU for backward.
template <bool APPLY_GELU>
__global__ void expert_gemm_kernel(const float *A, const float *W, const float *bias, float *Y,
                                   float *pre_activation, const int *counts,
                                   const int capacity, const int K, const int N)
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
        const size_t at = ((size_t)e * capacity + row) * N + col;
        float v = acc + bias[(size_t)e * N + col];
        if (pre_activation != nullptr)
            pre_activation[at] = v;
        if (APPLY_GELU)
            v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f)); // exact GELU, as nn.GELU()
        Y[at] = v;
    }
}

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

// ============================================================================= BACKWARD
__device__ __forceinline__ float gelu_grad(float a)
{
    const float cdf = 0.5f * (1.0f + erff(a * 0.70710678118654752f));
    const float pdf = expf(-0.5f * a * a) * 0.39894228040143268f; // 1 / sqrt(2 pi)
    return cdf + a * pdf;
}

// dY[e, slot] = gate * grad_out[t]   and   dgate[t] = <expert_out[e, slot], grad_out[t]>
__global__ void combine_backward_kernel(const float *grad_out, const float *expert_out,
                                        const int *expert_index, const int *slot, const float *gate,
                                        float *d_expert_out, float *dgate,
                                        const int D, const int capacity)
{
    const int token = blockIdx.x;
    const int s = slot[token];
    const bool kept = s < capacity;

    float partial = 0.0f;
    if (kept)
    {
        const size_t base = ((size_t)expert_index[token] * capacity + s) * D;
        const float g = gate[token];
        for (int d = threadIdx.x; d < D; d += blockDim.x)
        {
            const float go = grad_out[(size_t)token * D + d];
            d_expert_out[base + d] = g * go;
            partial += expert_out[base + d] * go;
        }
    }
    const float total = blockReduceSum(partial); // reached by every thread
    if (threadIdx.x == 0)
        dgate[token] = kept ? total : 0.0f;
}

// C[e] = A[e] @ B[e]  (A: (E, capacity, K), B: (E, K, N) row-major, C: (E, capacity, N)).
// With GELU_GRAD the result is also multiplied by gelu'(pre[e, row, col]) (N must be the hidden size).
template <bool GELU_GRAD>
__global__ void expert_gemm_nn_kernel(const float *A, const float *B, float *C, const float *pre,
                                      const int *counts, const int capacity, const int K, const int N)
{
    const int e = blockIdx.z;
    const int rows = min(counts[e], capacity);
    const int row0 = blockIdx.y * TILE;
    const int col0 = blockIdx.x * TILE;
    if (row0 >= rows) // block-uniform
        return;

    const float *Ae = A + (size_t)e * capacity * K;
    const float *Be = B + (size_t)e * K * N;

    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = row0 + ty;
    const int col = col0 + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE)
    {
        As[ty][tx] = (row < rows && k0 + tx < K) ? Ae[(size_t)row * K + k0 + tx] : 0.0f;
        Bs[ty][tx] = (k0 + ty < K && col < N) ? Be[(size_t)(k0 + ty) * N + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }

    if (row < rows && col < N)
    {
        const size_t at = ((size_t)e * capacity + row) * N + col;
        C[at] = GELU_GRAD ? acc * gelu_grad(pre[at]) : acc;
    }
}

// C[e] (M x N) = A[e]^T @ B[e], reducing over the expert's first min(counts[e], capacity) rows.
// A: (E, capacity, M)   B: (E, capacity, N)   C: (E, M, N). Always writes C (zeros for idle experts).
__global__ void expert_weight_grad_kernel(const float *A, const float *B, float *C,
                                          const int *counts, const int capacity, const int M, const int N)
{
    const int e = blockIdx.z;
    const int rows = min(counts[e], capacity);
    const int m0 = blockIdx.y * TILE;
    const int n0 = blockIdx.x * TILE;

    const float *Ae = A + (size_t)e * capacity * M;
    const float *Be = B + (size_t)e * capacity * N;

    __shared__ float As[TILE][TILE]; // [row][m]
    __shared__ float Bs[TILE][TILE]; // [row][n]

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    float acc = 0.0f;
    for (int r0 = 0; r0 < rows; r0 += TILE) // rows is block-uniform
    {
        const int r = r0 + ty;
        As[ty][tx] = (r < rows && m0 + tx < M) ? Ae[(size_t)r * M + m0 + tx] : 0.0f;
        Bs[ty][tx] = (r < rows && n0 + tx < N) ? Be[(size_t)r * N + n0 + tx] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += As[k][ty] * Bs[k][tx];
        __syncthreads();
    }

    const int m = m0 + ty;
    const int n = n0 + tx;
    if (m < M && n < N)
        C[((size_t)e * M + m) * N + n] = acc;
}

// db[e, n] = sum over the expert's rows of G[e, row, n]
__global__ void bias_grad_kernel(const float *G, float *db, const int *counts,
                                 const int capacity, const int N)
{
    const int e = blockIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N)
        return;

    const int rows = min(counts[e], capacity);
    float sum = 0.0f;
    for (int r = 0; r < rows; ++r)
        sum += G[((size_t)e * capacity + r) * N + n];
    db[(size_t)e * N + n] = sum;
}

// Softmax backward for the router, one warp per token (lane i <-> expert i).
__global__ void router_dlogits_kernel(const float *probs, const int *expert_index, const int *slot,
                                      const float *dgate, const int *counts, const float *grad_aux,
                                      float *dlogits, const int T, const int E, const int capacity)
{
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    const int lane = threadIdx.x % WARP;
    if (token >= T)
        return;

    const float aux_scale = grad_aux[0] * (float)E / ((float)T * (float)T);
    const bool kept = slot[token] < capacity;
    const int chosen = expert_index[token];

    float p = 0.0f;
    float dp = 0.0f;
    if (lane < E)
    {
        p = probs[(size_t)token * E + lane];
        dp = aux_scale * (float)counts[lane];
        if (kept && lane == chosen)
            dp += dgate[token];
    }
    const float dot = warpReduceSum(p * dp);
    if (lane < E)
        dlogits[(size_t)token * E + lane] = p * (dp - dot);
}

// dx[t] = (kept ? dXe[e, slot] : 0) + dlogits[t] @ Wg
__global__ void dx_kernel(const float *d_expert_in, const float *dlogits, const float *w_gate,
                          const int *expert_index, const int *slot, float *dx,
                          const int D, const int E, const int capacity)
{
    const int token = blockIdx.x;
    const int s = slot[token];
    const bool kept = s < capacity;
    const float *expert_row = kept ? d_expert_in + ((size_t)expert_index[token] * capacity + s) * D : nullptr;

    for (int d = threadIdx.x; d < D; d += blockDim.x)
    {
        float acc = kept ? expert_row[d] : 0.0f;
        for (int i = 0; i < E; ++i)
            acc += dlogits[(size_t)token * E + i] * w_gate[(size_t)i * D + d];
        dx[(size_t)token * D + d] = acc;
    }
}

// dWg[i, d] += sum over a chunk of tokens of dlogits[t, i] * x[t, d]   (dWg must be zeroed first)
__global__ void router_weight_grad_kernel(const float *dlogits, const float *x, float *dw_gate,
                                          const int T, const int D, const int E)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (d >= D)
        return;

    const int t_begin = blockIdx.z * TOKEN_CHUNK;
    const int t_end = min(t_begin + TOKEN_CHUNK, T);
    float acc = 0.0f;
    for (int t = t_begin; t < t_end; ++t)
        acc += dlogits[(size_t)t * E + i] * x[(size_t)t * D + d];
    atomicAdd(&dw_gate[(size_t)i * D + d], acc);
}

// dbg[i] = sum_t dlogits[t, i]   (one block per expert)
__global__ void router_bias_grad_kernel(const float *dlogits, float *db_gate, const int T, const int E)
{
    const int i = blockIdx.x;
    float sum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x)
        sum += dlogits[(size_t)t * E + i];
    sum = blockReduceSum(sum);
    if (threadIdx.x == 0)
        db_gate[i] = sum;
}

// ============================================================================= host launchers
#define CEILING(x, y) (((x) + (y) - 1) / (y))

// Workspace pointers are allocated by the caller (see binding.cpp):
//   probs (T*E) | expert_index (T) i32 | gate (T) | slot (T) i32 | counts (E) i32 | terms (E)
//   expert_in (E*cap*D) | pre, hidden (E*cap*H) | expert_out (E*cap*D)
// pre / hidden / expert_out / expert_in / probs / gate / slot / counts / expert_index must be kept for backward.
cudaError_t switch_moe_forward(const float *x,
                               const float *w_gate, const float *b_gate,
                               const float *w1, const float *b1,
                               const float *w2, const float *b2,
                               float *out, float *aux_loss,
                               float *probs, int *expert_index, float *gate, int *slot,
                               int *counts, float *terms,
                               float *expert_in, float *pre, float *hidden, float *expert_out,
                               const int T, const int D, const int H, const int E,
                               const int capacity, cudaStream_t stream)
{
    router_kernel<<<CEILING(T * WARP, THREADS), THREADS, 0, stream>>>(
        x, w_gate, b_gate, probs, expert_index, gate, T, D, E);
    assign_slots_kernel<<<E, THREADS, 0, stream>>>(expert_index, slot, counts, T);
    dispatch_kernel<<<T, THREADS, 0, stream>>>(x, expert_index, slot, expert_in, D, capacity);

    const dim3 block(TILE, TILE);
    const dim3 grid1(CEILING(H, TILE), CEILING(capacity, TILE), E);
    expert_gemm_kernel<true><<<grid1, block, 0, stream>>>(expert_in, w1, b1, hidden, pre, counts, capacity, D, H);
    const dim3 grid2(CEILING(D, TILE), CEILING(capacity, TILE), E);
    expert_gemm_kernel<false><<<grid2, block, 0, stream>>>(hidden, w2, b2, expert_out, nullptr, counts, capacity, H, D);

    combine_kernel<<<T, THREADS, 0, stream>>>(expert_out, expert_index, slot, gate, out, D, capacity);

    aux_terms_kernel<<<E, THREADS, 0, stream>>>(probs, counts, terms, T, E);
    aux_finalize_kernel<<<1, WARP, 0, stream>>>(terms, aux_loss, E);

    return cudaGetLastError();
}

// Extra workspace: d_expert_out (E*cap*D), d_pre (E*cap*H), d_expert_in (E*cap*D), dgate (T), dlogits (T*E).
// grad_aux is a device pointer to the scalar upstream gradient of aux_loss.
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
                                const int T, const int D, const int H, const int E,
                                const int capacity, cudaStream_t stream)
{
    cudaMemsetAsync(dw_gate, 0, sizeof(float) * (size_t)E * D, stream); // accumulated with atomics

    combine_backward_kernel<<<T, THREADS, 0, stream>>>(
        grad_out, expert_out, expert_index, slot, gate, d_expert_out, dgate, D, capacity);

    const dim3 block(TILE, TILE);

    // second linear: dW2 = dY^T hidden, db2, dA = (dY W2) * gelu'(pre)
    const dim3 grid_dw2(CEILING(H, TILE), CEILING(D, TILE), E);
    expert_weight_grad_kernel<<<grid_dw2, block, 0, stream>>>(d_expert_out, hidden, dw2, counts, capacity, D, H);
    bias_grad_kernel<<<dim3(CEILING(D, THREADS), E), THREADS, 0, stream>>>(d_expert_out, db2, counts, capacity, D);
    const dim3 grid_da(CEILING(H, TILE), CEILING(capacity, TILE), E);
    expert_gemm_nn_kernel<true><<<grid_da, block, 0, stream>>>(d_expert_out, w2, d_pre, pre, counts, capacity, D, H);

    // first linear: dW1 = dA^T X, db1, dXe = dA W1
    const dim3 grid_dw1(CEILING(D, TILE), CEILING(H, TILE), E);
    expert_weight_grad_kernel<<<grid_dw1, block, 0, stream>>>(d_pre, expert_in, dw1, counts, capacity, H, D);
    bias_grad_kernel<<<dim3(CEILING(H, THREADS), E), THREADS, 0, stream>>>(d_pre, db1, counts, capacity, H);
    const dim3 grid_dxe(CEILING(D, TILE), CEILING(capacity, TILE), E);
    expert_gemm_nn_kernel<false><<<grid_dxe, block, 0, stream>>>(d_pre, w1, d_expert_in, nullptr, counts, capacity, H, D);

    // router
    router_dlogits_kernel<<<CEILING(T * WARP, THREADS), THREADS, 0, stream>>>(
        probs, expert_index, slot, dgate, counts, grad_aux, dlogits, T, E, capacity);
    dx_kernel<<<T, THREADS, 0, stream>>>(d_expert_in, dlogits, w_gate, expert_index, slot, dx, D, E, capacity);
    router_weight_grad_kernel<<<dim3(CEILING(D, THREADS), E, CEILING(T, TOKEN_CHUNK)), THREADS, 0, stream>>>(
        dlogits, x, dw_gate, T, D, E);
    router_bias_grad_kernel<<<E, THREADS, 0, stream>>>(dlogits, db_gate, T, E);

    return cudaGetLastError();
}
