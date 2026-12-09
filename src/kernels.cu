#include "kernels.cuh"
#include "cuda_utils.h"
#include <float.h>
#include <math.h>

// --- Block-wide reductions ---
// These need a block whose thread count is a multiple of warpSize, so that
// every warp is full, and a shared array with one element per warp.
struct SumOp {
    __device__ static float apply(float a, float b) { return a + b; }
    __device__ static float identity() { return 0.0f; }
};

struct MaxOp {
    __device__ static float apply(float a, float b) { return fmaxf(a, b); }
    __device__ static float identity() { return -FLT_MAX; }
};

// Only lane 0 holds the complete result.
template <typename Op>
__device__ __forceinline__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = Op::apply(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// Combines one value from every thread and returns the result to all of them.
template <typename Op>
__device__ __forceinline__ float block_reduce(float val, float* s_warp_values) {
    int lane = threadIdx.x % warpSize;
    int warp = threadIdx.x / warpSize;
    val = warp_reduce<Op>(val);
    if (lane == 0) s_warp_values[warp] = val;
    __syncthreads();

    if (warp == 0) {
        int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        val = (lane < num_warps) ? s_warp_values[lane] : Op::identity();
        val = warp_reduce<Op>(val);
        if (lane == 0) s_warp_values[0] = val;
    }
    __syncthreads();
    return s_warp_values[0];
}

static const int kReductionThreads = 1024;
static const int kElementThreads = 256;

static int blocks_for(int elements) {
    return (elements + kElementThreads - 1) / kElementThreads;
}


// --- RMSNorm ---
// A single block normalizes the whole vector so every thread sees the full
// sum of squares. Safe to run in place (out == in): each element is read and
// written by the same thread, and all reads of `in` finish before the writes.
__global__ void rms_norm_kernel(float* out, float* in, float* weight, int size, float eps) {
    __shared__ float s_warp_values[kReductionThreads / 32];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float val = in[i];
        sum += val * val;
    }
    sum = block_reduce<SumOp>(sum, s_warp_values);

    float rms = rsqrtf((sum / size) + eps);
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        out[i] = in[i] * rms * weight[i];
    }
}

void launch_rms_norm(float* out, float* in, float* weight, int size, float eps, cudaStream_t stream) {
    rms_norm_kernel<<<1, kReductionThreads, 0, stream>>>(out, in, weight, size, eps);
    CUDA_CHECK(cudaGetLastError());
}


// --- GEMM ---
#define TILE_SIZE 16
__global__ void gemm_kernel(float* C, float* A, float* B, int M, int N, int K) {
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sB[TILE_SIZE][TILE_SIZE];

    float sum = 0.0f;

    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; ++t) {
        if (row < M && t * TILE_SIZE + threadIdx.x < K)
            sA[threadIdx.y][threadIdx.x] = A[row * K + t * TILE_SIZE + threadIdx.x];
        else
            sA[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < N && t * TILE_SIZE + threadIdx.y < K)
            sB[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];
        else
            sB[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int i = 0; i < TILE_SIZE; ++i) {
            sum += sA[threadIdx.y][i] * sB[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

void launch_gemm(float* C, float* A, float* B, int M, int N, int K, cudaStream_t stream) {
    // With one row, all but one row of threads in each tile would sit idle.
    if (M == 1) {
        launch_gemv(C, A, B, N, K, stream);
        return;
    }
    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    gemm_kernel<<<blocks, threads, 0, stream>>>(C, A, B, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}


// --- GEMV ---
// y = x * W for a row vector x [K] and W [K x N]: every matrix multiply in
// token-by-token decoding, which is limited by how fast W can be read. A block
// covers 32 adjacent columns. Each warp reads 32 consecutive floats of one row
// of W per step, a single coalesced 128-byte read, and the block's 32 warps
// split K between them.
static const int kGemvColumns = 32;  // must equal warpSize: one warp spans the columns
static const int kGemvSlices = 32;   // must equal warpSize: one warp reduces the slices

__global__ void __launch_bounds__(kGemvColumns * kGemvSlices)
gemv_kernel(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ W, int N, int K) {
    // Padded by one so that the transposed read below does not hit the same bank.
    __shared__ float partial[kGemvSlices][kGemvColumns + 1];
    const int lane = threadIdx.x;
    const int slice = threadIdx.y;
    const int col = blockIdx.x * kGemvColumns + lane;

    float sum = 0.0f;
    if (col < N) {
        #pragma unroll 4
        for (int k = slice; k < K; k += kGemvSlices) {
            sum += x[k] * W[static_cast<size_t>(k) * N + col];
        }
    }
    partial[slice][lane] = sum;
    __syncthreads();

    // Warp `slice` now adds up column `slice` across all of the slices.
    const float total = warp_reduce<SumOp>(partial[lane][slice]);
    const int out_col = blockIdx.x * kGemvColumns + slice;
    if (lane == 0 && out_col < N) y[out_col] = total;
}

void launch_gemv(float* y, const float* x, const float* W, int N, int K, cudaStream_t stream) {
    dim3 threads(kGemvColumns, kGemvSlices);
    dim3 blocks((N + kGemvColumns - 1) / kGemvColumns);
    gemv_kernel<<<blocks, threads, 0, stream>>>(y, x, W, N, K);
    CUDA_CHECK(cudaGetLastError());
}


// --- RoPE ---
// One thread rotates one (x[i], x[i + head_dim / 2]) pair.
// When seq_pos_at is set, the position is read from device memory instead of seq_pos,
// so a captured CUDA graph can be replayed for each new token.
__global__ void rope_kernel(float* x, int seq_pos, const int* seq_pos_at, int head_dim, int num_heads, float theta) {
    if (seq_pos_at) seq_pos = *seq_pos_at;
    int half = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_heads * half) return;

    int i = idx % half;
    float* head = x + (idx / half) * head_dim;
    float angle = seq_pos / powf(theta, 2.0f * i / head_dim);
    float s = sinf(angle);
    float c = cosf(angle);
    float first = head[i];
    float second = head[i + half];
    head[i] = first * c - second * s;
    head[i + half] = second * c + first * s;
}

static void rope(float* q, float* k, int seq_pos, const int* seq_pos_at, int head_dim, int num_heads, int num_kv_heads, float theta, cudaStream_t stream) {
    int half = head_dim / 2;
    rope_kernel<<<blocks_for(num_heads * half), kElementThreads, 0, stream>>>(q, seq_pos, seq_pos_at, head_dim, num_heads, theta);
    CUDA_CHECK(cudaGetLastError());
    rope_kernel<<<blocks_for(num_kv_heads * half), kElementThreads, 0, stream>>>(k, seq_pos, seq_pos_at, head_dim, num_kv_heads, theta);
    CUDA_CHECK(cudaGetLastError());
}

void launch_rope(float* q, float* k, int seq_pos, int head_dim, int num_heads, int num_kv_heads, float theta, cudaStream_t stream) {
    rope(q, k, seq_pos, nullptr, head_dim, num_heads, num_kv_heads, theta, stream);
}

void launch_rope(float* q, float* k, const int* seq_pos, int head_dim, int num_heads, int num_kv_heads, float theta, cudaStream_t stream) {
    rope(q, k, 0, seq_pos, head_dim, num_heads, num_kv_heads, theta, stream);
}


// --- Softmax ---
// One block per vector. Subtracting the maximum keeps exp() from overflowing.
__global__ void softmax_kernel(float* x, int size, const int* size_at, int stride) {
    if (size_at) size = *size_at;
    __shared__ float s_warp_values[kReductionThreads / 32];
    float* vec = x + blockIdx.x * stride;

    float largest = MaxOp::identity();
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        largest = fmaxf(largest, vec[i]);
    }
    largest = block_reduce<MaxOp>(largest, s_warp_values);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sum += expf(vec[i] - largest);
    }
    sum = block_reduce<SumOp>(sum, s_warp_values);

    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        vec[i] = expf(vec[i] - largest) / sum;
    }
}

void launch_softmax(float* x, int size, cudaStream_t stream) {
    launch_softmax_batch(x, size, 1, size, stream);
}

void launch_softmax_batch(float* x, int size, int num_vectors, int stride, cudaStream_t stream) {
    softmax_kernel<<<num_vectors, kReductionThreads, 0, stream>>>(x, size, nullptr, stride);
    CUDA_CHECK(cudaGetLastError());
}


// --- SwiGLU ---
__global__ void swiglu_kernel(float* out, float* gate, float* up, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float g = gate[idx];
    out[idx] = g / (1.0f + expf(-g)) * up[idx];  // silu(g) = g * sigmoid(g)
}

void launch_swiglu(float* out, float* gate, float* up, int size, cudaStream_t stream) {
    swiglu_kernel<<<blocks_for(size), kElementThreads, 0, stream>>>(out, gate, up, size);
    CUDA_CHECK(cudaGetLastError());
}


// --- Element-wise add ---
__global__ void add_kernel(float* out, float* a, float* b, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) out[idx] = a[idx] + b[idx];
}

void launch_add(float* out, float* a, float* b, int size, cudaStream_t stream) {
    add_kernel<<<blocks_for(size), kElementThreads, 0, stream>>>(out, a, b, size);
    CUDA_CHECK(cudaGetLastError());
}


// --- KV cache write ---
__global__ void kv_store_kernel(float* cache, float* src, int seq_pos, const int* seq_pos_at, int num_heads, int head_dim, int max_seq_len) {
    if (seq_pos_at) seq_pos = *seq_pos_at;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_heads * head_dim) return;
    int head = idx / head_dim;
    int d = idx % head_dim;
    cache[(static_cast<size_t>(head) * max_seq_len + seq_pos) * head_dim + d] = src[idx];
}

void launch_kv_store(float* cache, float* src, int seq_pos, int num_heads, int head_dim, int max_seq_len, cudaStream_t stream) {
    kv_store_kernel<<<blocks_for(num_heads * head_dim), kElementThreads, 0, stream>>>(cache, src, seq_pos, nullptr, num_heads, head_dim, max_seq_len);
    CUDA_CHECK(cudaGetLastError());
}

void launch_kv_store(float* cache, float* src, const int* seq_pos, int num_heads, int head_dim, int max_seq_len, cudaStream_t stream) {
    kv_store_kernel<<<blocks_for(num_heads * head_dim), kElementThreads, 0, stream>>>(cache, src, 0, seq_pos, num_heads, head_dim, max_seq_len);
    CUDA_CHECK(cudaGetLastError());
}


// --- Scaled dot-product attention ---
// One block per query head. Each thread scores a share of the cached positions.
// With grouped-query attention, heads_per_kv consecutive query heads share one
// key/value head.
// When seq_len_at is set, the length is read from device memory instead of seq_len.
// Each head's scores start `stride` elements after the previous head's.
__global__ void attention_scores_kernel(float* scores, float* q, float* k_cache, int head_dim, int max_seq_len, int seq_len, const int* seq_len_at, int stride, int heads_per_kv) {
    if (seq_len_at) seq_len = *seq_len_at;
    int head = blockIdx.x;
    int kv_head = head / heads_per_kv;
    const float* query = q + head * head_dim;
    const float* keys = k_cache + static_cast<size_t>(kv_head) * max_seq_len * head_dim;
    float scale = rsqrtf(static_cast<float>(head_dim));

    for (int j = threadIdx.x; j < seq_len; j += blockDim.x) {
        const float* key = keys + static_cast<size_t>(j) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += query[d] * key[d];
        }
        scores[head * stride + j] = dot * scale;
    }
}

// One block per head. Each thread computes a share of the output elements.
__global__ void attention_mix_kernel(float* out, float* weights, float* v_cache, int head_dim, int max_seq_len, int seq_len, const int* seq_len_at, int stride, int heads_per_kv) {
    if (seq_len_at) seq_len = *seq_len_at;
    int head = blockIdx.x;
    const float* head_weights = weights + head * stride;
    const float* values = v_cache + static_cast<size_t>(head / heads_per_kv) * max_seq_len * head_dim;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < seq_len; ++j) {
            sum += head_weights[j] * values[static_cast<size_t>(j) * head_dim + d];
        }
        out[head * head_dim + d] = sum;
    }
}

static void attention(float* out, float* q, float* k_cache, float* v_cache, float* scores, int num_heads, int num_kv_heads, int head_dim,
                      int max_seq_len, int seq_len, const int* seq_len_at, int stride, cudaStream_t stream) {
    const int heads_per_kv = num_heads / num_kv_heads;
    attention_scores_kernel<<<num_heads, kElementThreads, 0, stream>>>(scores, q, k_cache, head_dim, max_seq_len, seq_len, seq_len_at, stride, heads_per_kv);
    CUDA_CHECK(cudaGetLastError());
    softmax_kernel<<<num_heads, kReductionThreads, 0, stream>>>(scores, seq_len, seq_len_at, stride);
    CUDA_CHECK(cudaGetLastError());
    attention_mix_kernel<<<num_heads, kElementThreads, 0, stream>>>(out, scores, v_cache, head_dim, max_seq_len, seq_len, seq_len_at, stride, heads_per_kv);
    CUDA_CHECK(cudaGetLastError());
}

void launch_attention(float* out, float* q, float* k_cache, float* v_cache, float* scores, int num_heads, int num_kv_heads, int head_dim, int max_seq_len, int seq_len, cudaStream_t stream) {
    attention(out, q, k_cache, v_cache, scores, num_heads, num_kv_heads, head_dim, max_seq_len, seq_len, nullptr, seq_len, stream);
}

void launch_attention(float* out, float* q, float* k_cache, float* v_cache, float* scores, int num_heads, int num_kv_heads, int head_dim, int max_seq_len, const int* seq_len, cudaStream_t stream) {
    attention(out, q, k_cache, v_cache, scores, num_heads, num_kv_heads, head_dim, max_seq_len, 0, seq_len, max_seq_len, stream);
}


// --- Token embedding ---
// Copies the row of the embedding table for the token id stored at `token`.
__global__ void embedding_kernel(float* out, const float* table, const int* token, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim) out[idx] = table[static_cast<size_t>(*token) * dim + idx];
}

void launch_embedding(float* out, const float* table, const int* token, int dim, cudaStream_t stream) {
    embedding_kernel<<<blocks_for(dim), kElementThreads, 0, stream>>>(out, table, token, dim);
    CUDA_CHECK(cudaGetLastError());
}
