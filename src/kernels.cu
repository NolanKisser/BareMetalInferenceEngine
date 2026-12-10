#include "kernels.cuh"
#include "cuda_utils.h"
#include <float.h>
#include <math.h>
#include <stdexcept>
#include <string>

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

// The same product with 16-bit weights, which halves the bytes read. Each lane
// reads two adjacent weights as one __half2, so a warp still makes one coalesced
// 128-byte read per row, now covering 64 columns. Products and sums stay 32-bit,
// in the same order as gemv_kernel: with the same weight values, both give
// bit-identical results.
static const int kGemvHalfColumns = 2 * kGemvColumns;

__global__ void __launch_bounds__(kGemvColumns * kGemvSlices)
gemv_f16_kernel(float* __restrict__ y, const float* __restrict__ x, const __half* __restrict__ W, int N, int K) {
    __shared__ float partial[kGemvSlices][kGemvHalfColumns + 1];
    const int lane = threadIdx.x;
    const int slice = threadIdx.y;
    const int col = blockIdx.x * kGemvHalfColumns + 2 * lane;  // N is even, so col + 1 < N too

    float sum0 = 0.0f, sum1 = 0.0f;
    if (col < N) {
        #pragma unroll 4
        for (int k = slice; k < K; k += kGemvSlices) {
            const float2 w = __half22float2(*reinterpret_cast<const __half2*>(W + static_cast<size_t>(k) * N + col));
            sum0 += x[k] * w.x;
            sum1 += x[k] * w.y;
        }
    }
    partial[slice][2 * lane] = sum0;
    partial[slice][2 * lane + 1] = sum1;
    __syncthreads();

    // Warp `slice` adds up columns `slice` and `slice + 32` across all of the slices.
    const float first = warp_reduce<SumOp>(partial[lane][slice]);
    const float second = warp_reduce<SumOp>(partial[lane][slice + kGemvColumns]);
    const int out_col = blockIdx.x * kGemvHalfColumns + slice;
    if (lane == 0 && out_col < N) y[out_col] = first;
    if (lane == 0 && out_col + kGemvColumns < N) y[out_col + kGemvColumns] = second;
}

void launch_gemv(float* y, const float* x, const __half* W, int N, int K, cudaStream_t stream) {
    if (N % 2 != 0) throw std::invalid_argument("A 16-bit matrix-vector product needs an even number of columns, not " + std::to_string(N));
    dim3 threads(kGemvColumns, kGemvSlices);
    dim3 blocks((N + kGemvHalfColumns - 1) / kGemvHalfColumns);
    gemv_f16_kernel<<<blocks, threads, 0, stream>>>(y, x, W, N, K);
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
__global__ void softmax_kernel(float* x, int size, int stride) {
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
    softmax_kernel<<<num_vectors, kReductionThreads, 0, stream>>>(x, size, stride);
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
// Flash-decoding: each head's cached positions are split into kAttentionSplits
// chunks, and one block handles one chunk of one head, so even 2 key/value heads
// keep the whole GPU busy at long lengths. A block makes a single pass over its
// chunk with an online softmax: each warp takes one key at a time, keeping a
// running maximum score, the sum of exp(score - maximum), and the weighted sum of
// values, rescaling them whenever the maximum grows. A second kernel then merges
// each head's chunks in the same way.
//
// The number of chunks is fixed and the chunk length is worked out from seq_len
// inside the kernel, so the launch does not depend on seq_len and a captured
// graph can replay it at every length.
static const int kAttentionSplits = 32;
static const int kAttentionWarps = 4;
static const int kAttentionMaxHeadDim = 128;  // each lane holds up to 4 dimensions
static const int kDimsPerLane = kAttentionMaxHeadDim / 32;

// -infinity from its bit pattern: MSVC's INFINITY macro overflows a constant on purpose, which nvcc warns about.
__device__ __forceinline__ float negative_infinity() { return __int_as_float(0xff800000); }

size_t attention_workspace_floats(int num_heads, int head_dim) {
    return static_cast<size_t>(num_heads) * kAttentionSplits * (head_dim + 2);
}

// Writes, for each (head, chunk), {maximum score, sum of exponentials, weighted values[head_dim]}.
__global__ void __launch_bounds__(kAttentionWarps * 32)
attention_split_kernel(float* partial, const float* q, const float* k_cache, const float* v_cache,
                       int head_dim, int max_seq_len, int seq_len, const int* seq_len_at, int heads_per_kv) {
    if (seq_len_at) seq_len = *seq_len_at;
    const int head = blockIdx.y;
    const int split = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int chunk = (seq_len + kAttentionSplits - 1) / kAttentionSplits;
    const int begin = split * chunk;
    const int end = min(seq_len, begin + chunk);

    const size_t kv_offset = static_cast<size_t>(head / heads_per_kv) * max_seq_len * head_dim;
    const float* keys = k_cache + kv_offset;
    const float* values = v_cache + kv_offset;
    const float* query = q + head * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    float scaled_q[kDimsPerLane];
    float acc[kDimsPerLane];
    #pragma unroll
    for (int i = 0; i < kDimsPerLane; ++i) {
        const int d = lane + 32 * i;
        scaled_q[i] = d < head_dim ? query[d] * scale : 0.0f;
        acc[i] = 0.0f;
    }

    float running_max = negative_infinity();
    float running_sum = 0.0f;
    for (int j = begin + warp; j < end; j += kAttentionWarps) {
        const float* key = keys + static_cast<size_t>(j) * head_dim;
        const float* value = values + static_cast<size_t>(j) * head_dim;
        float score = 0.0f;
        #pragma unroll
        for (int i = 0; i < kDimsPerLane; ++i) {
            const int d = lane + 32 * i;
            if (d < head_dim) score += scaled_q[i] * key[d];
        }
        // Butterfly reduction: every lane ends with the whole dot product.
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) score += __shfl_xor_sync(0xffffffff, score, offset);

        const float new_max = fmaxf(running_max, score);
        const float rescale = expf(running_max - new_max);  // 0 for the first key
        const float weight = expf(score - new_max);
        running_sum = running_sum * rescale + weight;
        #pragma unroll
        for (int i = 0; i < kDimsPerLane; ++i) {
            const int d = lane + 32 * i;
            acc[i] = acc[i] * rescale + (d < head_dim ? weight * value[d] : 0.0f);
        }
        running_max = new_max;
    }

    // Merge the block's warps. A warp that saw no keys has a maximum of -infinity
    // and is skipped; a chunk with no keys at all writes a maximum of -infinity.
    __shared__ float s_max[kAttentionWarps];
    __shared__ float s_sum[kAttentionWarps];
    __shared__ float s_acc[kAttentionWarps][kAttentionMaxHeadDim];
    if (lane == 0) {
        s_max[warp] = running_max;
        s_sum[warp] = running_sum;
    }
    #pragma unroll
    for (int i = 0; i < kDimsPerLane; ++i) {
        const int d = lane + 32 * i;
        if (d < head_dim) s_acc[warp][d] = acc[i];
    }
    __syncthreads();

    float block_max = negative_infinity();
    for (int w = 0; w < kAttentionWarps; ++w) block_max = fmaxf(block_max, s_max[w]);
    float* out = partial + (static_cast<size_t>(head) * kAttentionSplits + split) * (head_dim + 2);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int w = 0; w < kAttentionWarps; ++w) {
            if (s_max[w] != negative_infinity()) sum += s_acc[w][d] * expf(s_max[w] - block_max);
        }
        out[2 + d] = sum;
    }
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < kAttentionWarps; ++w) {
            if (s_max[w] != negative_infinity()) total += s_sum[w] * expf(s_max[w] - block_max);
        }
        out[0] = block_max;
        out[1] = total;
    }
}

// One block per head: merges the head's chunks into its output.
__global__ void attention_combine_kernel(float* out, const float* partial, int head_dim) {
    const int head = blockIdx.x;
    const float* chunks = partial + static_cast<size_t>(head) * kAttentionSplits * (head_dim + 2);
    float overall_max = negative_infinity();
    for (int c = 0; c < kAttentionSplits; ++c) overall_max = fmaxf(overall_max, chunks[c * (head_dim + 2)]);
    float total = 0.0f;
    for (int c = 0; c < kAttentionSplits; ++c) {
        const float chunk_max = chunks[c * (head_dim + 2)];
        if (chunk_max != negative_infinity()) total += chunks[c * (head_dim + 2) + 1] * expf(chunk_max - overall_max);
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int c = 0; c < kAttentionSplits; ++c) {
            const float chunk_max = chunks[c * (head_dim + 2)];
            if (chunk_max != negative_infinity()) sum += chunks[c * (head_dim + 2) + 2 + d] * expf(chunk_max - overall_max);
        }
        out[head * head_dim + d] = sum / total;
    }
}

static void attention(float* out, float* q, float* k_cache, float* v_cache, float* workspace, int num_heads, int num_kv_heads, int head_dim,
                      int max_seq_len, int seq_len, const int* seq_len_at, cudaStream_t stream) {
    if (head_dim > kAttentionMaxHeadDim) {
        throw std::invalid_argument("Attention supports head_dim up to " + std::to_string(kAttentionMaxHeadDim) + ", not " + std::to_string(head_dim));
    }
    const int heads_per_kv = num_heads / num_kv_heads;
    attention_split_kernel<<<dim3(kAttentionSplits, num_heads), kAttentionWarps * 32, 0, stream>>>(
        workspace, q, k_cache, v_cache, head_dim, max_seq_len, seq_len, seq_len_at, heads_per_kv);
    CUDA_CHECK(cudaGetLastError());
    attention_combine_kernel<<<num_heads, kAttentionMaxHeadDim, 0, stream>>>(out, workspace, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

void launch_attention(float* out, float* q, float* k_cache, float* v_cache, float* workspace, int num_heads, int num_kv_heads, int head_dim, int max_seq_len, int seq_len, cudaStream_t stream) {
    attention(out, q, k_cache, v_cache, workspace, num_heads, num_kv_heads, head_dim, max_seq_len, seq_len, nullptr, stream);
}

void launch_attention(float* out, float* q, float* k_cache, float* v_cache, float* workspace, int num_heads, int num_kv_heads, int head_dim, int max_seq_len, const int* seq_len, cudaStream_t stream) {
    attention(out, q, k_cache, v_cache, workspace, num_heads, num_kv_heads, head_dim, max_seq_len, 0, seq_len, stream);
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

__global__ void embedding_f16_kernel(float* out, const __half* table, const int* token, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim) out[idx] = __half2float(table[static_cast<size_t>(*token) * dim + idx]);
}

void launch_embedding(float* out, const __half* table, const int* token, int dim, cudaStream_t stream) {
    embedding_f16_kernel<<<blocks_for(dim), kElementThreads, 0, stream>>>(out, table, token, dim);
    CUDA_CHECK(cudaGetLastError());
}
