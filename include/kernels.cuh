#ifndef KERNELS_CUH
#define KERNELS_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Launch configurations and math kernels

// 1. RMSNorm (single vector of `size` elements; in-place is allowed)
void launch_rms_norm(float* out, float* in, float* weight, int size, float eps = 1e-5f, cudaStream_t stream = 0);

// 2. Rotary Positional Embeddings (RoPE)
// Rotates q [num_heads x head_dim] and k [num_kv_heads x head_dim] in place, for
// one token at seq_pos. head_dim must be even. This follows the Hugging Face
// Llama convention, which pairs element i with element i + head_dim / 2.
void launch_rope(float* q, float* k, int seq_pos, int head_dim, int num_heads, int num_kv_heads, float theta = 10000.0f, cudaStream_t stream = 0);
// The same, reading seq_pos from device memory when the kernel runs, so that a
// CUDA graph captured once can be replayed at every position.
void launch_rope(float* q, float* k, const int* seq_pos, int head_dim, int num_heads, int num_kv_heads, float theta, cudaStream_t stream);

// 3. Matrix Multiplication (GEMM) - block tiled
// C = A * B. A is [M x K], B is [K x N], C is [M x N]
// C must not alias A or B: tiles of A are re-read after other blocks write C.
// When M is 1 this runs launch_gemv instead.
void launch_gemm(float* C, float* A, float* B, int M, int N, int K, cudaStream_t stream = 0);

// 3b. Matrix-vector product for one token: y = x * W. x is [K], W is [K x N], y is [N].
// y must not alias x or W.
void launch_gemv(float* y, const float* x, const float* W, int N, int K, cudaStream_t stream = 0);
// The same with 16-bit weights, accumulating in 32-bit. N must be even; throws
// std::invalid_argument otherwise. With the same weight values it gives exactly
// the result of the 32-bit version.
void launch_gemv(float* y, const float* x, const __half* W, int N, int K, cudaStream_t stream = 0);

// 4. Softmax, in place
void launch_softmax(float* x, int size, cudaStream_t stream = 0);

// Applies softmax to num_vectors vectors of `size` elements, `stride` elements apart.
void launch_softmax_batch(float* x, int size, int num_vectors, int stride, cudaStream_t stream = 0);

// 5. SwiGLU Activation (for FFN): out = silu(gate) * up
void launch_swiglu(float* out, float* gate, float* up, int size, cudaStream_t stream = 0);

// 6. Element-wise add: out = a + b. out may alias a or b.
void launch_add(float* out, float* a, float* b, int size, cudaStream_t stream = 0);

// 7. Writes one token's keys or values, src [num_heads x head_dim], into a cache
// laid out as [num_heads x max_seq_len x head_dim].
void launch_kv_store(float* cache, float* src, int seq_pos, int num_heads, int head_dim, int max_seq_len, cudaStream_t stream = 0);
// The same, reading seq_pos from device memory when the kernel runs.
void launch_kv_store(float* cache, float* src, const int* seq_pos, int num_heads, int head_dim, int max_seq_len, cudaStream_t stream);

// 8. Scaled dot-product attention for one query per head, over the first seq_len
// cached positions. out and q are [num_heads x head_dim]; the caches hold
// num_kv_heads heads, and num_heads must be a multiple of num_kv_heads (grouped-query
// attention: query head h reads cache head h / (num_heads / num_kv_heads)).
// head_dim may be at most 128. workspace is scratch space of at least
// attention_workspace_floats(num_heads, head_dim) floats. out must not alias q,
// the caches or workspace. Throws std::invalid_argument for a larger head_dim.
size_t attention_workspace_floats(int num_heads, int head_dim);
void launch_attention(float* out, float* q, float* k_cache, float* v_cache, float* workspace, int num_heads, int num_kv_heads, int head_dim, int max_seq_len, int seq_len, cudaStream_t stream = 0);
// The same, reading seq_len from device memory when the kernels run.
void launch_attention(float* out, float* q, float* k_cache, float* v_cache, float* workspace, int num_heads, int num_kv_heads, int head_dim, int max_seq_len, const int* seq_len, cudaStream_t stream);

// 9. Copies row *token of an embedding table [vocab x dim] into out [dim]. The
// token id is read from device memory when the kernel runs.
void launch_embedding(float* out, const float* table, const int* token, int dim, cudaStream_t stream = 0);
void launch_embedding(float* out, const __half* table, const int* token, int dim, cudaStream_t stream = 0);

#endif // KERNELS_CUH
