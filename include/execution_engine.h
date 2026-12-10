#ifndef EXECUTION_ENGINE_H
#define EXECUTION_ENGINE_H

#include "memory_allocator.h"
#include "kv_cache.h"
#include "weights.h"
#include <vector>
#include <memory>
#include <string>

// Runs a Llama-architecture model, including Qwen2 (grouped-query attention and
// query/key/value biases). The constructor throws std::runtime_error if the
// allocator is missing a tensor the model needs.
class ExecutionEngine {
public:
    ExecutionEngine(std::shared_ptr<MemoryAllocator> allocator, std::shared_ptr<KVCache> kv_cache, const ModelConfig& config);
    ~ExecutionEngine();
    ExecutionEngine(const ExecutionEngine&) = delete;
    ExecutionEngine& operator=(const ExecutionEngine&) = delete;

    // Feeds tokens through the model, extending the sequence held in the KV
    // cache, and returns the logits that follow the last token. Throws
    // std::invalid_argument for bad tokens, or std::runtime_error when the
    // sequence would exceed the KV cache.
    std::vector<float> forward(const std::vector<int>& input_tokens);

    // Starts a new sequence.
    void reset();

    // Toggle per-pass logging
    void set_verbose(bool verbose) { verbose_ = verbose; }

    // On by default: each token's pass through the layers replays a CUDA graph,
    // one launch in place of hundreds. Off launches every kernel separately, for
    // comparison; both give the same logits.
    void set_use_graphs(bool use_graphs) { use_graphs_ = use_graphs; }

private:
    // A weight matrix [rows x cols] on the device, stored as 32-bit or 16-bit floats.
    struct Matrix {
        const void* data = nullptr;
        bool f16 = false;
    };

    struct LayerWeights {
        float* attention_norm;
        Matrix q_proj;
        Matrix k_proj;
        Matrix v_proj;
        float* q_bias;  // optional: nullptr when the model has no bias
        float* k_bias;
        float* v_bias;
        Matrix o_proj;
        float* ffn_norm;
        Matrix gate_proj;
        Matrix up_proj;
        Matrix down_proj;
    };

    // A 32-bit vector of `elements` values, such as a norm's weights.
    float* weight(const std::string& name, size_t elements) const;
    // Like weight(), but returns nullptr for a missing tensor.
    float* optional_weight(const std::string& name, size_t elements) const;
    // A matrix of either type. Throws std::runtime_error if it is missing or has another size.
    Matrix matrix(const std::string& name, size_t rows, size_t cols) const;
    // y [cols] = x [rows] * w [rows x cols]
    void multiply(float* y, const float* x, const Matrix& w, int rows, int cols) const;
    float* new_buffer(size_t elements);
    void run_layers(int token);
    // Queues one token's pass through the layers on stream_. The token is read from
    // step_device_. With from_device, so are the position and attention length,
    // so the queued work can be captured as a graph and replayed; otherwise
    // seq_pos is passed to the kernels directly.
    void enqueue_layers(bool from_device, int seq_pos);

    std::shared_ptr<MemoryAllocator> allocator_;
    std::shared_ptr<KVCache> kv_cache_;
    ModelConfig config_;

    Matrix token_embeddings_;
    float* final_norm_ = nullptr;
    Matrix lm_head_;
    std::vector<LayerWeights> layers_;

    // Intermediate activation buffers (FP32)
    std::vector<std::shared_ptr<DeviceBuffer<float>>> buffers_;
    float* hidden_ = nullptr;
    float* normed_ = nullptr;
    float* q_ = nullptr;
    float* k_ = nullptr;
    float* v_ = nullptr;
    float* attention_out_ = nullptr;
    float* attention_workspace_ = nullptr;
    float* projected_ = nullptr;
    float* gate_ = nullptr;
    float* up_ = nullptr;
    float* activated_ = nullptr;
    float* logits_ = nullptr;

    bool verbose_ = false;
    bool use_graphs_ = true;

    cudaStream_t stream_ = nullptr;
    cudaGraphExec_t layers_graph_ = nullptr;  // captured on first use
    // {token, position, attention length} that the graph reads when it runs
    std::shared_ptr<DeviceBuffer<int>> step_device_;
};

#endif // EXECUTION_ENGINE_H
