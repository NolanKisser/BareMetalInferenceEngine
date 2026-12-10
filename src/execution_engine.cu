#include "execution_engine.h"
#include "kernels.cuh"
#include <iostream>
#include <stdexcept>

ExecutionEngine::ExecutionEngine(std::shared_ptr<MemoryAllocator> allocator, std::shared_ptr<KVCache> kv_cache, const ModelConfig& config)
    : allocator_(allocator), kv_cache_(kv_cache), config_(config)
{
    const size_t d = config_.dim, kv = config_.kv_dim(), h = config_.hidden_dim, vocab = config_.vocab_size;
    token_embeddings_ = matrix("model.embed_tokens.weight", vocab, d);
    final_norm_ = weight("model.norm.weight", d);
    lm_head_ = matrix("lm_head.weight", d, vocab);

    // The export stores each projection as [in x out].
    for (int l = 0; l < config_.num_layers; ++l) {
        const std::string prefix = "model.layers." + std::to_string(l) + ".";
        layers_.push_back({
            weight(prefix + "input_layernorm.weight", d),
            matrix(prefix + "self_attn.q_proj.weight", d, d),
            matrix(prefix + "self_attn.k_proj.weight", d, kv),
            matrix(prefix + "self_attn.v_proj.weight", d, kv),
            optional_weight(prefix + "self_attn.q_proj.bias", d),
            optional_weight(prefix + "self_attn.k_proj.bias", kv),
            optional_weight(prefix + "self_attn.v_proj.bias", kv),
            matrix(prefix + "self_attn.o_proj.weight", d, d),
            weight(prefix + "post_attention_layernorm.weight", d),
            matrix(prefix + "mlp.gate_proj.weight", d, h),
            matrix(prefix + "mlp.up_proj.weight", d, h),
            matrix(prefix + "mlp.down_proj.weight", h, d),
        });
    }

    const size_t dim = config_.dim;
    const size_t hidden_dim = config_.hidden_dim;
    hidden_ = new_buffer(dim);
    normed_ = new_buffer(dim);
    q_ = new_buffer(dim);
    k_ = new_buffer(config_.kv_dim());
    v_ = new_buffer(config_.kv_dim());
    attention_out_ = new_buffer(dim);
    attention_workspace_ = new_buffer(attention_workspace_floats(config_.num_heads, config_.head_dim()));
    projected_ = new_buffer(dim);
    gate_ = new_buffer(hidden_dim);
    up_ = new_buffer(hidden_dim);
    activated_ = new_buffer(hidden_dim);
    logits_ = new_buffer(config_.vocab_size);

    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    step_device_ = std::make_shared<DeviceBuffer<int>>(3);
}

ExecutionEngine::~ExecutionEngine() {
    // No CUDA_CHECK: a destructor must not throw.
    if (layers_graph_) cudaGraphExecDestroy(layers_graph_);
    if (stream_) cudaStreamDestroy(stream_);
}

float* ExecutionEngine::weight(const std::string& name, size_t elements) const {
    float* tensor = optional_weight(name, elements);
    if (!tensor) throw std::runtime_error("Model is missing tensor " + name);
    return tensor;
}

float* ExecutionEngine::optional_weight(const std::string& name, size_t elements) const {
    float* tensor = static_cast<float*>(allocator_->get_device_tensor(name));
    if (tensor && (allocator_->get_tensor_dtype(name) != DType::F32 || allocator_->get_tensor_bytes(name) != elements * sizeof(float))) {
        throw std::runtime_error("Tensor " + name + " is not " + std::to_string(elements) + " 32-bit floats");
    }
    return tensor;
}

ExecutionEngine::Matrix ExecutionEngine::matrix(const std::string& name, size_t rows, size_t cols) const {
    const void* data = allocator_->get_device_tensor(name);
    if (!data) throw std::runtime_error("Model is missing tensor " + name);
    const DType dtype = allocator_->get_tensor_dtype(name);
    if (allocator_->get_tensor_bytes(name) != rows * cols * dtype_bytes(dtype)) {
        throw std::runtime_error("Tensor " + name + " is not " + std::to_string(rows) + " x " + std::to_string(cols));
    }
    return {data, dtype == DType::F16};
}

void ExecutionEngine::multiply(float* y, const float* x, const Matrix& w, int rows, int cols) const {
    if (w.f16) launch_gemv(y, x, static_cast<const __half*>(w.data), cols, rows, stream_);
    else launch_gemv(y, x, static_cast<const float*>(w.data), cols, rows, stream_);
}

float* ExecutionEngine::new_buffer(size_t elements) {
    buffers_.push_back(std::make_shared<DeviceBuffer<float>>(elements));
    return buffers_.back()->get();
}

void ExecutionEngine::reset() {
    kv_cache_->reset();
}

std::vector<float> ExecutionEngine::forward(const std::vector<int>& input_tokens) {
    if (input_tokens.empty()) throw std::invalid_argument("forward() needs at least one token");
    for (int token : input_tokens) {
        if (token < 0 || token >= config_.vocab_size) throw std::invalid_argument("Token " + std::to_string(token) + " is outside the vocabulary");
    }
    const size_t end_pos = static_cast<size_t>(kv_cache_->get_current_seq_pos()) + input_tokens.size();
    if (end_pos > static_cast<size_t>(kv_cache_->get_max_seq_len())) {
        throw std::runtime_error("Sequence would exceed the KV cache's " + std::to_string(kv_cache_->get_max_seq_len()) + " positions");
    }

    if (verbose_) std::cout << "Forward pass for " << input_tokens.size() << " tokens" << std::endl;

    // One token at a time: the KV cache supplies earlier positions, so a token can
    // only attend to itself and what came before it. No attention mask is needed.
    for (int token : input_tokens) {
        run_layers(token);
        kv_cache_->increment_seq_pos(1);
    }

    launch_rms_norm(normed_, hidden_, final_norm_, config_.dim, config_.norm_eps, stream_);
    multiply(logits_, normed_, lm_head_, config_.dim, config_.vocab_size);

    std::vector<float> logits(config_.vocab_size);
    CUDA_CHECK(cudaMemcpyAsync(logits.data(), logits_, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return logits;
}

void ExecutionEngine::run_layers(int token) {
    const int seq_pos = kv_cache_->get_current_seq_pos();
    // Queued on the same stream, so the previous pass has finished reading
    // step_device_ before this copy overwrites it. The source is pageable memory,
    // which cudaMemcpyAsync stages before returning, so it may go out of scope.
    const int step[3] = {token, seq_pos, seq_pos + 1};
    CUDA_CHECK(cudaMemcpyAsync(step_device_->get(), step, sizeof(step), cudaMemcpyHostToDevice, stream_));
    if (!use_graphs_) {
        enqueue_layers(false, seq_pos);
        return;
    }
    if (!layers_graph_) {
        // Every buffer and weight stays at the same address for the engine's
        // lifetime, so one capture serves every token.
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        try {
            enqueue_layers(true, 0);
        } catch (...) {
            // Leave the stream usable: a stream that is still capturing rejects other work.
            if (cudaStreamEndCapture(stream_, &graph) == cudaSuccess && graph) cudaGraphDestroy(graph);
            throw;
        }
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        const cudaError_t instantiated = cudaGraphInstantiate(&layers_graph_, graph, 0);
        cudaGraphDestroy(graph);
        CUDA_CHECK(instantiated);
    }
    CUDA_CHECK(cudaGraphLaunch(layers_graph_, stream_));
}

void ExecutionEngine::enqueue_layers(bool from_device, int seq_pos) {
    const int dim = config_.dim;
    const int hidden_dim = config_.hidden_dim;
    const int heads = config_.num_heads;
    const int kv_heads = config_.num_kv_heads;
    const int kv_dim = config_.kv_dim();
    const int head_dim = config_.head_dim();
    const int max_seq_len = kv_cache_->get_max_seq_len();
    const float eps = config_.norm_eps;
    cudaStream_t s = stream_;
    const int* token_at = step_device_->get();
    const int* seq_pos_at = token_at + 1;
    const int* seq_len_at = token_at + 2;

    // The token is always read from step_device_, which run_layers() fills in both modes.
    if (token_embeddings_.f16) launch_embedding(hidden_, static_cast<const __half*>(token_embeddings_.data), token_at, dim, s);
    else launch_embedding(hidden_, static_cast<const float*>(token_embeddings_.data), token_at, dim, s);

    // The export stores each projection as [in x out], so a row vector times the
    // weight matrix gives the same result as the usual W * x.
    for (int l = 0; l < config_.num_layers; ++l) {
        const LayerWeights& w = layers_[l];
        float* k_cache = kv_cache_->get_key_cache(l);
        float* v_cache = kv_cache_->get_value_cache(l);

        // Attention, with a residual connection
        launch_rms_norm(normed_, hidden_, w.attention_norm, dim, eps, s);
        multiply(q_, normed_, w.q_proj, dim, dim);
        multiply(k_, normed_, w.k_proj, dim, kv_dim);
        multiply(v_, normed_, w.v_proj, dim, kv_dim);
        if (w.q_bias) launch_add(q_, q_, w.q_bias, dim, s);
        if (w.k_bias) launch_add(k_, k_, w.k_bias, kv_dim, s);
        if (w.v_bias) launch_add(v_, v_, w.v_bias, kv_dim, s);
        if (from_device) {
            launch_rope(q_, k_, seq_pos_at, head_dim, heads, kv_heads, config_.rope_theta, s);
            launch_kv_store(k_cache, k_, seq_pos_at, kv_heads, head_dim, max_seq_len, s);
            launch_kv_store(v_cache, v_, seq_pos_at, kv_heads, head_dim, max_seq_len, s);
            launch_attention(attention_out_, q_, k_cache, v_cache, attention_workspace_, heads, kv_heads, head_dim, max_seq_len, seq_len_at, s);
        } else {
            launch_rope(q_, k_, seq_pos, head_dim, heads, kv_heads, config_.rope_theta, s);
            launch_kv_store(k_cache, k_, seq_pos, kv_heads, head_dim, max_seq_len, s);
            launch_kv_store(v_cache, v_, seq_pos, kv_heads, head_dim, max_seq_len, s);
            launch_attention(attention_out_, q_, k_cache, v_cache, attention_workspace_, heads, kv_heads, head_dim, max_seq_len, seq_pos + 1, s);
        }
        multiply(projected_, attention_out_, w.o_proj, dim, dim);
        launch_add(hidden_, hidden_, projected_, dim, s);

        // Feed-forward, with a residual connection
        launch_rms_norm(normed_, hidden_, w.ffn_norm, dim, eps, s);
        multiply(gate_, normed_, w.gate_proj, dim, hidden_dim);
        multiply(up_, normed_, w.up_proj, dim, hidden_dim);
        launch_swiglu(activated_, gate_, up_, hidden_dim, s);
        multiply(projected_, activated_, w.down_proj, hidden_dim, dim);
        launch_add(hidden_, hidden_, projected_, dim, s);
    }
}
