#ifndef WEIGHTS_H
#define WEIGHTS_H

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

// Element type of a stored tensor.
enum class DType { F32, F16 };

inline size_t dtype_bytes(DType dtype) { return dtype == DType::F16 ? 2 : 4; }

// Basic tensor structure, row-major.
struct Tensor {
    std::string name;
    std::vector<int> shape;
    DType dtype = DType::F32;
    void* data = nullptr;
    size_t size_bytes = 0;

    ~Tensor() {
        if (data) {
            free(data);
        }
    }
};

// Hyperparameters of a Llama-architecture model. Qwen2 uses the same layout, plus
// biases on the query, key and value projections.
struct ModelConfig {
    int dim = 0;
    int hidden_dim = 0;
    int vocab_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    // Key/value heads for grouped-query attention. Exports that leave it out use num_heads.
    int num_kv_heads = 0;
    int max_seq_len = 0;
    float norm_eps = 0.0f;
    float rope_theta = 0.0f;

    int head_dim() const { return num_heads > 0 ? dim / num_heads : 0; }
    int kv_dim() const { return num_kv_heads * head_dim(); }
};

// Reads a directory written by scripts/export_llama.py or scripts/export_gguf.py,
// which contains model_index.txt and model.bin. Version 1 lists each tensor as
// "name offset bytes rows cols", all 32-bit float. Version 2 adds the type after
// the name, "name f32|f16 offset bytes rows cols".
class ModelLoader {
public:
    // Returns false and prints the reason if the export is missing or invalid.
    bool load(const std::string& model_dir);

    const ModelConfig& get_config() const { return config; }
    const std::vector<std::shared_ptr<Tensor>>& get_tensors() const { return tensors; }

private:
    ModelConfig config;
    std::vector<std::shared_ptr<Tensor>> tensors;
};

#endif // WEIGHTS_H
