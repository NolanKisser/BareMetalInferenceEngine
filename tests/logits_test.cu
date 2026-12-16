// Compares the engine's logits with a Hugging Face reference for a whole sequence.
//
// Usage: logits_test <model_dir>
// Expects <model_dir>/reference_logits.bin from scripts/reference_logits.py.
#include "execution_engine.h"
#include "kv_cache.h"
#include "memory_allocator.h"
#include "weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

// A limit on the largest absolute difference in any logit. It allows for float
// rounding between two implementations, and is far below the gaps that decide
// which token is chosen.
const float kMaxLogitError = 0.01f;

struct Reference {
    int vocab_size = 0;
    std::vector<int> tokens;
    std::vector<float> logits;
    const float* at(size_t position) const { return logits.data() + position * vocab_size; }
};

bool read_reference(const std::string& path, Reference& reference) {
    std::ifstream file(path, std::ios::binary);
    int32_t header[2];
    if (!file.read(reinterpret_cast<char*>(header), sizeof(header)) || header[0] <= 0 || header[1] <= 0) return false;
    reference.vocab_size = header[0];
    reference.tokens.resize(header[1]);
    reference.logits.resize(static_cast<size_t>(header[0]) * header[1]);
    file.read(reinterpret_cast<char*>(reference.tokens.data()), reference.tokens.size() * sizeof(int32_t));
    file.read(reinterpret_cast<char*>(reference.logits.data()), reference.logits.size() * sizeof(float));
    return static_cast<bool>(file);
}

float worst_error(const std::vector<float>& got, const float* want) {
    float worst = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float error = std::fabs(got[i] - want[i]);
        if (!(error <= worst)) worst = error;  // a NaN must count as a failure
    }
    return worst;
}

int argmax(const float* values, int count) {
    return static_cast<int>(std::max_element(values, values + count) - values);
}

}  // namespace

int main(int argc, char** argv) {
    // --same-as names a second export of the same model that must give exactly the
    // same logits, such as a 32-bit export of a model whose weights are 16-bit anyway.
    const bool compare = argc == 4 && std::string(argv[2]) == "--same-as";
    if (argc != 2 && !compare) {
        std::fprintf(stderr, "Usage: logits_test <model_dir> [--same-as <other_model_dir>]\n");
        return 2;
    }
    const std::string model_dir = argv[1];

    try {
        Reference reference;
        if (!read_reference(model_dir + "/reference_logits.bin", reference)) {
            std::fprintf(stderr, "Could not read reference_logits.bin in %s\n", model_dir.c_str());
            return 2;
        }
        ModelLoader loader;
        if (!loader.load(model_dir)) return 2;
        const ModelConfig& config = loader.get_config();
        if (config.vocab_size != reference.vocab_size) {
            std::fprintf(stderr, "The reference and model vocabulary sizes differ\n");
            return 2;
        }

        auto allocator = std::make_shared<MemoryAllocator>();
        allocator->allocate_and_copy_weights(loader.get_tensors());
        auto kv_cache = std::make_shared<KVCache>(1, config.max_seq_len, config.num_layers, config.num_kv_heads, config.head_dim());
        ExecutionEngine engine(allocator, kv_cache, config);

        int failures = 0;
        const size_t count = reference.tokens.size();

        // One token at a time, so every position's logits can be checked. This
        // replays a CUDA graph for each token, the engine's default.
        float worst = 0.0f;
        int wrong_tokens = 0;
        std::vector<std::vector<float>> graph_logits;
        for (size_t i = 0; i < count; ++i) {
            const auto logits = engine.forward({reference.tokens[i]});
            graph_logits.push_back(logits);
            const float error = worst_error(logits, reference.at(i));
            worst = (error > worst || error != error) ? error : worst;
            const int got = argmax(logits.data(), config.vocab_size);
            if (got != argmax(reference.at(i), config.vocab_size)) ++wrong_tokens;
            if (i < 3 || i + 1 == count) std::printf("  position %3zu: token %5d, worst logit error %.6f\n", i, reference.tokens[i], error);
        }
        bool passed = worst <= kMaxLogitError;
        if (!passed) ++failures;
        std::printf("%s  logits at all %zu positions: worst error %.6f, limit %.3f\n", passed ? "PASS" : "FAIL", count, worst, kMaxLogitError);
        passed = wrong_tokens == 0;
        if (!passed) ++failures;
        std::printf("%s  most likely next token: %d of %zu positions differ\n", passed ? "PASS" : "FAIL", wrong_tokens, count);

        // The whole sequence in one call, after a reset.
        engine.reset();
        const float batch_error = worst_error(engine.forward(reference.tokens), reference.at(count - 1));
        passed = batch_error <= kMaxLogitError;
        if (!passed) ++failures;
        std::printf("%s  reset, then the whole sequence in one call: worst error %.6f\n", passed ? "PASS" : "FAIL", batch_error);

        // Launching every kernel separately runs the same kernels in the same
        // order, so it must give exactly the same logits as the graph.
        engine.set_use_graphs(false);
        engine.reset();
        int differing = 0;
        for (size_t i = 0; i < count; ++i) {
            if (engine.forward({reference.tokens[i]}) != graph_logits[i]) ++differing;
        }
        passed = differing == 0;
        if (!passed) ++failures;
        std::printf("%s  without CUDA graphs: %d of %zu positions differ from the graph's logits\n", passed ? "PASS" : "FAIL", differing, count);

        if (compare) {
            const std::string other_dir = argv[3];
            ModelLoader other_loader;
            if (!other_loader.load(other_dir)) return 2;
            const ModelConfig& other_config = other_loader.get_config();
            auto other_allocator = std::make_shared<MemoryAllocator>();
            other_allocator->allocate_and_copy_weights(other_loader.get_tensors());
            auto other_cache = std::make_shared<KVCache>(1, other_config.max_seq_len, other_config.num_layers, other_config.num_kv_heads, other_config.head_dim());
            ExecutionEngine other(other_allocator, other_cache, other_config);
            int differ = 0;
            for (size_t i = 0; i < count; ++i) {
                if (other.forward({reference.tokens[i]}) != graph_logits[i]) ++differ;
            }
            passed = differ == 0;
            if (!passed) ++failures;
            std::printf("%s  same logits as %s: %d of %zu positions differ\n", passed ? "PASS" : "FAIL", other_dir.c_str(), differ, count);
        }

        std::printf("\n%d check(s) failed\n", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Error: %s\n", error.what());
        return 1;
    }
}
