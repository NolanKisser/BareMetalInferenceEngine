#ifndef MEMORY_ALLOCATOR_H
#define MEMORY_ALLOCATOR_H

#include "cuda_utils.h"
#include "weights.h"
#include <vector>
#include <memory>
#include <unordered_map>
#include <string>

class MemoryAllocator {
public:
    MemoryAllocator();
    ~MemoryAllocator();

    // Map host tensors to device memory
    void allocate_and_copy_weights(const std::vector<std::shared_ptr<Tensor>>& host_tensors);

    // Retrieve device pointer by tensor name
    void* get_device_tensor(const std::string& name) const;

    // Size in bytes of a device tensor, or 0 if there is none with that name
    size_t get_tensor_bytes(const std::string& name) const;

    // Element type of a device tensor. Throws std::out_of_range if there is none with that name.
    DType get_tensor_dtype(const std::string& name) const;

private:
    // Store device buffers mapped by tensor name
    std::unordered_map<std::string, std::shared_ptr<DeviceBuffer<char>>> device_weights_;
    std::unordered_map<std::string, DType> dtypes_;
};

#endif // MEMORY_ALLOCATOR_H
