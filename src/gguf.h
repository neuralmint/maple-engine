#pragma once
#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace maple {

class GgufFile {
public:
    struct Tensor {
        std::string name;
        uint32_t type = 0;          // ggml_type id as stored (34 = TQ1_0 in this fork, 12 = Q4_K, 1 = F16, 0 = F32)
        uint32_t n_dims = 0;
        int64_t  ne[4] = {1, 1, 1, 1};
        uint64_t offset = 0;        // relative to data_start()
        uint64_t nbytes = 0;
    };

    ~GgufFile();
    GgufFile(GgufFile&&) noexcept;
    GgufFile& operator=(GgufFile&&) noexcept;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    // Opens and mmaps the file read-only, validates magic/version, parses all
    // metadata and tensor infos; computes data_start() aligned to general.alignment.
    static std::unique_ptr<GgufFile> open(const std::string& path, std::string* err);

    const std::string& path() const;
    const uint8_t* map() const;                 // whole mapping
    size_t size() const;
    uint64_t data_start() const;
    const Tensor* find(const char* name) const; // nullptr if absent
    const std::vector<Tensor>& tensors() const;
    const uint8_t* tensor_data(const Tensor& t) const; // map() + data_start() + t.offset

    // Metadata accessors. Return false if the key is absent or the stored type
    // cannot be represented. Arrays accept scalar-element arrays (for
    // get_bool_array: GGUF BOOL, UINT8, INT8, UINT32, INT32).
    bool get_u32(const char* key, uint32_t* out) const;
    bool get_i32(const char* key, int32_t* out) const;
    bool get_f32(const char* key, float* out) const;
    bool get_bool(const char* key, bool* out) const;
    bool get_string(const char* key, std::string* out) const;
    bool get_u32_array(const char* key, std::vector<uint32_t>* out) const;
    bool get_f32_array(const char* key, std::vector<float>* out) const;
    bool get_bool_array(const char* key, std::vector<uint8_t>* out) const; // 0/1 per element
    bool get_string_array(const char* key, std::vector<std::string>* out) const;

private:
    GgufFile();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maple
