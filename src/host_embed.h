#pragma once
#include <cstdint>
#include <string>
#include "config.h"
#include "gguf.h"

namespace maple {

class HostEmbedding {
public:
    // Locates blk-independent token_embd.weight in the mmap; validates F16,
    // ne = {2048, 151936}; stores base pointer and strides.
    static bool create(const GgufFile& gguf, const ModelConfig& cfg, HostEmbedding* out, std::string* err);

    const uint16_t* row_f16(TokenId id) const;  // id in [0, n_vocab)
    // Converts n rows F16 -> F32 into dst_host (row-major [n][2048], 8 KiB/row).
    // dst_host is host memory (the caller's pinned staging buffer).
    void gather_f32(const TokenId* ids, int n_tokens, float* dst_host) const;

    uint64_t bytes() const;  // visible host mapping bytes of the embedding table (593.5 MiB)
private:
    const uint16_t* base_ = nullptr;
    int n_vocab_ = 0;
    int n_embd_ = 0;
};

} // namespace maple
