#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "config.h"

namespace maple {

struct KvCachePlan {
    int full_slots = 65536;
    int sliding_slots = 1024;
    int slot_bytes = kKvSlotBytes;       // 576 (K: 288, V: 288)
    uint64_t full_layer_bytes = 0;       // 65536 * 576 = 36 MiB
    uint64_t sliding_layer_bytes = 0;    // 1024 * 576 = 0.5625 MiB
    uint64_t full_bytes = 0;             // 6 layers
    uint64_t sliding_bytes = 0;          // 18 layers
    uint64_t total_bytes = 0;            // 226.125 MiB for this model
};

KvCachePlan plan_kv_cache(const ModelConfig& cfg);

struct KvLayerView {
    void* k = nullptr;   // [n_slots][4 heads][4 blocks] block_q4_0, slot stride 288 B
    void* v = nullptr;   // same layout
    int   n_slots = 0;   // 65536 (full) or 1024 (sliding ring)
    int   layer = 0;
    bool  sliding = false;
};

class HybridKvCache {
public:
    static HybridKvCache* create(const ModelConfig& cfg, std::string* err); // cudaMemset(0) both arenas
    ~HybridKvCache();
    KvLayerView layer(int l) const;       // 0 <= l < n_layer
    const KvCachePlan& plan() const;
private:
    HybridKvCache();
    struct Impl;
    Impl* impl_;
};

// Runtime n_kv passed to FA for `n_positions` keys written so far:
// ceil256(n_positions) clamped to [256, n_slots] (n_slots = 1024 sliding / 65536 full).
int kv_runtime_len(int n_positions, bool sliding);

} // namespace maple
