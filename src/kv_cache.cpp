#include "kv_cache.h"

#include <cstdio>
#include <vector>

namespace maple {
namespace {

bool layer_sliding(const ModelConfig& cfg, int l) {
    const int n_layer = cfg.n_layer > 0 ? cfg.n_layer : kNumLayers;
    const bool have_layers =
        cfg.n_layer > 0 && static_cast<int>(cfg.layers.size()) == cfg.n_layer;
    if (l >= n_layer) {
        // Virtual loop layer: same sliding flag as its source loop_layers[k].
        const size_t k = static_cast<size_t>(l - n_layer);
        int src = (k < cfg.loop_layers.size()) ? cfg.loop_layers[k] : l;
        if (src < 0 || src >= n_layer) src = l;
        if (have_layers && src >= 0 && src < n_layer) {
            return cfg.layers[static_cast<size_t>(src)].sliding;
        }
        return ((src % 4) != 3);
    }
    if (have_layers) return cfg.layers[static_cast<size_t>(l)].sliding;
    return ((l % 4) != 3);
}

int count_layers(const ModelConfig& cfg, bool sliding) {
    const int n_layers = kv_layer_count(cfg);
    int n = 0;
    for (int l = 0; l < n_layers; ++l) {
        if (layer_sliding(cfg, l) == sliding) ++n;
    }
    return n;
}

} // namespace

KvCachePlan plan_kv_cache(const ModelConfig& cfg) {
    KvCachePlan p;
    p.full_slots = 65536;
    p.sliding_slots = kSlidingRing;
    p.slot_bytes = kKvSlotBytes;
    p.full_layer_bytes = static_cast<uint64_t>(p.full_slots) * p.slot_bytes;
    p.sliding_layer_bytes = static_cast<uint64_t>(p.sliding_slots) * p.slot_bytes;
    p.full_bytes = p.full_layer_bytes * static_cast<uint64_t>(count_layers(cfg, false));
    p.sliding_bytes = p.sliding_layer_bytes * static_cast<uint64_t>(count_layers(cfg, true));
    p.total_bytes = p.full_bytes + p.sliding_bytes;
    return p;
}

int kv_runtime_len(int n_positions, bool sliding) {
    const int n_slots = sliding ? kSlidingRing : 65536;
    if (n_positions <= 0) return 256;
    int n = ((n_positions + 255) / 256) * 256;
    if (n < 256) n = 256;
    if (n > n_slots) n = n_slots;
    return n;
}

struct HybridKvCache::Impl {
    KvCachePlan plan;
    uint8_t* full_arena = nullptr;
    uint8_t* sliding_arena = nullptr;
    std::vector<KvLayerView> views;
};

HybridKvCache::HybridKvCache() : impl_(new Impl()) {}

HybridKvCache::~HybridKvCache() {
    if (!impl_) return;
    if (impl_->full_arena) {
        cudaFree(impl_->full_arena);
        impl_->full_arena = nullptr;
    }
    if (impl_->sliding_arena) {
        cudaFree(impl_->sliding_arena);
        impl_->sliding_arena = nullptr;
    }
    delete impl_;
    impl_ = nullptr;
}

HybridKvCache* HybridKvCache::create(const ModelConfig& cfg, std::string* err) {
    if (cfg.n_layer <= 0) {
        if (err) *err = "HybridKvCache::create: invalid n_layer";
        return nullptr;
    }
    HybridKvCache* cache = new HybridKvCache();
    Impl& im = *cache->impl_;
    im.plan = plan_kv_cache(cfg);

    if (im.plan.full_bytes > 0) {
        cudaError_t e = cudaMalloc(&im.full_arena, static_cast<size_t>(im.plan.full_bytes));
        if (e != cudaSuccess) {
            if (err) *err = std::string("cudaMalloc(full KV) failed: ") + cudaGetErrorString(e);
            delete cache;
            return nullptr;
        }
        e = cudaMemset(im.full_arena, 0, static_cast<size_t>(im.plan.full_bytes));
        if (e != cudaSuccess) {
            if (err) *err = std::string("cudaMemset(full KV) failed: ") + cudaGetErrorString(e);
            delete cache;
            return nullptr;
        }
    }
    if (im.plan.sliding_bytes > 0) {
        cudaError_t e = cudaMalloc(&im.sliding_arena, static_cast<size_t>(im.plan.sliding_bytes));
        if (e != cudaSuccess) {
            if (err) *err = std::string("cudaMalloc(sliding KV) failed: ") + cudaGetErrorString(e);
            delete cache;
            return nullptr;
        }
        e = cudaMemset(im.sliding_arena, 0, static_cast<size_t>(im.plan.sliding_bytes));
        if (e != cudaSuccess) {
            if (err) *err = std::string("cudaMemset(sliding KV) failed: ") + cudaGetErrorString(e);
            delete cache;
            return nullptr;
        }
    }

    const int n_kv_layers = kv_layer_count(cfg);
    im.views.resize(static_cast<size_t>(n_kv_layers));
    uint64_t full_off = 0;
    uint64_t slide_off = 0;
    for (int l = 0; l < n_kv_layers; ++l) {
        const bool sliding = layer_sliding(cfg, l);
        KvLayerView v;
        v.layer = l;
        v.sliding = sliding;
        if (sliding) {
            v.n_slots = im.plan.sliding_slots;
            v.k = im.sliding_arena + slide_off;
            v.v = im.sliding_arena + slide_off + static_cast<uint64_t>(v.n_slots) * kKvHalfSlotBytes;
            slide_off += im.plan.sliding_layer_bytes;
        } else {
            v.n_slots = im.plan.full_slots;
            v.k = im.full_arena + full_off;
            v.v = im.full_arena + full_off + static_cast<uint64_t>(v.n_slots) * kKvHalfSlotBytes;
            full_off += im.plan.full_layer_bytes;
        }
        im.views[static_cast<size_t>(l)] = v;
    }
    return cache;
}

KvLayerView HybridKvCache::layer(int l) const {
    if (!impl_ || l < 0 || l >= static_cast<int>(impl_->views.size())) return KvLayerView{};
    return impl_->views[static_cast<size_t>(l)];
}

const KvCachePlan& HybridKvCache::plan() const {
    return impl_->plan;
}

} // namespace maple
