#include "workspace.h"

#include <cstdio>

namespace maple {
namespace {

constexpr uint64_t kAlign = 256;

uint64_t align256(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

int effective_max_ctx(const ModelConfig& cfg) {
    int mc = kDefaultMaxCtx;
    if (cfg.max_context > 0 && cfg.max_context <= kDefaultMaxCtx) mc = cfg.max_context;
    // FA requires n_kv to be a multiple of 256; the mask is indexed with row
    // stride n_kv, so size the mask columns to ceil256(max_context). For the
    // default 65536 this is exact.
    return ((mc + 255) / 256) * 256;
}

// Sub-buffer sizes, in the exact order they are laid out in the arena.
struct ScratchSizes {
    uint64_t hidden_a;
    uint64_t hidden_b;
    uint64_t x_norm;
    uint64_t qkv;
    uint64_t q_f32;
    uint64_t fa_region;
    uint64_t x_q8;
    uint64_t moe_act;
    uint64_t expert_out;
    uint64_t logits;
    uint64_t moe_meta;
    uint64_t mask_full;
    uint64_t mask_sliding;
};

ScratchSizes scratch_sizes(const ModelConfig& cfg) {
    ScratchSizes s{};
    s.hidden_a = static_cast<uint64_t>(kMaxPrefillChunk) * kHiddenSize * sizeof(float);
    s.hidden_b = s.hidden_a;
    s.x_norm = static_cast<uint64_t>(kMaxPrefillChunk) * kHiddenSize * sizeof(float);
    s.qkv = static_cast<uint64_t>(kMaxPrefillChunk) * (kHiddenSize + 2 * kNumKvHeads * kHeadDim) * sizeof(float);
    s.q_f32 = static_cast<uint64_t>(kMaxPrefillChunk) * kNumHeads * kHeadDim * sizeof(float);
    s.fa_region = kFaRegionBytes;
    s.x_q8 = static_cast<uint64_t>(kMaxPrefillChunk) * kActGroups2048 * sizeof(ActQ8);
    const int top_k = cfg.n_expert_used > 0 ? cfg.n_expert_used : kNumExpertsUsed;
    const uint64_t max_assign = static_cast<uint64_t>(kMaxPrefillChunk) *
                                static_cast<uint64_t>(top_k);
    s.moe_act = max_assign * kActGroups512 * sizeof(ActQ8);
    s.expert_out = max_assign * kHiddenSize * sizeof(float);
    s.logits = static_cast<uint64_t>(cfg.n_vocab > 0 ? cfg.n_vocab : kVocabSize) * sizeof(float);
    s.moe_meta = sizeof(MoEMeta);
    s.mask_full = static_cast<uint64_t>(kMaxPrefillChunk) * effective_max_ctx(cfg) * sizeof(uint16_t);
    s.mask_sliding = static_cast<uint64_t>(kMaxPrefillChunk) * kSlidingRing * sizeof(uint16_t);
    return s;
}

} // namespace

uint64_t Workspace::compute_bytes(const ModelConfig& cfg) {
    ScratchSizes s = scratch_sizes(cfg);
    const uint64_t sizes[] = {
        s.hidden_a, s.hidden_b, s.x_norm, s.qkv, s.q_f32, s.fa_region,
        s.x_q8, s.moe_act, s.expert_out, s.logits, s.moe_meta,
        s.mask_full, s.mask_sliding,
    };
    uint64_t total = 0;
    for (uint64_t sz : sizes) total += align256(sz);
    return total;
}

bool Workspace::create(const ModelConfig& cfg, Workspace* out, std::string* err) {
    if (!out) {
        if (err) *err = "Workspace::create: null output";
        return false;
    }
    const uint64_t total = compute_bytes(cfg);
    void* arena = nullptr;
    cudaError_t e = cudaMalloc(&arena, static_cast<size_t>(total));
    if (e != cudaSuccess) {
        if (err) *err = std::string("cudaMalloc(scratch arena) failed: ") + cudaGetErrorString(e);
        return false;
    }
    e = cudaMemset(arena, 0, static_cast<size_t>(total));
    if (e != cudaSuccess) {
        cudaFree(arena);
        if (err) *err = std::string("cudaMemset(scratch arena) failed: ") + cudaGetErrorString(e);
        return false;
    }

    uint8_t* base = static_cast<uint8_t*>(arena);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> uint8_t* {
        uint8_t* p = base + off;
        off += align256(bytes);
        return p;
    };
    ScratchSizes s = scratch_sizes(cfg);

    Workspace ws;
    ws.hidden_a = reinterpret_cast<float*>(take(s.hidden_a));
    ws.hidden_b = reinterpret_cast<float*>(take(s.hidden_b));
    ws.x_norm = reinterpret_cast<float*>(take(s.x_norm));
    ws.qkv = reinterpret_cast<float*>(take(s.qkv));
    ws.q_f32 = reinterpret_cast<float*>(take(s.q_f32));
    uint8_t* fa_region = take(s.fa_region);
    ws.fa_region_bytes = static_cast<size_t>(kFaRegionBytes);
    ws.attn_out = reinterpret_cast<float*>(fa_region);
    ws.fa_extra = fa_region + 4ull * 1024 * 1024; // max-case F16 K start (T=512)
    ws.x_q8 = reinterpret_cast<ActQ8*>(take(s.x_q8));
    ws.moe_act = reinterpret_cast<ActQ8*>(take(s.moe_act));
    ws.expert_out = reinterpret_cast<float*>(take(s.expert_out));
    ws.logits = reinterpret_cast<float*>(take(s.logits));
    ws.moe_meta = reinterpret_cast<MoEMeta*>(take(s.moe_meta));
    ws.mask_full = reinterpret_cast<uint16_t*>(take(s.mask_full));
    ws.mask_sliding = reinterpret_cast<uint16_t*>(take(s.mask_sliding));

    *out = ws;
    return true;
}

void Workspace::destroy() {
    if (hidden_a) {
        cudaFree(hidden_a);
    }
    hidden_a = nullptr;
    hidden_b = nullptr;
    x_norm = nullptr;
    qkv = nullptr;
    q_f32 = nullptr;
    attn_out = nullptr;
    fa_extra = nullptr;
    fa_region_bytes = 0;
    x_q8 = nullptr;
    moe_act = nullptr;
    expert_out = nullptr;
    logits = nullptr;
    moe_meta = nullptr;
    mask_full = nullptr;
    mask_sliding = nullptr;
}

MemoryPlan plan_memory(const ModelConfig& cfg, RouterFormat fmt, bool output_is_tq1) {
    MemoryPlan p;
    WeightPlan wp = plan_weights(cfg, fmt, output_is_tq1);
    KvCachePlan kp = plan_kv_cache(cfg);
    p.weights_bytes = wp.total_bytes;
    p.kv_bytes = kp.total_bytes;
    p.scratch_alloc_bytes = Workspace::compute_bytes(cfg);
    p.fa_pool_reserve_bytes = kFaPoolReserveBytes;
    p.state_bytes = kHostStateReserveBytes;
    p.total_bytes = p.weights_bytes + p.kv_bytes + p.scratch_alloc_bytes +
                    p.fa_pool_reserve_bytes + p.state_bytes;
    return p;
}

} // namespace maple
