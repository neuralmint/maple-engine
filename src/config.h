#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace maple {

using TokenId = int32_t;

constexpr int kNumLayers       = 24;
constexpr int kHiddenSize      = 2048;
constexpr int kNumHeads        = 16;
constexpr int kNumKvHeads      = 4;
constexpr int kHeadDim         = 128;
constexpr int kExpertFfn       = 512;
constexpr int kNumExperts      = 256;
constexpr int kNumExpertsUsed  = 8;
constexpr int kVocabSize       = 151936;
constexpr int kRopeRotDims     = 64;
constexpr int kSlidingWindow   = 512;
constexpr int kSlidingRing     = 1024;
constexpr int kKvHalfSlotBytes = 288;   // one K (or V) slot: 4 heads x 128 vals at 0.5625 B
constexpr int kKvSlotBytes     = 576;   // K + V per position per layer
constexpr int kDefaultMaxCtx   = 65536;
constexpr int kMaxPrefillChunk = 512;

struct LayerConfig {
    bool  sliding;         // true = sliding_attention (partial RoPE); false = full_attention (no RoPE)
    float swiglu_clamp;    // 7.0f
};

struct ModelConfig {
    int n_layer = 0;
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_ff_exp = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_vocab = 0;
    int rope_n_rot = 0;
    int sliding_window = 0;
    int max_context = kDefaultMaxCtx;   // set by EngineOptions before planning
    std::vector<int> loop_layers;       // sorted unique layers to re-run with extra KV layers (max 8)
    int bos_id = -1;
    int eos_id = -1;
    bool add_bos_token = false;
    bool norm_topk_prob = true;
    float rope_theta = 0.0f;
    float rms_eps = 1e-6f;
    float attn_scale = 0.08838834764831845f;
    std::vector<LayerConfig> layers;    // size == n_layer

    // Reads metadata (maple.*, general.*, tokenizer.ggml.* ids) from the GGUF.
    // Validates the fixed dimensions above, n_vocab (positive multiple of 128)
    // and the sliding pattern {3,7,11,15,19,23} = full; returns false with a
    // message otherwise.
    static bool load(const std::string& gguf_path, ModelConfig* out, std::string* err);
    bool validate(std::string* err) const;
};

} // namespace maple
