#include "config.h"

#include <cmath>
#include <cstdio>

#include "gguf.h"

namespace maple {
namespace {

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool get_u32_req(const GgufFile& g, const char* key, int* out, std::string* err) {
    uint32_t v = 0;
    if (!g.get_u32(key, &v)) {
        return fail(err, std::string("missing or invalid metadata key '") + key + "'");
    }
    *out = static_cast<int>(v);
    return true;
}

bool get_f32_req(const GgufFile& g, const char* key, float* out, std::string* err) {
    if (!g.get_f32(key, out)) {
        return fail(err, std::string("missing or invalid metadata key '") + key + "'");
    }
    return true;
}

} // namespace

bool ModelConfig::load(const std::string& gguf_path, ModelConfig* out, std::string* err) {
    if (!out) return fail(err, "ModelConfig::load: null output");
    std::string gerr;
    std::unique_ptr<GgufFile> g = GgufFile::open(gguf_path, &gerr);
    if (!g) return fail(err, gerr);

    std::string arch;
    if (!g->get_string("general.architecture", &arch)) {
        return fail(err, "missing general.architecture in GGUF");
    }
    if (arch != "maple") {
        return fail(err, "unexpected architecture '" + arch + "' (expected 'maple')");
    }

    ModelConfig cfg;
    if (!get_u32_req(*g, "maple.block_count", &cfg.n_layer, err)) return false;
    if (!get_u32_req(*g, "maple.embedding_length", &cfg.n_embd, err)) return false;
    if (!get_u32_req(*g, "maple.attention.head_count", &cfg.n_head, err)) return false;
    if (!get_u32_req(*g, "maple.attention.head_count_kv", &cfg.n_head_kv, err)) return false;
    if (!get_u32_req(*g, "maple.attention.key_length", &cfg.head_dim, err)) return false;
    if (!get_u32_req(*g, "maple.expert_feed_forward_length", &cfg.n_ff_exp, err)) return false;
    if (!get_u32_req(*g, "maple.expert_count", &cfg.n_expert, err)) return false;
    if (!get_u32_req(*g, "maple.expert_used_count", &cfg.n_expert_used, err)) return false;
    if (!get_u32_req(*g, "maple.vocab_size", &cfg.n_vocab, err)) return false;
    if (!get_u32_req(*g, "maple.rope.dimension_count", &cfg.rope_n_rot, err)) return false;
    if (!get_u32_req(*g, "maple.attention.sliding_window", &cfg.sliding_window, err)) return false;
    if (!get_f32_req(*g, "maple.rope.freq_base", &cfg.rope_theta, err)) return false;
    if (!get_f32_req(*g, "maple.attention.layer_norm_rms_epsilon", &cfg.rms_eps, err)) return false;

    bool norm_topk = true;
    if (g->get_bool("maple.expert_weights_norm", &norm_topk)) {
        cfg.norm_topk_prob = norm_topk;
    }

    std::vector<uint8_t> pattern;
    if (!g->get_bool_array("maple.attention.sliding_window_pattern", &pattern)) {
        return fail(err, "missing or invalid maple.attention.sliding_window_pattern");
    }
    std::vector<float> clamps;
    if (!g->get_f32_array("maple.swiglu_clamp_exp", &clamps)) {
        return fail(err, "missing or invalid maple.swiglu_clamp_exp");
    }
    if (cfg.n_layer <= 0) return fail(err, "invalid block_count");
    if (static_cast<int>(pattern.size()) != cfg.n_layer) {
        return fail(err, "sliding_window_pattern length does not match block_count");
    }
    if (static_cast<int>(clamps.size()) != cfg.n_layer) {
        return fail(err, "swiglu_clamp_exp length does not match block_count");
    }
    cfg.layers.resize(static_cast<size_t>(cfg.n_layer));
    for (int i = 0; i < cfg.n_layer; ++i) {
        cfg.layers[static_cast<size_t>(i)].sliding = (pattern[static_cast<size_t>(i)] != 0);
        cfg.layers[static_cast<size_t>(i)].swiglu_clamp = clamps[static_cast<size_t>(i)];
    }

    uint32_t id = 0;
    if (g->get_u32("tokenizer.ggml.bos_token_id", &id)) cfg.bos_id = static_cast<int>(id);
    if (g->get_u32("tokenizer.ggml.eos_token_id", &id)) cfg.eos_id = static_cast<int>(id);
    bool add_bos = false;
    if (g->get_bool("tokenizer.ggml.add_bos_token", &add_bos)) cfg.add_bos_token = add_bos;

    if (cfg.head_dim > 0) {
        cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    }
    cfg.max_context = kDefaultMaxCtx;

    if (!cfg.validate(err)) return false;
    *out = std::move(cfg);
    return true;
}

bool ModelConfig::validate(std::string* err) const {
    auto bad = [&](const std::string& msg) {
        if (err) *err = "ModelConfig validation failed: " + msg;
        return false;
    };

    if (n_layer != kNumLayers) return bad("n_layer=" + std::to_string(n_layer) + " (expected 24)");
    if (n_embd != kHiddenSize) return bad("n_embd=" + std::to_string(n_embd) + " (expected 2048)");
    if (n_head != kNumHeads) return bad("n_head=" + std::to_string(n_head) + " (expected 16)");
    if (n_head_kv != kNumKvHeads) return bad("n_head_kv=" + std::to_string(n_head_kv) + " (expected 4)");
    if (head_dim != kHeadDim) return bad("head_dim=" + std::to_string(head_dim) + " (expected 128)");
    if (n_ff_exp != kExpertFfn) return bad("n_ff_exp=" + std::to_string(n_ff_exp) + " (expected 512)");
    if (n_expert != kNumExperts) return bad("n_expert=" + std::to_string(n_expert) + " (expected 256)");
    if (n_expert_used < 1 || n_expert_used > 16) {
        return bad("n_expert_used=" + std::to_string(n_expert_used) + " outside [1, 16]");
    }
    if (n_vocab <= 0 || (n_vocab % 128) != 0) {
        return bad("n_vocab=" + std::to_string(n_vocab) +
                   " (expected a positive multiple of 128, e.g. 96000 or 151936)");
    }
    if (rope_n_rot != kRopeRotDims) return bad("rope_n_rot=" + std::to_string(rope_n_rot) + " (expected 64)");
    if (sliding_window != kSlidingWindow) {
        return bad("sliding_window=" + std::to_string(sliding_window) + " (expected 512)");
    }
    if (!std::isfinite(rope_theta) || std::fabs(rope_theta - 10000.0f) > 1e-3f) {
        return bad("rope_theta=" + std::to_string(rope_theta) + " (expected 10000)");
    }
    if (!std::isfinite(rms_eps) || rms_eps <= 0.0f ||
        std::fabs(rms_eps - 1e-6f) > 1e-8f) {
        return bad("rms_eps=" + std::to_string(rms_eps) + " (expected 1e-6)");
    }
    if (!std::isfinite(attn_scale) || attn_scale <= 0.0f) return bad("invalid attn_scale");
    if (!norm_topk_prob) return bad("norm_topk_prob must be true");
    if (max_context <= 0 || max_context > kDefaultMaxCtx) {
        return bad("max_context=" + std::to_string(max_context) + " outside [1, 65536]");
    }
    if (loop_layers.size() > 8) {
        return bad("loop_layers has " + std::to_string(loop_layers.size()) +
                   " entries (expected at most 8)");
    }
    for (size_t i = 0; i < loop_layers.size(); ++i) {
        const int l = loop_layers[i];
        if (l < 0 || l >= n_layer) {
            return bad("loop_layers entry " + std::to_string(l) + " must be in [0, " +
                       std::to_string(n_layer) + ")");
        }
        if (i > 0 && l <= loop_layers[i - 1]) {
            return bad("loop_layers must be sorted and unique");
        }
    }
    if (static_cast<int>(layers.size()) != n_layer) {
        return bad("layers.size()=" + std::to_string(layers.size()) + " does not match n_layer");
    }
    for (int i = 0; i < n_layer; ++i) {
        const LayerConfig& lc = layers[static_cast<size_t>(i)];
        // Full-attention layers are exactly 3,7,11,15,19,23 (i % 4 == 3).
        const bool expect_sliding = ((i % 4) != 3);
        if (lc.sliding != expect_sliding) {
            return bad("layer " + std::to_string(i) + " sliding=" + (lc.sliding ? "true" : "false") +
                       " does not match the expected {3,7,11,15,19,23} full-attention pattern");
        }
        if (!std::isfinite(lc.swiglu_clamp) || lc.swiglu_clamp <= 0.0f ||
            std::fabs(lc.swiglu_clamp - 7.0f) > 1e-3f) {
            return bad("layer " + std::to_string(i) + " has unsupported swiglu_clamp " +
                       std::to_string(lc.swiglu_clamp) + " (expected 7.0)");
        }
    }
    return true;
}

} // namespace maple
