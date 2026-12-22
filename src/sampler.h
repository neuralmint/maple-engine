#pragma once
#include <cstdint>
#include "config.h"

namespace maple {

struct SamplerOptions {
    float    temperature = 0.0f;   // 0 => greedy (argmax, ties lowest id)
    int      top_k = 0;            // 0 => disabled
    float    top_p = 1.0f;
    float    min_p = 0.0f;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    float    repeat_penalty = 1.0f;    // > 1.0f penalizes tokens in the recent window
    int      repeat_last_n = 64;       // lookback window for repetition penalties
    float    presence_penalty = 0.0f;  // OpenAI-style presence penalty
    float    frequency_penalty = 0.0f; // OpenAI-style frequency penalty
};

class Sampler {
public:
    static TokenId argmax(const float* logits, int n_vocab);
    // Operates on the F32 host logits buffer; updates *rng_state (xorshift64*).
    // Backward-compatible entry point: no token history, so no repetition penalties.
    static TokenId sample(const float* logits, int n_vocab, const SamplerOptions& opt, uint64_t* rng_state);
    // Applies repeat/presence/frequency penalties over the last `repeat_last_n`
    // entries of `recent_tokens` (when provided) before sampling.
    static TokenId sample(const float* logits, int n_vocab, const SamplerOptions& opt,
                          uint64_t* rng_state, const TokenId* recent_tokens, int n_recent);
};

} // namespace maple
