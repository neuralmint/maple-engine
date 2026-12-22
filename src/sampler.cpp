#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace maple {
namespace {

uint64_t xorshift64star(uint64_t* state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ull;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ull;
}

double uniform01(uint64_t* state) {
    return static_cast<double>(xorshift64star(state) >> 11) * (1.0 / 9007199254740992.0);
}

struct Cand {
    float logit;
    int id;
};

struct PenEntry {
    int id;
    int count;
    float adj;
};

constexpr int kMaxStackPen = 256;

struct SamplerWorkspace {
    std::vector<Cand> cands;
    std::vector<double> probs;
    std::vector<uint32_t> pen_stamp;
    uint32_t pen_gen = 0;
};

thread_local SamplerWorkspace g_ws;

inline bool cand_better(const Cand& a, const Cand& b) {
    if (a.logit != b.logit) return a.logit > b.logit;
    return a.id < b.id;
}

// Exact greedy argmax over effective (post-penalty) logits. NaN values are skipped
// and ties keep the lowest id, matching the original `argmax(eff, n_vocab)`.
TokenId argmax_effective(const float* logits, int n_vocab, const PenEntry* pen, int n_pen,
                         const uint32_t* stamp, uint32_t gen) {
    int best_id = 0;
    float best = -std::numeric_limits<float>::infinity();
    if (n_pen == 0) {
        for (int i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            // NaN fails `v > best`, matching the original isnan-skip behavior.
            if (v > best) { // strict: ties keep the lowest id
                best = v;
                best_id = i;
            }
        }
        return best_id;
    }
    for (int i = 0; i < n_vocab; ++i) {
        if (stamp[i] == gen) continue;
        const float v = logits[i];
        if (v > best) {
            best = v;
            best_id = i;
        }
    }
    for (int j = 0; j < n_pen; ++j) {
        const float v = pen[j].adj;
        if (std::isnan(v)) continue;
        const int id = pen[j].id;
        if (v > best || (v == best && id < best_id)) {
            best = v;
            best_id = id;
        }
    }
    return best_id;
}

} // namespace

TokenId Sampler::argmax(const float* logits, int n_vocab) {
    if (!logits || n_vocab <= 0) return 0;
    int best_id = 0;
    float best = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        // NaN naturally fails `v > best`; strict comparison keeps the lowest id on ties.
        if (v > best) {
            best = v;
            best_id = i;
        }
    }
    return best_id;
}

TokenId Sampler::sample(const float* logits, int n_vocab, const SamplerOptions& opt, uint64_t* rng_state) {
    return sample(logits, n_vocab, opt, rng_state, nullptr, 0);
}

TokenId Sampler::sample(const float* logits, int n_vocab, const SamplerOptions& opt, uint64_t* rng_state,
                        const TokenId* recent_tokens, int n_recent) {
    if (!logits || n_vocab <= 0) return 0;

    const float repeat_penalty =
        (std::isfinite(opt.repeat_penalty) && opt.repeat_penalty > 0.0f) ? opt.repeat_penalty : 1.0f;
    const float presence_penalty =
        std::isfinite(opt.presence_penalty) ? opt.presence_penalty : 0.0f;
    const float frequency_penalty =
        std::isfinite(opt.frequency_penalty) ? opt.frequency_penalty : 0.0f;
    const bool have_history = recent_tokens && n_recent > 0 && opt.repeat_last_n > 0;
    const bool penalty_active =
        have_history && (repeat_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f);

    // Build the <= window unique (id, count) pairs and their exact adjusted logits
    // without copying the n_vocab logits buffer.
    PenEntry pen_stack[kMaxStackPen];
    std::vector<PenEntry> pen_heap;
    PenEntry* pen = pen_stack;
    int n_pen = 0;
    if (penalty_active) {
        const int window = std::min(opt.repeat_last_n, n_recent);
        const int start = n_recent - window;
        if (window > kMaxStackPen) {
            pen_heap.resize(static_cast<size_t>(window));
            pen = pen_heap.data();
        }
        for (int i = start; i < n_recent; ++i) {
            const TokenId id = recent_tokens[i];
            if (id < 0 || id >= n_vocab) continue;
            bool found = false;
            for (int j = 0; j < n_pen; ++j) {
                if (pen[j].id == id) {
                    ++pen[j].count;
                    found = true;
                    break;
                }
            }
            if (!found) {
                pen[n_pen].id = id;
                pen[n_pen].count = 1;
                ++n_pen;
            }
        }
        // Compute adjusted logits in place, dropping entries whose raw logit is NaN
        // (the original left those logits as NaN, which every downstream path ignores).
        int n_valid = 0;
        for (int j = 0; j < n_pen; ++j) {
            const int id = pen[j].id;
            const int count = pen[j].count;
            float v = logits[static_cast<size_t>(id)];
            if (std::isnan(v)) continue;
            if (repeat_penalty != 1.0f) {
                // llama.cpp repetition penalty rule.
                if (v > 0.0f) {
                    v /= repeat_penalty;
                } else {
                    v *= repeat_penalty;
                }
            }
            // OpenAI presence / frequency penalty rule.
            v -= static_cast<float>(count) * frequency_penalty;
            if (count > 0) v -= presence_penalty;
            pen[n_valid].id = id;
            pen[n_valid].count = count;
            pen[n_valid].adj = v;
            ++n_valid;
        }
        n_pen = n_valid;
    }

    const bool has_pen = penalty_active && n_pen > 0;
    uint32_t gen = 0;
    uint32_t* stamp = nullptr;
    if (has_pen) {
        SamplerWorkspace& ws = g_ws;
        if (static_cast<int>(ws.pen_stamp.size()) < n_vocab) {
            ws.pen_stamp.assign(static_cast<size_t>(n_vocab), 0);
        }
        gen = ++ws.pen_gen;
        if (gen == 0) {
            std::fill(ws.pen_stamp.begin(), ws.pen_stamp.end(), 0);
            gen = ++ws.pen_gen;
        }
        stamp = ws.pen_stamp.data();
        for (int j = 0; j < n_pen; ++j) {
            stamp[pen[j].id] = gen;
        }
    }

    bool need_argmax = false;
    if (!(opt.temperature > 0.0f)) {
        need_argmax = true;
    } else if (!rng_state) {
        need_argmax = true;
    }
    if (need_argmax) {
        return argmax_effective(logits, n_vocab, pen, has_pen ? n_pen : 0,
                                has_pen ? stamp : nullptr, gen);
    }

    const float inv_temp = 1.0f / opt.temperature;
    const int top_k = opt.top_k;
    const float min_p = std::max(0.0f, opt.min_p);
    const float top_p = opt.top_p;
    const bool simple = (top_k <= 0 || top_k >= n_vocab) && top_p >= 1.0f && min_p <= 0.0f;

    SamplerWorkspace& ws = g_ws;

    // Exact max_logit: one tight pass over raw logits, plus a rare exact fallback only
    // when the raw maximum happens to sit on a penalized id.
    auto compute_max_logit = [&]() -> float {
        float max_logit = -std::numeric_limits<float>::infinity();
        if (!has_pen) {
            for (int i = 0; i < n_vocab; ++i) {
                const float v = logits[i];
                if (v > max_logit) max_logit = v;
            }
            return max_logit;
        }
        float raw_max = -std::numeric_limits<float>::infinity();
        int raw_best = -1;
        for (int i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            if (v > raw_max) {
                raw_max = v;
                raw_best = i;
            }
        }
        float pen_max = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < n_pen; ++j) {
            const float v = pen[j].adj;
            if (!std::isnan(v) && v > pen_max) pen_max = v;
        }
        if (raw_best >= 0 && stamp[raw_best] == gen) {
            const float inf = std::numeric_limits<float>::infinity();
            float nonpen_max = -inf;
            for (int i = 0; i < n_vocab; ++i) {
                if (stamp[i] == gen) continue;
                const float v = logits[i];
                if (v > nonpen_max) nonpen_max = v;
            }
            return (nonpen_max > pen_max) ? nonpen_max : pen_max;
        }
        return (raw_max > pen_max) ? raw_max : pen_max;
    };

    if (simple) {
        const float max_logit = compute_max_logit();
        if (!std::isfinite(max_logit)) return 0;
        ws.probs.resize(static_cast<size_t>(n_vocab));
        double* probs = ws.probs.data();
        for (int i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            double p = 0.0;
            if (!std::isnan(v) && v > -std::numeric_limits<float>::infinity()) {
                p = std::exp(static_cast<double>(v - max_logit) * inv_temp);
            }
            probs[static_cast<size_t>(i)] = p;
        }
        if (has_pen) {
            for (int j = 0; j < n_pen; ++j) {
                const int id = pen[j].id;
                const float v = pen[j].adj;
                double p = 0.0;
                if (!std::isnan(v) && v > -std::numeric_limits<float>::infinity()) {
                    p = std::exp(static_cast<double>(v - max_logit) * inv_temp);
                }
                probs[static_cast<size_t>(id)] = p;
            }
        }
        double total = 0.0;
        for (int i = 0; i < n_vocab; ++i) total += probs[static_cast<size_t>(i)];
        if (!(total > 0.0)) {
            return argmax_effective(logits, n_vocab, pen, has_pen ? n_pen : 0,
                                    has_pen ? stamp : nullptr, gen);
        }
        const double target = uniform01(rng_state) * total;
        double cum = 0.0;
        for (int i = 0; i < n_vocab; ++i) {
            cum += probs[static_cast<size_t>(i)];
            if (target < cum) return i;
        }
        return n_vocab - 1;
    }

    // General path: top-k / top-p / min-p.
    std::vector<Cand>& cands = ws.cands;
    cands.clear();
    float max_logit;
    float min_logit;

    if (top_k > 0 && top_k < n_vocab) {
        // Single pass: maintain a bounded heap of the raw top (top_k + penalized count)
        // candidates while also yielding the exact post-penalty max logit.
        int cap = top_k;
        if (has_pen) {
            const long long sum = static_cast<long long>(top_k) + n_pen;
            cap = (sum >= n_vocab) ? n_vocab : static_cast<int>(sum);
        }
        if (static_cast<int>(cands.capacity()) < 256) cands.reserve(256);
        int i = 0;
        for (; i < n_vocab && static_cast<int>(cands.size()) < cap; ++i) {
            const float v = logits[i];
            if (v == v) cands.push_back(Cand{v, i}); // skip NaN, keep -inf
        }
        if (!cands.empty()) {
            std::make_heap(cands.begin(), cands.end(), cand_better);
            float cut = cands.front().logit; // root is the worst kept candidate
            // Scanning in ascending id order means a later equal logit is never better
            // than the current root, so a strict `v > cut` check is exact.
            for (; i < n_vocab; ++i) {
                const float v = logits[i];
                if (v > cut) {
                    std::pop_heap(cands.begin(), cands.end(), cand_better);
                    cands.back() = Cand{v, i};
                    std::push_heap(cands.begin(), cands.end(), cand_better);
                    cut = cands.front().logit;
                }
            }
        }
        if (has_pen) {
            size_t w = 0;
            for (size_t k = 0; k < cands.size(); ++k) {
                if (stamp[cands[k].id] == gen) continue;
                cands[w++] = cands[k];
            }
            cands.resize(w);
        }
        // The best non-penalized raw logit is guaranteed to be among the top
        // (top_k + n_pen) raw candidates, so the heap alone determines max_logit.
        max_logit = -std::numeric_limits<float>::infinity();
        for (const Cand& c : cands) {
            if (c.logit > max_logit) max_logit = c.logit;
        }
        if (has_pen) {
            for (int j = 0; j < n_pen; ++j) {
                const float v = pen[j].adj;
                if (!std::isnan(v) && v > max_logit) max_logit = v;
            }
        }
        if (!std::isfinite(max_logit)) return 0;
        min_logit = (min_p > 0.0f && min_p < 1.0f)
                        ? (max_logit + std::log(min_p) / inv_temp)
                        : -std::numeric_limits<float>::infinity();
        size_t w = 0;
        for (size_t k = 0; k < cands.size(); ++k) {
            if (cands[k].logit >= min_logit) cands[w++] = cands[k];
        }
        cands.resize(w);
        if (has_pen) {
            for (int j = 0; j < n_pen; ++j) {
                const float a = pen[j].adj;
                if (a >= min_logit) cands.push_back(Cand{a, pen[j].id});
            }
        }
    } else {
        max_logit = compute_max_logit();
        if (!std::isfinite(max_logit)) return 0;
        min_logit = (min_p > 0.0f && min_p < 1.0f)
                        ? (max_logit + std::log(min_p) / inv_temp)
                        : -std::numeric_limits<float>::infinity();
        if (static_cast<int>(cands.capacity()) < 256) cands.reserve(256);
        for (int i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            // `!(v >= min_logit)` skips NaN and values below the threshold (including
            // min_logit == -inf, where -inf itself is still kept, as in the original).
            if (!(v >= min_logit)) continue;
            cands.push_back(Cand{v, i});
        }
        if (has_pen) {
            size_t w = 0;
            for (size_t k = 0; k < cands.size(); ++k) {
                if (stamp[cands[k].id] == gen) continue;
                cands[w++] = cands[k];
            }
            cands.resize(w);
            for (int j = 0; j < n_pen; ++j) {
                const float a = pen[j].adj;
                if (a >= min_logit) cands.push_back(Cand{a, pen[j].id});
            }
        }
    }
    if (cands.empty()) {
        return argmax_effective(logits, n_vocab, pen, has_pen ? n_pen : 0,
                                has_pen ? stamp : nullptr, gen);
    }

    if (top_k > 0 && static_cast<int>(cands.size()) > top_k) {
        std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(), cand_better);
        cands.resize(static_cast<size_t>(top_k));
    }
    std::sort(cands.begin(), cands.end(), cand_better);

    ws.probs.resize(cands.size());
    double* probs = ws.probs.data();
    double total = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double p = std::exp(static_cast<double>(cands[i].logit - max_logit) * inv_temp);
        probs[i] = p;
        total += p;
    }
    if (!(total > 0.0)) {
        return argmax_effective(logits, n_vocab, pen, has_pen ? n_pen : 0,
                                has_pen ? stamp : nullptr, gen);
    }

    // Normalize and apply min-p relative to the maximum probability.
    double sum = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] /= total;
        if (probs[i] >= min_p * probs[0] && probs[i] > 0.0) sum += probs[i];
    }
    if (!(sum > 0.0)) return cands[0].id;

    // Apply top-p nucleus truncation.
    size_t keep = cands.size();
    if (top_p < 1.0f) {
        double cum = 0.0;
        const double thresh = static_cast<double>(std::max(0.0f, top_p));
        for (size_t i = 0; i < cands.size(); ++i) {
            if (!(probs[i] >= min_p * probs[0] && probs[i] > 0.0)) continue;
            cum += probs[i] / sum;
            if (cum >= thresh) {
                keep = i + 1;
                break;
            }
        }
    }

    // Draw over the kept, renormalized distribution.
    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        if (probs[i] >= min_p * probs[0] && probs[i] > 0.0) kept_sum += probs[i];
    }
    if (!(kept_sum > 0.0)) return cands[0].id;
    const double target = uniform01(rng_state) * kept_sum;
    double cum = 0.0;
    TokenId last = cands[0].id;
    for (size_t i = 0; i < keep; ++i) {
        if (!(probs[i] >= min_p * probs[0] && probs[i] > 0.0)) continue;
        last = cands[i].id;
        cum += probs[i];
        if (target < cum) return cands[i].id;
    }
    return last;
}

} // namespace maple
