#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "config.h"
#include "router.h"      // RouterFormat

namespace maple {

// Computes how many leading prompt tokens can be reused from the engine's KV
// cache without violating the sliding-window ring-buffer invariant.
//
// The 18 SWA layers keep the most recent kSlidingRing (1024) positions
// [M - 1024, M). Rewinding from M to a common-prefix length L is exact iff
// L > 0 and either nothing has wrapped yet (M <= 1024) or all 512 positions
// needed by future queries at pos >= L are still intact: (M - L) <= 512.
// When the cache is usable, at least one token is always prefilled so the
// final-token logits correspond to prompt.back().
//
// Returns 0 when the cache must be reset and the full prompt prefilled.
inline int prompt_cache_reuse_tokens(const std::vector<TokenId>& cached,
                                     const std::vector<TokenId>& prompt) {
    const int m = static_cast<int>(cached.size());
    const int n = static_cast<int>(prompt.size());
    if (m <= 0 || n <= 0) return 0;
    int l = 0;
    const int limit = std::min(m, n);
    while (l < limit &&
           cached[static_cast<size_t>(l)] == prompt[static_cast<size_t>(l)]) {
        ++l;
    }
    if (l <= 0) return 0;
    const bool swa_safe = (m <= kSlidingRing) || ((m - l) <= kSlidingWindow);
    if (!swa_safe) return 0;
    return (l == n) ? (n - 1) : l;
}

// Host-RAM KV snapshot cache parameters.
constexpr int kKvSnapshotSlots = 2;       // up to 2 LRU snapshots in CPU RAM
constexpr int kKvSnapshotMinTokens = 256; // only snapshot usefully long GPU states

// Returns the index of the snapshot that reuses strictly more prompt tokens
// than the current GPU cache (`gpu_reuse`), or -1 if none does. `reuse_out`
// receives the winning reuse count (== gpu_reuse when -1 is returned).
// `Snapshot` must expose `.tokens`, `.n_past`, and `.last_used`.
template <typename Snapshot>
inline int best_kv_snapshot_index(const Snapshot (&snaps)[kKvSnapshotSlots],
                                  const std::vector<TokenId>& prompt,
                                  int gpu_reuse, int* reuse_out) {
    int best = -1;
    int best_reuse = gpu_reuse;
    for (int i = 0; i < kKvSnapshotSlots; ++i) {
        if (snaps[i].n_past <= 0 || snaps[i].tokens.empty()) continue;
        const int r = prompt_cache_reuse_tokens(snaps[i].tokens, prompt);
        if (r > best_reuse) {
            best_reuse = r;
            best = i;
        }
    }
    if (reuse_out) *reuse_out = best_reuse;
    return best;
}

// Picks the snapshot slot to overwrite: a free slot first, otherwise the least
// recently used slot, never `protect_idx` (-1 to protect nothing).
template <typename Snapshot>
inline int pick_kv_snapshot_evict(const Snapshot (&snaps)[kKvSnapshotSlots], int protect_idx) {
    int best = -1;
    for (int i = 0; i < kKvSnapshotSlots; ++i) {
        if (i == protect_idx) continue;
        if (snaps[i].n_past <= 0 || snaps[i].tokens.empty()) return i;
        if (best < 0 || snaps[i].last_used < snaps[best].last_used) best = i;
    }
    return best;
}

// Returns the index of a snapshot holding exactly `tokens`, or -1.
template <typename Snapshot>
inline int find_identical_kv_snapshot(const Snapshot (&snaps)[kKvSnapshotSlots],
                                      const std::vector<TokenId>& tokens) {
    for (int i = 0; i < kKvSnapshotSlots; ++i) {
        if (snaps[i].n_past <= 0 || snaps[i].tokens.empty()) continue;
        if (snaps[i].tokens.size() == tokens.size() &&
            std::equal(snaps[i].tokens.begin(), snaps[i].tokens.end(), tokens.begin())) {
            return i;
        }
    }
    return -1;
}

struct EngineOptions {
    std::string  model_path;                 // GGUF file
    RouterFormat router_format = RouterFormat::FP32;
    int          max_context = kDefaultMaxCtx; // <= 65536; sizes KV, masks, and FA planning
    int          n_expert_used = 0;          // 0 = use GGUF n_expert_used; else override [1,16]
    std::vector<int> loop_layers;            // sorted unique layers to re-run with extra KV layers
    bool         debug_sync = false;         // synchronize + check after every launch
    bool         print_memory = false;       // print MemoryPlan to stderr
    bool         quiet = false;              // suppress snapshot stderr logs (TUI owns terminal)
};

struct MemoryReport {
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_alloc_bytes = 0;
    uint64_t fa_pool_reserve_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t total_bytes = 0;                // must match MemoryPlan::total_bytes
    uint64_t free_vram_at_init_bytes = 0;    // cudaMemGetInfo free before allocation
    uint64_t free_vram_after_init_bytes = 0; // cudaMemGetInfo free after all init
};

class Engine {
public:
    static std::unique_ptr<Engine> create(const EngineOptions& opt, std::string* err);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void reset();                            // n_past = 0; host KV snapshots are preserved
    int  n_past() const;
    const std::vector<TokenId>& cached_tokens() const;
    // Per-slot token counts of the host-RAM KV snapshot cache (0 = empty).
    std::vector<int> snapshot_lengths() const;

    // Runs the prompt tokens at positions [pos0, pos0 + n_tokens), internally
    // splitting into chunks of <= 512; requires pos0 == n_past() and
    // pos0 + n_tokens <= max_context. Head is evaluated only on the final token
    // of the final chunk; host_logits() then holds its F32 logits.
    bool prefill(const TokenId* tokens, int n_tokens, int pos0, std::string* err);

    // Prefills `prompt_tokens`, reusing the longest SWA-safe common prefix with
    // the engine's cached token history. `*cached_out` receives the number of
    // reused prompt tokens (0 after a full reset/prefill). If `logits_out` is
    // non-null, it receives the final-token F32 logits [n_vocab].
    bool prefill_cached(const std::vector<TokenId>& prompt_tokens,
                        std::vector<float>* logits_out,
                        int* cached_out,
                        std::string* err);

    // Runs one token at position pos == n_past(); host_logits() holds its F32 logits.
    bool decode(TokenId token, int pos, std::string* err);

    const float* host_logits() const;        // [n_vocab], valid after prefill/decode
    const ModelConfig& config() const;
    const MemoryReport& memory_report() const;
    cudaStream_t stream() const;             // engine's single main stream
    bool synchronize(std::string* err) const;

private:
    Engine();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maple
