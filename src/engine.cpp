#include "engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "fa_bridge.h"
#include "gguf.h"
#include "host_embed.h"
#include "kv_cache.h"
#include "model.h"
#include "weights.h"
#include "workspace.h"

namespace maple {
namespace {

constexpr uint64_t kPreflightHeadroomBytes = 64ull * 1024 * 1024;

bool set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool debug_sync_from_env(bool opt_debug_sync) {
    if (opt_debug_sync) return true;
    const char* v = std::getenv("MAPLE_DEBUG_SYNC");
    if (!v || !*v) return false;
    return std::strcmp(v, "0") != 0;
}

// A host-RAM snapshot of the active GPU KV cache: full-layer slots [0, n_past)
// and sliding-layer ring slots [0, min(n_past, kSlidingRing)).
// Layout per layer: K slice then V slice (each slot is kKvHalfSlotBytes).
struct KvSnapshot {
    std::vector<TokenId> tokens;  // exact token sequence in this snapshot (length n_past)
    int n_past = 0;               // == tokens.size()
    uint64_t last_used = 0;       // monotonic LRU counter
    std::vector<uint8_t> full_kv;    // size = n_full_layers * 2 * n_past * 288
    std::vector<uint8_t> sliding_kv; // size = n_sliding_layers * 2 * min(n_past,1024) * 288
};

} // namespace

struct Engine::Impl {
    EngineOptions opt;
    ModelConfig cfg;
    std::unique_ptr<GgufFile> gguf;
    uint8_t* weight_arena = nullptr;
    ModelWeights weights{};
    HybridKvCache* kv = nullptr;
    Workspace ws;
    HostEmbedding embed;
    FaBridge* fa = nullptr;
    cudaStream_t stream = nullptr;
    ModelRunner runner;

    float* embed_staging = nullptr;   // pinned write-combined [512][2048] F32
    float* logits_pinned = nullptr;   // pinned [n_vocab] F32

    MemoryReport report;
    int n_past = 0;
    bool has_logits = false;
    bool debug_sync = false;
    bool quiet = false;
    std::vector<TokenId> cached_tokens;  // token ids at positions [0, n_past)

    // 2-slot LRU host-RAM KV snapshot cache. Survives reset()/turn changes.
    KvSnapshot kv_snapshots[kKvSnapshotSlots];
    uint64_t lru_clock = 0;

    // Copies the active GPU KV slices for [0, n_past) into `kv_snapshots[slot]`.
    bool save_snapshot(int slot, std::string* err);
    // Copies `kv_snapshots[slot]`'s active slices back into the GPU KV cache.
    bool restore_snapshot(int slot, std::string* err);
    // Saves the current GPU KV if useful (>= kKvSnapshotMinTokens) and not
    // already stored; never overwrites `protect_idx`.
    bool maybe_save_gpu_snapshot(int protect_idx, std::string* err);

    ~Impl() {
        if (fa) {
            fa->shutdown();
            delete fa;
            fa = nullptr;
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (embed_staging) {
            cudaFreeHost(embed_staging);
            embed_staging = nullptr;
        }
        if (logits_pinned) {
            cudaFreeHost(logits_pinned);
            logits_pinned = nullptr;
        }
        ws.destroy();
        if (kv) {
            delete kv;
            kv = nullptr;
        }
        if (weight_arena) {
            free_weights(weight_arena);
            weight_arena = nullptr;
        }
        // gguf (mmap) is released last, after all device uploads and host views.
        gguf.reset();
    }
};

namespace {

void clear_snapshot(KvSnapshot& s) {
    s.tokens.clear();
    s.n_past = 0;
    s.full_kv.clear();
    s.sliding_kv.clear();
}

} // namespace

bool Engine::Impl::save_snapshot(int slot, std::string* err) {
    KvSnapshot& snap = kv_snapshots[slot];
    const int n = n_past;
    const int slide_active = n < kSlidingRing ? n : kSlidingRing;

    const int n_kv_layers = kv_layer_count(cfg);
    size_t full_bytes = 0;
    size_t sliding_bytes = 0;
    for (int l = 0; l < n_kv_layers; ++l) {
        const KvLayerView v = kv->layer(l);
        if (v.sliding) {
            sliding_bytes += static_cast<size_t>(slide_active) * 2 * kKvHalfSlotBytes;
        } else {
            full_bytes += static_cast<size_t>(n) * 2 * kKvHalfSlotBytes;
        }
    }

    snap.tokens = cached_tokens;
    if (static_cast<int>(snap.tokens.size()) < n) {
        snap.tokens.resize(static_cast<size_t>(n), 0);
    } else {
        snap.tokens.resize(static_cast<size_t>(n));
    }
    snap.n_past = n;
    snap.full_kv.resize(full_bytes);
    snap.sliding_kv.resize(sliding_bytes);

    size_t foff = 0;
    size_t soff = 0;
    for (int l = 0; l < n_kv_layers; ++l) {
        const KvLayerView v = kv->layer(l);
        if (v.sliding) {
            const size_t kbytes = static_cast<size_t>(slide_active) * kKvHalfSlotBytes;
            cudaError_t ce = cudaMemcpyAsync(snap.sliding_kv.data() + soff, v.k, kbytes,
                                             cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) {
                clear_snapshot(snap);
                return set_err(err, std::string("KV snapshot D2H (K) failed: ") +
                                         cudaGetErrorString(ce));
            }
            ce = cudaMemcpyAsync(snap.sliding_kv.data() + soff + kbytes, v.v, kbytes,
                                 cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) {
                clear_snapshot(snap);
                return set_err(err, std::string("KV snapshot D2H (V) failed: ") +
                                         cudaGetErrorString(ce));
            }
            soff += 2 * kbytes;
        } else {
            const size_t kbytes = static_cast<size_t>(n) * kKvHalfSlotBytes;
            cudaError_t ce = cudaMemcpyAsync(snap.full_kv.data() + foff, v.k, kbytes,
                                             cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) {
                clear_snapshot(snap);
                return set_err(err, std::string("KV snapshot D2H (K) failed: ") +
                                         cudaGetErrorString(ce));
            }
            ce = cudaMemcpyAsync(snap.full_kv.data() + foff + kbytes, v.v, kbytes,
                                 cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) {
                clear_snapshot(snap);
                return set_err(err, std::string("KV snapshot D2H (V) failed: ") +
                                         cudaGetErrorString(ce));
            }
            foff += 2 * kbytes;
        }
    }
    const cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
        clear_snapshot(snap);
        return set_err(err, std::string("KV snapshot D2H synchronize failed: ") +
                                 cudaGetErrorString(ce));
    }
    return true;
}

bool Engine::Impl::restore_snapshot(int slot, std::string* err) {
    const KvSnapshot& snap = kv_snapshots[slot];
    const int n = snap.n_past;
    const int slide_active = n < kSlidingRing ? n : kSlidingRing;
    const int n_kv_layers = kv_layer_count(cfg);

    size_t foff = 0;
    size_t soff = 0;
    for (int l = 0; l < n_kv_layers; ++l) {
        const KvLayerView v = kv->layer(l);
        if (v.sliding) {
            const size_t kbytes = static_cast<size_t>(slide_active) * kKvHalfSlotBytes;
            if (soff + 2 * kbytes > snap.sliding_kv.size()) {
                return set_err(err, "KV snapshot restore: sliding buffer too small");
            }
            cudaError_t ce = cudaMemcpyAsync(v.k, snap.sliding_kv.data() + soff, kbytes,
                                             cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                return set_err(err, std::string("KV snapshot H2D (K) failed: ") +
                                         cudaGetErrorString(ce));
            }
            ce = cudaMemcpyAsync(v.v, snap.sliding_kv.data() + soff + kbytes, kbytes,
                                 cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                return set_err(err, std::string("KV snapshot H2D (V) failed: ") +
                                         cudaGetErrorString(ce));
            }
            soff += 2 * kbytes;
        } else {
            const size_t kbytes = static_cast<size_t>(n) * kKvHalfSlotBytes;
            if (foff + 2 * kbytes > snap.full_kv.size()) {
                return set_err(err, "KV snapshot restore: full buffer too small");
            }
            cudaError_t ce = cudaMemcpyAsync(v.k, snap.full_kv.data() + foff, kbytes,
                                             cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                return set_err(err, std::string("KV snapshot H2D (K) failed: ") +
                                         cudaGetErrorString(ce));
            }
            ce = cudaMemcpyAsync(v.v, snap.full_kv.data() + foff + kbytes, kbytes,
                                 cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                return set_err(err, std::string("KV snapshot H2D (V) failed: ") +
                                         cudaGetErrorString(ce));
            }
            foff += 2 * kbytes;
        }
    }
    return true;
}

bool Engine::Impl::maybe_save_gpu_snapshot(int protect_idx, std::string* err) {
    if (n_past < kKvSnapshotMinTokens) return true;
    const int dup = find_identical_kv_snapshot(kv_snapshots, cached_tokens);
    if (dup >= 0) {
        kv_snapshots[dup].last_used = ++lru_clock;
        return true;
    }
    const int slot = pick_kv_snapshot_evict(kv_snapshots, protect_idx);
    if (slot < 0) return true;
    if (!save_snapshot(slot, err)) return false;
    kv_snapshots[slot].last_used = ++lru_clock;
    if (!quiet) {
        std::fprintf(stderr, "maple-engine: saved RAM KV snapshot (%d tokens)\n", n_past);
        std::fflush(stderr);
    }
    return true;
}

Engine::Engine() : impl_(new Impl()) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::create(const EngineOptions& opt, std::string* err) {
    if (opt.model_path.empty()) {
        set_err(err, "Engine::create: model_path is empty");
        return nullptr;
    }
    if (opt.max_context <= 0 || opt.max_context > kDefaultMaxCtx) {
        set_err(err, "Engine::create: max_context=" + std::to_string(opt.max_context) +
                         " outside [1, 65536]");
        return nullptr;
    }

    std::unique_ptr<Engine> engine(new Engine());
    Impl& im = *engine->impl_;
    im.opt = opt;
    im.debug_sync = debug_sync_from_env(opt.debug_sync);
    im.quiet = opt.quiet;

    // 1. Config from GGUF metadata, then apply the engine's context limit.
    std::string e;
    if (!ModelConfig::load(opt.model_path, &im.cfg, &e)) {
        set_err(err, e);
        return nullptr;
    }
    im.cfg.max_context = opt.max_context;
    if (opt.n_expert_used > 0) {
        // The GGUF metadata's n_expert_used is the routing arity the model
        // was trained with. Asking the router for more experts changes the
        // gate distribution out of distribution (even the reference model
        // collapses at top-k > trained), so clamp the effective arity while
        // still honoring smaller top-k values.
        if (opt.n_expert_used <= im.cfg.n_expert_used) {
            im.cfg.n_expert_used = opt.n_expert_used;
        } else if (!opt.quiet) {
            std::fprintf(stderr,
                         "maple-engine: requested MoE top-k %d exceeds model n_expert_used=%d; "
                         "clamping effective top-k to %d\n",
                         opt.n_expert_used, im.cfg.n_expert_used, im.cfg.n_expert_used);
            std::fflush(stderr);
        }
    }
    im.cfg.loop_layers = opt.loop_layers;
    if (!im.cfg.validate(&e)) {
        set_err(err, e);
        return nullptr;
    }

    // 1b. Open the GGUF and detect the LM-head quantization (Q4_K or TQ1_0).
    im.gguf = GgufFile::open(opt.model_path, &e);
    if (!im.gguf) {
        set_err(err, e);
        return nullptr;
    }
    bool output_is_tq1 = false;
    if (!detect_output_is_tq1(*im.gguf, &output_is_tq1, &e)) {
        set_err(err, e);
        return nullptr;
    }

    // 2. Memory plan (pure arithmetic, no allocation).
    const MemoryPlan plan = plan_memory(im.cfg, opt.router_format, output_is_tq1);

    // 3. Preflight free-VRAM check before any allocation.
    size_t free_before = 0, total_before = 0;
    cudaError_t ce = cudaMemGetInfo(&free_before, &total_before);
    if (ce != cudaSuccess) {
        set_err(err, std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(ce));
        return nullptr;
    }
    im.report.free_vram_at_init_bytes = static_cast<uint64_t>(free_before);
    const uint64_t required = plan.total_bytes + kPreflightHeadroomBytes;
    if (static_cast<uint64_t>(free_before) < required) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "insufficient free VRAM: free=%llu B, required=%llu B "
                      "(plan: weights=%llu kv=%llu scratch=%llu fa_pool_reserve=%llu "
                      "state=%llu total=%llu bytes; plus 64 MiB preflight headroom)",
                      static_cast<unsigned long long>(free_before),
                      static_cast<unsigned long long>(required),
                      static_cast<unsigned long long>(plan.weights_bytes),
                      static_cast<unsigned long long>(plan.kv_bytes),
                      static_cast<unsigned long long>(plan.scratch_alloc_bytes),
                      static_cast<unsigned long long>(plan.fa_pool_reserve_bytes),
                      static_cast<unsigned long long>(plan.state_bytes),
                      static_cast<unsigned long long>(plan.total_bytes));
        set_err(err, buf);
        return nullptr;
    }

    // 4. Upload weights (everything except token_embd).
    if (!upload_weights(*im.gguf, im.cfg, opt.router_format, &im.weight_arena, &im.weights, &e)) {
        set_err(err, e);
        return nullptr;
    }

    // 5. Host embedding view (F16 table stays in the mmap).
    if (!HostEmbedding::create(*im.gguf, im.cfg, &im.embed, &e)) {
        set_err(err, e);
        return nullptr;
    }

    // 6. Hybrid KV cache (zero-initialized).
    im.kv = HybridKvCache::create(im.cfg, &e);
    if (!im.kv) {
        set_err(err, e);
        return nullptr;
    }

    // 7. Scratch arena.
    if (!Workspace::create(im.cfg, &im.ws, &e)) {
        set_err(err, e);
        return nullptr;
    }

    // 8. Single engine stream.
    ce = cudaStreamCreateWithFlags(&im.stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        set_err(err, std::string("cudaStreamCreate failed: ") + cudaGetErrorString(ce));
        return nullptr;
    }

    // 9. FlashAttention bridge bound to the engine stream.
    im.fa = FaBridge::create(im.stream, &e);
    if (!im.fa) {
        set_err(err, e);
        return nullptr;
    }
    if (!im.fa->supported()) {
        set_err(err, "FaBridge: Q4_0/Q4_0 D=128 FlashAttention is not supported on this device");
        return nullptr;
    }

    // 10. Pinned host staging buffers.
    ce = cudaHostAlloc(reinterpret_cast<void**>(&im.embed_staging),
                       static_cast<size_t>(kMaxPrefillChunk) * kHiddenSize * sizeof(float),
                       cudaHostAllocWriteCombined);
    if (ce != cudaSuccess) {
        set_err(err, std::string("cudaHostAlloc(embed staging) failed: ") + cudaGetErrorString(ce));
        return nullptr;
    }
    ce = cudaHostAlloc(reinterpret_cast<void**>(&im.logits_pinned),
                       static_cast<size_t>(im.cfg.n_vocab) * sizeof(float),
                       cudaHostAllocDefault);
    if (ce != cudaSuccess) {
        set_err(err, std::string("cudaHostAlloc(logits) failed: ") + cudaGetErrorString(ce));
        return nullptr;
    }
    std::memset(im.logits_pinned, 0, static_cast<size_t>(im.cfg.n_vocab) * sizeof(float));

    // 11. Free VRAM after init.
    size_t free_after = 0, total_after = 0;
    ce = cudaMemGetInfo(&free_after, &total_after);
    if (ce != cudaSuccess) {
        set_err(err, std::string("cudaMemGetInfo(after init) failed: ") + cudaGetErrorString(ce));
        return nullptr;
    }

    // 12. Memory report.
    im.report.weights_bytes = plan.weights_bytes;
    im.report.kv_bytes = plan.kv_bytes;
    im.report.scratch_alloc_bytes = plan.scratch_alloc_bytes;
    im.report.fa_pool_reserve_bytes = plan.fa_pool_reserve_bytes;
    im.report.state_bytes = plan.state_bytes;
    im.report.total_bytes = plan.total_bytes;
    im.report.free_vram_after_init_bytes = static_cast<uint64_t>(free_after);

    // 13. Model runner wiring.
    im.runner.cfg = &im.cfg;
    im.runner.weights = &im.weights;
    im.runner.kv = im.kv;
    im.runner.ws = &im.ws;
    im.runner.fa = im.fa;
    im.runner.embed = &im.embed;
    im.runner.embed_staging = im.embed_staging;
    im.runner.stream = im.stream;
    im.runner.debug_sync = im.debug_sync;

    im.n_past = 0;
    im.has_logits = false;

    if (opt.print_memory) {
        const double mib = 1.0 / (1024.0 * 1024.0);
        std::fprintf(stderr,
                     "maple-engine memory plan (%s router):\n"
                     "  weights_bytes=%llu (%.3f MiB)\n"
                     "  kv_bytes=%llu (%.3f MiB)\n"
                     "  scratch_alloc_bytes=%llu (%.3f MiB)\n"
                     "  fa_pool_reserve_bytes=%llu (%.3f MiB)\n"
                     "  state_bytes=%llu (%.3f MiB)\n"
                     "  total_bytes=%llu (%.3f MiB)\n"
                     "  free_vram_at_init_bytes=%llu (%.3f MiB)\n"
                     "  free_vram_after_init_bytes=%llu (%.3f MiB)\n",
                     opt.router_format == RouterFormat::F16_F32Accum ? "FP16-stored" : "FP32",
                     static_cast<unsigned long long>(im.report.weights_bytes),
                     im.report.weights_bytes * mib,
                     static_cast<unsigned long long>(im.report.kv_bytes),
                     im.report.kv_bytes * mib,
                     static_cast<unsigned long long>(im.report.scratch_alloc_bytes),
                     im.report.scratch_alloc_bytes * mib,
                     static_cast<unsigned long long>(im.report.fa_pool_reserve_bytes),
                     im.report.fa_pool_reserve_bytes * mib,
                     static_cast<unsigned long long>(im.report.state_bytes),
                     im.report.state_bytes * mib,
                     static_cast<unsigned long long>(im.report.total_bytes),
                     im.report.total_bytes * mib,
                     static_cast<unsigned long long>(im.report.free_vram_at_init_bytes),
                     im.report.free_vram_at_init_bytes * mib,
                     static_cast<unsigned long long>(im.report.free_vram_after_init_bytes),
                     im.report.free_vram_after_init_bytes * mib);
        std::fflush(stderr);
    }

    return engine;
}

void Engine::reset() {
    if (!impl_) return;
    impl_->n_past = 0;
    impl_->has_logits = false;
    impl_->cached_tokens.clear();
}

int Engine::n_past() const {
    return impl_ ? impl_->n_past : 0;
}

const std::vector<TokenId>& Engine::cached_tokens() const {
    static const std::vector<TokenId> kEmpty;
    return impl_ ? impl_->cached_tokens : kEmpty;
}

std::vector<int> Engine::snapshot_lengths() const {
    std::vector<int> out;
    if (!impl_) return out;
    out.reserve(kKvSnapshotSlots);
    for (int i = 0; i < kKvSnapshotSlots; ++i) {
        const KvSnapshot& s = impl_->kv_snapshots[i];
        out.push_back((s.n_past > 0 && !s.tokens.empty()) ? s.n_past : 0);
    }
    return out;
}

bool Engine::prefill(const TokenId* tokens, int n_tokens, int pos0, std::string* err) {
    if (!impl_) return set_err(err, "Engine::prefill: engine not initialized");
    Impl& im = *impl_;
    if (!tokens || n_tokens <= 0) {
        return set_err(err, "Engine::prefill: tokens is null or n_tokens <= 0");
    }
    if (pos0 != im.n_past) {
        return set_err(err, "Engine::prefill: pos0=" + std::to_string(pos0) +
                                " does not match n_past=" + std::to_string(im.n_past));
    }
    if (pos0 < 0 || pos0 + n_tokens > im.cfg.max_context) {
        return set_err(err, "Engine::prefill: positions [" + std::to_string(pos0) + ", " +
                                std::to_string(pos0 + n_tokens) + ") exceed max_context=" +
                                std::to_string(im.cfg.max_context));
    }
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= im.cfg.n_vocab) {
            return set_err(err, "Engine::prefill: token id " + std::to_string(tokens[i]) +
                                    " out of range [0, " + std::to_string(im.cfg.n_vocab) + ")");
        }
    }

    int offset = 0;
    while (offset < n_tokens) {
        const int chunk = (n_tokens - offset > kMaxPrefillChunk) ? kMaxPrefillChunk : (n_tokens - offset);
        const int p0 = pos0 + offset;
        const bool with_head = (offset + chunk == n_tokens);
        if (!im.runner.run_prefill_chunk(tokens + offset, chunk, p0, with_head, err)) {
            return false;
        }
        offset += chunk;
        im.n_past = p0 + chunk;
        if (static_cast<int>(im.cached_tokens.size()) > p0) {
            im.cached_tokens.resize(static_cast<size_t>(p0));
        }
        if (static_cast<int>(im.cached_tokens.size()) < p0) {
            im.cached_tokens.resize(static_cast<size_t>(p0), 0);
        }
        im.cached_tokens.insert(im.cached_tokens.end(), tokens + offset - chunk,
                                tokens + offset);
    }

    // Copy final-token logits D2H into the pinned buffer and synchronize once.
    cudaError_t ce = cudaMemcpyAsync(im.logits_pinned, im.ws.logits,
                                     static_cast<size_t>(im.cfg.n_vocab) * sizeof(float),
                                     cudaMemcpyDeviceToHost, im.stream);
    if (ce != cudaSuccess) {
        return set_err(err, std::string("logits D2H copy failed: ") + cudaGetErrorString(ce));
    }
    ce = cudaStreamSynchronize(im.stream);
    if (ce != cudaSuccess) {
        return set_err(err, std::string("prefill stream synchronize failed: ") + cudaGetErrorString(ce));
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        return set_err(err, std::string("prefill CUDA error: ") + cudaGetErrorString(ce));
    }
    im.has_logits = true;
    return true;
}

bool Engine::prefill_cached(const std::vector<TokenId>& prompt_tokens,
                            std::vector<float>* logits_out,
                            int* cached_out,
                            std::string* err) {
    if (cached_out) *cached_out = 0;
    if (!impl_) return set_err(err, "Engine::prefill_cached: engine not initialized");
    Impl& im = *impl_;
    if (prompt_tokens.empty()) {
        return set_err(err, "Engine::prefill_cached: prompt_tokens is empty");
    }
    const int n = static_cast<int>(prompt_tokens.size());
    if (n > im.cfg.max_context) {
        return set_err(err, "Engine::prefill_cached: prompt length " + std::to_string(n) +
                                " exceeds max_context=" +
                                std::to_string(im.cfg.max_context));
    }

    const int gpu_reuse = prompt_cache_reuse_tokens(im.cached_tokens, prompt_tokens);
    int best_snap_reuse = gpu_reuse;
    const int best_idx =
        best_kv_snapshot_index(im.kv_snapshots, prompt_tokens, gpu_reuse, &best_snap_reuse);

    int reuse = gpu_reuse;
    if (best_idx >= 0 && best_snap_reuse > gpu_reuse) {
        // A host-RAM snapshot matches more of the prompt than the GPU cache.
        // Preserve the current GPU state in the LRU slot (never best_idx),
        // then restore the winning snapshot and prefill only its suffix.
        if (!im.maybe_save_gpu_snapshot(best_idx, err)) return false;
        if (!im.restore_snapshot(best_idx, err)) return false;
        im.n_past = best_snap_reuse;
        im.has_logits = false;
        im.cached_tokens.assign(im.kv_snapshots[best_idx].tokens.begin(),
                                im.kv_snapshots[best_idx].tokens.begin() + best_snap_reuse);
        im.kv_snapshots[best_idx].last_used = ++im.lru_clock;
        reuse = best_snap_reuse;
        if (!im.quiet) {
            std::fprintf(stderr, "maple-engine: restored RAM KV snapshot (reuse/%d tokens)\n", n);
            std::fflush(stderr);
        }
    } else if (gpu_reuse > 0) {
        // Fast path: the GPU cache is the best match; just rewind it.
        im.n_past = gpu_reuse;
        im.has_logits = false;
        im.cached_tokens.resize(static_cast<size_t>(gpu_reuse));
        reuse = gpu_reuse;
    } else {
        // Complete GPU miss: preserve the main conversation's KV in host RAM
        // before the tiny side request wipes it.
        if (!im.maybe_save_gpu_snapshot(-1, err)) return false;
        reset();
        reuse = 0;
    }

    if (!prefill(prompt_tokens.data() + reuse, n - reuse, reuse, err)) {
        return false;
    }
    if (cached_out) *cached_out = reuse;
    if (logits_out) {
        logits_out->assign(im.logits_pinned, im.logits_pinned + im.cfg.n_vocab);
    }
    return true;
}

bool Engine::decode(TokenId token, int pos, std::string* err) {
    if (!impl_) return set_err(err, "Engine::decode: engine not initialized");
    Impl& im = *impl_;
    if (pos != im.n_past) {
        return set_err(err, "Engine::decode: pos=" + std::to_string(pos) +
                                " does not match n_past=" + std::to_string(im.n_past));
    }
    if (pos < 0 || pos >= im.cfg.max_context) {
        return set_err(err, "Engine::decode: position " + std::to_string(pos) +
                                " outside max_context=" + std::to_string(im.cfg.max_context));
    }
    if (token < 0 || token >= im.cfg.n_vocab) {
        return set_err(err, "Engine::decode: token id " + std::to_string(token) +
                                " out of range [0, " + std::to_string(im.cfg.n_vocab) + ")");
    }
    if (!im.runner.run_decode(token, pos, err)) {
        return false;
    }
    cudaError_t ce = cudaMemcpyAsync(im.logits_pinned, im.ws.logits,
                                     static_cast<size_t>(im.cfg.n_vocab) * sizeof(float),
                                     cudaMemcpyDeviceToHost, im.stream);
    if (ce != cudaSuccess) {
        return set_err(err, std::string("logits D2H copy failed: ") + cudaGetErrorString(ce));
    }
    ce = cudaStreamSynchronize(im.stream);
    if (ce != cudaSuccess) {
        return set_err(err, std::string("decode stream synchronize failed: ") + cudaGetErrorString(ce));
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        return set_err(err, std::string("decode CUDA error: ") + cudaGetErrorString(ce));
    }
    im.n_past = pos + 1;
    if (static_cast<int>(im.cached_tokens.size()) > pos) {
        im.cached_tokens.resize(static_cast<size_t>(pos));
    }
    if (static_cast<int>(im.cached_tokens.size()) < pos) {
        im.cached_tokens.resize(static_cast<size_t>(pos), 0);
    }
    im.cached_tokens.push_back(token);
    im.has_logits = true;
    return true;
}

const float* Engine::host_logits() const {
    return impl_ ? impl_->logits_pinned : nullptr;
}

const ModelConfig& Engine::config() const {
    return impl_->cfg;
}

const MemoryReport& Engine::memory_report() const {
    return impl_->report;
}

cudaStream_t Engine::stream() const {
    return impl_ ? impl_->stream : nullptr;
}

bool Engine::synchronize(std::string* err) const {
    if (!impl_ || !impl_->stream) return set_err(err, "Engine::synchronize: engine not initialized");
    cudaError_t ce = cudaStreamSynchronize(impl_->stream);
    if (ce != cudaSuccess) {
        return set_err(err, std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce));
    }
    return true;
}

} // namespace maple
