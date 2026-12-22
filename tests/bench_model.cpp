// End-to-end model benchmark and logits-dump driver (§11.2/§11.3).
//
// Modes:
//   1. Logits dump (for comparison with tests/llama_ref/llama_ref_dump):
//        bench_model --tokens in.json --steps 64 --out eng.bin
//        bench_model --tokens in.json --steps 64 --dump-engine eng.bin
//      Records prompt logits + logits after each teacher-forced greedy token
//      in the shared MPLOGv1 binary format (see below).
//   2. Context sweep (default, or --ctx N for a single point):
//        bench_model --router f32|f16 [--steps 64] [--trials 3]
//      Creates one Engine (max_context default 65536), measures prefill time
//      and 64-step decode timing (CUDA events per step + wall time including
//      host sync/sampling), VRAM checkpoints, effective bandwidth vs the
//      §6.4 traffic model, and prints a markdown roofline table + machine
//      readable RESULT/VRAM lines for tests/scripts/bench_contexts.py.
//
// MPLOGv1 binary layout (little-endian, shared with llama_ref_dump):
//   char     magic[8] = "MPLOGv1\0"
//   uint32   version = 1
//   int32    n_vocab
//   int32    n_prompt
//   int32    steps
//   int32    n_rows (= steps + 1)
//   int32    reserved[2] = {0, 0}
//   for each row r in [0, n_rows):
//     int32  top5[5]          // descending logit, ties lower token id
//     int32  greedy           // argmax token id (ties lower id)
//     float  logits[n_vocab]  // raw F32 logits
//   int32    greedy_seq[steps] // greedy token generated from row[0..steps-1]
#include "test_util.h"

#include "config.h"
#include "engine.h"
#include "kv_cache.h"
#include "router.h"
#include "workspace.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kMiB64 = 1048576ull;
constexpr double kMiB = 1048576.0;
constexpr double kShortCtxWeightMiB = 387.047;  // §1.2, FP32 router
constexpr double kRouterSaveMiB = 24.0;         // §6.5, F16 router saving
constexpr double kRooflinePeakGBs = 192.0;
constexpr double kRooflineRealGBs = 144.0;

static_assert(sizeof(maple::MoEMeta) == 262144, "MoEMeta ABI");

#pragma pack(push, 1)
struct DumpHeader {
    char magic[8];
    uint32_t version;
    int32_t n_vocab;
    int32_t n_prompt;
    int32_t steps;
    int32_t n_rows;
    int32_t reserved[2];
};
#pragma pack(pop)
static_assert(sizeof(DumpHeader) == 36, "dump header layout");

int argmax_lowest_id(const float* l, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (l[i] > l[best]) best = i;
    }
    return best;
}

// Top-5 ids, descending logit, ties -> lower id first.
void top5_row(const float* logits, int n, int32_t out[5]) {
    int32_t ids[5] = {-1, -1, -1, -1, -1};
    float vals[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    for (int i = 0; i < n; ++i) {
        const float v = logits[i];
        int pos = -1;
        for (int k = 0; k < 5; ++k) {
            if (ids[k] < 0 || v > vals[k]) {
                pos = k;
                break;
            }
        }
        if (pos < 0) continue;
        for (int k = 4; k > pos; --k) {
            ids[k] = ids[k - 1];
            vals[k] = vals[k - 1];
        }
        ids[pos] = i;
        vals[pos] = v;
    }
    for (int k = 0; k < 5; ++k) out[k] = ids[k];
}

double monotonic_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

bool arg_to_int(int argc, char** argv, const char* flag, int* out) {
    const std::string s = maple_test::arg_value(argc, argv, flag);
    if (s.empty()) return false;
    *out = std::atoi(s.c_str());
    return true;
}

bool use_fp16_router(int argc, char** argv) {
    const std::string r = maple_test::arg_value(argc, argv, "--router", "f32");
    return r == "f16" || r == "fp16" || r == "F16" || r == "F16_F32Accum";
}

// Runtime KV length mirrored locally (same formula as kv_cache.h).
int runtime_kv_len_local(int n_positions, bool sliding) {
    int v = ((n_positions + 255) / 256) * 256;
    const int hi = sliding ? maple::kSlidingRing : maple::kDefaultMaxCtx;
    if (v < 256) v = 256;
    if (v > hi) v = hi;
    return v;
}

std::vector<int32_t> make_deterministic_tokens(int n, uint64_t seed) {
    maple_test::Rng rng(seed);
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) t[static_cast<size_t>(i)] = rng.range(maple::kVocabSize);
    return t;
}

// ---------------------------------------------------------------------------
// Dump mode
// ---------------------------------------------------------------------------
int run_dump(const std::string& model_path, const std::string& tokens_path,
             const std::string& out_path, int steps, int max_ctx, bool fp16,
             bool debug_sync) {
    const std::string text = [&]() {
        std::ifstream f(tokens_path, std::ios::binary);
        if (!f) return std::string();
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }();
    if (text.empty()) {
        std::fprintf(stderr, "bench_model: cannot read tokens file %s\n", tokens_path.c_str());
        return 1;
    }
    std::vector<int32_t> prompt;
    if (!maple_test::parse_token_json(text, &prompt)) {
        std::fprintf(stderr, "bench_model: failed to parse tokens JSON %s\n", tokens_path.c_str());
        return 1;
    }
    for (int32_t t : prompt) {
        if (t < 0 || t >= maple::kVocabSize) {
            std::fprintf(stderr, "bench_model: token id %d out of range\n", t);
            return 1;
        }
    }
    if (steps < 0) {
        std::fprintf(stderr, "bench_model: --steps must be >= 0\n");
        return 1;
    }
    if (static_cast<int>(prompt.size()) + steps > max_ctx) {
        std::fprintf(stderr,
                     "bench_model: prompt (%zu) + steps (%d) exceeds max_context %d\n",
                     prompt.size(), steps, max_ctx);
        return 1;
    }

    maple::EngineOptions opt;
    opt.model_path = model_path;
    opt.router_format =
        fp16 ? maple::RouterFormat::F16_F32Accum : maple::RouterFormat::FP32;
    opt.max_context = max_ctx;
    opt.debug_sync = debug_sync;
    opt.print_memory = false;
    std::string err;
    std::unique_ptr<maple::Engine> eng(maple::Engine::create(opt, &err));
    if (!eng) {
        std::fprintf(stderr, "bench_model: Engine::create failed: %s\n", err.c_str());
        return 1;
    }

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "bench_model: cannot open output %s\n", out_path.c_str());
        return 1;
    }
    const int n_rows = steps + 1;
    DumpHeader hdr{};
    std::memcpy(hdr.magic, "MPLOGv1", 8);
    hdr.version = 1;
    hdr.n_vocab = maple::kVocabSize;
    hdr.n_prompt = static_cast<int32_t>(prompt.size());
    hdr.steps = steps;
    hdr.n_rows = n_rows;
    hdr.reserved[0] = 0;
    hdr.reserved[1] = 0;
    bool write_ok = std::fwrite(&hdr, sizeof(hdr), 1, f) == 1;

    const int n_vocab = maple::kVocabSize;
    std::vector<float> row(static_cast<size_t>(n_vocab));
    std::vector<int32_t> seq(static_cast<size_t>(steps));

    err.clear();
    if (!eng->prefill(prompt.data(), static_cast<int>(prompt.size()), 0, &err)) {
        std::fprintf(stderr, "bench_model: prompt prefill failed: %s\n", err.c_str());
        std::fclose(f);
        return 1;
    }
    err.clear();
    if (!eng->synchronize(&err)) {
        std::fprintf(stderr, "bench_model: synchronize failed: %s\n", err.c_str());
        std::fclose(f);
        return 1;
    }
    std::memcpy(row.data(), eng->host_logits(), static_cast<size_t>(n_vocab) * sizeof(float));

    for (int r = 0; r <= steps; ++r) {
        int32_t top5[5];
        const int greedy = argmax_lowest_id(row.data(), n_vocab);
        top5_row(row.data(), n_vocab, top5);
        if (r < steps) seq[static_cast<size_t>(r)] = greedy;
        if (write_ok) {
            write_ok = std::fwrite(top5, sizeof(int32_t), 5, f) == 5 &&
                       std::fwrite(&greedy, sizeof(int32_t), 1, f) == 1 &&
                       std::fwrite(row.data(), sizeof(float), static_cast<size_t>(n_vocab),
                                   f) == static_cast<size_t>(n_vocab);
        }
        if (r == steps) break;
        err.clear();
        if (!eng->decode(greedy, eng->n_past(), &err)) {
            std::fprintf(stderr, "bench_model: decode step %d failed: %s\n", r, err.c_str());
            std::fclose(f);
            return 1;
        }
        err.clear();
        if (!eng->synchronize(&err)) {
            std::fprintf(stderr, "bench_model: synchronize step %d failed: %s\n", r, err.c_str());
            std::fclose(f);
            return 1;
        }
        std::memcpy(row.data(), eng->host_logits(),
                    static_cast<size_t>(n_vocab) * sizeof(float));
    }
    if (steps > 0 && write_ok) {
        write_ok = std::fwrite(seq.data(), sizeof(int32_t), static_cast<size_t>(steps), f) ==
                   static_cast<size_t>(steps);
    }
    const bool close_ok = std::fclose(f) == 0;
    if (!write_ok || !close_ok) {
        std::fprintf(stderr, "bench_model: failed writing dump %s\n", out_path.c_str());
        return 1;
    }
    std::printf("bench_model: wrote %s (prompt=%zu, steps=%d, rows=%d, router=%s, first_tokens=",
                out_path.c_str(), prompt.size(), steps, n_rows, fp16 ? "f16" : "f32");
    for (int i = 0; i < std::min(steps, 8); ++i) {
        std::printf("%s%d", i ? "," : "", seq[static_cast<size_t>(i)]);
    }
    std::printf("%s)\n", steps > 8 ? ",..." : "");
    return 0;
}

// ---------------------------------------------------------------------------
// Copy baseline (D2D memcpy; plain C++ TU cannot launch custom kernels)
// ---------------------------------------------------------------------------
double measure_copy_gbps(cudaStream_t stream) {
    const size_t bytes = 128ull * 1024 * 1024;
    float* src = nullptr;
    float* dst = nullptr;
    if (cudaMalloc(&src, bytes) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    if (cudaMalloc(&dst, bytes) != cudaSuccess) {
        cudaFree(src);
        cudaGetLastError();
        return 0.0;
    }
    cudaMemsetAsync(src, 0x3C, bytes, stream);
    cudaStreamSynchronize(stream);
    for (int i = 0; i < 10; ++i) {
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    }
    cudaStreamSynchronize(stream);
    std::vector<double> trials;
    for (int t = 0; t < 5; ++t) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        const int iters = 20;
        cudaEventRecord(e0, stream);
        for (int i = 0; i < iters; ++i) {
            cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
        }
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        const double per = static_cast<double>(ms) / iters;
        trials.push_back(2.0 * static_cast<double>(bytes) / (per * 1e-3) / 1e9);
    }
    std::sort(trials.begin(), trials.end());
    cudaFree(src);
    cudaFree(dst);
    cudaGetLastError();
    return trials[trials.size() / 2];
}

// ---------------------------------------------------------------------------
// Sweep mode
// ---------------------------------------------------------------------------
struct SweepResult {
    int ctx_nominal = 0;
    int prefill_tokens = 0;
    int steps = 0;
    int trials = 0;
    double n_kv_full_avg = 0.0;
    double n_kv_slide_avg = 0.0;
    double prefill_ms = 0.0;
    double prefill_tok_s = 0.0;
    double ms_tok_evt = 0.0;
    double ms_tok_wall = 0.0;
    double tok_s_evt = 0.0;
    double tok_s_wall = 0.0;
    double ms_tok_min = 0.0;
    double ms_tok_max = 0.0;
    double bytes_tok_mib = 0.0;
    double eff_gbps = 0.0;
    double ceil_144 = 0.0;
    double ceil_192 = 0.0;
    double free_after_prefill_mib = 0.0;
    double free_after_decode_mib = 0.0;
    double peak_used_mib = 0.0;
};

int run_sweep(const std::string& model_path, bool fp16, int max_ctx, int steps, int warmup,
              int trials_req, const std::vector<int>& ctx_list,
              const std::vector<int32_t>* prompt_file, bool debug_sync,
              const std::string& out_md_path) {
    const maple::RouterFormat fmt =
        fp16 ? maple::RouterFormat::F16_F32Accum : maple::RouterFormat::FP32;
    const double weight_mib = kShortCtxWeightMiB - (fp16 ? kRouterSaveMiB : 0.0);

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "bench_model: cudaStreamCreate failed\n");
        return 1;
    }
    size_t free_init = 0, total_gpu = 0;
    cudaMemGetInfo(&free_init, &total_gpu);
    double min_free = static_cast<double>(free_init);

    const double copy_gbps = measure_copy_gbps(stream);
    std::printf("# bench_model: router=%s steps=%d trials=%d warmup=%d max_ctx=%d\n",
                fp16 ? "f16" : "f32", steps, trials_req, warmup, max_ctx);
    std::printf("# copy_baseline_gbps=%.2f (D2D cudaMemcpy 128 MiB, 5-trial median)\n",
                copy_gbps);
    std::printf("# traffic model: short-context weights %.3f MiB + 6*n_kv_full*576 B + "
                "18*n_kv_slide*576 B per token; 1 MiB = 1.048576 MB\n",
                weight_mib);

    maple::EngineOptions opt;
    opt.model_path = model_path;
    opt.router_format = fmt;
    opt.max_context = max_ctx;
    opt.debug_sync = debug_sync;
    opt.print_memory = false;
    std::string err;
    std::unique_ptr<maple::Engine> eng(maple::Engine::create(opt, &err));
    if (!eng) {
        std::fprintf(stderr, "bench_model: Engine::create failed: %s\n", err.c_str());
        cudaStreamDestroy(stream);
        return 1;
    }
    const maple::ModelConfig& cfg = eng->config();
    const maple::MemoryReport& rep = eng->memory_report();
    const maple::MemoryPlan plan = maple::plan_memory(cfg, fmt);
    size_t f_init_after = 0, t_init_after = 0;
    cudaMemGetInfo(&f_init_after, &t_init_after);
    min_free = std::min(min_free, static_cast<double>(f_init_after));
    const double free_after_init_mib = static_cast<double>(f_init_after) / kMiB;
    const double engine_total_mib = static_cast<double>(rep.total_bytes) / kMiB;
    std::printf("# memory_report: total_bytes=%llu (%.3f MiB) plan_total_bytes=%llu match=%d "
                "weights=%llu kv=%llu scratch=%llu fa_pool=%llu state=%llu\n",
                static_cast<unsigned long long>(rep.total_bytes), engine_total_mib,
                static_cast<unsigned long long>(plan.total_bytes),
                rep.total_bytes == plan.total_bytes ? 1 : 0,
                static_cast<unsigned long long>(rep.weights_bytes),
                static_cast<unsigned long long>(rep.kv_bytes),
                static_cast<unsigned long long>(rep.scratch_alloc_bytes),
                static_cast<unsigned long long>(rep.fa_pool_reserve_bytes),
                static_cast<unsigned long long>(rep.state_bytes));
    std::printf("MEMORY engine_total_mib=%.3f engine_cap_mib=5120.0 engine_ok=%d "
                "plan_match=%d free_before_mib=%.1f free_after_init_mib=%.1f copy_gbps=%.2f\n",
                engine_total_mib, engine_total_mib <= 5120.0 ? 1 : 0,
                rep.total_bytes == plan.total_bytes ? 1 : 0,
                static_cast<double>(free_init) / kMiB, free_after_init_mib, copy_gbps);

    // Table header.
    std::vector<std::string> md_lines;
    auto emit_md = [&](const std::string& line) {
        std::printf("%s\n", line.c_str());
        md_lines.push_back(line);
    };
    emit_md("| ctx | prefill tok | steps | n_kv full/slide | prefill ms | prefill tok/s | "
            "decode tok/s (evt) | decode tok/s (wall) | ms/tok | bytes/tok MiB | eff GB/s | "
            "ceil@144 tok/s | ceil@192 tok/s | router | peak VRAM MiB |");
    emit_md("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|");
    std::printf("RESULT_FIELDS ctx prefill_tokens steps trials n_kv_full n_kv_slide prefill_ms "
                "prefill_tok_s ms_tok tok_s ms_tok_wall wall_tok_s ms_tok_min ms_tok_max "
                "bytes_tok_mib eff_gbps ceil_144 ceil_192 router\n");

    // Fixed teacher-forced decode token sequence (same for every context).
    const std::vector<int32_t> fixed_decode = make_deterministic_tokens(std::max(steps, 1), 0xDEC0DEULL);
    bool all_ok = true;
    bool peak_ok = true;

    for (int ctx : ctx_list) {
        if (steps <= 0) {
            std::fprintf(stderr, "bench_model: --steps must be >= 1 for sweep mode\n");
            cudaStreamDestroy(stream);
            return 1;
        }
        const int min_prefill = 1;
        int prefill_len = (ctx == 0) ? 1 : ctx;
        const int reserve = warmup + steps;  // at least one trial must fit
        const int max_prefill = max_ctx - reserve;
        if (max_prefill < min_prefill) {
            std::fprintf(stderr,
                         "bench_model: max_context %d too small for warmup %d + steps %d\n",
                         max_ctx, warmup, steps);
            cudaStreamDestroy(stream);
            return 1;
        }
        if (prefill_len > max_prefill) prefill_len = max_prefill;
        if (prefill_len < min_prefill) prefill_len = min_prefill;

        std::vector<int32_t> tokens(static_cast<size_t>(prefill_len));
        if (prompt_file && !prompt_file->empty()) {
            for (int i = 0; i < prefill_len; ++i) {
                tokens[static_cast<size_t>(i)] =
                    (*prompt_file)[static_cast<size_t>(i) % prompt_file->size()];
            }
        } else {
            tokens = make_deterministic_tokens(prefill_len, 0xC7A00000ULL +
                                                             static_cast<uint64_t>(ctx) * 7919ULL);
        }

        eng->reset();
        std::string e;
        cudaEvent_t pe0 = nullptr, pe1 = nullptr;
        cudaEventCreate(&pe0);
        cudaEventCreate(&pe1);
        cudaEventRecord(pe0, eng->stream());
        const double wall0 = monotonic_ms();
        const bool pre_ok = eng->prefill(tokens.data(), prefill_len, 0, &e);
        const double wall_pre = monotonic_ms() - wall0;
        cudaEventRecord(pe1, eng->stream());
        cudaEventSynchronize(pe1);
        float pre_ms = 0.0f;
        cudaEventElapsedTime(&pre_ms, pe0, pe1);
        cudaEventDestroy(pe0);
        cudaEventDestroy(pe1);
        if (!pre_ok) {
            std::fprintf(stderr, "bench_model: ctx=%d prefill(%d) failed: %s\n", ctx,
                         prefill_len, e.c_str());
            all_ok = false;
            cudaStreamDestroy(stream);
            return 1;
        }
        e.clear();
        if (!eng->synchronize(&e)) {
            std::fprintf(stderr, "bench_model: ctx=%d synchronize after prefill failed: %s\n",
                         ctx, e.c_str());
            cudaStreamDestroy(stream);
            return 1;
        }
        double prefill_ms = static_cast<double>(pre_ms);
        if (!(prefill_ms > 0.0)) prefill_ms = wall_pre;

        size_t f_pre = 0, t_pre = 0;
        cudaMemGetInfo(&f_pre, &t_pre);
        min_free = std::min(min_free, static_cast<double>(f_pre));
        const double free_after_prefill_mib = static_cast<double>(f_pre) / kMiB;

        // Warmup decode steps (not timed).
        for (int w = 0; w < warmup; ++w) {
            const int32_t tok = fixed_decode[static_cast<size_t>(w % steps)];
            e.clear();
            if (!eng->decode(tok, eng->n_past(), &e)) {
                std::fprintf(stderr, "bench_model: ctx=%d warmup decode failed: %s\n", ctx,
                             e.c_str());
                cudaStreamDestroy(stream);
                return 1;
            }
        }
        e.clear();
        if (!eng->synchronize(&e)) {
            std::fprintf(stderr, "bench_model: ctx=%d warmup sync failed: %s\n", ctx, e.c_str());
            cudaStreamDestroy(stream);
            return 1;
        }

        const int remaining = max_ctx - eng->n_past();
        int trials = trials_req;
        const int fit_trials = remaining / steps;
        if (trials > fit_trials) trials = fit_trials;
        if (trials <= 0) {
            std::fprintf(stderr, "bench_model: ctx=%d no room for a %d-step trial (remaining %d)\n",
                         ctx, steps, remaining);
            cudaStreamDestroy(stream);
            return 1;
        }
        if (trials < trials_req) {
            std::printf("# note: ctx=%d clamped trials %d -> %d to fit max_context %d\n", ctx,
                        trials_req, trials, max_ctx);
        }

        std::vector<double> trial_ms_tok, trial_wall_ms_tok, trial_tok_s, trial_wall_tok_s;
        double sum_kv_full = 0.0, sum_kv_slide = 0.0;
        long long n_timed_steps = 0;

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        for (int t = 0; t < trials; ++t) {
            double sum_evt_ms = 0.0;
            const double w0 = monotonic_ms();
            for (int s = 0; s < steps; ++s) {
                const int pos = eng->n_past();
                sum_kv_full += runtime_kv_len_local(pos + 1, false);
                sum_kv_slide += runtime_kv_len_local(pos + 1, true);
                ++n_timed_steps;
                const int32_t tok = fixed_decode[static_cast<size_t>(s)];
                cudaEventRecord(ev0, eng->stream());
                e.clear();
                const bool dec_ok = eng->decode(tok, pos, &e);
                cudaEventRecord(ev1, eng->stream());
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                sum_evt_ms += ms;
                if (!dec_ok) {
                    std::fprintf(stderr, "bench_model: ctx=%d trial=%d decode step %d failed: %s\n",
                                 ctx, t, s, e.c_str());
                    all_ok = false;
                    break;
                }
                // Host sampling sync: synchronize + argmax over vocab, included in wall time.
                e.clear();
                if (!eng->synchronize(&e)) {
                    std::fprintf(stderr, "bench_model: ctx=%d sync failed: %s\n", ctx, e.c_str());
                    all_ok = false;
                    break;
                }
                volatile int am = argmax_lowest_id(eng->host_logits(), maple::kVocabSize);
                (void)am;
            }
            const double wall_ms = monotonic_ms() - w0;
            if (!all_ok) break;
            const double ms_tok = sum_evt_ms / steps;
            const double wall_ms_tok = wall_ms / steps;
            trial_ms_tok.push_back(ms_tok);
            trial_wall_ms_tok.push_back(wall_ms_tok);
            trial_tok_s.push_back(steps / std::max(1e-9, sum_evt_ms * 1e-3));
            trial_wall_tok_s.push_back(steps / std::max(1e-9, wall_ms * 1e-3));
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        if (!all_ok) {
            cudaStreamDestroy(stream);
            return 1;
        }

        size_t f_dec = 0, t_dec = 0;
        cudaMemGetInfo(&f_dec, &t_dec);
        min_free = std::min(min_free, static_cast<double>(f_dec));
        const double free_after_decode_mib = static_cast<double>(f_dec) / kMiB;

        auto median_of = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        SweepResult r;
        r.ctx_nominal = ctx;
        r.prefill_tokens = prefill_len;
        r.steps = steps;
        r.trials = trials;
        r.n_kv_full_avg = sum_kv_full / static_cast<double>(n_timed_steps);
        r.n_kv_slide_avg = sum_kv_slide / static_cast<double>(n_timed_steps);
        r.prefill_ms = prefill_ms;
        r.prefill_tok_s = prefill_len / std::max(1e-9, prefill_ms * 1e-3);
        r.ms_tok_evt = median_of(trial_ms_tok);
        r.ms_tok_wall = median_of(trial_wall_ms_tok);
        r.tok_s_evt = median_of(trial_tok_s);
        r.tok_s_wall = median_of(trial_wall_tok_s);
        r.ms_tok_min = *std::min_element(trial_ms_tok.begin(), trial_ms_tok.end());
        r.ms_tok_max = *std::max_element(trial_ms_tok.begin(), trial_ms_tok.end());
        const double kv_mib =
            (6.0 * r.n_kv_full_avg * 576.0 + 18.0 * r.n_kv_slide_avg * 576.0) / kMiB;
        r.bytes_tok_mib = weight_mib + kv_mib;
        const double bytes_tok = r.bytes_tok_mib * kMiB;
        r.eff_gbps = bytes_tok / (r.ms_tok_evt * 1e-3) / 1e9;
        r.ceil_144 = bytes_tok / (kRooflineRealGBs * 1e9);
        r.ceil_192 = bytes_tok / (kRooflinePeakGBs * 1e9);
        r.free_after_prefill_mib = free_after_prefill_mib;
        r.free_after_decode_mib = free_after_decode_mib;
        const double peak_used_mib = (static_cast<double>(total_gpu) - min_free) / kMiB;
        r.peak_used_mib = peak_used_mib;
        if (peak_used_mib > 5276.0) peak_ok = false;

        char row[1024];
        std::snprintf(row, sizeof(row),
                      "| %d | %d | %d | %.0f / %.0f | %.2f | %.1f | %.2f | %.2f | %.3f | %.3f | "
                      "%.1f | %.1f | %.1f | %s | %.1f |",
                      ctx, prefill_len, steps, r.n_kv_full_avg, r.n_kv_slide_avg, r.prefill_ms,
                      r.prefill_tok_s, r.tok_s_evt, r.tok_s_wall, r.ms_tok_evt, r.bytes_tok_mib,
                      r.eff_gbps, r.ceil_144, r.ceil_192, fp16 ? "f16" : "f32", peak_used_mib);
        emit_md(row);

        std::printf("RESULT ctx=%d prefill_tokens=%d steps=%d trials=%d n_kv_full=%.1f "
                    "n_kv_slide=%.1f prefill_ms=%.4f prefill_tok_s=%.2f ms_tok=%.5f tok_s=%.2f "
                    "ms_tok_wall=%.5f wall_tok_s=%.2f ms_tok_min=%.5f ms_tok_max=%.5f "
                    "bytes_tok_mib=%.4f eff_gbps=%.2f ceil_144=%.2f ceil_192=%.2f router=%s "
                    "peak_used_mib=%.1f\n",
                    ctx, prefill_len, steps, trials, r.n_kv_full_avg, r.n_kv_slide_avg,
                    r.prefill_ms, r.prefill_tok_s, r.ms_tok_evt, r.tok_s_evt, r.ms_tok_wall,
                    r.tok_s_wall, r.ms_tok_min, r.ms_tok_max, r.bytes_tok_mib, r.eff_gbps,
                    r.ceil_144, r.ceil_192, fp16 ? "f16" : "f32", peak_used_mib);
        std::printf("VRAM ctx=%d free_after_prefill_mib=%.1f free_after_decode_mib=%.1f "
                    "peak_used_mib=%.1f\n",
                    ctx, free_after_prefill_mib, free_after_decode_mib, peak_used_mib);
        std::fflush(stdout);
        eng->reset();
    }

    const double total_mib = static_cast<double>(total_gpu) / kMiB;
    const double peak_used_final = total_mib - min_free / kMiB;
    std::printf("VRAM_SUMMARY total_gpu_mib=%.1f free_before_init_mib=%.1f "
                "free_after_init_mib=%.1f final_min_free_mib=%.1f peak_used_mib=%.1f "
                "engine_total_mib=%.3f cap_engine_mib=5120.0 cap_peak_mib=5276.0 "
                "engine_ok=%d peak_ok=%d\n",
                total_mib, static_cast<double>(free_init) / kMiB, free_after_init_mib,
                static_cast<double>(min_free) / kMiB, peak_used_final, engine_total_mib,
                engine_total_mib <= 5120.0 ? 1 : 0, peak_ok ? 1 : 0);

    if (!out_md_path.empty()) {
        FILE* f = std::fopen(out_md_path.c_str(), "wb");
        if (f) {
            std::fprintf(f, "# bench_model results (router=%s, steps=%d, trials=%d, warmup=%d)\n\n",
                         fp16 ? "f16" : "f32", steps, trials_req, warmup);
            std::fprintf(f, "- copy baseline: %.2f GB/s (128 MiB D2D cudaMemcpy)\n", copy_gbps);
            std::fprintf(f, "- engine total: %.3f MiB (plan match: %s), peak VRAM: %.1f MiB\n\n",
                         engine_total_mib, rep.total_bytes == plan.total_bytes ? "yes" : "NO",
                         peak_used_final);
            for (const std::string& line : md_lines) std::fprintf(f, "%s\n", line.c_str());
            std::fclose(f);
        } else {
            std::fprintf(stderr, "bench_model: cannot write %s\n", out_md_path.c_str());
            cudaStreamDestroy(stream);
            return 1;
        }
    }

    const bool ok = all_ok && rep.total_bytes == plan.total_bytes &&
                    engine_total_mib <= 5120.0 && peak_ok;
    if (!ok) {
        std::fprintf(stderr, "bench_model: WARNING: budget/plan check failed "
                             "(engine_ok=%d peak_ok=%d plan_match=%d)\n",
                     engine_total_mib <= 5120.0 ? 1 : 0, peak_ok ? 1 : 0,
                     rep.total_bytes == plan.total_bytes ? 1 : 0);
    }
    cudaStreamDestroy(stream);
    return ok ? 0 : 1;
}

void usage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --model <gguf>            model path (default: built-in test model)\n"
        "  --router f32|f16          router weight format (default f32)\n"
        "  --tokens <json>           prompt token IDs {\"tokens\":[...]} or [...]\n"
        "  --steps <N>               generated steps (default 64)\n"
        "  --dump-engine <file>      write MPLOGv1 logits dump (alias: --out)\n"
        "  --out <file>              dump file in dump mode / markdown report in sweep mode\n"
        "  --ctx <N>                 single sweep context point (0,4096,16384,32768,65536)\n"
        "  --sweep                   run the full context sweep (default)\n"
        "  --max-ctx <N>             engine max_context (default 65536)\n"
        "  --trials <N>              timed decode trials (default 3)\n"
        "  --warmup <N>              warmup decode steps (default 10)\n"
        "  --debug-sync              enable EngineOptions::debug_sync\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    if (maple_test::arg_present(argc, argv, "--help") ||
        maple_test::arg_present(argc, argv, "-h")) {
        usage(argv[0]);
        return 0;
    }
    if (!maple_test::cuda_available()) {
        std::printf("bench_model: no CUDA device available, skipping\n");
        return 0;
    }

    const std::string model_path = maple_test::arg_value(argc, argv, "--model",
                                                         maple_test::model_path());
    const bool fp16 = use_fp16_router(argc, argv);
    int steps = 64, max_ctx = maple::kMaxPrefillChunk * 128;  // 65536
    int trials = 3, warmup = 10;
    arg_to_int(argc, argv, "--steps", &steps);
    arg_to_int(argc, argv, "--max-ctx", &max_ctx);
    arg_to_int(argc, argv, "--trials", &trials);
    arg_to_int(argc, argv, "--warmup", &warmup);
    if (max_ctx <= 0 || max_ctx > 65536) max_ctx = 65536;
    const bool debug_sync = maple_test::arg_present(argc, argv, "--debug-sync");

    std::string tokens_path = maple_test::arg_value(argc, argv, "--tokens");
    std::string dump_path = maple_test::arg_value(argc, argv, "--dump-engine");
    std::string out_path = maple_test::arg_value(argc, argv, "--out");
    const std::string ctx_arg = maple_test::arg_value(argc, argv, "--ctx");
    const bool sweep_flag = maple_test::arg_present(argc, argv, "--sweep");
    if (dump_path.empty() && !tokens_path.empty() && !out_path.empty() && !sweep_flag &&
        ctx_arg.empty()) {
        dump_path = out_path;
    }

    if (!dump_path.empty()) {
        if (tokens_path.empty()) {
            std::fprintf(stderr, "bench_model: --dump-engine requires --tokens\n");
            return 1;
        }
        return run_dump(model_path, tokens_path, dump_path, steps, max_ctx, fp16, debug_sync);
    }
    if (!tokens_path.empty() && ctx_arg.empty() && !sweep_flag) {
        // --tokens with --out but no --dump-engine was routed to dump above;
        // with no output target, fall through to sweep using the prompt.
    }

    std::vector<int32_t> prompt_file;
    if (!tokens_path.empty()) {
        const std::vector<uint8_t> raw = maple_test::read_file(tokens_path);
        const std::string text(raw.begin(), raw.end());
        if (!maple_test::parse_token_json(text, &prompt_file)) {
            std::fprintf(stderr, "bench_model: failed to parse tokens JSON %s\n",
                         tokens_path.c_str());
            return 1;
        }
        for (int32_t t : prompt_file) {
            if (t < 0 || t >= maple::kVocabSize) {
                std::fprintf(stderr, "bench_model: token id %d out of range\n", t);
                return 1;
            }
        }
    }

    std::vector<int> ctx_list;
    if (!ctx_arg.empty()) {
        ctx_list.push_back(std::atoi(ctx_arg.c_str()));
    } else {
        for (int c : {0, 4096, 16384, 32768, 65536}) {
            if (c <= max_ctx) ctx_list.push_back(c);
        }
    }
    return run_sweep(model_path, fp16, max_ctx, steps, warmup, trials, ctx_list,
                     prompt_file.empty() ? nullptr : &prompt_file, debug_sync, out_path);
}
