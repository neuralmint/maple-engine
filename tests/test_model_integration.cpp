// L2 model integration tests:
//   * Engine::decode short prompt greedy 64 tokens; reset() determinism
//     (bit-identical logits across the whole repeat).
//   * Engine::prefill chunking lengths 1,7,511,512,513,1024,4096,16384,65536;
//     boundary logits finite; overflow returns false with a message.
//   * Prefill vs decode equivalence (mean abs <= 1e-2, greedy 32 tokens
//     equal); chunked vs single-call continuity at 1024/4096 boundaries.
//   * Router FP16 toggle: loads/runs, VRAM report 24 MiB lower, divergence
//     statistics vs FP32.
//   * Error paths: missing/corrupt/wrong-arch GGUF, missing tensors,
//     VRAM preflight below requirement + 64 MiB.
#include "test_util.h"

#include "config.h"
#include "engine.h"
#include "gguf.h"
#include "router.h"
#include "weights.h"
#include "workspace.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using maple::Engine;
using maple::EngineOptions;
using maple::MemoryReport;
using maple::ModelConfig;
using maple::RouterFormat;

constexpr uint64_t kMiB = 1048576ull;
constexpr int kVocab = maple::kVocabSize;

std::vector<int32_t> make_tokens(int n, uint64_t seed) {
    maple_test::Rng rng(seed);
    std::vector<int32_t> tokens(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) tokens[static_cast<size_t>(i)] = rng.range(kVocab);
    return tokens;
}

bool all_finite(const float* p, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

int argmax_lowest_id(const float* p, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (p[i] > p[best]) best = i;
    }
    return best;
}

double mean_abs_diff(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    return s / static_cast<double>(n);
}

void check_memory_report_shape(const MemoryReport& rep, const ModelConfig& cfg, RouterFormat fmt,
                               const char* tag) {
    const auto plan = maple::plan_memory(cfg, fmt);
    const auto wplan = maple::plan_weights(cfg, fmt);
    const auto kvplan = maple::plan_kv_cache(cfg);
    CHECK_MSG(rep.weights_bytes == wplan.total_bytes, tag);
    CHECK_MSG(rep.kv_bytes == kvplan.total_bytes, tag);
    CHECK_MSG(rep.scratch_alloc_bytes == maple::Workspace::compute_bytes(cfg), tag);
    CHECK_MSG(rep.fa_pool_reserve_bytes == maple::kFaPoolReserveBytes, tag);
    CHECK_MSG(rep.state_bytes == maple::kHostStateReserveBytes, tag);
    CHECK_MSG(rep.total_bytes == plan.total_bytes, tag);
    CHECK_MSG(rep.total_bytes == rep.weights_bytes + rep.kv_bytes + rep.scratch_alloc_bytes +
                                     rep.fa_pool_reserve_bytes + rep.state_bytes,
              tag);
    CHECK_MSG(rep.total_bytes <= 5120ull * kMiB, tag);
    CHECK_MSG(rep.free_vram_after_init_bytes <= rep.free_vram_at_init_bytes, tag);
}

std::unique_ptr<Engine> create_engine(const std::string& path, RouterFormat fmt, bool debug_sync,
                                      std::string* err) {
    EngineOptions opt;
    opt.model_path = path;
    opt.router_format = fmt;
    opt.max_context = maple::kDefaultMaxCtx;
    opt.debug_sync = debug_sync;
    opt.print_memory = false;
    return Engine::create(opt, err);
}

// ---------------------------------------------------------------------------
// Decode + reset determinism
// ---------------------------------------------------------------------------
void test_decode_and_reset(Engine& eng, std::vector<float>* first_prompt_logits,
                           std::vector<int32_t>* first_prompt) {
    maple_test::Rng rng(0x1A2B3C4DULL);
    const int P = 16;
    std::vector<int32_t> prompt(P);
    for (int i = 0; i < P; ++i) prompt[static_cast<size_t>(i)] = rng.range(kVocab);
    *first_prompt = prompt;

    std::string err;
    CHECK_MSG(eng.prefill(prompt.data(), P, 0, &err), err.c_str());
    CHECK_EQ(eng.n_past(), P);
    const float* initial = eng.host_logits();
    CHECK(initial != nullptr);
    CHECK_MSG(all_finite(initial, kVocab), "prompt logits finite");
    first_prompt_logits->assign(initial, initial + kVocab);

    // Generate 64 greedy tokens, retaining every step's logits for the
    // reset-determinism bit-exact check.
    const int kSteps = 64;
    std::vector<int32_t> seq(static_cast<size_t>(kSteps));
    std::vector<float> step_logits(static_cast<size_t>(kSteps) * kVocab);
    for (int s = 0; s < kSteps; ++s) {
        const float* l = eng.host_logits();
        CHECK_MSG(all_finite(l, kVocab), "decode logits finite");
        const int tok = argmax_lowest_id(l, kVocab);
        seq[static_cast<size_t>(s)] = tok;
        std::memcpy(step_logits.data() + static_cast<size_t>(s) * kVocab, l,
                    static_cast<size_t>(kVocab) * sizeof(float));
        err.clear();
        CHECK_MSG(eng.decode(tok, eng.n_past(), &err), err.c_str());
        CHECK_EQ(eng.n_past(), P + s + 1);
    }
    CHECK_MSG(all_finite(eng.host_logits(), kVocab), "final decode logits finite");

    // Reset and repeat: initial logits and every generated-step logits must be
    // bit-identical, and greedy tokens identical.
    eng.reset();
    CHECK_EQ(eng.n_past(), 0);
    err.clear();
    CHECK_MSG(eng.prefill(prompt.data(), P, 0, &err), err.c_str());
    CHECK_MSG(std::memcmp(eng.host_logits(), first_prompt_logits->data(),
                          static_cast<size_t>(kVocab) * sizeof(float)) == 0,
              "reset determinism: prompt logits bit-identical");
    for (int s = 0; s < kSteps; ++s) {
        const int tok = argmax_lowest_id(eng.host_logits(), kVocab);
        CHECK_EQ(tok, seq[static_cast<size_t>(s)]);
        const bool same = std::memcmp(eng.host_logits(),
                                      step_logits.data() + static_cast<size_t>(s) * kVocab,
                                      static_cast<size_t>(kVocab) * sizeof(float)) == 0;
        CHECK_MSG(same, "reset determinism: step logits bit-identical");
        err.clear();
        CHECK_MSG(eng.decode(tok, eng.n_past(), &err), err.c_str());
    }
    eng.reset();
}

// ---------------------------------------------------------------------------
// Prefill chunking
// ---------------------------------------------------------------------------
void test_prefill_chunking(Engine& eng) {
    const ModelConfig& cfg = eng.config();
    const bool fast = std::getenv("MAPLE_TEST_FAST") != nullptr;
    std::vector<int> lengths = {1, 7, 511, 512, 513, 1024, 4096, 16384, 65536};
    if (fast) {
        lengths = {1, 7, 511, 512, 513, 1024, 4096};
        std::printf("test_model_integration: MAPLE_TEST_FAST set, skipping 16384/65536 prefill\n");
    }

    for (int L : lengths) {
        std::vector<int32_t> tokens = make_tokens(L, 0x5100ULL + static_cast<uint64_t>(L));
        std::string err;
        eng.reset();
        const bool ok = eng.prefill(tokens.data(), L, 0, &err);
        CHECK_MSG(ok, err.c_str());
        if (!ok) {
            std::fprintf(stderr, "prefill L=%d failed: %s\n", L, err.c_str());
            continue;
        }
        CHECK_EQ(eng.n_past(), L);
        const float* l = eng.host_logits();
        CHECK_MSG(l != nullptr && all_finite(l, kVocab), "prefill final logits finite");
        CHECK_MSG(argmax_lowest_id(l, kVocab) >= 0, "prefill greedy argmax valid");

        // Explicit chunk boundary prefill for 513/1024/4096; compare final
        // logits to the single call and check every boundary is finite.
        if (L == 513 || L == 1024 || L == 4096) {
            std::vector<float> single_logits(l, l + kVocab);
            const int single_greedy = argmax_lowest_id(single_logits.data(), kVocab);

            eng.reset();
            int pos = 0;
            bool chunk_ok = true;
            while (pos < L) {
                const int cnt = std::min(maple::kMaxPrefillChunk, L - pos);
                err.clear();
                if (!eng.prefill(tokens.data() + pos, cnt, pos, &err)) {
                    chunk_ok = false;
                    break;
                }
                CHECK_EQ(eng.n_past(), pos + cnt);
                CHECK_MSG(eng.host_logits() != nullptr &&
                              all_finite(eng.host_logits(), kVocab),
                          "chunk boundary logits finite");
                pos += cnt;
            }
            CHECK_MSG(chunk_ok, "explicit chunked prefill succeeds");
            if (chunk_ok) {
                const float* cl = eng.host_logits();
                const double mad = mean_abs_diff(cl, single_logits.data(), kVocab);
                CHECK_MSG(mad <= 1e-2, "explicit chunked vs single prefill logits");
                CHECK_EQ(argmax_lowest_id(cl, kVocab), single_greedy);
            }
        }
    }

    // Context overflow: prefill of max_context+1 tokens returns false with a
    // message and leaves n_past unchanged (0). Engine remains usable.
    eng.reset();
    const int too_many = cfg.max_context + 1;
    std::vector<int32_t> overflow = make_tokens(too_many, 0x7777ULL);
    std::string err = "sentinel";
    const bool ok = eng.prefill(overflow.data(), too_many, 0, &err);
    CHECK_MSG(!ok, "context overflow prefill rejected");
    CHECK_MSG(!err.empty(), "context overflow has error message");
    CHECK_EQ(eng.n_past(), 0);
    // Negative / invalid count is also rejected cleanly.
    err.clear();
    CHECK_MSG(!eng.prefill(overflow.data(), -1, 0, &err), "negative token count rejected");
    CHECK_MSG(!err.empty(), "negative token count message");
    err.clear();
    CHECK_MSG(eng.prefill(overflow.data(), 1, 0, &err), err.c_str());
    CHECK_EQ(eng.n_past(), 1);
    eng.reset();
}

// ---------------------------------------------------------------------------
// Prefill vs decode equivalence
// ---------------------------------------------------------------------------
void test_prefill_decode_equivalence(Engine& eng) {
    const int P = 24;
    std::vector<int32_t> prompt = make_tokens(P, 0xE0117ULL);
    std::string err;

    // Path 1: prefill prompt, capture logits, generate 32 greedy tokens.
    eng.reset();
    CHECK_MSG(eng.prefill(prompt.data(), P, 0, &err), err.c_str());
    std::vector<float> prefill_logits(eng.host_logits(), eng.host_logits() + kVocab);
    const int prefill_greedy = argmax_lowest_id(prefill_logits.data(), kVocab);
    std::vector<int32_t> seq_prefill;
    for (int s = 0; s < 32; ++s) {
        const int tok = argmax_lowest_id(eng.host_logits(), kVocab);
        seq_prefill.push_back(tok);
        err.clear();
        CHECK_MSG(eng.decode(tok, eng.n_past(), &err), err.c_str());
    }
    CHECK_EQ(eng.n_past(), P + 32);

    // Path 2: feed the prompt with decode() one token at a time, capture
    // logits, generate 32 greedy tokens.
    eng.reset();
    for (int i = 0; i < P; ++i) {
        err.clear();
        CHECK_MSG(eng.decode(prompt[static_cast<size_t>(i)], i, &err), err.c_str());
    }
    std::vector<float> decode_logits(eng.host_logits(), eng.host_logits() + kVocab);
    const int decode_greedy = argmax_lowest_id(decode_logits.data(), kVocab);
    const double mad = mean_abs_diff(prefill_logits.data(), decode_logits.data(), kVocab);
    CHECK_MSG(mad <= 1e-2, "prefill vs decode mean abs diff <= 1e-2");
    CHECK_EQ(prefill_greedy, decode_greedy);
    std::vector<int32_t> seq_decode;
    for (int s = 0; s < 32; ++s) {
        const int tok = argmax_lowest_id(eng.host_logits(), kVocab);
        seq_decode.push_back(tok);
        err.clear();
        CHECK_MSG(eng.decode(tok, eng.n_past(), &err), err.c_str());
    }
    bool seq_same = seq_prefill.size() == seq_decode.size();
    for (size_t i = 0; i < seq_prefill.size() && seq_same; ++i) {
        seq_same = seq_prefill[i] == seq_decode[i];
    }
    CHECK_MSG(seq_same, "prefill vs decode greedy 32 tokens equal");
    if (!seq_same) {
        std::fprintf(stderr, "greedy seq mismatch: prefill[0]=%d decode[0]=%d\n",
                     seq_prefill.empty() ? -1 : seq_prefill[0],
                     seq_decode.empty() ? -1 : seq_decode[0]);
    }

    // Switching prefill -> decode at 1024/4096 boundaries: single-call vs
    // chunked prefill logits/greedy continuity over 4 decode steps.
    const int bounds[] = {1024, 4096};
    for (int L : bounds) {
        std::vector<int32_t> toks = make_tokens(L, 0x9000ULL + static_cast<uint64_t>(L));
        eng.reset();
        err.clear();
        CHECK_MSG(eng.prefill(toks.data(), L, 0, &err), err.c_str());
        std::vector<float> la(eng.host_logits(), eng.host_logits() + kVocab);
        std::vector<int32_t> sa;
        for (int s = 0; s < 4; ++s) {
            const int tok = argmax_lowest_id(eng.host_logits(), kVocab);
            sa.push_back(tok);
            err.clear();
            CHECK_MSG(eng.decode(tok, eng.n_past(), &err), err.c_str());
        }

        eng.reset();
        int pos = 0;
        while (pos < L) {
            const int cnt = std::min(maple::kMaxPrefillChunk, L - pos);
            err.clear();
            const bool ok = eng.prefill(toks.data() + pos, cnt, pos, &err);
            CHECK_MSG(ok, err.c_str());
            if (!ok) break;
            CHECK_MSG(eng.host_logits() != nullptr && all_finite(eng.host_logits(), kVocab),
                      "boundary logits finite");
            pos += cnt;
        }
        std::vector<float> lb(eng.host_logits(), eng.host_logits() + kVocab);
        CHECK_MSG(mean_abs_diff(la.data(), lb.data(), kVocab) <= 1e-2,
                  "chunked vs single logits at boundary");
        std::vector<int32_t> sb;
        for (int s = 0; s < 4; ++s) {
            const int tok = argmax_lowest_id(eng.host_logits(), kVocab);
            sb.push_back(tok);
            err.clear();
            CHECK_MSG(eng.decode(tok, eng.n_past(), &err), err.c_str());
        }
        CHECK_MSG(sa == sb, "prefill->decode continuity at boundary");
    }
    eng.reset();
}

// ---------------------------------------------------------------------------
// Router FP16 toggle
// ---------------------------------------------------------------------------
void test_router_fp16(const MemoryReport& rep_fp32, const ModelConfig& cfg,
                      const std::vector<float>& fp32_logits,
                      const std::vector<int32_t>& prompt) {
    std::string err;
    std::unique_ptr<Engine> eng = create_engine(maple_test::model_path(),
                                                RouterFormat::F16_F32Accum, false, &err);
    CHECK_MSG(eng != nullptr, ("FP16 router engine create failed: " + err).c_str());
    if (!eng) return;

    const MemoryReport& rep = eng->memory_report();
    check_memory_report_shape(rep, cfg, RouterFormat::F16_F32Accum, "fp16 memory report");
    CHECK_EQ(rep_fp32.total_bytes - rep.total_bytes, 24ull * kMiB);
    CHECK_EQ(rep_fp32.weights_bytes - rep.weights_bytes, 24ull * kMiB);
    CHECK_EQ(rep_fp32.kv_bytes, rep.kv_bytes);
    CHECK_EQ(rep_fp32.scratch_alloc_bytes, rep.scratch_alloc_bytes);

    // Peak GPU usage at init must stay under the 5276 MiB budget target.
    size_t free_now = 0, total_gpu = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_now, &total_gpu));
    const uint64_t used = static_cast<uint64_t>(total_gpu) - static_cast<uint64_t>(free_now);
    CHECK_MSG(used <= 5276ull * kMiB, "peak VRAM after init <= 5276 MiB");

    err.clear();
    CHECK_MSG(eng->prefill(prompt.data(), static_cast<int>(prompt.size()), 0, &err),
              err.c_str());
    const float* l = eng->host_logits();
    CHECK_MSG(l != nullptr && all_finite(l, kVocab), "FP16 router prompt logits finite");
    if (l) {
        double sum = 0.0, mx = 0.0;
        for (int i = 0; i < kVocab; ++i) {
            const double d = std::fabs(static_cast<double>(l[i]) - fp32_logits[i]);
            sum += d;
            mx = std::max(mx, d);
        }
        const double mean = sum / kVocab;
        const int top_fp16 = argmax_lowest_id(l, kVocab);
        const int top_fp32 = argmax_lowest_id(fp32_logits.data(), kVocab);
        std::printf(
            "test_model_integration: router FP16 vs FP32: mean_abs=%.6g max_abs=%.6g "
            "top1 %d vs %d %s\n",
            mean, mx, top_fp16, top_fp32, top_fp16 == top_fp32 ? "match" : "DIFF");
        CHECK_MSG(mean <= 0.10, "FP16 router mean abs divergence <= 0.10 on short prompt");
        // Generate a few tokens to prove decode runs in FP16-router mode.
        for (int s = 0; s < 4; ++s) {
            const int tok = argmax_lowest_id(eng->host_logits(), kVocab);
            err.clear();
            CHECK_MSG(eng->decode(tok, eng->n_past(), &err), err.c_str());
            CHECK_MSG(all_finite(eng->host_logits(), kVocab), "FP16 router decode finite");
        }
    }
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_f32(std::vector<uint8_t>& b, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    put_u32(b, u);
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put_u64(b, static_cast<uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}
void put_kv_header(std::vector<uint8_t>& b, const char* key, uint32_t type) {
    put_str(b, key);
    put_u32(b, type);
}
void kv_u32(std::vector<uint8_t>& b, const char* key, uint32_t v) {
    put_kv_header(b, key, 4);
    put_u32(b, v);
}
void kv_f32(std::vector<uint8_t>& b, const char* key, float v) {
    put_kv_header(b, key, 6);
    put_f32(b, v);
}
void kv_bool(std::vector<uint8_t>& b, const char* key, bool v) {
    put_kv_header(b, key, 7);
    b.push_back(v ? 1 : 0);
}
void kv_str(std::vector<uint8_t>& b, const char* key, const std::string& v) {
    put_kv_header(b, key, 8);
    put_str(b, v);
}
void kv_bool_arr(std::vector<uint8_t>& b, const char* key, const std::vector<uint8_t>& vals) {
    put_kv_header(b, key, 9);
    put_u32(b, 7);
    put_u64(b, vals.size());
    for (uint8_t v : vals) b.push_back(v ? 1 : 0);
}
void kv_f32_arr(std::vector<uint8_t>& b, const char* key, const std::vector<float>& vals) {
    put_kv_header(b, key, 9);
    put_u32(b, 6);
    put_u64(b, vals.size());
    for (float v : vals) put_f32(b, v);
}

bool write_synth_gguf(const std::string& path, bool maple_arch) {
    struct KvCount {
        std::vector<uint8_t> bytes;
        uint64_t n = 0;
    };
    std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;
    auto add = [&](std::vector<uint8_t> kv) {
        // Key is the first string; not needed for counting beyond n.
        entries.emplace_back("", std::move(kv));
    };
    auto kv_u32_e = [&](const char* k, uint32_t v) {
        std::vector<uint8_t> t;
        kv_u32(t, k, v);
        add(std::move(t));
    };
    auto kv_f32_e = [&](const char* k, float v) {
        std::vector<uint8_t> t;
        kv_f32(t, k, v);
        add(std::move(t));
    };
    auto kv_bool_e = [&](const char* k, bool v) {
        std::vector<uint8_t> t;
        kv_bool(t, k, v);
        add(std::move(t));
    };
    auto kv_str_e = [&](const char* k, const std::string& v) {
        std::vector<uint8_t> t;
        kv_str(t, k, v);
        add(std::move(t));
    };
    auto kv_ba_e = [&](const char* k, const std::vector<uint8_t>& v) {
        std::vector<uint8_t> t;
        kv_bool_arr(t, k, v);
        add(std::move(t));
    };
    auto kv_fa_e = [&](const char* k, const std::vector<float>& v) {
        std::vector<uint8_t> t;
        kv_f32_arr(t, k, v);
        add(std::move(t));
    };

    kv_str_e("general.architecture", maple_arch ? "maple" : "llama");
    if (maple_arch) {
        kv_u32_e("general.file_type", 36);
        kv_u32_e("general.quantization_version", 2);
        kv_u32_e("maple.block_count", 24);
        kv_u32_e("maple.embedding_length", 2048);
        kv_u32_e("maple.feed_forward_length", 4096);
        kv_u32_e("maple.attention.head_count", 16);
        kv_u32_e("maple.attention.head_count_kv", 4);
        kv_u32_e("maple.attention.key_length", 128);
        kv_u32_e("maple.attention.value_length", 128);
        kv_u32_e("maple.attention.sliding_window", 512);
        kv_u32_e("maple.context_length", 131072);
        kv_u32_e("maple.rope.dimension_count", 64);
        kv_f32_e("maple.rope.freq_base", 10000.0f);
        kv_f32_e("maple.attention.layer_norm_rms_epsilon", 1e-6f);
        kv_u32_e("maple.expert_count", 256);
        kv_u32_e("maple.expert_used_count", 8);
        kv_u32_e("maple.expert_feed_forward_length", 512);
        kv_u32_e("maple.expert_gating_func", 1);
        kv_f32_e("maple.expert_weights_scale", 1.0f);
        kv_bool_e("maple.expert_weights_norm", true);
        kv_u32_e("maple.vocab_size", static_cast<uint32_t>(kVocab));
        std::vector<uint8_t> pattern(24, 1);
        for (int l : {3, 7, 11, 15, 19, 23}) pattern[static_cast<size_t>(l)] = 0;
        kv_ba_e("maple.attention.sliding_window_pattern", pattern);
        kv_fa_e("maple.swiglu_clamp_exp", std::vector<float>(24, 7.0f));
        kv_str_e("tokenizer.ggml.model", "gpt2");
        kv_str_e("tokenizer.ggml.pre", "qwen2");
        kv_bool_e("tokenizer.ggml.add_bos_token", false);
        kv_u32_e("tokenizer.ggml.bos_token_id", 151643);
        kv_u32_e("tokenizer.ggml.eos_token_id", 151645);
        kv_u32_e("tokenizer.ggml.padding_token_id", 151643);
    }

    std::vector<uint8_t> file;
    file.insert(file.end(), {'G', 'G', 'U', 'F'});
    put_u32(file, 3);                 // version
    put_u64(file, 0);                 // tensor count
    put_u64(file, entries.size());    // kv count
    for (auto& e : entries) file.insert(file.end(), e.second.begin(), e.second.end());
    // Pad the data section start to 32 bytes and leave 32 zero bytes.
    while ((file.size() % 32) != 0) file.push_back(0);
    for (int i = 0; i < 32; ++i) file.push_back(0);
    return maple_test::write_file(path, file.data(), file.size());
}

void test_error_paths(const ModelConfig& cfg) {
    std::string err;

    // Missing file.
    err = "sentinel";
    std::unique_ptr<Engine> eng = create_engine("/tmp/opencode/does_not_exist_maple.gguf",
                                                RouterFormat::FP32, false, &err);
    CHECK_MSG(eng == nullptr, "missing model rejected");
    CHECK_MSG(!err.empty(), "missing model error message");

    // Corrupt/truncated file.
    {
        const std::string src = maple_test::model_path();
        std::ifstream in(src, std::ios::binary);
        std::vector<uint8_t> head(256);
        if (in) in.read(reinterpret_cast<char*>(head.data()), 256);
        const std::string bad = "/tmp/opencode/maple_truncated_test.gguf";
        CHECK(maple_test::write_file(bad, head.data(), head.size()));
        err.clear();
        eng = create_engine(bad, RouterFormat::FP32, false, &err);
        CHECK_MSG(eng == nullptr, "truncated model rejected");
        CHECK_MSG(!err.empty(), "truncated model error message");
        std::remove(bad.c_str());
    }

    // Wrong architecture and minimal maple metadata with no tensors.
    const std::string wrong_arch = "/tmp/opencode/maple_wrong_arch_test.gguf";
    const std::string no_tensors = "/tmp/opencode/maple_no_tensors_test.gguf";
    CHECK(write_synth_gguf(wrong_arch, false));
    CHECK(write_synth_gguf(no_tensors, true));

    err.clear();
    eng = create_engine(wrong_arch, RouterFormat::FP32, false, &err);
    CHECK_MSG(eng == nullptr, "wrong architecture rejected");
    CHECK_MSG(!err.empty(), "wrong architecture error message");

    err.clear();
    eng = create_engine(no_tensors, RouterFormat::FP32, false, &err);
    CHECK_MSG(eng == nullptr, "missing tensors model rejected");
    CHECK_MSG(!err.empty(), "missing tensors error message");

    // Direct weights uploader negative: minimal GGUF has zero tensors, so
    // upload_weights must fail cleanly and leave arena null.
    {
        std::string e2;
        auto gg = maple::GgufFile::open(no_tensors, &e2);
        if (gg) {
            ModelConfig syn_cfg;
            std::string ce;
            if (ModelConfig::load(no_tensors, &syn_cfg, &ce)) {
                uint8_t* arena = nullptr;
                maple::ModelWeights mw{};
                const bool ok = maple::upload_weights(*gg, syn_cfg, RouterFormat::FP32, &arena,
                                                      &mw, &e2);
                CHECK_MSG(!ok, "upload_weights rejects missing tensors");
                CHECK_MSG(!e2.empty(), "upload_weights missing tensor message");
                if (arena) maple::free_weights(arena);
            } else {
                CHECK_MSG(!ce.empty(), "minimal GGUF rejected with message");
            }
        } else {
            CHECK_MSG(!e2.empty(), "minimal GGUF open failed with message");
        }
    }
    std::remove(wrong_arch.c_str());
    std::remove(no_tensors.c_str());

    // VRAM preflight below requirement + 64 MiB: allocate a hog buffer so free
    // VRAM is below plan.total_bytes + 64 MiB; Engine::create must fail cleanly.
    {
        const auto plan = maple::plan_memory(cfg, RouterFormat::FP32);
        size_t free_b = 0, total = 0;
        if (cudaMemGetInfo(&free_b, &total) == cudaSuccess) {
            const uint64_t margin = 64ull * kMiB;
            if (static_cast<uint64_t>(free_b) > plan.total_bytes + margin + 64ull * kMiB) {
                const size_t leave = static_cast<size_t>(plan.total_bytes + 32ull * kMiB);
                const size_t hog = free_b > leave ? free_b - leave : 0;
                void* hog_ptr = nullptr;
                const cudaError_t alloc_e = cudaMalloc(&hog_ptr, hog);
                if (alloc_e == cudaSuccess) {
                    size_t free_before_fail = 0, total2 = 0;
                    cudaMemGetInfo(&free_before_fail, &total2);
                    err.clear();
                    eng = create_engine(maple_test::model_path(), RouterFormat::FP32, false,
                                        &err);
                    CHECK_MSG(eng == nullptr, "VRAM preflight rejects insufficient free VRAM");
                    CHECK_MSG(!err.empty(), "VRAM preflight error message");
                    eng.reset();
                    size_t free_after_fail = 0, total3 = 0;
                    cudaMemGetInfo(&free_after_fail, &total3);
                    const long long leaked =
                        static_cast<long long>(free_before_fail) -
                        static_cast<long long>(free_after_fail);
                    CHECK_MSG(leaked <= 16ll * static_cast<long long>(kMiB),
                              "failed engine create leaks no partial GPU memory");
                    cudaFree(hog_ptr);
                } else {
                    cudaGetLastError();
                    std::printf("test_model_integration: skipped VRAM preflight hog test "
                                "(alloc failed)\n");
                }
            } else {
                std::printf("test_model_integration: skipped VRAM preflight hog test "
                            "(insufficient free headroom to construct case)\n");
            }
        }
    }
    cudaGetLastError();
}

}  // namespace

int main() {
    if (!maple_test::cuda_available()) {
        std::printf("test_model_integration: no CUDA device available, skipping\n");
        return 0;
    }
    if (!maple_test::file_exists(maple_test::model_path())) {
        std::fprintf(stderr, "test_model_integration: model not found: %s\n",
                     maple_test::model_path().c_str());
        return 1;
    }

    std::string err;
    std::unique_ptr<Engine> eng = create_engine(maple_test::model_path(), RouterFormat::FP32,
                                                false, &err);
    if (!eng) {
        std::fprintf(stderr, "Engine::create failed: %s\n", err.c_str());
        return 1;
    }
    const ModelConfig cfg = eng->config();
    const MemoryReport rep_fp32 = eng->memory_report();
    check_memory_report_shape(rep_fp32, cfg, RouterFormat::FP32, "fp32 memory report");
    {
        size_t free_now = 0, total_gpu = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_now, &total_gpu));
        if (total_gpu > 0) {
            const uint64_t used = static_cast<uint64_t>(total_gpu) -
                                  static_cast<uint64_t>(free_now);
            CHECK_MSG(used <= 5276ull * kMiB, "peak VRAM after init <= 5276 MiB");
        }
    }

    std::vector<float> fp32_short_logits;
    std::vector<int32_t> fp32_prompt;
    test_decode_and_reset(*eng, &fp32_short_logits, &fp32_prompt);
    CHECK_CUDA(cudaStreamSynchronize(eng->stream()));
    CHECK_CUDA(cudaGetLastError());
    test_prefill_chunking(*eng);
    CHECK_CUDA(cudaStreamSynchronize(eng->stream()));
    CHECK_CUDA(cudaGetLastError());
    test_prefill_decode_equivalence(*eng);
    CHECK_CUDA(cudaStreamSynchronize(eng->stream()));
    CHECK_CUDA(cudaGetLastError());
    // Destroy FP32 engine before creating the FP16 engine so both never
    // coexist in VRAM.
    eng.reset();

    test_router_fp16(rep_fp32, cfg, fp32_short_logits, fp32_prompt);
    test_error_paths(cfg);

    return maple_test::summary("test_model_integration");
}
