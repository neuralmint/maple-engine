// L1 router + MoE tests:
//   * launch_router_fused_decode vs scalar reference (FP32 and F16-stored),
//     tie logits, completion-counter reset, x_q8 sanity.
//   * launch_router_gemm_prefill vs scalar reference, T in {1,7,8,17,64,512}.
//   * launch_moe_plan_prefill vs moe_plan_ref (random, tie, all-same-8,
//     uniform-256, targeted expert counts 0/1/7/8/9/16).
//   * MoE decode gate/up/down vs scalar reference: random, zero activation,
//     one-hot routing, synthetic SwiGLU clamp boundaries.
//   * Grouped MoE prefill gate/up/down/reduce vs decode-equivalent scalar
//     reference for T in {8,17,64,512}, and tile-order independence.
#include "test_util.h"
#include "ref_cpu.h"

#include "router.h"
#include "moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kHidden = maple_ref::kHidden;
constexpr int kExperts = maple_ref::kNumExperts;
constexpr int kTopK = maple_ref::kNumExpertsUsed;
constexpr int kEfn = maple_ref::kExpertFfn;
constexpr size_t kTq1BlockBytes = sizeof(maple_ref::BlockTq1_0);  // 54
constexpr int kExpertBlocks = static_cast<int>(maple_ref::kExpertSliceBytes / kTq1BlockBytes);  // 4096

using ActQ8 = maple::ActQ8;
using maple_ref::BlockTq1_0;
using maple_ref::RefMoETile;

inline maple_ref::ActQ8* ref_act_q8(ActQ8* p) {
    return reinterpret_cast<maple_ref::ActQ8*>(p);
}
inline const maple_ref::ActQ8* ref_act_q8(const ActQ8* p) {
    return reinterpret_cast<const maple_ref::ActQ8*>(p);
}

static_assert(sizeof(maple::ActQ8) == sizeof(maple_ref::ActQ8), "ActQ8 ABI size");
static_assert(sizeof(maple::MoEMeta) == 262144, "MoEMeta ABI size");
static_assert(sizeof(maple::MoETile) == sizeof(RefMoETile), "MoETile ABI size");

// ---------------------------------------------------------------------------
// Generic helpers
// ---------------------------------------------------------------------------
void check_float_vec(const float* got, const float* ref, int n, double rel_gate,
                     double abs_floor, const char* tag) {
    double max_ref = 0.0;
    double max_err = 0.0;
    int worst = -1;
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) ++bad;
        const double e = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (e > max_err) {
            max_err = e;
            worst = i;
        }
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[i])));
    }
    const double limit = std::max(rel_gate * max_ref, abs_floor);
    ++maple_test::g_checks;
    if (bad != 0 || !(max_err <= limit)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "%s: max_err=%.6g limit=%.6g max_ref=%.6g worst=%d bad_finite=%d",
                      tag, max_err, limit, max_ref, worst, bad);
        maple_test::report_failure(__FILE__, __LINE__, tag, buf);
    }
}

void fill_random_tq1(std::vector<BlockTq1_0>& out, size_t n_blocks, maple_test::Rng& rng) {
    out.resize(n_blocks);
    for (size_t b = 0; b < n_blocks; ++b) {
        BlockTq1_0& blk = out[b];
        const uint64_t r0 = rng.next_u64();
        const uint64_t r1 = rng.next_u64();
        for (int i = 0; i < 48; ++i) {
            blk.qs[i] = static_cast<uint8_t>(((i < 8 ? r0 : r1) >> (8 * (i & 7))) & 0xFF);
        }
        const uint64_t r2 = rng.next_u64();
        for (int i = 0; i < 4; ++i) blk.qh[i] = static_cast<uint8_t>((r2 >> (8 * i)) & 0xFF);
        blk.d = maple_ref::fp32_to_fp16(rng.uniform(0.002f, 0.02f));
    }
}

template <typename T>
void upload_async(T* dev, const T* host, size_t n, cudaStream_t stream) {
    if (n) CHECK_CUDA(cudaMemcpyAsync(dev, host, n * sizeof(T), cudaMemcpyHostToDevice, stream));
}

template <typename T>
void download_sync(const T* dev, T* host, size_t n, cudaStream_t stream) {
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (n) CHECK_CUDA(cudaMemcpy(host, dev, n * sizeof(T), cudaMemcpyDeviceToHost));
}

void check_actq8_against_xnorm(const ActQ8* got, const float* xnorm, const char* tag) {
    std::vector<ActQ8> ref(kHidden / 32);
    maple_ref::quantize_actq8_row(xnorm, kHidden, ref_act_q8(ref.data()));
    bool ok = true;
    double max_d_rel = 0.0;
    for (int g = 0; g < kHidden / 32; ++g) {
        const ActQ8& a = got[g];
        const ActQ8& b = ref[g];
        if (!std::isfinite(a.d)) ok = false;
        max_d_rel = std::max(max_d_rel,
                             static_cast<double>(std::fabs(a.d - b.d)) /
                                 std::max(1e-12, static_cast<double>(std::fabs(b.d))));
        int32_t sum = 0;
        for (int i = 0; i < 32; ++i) {
            if (a.x[i] < -127 || a.x[i] > 127) ok = false;
            sum += a.x[i];
            const double va = static_cast<double>(a.d) * a.x[i];
            const double vr = xnorm[g * 32 + i];
            const double bound = 0.51 * static_cast<double>(b.d) +
                                 5e-5 * std::max(1.0, std::fabs(vr)) + 1e-7;
            if (!(std::fabs(va - vr) <= bound)) ok = false;
        }
        if (sum != a.sum) ok = false;
    }
    ++maple_test::g_checks;
    if (!ok || !(max_d_rel <= 2e-4)) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "%s: ok=%d max_d_rel=%.6g", tag, ok ? 1 : 0, max_d_rel);
        maple_test::report_failure(__FILE__, __LINE__, tag, buf);
    }
}

void dequant_moe_act(const ActQ8* act, int n_groups, std::vector<float>& out) {
    out.resize(static_cast<size_t>(n_groups) * 32);
    for (int g = 0; g < n_groups; ++g) {
        for (int i = 0; i < 32; ++i) out[g * 32 + i] = act[g].d * static_cast<float>(act[g].x[i]);
    }
}

// ---------------------------------------------------------------------------
// Router weights
// ---------------------------------------------------------------------------
struct RouterWeights {
    std::vector<float> f32;
    std::vector<uint16_t> f16;
};

RouterWeights make_router_weights(maple_test::Rng& rng) {
    RouterWeights w;
    const size_t n = static_cast<size_t>(kExperts) * kHidden;
    w.f32.resize(n);
    w.f16.resize(n);
    maple_test::fill_normal(w.f32.data(), n, rng, 0.0f, 0.02f);
    for (size_t i = 0; i < n; ++i) w.f16[i] = maple_ref::fp32_to_fp16(w.f32[i]);
    return w;
}

// ---------------------------------------------------------------------------
// Router decode
// ---------------------------------------------------------------------------
void test_router_decode(cudaStream_t stream) {
    maple_test::Rng rng(0x1207E001ULL);
    const RouterWeights rw = make_router_weights(rng);
    const size_t wn = static_cast<size_t>(kExperts) * kHidden;
    maple_test::DeviceBuffer<float> dw32(wn);
    maple_test::DeviceBuffer<uint16_t> dw16(wn);
    upload_async(dw32.ptr, rw.f32.data(), wn, stream);
    upload_async(dw16.ptr, rw.f16.data(), wn, stream);

    maple_test::DeviceBuffer<maple::MoEMeta> dmeta(1);
    CHECK_CUDA(cudaMemsetAsync(dmeta.ptr, 0, sizeof(maple::MoEMeta), stream));
    maple_test::DeviceBuffer<ActQ8> dxq(kHidden / 32);
    auto host_meta = std::make_unique<maple::MoEMeta>();

    for (int fmt_idx = 0; fmt_idx < 2; ++fmt_idx) {
        const maple::RouterFormat fmt =
            fmt_idx == 0 ? maple::RouterFormat::FP32 : maple::RouterFormat::F16_F32Accum;
        const bool fp16 = fmt_idx == 1;
        const void* router_w = fp16 ? static_cast<const void*>(dw16.ptr)
                                    : static_cast<const void*>(dw32.ptr);

        for (int trial = 0; trial < 3; ++trial) {
            const int n_calls = (trial == 0) ? 100 : 1;
            std::vector<float> hidden(kHidden), ffn_norm(kHidden);
            if (trial == 0) {
                maple_test::fill_normal(hidden.data(), hidden.size(), rng, 0.0f, 1.0f);
                maple_test::fill_normal(ffn_norm.data(), ffn_norm.size(), rng, 1.0f, 0.2f);
                for (float& v : hidden) v = std::max(-8.0f, std::min(8.0f, v));
            } else if (trial == 1) {
                std::fill(hidden.begin(), hidden.end(), 0.0f);
                maple_test::fill_uniform(ffn_norm.data(), ffn_norm.size(), rng, 0.5f, 1.5f);
            } else {
                std::fill(hidden.begin(), hidden.end(), 0.0f);
                hidden[0] = 5.0f;
                hidden[1024] = -3.0f;
                hidden[2047] = 1.25f;
                maple_test::fill_uniform(ffn_norm.data(), ffn_norm.size(), rng, 0.5f, 1.5f);
            }
            for (float& v : ffn_norm) v = std::fabs(v) + 0.25f;

            std::vector<float> xnorm(kHidden);
            maple_ref::rmsnorm_ref(hidden.data(), ffn_norm.data(), kHidden, 1e-6f, xnorm.data());
            std::vector<float> ref_logits(kExperts);
            maple_ref::router_logits_ref(
                xnorm.data(),
                fp16 ? static_cast<const void*>(rw.f16.data())
                     : static_cast<const void*>(rw.f32.data()),
                fp16, kExperts, kHidden, ref_logits.data());
            int32_t ref_ids[kTopK];
            float ref_w[kTopK];
            maple_ref::router_topk_ref(ref_logits.data(), kExperts, kTopK, ref_ids, ref_w);

            maple_test::DeviceBuffer<float> dhidden(kHidden), dnorm(kHidden);
            upload_async(dhidden.ptr, hidden.data(), hidden.size(), stream);
            upload_async(dnorm.ptr, ffn_norm.data(), ffn_norm.size(), stream);

            maple::RouterDecodeParams p{};
            p.hidden = dhidden.ptr;
            p.ffn_norm = dnorm.ptr;
            p.router_w = router_w;
            p.x_q8_out = dxq.ptr;
            p.meta = dmeta.ptr;
            p.format = fmt;

            for (int c = 0; c < n_calls; ++c) {
                maple::launch_router_fused_decode(p, stream);
                CHECK_CUDA(cudaGetLastError());
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<ActQ8> got_xq(kHidden / 32);
            download_sync(dxq.ptr, got_xq.data(), got_xq.size(), stream);
            CHECK_CUDA(cudaMemcpy(host_meta.get(), dmeta.ptr, sizeof(maple::MoEMeta),
                                  cudaMemcpyDeviceToHost));
            const maple::MoEMeta* meta = host_meta.get();

            char tag[96];
            std::snprintf(tag, sizeof(tag), "router_decode_fmt%d_trial%d_logits", fmt_idx,
                          trial);
            check_float_vec(meta->router_logits, ref_logits.data(), kExperts, 2e-4, 1e-4, tag);

            bool ids_ok = true;
            for (int k = 0; k < kTopK; ++k) ids_ok = ids_ok && meta->top8_ids[k] == ref_ids[k];
            ++maple_test::g_checks;
            if (!ids_ok) {
                std::snprintf(tag, sizeof(tag), "router_decode_fmt%d_trial%d_ids", fmt_idx,
                              trial);
                maple_test::report_failure(__FILE__, __LINE__, tag,
                                           "top-8 ids/order mismatch vs reference");
            }

            double w_err = 0.0;
            double w_sum = 0.0;
            for (int k = 0; k < kTopK; ++k) {
                w_err = std::max(w_err,
                                 static_cast<double>(std::fabs(meta->top8_w[k] - ref_w[k])));
                w_sum += meta->top8_w[k];
            }
            ++maple_test::g_checks;
            if (!(w_err <= 1e-5) || !(std::fabs(w_sum - 1.0) <= 1e-5)) {
                std::snprintf(tag, sizeof(tag), "router_decode_fmt%d_trial%d_weights", fmt_idx,
                              trial);
                char buf[192];
                std::snprintf(buf, sizeof(buf), "max_weight_err=%.6g sum=%.9g", w_err, w_sum);
                maple_test::report_failure(__FILE__, __LINE__, tag, buf);
            }
            CHECK_MSG(meta->router_counter == 0, "router_counter returns to 0");
            CHECK_MSG(meta->num_tiles == 0, "router decode does not touch num_tiles");

            std::snprintf(tag, sizeof(tag), "router_decode_fmt%d_trial%d_x_q8", fmt_idx, trial);
            check_actq8_against_xnorm(got_xq.data(), xnorm.data(), tag);

            if (trial == 1) {
                for (int k = 0; k < kTopK; ++k) CHECK_EQ(meta->top8_ids[k], k);
                for (int k = 0; k < kTopK; ++k) {
                    CHECK_MSG(std::fabs(meta->top8_w[k] - 0.125f) <= 1e-6f,
                              "tie weights == 0.125");
                }
            }
        }
    }

    // Duplicated weight rows: all 256 rows equal -> logits tie; selection must
    // be lower ids 0..7 regardless of row content.
    {
        const size_t wn2 = static_cast<size_t>(kExperts) * kHidden;
        std::vector<float> wcopy(wn2);
        for (int e = 0; e < kExperts; ++e) {
            std::memcpy(&wcopy[static_cast<size_t>(e) * kHidden],
                        &rw.f32[static_cast<size_t>(10) * kHidden], kHidden * sizeof(float));
        }
        maple_test::DeviceBuffer<float> dwcopy(wn2);
        upload_async(dwcopy.ptr, wcopy.data(), wn2, stream);
        std::vector<float> hidden(kHidden), ffn_norm(kHidden);
        maple_test::fill_normal(hidden.data(), hidden.size(), rng, 0.0f, 1.0f);
        maple_test::fill_uniform(ffn_norm.data(), ffn_norm.size(), rng, 0.5f, 1.5f);
        maple_test::DeviceBuffer<float> dhidden(kHidden), dnorm(kHidden);
        upload_async(dhidden.ptr, hidden.data(), hidden.size(), stream);
        upload_async(dnorm.ptr, ffn_norm.data(), ffn_norm.size(), stream);
        maple::RouterDecodeParams p{};
        p.hidden = dhidden.ptr;
        p.ffn_norm = dnorm.ptr;
        p.router_w = dwcopy.ptr;
        p.x_q8_out = dxq.ptr;
        p.meta = dmeta.ptr;
        p.format = maple::RouterFormat::FP32;
        maple::launch_router_fused_decode(p, stream);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(host_meta.get(), dmeta.ptr, sizeof(maple::MoEMeta),
                              cudaMemcpyDeviceToHost));
        const maple::MoEMeta* meta = host_meta.get();
        for (int k = 0; k < kTopK; ++k) {
            CHECK_EQ(meta->top8_ids[k], k);
            CHECK_MSG(std::fabs(meta->top8_w[k] - 0.125f) <= 1e-6f,
                      "row-tie weights == 0.125");
        }
        CHECK_MSG(meta->router_counter == 0, "counter reset after row-tie call");
    }
}

// ---------------------------------------------------------------------------
// Router prefill GEMM
// ---------------------------------------------------------------------------
void test_router_prefill(cudaStream_t stream) {
    maple_test::Rng rng(0x1209F001ULL);
    const RouterWeights rw = make_router_weights(rng);
    const size_t wn = static_cast<size_t>(kExperts) * kHidden;
    maple_test::DeviceBuffer<float> dw32(wn);
    maple_test::DeviceBuffer<uint16_t> dw16(wn);
    upload_async(dw32.ptr, rw.f32.data(), wn, stream);
    upload_async(dw16.ptr, rw.f16.data(), wn, stream);

    const int Ts[] = {1, 7, 8, 17, 64, 512};
    for (int T : Ts) {
        std::vector<float> xnorm(static_cast<size_t>(T) * kHidden);
        maple_test::fill_normal(xnorm.data(), xnorm.size(), rng, 0.0f, 1.0f);
        if (T > 1) {
            for (int i = 0; i < kHidden; ++i) xnorm[kHidden + i] = 0.0f;
        }
        maple_test::DeviceBuffer<float> dx(xnorm.size());
        maple_test::DeviceBuffer<float> dlogits(static_cast<size_t>(T) * kExperts);
        upload_async(dx.ptr, xnorm.data(), xnorm.size(), stream);

        for (int fmt_idx = 0; fmt_idx < 2; ++fmt_idx) {
            const bool fp16 = fmt_idx == 1;
            const maple::RouterFormat fmt =
                fp16 ? maple::RouterFormat::F16_F32Accum : maple::RouterFormat::FP32;
            const void* router_w = fp16 ? static_cast<const void*>(dw16.ptr)
                                        : static_cast<const void*>(dw32.ptr);

            maple::launch_router_gemm_prefill(dx.ptr, T, router_w, fmt, dlogits.ptr, stream);
            CHECK_CUDA(cudaGetLastError());

            std::vector<float> got(static_cast<size_t>(T) * kExperts);
            download_sync(dlogits.ptr, got.data(), got.size(), stream);

            std::vector<float> ref(got.size());
            for (int t = 0; t < T; ++t) {
                maple_ref::router_logits_ref(
                    xnorm.data() + static_cast<size_t>(t) * kHidden,
                    fp16 ? static_cast<const void*>(rw.f16.data())
                         : static_cast<const void*>(rw.f32.data()),
                    fp16, kExperts, kHidden, ref.data() + static_cast<size_t>(t) * kExperts);
            }
            char tag[96];
            std::snprintf(tag, sizeof(tag), "router_prefill_T=%d_fmt=%d", T, fmt_idx);
            check_float_vec(got.data(), ref.data(), static_cast<int>(got.size()), 2e-4, 1e-4, tag);
        }
    }
}

// ---------------------------------------------------------------------------
// Routing logits generators + plan validator
// ---------------------------------------------------------------------------
enum class RoutePattern {
    Random,
    TieEqual,
    Same8,
    Uniform256,
    TargetCounts,
};

const char* pattern_name(RoutePattern p) {
    switch (p) {
        case RoutePattern::Random: return "random";
        case RoutePattern::TieEqual: return "tie_equal";
        case RoutePattern::Same8: return "same8";
        case RoutePattern::Uniform256: return "uniform256";
        case RoutePattern::TargetCounts: return "target_counts";
    }
    return "?";
}

std::vector<float> make_router_logits(int T, RoutePattern pat, maple_test::Rng& rng) {
    std::vector<float> logits(static_cast<size_t>(T) * kExperts, 0.0f);
    if (pat == RoutePattern::Random) {
        maple_test::fill_normal(logits.data(), logits.size(), rng, 0.0f, 1.0f);
        return logits;
    }
    if (pat == RoutePattern::TieEqual) {
        return logits;  // all zeros
    }
    for (int t = 0; t < T; ++t) {
        std::vector<int> chosen;
        chosen.reserve(kTopK);
        auto add_unique = [&](int id) {
            if (id < 0 || id >= kExperts) return;
            if (std::find(chosen.begin(), chosen.end(), id) == chosen.end()) chosen.push_back(id);
        };
        if (pat == RoutePattern::Same8) {
            for (int k = 0; k < kTopK; ++k) add_unique(5 + k);
        } else if (pat == RoutePattern::Uniform256) {
            const int start = (t * kTopK) % kExperts;
            for (int k = 0; k < kTopK; ++k) add_unique((start + k) % kExperts);
        } else if (pat == RoutePattern::TargetCounts) {
            if (t < 1) add_unique(0);   // count 1
            if (t < 7) add_unique(1);   // count 7
            if (t < 8) add_unique(2);   // count 8
            if (t < 9) add_unique(3);   // count 9
            if (t < 16) add_unique(4);  // count 16
            for (int j = 0; static_cast<int>(chosen.size()) < kTopK && j < 1024; ++j) {
                const int cand = 64 + ((t * 7 + j * 13) % 128);
                add_unique(cand);
            }
        }
        CHECK_EQ(static_cast<int>(chosen.size()), kTopK);
        for (int k = 0; k < kTopK; ++k) {
            logits[static_cast<size_t>(t) * kExperts + chosen[k]] =
                10.0f - 0.25f * static_cast<float>(k);
        }
    }
    return logits;
}

void check_plan(const maple::MoEMeta& meta, const maple_ref::RefMoePlan& ref, int T,
                const char* tag) {
    const int A = T * kTopK;
    bool ids_ok = true;
    double w_err = 0.0;
    for (int i = 0; i < A; ++i) {
        if (meta.top8_ids[i] != ref.top8_ids[i]) ids_ok = false;
        w_err = std::max(w_err, static_cast<double>(std::fabs(meta.top8_w[i] - ref.top8_w[i])));
    }
    ++maple_test::g_checks;
    if (!ids_ok) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s: top8_ids mismatch", tag);
        maple_test::report_failure(__FILE__, __LINE__, "moe_plan ids", buf);
    }
    ++maple_test::g_checks;
    if (!(w_err <= 1e-5)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s: max top8_w err=%.6g", tag, w_err);
        maple_test::report_failure(__FILE__, __LINE__, "moe_plan weights", buf);
    }

    bool off_ok = true;
    for (int e = 0; e <= kExperts; ++e) {
        if (meta.expert_offset[e] != ref.expert_offset[e]) off_ok = false;
    }
    ++maple_test::g_checks;
    if (!off_ok) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s: expert_offset mismatch", tag);
        maple_test::report_failure(__FILE__, __LINE__, "moe_plan offsets", buf);
    }

    // Assignments: offsets valid, each assignment maps back to (token, slot)
    // with the matching expert, and (token,slot) -> assignment is a bijection.
    bool assign_ok = true;
    if (meta.expert_offset[0] != 0 || meta.expert_offset[kExperts] != A) assign_ok = false;
    std::vector<int> seen(static_cast<size_t>(A), 0);
    for (int i = 0; i < A; ++i) {
        const int a = meta.tok_slot_to_assign[i];
        if (a < 0 || a >= A) {
            assign_ok = false;
            continue;
        }
        if (seen[static_cast<size_t>(a)]++ != 0) assign_ok = false;
        if (meta.assign_token[a] != i / kTopK) assign_ok = false;
    }
    for (int i = 0; i < A; ++i) {
        if (seen[static_cast<size_t>(i)] != 1) assign_ok = false;
    }
    for (int e = 0; e < kExperts; ++e) {
        const int lo = meta.expert_offset[e];
        const int hi = meta.expert_offset[e + 1];
        if (lo < 0 || hi < lo || hi > A) {
            assign_ok = false;
            continue;
        }
        for (int a = lo; a < hi; ++a) {
            const int t = meta.assign_token[a];
            if (t < 0 || t >= T) {
                assign_ok = false;
                continue;
            }
            bool found = false;
            for (int k = 0; k < kTopK; ++k) {
                if (meta.top8_ids[t * kTopK + k] == e &&
                    meta.tok_slot_to_assign[t * kTopK + k] == a) {
                    found = true;
                }
            }
            if (!found) assign_ok = false;
        }
    }

    // Per-expert token histograms must match the CPU plan (sets, order may
    // differ because GPU atomically scatters assignments).
    bool hist_ok = true;
    for (int e = 0; e < kExperts && hist_ok; ++e) {
        std::vector<int> got_tokens, ref_tokens;
        for (int a = meta.expert_offset[e]; a < meta.expert_offset[e + 1]; ++a) {
            got_tokens.push_back(meta.assign_token[a]);
        }
        for (int a = ref.expert_offset[e]; a < ref.expert_offset[e + 1]; ++a) {
            ref_tokens.push_back(ref.assign_token[a]);
        }
        std::sort(got_tokens.begin(), got_tokens.end());
        std::sort(ref_tokens.begin(), ref_tokens.end());
        if (got_tokens != ref_tokens) hist_ok = false;
    }
    assign_ok = assign_ok && hist_ok;
    ++maple_test::g_checks;
    if (!assign_ok) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s: assignment mapping/histogram mismatch", tag);
        maple_test::report_failure(__FILE__, __LINE__, "moe_plan assignments", buf);
    }

    // Tiles deterministic (expert ascending, start += 8).
    bool tiles_ok = true;
    const int max_tiles = maple::moe_max_tiles(T);
    if (meta.num_tiles < 0 || meta.num_tiles > max_tiles || meta.num_tiles != ref.num_tiles) {
        tiles_ok = false;
    }
    int64_t tile_counts = 0;
    if (tiles_ok) {
        for (int i = 0; i < meta.num_tiles; ++i) {
            const maple::MoETile& g = meta.tiles[i];
            const RefMoETile& r = ref.tiles[static_cast<size_t>(i)];
            if (g.expert != r.expert || g.assign_start != r.assign_start ||
                g.count != r.count) {
                tiles_ok = false;
                break;
            }
            const int c = meta.expert_offset[g.expert + 1] - meta.expert_offset[g.expert];
            if (g.count == 0 || g.count > 8 ||
                g.assign_start < meta.expert_offset[g.expert] ||
                g.assign_start + g.count > meta.expert_offset[g.expert + 1]) {
                tiles_ok = false;
                break;
            }
            tile_counts += g.count;
            (void)c;
        }
    }
    if (tile_counts != A) tiles_ok = false;
    ++maple_test::g_checks;
    if (!tiles_ok) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "%s: tiles mismatch num_tiles=%d ref=%d max=%d count_sum=%lld", tag,
                      meta.num_tiles, ref.num_tiles, max_tiles,
                      static_cast<long long>(tile_counts));
        maple_test::report_failure(__FILE__, __LINE__, "moe_plan tiles", buf);
    }
}

void test_moe_plan(cudaStream_t stream) {
    maple_test::Rng rng(0x91A40001ULL);
    maple_test::DeviceBuffer<float> dlogits(static_cast<size_t>(512) * kExperts);
    maple_test::DeviceBuffer<maple::MoEMeta> dmeta(1);
    auto host_meta = std::make_unique<maple::MoEMeta>();

    const int Ts[] = {1, 7, 8, 17, 64, 512};
    const RoutePattern pats[] = {
        RoutePattern::Random, RoutePattern::TieEqual, RoutePattern::Same8,
        RoutePattern::Uniform256, RoutePattern::TargetCounts,
    };
    for (int T : Ts) {
        for (RoutePattern pat : pats) {
            const std::vector<float> logits = make_router_logits(T, pat, rng);
            upload_async(dlogits.ptr, logits.data(), logits.size(), stream);
            CHECK_CUDA(cudaMemsetAsync(dmeta.ptr, 0, sizeof(maple::MoEMeta), stream));

            maple::launch_moe_plan_prefill(dlogits.ptr, T, dmeta.ptr, stream);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaMemcpy(host_meta.get(), dmeta.ptr, sizeof(maple::MoEMeta),
                                  cudaMemcpyDeviceToHost));

            maple_ref::RefMoePlan ref;
            maple_ref::moe_plan_ref(logits.data(), T, &ref);

            char tag[96];
            std::snprintf(tag, sizeof(tag), "moe_plan_T=%d_%s", T, pattern_name(pat));
            check_plan(*host_meta, ref, T, tag);

            if (pat == RoutePattern::TieEqual) {
                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < kTopK; ++k) {
                        CHECK_EQ(host_meta->top8_ids[t * kTopK + k], k);
                        CHECK_MSG(std::fabs(host_meta->top8_w[t * kTopK + k] - 0.125f) <= 1e-6f,
                                  "plan tie weights 0.125");
                    }
                }
            }
            if (pat == RoutePattern::TargetCounts && T >= 17) {
                for (int e = 0; e <= 4; ++e) {
                    const int c = host_meta->expert_offset[e + 1] - host_meta->expert_offset[e];
                    const int expect = (e == 0) ? 1 : (e == 1) ? 7 : (e == 2) ? 8
                                       : (e == 3) ? 9 : 16;
                    CHECK_EQ(c, expect);
                }
                // Expert 5 has count 0: its start offset equals expert 6's start.
                CHECK_EQ(host_meta->expert_offset[6], host_meta->expert_offset[5]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MoE decode
// ---------------------------------------------------------------------------
struct MoeWeights {
    std::vector<BlockTq1_0> gate, up, down;
};

MoeWeights make_moe_weights(maple_test::Rng& rng) {
    MoeWeights w;
    const size_t n = static_cast<size_t>(kExperts) * kExpertBlocks;
    fill_random_tq1(w.gate, n, rng);
    fill_random_tq1(w.up, n, rng);
    fill_random_tq1(w.down, n, rng);
    return w;
}

void make_constant_tq1_row(BlockTq1_0* blocks, int n_blocks, float target) {
    const int dval = target > 0.0f ? 2 : (target < 0.0f ? 0 : 1);
    const uint8_t ba = static_cast<uint8_t>(maple_ref::tq1_store_byte(121 * dval));
    const uint8_t bh = static_cast<uint8_t>(maple_ref::tq1_store_byte(120 * dval));
    const uint16_t dh = maple_ref::fp32_to_fp16(std::fabs(target) / 2048.0f);
    for (int b = 0; b < n_blocks; ++b) {
        BlockTq1_0& blk = blocks[b];
        for (int i = 0; i < 48; ++i) blk.qs[i] = ba;
        for (int i = 0; i < 4; ++i) blk.qh[i] = bh;
        blk.d = dh;
    }
}

// Fills a full [512][2048] TQ1 matrix slice (4096 blocks) such that each
// row's dot against the synthetic all-ones ActQ8 equals targets[row].
void make_constant_tq1_matrix(BlockTq1_0* slice, const std::vector<float>& targets) {
    for (int row = 0; row < kEfn; ++row) {
        make_constant_tq1_row(slice + static_cast<size_t>(row) * 8, 8, targets[row]);
    }
}

void upload_meta(maple_test::DeviceBuffer<maple::MoEMeta>& dmeta, std::unique_ptr<maple::MoEMeta>& host,
                 const int32_t ids[kTopK], const float w[kTopK], cudaStream_t stream) {
    std::memset(host.get(), 0, sizeof(maple::MoEMeta));
    for (int k = 0; k < kTopK; ++k) {
        host->top8_ids[k] = ids[k];
        host->top8_w[k] = w[k];
    }
    upload_async(dmeta.ptr, host.get(), 1, stream);
}

void test_moe_decode(cudaStream_t stream, MoeWeights& w,
                     maple_test::DeviceBuffer<BlockTq1_0>& dgate,
                     maple_test::DeviceBuffer<BlockTq1_0>& dup,
                     maple_test::DeviceBuffer<BlockTq1_0>& ddown) {
    maple_test::Rng rng(0xD0E00001ULL);
    maple_test::DeviceBuffer<maple::MoEMeta> dmeta(1);
    auto host_meta = std::make_unique<maple::MoEMeta>();
    maple_test::DeviceBuffer<ActQ8> dxq(kHidden / 32);
    maple_test::DeviceBuffer<ActQ8> dmoe_act(8 * 16);
    maple_test::DeviceBuffer<float> dres(kHidden), dout(kHidden);

    auto run_and_check = [&](const ActQ8* xq_host, const int32_t ids[kTopK],
                             const float wts[kTopK], const float* residual_host,
                             const char* tag, bool apply_synthetic) {
        upload_async(dxq.ptr, xq_host, kHidden / 32, stream);
        upload_async(dres.ptr, residual_host, kHidden, stream);
        upload_meta(dmeta, host_meta, ids, wts, stream);

        maple::MoeGateUpDecodeParams gp{};
        gp.x_q8 = dxq.ptr;
        gp.gate_exps = dgate.ptr;
        gp.up_exps = dup.ptr;
        gp.meta = dmeta.ptr;
        gp.moe_act = dmoe_act.ptr;
        gp.clamp = 7.0f;
        maple::launch_moe_gate_up_decode(gp, stream);
        CHECK_CUDA(cudaGetLastError());

        maple::MoeDownDecodeParams dp{};
        dp.moe_act = dmoe_act.ptr;
        dp.down_exps = ddown.ptr;
        dp.meta = dmeta.ptr;
        dp.residual = dres.ptr;
        dp.out = dout.ptr;
        maple::launch_moe_down_decode(dp, stream);
        CHECK_CUDA(cudaGetLastError());

        std::vector<ActQ8> got_act(8 * 16);
        std::vector<float> got_out(kHidden);
        download_sync(dmoe_act.ptr, got_act.data(), got_act.size(), stream);
        download_sync(dout.ptr, got_out.data(), got_out.size(), stream);

        std::vector<ActQ8> ref_act(8 * 16);
        if (!apply_synthetic) {
            maple_ref::moe_gate_up_ref(ref_act_q8(xq_host), ids, wts, w.gate.data(), w.up.data(), 7.0f,
                                       ref_act_q8(ref_act.data()));
        }
        // For the synthetic case ref_act is computed below from the synthetic
        // expert-0 slice temporarily stored at the head of w.gate / w.up.

        std::vector<float> ref_out(kHidden);
        if (!apply_synthetic) {
            maple_ref::moe_down_ref(ref_act_q8(ref_act.data()), ids, w.down.data(), residual_host,
                                    ref_out.data());
        } else {
            // Recompute synthetic reference inline from synthetic slices,
            // which the caller stored in w.gate/w.up first 4096 blocks.
            std::vector<float> gw(kEfn), uw(kEfn);
            const uint8_t* gb = reinterpret_cast<const uint8_t*>(w.gate.data());
            const uint8_t* ub = reinterpret_cast<const uint8_t*>(w.up.data());
            const size_t row_bytes = 8 * sizeof(BlockTq1_0);
            for (int r = 0; r < kEfn; ++r) {
                const float gv = maple_ref::dot_tq1_0_actq8(
                    gb + static_cast<size_t>(r) * row_bytes, ref_act_q8(xq_host), kHidden);
                const float uv = maple_ref::dot_tq1_0_actq8(
                    ub + static_cast<size_t>(r) * row_bytes, ref_act_q8(xq_host), kHidden);
                gw[r] = wts[0] * maple_ref::clamped_swiglu(gv, uv, 7.0f);
            }
            maple_ref::quantize_actq8_row(gw.data(), kEfn, ref_act_q8(ref_act.data()));
            for (int e = 1; e < 8; ++e) {
                for (int g = 0; g < 16; ++g) {
                    ActQ8& a = ref_act[static_cast<size_t>(e) * 16 + g];
                    a.d = 0.0f; a.sum = 0;
                    for (int i = 0; i < 32; ++i) a.x[i] = 0;
                }
            }
            maple_ref::moe_down_ref(ref_act_q8(ref_act.data()), ids, w.down.data(), residual_host,
                                    ref_out.data());
        }

        char t2[128];
        std::snprintf(t2, sizeof(t2), "%s_down_full", tag);
        check_float_vec(got_out.data(), ref_out.data(), kHidden, 3e-3, 1e-4, t2);
        std::snprintf(t2, sizeof(t2), "%s_down_isolated", tag);
        std::vector<float> ref_out2(kHidden);
        maple_ref::moe_down_ref(ref_act_q8(got_act.data()), ids, w.down.data(), residual_host,
                                ref_out2.data());
        check_float_vec(got_out.data(), ref_out2.data(), kHidden, 3e-3, 1e-4, t2);

        // Extra dequantized activation comparison (informational acceptance
        // is the hidden_a gate above; allow one quantization step).
        std::vector<float> ga, ra;
        dequant_moe_act(got_act.data(), 128, ga);
        dequant_moe_act(ref_act.data(), 128, ra);
        double max_ref = 0.0, max_err = 0.0;
        for (size_t i = 0; i < ga.size(); ++i) {
            max_ref = std::max(max_ref, static_cast<double>(std::fabs(ra[i])));
            max_err = std::max(max_err, static_cast<double>(std::fabs(ga[i] - ra[i])));
        }
        ++maple_test::g_checks;
        if (!(max_err <= 1e-2 * std::max(1.0, max_ref))) {
            std::snprintf(t2, sizeof(t2), "%s_moe_act", tag);
            char buf[192];
            std::snprintf(buf, sizeof(buf), "max_err=%.6g max_ref=%.6g", max_err, max_ref);
            maple_test::report_failure(__FILE__, __LINE__, t2, buf);
        }
        return got_act;
    };

    // ---- Case A: random activations, random routing -----------------------
    {
        std::vector<float> hidden(kHidden), norm(kHidden), residual(kHidden);
        maple_test::fill_normal(hidden.data(), hidden.size(), rng, 0.0f, 1.0f);
        maple_test::fill_normal(norm.data(), norm.size(), rng, 1.0f, 0.2f);
        for (float& v : norm) v = 0.5f + std::fabs(v);
        std::vector<float> xn(kHidden);
        maple_ref::rmsnorm_ref(hidden.data(), norm.data(), kHidden, 1e-6f, xn.data());
        std::vector<ActQ8> xq(kHidden / 32);
        maple_ref::quantize_actq8_row(xn.data(), kHidden, ref_act_q8(xq.data()));
        maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);
        const int32_t ids[8] = {3, 17, 42, 99, 128, 200, 255, 7};
        const float wts[8] = {0.25f, 0.20f, 0.15f, 0.10f, 0.10f, 0.08f, 0.07f, 0.05f};
        run_and_check(xq.data(), ids, wts, residual.data(), "moe_decode_random", false);
    }

    // ---- Case B: one-hot routing ------------------------------------------
    {
        std::vector<float> hidden(kHidden), norm(kHidden), residual(kHidden);
        maple_test::fill_normal(hidden.data(), hidden.size(), rng, 0.0f, 1.0f);
        maple_test::fill_uniform(norm.data(), norm.size(), rng, 0.5f, 1.5f);
        std::vector<float> xn(kHidden);
        maple_ref::rmsnorm_ref(hidden.data(), norm.data(), kHidden, 1e-6f, xn.data());
        std::vector<ActQ8> xq(kHidden / 32);
        maple_ref::quantize_actq8_row(xn.data(), kHidden, ref_act_q8(xq.data()));
        maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);
        const int32_t ids[8] = {0, 50, 100, 150, 200, 210, 220, 230};
        const float wts[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        run_and_check(xq.data(), ids, wts, residual.data(), "moe_decode_onehot", false);
    }

    // ---- Case C: zero activations -----------------------------------------
    {
        std::vector<ActQ8> xq(kHidden / 32);
        for (ActQ8& a : xq) {
            a.d = 0.0f; a.sum = 0;
            for (int i = 0; i < 32; ++i) a.x[i] = 0;
        }
        std::vector<float> residual(kHidden);
        maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);
        const int32_t ids[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        const float wts[8] = {0.2f, 0.2f, 0.15f, 0.15f, 0.1f, 0.1f, 0.05f, 0.05f};
        std::vector<ActQ8> got_act =
            run_and_check(xq.data(), ids, wts, residual.data(), "moe_decode_zero", false);
        bool all_zero = true;
        for (const ActQ8& a : got_act) {
            if (a.d != 0.0f || a.sum != 0) all_zero = false;
            for (int i = 0; i < 32; ++i) all_zero = all_zero && a.x[i] == 0;
        }
        CHECK_MSG(all_zero, "zero x_q8 -> zero moe_act");
    }

    // ---- Case D: synthetic SwiGLU clamp boundaries ------------------------
    {
        std::vector<ActQ8> xq(kHidden / 32);
        for (ActQ8& a : xq) {
            a.d = 1.0f;
            a.sum = 32;
            for (int i = 0; i < 32; ++i) a.x[i] = 1;
        }
        const float gate_t[16] = {
            7.5f, 7.0f, 6.99f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f,
            3.0f, -10.0f, 7.5f, 0.0f, 1.25f, 4.0f, -2.0f, 5.5f,
        };
        const float up_t[16] = {
            6.0f, 6.0f, 6.0f, 7.5f, 7.0f, -7.5f, -7.0f, -10.0f,
            10.0f, 2.0f, 7.5f, 0.0f, -1.25f, 3.0f, 4.0f, -5.5f,
        };
        std::vector<float> gate_rows(kEfn), up_rows(kEfn);
        for (int r = 0; r < kEfn; ++r) {
            gate_rows[r] = gate_t[r / 32];
            up_rows[r] = up_t[r / 32];
        }
        std::vector<BlockTq1_0> gate_syn(kExpertBlocks), up_syn(kExpertBlocks);
        make_constant_tq1_matrix(gate_syn.data(), gate_rows);
        make_constant_tq1_matrix(up_syn.data(), up_rows);

        // Save expert 0 random slice, swap synthetic into host + device.
        std::vector<BlockTq1_0> gate_save(w.gate.begin(), w.gate.begin() + kExpertBlocks);
        std::vector<BlockTq1_0> up_save(w.up.begin(), w.up.begin() + kExpertBlocks);
        std::memcpy(w.gate.data(), gate_syn.data(), kExpertBlocks * sizeof(BlockTq1_0));
        std::memcpy(w.up.data(), up_syn.data(), kExpertBlocks * sizeof(BlockTq1_0));
        upload_async(dgate.ptr, gate_syn.data(), gate_syn.size(), stream);
        upload_async(dup.ptr, up_syn.data(), up_syn.size(), stream);

        std::vector<float> residual(kHidden);
        maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);
        const int32_t ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const float wts[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        std::vector<ActQ8> got_act =
            run_and_check(xq.data(), ids, wts, residual.data(), "moe_decode_clamp", true);

        // Clamp equivalence between output row groups for expert slot 0.
        std::vector<float> deq;
        dequant_moe_act(got_act.data(), 128, deq);
        auto group_eq = [&](int g0, int g1, const char* tag) {
            bool ok = true;
            double max_diff = 0.0;
            for (int i = 0; i < 32; ++i) {
                const float a = deq[g0 * 32 + i];
                const float b = deq[g1 * 32 + i];
                max_diff = std::max(max_diff, static_cast<double>(std::fabs(a - b)));
                if (!(std::fabs(a - b) <= 1e-5)) ok = false;
            }
            ++maple_test::g_checks;
            if (!ok) {
                char buf[192];
                std::snprintf(buf, sizeof(buf), "%s: g%d vs g%d max_diff=%.6g", tag, g0, g1,
                              max_diff);
                maple_test::report_failure(__FILE__, __LINE__, tag, buf);
            }
        };
        // gate upper clamp: 7.5 == 7.0, up=6; up clamp: 7.5 == 7.0, -7.5 == -7.0 == -10.
        group_eq(0, 1, "moe_clamp_gate_7.5_vs_7.0");
        group_eq(3, 4, "moe_clamp_up_pos");
        group_eq(5, 6, "moe_clamp_up_neg");
        group_eq(5, 7, "moe_clamp_up_over_neg");
        group_eq(3, 8, "moe_clamp_up_over_pos");

        // Restore random expert 0.
        upload_async(dgate.ptr, gate_save.data(), gate_save.size(), stream);
        upload_async(dup.ptr, up_save.data(), up_save.size(), stream);
        std::memcpy(w.gate.data(), gate_save.data(), kExpertBlocks * sizeof(BlockTq1_0));
        std::memcpy(w.up.data(), up_save.data(), kExpertBlocks * sizeof(BlockTq1_0));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
}

// ---------------------------------------------------------------------------
// Grouped MoE prefill
// ---------------------------------------------------------------------------
void matvec_rows_tight(const float* W, int rows, int K, const float* x, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* wr = W + static_cast<size_t>(r) * K;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int i = 0;
        for (; i + 3 < K; i += 4) {
            a0 += wr[i] * x[i];
            a1 += wr[i + 1] * x[i + 1];
            a2 += wr[i + 2] * x[i + 2];
            a3 += wr[i + 3] * x[i + 3];
        }
        for (; i < K; ++i) a0 += wr[i] * x[i];
        y[r] = (a0 + a1) + (a2 + a3);
    }
}

void grouped_moe_ref(const std::vector<ActQ8>& xq, int T, const maple_ref::RefMoePlan& plan,
                     const MoeWeights& w, const std::vector<float>& residual, float clamp,
                     std::vector<float>* out) {
    if (xq.size() != static_cast<size_t>(T) * (kHidden / 32)) {
        CHECK_MSG(false, "grouped_moe_ref xq size");
        return;
    }
    // Dequantize activations once.
    std::vector<float> xdeq(static_cast<size_t>(T) * kHidden);
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < kHidden / 32; ++g) {
            const ActQ8& a = xq[static_cast<size_t>(t) * (kHidden / 32) + g];
            for (int i = 0; i < 32; ++i) {
                xdeq[static_cast<size_t>(t) * kHidden + g * 32 + i] =
                    a.d * static_cast<float>(a.x[i]);
            }
        }
    }
    // Per-expert (token, weight) lists in assignment order.
    std::vector<std::vector<std::pair<int, float>>> assigns(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        const int lo = plan.expert_offset[e];
        const int hi = plan.expert_offset[e + 1];
        if (lo == hi) continue;
        auto& list = assigns[e];
        list.reserve(static_cast<size_t>(hi - lo));
        for (int a = lo; a < hi; ++a) {
            const int t = plan.assign_token[a];
            int k = -1;
            for (int slot = 0; slot < kTopK; ++slot) {
                if (plan.tok_slot_to_assign[t * kTopK + slot] == a) {
                    k = slot;
                    break;
                }
            }
            if (k < 0) {
                CHECK_MSG(false, "grouped_moe_ref plan tok_slot_to_assign lookup");
                return;
            }
            list.emplace_back(t, plan.top8_w[t * kTopK + k]);
        }
    }

    out->assign(residual.begin(), residual.end());

    std::vector<float> gatew(static_cast<size_t>(kEfn) * kHidden);
    std::vector<float> upw(static_cast<size_t>(kEfn) * kHidden);
    std::vector<float> downw(static_cast<size_t>(kHidden) * kEfn);
    std::vector<float> gw(kEfn), uw(kEfn), actf(kEfn), delta(kHidden);
    std::vector<ActQ8> actq(kEfn / 32);

    for (int e = 0; e < kExperts; ++e) {
        if (assigns[e].empty()) continue;
        const size_t slice_blocks = static_cast<size_t>(e) * kExpertBlocks;
        maple_ref::dequantize_tq1_0_ref(&w.gate[slice_blocks], gatew.data(), kExpertBlocks);
        maple_ref::dequantize_tq1_0_ref(&w.up[slice_blocks], upw.data(), kExpertBlocks);
        maple_ref::dequantize_tq1_0_ref(&w.down[slice_blocks], downw.data(), kExpertBlocks);
        for (const auto& tw : assigns[e]) {
            const int t = tw.first;
            const float wgt = tw.second;
            const float* xt = &xdeq[static_cast<size_t>(t) * kHidden];
            matvec_rows_tight(gatew.data(), kEfn, kHidden, xt, gw.data());
            matvec_rows_tight(upw.data(), kEfn, kHidden, xt, uw.data());
            for (int r = 0; r < kEfn; ++r) {
                gw[r] = wgt * maple_ref::clamped_swiglu(gw[r], uw[r], clamp);
            }
            maple_ref::quantize_actq8_row(gw.data(), kEfn, ref_act_q8(actq.data()));
            dequant_moe_act(actq.data(), kEfn / 32, actf);
            matvec_rows_tight(downw.data(), kHidden, kEfn, actf.data(), delta.data());
            float* ot = out->data() + static_cast<size_t>(t) * kHidden;
            for (int r = 0; r < kHidden; ++r) ot[r] += delta[r];
        }
    }
}

void test_moe_prefill(cudaStream_t stream, const MoeWeights& w,
                      maple_test::DeviceBuffer<BlockTq1_0>& dgate,
                      maple_test::DeviceBuffer<BlockTq1_0>& dup,
                      maple_test::DeviceBuffer<BlockTq1_0>& ddown) {
    maple_test::Rng rng(0x9EF10001ULL);
    const int kMaxT = 512;
    const int kMaxAssign = kMaxT * kTopK;
    maple_test::DeviceBuffer<float> dlogits(static_cast<size_t>(kMaxT) * kExperts);
    maple_test::DeviceBuffer<ActQ8> dxq(static_cast<size_t>(kMaxT) * (kHidden / 32));
    maple_test::DeviceBuffer<maple::MoEMeta> dmeta(1), dmeta_perm(1);
    maple_test::DeviceBuffer<ActQ8> dmoe_act(static_cast<size_t>(kMaxAssign) * 16);
    maple_test::DeviceBuffer<float> dexpert_out(static_cast<size_t>(kMaxAssign) * kHidden);
    maple_test::DeviceBuffer<float> dres(static_cast<size_t>(kMaxT) * kHidden);
    maple_test::DeviceBuffer<float> dout(static_cast<size_t>(kMaxT) * kHidden);
    maple_test::DeviceBuffer<float> dout2(static_cast<size_t>(kMaxT) * kHidden);
    auto host_meta = std::make_unique<maple::MoEMeta>();
    auto perm_meta = std::make_unique<maple::MoEMeta>();

    struct Case {
        int T;
        RoutePattern pat;
    };
    const Case cases[] = {
        {8, RoutePattern::TargetCounts},
        {8, RoutePattern::Same8},
        {8, RoutePattern::Uniform256},
        {17, RoutePattern::TargetCounts},
        {17, RoutePattern::Same8},
        {64, RoutePattern::TargetCounts},
        {64, RoutePattern::Same8},
        {64, RoutePattern::Uniform256},
        {512, RoutePattern::TargetCounts},
    };

    for (const Case& c : cases) {
        const int T = c.T;
        const std::vector<float> logits = make_router_logits(T, c.pat, rng);

        std::vector<float> xnorm(static_cast<size_t>(T) * kHidden);
        maple_test::fill_normal(xnorm.data(), xnorm.size(), rng, 0.0f, 1.0f);
        std::vector<ActQ8> xq(static_cast<size_t>(T) * (kHidden / 32));
        maple_ref::quantize_actq8_row(xnorm.data(), T * kHidden, ref_act_q8(xq.data()));

        std::vector<float> residual(static_cast<size_t>(T) * kHidden);
        maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);

        upload_async(dlogits.ptr, logits.data(), logits.size(), stream);
        upload_async(dxq.ptr, xq.data(), xq.size(), stream);
        upload_async(dres.ptr, residual.data(), residual.size(), stream);
        CHECK_CUDA(cudaMemsetAsync(dmeta.ptr, 0, sizeof(maple::MoEMeta), stream));

        maple::launch_moe_plan_prefill(dlogits.ptr, T, dmeta.ptr, stream);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(host_meta.get(), dmeta.ptr, sizeof(maple::MoEMeta),
                              cudaMemcpyDeviceToHost));

        maple_ref::RefMoePlan ref_plan;
        maple_ref::moe_plan_ref(logits.data(), T, &ref_plan);
        char tag[96];
        std::snprintf(tag, sizeof(tag), "moe_prefill_T=%d_%s", T, pattern_name(c.pat));
        check_plan(*host_meta, ref_plan, T, tag);

        maple::launch_moe_gate_up_prefill(dgate.ptr, dup.ptr, dxq.ptr, dmeta.ptr,
                                          dmoe_act.ptr, T, 7.0f, stream);
        CHECK_CUDA(cudaGetLastError());
        maple::launch_moe_down_prefill(ddown.ptr, dmoe_act.ptr, dmeta.ptr, dexpert_out.ptr, T,
                                       stream);
        CHECK_CUDA(cudaGetLastError());
        maple::launch_moe_reduce_residual(dexpert_out.ptr, dmeta.ptr, dres.ptr, dout.ptr, T,
                                          stream);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> got_out(static_cast<size_t>(T) * kHidden);
        download_sync(dout.ptr, got_out.data(), got_out.size(), stream);

        std::vector<float> ref_out;
        grouped_moe_ref(xq, T, ref_plan, w, residual, 7.0f, &ref_out);
        check_float_vec(got_out.data(), ref_out.data(), T * kHidden, 3e-3, 1e-4, tag);

        // Tile-order independence: reverse tiles[] in metadata, rerun, and
        // require bit-identical output.
        if (T == 64 && c.pat == RoutePattern::TargetCounts) {
            std::memcpy(perm_meta.get(), host_meta.get(), sizeof(maple::MoEMeta));
            const int nt = perm_meta->num_tiles;
            for (int i = 0; i < nt / 2; ++i) {
                std::swap(perm_meta->tiles[i], perm_meta->tiles[nt - 1 - i]);
            }
            upload_async(dmeta_perm.ptr, perm_meta.get(), 1, stream);
            maple::launch_moe_gate_up_prefill(dgate.ptr, dup.ptr, dxq.ptr, dmeta_perm.ptr,
                                              dmoe_act.ptr, T, 7.0f, stream);
            maple::launch_moe_down_prefill(ddown.ptr, dmoe_act.ptr, dmeta_perm.ptr,
                                           dexpert_out.ptr, T, stream);
            maple::launch_moe_reduce_residual(dexpert_out.ptr, dmeta_perm.ptr, dres.ptr,
                                              dout2.ptr, T, stream);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<float> got_perm(static_cast<size_t>(T) * kHidden);
            download_sync(dout2.ptr, got_perm.data(), got_perm.size(), stream);
            const bool identical = std::memcmp(got_out.data(), got_perm.data(),
                                               got_out.size() * sizeof(float)) == 0;
            CHECK_MSG(identical, "grouped MoE output independent of tile order");
        }
    }
}

}  // namespace

int main() {
    if (!maple_test::cuda_available()) {
        std::printf("test_router_moe: no CUDA device available, skipping\n");
        return 0;
    }
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    test_router_decode(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    test_router_prefill(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    test_moe_plan(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    maple_test::Rng rng(0xBEEF0001ULL);
    MoeWeights w = make_moe_weights(rng);
    const size_t nblocks = w.gate.size();
    maple_test::DeviceBuffer<BlockTq1_0> dgate(nblocks), dup(nblocks), ddown(nblocks);
    upload_async(dgate.ptr, w.gate.data(), nblocks, stream);
    upload_async(dup.ptr, w.up.data(), nblocks, stream);
    upload_async(ddown.ptr, w.down.data(), nblocks, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    test_moe_decode(stream, w, dgate, dup, ddown);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    test_moe_prefill(stream, w, dgate, dup, ddown);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaStreamDestroy(stream));
    return maple_test::summary("test_router_moe");
}
