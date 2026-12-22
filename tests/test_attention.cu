// L1 attention tests:
//   Part 1: fill_mask_full / fill_mask_sliding vs CPU reference (all p0
//           boundaries, ring wrap, window edge, padding slots).
//   Part 2: attn_post (Q norm/RoPE + Q4_0 KV write) vs ref_cpu.
//   Part 3: FaBridge plan/run vs scalar attention reference, vec vs tile,
//           validation errors, bridge lifetime and leak checks.
#include "test_util.h"
#include "ref_cpu.h"

#include "attn_post.h"
#include "fa_bridge.h"
#include "mask.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kKvHalf = maple_ref::kKvHalfSlotBytes;  // 288
constexpr float kScale = 0.08838834764831845f;        // 1/sqrt(128)
constexpr uint16_t kMaskValid = 0x0000u;
constexpr uint16_t kMaskNeg = 0xFBFFu;

template <typename T>
void upload_async(T* dev, const T* host, size_t n, cudaStream_t stream) {
    if (n) CHECK_CUDA(cudaMemcpyAsync(dev, host, n * sizeof(T), cudaMemcpyHostToDevice, stream));
}

template <typename T>
void download_sync(const T* dev, T* host, size_t n, cudaStream_t stream) {
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (n) CHECK_CUDA(cudaMemcpy(host, dev, n * sizeof(T), cudaMemcpyDeviceToHost));
}

int ceil256(int x) { return (x + 255) & ~255; }

// ---------------------------------------------------------------------------
// Part 1: mask fills
// ---------------------------------------------------------------------------
void test_masks(cudaStream_t stream) {
    maple_test::DeviceBuffer<uint16_t> dmask(static_cast<size_t>(512) * 65536);
    std::vector<uint16_t> got;
    std::vector<uint16_t> ref;

    auto run_full = [&](int n, int n_kv, int p0, int max_context) {
        const size_t elems = static_cast<size_t>(n) * n_kv;
        ref.resize(elems);
        got.resize(elems);
        maple_ref::fill_mask_full_ref(ref.data(), n, n_kv, p0, max_context);
        CHECK_CUDA(cudaMemsetAsync(dmask.ptr, 0xAA, elems * sizeof(uint16_t), stream));
        maple::launch_fill_mask_full(dmask.ptr, n, n_kv, p0, max_context, stream);
        CHECK_CUDA(cudaGetLastError());
        download_sync(dmask.ptr, got.data(), elems, stream);
        const bool same = std::memcmp(got.data(), ref.data(), elems * sizeof(uint16_t)) == 0;
        ++maple_test::g_checks;
        if (!same) {
            size_t first = elems;
            for (size_t i = 0; i < elems; ++i) {
                if (got[i] != ref[i]) { first = i; break; }
            }
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "full mask n=%d n_kv=%d p0=%d max_ctx=%d first_diff=%zu got=0x%04x ref=0x%04x",
                          n, n_kv, p0, max_context, first,
                          first < elems ? got[first] : 0, first < elems ? ref[first] : 0);
            maple_test::report_failure(__FILE__, __LINE__, "fill_mask_full", buf);
        }
    };

    auto run_sliding = [&](int n, int n_kv, int p0) {
        const size_t elems = static_cast<size_t>(n) * n_kv;
        ref.resize(elems);
        got.resize(elems);
        maple_ref::fill_mask_sliding_ref(ref.data(), n, n_kv, p0);
        CHECK_CUDA(cudaMemsetAsync(dmask.ptr, 0xAA, elems * sizeof(uint16_t), stream));
        maple::launch_fill_mask_sliding(dmask.ptr, n, n_kv, p0, stream);
        CHECK_CUDA(cudaGetLastError());
        download_sync(dmask.ptr, got.data(), elems, stream);
        const bool same = std::memcmp(got.data(), ref.data(), elems * sizeof(uint16_t)) == 0;
        ++maple_test::g_checks;
        if (!same) {
            size_t first = elems;
            for (size_t i = 0; i < elems; ++i) {
                if (got[i] != ref[i]) { first = i; break; }
            }
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "sliding mask n=%d n_kv=%d p0=%d first_diff=%zu got=0x%04x ref=0x%04x",
                          n, n_kv, p0, first,
                          first < elems ? got[first] : 0, first < elems ? ref[first] : 0);
            maple_test::report_failure(__FILE__, __LINE__, "fill_mask_sliding", buf);
        }
    };

    const int p0s[] = {0, 100, 1023, 1024, 4096, 65024};
    const int ns[] = {1, 8, 512};
    for (int p0 : p0s) {
        for (int n : ns) {
            const int total = p0 + n;
            const int n_kv_full = std::min(65536, std::max(256, ceil256(total)));
            run_full(n, n_kv_full, p0, 65536);
            const int n_kv_slide = std::min(1024, std::max(256, ceil256(total)));
            run_sliding(n, n_kv_slide, p0);
        }
    }

    // Explicit padding / small-window checks (n_kv larger than needed, max_ctx
    // clamp, sliding s<n_kv).
    run_full(1, 256, 0, 65536);       // valid s=0 only; padding s=1..255 masked
    run_full(8, 256, 0, 65536);
    run_full(8, 1024, 1024, 1024);    // n_kv > max_context? s<max_context honored
    run_full(4, 512, 510, 512);       // s<max_context clamps valid range
    run_sliding(1, 1024, 0);          // s<n_kv and d<=p
    run_sliding(8, 256, 1024);        // padding slots beyond n_kv=256
    run_sliding(8, 1024, 1024);       // ring wrap boundary at p=1024
    run_sliding(1, 1024, 1023);       // d=511/512 window edge

    // Verify element-wise boundary semantics explicitly for one sliding case.
    {
        const int n = 1, n_kv = 1024, p0 = 1023;
        ref.resize(static_cast<size_t>(n) * n_kv);
        maple_ref::fill_mask_sliding_ref(ref.data(), n, n_kv, p0);
        int cnt_valid = 0;
        for (int s = 0; s < n_kv; ++s) {
            const bool valid = ref[s] == kMaskValid;
            if (valid) ++cnt_valid;
            CHECK_EQ(ref[s], valid ? kMaskValid : kMaskNeg);
        }
        CHECK_EQ(cnt_valid, 512);
    }
}

// ---------------------------------------------------------------------------
// Part 2: attn_post
// ---------------------------------------------------------------------------
void test_attn_post(cudaStream_t stream) {
    maple_test::Rng rng(0xA77E0001ULL);

    auto run_case = [&](int n_tokens, int p0, int n_slots, bool sliding,
                        bool apply_rope, const char* tag) {
        const size_t qkv_elems = static_cast<size_t>(n_tokens) * 3072;
        std::vector<float> qkv(qkv_elems);
        maple_test::fill_normal(qkv.data(), qkv.size(), rng, 0.0f, 1.0f);
        std::vector<float> q_norm(128), k_norm(128);
        maple_test::fill_uniform(q_norm.data(), q_norm.size(), rng, 0.5f, 1.5f);
        maple_test::fill_uniform(k_norm.data(), k_norm.size(), rng, 0.5f, 1.5f);

        const size_t cache_bytes = static_cast<size_t>(n_slots) * kKvHalf;
        std::vector<uint8_t> k_ref(cache_bytes, 0xA5);
        std::vector<uint8_t> v_ref(cache_bytes, 0xA5);
        std::vector<float> q_ref(static_cast<size_t>(n_tokens) * 2048);

        maple_ref::AttnPostRefParams rp{};
        rp.qkv = qkv.data();
        rp.q_norm = q_norm.data();
        rp.k_norm = k_norm.data();
        rp.q_out = q_ref.data();
        rp.k_cache = k_ref.data();
        rp.v_cache = v_ref.data();
        rp.n_tokens = n_tokens;
        rp.p0 = p0;
        rp.n_slots = n_slots;
        rp.sliding = sliding;
        rp.apply_rope = apply_rope;
        rp.rope_n_rot = 64;
        rp.theta = 10000.0f;
        rp.eps = 1e-6f;
        maple_ref::attn_post_ref(rp);

        maple_test::DeviceBuffer<float> dqkv(qkv_elems), dqn(128), dkn(128);
        maple_test::DeviceBuffer<float> dqout(static_cast<size_t>(n_tokens) * 2048);
        maple_test::DeviceBuffer<uint8_t> dk(cache_bytes), dv(cache_bytes);
        upload_async(dqkv.ptr, qkv.data(), qkv.size(), stream);
        upload_async(dqn.ptr, q_norm.data(), q_norm.size(), stream);
        upload_async(dkn.ptr, k_norm.data(), k_norm.size(), stream);
        CHECK_CUDA(cudaMemsetAsync(dk.ptr, 0xA5, cache_bytes, stream));
        CHECK_CUDA(cudaMemsetAsync(dv.ptr, 0xA5, cache_bytes, stream));

        maple::AttnPostParams p{};
        p.qkv = dqkv.ptr;
        p.q_norm = dqn.ptr;
        p.k_norm = dkn.ptr;
        p.q_f32 = dqout.ptr;
        p.k_cache = dk.ptr;
        p.v_cache = dv.ptr;
        p.n_tokens = n_tokens;
        p.p0 = p0;
        p.n_slots = n_slots;
        p.sliding = sliding;
        p.apply_rope = apply_rope;
        p.rope_n_rot = 64;
        p.rope_theta = 10000.0f;
        p.eps = 1e-6f;
        maple::launch_attn_post(p, stream);
        CHECK_CUDA(cudaGetLastError());

        std::vector<float> q_got(q_ref.size());
        std::vector<uint8_t> k_got(cache_bytes), v_got(cache_bytes);
        download_sync(dqout.ptr, q_got.data(), q_got.size(), stream);
        download_sync(dk.ptr, k_got.data(), k_got.size(), stream);
        download_sync(dv.ptr, v_got.data(), v_got.size(), stream);

        // Q max relative error <= 1e-5.
        double max_ref = 0.0, max_err = 0.0;
        bool finite = true;
        for (size_t i = 0; i < q_ref.size(); ++i) {
            if (!std::isfinite(q_got[i])) finite = false;
            max_ref = std::max(max_ref, static_cast<double>(std::fabs(q_ref[i])));
            max_err = std::max(max_err, static_cast<double>(std::fabs(q_got[i] - q_ref[i])));
        }
        const double limit = 1e-5 * std::max(1e-6, max_ref);
        ++maple_test::g_checks;
        if (!finite || !(max_err <= limit)) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s: Q max_err=%.6g limit=%.6g max_ref=%.6g finite=%d",
                          tag, max_err, limit, max_ref, finite ? 1 : 0);
            maple_test::report_failure(__FILE__, __LINE__, tag, buf);
        }

        // KV bytes bit-exact across all slots (including untouched sentinel slots).
        const bool k_same = std::memcmp(k_got.data(), k_ref.data(), cache_bytes) == 0;
        const bool v_same = std::memcmp(v_got.data(), v_ref.data(), cache_bytes) == 0;
        ++maple_test::g_checks;
        if (!k_same) {
            size_t first = cache_bytes;
            for (size_t i = 0; i < cache_bytes; ++i) {
                if (k_got[i] != k_ref[i]) { first = i; break; }
            }
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s: K cache byte mismatch at %zu got=%u ref=%u",
                          tag, first, first < cache_bytes ? k_got[first] : 0,
                          first < cache_bytes ? k_ref[first] : 0);
            maple_test::report_failure(__FILE__, __LINE__, "attn_post K bytes exact", buf);
        }
        ++maple_test::g_checks;
        if (!v_same) {
            size_t first = cache_bytes;
            for (size_t i = 0; i < cache_bytes; ++i) {
                if (v_got[i] != v_ref[i]) { first = i; break; }
            }
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s: V cache byte mismatch at %zu got=%u ref=%u",
                          tag, first, first < cache_bytes ? v_got[first] : 0,
                          first < cache_bytes ? v_ref[first] : 0);
            maple_test::report_failure(__FILE__, __LINE__, "attn_post V bytes exact", buf);
        }
    };

    // Sliding layers (RoPE on), including ring wrap p=1023 -> 1024 and T=512.
    run_case(1, 0, 1024, true, true, "attn_post_slide_n1_p0");
    run_case(1, 1023, 1024, true, true, "attn_post_slide_n1_p1023");
    run_case(2, 1023, 1024, true, true, "attn_post_slide_n2_wrap");
    run_case(4, 1024, 1024, true, true, "attn_post_slide_n4_p1024");
    run_case(512, 0, 1024, true, true, "attn_post_slide_T512_p0");
    // Full layers (no RoPE).
    run_case(1, 0, 1024, false, false, "attn_post_full_n1_p0");
    run_case(1, 4096, 8192, false, false, "attn_post_full_n1_p4096");
    run_case(2, 4094, 4096, false, false, "attn_post_full_n2_p4094");
    run_case(512, 0, 1024, false, false, "attn_post_full_T512_p0");
    run_case(1, 65024, 65536, false, false, "attn_post_full_n1_p65024");
    // Full layer at high position with T=8 near 65024 (slots p0..p0+7).
    run_case(8, 65024, 65536, false, false, "attn_post_full_T8_p65024");
}

// ---------------------------------------------------------------------------
// Part 3: FlashAttention bridge
// ---------------------------------------------------------------------------
size_t expected_region_bytes(int n_tokens, int n_kv) {
    auto pad128 = [](size_t x) { return (x + 127) & ~static_cast<size_t>(127); };
    size_t end = static_cast<size_t>(n_tokens) * 16 * 128 * 4;
    if (n_tokens > 2) {
        end = pad128(end);
        end += static_cast<size_t>(n_kv) * 4 * 128 * 2;
        end = pad128(end);
        end += static_cast<size_t>(n_kv) * 4 * 128 * 2;
    }
    return end;
}

void test_fa_plan(const maple::FaBridge& bridge) {
    const int nvals[] = {1, 2, 3, 4, 16, 33, 512};
    const int kvvals[] = {256, 1024, 4096, 16384, 65536};
    for (int n : nvals) {
        for (int n_kv : kvvals) {
            if (n * static_cast<int64_t>(n_kv) > 512ll * 65536ll) continue;
            const auto info = bridge.plan(n, n_kv);
            const bool tile = n >= 3;
            CHECK_EQ(info.kernel_kind, tile ? 1 : 0);
            CHECK_EQ(info.used_f16_scratch, tile ? 1 : 0);
            const size_t expect = expected_region_bytes(n, n_kv);
            CHECK_MSG(info.required_region_bytes == expect,
                      "fa plan required_region_bytes");
        }
    }
    // Worst case exactly 132 MiB.
    CHECK_EQ(bridge.plan(512, 65536).required_region_bytes,
             132ull * 1024 * 1024);
    CHECK_EQ(bridge.plan(1, 65536).required_region_bytes, 8192ull);
    CHECK_EQ(bridge.plan(2, 65536).required_region_bytes, 16384ull);
}

struct FaCase {
    int n_tokens;
    int n_kv;
    int p0;
    bool sliding;
    bool full_causal;  // true -> use fill_mask_full_ref with max_context 65536
    const char* tag;
};

std::vector<uint8_t> make_random_q4_cache(int n_kv, maple_test::Rng& rng) {
    // [slot][4 heads][4 blocks * 18B]; each block has fp16 d + 16 nibble bytes.
    const size_t blocks = static_cast<size_t>(n_kv) * 16;
    std::vector<maple_ref::BlockQ4_0> blk(blocks);
    for (size_t i = 0; i < blocks; ++i) {
        blk[i].d = maple_ref::fp32_to_fp16(rng.uniform(0.01f, 0.08f));
        const uint64_t r0 = rng.next_u64(), r1 = rng.next_u64();
        std::memcpy(&blk[i].qs[0], &r0, 8);
        std::memcpy(&blk[i].qs[8], &r1, 8);
    }
    std::vector<uint8_t> bytes(blocks * sizeof(maple_ref::BlockQ4_0));
    std::memcpy(bytes.data(), blk.data(), bytes.size());
    return bytes;
}

void check_fa_against_ref(maple::FaBridge& bridge, cudaStream_t stream,
                          maple_test::DeviceBuffer<uint8_t>& region,
                          const FaCase& c, maple_test::Rng& rng,
                          float* out_copy_for_vec_tile = nullptr,
                          bool store_out = false) {
    const int T = c.n_tokens;
    const int n_kv = c.n_kv;
    const bool sliding = c.sliding;
    const size_t q_elems = static_cast<size_t>(T) * 16 * 128;
    std::vector<float> q(q_elems);
    maple_test::fill_normal(q.data(), q.size(), rng, 0.0f, 1.0f);
    const std::vector<uint8_t> k_host = make_random_q4_cache(n_kv, rng);
    const std::vector<uint8_t> v_host = make_random_q4_cache(n_kv, rng);

    std::vector<uint16_t> mask_host(static_cast<size_t>(T) * n_kv);
    if (sliding) {
        maple_ref::fill_mask_sliding_ref(mask_host.data(), T, n_kv, c.p0);
    } else {
        maple_ref::fill_mask_full_ref(mask_host.data(), T, n_kv, c.p0, 65536);
    }

    maple_test::DeviceBuffer<float> dq(q.size());
    maple_test::DeviceBuffer<uint8_t> dk(k_host.size()), dv(v_host.size());
    maple_test::DeviceBuffer<uint16_t> dmask(mask_host.size());
    upload_async(dq.ptr, q.data(), q.size(), stream);
    upload_async(dk.ptr, k_host.data(), k_host.size(), stream);
    upload_async(dv.ptr, v_host.data(), v_host.size(), stream);
    upload_async(dmask.ptr, mask_host.data(), mask_host.size(), stream);

    maple::FaParams p{};
    p.q = dq.ptr;
    p.k_cache = dk.ptr;
    p.v_cache = dv.ptr;
    p.n_kv = n_kv;
    p.mask = dmask.ptr;
    p.n_tokens = T;
    p.out = reinterpret_cast<float*>(region.ptr);
    p.fa_region_bytes = region.count;
    p.scale = kScale;
    std::string err = "sentinel";
    const bool ok = bridge.run(p, &err);
    ++maple_test::g_checks;
    if (!ok) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "%s: bridge.run failed: %s", c.tag, err.c_str());
        maple_test::report_failure(__FILE__, __LINE__, "FaBridge::run", buf);
        return;
    }
    CHECK_CUDA(cudaGetLastError());
    std::vector<float> out(q_elems);
    download_sync(reinterpret_cast<float*>(region.ptr), out.data(), out.size(), stream);

    std::vector<float> ref(q_elems);
    maple_ref::attention_ref(q.data(), k_host.data(), v_host.data(), T, c.p0, n_kv,
                             n_kv, sliding, 65536, kScale, ref.data());

    double max_ref = 0.0, max_err = 0.0, sum_err = 0.0;
    bool finite = true;
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) finite = false;
        const double e = std::fabs(static_cast<double>(out[i]) - static_cast<double>(ref[i]));
        max_err = std::max(max_err, e);
        sum_err += e;
        max_ref = std::max(max_ref, static_cast<double>(std::fabs(ref[i])));
    }
    const double mean_err = sum_err / static_cast<double>(out.size());
    const double max_limit = 2e-2 * std::max(1e-3, max_ref);
    ++maple_test::g_checks;
    if (!finite || !(mean_err <= 1e-3) || !(max_err <= max_limit)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "%s: mean_err=%.6g (<=1e-3) max_err=%.6g limit=%.6g max_ref=%.6g finite=%d",
                      c.tag, mean_err, max_err, max_limit, max_ref, finite ? 1 : 0);
        maple_test::report_failure(__FILE__, __LINE__, c.tag, buf);
    }
    if (store_out && out_copy_for_vec_tile) {
        std::memcpy(out_copy_for_vec_tile, out.data(), out.size() * sizeof(float));
    }
}

void test_fa_run(cudaStream_t stream) {
    std::string err;
    std::unique_ptr<maple::FaBridge> bridge(maple::FaBridge::create(stream, &err));
    if (!bridge) {
        CHECK_MSG(false, ("FaBridge::create failed: " + err).c_str());
        return;
    }
    CHECK(bridge->supported());
    test_fa_plan(*bridge);

    // Validation error paths (no crash, false + non-empty err).
    if (bridge->supported()) {
        const size_t region_bytes = 132ull * 1024 * 1024;
        maple_test::DeviceBuffer<uint8_t> dummy_region(region_bytes);
        maple_test::DeviceBuffer<float> qd(1024), od(1024);
        maple_test::DeviceBuffer<uint8_t> kd(1024), vd(1024);
        maple_test::DeviceBuffer<uint16_t> md(1024);
        maple::FaParams base{};
        base.q = qd.ptr; base.k_cache = kd.ptr; base.v_cache = vd.ptr;
        base.n_kv = 256; base.mask = md.ptr; base.n_tokens = 1;
        base.out = reinterpret_cast<float*>(dummy_region.ptr);
        base.fa_region_bytes = dummy_region.count;
        base.scale = kScale;
        auto expect_fail = [&](maple::FaParams p, const char* tag) {
            std::string e = "";
            const bool ok = bridge->run(p, &e);
            CHECK_MSG(!ok, tag);
            CHECK_MSG(!e.empty(), tag);
        };
        {
            auto p = base; p.n_tokens = 0;
            expect_fail(p, "fa_run_reject_n_tokens_0");
        }
        {
            auto p = base; p.n_tokens = 513;
            expect_fail(p, "fa_run_reject_n_tokens_513");
        }
        {
            auto p = base; p.n_kv = 300;
            expect_fail(p, "fa_run_reject_n_kv_not_multiple_256");
        }
        {
            auto p = base; p.fa_region_bytes = 8192 - 1;
            expect_fail(p, "fa_run_reject_region_too_small");
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaGetLastError());
    }

    if (!bridge->supported()) {
        std::printf("test_attention: FaBridge not supported on this device, skipping FA run\n");
        bridge->shutdown();
        return;
    }

    maple_test::Rng rng(0xFA120001ULL);
    maple_test::DeviceBuffer<uint8_t> region(132ull * 1024 * 1024);

    const FaCase cases[] = {
        // Vec path (n_tokens <= 2)
        {1, 256, 255, false, true, "fa_vec_T1_kv256_full"},
        {1, 1024, 1023, true, false, "fa_vec_T1_kv1024_slide"},
        {1, 4096, 4095, false, true, "fa_vec_T1_kv4096_full"},
        {1, 16384, 16383, false, true, "fa_vec_T1_kv16384_full"},
        {1, 65536, 65535, false, true, "fa_vec_T1_kv65536_full"},
        {2, 256, 254, true, false, "fa_vec_T2_kv256_slide"},
        {2, 1024, 1022, true, false, "fa_vec_T2_kv1024_slide"},
        {2, 4096, 4094, false, true, "fa_vec_T2_kv4096_full"},
        // Tile path (n_tokens >= 3)
        {3, 256, 253, false, true, "fa_tile_T3_kv256_full"},
        {3, 1024, 1021, true, false, "fa_tile_T3_kv1024_slide"},
        {16, 1024, 1020, true, false, "fa_tile_T16_kv1024_slide_wrap"},
        {16, 4096, 4080, false, true, "fa_tile_T16_kv4096_full"},
        {16, 16384, 16368, false, true, "fa_tile_T16_kv16384_full"},
        {512, 1024, 768, true, false, "fa_tile_T512_kv1024_slide_wrap"},
        {512, 65536, 0, false, true, "fa_tile_T512_kv65536_full"},
    };
    for (const auto& c : cases) {
        check_fa_against_ref(*bridge, stream, region, c, rng);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaGetLastError());
    }

    // Vec vs tile comparison on the same final query (position 511, n_kv=512).
    {
        const int n_kv = 512;
        const int n_tile = 3;
        const int p0_tile = 509;
        const size_t q_elems_tile = static_cast<size_t>(n_tile) * 16 * 128;
        std::vector<float> q_tile(q_elems_tile);
        maple_test::fill_normal(q_tile.data(), q_tile.size(), rng, 0.0f, 1.0f);
        const auto k_host = make_random_q4_cache(n_kv, rng);
        const auto v_host = make_random_q4_cache(n_kv, rng);
        std::vector<uint16_t> mask_tile(static_cast<size_t>(n_tile) * n_kv);
        maple_ref::fill_mask_full_ref(mask_tile.data(), n_tile, n_kv, p0_tile, 65536);
        std::vector<float> q_vec(q_tile.end() - 2048, q_tile.end());
        std::vector<uint16_t> mask_vec(mask_tile.end() - n_kv, mask_tile.end());

        maple_test::DeviceBuffer<float> dqt(q_tile.size()), dqv(q_vec.size());
        maple_test::DeviceBuffer<uint8_t> dk(k_host.size()), dv(v_host.size());
        maple_test::DeviceBuffer<uint16_t> dmt(mask_tile.size()), dmv(mask_vec.size());
        upload_async(dqt.ptr, q_tile.data(), q_tile.size(), stream);
        upload_async(dqv.ptr, q_vec.data(), q_vec.size(), stream);
        upload_async(dk.ptr, k_host.data(), k_host.size(), stream);
        upload_async(dv.ptr, v_host.data(), v_host.size(), stream);
        upload_async(dmt.ptr, mask_tile.data(), mask_tile.size(), stream);
        upload_async(dmv.ptr, mask_vec.data(), mask_vec.size(), stream);

        // Use two output regions to keep both outputs.
        maple_test::DeviceBuffer<uint8_t> region2(16ull * 1024 * 1024);
        maple::FaParams pt{};
        pt.q = dqt.ptr; pt.k_cache = dk.ptr; pt.v_cache = dv.ptr;
        pt.n_kv = n_kv; pt.mask = dmt.ptr; pt.n_tokens = n_tile;
        pt.out = reinterpret_cast<float*>(region.ptr);
        pt.fa_region_bytes = region.count; pt.scale = kScale;
        std::string e;
        CHECK_MSG(bridge->run(pt, &e), e.c_str());
        maple::FaParams pv{};
        pv.q = dqv.ptr; pv.k_cache = dk.ptr; pv.v_cache = dv.ptr;
        pv.n_kv = n_kv; pv.mask = dmv.ptr; pv.n_tokens = 1;
        pv.out = reinterpret_cast<float*>(region2.ptr);
        pv.fa_region_bytes = region2.count; pv.scale = kScale;
        CHECK_MSG(bridge->run(pv, &e), e.c_str());
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> tile_out(q_tile.size()), vec_out(2048);
        download_sync(reinterpret_cast<float*>(region.ptr), tile_out.data(), tile_out.size(), stream);
        download_sync(reinterpret_cast<float*>(region2.ptr), vec_out.data(), vec_out.size(), stream);
        const float* tile_last = tile_out.data() + (n_tile - 1) * 2048;
        double max_ref = 0.0, max_err = 0.0;
        for (int i = 0; i < 2048; ++i) {
            max_ref = std::max(max_ref, static_cast<double>(std::fabs(vec_out[i])));
            max_err = std::max(max_err, static_cast<double>(std::fabs(vec_out[i] - tile_last[i])));
        }
        CHECK_MSG(max_err <= 2e-2 * std::max(1e-3, max_ref),
                  "fa vec vs tile <= 2e-2 relative");
    }

    // Lifetime: explicit shutdown twice, then explicit destroy.
    bridge->shutdown();
    bridge->shutdown();  // idempotent
    bridge.reset();

    // create/run without explicit shutdown: destructor path.
    {
        maple::FaBridge* b2 = maple::FaBridge::create(stream, &err);
        CHECK(b2 != nullptr);
        if (b2) {
            maple::FaParams p{};
            const int T = 1, n_kv = 256;
            std::vector<float> q(2048, 0.01f);
            std::vector<uint8_t> k(static_cast<size_t>(n_kv) * kKvHalf, 0),
                                 v(static_cast<size_t>(n_kv) * kKvHalf, 0);
            std::vector<uint16_t> m(n_kv, 0);
            maple_test::DeviceBuffer<float> dq(q.size());
            maple_test::DeviceBuffer<uint8_t> dk(k.size()), dv(v.size());
            maple_test::DeviceBuffer<uint16_t> dm(m.size());
            upload_async(dq.ptr, q.data(), q.size(), stream);
            upload_async(dk.ptr, k.data(), k.size(), stream);
            upload_async(dv.ptr, v.data(), v.size(), stream);
            upload_async(dm.ptr, m.data(), m.size(), stream);
            maple_test::DeviceBuffer<uint8_t> rgn(16ull * 1024 * 1024);
            p.q = dq.ptr; p.k_cache = dk.ptr; p.v_cache = dv.ptr;
            p.n_kv = n_kv; p.mask = dm.ptr; p.n_tokens = T;
            p.out = reinterpret_cast<float*>(rgn.ptr);
            p.fa_region_bytes = rgn.count; p.scale = kScale;
            CHECK_MSG(b2->run(p, &err), err.c_str());
            CHECK_CUDA(cudaStreamSynchronize(stream));
            delete b2;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaGetLastError());
    }

    // 1000 alternating create/destroy with engine stream alive + leak check.
    {
        size_t free_before = 0, total_mem = 0, free_after = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_before, &total_mem));
        int created = 0;
        for (int i = 0; i < 1000; ++i) {
            std::string e;
            maple::FaBridge* b = maple::FaBridge::create(stream, &e);
            if (!b) {
                CHECK_MSG(false, ("bridge create failed in loop: " + e).c_str());
                break;
            }
            ++created;
            delete b;
        }
        CHECK_EQ(created, 1000);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemGetInfo(&free_after, &total_mem));
        const long long leak = static_cast<long long>(free_before) - static_cast<long long>(free_after);
        CHECK_MSG(leak <= 8ll * 1024 * 1024, "no device memory leak > pool high-water");
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace

int main() {
    if (!maple_test::cuda_available()) {
        std::printf("test_attention: no CUDA device available, skipping\n");
        return 0;
    }
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    test_masks(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    test_attn_post(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    test_fa_run(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaStreamDestroy(stream));
    return maple_test::summary("test_attention");
}
