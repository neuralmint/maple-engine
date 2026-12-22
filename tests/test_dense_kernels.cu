// L1 dense kernel tests: ActQ8/RMSNorm launchers, TQ1_0 decode GEMV (QKV, O),
// TQ1_0 dense GEMM (QKV, O+residual), Q4_K LM head.
// All comparisons are against the independent scalar CPU reference in
// tests/ref_cpu.cpp or exact CPU quantization of downloaded device results.
#include "test_util.h"
#include "ref_cpu.h"

#include "actq8.h"
#include "norm.h"
#include "tq1.h"
#include "q4k.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using maple_ref::ActQ8;
using maple_ref::BlockQ4_K;
using maple_ref::BlockTq1_0;

static_assert(sizeof(maple::ActQ8) == sizeof(ActQ8), "ActQ8 ABI");
static_assert(alignof(maple::ActQ8) == alignof(ActQ8), "ActQ8 alignment");
static_assert(offsetof(maple::ActQ8, d) == offsetof(ActQ8, d), "ActQ8.d offset");
static_assert(offsetof(maple::ActQ8, sum) == offsetof(ActQ8, sum), "ActQ8.sum offset");
static_assert(offsetof(maple::ActQ8, x) == offsetof(ActQ8, x), "ActQ8.x offset");

constexpr int kHidden = maple_ref::kHidden;
constexpr int kTq1Block = 256;

template <typename T>
void upload_async(T* dev, const T* host, size_t n, cudaStream_t stream) {
    if (n) CHECK_CUDA(cudaMemcpyAsync(dev, host, n * sizeof(T), cudaMemcpyHostToDevice, stream));
}

template <typename T>
void download_sync(const T* dev, T* host, size_t n, cudaStream_t stream) {
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (n) CHECK_CUDA(cudaMemcpy(host, dev, n * sizeof(T), cudaMemcpyDeviceToHost));
}

void check_float_vector(const float* got, const float* ref, int n, double rel_gate,
                        const char* tag) {
    double max_ref = 0.0;
    double max_err = 0.0;
    int bad_finite = 0;
    int worst = -1;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) ++bad_finite;
        const double e = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (e > max_err) {
            max_err = e;
            worst = i;
        }
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[i])));
    }
    const double denom = std::max(1e-6, max_ref);
    const double limit = rel_gate * denom;
    ++maple_test::g_checks;
    if (bad_finite != 0 || !(max_err <= limit)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "%s: max_err=%.6g limit=%.6g (rel_gate=%.3g, max_ref=%.6g) worst_idx=%d bad_finite=%d",
                      tag, max_err, limit, rel_gate, max_ref, worst, bad_finite);
        maple_test::report_failure(__FILE__, __LINE__, tag, buf);
    }
}

// ---------------------------------------------------------------------------
// Weight / activation generators
// ---------------------------------------------------------------------------
void make_random_tq1(BlockTq1_0* out, size_t n_blocks, maple_test::Rng& rng) {
    for (size_t b = 0; b < n_blocks; ++b) {
        BlockTq1_0& blk = out[b];
        const uint64_t r0 = rng.next_u64();
        const uint64_t r1 = rng.next_u64();
        for (int i = 0; i < 48; ++i) blk.qs[i] = static_cast<uint8_t>((i < 8 ? (r0 >> (8 * i)) : (r1 >> (8 * (i - 8)))) & 0xFF);
        uint64_t r2 = rng.next_u64();
        for (int i = 0; i < 4; ++i) blk.qh[i] = static_cast<uint8_t>((r2 >> (8 * i)) & 0xFF);
        blk.d = maple_ref::fp32_to_fp16(rng.uniform(0.002f, 0.02f));
    }
}

// Quantize a repeated constant 256-vector: v=-1 -> all-0 trits, v=+1 -> all-2.
void make_constant_tq1(BlockTq1_0* out, size_t n_blocks, float v) {
    std::vector<float> tmp(kTq1Block, v);
    for (size_t b = 0; b < n_blocks; ++b) {
        maple_ref::quantize_tq1_0_ref(tmp.data(), out + b, 1);
    }
}

void dequant_actq8_row(const ActQ8* q, int K, float* out) {
    const int ng = K / 32;
    for (int g = 0; g < ng; ++g) {
        const float d = q[g].d;
        for (int i = 0; i < 32; ++i) out[g * 32 + i] = d * static_cast<float>(q[g].x[i]);
    }
}

void quantize_rows(const float* x, int rows, int cols, std::vector<ActQ8>& out) {
    out.resize(static_cast<size_t>(rows) * (cols / 32));
    maple_ref::quantize_actq8_row(x, rows * cols, out.data());
}

// Reference dense matmul using dequantized TQ1_0 rows and dequantized ActQ8
// tokens (faster than scalar trit dot for T=512 and equivalent within gate).
void ref_qkv_matmul(const std::vector<float>& x_f32, int T,
                    const std::vector<BlockTq1_0>& wq, int nq,
                    const std::vector<BlockTq1_0>& wk, int nk,
                    const std::vector<BlockTq1_0>& wv, int nv,
                    std::vector<float>* out) {
    std::vector<ActQ8> xq;
    quantize_rows(x_f32.data(), T, kHidden, xq);
    std::vector<float> xdeq(static_cast<size_t>(T) * kHidden);
    for (int t = 0; t < T; ++t) {
        dequant_actq8_row(xq.data() + static_cast<size_t>(t) * (kHidden / 32), kHidden,
                          xdeq.data() + static_cast<size_t>(t) * kHidden);
    }
    auto mat = [&](const std::vector<BlockTq1_0>& w, int rows, int col_off) {
        std::vector<float> wdeq(static_cast<size_t>(rows) * kHidden);
        maple_ref::dequantize_tq1_0_ref(w.data(), wdeq.data(), rows * (kHidden / kTq1Block));
        for (int t = 0; t < T; ++t) {
            const float* xv = xdeq.data() + static_cast<size_t>(t) * kHidden;
            float* dst = out->data() + static_cast<size_t>(t) * 3072 + col_off;
            for (int r = 0; r < rows; ++r) {
                dst[r] = maple_ref::dot_f32(wdeq.data() + static_cast<size_t>(r) * kHidden,
                                            xv, kHidden);
            }
        }
    };
    out->assign(static_cast<size_t>(T) * 3072, 0.0f);
    mat(wq, nq, 0);
    mat(wk, nk, nq);
    mat(wv, nv, nq + nk);
}

void ref_o_matmul(const std::vector<float>& x_f32, int T,
                  const std::vector<BlockTq1_0>& wo, int rows,
                  const std::vector<float>& residual,
                  std::vector<float>* out) {
    std::vector<ActQ8> xq;
    quantize_rows(x_f32.data(), T, kHidden, xq);
    std::vector<float> xdeq(static_cast<size_t>(T) * kHidden);
    for (int t = 0; t < T; ++t) {
        dequant_actq8_row(xq.data() + static_cast<size_t>(t) * (kHidden / 32), kHidden,
                          xdeq.data() + static_cast<size_t>(t) * kHidden);
    }
    std::vector<float> wdeq(static_cast<size_t>(rows) * kHidden);
    maple_ref::dequantize_tq1_0_ref(wo.data(), wdeq.data(), rows * (kHidden / kTq1Block));
    out->resize(static_cast<size_t>(T) * rows);
    for (int t = 0; t < T; ++t) {
        const float* xv = xdeq.data() + static_cast<size_t>(t) * kHidden;
        const float* rv = residual.data() + static_cast<size_t>(t) * rows;
        float* dst = out->data() + static_cast<size_t>(t) * rows;
        for (int r = 0; r < rows; ++r) {
            dst[r] = maple_ref::dot_f32(wdeq.data() + static_cast<size_t>(r) * kHidden,
                                        xv, kHidden) + rv[r];
        }
    }
}

// ---------------------------------------------------------------------------
// Norm / ActQ8 kernels
// ---------------------------------------------------------------------------
void test_norm_actq8(cudaStream_t stream) {
    maple_test::Rng rng(0x51A7E123ULL);
    // ---- launch_actq8: exact bytes vs CPU quantization ----
    for (int n : {1, 7}) {
        std::vector<float> x(static_cast<size_t>(n) * kHidden);
        maple_test::fill_normal(x.data(), x.size(), rng, 0.0f, 1.0f);
        // Row 0: zero group and round-to-nearest-even tie group.
        if (n >= 1) {
            for (int i = 0; i < 32; ++i) x[i] = 0.0f;
            for (int i = 32; i < 64; ++i) x[i] = 0.0f;
            x[32 + 0] = 127.0f;   // d = 1.0 in group 1
            x[32 + 1] = 0.5f;
            x[32 + 2] = 1.5f;
            x[32 + 3] = 2.5f;
            x[32 + 4] = 3.5f;
            x[32 + 5] = -0.5f;
            x[32 + 6] = -1.5f;
            x[32 + 7] = -2.5f;
            x[32 + 8] = -3.5f;
            x[32 + 9] = 127.0f;
            for (int i = 10; i < 32; ++i) x[32 + i] = 0.0f;
        }
        // Row 1 (if present): all-zero row.
        if (n >= 2) {
            for (int i = 0; i < kHidden; ++i) x[kHidden + i] = 0.0f;
        }
        std::vector<ActQ8> ref_q(static_cast<size_t>(n) * (kHidden / 32));
        maple_ref::quantize_actq8_row(x.data(), n * kHidden, ref_q.data());

        maple_test::DeviceBuffer<float> dx(x.size());
        maple_test::DeviceBuffer<ActQ8> dq(ref_q.size());
        upload_async(dx.ptr, x.data(), x.size(), stream);
        maple::launch_actq8(dx.ptr,
                            reinterpret_cast<maple::ActQ8*>(dq.ptr), n, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<ActQ8> got_q(ref_q.size());
        download_sync(dq.ptr, got_q.data(), got_q.size(), stream);
        const bool same = std::memcmp(got_q.data(), ref_q.data(),
                                      got_q.size() * sizeof(ActQ8)) == 0;
        CHECK_MSG(same, n == 1 ? "launch_actq8 n=1 bit-exact" : "launch_actq8 n=7 bit-exact");
    }

    // ---- launch_rmsnorm_actq8: x_norm tolerance + x_q8 exact vs CPU quant of device x_norm ----
    for (int n : {1, 7, 512}) {
        std::vector<float> x(static_cast<size_t>(n) * kHidden);
        maple_test::fill_normal(x.data(), x.size(), rng, 0.0f, 1.0f);
        if (n >= 2) {
            // One zero row exercises the eps-only norm path and zero ActQ8.
            for (int i = 0; i < kHidden; ++i) x[kHidden + i] = 0.0f;
        }
        std::vector<float> w(kHidden);
        maple_test::fill_normal(w.data(), w.size(), rng, 1.0f, 0.2f);
        // Ensure weights are positive-ish / nondegenerate.
        for (int i = 0; i < kHidden; ++i) w[i] = 0.5f + 0.5f * std::fabs(w[i]);

        std::vector<ActQ8> dev_ref_q(static_cast<size_t>(n) * (kHidden / 32));
        // Reference x_norm (independent CPU rmsnorm).
        std::vector<float> ref_xnorm(static_cast<size_t>(n) * kHidden);
        for (int t = 0; t < n; ++t) {
            maple_ref::rmsnorm_ref(x.data() + static_cast<size_t>(t) * kHidden,
                                   w.data(), kHidden, 1e-6f,
                                   ref_xnorm.data() + static_cast<size_t>(t) * kHidden);
        }

        maple_test::DeviceBuffer<float> dx(x.size()), dw(kHidden), dxn(x.size());
        maple_test::DeviceBuffer<ActQ8> dq(dev_ref_q.size());
        upload_async(dx.ptr, x.data(), x.size(), stream);
        upload_async(dw.ptr, w.data(), w.size(), stream);
        maple::launch_rmsnorm_actq8(dx.ptr, dw.ptr, dxn.ptr,
                                    reinterpret_cast<maple::ActQ8*>(dq.ptr), n, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<float> got_xnorm(x.size());
        std::vector<ActQ8> got_q(dev_ref_q.size());
        download_sync(dxn.ptr, got_xnorm.data(), got_xnorm.size(), stream);
        download_sync(dq.ptr, got_q.data(), got_q.size(), stream);

        // Independent x_norm gate: 2e-5 relative.
        double max_ref = 0.0, max_err = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(got_xnorm[i])) {
                CHECK_MSG(false, "rmsnorm non-finite");
                break;
            }
            max_ref = std::max(max_ref, static_cast<double>(std::fabs(ref_xnorm[i])));
            max_err = std::max(max_err, static_cast<double>(std::fabs(got_xnorm[i] - ref_xnorm[i])));
        }
        CHECK_MSG(max_err <= 2e-5 * std::max(1.0, max_ref),
                  "rmsnorm x_norm within 2e-5 rel");

        // x_q8 must be bit-identical to CPU quantization of the *device* x_norm.
        std::vector<ActQ8> cpu_from_dev(dev_ref_q.size());
        maple_ref::quantize_actq8_row(got_xnorm.data(), n * kHidden, cpu_from_dev.data());
        const bool q_same = std::memcmp(got_q.data(), cpu_from_dev.data(),
                                        got_q.size() * sizeof(ActQ8)) == 0;
        CHECK_MSG(q_same, "rmsnorm x_q8 bit-exact vs CPU quant of device x_norm");
        // Zero row must produce zero activation.
        if (n >= 2) {
            const ActQ8* row1 = got_q.data() + (kHidden / 32);
            bool z = true;
            for (int g = 0; g < kHidden / 32; ++g) {
                z = z && row1[g].d == 0.0f && row1[g].sum == 0;
                for (int i = 0; i < 32; ++i) z = z && row1[g].x[i] == 0;
            }
            CHECK(z);
        }
    }

    // Also verify launch_rmsnorm_actq8 accepts x_norm == nullptr.
    {
        const int n = 3;
        std::vector<float> x(static_cast<size_t>(n) * kHidden), w(kHidden);
        maple_test::fill_normal(x.data(), x.size(), rng, 0.0f, 1.0f);
        maple_test::fill_uniform(w.data(), w.size(), rng, 0.5f, 1.5f);
        std::vector<ActQ8> ref_q(static_cast<size_t>(n) * (kHidden / 32));
        maple_ref::quantize_actq8_row(x.data(), n * kHidden, ref_q.data());
        // Reference quant must be computed from the normalized values, so build
        // them explicitly.
        std::vector<float> xn(x.size());
        for (int t = 0; t < n; ++t) {
            maple_ref::rmsnorm_ref(x.data() + static_cast<size_t>(t) * kHidden,
                                   w.data(), kHidden, 1e-6f,
                                   xn.data() + static_cast<size_t>(t) * kHidden);
        }
        maple_ref::quantize_actq8_row(xn.data(), n * kHidden, ref_q.data());
        maple_test::DeviceBuffer<float> dx(x.size()), dw(kHidden);
        maple_test::DeviceBuffer<ActQ8> dq(ref_q.size());
        upload_async(dx.ptr, x.data(), x.size(), stream);
        upload_async(dw.ptr, w.data(), w.size(), stream);
        maple::launch_rmsnorm_actq8(dx.ptr, dw.ptr, nullptr,
                                    reinterpret_cast<maple::ActQ8*>(dq.ptr), n, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<ActQ8> got(ref_q.size());
        download_sync(dq.ptr, got.data(), got.size(), stream);
        // Quantization boundary risk is tiny for random data; compare via
        // dequantized error to stay robust while still checking values.
        bool close = true;
        for (int t = 0; t < n; ++t) {
            for (int g = 0; g < kHidden / 32; ++g) {
                const ActQ8& a = got[static_cast<size_t>(t) * (kHidden / 32) + g];
                const ActQ8& b = ref_q[static_cast<size_t>(t) * (kHidden / 32) + g];
                close = close && std::fabs(a.d - b.d) <= 2e-5f * std::max(1.0f, std::fabs(b.d));
                int32_t s = 0;
                for (int i = 0; i < 32; ++i) {
                    s += a.x[i];
                    const float va = a.d * static_cast<float>(a.x[i]);
                    const float vb = b.d * static_cast<float>(b.x[i]);
                    close = close && std::fabs(va - vb) <= 2e-5f + 0.51f * (a.d + b.d);
                }
                close = close && s == a.sum && a.sum == b.sum;
            }
        }
        CHECK(close);
    }

    // ---- launch_output_norm_actq8 ----
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> hidden(kHidden), onorm(kHidden);
        if (trial == 0) {
            maple_test::fill_normal(hidden.data(), hidden.size(), rng, 0.0f, 1.0f);
            maple_test::fill_uniform(onorm.data(), onorm.size(), rng, 0.5f, 1.5f);
        } else if (trial == 1) {
            std::fill(hidden.begin(), hidden.end(), 0.0f);
            maple_test::fill_uniform(onorm.data(), onorm.size(), rng, 0.5f, 1.5f);
        } else {
            maple_test::fill_uniform(hidden.data(), hidden.size(), rng, -10.0f, 10.0f);
            maple_test::fill_uniform(onorm.data(), onorm.size(), rng, 0.5f, 1.5f);
        }
        std::vector<float> ref_xn(kHidden);
        maple_ref::rmsnorm_ref(hidden.data(), onorm.data(), kHidden, 1e-6f, ref_xn.data());
        std::vector<ActQ8> ref_q(kHidden / 32);
        maple_ref::quantize_actq8_row(ref_xn.data(), kHidden, ref_q.data());

        maple_test::DeviceBuffer<float> dh(kHidden), dn(kHidden);
        maple_test::DeviceBuffer<ActQ8> dq(kHidden / 32);
        upload_async(dh.ptr, hidden.data(), hidden.size(), stream);
        upload_async(dn.ptr, onorm.data(), onorm.size(), stream);
        maple::launch_output_norm_actq8(dh.ptr, dn.ptr,
                                        reinterpret_cast<maple::ActQ8*>(dq.ptr), stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<ActQ8> got(kHidden / 32);
        download_sync(dq.ptr, got.data(), got.size(), stream);
        // Validate dtype scale, sums, and dequantized closeness to CPU norm.
        bool ok = true;
        for (int g = 0; g < kHidden / 32; ++g) {
            const ActQ8& a = got[g];
            const ActQ8& b = ref_q[g];
            if (!(std::fabs(a.d - b.d) <= 2e-4f * std::max(1e-6f, std::fabs(b.d)) + 1e-9f)) ok = false;
            int32_t sum = 0;
            for (int i = 0; i < 32; ++i) {
                if (a.x[i] < -127 || a.x[i] > 127) ok = false;
                sum += a.x[i];
                const double va = static_cast<double>(a.d) * a.x[i];
                const double vr = ref_xn[g * 32 + i];
                const double bound = 0.51 * static_cast<double>(b.d) +
                                     5e-5 * std::max(1.0, std::fabs(vr)) + 1e-7;
                if (!(std::fabs(va - vr) <= bound)) ok = false;
            }
            if (sum != a.sum) ok = false;
            if (trial == 1 && (a.d != 0.0f || a.sum != 0)) ok = false;
        }
        CHECK_MSG(ok, "output_norm_actq8 dequantized values match CPU norm");
    }
}

// ---------------------------------------------------------------------------
// TQ1_0 decode GEMV: fused RMSNorm+QKV and O+residual
// ---------------------------------------------------------------------------
void test_tq1_decode(cudaStream_t stream) {
    maple_test::Rng rng(0xD3C0DE01ULL);
    const int nq = 2048, nk = 512, nv = 512;
    const size_t nblocks_q = static_cast<size_t>(nq) * (kHidden / kTq1Block);
    const size_t nblocks_k = static_cast<size_t>(nk) * (kHidden / kTq1Block);
    const size_t nblocks_v = static_cast<size_t>(nv) * (kHidden / kTq1Block);

    std::vector<BlockTq1_0> wq(nblocks_q), wk(nblocks_k), wv(nblocks_v), wo(nblocks_q);
    make_random_tq1(wq.data(), wq.size(), rng);
    make_random_tq1(wk.data(), wk.size(), rng);
    make_random_tq1(wv.data(), wv.size(), rng);
    make_random_tq1(wo.data(), wo.size(), rng);

    maple_test::DeviceBuffer<BlockTq1_0> dq(nblocks_q), dk(nblocks_k), dv(nblocks_v), d_o(nblocks_q);
    upload_async(dq.ptr, wq.data(), wq.size(), stream);
    upload_async(dk.ptr, wk.data(), wk.size(), stream);
    upload_async(dv.ptr, wv.data(), wv.size(), stream);
    upload_async(d_o.ptr, wo.data(), wo.size(), stream);

    std::vector<float> hidden(kHidden), anorm(kHidden);
    maple_test::fill_normal(hidden.data(), hidden.size(), rng, 0.0f, 1.0f);
    maple_test::fill_uniform(anorm.data(), anorm.size(), rng, 0.5f, 1.5f);
    maple_test::DeviceBuffer<float> dh(kHidden), dan(kHidden), dqkv(3072), da(2048), dr(2048), dout(2048);
    upload_async(dh.ptr, hidden.data(), hidden.size(), stream);
    upload_async(dan.ptr, anorm.data(), anorm.size(), stream);

    // ---- QKV decode vs reference ----
    auto check_qkv = [&](const std::vector<BlockTq1_0>& wq_h, const std::vector<BlockTq1_0>& wk_h,
                         const std::vector<BlockTq1_0>& wv_h, const char* tag) {
        std::vector<float> xnorm(kHidden);
        maple_ref::rmsnorm_ref(hidden.data(), anorm.data(), kHidden, 1e-6f, xnorm.data());
        std::vector<ActQ8> xq(kHidden / 32);
        maple_ref::quantize_actq8_row(xnorm.data(), kHidden, xq.data());
        std::vector<float> ref(3072);
        maple_ref::tq1_gemv_actq8(wq_h.data(), nq, kHidden, xq.data(), ref.data());
        maple_ref::tq1_gemv_actq8(wk_h.data(), nk, kHidden, xq.data(), ref.data() + nq);
        maple_ref::tq1_gemv_actq8(wv_h.data(), nv, kHidden, xq.data(), ref.data() + nq + nk);

        maple::QkvDecodeParams p{};
        p.hidden = dh.ptr;
        p.attn_norm = dan.ptr;
        p.w_q = dq.ptr;
        p.w_k = dk.ptr;
        p.w_v = dv.ptr;
        p.qkv = dqkv.ptr;
        // Swap in pattern weights by re-uploading when requested.
        (void)wq_h; (void)wk_h; (void)wv_h;
        maple::launch_rmsnorm_qkv_decode(p, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<float> got(3072);
        download_sync(dqkv.ptr, got.data(), got.size(), stream);
        check_float_vector(got.data(), ref.data(), 3072, 2e-3, tag);
    };

    check_qkv(wq, wk, wv, "qkv_decode_random");

    // ---- QKV decode with all-0 / all-2 trit blocks (zero-point correction) ----
    {
        std::vector<BlockTq1_0> zq(nblocks_q), zk(nblocks_k), zv(nblocks_v);
        make_constant_tq1(zq.data(), zq.size(), -1.0f);  // weights all -1
        make_constant_tq1(zk.data(), zk.size(), +1.0f);  // weights all +1
        make_constant_tq1(zv.data(), zv.size(), -1.0f);
        upload_async(dq.ptr, zq.data(), zq.size(), stream);
        upload_async(dk.ptr, zk.data(), zk.size(), stream);
        upload_async(dv.ptr, zv.data(), zv.size(), stream);
        maple_test::DeviceBuffer<float> dqkv2(3072);
        std::vector<float> xnorm(kHidden);
        maple_ref::rmsnorm_ref(hidden.data(), anorm.data(), kHidden, 1e-6f, xnorm.data());
        std::vector<ActQ8> xq(kHidden / 32);
        maple_ref::quantize_actq8_row(xnorm.data(), kHidden, xq.data());
        std::vector<float> ref(3072);
        maple_ref::tq1_gemv_actq8(zq.data(), nq, kHidden, xq.data(), ref.data());
        maple_ref::tq1_gemv_actq8(zk.data(), nk, kHidden, xq.data(), ref.data() + nq);
        maple_ref::tq1_gemv_actq8(zv.data(), nv, kHidden, xq.data(), ref.data() + nq + nk);
        maple::QkvDecodeParams p{};
        p.hidden = dh.ptr; p.attn_norm = dan.ptr;
        p.w_q = dq.ptr; p.w_k = dk.ptr; p.w_v = dv.ptr; p.qkv = dqkv2.ptr;
        maple::launch_rmsnorm_qkv_decode(p, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<float> got(3072);
        download_sync(dqkv2.ptr, got.data(), got.size(), stream);
        check_float_vector(got.data(), ref.data(), 3072, 2e-3, "qkv_decode_all0_all2_trits");
        // Zero hidden input -> zero outputs.
        maple_test::DeviceBuffer<float> dz(kHidden), dzero(3072);
        CHECK_CUDA(cudaMemsetAsync(dz.ptr, 0, kHidden * sizeof(float), stream));
        p.hidden = dz.ptr; p.qkv = dzero.ptr;
        maple::launch_rmsnorm_qkv_decode(p, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<float> zgot(3072);
        download_sync(dzero.ptr, zgot.data(), zgot.size(), stream);
        double zmax = 0.0;
        for (float v : zgot) zmax = std::max(zmax, static_cast<double>(std::fabs(v)));
        CHECK_MSG(zmax <= 1e-6, "qkv decode zero hidden -> zero output");
        // Restore random weights on device.
        upload_async(dq.ptr, wq.data(), wq.size(), stream);
        upload_async(dk.ptr, wk.data(), wk.size(), stream);
        upload_async(dv.ptr, wv.data(), wv.size(), stream);
    }

    // ---- O decode + residual ----
    auto check_o = [&](const std::vector<BlockTq1_0>& wo_h, const char* tag) {
        std::vector<float> attn_out(kHidden), residual(kHidden);
        maple_test::fill_normal(attn_out.data(), attn_out.size(), rng, 0.0f, 1.0f);
        maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);
        upload_async(da.ptr, attn_out.data(), attn_out.size(), stream);
        upload_async(dr.ptr, residual.data(), residual.size(), stream);
        maple::ODecodeParams p{};
        p.attn_out = da.ptr; p.w_o = d_o.ptr; p.residual = dr.ptr; p.out = dout.ptr;
        maple::launch_o_gemv_residual_decode(p, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<float> got(kHidden);
        download_sync(dout.ptr, got.data(), got.size(), stream);

        std::vector<ActQ8> aq(kHidden / 32);
        maple_ref::quantize_actq8_row(attn_out.data(), kHidden, aq.data());
        std::vector<float> ref(kHidden);
        maple_ref::tq1_gemv_actq8(wo_h.data(), kHidden, kHidden, aq.data(), ref.data());
        for (int i = 0; i < kHidden; ++i) ref[i] += residual[i];
        check_float_vector(got.data(), ref.data(), kHidden, 2e-3, tag);
    };
    check_o(wo, "o_decode_random");

    // O decode with all-0 trit weight pattern.
    {
        std::vector<BlockTq1_0> zo(nblocks_q);
        make_constant_tq1(zo.data(), zo.size(), -1.0f);
        upload_async(d_o.ptr, zo.data(), zo.size(), stream);
        std::vector<float> attn_out(kHidden), residual(kHidden);
        maple_test::fill_normal(attn_out.data(), attn_out.size(), rng, 0.0f, 1.0f);
        maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);
        upload_async(da.ptr, attn_out.data(), attn_out.size(), stream);
        upload_async(dr.ptr, residual.data(), residual.size(), stream);
        maple::ODecodeParams p{};
        p.attn_out = da.ptr; p.w_o = d_o.ptr; p.residual = dr.ptr; p.out = dout.ptr;
        maple::launch_o_gemv_residual_decode(p, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<float> got(kHidden);
        download_sync(dout.ptr, got.data(), got.size(), stream);
        std::vector<ActQ8> aq(kHidden / 32);
        maple_ref::quantize_actq8_row(attn_out.data(), kHidden, aq.data());
        std::vector<float> ref(kHidden);
        maple_ref::tq1_gemv_actq8(zo.data(), kHidden, kHidden, aq.data(), ref.data());
        for (int i = 0; i < kHidden; ++i) ref[i] += residual[i];
        check_float_vector(got.data(), ref.data(), kHidden, 2e-3, "o_decode_all0_trits");
    }
}

// ---------------------------------------------------------------------------
// TQ1_0 dense GEMM (QKV and O+residual) + T=1 equivalence with decode
// ---------------------------------------------------------------------------
void test_tq1_gemm(cudaStream_t stream) {
    maple_test::Rng rng(0x6E4A0001ULL);
    const int nq = 2048, nk = 512, nv = 512, nout = 2048;
    const size_t nblocks_q = static_cast<size_t>(nq) * (kHidden / kTq1Block);
    const size_t nblocks_k = static_cast<size_t>(nk) * (kHidden / kTq1Block);
    const size_t nblocks_v = static_cast<size_t>(nv) * (kHidden / kTq1Block);
    std::vector<BlockTq1_0> wq(nblocks_q), wk(nblocks_k), wv(nblocks_v), wo(nblocks_q);
    make_random_tq1(wq.data(), wq.size(), rng);
    make_random_tq1(wk.data(), wk.size(), rng);
    make_random_tq1(wv.data(), wv.size(), rng);
    make_random_tq1(wo.data(), wo.size(), rng);

    maple_test::DeviceBuffer<BlockTq1_0> dq(nblocks_q), dk(nblocks_k), dv(nblocks_v), d_o(nblocks_q);
    upload_async(dq.ptr, wq.data(), wq.size(), stream);
    upload_async(dk.ptr, wk.data(), wk.size(), stream);
    upload_async(dv.ptr, wv.data(), wv.size(), stream);
    upload_async(d_o.ptr, wo.data(), wo.size(), stream);

    // Pre-dequantized weights for the fast reference matmul (only for T>1
    // or all sizes; T=1 also cross-checked against exact decode).
    const int kMaxT = 512;
    maple_test::DeviceBuffer<ActQ8> dxq(static_cast<size_t>(kMaxT) * (kHidden / 32));
    maple_test::DeviceBuffer<float> dqkv(static_cast<size_t>(kMaxT) * 3072);
    maple_test::DeviceBuffer<float> dres(static_cast<size_t>(kMaxT) * kHidden);
    maple_test::DeviceBuffer<float> dout(static_cast<size_t>(kMaxT) * kHidden);

    const int Ts[] = {1, 2, 3, 7, 8, 15, 16, 17, 33, 512};
    for (int T : Ts) {
        std::vector<float> x_f32(static_cast<size_t>(T) * kHidden);
        maple_test::fill_normal(x_f32.data(), x_f32.size(), rng, 0.0f, 1.0f);
        std::vector<ActQ8> xq(static_cast<size_t>(T) * (kHidden / 32));
        maple_ref::quantize_actq8_row(x_f32.data(), T * kHidden, xq.data());
        std::vector<float> residual(static_cast<size_t>(T) * nout);
        maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);

        upload_async(reinterpret_cast<ActQ8*>(dxq.ptr), xq.data(), xq.size(), stream);
        upload_async(dres.ptr, residual.data(), residual.size(), stream);

        maple::launch_qkv_gemm(reinterpret_cast<const maple::ActQ8*>(dxq.ptr), T,
                               dq.ptr, dk.ptr, dv.ptr, dqkv.ptr, stream);
        CHECK_CUDA(cudaGetLastError());
        maple::launch_o_gemm_residual(reinterpret_cast<const maple::ActQ8*>(dxq.ptr), T,
                                      d_o.ptr, dres.ptr, dout.ptr, stream);
        CHECK_CUDA(cudaGetLastError());

        std::vector<float> got_qkv(static_cast<size_t>(T) * 3072);
        std::vector<float> got_o(static_cast<size_t>(T) * nout);
        download_sync(dqkv.ptr, got_qkv.data(), got_qkv.size(), stream);
        download_sync(dout.ptr, got_o.data(), got_o.size(), stream);

        std::vector<float> ref_qkv, ref_o;
        ref_qkv_matmul(x_f32, T, wq, nq, wk, nk, wv, nv, &ref_qkv);
        ref_o_matmul(x_f32, T, wo, nout, residual, &ref_o);

        char tag[64];
        std::snprintf(tag, sizeof(tag), "qkv_gemm_T=%d", T);
        check_float_vector(got_qkv.data(), ref_qkv.data(), T * 3072, 2e-3, tag);
        std::snprintf(tag, sizeof(tag), "o_gemm_T=%d", T);
        check_float_vector(got_o.data(), ref_o.data(), T * nout, 2e-3, tag);
    }

    // ---- T=1 GEMM vs decode kernel equivalence (same quantized activation) ----
    {
        std::vector<float> hidden(kHidden), anorm(kHidden);
        maple_test::fill_normal(hidden.data(), hidden.size(), rng, 0.0f, 1.0f);
        maple_test::fill_uniform(anorm.data(), anorm.size(), rng, 0.5f, 1.5f);
        maple_test::DeviceBuffer<float> dh(kHidden), dan(kHidden), dqkv_d(3072), dqkv_g(3072);
        maple_test::DeviceBuffer<ActQ8> xq1(kHidden / 32);
        upload_async(dh.ptr, hidden.data(), hidden.size(), stream);
        upload_async(dan.ptr, anorm.data(), anorm.size(), stream);
        maple::launch_rmsnorm_actq8(dh.ptr, dan.ptr, nullptr,
                                    reinterpret_cast<maple::ActQ8*>(xq1.ptr), 1, stream);
        maple::QkvDecodeParams p{};
        p.hidden = dh.ptr; p.attn_norm = dan.ptr;
        p.w_q = dq.ptr; p.w_k = dk.ptr; p.w_v = dv.ptr; p.qkv = dqkv_d.ptr;
        maple::launch_rmsnorm_qkv_decode(p, stream);
        maple::launch_qkv_gemm(reinterpret_cast<const maple::ActQ8*>(xq1.ptr), 1,
                               dq.ptr, dk.ptr, dv.ptr, dqkv_g.ptr, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<float> gd(3072), gg(3072);
        download_sync(dqkv_d.ptr, gd.data(), gd.size(), stream);
        download_sync(dqkv_g.ptr, gg.data(), gg.size(), stream);
        double maxd = 0.0, maxref = 0.0;
        for (int i = 0; i < 3072; ++i) {
            maxd = std::max(maxd, static_cast<double>(std::fabs(gd[i] - gg[i])));
            maxref = std::max(maxref, static_cast<double>(std::fabs(gd[i])));
        }
        CHECK_MSG(maxd <= 1e-5 * std::max(1.0, maxref),
                  "qkv GEMM T=1 identical to decode within 1e-5");

        // O: GEMM T=1 with launch_actq8 vs O decode.
        std::vector<float> attn_out(kHidden), residual(kHidden);
        maple_test::fill_normal(attn_out.data(), attn_out.size(), rng, 0.0f, 1.0f);
        maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);
        maple_test::DeviceBuffer<float> da(kHidden), dres(kHidden), do_d(kHidden), do_g(kHidden);
        upload_async(da.ptr, attn_out.data(), attn_out.size(), stream);
        upload_async(dres.ptr, residual.data(), residual.size(), stream);
        maple::launch_actq8(da.ptr, reinterpret_cast<maple::ActQ8*>(xq1.ptr), 1, stream);
        maple::ODecodeParams op{};
        op.attn_out = da.ptr; op.w_o = d_o.ptr; op.residual = dres.ptr; op.out = do_d.ptr;
        maple::launch_o_gemv_residual_decode(op, stream);
        maple::launch_o_gemm_residual(reinterpret_cast<const maple::ActQ8*>(xq1.ptr), 1,
                                      d_o.ptr, dres.ptr, do_g.ptr, stream);
        CHECK_CUDA(cudaGetLastError());
        std::vector<float> od(kHidden), og(kHidden);
        download_sync(do_d.ptr, od.data(), od.size(), stream);
        download_sync(do_g.ptr, og.data(), og.size(), stream);
        maxd = 0.0; maxref = 0.0;
        for (int i = 0; i < kHidden; ++i) {
            maxd = std::max(maxd, static_cast<double>(std::fabs(od[i] - og[i])));
            maxref = std::max(maxref, static_cast<double>(std::fabs(od[i])));
        }
        CHECK_MSG(maxd <= 1e-5 * std::max(1.0, maxref),
                  "O GEMM T=1 identical to decode within 1e-5");
    }
}

// ---------------------------------------------------------------------------
// Q4_K LM head
// ---------------------------------------------------------------------------
void test_lm_head(cudaStream_t stream) {
    maple_test::Rng rng(0x4B4B0001ULL);
    const int rows = maple::kLmHeadRows;
    const int K = maple::kLmHeadK;
    const int blocks_per_row = K / 256;
    const size_t nblocks = static_cast<size_t>(rows) * blocks_per_row;

    std::vector<BlockQ4_K> head(nblocks);
    for (size_t i = 0; i < nblocks; ++i) {
        BlockQ4_K& b = head[i];
        b.d = maple_ref::fp32_to_fp16(rng.uniform(0.002f, 0.02f));
        b.dmin = maple_ref::fp32_to_fp16(rng.uniform(0.0f, 0.01f));
        const uint64_t r0 = rng.next_u64();
        const uint64_t r1 = rng.next_u64();
        for (int j = 0; j < 12; ++j) {
            const uint64_t src = (j < 8) ? r0 : r1;
            b.scales[j] = static_cast<uint8_t>((src >> (8 * (j & 7))) & 0xFF);
        }
        for (int j = 0; j < 128; j += 8) {
            const uint64_t r = rng.next_u64();
            std::memcpy(&b.qs[j], &r, 8);
        }
    }

    maple_test::DeviceBuffer<BlockQ4_K> dhead(nblocks);
    CHECK_CUDA(cudaMemcpyAsync(dhead.ptr, head.data(), nblocks * sizeof(BlockQ4_K),
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<float> x_f32(K);
    maple_test::fill_normal(x_f32.data(), x_f32.size(), rng, 0.0f, 1.0f);
    std::vector<ActQ8> xq(K / 32);
    maple_ref::quantize_actq8_row(x_f32.data(), K, xq.data());
    maple_test::DeviceBuffer<ActQ8> dxq(K / 32);
    maple_test::DeviceBuffer<float> dlogits(rows);
    upload_async(dxq.ptr, xq.data(), xq.size(), stream);

    maple::launch_lm_head_q4k(reinterpret_cast<const maple::ActQ8*>(dxq.ptr),
                              dhead.ptr, dlogits.ptr, stream);
    CHECK_CUDA(cudaGetLastError());

    std::vector<float> logits(rows);
    download_sync(dlogits.ptr, logits.data(), logits.size(), stream);

    bool all_finite = true;
    for (int r = 0; r < rows; ++r) {
        if (!std::isfinite(logits[r])) {
            all_finite = false;
            break;
        }
    }
    CHECK_MSG(all_finite, "lm_head all 151936 logits finite");

    // Validate a subset of rows against dequantized F32 dot.
    std::vector<float> xdeq(K);
    dequant_actq8_row(xq.data(), K, xdeq.data());
    const int check_rows[] = {
        0, 1, 2, 7, 15, 16, 17, 31, 32, 63, 127, 255, 256, 511, 512, 1023, 4095,
        4096, 8191, 16383, 32767, 65535, 100000, 131071, 151919, 151920, 151934,
        151935,
    };
    for (int r : check_rows) {
        std::vector<float> wdeq(K);
        maple_ref::dequantize_q4_K_ref(
            head.data() + static_cast<size_t>(r) * blocks_per_row, wdeq.data(), K);
        double ref = 0.0;
        for (int i = 0; i < K; ++i) {
            ref += static_cast<double>(wdeq[i]) * static_cast<double>(xdeq[i]);
        }
        const double got = static_cast<double>(logits[r]);
        const double err = std::fabs(got - ref);
        const double limit = 1e-4 * std::max(1e-6, std::fabs(ref));
        ++maple_test::g_checks;
        if (!(err <= limit)) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "lm_head row %d: got %.6g ref %.6g err %.6g limit %.6g",
                          r, got, ref, err, limit);
            maple_test::report_failure(__FILE__, __LINE__, "lm_head row subset", buf);
        }
    }
}

}  // namespace

int main() {
    if (!maple_test::cuda_available()) {
        std::printf("test_dense_kernels: no CUDA device available, skipping\n");
        return 0;
    }
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    test_norm_actq8(stream);
    test_tq1_decode(stream);
    test_tq1_gemm(stream);
    test_lm_head(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaStreamDestroy(stream));
    return maple_test::summary("test_dense_kernels");
}
