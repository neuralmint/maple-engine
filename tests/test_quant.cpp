// L0 format / quantization exactness tests.
// Oracle: tests/ref_cpu.{h,cpp} (independent scalar implementation) AND the
// vendored ggml reference quant/dequant routines (ggml-quants.h). Engine
// targets never link or include the ggml oracle; only this test does.
#include "ref_cpu.h"
#include "test_util.h"

#include "ggml.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using maple_ref::ActQ8;
using maple_ref::BlockQ4_0;
using maple_ref::BlockQ4_K;
using maple_ref::BlockTq1_0;

void test_tq1_store_and_decode() {
    const int pow3[5] = {1, 3, 9, 27, 81};

    // All 243 valid codes -> stored byte q = ceil(code*256/243) and
    // (q*243)>>8 == code.
    for (int code = 0; code <= 242; ++code) {
        const int q = maple_ref::tq1_store_byte(code);
        CHECK(q >= 0 && q <= 255);
        CHECK_EQ(q, (code * 256 + 242) / 243);
        CHECK_EQ(((q * 243) >> 8), code);
    }

    // All 256 stored bytes x all 5 digit positions: canonical decode formula.
    for (int b = 0; b < 256; ++b) {
        for (int n = 0; n < 5; ++n) {
            const int xi = maple_ref::tq1_digit_from_byte(static_cast<uint8_t>(b), n);
            CHECK(xi >= 0 && xi <= 2);
            const uint8_t q = static_cast<uint8_t>(b * pow3[n]);
            const int expected = (static_cast<int>(q) * 3) >> 8;
            CHECK_EQ(xi, expected);
        }
    }

    // Every valid 5-trit code in every region (qs[0..31], qs[32..47], qh with
    // implicit zero low trit).
    for (int code = 0; code <= 242; ++code) {
        int digits[5];
        int rem = code;
        for (int n = 4; n >= 0; --n) {
            digits[n] = rem % 3;
            rem /= 3;
        }
        CHECK_EQ(rem, 0);
        BlockTq1_0 b{};
        const uint8_t stored = static_cast<uint8_t>(maple_ref::tq1_store_byte(code));
        // Region 1: byte 0 of qs[0..31] -> elements m + 32*n for m=0.
        b.qs[0] = stored;
        // Region 2: byte 0 of qs[32..47] -> elements 160 + m + 16*n for m=0.
        b.qs[32] = stored;
        // qh: encode 4 digits (digits 0..3) then multiply by 3 (implicit 0).
        int code4 = 0;
        for (int m = 0; m < 4; ++m) code4 = code4 * 3 + digits[m];
        const int qh_stored = ((code4 * 3) * 256 + 242) / 243;
        for (int j = 0; j < 4; ++j) b.qh[j] = static_cast<uint8_t>(qh_stored);

        uint8_t out[256];
        maple_ref::tq1_digits_block(b, out);
        for (int n = 0; n < 5; ++n) {
            CHECK_EQ(static_cast<int>(out[32 * n]), digits[n]);
            CHECK_EQ(static_cast<int>(out[160 + 16 * n]), digits[n]);
        }
        for (int n = 0; n < 4; ++n) {
            for (int j = 0; j < 4; ++j) {
                CHECK_EQ(static_cast<int>(out[240 + 4 * n + j]), digits[n]);
            }
        }
        CHECK_EQ(static_cast<int>(maple_ref::tq1_digit_from_byte(stored, 0)), digits[0]);
        CHECK_EQ(static_cast<int>(maple_ref::tq1_digit_from_byte(stored, 4)), digits[4]);
    }
}

void test_tq1_quant_dequant() {
    maple_test::Rng rng(0x1234ABCDULL);

    auto check_against_ggml = [&](const std::vector<float>& x, const char* tag) {
        const int nb = static_cast<int>(x.size() / 256);
        std::vector<BlockTq1_0> mine(static_cast<size_t>(nb));
        std::vector<block_tq1_0> oracle(static_cast<size_t>(nb));
        maple_ref::quantize_tq1_0_ref(x.data(), mine.data(), nb);
        quantize_row_tq1_0_ref(x.data(), oracle.data(), static_cast<int64_t>(x.size()));
        const bool bytes_equal = std::memcmp(mine.data(), oracle.data(),
                                             mine.size() * sizeof(BlockTq1_0)) == 0;
        CHECK_MSG(bytes_equal, tag);

        std::vector<float> deq_mine(x.size()), deq_oracle(x.size());
        maple_ref::dequantize_tq1_0_ref(mine.data(), deq_mine.data(), nb);
        dequantize_row_tq1_0(oracle.data(), deq_oracle.data(),
                             static_cast<int64_t>(x.size()));
        double max_diff = 0.0;
        double scale = 1.0;
        for (size_t i = 0; i < x.size(); ++i) {
            max_diff = std::max(max_diff, static_cast<double>(std::fabs(deq_mine[i] - deq_oracle[i])));
            scale = std::max(scale, static_cast<double>(std::fabs(deq_oracle[i])));
        }
        CHECK_MSG(max_diff <= 1e-7 * scale + 1e-12, tag);

        // Check the dequantized values are ternary {-d, 0, +d}.
        for (int blk = 0; blk < nb; ++blk) {
            const float d = maple_ref::fp16_to_fp32(mine[blk].d);
            for (int i = 0; i < 256; ++i) {
                const float v = deq_mine[blk * 256 + i];
                const bool ok = (std::fabs(v) <= 1e-9f * d) ||
                                (std::fabs(v - d) <= 1e-6f * d) ||
                                (std::fabs(v + d) <= 1e-6f * d);
                if (!ok) {
                    CHECK_MSG(false, tag);
                    return;
                }
            }
        }
    };

    std::vector<float> x(256 * 8);
    maple_test::fill_uniform(x.data(), x.size(), rng, -1.0f, 1.0f);
    check_against_ggml(x, "uniform");

    maple_test::fill_normal(x.data(), x.size(), rng, 0.0f, 1.0f);
    check_against_ggml(x, "normal");

    std::fill(x.begin(), x.end(), 0.0f);
    check_against_ggml(x, "zeros");

    std::fill(x.begin(), x.end(), 1.0f);
    check_against_ggml(x, "all_plus_one");

    std::fill(x.begin(), x.end(), -1.0f);
    check_against_ggml(x, "all_minus_one");

    // Tiny values / single dominant value / mixed signs.
    std::fill(x.begin(), x.end(), 1e-8f);
    check_against_ggml(x, "tiny");

    std::fill(x.begin(), x.end(), 0.0f);
    x[0] = -3.0f;
    x[1] = 0.6f;
    x[2] = -0.6f;
    x[255] = 0.51f;
    check_against_ggml(x, "mixed_max");

    // Every trit position single spike: one element at a time.
    for (int pos : {0, 1, 31, 32, 127, 159, 160, 239, 240, 243, 255}) {
        std::fill(x.begin(), x.begin() + 256, 0.0f);
        x[pos] = 0.75f;
        check_against_ggml(std::vector<float>(x.begin(), x.begin() + 256), "spike");
    }

    // Explicit trit mapping: all -1 -> digits 0, all 0 -> digits 1,
    // all +1 -> digits 2.
    BlockTq1_0 blk{};
    const float vals[3] = {-1.0f, 0.0f, 1.0f};
    for (int t = 0; t < 3; ++t) {
        std::vector<float> v(256, vals[t]);
        maple_ref::quantize_tq1_0_ref(v.data(), &blk, 1);
        uint8_t digits[256];
        maple_ref::tq1_digits_block(blk, digits);
        for (int i = 0; i < 256; ++i) CHECK_EQ(static_cast<int>(digits[i]), t);
        CHECK_NEAR(maple_ref::fp16_to_fp32(blk.d), t == 1 ? 0.0 : 1.0, 1e-3);
    }
}

void test_q4_0() {
    maple_test::Rng rng(0xDEADBEEFULL);
    auto check = [&](const std::vector<float>& x, const char* tag) {
        CHECK_EQ(x.size() % 32, 0u);
        const int nb = static_cast<int>(x.size() / 32);
        std::vector<BlockQ4_0> mine(static_cast<size_t>(nb));
        std::vector<block_q4_0> oracle(static_cast<size_t>(nb));
        maple_ref::quantize_q4_0_ref(x.data(), mine.data(), static_cast<int>(x.size()));
        quantize_row_q4_0_ref(x.data(), oracle.data(), static_cast<int64_t>(x.size()));
        const bool same = std::memcmp(mine.data(), oracle.data(),
                                      mine.size() * sizeof(BlockQ4_0)) == 0;
        CHECK_MSG(same, tag);

        std::vector<float> deq_mine(x.size()), deq_oracle(x.size());
        maple_ref::dequantize_q4_0_ref(mine.data(), deq_mine.data(), static_cast<int>(x.size()));
        dequantize_row_q4_0(oracle.data(), deq_oracle.data(), static_cast<int64_t>(x.size()));
        const bool deq_same = std::memcmp(deq_mine.data(), deq_oracle.data(),
                                          deq_mine.size() * sizeof(float)) == 0;
        CHECK_MSG(deq_same, tag);
    };

    std::vector<float> x(32 * 32);
    maple_test::fill_uniform(x.data(), x.size(), rng, -2.0f, 2.0f);
    check(x, "q4_0_uniform");

    maple_test::fill_normal(x.data(), x.size(), rng, 0.0f, 1.0f);
    check(x, "q4_0_normal");

    // Adversarial signed-max convention: negative value with the largest |v|.
    for (size_t b = 0; b < x.size(); b += 32) {
        x[b] = -1.75f;
        x[b + 1] = 1.70f;
        x[b + 2] = -1.72f;
        for (size_t j = 3; j < 32; ++j) x[b + j] = rng.uniform(-1.0f, 1.0f);
    }
    check(x, "q4_0_negative_max");

    // Positive signed max.
    for (size_t b = 0; b < x.size(); b += 32) {
        x[b] = 2.0f;
        x[b + 1] = -1.999f;
        for (size_t j = 2; j < 32; ++j) x[b + j] = rng.uniform(-2.0f, 2.0f);
    }
    check(x, "q4_0_positive_max");

    // Ties at max magnitude: first encountered wins (ggml convention).
    for (size_t b = 0; b < x.size(); b += 32) {
        for (size_t j = 0; j < 32; ++j) x[b + j] = 0.0f;
        x[b + 5] = -3.0f;
        x[b + 9] = 3.0f;
    }
    check(x, "q4_0_first_max_tie");

    std::fill(x.begin(), x.end(), 0.0f);
    check(x, "q4_0_zeros");

    for (size_t i = 0; i < x.size(); ++i) x[i] = (i & 1) ? 1.0f : -1.0f;
    check(x, "q4_0_alternating");

    // Rounding boundaries: x*id + 8.5 values around integers.
    for (size_t i = 0; i < x.size(); ++i) x[i] = -16.0f + 1.0f * static_cast<float>(i % 32);
    check(x, "q4_0_ramp");

    // Explicit nibble order check (d = 1.0 -> fp16 0x3C00).
    BlockQ4_0 blk{};
    blk.d = 0x3C00;
    for (int j = 0; j < 16; ++j) {
        const uint8_t lo = static_cast<uint8_t>(j % 8);
        const uint8_t hi = static_cast<uint8_t>(8 + (j % 8));
        blk.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
    }
    float out[32];
    maple_ref::dequantize_q4_0_ref(&blk, out, 32);
    for (int j = 0; j < 16; ++j) {
        CHECK_NEAR(out[j], (j % 8) - 8.0, 1e-6);
        CHECK_NEAR(out[j + 16], (8 + (j % 8)) - 8.0, 1e-6);
    }
    float ref32[32];
    maple_ref::dequantize_q4_0_ref(&blk, ref32, 32);
    // Also check through ggml oracle for this handcrafted block.
    block_q4_0 gblk;
    std::memcpy(&gblk, &blk, sizeof(gblk));
    float gout[32];
    dequantize_row_q4_0(&gblk, gout, 32);
    for (int i = 0; i < 32; ++i) CHECK_NEAR(out[i], gout[i], 1e-6);

    // Dot Q4_0 x ActQ8 vs dequantized F32.
    std::vector<float> w(32 * 8), a(32 * 8);
    maple_test::fill_uniform(w.data(), w.size(), rng, -1.0f, 1.0f);
    maple_test::fill_normal(a.data(), a.size(), rng, 0.0f, 1.0f);
    std::vector<BlockQ4_0> wb(8);
    maple_ref::quantize_q4_0_ref(w.data(), wb.data(), static_cast<int>(w.size()));
    std::vector<ActQ8> aq(8);
    maple_ref::quantize_actq8_row(a.data(), static_cast<int>(a.size()), aq.data());
    const float dot = maple_ref::dot_q4_0_actq8(wb.data(), aq.data(), static_cast<int>(w.size()));
    std::vector<float> wdeq(w.size()), adeq(a.size());
    maple_ref::dequantize_q4_0_ref(wb.data(), wdeq.data(), static_cast<int>(w.size()));
    for (size_t g = 0; g < aq.size(); ++g) {
        for (int i = 0; i < 32; ++i) {
            adeq[g * 32 + i] = aq[g].d * static_cast<float>(aq[g].x[i]);
        }
    }
    const float dot_ref = maple_ref::dot_f32(wdeq.data(), adeq.data(), static_cast<int>(w.size()));
    CHECK_MSG(std::fabs(dot - dot_ref) <= 1e-5 * std::fabs(dot_ref) + 1e-6, "q4_0_dot");
}

void test_q4_K() {
    maple_test::Rng rng(0xBADF00DULL);

    // Handcrafted nibble-order / scale-min test.
    {
        BlockQ4_K b{};
        b.d = maple_ref::fp32_to_fp16(1.0f);
        b.dmin = maple_ref::fp32_to_fp16(0.5f);
        // sc=1, m=0 for all 8 groups.
        for (int i = 0; i < 12; ++i) b.scales[i] = 0;
        for (int j = 0; j < 4; ++j) b.scales[j] = 1;
        for (int j = 8; j < 12; ++j) b.scales[j] = 1;
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            maple_ref::get_scale_min_k4_ref(j, b.scales, &sc, &m);
            CHECK_EQ(sc, 1);
            CHECK_EQ(m, 0);
        }
        for (int i = 0; i < 128; ++i) {
            const uint8_t lo = static_cast<uint8_t>(i % 16);
            const uint8_t hi = static_cast<uint8_t>(15 - (i % 16));
            b.qs[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
        float out[256];
        maple_ref::dequantize_q4_K_ref(&b, out, 256);
        for (int j = 0; j < 256; j += 64) {
            const int qidx = (j / 64) * 32;
            for (int l = 0; l < 32; ++l) {
                const int lo = (l % 16);
                const int hi = 15 - (l % 16);
                CHECK_NEAR(out[j + l], 1.0 * static_cast<float>(lo) - 0.5 * 0.0, 1e-4);
                CHECK_NEAR(out[j + 32 + l], 1.0 * static_cast<float>(hi), 1e-4);
            }
            (void)qidx;
        }
        // ggml oracle agrees bit-for-bit (same arithmetic order).
        block_q4_K gb;
        std::memcpy(&gb, &b, sizeof(gb));
        float gout[256];
        dequantize_row_q4_K(&gb, gout, 256);
        for (int i = 0; i < 256; ++i) CHECK_NEAR(out[i], gout[i], 1e-5);
    }

    // get_scale_min_k4: all 8 groups across random scales bytes.
    for (int trial = 0; trial < 200; ++trial) {
        uint8_t s[12];
        for (int i = 0; i < 12; ++i) s[i] = static_cast<uint8_t>(rng.next_u32() & 0xFF);
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            maple_ref::get_scale_min_k4_ref(j, s, &sc, &m);
            if (j < 4) {
                CHECK_EQ(sc, s[j] & 63);
                CHECK_EQ(m, s[j + 4] & 63);
            } else {
                CHECK_EQ(sc, (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4));
                CHECK_EQ(m, (s[j + 4] >> 4) | ((s[j] >> 6) << 4));
            }
            CHECK(sc <= 63 && m <= 63);
        }
    }

    // Random valid blocks: dequant vs ggml.
    const int nb = 16;
    std::vector<BlockQ4_K> blocks(nb);
    for (int i = 0; i < nb; ++i) {
        BlockQ4_K& b = blocks[i];
        b.d = maple_ref::fp32_to_fp16(rng.uniform(0.001f, 0.02f));
        b.dmin = maple_ref::fp32_to_fp16(rng.uniform(0.0f, 0.01f));
        for (int k = 0; k < 12; ++k) b.scales[k] = static_cast<uint8_t>(rng.next_u32() & 0xFF);
        for (int k = 0; k < 128; ++k) b.qs[k] = static_cast<uint8_t>(rng.next_u32() & 0xFF);
    }
    std::vector<float> out(nb * 256), gout(nb * 256);
    maple_ref::dequantize_q4_K_ref(blocks.data(), out.data(), nb * 256);
    std::vector<block_q4_K> gblocks(nb);
    std::memcpy(gblocks.data(), blocks.data(), blocks.size() * sizeof(BlockQ4_K));
    dequantize_row_q4_K(gblocks.data(), gout.data(), nb * 256);
    double max_diff = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(out[i] - gout[i])));
    }
    CHECK_MSG(max_diff <= 1e-5, "q4_K_dequant_vs_ggml");

    // Dot vs dequantized F32 within 1e-5 relative.
    for (int trial = 0; trial < 8; ++trial) {
        const int K = 2048;
        const int nblk = K / 256;
        std::vector<BlockQ4_K> wb(nblk);
        for (int i = 0; i < nblk; ++i) {
            BlockQ4_K& b = wb[i];
            b.d = maple_ref::fp32_to_fp16(rng.uniform(0.002f, 0.02f));
            b.dmin = maple_ref::fp32_to_fp16(rng.uniform(0.0f, 0.01f));
            for (int k = 0; k < 12; ++k) b.scales[k] = static_cast<uint8_t>(rng.next_u32() & 0xFF);
            for (int k = 0; k < 128; ++k) b.qs[k] = static_cast<uint8_t>(rng.next_u32() & 0xFF);
        }
        std::vector<float> x(K);
        maple_test::fill_normal(x.data(), x.size(), rng, 0.0f, 1.0f);
        std::vector<ActQ8> xq(K / 32);
        maple_ref::quantize_actq8_row(x.data(), K, xq.data());
        const float dot = maple_ref::dot_q4_K_actq8(wb.data(), xq.data(), K);
        std::vector<float> wdeq(K), xdeq(K);
        maple_ref::dequantize_q4_K_ref(wb.data(), wdeq.data(), K);
        for (int g = 0; g < K / 32; ++g) {
            for (int i = 0; i < 32; ++i) {
                xdeq[g * 32 + i] = xq[g].d * static_cast<float>(xq[g].x[i]);
            }
        }
        const float ref = maple_ref::dot_f32(wdeq.data(), xdeq.data(), K);
        const float rel = std::fabs(dot - ref) / std::max(1e-6f, std::fabs(ref));
        CHECK_MSG(rel <= 1e-5f, "q4_K_dot_vs_dequant");
    }
}

void test_actq8() {
    // All zero group.
    {
        float x[32] = {0};
        ActQ8 a{};
        a.x[0] = 99;
        maple_ref::quantize_actq8_row(x, 32, &a);
        CHECK_EQ(a.d, 0.0f);
        CHECK_EQ(a.sum, 0);
        for (int i = 0; i < 32; ++i) CHECK_EQ(a.x[i], 0);
    }

    // +/- range and max scaling.
    {
        float x[32];
        for (int i = 0; i < 32; ++i) x[i] = 0.0f;
        x[0] = -5.0f;
        x[17] = 2.5f;
        ActQ8 a{};
        maple_ref::quantize_actq8_row(x, 32, &a);
        CHECK_NEAR(a.d, 5.0f / 127.0f, 1e-9);
        CHECK_EQ(a.x[0], -127);
        CHECK_EQ(a.x[17], 64);  // 2.5/5*127 = 63.5 -> round-to-even 64
        int32_t sum = 0;
        for (int i = 0; i < 32; ++i) sum += a.x[i];
        CHECK_EQ(a.sum, sum);
        CHECK_EQ(a.sum, -63);
    }

    // Round-to-nearest-even tie cases.
    {
        float x[32];
        for (int i = 0; i < 32; ++i) x[i] = 0.0f;
        x[0] = 127.0f;  // d = 1.0
        x[1] = 0.5f;
        x[2] = 1.5f;
        x[3] = 2.5f;
        x[4] = 3.5f;
        x[5] = -0.5f;
        x[6] = -1.5f;
        x[7] = -2.5f;
        x[8] = -3.5f;
        ActQ8 a{};
        maple_ref::quantize_actq8_row(x, 32, &a);
        CHECK_EQ(a.d, 1.0f);
        CHECK_EQ(a.x[0], 127);
        CHECK_EQ(a.x[1], 0);
        CHECK_EQ(a.x[2], 2);
        CHECK_EQ(a.x[3], 2);
        CHECK_EQ(a.x[4], 4);
        CHECK_EQ(a.x[5], 0);
        CHECK_EQ(a.x[6], -2);
        CHECK_EQ(a.x[7], -2);
        CHECK_EQ(a.x[8], -4);
        int32_t sum = 0;
        for (int i = 0; i < 32; ++i) sum += a.x[i];
        CHECK_EQ(a.sum, sum);
        CHECK_EQ(a.sum, 127);
    }

    // Per-group independence over 2048 elements.
    {
        maple_test::Rng rng(777);
        std::vector<float> x(2048);
        maple_test::fill_normal(x.data(), x.size(), rng, 0.0f, 1.0f);
        // Make one group zero and one group have a large spike.
        for (int i = 0; i < 32; ++i) x[5 * 32 + i] = 0.0f;
        x[7 * 32 + 3] = 50.0f;
        std::vector<ActQ8> q(64);
        maple_ref::quantize_actq8_row(x.data(), 2048, q.data());
        CHECK_EQ(q[5].d, 0.0f);
        CHECK_EQ(q[5].sum, 0);
        CHECK_EQ(q[7].x[3], 127);
        CHECK_NEAR(q[7].d, 50.0f / 127.0f, 1e-9);
        for (int g = 0; g < 64; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[g * 32 + i]));
            CHECK_NEAR(q[g].d, amax / 127.0f, 1e-9);
            int32_t sum = 0;
            for (int i = 0; i < 32; ++i) {
                CHECK(q[g].x[i] >= -127 && q[g].x[i] <= 127);
                sum += q[g].x[i];
            }
            CHECK_EQ(q[g].sum, sum);
        }
    }
}

void test_fp16() {
    // Verify our independent fp16 conversion against ggml for all 65536
    // half patterns (round-trip) and a spread of floats.
    for (int h = 0; h < 65536; ++h) {
        const uint16_t bits = static_cast<uint16_t>(h);
        const float mine = maple_ref::fp16_to_fp32(bits);
        const float theirs = ggml_fp16_to_fp32(static_cast<ggml_fp16_t>(bits));
        const bool both_nan = std::isnan(mine) && std::isnan(theirs);
        if (!both_nan) {
            uint32_t a, b;
            std::memcpy(&a, &mine, 4);
            std::memcpy(&b, &theirs, 4);
            if (a != b) {
                CHECK_MSG(false, "fp16_to_fp32 mismatch");
                break;
            }
        }
    }

    const float values[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 0.1f, 1.0f / 3.0f,
        65504.0f, -65504.0f, 1e-5f, -1e-5f, 5.9604645e-8f, 6.1035156e-5f,
        2.9802322e-8f, 1000.0f, -123.456f, 0.33333334f, 7.0f, -7.5f,
    };
    for (float v : values) {
        const uint16_t mine = maple_ref::fp32_to_fp16(v);
        const uint16_t theirs = ggml_fp32_to_fp16(v);
        if (mine != theirs) {
            CHECK_MSG(false, "fp32_to_fp16 mismatch");
        }
    }
    maple_test::Rng rng(4242);
    for (int i = 0; i < 20000; ++i) {
        const float v = rng.uniform(-100.0f, 100.0f);
        const uint16_t mine = maple_ref::fp32_to_fp16(v);
        const uint16_t theirs = ggml_fp32_to_fp16(v);
        if (mine != theirs) {
            CHECK_MSG(false, "fp32_to_fp16 random mismatch");
            break;
        }
        const float back = maple_ref::fp16_to_fp32(mine);
        CHECK(std::isfinite(back));
    }
}

}  // namespace

int main() {
    test_fp16();
    test_tq1_store_and_decode();
    test_tq1_quant_dequant();
    test_q4_0();
    test_q4_K();
    test_actq8();
    return maple_test::summary("test_quant");
}
