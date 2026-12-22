// Independent scalar CPU reference for Maple-Preview semantics.
#include "ref_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace maple_ref {

// ---------------------------------------------------------------------------
// FP16
// ---------------------------------------------------------------------------
uint16_t fp32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu);
    uint32_t mant = x & 0x7FFFFFu;

    if (exp == 255) {
        // Inf / NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int32_t e = exp - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;  // >= 14
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
}

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// TQ1_0
// ---------------------------------------------------------------------------
int tq1_store_byte(int code) {
    // ceil(code * 256 / 243)
    return (code * 256 + 242) / 243;
}

static int tq1_pow3(int n) {
    static const int p[5] = {1, 3, 9, 27, 81};
    return p[n];
}

int tq1_digit_from_byte(uint8_t stored, int digit_idx) {
    // Canonical decode (matches dequantize_row_tq1_0): multiply the byte by
    // 3^digit_idx in 8-bit arithmetic, then scale by 3/256.
    const uint8_t q = static_cast<uint8_t>(stored * tq1_pow3(digit_idx));
    return (static_cast<int>(q) * 3) >> 8;
}

void tq1_digits_block(const BlockTq1_0& b, uint8_t out_digits[256]) {
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    // Region 1: qs[0..31], 5 bands of 32 (elements m + 32*n).
    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 32; ++m) {
            const uint8_t q = static_cast<uint8_t>(b.qs[m] * pow3[n]);
            const int xi = (static_cast<int>(q) * 3) >> 8;
            out_digits[n * 32 + m] = static_cast<uint8_t>(xi);
        }
    }
    // Region 2: qs[32..47], 5 bands of 16 (elements 160 + m + 16*n).
    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 16; ++m) {
            const uint8_t q = static_cast<uint8_t>(b.qs[32 + m] * pow3[n]);
            const int xi = (static_cast<int>(q) * 3) >> 8;
            out_digits[160 + n * 16 + m] = static_cast<uint8_t>(xi);
        }
    }
    // Region 3: qh[0..3], 4 bands of 4 (elements 240 + j + 4*n).
    for (int n = 0; n < 4; ++n) {
        for (int j = 0; j < 4; ++j) {
            const uint8_t q = static_cast<uint8_t>(b.qh[j] * pow3[n]);
            const int xi = (static_cast<int>(q) * 3) >> 8;
            out_digits[240 + n * 4 + j] = static_cast<uint8_t>(xi);
        }
    }
}

void quantize_tq1_0_ref(const float* x, BlockTq1_0* out, int n_blocks) {
    for (int i = 0; i < n_blocks; ++i) {
        const float* xb = x + static_cast<size_t>(i) * 256;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(xb[j]));
        const float d = amax;
        const float id = d ? 1.0f / d : 0.0f;
        out[i].d = fp32_to_fp16(d);

        const float* xp = xb;
        // 5 elements per byte, 32 bytes -> 160 values
        for (int m = 0; m < 32; ++m) {
            uint8_t q = 0;
            for (int n = 0; n < 5; ++n) {
                int xi = static_cast<int>(std::lroundf(xp[m + n * 32] * id)) + 1;
                q = static_cast<uint8_t>(q * 3 + xi);
            }
            const int qq = (static_cast<uint16_t>(q) * 256 + 242) / 243;
            out[i].qs[m] = static_cast<uint8_t>(qq);
        }
        xp += 160;
        // 5 elements per byte, 16 bytes -> 80 values
        for (int m = 0; m < 16; ++m) {
            uint8_t q = 0;
            for (int n = 0; n < 5; ++n) {
                int xi = static_cast<int>(std::lroundf(xp[m + n * 16] * id)) + 1;
                q = static_cast<uint8_t>(q * 3 + xi);
            }
            const int qq = (static_cast<uint16_t>(q) * 256 + 242) / 243;
            out[i].qs[32 + m] = static_cast<uint8_t>(qq);
        }
        xp += 80;
        // 4 elements per byte, 4 bytes -> 16 values, implicit low zero trit
        for (int j = 0; j < 4; ++j) {
            uint8_t q = 0;
            for (int m = 0; m < 4; ++m) {
                int xi = static_cast<int>(std::lroundf(xp[j + m * 4] * id)) + 1;
                q = static_cast<uint8_t>(q * 3 + xi);
            }
            q = static_cast<uint8_t>(q * 3);
            const int qq = (static_cast<uint16_t>(q) * 256 + 242) / 243;
            out[i].qh[j] = static_cast<uint8_t>(qq);
        }
    }
}

void dequantize_tq1_0_block(const BlockTq1_0& b, float out[256]) {
    uint8_t digits[256];
    tq1_digits_block(b, digits);
    const float d = fp16_to_fp32(b.d);
    for (int i = 0; i < 256; ++i) out[i] = static_cast<float>(static_cast<int>(digits[i]) - 1) * d;
}

void dequantize_tq1_0_ref(const BlockTq1_0* in, float* out, int n_blocks) {
    for (int i = 0; i < n_blocks; ++i) dequantize_tq1_0_block(in[i], out + static_cast<size_t>(i) * 256);
}

// ---------------------------------------------------------------------------
// Q4_0
// ---------------------------------------------------------------------------
void quantize_q4_0_block(const float src[32], BlockQ4_0* out) {
    float amax = 0.0f;
    float max = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = src[j];
        if (amax < std::fabs(v)) {
            amax = std::fabs(v);
            max = v;
        }
    }
    const float d = max / -8.0f;
    const float id = d ? 1.0f / d : 0.0f;
    out->d = fp32_to_fp16(d);
    for (int j = 0; j < 16; ++j) {
        const float x0 = src[j] * id;
        const float x1 = src[j + 16] * id;
        int q0 = static_cast<int>(static_cast<int8_t>(x0 + 8.5f));
        int q1 = static_cast<int>(static_cast<int8_t>(x1 + 8.5f));
        if (q0 > 15) q0 = 15;
        if (q1 > 15) q1 = 15;
        const uint8_t xi0 = static_cast<uint8_t>(q0);
        const uint8_t xi1 = static_cast<uint8_t>(q1);
        out->qs[j] = static_cast<uint8_t>(xi0 | (xi1 << 4));
    }
}

void quantize_q4_0_ref(const float* x, BlockQ4_0* out, int n_values) {
    const int nb = n_values / 32;
    for (int i = 0; i < nb; ++i) quantize_q4_0_block(x + i * 32, &out[i]);
}

void dequantize_q4_0_ref(const BlockQ4_0* in, float* out, int n_values) {
    const int nb = n_values / 32;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(in[i].d);
        for (int j = 0; j < 16; ++j) {
            const int x0 = (in[i].qs[j] & 0x0F) - 8;
            const int x1 = (in[i].qs[j] >> 4) - 8;
            out[i * 32 + j] = x0 * d;
            out[i * 32 + j + 16] = x1 * d;
        }
    }
}

// ---------------------------------------------------------------------------
// Q4_K
// ---------------------------------------------------------------------------
void get_scale_min_k4_ref(int j, const uint8_t scales[12], uint8_t* sc, uint8_t* m) {
    if (j < 4) {
        *sc = scales[j] & 63;
        *m = scales[j + 4] & 63;
    } else {
        *sc = static_cast<uint8_t>((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

void dequantize_q4_K_ref(const BlockQ4_K* in, float* out, int n_values) {
    const int nb = n_values / 256;
    for (int i = 0; i < nb; ++i) {
        const BlockQ4_K& blk = in[i];
        const float d = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);
        const uint8_t* q = blk.qs;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1b, sc2, m2b;
            get_scale_min_k4_ref(is + 0, blk.scales, &sc1, &m1b);
            get_scale_min_k4_ref(is + 1, blk.scales, &sc2, &m2b);
            const float d1 = d * sc1;
            const float m1 = dmin * m1b;
            const float d2 = d * sc2;
            const float m2 = dmin * m2b;
            for (int l = 0; l < 32; ++l) out[i * 256 + j + l] = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) out[i * 256 + j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

// ---------------------------------------------------------------------------
// ActQ8
// ---------------------------------------------------------------------------
void quantize_actq8_row(const float* x, int n_values, ActQ8* out) {
    const int ng = n_values / 32;
    for (int g = 0; g < ng; ++g) {
        const float* v = x + g * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
        ActQ8& a = out[g];
        if (amax == 0.0f) {
            a.d = 0.0f;
            a.sum = 0;
            for (int i = 0; i < 32; ++i) a.x[i] = 0;
            continue;
        }
        const float d = amax / 127.0f;
        a.d = d;
        int32_t sum = 0;
        for (int i = 0; i < 32; ++i) {
            // __float2int_rn: round-to-nearest-even.
            int q = static_cast<int>(std::nearbyintf(v[i] / d));
            q = std::max(-127, std::min(127, q));
            a.x[i] = static_cast<int8_t>(q);
            sum += q;
        }
        a.sum = sum;
    }
}

// ---------------------------------------------------------------------------
// Dots
// ---------------------------------------------------------------------------
float dot_f32(const float* a, const float* b, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

float dot_tq1_0_actq8(const void* row_blocks, const ActQ8* x, int K) {
    const BlockTq1_0* blocks = static_cast<const BlockTq1_0*>(row_blocks);
    const int nb = K / 256;
    const int ng_per_block = 8;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        uint8_t digits[256];
        tq1_digits_block(blocks[b], digits);
        const float dw = fp16_to_fp32(blocks[b].d);
        for (int g = 0; g < ng_per_block; ++g) {
            const ActQ8& xa = x[b * ng_per_block + g];
            int32_t p = 0;
            for (int i = 0; i < 32; ++i) {
                p += static_cast<int32_t>(digits[g * 32 + i]) * static_cast<int32_t>(xa.x[i]);
            }
            acc += dw * xa.d * static_cast<float>(p - xa.sum);
        }
    }
    return acc;
}

float dot_q4_K_actq8(const void* row_blocks, const ActQ8* x, int K) {
    const BlockQ4_K* blocks = static_cast<const BlockQ4_K*>(row_blocks);
    const int nb = K / 256;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = blocks[b];
        const float dw = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);
        for (int g = 0; g < 8; ++g) {
            uint8_t sc, m;
            get_scale_min_k4_ref(g, blk.scales, &sc, &m);
            const uint8_t* qbytes = blk.qs + 32 * (g / 2);
            const bool high = (g & 1) != 0;
            const ActQ8& xa = x[b * 8 + g];
            int32_t p = 0;
            for (int l = 0; l < 32; ++l) {
                const int q = high ? (qbytes[l] >> 4) : (qbytes[l] & 0xF);
                p += q * static_cast<int32_t>(xa.x[l]);
            }
            acc += dw * static_cast<float>(sc) * xa.d * static_cast<float>(p)
                 - dmin * static_cast<float>(m) * xa.d * static_cast<float>(xa.sum);
        }
    }
    return acc;
}

float dot_q4_0_actq8(const void* row_blocks, const ActQ8* x, int K) {
    const BlockQ4_0* blocks = static_cast<const BlockQ4_0*>(row_blocks);
    const int nb = K / 32;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float dw = fp16_to_fp32(blocks[b].d);
        const ActQ8& xa = x[b];
        int32_t p = 0;
        for (int j = 0; j < 16; ++j) {
            const int q0 = blocks[b].qs[j] & 0xF;
            const int q1 = blocks[b].qs[j] >> 4;
            p += q0 * static_cast<int32_t>(xa.x[j]) + q1 * static_cast<int32_t>(xa.x[j + 16]);
        }
        acc += dw * xa.d * static_cast<float>(p - 8 * xa.sum);
    }
    return acc;
}

void tq1_gemv_actq8(const void* W, int out_rows, int K, const ActQ8* x, float* out) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t row_bytes = static_cast<size_t>(K / 256) * sizeof(BlockTq1_0);
    for (int r = 0; r < out_rows; ++r) {
        out[r] = dot_tq1_0_actq8(base + static_cast<size_t>(r) * row_bytes, x, K);
    }
}

void q4k_gemv_actq8(const void* W, int out_rows, int K, const ActQ8* x, float* out) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t row_bytes = static_cast<size_t>(K / 256) * sizeof(BlockQ4_K);
    for (int r = 0; r < out_rows; ++r) {
        out[r] = dot_q4_K_actq8(base + static_cast<size_t>(r) * row_bytes, x, K);
    }
}

// ---------------------------------------------------------------------------
// Norm / RoPE / attention / masks
// ---------------------------------------------------------------------------
void rmsnorm_ref(const float* x, const float* w, int n, float eps, float* out) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

void apply_rope_partial_neox(float* v, int head_dim, int n_rot, int pos, float theta) {
    const int half = n_rot / 2;
    for (int j = 0; j < half; ++j) {
        const double inv_freq = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(j) / static_cast<double>(n_rot));
        const double angle = static_cast<double>(pos) * inv_freq;
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        const float a = v[j];
        const float b = v[j + half];
        v[j] = a * c - b * s;
        v[j + half] = b * c + a * s;
    }
    (void)head_dim;
}

void attn_post_ref(const AttnPostRefParams& p) {
    const float eps = p.eps;
    for (int t = 0; t < p.n_tokens; ++t) {
        const int pos = p.p0 + t;
        const float* row = p.qkv + static_cast<size_t>(t) * 3072;
        const size_t slot = p.sliding ? static_cast<size_t>(pos & 1023) : static_cast<size_t>(pos);
        for (int h = 0; h < kNumHeads; ++h) {
            float tmp[128];
            const float* qh = row + h * 128;
            rmsnorm_ref(qh, p.q_norm, 128, eps, tmp);
            if (p.apply_rope) apply_rope_partial_neox(tmp, 128, p.rope_n_rot, pos, p.theta);
            std::memcpy(p.q_out + (static_cast<size_t>(t) * kNumHeads + h) * 128, tmp, sizeof(tmp));
        }
        for (int h = 0; h < kNumKvHeads; ++h) {
            float tmp[128];
            const float* kh = row + 2048 + h * 128;
            rmsnorm_ref(kh, p.k_norm, 128, eps, tmp);
            if (p.apply_rope) apply_rope_partial_neox(tmp, 128, p.rope_n_rot, pos, p.theta);
            BlockQ4_0 blocks[4];
            quantize_q4_0_ref(tmp, blocks, 128);
            uint8_t* dst = static_cast<uint8_t*>(p.k_cache) + slot * kKvHalfSlotBytes + h * 72;
            std::memcpy(dst, blocks, sizeof(blocks));
        }
        for (int h = 0; h < kNumKvHeads; ++h) {
            float tmp[128];
            const float* vh = row + 2560 + h * 128;
            std::memcpy(tmp, vh, sizeof(tmp));
            BlockQ4_0 blocks[4];
            quantize_q4_0_ref(tmp, blocks, 128);
            uint8_t* dst = static_cast<uint8_t*>(p.v_cache) + slot * kKvHalfSlotBytes + h * 72;
            std::memcpy(dst, blocks, sizeof(blocks));
        }
    }
}

void attention_ref(const float* q, const void* k_cache, const void* v_cache,
                   int n_tokens, int p0, int n_kv, int n_slots, bool sliding,
                   int max_context, float scale, float* out) {
    (void)n_slots;
    if (n_kv <= 0) return;
    const uint8_t* kc = static_cast<const uint8_t*>(k_cache);
    const uint8_t* vc = static_cast<const uint8_t*>(v_cache);

    // Dequantize only the slots that can be attended to. For full attention
    // this is [0, p0 + n_tokens - 1] (clamped), avoiding wasted work on a
    // padded n_kv=65536 when the chunk is a short prefix.
    int deq_slots = n_kv;
    if (!sliding) {
        int max_slot = p0 + n_tokens - 1;
        max_slot = std::min(max_slot, n_kv - 1);
        max_slot = std::min(max_slot, max_context - 1);
        deq_slots = max_slot + 1;
        if (deq_slots <= 0) {
            for (size_t i = 0; i < static_cast<size_t>(n_tokens) * kNumHeads * 128; ++i) out[i] = 0.0f;
            return;
        }
    }
    const size_t slots = static_cast<size_t>(deq_slots);
    std::vector<float> k_deq(slots * kNumKvHeads * 128);
    std::vector<float> v_deq(slots * kNumKvHeads * 128);
    for (int s = 0; s < deq_slots; ++s) {
        for (int kh = 0; kh < kNumKvHeads; ++kh) {
            const size_t off = (static_cast<size_t>(s) * kNumKvHeads + kh) * 128;
            const BlockQ4_0* kb = reinterpret_cast<const BlockQ4_0*>(
                kc + static_cast<size_t>(s) * kKvHalfSlotBytes + kh * 72);
            const BlockQ4_0* vb = reinterpret_cast<const BlockQ4_0*>(
                vc + static_cast<size_t>(s) * kKvHalfSlotBytes + kh * 72);
            dequantize_q4_0_ref(kb, k_deq.data() + off, 128);
            dequantize_q4_0_ref(vb, v_deq.data() + off, 128);
        }
    }

    // Max valid keys per query row (512 sliding / up to max_context full).
    std::vector<float> scores;
    scores.reserve(static_cast<size_t>(sliding ? 512 : std::min(n_kv, std::max(max_context, 1))));

    for (int t = 0; t < n_tokens; ++t) {
        const int pos = p0 + t;
        scores.clear();
        int valid_slot[512];
        int n_valid = 0;
        if (sliding) {
            const int dmax = std::min(511, pos);
            for (int d = 0; d <= dmax; ++d) {
                const int s = (pos - d) & 1023;
                if (s < n_kv) valid_slot[n_valid++] = s;
            }
            // valid_slot is ordered by increasing d (most recent first) — order
            // does not affect softmax arithmetic meaningfully.
            for (int h = 0; h < kNumHeads; ++h) {
                const int kh = h / 4;
                const float* qh = q + (static_cast<size_t>(t) * kNumHeads + h) * 128;
                float max_score = -std::numeric_limits<float>::infinity();
                scores.resize(static_cast<size_t>(n_valid));
                for (int i = 0; i < n_valid; ++i) {
                    const int s = valid_slot[i];
                    const float* kp = k_deq.data() + (static_cast<size_t>(s) * kNumKvHeads + kh) * 128;
                    const float dot = dot_f32(qh, kp, 128) * scale;
                    scores[static_cast<size_t>(i)] = dot;
                    if (dot > max_score) max_score = dot;
                }
                double denom = 0.0;
                for (int i = 0; i < n_valid; ++i) {
                    const float e = std::exp(scores[static_cast<size_t>(i)] - max_score);
                    scores[static_cast<size_t>(i)] = e;
                    denom += static_cast<double>(e);
                }
                float* oh = out + (static_cast<size_t>(t) * kNumHeads + h) * 128;
                for (int d = 0; d < 128; ++d) oh[d] = 0.0f;
                if (denom <= 0.0) continue;
                for (int i = 0; i < n_valid; ++i) {
                    const float w = static_cast<float>(static_cast<double>(scores[static_cast<size_t>(i)]) / denom);
                    const int s = valid_slot[i];
                    const float* vp = v_deq.data() + (static_cast<size_t>(s) * kNumKvHeads + kh) * 128;
                    for (int d = 0; d < 128; ++d) oh[d] += w * vp[d];
                }
            }
        } else {
            int max_s = std::min(pos, n_kv - 1);
            max_s = std::min(max_s, max_context - 1);
            if (max_s < 0) {
                for (int h = 0; h < kNumHeads; ++h) {
                    float* oh = out + (static_cast<size_t>(t) * kNumHeads + h) * 128;
                    for (int d = 0; d < 128; ++d) oh[d] = 0.0f;
                }
                continue;
            }
            const int cnt = max_s + 1;
            scores.resize(static_cast<size_t>(cnt));
            for (int h = 0; h < kNumHeads; ++h) {
                const int kh = h / 4;
                const float* qh = q + (static_cast<size_t>(t) * kNumHeads + h) * 128;
                float max_score = -std::numeric_limits<float>::infinity();
                for (int s = 0; s < cnt; ++s) {
                    const float* kp = k_deq.data() + (static_cast<size_t>(s) * kNumKvHeads + kh) * 128;
                    const float dot = dot_f32(qh, kp, 128) * scale;
                    scores[static_cast<size_t>(s)] = dot;
                    if (dot > max_score) max_score = dot;
                }
                double denom = 0.0;
                for (int s = 0; s < cnt; ++s) {
                    const float e = std::exp(scores[static_cast<size_t>(s)] - max_score);
                    scores[static_cast<size_t>(s)] = e;
                    denom += static_cast<double>(e);
                }
                float* oh = out + (static_cast<size_t>(t) * kNumHeads + h) * 128;
                for (int d = 0; d < 128; ++d) oh[d] = 0.0f;
                if (denom <= 0.0) continue;
                for (int s = 0; s < cnt; ++s) {
                    const float w = static_cast<float>(static_cast<double>(scores[static_cast<size_t>(s)]) / denom);
                    const float* vp = v_deq.data() + (static_cast<size_t>(s) * kNumKvHeads + kh) * 128;
                    for (int d = 0; d < 128; ++d) oh[d] += w * vp[d];
                }
            }
        }
    }
}

void fill_mask_full_ref(uint16_t* mask, int n_tokens, int n_kv, int p0, int max_context) {
    for (int t = 0; t < n_tokens; ++t) {
        const int p = p0 + t;
        uint16_t* row = mask + static_cast<size_t>(t) * n_kv;
        for (int s = 0; s < n_kv; ++s) {
            const bool valid = (s <= p) && (s < max_context) && (s < n_kv);
            row[s] = valid ? 0x0000u : 0xFBFFu;
        }
    }
}

void fill_mask_sliding_ref(uint16_t* mask, int n_tokens, int n_kv, int p0) {
    for (int t = 0; t < n_tokens; ++t) {
        const int p = p0 + t;
        uint16_t* row = mask + static_cast<size_t>(t) * n_kv;
        for (int s = 0; s < n_kv; ++s) {
            const int d = (p - s) & 1023;
            const bool valid = (d <= 511) && (d <= p) && (s < n_kv);
            row[s] = valid ? 0x0000u : 0xFBFFu;
        }
    }
}

// ---------------------------------------------------------------------------
// Router / SwiGLU
// ---------------------------------------------------------------------------
void softmax_ref(const float* x, int n, float* out) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) mx = std::max(mx, x[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const float e = std::exp(x[i] - mx);
        out[i] = e;
        sum += static_cast<double>(e);
    }
    if (sum > 0.0) {
        for (int i = 0; i < n; ++i) out[i] = static_cast<float>(static_cast<double>(out[i]) / sum);
    }
}

void router_logits_ref(const float* x_norm, const void* weights, bool fp16_stored,
                       int n_experts, int K, float* logits) {
    if (fp16_stored) {
        const uint16_t* w = static_cast<const uint16_t*>(weights);
        for (int e = 0; e < n_experts; ++e) {
            const uint16_t* row = w + static_cast<size_t>(e) * K;
            float acc = 0.0f;
            for (int j = 0; j < K; ++j) acc += fp16_to_fp32(row[j]) * x_norm[j];
            logits[e] = acc;
        }
    } else {
        const float* w = static_cast<const float*>(weights);
        for (int e = 0; e < n_experts; ++e) {
            const float* row = w + static_cast<size_t>(e) * K;
            float acc = 0.0f;
            for (int j = 0; j < K; ++j) acc += row[j] * x_norm[j];
            logits[e] = acc;
        }
    }
}

void router_topk_ref(const float* logits, int n_experts, int k,
                     int32_t* ids, float* weights) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_experts; ++i) mx = std::max(mx, logits[i]);
    std::vector<float> e(static_cast<size_t>(n_experts));
    for (int i = 0; i < n_experts; ++i) e[i] = std::exp(logits[i] - mx);

    // Select on the logits themselves (descending, ties lower id first) so
    // floating-point exp underflow/tie collapse cannot change the selection.
    for (int t = 0; t < k; ++t) {
        ids[t] = -1;
        weights[t] = -std::numeric_limits<float>::infinity();
    }
    for (int id = 0; id < n_experts; ++id) {
        const float v = logits[id];
        for (int slot = 0; slot < k; ++slot) {
            const bool better = (ids[slot] < 0) || (v > weights[slot]);
            if (better) {
                for (int m = k - 1; m > slot; --m) {
                    ids[m] = ids[m - 1];
                    weights[m] = weights[m - 1];
                }
                ids[slot] = id;
                weights[slot] = v;
                break;
            }
        }
    }
    double sum = 0.0;
    for (int t = 0; t < k; ++t) {
        const float w = e[static_cast<size_t>(ids[t])];
        weights[t] = w;
        sum += static_cast<double>(w);
    }
    const double denom = sum + 1e-20;
    for (int t = 0; t < k; ++t) weights[t] = static_cast<float>(static_cast<double>(weights[t]) / denom);
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

float clamped_swiglu(float gate, float up, float clamp) {
    const float g = std::min(gate, clamp);
    const float u = std::min(std::max(up, -clamp), clamp);
    return silu(g) * u;
}

void moe_gate_up_ref(const ActQ8* x_q8, const int32_t ids[8], const float weights[8],
                     const void* gate_exps, const void* up_exps, float clamp,
                     ActQ8* moe_act) {
    const uint8_t* gate_base = static_cast<const uint8_t*>(gate_exps);
    const uint8_t* up_base = static_cast<const uint8_t*>(up_exps);
    const size_t row_bytes = (2048 / 256) * sizeof(BlockTq1_0);  // 432
    for (int e = 0; e < 8; ++e) {
        const uint8_t* g_expert = gate_base + static_cast<uint64_t>(ids[e]) * kExpertSliceBytes;
        const uint8_t* u_expert = up_base + static_cast<uint64_t>(ids[e]) * kExpertSliceBytes;
        for (int g = 0; g < 16; ++g) {
            float vals[32];
            for (int r = 0; r < 32; ++r) {
                const int row = g * 32 + r;
                const float gate_v = dot_tq1_0_actq8(g_expert + static_cast<size_t>(row) * row_bytes, x_q8, 2048);
                const float up_v = dot_tq1_0_actq8(u_expert + static_cast<size_t>(row) * row_bytes, x_q8, 2048);
                vals[r] = weights[e] * clamped_swiglu(gate_v, up_v, clamp);
            }
            quantize_actq8_row(vals, 32, &moe_act[e * 16 + g]);
        }
    }
}

void moe_down_ref(const ActQ8* moe_act, const int32_t ids[8],
                  const void* down_exps, const float* residual, float* out) {
    const uint8_t* down_base = static_cast<const uint8_t*>(down_exps);
    const size_t row_bytes = (512 / 256) * sizeof(BlockTq1_0);  // 108
    for (int row = 0; row < 2048; ++row) {
        float acc = 0.0f;
        for (int e = 0; e < 8; ++e) {
            const uint8_t* rowp = down_base + static_cast<uint64_t>(ids[e]) * kExpertSliceBytes +
                                  static_cast<size_t>(row) * row_bytes;
            acc += dot_tq1_0_actq8(rowp, &moe_act[e * 16], 512);
        }
        out[row] = acc + residual[row];
    }
}

void moe_plan_ref(const float* router_logits, int T, RefMoePlan* out) {
    out->top8_ids.assign(static_cast<size_t>(T) * 8, 0);
    out->top8_w.assign(static_cast<size_t>(T) * 8, 0.0f);
    for (int t = 0; t < T; ++t) {
        router_topk_ref(router_logits + static_cast<size_t>(t) * kNumExperts, kNumExperts, 8,
                        &out->top8_ids[t * 8], &out->top8_w[t * 8]);
    }
    out->expert_offset.assign(kNumExperts + 1, 0);
    for (int i = 0; i < T * 8; ++i) ++out->expert_offset[out->top8_ids[i] + 1];
    for (int e = 0; e < kNumExperts; ++e) out->expert_offset[e + 1] += out->expert_offset[e];

    out->assign_token.assign(static_cast<size_t>(T) * 8, 0);
    out->tok_slot_to_assign.assign(static_cast<size_t>(T) * 8, 0);
    std::vector<int32_t> cursor = out->expert_offset;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 8; ++k) {
            const int e = out->top8_ids[t * 8 + k];
            const int pos = cursor[e]++;
            out->assign_token[pos] = static_cast<uint16_t>(t);
            out->tok_slot_to_assign[t * 8 + k] = static_cast<uint16_t>(pos);
        }
    }
    out->tiles.clear();
    for (int e = 0; e < kNumExperts; ++e) {
        const int c = out->expert_offset[e + 1] - out->expert_offset[e];
        for (int start = 0; start < c; start += 8) {
            RefMoETile tile{};
            tile.expert = static_cast<uint16_t>(e);
            tile.assign_start = static_cast<uint16_t>(out->expert_offset[e] + start);
            tile.count = static_cast<uint16_t>(std::min(8, c - start));
            tile.pad = 0;
            out->tiles.push_back(tile);
        }
    }
    out->num_tiles = static_cast<int>(out->tiles.size());
}

}  // namespace maple_ref
