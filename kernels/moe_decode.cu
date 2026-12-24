#include "common.cuh"
#include "moe.h"

#include <cuda_fp16.h>
#include <cmath>

namespace maple {
namespace {

using maple::dev::Tq1RawPair;
using maple::dev::tq1_issue_pair_8l;
using maple::dev::tq1_unpack_pair_8l;
using maple::dev::tq1_dot_2words_blk_packed_swar;
using maple::dev::tq1_pack_act_compact_x2;
using maple::dev::quantize_group_to_actq8;

// One expert slice of ffn_gate_exps / ffn_up_exps / ffn_down_exps:
// 512 rows * 432 B (or 2048 rows * 108 B) = 221,184 B = 0.2109375 MiB.
constexpr size_t kExpertBytes = 512ull * 432ull;

// ---------------------------------------------------------------------------
// Decode: fused 8-expert Gate+Up GEMV + clamped SwiGLU + weight + ActQ8
// 256 threads: 32 8-lane groups each compute BOTH gate[r] and up[r] sharing
// compact ActQ8 loads once in registers, interleaving 4 independent IADD3
// SWAR unpack chains with 1-pair lookahead prefetching (zero LUT, zero spills).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_moe_gate_up_decode(MoeGateUpDecodeParams p) {
    __shared__ alignas(16) int8_t sxq[2048];
    __shared__ alignas(16) float sd[64];
    __shared__ alignas(16) float scorr[64];
    __shared__ alignas(16) int32_t sx2[8 * 40];
    __shared__ float sout[32];

    tq1_pack_act_compact_x2(p.x_q8, 64, sxq, sd, scorr, sx2);

    const int tid = threadIdx.x;
    const int l = tid & 7;
    const int r = tid >> 3;               // row 0..31 within tile
    const int e = blockIdx.y;             // top-8 slot
    const int g = blockIdx.x;             // output group 0..15 (rows 32g..32g+31)
    const int base_lane = (tid & 31) & ~7;
    const bool has_r2 = (l < 5);
    const bool qh = (l == 4);

    const int expert = __ldg(&p.meta->top8_ids[e]);
    const float w_e = __ldg(&p.meta->top8_w[e]);
    const size_t roff = (size_t)(g * 32 + r) * 432;
    const uint8_t* gptr = static_cast<const uint8_t*>(p.gate_exps)
                        + (size_t)expert * kExpertBytes + roff;
    const uint8_t* uptr = static_cast<const uint8_t*>(p.up_exps)
                        + (size_t)expert * kExpertBytes + roff;

    float ag = 0.0f, au = 0.0f;
    Tq1RawPair rg = tq1_issue_pair_8l(gptr, l);
    Tq1RawPair ru = tq1_issue_pair_8l(uptr, l);

    #pragma unroll 1
    for (int pr = 0; pr < 4; ++pr) {
        uint32_t gw1_1, gw1_2, uw1_1, uw1_2;
        float gdw0, gdw1, udw0, udw1;
        tq1_unpack_pair_8l(rg, l, base_lane, gw1_1, gw1_2, gdw0, gdw1);
        tq1_unpack_pair_8l(ru, l, base_lane, uw1_1, uw1_2, udw0, udw1);
        const uint32_t ga0 = rg.a0, ga1 = rg.a1, ua0 = ru.a0, ua1 = ru.a1;
        if (pr < 3) {
            rg = tq1_issue_pair_8l(gptr + (pr + 1) * 108, l);
            ru = tq1_issue_pair_8l(uptr + (pr + 1) * 108, l);
        }
        const int8_t* xp = sxq + pr * 512;
        const float* dp = sd + pr * 16;
        const float* cp = scorr + pr * 16;
        const int32_t* x2p = sx2 + (pr * 2) * 40 + l;
        tq1_dot_2words_blk_packed_swar(ga0, ga1, gdw0, ua0, ua1, udw0,
                                       l, has_r2, qh, xp, dp, cp[l], x2p, ag, au);
        tq1_dot_2words_blk_packed_swar(gw1_1, gw1_2, gdw1, uw1_1, uw1_2, udw1,
                                       l, has_r2, qh, xp + 256, dp + 8, cp[8 + l], x2p + 40, ag, au);
    }

    ag += __shfl_xor_sync(0xffffffffu, ag, 1);
    ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    ag += __shfl_xor_sync(0xffffffffu, ag, 4);
    au += __shfl_xor_sync(0xffffffffu, au, 1);
    au += __shfl_xor_sync(0xffffffffu, au, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 4);

    if (l == 0) {
        const float c = p.clamp;
        const float gc = fminf(ag, c);
        const float uc = fminf(fmaxf(au, -c), c);
        const float silu = gc / (1.0f + expf(-gc));
        sout[r] = w_e * silu * uc;
    }
    __syncthreads();

    if (tid < 32) {
        quantize_group_to_actq8(sout[tid], &p.moe_act[e * 16 + g]);
    }
}

// ---------------------------------------------------------------------------
// Decode: fused 8-expert Down GEMV + weighted sum + residual
// 64 blocks x 128 threads: 16 8-lane groups each handle 2 rows (32 rows/block),
// sharing compact ActQ8 (5 KB, no LUT/sr2x) across both rows with 1-expert
// lookahead prefetching and zero local-memory stack frame.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8)
void k_moe_down_decode(MoeDownDecodeParams p) {
    __shared__ alignas(16) int8_t sxq[16 * 256];
    __shared__ alignas(16) float sd[16 * 8];
    __shared__ alignas(16) float scorr[16 * 8];
    __shared__ alignas(16) int32_t sx2[16 * 40];

    tq1_pack_act_compact_x2(p.moe_act, 128, sxq, sd, scorr, sx2);

    const int tid = threadIdx.x;
    const int l = tid & 7;
    const int r_local = tid >> 3;         // 0..15
    const int base_lane = (tid & 31) & ~7;
    const bool has_r2 = (l < 5);
    const bool qh = (l == 4);

    const int r0 = blockIdx.x * 32 + r_local;
    const int r1 = r0 + 16;
    const size_t roff0 = (size_t)r0 * 108;
    const size_t roff1 = (size_t)r1 * 108;
    const uint8_t* dbase = static_cast<const uint8_t*>(p.down_exps);

    float a0 = 0.0f, a1 = 0.0f;
    const size_t eoff0 = (size_t)__ldg(&p.meta->top8_ids[0]) * kExpertBytes;
    Tq1RawPair rp0 = tq1_issue_pair_8l(dbase + eoff0 + roff0, l);
    Tq1RawPair rp1 = tq1_issue_pair_8l(dbase + eoff0 + roff1, l);

    #pragma unroll 1
    for (int e = 0; e < 8; ++e) {
        uint32_t w0_1, w0_2, w1_1, w1_2;
        float d00, d01, d10, d11;
        tq1_unpack_pair_8l(rp0, l, base_lane, w0_1, w0_2, d00, d01);
        tq1_unpack_pair_8l(rp1, l, base_lane, w1_1, w1_2, d10, d11);
        const uint32_t a00 = rp0.a0, a01 = rp0.a1, b00 = rp1.a0, b01 = rp1.a1;
        if (e < 7) {
            const size_t en = (size_t)__ldg(&p.meta->top8_ids[e + 1]) * kExpertBytes;
            rp0 = tq1_issue_pair_8l(dbase + en + roff0, l);
            rp1 = tq1_issue_pair_8l(dbase + en + roff1, l);
        }
        const int8_t* xp = sxq + e * 512;
        const float* dp = sd + e * 16;
        const float* cp = scorr + e * 16;
        const int32_t* x2p = sx2 + (e * 2) * 40 + l;
        tq1_dot_2words_blk_packed_swar(a00, a01, d00, b00, b01, d10,
                                       l, has_r2, qh, xp, dp, cp[l], x2p, a0, a1);
        tq1_dot_2words_blk_packed_swar(w0_1, w0_2, d01, w1_1, w1_2, d11,
                                       l, has_r2, qh, xp + 256, dp + 8, cp[8 + l], x2p + 40, a0, a1);
    }

    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 4);

    if (l == 0) {
        p.out[r0] = a0 + p.residual[r0];
        p.out[r1] = a1 + p.residual[r1];
    }
}

// top_k != 8 Down kernel: same math as the fast path, with top_k runtime
// loop bound and dynamic shared memory sized for exactly top_k experts
// (960 B/expert) so occupancy is not capped by a 16-expert static buffer.
__global__ __launch_bounds__(128, 8)
void k_moe_down_decode_var(MoeDownDecodeParams p, int top_k) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int ngroups = top_k * 16;
    int8_t* sxq = reinterpret_cast<int8_t*>(smem);
    float* sd = reinterpret_cast<float*>(smem + (size_t)ngroups * 32);
    float* scorr = sd + ngroups;
    int32_t* sx2 = reinterpret_cast<int32_t*>(scorr + ngroups);

    tq1_pack_act_compact_x2(p.moe_act, ngroups, sxq, sd, scorr, sx2);

    const int tid = threadIdx.x;
    const int l = tid & 7;
    const int r_local = tid >> 3;         // 0..15
    const int base_lane = (tid & 31) & ~7;
    const bool has_r2 = (l < 5);
    const bool qh = (l == 4);

    const int r0 = blockIdx.x * 32 + r_local;
    const int r1 = r0 + 16;
    const size_t roff0 = (size_t)r0 * 108;
    const size_t roff1 = (size_t)r1 * 108;
    const uint8_t* dbase = static_cast<const uint8_t*>(p.down_exps);

    float a0 = 0.0f, a1 = 0.0f;
    const size_t eoff0 = (size_t)__ldg(&p.meta->top8_ids[0]) * kExpertBytes;
    Tq1RawPair rp0 = tq1_issue_pair_8l(dbase + eoff0 + roff0, l);
    Tq1RawPair rp1 = tq1_issue_pair_8l(dbase + eoff0 + roff1, l);

    #pragma unroll 1
    for (int e = 0; e < top_k; ++e) {
        uint32_t w0_1, w0_2, w1_1, w1_2;
        float d00, d01, d10, d11;
        tq1_unpack_pair_8l(rp0, l, base_lane, w0_1, w0_2, d00, d01);
        tq1_unpack_pair_8l(rp1, l, base_lane, w1_1, w1_2, d10, d11);
        const uint32_t a00 = rp0.a0, a01 = rp0.a1, b00 = rp1.a0, b01 = rp1.a1;
        if (e + 1 < top_k) {
            const size_t en = (size_t)__ldg(&p.meta->top8_ids[e + 1]) * kExpertBytes;
            rp0 = tq1_issue_pair_8l(dbase + en + roff0, l);
            rp1 = tq1_issue_pair_8l(dbase + en + roff1, l);
        }
        const int8_t* xp = sxq + e * 512;
        const float* dp = sd + e * 16;
        const float* cp = scorr + e * 16;
        const int32_t* x2p = sx2 + (e * 2) * 40 + l;
        tq1_dot_2words_blk_packed_swar(a00, a01, d00, b00, b01, d10,
                                       l, has_r2, qh, xp, dp, cp[l], x2p, a0, a1);
        tq1_dot_2words_blk_packed_swar(w0_1, w0_2, d01, w1_1, w1_2, d11,
                                       l, has_r2, qh, xp + 256, dp + 8, cp[8 + l], x2p + 40, a0, a1);
    }

    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 4);

    if (l == 0) {
        p.out[r0] = a0 + p.residual[r0];
        p.out[r1] = a1 + p.residual[r1];
    }
}

} // namespace

void launch_moe_gate_up_decode(const MoeGateUpDecodeParams& p, cudaStream_t stream, int top_k) {
    if (top_k < 1 || top_k > kMoeMaxTopK) top_k = kMoeTopK;
    const dim3 grid(16, top_k);
    k_moe_gate_up_decode<<<grid, 256, 0, stream>>>(p);
}

void launch_moe_down_decode(const MoeDownDecodeParams& p, cudaStream_t stream, int top_k) {
    if (top_k < 1 || top_k > kMoeMaxTopK) top_k = kMoeTopK;
    if (top_k == kMoeTopK) {
        k_moe_down_decode<<<64, 128, 0, stream>>>(p);
    } else {
        const size_t smem = 960ull * static_cast<size_t>(top_k);
        k_moe_down_decode_var<<<64, 128, smem, stream>>>(p, top_k);
    }
}

} // namespace maple
