#include "common.cuh"
#include "moe.h"

#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>

namespace maple {
namespace {

using maple::dev::tq1_mul3_iadd3;
using maple::dev::tq1_unpack_block_8l;
using maple::dev::tq1_unpack_block_8l_rt;
using maple::dev::tq1_issue_pair_8l;
using maple::dev::tq1_unpack_pair_8l;
using maple::dev::Tq1RawPair;
using maple::dev::quantize_group_to_actq8;

constexpr size_t kExpertBytes = 512ull * 432ull;

// ---------------------------------------------------------------------------
// SWAR 5-digit unpack of one 4-byte TQ1_0 word into int8x4 dp4a operands.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void tq1_swar_unpack5(uint32_t w, uint32_t W[5]) {
    uint32_t lo = w & 0x00FF00FFu;
    uint32_t hi = (w >> 8) & 0x00FF00FFu;
    #pragma unroll
    for (int n = 0; n < 5; ++n) {
        lo = tq1_mul3_iadd3(lo);
        hi = tq1_mul3_iadd3(hi);
        W[n] = __byte_perm(lo, hi, 0x7351u);
        if (n < 4) { lo &= 0x00FF00FFu; hi &= 0x00FF00FFu; }
    }
}

// ---------------------------------------------------------------------------
// Register-direct M-token TQ1_0 block dot (small-batch MoE fast path).
// Unpacks weights once in registers and reuses across up to M=4 tokens in smem.
// ---------------------------------------------------------------------------
template <int M>
__device__ __forceinline__ void tq1_reg_blk_dot_M(
        uint32_t w1, uint32_t w2, float dw,
        int l, bool has_r2, bool qh, int c,
        const int8_t* sx_base, const float* sd_base, const float* sc_base,
        float (&acc)[M]) {
    uint32_t W1[5];
    tq1_swar_unpack5(w1, W1);

    float p[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) p[m] = 0.0f;

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        if (m < c) {
            const int8_t* xb = sx_base + m * 512;
            const float* db = sd_base + m * 16;
            const float4 dv0 = *reinterpret_cast<const float4*>(db);
            const float d4 = db[4];
            float pm = static_cast<float>(__dp4a(static_cast<int>(W1[0]), *reinterpret_cast<const int32_t*>(xb + 4 * l + 0), 0)) * dv0.x;
            pm = fmaf(static_cast<float>(__dp4a(static_cast<int>(W1[1]), *reinterpret_cast<const int32_t*>(xb + 4 * l + 32), 0)), dv0.y, pm);
            pm = fmaf(static_cast<float>(__dp4a(static_cast<int>(W1[2]), *reinterpret_cast<const int32_t*>(xb + 4 * l + 64), 0)), dv0.z, pm);
            pm = fmaf(static_cast<float>(__dp4a(static_cast<int>(W1[3]), *reinterpret_cast<const int32_t*>(xb + 4 * l + 96), 0)), dv0.w, pm);
            pm = fmaf(static_cast<float>(__dp4a(static_cast<int>(W1[4]), *reinterpret_cast<const int32_t*>(xb + 4 * l + 128), 0)), d4, pm);
            p[m] = pm;
        }
    }

    if (has_r2) {
        uint32_t W2[5];
        tq1_swar_unpack5(w2, W2);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < c) {
                const int8_t* xb = sx_base + m * 512;
                const float* db = sd_base + m * 16;
                const float d5 = db[5], d6 = db[6], d7 = db[7];
                if (qh) {
                    const int8_t* p7 = xb + 7 * 32 + 16;
                    int q = __dp4a(static_cast<int>(W2[0]), *reinterpret_cast<const int32_t*>(p7 + 0), 0);
                    q = __dp4a(static_cast<int>(W2[1]), *reinterpret_cast<const int32_t*>(p7 + 4), q);
                    q = __dp4a(static_cast<int>(W2[2]), *reinterpret_cast<const int32_t*>(p7 + 8), q);
                    q = __dp4a(static_cast<int>(W2[3]), *reinterpret_cast<const int32_t*>(p7 + 12), q);
                    p[m] = fmaf(static_cast<float>(q), d7, p[m]);
                } else {
                    const int8_t* p5 = xb + 5 * 32 + 4 * l;
                    const int8_t* p6 = xb + 6 * 32 + 4 * l;
                    const int8_t* p7 = xb + 7 * 32 + 4 * l;
                    int q5 = __dp4a(static_cast<int>(W2[0]), *reinterpret_cast<const int32_t*>(p5), 0);
                    q5 = __dp4a(static_cast<int>(W2[1]), *reinterpret_cast<const int32_t*>(p5 + 16), q5);
                    int q6 = __dp4a(static_cast<int>(W2[2]), *reinterpret_cast<const int32_t*>(p6), 0);
                    q6 = __dp4a(static_cast<int>(W2[3]), *reinterpret_cast<const int32_t*>(p6 + 16), q6);
                    int q7 = __dp4a(static_cast<int>(W2[4]), *reinterpret_cast<const int32_t*>(p7), 0);
                    p[m] = fmaf(static_cast<float>(q5), d5,
                                fmaf(static_cast<float>(q6), d6,
                                     fmaf(static_cast<float>(q7), d7, p[m])));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        if (m < c) {
            acc[m] = fmaf(p[m] - sc_base[m * 16 + l], dw, acc[m]);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared int4 (LDS.128) + __dp4a block dot for BN=64 rows x BM tokens.
// ---------------------------------------------------------------------------
template <int BM, int TM>
__device__ __forceinline__ void tq1_gemm_block_4xTM(
        const uint8_t* __restrict__ s_w,
        const float* __restrict__ s_dw,
        const int4 (&s_x)[8][2][BM],
        const float (&s_xd)[8][BM],
        const int32_t (&s_xsum)[8][BM],
        int ty, int tx,
        float (&acc)[4][TM]) {
    const float dw0 = s_dw[ty * 4 + 0];
    const float dw1 = s_dw[ty * 4 + 1];
    const float dw2 = s_dw[ty * 4 + 2];
    const float dw3 = s_dw[ty * 4 + 3];
    const uint8_t* wr0 = s_w + (ty * 4 + 0) * 256;
    const uint8_t* wr1 = s_w + (ty * 4 + 1) * 256;
    const uint8_t* wr2 = s_w + (ty * 4 + 2) * 256;
    const uint8_t* wr3 = s_w + (ty * 4 + 3) * 256;

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int32_t p[4][TM];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < TM; ++j)
                p[i][j] = 0;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int off = g * 32 + h * 16;
            const int4 wv0 = *reinterpret_cast<const int4*>(wr0 + off);
            const int4 wv1 = *reinterpret_cast<const int4*>(wr1 + off);
            const int4 wv2 = *reinterpret_cast<const int4*>(wr2 + off);
            const int4 wv3 = *reinterpret_cast<const int4*>(wr3 + off);
            #pragma unroll
            for (int j = 0; j < TM; ++j) {
                const int4 xv = s_x[g][h][j * 16 + tx];
                p[0][j] = __dp4a(wv0.x, xv.x, p[0][j]);
                p[0][j] = __dp4a(wv0.y, xv.y, p[0][j]);
                p[0][j] = __dp4a(wv0.z, xv.z, p[0][j]);
                p[0][j] = __dp4a(wv0.w, xv.w, p[0][j]);

                p[1][j] = __dp4a(wv1.x, xv.x, p[1][j]);
                p[1][j] = __dp4a(wv1.y, xv.y, p[1][j]);
                p[1][j] = __dp4a(wv1.z, xv.z, p[1][j]);
                p[1][j] = __dp4a(wv1.w, xv.w, p[1][j]);

                p[2][j] = __dp4a(wv2.x, xv.x, p[2][j]);
                p[2][j] = __dp4a(wv2.y, xv.y, p[2][j]);
                p[2][j] = __dp4a(wv2.z, xv.z, p[2][j]);
                p[2][j] = __dp4a(wv2.w, xv.w, p[2][j]);

                p[3][j] = __dp4a(wv3.x, xv.x, p[3][j]);
                p[3][j] = __dp4a(wv3.y, xv.y, p[3][j]);
                p[3][j] = __dp4a(wv3.z, xv.z, p[3][j]);
                p[3][j] = __dp4a(wv3.w, xv.w, p[3][j]);
            }
        }

        #pragma unroll
        for (int j = 0; j < TM; ++j) {
            const int tok = j * 16 + tx;
            const float xd = s_xd[g][tok];
            const int32_t xs = s_xsum[g][tok];
            acc[0][j] = fmaf(static_cast<float>(p[0][j] - xs), dw0 * xd, acc[0][j]);
            acc[1][j] = fmaf(static_cast<float>(p[1][j] - xs), dw1 * xd, acc[1][j]);
            acc[2][j] = fmaf(static_cast<float>(p[2][j] - xs), dw2 * xd, acc[2][j]);
            acc[3][j] = fmaf(static_cast<float>(p[3][j] - xs), dw3 * xd, acc[3][j]);
        }
    }
}

__device__ __forceinline__ void dot_4x4_halfk(
        const uint8_t* __restrict__ s_w,
        const float* __restrict__ s_dw,
        const int4 (&s_x)[8][2][16],
        const float (&s_xd)[8][16],
        const int32_t (&s_xsum)[8][16],
        int ty, int tx, int g0,
        float (&acc)[4][4]) {
    const float dw0 = s_dw[ty * 4 + 0];
    const float dw1 = s_dw[ty * 4 + 1];
    const float dw2 = s_dw[ty * 4 + 2];
    const float dw3 = s_dw[ty * 4 + 3];
    const uint8_t* wr0 = s_w + (ty * 4 + 0) * 256;
    const uint8_t* wr1 = s_w + (ty * 4 + 1) * 256;
    const uint8_t* wr2 = s_w + (ty * 4 + 2) * 256;
    const uint8_t* wr3 = s_w + (ty * 4 + 3) * 256;

    #pragma unroll
    for (int gg = 0; gg < 4; ++gg) {
        const int g = g0 + gg;
        int32_t p[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                p[i][j] = 0;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int off = g * 32 + h * 16;
            const int4 wv0 = *reinterpret_cast<const int4*>(wr0 + off);
            const int4 wv1 = *reinterpret_cast<const int4*>(wr1 + off);
            const int4 wv2 = *reinterpret_cast<const int4*>(wr2 + off);
            const int4 wv3 = *reinterpret_cast<const int4*>(wr3 + off);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int4 xv = s_x[g][h][j * 4 + tx];
                p[0][j] = __dp4a(wv0.x, xv.x, p[0][j]);
                p[0][j] = __dp4a(wv0.y, xv.y, p[0][j]);
                p[0][j] = __dp4a(wv0.z, xv.z, p[0][j]);
                p[0][j] = __dp4a(wv0.w, xv.w, p[0][j]);
                p[1][j] = __dp4a(wv1.x, xv.x, p[1][j]);
                p[1][j] = __dp4a(wv1.y, xv.y, p[1][j]);
                p[1][j] = __dp4a(wv1.z, xv.z, p[1][j]);
                p[1][j] = __dp4a(wv1.w, xv.w, p[1][j]);
                p[2][j] = __dp4a(wv2.x, xv.x, p[2][j]);
                p[2][j] = __dp4a(wv2.y, xv.y, p[2][j]);
                p[2][j] = __dp4a(wv2.z, xv.z, p[2][j]);
                p[2][j] = __dp4a(wv2.w, xv.w, p[2][j]);
                p[3][j] = __dp4a(wv3.x, xv.x, p[3][j]);
                p[3][j] = __dp4a(wv3.y, xv.y, p[3][j]);
                p[3][j] = __dp4a(wv3.z, xv.z, p[3][j]);
                p[3][j] = __dp4a(wv3.w, xv.w, p[3][j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tok = j * 4 + tx;
            const float xd = s_xd[g][tok];
            const int32_t xs = s_xsum[g][tok];
            acc[0][j] = fmaf(static_cast<float>(p[0][j] - xs), dw0 * xd, acc[0][j]);
            acc[1][j] = fmaf(static_cast<float>(p[1][j] - xs), dw1 * xd, acc[1][j]);
            acc[2][j] = fmaf(static_cast<float>(p[2][j] - xs), dw2 * xd, acc[2][j]);
            acc[3][j] = fmaf(static_cast<float>(p[3][j] - xs), dw3 * xd, acc[3][j]);
        }
    }
}

// ---------------------------------------------------------------------------
// Plan: warp-per-token top-8/softmax/renorm, histogram, prefix sum, scatter,
// tiles. Coalesced reads + warp-shuffle argmax eliminates the 1 KB stride.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void k_moe_plan_prefill(const float* __restrict__ router_logits, int T,
                        MoEMeta* __restrict__ meta, int top_k) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int s_count[256];
    __shared__ int s_offset[257];
    __shared__ int s_cursor[256];

    // Phase 1: 1 warp per token, 8 logits/lane (coalesced 32-lane loads).
    for (int t = warp; t < T; t += 8) {
        const float* logits = router_logits + (size_t)t * 256;
        float v[8];
        int id[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            id[k] = lane + 32 * k;
            v[k] = __ldg(&logits[id[k]]);
        }
        float mx = v[0];
        #pragma unroll
        for (int k = 1; k < 8; ++k) mx = fmaxf(mx, v[k]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }

        if (top_k == kMoeTopK) {
            // Fast path: exact original top-8 selection/renormalization.
            float my_val = -INFINITY;
            int my_id = 256;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float bv = v[0];
                int bi = id[0];
                #pragma unroll
                for (int k = 1; k < 8; ++k) {
                    if (v[k] > bv) {
                        bv = v[k];
                        bi = id[k];
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == r) {
                    my_val = bv;
                    my_id = bi;
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (id[k] == bi) v[k] = -INFINITY;
                }
            }
            const float e = (lane < 8) ? expf(my_val - mx) : 0.0f;
            float sum_top = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum_top += __shfl_sync(0xffffffffu, e, k);
            }
            const float denom = sum_top + 1e-20f;
            if (lane < 8) {
                meta->top8_ids[t * 8 + lane] = my_id;
                meta->top8_w[t * 8 + lane] = e / denom;
            }
        } else {
            // Generic top_k: full 256-way softmax, then select top_k on the
            // logits and renormalize those softmax probabilities to sum 1.
            float sum_all_local = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_all_local += expf(v[k] - mx);
            float sum_all = sum_all_local;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_all += __shfl_xor_sync(0xffffffffu, sum_all, off);
            }

            float my_val = -INFINITY;
            int my_id = 256;
            for (int r = 0; r < top_k; ++r) {
                float bv = v[0];
                int bi = id[0];
                #pragma unroll
                for (int k = 1; k < 8; ++k) {
                    if (v[k] > bv) {
                        bv = v[k];
                        bi = id[k];
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == r) {
                    my_val = bv;
                    my_id = bi;
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (id[k] == bi) v[k] = -INFINITY;
                }
            }
            const float prob = (lane < top_k) ? expf(my_val - mx) / sum_all : 0.0f;
            float sum_top = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                sum_top += __shfl_sync(0xffffffffu, prob, k);
            }
            const float denom = sum_top + 1e-20f;
            if (lane < top_k) {
                meta->top8_ids[t * top_k + lane] = my_id;
                meta->top8_w[t * top_k + lane] = prob / denom;
            }
        }
    }
    __syncthreads();

    // Phase 2: histogram, prefix sum, scatter, M-tile table.
    s_count[tid] = 0;
    __syncthreads();

    const int total = T * top_k;
    for (int idx = tid; idx < total; idx += 256) {
        const int e = meta->top8_ids[idx];
        atomicAdd(&s_count[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < 256; ++e) {
            s_offset[e] = sum;
            meta->expert_offset[e] = sum;
            sum += s_count[e];
        }
        s_offset[256] = sum;
        meta->expert_offset[256] = sum;
    }
    __syncthreads();

    s_cursor[tid] = s_offset[tid];
    __syncthreads();

    for (int idx = tid; idx < total; idx += 256) {
        const int e = meta->top8_ids[idx];
        const int pos = atomicAdd(&s_cursor[e], 1);
        const int t = (top_k == kMoeTopK) ? (idx >> 3) : (idx / top_k);
        meta->assign_token[pos] = (uint16_t)t;
        meta->tok_slot_to_assign[idx] = (uint16_t)pos;
        meta->assign_w[pos] = meta->top8_w[idx];
    }
    __syncthreads();

    if (tid == 0) {
        int nt = 0;
        for (int e = 0; e < 256; ++e) {
            const int start = s_offset[e];
            const int end = s_offset[e + 1];
            for (int a = start; a < end; a += 8) {
                int c = end - a;
                if (c > 8) c = 8;
                MoETile tile;
                tile.expert = (uint16_t)e;
                tile.assign_start = (uint16_t)a;
                tile.count = (uint16_t)c;
                tile.pad = 0;
                meta->tiles[nt++] = tile;
            }
        }
        meta->num_tiles = nt;
    }
}

// ---------------------------------------------------------------------------
// Small-batch Gate+Up (T <= 192): register-direct SWAR, 4 tokens/chunk,
// 0 spills, 64 regs, 4 blocks/SM, 100% aligned 32-bit __ldg pair loads.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_moe_gate_up_small(const void* __restrict__ gate_exps,
                         const void* __restrict__ up_exps,
                         const ActQ8* __restrict__ x_q8,
                         const MoEMeta* __restrict__ meta,
                         ActQ8* __restrict__ moe_act,
                         float clamp) {
    constexpr int M = 4;
    const int e = blockIdx.y;
    const int a_start = __ldg(&meta->expert_offset[e]);
    const int a_end   = __ldg(&meta->expert_offset[e + 1]);
    if (a_start >= a_end) return;

    const int n_tile = blockIdx.x; // 0..15 (BN=32 rows = 1 ActQ8 group)
    const int tid = threadIdx.x;
    const int l = tid & 7;
    const int r = tid >> 3;        // 0..31
    const int base_lane = (tid & 31) & ~7;
    const bool has_r2 = (l < 5);
    const bool qh = (l == 4);

    __shared__ alignas(16) int8_t sxq[M * 512];
    __shared__ alignas(16) float  sd[M * 16];
    __shared__ alignas(16) float  scorr[M * 16];
    __shared__ float sout[M * 32];
    __shared__ int   stok[M];
    __shared__ float swt[M];

    const uint8_t* gptr = static_cast<const uint8_t*>(gate_exps)
                        + (size_t)e * kExpertBytes + (size_t)(n_tile * 32 + r) * 432;
    const uint8_t* uptr = static_cast<const uint8_t*>(up_exps)
                        + (size_t)e * kExpertBytes + (size_t)(n_tile * 32 + r) * 432;

    for (int a0 = a_start; a0 < a_end; a0 += M) {
        const int c = (a_end - a0 < M) ? (a_end - a0) : M;
        if (tid < M) {
            if (tid < c) {
                const int a = a0 + tid;
                const int tok = __ldg(&meta->assign_token[a]);
                stok[tid] = tok;
                swt[tid] = __ldg(&meta->assign_w[a]);
            } else {
                stok[tid] = 0;
                swt[tid] = 0.0f;
            }
        }
        __syncthreads();

        float ag[M], au[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

        Tq1RawPair rg = tq1_issue_pair_8l(gptr, l);
        Tq1RawPair ru = tq1_issue_pair_8l(uptr, l);

        #pragma unroll 1
        for (int pr = 0; pr < 4; ++pr) {
            const int ngrp = c * 16;
            if (tid < ngrp) {
                const int m = tid >> 4;
                const int g = tid & 15;
                const uint2* sp = reinterpret_cast<const uint2*>(
                    x_q8 + (size_t)stok[m] * 64 + pr * 16 + g);
                const uint2 v0 = __ldg(sp + 0), v1 = __ldg(sp + 1), v2 = __ldg(sp + 2),
                            v3 = __ldg(sp + 3), v4 = __ldg(sp + 4);
                int8_t* dst = sxq + m * 512 + g * 32;
                *reinterpret_cast<uint2*>(dst + 0)  = v1;
                *reinterpret_cast<uint2*>(dst + 8)  = v2;
                *reinterpret_cast<uint2*>(dst + 16) = v3;
                *reinterpret_cast<uint2*>(dst + 24) = v4;
                const float d = __uint_as_float(v0.x);
                sd[m * 16 + g] = d;
                scorr[m * 16 + g] = d * static_cast<float>(static_cast<int>(v0.y));
            }
            __syncthreads();

            uint32_t gw1, gw2, uw1, uw2;
            float gdw0, gdw1, udw0, udw1;
            tq1_unpack_pair_8l(rg, l, base_lane, gw1, gw2, gdw0, gdw1);
            tq1_unpack_pair_8l(ru, l, base_lane, uw1, uw2, udw0, udw1);
            const uint32_t ga0 = rg.a0, ga1 = rg.a1, ua0 = ru.a0, ua1 = ru.a1;
            if (pr < 3) {
                rg = tq1_issue_pair_8l(gptr + (pr + 1) * 108, l);
                ru = tq1_issue_pair_8l(uptr + (pr + 1) * 108, l);
            }
            tq1_reg_blk_dot_M<M>(ga0, ga1, gdw0, l, has_r2, qh, c, sxq, sd, scorr, ag);
            tq1_reg_blk_dot_M<M>(ua0, ua1, udw0, l, has_r2, qh, c, sxq, sd, scorr, au);
            tq1_reg_blk_dot_M<M>(gw1, gw2, gdw1, l, has_r2, qh, c, sxq + 256, sd + 8, scorr + 8, ag);
            tq1_reg_blk_dot_M<M>(uw1, uw2, udw1, l, has_r2, qh, c, sxq + 256, sd + 8, scorr + 8, au);
            if (pr < 3) __syncthreads();
        }

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < c) {
                float gv = ag[m], uv = au[m];
                gv += __shfl_xor_sync(0xffffffffu, gv, 1);
                gv += __shfl_xor_sync(0xffffffffu, gv, 2);
                gv += __shfl_xor_sync(0xffffffffu, gv, 4);
                uv += __shfl_xor_sync(0xffffffffu, uv, 1);
                uv += __shfl_xor_sync(0xffffffffu, uv, 2);
                uv += __shfl_xor_sync(0xffffffffu, uv, 4);
                if (l == 0) {
                    const float gc = fminf(gv, clamp);
                    const float uc = fminf(fmaxf(uv, -clamp), clamp);
                    sout[m * 32 + r] = swt[m] * (gc / (1.0f + expf(-gc))) * uc;
                }
            }
        }
        __syncthreads();
        const int warp = tid >> 5, lane = tid & 31;
        if (warp < c) {
            quantize_group_to_actq8(sout[warp * 32 + lane], &moe_act[(a0 + warp) * 16 + n_tile]);
        }
        if (a0 + M < a_end) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Large-batch Gate+Up (T > 192): BN=64, BM=32, 256 threads, 3 blocks/SM.
// Shares s_x between gate and up within each K-block b=0..7.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 3)
void k_moe_gate_up_prefill(const void* __restrict__ gate_exps,
                           const void* __restrict__ up_exps,
                           const ActQ8* __restrict__ x_q8,
                           const MoEMeta* __restrict__ meta,
                           ActQ8* __restrict__ moe_act,
                           int T, float clamp) {
    (void)T;
    constexpr int BN = 64;
    constexpr int BM = 32;

    const int e = blockIdx.y;
    const int a_start = __ldg(&meta->expert_offset[e]);
    const int a_end   = __ldg(&meta->expert_offset[e + 1]);
    if (a_start >= a_end) return;

    const int n_tile = blockIdx.x;
    const int row_base = n_tile * BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int row_u = tid >> 3;
    const int l_u = tid & 7;

    __shared__ alignas(16) uint8_t s_w[BN * 256];
    __shared__ alignas(16) float   s_dw[BN];
    __shared__ alignas(16) int4    s_x[8][2][BM];
    __shared__ alignas(16) float   s_xd[8][BM];
    __shared__ alignas(16) int32_t s_xsum[8][BM];
    __shared__ int   s_tok[BM];
    __shared__ float s_wt[BM];

    const uint8_t* gate_exp = static_cast<const uint8_t*>(gate_exps)
                            + (size_t)e * kExpertBytes + (size_t)row_base * 432;
    const uint8_t* up_exp   = static_cast<const uint8_t*>(up_exps)
                            + (size_t)e * kExpertBytes + (size_t)row_base * 432;

    for (int a0 = a_start; a0 < a_end; a0 += BM) {
        const int c = (a_end - a0 < BM) ? (a_end - a0) : BM;

        if (tid < BM) {
            if (tid < c) {
                const int a = a0 + tid;
                const int tok = __ldg(&meta->assign_token[a]);
                s_tok[tid] = tok;
                s_wt[tid] = __ldg(&meta->assign_w[a]);
            } else {
                s_tok[tid] = 0;
                s_wt[tid] = 0.0f;
            }
        }
        __syncthreads();

        float* s_out = reinterpret_cast<float*>(s_w);
        if (c <= 16) {
            float ag[4][1];
            float au[4][1];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { ag[i][0] = 0.0f; au[i][0] = 0.0f; }
            #pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                if (tid < 128) {
                    const int tok = tid >> 3;
                    const int g = tid & 7;
                    if (tok < c) {
                        const uint2* sp = reinterpret_cast<const uint2*>(
                            x_q8 + (size_t)s_tok[tok] * 64 + b * 8 + g);
                        const uint2 v0 = __ldg(sp + 0), v1 = __ldg(sp + 1), v2 = __ldg(sp + 2),
                                    v3 = __ldg(sp + 3), v4 = __ldg(sp + 4);
                        s_x[g][0][tok] = make_int4(static_cast<int>(v1.x), static_cast<int>(v1.y),
                                                   static_cast<int>(v2.x), static_cast<int>(v2.y));
                        s_x[g][1][tok] = make_int4(static_cast<int>(v3.x), static_cast<int>(v3.y),
                                                   static_cast<int>(v4.x), static_cast<int>(v4.y));
                        s_xd[g][tok] = __uint_as_float(v0.x);
                        s_xsum[g][tok] = static_cast<int32_t>(v0.y);
                    } else {
                        s_x[g][0][tok] = make_int4(0, 0, 0, 0);
                        s_x[g][1][tok] = make_int4(0, 0, 0, 0);
                        s_xd[g][tok] = 0.0f;
                        s_xsum[g][tok] = 0;
                    }
                }
                tq1_unpack_block_8l_rt(gate_exp + (size_t)row_u * 432 + b * 54, b,
                                       s_w + row_u * 256, &s_dw[row_u], l_u);
                tq1_unpack_block_8l_rt(gate_exp + (size_t)(row_u + 32) * 432 + b * 54, b,
                                       s_w + (row_u + 32) * 256, &s_dw[row_u + 32], l_u);
                __syncthreads();
                tq1_gemm_block_4xTM<BM, 1>(s_w, s_dw, s_x, s_xd, s_xsum, ty, tx, ag);
                __syncthreads();

                tq1_unpack_block_8l_rt(up_exp + (size_t)row_u * 432 + b * 54, b,
                                       s_w + row_u * 256, &s_dw[row_u], l_u);
                tq1_unpack_block_8l_rt(up_exp + (size_t)(row_u + 32) * 432 + b * 54, b,
                                       s_w + (row_u + 32) * 256, &s_dw[row_u + 32], l_u);
                __syncthreads();
                tq1_gemm_block_4xTM<BM, 1>(s_w, s_dw, s_x, s_xd, s_xsum, ty, tx, au);
                __syncthreads();
            }
            if (tx < c) {
                const float wt = s_wt[tx];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gc = fminf(ag[i][0], clamp);
                    const float uc = fminf(fmaxf(au[i][0], -clamp), clamp);
                    s_out[tx * BN + ty * 4 + i] = wt * (gc / (1.0f + expf(-gc))) * uc;
                }
            }
        } else {
            float ag[4][2];
            float au[4][2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ag[i][0] = 0.0f; ag[i][1] = 0.0f;
                au[i][0] = 0.0f; au[i][1] = 0.0f;
            }
            #pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                {
                    const int tok = tid >> 3;
                    const int g = tid & 7;
                    if (tok < c) {
                        const uint2* sp = reinterpret_cast<const uint2*>(
                            x_q8 + (size_t)s_tok[tok] * 64 + b * 8 + g);
                        const uint2 v0 = __ldg(sp + 0), v1 = __ldg(sp + 1), v2 = __ldg(sp + 2),
                                    v3 = __ldg(sp + 3), v4 = __ldg(sp + 4);
                        s_x[g][0][tok] = make_int4(static_cast<int>(v1.x), static_cast<int>(v1.y),
                                                   static_cast<int>(v2.x), static_cast<int>(v2.y));
                        s_x[g][1][tok] = make_int4(static_cast<int>(v3.x), static_cast<int>(v3.y),
                                                   static_cast<int>(v4.x), static_cast<int>(v4.y));
                        s_xd[g][tok] = __uint_as_float(v0.x);
                        s_xsum[g][tok] = static_cast<int32_t>(v0.y);
                    } else {
                        s_x[g][0][tok] = make_int4(0, 0, 0, 0);
                        s_x[g][1][tok] = make_int4(0, 0, 0, 0);
                        s_xd[g][tok] = 0.0f;
                        s_xsum[g][tok] = 0;
                    }
                }
                tq1_unpack_block_8l_rt(gate_exp + (size_t)row_u * 432 + b * 54, b,
                                       s_w + row_u * 256, &s_dw[row_u], l_u);
                tq1_unpack_block_8l_rt(gate_exp + (size_t)(row_u + 32) * 432 + b * 54, b,
                                       s_w + (row_u + 32) * 256, &s_dw[row_u + 32], l_u);
                __syncthreads();
                tq1_gemm_block_4xTM<BM, 2>(s_w, s_dw, s_x, s_xd, s_xsum, ty, tx, ag);
                __syncthreads();

                tq1_unpack_block_8l_rt(up_exp + (size_t)row_u * 432 + b * 54, b,
                                       s_w + row_u * 256, &s_dw[row_u], l_u);
                tq1_unpack_block_8l_rt(up_exp + (size_t)(row_u + 32) * 432 + b * 54, b,
                                       s_w + (row_u + 32) * 256, &s_dw[row_u + 32], l_u);
                __syncthreads();
                tq1_gemm_block_4xTM<BM, 2>(s_w, s_dw, s_x, s_xd, s_xsum, ty, tx, au);
                __syncthreads();
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int tok = j * 16 + tx;
                if (tok < c) {
                    const float wt = s_wt[tok];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gc = fminf(ag[i][j], clamp);
                        const float uc = fminf(fmaxf(au[i][j], -clamp), clamp);
                        s_out[tok * BN + ty * 4 + i] = wt * (gc / (1.0f + expf(-gc))) * uc;
                    }
                }
            }
        }
        __syncthreads();

        const int grp_base = n_tile * 2;
        const int total_grp = c * 2;
        for (int idx = warp; idx < total_grp; idx += 8) {
            const int tok = idx >> 1;
            const int g = idx & 1;
            quantize_group_to_actq8(s_out[tok * BN + g * 32 + lane],
                                    &moe_act[(a0 + tok) * 16 + grp_base + g]);
        }
        if (a0 + BM < a_end) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Small-batch Down (T <= 192): register-direct SWAR, 4 tokens/chunk,
// 0 spills, 40 regs, 4+ blocks/SM, 100% aligned 32-bit __ldg pair loads.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_moe_down_small(const void* __restrict__ down_exps,
                      const ActQ8* __restrict__ moe_act,
                      const MoEMeta* __restrict__ meta,
                      float* __restrict__ expert_out) {
    constexpr int M = 4;
    const int e = blockIdx.y;
    const int a_start = __ldg(&meta->expert_offset[e]);
    const int a_end   = __ldg(&meta->expert_offset[e + 1]);
    if (a_start >= a_end) return;

    const int tid = threadIdx.x;
    const int l = tid & 7;
    const int r = tid >> 3;
    const int base_lane = (tid & 31) & ~7;
    const bool has_r2 = (l < 5);
    const bool qh = (l == 4);
    const int n0 = blockIdx.x * 32 + r;
    const uint8_t* ptr = static_cast<const uint8_t*>(down_exps)
                       + (size_t)e * kExpertBytes + (size_t)n0 * 108;

    __shared__ alignas(16) int8_t sxq[M * 512];
    __shared__ alignas(16) float  sd[M * 16];
    __shared__ alignas(16) float  scorr[M * 16];

    for (int a0 = a_start; a0 < a_end; a0 += M) {
        const int c = (a_end - a0 < M) ? (a_end - a0) : M;
        const int ngrp = c * 16;
        if (tid < ngrp) {
            const int m = tid >> 4;
            const int g = tid & 15;
            const uint2* sp = reinterpret_cast<const uint2*>(
                moe_act + (size_t)(a0 + m) * 16 + g);
            const uint2 v0 = __ldg(sp + 0), v1 = __ldg(sp + 1), v2 = __ldg(sp + 2),
                        v3 = __ldg(sp + 3), v4 = __ldg(sp + 4);
            int8_t* dst = sxq + m * 512 + g * 32;
            *reinterpret_cast<uint2*>(dst + 0)  = v1;
            *reinterpret_cast<uint2*>(dst + 8)  = v2;
            *reinterpret_cast<uint2*>(dst + 16) = v3;
            *reinterpret_cast<uint2*>(dst + 24) = v4;
            const float d = __uint_as_float(v0.x);
            sd[m * 16 + g] = d;
            scorr[m * 16 + g] = d * static_cast<float>(static_cast<int>(v0.y));
        }
        Tq1RawPair rp = tq1_issue_pair_8l(ptr, l);
        __syncthreads();

        uint32_t w1_1, w1_2;
        float dw0, dw1;
        tq1_unpack_pair_8l(rp, l, base_lane, w1_1, w1_2, dw0, dw1);

        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        tq1_reg_blk_dot_M<M>(rp.a0, rp.a1, dw0, l, has_r2, qh, c, sxq, sd, scorr, acc);
        tq1_reg_blk_dot_M<M>(w1_1, w1_2, dw1, l, has_r2, qh, c, sxq + 256, sd + 8, scorr + 8, acc);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < c) {
                float v = acc[m];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                if (l == 0) expert_out[(size_t)(a0 + m) * 2048 + n0] = v;
            }
        }
        if (a0 + M < a_end) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Large-batch Down (T > 192): BN=64, BM=16, 128 threads, 4x4 K-split,
// 3 blocks/SM, ZERO spills, 8.0 __dp4a / LDS.128!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 3)
void k_moe_down_prefill(const void* __restrict__ down_exps,
                        const ActQ8* __restrict__ moe_act,
                        const MoEMeta* __restrict__ meta,
                        float* __restrict__ expert_out,
                        int T) {
    (void)T;
    const int e = blockIdx.y;
    const int a_start = __ldg(&meta->expert_offset[e]);
    const int a_end   = __ldg(&meta->expert_offset[e + 1]);
    if (a_start >= a_end) return;

    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int half = tid >> 6;
    const int sub = tid & 63;
    const int ty = sub >> 2;
    const int tx = sub & 3;
    const int g0 = half * 4;
    const int row_u = tid >> 3;
    const int l_u = tid & 7;

    __shared__ alignas(16) uint8_t s_w[64 * 256];
    __shared__ alignas(16) float   s_dw[64];
    __shared__ alignas(16) int4    s_x[8][2][16];
    __shared__ alignas(16) float   s_xd[8][16];
    __shared__ alignas(16) int32_t s_xsum[8][16];

    const uint8_t* down_exp = static_cast<const uint8_t*>(down_exps)
                            + (size_t)e * kExpertBytes + (size_t)n0 * 108;

    for (int a0 = a_start; a0 < a_end; a0 += 16) {
        const int c = (a_end - a0 < 16) ? (a_end - a0) : 16;
        float acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[i][j] = 0.0f;

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int tok = tid >> 3;
            const int g = tid & 7;
            if (tok < c) {
                const uint2* sp = reinterpret_cast<const uint2*>(
                    moe_act + (size_t)(a0 + tok) * 16 + b * 8 + g);
                const uint2 v0 = __ldg(sp + 0), v1 = __ldg(sp + 1), v2 = __ldg(sp + 2),
                            v3 = __ldg(sp + 3), v4 = __ldg(sp + 4);
                s_x[g][0][tok] = make_int4(static_cast<int>(v1.x), static_cast<int>(v1.y),
                                           static_cast<int>(v2.x), static_cast<int>(v2.y));
                s_x[g][1][tok] = make_int4(static_cast<int>(v3.x), static_cast<int>(v3.y),
                                           static_cast<int>(v4.x), static_cast<int>(v4.y));
                s_xd[g][tok] = __uint_as_float(v0.x);
                s_xsum[g][tok] = static_cast<int32_t>(v0.y);
            } else {
                s_x[g][0][tok] = make_int4(0, 0, 0, 0);
                s_x[g][1][tok] = make_int4(0, 0, 0, 0);
                s_xd[g][tok] = 0.0f;
                s_xsum[g][tok] = 0;
            }
            if (b == 0) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int rr = row_u + r * 16;
                    tq1_unpack_block_8l<true>(down_exp + (size_t)rr * 108,
                                              s_w + rr * 256, &s_dw[rr], l_u);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int rr = row_u + r * 16;
                    tq1_unpack_block_8l<false>(down_exp + (size_t)rr * 108 + 54,
                                               s_w + rr * 256, &s_dw[rr], l_u);
                }
            }
            __syncthreads();
            dot_4x4_halfk(s_w, s_dw, s_x, s_xd, s_xsum, ty, tx, g0, acc);
            __syncthreads();
        }

        float* s_out = reinterpret_cast<float*>(s_w);
        if (half == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tok = j * 4 + tx;
                *reinterpret_cast<float4*>(s_out + tok * 64 + ty * 4) =
                    make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
            }
        }
        __syncthreads();
        if (half == 1) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tok = j * 4 + tx;
                if (tok < c) {
                    const float4 p = *reinterpret_cast<const float4*>(s_out + tok * 64 + ty * 4);
                    *reinterpret_cast<float4*>(expert_out + (size_t)(a0 + tok) * 2048 + n0 + ty * 4) =
                        make_float4(p.x + acc[0][j], p.y + acc[1][j], p.z + acc[2][j], p.w + acc[3][j]);
                }
            }
        }
        if (a0 + 16 < a_end) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Reduce top-8 expert outputs + residual (coalesced float4 loads/stores).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void k_moe_reduce_residual(const float* __restrict__ expert_out,
                           const MoEMeta* __restrict__ meta,
                           const float* __restrict__ residual,
                           float* __restrict__ out,
                           int T, int top_k) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    int assign[kMoeMaxTopK];
    for (int k = 0; k < top_k; ++k) {
        assign[k] = __ldg(&meta->tok_slot_to_assign[t * top_k + k]);
    }
    const float4* res4 = reinterpret_cast<const float4*>(residual + (size_t)t * 2048);
    float4* dst4 = reinterpret_cast<float4*>(out + (size_t)t * 2048);

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int i4 = tid + pass * 256;
        float4 v = __ldg(&res4[i4]);
        for (int k = 0; k < top_k; ++k) {
            const float4 ev = __ldg(reinterpret_cast<const float4*>(
                expert_out + (size_t)assign[k] * 2048) + i4);
            v.x += ev.x;
            v.y += ev.y;
            v.z += ev.z;
            v.w += ev.w;
        }
        dst4[i4] = v;
    }
}

} // namespace

void launch_moe_plan_prefill(const float* router_logits, int T, MoEMeta* meta,
                             cudaStream_t stream, int top_k) {
    if (T <= 0) return;
    if (top_k < 1 || top_k > kMoeMaxTopK) top_k = kMoeTopK;
    k_moe_plan_prefill<<<1, 256, 0, stream>>>(router_logits, T, meta, top_k);
}

void launch_moe_gate_up_prefill(const void* gate_exps, const void* up_exps,
                                const ActQ8* x_q8, const MoEMeta* meta, ActQ8* moe_act,
                                int T, float clamp, cudaStream_t stream, int top_k) {
    if (T <= 0) return;
    if (top_k < 1 || top_k > kMoeMaxTopK) top_k = kMoeTopK;
    if (T <= 192) {
        const dim3 grid(16, kMoeNumExperts);
        (void)top_k;
        k_moe_gate_up_small<<<grid, 256, 0, stream>>>(gate_exps, up_exps, x_q8, meta,
                                                      moe_act, clamp);
    } else {
        const dim3 grid(8, kMoeNumExperts);
        (void)top_k;
        k_moe_gate_up_prefill<<<grid, 256, 0, stream>>>(gate_exps, up_exps, x_q8, meta,
                                                        moe_act, T, clamp);
    }
}

void launch_moe_down_prefill(const void* down_exps, const ActQ8* moe_act,
                             const MoEMeta* meta, float* expert_out, int T,
                             cudaStream_t stream, int top_k) {
    (void)top_k;
    if (T <= 0) return;
    if (T <= 192) {
        const dim3 grid(64, kMoeNumExperts);
        k_moe_down_small<<<grid, 256, 0, stream>>>(down_exps, moe_act, meta, expert_out);
    } else {
        const dim3 grid(32, kMoeNumExperts);
        k_moe_down_prefill<<<grid, 128, 0, stream>>>(down_exps, moe_act, meta, expert_out, T);
    }
}

void launch_moe_reduce_residual(const float* expert_out, const MoEMeta* meta,
                                const float* residual, float* out, int T,
                                cudaStream_t stream, int top_k) {
    if (T <= 0) return;
    if (top_k < 1 || top_k > kMoeMaxTopK) top_k = kMoeTopK;
    k_moe_reduce_residual<<<T, 256, 0, stream>>>(expert_out, meta, residual, out, T, top_k);
}

} // namespace maple