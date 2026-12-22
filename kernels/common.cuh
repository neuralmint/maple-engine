#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include "actq8.h"

namespace maple::dev {

// Writes the 256-entry shared LUT mapping a TQ1_0 base-3 byte q to its five
// 2-bit trits (digit d at bits 2d..2d+1, d=0 most significant). Cooperative:
// call with the whole block, tid < 256, followed by __syncthreads().
__device__ __forceinline__ void build_trit_lut(uint16_t* lut) {
    for (int q = threadIdx.x; q < 256; q += blockDim.x) {
        const int code = (q * 243) >> 8;
        int rem = code;
        const int d0 = rem / 81; rem -= d0 * 81;
        const int d1 = rem / 27; rem -= d1 * 27;
        const int d2 = rem / 9;  rem -= d2 * 9;
        const int d3 = rem / 3;
        const int d4 = rem - d3 * 3;
        lut[q] = (uint16_t)(d0 | (d1 << 2) | (d2 << 4) | (d3 << 6) | (d4 << 8));
    }
}

// ---------------------------------------------------------------------------
// Decode-path TQ1_0 unpacker: byte-per-digit LUT + PRMT transpose.
//
// The 256-entry table stores, for each stored byte q:
//   byte 0 = d0, byte 1 = d1, byte 2 = d2, byte 3 = d3 | (d4 << 4)
// where d0..d4 are the five base-3 trits (0..2) of q. For a 4-byte weight
// word the four table entries are transposed with eight PRMT instructions to
// produce the five int8x4 dp4a operands (digits d3/d4 are split from the
// nibble-packed fourth byte with a mask and shift).
// ---------------------------------------------------------------------------
static __device__ __align__(16) uint32_t g_tq1_lut32[256] = {
    0x00000000u, 0x00000000u, 0x10000000u, 0x20000000u, 0x01000000u, 0x11000000u, 0x21000000u, 0x02000000u,
    0x12000000u, 0x22000000u, 0x00010000u, 0x10010000u, 0x20010000u, 0x01010000u, 0x11010000u, 0x21010000u,
    0x02010000u, 0x12010000u, 0x22010000u, 0x00020000u, 0x00020000u, 0x10020000u, 0x20020000u, 0x01020000u,
    0x11020000u, 0x21020000u, 0x02020000u, 0x12020000u, 0x22020000u, 0x00000100u, 0x10000100u, 0x20000100u,
    0x01000100u, 0x11000100u, 0x21000100u, 0x02000100u, 0x12000100u, 0x22000100u, 0x00010100u, 0x10010100u,
    0x10010100u, 0x20010100u, 0x01010100u, 0x11010100u, 0x21010100u, 0x02010100u, 0x12010100u, 0x22010100u,
    0x00020100u, 0x10020100u, 0x20020100u, 0x01020100u, 0x11020100u, 0x21020100u, 0x02020100u, 0x12020100u,
    0x22020100u, 0x00000200u, 0x10000200u, 0x20000200u, 0x20000200u, 0x01000200u, 0x11000200u, 0x21000200u,
    0x02000200u, 0x12000200u, 0x22000200u, 0x00010200u, 0x10010200u, 0x20010200u, 0x01010200u, 0x11010200u,
    0x21010200u, 0x02010200u, 0x12010200u, 0x22010200u, 0x00020200u, 0x10020200u, 0x20020200u, 0x20020200u,
    0x01020200u, 0x11020200u, 0x21020200u, 0x02020200u, 0x12020200u, 0x22020200u, 0x00000001u, 0x10000001u,
    0x20000001u, 0x01000001u, 0x11000001u, 0x21000001u, 0x02000001u, 0x12000001u, 0x22000001u, 0x00010001u,
    0x10010001u, 0x20010001u, 0x01010001u, 0x01010001u, 0x11010001u, 0x21010001u, 0x02010001u, 0x12010001u,
    0x22010001u, 0x00020001u, 0x10020001u, 0x20020001u, 0x01020001u, 0x11020001u, 0x21020001u, 0x02020001u,
    0x12020001u, 0x22020001u, 0x00000101u, 0x10000101u, 0x20000101u, 0x01000101u, 0x11000101u, 0x11000101u,
    0x21000101u, 0x02000101u, 0x12000101u, 0x22000101u, 0x00010101u, 0x10010101u, 0x20010101u, 0x01010101u,
    0x11010101u, 0x21010101u, 0x02010101u, 0x12010101u, 0x22010101u, 0x00020101u, 0x10020101u, 0x20020101u,
    0x01020101u, 0x11020101u, 0x11020101u, 0x21020101u, 0x02020101u, 0x12020101u, 0x22020101u, 0x00000201u,
    0x10000201u, 0x20000201u, 0x01000201u, 0x11000201u, 0x21000201u, 0x02000201u, 0x12000201u, 0x22000201u,
    0x00010201u, 0x10010201u, 0x20010201u, 0x01010201u, 0x11010201u, 0x21010201u, 0x21010201u, 0x02010201u,
    0x12010201u, 0x22010201u, 0x00020201u, 0x10020201u, 0x20020201u, 0x01020201u, 0x11020201u, 0x21020201u,
    0x02020201u, 0x12020201u, 0x22020201u, 0x00000002u, 0x10000002u, 0x20000002u, 0x01000002u, 0x11000002u,
    0x21000002u, 0x02000002u, 0x02000002u, 0x12000002u, 0x22000002u, 0x00010002u, 0x10010002u, 0x20010002u,
    0x01010002u, 0x11010002u, 0x21010002u, 0x02010002u, 0x12010002u, 0x22010002u, 0x00020002u, 0x10020002u,
    0x20020002u, 0x01020002u, 0x11020002u, 0x21020002u, 0x02020002u, 0x02020002u, 0x12020002u, 0x22020002u,
    0x00000102u, 0x10000102u, 0x20000102u, 0x01000102u, 0x11000102u, 0x21000102u, 0x02000102u, 0x12000102u,
    0x22000102u, 0x00010102u, 0x10010102u, 0x20010102u, 0x01010102u, 0x11010102u, 0x21010102u, 0x02010102u,
    0x12010102u, 0x12010102u, 0x22010102u, 0x00020102u, 0x10020102u, 0x20020102u, 0x01020102u, 0x11020102u,
    0x21020102u, 0x02020102u, 0x12020102u, 0x22020102u, 0x00000202u, 0x10000202u, 0x20000202u, 0x01000202u,
    0x11000202u, 0x21000202u, 0x02000202u, 0x12000202u, 0x22000202u, 0x22000202u, 0x00010202u, 0x10010202u,
    0x20010202u, 0x01010202u, 0x11010202u, 0x21010202u, 0x02010202u, 0x12010202u, 0x22010202u, 0x00020202u,
    0x10020202u, 0x20020202u, 0x01020202u, 0x11020202u, 0x21020202u, 0x02020202u, 0x12020202u, 0x22020202u,
};

// Cooperative copy of the precomputed 32-bit LUT into shared memory.
__device__ __forceinline__ void build_trit_lut32(uint32_t* lut) {
    for (int q = threadIdx.x; q < 256; q += blockDim.x) {
        lut[q] = g_tq1_lut32[q];
    }
}

// Loads the four 32-bit LUT entries for the four bytes of w.
__device__ __forceinline__ void tq1_lut32_load4(uint32_t w, const uint32_t* lut, uint32_t a[4]) {
    a[0] = lut[(w      ) & 0xFFu];
    a[1] = lut[(w >>  8) & 0xFFu];
    a[2] = lut[(w >> 16) & 0xFFu];
    a[3] = lut[(w >> 24) & 0xFFu];
}

// Transposes four packed LUT entries into the five int8x4 dp4a operands.
// W[n] holds digit n of the four weight bytes in bytes 0..3.
__device__ __forceinline__ void tq1_lut32_unpack5(const uint32_t a[4], uint32_t W[5]) {
    const uint32_t b0 = __byte_perm(a[0], a[1], 0x5140u);
    const uint32_t b1 = __byte_perm(a[0], a[1], 0x7362u);
    const uint32_t b2 = __byte_perm(a[2], a[3], 0x5140u);
    const uint32_t b3 = __byte_perm(a[2], a[3], 0x7362u);
    W[0] = __byte_perm(b0, b2, 0x5410u);
    W[1] = __byte_perm(b0, b2, 0x7632u);
    W[2] = __byte_perm(b1, b3, 0x5410u);
    const uint32_t w34 = __byte_perm(b1, b3, 0x7632u);
    W[3] = w34 & 0x0F0F0F0Fu;
    W[4] = (w34 >> 4) & 0x0F0F0F0Fu;
}

// Packs the four int8 trits (values 0,1,2, byte 0 = lowest) for digit
// `digit` in 0..4 from the 4 consecutive qs bytes in w, using `lut`.
__device__ __forceinline__ uint32_t tq1_pack_digits(uint32_t w, int digit, const uint16_t* lut) {
    const int shift = digit << 1;
    const uint32_t t0 = lut[(w      ) & 0xFF];
    const uint32_t t1 = lut[(w >>  8) & 0xFF];
    const uint32_t t2 = lut[(w >> 16) & 0xFF];
    const uint32_t t3 = lut[(w >> 24) & 0xFF];
    return ((t0 >> shift) & 3u) |
           (((t1 >> shift) & 3u) << 8) |
           (((t2 >> shift) & 3u) << 16) |
           (((t3 >> shift) & 3u) << 24);
}

// Loads the four LUT entries for the 4 bytes of w.
__device__ __forceinline__ void tq1_lut4(uint32_t w, const uint16_t* lut, uint16_t t[4]) {
    t[0] = lut[(w      ) & 0xFF];
    t[1] = lut[(w >>  8) & 0xFF];
    t[2] = lut[(w >> 16) & 0xFF];
    t[3] = lut[(w >> 24) & 0xFF];
}

// Packs four already-fetched LUT entries for compile-time digit D.
template <int D>
__device__ __forceinline__ uint32_t tq1_pack_from_t(const uint16_t t[4]) {
    constexpr int S = 2 * D;
    return (uint32_t)((t[0] >> S) & 3u) |
           ((uint32_t)((t[1] >> S) & 3u) << 8) |
           ((uint32_t)((t[2] >> S) & 3u) << 16) |
           ((uint32_t)((t[3] >> S) & 3u) << 24);
}

// Loads 4 consecutive bytes at a 2-byte aligned address. When ALIGN4 is set
// the address is also 4-byte aligned and a single 32-bit load is used.
template <bool ALIGN4>
__device__ __forceinline__ uint32_t tq1_load_word(const uint8_t* p) {
    if constexpr (ALIGN4) {
        return *reinterpret_cast<const uint32_t*>(p);
    } else {
        const uint32_t lo = *reinterpret_cast<const uint16_t*>(p);
        const uint32_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
        return lo | (hi << 16);
    }
}

// Direct-global TQ1_0 block dot for one 8-lane row group. Lane l (0..7)
// handles qs[4l..4l+3] across groups 0..4, plus one 4-byte region-2/3 word
// for l<5; each lane subtracts its own group's zero-point correction. Returns
// the lane partial already scaled by the block's fp16 scale.
template <bool ALIGN4>
__device__ __forceinline__ float tq1_block_dot_direct(const uint8_t* blk,
                                                      const ActQ8* act8,
                                                      const uint32_t* lut,
                                                      int l) {
    const float dw = __half2float(*reinterpret_cast<const __half*>(blk + 52));
    float partial = 0.0f;

    // Region 1: qs[0..31], 5 bands of 32 (groups 0..4).
    {
        uint32_t a[4], W[5];
        tq1_lut32_load4(tq1_load_word<ALIGN4>(blk + 4 * l), lut, a);
        tq1_lut32_unpack5(a, W);
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            const int X = *reinterpret_cast<const int*>(act8[n].x + 4 * l);
            partial += (float)__dp4a((int)W[n], X, 0) * act8[n].d;
        }
    }

    // Regions 2/3: qs[32..47] on lanes 0..3, qh on lane 4.
    if (l < 5) {
        const bool qh = (l == 4);
        const uint32_t w2 = tq1_load_word<ALIGN4>(blk + (qh ? 48 : 32 + 4 * l));
        uint32_t a[4], W[5];
        tq1_lut32_load4(w2, lut, a);
        tq1_lut32_unpack5(a, W);
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            const int group = qh ? 7 : (5 + (n >> 1));
            const int xoff = qh ? (16 + 4 * (n & 3)) : (4 * l + 16 * (n & 1));
            uint32_t ww = W[n];
            if (qh && n == 4) ww = 0u;
            const int X = *reinterpret_cast<const int*>(act8[group].x + xoff);
            partial += (float)__dp4a((int)ww, X, 0) * act8[group].d;
        }
    }

    // Zero-point correction: lane l owns group l's correction.
    partial -= (float)act8[l].sum * act8[l].d;
    return partial * dw;
}

// ---------------------------------------------------------------------------
// Prepacked-activation direct TQ1_0 block dot.
//
// The activation slice for one 256-weight block is stored in shared memory as:
//   sxq   : compact int8 x[32] per 32-element group (stride 32 per group,
//           256 per 8-group block), used by region 1.
//   sd    : float d per group (stride 8 per block).
//   scorr : float d*sum per group (stride 8 per block).
//   sr2x  : region-2/3 activation words, laid out per lane l (0..4) and digit
//           n (0..4) at block stride 25; lanes >=5 read valid memory but have
//           their region-2 weight word masked to zero.
//   sr2d  : two float4 tuples per block (normal lane: (d5,d6,d7,0), qh lane:
//           (d7,d7,0,0)).
// All block offsets are compile-time constants in unrolled loops so every
// shared access is a single LDS with an immediate offset.
// ---------------------------------------------------------------------------
template <bool ALIGN4>
__device__ __forceinline__ float tq1_block_dot_packed(
        const uint8_t* blk,
        const uint32_t* lut,
        int l,
        const int8_t* x1_base,
        const float* d1_base,
        const int32_t* x2_base,
        const float4* d2_base,
        const float* corr_base,
        int b,
        uint32_t r2_off,
        uint32_t r2_mask) {
    const float dw = __half2float(*reinterpret_cast<const __half*>(blk + 52));
    float partial = 0.0f;

    // Region 1: qs[0..31], 5 bands of 32 (groups 0..4).
    {
        uint32_t a[4], W[5];
        tq1_lut32_load4(tq1_load_word<ALIGN4>(blk + 4 * l), lut, a);
        tq1_lut32_unpack5(a, W);
        const int8_t* x1 = x1_base + b * 256;
        const float* d1 = d1_base + b * 8;
        const float4 dv = *reinterpret_cast<const float4*>(d1);
        const int p0 = __dp4a((int)W[0], *reinterpret_cast<const int32_t*>(x1 + 0), 0);
        const int p1 = __dp4a((int)W[1], *reinterpret_cast<const int32_t*>(x1 + 32), 0);
        const int p2 = __dp4a((int)W[2], *reinterpret_cast<const int32_t*>(x1 + 64), 0);
        const int p3 = __dp4a((int)W[3], *reinterpret_cast<const int32_t*>(x1 + 96), 0);
        const int p4 = __dp4a((int)W[4], *reinterpret_cast<const int32_t*>(x1 + 128), 0);
        partial += (float)p0 * dv.x;
        partial += (float)p1 * dv.y;
        partial += (float)p2 * dv.z;
        partial += (float)p3 * dv.w;
        partial += (float)p4 * d1[4];
    }

    // Region 2/3: qs[32..47] on lanes 0..3, qh on lane 4 (lanes >=5 masked).
    {
        uint32_t a[4], W[5];
        const uint32_t w2 = tq1_load_word<ALIGN4>(blk + r2_off) & r2_mask;
        tq1_lut32_load4(w2, lut, a);
        tq1_lut32_unpack5(a, W);
        const int32_t* x2 = x2_base + b * 25;
        const int q0 = __dp4a((int)W[0], x2[0], 0);
        const int q1 = __dp4a((int)W[1], x2[1], 0);
        const int q2 = __dp4a((int)W[2], x2[2], 0);
        const int q3 = __dp4a((int)W[3], x2[3], 0);
        const int q4 = __dp4a((int)W[4], x2[4], 0);
        const float4 dv = d2_base[b * 2];
        partial += (float)(q0 + q1) * dv.x;
        partial += (float)(q2 + q3) * dv.y;
        partial += (float)q4 * dv.z;
    }

    partial -= corr_base[b * 8];
    return partial * dw;
}

template <int NB>
__device__ __forceinline__ float tq1_row_dot_packed(
        const uint8_t* row,
        const uint32_t* lut,
        int l,
        const int8_t* x1_base,
        const float* d1_base,
        const int32_t* x2_base,
        const float4* d2_base,
        const float* corr_base,
        uint32_t r2_off,
        uint32_t r2_mask) {
    float acc = 0.0f;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint8_t* blk = row + b * 54;
        if ((b & 1) == 0) {
            acc += tq1_block_dot_packed<true>(blk, lut, l, x1_base, d1_base,
                                              x2_base, d2_base, corr_base, b,
                                              r2_off, r2_mask);
        } else {
            acc += tq1_block_dot_packed<false>(blk, lut, l, x1_base, d1_base,
                                               x2_base, d2_base, corr_base, b,
                                               r2_off, r2_mask);
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    return acc;
}

template <bool ALIGN4>
__device__ __forceinline__ float tq1_block_dot_packed_vals(
        const uint8_t* blk,
        const uint32_t* lut,
        int l,
        const int X1[5],
        const float4& dv1,
        float d14,
        const int X2[5],
        const float4& dv2,
        float corr,
        uint32_t r2_off,
        uint32_t r2_mask) {
    const float dw = __half2float(*reinterpret_cast<const __half*>(blk + 52));
    float partial = 0.0f;
    {
        uint32_t a[4], W[5];
        tq1_lut32_load4(tq1_load_word<ALIGN4>(blk + 4 * l), lut, a);
        tq1_lut32_unpack5(a, W);
        const int p0 = __dp4a((int)W[0], X1[0], 0);
        const int p1 = __dp4a((int)W[1], X1[1], 0);
        const int p2 = __dp4a((int)W[2], X1[2], 0);
        const int p3 = __dp4a((int)W[3], X1[3], 0);
        const int p4 = __dp4a((int)W[4], X1[4], 0);
        partial += (float)p0 * dv1.x;
        partial += (float)p1 * dv1.y;
        partial += (float)p2 * dv1.z;
        partial += (float)p3 * dv1.w;
        partial += (float)p4 * d14;
    }
    {
        uint32_t a[4], W[5];
        const uint32_t w2 = tq1_load_word<ALIGN4>(blk + r2_off) & r2_mask;
        tq1_lut32_load4(w2, lut, a);
        tq1_lut32_unpack5(a, W);
        const int q0 = __dp4a((int)W[0], X2[0], 0);
        const int q1 = __dp4a((int)W[1], X2[1], 0);
        const int q2 = __dp4a((int)W[2], X2[2], 0);
        const int q3 = __dp4a((int)W[3], X2[3], 0);
        const int q4 = __dp4a((int)W[4], X2[4], 0);
        partial += (float)(q0 + q1) * dv2.x;
        partial += (float)(q2 + q3) * dv2.y;
        partial += (float)q4 * dv2.z;
    }
    partial -= corr;
    return partial * dw;
}

template <int NB>
__device__ __forceinline__ void tq1_two_rows_dot_packed(
        const uint8_t* row0,
        const uint8_t* row1,
        const uint32_t* lut,
        int l,
        const int8_t* x1_base,
        const float* d1_base,
        const int32_t* x2_base,
        const float4* d2_base,
        const float* corr_base,
        uint32_t r2_off,
        uint32_t r2_mask,
        float& out0,
        float& out1) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int8_t* x1 = x1_base + b * 256;
        const float* d1 = d1_base + b * 8;
        const float4 dv1 = *reinterpret_cast<const float4*>(d1);
        const float d14 = d1[4];
        int X1[5];
        X1[0] = *reinterpret_cast<const int32_t*>(x1 + 0);
        X1[1] = *reinterpret_cast<const int32_t*>(x1 + 32);
        X1[2] = *reinterpret_cast<const int32_t*>(x1 + 64);
        X1[3] = *reinterpret_cast<const int32_t*>(x1 + 96);
        X1[4] = *reinterpret_cast<const int32_t*>(x1 + 128);
        const int32_t* x2 = x2_base + b * 25;
        int X2[5];
        X2[0] = x2[0]; X2[1] = x2[1]; X2[2] = x2[2]; X2[3] = x2[3]; X2[4] = x2[4];
        const float4 dv2 = d2_base[b * 2];
        const float corr = corr_base[b * 8];
        float p0, p1;
        if ((b & 1) == 0) {
            p0 = tq1_block_dot_packed_vals<true>(row0 + b * 54, lut, l, X1, dv1, d14,
                                                 X2, dv2, corr, r2_off, r2_mask);
            p1 = tq1_block_dot_packed_vals<true>(row1 + b * 54, lut, l, X1, dv1, d14,
                                                 X2, dv2, corr, r2_off, r2_mask);
        } else {
            p0 = tq1_block_dot_packed_vals<false>(row0 + b * 54, lut, l, X1, dv1, d14,
                                                  X2, dv2, corr, r2_off, r2_mask);
            p1 = tq1_block_dot_packed_vals<false>(row1 + b * 54, lut, l, X1, dv1, d14,
                                                  X2, dv2, corr, r2_off, r2_mask);
        }
        acc0 += p0;
        acc1 += p1;
    }
    out0 = acc0;
    out1 = acc1;
}

// Second stage of packed-table construction: given sxq/sd/scorr already
// populated (8 groups per block), builds sr2x and sr2d. Caller must ensure the
// writes to sxq/sd are visible (e.g. __syncthreads()) before calling; this
// function ends with a __syncthreads().
__device__ __forceinline__ void build_tq1_act_pack_rest(
        int nblocks,
        const int8_t* sxq,
        const float* sd,
        int32_t* sr2x,
        float4* sr2d) {
    const int tid = threadIdx.x;
    const int nwords = nblocks * 25;
    for (int idx = tid; idx < nwords; idx += blockDim.x) {
        const int b = idx / 25;
        const int rem = idx - b * 25;
        const int l = rem / 5;
        const int n = rem - l * 5;
        int32_t val = 0;
        const int8_t* xb = sxq + b * 256;
        if (l < 4) {
            const int gn = 5 + (n >> 1);
            const int off = 4 * l + 16 * (n & 1);
            val = *reinterpret_cast<const int32_t*>(xb + gn * 32 + off);
        } else if (l == 4 && n < 4) {
            val = *reinterpret_cast<const int32_t*>(xb + 7 * 32 + 16 + 4 * n);
        }
        sr2x[idx] = val;
    }
    for (int idx = tid; idx < nblocks * 2; idx += blockDim.x) {
        const int b = idx >> 1;
        const int t = idx & 1;
        float4 v;
        if (t == 0) {
            v = make_float4(sd[b * 8 + 5], sd[b * 8 + 6], sd[b * 8 + 7], 0.0f);
        } else {
            const float d7 = sd[b * 8 + 7];
            v = make_float4(d7, d7, 0.0f, 0.0f);
        }
        sr2d[idx] = v;
    }
    __syncthreads();
}

// Builds the packed activation tables for `nblocks` consecutive 8-group blocks
// from ActQ8 source `src` (which may be global or shared, 8*nblocks groups).
// `src_stride` is the ActQ8 element stride between consecutive blocks' group 0
// (8 for a contiguous 64-group row; use a per-expert base pointer otherwise).
// Cooperative: all threads of the block; performs the needed __syncthreads
// internally and leaves tables ready for use on return.
__device__ __forceinline__ void build_tq1_act_pack(
        const ActQ8* src,
        int nblocks,
        int8_t* sxq,
        float* sd,
        float* scorr,
        int32_t* sr2x,
        float4* sr2d) {
    const int tid = threadIdx.x;
    const int ngroups = nblocks * 8;
    for (int g = tid; g < ngroups; g += blockDim.x) {
        const uint2* sp = reinterpret_cast<const uint2*>(src + g);
        const uint2 v0 = sp[0];
        const uint2 v1 = sp[1];
        const uint2 v2 = sp[2];
        const uint2 v3 = sp[3];
        const uint2 v4 = sp[4];
        const int b = g >> 3;
        const int gn = g & 7;
        int8_t* dst = sxq + b * 256 + gn * 32;
        *reinterpret_cast<uint2*>(dst) = v1;
        *reinterpret_cast<uint2*>(dst + 8) = v2;
        *reinterpret_cast<uint2*>(dst + 16) = v3;
        *reinterpret_cast<uint2*>(dst + 24) = v4;
        const float d = __uint_as_float(v0.x);
        sd[g] = d;
        scorr[g] = d * static_cast<float>(static_cast<int>(v0.y));
    }
    __syncthreads();

    const int nwords = nblocks * 25;
    for (int idx = tid; idx < nwords; idx += blockDim.x) {
        const int b = idx / 25;
        const int rem = idx - b * 25;
        const int l = rem / 5;
        const int n = rem - l * 5;
        int32_t val = 0;
        const int8_t* xb = sxq + b * 256;
        if (l < 4) {
            const int gn = 5 + (n >> 1);
            const int off = 4 * l + 16 * (n & 1);
            val = *reinterpret_cast<const int32_t*>(xb + gn * 32 + off);
        } else if (l == 4 && n < 4) {
            val = *reinterpret_cast<const int32_t*>(xb + 7 * 32 + 16 + 4 * n);
        }
        sr2x[idx] = val;
    }
    for (int idx = tid; idx < nblocks * 2; idx += blockDim.x) {
        const int b = idx >> 1;
        const int t = idx & 1;
        float4 v;
        if (t == 0) {
            v = make_float4(sd[b * 8 + 5], sd[b * 8 + 6], sd[b * 8 + 7], 0.0f);
        } else {
            const float d7 = sd[b * 8 + 7];
            v = make_float4(d7, d7, 0.0f, 0.0f);
        }
        sr2d[idx] = v;
    }
    __syncthreads();
}

// Two-row direct-global TQ1_0 block dot sharing activation loads (used by the
// fused gate/up MoE kernel).

// One full TQ1_0 weight row (NB blocks of 256 weights), 8-lane reduction.
template <int NB>
__device__ __forceinline__ float tq1_row_dot_direct(const uint8_t* row,
                                                    const ActQ8* act8,
                                                    const uint32_t* lut,
                                                    int l) {
    float acc = 0.0f;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint8_t* blk = row + b * 54;
        if ((b & 1) == 0) {
            acc += tq1_block_dot_direct<true>(blk, act8 + b * 8, lut, l);
        } else {
            acc += tq1_block_dot_direct<false>(blk, act8 + b * 8, lut, l);
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    return acc;
}

// One full TQ1_0 weight row, returns this lane's partial (no reduction).
template <int NB>
__device__ __forceinline__ float tq1_row_lane_dot_direct(const uint8_t* row,
                                                         const ActQ8* act8,
                                                         const uint32_t* lut,
                                                         int l) {
    float acc = 0.0f;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint8_t* blk = row + b * 54;
        if ((b & 1) == 0) {
            acc += tq1_block_dot_direct<true>(blk, act8 + b * 8, lut, l);
        } else {
            acc += tq1_block_dot_direct<false>(blk, act8 + b * 8, lut, l);
        }
    }
    return acc;
}

// LUT-free arithmetic fallback for unit cross-checks.
__device__ __forceinline__ uint32_t tq1_pack_digits_arith(uint32_t w, int digit) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = (w >> (8 * i)) & 0xFFu;
        const uint32_t code = (q * 243u) >> 8;
        const uint32_t p3 = (digit == 0) ? 81u : (digit == 1) ? 27u : (digit == 2) ? 9u : (digit == 3) ? 3u : 1u;
        const uint32_t d = (code / p3) % 3u;
        out |= d << (8 * i);
    }
    return out;
}

// Stages `rows` weight rows, each `blocks` TQ1_0 blocks starting at `src`
// with global row stride `src_row_stride_bytes` (e.g. 432 for K=2048, 108
// for K=512, or 432 with blocks=1 + src=b*54 for a gate/up K-block slab),
// into padded shared slots at
//   dst[row*(blocks*64 + 32) + b*64 + 0..53].
// Uses 16-bit global loads (54-byte blocks are only 2-byte aligned).
// All threads of the block participate; no sync is performed inside.
__device__ __forceinline__ void stage_rows_tq1(uint8_t* dst, const uint8_t* src,
                                               int rows, int blocks,
                                               int src_row_stride_bytes) {
    const int halfwords_per_row = blocks * 27;
    const int total = rows * halfwords_per_row;
    const int dst_row_stride = blocks * 64 + 32;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const int row = i / halfwords_per_row;
        const int rem = i - row * halfwords_per_row;
        const int b = rem / 27;
        const int hw = rem - b * 27;
        const uint16_t v = *reinterpret_cast<const uint16_t*>(
            src + row * src_row_stride_bytes + b * 54 + hw * 2);
        *reinterpret_cast<uint16_t*>(
            dst + row * dst_row_stride + b * 64 + hw * 2) = v;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// One 32-value group, one value per lane (lane i holds v_i). Computes
// d = warp_max(|v|)/127, q_i = clamp(__float2int_rn(v_i/d), -127, 127),
// sum = warp_sum(q_i), and lane 0 writes d/sum; all lanes write their q byte.
__device__ __forceinline__ void quantize_group_to_actq8(float v, ActQ8* dst) {
    const int lane = threadIdx.x & 31;
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? __fdividef(1.0f, d) : 0.0f;
    int q = (d > 0.0f) ? __float2int_rn(v * inv_d) : 0;
    q = max(-127, min(127, q));
    const int sum = (int)warp_sum((float)q);
    if (lane == 0) {
        dst->d = d;
        dst->sum = sum;
    }
    dst->x[lane] = (int8_t)q;
}

// ---------------------------------------------------------------------------
// Fast LUT-free SWAR TQ1_0 decode helpers (sm_61).
//
// Avoids shared-memory LUT bank conflicts (LDS.U.32 is 32 ops/clk/SM on GP106)
// and forces single-instruction IADD3 (v + v + v) instead of nvcc's default
// two-instruction XMAD + XMAD.PSL lowering of v * 3. Interleaving two weight
// rows/matrices per call keeps 4 independent IADD3 chains in flight and loads
// the shared-memory ActQ8 slice once for both operands.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t tq1_mul3_iadd3(uint32_t v) {
    uint32_t t;
    asm("add.u32 %0, %1, %1;\n\tadd.u32 %0, %0, %1;" : "=r"(t) : "r"(v));
    return t;
}

struct Tq1RawPair {
    uint32_t a0, a1, b0, b1;
};

// Loads 2 consecutive TQ1_0 blocks (108 B = 27 aligned uint32_t words) across
// an 8-lane segment (l = 0..7) using only aligned 32-bit __ldg loads.
__device__ __forceinline__ Tq1RawPair tq1_issue_pair_8l(
        const uint8_t* __restrict__ ptr, int l) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    Tq1RawPair r;
    r.a0 = __ldg(p + l);
    r.a1 = (l < 6) ? __ldg(p + 8 + l) : 0u;
    r.b0 = __ldg(p + 14 + l);
    r.b1 = (l < 5) ? __ldg(p + 22 + l) : 0u;
    return r;
}

// Reconstructs block 1's unaligned 4-byte words and both blocks' fp16 scales
// from the aligned words loaded by tq1_issue_pair_8l.
__device__ __forceinline__ void tq1_unpack_pair_8l(
        const Tq1RawPair& rp, int l, int base_lane,
        uint32_t& w1_1, uint32_t& w1_2, float& dw0, float& dw1) {
    const uint32_t w13 = __shfl_sync(0xffffffffu, rp.a1, base_lane + 5);
    const uint32_t w26 = __shfl_sync(0xffffffffu, rp.b1, base_lane + 4);
    dw0 = __half2float(*reinterpret_cast<const __half*>(&w13));
    const uint16_t dw1b = static_cast<uint16_t>(w26 >> 16);
    dw1 = __half2float(*reinterpret_cast<const __half*>(&dw1b));
    const uint32_t prev_b0 = __shfl_up_sync(0xffffffffu, rp.b0, 1);
    w1_1 = __funnelshift_r((l == 0) ? w13 : prev_b0, rp.b0, 16);
    const uint32_t b0_7 = __shfl_sync(0xffffffffu, rp.b0, base_lane + 7);
    const uint32_t prev_b1 = __shfl_up_sync(0xffffffffu, rp.b1, 1);
    w1_2 = (l < 5) ? __funnelshift_r((l == 0) ? b0_7 : prev_b1, rp.b1, 16) : 0u;
}

// Interleaved 2-operand TQ1_0 block dot for one 8-lane segment (l = 0..7).
// Exact trit unpacking: repeated ((x * 3) >> 8, (x * 3) & 0xFF) matches
// ((q * 243) >> 8) base-3 digits for all 256 byte values q in 0..255.
__device__ __forceinline__ void tq1_dot_2words_blk_intlv(
        uint32_t aw1, uint32_t aw2, float adw,
        uint32_t bw1, uint32_t bw2, float bdw,
        int l, bool has_r2, bool qh,
        const int8_t* xb, const float* db, float corr,
        float& acc_a, float& acc_b) {
    const float4 dv0 = *reinterpret_cast<const float4*>(db);
    const float4 dv1 = *reinterpret_cast<const float4*>(db + 4);
    const int x0 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 0);
    const int x1 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 32);
    const int x2 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 64);
    const int x3 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 96);
    const int x4 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 128);

    uint32_t alo = aw1 & 0x00FF00FFu, ahi = (aw1 >> 8) & 0x00FF00FFu;
    uint32_t blo = bw1 & 0x00FF00FFu, bhi = (bw1 >> 8) & 0x00FF00FFu;

    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    float pa = static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x0, 0)) * dv0.x;
    float pb = static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x0, 0)) * dv0.x;

    alo &= 0x00FF00FFu; ahi &= 0x00FF00FFu; blo &= 0x00FF00FFu; bhi &= 0x00FF00FFu;
    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    pa = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x1, 0)), dv0.y, pa);
    pb = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x1, 0)), dv0.y, pb);

    alo &= 0x00FF00FFu; ahi &= 0x00FF00FFu; blo &= 0x00FF00FFu; bhi &= 0x00FF00FFu;
    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    pa = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x2, 0)), dv0.z, pa);
    pb = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x2, 0)), dv0.z, pb);

    alo &= 0x00FF00FFu; ahi &= 0x00FF00FFu; blo &= 0x00FF00FFu; bhi &= 0x00FF00FFu;
    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    pa = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x3, 0)), dv0.w, pa);
    pb = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x3, 0)), dv0.w, pb);

    alo &= 0x00FF00FFu; ahi &= 0x00FF00FFu; blo &= 0x00FF00FFu; bhi &= 0x00FF00FFu;
    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    pa = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x4, 0)), dv1.x, pa);
    pb = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x4, 0)), dv1.x, pb);

    if (has_r2) {
        const int8_t* p5 = xb + 5 * 32 + (qh ? 80 : 4 * l);
        const int8_t* p6 = xb + 6 * 32 + (qh ? 52 : 4 * l);
        const int8_t* p7 = xb + 7 * 32 + (qh ? 16 : 4 * l);
        const int rx0 = *reinterpret_cast<const int32_t*>(qh ? (p7 + 0) : p5);
        const int rx1 = *reinterpret_cast<const int32_t*>(qh ? (p7 + 4) : (p5 + 16));
        const int rx2 = *reinterpret_cast<const int32_t*>(qh ? (p7 + 8) : p6);
        const int rx3 = *reinterpret_cast<const int32_t*>(qh ? (p7 + 12) : (p6 + 16));

        uint32_t al2 = aw2 & 0x00FF00FFu, ah2 = (aw2 >> 8) & 0x00FF00FFu;
        uint32_t bl2 = bw2 & 0x00FF00FFu, bh2 = (bw2 >> 8) & 0x00FF00FFu;
        al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
        bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
        int qa0 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx0, 0);
        int qb0 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx0, 0);

        al2 &= 0x00FF00FFu; ah2 &= 0x00FF00FFu; bl2 &= 0x00FF00FFu; bh2 &= 0x00FF00FFu;
        al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
        bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
        qa0 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx1, qa0);
        qb0 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx1, qb0);

        al2 &= 0x00FF00FFu; ah2 &= 0x00FF00FFu; bl2 &= 0x00FF00FFu; bh2 &= 0x00FF00FFu;
        al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
        bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
        int qa2 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx2, 0);
        int qb2 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx2, 0);

        al2 &= 0x00FF00FFu; ah2 &= 0x00FF00FFu; bl2 &= 0x00FF00FFu; bh2 &= 0x00FF00FFu;
        al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
        bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
        qa2 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx3, qa2);
        qb2 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx3, qb2);

        if (qh) {
            pa = fmaf(static_cast<float>(qa0 + qa2), dv1.w, pa);
            pb = fmaf(static_cast<float>(qb0 + qb2), dv1.w, pb);
        } else {
            const int rx4 = *reinterpret_cast<const int32_t*>(p7);
            al2 &= 0x00FF00FFu; ah2 &= 0x00FF00FFu; bl2 &= 0x00FF00FFu; bh2 &= 0x00FF00FFu;
            al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
            bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
            int qa4 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx4, 0);
            int qb4 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx4, 0);
            pa += fmaf(static_cast<float>(qa0), dv1.y,
                       fmaf(static_cast<float>(qa2), dv1.z, static_cast<float>(qa4) * dv1.w));
            pb += fmaf(static_cast<float>(qb0), dv1.y,
                       fmaf(static_cast<float>(qb2), dv1.z, static_cast<float>(qb4) * dv1.w));
        }
    }
    acc_a = fmaf(pa - corr, adw, acc_a);
    acc_b = fmaf(pb - corr, bdw, acc_b);
}

// Compact cooperative ActQ8 loader (no sr2x/sr2d packing, single sync).
__device__ __forceinline__ void tq1_pack_act_compact(
        const ActQ8* __restrict__ src, int ngroups,
        int8_t* sxq, float* sd, float* scorr) {
    for (int g = threadIdx.x; g < ngroups; g += blockDim.x) {
        const uint2* sp = reinterpret_cast<const uint2*>(src + g);
        const uint2 v0 = __ldg(sp + 0);
        const uint2 v1 = __ldg(sp + 1);
        const uint2 v2 = __ldg(sp + 2);
        const uint2 v3 = __ldg(sp + 3);
        const uint2 v4 = __ldg(sp + 4);
        int8_t* dst = sxq + g * 32;
        *reinterpret_cast<uint2*>(dst + 0)  = v1;
        *reinterpret_cast<uint2*>(dst + 8)  = v2;
        *reinterpret_cast<uint2*>(dst + 16) = v3;
        *reinterpret_cast<uint2*>(dst + 24) = v4;
        const float d = __uint_as_float(v0.x);
        sd[g] = d;
        scorr[g] = d * static_cast<float>(static_cast<int>(v0.y));
    }
    __syncthreads();
}

// Packed region2/3 activation layout (40 int32 per 8-group block) and
// two-operand SWAR dot that reads region2/3 words directly without per-lane
// address recomputation. Keeps the same bit-exact arithmetic as
// tq1_dot_2words_blk_intlv.
__device__ __forceinline__ void tq1_pack_act_compact_x2(
        const ActQ8* __restrict__ src, int ngroups,
        int8_t* sxq, float* sd, float* scorr, int32_t* sx2) {
    const int tid = threadIdx.x;
    for (int g = tid; g < ngroups; g += blockDim.x) {
        const uint2* sp = reinterpret_cast<const uint2*>(src + g);
        const uint2 v0 = __ldg(sp + 0);
        const uint2 v1 = __ldg(sp + 1);
        const uint2 v2 = __ldg(sp + 2);
        const uint2 v3 = __ldg(sp + 3);
        const uint2 v4 = __ldg(sp + 4);
        int8_t* dst = sxq + g * 32;
        *reinterpret_cast<uint2*>(dst + 0)  = v1;
        *reinterpret_cast<uint2*>(dst + 8)  = v2;
        *reinterpret_cast<uint2*>(dst + 16) = v3;
        *reinterpret_cast<uint2*>(dst + 24) = v4;
        const float d = __uint_as_float(v0.x);
        sd[g] = d;
        scorr[g] = d * static_cast<float>(static_cast<int>(v0.y));
        const int gi = g & 7;
        if (gi >= 5) {
            const uint32_t w[8] = {v1.x, v1.y, v2.x, v2.y, v3.x, v3.y, v4.x, v4.y};
            const int b = g >> 3;
            int32_t* base = sx2 + b * 40;
            if (gi == 5) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) { base[0 * 8 + k] = (int32_t)w[k]; base[1 * 8 + k] = (int32_t)w[k + 4]; }
            } else if (gi == 6) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) { base[2 * 8 + k] = (int32_t)w[k]; base[3 * 8 + k] = (int32_t)w[k + 4]; }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) { base[4 * 8 + k] = (int32_t)w[k]; base[k * 8 + 4] = (int32_t)w[k + 4]; }
                base[4 * 8 + 4] = 0;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void tq1_dot_2words_blk_packed_swar(
        uint32_t aw1, uint32_t aw2, float adw,
        uint32_t bw1, uint32_t bw2, float bdw,
        int l, bool has_r2, bool qh,
        const int8_t* xb, const float* db, float corr,
        const int32_t* x2l,
        float& acc_a, float& acc_b) {
    const float4 dv0 = *reinterpret_cast<const float4*>(db);
    const float4 dv1 = *reinterpret_cast<const float4*>(db + 4);
    const int x0 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 0);
    const int x1 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 32);
    const int x2 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 64);
    const int x3 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 96);
    const int x4 = *reinterpret_cast<const int32_t*>(xb + 4 * l + 128);

    uint32_t alo = aw1 & 0x00FF00FFu, ahi = (aw1 >> 8) & 0x00FF00FFu;
    uint32_t blo = bw1 & 0x00FF00FFu, bhi = (bw1 >> 8) & 0x00FF00FFu;

    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    float pa = static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x0, 0)) * dv0.x;
    float pb = static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x0, 0)) * dv0.x;

    alo &= 0x00FF00FFu; ahi &= 0x00FF00FFu; blo &= 0x00FF00FFu; bhi &= 0x00FF00FFu;
    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    pa = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x1, 0)), dv0.y, pa);
    pb = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x1, 0)), dv0.y, pb);

    alo &= 0x00FF00FFu; ahi &= 0x00FF00FFu; blo &= 0x00FF00FFu; bhi &= 0x00FF00FFu;
    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    pa = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x2, 0)), dv0.z, pa);
    pb = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x2, 0)), dv0.z, pb);

    alo &= 0x00FF00FFu; ahi &= 0x00FF00FFu; blo &= 0x00FF00FFu; bhi &= 0x00FF00FFu;
    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    pa = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x3, 0)), dv0.w, pa);
    pb = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x3, 0)), dv0.w, pb);

    alo &= 0x00FF00FFu; ahi &= 0x00FF00FFu; blo &= 0x00FF00FFu; bhi &= 0x00FF00FFu;
    alo = tq1_mul3_iadd3(alo); ahi = tq1_mul3_iadd3(ahi);
    blo = tq1_mul3_iadd3(blo); bhi = tq1_mul3_iadd3(bhi);
    pa = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(alo, ahi, 0x7351u)), x4, 0)), dv1.x, pa);
    pb = fmaf(static_cast<float>(__dp4a(static_cast<int>(__byte_perm(blo, bhi, 0x7351u)), x4, 0)), dv1.x, pb);

    if (has_r2) {
        const int rx0 = x2l[0];
        const int rx1 = x2l[8];
        const int rx2 = x2l[16];
        const int rx3 = x2l[24];
        const int rx4 = qh ? 0 : x2l[32];
        uint32_t al2 = aw2 & 0x00FF00FFu, ah2 = (aw2 >> 8) & 0x00FF00FFu;
        uint32_t bl2 = bw2 & 0x00FF00FFu, bh2 = (bw2 >> 8) & 0x00FF00FFu;
        al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
        bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
        int qa0 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx0, 0);
        int qb0 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx0, 0);

        al2 &= 0x00FF00FFu; ah2 &= 0x00FF00FFu; bl2 &= 0x00FF00FFu; bh2 &= 0x00FF00FFu;
        al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
        bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
        qa0 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx1, qa0);
        qb0 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx1, qb0);

        al2 &= 0x00FF00FFu; ah2 &= 0x00FF00FFu; bl2 &= 0x00FF00FFu; bh2 &= 0x00FF00FFu;
        al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
        bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
        int qa2 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx2, 0);
        int qb2 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx2, 0);

        al2 &= 0x00FF00FFu; ah2 &= 0x00FF00FFu; bl2 &= 0x00FF00FFu; bh2 &= 0x00FF00FFu;
        al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
        bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
        qa2 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx3, qa2);
        qb2 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx3, qb2);

        if (qh) {
            pa = fmaf(static_cast<float>(qa0 + qa2), dv1.w, pa);
            pb = fmaf(static_cast<float>(qb0 + qb2), dv1.w, pb);
        } else {
            al2 &= 0x00FF00FFu; ah2 &= 0x00FF00FFu; bl2 &= 0x00FF00FFu; bh2 &= 0x00FF00FFu;
            al2 = tq1_mul3_iadd3(al2); ah2 = tq1_mul3_iadd3(ah2);
            bl2 = tq1_mul3_iadd3(bl2); bh2 = tq1_mul3_iadd3(bh2);
            const int qa4 = __dp4a(static_cast<int>(__byte_perm(al2, ah2, 0x7351u)), rx4, 0);
            const int qb4 = __dp4a(static_cast<int>(__byte_perm(bl2, bh2, 0x7351u)), rx4, 0);
            pa += fmaf(static_cast<float>(qa0), dv1.y,
                       fmaf(static_cast<float>(qa2), dv1.z, static_cast<float>(qa4) * dv1.w));
            pb += fmaf(static_cast<float>(qb0), dv1.y,
                       fmaf(static_cast<float>(qb2), dv1.z, static_cast<float>(qb4) * dv1.w));
        }
    }
    acc_a = fmaf(pa - corr, adw, acc_a);
    acc_b = fmaf(pb - corr, bdw, acc_b);
}

// ---------------------------------------------------------------------------
// Prefill SWAR unpacker (sm_61): unpacks one 256-weight TQ1_0 block (54 B)
// directly into 256 contiguous uint8 trits (values 0,1,2) in group-major order
// [8 groups][32 bytes] in shared memory, plus its fp16 scale.
// Uses 8 lanes (l = 0..7) per block, zero LUT, zero bank conflicts.
// ---------------------------------------------------------------------------
template <bool ALIGN4>
__device__ __forceinline__ void tq1_unpack_block_8l(
        const uint8_t* __restrict__ blk,
        uint8_t* dst,
        float* dst_d,
        int l) {
    // Region 1: qs[0..31] -> groups 0..4 (each lane writes 4 contiguous bytes per group).
    {
        const uint32_t w = tq1_load_word<ALIGN4>(blk + 4 * l);
        uint32_t lo = w & 0x00FF00FFu;
        uint32_t hi = (w >> 8) & 0x00FF00FFu;
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            lo = tq1_mul3_iadd3(lo);
            hi = tq1_mul3_iadd3(hi);
            *reinterpret_cast<uint32_t*>(dst + n * 32 + 4 * l) = __byte_perm(lo, hi, 0x7351u);
            if (n < 4) { lo &= 0x00FF00FFu; hi &= 0x00FF00FFu; }
        }
    }
    // Regions 2/3: qs[32..47] on l=0..3, qh[0..3] on l=4.
    if (l < 5) {
        const bool qh = (l == 4);
        const uint32_t w2 = tq1_load_word<ALIGN4>(blk + (qh ? 48 : 32 + 4 * l));
        uint32_t lo = w2 & 0x00FF00FFu;
        uint32_t hi = (w2 >> 8) & 0x00FF00FFu;
        if (!qh) {
            lo = tq1_mul3_iadd3(lo); hi = tq1_mul3_iadd3(hi);
            *reinterpret_cast<uint32_t*>(dst + 5 * 32 + 4 * l) = __byte_perm(lo, hi, 0x7351u);
            lo &= 0x00FF00FFu; hi &= 0x00FF00FFu;
            lo = tq1_mul3_iadd3(lo); hi = tq1_mul3_iadd3(hi);
            *reinterpret_cast<uint32_t*>(dst + 5 * 32 + 16 + 4 * l) = __byte_perm(lo, hi, 0x7351u);
            lo &= 0x00FF00FFu; hi &= 0x00FF00FFu;
            lo = tq1_mul3_iadd3(lo); hi = tq1_mul3_iadd3(hi);
            *reinterpret_cast<uint32_t*>(dst + 6 * 32 + 4 * l) = __byte_perm(lo, hi, 0x7351u);
            lo &= 0x00FF00FFu; hi &= 0x00FF00FFu;
            lo = tq1_mul3_iadd3(lo); hi = tq1_mul3_iadd3(hi);
            *reinterpret_cast<uint32_t*>(dst + 6 * 32 + 16 + 4 * l) = __byte_perm(lo, hi, 0x7351u);
            lo &= 0x00FF00FFu; hi &= 0x00FF00FFu;
            lo = tq1_mul3_iadd3(lo); hi = tq1_mul3_iadd3(hi);
            *reinterpret_cast<uint32_t*>(dst + 7 * 32 + 4 * l) = __byte_perm(lo, hi, 0x7351u);
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                lo = tq1_mul3_iadd3(lo); hi = tq1_mul3_iadd3(hi);
                *reinterpret_cast<uint32_t*>(dst + 7 * 32 + 16 + 4 * n) = __byte_perm(lo, hi, 0x7351u);
                if (n < 3) { lo &= 0x00FF00FFu; hi &= 0x00FF00FFu; }
            }
        }
    }
    if (l == 0) {
        *dst_d = __half2float(*reinterpret_cast<const __half*>(blk + 52));
    }
}

// Same as above but uses runtime block parity so callers can pass any b.
__device__ __forceinline__ void tq1_unpack_block_8l_rt(
        const uint8_t* __restrict__ blk,
        int b,
        uint8_t* dst,
        float* dst_d,
        int l) {
    if ((b & 1) == 0) {
        tq1_unpack_block_8l<true>(blk, dst, dst_d, l);
    } else {
        tq1_unpack_block_8l<false>(blk, dst, dst_d, l);
    }
}

} // namespace maple::dev
