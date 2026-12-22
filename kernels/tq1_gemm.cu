#include "tq1.h"
#include "common.cuh"

namespace maple {
namespace {

using namespace maple::dev;

// ---------------------------------------------------------------------------
// Dense batched TQ1_0 GEMM for prefill (sm_61):
//   Tile: BM tokens x BN=64 output rows, BK=256 (1 TQ1_0 block = 8 groups).
//   1. Unpacks BN rows x 1 TQ1_0 block directly into group-major uint8 trits
//      (0,1,2) in shared memory via LUT-free IADD3 SWAR (zero bank conflicts).
//   2. Stages BM tokens x 8 groups of ActQ8 into bank-conflict-free int4
//      layout s_x[g][half][tok].
//   3. Pure int4 (LDS.128) + __dp4a inner loop: each thread computes a
//      4 rows x (BM/16) tokens register tile, accumulating 32 elements (8 __dp4a)
//      in exact int32 per group before a single I2F + FFMA per group.
// ---------------------------------------------------------------------------
template <bool IS_QKV, int BM, int MIN_BLOCKS>
__global__ void __launch_bounds__(256, MIN_BLOCKS) k_tq1_gemm_swar(
    const ActQ8* __restrict__ x_q8, int n_tokens,
    const void* __restrict__ w0, const void* __restrict__ w1, const void* __restrict__ w2,
    const float* __restrict__ residual, float* __restrict__ out) {
    constexpr int BN = 64;
    constexpr int TM = BM / 16; // tokens per thread (1 for BM=16, 2 for BM=32, 4 for BM=64)

    __shared__ alignas(16) uint8_t s_w[BN * 256];      // [row][g*32 + elem]
    __shared__ alignas(16) float   s_dw[BN];
    __shared__ alignas(16) int4    s_x[8][2][BM];      // [g][half][tok]
    __shared__ alignas(16) float   s_xd[8][BM];
    __shared__ alignas(16) int32_t s_xsum[8][BM];

    const int tid = threadIdx.x;
    const int ty = tid >> 4;    // 0..15 -> 4 rows per thread (ty*4 + 0..3)
    const int tx = tid & 15;    // 0..15 -> TM tokens (m*16 + tx)
    const int n0 = blockIdx.x * BN;
    const int t0 = blockIdx.y * BM;

    const uint8_t* wbase;
    if constexpr (IS_QKV) {
        if (n0 < 2048) {
            wbase = reinterpret_cast<const uint8_t*>(w0) + (size_t)n0 * 432;
        } else if (n0 < 2560) {
            wbase = reinterpret_cast<const uint8_t*>(w1) + (size_t)(n0 - 2048) * 432;
        } else {
            wbase = reinterpret_cast<const uint8_t*>(w2) + (size_t)(n0 - 2560) * 432;
        }
    } else {
        wbase = reinterpret_cast<const uint8_t*>(w0) + (size_t)n0 * 432;
    }

    float acc[4][TM];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < TM; ++j)
            acc[i][j] = 0.0f;

    const int row_u = tid >> 3; // 0..31
    const int l_u = tid & 7;    // 0..7
    const int total_act = BM * 8;

    #pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        // 1. Unpack 64 rows (2 rows per 8-lane group) of TQ1_0 block b.
        const uint8_t* blk0 = wbase + (size_t)row_u * 432 + b * 54;
        const uint8_t* blk1 = wbase + (size_t)(row_u + 32) * 432 + b * 54;
        tq1_unpack_block_8l_rt(blk0, b, s_w + row_u * 256, &s_dw[row_u], l_u);
        tq1_unpack_block_8l_rt(blk1, b, s_w + (row_u + 32) * 256, &s_dw[row_u + 32], l_u);

        // 2. Stage BM tokens x 8 groups of ActQ8 into s_x[g][half][tok].
        for (int idx = tid; idx < total_act; idx += 256) {
            const int tok = idx >> 3;
            const int g = idx & 7;
            const int gt = t0 + tok;
            if (gt < n_tokens) {
                const uint2* sp = reinterpret_cast<const uint2*>(
                    x_q8 + (size_t)gt * 64 + b * 8 + g);
                const uint2 v0 = __ldg(sp + 0);
                const uint2 v1 = __ldg(sp + 1);
                const uint2 v2 = __ldg(sp + 2);
                const uint2 v3 = __ldg(sp + 3);
                const uint2 v4 = __ldg(sp + 4);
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
        __syncthreads();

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
        __syncthreads();
    }

    const int N = IS_QKV ? 3072 : 2048;
    #pragma unroll
    for (int j = 0; j < TM; ++j) {
        const int gt = t0 + j * 16 + tx;
        if (gt < n_tokens) {
            const size_t base = static_cast<size_t>(gt) * N + n0 + ty * 4;
            if constexpr (IS_QKV) {
                *reinterpret_cast<float4*>(out + base) =
                    make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
            } else {
                const float4 res = *reinterpret_cast<const float4*>(residual + base);
                *reinterpret_cast<float4*>(out + base) =
                    make_float4(acc[0][j] + res.x, acc[1][j] + res.y,
                                acc[2][j] + res.z, acc[3][j] + res.w);
            }
        }
    }
}

} // namespace

void launch_qkv_gemm(const ActQ8* x_q8, int n_tokens,
                     const void* w_q, const void* w_k, const void* w_v,
                     float* qkv, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    if (n_tokens <= 24) {
        const int gy = (n_tokens + 15) / 16;
        k_tq1_gemm_swar<true, 16, 3><<<dim3(48, gy), 256, 0, stream>>>(
            x_q8, n_tokens, w_q, w_k, w_v, nullptr, qkv);
    } else if (n_tokens <= 48) {
        const int gy = (n_tokens + 31) / 32;
        k_tq1_gemm_swar<true, 32, 3><<<dim3(48, gy), 256, 0, stream>>>(
            x_q8, n_tokens, w_q, w_k, w_v, nullptr, qkv);
    } else {
        const int gy = (n_tokens + 63) / 64;
        k_tq1_gemm_swar<true, 64, 2><<<dim3(48, gy), 256, 0, stream>>>(
            x_q8, n_tokens, w_q, w_k, w_v, nullptr, qkv);
    }
}

void launch_o_gemm_residual(const ActQ8* x_q8, int n_tokens,
                            const void* w_o, const float* residual, float* out,
                            cudaStream_t stream) {
    if (n_tokens <= 0) return;
    if (n_tokens <= 24) {
        const int gy = (n_tokens + 15) / 16;
        k_tq1_gemm_swar<false, 16, 4><<<dim3(32, gy), 256, 0, stream>>>(
            x_q8, n_tokens, w_o, nullptr, nullptr, residual, out);
    } else if (n_tokens <= 48) {
        const int gy = (n_tokens + 31) / 32;
        k_tq1_gemm_swar<false, 32, 3><<<dim3(32, gy), 256, 0, stream>>>(
            x_q8, n_tokens, w_o, nullptr, nullptr, residual, out);
    } else {
        const int gy = (n_tokens + 63) / 64;
        k_tq1_gemm_swar<false, 64, 2><<<dim3(32, gy), 256, 0, stream>>>(
            x_q8, n_tokens, w_o, nullptr, nullptr, residual, out);
    }
}

} // namespace maple