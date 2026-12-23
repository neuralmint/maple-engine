#include "tq1.h"
#include "common.cuh"

namespace maple {
namespace {

using namespace maple::dev;

// Quantizes 8 consecutive values owned by lane u (0..3) of a 4-lane group,
// writing directly into the packed activation tables (sxq/sx2/sd/scorr).
__device__ __forceinline__ void quantize8_packed(const float v[8], int u,
                                                 int g, int8_t* dst_x,
                                                 int32_t* sx2, float* dst_d,
                                                 float* dst_corr) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? __fdividef(1.0f, d) : 0.0f;
    int q[8];
    int psum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = (d > 0.0f) ? __float2int_rn(v[i] * inv_d) : 0;
        q[i] = max(-127, min(127, q[i]));
        psum += q[i];
    }
    int sum = psum;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int w0 = (q[0] & 0xFF) | ((q[1] & 0xFF) << 8) | ((q[2] & 0xFF) << 16) | ((q[3] & 0xFF) << 24);
    const int w1 = (q[4] & 0xFF) | ((q[5] & 0xFF) << 8) | ((q[6] & 0xFF) << 16) | ((q[7] & 0xFF) << 24);
    *reinterpret_cast<int2*>(dst_x + 8 * u) = make_int2(w0, w1);
    const int gi = g & 7;
    if (gi >= 5) {
        int32_t* base = sx2 + (g >> 3) * 40;
        const int ws[2] = {w0, w1};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int k = 2 * u + j;
            int dest;
            if (gi == 5) dest = (k < 4) ? k : (k + 4);
            else if (gi == 6) dest = 16 + ((k < 4) ? k : (k + 4));
            else dest = (k < 4) ? (32 + k) : ((k - 4) * 8 + 4);
            base[dest] = ws[j];
        }
        if (gi == 7 && u == 0) base[36] = 0;
    }
    if (u == 0) {
        *dst_d = d;
        *dst_corr = d * static_cast<float>(sum);
    }
}

// 256 threads: RMSNorm(hidden[2048]) with weight w, quantize directly into
// packed activation tables (64 groups across 8 blocks).
__device__ __forceinline__ void norm_quant_row_256(const float* x, const float* w,
                                                   int8_t* sxq, int32_t* sx2,
                                                   float* sd, float* scorr,
                                                   float* sred) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const float4 a = *reinterpret_cast<const float4*>(x + 8 * tid);
    const float4 b = *reinterpret_cast<const float4*>(x + 8 * tid + 4);
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    ss += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    ss = warp_sum(ss);
    if (lane == 0) sred[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += sred[i];
    const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);

    const float4 wa = *reinterpret_cast<const float4*>(w + 8 * tid);
    const float4 wb = *reinterpret_cast<const float4*>(w + 8 * tid + 4);
    const float v[8] = {
        a.x * inv_rms * wa.x, a.y * inv_rms * wa.y, a.z * inv_rms * wa.z, a.w * inv_rms * wa.w,
        b.x * inv_rms * wb.x, b.y * inv_rms * wb.y, b.z * inv_rms * wb.z, b.w * inv_rms * wb.w,
    };
    const int u = tid & 3;
    const int g = tid >> 2;
    int8_t* dst = sxq + (g >> 3) * 256 + (g & 7) * 32;
    quantize8_packed(v, u, g, dst, sx2, &sd[g], &scorr[g]);
}

// 256 threads: quantize attn_out[2048] (no norm) directly into packed tables.
__device__ __forceinline__ void quant_row_256(const float* x, int8_t* sxq,
                                              int32_t* sx2, float* sd,
                                              float* scorr) {
    const int tid = threadIdx.x;
    const float4 a = *reinterpret_cast<const float4*>(x + 8 * tid);
    const float4 b = *reinterpret_cast<const float4*>(x + 8 * tid + 4);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const int u = tid & 3;
    const int g = tid >> 2;
    int8_t* dst = sxq + (g >> 3) * 256 + (g & 7) * 32;
    quantize8_packed(v, u, g, dst, sx2, &sd[g], &scorr[g]);
}

__global__ void __launch_bounds__(256, 4) k_rmsnorm_qkv_gemv_tq1(QkvDecodeParams p) {
    __shared__ alignas(16) int8_t sxq[2048];
    __shared__ alignas(16) int32_t sx2[8 * 40];
    __shared__ alignas(16) float sd[64];
    __shared__ alignas(16) float scorr[64];
    __shared__ float sred[8];

    norm_quant_row_256(p.hidden, p.attn_norm, sxq, sx2, sd, scorr, sred);
    __syncthreads();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int l = lane & 7;
    const int pr = lane >> 3;        // 0..3: 1 pair (2 blocks = 108 B) per 8-lane sub-group
    const int base_lane = pr * 8;
    const bool has_r2 = (l < 5);
    const bool qh = (l == 4);
    const int8_t* xp = sxq + pr * 512;
    const float* dp = sd + pr * 16;
    const float* cp = scorr + pr * 16;
    const int32_t* x2p = sx2 + (pr * 2) * 40 + l;

    // Balanced static partition of the 1536 row-pairs across the grid (50
    // blocks x 8 warps = one full 5-block/SM wave on sm_61; ~31 pairs/block).
    constexpr int kRowPairs = 1536;
    const int pstart = (blockIdx.x * kRowPairs) / gridDim.x;
    const int pend = ((blockIdx.x + 1) * kRowPairs) / gridDim.x;
    for (int pair = pstart + wid; pair < pend; pair += 8) {
        const int row0 = pair * 2;
        // row0 is always even; 2048 and 2560 are even so row0 and row0+1 stay in the same matrix.
        const uint8_t* ptr0 = (row0 < 2048)
            ? (reinterpret_cast<const uint8_t*>(p.w_q) + (size_t)row0 * 432)
            : (row0 < 2560
                ? (reinterpret_cast<const uint8_t*>(p.w_k) + (size_t)(row0 - 2048) * 432)
                : (reinterpret_cast<const uint8_t*>(p.w_v) + (size_t)(row0 - 2560) * 432));
        Tq1RawPair r0 = tq1_issue_pair_8l(ptr0 + pr * 108, l);
        Tq1RawPair r1 = tq1_issue_pair_8l(ptr0 + 432 + pr * 108, l);
        uint32_t w0_1, w0_2, w1_1, w1_2;
        float d00, d01, d10, d11;
        tq1_unpack_pair_8l(r0, l, base_lane, w0_1, w0_2, d00, d01);
        tq1_unpack_pair_8l(r1, l, base_lane, w1_1, w1_2, d10, d11);
        float a0 = 0.0f, a1 = 0.0f;
        tq1_dot_2words_blk_packed_swar(r0.a0, r0.a1, d00, r1.a0, r1.a1, d10,
                                       l, has_r2, qh, xp, dp, cp[l], x2p, a0, a1);
        tq1_dot_2words_blk_packed_swar(w0_1, w0_2, d01, w1_1, w1_2, d11,
                                       l, has_r2, qh, xp + 256, dp + 8, cp[8 + l], x2p + 40, a0, a1);
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        if (lane == 0) {
            p.qkv[row0] = a0;
            p.qkv[row0 + 1] = a1;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_o_gemv_residual(ODecodeParams p) {
    __shared__ alignas(16) int8_t sxq[2048];
    __shared__ alignas(16) int32_t sx2[8 * 40];
    __shared__ alignas(16) float sd[64];
    __shared__ alignas(16) float scorr[64];

    quant_row_256(p.attn_out, sxq, sx2, sd, scorr);
    __syncthreads();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int l = lane & 7;
    const int pr = lane >> 3;
    const int base_lane = pr * 8;
    const bool has_r2 = (l < 5);
    const bool qh = (l == 4);
    const int8_t* xp = sxq + pr * 512;
    const float* dp = sd + pr * 16;
    const float* cp = scorr + pr * 16;
    const int32_t* x2p = sx2 + (pr * 2) * 40 + l;

    constexpr int WARPS = 8;
    const int step = gridDim.x * WARPS * 2;
    int row0 = (blockIdx.x * WARPS + wid) * 2;
    if (row0 >= 2048) return;

    const uint8_t* ptr0 = reinterpret_cast<const uint8_t*>(p.w_o) + (size_t)row0 * 432;
    Tq1RawPair r0 = tq1_issue_pair_8l(ptr0 + pr * 108, l);
    Tq1RawPair r1 = tq1_issue_pair_8l(ptr0 + 432 + pr * 108, l);
    for (; row0 < 2048; row0 += step) {
        uint32_t w0_1, w0_2, w1_1, w1_2;
        float d00, d01, d10, d11;
        tq1_unpack_pair_8l(r0, l, base_lane, w0_1, w0_2, d00, d01);
        tq1_unpack_pair_8l(r1, l, base_lane, w1_1, w1_2, d10, d11);
        const uint32_t a00 = r0.a0, a01 = r0.a1, b00 = r1.a0, b01 = r1.a1;
        const int nrow = row0 + step;
        if (nrow < 2048) {
            const uint8_t* nptr = reinterpret_cast<const uint8_t*>(p.w_o) + (size_t)nrow * 432;
            r0 = tq1_issue_pair_8l(nptr + pr * 108, l);
            r1 = tq1_issue_pair_8l(nptr + 432 + pr * 108, l);
        }
        float a0 = 0.0f, a1 = 0.0f;
        tq1_dot_2words_blk_packed_swar(a00, a01, d00, b00, b01, d10,
                                       l, has_r2, qh, xp, dp, cp[l], x2p, a0, a1);
        tq1_dot_2words_blk_packed_swar(w0_1, w0_2, d01, w1_1, w1_2, d11,
                                       l, has_r2, qh, xp + 256, dp + 8, cp[8 + l], x2p + 40, a0, a1);
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        if (lane == 0) {
            p.out[row0] = a0 + p.residual[row0];
            p.out[row0 + 1] = a1 + p.residual[row0 + 1];
        }
    }
}

// TQ1_0 LM-head GEMV: K = 2048 (8 blocks/row, 432 B/row), N = n_vocab rows.
// 256 threads = 8 warps; each warp handles a pair of consecutive rows per
// iteration (4 sub-groups of 8 lanes, 2 blocks each), reusing the packed
// ActQ8 tables in shared memory and the LUT-free inline-PTX IADD3 SWAR dot
// from tq1_gemv.cu. Rows are statically partitioned across the grid so the
// activation tables are loaded once per block and every warp streams many
// row pairs (zero spills, high occupancy on sm_61).
__global__ void __launch_bounds__(256, 4) k_lm_head_gemv_tq1(
    const ActQ8* __restrict__ x_q8,
    const uint8_t* __restrict__ w_tq1,
    float* __restrict__ logits,
    int n_vocab) {
    __shared__ alignas(16) int8_t sxq[2048];
    __shared__ alignas(16) int32_t sx2[8 * 40];
    __shared__ alignas(16) float sd[64];
    __shared__ alignas(16) float scorr[64];

    tq1_pack_act_compact_x2(x_q8, 64, sxq, sd, scorr, sx2);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int l = lane & 7;
    const int pr = lane >> 3;        // 0..3: 1 pair (2 blocks = 108 B) per 8-lane sub-group
    const int base_lane = pr * 8;
    const bool has_r2 = (l < 5);
    const bool qh = (l == 4);
    const int8_t* xp = sxq + pr * 512;
    const float* dp = sd + pr * 16;
    const float* cp = scorr + pr * 16;
    const int32_t* x2p = sx2 + (pr * 2) * 40 + l;

    const int n_pairs = n_vocab >> 1;   // n_vocab is a multiple of 128
    const int pstart = (blockIdx.x * n_pairs) / gridDim.x;
    const int pend = ((blockIdx.x + 1) * n_pairs) / gridDim.x;
    int pair = pstart + wid;
    if (pair >= pend) return;

    const uint8_t* ptr0 = w_tq1 + (size_t)(pair * 2) * 432;
    Tq1RawPair r0 = tq1_issue_pair_8l(ptr0 + pr * 108, l);
    Tq1RawPair r1 = tq1_issue_pair_8l(ptr0 + 432 + pr * 108, l);
    for (; pair < pend; pair += 8) {
        uint32_t w0_1, w0_2, w1_1, w1_2;
        float d00, d01, d10, d11;
        tq1_unpack_pair_8l(r0, l, base_lane, w0_1, w0_2, d00, d01);
        tq1_unpack_pair_8l(r1, l, base_lane, w1_1, w1_2, d10, d11);
        const uint32_t a00 = r0.a0, a01 = r0.a1, b00 = r1.a0, b01 = r1.a1;
        const int npair = pair + 8;
        if (npair < pend) {
            const uint8_t* nptr = w_tq1 + (size_t)(npair * 2) * 432;
            r0 = tq1_issue_pair_8l(nptr + pr * 108, l);
            r1 = tq1_issue_pair_8l(nptr + 432 + pr * 108, l);
        }
        float a0 = 0.0f, a1 = 0.0f;
        tq1_dot_2words_blk_packed_swar(a00, a01, d00, b00, b01, d10,
                                       l, has_r2, qh, xp, dp, cp[l], x2p, a0, a1);
        tq1_dot_2words_blk_packed_swar(w0_1, w0_2, d01, w1_1, w1_2, d11,
                                       l, has_r2, qh, xp + 256, dp + 8, cp[8 + l],
                                       x2p + 40, a0, a1);
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        if (lane == 0) {
            const int row0 = pair * 2;
            logits[row0] = a0;
            logits[row0 + 1] = a1;
        }
    }
}

} // namespace

void launch_rmsnorm_qkv_decode(const QkvDecodeParams& p, cudaStream_t stream) {
    k_rmsnorm_qkv_gemv_tq1<<<50, 256, 0, stream>>>(p);
}

void launch_o_gemv_residual_decode(const ODecodeParams& p, cudaStream_t stream) {
    k_o_gemv_residual<<<40, 256, 0, stream>>>(p);
}

void launch_lm_head_gemv_tq1(const ActQ8* x_q8, const void* w_tq1, float* logits,
                             int n_vocab, cudaStream_t stream) {
    if (n_vocab <= 0) return;
    const int n_pairs = n_vocab >> 1;
    // 40 blocks x 8 warps = a full 4-block/SM wave on sm_61; small heads use
    // just enough blocks for one row pair per warp.
    int grid = 40;
    const int needed = (n_pairs + 7) / 8;
    if (needed < grid) grid = needed;
    if (grid < 1) grid = 1;
    k_lm_head_gemv_tq1<<<grid, 256, 0, stream>>>(
        x_q8, reinterpret_cast<const uint8_t*>(w_tq1), logits, n_vocab);
}

} // namespace maple
