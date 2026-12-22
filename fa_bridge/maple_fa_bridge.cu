#include "fa_bridge.h"

#include "common.cuh"
#include "fattn.cuh"

#include <cstring>
#include <cuda_fp16.h>
#include <cfloat>

namespace maple {

namespace {

inline void set_tensor(ggml_tensor& t, ggml_type type, void* data,
                       const int64_t ne[4], const size_t nb[4]) {
    t.type = type;
    t.data = data;
    for (int i = 0; i < 4; ++i) {
        t.ne[i] = ne[i];
        t.nb[i] = nb[i];
    }
}

// Builds the five stack ggml_tensor descriptors read by
// ggml_cuda_flash_attn_ext / launch_fattn. No ggml_context is required.
void build_descriptors(const FaParams& p, int n_tokens, int n_kv,
                       ggml_tensor& Q, ggml_tensor& K, ggml_tensor& V,
                       ggml_tensor& M, ggml_tensor& dst) {
    Q = ggml_tensor{};
    K = ggml_tensor{};
    V = ggml_tensor{};
    M = ggml_tensor{};
    dst = ggml_tensor{};

    // Q (F32): memory [n_tokens][16][128].
    const int64_t ne_q[4] = {128, n_tokens, 16, 1};
    const size_t nb_q[4] = {4, static_cast<size_t>(16) * 128 * 4,
                            static_cast<size_t>(128) * 4,
                            static_cast<size_t>(n_tokens) * 8192};
    set_tensor(Q, GGML_TYPE_F32, const_cast<float*>(p.q), ne_q, nb_q);

    // K and V (Q4_0): memory [slot][4 heads][4 blocks * 18 B].
    const int64_t ne_kv[4] = {128, n_kv, 4, 1};
    const size_t nb_kv[4] = {18, 288, 72, static_cast<size_t>(n_kv) * 288};
    set_tensor(K, GGML_TYPE_Q4_0, const_cast<void*>(p.k_cache), ne_kv, nb_kv);
    set_tensor(V, GGML_TYPE_Q4_0, const_cast<void*>(p.v_cache), ne_kv, nb_kv);
    K.view_src = nullptr;
    V.view_src = nullptr;

    // Mask (F16 contiguous, [n_tokens][n_kv]).
    const int64_t ne_m[4] = {n_kv, n_tokens, 1, 1};
    const size_t mask_total = static_cast<size_t>(n_tokens) * n_kv * 2;
    const size_t nb_m[4] = {2, static_cast<size_t>(n_kv) * 2, mask_total, mask_total};
    set_tensor(M, GGML_TYPE_F16, const_cast<uint16_t*>(p.mask), ne_m, nb_m);

    // dst = KQV (F32): memory [n_tokens][16][128] at p.out.
    const int64_t ne_d[4] = {128, 16, n_tokens, 1};
    const size_t nb_d[4] = {4, 512, 8192, static_cast<size_t>(n_tokens) * 8192};
    set_tensor(dst, GGML_TYPE_F32, p.out, ne_d, nb_d);

    dst.op = GGML_OP_FLASH_ATTN_EXT;
    dst.src[0] = &Q;
    dst.src[1] = &K;
    dst.src[2] = &V;
    dst.src[3] = &M;
    dst.src[4] = nullptr;

    const float op[3] = {p.scale, 0.0f, 0.0f};
    std::memcpy(dst.op_params, op, sizeof(op));
    reinterpret_cast<int32_t*>(dst.op_params)[3] = GGML_PREC_F32;
}

// ---------------------------------------------------------------------------
// Decode fast path (n_tokens == 1): Split-K GQA-2 DP4A Q4_0 FlashAttention
// kernel tuned for GTX 1060 (sm_61, 10 SMs, 192 GB/s).
//
// Design:
//   - Grid: (8, split_k). Each block handles 2 Q heads sharing 1 KV head
//     (halving K/V loads, H2F scale conversions, and nibble unpacking).
//   - Block: 4 warps = 128 threads, __launch_bounds__(128, 8) -> <=64 regs,
//     0 spills, 32 warps/SM (50% occupancy).
//   - Subwarp: 8 lanes per KV slot (4 slots/warp). Each lane owns 16 dims
//     (8 low + 8 high nibbles from 8 contiguous qs bytes), so:
//       * zero duplicate qs byte loads across lanes,
//       * only 3 warp shuffles per score reduction (4, 2, 1),
//       * 4x fewer online-softmax exp2f calls and half2float conversions.
//   - Q is pre-scaled by (scale * log2(e)) and quantized to int8 (q8_0-like)
//     once per block into shared memory for hardware sm_61 __dp4a dot
//     products without __vsub4 (nibbles 0..15 fit in signed int8, bias
//     subtracted via -qsum).
//   - K/V remain Q4_0 in global memory; V is unpacked via IEEE-754 magic
//     float trick (0x4B000000 | nib) - 8388616.0f.
//   - Split partials [16][split_k][128] + (m, l) [16][split_k] live in a small
//     preallocated 520 KiB buffer owned by FaBridge::Impl, merged by a
//     16-block x 128-thread combine kernel.
// ---------------------------------------------------------------------------
constexpr int kDecodeWarps = 4;
constexpr int kDecodeThreads = kDecodeWarps * 32;
constexpr int kDecodeSlotsPerBlock = kDecodeWarps * 4; // 4 slots per warp
constexpr int kMaxDecodeSplitK = 64;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ uint32_t load_u32_2aligned_ldg(const uint8_t* ptr) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(ptr));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(ptr + 2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ int pack_q8_4(float4 v, float inv, int& sum) {
    const int i0 = __float2int_rn(v.x * inv);
    const int i1 = __float2int_rn(v.y * inv);
    const int i2 = __float2int_rn(v.z * inv);
    const int i3 = __float2int_rn(v.w * inv);
    sum += i0 + i1 + i2 + i3;
    return (i0 & 0xFF) | ((i1 & 0xFF) << 8) | ((i2 & 0xFF) << 16) | ((i3 & 0xFF) << 24);
}

__global__ __launch_bounds__(kDecodeThreads, 8)
void k_fa_decode_sub8_gqa2_dp4a(const float* __restrict__ q,
                                const uint8_t* __restrict__ k_cache,
                                const uint8_t* __restrict__ v_cache,
                                const uint16_t* __restrict__ mask,
                                float* __restrict__ partial_o,
                                float2* __restrict__ partial_ml,
                                int n_kv, int split_k, float scale_log2e) {
    const int hg = blockIdx.x;    // 0..7 (each covers 2 Q heads sharing 1 KV head)
    const int sk = blockIdx.y;    // 0..split_k-1
    const int kh = hg >> 1;       // KV head 0..3
    const int h0 = hg * 2;        // first Q head for this block
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane >> 3;    // 0..3 (4 slots/warp)
    const int l8 = lane & 7;      // 0..7
    const int b = l8 >> 1;        // Q4_0 block 0..3
    const int hf = l8 & 1;        // half 0..1 (8 contiguous bytes of qs)
    const int slot_id = warp * 4 + sub;

    const int chunk = (n_kv + split_k - 1) / split_k;
    const int s_start = sk * chunk;
    const int s_end = min(s_start + chunk, n_kv);

    __shared__ int s_q8[2][8][4];
    __shared__ float s_qd[2][8];
    __shared__ int s_qsum[2][8];

    // Quantize the 2 Q heads (16 half-blocks total) using lanes 0..15 of warp 0.
    if (warp == 0 && lane < 16) {
        const int g = lane >> 3;
        const int ll = lane & 7;
        const int bb = ll >> 1;
        const int hhf = ll & 1;
        const float* qp = q + (h0 + g) * 128 + bb * 32 + hhf * 8;
        float4 ql0 = __ldg(reinterpret_cast<const float4*>(qp + 0));
        float4 ql1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
        float4 qh0 = __ldg(reinterpret_cast<const float4*>(qp + 16));
        float4 qh1 = __ldg(reinterpret_cast<const float4*>(qp + 20));
        ql0.x *= scale_log2e; ql0.y *= scale_log2e; ql0.z *= scale_log2e; ql0.w *= scale_log2e;
        ql1.x *= scale_log2e; ql1.y *= scale_log2e; ql1.z *= scale_log2e; ql1.w *= scale_log2e;
        qh0.x *= scale_log2e; qh0.y *= scale_log2e; qh0.z *= scale_log2e; qh0.w *= scale_log2e;
        qh1.x *= scale_log2e; qh1.y *= scale_log2e; qh1.z *= scale_log2e; qh1.w *= scale_log2e;

        float amax = fmaxf(fmaxf(fabsf(ql0.x), fabsf(ql0.y)), fmaxf(fabsf(ql0.z), fabsf(ql0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ql1.x), fabsf(ql1.y)), fmaxf(fabsf(ql1.z), fabsf(ql1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qh0.x), fabsf(qh0.y)), fmaxf(fabsf(qh0.z), fabsf(qh0.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qh1.x), fabsf(qh1.y)), fmaxf(fabsf(qh1.z), fabsf(qh1.w))));
        // Reduce across both halves of the same 32-elem Q4_0 block.
        amax = fmaxf(amax, __shfl_xor_sync(0x0000ffffu, amax, 1));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_qd[g][ll] = amax * (1.0f / 127.0f);
        int sm = 0;
        s_q8[g][ll][0] = pack_q8_4(ql0, inv, sm);
        s_q8[g][ll][1] = pack_q8_4(ql1, inv, sm);
        s_q8[g][ll][2] = pack_q8_4(qh0, inv, sm);
        s_q8[g][ll][3] = pack_q8_4(qh1, inv, sm);
        s_qsum[g][ll] = sm * 8;
    }
    __syncthreads();

    float m[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.0f, 0.0f};
    float o[2][16] = {{0.0f}, {0.0f}};

    const size_t head_blk_off = static_cast<size_t>(kh) * 72 + static_cast<size_t>(b) * 18;
    const int qs_off = 2 + 8 * hf;

    for (int s = s_start + slot_id; s < s_end; s += kDecodeSlotsPerBlock) {
        if (__ldg(&mask[s]) != 0) continue;
        const size_t off = static_cast<size_t>(s) * 288 + head_blk_off;
        const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(k_cache + off)));
        const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(v_cache + off)));
        const uint32_t wk0 = load_u32_2aligned_ldg(k_cache + off + qs_off);
        const uint32_t wk1 = load_u32_2aligned_ldg(k_cache + off + qs_off + 4);
        const uint32_t wv0 = load_u32_2aligned_ldg(v_cache + off + qs_off);
        const uint32_t wv1 = load_u32_2aligned_ldg(v_cache + off + qs_off + 4);

        const int kl0 = static_cast<int>(wk0 & 0x0F0F0F0Fu);
        const int kl1 = static_cast<int>(wk1 & 0x0F0F0F0Fu);
        const int kh0 = static_cast<int>((wk0 >> 4) & 0x0F0F0F0Fu);
        const int kh1 = static_cast<int>((wk1 >> 4) & 0x0F0F0F0Fu);
        float p[2];
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int id = __dp4a(s_q8[g][l8][0], kl0, -s_qsum[g][l8]);
            id = __dp4a(s_q8[g][l8][1], kl1, id);
            id = __dp4a(s_q8[g][l8][2], kh0, id);
            id = __dp4a(s_q8[g][l8][3], kh1, id);
            p[g] = static_cast<float>(id) * (dk * s_qd[g][l8]);
        }
        #pragma unroll
        for (int off_s = 4; off_s > 0; off_s >>= 1) {
            p[0] += __shfl_xor_sync(0xffffffffu, p[0], off_s);
            p[1] += __shfl_xor_sync(0xffffffffu, p[1], off_s);
        }

        float v[16];
        v[0]  = __uint_as_float(0x4B000000u | (wv0 & 0x0Fu)) - 8388616.0f;
        v[1]  = __uint_as_float(0x4B000000u | ((wv0 >> 8) & 0x0Fu)) - 8388616.0f;
        v[2]  = __uint_as_float(0x4B000000u | ((wv0 >> 16) & 0x0Fu)) - 8388616.0f;
        v[3]  = __uint_as_float(0x4B000000u | ((wv0 >> 24) & 0x0Fu)) - 8388616.0f;
        v[4]  = __uint_as_float(0x4B000000u | (wv1 & 0x0Fu)) - 8388616.0f;
        v[5]  = __uint_as_float(0x4B000000u | ((wv1 >> 8) & 0x0Fu)) - 8388616.0f;
        v[6]  = __uint_as_float(0x4B000000u | ((wv1 >> 16) & 0x0Fu)) - 8388616.0f;
        v[7]  = __uint_as_float(0x4B000000u | ((wv1 >> 24) & 0x0Fu)) - 8388616.0f;
        v[8]  = __uint_as_float(0x4B000000u | ((wv0 >> 4) & 0x0Fu)) - 8388616.0f;
        v[9]  = __uint_as_float(0x4B000000u | ((wv0 >> 12) & 0x0Fu)) - 8388616.0f;
        v[10] = __uint_as_float(0x4B000000u | ((wv0 >> 20) & 0x0Fu)) - 8388616.0f;
        v[11] = __uint_as_float(0x4B000000u | ((wv0 >> 28) & 0x0Fu)) - 8388616.0f;
        v[12] = __uint_as_float(0x4B000000u | ((wv1 >> 4) & 0x0Fu)) - 8388616.0f;
        v[13] = __uint_as_float(0x4B000000u | ((wv1 >> 12) & 0x0Fu)) - 8388616.0f;
        v[14] = __uint_as_float(0x4B000000u | ((wv1 >> 20) & 0x0Fu)) - 8388616.0f;
        v[15] = __uint_as_float(0x4B000000u | ((wv1 >> 28) & 0x0Fu)) - 8388616.0f;

        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            float alpha, bdv;
            if (p[g] > m[g]) {
                alpha = (l[g] == 0.0f) ? 0.0f : exp2f(m[g] - p[g]);
                bdv = dv;
                l[g] = l[g] * alpha + 1.0f;
                m[g] = p[g];
            } else {
                alpha = 1.0f;
                const float beta = exp2f(p[g] - m[g]);
                bdv = beta * dv;
                l[g] += beta;
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[g][i] = o[g][i] * alpha + bdv * v[i];
            }
        }
    }

    __shared__ float s_m[kDecodeSlotsPerBlock];
    __shared__ float s_l[kDecodeSlotsPerBlock];
    __shared__ float s_sc[kDecodeSlotsPerBlock];
    __shared__ __align__(16) float s_o[kDecodeSlotsPerBlock][128];

    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int h = h0 + g;
        if (l8 == 0) {
            s_m[slot_id] = m[g];
            s_l[slot_id] = l[g];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_o[slot_id][b * 32 + hf * 8 + i] = o[g][i];
            s_o[slot_id][b * 32 + 16 + hf * 8 + i] = o[g][8 + i];
        }
        __syncthreads();
        if (warp == 0) {
            const float lw = (lane < kDecodeSlotsPerBlock) ? s_l[lane] : 0.0f;
            const float mw = (lw > 0.0f) ? s_m[lane] : -FLT_MAX;
            float mx = mw;
            #pragma unroll
            for (int off_r = 16; off_r > 0; off_r >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off_r));
            }
            mx = __shfl_sync(0xffffffffu, mx, 0);
            const float sc = (lw > 0.0f) ? exp2f(mw - mx) : 0.0f;
            if (lane < kDecodeSlotsPerBlock) {
                s_sc[lane] = sc;
            }
            float lsum = lw * sc;
            #pragma unroll
            for (int off_r = 16; off_r > 0; off_r >>= 1) {
                lsum += __shfl_xor_sync(0xffffffffu, lsum, off_r);
            }
            if (lane == 0) {
                partial_ml[h * split_k + sk] = make_float2(mx, lsum);
            }
        }
        __syncthreads();
        if (tid < 128) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kDecodeSlotsPerBlock; ++w) {
                acc += s_sc[w] * s_o[w][tid];
            }
            partial_o[(h * split_k + sk) * 128 + tid] = acc;
        }
        if (g < 1) __syncthreads();
    }
}

__global__ __launch_bounds__(128)
void k_fa_decode_combine(const float* __restrict__ partial_o,
                         const float2* __restrict__ partial_ml,
                         float* __restrict__ out,
                         int split_k) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const float2* ml_h = partial_ml + h * split_k;
    const float* o_h = partial_o + h * split_k * 128;

    float mx = -FLT_MAX;
    for (int k = 0; k < split_k; ++k) {
        const float2 v = __ldg(&ml_h[k]);
        if (v.y > 0.0f) {
            mx = fmaxf(mx, v.x);
        }
    }
    float denom = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < split_k; ++k) {
        const float2 v = __ldg(&ml_h[k]);
        if (v.y > 0.0f) {
            const float sc = exp2f(v.x - mx);
            denom += v.y * sc;
            acc += sc * __ldg(&o_h[k * 128 + d]);
        }
    }
    out[h * 128 + d] = (denom > 0.0f) ? (acc / denom) : 0.0f;
}

// Short-context single-launch path (n_kv <= 1024, covering all SWA-512 ring
// layers and short full-attention decode): 16 blocks (1 per Q head) x 16 warps
// (512 threads), zero combine launch overhead.
//   - Subwarp-16 (2 slots/warp) with each lane owning 8 dims (4 low + 4 high
//     nibbles from 4 contiguous qs bytes) -> 2x fewer K/V loads and shuffles.
//   - Warp __ballot_sync mask pre-filter skips masked slots (e.g. 512/1024 in
//     SWA-512 ring) in 1 coalesced 64 B mask load per 32 slots.
//   - 15-bit split-int8 Q packing (q = hi*128 + lo) + sm_61 __dp4a dot product
//     replaces 8 magic-float unpacks + 8 FMAs while keeping max_abs ~ 1.3e-6.
//   - PTX ex2.approx.ftz.f32 for online softmax rescaling.
constexpr int kShortWarps = 16;
constexpr int kShortThreads = kShortWarps * 32;
constexpr int kShortSlots = kShortWarps * 2;

__device__ __forceinline__ float fa_fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void pack_q15_4(float4 v, float inv,
                                           int& hi_p, int& lo_p,
                                           int& sum_hi, int& sum_lo) {
    const int q0 = __float2int_rn(v.x * inv);
    const int q1 = __float2int_rn(v.y * inv);
    const int q2 = __float2int_rn(v.z * inv);
    const int q3 = __float2int_rn(v.w * inv);
    const int h0 = (q0 + 64) >> 7, l0 = q0 - (h0 << 7);
    const int h1 = (q1 + 64) >> 7, l1 = q1 - (h1 << 7);
    const int h2 = (q2 + 64) >> 7, l2 = q2 - (h2 << 7);
    const int h3 = (q3 + 64) >> 7, l3 = q3 - (h3 << 7);
    sum_hi += h0 + h1 + h2 + h3;
    sum_lo += l0 + l1 + l2 + l3;
    hi_p = (h0 & 0xFF) | ((h1 & 0xFF) << 8) | ((h2 & 0xFF) << 16) | ((h3 & 0xFF) << 24);
    lo_p = (l0 & 0xFF) | ((l1 & 0xFF) << 8) | ((l2 & 0xFF) << 16) | ((l3 & 0xFF) << 24);
}

__global__ __launch_bounds__(kShortThreads)
void k_fa_decode_short_fp32(const float* __restrict__ q,
                            const uint8_t* __restrict__ k_cache,
                            const uint8_t* __restrict__ v_cache,
                            const uint16_t* __restrict__ mask,
                            float* __restrict__ out,
                            int n_kv, float scale_log2e) {
    const int h = blockIdx.x;
    const int kh = h >> 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane >> 4;
    const int l16 = lane & 15;
    const int b = l16 >> 2;
    const int within = l16 & 3;
    const int slot_id = warp * 2 + sub;

    __shared__ int s_qlo_h[16], s_qhi_h[16], s_qlo_l[16], s_qhi_l[16], s_qsum[16];
    __shared__ float s_qd[16];
    if (warp == 0 && lane < 16) {
        const float* qp = q + h * 128 + b * 32 + within * 4;
        float4 ql = __ldg(reinterpret_cast<const float4*>(qp));
        float4 qh = __ldg(reinterpret_cast<const float4*>(qp + 16));
        ql.x *= scale_log2e; ql.y *= scale_log2e; ql.z *= scale_log2e; ql.w *= scale_log2e;
        qh.x *= scale_log2e; qh.y *= scale_log2e; qh.z *= scale_log2e; qh.w *= scale_log2e;
        float amax = fmaxf(fmaxf(fabsf(ql.x), fabsf(ql.y)), fmaxf(fabsf(ql.z), fabsf(ql.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qh.x), fabsf(qh.y)), fmaxf(fabsf(qh.z), fabsf(qh.w))));
        amax = fmaxf(amax, __shfl_xor_sync(0x0000ffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0x0000ffffu, amax, 1));
        const float inv = (amax > 1e-30f) ? (16128.0f / amax) : 0.0f;
        int sh = 0, sl = 0, lh, ll, hh, hl;
        pack_q15_4(ql, inv, lh, ll, sh, sl);
        pack_q15_4(qh, inv, hh, hl, sh, sl);
        s_qlo_h[l16] = lh;
        s_qhi_h[l16] = hh;
        s_qlo_l[l16] = ll;
        s_qhi_l[l16] = hl;
        s_qsum[l16] = ((sh << 7) + sl) * 8;
        s_qd[l16] = (amax > 1e-30f) ? (amax * (1.0f / 16128.0f)) : 0.0f;
    }
    __syncthreads();

    const int qlo_h = s_qlo_h[l16];
    const int qhi_h = s_qhi_h[l16];
    const int qlo_l = s_qlo_l[l16];
    const int qhi_l = s_qhi_l[l16];
    const int qsum = s_qsum[l16];
    const float qd = s_qd[l16];

    float m = -FLT_MAX;
    float l = 0.0f;
    float4 olo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ohi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t head_blk_off = static_cast<size_t>(kh) * 72 + static_cast<size_t>(b) * 18;
    const int qs_off = 2 + 4 * within;

    for (int base = warp * 32; base < n_kv; base += kShortWarps * 32) {
        const int ms = base + lane;
        const bool ok = (ms < n_kv) && (__ldg(&mask[ms]) == 0);
        uint32_t vm = __ballot_sync(0xffffffffu, ok);
        while (vm) {
            const int b0 = __ffs(vm) - 1;
            const uint32_t vm1 = vm & (vm - 1);
            const bool has1 = (vm1 != 0);
            const int b1 = has1 ? (__ffs(vm1) - 1) : b0;
            vm = has1 ? (vm1 & (vm1 - 1)) : 0u;
            const bool active = (sub == 0) || has1;
            const int s = base + (sub == 0 ? b0 : b1);

            const size_t off = static_cast<size_t>(s) * 288 + head_blk_off;
            const float dk = __half2float(__ldg(reinterpret_cast<const __half*>(k_cache + off)));
            const float dv = __half2float(__ldg(reinterpret_cast<const __half*>(v_cache + off)));
            const uint32_t wk = load_u32_2aligned_ldg(k_cache + off + qs_off);
            const uint32_t wv = load_u32_2aligned_ldg(v_cache + off + qs_off);
            const int kl = static_cast<int>(wk & 0x0F0F0F0Fu);
            const int khn = static_cast<int>((wk >> 4) & 0x0F0F0F0Fu);

            int ih = __dp4a(qlo_h, kl, 0);
            ih = __dp4a(qhi_h, khn, ih);
            int il = __dp4a(qlo_l, kl, -qsum);
            il = __dp4a(qhi_l, khn, il);
            float score = static_cast<float>((ih << 7) + il) * (dk * qd);
            #pragma unroll
            for (int off_s = 8; off_s > 0; off_s >>= 1) {
                score += __shfl_xor_sync(0xffffffffu, score, off_s);
            }

            if (active) {
                const float vl0 = __uint_as_float(0x4B000000u | (wv & 0x0Fu)) - 8388616.0f;
                const float vl1 = __uint_as_float(0x4B000000u | ((wv >> 8) & 0x0Fu)) - 8388616.0f;
                const float vl2 = __uint_as_float(0x4B000000u | ((wv >> 16) & 0x0Fu)) - 8388616.0f;
                const float vl3 = __uint_as_float(0x4B000000u | ((wv >> 24) & 0x0Fu)) - 8388616.0f;
                const float vh0 = __uint_as_float(0x4B000000u | ((wv >> 4) & 0x0Fu)) - 8388616.0f;
                const float vh1 = __uint_as_float(0x4B000000u | ((wv >> 12) & 0x0Fu)) - 8388616.0f;
                const float vh2 = __uint_as_float(0x4B000000u | ((wv >> 20) & 0x0Fu)) - 8388616.0f;
                const float vh3 = __uint_as_float(0x4B000000u | ((wv >> 28) & 0x0Fu)) - 8388616.0f;
                if (score > m) {
                    const float alpha = (l == 0.0f) ? 0.0f : fa_fast_exp2(m - score);
                    l = l * alpha + 1.0f;
                    olo.x = olo.x * alpha + dv * vl0;
                    olo.y = olo.y * alpha + dv * vl1;
                    olo.z = olo.z * alpha + dv * vl2;
                    olo.w = olo.w * alpha + dv * vl3;
                    ohi.x = ohi.x * alpha + dv * vh0;
                    ohi.y = ohi.y * alpha + dv * vh1;
                    ohi.z = ohi.z * alpha + dv * vh2;
                    ohi.w = ohi.w * alpha + dv * vh3;
                    m = score;
                } else {
                    const float beta = fa_fast_exp2(score - m);
                    l += beta;
                    const float bdv = beta * dv;
                    olo.x += bdv * vl0;
                    olo.y += bdv * vl1;
                    olo.z += bdv * vl2;
                    olo.w += bdv * vl3;
                    ohi.x += bdv * vh0;
                    ohi.y += bdv * vh1;
                    ohi.z += bdv * vh2;
                    ohi.w += bdv * vh3;
                }
            }
        }
    }

    __shared__ float s_m[kShortSlots];
    __shared__ float s_l[kShortSlots];
    __shared__ float s_w[kShortSlots];
    __shared__ __align__(16) float s_o[kShortSlots][128];

    if (l16 == 0) {
        s_m[slot_id] = m;
        s_l[slot_id] = l;
    }
    *reinterpret_cast<float4*>(&s_o[slot_id][b * 32 + within * 4]) = olo;
    *reinterpret_cast<float4*>(&s_o[slot_id][b * 32 + 16 + within * 4]) = ohi;
    __syncthreads();

    if (warp == 0) {
        const float lw = s_l[lane];
        const float mw = (lw > 0.0f) ? s_m[lane] : -FLT_MAX;
        float mx = mw;
        #pragma unroll
        for (int off_r = 16; off_r > 0; off_r >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off_r));
        }
        mx = __shfl_sync(0xffffffffu, mx, 0);
        const float ew = (lw > 0.0f) ? exp2f(mw - mx) : 0.0f;
        float den = lw * ew;
        #pragma unroll
        for (int off_r = 16; off_r > 0; off_r >>= 1) {
            den += __shfl_xor_sync(0xffffffffu, den, off_r);
        }
        den = __shfl_sync(0xffffffffu, den, 0);
        s_w[lane] = (den > 0.0f) ? (ew / den) : 0.0f;
    }
    __syncthreads();

    if (tid < 32) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < kShortSlots; ++w) {
            const float sw = s_w[w];
            const float4 ov = *reinterpret_cast<const float4*>(&s_o[w][4 * lane]);
            acc.x += sw * ov.x;
            acc.y += sw * ov.y;
            acc.z += sw * ov.z;
            acc.w += sw * ov.w;
        }
        *reinterpret_cast<float4*>(out + h * 128 + 4 * lane) = acc;
    }
}

inline int choose_decode_split_k(int n_kv) {
    if (n_kv <= 512) return 4;
    if (n_kv <= 2048) return 8;
    if (n_kv <= 16384) return 16;
    if (n_kv <= 32768) return 32;
    return kMaxDecodeSplitK;
}

inline void set_err(std::string* err, const char* msg) {
    if (err != nullptr) {
        *err = msg;
    }
}

} // namespace

struct FaBridge::Impl {
    ggml_backend_cuda_context ctx{0};
    cudaStream_t stream = nullptr;
    float* partial_o = nullptr;
    float2* partial_ml = nullptr;
    bool initialized = false;
    bool shut_down = false;
    bool fa_supported = false;

    ~Impl() {
        shutdown();
    }

    void shutdown() {
        if (shut_down) {
            return;
        }
        shut_down = true;
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
        if (partial_o != nullptr) {
            (void)cudaFree(partial_o);
            partial_o = nullptr;
        }
        if (partial_ml != nullptr) {
            (void)cudaFree(partial_ml);
            partial_ml = nullptr;
        }
        ctx.pools[0][0].reset();
        ctx.streams[0][0] = nullptr;
        initialized = false;
    }
};

FaBridge::FaBridge() : impl_(new Impl()) {}

FaBridge::~FaBridge() {
    if (impl_ != nullptr) {
        impl_->shutdown();
        delete impl_;
        impl_ = nullptr;
    }
}

FaBridge* FaBridge::create(cudaStream_t stream, std::string* err) {
    if (stream == nullptr) {
        set_err(err, "FaBridge::create: null CUDA stream");
        return nullptr;
    }

    FaBridge* bridge = new FaBridge();
    Impl* impl = bridge->impl_;
    impl->stream = stream;
    impl->ctx.device = 0;
    impl->ctx.curr_stream_no = 0;
    impl->ctx.streams[0][0] = stream;
    impl->initialized = true;
    impl->shut_down = false;

    const size_t part_o_bytes = static_cast<size_t>(16) * kMaxDecodeSplitK * 128 * sizeof(float);
    const size_t part_ml_bytes = static_cast<size_t>(16) * kMaxDecodeSplitK * sizeof(float2);
    cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(&impl->partial_o), part_o_bytes);
    if (ce == cudaSuccess) {
        ce = cudaMalloc(reinterpret_cast<void**>(&impl->partial_ml), part_ml_bytes);
    }
    if (ce != cudaSuccess) {
        if (err != nullptr) {
            *err = std::string("FaBridge::create: split-K buffer alloc failed: ") +
                   cudaGetErrorString(ce);
        }
        delete bridge;
        return nullptr;
    }

    // Warm up ggml_cuda_info() (static device info) via the support probe.
    impl->fa_supported = bridge->supported();
    return bridge;
}

bool FaBridge::supported() const {
    if (impl_ == nullptr || !impl_->initialized) {
        return false;
    }

    FaParams probe{};
    probe.n_tokens = 1;
    probe.n_kv = 256;
    probe.scale = 0.08838834764831845f;

    ggml_tensor Q{}, K{}, V{}, M{}, dst{};
    build_descriptors(probe, probe.n_tokens, probe.n_kv, Q, K, V, M, dst);
    return ggml_cuda_flash_attn_ext_supported(0, &dst);
}

FaLaunchInfo FaBridge::plan(int n_tokens, int n_kv) const {
    FaLaunchInfo info;
    if (n_tokens <= 0 || n_kv <= 0) {
        return info;
    }

    const bool tile = n_tokens >= 3;
    info.kernel_kind = tile ? 1 : 0;
    info.used_f16_scratch = tile;

    // Same arithmetic as ggml_cuda_flash_attn_ext_get_f16_extra_data:
    // KQV bytes, then (tile only) pad128 + F16 K + pad128 + F16 V.
    size_t end = static_cast<size_t>(n_tokens) * 16 * 128 * sizeof(float);
    if (tile) {
        end = GGML_PAD(end, 128);
        end += static_cast<size_t>(n_kv) * 4 * 128 * sizeof(uint16_t);
        end = GGML_PAD(end, 128);
        end += static_cast<size_t>(n_kv) * 4 * 128 * sizeof(uint16_t);
    }
    info.required_region_bytes = end;
    return info;
}

bool FaBridge::run(const FaParams& p, std::string* err) {
    if (impl_ == nullptr || !impl_->initialized || impl_->shut_down) {
        set_err(err, "FaBridge::run: bridge is not initialized or has been shut down");
        return false;
    }
    if (p.n_tokens < 1 || p.n_tokens > 512) {
        set_err(err, "FaBridge::run: n_tokens must be in [1, 512]");
        return false;
    }
    if (p.n_kv <= 0 || (p.n_kv % 256) != 0) {
        set_err(err, "FaBridge::run: n_kv must be a positive multiple of 256");
        return false;
    }
    if (p.q == nullptr || p.k_cache == nullptr || p.v_cache == nullptr ||
        p.mask == nullptr || p.out == nullptr) {
        set_err(err, "FaBridge::run: null tensor pointer");
        return false;
    }

    // Validate contiguous fa_region bounds: KQV output at offset 0, then
    // (for tile) pad128 + F16 K + pad128 + F16 V, as upstream derives.
    const size_t kqv_bytes = static_cast<size_t>(p.n_tokens) * 16 * 128 * sizeof(float);
    size_t end = kqv_bytes;
    if (p.n_tokens > 2) {
        end = GGML_PAD(end, 128);
        end += static_cast<size_t>(p.n_kv) * 4 * 128 * sizeof(uint16_t);
        end = GGML_PAD(end, 128);
        end += static_cast<size_t>(p.n_kv) * 4 * 128 * sizeof(uint16_t);
    }
    if (end > p.fa_region_bytes) {
        set_err(err, "FaBridge::run: fa_region too small for output + F16 K/V scratch");
        return false;
    }

    if (p.n_tokens == 1) {
        const float scale_log2e = p.scale * kLog2e;
        if (p.n_kv <= 1024) {
            k_fa_decode_short_fp32<<<16, kShortThreads, 0, impl_->stream>>>(
                p.q,
                static_cast<const uint8_t*>(p.k_cache),
                static_cast<const uint8_t*>(p.v_cache),
                p.mask,
                p.out,
                p.n_kv,
                scale_log2e);
        } else {
            const int split_k = choose_decode_split_k(p.n_kv);
            k_fa_decode_sub8_gqa2_dp4a<<<dim3(8, split_k), kDecodeThreads, 0, impl_->stream>>>(
                p.q,
                static_cast<const uint8_t*>(p.k_cache),
                static_cast<const uint8_t*>(p.v_cache),
                p.mask,
                impl_->partial_o,
                impl_->partial_ml,
                p.n_kv,
                split_k,
                scale_log2e);
            k_fa_decode_combine<<<16, 128, 0, impl_->stream>>>(
                impl_->partial_o,
                impl_->partial_ml,
                p.out,
                split_k);
        }
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            if (err != nullptr) {
                *err = std::string("FaBridge::run: CUDA error: ") + cudaGetErrorString(ce);
            }
            return false;
        }
        return true;
    }

    ggml_tensor Q{}, K{}, V{}, M{}, dst{};
    build_descriptors(p, p.n_tokens, p.n_kv, Q, K, V, M, dst);

    if (!impl_->fa_supported) {
        set_err(err, "FaBridge::run: FlashAttention kernel unsupported for Q4_0/Q4_0 D=128");
        return false;
    }

    ggml_cuda_flash_attn_ext(impl_->ctx, &dst);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        if (err != nullptr) {
            *err = std::string("FaBridge::run: CUDA error: ") + cudaGetErrorString(e);
        }
        return false;
    }
    return true;
}

void FaBridge::shutdown() {
    if (impl_ != nullptr) {
        impl_->shutdown();
    }
}

} // namespace maple
