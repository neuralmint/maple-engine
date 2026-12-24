#include "common.cuh"
#include "router.h"

#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>

namespace maple {
namespace {

using maple::dev::warp_sum;
using maple::dev::quantize_group_to_actq8;

constexpr int kHidden = 2048;
constexpr int kExperts = kMoeNumExperts;
constexpr int kTopK = kMoeTopK;

// ---------------------------------------------------------------------------
// Decode fused router: RMSNorm + router GEMV + softmax/top8/renorm + x_q8
// 16 blocks x 256 threads (128 warps): each warp computes two interleaved
// router rows (row0 = bid*8+warp, row1 = row0+128), sharing sx shared-memory
// loads across both rows with zero wasted warps and 2.5x fewer redundant
// RMSNorms/atomicAdds than 40 blocks. Blocks 0..7 quantize the 64 ActQ8
// groups (1 warp/group, zero duplicate writes). Logits bypass L1 via __stcg.
// ---------------------------------------------------------------------------
constexpr int kRouterDecodeGrid = 16;

// ---------------------------------------------------------------------------
// Top-8 selection helpers: 64-bit sortable keys pack (ordered float bits, id),
// so a warp/block bitonic network is bit-exact with the sequential selection
// (descending value, smaller id wins ties, -0.0 canonicalized to +0.0).
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint64_t router_shfl_xor64(uint64_t v, int mask) {
    uint32_t lo = static_cast<uint32_t>(v), hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor_sync(0xffffffffu, lo, mask);
    hi = __shfl_xor_sync(0xffffffffu, hi, mask);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ uint64_t router_shfl64(uint64_t v, int src) {
    uint32_t lo = static_cast<uint32_t>(v), hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_sync(0xffffffffu, lo, src);
    hi = __shfl_sync(0xffffffffu, hi, src);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ uint64_t router_make_key(float v, int id) {
    uint32_t bits = __float_as_uint(v);
    if (bits == 0x80000000u) bits = 0u;
    const uint32_t ok = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return (static_cast<uint64_t>(ok) << 8) | static_cast<uint64_t>(255 - id);
}

__device__ __forceinline__ float router_key_val(uint64_t key) {
    const uint32_t ok = static_cast<uint32_t>(key >> 8);
    const uint32_t bits = (ok & 0x80000000u) ? (ok ^ 0x80000000u) : ~ok;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int router_key_id(uint64_t key) {
    return 255 - static_cast<int>(key & 0xFFu);
}

__device__ __forceinline__ void router_sort32_desc(uint64_t& key, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t p = router_shfl_xor64(key, j);
            const bool desc = ((lane & k) == 0);
            if ((lane & j) == 0) {
                key = desc ? (key > p ? key : p) : (key < p ? key : p);
            } else {
                key = desc ? (key < p ? key : p) : (key > p ? key : p);
            }
        }
    }
}

__device__ __forceinline__ void router_merge16_desc(uint64_t& key, int lane) {
    #pragma unroll
    for (int j = 8; j > 0; j >>= 1) {
        const uint64_t p = router_shfl_xor64(key, j);
        key = ((lane & j) == 0) ? (key > p ? key : p) : (key < p ? key : p);
    }
}

template <bool F16_WEIGHTS>
__global__ __launch_bounds__(256)
void k_router_fused_decode(RouterDecodeParams p, int top_k) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x;

    __shared__ __align__(16) float sx[kHidden];
    __shared__ float warp_scratch[8];
    __shared__ int s_old;
    __shared__ uint64_t s_top[96];
    __shared__ uint64_t s_red[8];
    __shared__ uint64_t s_best;
    __shared__ uint64_t s_sel[kMoeMaxTopK];

    // ---- RMSNorm(hidden, ffn_norm) -> sx[2048] ----
    const float4 h0 = __ldg(reinterpret_cast<const float4*>(p.hidden + tid * 8));
    const float4 h1 = __ldg(reinterpret_cast<const float4*>(p.hidden + tid * 8 + 4));
    float ss = h0.x * h0.x + h0.y * h0.y + h0.z * h0.z + h0.w * h0.w;
    ss += h1.x * h1.x + h1.y * h1.y + h1.z * h1.z + h1.w * h1.w;
    ss = warp_sum(ss);
    if (lane == 0) warp_scratch[warp] = ss;
    __syncthreads();
    // Every thread reduces the 8 warp sums and computes inv_rms (saves a sync).
    float total = warp_scratch[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) total += warp_scratch[i];
    const float inv_rms = rsqrtf(total * (1.0f / (float)kHidden) + 1e-6f);
    const float4 n0 = __ldg(reinterpret_cast<const float4*>(p.ffn_norm + tid * 8));
    const float4 n1 = __ldg(reinterpret_cast<const float4*>(p.ffn_norm + tid * 8 + 4));
    float4 o0, o1;
    o0.x = h0.x * inv_rms * n0.x;
    o0.y = h0.y * inv_rms * n0.y;
    o0.z = h0.z * inv_rms * n0.z;
    o0.w = h0.w * inv_rms * n0.w;
    o1.x = h1.x * inv_rms * n1.x;
    o1.y = h1.y * inv_rms * n1.y;
    o1.z = h1.z * inv_rms * n1.z;
    o1.w = h1.w * inv_rms * n1.w;
    *reinterpret_cast<float4*>(sx + tid * 8) = o0;
    *reinterpret_cast<float4*>(sx + tid * 8 + 4) = o1;
    __syncthreads();

    // Blocks 0..7 quantize all 64 ActQ8 groups (1 warp per group, zero duplicates).
    if (bid < 8) {
        const int g = bid * 8 + warp;
        quantize_group_to_actq8(sx[g * 32 + lane], &p.x_q8_out[g]);
    }

    // ---- Router GEMV: two interleaved rows per warp sharing sx loads ----
    const int row0 = bid * 8 + warp;
    const int row1 = row0 + 128;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if constexpr (!F16_WEIGHTS) {
        const float4* w0 = reinterpret_cast<const float4*>(static_cast<const float*>(p.router_w) + (size_t)row0 * kHidden);
        const float4* w1 = reinterpret_cast<const float4*>(static_cast<const float*>(p.router_w) + (size_t)row1 * kHidden);
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const float4 a = __ldg(w0 + it * 32 + lane);
            const float4 b = __ldg(w1 + it * 32 + lane);
            const float4 xv = *reinterpret_cast<const float4*>(sx + it * 128 + lane * 4);
            acc0 = fmaf(a.x, xv.x, fmaf(a.y, xv.y, fmaf(a.z, xv.z, fmaf(a.w, xv.w, acc0))));
            acc1 = fmaf(b.x, xv.x, fmaf(b.y, xv.y, fmaf(b.z, xv.z, fmaf(b.w, xv.w, acc1))));
        }
    } else {
        const uint4* w0 = reinterpret_cast<const uint4*>(static_cast<const __half*>(p.router_w) + (size_t)row0 * kHidden);
        const uint4* w1 = reinterpret_cast<const uint4*>(static_cast<const __half*>(p.router_w) + (size_t)row1 * kHidden);
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const uint4 a = __ldg(w0 + it * 32 + lane);
            const uint4 b = __ldg(w1 + it * 32 + lane);
            const int k = it * 256 + lane * 8;
            const float4 x0 = *reinterpret_cast<const float4*>(sx + k);
            const float4 x1 = *reinterpret_cast<const float4*>(sx + k + 4);
            {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
                const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&a.z));
                const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&a.w));
                acc0 = fmaf(f01.x, x0.x, fmaf(f01.y, x0.y, fmaf(f23.x, x0.z, fmaf(f23.y, x0.w,
                       fmaf(f45.x, x1.x, fmaf(f45.y, x1.y, fmaf(f67.x, x1.z, fmaf(f67.y, x1.w, acc0))))))));
            }
            {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&b.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
                const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&b.z));
                const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&b.w));
                acc1 = fmaf(f01.x, x0.x, fmaf(f01.y, x0.y, fmaf(f23.x, x0.z, fmaf(f23.y, x0.w,
                       fmaf(f45.x, x1.x, fmaf(f45.y, x1.y, fmaf(f67.x, x1.z, fmaf(f67.y, x1.w, acc1))))))));
            }
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        __stcg(p.meta->router_logits + row0, acc0);
        __stcg(p.meta->router_logits + row1, acc1);
    }

    // ---- Last-block completion protocol ----
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_old = atomicAdd(&p.meta->router_counter, 1);
    }
    __syncthreads();
    if (s_old != static_cast<int>(gridDim.x) - 1) return;

    // ---- Last block: top-k selection + softmax + renormalize ----
    if (top_k == kTopK) {
        // Fast path: block-wide bitonic top-8. Each of the 8 warps sorts 32
        // logits (descending), then warps 0..3 merge pairs of top-8 lists and
        // warp 0 merges the final four lists.
        uint64_t key = router_make_key(__ldcg(p.meta->router_logits + tid), tid);
        router_sort32_desc(key, lane);
        if (lane < 8) s_top[warp * 8 + lane] = key;
        __syncthreads();
        if (warp < 4) {
            const int list = (lane < 16) ? (lane >> 3) : 0;
            const int pos = lane & 7;
            const int src = (list == 1) ? (7 - pos) : pos;
            key = s_top[(warp * 2 + list) * 8 + src];
            router_merge16_desc(key, lane);
            if (lane < 8) s_top[64 + warp * 8 + lane] = key;
        }
        __syncthreads();
        if (warp == 0) {
            const int list = lane >> 3;
            const int pos = lane & 7;
            const int src = (list & 1) ? (7 - pos) : pos;
            key = s_top[64 + list * 8 + src];
            router_merge16_desc(key, lane);
            const uint64_t other = router_shfl64(key, 31 - lane);
            if (lane >= 8 && lane < 16) key = other;
            router_merge16_desc(key, lane);
            const float val = router_key_val(key);
            const float mx = __shfl_sync(0xffffffffu, val, 0);
            const float e = (lane < kTopK) ? expf(val - mx) : 0.0f;
            float sum_e = e;
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 4);
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 2);
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 1);
            const float denom = sum_e + 1e-20f;
            if (lane < kTopK) {
                p.meta->top8_ids[lane] = router_key_id(key);
                p.meta->top8_w[lane] = e / denom;
            }
            if (lane == 0) p.meta->router_counter = 0;
        }
    } else {
        // Parallel top_k != 8 path: all 256 threads own one packed key and
        // run top_k block-wide argmax passes (ties lower id first). Selected
        // weights are softmax-normalized over the top_k only; the 256-way
        // softmax denominator cancels in that renormalization.
        uint64_t key = router_make_key(__ldcg(p.meta->router_logits + tid), tid);
        for (int r = 0; r < top_k; ++r) {
            uint64_t bk = key;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t o = router_shfl_xor64(bk, off);
                if (o > bk) bk = o;
            }
            if (lane == 0) s_red[warp] = bk;
            __syncthreads();
            if (warp == 0) {
                uint64_t b = (lane < 8) ? s_red[lane] : 0;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const uint64_t o = router_shfl_xor64(b, off);
                    if (o > b) b = o;
                }
                if (lane == 0) s_best = b;
            }
            __syncthreads();
            const uint64_t best = s_best;
            if (key == best) {
                s_sel[r] = best;
                key = 0;
            }
        }
        __syncthreads();
        if (warp == 0) {
            const float mx = __shfl_sync(0xffffffffu,
                (lane == 0) ? router_key_val(s_sel[0]) : 0.0f, 0);
            const float e = (lane < top_k) ? expf(router_key_val(s_sel[lane]) - mx) : 0.0f;
            float sum_e = e;
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 8);
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 4);
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 2);
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, 1);
            const float denom = sum_e + 1e-20f;
            if (lane < top_k) {
                p.meta->top8_ids[lane] = router_key_id(s_sel[lane]);
                p.meta->top8_w[lane] = e / denom;
            }
            if (lane == 0) p.meta->router_counter = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill router GEMM: logits[T][256] = x_norm[T][2048] * router_w^T
// ---------------------------------------------------------------------------
template <bool F16_WEIGHTS>
__global__ __launch_bounds__(256)
void k_router_gemm_prefill(const float* __restrict__ x_norm,
                           const void* __restrict__ router_w,
                           float* __restrict__ logits_out,
                           int n_tokens) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int seg_lane = lane & 7;
    const int t0 = blockIdx.x * 8;
    const int row_base = blockIdx.y * 32;
    const int r = warp * 4 + (lane >> 3); // row in tile 0..31

    __shared__ __align__(16) float s_w[32 * 128];
    __shared__ __align__(16) float s_x[8 * 128];

    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

    for (int chunk = 0; chunk < 16; ++chunk) {
        const int k0 = chunk * 128;

        // Stage 32 weight rows x 128 values into s_w as float.
        if constexpr (!F16_WEIGHTS) {
            const float* base = static_cast<const float*>(router_w);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = tid + it * 256; // 0..1023 float4 chunks
                const int row = j >> 5;       // 32 float4 per row
                const int col4 = (j & 31) * 4;
                const int grow = row_base + row;
                const float4 v = *reinterpret_cast<const float4*>(base + (size_t)grow * kHidden + k0 + col4);
                *reinterpret_cast<float4*>(s_w + row * 128 + col4) = v;
            }
        } else {
            const __half* base = static_cast<const __half*>(router_w);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int j = tid + it * 256; // 0..511 chunks of 8 halfs
                const int row = j >> 4;       // 16 chunks per row
                const int col8 = (j & 15) * 8;
                const int grow = row_base + row;
                const uint4 raw = *reinterpret_cast<const uint4*>(base + (size_t)grow * kHidden + k0 + col8);
                const __half2 h01 = *reinterpret_cast<const __half2*>(&raw.x);
                const __half2 h23 = *reinterpret_cast<const __half2*>(&raw.y);
                const __half2 h45 = *reinterpret_cast<const __half2*>(&raw.z);
                const __half2 h67 = *reinterpret_cast<const __half2*>(&raw.w);
                const float2 f01 = __half22float2(h01);
                const float2 f23 = __half22float2(h23);
                const float2 f45 = __half22float2(h45);
                const float2 f67 = __half22float2(h67);
                float4 v0, v1;
                v0.x = f01.x; v0.y = f01.y; v0.z = f23.x; v0.w = f23.y;
                v1.x = f45.x; v1.y = f45.y; v1.z = f67.x; v1.w = f67.y;
                *reinterpret_cast<float4*>(s_w + row * 128 + col8) = v0;
                *reinterpret_cast<float4*>(s_w + row * 128 + col8 + 4) = v1;
            }
        }

        // Stage 8 tokens x 128 activation floats.
        {
            const int j = tid; // 256 float4 chunks = 8 tokens * 32
            const int tok = j >> 5;
            const int col4 = (j & 31) * 4;
            const int gt = t0 + tok;
            float4 v;
            if (gt < n_tokens) {
                v = *reinterpret_cast<const float4*>(x_norm + (size_t)gt * kHidden + k0 + col4);
            } else {
                v.x = v.y = v.z = v.w = 0.0f;
            }
            *reinterpret_cast<float4*>(s_x + tok * 128 + col4) = v;
        }
        __syncthreads();

        // Compute: each lane owns 4 float4 columns (strided by 32) of its row.
        const float* wrow = s_w + r * 128;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col = seg_lane * 4 + c * 32;
            const float4 wv = *reinterpret_cast<const float4*>(wrow + col);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(s_x + t * 128 + col);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], off);
        }
    }
    if (seg_lane == 0) {
        const int grow = row_base + r;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int gt = t0 + t;
            if (gt < n_tokens) {
                logits_out[(size_t)gt * kExperts + grow] = acc[t];
            }
        }
    }
}

} // namespace

void launch_router_fused_decode(const RouterDecodeParams& p, cudaStream_t stream, int top_k) {
    if (top_k < 1 || top_k > kMoeMaxTopK) top_k = kMoeTopK;
    if (p.format == RouterFormat::F16_F32Accum) {
        k_router_fused_decode<true><<<kRouterDecodeGrid, 256, 0, stream>>>(p, top_k);
    } else {
        k_router_fused_decode<false><<<kRouterDecodeGrid, 256, 0, stream>>>(p, top_k);
    }
}

void launch_router_gemm_prefill(const float* x_norm, int n_tokens,
                                const void* router_w, RouterFormat format,
                                float* logits_out, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    const dim3 grid((n_tokens + 7) / 8, 8);
    if (format == RouterFormat::F16_F32Accum) {
        k_router_gemm_prefill<true><<<grid, 256, 0, stream>>>(x_norm, router_w, logits_out, n_tokens);
    } else {
        k_router_gemm_prefill<false><<<grid, 256, 0, stream>>>(x_norm, router_w, logits_out, n_tokens);
    }
}

} // namespace maple
