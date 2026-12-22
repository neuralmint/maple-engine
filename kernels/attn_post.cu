#include "attn_post.h"

#include <cstdint>
#include <cuda_fp16.h>

// inv_freq[j] = 10000^(-2j/64), j = 0..31 (partial NeoX RoPE, 64 rotated dims).
// Keep double precision here to match the reference trigonometry closely.
__constant__ double maple_inv_freq[32] = {
    1.0,
    0.74989420933245587,
    0.56234132519034907,
    0.42169650342858223,
    0.31622776601683794,
    0.23713737056616552,
    0.17782794100389229,
    0.1333521432163324,
    0.10000000000000001,
    0.074989420933245579,
    0.056234132519034911,
    0.042169650342858224,
    0.031622776601683791,
    0.023713737056616554,
    0.017782794100389229,
    0.013335214321633241,
    0.01,
    0.0074989420933245579,
    0.005623413251903491,
    0.0042169650342858229,
    0.0031622776601683794,
    0.0023713737056616554,
    0.0017782794100389228,
    0.0013335214321633241,
    0.001,
    0.00074989420933245586,
    0.0005623413251903491,
    0.00042169650342858224,
    0.00031622776601683794,
    0.00023713737056616554,
    0.00017782794100389227,
    0.0001333521432163324,
};

namespace maple {

namespace {

// Per-head RMSNorm (width 128) followed by partial half-split NeoX RoPE on
// dims [0, rope_n_rot) when apply_rope is set. Lane l owns dims 4l..4l+3.
__device__ __forceinline__ float4 norm_rope_head(const float* __restrict__ src,
                                                 const float* __restrict__ weight,
                                                 int lane, int p,
                                                 bool apply_rope, int rope_n_rot,
                                                 const float* __restrict__ s_sin,
                                                 const float* __restrict__ s_cos,
                                                 float eps) {
    float4 v = *reinterpret_cast<const float4*>(src + 4 * lane);

    // Sum squares in exact left-to-right order (with explicit non-fused FP32
    // operations) so the per-head RMS scale matches the scalar reference and
    // Q4_0 quantization lands on the same F16 rounding boundaries.
    float ss = 0.0f;
#pragma unroll 4
    for (int l = 0; l < 32; ++l) {
        const float sx = __shfl_sync(0xffffffffu, v.x, l);
        const float sy = __shfl_sync(0xffffffffu, v.y, l);
        const float sz = __shfl_sync(0xffffffffu, v.z, l);
        const float sw = __shfl_sync(0xffffffffu, v.w, l);
        ss = __fadd_rn(ss, __fmul_rn(sx, sx));
        ss = __fadd_rn(ss, __fmul_rn(sy, sy));
        ss = __fadd_rn(ss, __fmul_rn(sz, sz));
        ss = __fadd_rn(ss, __fmul_rn(sw, sw));
    }
    const float r = __frcp_rn(sqrtf(ss / 128.0f + eps));
    const int d0 = 4 * lane;
    v.x = __fmul_rn(__fmul_rn(v.x, r), weight[d0 + 0]);
    v.y = __fmul_rn(__fmul_rn(v.y, r), weight[d0 + 1]);
    v.z = __fmul_rn(__fmul_rn(v.z, r), weight[d0 + 2]);
    v.w = __fmul_rn(__fmul_rn(v.w, r), weight[d0 + 3]);

    if (apply_rope) {
        // Full-mask shuffles: every lane must participate.
        const float px = __shfl_xor_sync(0xffffffffu, v.x, 8);
        const float py = __shfl_xor_sync(0xffffffffu, v.y, 8);
        const float pz = __shfl_xor_sync(0xffffffffu, v.z, 8);
        const float pw = __shfl_xor_sync(0xffffffffu, v.w, 8);

        if (lane < 16) {
            const int j0 = 4 * (lane & 7);
            const float sign = (lane < 8) ? -1.0f : 1.0f;
            const int n_pairs = rope_n_rot / 2;
            float own[4] = {v.x, v.y, v.z, v.w};
            const float oth[4] = {px, py, pz, pw};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int j = j0 + e;
                if (j < n_pairs) {
                    const float s = s_sin[j];
                    const float c = s_cos[j];
                    const float t0 = __fmul_rn(own[e], c);
                    const float t1 = __fmul_rn(oth[e], s);
                    own[e] = (sign < 0.0f) ? __fsub_rn(t0, t1)
                                           : __fadd_rn(t0, t1);
                }
            }
            v.x = own[0];
            v.y = own[1];
            v.z = own[2];
            v.w = own[3];
        }
        // Lanes 16..31 (dims 64..127) are unchanged.
    }
    return v;
}

// Bit-identical to llama.cpp quantize_row_q4_0_ref for one 32-value block.
// dst points at an 18-byte block_q4_0 (F16 d, then 16 packed nibble bytes).
__device__ __forceinline__ void quantize_q4_0_block(const float* __restrict__ x,
                                                    uint8_t* __restrict__ dst) {
    float amax = 0.0f;
    float maxv = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = x[j];
        const float av = fabsf(v);
        if (amax < av) { // strict: first maximum wins
            amax = av;
            maxv = v;
        }
    }

    const float d = __fmul_rn(maxv, -0.125f);
    const float id = d ? __frcp_rn(d) : 0.0f;

    // Store both F16 scale bytes as one 16-bit store. With separate byte
    // stores, ptxas for sm_61 treats the .b16 half register as numeric f16
    // when narrowing to u8 and emits F2I.U32.F16.TRUNC, zeroing the low byte.
    const uint16_t hbits = __half_as_ushort(__float2half_rn(d));
    *reinterpret_cast<uint16_t*>(dst) = hbits;

    for (int j = 0; j < 16; ++j) {
        const float x0 = __fadd_rn(__fmul_rn(x[j], id), 8.5f);
        const float x1 = __fadd_rn(__fmul_rn(x[j + 16], id), 8.5f);
        const int q0 = static_cast<int>(static_cast<int8_t>(x0));
        const int q1 = static_cast<int>(static_cast<int8_t>(x1));
        const uint8_t xi0 = static_cast<uint8_t>(q0 > 15 ? 15 : q0);
        const uint8_t xi1 = static_cast<uint8_t>(q1 > 15 ? 15 : q1);
        dst[2 + j] = static_cast<uint8_t>(xi0 | static_cast<uint8_t>(xi1 << 4));
    }
}

__global__ __launch_bounds__(256) void k_attn_post(AttnPostParams p) {
    const float* __restrict__ qkv = p.qkv;
    const float* __restrict__ q_norm = p.q_norm;
    const float* __restrict__ k_norm = p.k_norm;
    float* __restrict__ q_f32 = p.q_f32;
    void* __restrict__ k_cache = p.k_cache;
    void* __restrict__ v_cache = p.v_cache;
    const int n_tokens = p.n_tokens;
    const int p0 = p.p0;
    const bool sliding = p.sliding;
    const bool apply_rope = p.apply_rope;
    const int rope_n_rot = p.rope_n_rot;
    const float rope_theta = p.rope_theta;
    const float eps = p.eps;
    const int t = blockIdx.x;
    if (t >= n_tokens) {
        return;
    }
    const int part = blockIdx.y; // 0: Q heads 0..7, 1: Q heads 8..15, 2: K norm+quant & V quant

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = p0 + t;
    const float* qkv_row = qkv + static_cast<size_t>(t) * 3072;

    __shared__ __align__(16) float k_tmp[4][128];
    __shared__ float s_sin[32];
    __shared__ float s_cos[32];

    // Precompute the 32 RoPE sin/cos pairs once per block (in double,
    // matching the reference), instead of once per head and lane half.
    if (apply_rope && tid < 32) {
        if (p.use_rope_table) {
            s_sin[tid] = p.rope_sin[tid];
            s_cos[tid] = p.rope_cos[tid];
        } else {
            const int n_pairs = rope_n_rot / 2;
            if (tid < n_pairs) {
                const double inv = (rope_theta == 10000.0f)
                    ? maple_inv_freq[tid]
                    : pow(static_cast<double>(rope_theta),
                          -2.0 * static_cast<double>(tid) /
                              static_cast<double>(rope_n_rot));
                double sd, cd;
                sincos(static_cast<double>(pos) * inv, &sd, &cd);
                s_sin[tid] = static_cast<float>(sd);
                s_cos[tid] = static_cast<float>(cd);
            }
        }
    }
    if (apply_rope) {
        __syncthreads();
    }

    if (part < 2) {
        // Q path: one warp per head, 8 heads per block.
        const int h = part * 8 + warp;
        const float4 v = norm_rope_head(qkv_row + h * 128, q_norm, lane, pos,
                                        apply_rope, rope_n_rot, s_sin, s_cos, eps);
        *reinterpret_cast<float4*>(q_f32 + (static_cast<size_t>(t) * 16 + h) * 128 +
                                   4 * lane) = v;
        return;
    }

    // K path: warps 0..3 compute per-head RMSNorm (+ RoPE) into shared memory.
    if (warp < 4) {
        const int h = warp;
        const float4 v = norm_rope_head(qkv_row + 2048 + h * 128, k_norm, lane, pos,
                                        apply_rope, rope_n_rot, s_sin, s_cos, eps);
        *reinterpret_cast<float4*>(&k_tmp[h][4 * lane]) = v;
    }

    __syncthreads();

    const int slot = sliding ? (pos & 1023) : pos;
    const size_t slot_off = static_cast<size_t>(slot) * 288;

    // Threads 0..15: one K Q4_0 block each (head = tid/4, blk = tid%4).
    if (tid < 16) {
        const int head = tid >> 2;
        const int blk = tid & 3;
        uint8_t* dst = reinterpret_cast<uint8_t*>(k_cache) + slot_off +
                       static_cast<size_t>(head) * 72 + static_cast<size_t>(blk) * 18;
        quantize_q4_0_block(&k_tmp[head][blk * 32], dst);
    } else if (tid >= 32 && tid < 48) {
        // Threads 32..47: one V Q4_0 block each, read directly from qkv (no norm/RoPE).
        const int i = tid - 32;
        const int head = i >> 2;
        const int blk = i & 3;
        uint8_t* dst = reinterpret_cast<uint8_t*>(v_cache) + slot_off +
                       static_cast<size_t>(head) * 72 + static_cast<size_t>(blk) * 18;
        quantize_q4_0_block(qkv_row + 2560 + head * 128 + blk * 32, dst);
    }
}

// Warp-parallel bit-exact Q4_0 quantization for one 32-value block (one lane
// per value). Tie-break matches quantize_row_q4_0_ref strictly (first maximum
// wins). Scale is stored as a single 16-bit write for sm_61 safety.
__device__ __forceinline__ void quantize_q4_0_warp(float x_j, int lane,
                                                   uint8_t* __restrict__ dst) {
    const uint32_t abits = __float_as_uint(fabsf(x_j));
    uint64_t k64 = (static_cast<uint64_t>(abits) << 5) | static_cast<uint64_t>(31 - lane);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        uint32_t lo = static_cast<uint32_t>(k64);
        uint32_t hi = static_cast<uint32_t>(k64 >> 32);
        lo = __shfl_xor_sync(0xffffffffu, lo, m);
        hi = __shfl_xor_sync(0xffffffffu, hi, m);
        const uint64_t p = (static_cast<uint64_t>(hi) << 32) | lo;
        if (p > k64) k64 = p;
    }
    const int win_lane = 31 - static_cast<int>(k64 & 31u);
    const float maxv = (k64 >> 5) ? __shfl_sync(0xffffffffu, x_j, win_lane) : 0.0f;
    const float d = __fmul_rn(maxv, -0.125f);
    const float id = d ? __frcp_rn(d) : 0.0f;

    const float qf = __fadd_rn(__fmul_rn(x_j, id), 8.5f);
    const int q = static_cast<int>(static_cast<int8_t>(qf));
    const uint8_t xi = static_cast<uint8_t>(q > 15 ? 15 : q);
    const uint8_t hi_xi = static_cast<uint8_t>(
        __shfl_down_sync(0xffffffffu, static_cast<int>(xi), 16));
    if (lane == 0) {
        const uint16_t hbits = __half_as_ushort(__float2half_rn(d));
        *reinterpret_cast<uint16_t*>(dst) = hbits;
    }
    if (lane < 16) {
        dst[2 + lane] = static_cast<uint8_t>(xi | static_cast<uint8_t>(hi_xi << 4));
    }
}

// Decode-specialized variant: one token, grid 6 x 128 threads (4 warps/block):
//   blocks 0..3: 16 Q heads (4 warps each)
//   block  4:    4 K heads (norm + RoPE + warp-parallel Q4_0 quant)
//   block  5:    4 V heads (warp-parallel Q4_0 quant, no norm/RoPE)
// Zero __syncthreads() across the entire kernel; RoPE sin/cos read straight
// from constant memory; bit-exact Q/K/V output vs the scalar reference.
__global__ __launch_bounds__(128) void k_attn_post_decode(AttnPostParams p) {
    const int bid = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos = p.p0;
    const int slot = p.sliding ? (pos & 1023) : pos;
    const size_t slot_off = static_cast<size_t>(slot) * 288;

    if (bid < 4) {
        const int h = bid * 4 + warp;
        const float4 v = norm_rope_head(p.qkv + h * 128, p.q_norm, lane, pos,
                                        p.apply_rope, p.rope_n_rot,
                                        p.rope_sin, p.rope_cos, p.eps);
        *reinterpret_cast<float4*>(p.q_f32 + h * 128 + 4 * lane) = v;
        return;
    }

    if (bid == 4) {
        __shared__ __align__(16) float k_tmp[4][128];
        const int kh = warp;
        const float4 v = norm_rope_head(p.qkv + 2048 + kh * 128, p.k_norm, lane, pos,
                                        p.apply_rope, p.rope_n_rot,
                                        p.rope_sin, p.rope_cos, p.eps);
        *reinterpret_cast<float4*>(&k_tmp[kh][4 * lane]) = v;
        __syncwarp();
        uint8_t* dst = reinterpret_cast<uint8_t*>(p.k_cache) + slot_off +
                       static_cast<size_t>(kh) * 72;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            quantize_q4_0_warp(k_tmp[kh][blk * 32 + lane], lane, dst + blk * 18);
        }
        return;
    }

    const int vh = warp;
    const float* vsrc = p.qkv + 2560 + vh * 128;
    uint8_t* dst = reinterpret_cast<uint8_t*>(p.v_cache) + slot_off +
                   static_cast<size_t>(vh) * 72;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        quantize_q4_0_warp(__ldg(&vsrc[blk * 32 + lane]), lane, dst + blk * 18);
    }
}

} // namespace

void launch_attn_post(const AttnPostParams& p, cudaStream_t stream) {
    if (p.n_tokens <= 0) {
        return;
    }
    if (p.n_tokens == 1 && (p.use_rope_table || !p.apply_rope)) {
        k_attn_post_decode<<<6, 128, 0, stream>>>(p);
        return;
    }
    const dim3 grid(static_cast<unsigned>(p.n_tokens), 3);
    k_attn_post<<<grid, 256, 0, stream>>>(p);
}

} // namespace maple
