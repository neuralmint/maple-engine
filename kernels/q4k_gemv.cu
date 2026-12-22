#include "q4k.h"
#include "common.cuh"

namespace maple {
namespace {

using namespace maple::dev;

// Q4_K LM-head GEMV: 32 output rows per block, 256 threads = 8 warps,
// 4 rows/warp, 8 lanes/row. Direct coalesced __ldg weight reads (no weight
// shared-memory staging) and compact ActQ8 in smem (2.5 KB -> 6 blocks/SM,
// 75% occupancy, 40 regs/thread, 0 spills on sm_61).
__global__ void __launch_bounds__(256, 6) k_lm_head_gemv_q4k(
    const ActQ8* __restrict__ x_q8,
    const uint8_t* __restrict__ lm_head,
    float* __restrict__ logits,
    int n_vocab) {
    __shared__ alignas(16) int8_t sx[2048];
    __shared__ alignas(16) float sd[64];
    __shared__ alignas(16) int32_t ssum[64];

    const int tid = threadIdx.x;
    for (int g = tid; g < 64; g += 256) {
        const uint2* sp = reinterpret_cast<const uint2*>(x_q8 + g);
        const uint2 v0 = __ldg(sp + 0);
        const uint2 v1 = __ldg(sp + 1);
        const uint2 v2 = __ldg(sp + 2);
        const uint2 v3 = __ldg(sp + 3);
        const uint2 v4 = __ldg(sp + 4);
        int8_t* dst = sx + g * 32;
        *reinterpret_cast<uint2*>(dst + 0)  = v1;
        *reinterpret_cast<uint2*>(dst + 8)  = v2;
        *reinterpret_cast<uint2*>(dst + 16) = v3;
        *reinterpret_cast<uint2*>(dst + 24) = v4;
        sd[g] = __uint_as_float(v0.x);
        ssum[g] = static_cast<int32_t>(v0.y);
    }
    __syncthreads();

    const int r = tid >> 3;
    const int l = tid & 7;
    const int row = blockIdx.x * 32 + r;
    if (row >= n_vocab) return;

    const int c = l >> 1;
    const int h = l & 1;
    const int shift = (l & 3) * 8;
    const uint8_t* rowbase = lm_head + (size_t)row * 1152;
    float acc = 0.0f;

    #pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        const uint8_t* blk = rowbase + sb * 144;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        const uint4* qp = reinterpret_cast<const uint4*>(blk + 16 + 32 * c);
        const uint4 q0 = __ldg(qp + 0);
        const uint4 q1 = __ldg(qp + 1);

        const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
        const uint32_t sc_w = (l < 4)
            ? (s0 & 0x3F3F3F3Fu)
            : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u));
        const uint32_t m_w = (l < 4)
            ? (s1 & 0x3F3F3F3Fu)
            : (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u));
        const int sc = static_cast<int>((sc_w >> shift) & 0xFFu);
        const int m  = static_cast<int>((m_w  >> shift) & 0xFFu);

        const int g = sb * 8 + l;
        const int* ax = reinterpret_cast<const int*>(sx + g * 32);
        int p = 0;
        if (h == 0) {
            p = __dp4a(static_cast<int>(q0.x & 0x0F0F0F0Fu), ax[0], p);
            p = __dp4a(static_cast<int>(q0.y & 0x0F0F0F0Fu), ax[1], p);
            p = __dp4a(static_cast<int>(q0.z & 0x0F0F0F0Fu), ax[2], p);
            p = __dp4a(static_cast<int>(q0.w & 0x0F0F0F0Fu), ax[3], p);
            p = __dp4a(static_cast<int>(q1.x & 0x0F0F0F0Fu), ax[4], p);
            p = __dp4a(static_cast<int>(q1.y & 0x0F0F0F0Fu), ax[5], p);
            p = __dp4a(static_cast<int>(q1.z & 0x0F0F0F0Fu), ax[6], p);
            p = __dp4a(static_cast<int>(q1.w & 0x0F0F0F0Fu), ax[7], p);
        } else {
            p = __dp4a(static_cast<int>((q0.x >> 4) & 0x0F0F0F0Fu), ax[0], p);
            p = __dp4a(static_cast<int>((q0.y >> 4) & 0x0F0F0F0Fu), ax[1], p);
            p = __dp4a(static_cast<int>((q0.z >> 4) & 0x0F0F0F0Fu), ax[2], p);
            p = __dp4a(static_cast<int>((q0.w >> 4) & 0x0F0F0F0Fu), ax[3], p);
            p = __dp4a(static_cast<int>((q1.x >> 4) & 0x0F0F0F0Fu), ax[4], p);
            p = __dp4a(static_cast<int>((q1.y >> 4) & 0x0F0F0F0Fu), ax[5], p);
            p = __dp4a(static_cast<int>((q1.z >> 4) & 0x0F0F0F0Fu), ax[6], p);
            p = __dp4a(static_cast<int>((q1.w >> 4) & 0x0F0F0F0Fu), ax[7], p);
        }
        const float ad = sd[g];
        acc += (dd.x * static_cast<float>(sc) * ad) * static_cast<float>(p)
             - (dd.y * static_cast<float>(m) * ad) * static_cast<float>(ssum[g]);
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    if (l == 0) logits[row] = acc;
}

} // namespace

void launch_lm_head_gemv_q4k(const ActQ8* x_q8, const void* lm_head, float* logits,
                             int n_vocab, cudaStream_t stream) {
    if (n_vocab <= 0) return;
    const int grid = (n_vocab + 31) / 32;
    k_lm_head_gemv_q4k<<<grid, 256, 0, stream>>>(
        x_q8, reinterpret_cast<const uint8_t*>(lm_head), logits, n_vocab);
}

} // namespace maple
