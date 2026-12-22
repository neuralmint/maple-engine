#include "norm.h"
#include "common.cuh"

namespace maple {
namespace {

using namespace maple::dev;

__device__ __forceinline__ void quantize8_group(const float v[8], int u, ActQ8* dst) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float d = amax / 127.0f;
    int q[8];
    int psum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = (d > 0.0f) ? __float2int_rn(v[i] / d) : 0;
        q[i] = max(-127, min(127, q[i]));
        psum += q[i];
    }
    int sum = psum;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int w0 = (q[0] & 0xFF) | ((q[1] & 0xFF) << 8) | ((q[2] & 0xFF) << 16) | ((q[3] & 0xFF) << 24);
    const int w1 = (q[4] & 0xFF) | ((q[5] & 0xFF) << 8) | ((q[6] & 0xFF) << 16) | ((q[7] & 0xFF) << 24);
    *reinterpret_cast<int2*>(dst->x + 8 * u) = make_int2(w0, w1);
    if (u == 0) {
        dst->d = d;
        dst->sum = sum;
    }
}

// One 256-thread block handles one token row of 2048 values.
__device__ __forceinline__ void rmsnorm_quant_row_256(const float* x, const float* w,
                                                      float* x_norm, ActQ8* out_q8,
                                                      float* sred) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const float4 a = *reinterpret_cast<const float4*>(x + 8 * tid);
    const float4 b = *reinterpret_cast<const float4*>(x + 8 * tid + 4);
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
    ss = warp_sum(ss);
    if (lane == 0) sred[wid] = ss;
    __syncthreads();

    float tot = sred[0] + sred[1] + sred[2] + sred[3] + sred[4] + sred[5] + sred[6] + sred[7];
    const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);

    const float4 w0 = *reinterpret_cast<const float4*>(w + 8 * tid);
    const float4 w1 = *reinterpret_cast<const float4*>(w + 8 * tid + 4);
    const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i] * inv_rms * wv[i];

    if (x_norm != nullptr) {
        *reinterpret_cast<float4*>(x_norm + 8 * tid) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(x_norm + 8 * tid + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }

    const int g = tid >> 2;
    const int u = tid & 3;
    quantize8_group(v, u, out_q8 + g);
}

__device__ __forceinline__ void quant_row_256(const float* x, ActQ8* out_q8) {
    const int tid = threadIdx.x;
    const float4 a = *reinterpret_cast<const float4*>(x + 8 * tid);
    const float4 b = *reinterpret_cast<const float4*>(x + 8 * tid + 4);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    quantize8_group(v, tid & 3, out_q8 + (tid >> 2));
}

__global__ void __launch_bounds__(256, 4) k_rmsnorm_actq8(
    const float* x, const float* w, float* x_norm, ActQ8* out_q8, int n_tokens) {
    __shared__ float sred[8];
    const int row = blockIdx.x;
    if (row >= n_tokens) return;
    rmsnorm_quant_row_256(x + (size_t)row * 2048, w, x_norm ? (x_norm + (size_t)row * 2048) : nullptr,
                          out_q8 + (size_t)row * kActGroups2048, sred);
}

__global__ void __launch_bounds__(256, 4) k_actq8(
    const float* x, ActQ8* out_q8, int n_tokens) {
    const int row = blockIdx.x;
    if (row >= n_tokens) return;
    quant_row_256(x + (size_t)row * 2048, out_q8 + (size_t)row * kActGroups2048);
}

__global__ void __launch_bounds__(256, 4) k_output_norm_actq8(
    const float* hidden_last, const float* output_norm, ActQ8* out_q8) {
    __shared__ float sred[8];
    rmsnorm_quant_row_256(hidden_last, output_norm, nullptr, out_q8, sred);
}

} // namespace

void launch_rmsnorm_actq8(const float* x, const float* w, float* x_norm, ActQ8* out_q8,
                          int n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    k_rmsnorm_actq8<<<n_tokens, 256, 0, stream>>>(x, w, x_norm, out_q8, n_tokens);
}

void launch_actq8(const float* x, ActQ8* out_q8, int n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    k_actq8<<<n_tokens, 256, 0, stream>>>(x, out_q8, n_tokens);
}

void launch_output_norm_actq8(const float* hidden_last, const float* output_norm,
                              ActQ8* out_q8, cudaStream_t stream) {
    k_output_norm_actq8<<<1, 256, 0, stream>>>(hidden_last, output_norm, out_q8);
}

} // namespace maple
