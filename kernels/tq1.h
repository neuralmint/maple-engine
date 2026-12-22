#pragma once
#include <cuda_runtime.h>
#include "actq8.h"

namespace maple {

// ---- decode (batch 1) ----------------------------------------------------

// RMSNorm(hidden) + TQ1_0 QKV GEMV -> qkv[3072] = [Q(2048) | K(512) | V(512)].
struct QkvDecodeParams {
    const float* hidden;     // [2048] (hidden_a row)
    const float* attn_norm;  // [2048]
    const void*  w_q;        // TQ1_0 [2048][2048]
    const void*  w_k;        // TQ1_0 [512][2048]
    const void*  w_v;        // TQ1_0 [512][2048]
    float*       qkv;        // [3072]
};
void launch_rmsnorm_qkv_decode(const QkvDecodeParams& p, cudaStream_t stream);

// ActQ8(attn_out) recomputed per block + TQ1_0 O GEMV + residual add.
struct ODecodeParams {
    const float* attn_out;   // [2048] F32 (attn_out row)
    const void*  w_o;        // TQ1_0 [2048][2048]
    const float* residual;   // [2048] (hidden_a row)
    float*       out;        // [2048] (hidden_b row)
};
void launch_o_gemv_residual_decode(const ODecodeParams& p, cudaStream_t stream);

// ---- prefill (n_tokens <= 512) -----------------------------------------

// Batched TQ1_0 QKV GEMM: qkv[t][3072] from x_q8[t][64].
void launch_qkv_gemm(const ActQ8* x_q8, int n_tokens,
                     const void* w_q, const void* w_k, const void* w_v,
                     float* qkv, cudaStream_t stream);

// Batched TQ1_0 O GEMM + residual: out[t][2048] = x_q8[t] * w_o^T + residual[t][2048].
void launch_o_gemm_residual(const ActQ8* x_q8, int n_tokens,
                            const void* w_o, const float* residual, float* out,
                            cudaStream_t stream);

// ---- LM head (K = 2048, N = n_vocab) ------------------------------------

// logits[row] = dot(TQ1_0 head[row][2048], ActQ8 x_q8[64]) for row in [0, n_vocab).
void launch_lm_head_gemv_tq1(const ActQ8* x_q8, const void* w_tq1, float* logits,
                             int n_vocab, cudaStream_t stream);

} // namespace maple
