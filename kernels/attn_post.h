#pragma once
#include <cuda_runtime.h>

namespace maple {

// One block per token. Applies per-head Q/K RMSNorm (weights [128]), partial
// RoPE on dims [0, rope_n_rot) when apply_rope, writes Q F32 [n_tokens][16][128]
// to q_f32, and quantizes K/V to block_q4_0 into the layer cache at slot
// `pos` (full) or `pos & 1023` (sliding). No bias.
struct AttnPostParams {
    const float* qkv;         // [n_tokens][3072] = Q(2048)|K(512)|V(512)
    const float* q_norm;      // [128] attn_q_norm
    const float* k_norm;      // [128] attn_k_norm
    float*       q_f32;       // [n_tokens][16][128] F32 (FA Q layout)
    void*        k_cache;     // layer K base [n_slots][4][4] block_q4_0
    void*        v_cache;     // layer V base
    int          n_tokens;    // 1..512
    int          p0;          // position of token 0 of this call
    int          n_slots;     // 65536 (full) or 1024 (sliding ring)
    bool         sliding;     // true: ring slot = pos & 1023
    bool         apply_rope;  // == sliding for Maple
    int          rope_n_rot;  // 64 (rotated dims; rotate_half pairs (j, j+32), j < 32)
    float        rope_theta;  // 10000.0f
    float        eps;         // 1e-6f
    // Optional host-precomputed RoPE sin/cos for n_tokens==1 decode. When
    // use_rope_table is non-zero these are copied directly instead of computing
    // double-precision sincos on the GPU (very slow on FP64-limited GPUs).
    int          use_rope_table;
    float        rope_sin[32];
    float        rope_cos[32];
};
void launch_attn_post(const AttnPostParams& p, cudaStream_t stream);

} // namespace maple
