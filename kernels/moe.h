#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "actq8.h"
#include "router.h"

namespace maple {

// Host-computable upper bound on tiles emitted by k_moe_plan_prefill:
// min(top_k*T, ceil(top_k*T/8) + 256); 768 at T = 512, top_k = 8.
inline int moe_max_tiles(int T, int top_k = kMoeTopK) {
    if (T <= 0) return 0;
    const int a = top_k * T;
    const int b = (a + 7) / 8 + kMoeNumExperts;
    return a < b ? a : b;
}

// ---- decode (batch 1, top_k in meta->top8_ids[0..top_k-1] / top8_w[...]) ---

struct MoeGateUpDecodeParams {
    const ActQ8*   x_q8;       // [64] (RMSNorm(hidden_b) ActQ8)
    const void*    gate_exps;  // TQ1_0 [256][512][2048]
    const void*    up_exps;    // TQ1_0 [256][512][2048]
    const MoEMeta* meta;       // top8_ids[0..top_k-1], top8_w[0..top_k-1]
    ActQ8*         moe_act;    // [top_k][16] weighted SwiGLU activation per selected expert
    float          clamp;      // 7.0f
};
void launch_moe_gate_up_decode(const MoeGateUpDecodeParams& p, cudaStream_t stream,
                               int top_k = kMoeTopK);

struct MoeDownDecodeParams {
    const ActQ8*   moe_act;    // [top_k][16]
    const void*    down_exps;  // TQ1_0 [256][2048][512]
    const MoEMeta* meta;       // top8_ids[0..top_k-1], top8_w[0..top_k-1]
    const float*   residual;   // [2048] (hidden_b row)
    float*         out;        // [2048] (hidden_a row)
};
void launch_moe_down_decode(const MoeDownDecodeParams& p, cudaStream_t stream,
                            int top_k = kMoeTopK);

// ---- prefill (n_tokens <= 512) -------------------------------------------

// Reads router_logits [T][256]; fills top8_ids/w (stride top_k), expert_offset,
// assign_token, tok_slot_to_assign, tiles[], num_tiles in meta
// (router_counter untouched). top_k valid range [1, 16], default 8.
void launch_moe_plan_prefill(const float* router_logits, int T, MoEMeta* meta,
                             cudaStream_t stream, int top_k = kMoeTopK);

// Grid: (16, kMoeNumExperts); each block handles one expert's assignments.
void launch_moe_gate_up_prefill(const void* gate_exps, const void* up_exps,
                                const ActQ8* x_q8, const MoEMeta* meta, ActQ8* moe_act,
                                int T, float clamp, cudaStream_t stream,
                                int top_k = kMoeTopK);

// Grid: (64, kMoeNumExperts); writes expert_out[assignment][2048].
void launch_moe_down_prefill(const void* down_exps, const ActQ8* moe_act,
                             const MoEMeta* meta, float* expert_out, int T,
                             cudaStream_t stream, int top_k = kMoeTopK);

// Grid: (T); out[t][2048] = residual[t][2048] +
// sum_{k=0..top_k-1} expert_out[tok_slot_to_assign[t*top_k+k]][2048].
void launch_moe_reduce_residual(const float* expert_out, const MoEMeta* meta,
                                const float* residual, float* out, int T,
                                cudaStream_t stream, int top_k = kMoeTopK);

} // namespace maple
