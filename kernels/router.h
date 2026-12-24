#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "actq8.h"

namespace maple {

enum class RouterFormat : int {
    FP32 = 0,         // GGUF-native F32 weights, F32 accumulation
    F16_F32Accum = 1, // weights rounded to F16 at load, converted to F32 and accumulated in F32
};

constexpr int kMoeTopK       = 8;
constexpr int kMoeMaxTopK    = 16;
constexpr int kMoeNumExperts = 256;
constexpr int kMoeMaxTokens  = 512;
constexpr int kMoeMaxAssign  = kMoeMaxTokens * kMoeMaxTopK; // 8192
constexpr int kMoeTileM      = 8;
constexpr int kMoeMaxTiles   = 1280; // ceil(16*512/8) + 256

struct MoETile {
    uint16_t expert;        // 0..255
    uint16_t assign_start;  // first assignment index (0..4095)
    uint16_t count;         // 1..8
    uint16_t pad;
};

// Shared device metadata for router (decode) and MoE prefill/decode kernels.
// Allocated zero-initialized inside Workspace; router_counter returns to 0
// after every decode router launch.
struct alignas(256) MoEMeta {
    float    router_logits[kMoeNumExperts];      // decode router logits
    int32_t  router_counter;                     // decode completion counter (reset by last block)
    int32_t  pad0;
    int32_t  top8_ids[kMoeMaxAssign];            // [t*top_k + k]: expert ids, descending logit, ties lower id first
    float    top8_w[kMoeMaxAssign];              // [t*top_k + k]: softmax weights renormalized over top_k
    int32_t  expert_offset[kMoeNumExperts + 1];  // prefix sums of assignment counts
    uint16_t assign_token[kMoeMaxAssign];        // assignment index -> token t
    uint16_t tok_slot_to_assign[kMoeMaxAssign];  // [t*top_k + k] -> assignment index
    float    assign_w[kMoeMaxAssign];            // assignment index -> routing weight
    MoETile  tiles[kMoeMaxTiles];                // [0, num_tiles)
    int32_t  num_tiles;
    uint8_t  reserved[262144 - 143376];          // pads to exactly 0.25 MiB (scratch budget line)
};
static_assert(sizeof(MoEMeta) == 262144, "MoEMeta is the 0.25 MiB metadata budget line");

struct RouterDecodeParams {
    const float* hidden;     // [2048] (hidden_b row)
    const float* ffn_norm;   // [2048]
    const void*  router_w;   // [256][2048] F32 or F16 (format)
    ActQ8*       x_q8_out;   // [64] quantized RMSNorm(hidden)
    MoEMeta*     meta;       // writes router_logits, top8_ids[0..top_k-1], top8_w[0..top_k-1]; resets router_counter
    RouterFormat format;
};
// top_k valid range is [1, 16]; default 8 preserves the fast path.
void launch_router_fused_decode(const RouterDecodeParams& p, cudaStream_t stream,
                                int top_k = kMoeTopK);

// Prefill router GEMM: logits_out[t][256] = x_norm[t][2048] * router_w^T.
// x_norm is [n_tokens][2048] F32; logits_out is the qkv scratch buffer.
void launch_router_gemm_prefill(const float* x_norm, int n_tokens,
                                const void* router_w, RouterFormat format,
                                float* logits_out, cudaStream_t stream);

} // namespace maple
