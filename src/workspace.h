#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "config.h"
#include "weights.h"
#include "kv_cache.h"
#include "kernels/actq8.h"
#include "kernels/router.h"

namespace maple {

constexpr uint64_t kFaRegionBytes        = 132ull * 1024 * 1024; // attn_out 4 MiB + pad + F16 K 64 MiB + F16 V 64 MiB
constexpr uint64_t kFaPoolReserveBytes   = 8ull * 1024 * 1024;   // unallocated headroom for the FA bridge's ggml pool
constexpr uint64_t kHostStateReserveBytes = 1ull * 1024 * 1024;  // accounting line for engine state (host/device glue)

struct Workspace {
    float*    hidden_a = nullptr;       // [512][2048] F32
    float*    hidden_b = nullptr;       // [512][2048] F32
    float*    x_norm = nullptr;         // [512][2048] F32
    float*    qkv = nullptr;            // [512][3072] F32 (also prefill router logits scratch)
    float*    q_f32 = nullptr;          // [512][2048] F32, layout [t][16][128]
    float*    attn_out = nullptr;       // == fa_region + 0; layout [t][16][128], max 4 MiB
    uint8_t*  fa_extra = nullptr;       // == fa_region + 4 MiB (max-case K start); 128 MiB F16 K/V scratch, offsets derived by bridge
    size_t    fa_region_bytes = 0;      // kFaRegionBytes
    ActQ8*    x_q8 = nullptr;           // [512][64]
    ActQ8*    moe_act = nullptr;        // [4096][16]
    float*    expert_out = nullptr;     // [4096][2048] F32
    float*    logits = nullptr;         // [n_vocab] F32
    MoEMeta*  moe_meta = nullptr;       // 256 KiB, zero-initialized at create (router_counter == 0)
    uint16_t* mask_full = nullptr;      // [512][65536] F16
    uint16_t* mask_sliding = nullptr;   // [512][1024] F16

    // Allocated GPU bytes of the scratch buffers above (one cudaMalloc; attn_out
    // is contiguous with fa_extra). Excludes kFaPoolReserveBytes / state line.
    static uint64_t compute_bytes(const ModelConfig& cfg);
    static bool create(const ModelConfig& cfg, Workspace* out, std::string* err);
    void destroy();
};

struct MemoryPlan {
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_alloc_bytes = 0;   // Workspace::compute_bytes
    uint64_t fa_pool_reserve_bytes = kFaPoolReserveBytes;
    uint64_t state_bytes = kHostStateReserveBytes;
    uint64_t total_bytes = 0;           // sum of the five lines above
};

// Total for the default model: 4644.658 MiB FP32 router / 4620.658 MiB FP16 router.
MemoryPlan plan_memory(const ModelConfig& cfg, RouterFormat fmt,
                       bool output_is_tq1 = false);

} // namespace maple
