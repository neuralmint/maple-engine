#pragma once
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "config.h"
#include "gguf.h"
#include "router.h"      // RouterFormat

namespace maple {

constexpr uint64_t kExpertSliceBytes = 56623104ull; // 54 MiB: one [512,2048] or [2048,512] TQ1_0 matrix slice

struct LayerWeights {
    const float* attn_norm;     // [2048] F32
    const float* ffn_norm;      // [2048] F32
    const float* attn_q_norm;   // [128]  F32
    const float* attn_k_norm;   // [128]  F32
    const void*  attn_q;        // TQ1_0 [2048][2048], row-major [out][in]
    const void*  attn_k;        // TQ1_0 [512][2048]
    const void*  attn_v;        // TQ1_0 [512][2048]
    const void*  attn_output;   // TQ1_0 [2048][2048]
    const void*  router;        // F32 [256][2048] or F16 [256][2048] (per ModelWeights::router_format)
    const void*  gate_exps;     // TQ1_0 [256][512][2048]; expert e at + e*kExpertSliceBytes
    const void*  up_exps;       // TQ1_0 [256][512][2048]
    const void*  down_exps;     // TQ1_0 [256][2048][512]
};

struct ModelWeights {
    const uint16_t* token_embd_host; // host mmap, F16 [n_vocab][2048] (never uploaded to GPU)
    const void*     lm_head;         // Q4_K or TQ1_0 [n_vocab][2048], GPU
    const float*    output_norm;     // [2048] F32, GPU
    LayerWeights    layers[kNumLayers];
    RouterFormat    router_format = RouterFormat::FP32;
    bool            output_is_tq1 = false; // lm_head is TQ1_0 (34) when true, else Q4_K (12)
};

struct WeightPlan {
    uint64_t total_bytes = 0;        // GPU bytes for all uploaded tensors
    uint64_t lm_head_bytes = 0;
    uint64_t layers_bytes = 0;
};

// Detects the output.weight quantization type in the GGUF: true for TQ1_0 (34),
// false for Q4_K (12). Returns false with *err set on missing/unsupported type.
bool detect_output_is_tq1(const GgufFile& gguf, bool* is_tq1, std::string* err);

WeightPlan plan_weights(const ModelConfig& cfg, RouterFormat fmt,
                        bool output_is_tq1 = false);

// cudaMalloc's the weight arena, uploads every tensor except token_embd
// (router FP16 variant is converted on the host from the mmap in chunks),
// fills `out`, and synchronizes the copy. On failure frees the arena.
bool upload_weights(const GgufFile& gguf, const ModelConfig& cfg, RouterFormat fmt,
                    uint8_t** device_arena, ModelWeights* out, std::string* err);
void free_weights(uint8_t* device_arena);

} // namespace maple
