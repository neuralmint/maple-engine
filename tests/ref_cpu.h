// Independent scalar CPU reference for Maple-Preview semantics.
// Self-contained: does not include engine/kernel headers so it can be compiled
// and tested independently of the CUDA implementation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace maple_ref {

// ---------------------------------------------------------------------------
// Model constants (validated in test_manifest as well)
// ---------------------------------------------------------------------------
constexpr int kHidden = 2048;
constexpr int kNumLayers = 24;
constexpr int kNumHeads = 16;
constexpr int kNumKvHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kExpertFfn = 512;
constexpr int kNumExperts = 256;
constexpr int kNumExpertsUsed = 8;
constexpr int kVocab = 151936;
constexpr int kRopeRotDims = 64;
constexpr int kSlidingWindow = 512;
constexpr int kSlidingRing = 1024;
constexpr int kKvHalfSlotBytes = 288;  // one K or V slot: 4 heads x 4 Q4_0 blocks
constexpr uint64_t kExpertSliceBytes = 221184ull;  // 512*2048 weights at 54 B / 256

// ---------------------------------------------------------------------------
// Packed block layouts (must match ggml-common.h)
// ---------------------------------------------------------------------------
struct alignas(8) ActQ8 {
    float d;
    int32_t sum;
    int8_t x[32];
};
static_assert(sizeof(ActQ8) == 40, "ActQ8 layout");

struct BlockQ4_0 {
    uint16_t d;  // fp16 bits
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "block_q4_0 layout");

struct BlockTq1_0 {
    uint8_t qs[48];
    uint8_t qh[4];
    uint16_t d;  // fp16 bits
};
static_assert(sizeof(BlockTq1_0) == 54, "block_tq1_0 layout");

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144, "block_q4_K layout");

// ---------------------------------------------------------------------------
// FP16 conversion (IEEE binary16, round-to-nearest-even)
// ---------------------------------------------------------------------------
uint16_t fp32_to_fp16(float f);
float fp16_to_fp32(uint16_t h);

// ---------------------------------------------------------------------------
// TQ1_0 (54 B / 256 values, ternary {-d, 0, +d})
// ---------------------------------------------------------------------------
int tq1_store_byte(int code);  // ceil(code * 256 / 243), code in [0, 242]
int tq1_digit_from_byte(uint8_t stored, int digit_idx);  // 0..4 -> 0..2
void tq1_digits_block(const BlockTq1_0& b, uint8_t out_digits[256]);  // 0..2
void quantize_tq1_0_ref(const float* x, BlockTq1_0* out, int n_blocks);
void dequantize_tq1_0_ref(const BlockTq1_0* in, float* out, int n_blocks);
void dequantize_tq1_0_block(const BlockTq1_0& b, float out[256]);

// ---------------------------------------------------------------------------
// Q4_0 (18 B / 32 values, KV cache)
// ---------------------------------------------------------------------------
void quantize_q4_0_block(const float src[32], BlockQ4_0* out);
void quantize_q4_0_ref(const float* x, BlockQ4_0* out, int n_values);
void dequantize_q4_0_ref(const BlockQ4_0* in, float* out, int n_values);

// ---------------------------------------------------------------------------
// Q4_K (144 B / 256 values, LM head)
// ---------------------------------------------------------------------------
void get_scale_min_k4_ref(int j, const uint8_t scales[12], uint8_t* sc, uint8_t* m);
void dequantize_q4_K_ref(const BlockQ4_K* in, float* out, int n_values);

// ---------------------------------------------------------------------------
// ActQ8 (32-value groups, d = amax/127, round-to-nearest-even)
// ---------------------------------------------------------------------------
void quantize_actq8_row(const float* x, int n_values, ActQ8* out);  // n % 32 == 0

// ---------------------------------------------------------------------------
// Weight x ActQ8 dot products (exact kernel formula)
// ---------------------------------------------------------------------------
float dot_tq1_0_actq8(const void* row_blocks, const ActQ8* x, int K);
float dot_q4_K_actq8(const void* row_blocks, const ActQ8* x, int K);
float dot_q4_0_actq8(const void* row_blocks, const ActQ8* x, int K);
float dot_f32(const float* a, const float* b, int n);

void tq1_gemv_actq8(const void* W, int out_rows, int K, const ActQ8* x, float* out);
void q4k_gemv_actq8(const void* W, int out_rows, int K, const ActQ8* x, float* out);

// ---------------------------------------------------------------------------
// Norm, RoPE, attention, masks
// ---------------------------------------------------------------------------
void rmsnorm_ref(const float* x, const float* w, int n, float eps, float* out);
void apply_rope_partial_neox(float* v, int head_dim, int n_rot, int pos, float theta);

// Writes Q [n_tokens][16][128] F32 and quantizes K/V into slot-major Q4_0
// caches ([n_slots][4 heads][4 blocks], 288 B per slot).
struct AttnPostRefParams {
    const float* qkv;        // [n_tokens][3072]
    const float* q_norm;     // [128]
    const float* k_norm;     // [128]
    float* q_out;            // [n_tokens][16][128]
    void* k_cache;           // [n_slots][4][4] block_q4_0
    void* v_cache;           // [n_slots][4][4] block_q4_0
    int n_tokens;
    int p0;
    int n_slots;
    bool sliding;
    bool apply_rope;
    int rope_n_rot;
    float theta;
    float eps;
};
void attn_post_ref(const AttnPostRefParams& p);

// Scalar attention over dequantized Q4_0 K/V caches.
// q: [n_tokens][16][128]; k/v: slot-major Q4_0 caches, n_slots slots.
// out: [n_tokens][16][128].
void attention_ref(const float* q, const void* k_cache, const void* v_cache,
                   int n_tokens, int p0, int n_kv, int n_slots, bool sliding,
                   int max_context, float scale, float* out);

void fill_mask_full_ref(uint16_t* mask, int n_tokens, int n_kv, int p0, int max_context);
void fill_mask_sliding_ref(uint16_t* mask, int n_tokens, int n_kv, int p0);

// ---------------------------------------------------------------------------
// Router / softmax / top-k / SwiGLU
// ---------------------------------------------------------------------------
void softmax_ref(const float* x, int n, float* out);
// weights point either to F32 [n_experts][K] or F16 (uint16_t) [n_experts][K].
void router_logits_ref(const float* x_norm, const void* weights, bool fp16_stored,
                       int n_experts, int K, float* logits);
// Softmax over logits, top-k descending (ties -> lower id), renormalize top-k
// weights (sum + 1e-20 denominator).
void router_topk_ref(const float* logits, int n_experts, int k,
                     int32_t* ids, float* weights);

float silu(float x);
float clamped_swiglu(float gate, float up, float clamp);

// ---------------------------------------------------------------------------
// MoE reference helpers
// ---------------------------------------------------------------------------
// x_q8 is ActQ8(RMSNorm(hidden)) [64]; ids/weights are the top-8 selection.
// moe_act receives [8][16] ActQ8 (weights folded in).
void moe_gate_up_ref(const ActQ8* x_q8, const int32_t ids[8], const float weights[8],
                     const void* gate_exps, const void* up_exps, float clamp,
                     ActQ8* moe_act);
// s = [2048]; out = residual + sum_e down_e(moe_act[e]).
void moe_down_ref(const ActQ8* moe_act, const int32_t ids[8],
                  const void* down_exps, const float* residual, float* out);

struct RefMoETile {
    uint16_t expert;
    uint16_t assign_start;
    uint16_t count;
    uint16_t pad;
};

struct RefMoePlan {
    std::vector<int32_t> top8_ids;        // [T*8]
    std::vector<float> top8_w;            // [T*8]
    std::vector<int32_t> expert_offset;   // [257]
    std::vector<uint16_t> assign_token;   // [8*T]
    std::vector<uint16_t> tok_slot_to_assign;  // [8*T]
    std::vector<RefMoETile> tiles;        // deterministic token-major scatter
    int num_tiles = 0;
};

void moe_plan_ref(const float* router_logits, int T, RefMoePlan* out);

}  // namespace maple_ref
