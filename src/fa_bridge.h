#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>

namespace maple {

struct FaParams {
    const float*    q;               // q_f32: memory [n_tokens][16][128] F32
    const void*     k_cache;         // KvLayerView::k: [n_slots][4][4] block_q4_0
    const void*     v_cache;         // KvLayerView::v: same layout
    int             n_kv;            // runtime KV length; multiple of 256 (kv_runtime_len)
    const uint16_t* mask;            // row-major F16 [n_tokens][n_kv], 0 valid / 0xFBFF masked
    int             n_tokens;        // 1..512
    float*          out;             // attn_out (== fa_region + 0); F32 [n_tokens][16][128]
    size_t          fa_region_bytes; // contiguous bytes available from out (>= plan().required_region_bytes)
    float           scale;           // cfg.attn_scale = 1/sqrt(128)
};

struct FaLaunchInfo {
    int    kernel_kind = 0;              // 0 = vec (n_tokens <= 2), 1 = tile (n_tokens >= 3)
    bool   used_f16_scratch = false;     // true for tile
    size_t required_region_bytes = 0;    // n_tokens*8192 (+ pad128 + n_kv*2048 when tile)
};

class FaBridge {
public:
    static FaBridge* create(cudaStream_t stream, std::string* err); // binds ggml context to engine stream; no stream ownership
    ~FaBridge();
    FaBridge(const FaBridge&) = delete;
    FaBridge& operator=(const FaBridge&) = delete;

    bool supported() const;                          // ggml_cuda_flash_attn_ext_supported for Q4_0/Q4_0 D=128
    FaLaunchInfo plan(int n_tokens, int n_kv) const;
    // Validates p, builds stack ggml_tensor descriptors, enqueues FA on the bound
    // stream. No host synchronization; returns false (with err) on contract violation.
    bool run(const FaParams& p, std::string* err);
    // Synchronizes the stream, releases ggml pool buffers, nulls the borrowed stream
    // so ~ggml_backend_cuda_context does not destroy it. Idempotent; call before stream destroy.
    void shutdown();
private:
    FaBridge();
    struct Impl;
    Impl* impl_;
};

} // namespace maple
