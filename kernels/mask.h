#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace maple {

constexpr uint16_t kMaskValidF16 = 0x0000u; // +0.0
constexpr uint16_t kMaskNegF16   = 0xFBFFu; // -65504.0 (HALF_MAX_HALF), added to masked logits

// mask is F16 row-major [n_tokens][n_kv]; element [t][s] at mask[t*n_kv + s].
// Full layers (contiguous cache): valid iff s <= p0 + t && s < max_context && s < n_kv.
void launch_fill_mask_full(uint16_t* mask, int n_tokens, int n_kv, int p0, int max_context,
                           cudaStream_t stream);

// Sliding layers (ring cache): p = p0 + t; d = (p - s) & 1023;
// valid iff d <= 511 && d <= p && s < n_kv.
void launch_fill_mask_sliding(uint16_t* mask, int n_tokens, int n_kv, int p0,
                              cudaStream_t stream);

} // namespace maple
