#pragma once
#include <cuda_runtime.h>
#include "actq8.h"

namespace maple {

constexpr int kLmHeadRows = 151936;
constexpr int kLmHeadK    = 2048;

// logits[row] = dot(Q4_K head[row][2048], ActQ8 x_q8[64]) for row in [0, n_vocab).
void launch_lm_head_gemv_q4k(const ActQ8* x_q8, const void* lm_head, float* logits,
                             int n_vocab, cudaStream_t stream);

// Backwards-compatible wrapper for the fixed 151,936-row head.
inline void launch_lm_head_q4k(const ActQ8* x_q8, const void* lm_head, float* logits,
                               cudaStream_t stream) {
    launch_lm_head_gemv_q4k(x_q8, lm_head, logits, kLmHeadRows, stream);
}

} // namespace maple
