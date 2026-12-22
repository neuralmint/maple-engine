#pragma once
#include <cuda_runtime.h>
#include "actq8.h"

namespace maple {

// RMSNorm over rows of x [n_tokens][2048] with weight w [2048], eps = 1e-6f,
// writing x_norm [n_tokens][2048] F32 (may be nullptr) and x_q8 [n_tokens][64].
void launch_rmsnorm_actq8(const float* x, const float* w, float* x_norm, ActQ8* out_q8,
                          int n_tokens, cudaStream_t stream);

// Quantizes x [n_tokens][2048] to out_q8 [n_tokens][64] (no norm).
void launch_actq8(const float* x, ActQ8* out_q8, int n_tokens, cudaStream_t stream);

// Final norm for the LM head: hidden_last [2048] + output_norm [2048] ->
// out_q8 [64] (workspace x_q8 row 0).
void launch_output_norm_actq8(const float* hidden_last, const float* output_norm,
                              ActQ8* out_q8, cudaStream_t stream);

} // namespace maple
