#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace maple {

constexpr int kActGroup       = 32;
constexpr int kActGroups2048  = 64;   // 2048 / 32
constexpr int kActGroups512   = 16;   // 512 / 32

// Quantized activation: 32 int8 values with FP32 scale and int32 zero-point
// sum, used as the __dp4a operand for TQ1_0 and Q4_K weights.
struct alignas(8) ActQ8 {
    float   d;       // max(|v|) / 127.0f (0 if all zero)
    int32_t sum;     // sum of x[0..31]
    int8_t  x[32];   // round(v / d), clamped to [-127, 127]
};
static_assert(sizeof(ActQ8) == 40, "ActQ8 layout is a kernel ABI");

} // namespace maple
