#include "mask.h"

namespace maple {

namespace {

__global__ void k_fill_mask_full(uint16_t* __restrict__ mask, int n_tokens, int n_kv,
                                 int p0, int max_context, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int t = idx / n_kv;
    const int s = idx - t * n_kv;
    const int p = p0 + t;
    const bool valid = (s <= p) && (s < max_context) && (s < n_kv);
    mask[idx] = valid ? kMaskValidF16 : kMaskNegF16;
}

__global__ void k_fill_mask_sliding(uint16_t* __restrict__ mask, int n_tokens, int n_kv,
                                    int p0, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int t = idx / n_kv;
    const int s = idx - t * n_kv;
    const int p = p0 + t;
    const int d = (p - s) & 1023;
    const bool valid = (d <= 511) && (d <= p) && (s < n_kv);
    mask[idx] = valid ? kMaskValidF16 : kMaskNegF16;
}

} // namespace

void launch_fill_mask_full(uint16_t* mask, int n_tokens, int n_kv, int p0, int max_context,
                           cudaStream_t stream) {
    if (mask == nullptr || n_tokens <= 0 || n_kv <= 0) {
        return;
    }
    const int total = n_tokens * n_kv;
    const int blocks = (total + 255) / 256;
    k_fill_mask_full<<<blocks, 256, 0, stream>>>(mask, n_tokens, n_kv, p0, max_context, total);
}

void launch_fill_mask_sliding(uint16_t* mask, int n_tokens, int n_kv, int p0,
                              cudaStream_t stream) {
    if (mask == nullptr || n_tokens <= 0 || n_kv <= 0) {
        return;
    }
    const int total = n_tokens * n_kv;
    const int blocks = (total + 255) / 256;
    k_fill_mask_sliding<<<blocks, 256, 0, stream>>>(mask, n_tokens, n_kv, p0, total);
}

} // namespace maple
