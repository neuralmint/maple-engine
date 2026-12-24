#pragma once
#include <string>
#include <cuda_runtime.h>
#include "config.h"
#include "weights.h"
#include "workspace.h"
#include "kv_cache.h"
#include "host_embed.h"
#include "fa_bridge.h"

namespace maple {

// A-private orchestrator: the only caller of the kernel launch functions.
// Implements the literal launch schedule of ENGINE_DESIGN.md §6.1 / §6.2.
struct ModelRunner {
    const ModelConfig*    cfg = nullptr;
    const ModelWeights*   weights = nullptr;
    const HybridKvCache*  kv = nullptr;
    Workspace*            ws = nullptr;
    FaBridge*             fa = nullptr;
    const HostEmbedding*  embed = nullptr;
    float*                embed_staging = nullptr; // pinned host buffer [512][2048] F32
    cudaStream_t          stream = nullptr;
    bool                  debug_sync = false;

    // Prefill one chunk of 1..512 tokens at positions [p0, p0 + n_tokens).
    // When with_head is true, runs output_norm + LM head on the last row.
    bool run_prefill_chunk(const TokenId* tokens, int n_tokens, int p0,
                           bool with_head, std::string* err);

    // Decode one token at position pos (row 0 of hidden_a/hidden_b).
    bool run_decode(TokenId token, int pos, std::string* err);

private:
    bool run_layer_prefill(int l, int p0, int n_tokens, int n_kv_full,
                           int n_kv_slide, std::string* err, int kv_layer_idx = -1);
    bool run_layer_decode(int l, int pos, int n_kv_full, int n_kv_slide,
                          std::string* err, int kv_layer_idx = -1);
    bool run_head(int row, std::string* err);
    bool check(const char* what, std::string* err) const;
};

} // namespace maple
