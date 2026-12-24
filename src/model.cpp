#include "model.h"

#include "kernels/api.h"

#include <cmath>

namespace maple {
namespace {

int full_kv_len(int n_positions, int max_context) {
    int n = kv_runtime_len(n_positions, false);
    const int cap = ((max_context + 255) / 256) * 256;
    if (n > cap) n = cap;
    return n;
}

} // namespace

bool ModelRunner::check(const char* what, std::string* err) const {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        if (err) *err = std::string("CUDA error after ") + what + ": " + cudaGetErrorString(e);
        return false;
    }
    if (debug_sync) {
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
            if (err) *err = std::string("CUDA sync error after ") + what + ": " + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool ModelRunner::run_head(int row, std::string* err) {
    const float* hidden_last = ws->hidden_a + static_cast<size_t>(row) * kHiddenSize;
    launch_output_norm_actq8(hidden_last, weights->output_norm, ws->x_q8, stream);
    if (!check("launch_output_norm_actq8", err)) return false;
    if (weights->output_is_tq1) {
        launch_lm_head_gemv_tq1(ws->x_q8, weights->lm_head, ws->logits,
                                cfg->n_vocab, stream);
        if (!check("launch_lm_head_gemv_tq1", err)) return false;
    } else {
        launch_lm_head_gemv_q4k(ws->x_q8, weights->lm_head, ws->logits,
                                cfg->n_vocab, stream);
        if (!check("launch_lm_head_gemv_q4k", err)) return false;
    }
    return true;
}

bool ModelRunner::run_layer_decode(int l, int pos, int n_kv_full, int n_kv_slide,
                                   std::string* err, int kv_layer_idx) {
    const LayerWeights& lw = weights->layers[l];
    const LayerConfig& lc = cfg->layers[static_cast<size_t>(l)];
    const int kvl = (kv_layer_idx < 0) ? l : kv_layer_idx;
    const KvLayerView kvv = kv->layer(kvl);
    const bool sliding = lc.sliding;

    // 1. RMSNorm(hidden_a[0]) + TQ1_0 QKV GEMV -> qkv[3072]
    QkvDecodeParams qp;
    qp.hidden = ws->hidden_a; // decode uses row 0 only
    qp.attn_norm = lw.attn_norm;
    qp.w_q = lw.attn_q;
    qp.w_k = lw.attn_k;
    qp.w_v = lw.attn_v;
    qp.qkv = ws->qkv;
    launch_rmsnorm_qkv_decode(qp, stream);
    if (!check("launch_rmsnorm_qkv_decode", err)) return false;

    // 2. Q/K per-head RMSNorm, partial RoPE (sliding only), Q4_0 KV write
    AttnPostParams ap;
    ap.qkv = ws->qkv;
    ap.q_norm = lw.attn_q_norm;
    ap.k_norm = lw.attn_k_norm;
    ap.q_f32 = ws->q_f32;
    ap.k_cache = kvv.k;
    ap.v_cache = kvv.v;
    ap.n_tokens = 1;
    ap.p0 = pos;
    ap.n_slots = kvv.n_slots;
    ap.sliding = sliding;
    ap.apply_rope = sliding;
    ap.rope_n_rot = cfg->rope_n_rot;
    ap.rope_theta = cfg->rope_theta;
    ap.eps = cfg->rms_eps;
    {
        // Cache host-computed double-precision RoPE sin/cos for the current
        // decode position (same value across all layers of the token).
        struct RopeCache {
            int pos = -1, n_rot = 0;
            float theta = 0.0f;
            float s[32] = {}, c[32] = {};
        };
        static thread_local RopeCache rc;
        if (rc.pos != pos || rc.n_rot != cfg->rope_n_rot || rc.theta != cfg->rope_theta) {
            const int half = cfg->rope_n_rot / 2;
            for (int j = 0; j < 32; ++j) { rc.s[j] = 0.0f; rc.c[j] = 0.0f; }
            for (int j = 0; j < half && j < 32; ++j) {
                const double inv = std::pow(static_cast<double>(cfg->rope_theta),
                                            -2.0 * static_cast<double>(j) /
                                                static_cast<double>(cfg->rope_n_rot));
                const double a = static_cast<double>(pos) * inv;
                rc.s[j] = static_cast<float>(std::sin(a));
                rc.c[j] = static_cast<float>(std::cos(a));
            }
            rc.pos = pos;
            rc.n_rot = cfg->rope_n_rot;
            rc.theta = cfg->rope_theta;
        }
        ap.use_rope_table = 1;
        for (int j = 0; j < 32; ++j) {
            ap.rope_sin[j] = rc.s[j];
            ap.rope_cos[j] = rc.c[j];
        }
    }
    launch_attn_post(ap, stream);
    if (!check("launch_attn_post(decode)", err)) return false;

    // 3. FlashAttention (vec kernel for n_tokens <= 2)
    FaParams fp;
    fp.q = ws->q_f32;
    fp.k_cache = kvv.k;
    fp.v_cache = kvv.v;
    fp.n_kv = sliding ? n_kv_slide : n_kv_full;
    fp.mask = sliding ? ws->mask_sliding : ws->mask_full;
    fp.n_tokens = 1;
    fp.out = ws->attn_out;
    fp.fa_region_bytes = ws->fa_region_bytes;
    fp.scale = cfg->attn_scale;
    if (!fa->run(fp, err)) return false;
    if (!check("FaBridge::run(decode)", err)) return false;

    // 4. ActQ8(attn_out) + TQ1_0 O GEMV + residual -> hidden_b[0]
    ODecodeParams op;
    op.attn_out = ws->attn_out;
    op.w_o = lw.attn_output;
    op.residual = ws->hidden_a;
    op.out = ws->hidden_b;
    launch_o_gemv_residual_decode(op, stream);
    if (!check("launch_o_gemv_residual_decode", err)) return false;

    // 5. Fused RMSNorm + router GEMV + top-k/softmax + ActQ8 -> x_q8, meta
    const int top_k = cfg->n_expert_used;
    RouterDecodeParams rp;
    rp.hidden = ws->hidden_b;
    rp.ffn_norm = lw.ffn_norm;
    rp.router_w = lw.router;
    rp.x_q8_out = ws->x_q8;
    rp.meta = ws->moe_meta;
    rp.format = weights->router_format;
    launch_router_fused_decode(rp, stream, top_k);
    if (!check("launch_router_fused_decode", err)) return false;

    // 6. Fused top-k gate+up + clamp + SwiGLU + weight + ActQ8
    MoeGateUpDecodeParams gup;
    gup.x_q8 = ws->x_q8;
    gup.gate_exps = lw.gate_exps;
    gup.up_exps = lw.up_exps;
    gup.meta = ws->moe_meta;
    gup.moe_act = ws->moe_act;
    gup.clamp = lc.swiglu_clamp;
    launch_moe_gate_up_decode(gup, stream, top_k);
    if (!check("launch_moe_gate_up_decode", err)) return false;

    // 7. Fused top-k down + weighted sum + residual -> hidden_a[0]
    MoeDownDecodeParams mdp;
    mdp.moe_act = ws->moe_act;
    mdp.down_exps = lw.down_exps;
    mdp.meta = ws->moe_meta;
    mdp.residual = ws->hidden_b;
    mdp.out = ws->hidden_a;
    launch_moe_down_decode(mdp, stream, top_k);
    if (!check("launch_moe_down_decode", err)) return false;

    return true;
}

bool ModelRunner::run_decode(TokenId token, int pos, std::string* err) {
    embed->gather_f32(&token, 1, embed_staging);
    cudaError_t e = cudaMemcpyAsync(ws->hidden_a, embed_staging,
                                    static_cast<size_t>(kHiddenSize) * sizeof(float),
                                    cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
        if (err) *err = std::string("embedding H2D copy failed: ") + cudaGetErrorString(e);
        return false;
    }
    if (!check("embedding H2D copy", err)) return false;

    const int n_kv_full = full_kv_len(pos + 1, cfg->max_context);
    const int n_kv_slide = kv_runtime_len(pos + 1, true);

    launch_fill_mask_full(ws->mask_full, 1, n_kv_full, pos, cfg->max_context, stream);
    if (!check("launch_fill_mask_full", err)) return false;
    launch_fill_mask_sliding(ws->mask_sliding, 1, n_kv_slide, pos, stream);
    if (!check("launch_fill_mask_sliding", err)) return false;

    for (int l = 0; l < cfg->n_layer; ++l) {
        if (!run_layer_decode(l, pos, n_kv_full, n_kv_slide, err)) return false;
        for (size_t k = 0; k < cfg->loop_layers.size(); ++k) {
            if (cfg->loop_layers[k] == l) {
                if (!run_layer_decode(l, pos, n_kv_full, n_kv_slide, err,
                                      cfg->n_layer + static_cast<int>(k))) {
                    return false;
                }
            }
        }
    }
    if (!run_head(0, err)) return false;
    return true;
}

bool ModelRunner::run_layer_prefill(int l, int p0, int n_tokens, int n_kv_full,
                                    int n_kv_slide, std::string* err, int kv_layer_idx) {
    const LayerWeights& lw = weights->layers[l];
    const LayerConfig& lc = cfg->layers[static_cast<size_t>(l)];
    const int kvl = (kv_layer_idx < 0) ? l : kv_layer_idx;
    const KvLayerView kvv = kv->layer(kvl);
    const bool sliding = lc.sliding;

    // 1. RMSNorm + ActQ8 of hidden_a[0..T-1] -> x_norm, x_q8
    launch_rmsnorm_actq8(ws->hidden_a, lw.attn_norm, ws->x_norm, ws->x_q8, n_tokens, stream);
    if (!check("launch_rmsnorm_actq8(attn)", err)) return false;

    // 2. Batched TQ1_0 QKV GEMM -> qkv
    launch_qkv_gemm(ws->x_q8, n_tokens, lw.attn_q, lw.attn_k, lw.attn_v, ws->qkv, stream);
    if (!check("launch_qkv_gemm", err)) return false;

    // 3. attn_post: Q/K norm, partial RoPE (sliding only), Q4_0 KV write
    AttnPostParams ap;
    ap.qkv = ws->qkv;
    ap.q_norm = lw.attn_q_norm;
    ap.k_norm = lw.attn_k_norm;
    ap.q_f32 = ws->q_f32;
    ap.k_cache = kvv.k;
    ap.v_cache = kvv.v;
    ap.n_tokens = n_tokens;
    ap.p0 = p0;
    ap.n_slots = kvv.n_slots;
    ap.sliding = sliding;
    ap.apply_rope = sliding;
    ap.rope_n_rot = cfg->rope_n_rot;
    ap.rope_theta = cfg->rope_theta;
    ap.eps = cfg->rms_eps;
    ap.use_rope_table = 0;
    launch_attn_post(ap, stream);
    if (!check("launch_attn_post(prefill)", err)) return false;

    // 4. FlashAttention (vec for n_tokens <= 2, tile for n_tokens >= 3)
    FaParams fp;
    fp.q = ws->q_f32;
    fp.k_cache = kvv.k;
    fp.v_cache = kvv.v;
    fp.n_kv = sliding ? n_kv_slide : n_kv_full;
    fp.mask = sliding ? ws->mask_sliding : ws->mask_full;
    fp.n_tokens = n_tokens;
    fp.out = ws->attn_out;
    fp.fa_region_bytes = ws->fa_region_bytes;
    fp.scale = cfg->attn_scale;
    if (!fa->run(fp, err)) return false;
    if (!check("FaBridge::run(prefill)", err)) return false;

    // 5. ActQ8(attn_out) -> x_q8
    launch_actq8(ws->attn_out, ws->x_q8, n_tokens, stream);
    if (!check("launch_actq8", err)) return false;

    // 6. Batched TQ1_0 O GEMM + residual -> hidden_b
    launch_o_gemm_residual(ws->x_q8, n_tokens, lw.attn_output, ws->hidden_a, ws->hidden_b, stream);
    if (!check("launch_o_gemm_residual", err)) return false;

    // 7. RMSNorm + ActQ8 of hidden_b -> x_norm, x_q8
    launch_rmsnorm_actq8(ws->hidden_b, lw.ffn_norm, ws->x_norm, ws->x_q8, n_tokens, stream);
    if (!check("launch_rmsnorm_actq8(ffn)", err)) return false;

    // 8. Router GEMM -> logits in dead qkv buffer [T][256]
    launch_router_gemm_prefill(ws->x_norm, n_tokens, lw.router, weights->router_format,
                               ws->qkv, stream);
    if (!check("launch_router_gemm_prefill", err)) return false;

    // 9. MoE plan: top-k/softmax/renorm, histogram, prefix sums, tiles
    const int top_k = cfg->n_expert_used;
    launch_moe_plan_prefill(ws->qkv, n_tokens, ws->moe_meta, stream, top_k);
    if (!check("launch_moe_plan_prefill", err)) return false;

    // 10. Grouped gate+up + clamp/SwiGLU/weight -> ActQ8 moe_act
    launch_moe_gate_up_prefill(lw.gate_exps, lw.up_exps, ws->x_q8, ws->moe_meta,
                               ws->moe_act, n_tokens, lc.swiglu_clamp, stream, top_k);
    if (!check("launch_moe_gate_up_prefill", err)) return false;

    // 11. Grouped down -> expert_out[assign][2048]
    launch_moe_down_prefill(lw.down_exps, ws->moe_act, ws->moe_meta, ws->expert_out,
                            n_tokens, stream, top_k);
    if (!check("launch_moe_down_prefill", err)) return false;

    // 12. Reduce top_k experts + residual -> hidden_a
    launch_moe_reduce_residual(ws->expert_out, ws->moe_meta, ws->hidden_b, ws->hidden_a,
                               n_tokens, stream, top_k);
    if (!check("launch_moe_reduce_residual", err)) return false;

    return true;
}

bool ModelRunner::run_prefill_chunk(const TokenId* tokens, int n_tokens, int p0,
                                    bool with_head, std::string* err) {
    if (n_tokens <= 0 || n_tokens > kMaxPrefillChunk) {
        if (err) *err = "run_prefill_chunk: n_tokens out of range";
        return false;
    }
    embed->gather_f32(tokens, n_tokens, embed_staging);
    cudaError_t e = cudaMemcpyAsync(ws->hidden_a, embed_staging,
                                    static_cast<size_t>(n_tokens) * kHiddenSize * sizeof(float),
                                    cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
        if (err) *err = std::string("embedding H2D copy failed: ") + cudaGetErrorString(e);
        return false;
    }
    if (!check("embedding H2D copy", err)) return false;

    const int n_kv_full = full_kv_len(p0 + n_tokens, cfg->max_context);
    const int n_kv_slide = kv_runtime_len(p0 + n_tokens, true);

    launch_fill_mask_full(ws->mask_full, n_tokens, n_kv_full, p0, cfg->max_context, stream);
    if (!check("launch_fill_mask_full", err)) return false;
    launch_fill_mask_sliding(ws->mask_sliding, n_tokens, n_kv_slide, p0, stream);
    if (!check("launch_fill_mask_sliding", err)) return false;

    for (int l = 0; l < cfg->n_layer; ++l) {
        if (!run_layer_prefill(l, p0, n_tokens, n_kv_full, n_kv_slide, err)) return false;
        for (size_t k = 0; k < cfg->loop_layers.size(); ++k) {
            if (cfg->loop_layers[k] == l) {
                if (!run_layer_prefill(l, p0, n_tokens, n_kv_full, n_kv_slide, err,
                                       cfg->n_layer + static_cast<int>(k))) {
                    return false;
                }
            }
        }
    }
    if (with_head) {
        if (!run_head(n_tokens - 1, err)) return false;
    }
    return true;
}

} // namespace maple
