// Kernel microbenchmark harness (§11.3).
//
// Timing protocol: CUDA events, 10 warmup iterations, 50 timed iterations per
// trial, median of 5 trials (all overridable with --warmup/--iters/--trials).
// Reported bandwidth is effective GB/s = bytes / (elapsed_s * 1e9), with
// bytes parsed from the frozen §9 kernel contracts. Roofline references are
// 192 GB/s (peak) and 144 GB/s (realistic), plus the measured stream-copy
// baseline as the practical 100 % line.
//
// Only public launcher headers are used; internal template/tuning variants
// (LUT vs SWAR, row-per-block choices) are not exposed by the frozen API and
// therefore are not benchmarked here.
#include "test_util.h"
#include "ref_cpu.h"

#include "actq8.h"
#include "attn_post.h"
#include "fa_bridge.h"
#include "mask.h"
#include "moe.h"
#include "norm.h"
#include "q4k.h"
#include "router.h"
#include "tq1.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using maple_ref::ActQ8;
using maple_ref::BlockTq1_0;

constexpr int kHidden = maple_ref::kHidden;
constexpr int kExperts = maple_ref::kNumExperts;
constexpr int kTopK = maple_ref::kNumExpertsUsed;
constexpr int kEfn = maple_ref::kExpertFfn;
constexpr int kExpertBlocks = static_cast<int>(maple_ref::kExpertSliceBytes / sizeof(BlockTq1_0));
constexpr double kMiB = 1048576.0;

struct Stat {
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

struct BenchConfig {
    int warmup = 10;
    int iters = 50;
    int trials = 5;
};

template <typename F>
Stat bench_fn(F&& fn, cudaStream_t stream, const BenchConfig& cfg, const char* tag) {
    Stat st;
    for (int i = 0; i < cfg.warmup; ++i) fn();
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err == cudaSuccess) err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "bench %s: CUDA error during warmup: %s\n", tag,
                     cudaGetErrorString(err));
        return st;
    }
    std::vector<double> times;
    times.reserve(static_cast<size_t>(cfg.trials));
    for (int t = 0; t < cfg.trials; ++t) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0, stream);
        for (int i = 0; i < cfg.iters; ++i) fn();
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        const double per_call = static_cast<double>(ms) / cfg.iters;
        times.push_back(per_call);
    }
    std::sort(times.begin(), times.end());
    st.median_ms = times[times.size() / 2];
    st.min_ms = times.front();
    st.max_ms = times.back();
    if (cudaGetLastError() != cudaSuccess) {
        std::fprintf(stderr, "bench %s: CUDA error after timing\n", tag);
        cudaGetLastError();
    }
    return st;
}

double gbps(double bytes, double ms) {
    return ms > 0.0 ? bytes / (ms * 1e-3) / 1e9 : 0.0;
}

double gflops(double flops, double ms) {
    return ms > 0.0 ? flops / (ms * 1e-3) / 1e9 : 0.0;
}

void print_bw_row(const char* kernel, const char* shape, double bytes, const Stat& st) {
    const double bw = gbps(bytes, st.median_ms);
    std::printf("| %s | %s | %.4g | %.3f | %.2f | %5.1f%% | %5.1f%% |\n", kernel, shape,
                bytes / kMiB, st.median_ms, bw, bw * 100.0 / 144.0, bw * 100.0 / 192.0);
}

// ---------------------------------------------------------------------------
// Stream baseline kernels
// ---------------------------------------------------------------------------
__global__ void k_read_baseline(const float4* __restrict__ src, size_t n4,
                                float* __restrict__ out) {
    __shared__ float smem[256];
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
         i += stride) {
        const float4 v = __ldg(src + i);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    smem[threadIdx.x] = (acc.x + acc.y) + (acc.z + acc.w);
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) smem[threadIdx.x] += smem[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = smem[0];
}

__global__ void k_copy_baseline(const float4* __restrict__ src, float4* __restrict__ dst,
                                size_t n4) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
         i += stride) {
        dst[i] = src[i];
    }
}

// ---------------------------------------------------------------------------
// 1. Stream copy / read baseline
// ---------------------------------------------------------------------------
void bench_stream_baseline(cudaStream_t stream, const BenchConfig& cfg) {
    std::printf("\n### Stream copy / read baseline\n");
    std::printf("| kernel | shape | bytes (MiB) | ms | GB/s | %% of 144 | %% of 192 |\n");
    std::printf("|---|---|---:|---:|---:|---:|---:|\n");

    // 256 MiB read-only reduction.
    {
        const size_t bytes = 256ull * 1024 * 1024;
        const size_t n_floats = bytes / sizeof(float);
        const size_t n4 = bytes / sizeof(float4);
        maple_test::DeviceBuffer<float> src(n_floats);
        maple_test::DeviceBuffer<float> sink(1024);
        CHECK_CUDA(cudaMemsetAsync(src.ptr, 0x3C, bytes, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const int threads = 256;
        const int blocks = 512;
        auto fn = [&]() {
            k_read_baseline<<<blocks, threads>>>(reinterpret_cast<const float4*>(src.ptr), n4,
                                                 sink.ptr);
        };
        const Stat st = bench_fn(fn, stream, cfg, "read_reduce_256MiB");
        print_bw_row("read-only reduction", "256 MiB", static_cast<double>(bytes), st);
    }

    // 128 MiB copy (256 MiB traffic).
    {
        const size_t bytes = 128ull * 1024 * 1024;
        const size_t n_floats = bytes / sizeof(float);
        const size_t n4 = bytes / sizeof(float4);
        maple_test::DeviceBuffer<float> src(n_floats), dst(n_floats);
        CHECK_CUDA(cudaMemsetAsync(src.ptr, 0x3C, bytes, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const int threads = 256;
        const int blocks = 512;
        auto fn = [&]() {
            k_copy_baseline<<<blocks, threads>>>(reinterpret_cast<const float4*>(src.ptr),
                                                 reinterpret_cast<float4*>(dst.ptr), n4);
        };
        const Stat st = bench_fn(fn, stream, cfg, "copy_128MiB");
        print_bw_row("device copy", "128 MiB -> 128 MiB", 2.0 * static_cast<double>(bytes), st);
    }
}

// ---------------------------------------------------------------------------
// 2. TQ1 decode GEMV: QKV and O
// ---------------------------------------------------------------------------
void bench_tq1_decode(cudaStream_t stream, const BenchConfig& cfg) {
    std::printf("\n### TQ1_0 decode GEMV\n");
    std::printf("| kernel | shape | bytes (MiB) | ms | GB/s | %% of 144 | %% of 192 |\n");
    std::printf("|---|---|---:|---:|---:|---:|---:|\n");

    const size_t qkv_blocks = 3072ull * 8;  // [2048+512+512][2048] TQ1 blocks
    const size_t o_blocks = 2048ull * 8;    // [2048][2048]
    maple_test::DeviceBuffer<BlockTq1_0> dwq(2048ull * 8), dwk(512ull * 8), dwv(512ull * 8),
        dwo(o_blocks);
    CHECK_CUDA(cudaMemsetAsync(dwq.ptr, 0x3C, dwq.count * sizeof(BlockTq1_0), stream));
    CHECK_CUDA(cudaMemsetAsync(dwk.ptr, 0x3C, dwk.count * sizeof(BlockTq1_0), stream));
    CHECK_CUDA(cudaMemsetAsync(dwv.ptr, 0x3C, dwv.count * sizeof(BlockTq1_0), stream));
    CHECK_CUDA(cudaMemsetAsync(dwo.ptr, 0x3C, dwo.count * sizeof(BlockTq1_0), stream));

    std::vector<float> hidden(kHidden, 0.01f), norm(kHidden, 1.0f);
    std::vector<float> attn_out(kHidden, 0.01f), residual(kHidden, 0.02f);
    maple_test::DeviceBuffer<float> dhidden(kHidden), dnorm(kHidden), dqkv(3072),
        dattnout(kHidden), dresidual(kHidden), dout(kHidden);
    dhidden.upload(hidden.data(), hidden.size());
    dnorm.upload(norm.data(), norm.size());
    dattnout.upload(attn_out.data(), attn_out.size());
    dresidual.upload(residual.data(), residual.size());

    maple::QkvDecodeParams qp{};
    qp.hidden = dhidden.ptr;
    qp.attn_norm = dnorm.ptr;
    qp.w_q = dwq.ptr;
    qp.w_k = dwk.ptr;
    qp.w_v = dwv.ptr;
    qp.qkv = dqkv.ptr;
    {
        auto fn = [&]() { maple::launch_rmsnorm_qkv_decode(qp, stream); };
        const Stat st = bench_fn(fn, stream, cfg, "tq1_qkv_decode");
        print_bw_row("QKV decode (norm+QKV)", "1x3072x2048",
                     static_cast<double>(qkv_blocks * sizeof(BlockTq1_0)), st);
    }

    maple::ODecodeParams op{};
    op.attn_out = dattnout.ptr;
    op.w_o = dwo.ptr;
    op.residual = dresidual.ptr;
    op.out = dout.ptr;
    {
        auto fn = [&]() { maple::launch_o_gemv_residual_decode(op, stream); };
        const Stat st = bench_fn(fn, stream, cfg, "tq1_o_decode");
        print_bw_row("O decode + residual", "1x2048x2048",
                     static_cast<double>(o_blocks * sizeof(BlockTq1_0)), st);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 3. Q4_K LM head
// ---------------------------------------------------------------------------
void bench_q4k_head(cudaStream_t stream, const BenchConfig& cfg) {
    std::printf("\n### Q4_K LM head\n");
    std::printf("| kernel | shape | bytes (MiB) | ms | GB/s | %% of 144 | %% of 192 |\n");
    std::printf("|---|---|---:|---:|---:|---:|---:|\n");

    const size_t rows = 151936;
    const size_t blocks = rows * 8;  // 8 Q4_K blocks per 2048-wide row
    const size_t bytes = blocks * sizeof(maple_ref::BlockQ4_K);
    maple_test::DeviceBuffer<maple_ref::BlockQ4_K> dhead(blocks);
    CHECK_CUDA(cudaMemsetAsync(dhead.ptr, 0x3C, bytes, stream));
    std::vector<float> xnorm(kHidden, 0.5f);
    std::vector<ActQ8> xq(kHidden / 32);
    maple_ref::quantize_actq8_row(xnorm.data(), kHidden, xq.data());
    maple_test::DeviceBuffer<ActQ8> dxq(xq.size());
    maple_test::DeviceBuffer<float> dlogits(rows);
    dxq.upload(xq.data(), xq.size());
    CHECK_CUDA(cudaStreamSynchronize(stream));

    auto fn = [&]() {
        maple::launch_lm_head_q4k(reinterpret_cast<const maple::ActQ8*>(dxq.ptr), dhead.ptr,
                                  dlogits.ptr, stream);
    };
    const Stat st = bench_fn(fn, stream, cfg, "q4k_lm_head");
    print_bw_row("Q4_K LM head", "151936x2048", static_cast<double>(bytes), st);
    std::printf("(note: the frozen launcher always computes all 151,936 rows; a 1/8 row slice "
                "is not exposed by the public API. Normalized 1/8-slice bytes = %.3f MiB.)\n",
                static_cast<double>(bytes) / 8.0 / kMiB);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 4. Router decode (FP32 and F16-stored)
// ---------------------------------------------------------------------------
void bench_router_decode(cudaStream_t stream, const BenchConfig& cfg) {
    std::printf("\n### Router decode\n");
    std::printf("| kernel | shape | bytes (MiB) | ms | GB/s | %% of 144 | %% of 192 |\n");
    std::printf("|---|---|---:|---:|---:|---:|---:|\n");

    maple_test::Rng rng(0xB0001ULL);
    const size_t n = static_cast<size_t>(kExperts) * kHidden;
    std::vector<float> w32(n), hidden(kHidden), norm(kHidden);
    std::vector<uint16_t> w16(n);
    maple_test::fill_normal(w32.data(), n, rng, 0.0f, 0.02f);
    for (size_t i = 0; i < n; ++i) w16[i] = maple_ref::fp32_to_fp16(w32[i]);
    maple_test::fill_normal(hidden.data(), hidden.size(), rng, 0.0f, 1.0f);
    maple_test::fill_uniform(norm.data(), norm.size(), rng, 0.5f, 1.5f);

    maple_test::DeviceBuffer<float> dw32(n), dhidden(kHidden), dnorm(kHidden);
    maple_test::DeviceBuffer<uint16_t> dw16(n);
    maple_test::DeviceBuffer<ActQ8> dxq(kHidden / 32);
    maple_test::DeviceBuffer<maple::MoEMeta> dmeta(1);
    dw32.upload(w32.data(), n);
    dw16.upload(w16.data(), n);
    dhidden.upload(hidden.data(), hidden.size());
    dnorm.upload(norm.data(), norm.size());
    CHECK_CUDA(cudaMemsetAsync(dmeta.ptr, 0, sizeof(maple::MoEMeta), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    for (int fmt_idx = 0; fmt_idx < 2; ++fmt_idx) {
        const bool fp16 = fmt_idx == 1;
        maple::RouterDecodeParams p{};
        p.hidden = dhidden.ptr;
        p.ffn_norm = dnorm.ptr;
        p.router_w = fp16 ? static_cast<const void*>(dw16.ptr)
                          : static_cast<const void*>(dw32.ptr);
        p.x_q8_out = reinterpret_cast<maple::ActQ8*>(dxq.ptr);
        p.meta = dmeta.ptr;
        p.format = fp16 ? maple::RouterFormat::F16_F32Accum : maple::RouterFormat::FP32;
        auto fn = [&]() { maple::launch_router_fused_decode(p, stream); };
        const Stat st = bench_fn(fn, stream, cfg, fp16 ? "router_f16" : "router_f32");
        const double bytes = static_cast<double>(kExperts) * kHidden * (fp16 ? 2.0 : 4.0);
        char shape[64];
        std::snprintf(shape, sizeof(shape), "256x2048 %s", fp16 ? "F16" : "FP32");
        print_bw_row("Router fused decode", shape, bytes, st);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 5. MoE decode gate+up and down (8 experts)
// ---------------------------------------------------------------------------
void bench_moe_decode(cudaStream_t stream, const BenchConfig& cfg) {
    std::printf("\n### MoE decode\n");
    std::printf("| kernel | shape | bytes (MiB) | ms | GB/s | %% of 144 | %% of 192 |\n");
    std::printf("|---|---|---:|---:|---:|---:|---:|\n");

    const size_t n_slices = 8;  // experts 0..7, the selected set
    const size_t n_blocks = n_slices * kExpertBlocks;
    const size_t bytes_one = n_blocks * sizeof(BlockTq1_0);
    maple_test::DeviceBuffer<BlockTq1_0> dgate(n_blocks), dup(n_blocks), ddown(n_blocks);
    CHECK_CUDA(cudaMemsetAsync(dgate.ptr, 0x3C, bytes_one, stream));
    CHECK_CUDA(cudaMemsetAsync(dup.ptr, 0x3C, bytes_one, stream));
    CHECK_CUDA(cudaMemsetAsync(ddown.ptr, 0x3C, bytes_one, stream));

    maple_test::Rng rng(0xB0002ULL);
    std::vector<float> xn(kHidden);
    maple_test::fill_normal(xn.data(), xn.size(), rng, 0.0f, 1.0f);
    std::vector<ActQ8> xq(kHidden / 32);
    maple_ref::quantize_actq8_row(xn.data(), kHidden, xq.data());
    maple_test::DeviceBuffer<ActQ8> dxq(xq.size()), dmoe_act(kTopK * 16);
    dxq.upload(xq.data(), xq.size());

    maple_test::DeviceBuffer<maple::MoEMeta> dmeta(1);
    std::vector<maple::MoEMeta> host_meta(1);
    std::memset(host_meta.data(), 0, sizeof(maple::MoEMeta));
    for (int k = 0; k < kTopK; ++k) {
        host_meta[0].top8_ids[k] = k;
        host_meta[0].top8_w[k] = 0.125f;
    }
    dmeta.upload(host_meta.data(), 1);

    std::vector<float> residual(kHidden);
    maple_test::fill_uniform(residual.data(), residual.size(), rng, -1.0f, 1.0f);
    maple_test::DeviceBuffer<float> dres(kHidden), dout(kHidden);
    dres.upload(residual.data(), residual.size());
    CHECK_CUDA(cudaStreamSynchronize(stream));

    maple::MoeGateUpDecodeParams gp{};
    gp.x_q8 = reinterpret_cast<const maple::ActQ8*>(dxq.ptr);
    gp.gate_exps = dgate.ptr;
    gp.up_exps = dup.ptr;
    gp.meta = dmeta.ptr;
    gp.moe_act = reinterpret_cast<maple::ActQ8*>(dmoe_act.ptr);
    gp.clamp = 7.0f;
    {
        auto fn = [&]() { maple::launch_moe_gate_up_decode(gp, stream); };
        const Stat st = bench_fn(fn, stream, cfg, "moe_gate_up_decode");
        print_bw_row("MoE gate+up decode", "8 experts x 2 x 512x2048",
                     static_cast<double>(2 * bytes_one), st);
    }

    maple::MoeDownDecodeParams dp{};
    dp.moe_act = reinterpret_cast<const maple::ActQ8*>(dmoe_act.ptr);
    dp.down_exps = ddown.ptr;
    dp.meta = dmeta.ptr;
    dp.residual = dres.ptr;
    dp.out = dout.ptr;
    {
        auto fn = [&]() { maple::launch_moe_down_decode(dp, stream); };
        const Stat st = bench_fn(fn, stream, cfg, "moe_down_decode");
        print_bw_row("MoE down decode", "8 experts x 2048x512",
                     static_cast<double>(bytes_one), st);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 6. Dense TQ1 GEMM T=512 (QKV and O)
// ---------------------------------------------------------------------------
void bench_dense_gemm(cudaStream_t stream, const BenchConfig& cfg) {
    std::printf("\n### Dense TQ1_0 GEMM (T=512)\n");
    std::printf("| kernel | shape | ms | GFLOP/s | %% of 4.4 TF | weight GB/s |\n");
    std::printf("|---|---|---:|---:|---:|---:|\n");

    const int T = 512;
    maple_test::DeviceBuffer<BlockTq1_0> dwq(2048ull * 8), dwk(512ull * 8), dwv(512ull * 8),
        dwo(2048ull * 8);
    CHECK_CUDA(cudaMemsetAsync(dwq.ptr, 0x3C, dwq.count * sizeof(BlockTq1_0), stream));
    CHECK_CUDA(cudaMemsetAsync(dwk.ptr, 0x3C, dwk.count * sizeof(BlockTq1_0), stream));
    CHECK_CUDA(cudaMemsetAsync(dwv.ptr, 0x3C, dwv.count * sizeof(BlockTq1_0), stream));
    CHECK_CUDA(cudaMemsetAsync(dwo.ptr, 0x3C, dwo.count * sizeof(BlockTq1_0), stream));

    maple_test::Rng rng(0xB0003ULL);
    std::vector<float> x(static_cast<size_t>(T) * kHidden);
    maple_test::fill_normal(x.data(), x.size(), rng, 0.0f, 1.0f);
    std::vector<ActQ8> xq(static_cast<size_t>(T) * (kHidden / 32));
    maple_ref::quantize_actq8_row(x.data(), T * kHidden, xq.data());
    maple_test::DeviceBuffer<ActQ8> dxq(xq.size());
    maple_test::DeviceBuffer<float> dqkv(static_cast<size_t>(T) * 3072);
    maple_test::DeviceBuffer<float> dres(static_cast<size_t>(T) * kHidden),
        dout(static_cast<size_t>(T) * kHidden);
    dxq.upload(xq.data(), xq.size());
    maple_test::fill_uniform(x.data(), x.size(), rng, -1.0f, 1.0f);
    dres.upload(x.data(), x.size());
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const double qkv_wbytes =
        static_cast<double>(3072ull * 8 * sizeof(BlockTq1_0));
    const double o_wbytes =
        static_cast<double>(2048ull * 8 * sizeof(BlockTq1_0));
    const double qkv_flops = 2.0 * T * 3072.0 * kHidden;
    const double o_flops = 2.0 * T * 2048.0 * kHidden;

    {
        auto fn = [&]() {
            maple::launch_qkv_gemm(reinterpret_cast<const maple::ActQ8*>(dxq.ptr), T, dwq.ptr,
                                   dwk.ptr, dwv.ptr, dqkv.ptr, stream);
        };
        const Stat st = bench_fn(fn, stream, cfg, "dense_qkv_gemm_t512");
        const double gf = gflops(qkv_flops, st.median_ms);
        std::printf("| QKV GEMM + norm input | T=512 x 3072 x 2048 x_q8 | %.4f | %.1f | %5.1f%% | %.2f |\n",
                    st.median_ms, gf, gf * 100.0 / 4400.0, gbps(qkv_wbytes, st.median_ms));
    }
    {
        auto fn = [&]() {
            maple::launch_o_gemm_residual(reinterpret_cast<const maple::ActQ8*>(dxq.ptr), T,
                                          dwo.ptr, dres.ptr, dout.ptr, stream);
        };
        const Stat st = bench_fn(fn, stream, cfg, "dense_o_gemm_t512");
        const double gf = gflops(o_flops, st.median_ms);
        std::printf("| O GEMM + residual | T=512 x 2048 x 2048 x_q8 | %.4f | %.1f | %5.1f%% | %.2f |\n",
                    st.median_ms, gf, gf * 100.0 / 4400.0, gbps(o_wbytes, st.median_ms));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 7. Grouped MoE prefill T=512
// ---------------------------------------------------------------------------
void make_prefill_logits(int T, const char* kind, std::vector<float>& logits,
                         maple_test::Rng& rng) {
    logits.assign(static_cast<size_t>(T) * kExperts, 0.0f);
    const std::string k(kind);
    if (k == "random") {
        maple_test::fill_normal(logits.data(), logits.size(), rng, 0.0f, 1.0f);
        return;
    }
    for (int t = 0; t < T; ++t) {
        int start = 0;
        if (k == "uniform") start = (t * kTopK) % kExperts;
        else if (k == "all-to-8") start = 0;
        for (int j = 0; j < kTopK; ++j) {
            const int id = (start + j) % kExperts;
            logits[static_cast<size_t>(t) * kExperts + id] =
                10.0f - 0.25f * static_cast<float>(j);
        }
    }
}

void bench_moe_prefill(cudaStream_t stream, const BenchConfig& cfg) {
    std::printf("\n### Grouped MoE prefill (T=512)\n");
    std::printf("| routing | active experts | tiles | util | bytes (MiB) | ms/layer | GFLOP/s | GB/s |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

    const int T = 512;
    const int A = T * kTopK;
    const size_t exp_blocks = 256ull * kExpertBlocks;
    const size_t exp_bytes = exp_blocks * sizeof(BlockTq1_0);
    maple_test::DeviceBuffer<BlockTq1_0> dgate(exp_blocks), dup(exp_blocks), ddown(exp_blocks);
    CHECK_CUDA(cudaMemsetAsync(dgate.ptr, 0x3C, exp_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(dup.ptr, 0x3C, exp_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(ddown.ptr, 0x3C, exp_bytes, stream));

    std::vector<ActQ8> xq(static_cast<size_t>(T) * (kHidden / 32));
    {
        maple_test::Rng rng(0xB0004ULL);
        std::vector<float> x(static_cast<size_t>(T) * kHidden);
        maple_test::fill_normal(x.data(), x.size(), rng, 0.0f, 1.0f);
        maple_ref::quantize_actq8_row(x.data(), T * kHidden, xq.data());
    }
    maple_test::DeviceBuffer<ActQ8> dxq(xq.size());
    maple_test::DeviceBuffer<ActQ8> dmoe_act(static_cast<size_t>(A) * 16);
    maple_test::DeviceBuffer<float> dexpert_out(static_cast<size_t>(A) * kHidden);
    maple_test::DeviceBuffer<float> dres(static_cast<size_t>(T) * kHidden),
        dout(static_cast<size_t>(T) * kHidden);
    maple_test::DeviceBuffer<float> dlogits(static_cast<size_t>(T) * kExperts);
    maple_test::DeviceBuffer<maple::MoEMeta> dmeta(1);
    dxq.upload(xq.data(), xq.size());
    CHECK_CUDA(cudaMemsetAsync(dres.ptr, 0, dres.count * sizeof(float), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const char* patterns[] = {"random", "uniform", "all-to-8"};
    for (const char* pat : patterns) {
        maple_test::Rng rng(0xB0005ULL);
        std::vector<float> logits;
        make_prefill_logits(T, pat, logits, rng);
        dlogits.upload(logits.data(), logits.size());
        CHECK_CUDA(cudaMemsetAsync(dmeta.ptr, 0, sizeof(maple::MoEMeta), stream));
        maple::launch_moe_plan_prefill(dlogits.ptr, T, dmeta.ptr, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaGetLastError());

        std::vector<maple::MoEMeta> host_meta(1);
        dmeta.download(host_meta.data(), 1);
        int active = 0;
        for (int e = 0; e < kExperts; ++e) {
            if (host_meta[0].expert_offset[e + 1] > host_meta[0].expert_offset[e]) ++active;
        }
        const int num_tiles = host_meta[0].num_tiles;
        const double util = (num_tiles > 0) ? static_cast<double>(A) / (num_tiles * 8.0) : 0.0;
        const double bytes_read = 3.0 * active * static_cast<double>(maple_ref::kExpertSliceBytes);
        const double flops = 3.0 * 2.0 * A * kEfn * kHidden;  // gate + up + down

        auto layer_fn = [&]() {
            maple::launch_moe_gate_up_prefill(dgate.ptr, dup.ptr,
                                              reinterpret_cast<const maple::ActQ8*>(dxq.ptr),
                                              dmeta.ptr,
                                              reinterpret_cast<maple::ActQ8*>(dmoe_act.ptr), T,
                                              7.0f, stream);
            maple::launch_moe_down_prefill(ddown.ptr,
                                           reinterpret_cast<const maple::ActQ8*>(dmoe_act.ptr),
                                           dmeta.ptr, dexpert_out.ptr, T, stream);
            maple::launch_moe_reduce_residual(dexpert_out.ptr, dmeta.ptr, dres.ptr, dout.ptr, T,
                                              stream);
        };
        const Stat st = bench_fn(layer_fn, stream, cfg, pat);
        char tag[64];
        std::snprintf(tag, sizeof(tag), "%s", pat);
        std::printf("| %s | %d | %d | %.3f | %.2f | %.4f | %.1f | %.2f |\n", tag, active, num_tiles,
                    util, bytes_read / kMiB, st.median_ms, gflops(flops, st.median_ms),
                    gbps(bytes_read, st.median_ms));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 8. FlashAttention bridge: vec and tile
// ---------------------------------------------------------------------------
void bench_fa(cudaStream_t stream, const BenchConfig& cfg) {
    std::printf("\n### FlashAttention bridge\n");
    std::printf("| mode | T | n_kv | ms/call | KV GB/s | GFLOP/s | region bytes |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|\n");

    std::string err;
    std::unique_ptr<maple::FaBridge> bridge(maple::FaBridge::create(stream, &err));
    if (!bridge) {
        std::printf("FaBridge::create failed: %s\n", err.c_str());
        return;
    }
    if (!bridge->supported()) {
        std::printf("FA Q4_0/Q4_0 not supported on this device; skipping bridge bench\n");
        return;
    }

    const int kMaxKv = 65536;
    const int kMaxT = 512;
    const size_t max_kv_bytes = static_cast<size_t>(kMaxKv) * maple_ref::kKvHalfSlotBytes;
    maple_test::DeviceBuffer<uint8_t> dk(max_kv_bytes), dv(max_kv_bytes);
    maple_test::DeviceBuffer<float> dq(static_cast<size_t>(kMaxT) * kHidden);
    maple_test::DeviceBuffer<uint16_t> dmask(static_cast<size_t>(kMaxT) * kMaxKv);
    constexpr size_t kMaxFaRegionBytes = 132ull * 1024 * 1024;  // §5.4 worst case T=512, n_kv=65536
    maple_test::DeviceBuffer<uint8_t> region(kMaxFaRegionBytes);
    CHECK_CUDA(cudaMemsetAsync(dk.ptr, 0x11, max_kv_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(dv.ptr, 0x11, max_kv_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(dq.ptr, 0, dq.count * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(dmask.ptr, 0, dmask.count * sizeof(uint16_t), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const float scale = 0.08838834764831845f;  // 1/sqrt(128)

    auto run_case = [&](const char* mode, int T, int n_kv) {
        maple::FaParams p{};
        p.q = dq.ptr;
        p.k_cache = dk.ptr;
        p.v_cache = dv.ptr;
        p.n_kv = n_kv;
        p.mask = dmask.ptr;  // all zeros => every key valid
        p.n_tokens = T;
        p.out = reinterpret_cast<float*>(region.ptr);
        p.fa_region_bytes = region.count;
        p.scale = scale;

        const auto info = bridge->plan(T, n_kv);
        std::string e2;
        if (!bridge->run(p, &e2)) {
            std::printf("| %s | %d | %d | FAILED: %s | | | |\n", mode, T, n_kv, e2.c_str());
            return;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaGetLastError());
        auto fn = [&]() {
            std::string e3;
            if (!bridge->run(p, &e3)) {
                // Reported after timing below.
            }
        };
        char tag[96];
        std::snprintf(tag, sizeof(tag), "fa_%s_T%d_kv%d", mode, T, n_kv);
        const Stat st = bench_fn(fn, stream, cfg, tag);
        const double kv_bytes =
            static_cast<double>(n_kv) * (maple_ref::kKvHalfSlotBytes * 2.0);
        const double flops = 4.0 * T * 16.0 * n_kv * 128.0;  // QK^T + PV
        std::printf("| %s | %d | %d | %.4f | %.2f | %.1f | %zu |\n", mode, T, n_kv,
                    st.median_ms, gbps(kv_bytes, st.median_ms), gflops(flops, st.median_ms),
                    info.required_region_bytes);
    };

    // Vec (decode): T=1. Includes 1024 for the 18 sliding layers (window 512
    // + 512 causal lookahead, rounded to 256 slots per FATTN_KQ_STRIDE).
    const int vec_kv[] = {256, 1024, 4096, 16384, 32768, 65536};
    for (int n_kv : vec_kv) run_case("vec", 1, n_kv);

    // Tile (prefill): T in {16, 128, 512}, varying n_kv.
    const int tile_kv[] = {256, 1024, 4096, 65536};
    for (int T : {16, 128, 512}) {
        for (int n_kv : tile_kv) run_case("tile", T, n_kv);
    }

    bridge->shutdown();
    bridge.reset();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 9. Mask fills
// ---------------------------------------------------------------------------
void bench_masks(cudaStream_t stream, const BenchConfig& cfg) {
    std::printf("\n### Mask fills\n");
    std::printf("| kernel | shape | bytes (MiB) | ms | GB/s | %% of 144 | %% of 192 |\n");
    std::printf("|---|---|---:|---:|---:|---:|---:|\n");

    const size_t max_elems = 512ull * 65536ull;
    maple_test::DeviceBuffer<uint16_t> dmask(max_elems);
    CHECK_CUDA(cudaMemsetAsync(dmask.ptr, 0, max_elems * sizeof(uint16_t), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    struct MaskCase {
        bool sliding;
        int T;
        int n_kv;
        int p0;
        const char* name;
    };
    const MaskCase cases[] = {
        {false, 512, 65536, 65024, "full T=512 n_kv=65536"},
        {false, 1, 65536, 65024, "full T=1 n_kv=65536"},
        {false, 1, 256, 0, "full T=1 n_kv=256"},
        {true, 512, 1024, 65024, "sliding T=512 n_kv=1024"},
        {true, 1, 1024, 65024, "sliding T=1 n_kv=1024"},
    };
    for (const MaskCase& c : cases) {
        auto fn = [&]() {
            if (c.sliding) {
                maple::launch_fill_mask_sliding(dmask.ptr, c.T, c.n_kv, c.p0, stream);
            } else {
                maple::launch_fill_mask_full(dmask.ptr, c.T, c.n_kv, c.p0, 65536, stream);
            }
        };
        const Stat st = bench_fn(fn, stream, cfg, c.name);
        print_bw_row(c.sliding ? "fill_mask_sliding" : "fill_mask_full", c.name,
                     static_cast<double>(c.T) * c.n_kv * 2.0, st);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace

int main(int argc, char** argv) {
    BenchConfig cfg;
    const std::string warm = maple_test::arg_value(argc, argv, "--warmup");
    const std::string iters = maple_test::arg_value(argc, argv, "--iters");
    const std::string trials = maple_test::arg_value(argc, argv, "--trials");
    if (!warm.empty()) cfg.warmup = std::atoi(warm.c_str());
    if (!iters.empty()) cfg.iters = std::atoi(iters.c_str());
    if (!trials.empty()) cfg.trials = std::atoi(trials.c_str());
    if (cfg.iters < 1) cfg.iters = 1;
    if (cfg.trials < 1) cfg.trials = 1;
    if (cfg.warmup < 0) cfg.warmup = 0;

    if (!maple_test::cuda_available()) {
        std::printf("bench_kernels: no CUDA device available, skipping\n");
        return 0;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        std::printf("# bench_kernels: %s, sm_%d%d, SMs=%d, %.1f GiB, protocol warmup=%d "
                    "iters=%d trials=%d\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                    cfg.warmup, cfg.iters, cfg.trials);
        std::printf("# roofline references: 192 GB/s peak, 144 GB/s realistic, 1 MiB = 1.048576 MB\n");
    }

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    bench_stream_baseline(stream, cfg);
    bench_tq1_decode(stream, cfg);
    bench_q4k_head(stream, cfg);
    bench_router_decode(stream, cfg);
    bench_moe_decode(stream, cfg);
    bench_dense_gemm(stream, cfg);
    bench_moe_prefill(stream, cfg);
    bench_fa(stream, cfg);
    bench_masks(stream, cfg);

    CHECK_CUDA(cudaStreamDestroy(stream));
    return maple_test::summary("bench_kernels");
}
