#include "weights.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace maple {
namespace {

constexpr uint32_t kTypeF32 = 0;
constexpr uint32_t kTypeF16 = 1;
constexpr uint32_t kTypeQ4K = 12;
constexpr uint32_t kTypeTQ1_0 = 34;

constexpr uint64_t kOutputNormBytes = 8192;
constexpr uint64_t kLmHeadRowBytesQ4K = 1152; // 2048/256 blocks x 144 B (Q4_K)
constexpr uint64_t kLmHeadRowBytesTQ1 = 432;  // 2048/256 blocks x 54 B (TQ1_0)
constexpr uint64_t kAttnNormBytes = 8192;
constexpr uint64_t kQkNormBytes = 512;
constexpr uint64_t kAttnQBytes = 884736;
constexpr uint64_t kAttnKBytes = 221184;
constexpr uint64_t kAttnVBytes = 221184;
constexpr uint64_t kAttnOBytes = 884736;
constexpr uint64_t kRouterF32Bytes = 2097152;
constexpr uint64_t kRouterF16Bytes = 1048576;
constexpr uint64_t kExpertMatrixBytes = 56623104; // kExpertSliceBytes

struct LayerLayout {
    uint64_t attn_norm = 0;
    uint64_t ffn_norm = 0;
    uint64_t attn_q_norm = 0;
    uint64_t attn_k_norm = 0;
    uint64_t attn_q = 0;
    uint64_t attn_k = 0;
    uint64_t attn_v = 0;
    uint64_t attn_output = 0;
    uint64_t router = 0;
    uint64_t gate_exps = 0;
    uint64_t up_exps = 0;
    uint64_t down_exps = 0;
    uint64_t total = 0;
};

LayerLayout layer_layout(RouterFormat fmt) {
    LayerLayout l;
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> uint64_t {
        uint64_t p = off;
        off += bytes;
        return p;
    };
    l.attn_norm = take(kAttnNormBytes);
    l.ffn_norm = take(kAttnNormBytes);
    l.attn_q_norm = take(kQkNormBytes);
    l.attn_k_norm = take(kQkNormBytes);
    l.attn_q = take(kAttnQBytes);
    l.attn_k = take(kAttnKBytes);
    l.attn_v = take(kAttnVBytes);
    l.attn_output = take(kAttnOBytes);
    l.router = take(fmt == RouterFormat::F16_F32Accum ? kRouterF16Bytes : kRouterF32Bytes);
    l.gate_exps = take(kExpertMatrixBytes);
    l.up_exps = take(kExpertMatrixBytes);
    l.down_exps = take(kExpertMatrixBytes);
    l.total = off;
    return l;
}

// IEEE binary32 -> binary16, round to nearest even.
uint16_t f32_to_f16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs = x & 0x7FFFFFFFu;
    if (abs >= 0x7F800000u) {
        if (abs > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                        // Inf
    }
    if (abs >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);    // >= 65536 -> Inf
    if (abs < 0x38800000u) {
        if (abs < 0x33000000u) return static_cast<uint16_t>(sign);           // < 2^-25 -> 0
        const uint32_t exp = abs >> 23;
        uint32_t mant = (abs & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - exp;
        uint32_t q = 0;
        if (shift < 32u) {
            const uint32_t mask = (1u << shift) - 1u;
            const uint32_t rem = mant & mask;
            q = mant >> shift;
            const uint32_t half = 1u << (shift - 1u);
            if (rem > half || (rem == half && (q & 1u))) ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t exp = (abs >> 23) - 127u + 15u;
    const uint32_t mant = abs & 0x7FFFFFu;
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0;
            ++exp;
        }
    }
    if (exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (exp << 10) | hm);
}

bool check_tensor(const GgufFile& gguf, const std::string& name, uint32_t type,
                  uint32_t ndim, int64_t ne0, int64_t ne1, int64_t ne2,
                  uint64_t nbytes, const GgufFile::Tensor** out, std::string* err) {
    const GgufFile::Tensor* t = gguf.find(name.c_str());
    if (!t) {
        if (err) *err = "missing tensor '" + name + "'";
        return false;
    }
    if (t->type != type) {
        if (err) *err = "tensor '" + name + "' has unexpected type id " + std::to_string(t->type);
        return false;
    }
    if (t->n_dims != ndim) {
        if (err) *err = "tensor '" + name + "' has unexpected n_dims " + std::to_string(t->n_dims);
        return false;
    }
    if (t->ne[0] != ne0 || (ndim > 1 && t->ne[1] != ne1) || (ndim > 2 && t->ne[2] != ne2)) {
        if (err) *err = "tensor '" + name + "' has unexpected dimensions";
        return false;
    }
    if (t->nbytes != nbytes) {
        if (err) *err = "tensor '" + name + "' has unexpected byte size " + std::to_string(t->nbytes);
        return false;
    }
    if (out) *out = t;
    return true;
}

bool upload_tensor(const GgufFile& gguf, const GgufFile::Tensor& t, uint8_t* dst, std::string* err) {
    const uint8_t* src = gguf.tensor_data(t);
    cudaError_t e = cudaMemcpy(dst, src, static_cast<size_t>(t.nbytes), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        if (err) *err = "cudaMemcpy(upload '" + t.name + "') failed: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool upload_router_f16(const GgufFile& gguf, const GgufFile::Tensor& t, uint8_t* dst, std::string* err) {
    constexpr int kRows = kNumExperts;      // 256 rows of 2048 F32 values
    constexpr int kCols = kHiddenSize;
    constexpr int kChunkRows = 32;          // 32 * 2048 * 4 = 256 KiB F32 -> 128 KiB F16
    const float* src = reinterpret_cast<const float*>(gguf.tensor_data(t));
    std::vector<uint16_t> tmp(static_cast<size_t>(kChunkRows) * kCols);
    for (int r0 = 0; r0 < kRows; r0 += kChunkRows) {
        const int rows = (r0 + kChunkRows <= kRows) ? kChunkRows : (kRows - r0);
        const float* s = src + static_cast<size_t>(r0) * kCols;
        for (int i = 0; i < rows * kCols; ++i) {
            tmp[static_cast<size_t>(i)] = f32_to_f16(s[i]);
        }
        uint8_t* d = dst + static_cast<size_t>(r0) * kCols * sizeof(uint16_t);
        cudaError_t e = cudaMemcpy(d, tmp.data(),
                                   static_cast<size_t>(rows) * kCols * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            if (err) *err = std::string("cudaMemcpy(upload router FP16) failed: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

uint64_t lm_head_bytes_for(const ModelConfig& cfg, bool output_is_tq1) {
    const uint64_t rows = static_cast<uint64_t>(cfg.n_vocab > 0 ? cfg.n_vocab : kVocabSize);
    return rows * (output_is_tq1 ? kLmHeadRowBytesTQ1 : kLmHeadRowBytesQ4K);
}

} // namespace

bool detect_output_is_tq1(const GgufFile& gguf, bool* is_tq1, std::string* err) {
    if (!is_tq1) {
        if (err) *err = "detect_output_is_tq1: null output";
        return false;
    }
    const GgufFile::Tensor* t = gguf.find("output.weight");
    if (!t) {
        if (err) *err = "missing tensor 'output.weight'";
        return false;
    }
    if (t->type == kTypeQ4K) {
        *is_tq1 = false;
        return true;
    }
    if (t->type == kTypeTQ1_0) {
        *is_tq1 = true;
        return true;
    }
    if (err) {
        *err = "tensor 'output.weight' has unsupported type id " + std::to_string(t->type) +
               " (expected 12 Q4_K or 34 TQ1_0)";
    }
    return false;
}

WeightPlan plan_weights(const ModelConfig& cfg, RouterFormat fmt, bool output_is_tq1) {
    WeightPlan p;
    const LayerLayout ll = layer_layout(fmt);
    const uint64_t n_layers = static_cast<uint64_t>(cfg.n_layer > 0 ? cfg.n_layer : kNumLayers);
    p.lm_head_bytes = lm_head_bytes_for(cfg, output_is_tq1);
    p.layers_bytes = n_layers * ll.total;
    p.total_bytes = p.lm_head_bytes + kOutputNormBytes + p.layers_bytes;
    return p;
}

bool upload_weights(const GgufFile& gguf, const ModelConfig& cfg, RouterFormat fmt,
                    uint8_t** device_arena, ModelWeights* out, std::string* err) {
    if (!device_arena || !out) {
        if (err) *err = "upload_weights: null output";
        return false;
    }
    if (cfg.n_layer <= 0 || cfg.n_layer > kNumLayers) {
        if (err) *err = "upload_weights: unsupported n_layer " + std::to_string(cfg.n_layer);
        return false;
    }

    const GgufFile::Tensor* t_lm_head = nullptr;
    const GgufFile::Tensor* t_out_norm = nullptr;
    const GgufFile::Tensor* t_embd = nullptr;
    bool output_is_tq1 = false;
    if (!detect_output_is_tq1(gguf, &output_is_tq1, err)) return false;
    const uint64_t lm_head_bytes = lm_head_bytes_for(cfg, output_is_tq1);
    if (!check_tensor(gguf, "output.weight", output_is_tq1 ? kTypeTQ1_0 : kTypeQ4K,
                      2, kHiddenSize, cfg.n_vocab, 0, lm_head_bytes, &t_lm_head, err)) {
        return false;
    }
    if (!check_tensor(gguf, "output_norm.weight", kTypeF32, 1, kHiddenSize, 0, 0,
                      kOutputNormBytes, &t_out_norm, err)) return false;
    if (!check_tensor(gguf, "token_embd.weight", kTypeF16, 2, kHiddenSize, cfg.n_vocab, 0,
                      static_cast<uint64_t>(cfg.n_vocab) * kHiddenSize * 2, &t_embd, err)) {
        return false;
    }

    struct LayerTensors {
        const GgufFile::Tensor* attn_norm;
        const GgufFile::Tensor* ffn_norm;
        const GgufFile::Tensor* attn_q_norm;
        const GgufFile::Tensor* attn_k_norm;
        const GgufFile::Tensor* attn_q;
        const GgufFile::Tensor* attn_k;
        const GgufFile::Tensor* attn_v;
        const GgufFile::Tensor* attn_output;
        const GgufFile::Tensor* router;
        const GgufFile::Tensor* gate_exps;
        const GgufFile::Tensor* up_exps;
        const GgufFile::Tensor* down_exps;
    };
    std::vector<LayerTensors> lt(static_cast<size_t>(cfg.n_layer));
    for (int l = 0; l < cfg.n_layer; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        LayerTensors& x = lt[static_cast<size_t>(l)];
        if (!check_tensor(gguf, pre + "attn_norm.weight", kTypeF32, 1, kHiddenSize, 0, 0,
                          kAttnNormBytes, &x.attn_norm, err)) return false;
        if (!check_tensor(gguf, pre + "ffn_norm.weight", kTypeF32, 1, kHiddenSize, 0, 0,
                          kAttnNormBytes, &x.ffn_norm, err)) return false;
        if (!check_tensor(gguf, pre + "attn_q_norm.weight", kTypeF32, 1, kHeadDim, 0, 0,
                          kQkNormBytes, &x.attn_q_norm, err)) return false;
        if (!check_tensor(gguf, pre + "attn_k_norm.weight", kTypeF32, 1, kHeadDim, 0, 0,
                          kQkNormBytes, &x.attn_k_norm, err)) return false;
        if (!check_tensor(gguf, pre + "attn_q.weight", kTypeTQ1_0, 2, kHiddenSize, kHiddenSize, 0,
                          kAttnQBytes, &x.attn_q, err)) return false;
        if (!check_tensor(gguf, pre + "attn_k.weight", kTypeTQ1_0, 2, kHiddenSize, kNumKvHeads * kHeadDim, 0,
                          kAttnKBytes, &x.attn_k, err)) return false;
        if (!check_tensor(gguf, pre + "attn_v.weight", kTypeTQ1_0, 2, kHiddenSize, kNumKvHeads * kHeadDim, 0,
                          kAttnVBytes, &x.attn_v, err)) return false;
        if (!check_tensor(gguf, pre + "attn_output.weight", kTypeTQ1_0, 2, kHiddenSize, kHiddenSize, 0,
                          kAttnOBytes, &x.attn_output, err)) return false;
        if (!check_tensor(gguf, pre + "ffn_gate_inp.weight", kTypeF32, 2, kHiddenSize, kNumExperts, 0,
                          kRouterF32Bytes, &x.router, err)) return false;
        if (!check_tensor(gguf, pre + "ffn_gate_exps.weight", kTypeTQ1_0, 3, kHiddenSize, kExpertFfn, kNumExperts,
                          kExpertMatrixBytes, &x.gate_exps, err)) return false;
        if (!check_tensor(gguf, pre + "ffn_up_exps.weight", kTypeTQ1_0, 3, kHiddenSize, kExpertFfn, kNumExperts,
                          kExpertMatrixBytes, &x.up_exps, err)) return false;
        if (!check_tensor(gguf, pre + "ffn_down_exps.weight", kTypeTQ1_0, 3, kExpertFfn, kHiddenSize, kNumExperts,
                          kExpertMatrixBytes, &x.down_exps, err)) return false;
    }

    const WeightPlan wp = plan_weights(cfg, fmt, output_is_tq1);
    const LayerLayout ll = layer_layout(fmt);
    void* arena = nullptr;
    cudaError_t e = cudaMalloc(&arena, static_cast<size_t>(wp.total_bytes));
    if (e != cudaSuccess) {
        if (err) *err = std::string("cudaMalloc(weight arena) failed: ") + cudaGetErrorString(e);
        return false;
    }
    uint8_t* base = static_cast<uint8_t*>(arena);
    auto cleanup = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        cudaFree(base);
        return false;
    };

    uint64_t off = 0;
    uint8_t* lm_head_dst = base + off;
    off += wp.lm_head_bytes;
    uint8_t* out_norm_dst = base + off;
    off += kOutputNormBytes;

    if (!upload_tensor(gguf, *t_lm_head, lm_head_dst, err)) return cleanup("upload failed");
    if (!upload_tensor(gguf, *t_out_norm, out_norm_dst, err)) return cleanup("upload failed");

    ModelWeights mw{};
    mw.token_embd_host = reinterpret_cast<const uint16_t*>(gguf.tensor_data(*t_embd));
    mw.lm_head = lm_head_dst;
    mw.output_norm = reinterpret_cast<const float*>(out_norm_dst);
    mw.router_format = fmt;
    mw.output_is_tq1 = output_is_tq1;

    for (int l = 0; l < cfg.n_layer; ++l) {
        const LayerTensors& x = lt[static_cast<size_t>(l)];
        uint8_t* lbase = base + off;
        LayerWeights& lw = mw.layers[l];
        lw.attn_norm = reinterpret_cast<const float*>(lbase + ll.attn_norm);
        lw.ffn_norm = reinterpret_cast<const float*>(lbase + ll.ffn_norm);
        lw.attn_q_norm = reinterpret_cast<const float*>(lbase + ll.attn_q_norm);
        lw.attn_k_norm = reinterpret_cast<const float*>(lbase + ll.attn_k_norm);
        lw.attn_q = lbase + ll.attn_q;
        lw.attn_k = lbase + ll.attn_k;
        lw.attn_v = lbase + ll.attn_v;
        lw.attn_output = lbase + ll.attn_output;
        lw.router = lbase + ll.router;
        lw.gate_exps = lbase + ll.gate_exps;
        lw.up_exps = lbase + ll.up_exps;
        lw.down_exps = lbase + ll.down_exps;

        if (!upload_tensor(gguf, *x.attn_norm, lbase + ll.attn_norm, err)) return cleanup("upload failed");
        if (!upload_tensor(gguf, *x.ffn_norm, lbase + ll.ffn_norm, err)) return cleanup("upload failed");
        if (!upload_tensor(gguf, *x.attn_q_norm, lbase + ll.attn_q_norm, err)) return cleanup("upload failed");
        if (!upload_tensor(gguf, *x.attn_k_norm, lbase + ll.attn_k_norm, err)) return cleanup("upload failed");
        if (!upload_tensor(gguf, *x.attn_q, lbase + ll.attn_q, err)) return cleanup("upload failed");
        if (!upload_tensor(gguf, *x.attn_k, lbase + ll.attn_k, err)) return cleanup("upload failed");
        if (!upload_tensor(gguf, *x.attn_v, lbase + ll.attn_v, err)) return cleanup("upload failed");
        if (!upload_tensor(gguf, *x.attn_output, lbase + ll.attn_output, err)) return cleanup("upload failed");
        if (fmt == RouterFormat::F16_F32Accum) {
            if (!upload_router_f16(gguf, *x.router, lbase + ll.router, err)) return cleanup("upload failed");
        } else {
            if (!upload_tensor(gguf, *x.router, lbase + ll.router, err)) return cleanup("upload failed");
        }
        if (!upload_tensor(gguf, *x.gate_exps, lbase + ll.gate_exps, err)) return cleanup("upload failed");
        if (!upload_tensor(gguf, *x.up_exps, lbase + ll.up_exps, err)) return cleanup("upload failed");
        if (!upload_tensor(gguf, *x.down_exps, lbase + ll.down_exps, err)) return cleanup("upload failed");

        off += ll.total;
    }

    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        return cleanup(std::string("cudaDeviceSynchronize after weight upload failed: ") + cudaGetErrorString(e));
    }

    *device_arena = base;
    *out = mw;
    return true;
}

void free_weights(uint8_t* device_arena) {
    if (device_arena) cudaFree(device_arena);
}

} // namespace maple
