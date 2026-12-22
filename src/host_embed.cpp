#include "host_embed.h"

#include <cstring>

namespace maple {
namespace {

float f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

const float* f16_table() {
    static const struct Table {
        float v[65536];
        Table() {
            for (int i = 0; i < 65536; ++i) v[i] = f16_to_f32_bits(static_cast<uint16_t>(i));
        }
    } table;
    return table.v;
}

} // namespace

bool HostEmbedding::create(const GgufFile& gguf, const ModelConfig& cfg, HostEmbedding* out, std::string* err) {
    if (!out) {
        if (err) *err = "HostEmbedding::create: null output";
        return false;
    }
    const GgufFile::Tensor* t = gguf.find("token_embd.weight");
    if (!t) {
        if (err) *err = "missing tensor 'token_embd.weight'";
        return false;
    }
    if (t->type != 1) {
        if (err) *err = "token_embd.weight is not F16 (type id " + std::to_string(t->type) + ")";
        return false;
    }
    if (t->n_dims != 2 || t->ne[0] != cfg.n_embd || t->ne[1] != cfg.n_vocab) {
        if (err) *err = "token_embd.weight has unexpected dimensions";
        return false;
    }
    const uint64_t expected = static_cast<uint64_t>(cfg.n_vocab) * cfg.n_embd * 2;
    if (t->nbytes != expected) {
        if (err) *err = "token_embd.weight has unexpected byte size";
        return false;
    }
    out->base_ = reinterpret_cast<const uint16_t*>(gguf.tensor_data(*t));
    out->n_vocab_ = cfg.n_vocab;
    out->n_embd_ = cfg.n_embd;
    return true;
}

const uint16_t* HostEmbedding::row_f16(TokenId id) const {
    return base_ + static_cast<size_t>(id) * static_cast<size_t>(n_embd_);
}

void HostEmbedding::gather_f32(const TokenId* ids, int n_tokens, float* dst_host) const {
    const float* table = f16_table();
    for (int t = 0; t < n_tokens; ++t) {
        const uint16_t* src = row_f16(ids[t]);
        float* dst = dst_host + static_cast<size_t>(t) * static_cast<size_t>(n_embd_);
        for (int i = 0; i < n_embd_; ++i) {
            dst[i] = table[src[i]];
        }
    }
}

uint64_t HostEmbedding::bytes() const {
    return static_cast<uint64_t>(n_vocab_) * static_cast<uint64_t>(n_embd_) * 2ull;
}

} // namespace maple
