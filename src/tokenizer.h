#pragma once
#include <memory>
#include <string>
#include <vector>
#include "config.h"
#include "gguf.h"

namespace maple {

class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();
    // Reads tokenizer.ggml.model/tokens/token_type/merges/bos/eos metadata.
    static bool load(const GgufFile& gguf, int n_vocab, Tokenizer* out, std::string* err);
    // GPT-2 BPE with Qwen2-style pre-tokenization. No BOS is added unless the
    // caller prepends config.bos_id manually (add_bos_token == false for Maple).
    bool encode(const std::string& text, std::vector<TokenId>* ids, std::string* err) const;
    std::string decode(const TokenId* ids, int n) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maple
