#include "tokenizer.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace maple {
namespace {

struct Gpt2ByteMap {
    int byte_to_cp[256];
    int cp_to_byte[512];
    Gpt2ByteMap() {
        for (int i = 0; i < 256; ++i) byte_to_cp[i] = -1;
        for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
        bool present[256] = {false};
        auto add = [&](int b) {
            present[b] = true;
            byte_to_cp[b] = b;
        };
        for (int b = 33; b <= 126; ++b) add(b);
        for (int b = 161; b <= 172; ++b) add(b);
        for (int b = 174; b <= 255; ++b) add(b);
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!present[b]) {
                byte_to_cp[b] = 256 + n;
                ++n;
            }
        }
        for (int b = 0; b < 256; ++b) cp_to_byte[byte_to_cp[b]] = b;
    }
};

const Gpt2ByteMap& gpt2_map() {
    static const Gpt2ByteMap m;
    return m;
}

uint32_t utf8_next(const std::string& s, size_t pos, size_t end, size_t* len) {
    const unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) {
        *len = 1;
        return c;
    }
    int n = 0;
    uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) {
        n = 2;
        cp = c & 0x1Fu;
    } else if ((c & 0xF0) == 0xE0) {
        n = 3;
        cp = c & 0x0Fu;
    } else if ((c & 0xF8) == 0xF0) {
        n = 4;
        cp = c & 0x07u;
    } else {
        *len = 1;
        return c;
    }
    if (pos + static_cast<size_t>(n) > end) {
        *len = 1;
        return c;
    }
    for (int k = 1; k < n; ++k) {
        const unsigned char cc = static_cast<unsigned char>(s[pos + static_cast<size_t>(k)]);
        if ((cc & 0xC0) != 0x80) {
            *len = 1;
            return c;
        }
        cp = (cp << 6) | (cc & 0x3Fu);
    }
    *len = static_cast<size_t>(n);
    return cp;
}

void append_utf8(std::string* out, uint32_t cp) {
    if (cp < 0x80) {
        out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// Converts a GPT-2 byte-level unicode string (as stored in the GGUF vocab)
// into its underlying raw byte sequence.
std::string gpt2_decode(const std::string& s) {
    const Gpt2ByteMap& m = gpt2_map();
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 0;
        const uint32_t cp = utf8_next(s, i, s.size(), &len);
        if (cp < 512 && m.cp_to_byte[cp] >= 0) {
            out.push_back(static_cast<char>(m.cp_to_byte[cp]));
        } else {
            append_utf8(&out, cp);
        }
        i += len;
    }
    return out;
}

bool is_letter(uint32_t cp) {
    if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    if (cp >= 0x00C0 && cp <= 0x02AF) {
        return cp != 0x00D7 && cp != 0x00F7;
    }
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek, Cyrillic
    if (cp >= 0x0530 && cp <= 0x06FF) return true; // Armenian, Hebrew, Arabic
    if (cp >= 0x0900 && cp <= 0x0DFF) return true; // Indic
    if (cp >= 0x1E00 && cp <= 0x1FFF) return true; // Latin extended additional
    if (cp >= 0x3040 && cp <= 0x30FF) return true; // Hiragana, Katakana
    if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK unified
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK compatibility
    return false;
}

bool is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0x0966 && cp <= 0x096F) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    return false;
}

bool is_space(uint32_t cp) {
    switch (cp) {
        case ' ': case '\t': case '\n': case '\r': case '\v': case '\f':
        case 0x0085: case 0x00A0: case 0x1680: case 0x2028: case 0x2029:
        case 0x202F: case 0x205F: case 0x3000:
            return true;
        default:
            return (cp >= 0x2000 && cp <= 0x200A);
    }
}

bool is_newline(uint32_t cp) { return cp == '\n' || cp == '\r'; }

struct PairKey {
    std::string a;
    std::string b;
    bool operator==(const PairKey& o) const { return a == o.a && b == o.b; }
};

struct PairHash {
    size_t operator()(const PairKey& p) const {
        const size_t h1 = std::hash<std::string>{}(p.a);
        const size_t h2 = std::hash<std::string>{}(p.b);
        return h1 ^ (h2 * 0x9E3779B97F4A7C15ull + (h1 << 6) + (h1 >> 2));
    }
};

} // namespace

struct Tokenizer::Impl {
    int n_vocab = 0;
    std::vector<std::string> token_bytes;                  // raw bytes per token id
    std::unordered_map<std::string, TokenId> bytes_to_id;  // raw bytes -> id
    std::unordered_map<PairKey, int, PairHash> merge_rank; // pair -> priority
    std::vector<std::pair<std::string, TokenId>> specials; // raw text -> id (desc length)

    void bpe_word(const std::string& word, std::vector<TokenId>* ids) const {
        if (word.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(word.size());
        for (char c : word) syms.emplace_back(1, c);

        for (;;) {
            int best_rank = -1;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merge_rank.find(PairKey{syms[i], syms[i + 1]});
                if (it != merge_rank.end() && (best_rank < 0 || it->second < best_rank)) {
                    best_rank = it->second;
                    best_i = i;
                }
            }
            if (best_rank < 0) break;
            syms[best_i] += syms[best_i + 1];
            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
        }

        for (const std::string& s : syms) {
            auto it = bytes_to_id.find(s);
            if (it != bytes_to_id.end()) {
                ids->push_back(it->second);
            } else if (s.size() == 1) {
                // All 256 single bytes should exist in a byte-level vocab.
                ids->push_back(0);
            } else {
                // Fall back to per-byte tokens if a merged symbol is missing.
                for (char c : s) {
                    auto bit = bytes_to_id.find(std::string(1, c));
                    ids->push_back(bit != bytes_to_id.end() ? bit->second : 0);
                }
            }
        }
    }

    // Qwen2-style pre-tokenization on [begin, end), feeding BPE per segment.
    void encode_plain(const std::string& s, size_t begin, size_t end, std::vector<TokenId>* ids) const {
        auto emit = [&](size_t a, size_t b) {
            if (b > a) bpe_word(s.substr(a, b - a), ids);
        };
        size_t i = begin;
        while (i < end) {
            // (a) Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (s[i] == '\'') {
                auto lower = [&](size_t k) -> char {
                    if (k >= end) return 0;
                    char c = s[k];
                    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
                };
                const char c1 = lower(i + 1);
                const char c2 = lower(i + 2);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    emit(i, i + 2);
                    i += 2;
                    continue;
                }
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    emit(i, i + 3);
                    i += 3;
                    continue;
                }
            }

            // (b) [^\r\n\p{L}\p{N}]?\p{L}+
            {
                size_t len = 0;
                const uint32_t cp = utf8_next(s, i, end, &len);
                if (is_letter(cp)) {
                    size_t j = i + len;
                    while (j < end) {
                        size_t l2 = 0;
                        const uint32_t c2 = utf8_next(s, j, end, &l2);
                        if (!is_letter(c2)) break;
                        j += l2;
                    }
                    emit(i, j);
                    i = j;
                    continue;
                }
                if (!is_newline(cp) && !is_number(cp)) {
                    const size_t k = i + len;
                    if (k < end) {
                        size_t l2 = 0;
                        const uint32_t c2 = utf8_next(s, k, end, &l2);
                        if (is_letter(c2)) {
                            size_t j = k + l2;
                            while (j < end) {
                                size_t l3 = 0;
                                const uint32_t c3 = utf8_next(s, j, end, &l3);
                                if (!is_letter(c3)) break;
                                j += l3;
                            }
                            emit(i, j);
                            i = j;
                            continue;
                        }
                    }
                }
            }

            // (c) \p{N} (single number character)
            {
                size_t len = 0;
                const uint32_t cp = utf8_next(s, i, end, &len);
                if (is_number(cp)) {
                    emit(i, i + len);
                    i += len;
                    continue;
                }
            }

            // (d)  ?[^\s\p{L}\p{N}]+[\r\n]*
            {
                size_t j = i;
                if (s[j] == ' ') ++j;
                size_t k = j;
                size_t count = 0;
                while (k < end) {
                    size_t len = 0;
                    const uint32_t cp = utf8_next(s, k, end, &len);
                    if (is_space(cp) || is_letter(cp) || is_number(cp)) break;
                    k += len;
                    ++count;
                }
                if (count > 0) {
                    while (k < end && (s[k] == '\r' || s[k] == '\n')) ++k;
                    emit(i, k);
                    i = k;
                    continue;
                }
            }

            // (e) \s*[\r\n]+ : whitespace through the end of the last newline run
            {
                size_t k = i;
                size_t last_nl_end = 0;
                bool found = false;
                while (k < end) {
                    size_t len = 0;
                    const uint32_t cp = utf8_next(s, k, end, &len);
                    if (!is_space(cp)) break;
                    if (is_newline(cp)) {
                        size_t run = k;
                        while (run < end && (s[run] == '\r' || s[run] == '\n')) ++run;
                        last_nl_end = run;
                        found = true;
                        k = run;
                    } else {
                        k += len;
                    }
                }
                if (found) {
                    emit(i, last_nl_end);
                    i = last_nl_end;
                    continue;
                }
            }

            // (f) \s+(?!\S) and (g) \s+
            {
                size_t k = i;
                size_t last_cp_start = i;
                while (k < end) {
                    size_t len = 0;
                    const uint32_t cp = utf8_next(s, k, end, &len);
                    if (!is_space(cp)) break;
                    last_cp_start = k;
                    k += len;
                }
                if (k > i) {
                    if (k == end) {
                        emit(i, k);
                        i = k;
                        continue;
                    }
                    if (last_cp_start > i) {
                        // Greedy \s+(?!\S): leave the last whitespace codepoint for the next match.
                        emit(i, last_cp_start);
                        i = last_cp_start;
                        continue;
                    }
                    // Single whitespace codepoint followed by non-space: \s+ consumes it.
                    emit(i, k);
                    i = k;
                    continue;
                }
            }

            // Fallback: consume one codepoint.
            {
                size_t len = 0;
                (void)utf8_next(s, i, end, &len);
                emit(i, i + len);
                i += len;
            }
        }
    }
};

Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;

bool Tokenizer::load(const GgufFile& gguf, int n_vocab, Tokenizer* out, std::string* err) {
    if (!out) {
        if (err) *err = "Tokenizer::load: null output";
        return false;
    }
    std::string model;
    if (!gguf.get_string("tokenizer.ggml.model", &model)) {
        if (err) *err = "missing tokenizer.ggml.model in GGUF";
        return false;
    }
    if (model != "gpt2") {
        if (err) *err = "unsupported tokenizer.ggml.model '" + model + "' (expected 'gpt2')";
        return false;
    }
    std::vector<std::string> tokens;
    if (!gguf.get_string_array("tokenizer.ggml.tokens", &tokens)) {
        if (err) *err = "missing or invalid tokenizer.ggml.tokens";
        return false;
    }
    if (static_cast<int>(tokens.size()) != n_vocab) {
        if (err) {
            *err = "tokenizer.ggml.tokens size " + std::to_string(tokens.size()) +
                   " does not match vocab size " + std::to_string(n_vocab);
        }
        return false;
    }
    std::vector<uint32_t> token_type;
    const bool has_types = gguf.get_u32_array("tokenizer.ggml.token_type", &token_type);
    if (has_types && static_cast<int>(token_type.size()) != n_vocab) {
        if (err) *err = "tokenizer.ggml.token_type size does not match vocab size";
        return false;
    }

    std::vector<std::string> merges;
    if (!gguf.get_string_array("tokenizer.ggml.merges", &merges)) {
        if (err) *err = "missing or invalid tokenizer.ggml.merges";
        return false;
    }

    auto impl = std::unique_ptr<Impl>(new Impl());
    impl->n_vocab = n_vocab;
    impl->token_bytes.resize(static_cast<size_t>(n_vocab));
    impl->bytes_to_id.reserve(static_cast<size_t>(n_vocab) * 2);
    for (int id = 0; id < n_vocab; ++id) {
        std::string raw = gpt2_decode(tokens[static_cast<size_t>(id)]);
        impl->token_bytes[static_cast<size_t>(id)] = raw;
        impl->bytes_to_id.emplace(raw, static_cast<TokenId>(id));
    }

    impl->merge_rank.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) {
        const std::string& m = merges[i];
        const size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        const std::string a = gpt2_decode(m.substr(0, sp));
        const std::string b = gpt2_decode(m.substr(sp + 1));
        PairKey key{a, b};
        if (impl->merge_rank.find(key) == impl->merge_rank.end()) {
            impl->merge_rank.emplace(std::move(key), static_cast<int>(i));
        }
    }

    if (has_types) {
        for (int id = 0; id < n_vocab; ++id) {
            const uint32_t tt = token_type[static_cast<size_t>(id)];
            // 3 = CONTROL, 4 = USER_DEFINED (special added tokens in Qwen2).
            if (tt == 3 || tt == 4) {
                const std::string& raw = impl->token_bytes[static_cast<size_t>(id)];
                if (!raw.empty()) {
                    impl->specials.emplace_back(raw, static_cast<TokenId>(id));
                }
            }
        }
        std::sort(impl->specials.begin(), impl->specials.end(),
                  [](const std::pair<std::string, TokenId>& a, const std::pair<std::string, TokenId>& b) {
                      if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                      return a.second < b.second;
                  });
    }

    out->impl_ = std::move(impl);
    return true;
}

bool Tokenizer::encode(const std::string& text, std::vector<TokenId>* ids, std::string* err) const {
    if (!ids) {
        if (err) *err = "Tokenizer::encode: null output";
        return false;
    }
    ids->clear();
    if (!impl_) {
        if (err) *err = "Tokenizer::encode: tokenizer not loaded";
        return false;
    }
    if (text.empty()) return true;

    const Impl& im = *impl_;
    size_t seg_start = 0;
    size_t i = 0;
    while (i < text.size()) {
        const std::pair<std::string, TokenId>* match = nullptr;
        if (!im.specials.empty()) {
            for (const auto& sp : im.specials) {
                if (sp.first.size() <= text.size() - i &&
                    text.compare(i, sp.first.size(), sp.first) == 0) {
                    match = &sp;
                    break; // specials sorted by descending length
                }
            }
        }
        if (match) {
            if (i > seg_start) im.encode_plain(text, seg_start, i, ids);
            ids->push_back(match->second);
            i += match->first.size();
            seg_start = i;
        } else {
            ++i;
        }
    }
    if (seg_start < text.size()) im.encode_plain(text, seg_start, text.size(), ids);
    return true;
}

std::string Tokenizer::decode(const TokenId* ids, int n) const {
    std::string out;
    if (!impl_ || !ids || n <= 0) return out;
    const Impl& im = *impl_;
    for (int i = 0; i < n; ++i) {
        const TokenId id = ids[i];
        if (id < 0 || id >= im.n_vocab) continue;
        out += im.token_bytes[static_cast<size_t>(id)];
    }
    return out;
}

} // namespace maple
