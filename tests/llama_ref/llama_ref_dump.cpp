// llama.cpp reference logits dumper (§11.2).
//
// Loads the pinned third_party/llama.cpp model with CUDA, all layers on GPU,
// FlashAttention enabled, Q4_0 K/V caches, n_ctx=65536, n_batch=n_ubatch=512.
// Decodes the prompt in one batch (llama.cpp chunks internally at ubatch),
// then forces each greedy-generated token in turn and records the prompt
// logits plus logits after every generated step in the shared MPLOGv1 binary
// format consumed by tests/scripts/compare_logits.py.
//
// Usage:
//   llama_ref_dump --tokens in.json --steps 64 --out ref.bin
//                  [--model path.gguf] [--max-ctx 65536] [--threads 4]
//
// MPLOGv1 layout must stay byte-identical to tests/bench_model.cpp:
//   char     magic[8] = "MPLOGv1\0"
//   uint32   version = 1
//   int32    n_vocab
//   int32    n_prompt
//   int32    steps
//   int32    n_rows (= steps + 1)
//   int32    reserved[2] = {0, 0}
//   for each row r in [0, n_rows):
//     int32  top5[5]          // descending logit, ties lower token id
//     int32  greedy           // argmax token id (ties lower id)
//     float  logits[n_vocab]
//   int32    greedy_seq[steps]
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifndef MAPLE_MODEL_PATH
#define MAPLE_MODEL_PATH "../../models/maple-preview-TQ1_0-head-Q4_K.gguf"
#endif

namespace {

constexpr int kDefaultMaxCtx = 65536;
constexpr int kDefaultSteps = 64;

#pragma pack(push, 1)
struct DumpHeader {
    char magic[8];
    uint32_t version;
    int32_t n_vocab;
    int32_t n_prompt;
    int32_t steps;
    int32_t n_rows;
    int32_t reserved[2];
};
#pragma pack(pop)
static_assert(sizeof(DumpHeader) == 36, "dump header layout");

const char* arg_value(int argc, char** argv, const char* flag, const char* def) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0 && i + 1 < argc) return argv[i + 1];
        const std::string pref = std::string(flag) + "=";
        if (std::strncmp(argv[i], pref.c_str(), pref.size()) == 0) {
            return argv[i] + pref.size();
        }
    }
    return def;
}

bool arg_present(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return true;
        const std::string pref = std::string(flag) + "=";
        if (std::strncmp(argv[i], pref.c_str(), pref.size()) == 0) return true;
    }
    return false;
}

int argmax_lowest_id(const float* l, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (l[i] > l[best]) best = i;
    }
    return best;
}

// Top-5 ids, descending logit, ties -> lower id first.
void top5_row(const float* logits, int n, int32_t out[5]) {
    int32_t ids[5] = {-1, -1, -1, -1, -1};
    float vals[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    for (int i = 0; i < n; ++i) {
        const float v = logits[i];
        int pos = -1;
        for (int k = 0; k < 5; ++k) {
            if (ids[k] < 0 || v > vals[k]) {
                pos = k;
                break;
            }
        }
        if (pos < 0) continue;
        for (int k = 4; k > pos; --k) {
            ids[k] = ids[k - 1];
            vals[k] = vals[k - 1];
        }
        ids[pos] = i;
        vals[pos] = v;
    }
    for (int k = 0; k < 5; ++k) out[k] = ids[k];
}

// Minimal token-ID JSON parser: {"tokens":[...]} or a bare [...] array.
bool parse_token_json(const std::string& text, std::vector<int32_t>* out) {
    out->clear();
    const char* b = std::strchr(text.c_str(), '[');
    if (!b) return false;
    ++b;
    while (*b) {
        while (*b == ' ' || *b == '\t' || *b == '\n' || *b == '\r' || *b == ',') ++b;
        if (*b == ']') return !out->empty();
        if (*b == '-' || (*b >= '0' && *b <= '9')) {
            char* end = nullptr;
            long v = std::strtol(b, &end, 10);
            if (end == b) return false;
            out->push_back(static_cast<int32_t>(v));
            b = end;
        } else if (*b == '"') {
            ++b;
            while (*b && *b != '"') {
                if (*b == '\\' && b[1]) ++b;
                ++b;
            }
            if (*b) ++b;
        } else {
            ++b;
        }
    }
    return !out->empty();
}

void usage(const char* argv0) {
    std::printf(
        "Usage: %s --tokens <json> --out <file.bin> [options]\n"
        "  --model <gguf>      model path (default: %s)\n"
        "  --tokens <json>     prompt token IDs {\"tokens\":[...]} or [...]\n"
        "  --steps <N>         generated steps (default %d)\n"
        "  --out <file>        output MPLOGv1 binary\n"
        "  --max-ctx <N>       n_ctx (default %d)\n"
        "  --threads <N>       CPU threads for batch (default 4)\n"
        "  --gpu-layers <N>    layers on GPU, 999 = all (default 999)\n",
        argv0, MAPLE_MODEL_PATH, kDefaultSteps, kDefaultMaxCtx);
}

}  // namespace

int main(int argc, char** argv) {
    if (arg_present(argc, argv, "--help") || arg_present(argc, argv, "-h")) {
        usage(argv[0]);
        return 0;
    }
    const std::string model_path = arg_value(argc, argv, "--model", MAPLE_MODEL_PATH);
    const std::string tokens_path = arg_value(argc, argv, "--tokens", "");
    const std::string out_path = arg_value(argc, argv, "--out", "");
    const int steps = std::atoi(arg_value(argc, argv, "--steps", "64"));
    const int max_ctx = std::atoi(arg_value(argc, argv, "--max-ctx", "65536"));
    const int threads = std::atoi(arg_value(argc, argv, "--threads", "4"));
    const int gpu_layers = std::atoi(arg_value(argc, argv, "--gpu-layers", "999"));
    if (tokens_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "llama_ref_dump: --tokens and --out are required\n");
        usage(argv[0]);
        return 1;
    }
    if (steps < 0 || max_ctx <= 0) {
        std::fprintf(stderr, "llama_ref_dump: invalid --steps/--max-ctx\n");
        return 1;
    }

    std::vector<int32_t> prompt;
    {
        std::ifstream f(tokens_path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "llama_ref_dump: cannot read %s\n", tokens_path.c_str());
            return 1;
        }
        const std::string text((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
        if (!parse_token_json(text, &prompt)) {
            std::fprintf(stderr, "llama_ref_dump: failed to parse tokens JSON %s\n",
                         tokens_path.c_str());
            return 1;
        }
    }
    if (static_cast<int>(prompt.size()) + steps > max_ctx) {
        std::fprintf(stderr,
                     "llama_ref_dump: prompt (%zu) + steps (%d) exceeds max_ctx %d\n",
                     prompt.size(), steps, max_ctx);
        return 1;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = gpu_layers;
    mp.check_tensors = false;
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "llama_ref_dump: failed to load model %s\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        std::fprintf(stderr, "llama_ref_dump: invalid vocab size %d\n", n_vocab);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    for (int32_t t : prompt) {
        if (t < 0 || t >= n_vocab) {
            std::fprintf(stderr, "llama_ref_dump: token id %d out of range [0,%d)\n", t,
                         n_vocab);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(max_ctx);
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.type_k = GGML_TYPE_Q4_0;
    cp.type_v = GGML_TYPE_Q4_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.embeddings = false;
    cp.offload_kqv = true;
    cp.no_perf = true;
    cp.swa_full = false;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "llama_ref_dump: llama_init_from_model failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "llama_ref_dump: cannot open output %s\n", out_path.c_str());
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    const int n_rows = steps + 1;
    DumpHeader hdr{};
    std::memcpy(hdr.magic, "MPLOGv1", 8);
    hdr.version = 1;
    hdr.n_vocab = n_vocab;
    hdr.n_prompt = static_cast<int32_t>(prompt.size());
    hdr.steps = steps;
    hdr.n_rows = n_rows;
    hdr.reserved[0] = 0;
    hdr.reserved[1] = 0;
    bool write_ok = std::fwrite(&hdr, sizeof(hdr), 1, f) == 1;

    std::vector<llama_token> batch_tokens(prompt.begin(), prompt.end());
    std::vector<float> row(static_cast<size_t>(n_vocab));
    std::vector<int32_t> seq(static_cast<size_t>(steps));

    // Prompt in one batch (llama.cpp internally chunks at ubatch).
    llama_batch batch = llama_batch_get_one(batch_tokens.data(),
                                            static_cast<int32_t>(batch_tokens.size()));
    int rc = llama_decode(ctx, batch);
    if (rc != 0) {
        std::fprintf(stderr, "llama_ref_dump: prompt llama_decode failed rc=%d\n", rc);
        std::fclose(f);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    {
        const float* l = llama_get_logits_ith(ctx, -1);
        if (!l) {
            std::fprintf(stderr, "llama_ref_dump: no prompt logits\n");
            std::fclose(f);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        std::memcpy(row.data(), l, static_cast<size_t>(n_vocab) * sizeof(float));
    }

    for (int r = 0; r <= steps; ++r) {
        int32_t top5[5];
        const int greedy = argmax_lowest_id(row.data(), n_vocab);
        top5_row(row.data(), n_vocab, top5);
        if (r < steps) seq[static_cast<size_t>(r)] = greedy;
        if (write_ok) {
            write_ok = std::fwrite(top5, sizeof(int32_t), 5, f) == 5 &&
                       std::fwrite(&greedy, sizeof(int32_t), 1, f) == 1 &&
                       std::fwrite(row.data(), sizeof(float), static_cast<size_t>(n_vocab),
                                   f) == static_cast<size_t>(n_vocab);
        }
        if (r == steps) break;
        llama_token tok = greedy;
        llama_batch b1 = llama_batch_get_one(&tok, 1);
        rc = llama_decode(ctx, b1);
        if (rc != 0) {
            std::fprintf(stderr, "llama_ref_dump: decode step %d failed rc=%d\n", r, rc);
            std::fclose(f);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        const float* l = llama_get_logits_ith(ctx, -1);
        if (!l) {
            std::fprintf(stderr, "llama_ref_dump: no logits at step %d\n", r);
            std::fclose(f);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        std::memcpy(row.data(), l, static_cast<size_t>(n_vocab) * sizeof(float));
    }
    if (steps > 0 && write_ok) {
        write_ok = std::fwrite(seq.data(), sizeof(int32_t), static_cast<size_t>(steps), f) ==
                   static_cast<size_t>(steps);
    }
    const bool close_ok = std::fclose(f) == 0;

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (!write_ok || !close_ok) {
        std::fprintf(stderr, "llama_ref_dump: failed writing %s\n", out_path.c_str());
        return 1;
    }
    std::printf("llama_ref_dump: wrote %s (prompt=%zu, steps=%d, rows=%d, first_tokens=",
                out_path.c_str(), prompt.size(), steps, n_rows);
    for (int i = 0; i < std::min(steps, 8); ++i) {
        std::printf("%s%d", i ? "," : "", seq[static_cast<size_t>(i)]);
    }
    std::printf("%s)\n", steps > 8 ? ",..." : "");
    return 0;
}
