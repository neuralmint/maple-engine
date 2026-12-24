#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "chat_template.h"
#include "engine.h"
#include "gguf.h"
#include "http_server.h"
#include "sampler.h"
#include "tokenizer.h"
#include "tui.h"

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [options] [prompt text...]\n"
                 "\n"
                 "Options:\n"
                 "  --model PATH          GGUF model path (default: models/maple-preview-TQ1_0-head-Q4_K.gguf)\n"
                 "  --tokens IDS          prompt as token IDs (comma/space separated); overrides prompt text\n"
                 "  --max-tokens N        maximum tokens to generate (default: 128)\n"
                 "  --temperature F       sampling temperature; 0 = greedy (default: 0)\n"
                 "  --top-k N             MoE top-k experts (1..16; clamped to model n_expert_used, default: GGUF)\n"
                 "  --top-p F             nucleus sampling probability (default: 1.0)\n"
                 "  --min-p F             min-p sampling threshold (default: 0.0)\n"
                 "  --seed N              RNG seed (uint64, default: 0x9E3779B97F4A7C15)\n"
                 "  --router-f16          store router weights as F16 with FP32 accumulation (saves 24 MiB)\n"
                 "  --loop-layers A,B,C   re-run layers with extra virtual KV layers (0..23, max 8)\n"
                 "  --loop-layer L        alias for --loop-layers L (-1 disables)\n"
                 "  --max-context N       context limit in tokens, <= 65536 (default: 65536)\n"
                 "  --print-memory        print the memory plan to stderr\n"
                 "  --bench               print prefill/decode timing to stderr\n"
                 "  --dump-logits [FILE]  write the prompt's final F32 logits (n_vocab floats) to FILE\n"
                 "                        (default: logits.bin)\n"
                 "  --print-tokens        print generated token IDs to stderr\n"
                 "  --debug-sync          synchronize and check after every launch\n"
                 "  --chat                wrap --prompt in the Maple ChatML chat template\n"
                 "  --system TEXT         system message used with --chat\n"
                 "  --no-think            disable thinking mode when using --chat\n"
                 "  --serve               run the OpenAI-compatible HTTP/SSE server\n"
                 "  --setup               run the interactive first-run setup wizard, then serve\n"
                 "  --no-tui              disable the live ANSI TUI (plain stderr request logs);\n"
                 "                        starts the server when no prompt/--bench/--tokens is given\n"
                 "  --host ADDR           server bind address (default: 127.0.0.1)\n"
                 "  --port PORT           server port (default: 8080)\n"
                 "  --model-name NAME     model id reported by the server (default: maple-preview)\n"
                 "  --help                show this help\n"
                 "\n"
                 "Running with no arguments loads ~/.config/maple-engine/config.ini\n"
                 "(running the setup wizard if missing) and starts the live server TUI.\n"
                 "Running with --no-tui and no prompt starts the headless server from config.ini.\n",
                 argv0);
}

bool parse_int64(const char* s, long long* out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    errno = 0;
    long long v = std::strtoll(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    *out = v;
    return true;
}

bool parse_u64(const char* s, uint64_t* out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    *out = static_cast<uint64_t>(v);
    return true;
}

bool parse_float(const char* s, float* out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    errno = 0;
    float v = std::strtof(s, &end);
    if (errno != 0 || !end || *end != '\0') return false;
    *out = v;
    return true;
}

bool parse_token_list(const std::string& s, std::vector<maple::TokenId>* out) {
    out->clear();
    const char* p = s.c_str();
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
        if (!*p) break;
        char* end = nullptr;
        errno = 0;
        long v = std::strtol(p, &end, 10);
        if (end == p || errno != 0 || v < 0 || v > 1000000000L) return false;
        if (*end != '\0' && *end != ',' && *end != ' ' && *end != '\t' && *end != '\n' && *end != '\r') {
            return false;
        }
        out->push_back(static_cast<maple::TokenId>(v));
        p = end;
    }
    return !out->empty();
}

bool parse_loop_layers(const std::string& s, std::vector<int>* out) {
    out->clear();
    const char* p = s.c_str();
    while (*p) {
        while (*p == ' ' || *p == '\t') ++p;
        if (!*p) break;
        char* end = nullptr;
        errno = 0;
        long v = std::strtol(p, &end, 10);
        if (end == p || errno != 0 || v < 0 || v >= maple::kNumLayers) return false;
        if (*end != '\0' && *end != ',' && *end != ' ' && *end != '\t') return false;
        out->push_back(static_cast<int>(v));
        while (*end == ' ' || *end == '\t') ++end;
        if (*end == ',') {
            ++end;
            if (!*end) return false;
        }
        p = end;
    }
    if (out->empty() || out->size() > 8) return false;
    std::sort(out->begin(), out->end());
    out->erase(std::unique(out->begin(), out->end()), out->end());
    return out->size() <= 8;
}

bool dump_logits(const std::string& path, const float* logits, int n_vocab, std::string* err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        *err = "cannot open logits dump file '" + path + "': " + std::strerror(errno);
        return false;
    }
    const size_t n = std::fwrite(logits, sizeof(float), static_cast<size_t>(n_vocab), f);
    const bool ok = (n == static_cast<size_t>(n_vocab));
    const int close_rc = std::fclose(f);
    if (!ok || close_rc != 0) {
        *err = "failed to write logits dump file '" + path + "'";
        return false;
    }
    return true;
}

double seconds_between(const std::chrono::steady_clock::time_point& a,
                       const std::chrono::steady_clock::time_point& b) {
    return std::chrono::duration<double>(b - a).count();
}

} // namespace

int main(int argc, char** argv) {
    const bool default_serve = (argc <= 1);
    std::string model_path = maple::detect_default_model_path();
    std::string tokens_arg;
    bool have_tokens_arg = false;
    std::string prompt_text;
    bool have_prompt_text = false;
    std::vector<std::string> positional;

    int max_tokens = 128;
    bool print_memory = false;
    bool bench = false;
    bool dump_logits_flag = false;
    std::string dump_logits_path = "logits.bin";
    bool print_tokens = false;
    bool debug_sync = false;
    int max_context = maple::kDefaultMaxCtx;
    int top_k_experts = 0;   // 0 = use GGUF n_expert_used
    std::vector<int> loop_layers;
    bool router_f16 = false;
    bool serve = false;
    bool setup_flag = false;
    bool no_tui = false;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_name = "maple-preview";
    bool chat = false;
    std::string system_text;
    bool have_system = false;
    bool enable_thinking = true;
    maple::SamplerOptions sopt;

    // Track options explicitly given on the command line so persisted config
    // values only fill in what the user did not specify.
    bool model_set = false;
    bool host_set = false;
    bool port_set = false;
    bool model_name_set = false;
    bool max_context_set = false;
    bool temperature_set = false;
    bool top_p_set = false;
    bool loop_layers_set = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_value = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires a value\n", opt);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--model") {
            const char* v = need_value("--model");
            if (!v) return 2;
            model_path = v;
            model_set = true;
        } else if (a == "--tokens") {
            const char* v = need_value("--tokens");
            if (!v) return 2;
            tokens_arg = v;
            have_tokens_arg = true;
        } else if (a == "--prompt") {
            const char* v = need_value("--prompt");
            if (!v) return 2;
            prompt_text = v;
            have_prompt_text = true;
        } else if (a == "--max-tokens") {
            const char* v = need_value("--max-tokens");
            if (!v) return 2;
            long long n = 0;
            if (!parse_int64(v, &n) || n < 0) {
                std::fprintf(stderr, "error: invalid --max-tokens '%s'\n", v);
                return 2;
            }
            max_tokens = static_cast<int>(n);
        } else if (a == "--temperature") {
            const char* v = need_value("--temperature");
            if (!v) return 2;
            if (!parse_float(v, &sopt.temperature) || sopt.temperature < 0.0f) {
                std::fprintf(stderr, "error: invalid --temperature '%s'\n", v);
                return 2;
            }
            temperature_set = true;
        } else if (a == "--top-k") {
            const char* v = need_value("--top-k");
            if (!v) return 2;
            long long n = 0;
            if (!parse_int64(v, &n) || n < 1 || n > 16) {
                std::fprintf(stderr, "error: invalid --top-k '%s' (expected 1..16)\n", v);
                return 2;
            }
            top_k_experts = static_cast<int>(n);
        } else if (a == "--loop-layers") {
            const char* v = need_value("--loop-layers");
            if (!v) return 2;
            if (!parse_loop_layers(v, &loop_layers)) {
                std::fprintf(stderr,
                             "error: invalid --loop-layers '%s' (expected comma-separated layers 0..23, max 8)\n",
                             v);
                return 2;
            }
            loop_layers_set = true;
        } else if (a == "--loop-layer") {
            const char* v = need_value("--loop-layer");
            if (!v) return 2;
            long long n = 0;
            if (!parse_int64(v, &n) || n < -1 || n >= maple::kNumLayers) {
                std::fprintf(stderr, "error: invalid --loop-layer '%s' (expected 0..23)\n", v);
                return 2;
            }
            loop_layers.clear();
            if (n >= 0) loop_layers.push_back(static_cast<int>(n));
            loop_layers_set = true;
        } else if (a == "--top-p") {
            const char* v = need_value("--top-p");
            if (!v) return 2;
            if (!parse_float(v, &sopt.top_p) || sopt.top_p < 0.0f || sopt.top_p > 1.0f) {
                std::fprintf(stderr, "error: invalid --top-p '%s'\n", v);
                return 2;
            }
            top_p_set = true;
        } else if (a == "--min-p") {
            const char* v = need_value("--min-p");
            if (!v) return 2;
            if (!parse_float(v, &sopt.min_p) || sopt.min_p < 0.0f || sopt.min_p > 1.0f) {
                std::fprintf(stderr, "error: invalid --min-p '%s'\n", v);
                return 2;
            }
        } else if (a == "--seed") {
            const char* v = need_value("--seed");
            if (!v) return 2;
            if (!parse_u64(v, &sopt.seed)) {
                std::fprintf(stderr, "error: invalid --seed '%s'\n", v);
                return 2;
            }
        } else if (a == "--router-f16") {
            router_f16 = true;
        } else if (a == "--max-context") {
            const char* v = need_value("--max-context");
            if (!v) return 2;
            long long n = 0;
            if (!parse_int64(v, &n) || n <= 0 || n > maple::kDefaultMaxCtx) {
                std::fprintf(stderr, "error: invalid --max-context '%s'\n", v);
                return 2;
            }
            max_context = static_cast<int>(n);
            max_context_set = true;
        } else if (a == "--print-memory") {
            print_memory = true;
        } else if (a == "--bench") {
            bench = true;
        } else if (a == "--dump-logits") {
            dump_logits_flag = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                dump_logits_path = argv[++i];
            }
        } else if (a == "--print-tokens") {
            print_tokens = true;
        } else if (a == "--debug-sync") {
            debug_sync = true;
        } else if (a == "--serve") {
            serve = true;
        } else if (a == "--setup") {
            setup_flag = true;
        } else if (a == "--no-tui") {
            no_tui = true;
        } else if (a == "--host") {
            const char* v = need_value("--host");
            if (!v) return 2;
            host = v;
            host_set = true;
        } else if (a == "--port") {
            const char* v = need_value("--port");
            if (!v) return 2;
            long long n = 0;
            if (!parse_int64(v, &n) || n <= 0 || n > 65535) {
                std::fprintf(stderr, "error: invalid --port '%s'\n", v);
                return 2;
            }
            port = static_cast<int>(n);
            port_set = true;
        } else if (a == "--model-name") {
            const char* v = need_value("--model-name");
            if (!v) return 2;
            model_name = v;
            model_name_set = true;
        } else if (a == "--chat") {
            chat = true;
        } else if (a == "--system") {
            const char* v = need_value("--system");
            if (!v) return 2;
            system_text = v;
            have_system = true;
        } else if (a == "--no-think") {
            enable_thinking = false;
        } else if (!a.empty() && a[0] == '-' && a != "-") {
            std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        } else {
            positional.push_back(a);
        }
    }

    if (!have_prompt_text && !positional.empty()) {
        for (size_t i = 0; i < positional.size(); ++i) {
            if (i) prompt_text += ' ';
            prompt_text += positional[i];
        }
        have_prompt_text = true;
    }

    // =====================================================================
    // Live server mode: no args, --serve, --setup, or --no-tui without a
    // prompt/--tokens/--bench (uses config.ini so `maple-engine --no-tui`
    // just works as a headless server).
    // =====================================================================
    const bool no_tui_serve = no_tui && !have_prompt_text && !have_tokens_arg && !bench;
    const bool run_serve = serve || setup_flag || default_serve || no_tui_serve;
    if (run_serve) {
        maple::AppConfig acfg;
        const std::string cfg_path = maple::app_config_path();
        std::string cfg_err;
        const bool have_cfg = maple::load_app_config(cfg_path, &acfg, &cfg_err);

        // Explicit CLI flags act as overrides (and seed the wizard defaults).
        if (model_set) acfg.model = model_path;
        if (host_set) acfg.host = host;
        if (port_set) acfg.port = port;
        if (model_name_set) acfg.model_name = model_name;
        if (max_context_set) acfg.max_context = max_context;
        if (temperature_set) acfg.temperature = sopt.temperature;
        if (top_p_set) acfg.top_p = sopt.top_p;
        if (loop_layers_set) {
            acfg.loop_layers.clear();
            for (size_t i = 0; i < loop_layers.size(); ++i) {
                if (i) acfg.loop_layers += ',';
                acfg.loop_layers += std::to_string(loop_layers[i]);
            }
        } else if (!acfg.loop_layers.empty()) {
            std::vector<int> cfg_loop_layers;
            if (!parse_loop_layers(acfg.loop_layers, &cfg_loop_layers)) {
                std::fprintf(stderr,
                             "error: invalid loop_layers '%s' in config '%s' (expected comma-separated layers 0..23, max 8)\n",
                             acfg.loop_layers.c_str(), cfg_path.c_str());
                return 2;
            }
            loop_layers = cfg_loop_layers;
        }
        if (router_f16) acfg.router_f16 = true;
        if (acfg.model.empty()) acfg.model = maple::detect_default_model_path();
        if (acfg.host.empty()) acfg.host = "127.0.0.1";
        if (acfg.model_name.empty()) acfg.model_name = "maple-preview";

        const bool need_wizard = setup_flag || (default_serve && !have_cfg);
        if (need_wizard) {
            if (!maple::run_setup_wizard(&acfg)) {
                std::fprintf(stderr, "maple-engine: setup failed\n");
                return 1;
            }
        }

        // Effective configuration for this run.
        model_path = acfg.model;
        host = acfg.host;
        port = acfg.port;
        model_name = acfg.model_name;
        router_f16 = acfg.router_f16;
        max_context = acfg.max_context;
        sopt.temperature = acfg.temperature;
        sopt.top_p = acfg.top_p;
        sopt.repeat_penalty = acfg.repeat_penalty;

        for (;;) {
            bool want_setup = false;
            {
                // 1. Create the engine (loads GGUF, uploads weights, allocates KV/scratch).
                const bool use_tui = !no_tui && ::isatty(STDOUT_FILENO) != 0;
                maple::EngineOptions eopt;
                eopt.model_path = model_path;
                eopt.router_format =
                    router_f16 ? maple::RouterFormat::F16_F32Accum : maple::RouterFormat::FP32;
                eopt.max_context = max_context;
                eopt.n_expert_used = top_k_experts;
                eopt.loop_layers = loop_layers;
                eopt.debug_sync = debug_sync;
                eopt.print_memory = print_memory;
                eopt.quiet = use_tui;

                std::string err;
                std::unique_ptr<maple::Engine> engine = maple::Engine::create(eopt, &err);
                if (!engine) {
                    std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
                    return 1;
                }

                // 2. Load the tokenizer from the same GGUF metadata.
                std::unique_ptr<maple::GgufFile> gguf = maple::GgufFile::open(model_path, &err);
                if (!gguf) {
                    std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
                    return 1;
                }
                maple::Tokenizer tokenizer;
                if (!maple::Tokenizer::load(*gguf, engine->config().n_vocab, &tokenizer, &err)) {
                    std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
                    return 1;
                }

                // 3. Telemetry + live TUI (disabled when non-TTY or --no-tui).
                maple::ServerTelemetry telemetry;
                telemetry.configure(model_name, host, port, engine->config().max_context,
                                    router_f16, engine->config().n_layer);
                telemetry.set_snapshots(engine->snapshot_lengths());

                std::atomic<bool> external_stop{false};
                std::atomic<bool> external_reset_kv{false};
                std::atomic<bool> quit_to_setup_flag{false};
                std::atomic<bool> tui_stop{false};
                maple::ServerTui tui(&telemetry);
                bool tui_on = false;
                if (use_tui) {
                    std::string tui_err;
                    if (tui.start(&tui_err)) {
                        tui_on = true;
                    } else {
                        std::fprintf(stderr, "maple-engine: TUI disabled (%s)\n",
                                     tui_err.c_str());
                    }
                }

                maple::ServerConfig scfg;
                scfg.host = host;
                scfg.port = port;
                scfg.model_name = model_name;
                scfg.tokenizer = &tokenizer;
                scfg.model_path = model_path;
                scfg.telemetry = tui_on ? &telemetry : nullptr;
                scfg.external_stop = &external_stop;
                scfg.external_reset_kv = &external_reset_kv;
                scfg.default_temperature = sopt.temperature;
                scfg.default_top_p = sopt.top_p;
                scfg.default_repeat_penalty = sopt.repeat_penalty;

                std::thread tui_thread;
                if (tui_on) {
                    tui_thread = std::thread([&]() {
                        tui.loop(&tui_stop, &external_stop, &external_reset_kv,
                                 &quit_to_setup_flag);
                    });
                }
                std::string server_err;
                const int rc = maple::run_http_server(*engine, scfg, &server_err);
                if (tui_on) {
                    tui_stop.store(true);
                    if (tui_thread.joinable()) tui_thread.join();
                    tui.stop();
                }
                if (rc != 0) {
                    std::fprintf(stderr, "server error: %s\n", server_err.c_str());
                    return rc;
                }
                want_setup = quit_to_setup_flag.load();
            }
            if (!want_setup) return 0;

            // [c] Quit-to-setup: re-seed the wizard with the running config.
            acfg.model = model_path;
            acfg.host = host;
            acfg.port = port;
            acfg.model_name = model_name;
            acfg.router_f16 = router_f16;
            acfg.max_context = max_context;
            acfg.temperature = sopt.temperature;
            acfg.top_p = sopt.top_p;
            acfg.repeat_penalty = sopt.repeat_penalty;
            if (!maple::run_setup_wizard(&acfg)) {
                std::fprintf(stderr, "maple-engine: setup failed\n");
                return 1;
            }
            model_path = acfg.model;
            host = acfg.host;
            port = acfg.port;
            model_name = acfg.model_name;
            router_f16 = acfg.router_f16;
            max_context = acfg.max_context;
            sopt.temperature = acfg.temperature;
            sopt.top_p = acfg.top_p;
            sopt.repeat_penalty = acfg.repeat_penalty;
        }
    }

    // 1. Create the engine (loads GGUF, uploads weights, allocates KV/scratch).
    maple::EngineOptions eopt;
    eopt.model_path = model_path;
    eopt.router_format = router_f16 ? maple::RouterFormat::F16_F32Accum : maple::RouterFormat::FP32;
    eopt.max_context = max_context;
    eopt.n_expert_used = top_k_experts;
    eopt.loop_layers = loop_layers;
    eopt.debug_sync = debug_sync;
    eopt.print_memory = print_memory;

    std::string err;
    std::unique_ptr<maple::Engine> engine = maple::Engine::create(eopt, &err);
    if (!engine) {
        std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
        return 1;
    }
    const maple::ModelConfig& cfg = engine->config();
    const int n_vocab = cfg.n_vocab;

    // 2. Load the tokenizer from the same GGUF metadata.
    std::unique_ptr<maple::GgufFile> gguf = maple::GgufFile::open(model_path, &err);
    if (!gguf) {
        std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
        return 1;
    }
    maple::Tokenizer tokenizer;
    if (!maple::Tokenizer::load(*gguf, n_vocab, &tokenizer, &err)) {
        std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
        return 1;
    }

    // 4. Build prompt token IDs.
    std::vector<maple::TokenId> prompt;
    if (have_tokens_arg) {
        if (!parse_token_list(tokens_arg, &prompt)) {
            std::fprintf(stderr, "error: invalid --tokens '%s'\n", tokens_arg.c_str());
            return 2;
        }
        for (maple::TokenId id : prompt) {
            if (id < 0 || id >= n_vocab) {
                std::fprintf(stderr, "error: token id %d out of range [0, %d)\n", id, n_vocab);
                return 2;
            }
        }
    } else {
        if (!have_prompt_text) {
            std::fprintf(stderr, "error: no prompt given (pass prompt text or --tokens)\n");
            print_usage(argv[0]);
            return 2;
        }
        if (chat) {
            std::vector<maple::ChatMessage> messages;
            if (have_system) {
                maple::ChatMessage sys;
                sys.role = "system";
                sys.content = system_text;
                messages.push_back(std::move(sys));
            }
            maple::ChatMessage user;
            user.role = "user";
            user.content = prompt_text;
            messages.push_back(std::move(user));
            prompt_text = maple::apply_chat_template(messages, {}, true, enable_thinking);
        }
        if (!tokenizer.encode(prompt_text, &prompt, &err)) {
            std::fprintf(stderr, "tokenize failed: %s\n", err.c_str());
            return 1;
        }
        if (cfg.add_bos_token && cfg.bos_id >= 0) {
            prompt.insert(prompt.begin(), static_cast<maple::TokenId>(cfg.bos_id));
        }
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "error: empty prompt\n");
        return 1;
    }
    if (static_cast<int>(prompt.size()) > cfg.max_context) {
        std::fprintf(stderr, "error: prompt length %zu exceeds max_context %d\n",
                     prompt.size(), cfg.max_context);
        return 1;
    }

    // 4. Prefill the prompt (Engine::prefill chunks at <= 512 internally).
    const auto t_prefill0 = std::chrono::steady_clock::now();
    if (!engine->prefill(prompt.data(), static_cast<int>(prompt.size()), 0, &err)) {
        std::fprintf(stderr, "prefill failed: %s\n", err.c_str());
        return 1;
    }
    const auto t_prefill1 = std::chrono::steady_clock::now();
    const double prefill_s = seconds_between(t_prefill0, t_prefill1);

    if (dump_logits_flag) {
        if (!dump_logits(dump_logits_path, engine->host_logits(), n_vocab, &err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "wrote %d F32 logits to %s\n", n_vocab, dump_logits_path.c_str());
    }

    // 5. Generate up to max_tokens tokens.
    uint64_t rng = sopt.seed;
    maple::TokenId next = maple::Sampler::sample(engine->host_logits(), n_vocab, sopt, &rng);
    std::vector<maple::TokenId> generated;
    generated.reserve(static_cast<size_t>(max_tokens));

    const auto t_decode0 = std::chrono::steady_clock::now();
    int decode_steps = 0;
    for (int i = 0; i < max_tokens; ++i) {
        if (cfg.eos_id >= 0 && next == cfg.eos_id) break;
        generated.push_back(next);
        if (i + 1 == max_tokens) break;
        if (!engine->decode(next, engine->n_past(), &err)) {
            std::fprintf(stderr, "decode failed: %s\n", err.c_str());
            return 1;
        }
        ++decode_steps;
        next = maple::Sampler::sample(engine->host_logits(), n_vocab, sopt, &rng);
    }
    const auto t_decode1 = std::chrono::steady_clock::now();
    const double decode_s = seconds_between(t_decode0, t_decode1);

    // 6. Output.
    if (!generated.empty()) {
        const std::string text = tokenizer.decode(generated.data(), static_cast<int>(generated.size()));
        std::fwrite(text.data(), 1, text.size(), stdout);
    }
    std::fputc('\n', stdout);
    std::fflush(stdout);

    if (print_tokens || bench) {
        std::fprintf(stderr, "tokens:");
        for (maple::TokenId id : generated) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
    }
    if (bench) {
        const double pt = static_cast<double>(prompt.size());
        const int n_dec = decode_steps;
        std::fprintf(stderr,
                     "bench: prefill %zu tokens in %.3f ms (%.2f tok/s); "
                     "decode %d steps in %.3f ms (%.2f tok/s, %.3f ms/token)\n",
                     prompt.size(), prefill_s * 1000.0,
                     prefill_s > 0.0 ? pt / prefill_s : 0.0,
                     n_dec, decode_s * 1000.0,
                     decode_s > 0.0 ? static_cast<double>(n_dec) / decode_s : 0.0,
                     n_dec > 0 ? decode_s * 1000.0 / static_cast<double>(n_dec) : 0.0);
    }
    return 0;
}
