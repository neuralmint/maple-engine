#include "tui.h"

#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pwd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

#include <cuda_runtime.h>

#include "config.h"

namespace maple {

// ===========================================================================
// Configuration persistence + setup wizard
// ===========================================================================

namespace {

std::string trim(const std::string& s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

bool parse_bool_value(const std::string& s, bool* out) {
    std::string v;
    for (char ch : s) v.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    if (v == "1" || v == "true" || v == "yes" || v == "on" || v == "y") {
        *out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "no" || v == "off" || v == "n") {
        *out = false;
        return true;
    }
    return false;
}

bool parse_int_value(const std::string& s, long long* out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    *out = v;
    return true;
}

bool parse_float_value(const std::string& s, float* out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    float v = std::strtof(s.c_str(), &end);
    if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

std::string format_float_short(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
    std::string s(buf);
    while (s.size() > 1 && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s;
}

std::string strip_quotes(const std::string& s) {
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') ||
                          (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

std::string home_dir() {
    const char* h = std::getenv("HOME");
    if (h && *h) return std::string(h);
    struct passwd* pw = getpwuid(getuid());
    if (pw && pw->pw_dir && *pw->pw_dir) return std::string(pw->pw_dir);
    return ".";
}

} // namespace

std::string app_config_path() {
    return home_dir() + "/.config/maple-engine/config.ini";
}

std::string detect_default_model_path() {
    static const char* const kModelNames[] = {
        "maple-preview-pruned-TQ1_0.gguf",
        "maple-preview-pruned-Q4_K.gguf",
        "maple-preview-TQ1_0-head-Q4_K.gguf",
    };
    const std::string home_models = home_dir() + "/models/";
    std::string first;
    for (const char* name : kModelNames) {
        for (const std::string& dir : {home_models, std::string("./models/")}) {
            std::string candidate = dir + name;
            if (first.empty()) first = candidate;
            if (::access(candidate.c_str(), R_OK) == 0) return candidate;
        }
    }
    return first;
}

bool load_app_config(const std::string& path, AppConfig* out, std::string* err) {
    if (!out) return false;
    std::ifstream f(path);
    if (!f) {
        if (err) *err = "cannot open config '" + path + "'";
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = trim(line.substr(0, eq));
        const std::string val = strip_quotes(trim(line.substr(eq + 1)));
        if (key.empty()) continue;
        if (key == "model") {
            if (!val.empty()) out->model = val;
        } else if (key == "host") {
            if (!val.empty()) out->host = val;
        } else if (key == "port") {
            long long v = 0;
            if (parse_int_value(val, &v) && v > 0 && v <= 65535) out->port = static_cast<int>(v);
        } else if (key == "model_name") {
            if (!val.empty()) out->model_name = val;
        } else if (key == "router_f16") {
            bool b = out->router_f16;
            if (parse_bool_value(val, &b)) out->router_f16 = b;
        } else if (key == "max_context") {
            long long v = 0;
            if (parse_int_value(val, &v) && v > 0 && v <= kDefaultMaxCtx) {
                out->max_context = static_cast<int>(v);
            }
        } else if (key == "temperature") {
            float v = 0.0f;
            if (parse_float_value(val, &v) && v >= 0.0f) out->temperature = v;
        } else if (key == "top_p") {
            float v = 0.0f;
            if (parse_float_value(val, &v) && v >= 0.0f && v <= 1.0f) out->top_p = v;
        } else if (key == "repeat_penalty") {
            float v = 0.0f;
            if (parse_float_value(val, &v) && v >= 0.5f && v <= 2.0f) out->repeat_penalty = v;
        } else if (key == "loop_layers") {
            out->loop_layers = val;
        }
    }
    return true;
}

bool save_app_config(const std::string& path, const AppConfig& cfg, std::string* err) {
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) {
            if (err) *err = "cannot create config directory '" + p.parent_path().string() +
                            "': " + ec.message();
            return false;
        }
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        if (err) *err = "cannot write config '" + path + "'";
        return false;
    }
    f << "# maple-engine configuration\n";
    f << "model=" << cfg.model << "\n";
    f << "host=" << cfg.host << "\n";
    f << "port=" << cfg.port << "\n";
    f << "model_name=" << cfg.model_name << "\n";
    f << "router_f16=" << (cfg.router_f16 ? 1 : 0) << "\n";
    f << "max_context=" << cfg.max_context << "\n";
    f << "temperature=" << format_float_short(cfg.temperature) << "\n";
    f << "top_p=" << format_float_short(cfg.top_p) << "\n";
    f << "repeat_penalty=" << format_float_short(cfg.repeat_penalty) << "\n";
    if (!cfg.loop_layers.empty()) f << "loop_layers=" << cfg.loop_layers << "\n";
    if (!f.good()) {
        if (err) *err = "failed while writing config '" + path + "'";
        return false;
    }
    return true;
}

bool run_setup_wizard(AppConfig* cfg) {
    AppConfig c = cfg ? *cfg : AppConfig{};
    const bool color = isatty(STDOUT_FILENO) != 0;
    auto paint = [color](const char* code, const std::string& s) -> std::string {
        if (!color) return s;
        return std::string("\x1b[") + code + "m" + s + "\x1b[0m";
    };

    if (c.model.empty()) c.model = detect_default_model_path();
    if (c.host.empty()) c.host = "127.0.0.1";
    if (c.model_name.empty()) c.model_name = "maple-preview";

    std::printf("\n");
    std::printf("  %s  %s\n", paint("1;95", "MAPLE-ENGINE").c_str(),
                paint("1;97", "Setup").c_str());
    std::printf("  %s\n", paint("2", "Press Enter to accept the default shown in [brackets].").c_str());
    std::printf("\n");

    auto ask = [&](const std::string& label, const std::string& def,
                   const std::string& shown) -> std::string {
        std::printf("  %s %s: ", paint("96", label).c_str(), shown.c_str());
        std::fflush(stdout);
        std::string line;
        if (!std::getline(std::cin, line)) {
            std::printf("\n");
            return def;
        }
        line = trim(line);
        return line.empty() ? def : line;
    };

    // 1. Model path
    {
        const std::string def = c.model;
        const std::string ans = ask("Model path", def, "[" + def + "]");
        if (!ans.empty()) c.model = ans;
    }
    // 2. Host
    {
        const std::string def = c.host;
        const std::string ans = ask("Host", def, "[" + def + "]");
        if (!ans.empty()) c.host = ans;
    }
    // 3. Port
    {
        const std::string def = std::to_string(c.port);
        const std::string ans = ask("Port", def, "[" + def + "]");
        long long v = 0;
        if (parse_int_value(ans, &v) && v > 0 && v <= 65535) {
            c.port = static_cast<int>(v);
        } else {
            std::printf("  %s\n", paint("33", "! invalid port, keeping " + def).c_str());
        }
    }
    // 4. Model name
    {
        const std::string def = c.model_name;
        const std::string ans = ask("Model name", def, "[" + def + "]");
        if (!ans.empty()) c.model_name = ans;
    }
    // 5. Router format (default yes: FP16-stored)
    {
        const bool def = c.router_f16;
        const std::string ans = ask("Router FP16-stored", def ? "Y" : "n",
                                    def ? "[Y/n]" : "[y/N]");
        if (!ans.empty()) {
            bool b = def;
            if (parse_bool_value(ans, &b)) {
                c.router_f16 = b;
            } else {
                std::printf("  %s\n", paint("33", "! invalid choice, keeping default").c_str());
            }
        }
    }
    // 6. Max context
    {
        const std::string def = std::to_string(c.max_context);
        const std::string ans = ask("Max context", def, "[" + def + "]");
        long long v = 0;
        if (parse_int_value(ans, &v) && v > 0 && v <= kDefaultMaxCtx) {
            c.max_context = static_cast<int>(v);
        } else {
            std::printf("  %s\n", paint("33", "! invalid max context, keeping " + def).c_str());
        }
    }
    // 7. Default temperature
    {
        const std::string def = format_float_short(c.temperature);
        const std::string ans = ask("Default temperature", def, "[" + def + "]");
        float v = 0.0f;
        if (parse_float_value(ans, &v) && v >= 0.0f) {
            c.temperature = v;
        } else {
            std::printf("  %s\n", paint("33", "! invalid temperature, keeping " + def).c_str());
        }
    }

    const std::string path = app_config_path();
    std::string err;
    if (!save_app_config(path, c, &err)) {
        std::fprintf(stderr, "maple-engine: failed to save config: %s\n", err.c_str());
        return false;
    }
    if (cfg) *cfg = c;
    std::printf("\n  %s Saved configuration to %s\n\n",
                paint("92", "\xE2\x9C\x93").c_str(), path.c_str());
    std::fflush(stdout);
    return true;
}

// ===========================================================================
// Live telemetry
// ===========================================================================

namespace {

void keep_last_chars(std::string* s, size_t max_chars) {
    if (s->size() <= max_chars) return;
    size_t i = s->size();
    size_t count = 0;
    while (i > 0 && count < max_chars) {
        --i;
        while (i > 0 && (static_cast<unsigned char>((*s)[i]) & 0xC0) == 0x80) --i;
        ++count;
    }
    if (i > 0) s->erase(0, i);
}

} // namespace

void ServerTelemetry::configure(const std::string& model_name, const std::string& host, int port,
                                int max_context, bool router_f16, int n_layers) {
    std::lock_guard<std::mutex> lk(mu_);
    state_.model_name = model_name;
    state_.host = host;
    state_.port = port;
    state_.max_context = max_context;
    state_.router_f16 = router_f16;
    n_layers_ = n_layers > 0 ? n_layers : kNumLayers;
}

void ServerTelemetry::begin_prefill(int prompt_tokens, int n_past) {
    std::lock_guard<std::mutex> lk(mu_);
    state_.phase = ServerPhase::Prefill;
    state_.prefill_tokens = prompt_tokens;
    state_.cached_tokens = 0;
    state_.prefill_tok_s = 0.0;
    state_.prefill_ms = 0.0;
    state_.decode_tok_s = 0.0;
    state_.ms_per_tok = 0.0;
    state_.n_past = std::max(0, n_past);
    state_.preview_think.clear();
    state_.preview_content.clear();
}

void ServerTelemetry::end_prefill(int prompt_tokens, int cached_tokens, double prefill_ms,
                                  int n_past) {
    std::lock_guard<std::mutex> lk(mu_);
    state_.prefill_tokens = prompt_tokens;
    state_.cached_tokens = cached_tokens;
    state_.prefill_ms = prefill_ms > 0.0 ? prefill_ms : 0.0;
    state_.prefill_tok_s = prefill_ms > 0.0
                               ? static_cast<double>(prompt_tokens) / (prefill_ms / 1000.0)
                               : 0.0;
    state_.n_past = std::max(0, n_past);
}

void ServerTelemetry::begin_decode(int n_past) {
    std::lock_guard<std::mutex> lk(mu_);
    state_.phase = ServerPhase::Decode;
    state_.n_past = std::max(0, n_past);
}

void ServerTelemetry::decode_step(double dt_s, int n_past) {
    if (dt_s <= 0.0) return;
    std::lock_guard<std::mutex> lk(mu_);
    const double tps = 1.0 / dt_s;
    state_.decode_tok_s = tps;
    state_.ms_per_tok = dt_s * 1000.0;
    if (tps > state_.peak_decode_tok_s) state_.peak_decode_tok_s = tps;
    state_.decode_history.push_back(tps);
    if (static_cast<int>(state_.decode_history.size()) > kDecodeHistoryLen) {
        state_.decode_history.erase(
            state_.decode_history.begin(),
            state_.decode_history.end() - kDecodeHistoryLen);
    }
    state_.n_past = std::max(0, n_past);
    state_.phase = ServerPhase::Decode;
}

void ServerTelemetry::append_preview_locked(std::string* dst, const std::string& text) {
    dst->append(text);
    keep_last_chars(dst, static_cast<size_t>(kPreviewChars));
}

void ServerTelemetry::append_preview(const std::string& reasoning, const std::string& content) {
    if (reasoning.empty() && content.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!reasoning.empty()) append_preview_locked(&state_.preview_think, reasoning);
    if (!content.empty()) append_preview_locked(&state_.preview_content, content);
}

void ServerTelemetry::set_n_past(int n_past) {
    std::lock_guard<std::mutex> lk(mu_);
    state_.n_past = std::max(0, n_past);
}

void ServerTelemetry::set_snapshots(const std::vector<int>& lengths) {
    std::lock_guard<std::mutex> lk(mu_);
    state_.snapshot_tokens = lengths;
}

void ServerTelemetry::set_vram(double used_mib, double total_mib) {
    std::lock_guard<std::mutex> lk(mu_);
    state_.vram_used_mib = std::max(0.0, used_mib);
    state_.vram_total_mib = std::max(0.0, total_mib);
}

void ServerTelemetry::record_request(const RequestLogEntry& entry) {
    std::lock_guard<std::mutex> lk(mu_);
    state_.phase = ServerPhase::Idle;
    state_.recent.push_back(entry);
    if (static_cast<int>(state_.recent.size()) > kRecentRequestsLen) {
        state_.recent.erase(state_.recent.begin(),
                            state_.recent.end() - kRecentRequestsLen);
    }
    state_.total_requests += 1;
    state_.total_prompt_tokens += static_cast<uint64_t>(std::max(0, entry.prompt_tokens));
    state_.total_gen_tokens += static_cast<uint64_t>(std::max(0, entry.gen_tokens));
    state_.total_tokens = state_.total_prompt_tokens + state_.total_gen_tokens;
}

void ServerTelemetry::abort_request() {
    std::lock_guard<std::mutex> lk(mu_);
    state_.phase = ServerPhase::Idle;
}

TelemetrySnapshot ServerTelemetry::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    TelemetrySnapshot s = state_;
    // Effective GPU memory traffic per decode token: weights streamed per token
    // (router-dependent base) plus the KV cache bytes at n_past (K+V per layer
    // per position), measured against the GTX 1060's 192 GB/s theoretical HBM.
    const double router_mib = s.router_f16 ? 363.0 : 387.0;
    const double bytes_per_tok =
        router_mib * 1024.0 * 1024.0 +
        static_cast<double>(s.n_past) * static_cast<double>(n_layers_) *
            static_cast<double>(kKvSlotBytes);
    s.effective_gbps = s.decode_tok_s * bytes_per_tok / 1e9;
    s.bandwidth_pct = s.effective_gbps / 192.0 * 100.0;
    return s;
}

// ===========================================================================
// ANSI / UTF-8 rendering helpers
// ===========================================================================

namespace {

const char* const kReset = "\x1b[0m";
const char* const kDim = "\x1b[2m";
const char* const kDimCyan = "\x1b[2;36m";
const char* const kDimGray = "\x1b[2;37m";
const char* const kCyan = "\x1b[36m";
const char* const kBoldCyan = "\x1b[1;96m";
const char* const kGreen = "\x1b[92m";
const char* const kBoldGreen = "\x1b[1;92m";
const char* const kBoldYellow = "\x1b[1;93m";
const char* const kBoldMagenta = "\x1b[1;95m";
const char* const kBright = "\x1b[0;97m";
const char* const kBoldWhite = "\x1b[1;97m";
const char* const kGray = "\x1b[2;37m";

std::string styled(const char* code, const std::string& s) {
    return std::string(code) + s + kReset;
}

size_t ansi_seq_len(const std::string& s, size_t i) {
    if (i >= s.size() || s[i] != '\x1b') return 0;
    if (i + 1 >= s.size()) return 0;
    if (s[i + 1] == '[') {
        size_t j = i + 2;
        while (j < s.size()) {
            const unsigned char c = static_cast<unsigned char>(s[j]);
            if (c >= 0x40 && c <= 0x7E) return j + 1 - i;
            ++j;
        }
        return s.size() - i;
    }
    return 0;
}

size_t utf8_decode(const std::string& s, size_t i, uint32_t* cp) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    int len = 0;
    uint32_t v = 0;
    if ((c & 0xE0) == 0xC0) {
        len = 2;
        v = c & 0x1Fu;
    } else if ((c & 0xF0) == 0xE0) {
        len = 3;
        v = c & 0x0Fu;
    } else if ((c & 0xF8) == 0xF0) {
        len = 4;
        v = c & 0x07u;
    } else {
        *cp = 0xFFFDu;
        return 1;
    }
    if (i + static_cast<size_t>(len) > s.size()) {
        *cp = 0xFFFDu;
        return 1;
    }
    for (int k = 1; k < len; ++k) {
        const unsigned char cc = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
        if ((cc & 0xC0) != 0x80) {
            *cp = 0xFFFDu;
            return 1;
        }
        v = (v << 6) | (cc & 0x3Fu);
    }
    *cp = v;
    return static_cast<size_t>(len);
}

int codepoint_width(uint32_t cp) {
    if (cp == 0) return 0;
    if (cp < 0x20 || (cp >= 0x7F && cp < 0xA0)) return 0;
    if (cp >= 0x0300 && cp <= 0x036F) return 0;   // combining marks
    if (cp >= 0x200B && cp <= 0x200F) return 0;   // zero-width
    if (cp >= 0xFE00 && cp <= 0xFE0F) return 0;   // variation selectors
    if ((cp >= 0x1100 && cp <= 0x115F) || (cp >= 0x2E80 && cp <= 0xA4CF) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0xFE30 && cp <= 0xFE4F) || (cp >= 0xFF00 && cp <= 0xFF60) ||
        (cp >= 0xFFE0 && cp <= 0xFFE6) || (cp >= 0x2600 && cp <= 0x27BF) ||
        (cp >= 0x1F300 && cp <= 0x1FAFF)) {
        return 2;
    }
    return 1;
}

int visible_width(const std::string& s) {
    int w = 0;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '\x1b') {
            const size_t n = ansi_seq_len(s, i);
            if (n > 0) {
                i += n;
                continue;
            }
        }
        uint32_t cp = 0;
        const size_t n = utf8_decode(s, i, &cp);
        w += codepoint_width(cp);
        i += n;
    }
    return w;
}

std::string clip_ansi(const std::string& s, int max_cols) {
    if (max_cols < 0) max_cols = 0;
    std::string out;
    out.reserve(s.size());
    int w = 0;
    size_t i = 0;
    bool clipped = false;
    while (i < s.size()) {
        if (s[i] == '\x1b') {
            const size_t n = ansi_seq_len(s, i);
            if (n > 0) {
                out.append(s, i, n);
                i += n;
                continue;
            }
        }
        uint32_t cp = 0;
        const size_t n = utf8_decode(s, i, &cp);
        if (n == 0) {
            ++i;
            continue;
        }
        const int cw = codepoint_width(cp);
        if (w + cw > max_cols) {
            clipped = true;
            break;
        }
        out.append(s, i, n);
        w += cw;
        i += n;
    }
    if (clipped) out += kReset;
    return out;
}

std::string repeat_utf8(const char* glyph, int n) {
    std::string out;
    if (n <= 0) return out;
    out.reserve(static_cast<size_t>(n) * std::strlen(glyph));
    for (int i = 0; i < n; ++i) out += glyph;
    return out;
}

std::string sanitize_terminal(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '\x1b') {
            // Drop whole ANSI escape sequences (CSI or bare ESC + next byte).
            const size_t n = ansi_seq_len(s, i);
            i += (n > 0) ? n : 1;
            if (n == 0 && i < s.size()) ++i;
            continue;
        }
        uint32_t cp = 0;
        const size_t n = utf8_decode(s, i, &cp);
        if (n == 0) {
            ++i;
            continue;
        }
        if (cp == '\n' || cp == '\r' || cp == '\t') {
            out += ' ';
        } else if (cp < 0x20 || (cp >= 0x7F && cp < 0xA0)) {
            // Drop other terminal control characters.
        } else {
            out.append(s, i, n);
        }
        i += n;
    }
    return out;
}

std::vector<std::string> wrap_utf8(const std::string& text, int width) {
    std::vector<std::string> lines;
    if (width < 1) width = 1;
    std::string cur;
    int w = 0;
    size_t i = 0;
    while (i < text.size()) {
        if (text[i] == ' ') {
            if (!cur.empty() && cur.back() != ' ') {
                if (w + 1 > width) {
                    lines.push_back(cur);
                    cur.clear();
                    w = 0;
                } else {
                    cur += ' ';
                    w += 1;
                }
            }
            ++i;
            continue;
        }
        uint32_t cp = 0;
        const size_t n = utf8_decode(text, i, &cp);
        if (n == 0) {
            ++i;
            continue;
        }
        const int cw = codepoint_width(cp);
        if (w + cw > width && !cur.empty()) {
            lines.push_back(cur);
            cur.clear();
            w = 0;
        }
        cur.append(text, i, n);
        w += cw;
        i += n;
    }
    while (!cur.empty() && cur.back() == ' ') cur.pop_back();
    if (!cur.empty()) lines.push_back(cur);
    return lines;
}

std::string fmt_with_commas(long long v) {
    std::string digits = std::to_string(v < 0 ? -v : v);
    std::string out;
    const int n = static_cast<int>(digits.size());
    for (int i = 0; i < n; ++i) {
        if (i > 0 && (n - i) % 3 == 0) out += ',';
        out += digits[static_cast<size_t>(i)];
    }
    return (v < 0 ? "-" : "") + out;
}

std::string progress_bar(double pct, int width, const char* fill_code) {
    if (width < 1) width = 1;
    double p = pct;
    if (!std::isfinite(p)) p = 0.0;
    if (p < 0.0) p = 0.0;
    if (p > 100.0) p = 100.0;
    int filled = static_cast<int>(std::lround(p / 100.0 * static_cast<double>(width)));
    if (filled < 0) filled = 0;
    if (filled > width) filled = width;
    std::string out = std::string("\x1b[") + fill_code + "m" + repeat_utf8("\xE2\x96\x88", filled) +
                      kDimGray + repeat_utf8("\xE2\x96\x91", width - filled) + kReset;
    return out;
}

std::string make_sparkline(const std::vector<double>& vals, int max_len) {
    static const char* const kBars[8] = {
        "\xE2\x96\x81", "\xE2\x96\x82", "\xE2\x96\x83", "\xE2\x96\x84",
        "\xE2\x96\x85", "\xE2\x96\x86", "\xE2\x96\x87", "\xE2\x96\x88"};
    if (max_len < 1) max_len = 1;
    const int n = std::min(max_len, static_cast<int>(vals.size()));
    const int start = static_cast<int>(vals.size()) - n;
    double mx = 0.0;
    for (int i = start; i < static_cast<int>(vals.size()); ++i) {
        if (vals[static_cast<size_t>(i)] > mx) mx = vals[static_cast<size_t>(i)];
    }
    if (mx <= 0.0) mx = 1.0;
    std::string out;
    if (max_len - n > 0) {
        out += kDimGray;
        out += repeat_utf8("\xC2\xB7", max_len - n);
        out += kReset;
    }
    out += "\x1b[95m";
    for (int i = start; i < static_cast<int>(vals.size()); ++i) {
        int idx = static_cast<int>(
            std::lround(vals[static_cast<size_t>(i)] / mx * 7.0));
        if (idx < 0) idx = 0;
        if (idx > 7) idx = 7;
        out += kBars[idx];
    }
    out += kReset;
    return out;
}

std::string join_lr(const std::string& left, const std::string& right, int width) {
    const int lw = visible_width(left);
    const int rw = visible_width(right);
    if (lw + rw + 1 <= width) {
        std::string out = left;
        out.append(static_cast<size_t>(width - lw - rw), ' ');
        out += right;
        return out;
    }
    // Narrow terminal: clip the combined string to the available width.
    return clip_ansi(left + "  " + right, width);
}

std::string short_endpoint(const std::string& ep) {
    const std::string clean = sanitize_terminal(ep);
    if (clean.find("chat") != std::string::npos) return "chat";
    if (clean.find("completions") != std::string::npos) return "cmpl";
    if (clean.empty()) return "-";
    if (clean.size() > 12) return clean.substr(clean.size() - 12);
    return clean;
}

} // namespace

// ===========================================================================
// Dashboard frame renderer
// ===========================================================================

std::string render_dashboard_frame(const TelemetrySnapshot& snap, int width, int height,
                                   const std::string& note) {
    const int W = std::max(24, width);
    const int H = std::max(8, height);
    const int inner = W - 2;

    auto dimcyan = [](const std::string& s) { return std::string(kDimCyan) + s + kReset; };

    auto top_border = [&](const std::string& title) -> std::string {
        const int vis = visible_width(title);
        const int fill = W - 5 - vis;
        if (fill < 1) {
            return dimcyan("\xE2\x95\xAD" + repeat_utf8("\xE2\x94\x80", W - 2) + "\xE2\x95\xAE");
        }
        return dimcyan("\xE2\x95\xAD\xE2\x94\x80 ") + styled(kBoldCyan, title) +
               dimcyan(" " + repeat_utf8("\xE2\x94\x80", fill) + "\xE2\x95\xAE");
    };
    auto bottom_border = [&]() -> std::string {
        return dimcyan("\xE2\x95\xB0" + repeat_utf8("\xE2\x94\x80", W - 2) + "\xE2\x95\xAF");
    };
    auto box_line = [&](const std::string& content) -> std::string {
        std::string c = clip_ansi(content, inner);
        const int w = visible_width(c);
        std::string out = dimcyan("\xE2\x94\x82");
        out += c;
        out += kReset;
        if (w < inner) out.append(static_cast<size_t>(inner - w), ' ');
        out += dimcyan("\xE2\x94\x82");
        return out;
    };

    // Layout budget: header (3) + throughput (5) + memory (5) + footer (1) = 14
    // rows are fixed; the rest is split between the preview and request boxes.
    int n_preview = 0;
    int n_recent = 0;
    bool show_preview = false;
    bool show_recent = false;
    {
        const int rem = H - 14;
        if (rem >= 8) {
            const int sum = std::min(12, rem - 4);  // content rows across both boxes
            n_recent = std::min(8, std::max(2, sum - 4));
            n_preview = sum - n_recent;
            if (n_preview > 4) {
                n_preview = 4;
                n_recent = sum - 4;
            }
            show_preview = true;
            show_recent = true;
        } else if (rem >= 4) {
            n_preview = std::min(4, rem - 2);
            show_preview = true;
        }
    }

    std::vector<std::string> hdr;
    std::vector<std::string> thr;
    std::vector<std::string> mem;
    std::vector<std::string> prev;
    std::vector<std::string> rec;
    std::string footer_line;

    // --- Header -------------------------------------------------------------
    {
        const std::string model = sanitize_terminal(
            snap.model_name.empty() ? std::string("maple-preview") : snap.model_name);
        const std::string host = sanitize_terminal(
            snap.host.empty() ? std::string("127.0.0.1") : snap.host);
        const std::string url = "http://" + host + ":" + std::to_string(snap.port);
        std::string badge;
        if (snap.phase == ServerPhase::Decode) {
            badge = std::string("\x1b[1;92m") + "\xE2\x9A\xA1" + " DECODE" + kReset;
        } else if (snap.phase == ServerPhase::Prefill) {
            badge = std::string("\x1b[1;93m") + "\xE2\x9A\xA1" + " PREFILL" + kReset;
        } else {
            badge = std::string("\x1b[1;32m") + "\xE2\x97\x8F" + " IDLE" + kReset;
        }
        const std::string left = " " + styled(kBoldMagenta, "MAPLE-ENGINE") + "  " +
                                 styled(kDimGray, "\xC2\xB7") + "  " + styled(kBoldWhite, model) +
                                 "    " + badge;
        const std::string right = styled(kCyan, url) + " ";
        const std::string content = join_lr(left, right, inner);
        hdr.push_back(dimcyan("\xE2\x95\xAD" + repeat_utf8("\xE2\x94\x80", inner) + "\xE2\x95\xAE"));
        hdr.push_back(box_line(content));
        hdr.push_back(bottom_border());
    }

    // --- Throughput panel ---------------------------------------------------
    {
        thr.push_back(top_border("THROUGHPUT"));

        char buf[128];
        const bool decoding = snap.phase == ServerPhase::Decode;
        std::snprintf(buf, sizeof(buf), "%.2f", snap.decode_tok_s);
        const std::string decode_val =
            std::string(decoding ? kBoldGreen : kDimGray) + buf + " tok/s" + kReset;
        std::snprintf(buf, sizeof(buf), "%.1f", snap.ms_per_tok);
        const std::string ms_val = styled(kBright, std::string(buf) + " ms/tok");
        std::snprintf(buf, sizeof(buf), "%.2f", snap.peak_decode_tok_s);
        const std::string peak_val = styled(kCyan, buf);
        const std::string line1 = " " + styled(kDimGray, "Decode   ") + " " + decode_val + "   " +
                                  ms_val + "   " + styled(kDimGray, "peak") + " " + peak_val +
                                  "   " + make_sparkline(snap.decode_history, 32);
        thr.push_back(box_line(line1));

        std::snprintf(buf, sizeof(buf), "%.1f", snap.prefill_tok_s);
        const std::string pp_val = styled(kBoldYellow, std::string(buf) + " tok/s");
        char msbuf[64];
        std::snprintf(msbuf, sizeof(msbuf), "%.1f", snap.prefill_ms);
        const std::string line2 = " " + styled(kDimGray, "Prefill  ") + " " + pp_val + "   " +
                                  styled(kDimGray, "last") + " " +
                                  styled(kBright, fmt_with_commas(snap.prefill_tokens) + " tok") +
                                  " (" + styled(kCyan, "cache " + std::to_string(snap.cached_tokens)) +
                                  ")   " + styled(kDimGray, "ms") + " " + styled(kBright, msbuf);
        thr.push_back(box_line(line2));

        const int bar_w = std::max(8, std::min(28, inner - 56));
        std::snprintf(buf, sizeof(buf), "%.2f", snap.effective_gbps);
        const std::string gbps = std::string(kBoldMagenta) + buf + " GB/s" + kReset;
        std::snprintf(buf, sizeof(buf), "%.1f%%", snap.bandwidth_pct);
        const std::string line3 = " " + styled(kDimGray, "Effective") + " " +
                                  progress_bar(snap.bandwidth_pct, bar_w, "1;95") + "  " + gbps +
                                  "  " + styled(kDimGray, "(" + std::string(buf) + " of 192 GB/s)");
        thr.push_back(box_line(line3));
        thr.push_back(bottom_border());
    }

    // --- Memory & cache panel ----------------------------------------------
    {
        mem.push_back(top_border("MEMORY & CACHE"));
        char buf[128];
        const int bar_w = std::max(8, std::min(28, inner - 56));
        const int max_ctx = std::max(1, snap.max_context);
        const double ctx_pct =
            std::min(100.0, std::max(0.0, 100.0 * static_cast<double>(snap.n_past) /
                                                static_cast<double>(max_ctx)));
        std::snprintf(buf, sizeof(buf), "%.1f%%", ctx_pct);
        const std::string line1 =
            " " + styled(kDimGray, "Context  ") + " " + progress_bar(ctx_pct, bar_w, "1;96") +
            "  " + styled(kBoldWhite, fmt_with_commas(snap.n_past) + " / " +
                                         fmt_with_commas(snap.max_context) + " tok") +
            "  " + styled(kDimGray, "(" + std::string(buf) + ")");
        mem.push_back(box_line(line1));

        const double total_mib = snap.vram_total_mib > 0.0 ? snap.vram_total_mib : 0.0;
        const double used_mib =
            std::min(snap.vram_used_mib, total_mib > 0.0 ? total_mib : snap.vram_used_mib);
        const double vram_pct =
            total_mib > 0.0 ? std::min(100.0, std::max(0.0, 100.0 * used_mib / total_mib)) : 0.0;
        std::snprintf(buf, sizeof(buf), "%.0f / %.0f MiB  (%.1f%%)", used_mib, total_mib,
                      vram_pct);
        const std::string line2 = " " + styled(kDimGray, "VRAM     ") + " " +
                                  progress_bar(vram_pct, bar_w, "1;92") + "  " +
                                  styled(kBoldWhite, buf);
        mem.push_back(box_line(line2));

        std::string snaps = styled(kBoldWhite, snap.router_f16 ? "FP16-stored" : "FP32");
        snaps += "   " + styled(kDimGray, "RAM KV Snapshots") + "  ";
        const size_t nslots = snap.snapshot_tokens.empty() ? 2 : snap.snapshot_tokens.size();
        for (size_t i = 0; i < nslots; ++i) {
            if (i > 0) snaps += "  " + styled(kDimGray, "|") + "  ";
            const int toks = i < snap.snapshot_tokens.size() ? snap.snapshot_tokens[i] : 0;
            std::string val;
            if (toks > 0) {
                val = std::string(kBoldGreen) + fmt_with_commas(toks) + " tok" + kReset;
            } else {
                val = styled(kDimGray, "empty");
            }
            snaps += styled(kDimGray, "Slot " + std::to_string(i)) + ": " + val;
        }
        mem.push_back(box_line(" " + styled(kDimGray, "Router   ") + " " + snaps));
        mem.push_back(bottom_border());
    }

    // --- Live output preview ------------------------------------------------
    if (show_preview && n_preview > 0) {
        prev.push_back(top_border("LIVE OUTPUT"));
        std::vector<std::string> preview_lines;
        const int wrap_w = std::max(8, inner - 4);
        auto add_wrapped = [&](const std::string& raw, bool thinking) {
            const std::string clean = sanitize_terminal(raw);
            if (trim(clean).empty()) return;
            for (const std::string& l : wrap_utf8(trim(clean), wrap_w)) {
                if (thinking) {
                    preview_lines.push_back(" " + styled("\x1b[2;36m", l));
                } else {
                    preview_lines.push_back(" " + styled(kBright, l));
                }
            }
        };
        add_wrapped(snap.preview_think, true);
        add_wrapped(snap.preview_content, false);
        if (preview_lines.empty()) {
            preview_lines.push_back(" " + styled(kDimGray, "(waiting for request\xE2\x80\xA6)"));
        }
        const size_t shown = std::min(static_cast<size_t>(n_preview), preview_lines.size());
        const size_t start_row = preview_lines.size() - shown;
        for (int row = 0; row < n_preview; ++row) {
            if (static_cast<size_t>(row) < shown) {
                prev.push_back(box_line(preview_lines[start_row + static_cast<size_t>(row)]));
            } else {
                prev.push_back(box_line(""));
            }
        }
        prev.push_back(bottom_border());
    }

    // --- Recent requests ----------------------------------------------------
    if (show_recent && n_recent > 0) {
        rec.push_back(top_border("RECENT REQUESTS"));
        const size_t total_entries = snap.recent.size();
        const size_t take = std::min(static_cast<size_t>(n_recent), total_entries);
        const size_t first = total_entries - take;
        char buf[320];
        for (size_t i = 0; i < take; ++i) {
            const RequestLogEntry& e = snap.recent[first + i];
            const std::string ts = sanitize_terminal(e.timestamp);
            const std::string ep = short_endpoint(e.endpoint);
            const bool hit = e.cached_tokens > 0;
            const char* cache_color = hit ? kGreen : kDimGray;
            std::snprintf(buf, sizeof(buf),
                          " %s  %s  %s cache %4d/%-5d%s  %spp%s %6.1f t/s  %stg%s "
                          "\x1b[1;92m%5.2f%s t/s  %s%4d tok%s  %s%5.2fs%s",
                          (std::string(kDimGray) + ts + kReset).c_str(),
                          (std::string(kBoldCyan) + ep + kReset).c_str(),
                          cache_color, e.cached_tokens, e.prompt_tokens, kReset,
                          kDimGray, kReset, e.prefill_tok_s,
                          kDimGray, kReset, e.decode_tok_s, kReset,
                          kBoldWhite, e.gen_tokens, kReset,
                          kDimGray, e.duration_s, kReset);
            rec.push_back(box_line(buf));
        }
        for (size_t i = take; i < static_cast<size_t>(n_recent); ++i) {
            if (total_entries == 0 && i == 0) {
                rec.push_back(box_line(" " + styled(kDimGray,
                    "No requests yet \xE2\x80\x94 waiting for connections\xE2\x80\xA6")));
            } else {
                rec.push_back(box_line(""));
            }
        }
        rec.push_back(bottom_border());
    }

    // --- Footer -------------------------------------------------------------
    {
        const std::string hotkeys = std::string(" ") + styled(kBoldCyan, "[r]") +
                                    styled(kDimGray, " Reset KV") + "   " +
                                    styled(kBoldCyan, "[c]") + styled(kDimGray, " Setup") + "   " +
                                    styled(kBoldCyan, "[q]") + styled(kDimGray, " Quit");
        std::string right;
        if (!note.empty()) {
            right = " " + styled(kBoldYellow, sanitize_terminal(note)) + " ";
        } else {
            right = std::string(" ") + styled(kDimGray, "Req") + " " +
                    styled(kBright, std::to_string(snap.total_requests)) + "  " +
                    styled(kDimGray, "\xC2\xB7") + "  " +
                    styled(kBright, fmt_with_commas(static_cast<long long>(snap.total_tokens))) +
                    " " + styled(kDimGray, "tok") + " ";
        }
        footer_line = join_lr(hotkeys, right, W);
    }

    std::vector<std::string> lines = hdr;
    auto append_panel = [&](const std::vector<std::string>& panel) {
        if (panel.empty()) return;
        if (static_cast<int>(lines.size() + panel.size()) <= H - 1) {
            lines.insert(lines.end(), panel.begin(), panel.end());
        }
    };
    append_panel(thr);
    append_panel(mem);
    append_panel(prev);
    append_panel(rec);
    if (static_cast<int>(lines.size()) < H) {
        lines.push_back(footer_line);
    } else {
        lines[static_cast<size_t>(H - 1)] = footer_line;
    }
    if (static_cast<int>(lines.size()) > H) lines.resize(static_cast<size_t>(H));

    std::string out;
    out.reserve(lines.size() * (static_cast<size_t>(W) * 2 + 24) + 32);
    out += "\x1b[H";
    for (size_t i = 0; i < lines.size(); ++i) {
        out += "\x1b[";
        out += std::to_string(i + 1);
        out += ";1H\x1b[2K";
        out += lines[i];
    }
    out += "\x1b[J\x1b[0m";
    return out;
}

// ===========================================================================
// ServerTui
// ===========================================================================

ServerTui::ServerTui(ServerTelemetry* telemetry) : telemetry_(telemetry) {}

ServerTui::~ServerTui() {
    stop();
}

bool ServerTui::start(std::string* err) {
    if (active_) return true;
    if (::isatty(STDOUT_FILENO) == 0) {
        if (err) *err = "stdout is not a TTY";
        return false;
    }
    stdin_is_tty_ = (::isatty(STDIN_FILENO) != 0);
    if (stdin_is_tty_) {
        if (::tcgetattr(STDIN_FILENO, &saved_termios_) != 0) {
            if (err) *err = std::string("tcgetattr failed: ") + std::strerror(errno);
            return false;
        }
        have_termios_ = true;
        struct termios raw = saved_termios_;
        raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
        raw.c_iflag &= static_cast<tcflag_t>(~(IXON | ICRNL));
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) {
            if (err) *err = std::string("tcsetattr failed: ") + std::strerror(errno);
            ::tcsetattr(STDIN_FILENO, TCSANOW, &saved_termios_);
            have_termios_ = false;
            return false;
        }
    }
    // Alternate screen, hide cursor, clear screen, home cursor.
    write_all("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
    active_ = true;
    const auto now = std::chrono::steady_clock::now();
    last_render_ = now - std::chrono::seconds(1);
    last_vram_ = now - std::chrono::seconds(1);
    render_now();
    return true;
}

void ServerTui::stop() {
    if (!active_ && !have_termios_) return;
    if (active_) {
        // Reset attributes, show cursor, leave alternate screen.
        write_all("\x1b[0m\x1b[?25h\x1b[?1049l");
    }
    if (have_termios_) {
        ::tcsetattr(STDIN_FILENO, TCSANOW, &saved_termios_);
        have_termios_ = false;
    }
    active_ = false;
}

void ServerTui::write_all(const std::string& data) {
    const char* p = data.data();
    size_t left = data.size();
    while (left > 0) {
        const ssize_t n = ::write(STDOUT_FILENO, p, left);
        if (n > 0) {
            p += n;
            left -= static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
}

void ServerTui::render_now() {
    if (!active_ || !telemetry_) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - last_vram_ >= std::chrono::milliseconds(300)) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes > 0) {
            const double mib = 1024.0 * 1024.0;
            const double total = static_cast<double>(total_bytes) / mib;
            const double used = static_cast<double>(total_bytes - free_bytes) / mib;
            telemetry_->set_vram(used, total);
        }
        last_vram_ = now;
    }
    const TelemetrySnapshot snap = telemetry_->snapshot();
    int w = 100;
    int h = 30;
    struct winsize ws;
    std::memset(&ws, 0, sizeof(ws));
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        w = static_cast<int>(ws.ws_col);
        h = static_cast<int>(ws.ws_row);
    }
    std::string note;
    if (!flash_.empty() && now < flash_until_) note = flash_;
    const std::string frame = render_dashboard_frame(snap, w, h, note);
    write_all(frame);
    last_render_ = now;
}

ServerTui::Action ServerTui::poll() {
    Action action = Action::None;
    if (!active_) return action;
    if (stdin_is_tty_) {
        char buf[64];
        for (;;) {
            const ssize_t n = ::read(STDIN_FILENO, buf, sizeof(buf));
            if (n > 0) {
                for (ssize_t i = 0; i < n; ++i) {
                    const char ch = buf[i];
                    if (ch == 'q' || ch == 'Q') {
                        action = Action::Quit;
                    } else if (ch == 'c' || ch == 'C') {
                        action = Action::QuitToSetup;
                    } else if ((ch == 'r' || ch == 'R') && action == Action::None) {
                        action = Action::ResetKv;
                    }
                }
                if (action == Action::Quit || action == Action::QuitToSetup) break;
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - last_render_ >= std::chrono::milliseconds(100)) {
        render_now();
    }
    return action;
}

void ServerTui::loop(std::atomic<bool>* stop,
                     std::atomic<bool>* external_stop,
                     std::atomic<bool>* external_reset_kv,
                     std::atomic<bool>* quit_to_setup) {
    if (!active_) return;
    while (!stop || !stop->load(std::memory_order_relaxed)) {
        const Action action = poll();
        if (action == Action::ResetKv) {
            if (external_reset_kv) external_reset_kv->store(true, std::memory_order_relaxed);
            flash_ = "KV reset requested";
            flash_until_ = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            render_now();
        } else if (action == Action::Quit || action == Action::QuitToSetup) {
            if (action == Action::QuitToSetup && quit_to_setup) {
                quit_to_setup->store(true, std::memory_order_relaxed);
            }
            if (external_stop) external_stop->store(true, std::memory_order_relaxed);
            break;
        }
        if (stop && stop->load(std::memory_order_relaxed)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

} // namespace maple
