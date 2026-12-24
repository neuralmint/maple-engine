#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include <termios.h>

namespace maple {

// ---------------------------------------------------------------------------
// Persistent first-run / CLI configuration (~/.config/maple-engine/config.ini)
// ---------------------------------------------------------------------------

struct AppConfig {
    std::string model;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_name = "maple-preview";
    bool router_f16 = true;
    int max_context = 64000;
    float temperature = 0.6f;
    float top_p = 0.95f;
    float repeat_penalty = 1.05f;
    std::string loop_layers;
};

// Returns ~/.config/maple-engine/config.ini (honours $HOME, falling back to
// the passwd database).
std::string app_config_path();

// Returns the first existing default model path, or the primary candidate if
// none exists. Checks $HOME/models/ and then ./models/ for the pruned TQ1_0,
// pruned Q4_K, and original head-Q4_K model files, in that order.
std::string detect_default_model_path();

// Simple key=value INI. Missing/unreadable file returns false with *err set.
// Fields not present in the file keep their current values in *out.
bool load_app_config(const std::string& path, AppConfig* out, std::string* err);
// Writes the config (creating parent directories) and returns true on success.
bool save_app_config(const std::string& path, const AppConfig& cfg, std::string* err);

// Interactive setup wizard. Pressing Enter accepts the smart defaults already
// populated in *cfg. Saves to ~/.config/maple-engine/config.ini on success.
bool run_setup_wizard(AppConfig* cfg);

// ---------------------------------------------------------------------------
// Live server telemetry (written by http_server.cpp, read by ServerTui)
// ---------------------------------------------------------------------------

enum class ServerPhase { Idle = 0, Prefill = 1, Decode = 2 };

struct RequestLogEntry {
    std::string timestamp;  // HH:MM:SS
    std::string endpoint;   // e.g. "/v1/chat/completions"
    int cached_tokens = 0;
    int prompt_tokens = 0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    int gen_tokens = 0;
    double duration_s = 0.0;
};

struct TelemetrySnapshot {
    ServerPhase phase = ServerPhase::Idle;
    std::string model_name;
    std::string host;
    int port = 8080;
    int max_context = 64000;
    bool router_f16 = true;

    double decode_tok_s = 0.0;
    double ms_per_tok = 0.0;
    double peak_decode_tok_s = 0.0;
    std::vector<double> decode_history;  // rolling, up to 32 samples

    double prefill_tok_s = 0.0;
    int prefill_tokens = 0;
    int cached_tokens = 0;
    double prefill_ms = 0.0;

    double effective_gbps = 0.0;
    double bandwidth_pct = 0.0;  // percent of 192 GB/s
    int n_past = 0;

    double vram_used_mib = 0.0;
    double vram_total_mib = 0.0;

    std::vector<int> snapshot_tokens;  // per RAM KV snapshot slot (0 = empty)

    std::string preview_think;    // dimmed reasoning preview tail
    std::string preview_content;  // bright answer preview tail

    std::vector<RequestLogEntry> recent;  // chronological, up to 8
    uint64_t total_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_gen_tokens = 0;
    uint64_t total_tokens = 0;  // prompt + generated
};

class ServerTelemetry {
public:
    static constexpr int kDecodeHistoryLen = 32;
    static constexpr int kRecentRequestsLen = 8;
    static constexpr int kPreviewChars = 200;

    void configure(const std::string& model_name, const std::string& host, int port,
                   int max_context, bool router_f16, int n_layers = 24);

    void begin_prefill(int prompt_tokens, int n_past);
    void end_prefill(int prompt_tokens, int cached_tokens, double prefill_ms, int n_past);
    void begin_decode(int n_past);
    // dt_s is the wall time of the decode step that just completed.
    void decode_step(double dt_s, int n_past);
    // Streams decoded text into the last ~200 chars of the thinking / answer
    // preview buffers.
    void append_preview(const std::string& reasoning, const std::string& content);

    void set_n_past(int n_past);
    void set_snapshots(const std::vector<int>& lengths);
    void set_vram(double used_mib, double total_mib);

    void record_request(const RequestLogEntry& entry);
    void abort_request();

    TelemetrySnapshot snapshot() const;

private:
    static void append_preview_locked(std::string* dst, const std::string& text);

    mutable std::mutex mu_;
    TelemetrySnapshot state_;
    int n_layers_ = 24;
};

// ---------------------------------------------------------------------------
// Zero-dependency ANSI/UTF-8 live dashboard
// ---------------------------------------------------------------------------

// Renders a complete frame (absolute-positioned ANSI rows, no alternate-screen
// enter/leave codes) for the given terminal size. Exposed for testing.
std::string render_dashboard_frame(const TelemetrySnapshot& snap, int width, int height,
                                   const std::string& note = std::string());

class ServerTui {
public:
    enum class Action { None, Quit, ResetKv, QuitToSetup };

    explicit ServerTui(ServerTelemetry* telemetry);
    ~ServerTui();
    ServerTui(const ServerTui&) = delete;
    ServerTui& operator=(const ServerTui&) = delete;

    // Enters the alternate screen buffer, hides the cursor, and switches
    // stdin to non-blocking raw key polling. Fails cleanly if stdout is not a
    // TTY (leaving the terminal untouched).
    bool start(std::string* err);
    // Restores the cursor, terminal attributes and main screen buffer.
    // Safe to call multiple times.
    void stop();
    bool active() const { return active_; }

    // Non-blocking key poll + throttled (~10 fps) redraw. Returns the most
    // significant action seen this call.
    Action poll();
    void render_now();

    // Blocking loop meant to run on a UI thread. Sets *external_stop on q,
    // *quit_to_setup + *external_stop on c, and *external_reset_kv on r.
    // Returns when *stop becomes true or a quit key is pressed.
    void loop(std::atomic<bool>* stop,
              std::atomic<bool>* external_stop,
              std::atomic<bool>* external_reset_kv,
              std::atomic<bool>* quit_to_setup);

private:
    void write_all(const std::string& data);

    ServerTelemetry* telemetry_ = nullptr;
    bool active_ = false;
    bool stdin_is_tty_ = false;
    bool have_termios_ = false;
    struct termios saved_termios_ {};
    std::chrono::steady_clock::time_point last_render_ {};
    std::chrono::steady_clock::time_point last_vram_ {};
    std::string flash_;
    std::chrono::steady_clock::time_point flash_until_ {};
};

} // namespace maple
