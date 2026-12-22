#pragma once
#include <atomic>
#include <string>

#include "tokenizer.h"

namespace maple {

class Engine;
class ServerTelemetry;

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_name = "maple-preview";

    // Tokenizer used to encode prompts and decode generated tokens. If null,
    // run_http_server loads one from `model_path` (or, when that is empty,
    // from $MAPLE_MODEL_PATH or models/maple-preview-TQ1_0-head-Q4_K.gguf).
    const Tokenizer* tokenizer = nullptr;
    std::string model_path;

    // Optional live telemetry sink for the TUI. When null, the server prints a
    // concise one-line stderr log per completed request instead.
    ServerTelemetry* telemetry = nullptr;

    // Optional control flags driven by the TUI hotkeys (q = stop, r = reset KV).
    std::atomic<bool>* external_stop = nullptr;
    std::atomic<bool>* external_reset_kv = nullptr;

    // Default sampling parameters used when a request omits them.
    float default_temperature = 0.6f;
    float default_top_p = 0.95f;
    float default_repeat_penalty = 1.05f;
};

// Runs a blocking OpenAI-compatible HTTP/1.1 + SSE server until SIGINT/SIGTERM,
// *external_stop, or a fatal socket error. Inference is serialized because
// Engine is batch-1. Returns 0 on a clean shutdown signal, non-zero on startup
// failure (with *err populated).
int run_http_server(Engine& engine, const ServerConfig& cfg, std::string* err);

} // namespace maple
