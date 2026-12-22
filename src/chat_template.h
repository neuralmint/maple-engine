#pragma once
#include <string>
#include <vector>

namespace maple {

// A single tool call embedded in an assistant message.
// `arguments` is the raw JSON text of the argument object (or an arbitrary
// string, matching the Jinja template's `tool_call.arguments is string` path).
struct ChatToolCall {
    std::string name;
    std::string arguments;
};

// One chat message. `content` is always treated as a string (missing/null
// content in JSON should be represented as an empty string).
struct ChatMessage {
    std::string role;                    // "system", "user", "assistant", "tool"
    std::string content;
    bool has_reasoning_content = false;  // true if `reasoning_content` was supplied
    std::string reasoning_content;
    std::vector<ChatToolCall> tool_calls;
};

struct ChatTemplateOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = true;
};

// Renders `messages` using an exact port of the Maple-Preview GGUF
// `tokenizer.chat_template` (Qwen-style ChatML).
//
// `tools` holds one serialized JSON value per tool (as produced by
// `tool | tojson` in the GGUF template). Passing an empty vector omits the
// tools block.
std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                const std::vector<std::string>& tools = {},
                                bool add_generation_prompt = true,
                                bool enable_thinking = true);

std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                const std::vector<std::string>& tools,
                                const ChatTemplateOptions& options);

// Incrementally splits model output into `<think>...</think>` reasoning text
// and final content. Handles tags split across arbitrary chunk boundaries.
//
// If `start_in_thinking` is true, the parser assumes the prompt already ended
// with `<think>\n` (as produced by the chat template with
// enable_thinking=true), so generated text starts inside a reasoning block
// terminated by `</think>`. Otherwise an optional leading `<think>` is
// detected in the text itself.
//
// Leading/trailing newlines around the tag boundaries are trimmed the same way
// the chat template renders reasoning_content/content, so a parse/render cycle
// is lossless.
class ThinkSplitParser {
public:
    struct Delta {
        std::string reasoning_content;
        std::string content;
    };

    explicit ThinkSplitParser(bool start_in_thinking = false);

    void reset(bool start_in_thinking = false);

    // Feeds decoded text (arbitrary chunking). Returns only newly available
    // deltas; text that might be part of a split tag is held back internally.
    Delta feed(const std::string& text);

    // Flushes held-back text at end of stream.
    Delta finish();

    bool in_thinking() const;
    bool thinking_closed() const;

    // Convenience non-streaming split.
    static void split(const std::string& text,
                      std::string* reasoning_content,
                      std::string* content,
                      bool start_in_thinking = false);

private:
    enum class Mode { Undecided, Thinking, Content };

    void emit_reasoning(const std::string& text, Delta* out);
    void emit_content(const std::string& text, Delta* out);

    Mode mode_ = Mode::Undecided;
    bool at_stream_start_ = true;
    bool skip_leading_reasoning_nl_ = true;
    bool skip_leading_content_nl_ = false;
    bool saw_close_tag_ = false;
    bool finished_ = false;
    std::string pending_;
    std::string pending_reasoning_nl_;
};

// ---------------------------------------------------------------------------
// <tool_call> parsing
// ---------------------------------------------------------------------------

// One parsed tool call, shaped for OpenAI `tool_calls` output.
struct ToolCallDelta {
    int index = 0;
    std::string id;          // e.g. "call_0"
    std::string name;        // function name
    std::string arguments;   // JSON text of the argument object
};

struct ToolCallParseResult {
    std::string content;                     // content with tool_call blocks removed
    std::vector<ToolCallDelta> tool_calls;   // parsed calls in order
};

// Non-streaming helper: extracts all complete `<tool_call>...</tool_call>`
// blocks from `content`. Malformed blocks are left in `content` unchanged.
ToolCallParseResult parse_tool_calls_from_content(const std::string& content);

// Incremental `<tool_call>` parser for streaming and non-streaming use.
// Handles tags split across arbitrary chunk boundaries and suppresses
// whitespace-only content surrounding tool calls.
//
// When disabled (no tools were supplied by the request), feed() passes text
// through as content unchanged and no tool calls are extracted.
class ToolCallParser {
public:
    struct Delta {
        std::string content;
        std::vector<ToolCallDelta> tool_calls;
    };

    explicit ToolCallParser(bool enabled = true);

    void reset(bool enabled = true);

    // Feeds decoded assistant content (non-reasoning). Returns newly available
    // content and any completed tool calls.
    Delta feed(const std::string& text);

    // Flushes buffered text at end of stream.
    Delta finish();

    const std::vector<ToolCallDelta>& tool_calls() const { return tool_calls_; }
    bool has_tool_calls() const { return !tool_calls_.empty(); }

private:
    enum class Mode { Content, ToolCall };

    void append_content(const std::string& text, Delta* out);
    bool emit_tool_call(const std::string& inner, Delta* out);

    bool enabled_ = true;
    Mode mode_ = Mode::Content;
    bool finished_ = false;
    bool content_since_tool_ = false;
    std::string pending_;
    std::string content_ws_;
    std::vector<ToolCallDelta> tool_calls_;
    int next_index_ = 0;
};

} // namespace maple
