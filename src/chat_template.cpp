#include "chat_template.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace maple {
namespace {

const char* const kThinkOpen = "<think>";
const char* const kThinkClose = "</think>";
const char* const kToolCallOpen = "<tool_call>";
const char* const kToolCallClose = "</tool_call>";

std::string rstrip_newlines(std::string s) {
    while (!s.empty() && s.back() == '\n') s.pop_back();
    return s;
}

std::string lstrip_newlines(std::string s) {
    size_t i = 0;
    while (i < s.size() && s[i] == '\n') ++i;
    return s.substr(i);
}

std::string strip_newlines(std::string s) {
    return rstrip_newlines(lstrip_newlines(std::move(s)));
}

// Longest suffix of `buf` that is a proper prefix of `tag` (length < tag.size()).
size_t suffix_prefix_len(const std::string& buf, const std::string& tag) {
    if (tag.empty()) return 0;
    const size_t max_k = std::min(buf.size(), tag.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (buf.compare(buf.size() - k, k, tag, 0, k) == 0) return k;
    }
    return 0;
}

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// ---------------------------------------------------------------------------
// Minimal JSON helpers for `<tool_call>` payloads
// ---------------------------------------------------------------------------

void skip_json_ws(const std::string& s, size_t* pos) {
    size_t p = *pos;
    while (p < s.size()) {
        const char c = s[p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++p;
        } else {
            break;
        }
    }
    *pos = p;
}

void append_utf8_cp_local(std::string* out, uint32_t cp) {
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

bool parse_hex4_at(const std::string& s, size_t pos, uint32_t* out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (size_t k = 0; k < 4; ++k) {
        const char c = s[pos + k];
        uint32_t d = 0;
        if (c >= '0' && c <= '9') {
            d = static_cast<uint32_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            d = static_cast<uint32_t>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            d = static_cast<uint32_t>(c - 'A' + 10);
        } else {
            return false;
        }
        v = (v << 4) | d;
    }
    *out = v;
    return true;
}

bool parse_json_string_token(const std::string& s, size_t* pos, std::string* out) {
    size_t i = *pos;
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    std::string decoded;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i++]);
        if (c == '"') {
            *pos = i;
            if (out) *out = std::move(decoded);
            return true;
        }
        if (c < 0x20) return false;
        if (c != '\\') {
            if (out) decoded.push_back(static_cast<char>(c));
            continue;
        }
        if (i >= s.size()) return false;
        const char esc = s[i++];
        switch (esc) {
            case '"': if (out) decoded.push_back('"'); break;
            case '\\': if (out) decoded.push_back('\\'); break;
            case '/': if (out) decoded.push_back('/'); break;
            case 'b': if (out) decoded.push_back('\b'); break;
            case 'f': if (out) decoded.push_back('\f'); break;
            case 'n': if (out) decoded.push_back('\n'); break;
            case 'r': if (out) decoded.push_back('\r'); break;
            case 't': if (out) decoded.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!parse_hex4_at(s, i, &cp)) return false;
                i += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        uint32_t low = 0;
                        if (!parse_hex4_at(s, i + 2, &low)) return false;
                        if (low < 0xDC00u || low > 0xDFFFu) return false;
                        i += 6;
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
                    } else {
                        return false;
                    }
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return false;
                }
                if (out) append_utf8_cp_local(&decoded, cp);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

bool skip_json_value(const std::string& s, size_t* pos, int depth) {
    if (depth > 64) return false;
    size_t p = *pos;
    skip_json_ws(s, &p);
    if (p >= s.size()) return false;
    const char c = s[p];
    if (c == '"') {
        if (!parse_json_string_token(s, &p, nullptr)) return false;
        *pos = p;
        return true;
    }
    if (c == '{') {
        ++p;
        skip_json_ws(s, &p);
        if (p < s.size() && s[p] == '}') {
            *pos = p + 1;
            return true;
        }
        for (;;) {
            skip_json_ws(s, &p);
            if (!parse_json_string_token(s, &p, nullptr)) return false;
            skip_json_ws(s, &p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!skip_json_value(s, &p, depth + 1)) return false;
            skip_json_ws(s, &p);
            if (p >= s.size()) return false;
            if (s[p] == ',') {
                ++p;
                continue;
            }
            if (s[p] == '}') {
                *pos = p + 1;
                return true;
            }
            return false;
        }
    }
    if (c == '[') {
        ++p;
        skip_json_ws(s, &p);
        if (p < s.size() && s[p] == ']') {
            *pos = p + 1;
            return true;
        }
        for (;;) {
            if (!skip_json_value(s, &p, depth + 1)) return false;
            skip_json_ws(s, &p);
            if (p >= s.size()) return false;
            if (s[p] == ',') {
                ++p;
                continue;
            }
            if (s[p] == ']') {
                *pos = p + 1;
                return true;
            }
            return false;
        }
    }
    if (c == 't') {
        if (s.compare(p, 4, "true") != 0) return false;
        *pos = p + 4;
        return true;
    }
    if (c == 'f') {
        if (s.compare(p, 5, "false") != 0) return false;
        *pos = p + 5;
        return true;
    }
    if (c == 'n') {
        if (s.compare(p, 4, "null") != 0) return false;
        *pos = p + 4;
        return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[p] == '-') ++p;
        if (p >= s.size()) return false;
        if (s[p] == '0') {
            ++p;
        } else if (s[p] >= '1' && s[p] <= '9') {
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        } else {
            return false;
        }
        if (p < s.size() && s[p] == '.') {
            ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        *pos = p;
        return true;
    }
    return false;
}

bool parse_tool_call_inner(const std::string& inner, std::string* name,
                           std::string* arguments) {
    size_t p = 0;
    skip_json_ws(inner, &p);
    if (p >= inner.size() || inner[p] != '{') return false;
    ++p;
    skip_json_ws(inner, &p);

    bool have_name = false;
    bool have_args = false;
    std::string name_val;
    std::string args_val;

    if (p < inner.size() && inner[p] == '}') {
        ++p;
    } else {
        for (;;) {
            skip_json_ws(inner, &p);
            std::string key;
            if (!parse_json_string_token(inner, &p, &key)) return false;
            skip_json_ws(inner, &p);
            if (p >= inner.size() || inner[p] != ':') return false;
            ++p;
            skip_json_ws(inner, &p);
            const size_t vstart = p;
            if (!skip_json_value(inner, &p, 0)) return false;
            const size_t vend = p;
            if (key == "name") {
                size_t q = vstart;
                std::string v;
                if (!parse_json_string_token(inner, &q, &v)) return false;
                name_val = std::move(v);
                have_name = true;
            } else if (key == "arguments") {
                if (vstart < inner.size() && inner[vstart] == '"') {
                    size_t q = vstart;
                    std::string v;
                    if (!parse_json_string_token(inner, &q, &v)) return false;
                    args_val = std::move(v);
                } else {
                    args_val = inner.substr(vstart, vend - vstart);
                }
                have_args = true;
            }
            skip_json_ws(inner, &p);
            if (p >= inner.size()) return false;
            if (inner[p] == ',') {
                ++p;
                continue;
            }
            if (inner[p] == '}') {
                ++p;
                break;
            }
            return false;
        }
    }
    skip_json_ws(inner, &p);
    if (p != inner.size()) return false;
    if (!have_name || name_val.empty()) return false;
    if (!have_args || args_val.empty()) args_val = "{}";
    *name = std::move(name_val);
    *arguments = std::move(args_val);
    return true;
}

} // namespace

std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                const std::vector<std::string>& tools,
                                bool add_generation_prompt,
                                bool enable_thinking) {
    std::string out;
    out.reserve(256);

    const bool have_system0 = !messages.empty() && messages[0].role == "system";

    if (!tools.empty()) {
        out += "<|im_start|>system\n";
        if (have_system0) {
            out += messages[0].content;
            out += "\n\n";
        }
        out += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
        for (const std::string& tool : tools) {
            out += "\n";
            out += tool;
        }
        out += "\n</tools>\n\nFor each function call, return a json object with function name and "
               "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
               "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
               "</tool_call><|im_end|>\n";
    } else if (have_system0) {
        out += "<|im_start|>system\n";
        out += messages[0].content;
        out += "<|im_end|>\n";
    }

    for (size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& msg = messages[i];
        std::string content = msg.content;

        if (msg.role == "user" || (msg.role == "system" && i != 0)) {
            out += "<|im_start|>";
            out += msg.role;
            out += "\n";
            out += content;
            out += "<|im_end|>\n";
        } else if (msg.role == "assistant") {
            std::string reasoning_content;
            if (msg.has_reasoning_content) {
                reasoning_content = msg.reasoning_content;
            } else if (content.find(kThinkClose) != std::string::npos) {
                // Mirrors:
                //   reasoning_content = content.split('</think>')[0].rstrip('\n')
                //       .split('<think>')[-1].lstrip('\n')
                //   content = content.split('</think>')[-1].lstrip('\n')
                const size_t first_close = content.find(kThinkClose);
                std::string before = rstrip_newlines(content.substr(0, first_close));
                const size_t last_open = before.rfind(kThinkOpen);
                if (last_open != std::string::npos) {
                    before = before.substr(last_open + std::char_traits<char>::length(kThinkOpen));
                }
                reasoning_content = lstrip_newlines(std::move(before));

                const size_t last_close = content.rfind(kThinkClose);
                content = lstrip_newlines(content.substr(last_close + std::char_traits<char>::length(kThinkClose)));
            }

            if (!reasoning_content.empty()) {
                out += "<|im_start|>assistant\n<think>\n";
                out += strip_newlines(reasoning_content);
                out += "\n</think>\n\n";
                out += lstrip_newlines(content);
            } else {
                out += "<|im_start|>assistant\n";
                out += content;
            }

            if (!msg.tool_calls.empty()) {
                for (size_t tc = 0; tc < msg.tool_calls.size(); ++tc) {
                    if ((tc == 0 && !content.empty()) || tc > 0) {
                        out += "\n";
                    }
                    const ChatToolCall& call = msg.tool_calls[tc];
                    out += "<tool_call>\n{\"name\": \"";
                    out += call.name;
                    out += "\", \"arguments\": ";
                    out += call.arguments;
                    out += "}\n</tool_call>";
                }
            }

            out += "<|im_end|>\n";
        } else if (msg.role == "tool") {
            if (i == 0 || messages[i - 1].role != "tool") {
                out += "<|im_start|>user";
            }
            out += "\n<tool_response>\n";
            out += content;
            out += "\n</tool_response>";
            if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
                out += "<|im_end|>\n";
            }
        }
        // Unknown roles render nothing, matching the GGUF template.
    }

    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (enable_thinking) {
            out += "<think>\n";
        } else {
            out += "<think>\n\n</think>\n\n";
        }
    }

    return out;
}

std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                const std::vector<std::string>& tools,
                                const ChatTemplateOptions& options) {
    return apply_chat_template(messages, tools, options.add_generation_prompt, options.enable_thinking);
}

// ---------------------------------------------------------------------------
// ThinkSplitParser
// ---------------------------------------------------------------------------

ThinkSplitParser::ThinkSplitParser(bool start_in_thinking) {
    reset(start_in_thinking);
}

void ThinkSplitParser::reset(bool start_in_thinking) {
    mode_ = start_in_thinking ? Mode::Thinking : Mode::Undecided;
    at_stream_start_ = true;
    skip_leading_reasoning_nl_ = true;
    skip_leading_content_nl_ = false;
    saw_close_tag_ = false;
    finished_ = false;
    pending_.clear();
    pending_reasoning_nl_.clear();
}

void ThinkSplitParser::emit_reasoning(const std::string& text, Delta* out) {
    if (text.empty()) return;
    size_t i = 0;
    if (skip_leading_reasoning_nl_) {
        while (i < text.size() && text[i] == '\n') ++i;
        if (i == text.size()) return;
        skip_leading_reasoning_nl_ = false;
    }

    std::string chunk = pending_reasoning_nl_;
    pending_reasoning_nl_.clear();
    chunk.append(text, i, std::string::npos);

    size_t end = chunk.size();
    while (end > 0 && chunk[end - 1] == '\n') --end;
    if (end == 0) {
        pending_reasoning_nl_ = std::move(chunk);
        return;
    }
    pending_reasoning_nl_ = chunk.substr(end);
    out->reasoning_content.append(chunk, 0, end);
}

void ThinkSplitParser::emit_content(const std::string& text, Delta* out) {
    if (text.empty()) return;
    size_t i = 0;
    if (skip_leading_content_nl_) {
        while (i < text.size() && text[i] == '\n') ++i;
        if (i == text.size()) return;
        skip_leading_content_nl_ = false;
    }
    out->content.append(text, i, std::string::npos);
}

ThinkSplitParser::Delta ThinkSplitParser::feed(const std::string& text) {
    Delta out;
    if (finished_) return out;
    if (!text.empty()) pending_ += text;

    const std::string open_tag(kThinkOpen);
    const std::string close_tag(kThinkClose);

    for (;;) {
        if (mode_ == Mode::Undecided) {
            size_t first = 0;
            while (first < pending_.size() && pending_[first] == '\n') ++first;
            const std::string rem = pending_.substr(first);
            if (rem.size() >= open_tag.size() &&
                rem.compare(0, open_tag.size(), open_tag) == 0) {
                pending_.erase(0, first + open_tag.size());
                mode_ = Mode::Thinking;
                at_stream_start_ = true;
                skip_leading_reasoning_nl_ = true;
                continue;
            }
            if (rem.size() < open_tag.size() &&
                open_tag.compare(0, rem.size(), rem) == 0) {
                // Need more bytes to decide whether this is a leading <think>.
                break;
            }
            mode_ = Mode::Content;
            continue;
        }

        if (mode_ == Mode::Thinking) {
            if (at_stream_start_) {
                size_t first = 0;
                while (first < pending_.size() && pending_[first] == '\n') ++first;
                if (first == pending_.size()) break; // wait for more bytes
                const std::string rem = pending_.substr(first);
                if (rem.size() >= open_tag.size() &&
                    rem.compare(0, open_tag.size(), open_tag) == 0) {
                    // Duplicate opening tag emitted by the model; strip it.
                    pending_.erase(0, first + open_tag.size());
                    continue;
                }
                if (rem.size() < open_tag.size() &&
                    open_tag.compare(0, rem.size(), rem) == 0) {
                    break;
                }
                at_stream_start_ = false;
            }

            const size_t close_pos = pending_.find(close_tag);
            if (close_pos != std::string::npos) {
                if (close_pos > 0) {
                    emit_reasoning(pending_.substr(0, close_pos), &out);
                }
                pending_reasoning_nl_.clear();
                pending_.erase(0, close_pos + close_tag.size());
                mode_ = Mode::Content;
                saw_close_tag_ = true;
                skip_leading_content_nl_ = true;
                continue;
            }

            const size_t hold = suffix_prefix_len(pending_, close_tag);
            const size_t emit_n = pending_.size() - hold;
            if (emit_n > 0) {
                emit_reasoning(pending_.substr(0, emit_n), &out);
                pending_.erase(0, emit_n);
            }
            break;
        }

        // Mode::Content: emit everything; further <think> tags are literal text.
        if (!pending_.empty()) {
            emit_content(pending_, &out);
            pending_.clear();
        }
        break;
    }

    return out;
}

ThinkSplitParser::Delta ThinkSplitParser::finish() {
    Delta out;
    if (finished_) return out;
    finished_ = true;

    if (mode_ == Mode::Undecided) {
        mode_ = Mode::Content;
    }

    if (mode_ == Mode::Thinking) {
        if (!pending_.empty()) {
            emit_reasoning(pending_, &out);
            pending_.clear();
        }
        // Mirror template `reasoning_content.strip('\n')`.
        pending_reasoning_nl_.clear();
    } else if (!pending_.empty()) {
        emit_content(pending_, &out);
        pending_.clear();
    }
    return out;
}

bool ThinkSplitParser::in_thinking() const {
    return mode_ == Mode::Thinking;
}

bool ThinkSplitParser::thinking_closed() const {
    return saw_close_tag_;
}

void ThinkSplitParser::split(const std::string& text,
                             std::string* reasoning_content,
                             std::string* content,
                             bool start_in_thinking) {
    ThinkSplitParser parser(start_in_thinking);
    const Delta a = parser.feed(text);
    const Delta b = parser.finish();
    if (reasoning_content) {
        *reasoning_content = a.reasoning_content + b.reasoning_content;
    }
    if (content) {
        *content = a.content + b.content;
    }
}

// ---------------------------------------------------------------------------
// ToolCallParser
// ---------------------------------------------------------------------------

ToolCallParser::ToolCallParser(bool enabled) {
    reset(enabled);
}

void ToolCallParser::reset(bool enabled) {
    enabled_ = enabled;
    mode_ = Mode::Content;
    finished_ = false;
    content_since_tool_ = false;
    pending_.clear();
    content_ws_.clear();
    tool_calls_.clear();
    next_index_ = 0;
}

void ToolCallParser::append_content(const std::string& text, Delta* out) {
    if (text.empty()) return;
    std::string combined = content_ws_;
    combined += text;
    content_ws_.clear();
    size_t end = combined.size();
    while (end > 0 && is_ascii_space(combined[end - 1])) --end;
    if (end == 0) {
        content_ws_ = std::move(combined);
        return;
    }
    out->content.append(combined, 0, end);
    content_ws_ = combined.substr(end);
    content_since_tool_ = true;
}

bool ToolCallParser::emit_tool_call(const std::string& inner, Delta* out) {
    std::string name;
    std::string arguments;
    if (!parse_tool_call_inner(inner, &name, &arguments)) return false;
    ToolCallDelta tc;
    tc.index = next_index_++;
    tc.id = "call_" + std::to_string(tc.index);
    tc.name = std::move(name);
    tc.arguments = std::move(arguments);
    tool_calls_.push_back(tc);
    out->tool_calls.push_back(std::move(tc));
    content_since_tool_ = false;
    return true;
}

ToolCallParser::Delta ToolCallParser::feed(const std::string& text) {
    Delta out;
    if (finished_) return out;
    if (!enabled_) {
        out.content = text;
        return out;
    }
    if (!text.empty()) pending_ += text;

    const std::string open_tag(kToolCallOpen);
    const std::string close_tag(kToolCallClose);

    for (;;) {
        if (mode_ == Mode::Content) {
            const size_t pos = pending_.find(open_tag);
            if (pos != std::string::npos) {
                append_content(pending_.substr(0, pos), &out);
                content_ws_.clear();
                pending_.erase(0, pos + open_tag.size());
                mode_ = Mode::ToolCall;
                continue;
            }
            const size_t hold = suffix_prefix_len(pending_, open_tag);
            const size_t emit_n = pending_.size() - hold;
            if (emit_n > 0) {
                append_content(pending_.substr(0, emit_n), &out);
                pending_.erase(0, emit_n);
            }
            break;
        }

        // Mode::ToolCall: accumulate until the closing tag arrives.
        const size_t pos = pending_.find(close_tag);
        if (pos != std::string::npos) {
            const std::string inner = pending_.substr(0, pos);
            pending_.erase(0, pos + close_tag.size());
            if (!emit_tool_call(inner, &out)) {
                append_content(open_tag + inner + close_tag, &out);
            } else {
                content_ws_.clear();
            }
            mode_ = Mode::Content;
            continue;
        }
        break;
    }
    return out;
}

ToolCallParser::Delta ToolCallParser::finish() {
    Delta out;
    if (finished_) return out;
    finished_ = true;
    if (!enabled_) return out;

    const std::string open_tag(kToolCallOpen);

    if (mode_ == Mode::ToolCall) {
        const std::string inner = pending_;
        pending_.clear();
        if (!emit_tool_call(inner, &out)) {
            append_content(open_tag + inner, &out);
        } else {
            content_ws_.clear();
        }
        mode_ = Mode::Content;
    }
    if (!pending_.empty()) {
        append_content(pending_, &out);
        pending_.clear();
    }
    if (!content_ws_.empty()) {
        // Preserve trailing whitespace when there were no tool calls or when
        // real content was emitted after the last tool call.
        if (tool_calls_.empty() || content_since_tool_) {
            out.content += content_ws_;
        }
        content_ws_.clear();
    }
    return out;
}

ToolCallParseResult parse_tool_calls_from_content(const std::string& content) {
    ToolCallParseResult result;
    ToolCallParser parser(true);
    const ToolCallParser::Delta a = parser.feed(content);
    const ToolCallParser::Delta b = parser.finish();
    result.content = a.content + b.content;
    result.tool_calls = parser.tool_calls();
    return result;
}

} // namespace maple
