#include "http_server.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "chat_template.h"
#include "engine.h"
#include "gguf.h"
#include "sampler.h"
#include "tui.h"

namespace maple {
namespace {

// ===========================================================================
// Minimal JSON value / parser / serializer
// ===========================================================================

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const Json* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    Json* find(const std::string& key) {
        if (type != Type::Object) return nullptr;
        for (auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    Json& set(const std::string& key, Json value) {
        if (type != Type::Object) {
            type = Type::Object;
            obj.clear();
        }
        for (auto& kv : obj) {
            if (kv.first == key) {
                kv.second = std::move(value);
                return kv.second;
            }
        }
        obj.emplace_back(key, std::move(value));
        return obj.back().second;
    }

    void push(Json value) {
        if (type != Type::Array) {
            type = Type::Array;
            arr.clear();
        }
        arr.push_back(std::move(value));
    }
};

Json json_null() { return Json(); }

Json json_number(double d) {
    Json j;
    j.type = Json::Type::Number;
    j.number = d;
    return j;
}

Json json_int(long long v) { return json_number(static_cast<double>(v)); }

Json json_string(std::string s) {
    Json j;
    j.type = Json::Type::String;
    j.str = std::move(s);
    return j;
}

Json json_array() {
    Json j;
    j.type = Json::Type::Array;
    return j;
}

Json json_object() {
    Json j;
    j.type = Json::Type::Object;
    return j;
}

void append_utf8_cp(std::string* out, uint32_t cp) {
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

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : s_(text) {}

    bool parse(Json* out, std::string* err) {
        skip_ws();
        if (!parse_value(out, 0)) {
            if (err) *err = err_;
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            fail("trailing characters after JSON value");
            if (err) *err = err_;
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;
    std::string err_;

    bool fail(const std::string& msg) {
        if (err_.empty()) {
            err_ = msg + " at offset " + std::to_string(pos_);
        }
        return false;
    }

    static bool is_digit(char c) { return c >= '0' && c <= '9'; }

    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_literal(const char* lit, Json::Type type, bool bool_value, Json* out) {
        const size_t n = std::strlen(lit);
        if (s_.compare(pos_, n, lit) != 0) return fail("invalid literal");
        pos_ += n;
        out->type = type;
        out->boolean = bool_value;
        return true;
    }

    bool parse_hex4(uint32_t* out) {
        if (pos_ + 4 > s_.size()) return fail("incomplete unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_ + static_cast<size_t>(i)];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else return fail("invalid hex digit in unicode escape");
            v = (v << 4) | d;
        }
        pos_ += 4;
        *out = v;
        return true;
    }

    bool parse_string(std::string* out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return fail("expected string");
        ++pos_;
        out->clear();
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20) return fail("unescaped control character in string");
            if (c != '\\') {
                out->push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) return fail("unterminated escape sequence");
            const char esc = s_[pos_++];
            switch (esc) {
                case '"': out->push_back('"'); break;
                case '\\': out->push_back('\\'); break;
                case '/': out->push_back('/'); break;
                case 'b': out->push_back('\b'); break;
                case 'f': out->push_back('\f'); break;
                case 'n': out->push_back('\n'); break;
                case 'r': out->push_back('\r'); break;
                case 't': out->push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(&cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 1 < s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(&low)) return false;
                            if (low < 0xDC00 || low > 0xDFFF) return fail("invalid low surrogate");
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
                        } else {
                            return fail("unpaired high surrogate");
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail("unpaired low surrogate");
                    }
                    append_utf8_cp(out, cp);
                    break;
                }
                default:
                    return fail("invalid escape sequence");
            }
        }
        return fail("unterminated string");
    }

    bool parse_number(Json* out) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) return fail("invalid number");
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && is_digit(s_[pos_])) return fail("leading zero in number");
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
        } else {
            return fail("invalid number");
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !is_digit(s_[pos_])) return fail("invalid number fraction");
            while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !is_digit(s_[pos_])) return fail("invalid number exponent");
            while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
        }
        const std::string tmp = s_.substr(start, pos_ - start);
        char* endp = nullptr;
        errno = 0;
        const double d = std::strtod(tmp.c_str(), &endp);
        if (errno == ERANGE || !endp || *endp != '\0' || !std::isfinite(d)) {
            return fail("number out of range");
        }
        out->type = Json::Type::Number;
        out->number = d;
        return true;
    }

    bool parse_array(Json* out, int depth) {
        ++pos_; // '['
        out->type = Json::Type::Array;
        out->arr.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            Json v;
            if (!parse_value(&v, depth + 1)) return false;
            out->arr.push_back(std::move(v));
            skip_ws();
            if (pos_ >= s_.size()) return fail("unterminated array");
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or ']' in array");
        }
    }

    bool parse_object(Json* out, int depth) {
        ++pos_; // '{'
        out->type = Json::Type::Object;
        out->obj.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_string(&key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return fail("expected ':' after object key");
            ++pos_;
            skip_ws();
            Json v;
            if (!parse_value(&v, depth + 1)) return false;
            out->obj.emplace_back(std::move(key), std::move(v));
            skip_ws();
            if (pos_ >= s_.size()) return fail("unterminated object");
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or '}' in object");
        }
    }

    bool parse_value(Json* out, int depth) {
        if (depth > 256) return fail("JSON nesting too deep");
        if (pos_ >= s_.size()) return fail("unexpected end of JSON");
        const char c = s_[pos_];
        switch (c) {
            case 'n':
                return parse_literal("null", Json::Type::Null, false, out);
            case 't':
                return parse_literal("true", Json::Type::Bool, true, out);
            case 'f':
                return parse_literal("false", Json::Type::Bool, false, out);
            case '"':
                out->type = Json::Type::String;
                return parse_string(&out->str);
            case '[':
                return parse_array(out, depth);
            case '{':
                return parse_object(out, depth);
            default:
                if (c == '-' || is_digit(c)) return parse_number(out);
                return fail("unexpected character in JSON");
        }
    }
};

bool parse_json(const std::string& text, Json* out, std::string* err) {
    JsonParser parser(text);
    return parser.parse(out, err);
}

void append_json_string(std::string* out, const std::string& s) {
    out->push_back('"');
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': *out += "\\\""; break;
            case '\\': *out += "\\\\"; break;
            case '\b': *out += "\\b"; break;
            case '\f': *out += "\\f"; break;
            case '\n': *out += "\\n"; break;
            case '\r': *out += "\\r"; break;
            case '\t': *out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    *out += buf;
                } else {
                    out->push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out->push_back('"');
}

void append_json_number(std::string* out, double d) {
    if (!std::isfinite(d)) {
        *out += "null";
        return;
    }
    if (d == 0.0) {
        *out += "0";
        return;
    }
    if (std::fabs(d) < 9.0e15 && d == static_cast<double>(static_cast<long long>(d))) {
        const long long iv = static_cast<long long>(d);
        *out += std::to_string(iv);
        return;
    }
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), d);
    if (res.ec == std::errc()) {
        out->append(buf, static_cast<size_t>(res.ptr - buf));
    } else {
        const int n = std::snprintf(buf, sizeof(buf), "%.17g", d);
        if (n > 0) out->append(buf, static_cast<size_t>(n));
    }
}

void append_json_value(std::string* out, const Json& v) {
    switch (v.type) {
        case Json::Type::Null:
            *out += "null";
            break;
        case Json::Type::Bool:
            *out += v.boolean ? "true" : "false";
            break;
        case Json::Type::Number:
            append_json_number(out, v.number);
            break;
        case Json::Type::String:
            append_json_string(out, v.str);
            break;
        case Json::Type::Array:
            out->push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out->push_back(',');
                append_json_value(out, v.arr[i]);
            }
            out->push_back(']');
            break;
        case Json::Type::Object:
            out->push_back('{');
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out->push_back(',');
                append_json_string(out, v.obj[i].first);
                out->push_back(':');
                append_json_value(out, v.obj[i].second);
            }
            out->push_back('}');
            break;
    }
}

std::string json_dump(const Json& v) {
    std::string out;
    out.reserve(128);
    append_json_value(&out, v);
    return out;
}

// ===========================================================================
// POSIX socket / HTTP helpers
// ===========================================================================

volatile sig_atomic_t g_stop_requested = 0;
std::atomic<uint64_t> g_request_counter{0};

extern "C" void handle_stop_signal(int) {
    g_stop_requested = 1;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ows(const std::string& s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        const ssize_t n = ::send(fd, data + off, len - off, flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

const char* status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

void append_cors_headers(std::string* head) {
    *head += "Access-Control-Allow-Origin: *\r\n"
             "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
             "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, X-API-Key, api-key\r\n"
             "Access-Control-Max-Age: 86400\r\n";
}

bool send_response(int fd, int status, const std::string& content_type, const std::string& body) {
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n";
    head += "Content-Type: " + content_type + "\r\n";
    head += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    head += "Connection: close\r\n";
    append_cors_headers(&head);
    head += "\r\n";
    if (!send_all(fd, head.data(), head.size())) return false;
    if (body.empty()) return true;
    return send_all(fd, body.data(), body.size());
}

bool send_json(int fd, int status, const std::string& body) {
    return send_response(fd, status, "application/json", body);
}

bool send_json_obj(int fd, int status, const Json& obj) {
    return send_json(fd, status, json_dump(obj));
}

bool send_json_error(int fd, int status, const std::string& message,
                     const char* type = "invalid_request_error") {
    Json root = json_object();
    Json e = json_object();
    e.set("message", json_string(message));
    e.set("type", json_string(type));
    e.set("param", json_null());
    e.set("code", json_null());
    root.set("error", std::move(e));
    return send_json_obj(fd, status, root);
}

bool send_options_response(int fd) {
    std::string head =
        "HTTP/1.1 204 No Content\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n"
        "Allow: GET, POST, OPTIONS\r\n";
    append_cors_headers(&head);
    head += "\r\n";
    return send_all(fd, head.data(), head.size());
}

bool send_sse_headers(int fd) {
    std::string head =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n";
    append_cors_headers(&head);
    head += "\r\n";
    return send_all(fd, head.data(), head.size());
}

bool send_sse_data(int fd, const Json& obj) {
    std::string payload = "data: ";
    payload += json_dump(obj);
    payload += "\n\n";
    return send_all(fd, payload.data(), payload.size());
}

bool send_sse_done(int fd) {
    static const char kDone[] = "data: [DONE]\n\n";
    return send_all(fd, kDone, sizeof(kDone) - 1);
}

std::string make_request_id(const char* prefix) {
    const auto now = std::chrono::system_clock::now();
    const long long ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const uint64_t n = g_request_counter.fetch_add(1, std::memory_order_relaxed);
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s-%lld-%llu", prefix, ms,
                  static_cast<unsigned long long>(n));
    return buf;
}

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string version;
    std::map<std::string, std::string> headers;
    std::string body;
};

// Returns: 1 = got bytes, 0 = timeout, -1 = error/EOF, -2 = server stopping.
int recv_some(int fd, std::string* buf, int timeout_ms) {
    char tmp[16384];
    for (;;) {
        if (g_stop_requested) return -2;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        const int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) return 0;
        if (pfd.revents & (POLLERR | POLLNVAL)) return -1;
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        buf->append(tmp, static_cast<size_t>(n));
        return 1;
    }
}

// ===========================================================================
// Request framing
// ===========================================================================

bool read_http_request(int fd, HttpRequest* req, int* status_out, std::string* err) {
    *status_out = 400;
    const size_t kMaxHeaderBytes = 64 * 1024;
    const size_t kMaxBodyBytes = 32 * 1024 * 1024;
    const auto header_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);

    std::string buf;
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        header_end = buf.find("\r\n\r\n");
        if (header_end != std::string::npos) break;
        if (buf.size() > kMaxHeaderBytes) {
            *status_out = 431;
            *err = "request headers too large";
            return false;
        }
        if (std::chrono::steady_clock::now() > header_deadline) {
            *err = "request header timeout";
            return false;
        }
        const int r = recv_some(fd, &buf, 500);
        if (r == 0) continue;
        if (r == -2) {
            *status_out = 503;
            *err = "server shutting down";
            return false;
        }
        if (r < 0) {
            if (buf.empty()) {
                *status_out = 0; // client closed without sending anything
                return false;
            }
            *err = "connection closed while reading headers";
            return false;
        }
    }
    if (header_end > kMaxHeaderBytes) {
        *status_out = 431;
        *err = "request headers too large";
        return false;
    }

    const std::string header_block = buf.substr(0, header_end);
    std::string rest = buf.substr(header_end + 4);
    std::string content_length_str;
    bool chunked = false;
    bool first_line = true;
    size_t pos = 0;
    for (;;) {
        size_t eol = header_block.find("\r\n", pos);
        const bool last_line = (eol == std::string::npos);
        const std::string line = last_line ? header_block.substr(pos)
                                           : header_block.substr(pos, eol - pos);
        if (first_line) {
            first_line = false;
            const size_t sp1 = line.find(' ');
            const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos
                                                          : line.find(' ', sp1 + 1);
            if (sp1 == std::string::npos || sp2 == std::string::npos) {
                *err = "malformed request line";
                return false;
            }
            req->method = line.substr(0, sp1);
            req->target = line.substr(sp1 + 1, sp2 - sp1 - 1);
            req->version = line.substr(sp2 + 1);
            if (req->method.empty() || req->target.empty()) {
                *err = "malformed request line";
                return false;
            }
            const size_t q = req->target.find('?');
            req->path = (q == std::string::npos) ? req->target : req->target.substr(0, q);
            if (req->version.compare(0, 5, "HTTP/") != 0) {
                *err = "unsupported HTTP version";
                return false;
            }
        } else if (!line.empty()) {
            const size_t colon = line.find(':');
            if (colon == std::string::npos) {
                *err = "malformed header line";
                return false;
            }
            const std::string name = to_lower_ascii(trim_ows(line.substr(0, colon)));
            const std::string value = trim_ows(line.substr(colon + 1));
            if (name.empty()) {
                *err = "empty header name";
                return false;
            }
            if (name == "content-length") content_length_str = value;
            if (name == "transfer-encoding" &&
                to_lower_ascii(value).find("chunked") != std::string::npos) {
                chunked = true;
            }
            req->headers[name] = value;
        }
        if (last_line) break;
        pos = eol + 2;
    }

    if (chunked) {
        req->body.clear();
        size_t cp = 0;
        const auto chunk_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        for (;;) {
            if (rest.size() > kMaxBodyBytes + 1024 * 1024) {
                *status_out = 413;
                *err = "request body too large";
                return false;
            }
            size_t eol = rest.find("\r\n", cp);
            while (eol == std::string::npos) {
                if (std::chrono::steady_clock::now() > chunk_deadline) {
                    *err = "request body timeout";
                    return false;
                }
                const int r = recv_some(fd, &rest, 500);
                if (r == 0) continue;
                if (r == -2) {
                    *status_out = 503;
                    *err = "server shutting down";
                    return false;
                }
                if (r < 0) {
                    *err = "connection closed during chunked body";
                    return false;
                }
                eol = rest.find("\r\n", cp);
            }
            std::string size_line = rest.substr(cp, eol - cp);
            const size_t semi = size_line.find(';');
            if (semi != std::string::npos) size_line = size_line.substr(0, semi);
            size_line = trim_ows(size_line);
            if (size_line.empty()) {
                *err = "invalid chunk size";
                return false;
            }
            char* endp = nullptr;
            errno = 0;
            const unsigned long long chunk_size = std::strtoull(size_line.c_str(), &endp, 16);
            if (errno != 0 || !endp || *endp != '\0') {
                *err = "invalid chunk size";
                return false;
            }
            cp = eol + 2;
            if (chunk_size == 0) {
                while (rest.size() < cp + 2) {
                    if (std::chrono::steady_clock::now() > chunk_deadline) break;
                    const int r = recv_some(fd, &rest, 500);
                    if (r <= 0) break;
                }
                break;
            }
            if (req->body.size() + chunk_size > kMaxBodyBytes) {
                *status_out = 413;
                *err = "request body too large";
                return false;
            }
            while (rest.size() < cp + chunk_size + 2) {
                if (std::chrono::steady_clock::now() > chunk_deadline) {
                    *err = "request body timeout";
                    return false;
                }
                const int r = recv_some(fd, &rest, 500);
                if (r == 0) continue;
                if (r == -2) {
                    *status_out = 503;
                    *err = "server shutting down";
                    return false;
                }
                if (r < 0) {
                    *err = "connection closed during chunked body";
                    return false;
                }
            }
            req->body.append(rest, cp, static_cast<size_t>(chunk_size));
            cp += static_cast<size_t>(chunk_size);
            if (rest.compare(cp, 2, "\r\n") != 0) {
                *err = "malformed chunk terminator";
                return false;
            }
            cp += 2;
        }
        return true;
    }

    size_t content_length = 0;
    if (!content_length_str.empty()) {
        bool ok = true;
        for (char c : content_length_str) {
            if (c < '0' || c > '9') ok = false;
        }
        if (!ok) {
            *err = "invalid Content-Length";
            return false;
        }
        char* endp = nullptr;
        errno = 0;
        const unsigned long long cl = std::strtoull(content_length_str.c_str(), &endp, 10);
        if (errno != 0 || !endp || *endp != '\0') {
            *err = "invalid Content-Length";
            return false;
        }
        if (cl > kMaxBodyBytes) {
            *status_out = 413;
            *err = "request body too large";
            return false;
        }
        content_length = static_cast<size_t>(cl);
    }

    const auto body_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (rest.size() < content_length) {
        if (std::chrono::steady_clock::now() > body_deadline) {
            *err = "request body timeout";
            return false;
        }
        const int r = recv_some(fd, &rest, 500);
        if (r == 0) continue;
        if (r == -2) {
            *status_out = 503;
            *err = "server shutting down";
            return false;
        }
        if (r < 0) {
            *err = "connection closed while reading body";
            return false;
        }
    }
    req->body = rest.substr(0, content_length);
    return true;
}

// ===========================================================================
// Streaming helpers
// ===========================================================================

class Utf8Chunker {
public:
    std::string push(const std::string& bytes) {
        pending_ += bytes;
        size_t i = 0;
        while (i < pending_.size()) {
            const unsigned char c = static_cast<unsigned char>(pending_[i]);
            size_t need = 1;
            if (c < 0x80) {
                need = 1;
            } else if (c >= 0xC2 && c <= 0xDF) {
                need = 2;
            } else if (c >= 0xE0 && c <= 0xEF) {
                need = 3;
            } else if (c >= 0xF0 && c <= 0xF4) {
                need = 4;
            } else {
                ++i; // invalid leading byte: pass through as-is
                continue;
            }
            if (i + need > pending_.size()) break;
            bool valid = true;
            for (size_t k = 1; k < need; ++k) {
                const unsigned char cc = static_cast<unsigned char>(pending_[i + k]);
                if ((cc & 0xC0) != 0x80) {
                    valid = false;
                    break;
                }
            }
            if (!valid) {
                ++i;
                continue;
            }
            i += need;
        }
        std::string out = pending_.substr(0, i);
        pending_.erase(0, i);
        return out;
    }

    std::string flush() {
        std::string out;
        out.swap(pending_);
        return out;
    }

private:
    std::string pending_;
};

class StopMatcher {
public:
    explicit StopMatcher(const std::vector<std::string>& stops) {
        for (const std::string& s : stops) {
            if (!s.empty()) stops_.push_back(s);
        }
    }

    void feed(const std::string& bytes, std::string* out, bool* hit) {
        *hit = false;
        buf_ += bytes;
        if (stops_.empty()) {
            out->append(buf_);
            buf_.clear();
            return;
        }
        size_t best = std::string::npos;
        for (const std::string& s : stops_) {
            const size_t p = buf_.find(s);
            if (p != std::string::npos && (best == std::string::npos || p < best)) {
                best = p;
            }
        }
        if (best != std::string::npos) {
            out->append(buf_, 0, best);
            buf_.clear();
            *hit = true;
            return;
        }
        size_t hold = 0;
        for (const std::string& s : stops_) {
            const size_t max_k = std::min(buf_.size(), s.size() - 1);
            for (size_t k = max_k; k > hold; --k) {
                if (buf_.compare(buf_.size() - k, k, s, 0, k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        const size_t emit_n = buf_.size() - hold;
        if (emit_n > 0) {
            out->append(buf_, 0, emit_n);
            buf_.erase(0, emit_n);
        }
    }

    std::string finish() {
        std::string out;
        out.swap(buf_);
        return out;
    }

private:
    std::vector<std::string> stops_;
    std::string buf_;
};

// ===========================================================================
// Server state, request parameter parsing, and generation
// ===========================================================================

struct ServerState {
    ServerState(Engine& eng, const Tokenizer& tok, const ServerConfig& c)
        : engine(eng),
          tokenizer(tok),
          cfg(c),
          max_context(eng.config().max_context),
          n_vocab(eng.config().n_vocab) {}

    Engine& engine;
    const Tokenizer& tokenizer;
    ServerConfig cfg;
    int max_context = 0;
    int n_vocab = 0;

    std::mutex infer_mutex;

    std::mutex active_mu;
    std::condition_variable active_cv;
    int active_handlers = 0;
};

struct GenParams {
    int max_tokens = 256;
    SamplerOptions sampler;
    std::vector<std::string> stops;
};

enum class GenFinish { Eos, Length, StopString, Error, ClientGone, ServerStop };

struct GenResult {
    std::string error;
    std::string text;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int cached_tokens = 0;
    GenFinish finish = GenFinish::Length;
    double prefill_s = 0.0;
    double decode_s = 0.0;
};

using DeltaCallback = std::function<bool(const std::string&)>;

const char* finish_reason_string(GenFinish f) {
    switch (f) {
        case GenFinish::Length:
            return "length";
        default:
            return "stop";
    }
}

bool json_get_int_field(const Json& obj, const char* key, bool* present, long long min_v,
                        long long max_v, long long* out, std::string* err) {
    *present = false;
    const Json* j = obj.find(key);
    if (!j || j->is_null()) return true;
    if (!j->is_number()) {
        *err = std::string("'") + key + "' must be a number";
        return false;
    }
    const double d = j->number;
    if (!std::isfinite(d) || d != std::floor(d)) {
        *err = std::string("'") + key + "' must be an integer";
        return false;
    }
    if (d < static_cast<double>(min_v) || d > static_cast<double>(max_v)) {
        *err = std::string("'") + key + "' is out of range";
        return false;
    }
    *out = static_cast<long long>(d);
    *present = true;
    return true;
}

bool parse_stops(const Json* j, std::vector<std::string>* out, std::string* err) {
    out->clear();
    if (!j || j->is_null()) return true;
    if (j->is_string()) {
        if (!j->str.empty()) out->push_back(j->str);
        return true;
    }
    if (j->is_array()) {
        for (const Json& e : j->arr) {
            if (!e.is_string()) {
                *err = "'stop' entries must be strings";
                return false;
            }
            if (!e.str.empty()) out->push_back(e.str);
        }
        return true;
    }
    *err = "'stop' must be a string or array of strings";
    return false;
}

uint64_t make_random_seed() {
    uint64_t s = 0;
    try {
        std::random_device rd;
        s = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        s = 0;
    }
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    s ^= static_cast<uint64_t>(now_ns);
    s ^= g_request_counter.fetch_add(1, std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull;
    if (s == 0) s = 0x9E3779B97F4A7C15ull;
    return s;
}

bool parse_penalty_field(const Json& root, const char* key, double min_v, double max_v,
                         bool* present, float* out, std::string* err) {
    *present = false;
    const Json* j = root.find(key);
    if (!j || j->is_null()) return true;
    if (!j->is_number() || !std::isfinite(j->number) || j->number < min_v || j->number > max_v) {
        *err = std::string("'") + key + "' must be a number between " + std::to_string(min_v) +
               " and " + std::to_string(max_v);
        return false;
    }
    *out = static_cast<float>(j->number);
    *present = true;
    return true;
}

bool parse_common_params(const ServerConfig& cfg, const Json& root,
                         bool allow_max_completion_tokens, GenParams* gp,
                         bool* stream, std::string* err) {
    *stream = false;
    gp->max_tokens = 256;
    gp->sampler = SamplerOptions{};
    // Reasoning-model sampling defaults for the HTTP API when fields are omitted.
    gp->sampler.temperature = cfg.default_temperature;
    gp->sampler.top_p = cfg.default_top_p;
    gp->sampler.top_k = 40;
    gp->sampler.min_p = 0.05f;
    gp->sampler.repeat_penalty = cfg.default_repeat_penalty;
    gp->sampler.repeat_last_n = 64;
    gp->stops.clear();

    const Json* sj = root.find("stream");
    if (sj && !sj->is_null()) {
        if (!sj->is_bool()) {
            *err = "'stream' must be a boolean";
            return false;
        }
        *stream = sj->boolean;
    }

    long long v = 0;
    bool present = false;
    if (!json_get_int_field(root, "max_tokens", &present, 0, 1000000, &v, err)) return false;
    if (!present && allow_max_completion_tokens) {
        if (!json_get_int_field(root, "max_completion_tokens", &present, 0, 1000000, &v, err)) {
            return false;
        }
    }
    if (present) gp->max_tokens = static_cast<int>(v);

    const Json* tj = root.find("temperature");
    if (tj && !tj->is_null()) {
        if (!tj->is_number() || !std::isfinite(tj->number) || tj->number < 0.0) {
            *err = "'temperature' must be a non-negative number";
            return false;
        }
        gp->sampler.temperature = static_cast<float>(tj->number);
    }

    const Json* tp = root.find("top_p");
    if (tp && !tp->is_null()) {
        if (!tp->is_number() || !std::isfinite(tp->number) || tp->number < 0.0 ||
            tp->number > 1.0) {
            *err = "'top_p' must be a number between 0 and 1";
            return false;
        }
        gp->sampler.top_p = static_cast<float>(tp->number);
    }

    long long tk = 0;
    if (!json_get_int_field(root, "top_k", &present, 0, 1000000, &tk, err)) return false;
    if (present) gp->sampler.top_k = static_cast<int>(tk);

    const Json* mp = root.find("min_p");
    if (mp && !mp->is_null()) {
        if (!mp->is_number() || !std::isfinite(mp->number) || mp->number < 0.0 ||
            mp->number > 1.0) {
            *err = "'min_p' must be a number between 0 and 1";
            return false;
        }
        gp->sampler.min_p = static_cast<float>(mp->number);
    }

    bool penalty_present = false;
    if (!parse_penalty_field(root, "presence_penalty", -2.0, 2.0, &penalty_present,
                             &gp->sampler.presence_penalty, err)) {
        return false;
    }
    if (!parse_penalty_field(root, "frequency_penalty", -2.0, 2.0, &penalty_present,
                             &gp->sampler.frequency_penalty, err)) {
        return false;
    }
    if (!parse_penalty_field(root, "repetition_penalty", 0.5, 2.0, &penalty_present,
                             &gp->sampler.repeat_penalty, err)) {
        return false;
    }
    if (!parse_penalty_field(root, "repeat_penalty", 0.5, 2.0, &penalty_present,
                             &gp->sampler.repeat_penalty, err)) {
        return false;
    }

    const Json* seedj = root.find("seed");
    if (seedj && !seedj->is_null()) {
        if (!seedj->is_number() || !std::isfinite(seedj->number) || seedj->number < 0.0 ||
            seedj->number >= 18446744073709551616.0 ||
            seedj->number != std::floor(seedj->number)) {
            *err = "'seed' must be a non-negative integer";
            return false;
        }
        gp->sampler.seed = static_cast<uint64_t>(seedj->number);
    } else {
        gp->sampler.seed = make_random_seed();
    }

    if (!parse_stops(root.find("stop"), &gp->stops, err)) return false;
    return true;
}

std::string extract_content_text(const Json* content, bool* ok) {
    *ok = true;
    if (!content || content->is_null()) return "";
    if (content->is_string()) return content->str;
    if (content->is_array()) {
        std::string joined;
        for (const Json& part : content->arr) {
            if (part.is_string()) {
                joined += part.str;
            } else if (part.is_object()) {
                const Json* text = part.find("text");
                if (text && text->is_string()) joined += text->str;
            }
        }
        return joined;
    }
    *ok = false;
    return "";
}

bool parse_chat_messages(const Json& root, std::vector<ChatMessage>* out, std::string* err) {
    const Json* msgs = root.find("messages");
    if (!msgs || !msgs->is_array()) {
        *err = "'messages' must be an array";
        return false;
    }
    if (msgs->arr.empty()) {
        *err = "'messages' must not be empty";
        return false;
    }
    for (size_t i = 0; i < msgs->arr.size(); ++i) {
        const Json& m = msgs->arr[i];
        if (!m.is_object()) {
            *err = "messages[" + std::to_string(i) + "] must be an object";
            return false;
        }
        const Json* role = m.find("role");
        if (!role || !role->is_string() || role->str.empty()) {
            *err = "messages[" + std::to_string(i) + "].role must be a non-empty string";
            return false;
        }
        ChatMessage cm;
        cm.role = role->str;
        bool ok = true;
        cm.content = extract_content_text(m.find("content"), &ok);
        if (!ok) {
            *err = "messages[" + std::to_string(i) +
                   "].content must be a string or an array of content parts";
            return false;
        }
        const Json* rc = m.find("reasoning_content");
        if (rc && rc->is_string()) {
            cm.has_reasoning_content = true;
            cm.reasoning_content = rc->str;
        }
        const Json* tcs = m.find("tool_calls");
        if (tcs && tcs->is_array()) {
            for (const Json& tcj : tcs->arr) {
                if (!tcj.is_object()) continue;
                const Json* fn = tcj.find("function");
                const Json* src = (fn && fn->is_object()) ? fn : &tcj;
                ChatToolCall call;
                const Json* name = src->find("name");
                if (name && name->is_string()) call.name = name->str;
                const Json* args = src->find("arguments");
                if (args) {
                    if (args->is_string()) call.arguments = args->str;
                    else call.arguments = json_dump(*args);
                } else {
                    call.arguments = "{}";
                }
                cm.tool_calls.push_back(std::move(call));
            }
        }
        out->push_back(std::move(cm));
    }
    return true;
}

bool parse_tools(const Json* tools_field, std::vector<std::string>* out, std::string* err) {
    out->clear();
    if (!tools_field || tools_field->is_null()) return true;
    if (!tools_field->is_array()) {
        *err = "'tools' must be an array";
        return false;
    }
    for (size_t i = 0; i < tools_field->arr.size(); ++i) {
        const Json& t = tools_field->arr[i];
        if (!t.is_object()) {
            *err = "tools[" + std::to_string(i) + "] must be an object";
            return false;
        }
        out->push_back(json_dump(t));
    }
    return true;
}

bool parse_enable_thinking(const Json& root, bool* out, std::string* err) {
    *out = true;
    const Json* kw = root.find("chat_template_kwargs");
    if (kw && !kw->is_null()) {
        if (!kw->is_object()) {
            *err = "'chat_template_kwargs' must be an object";
            return false;
        }
        const Json* et = kw->find("enable_thinking");
        if (et && !et->is_null()) {
            if (!et->is_bool()) {
                *err = "'chat_template_kwargs.enable_thinking' must be a boolean";
                return false;
            }
            *out = et->boolean;
            return true;
        }
    }
    const Json* top = root.find("enable_thinking");
    if (top && top->is_bool()) *out = top->boolean;
    return true;
}

bool encode_prompt(const ServerState& st, const std::string& text, std::vector<TokenId>* ids,
                   int* status_out, std::string* err) {
    *status_out = 500;
    if (!st.tokenizer.encode(text, ids, err)) return false;
    const ModelConfig& mc = st.engine.config();
    if (mc.add_bos_token && mc.bos_id >= 0) {
        ids->insert(ids->begin(), static_cast<TokenId>(mc.bos_id));
    }
    if (ids->empty()) {
        *err = "prompt tokenized to an empty sequence";
        *status_out = 400;
        return false;
    }
    if (static_cast<int>(ids->size()) > st.max_context) {
        *err = "prompt length " + std::to_string(ids->size()) +
               " tokens exceeds max_context " + std::to_string(st.max_context);
        *status_out = 400;
        return false;
    }
    return true;
}

bool stop_requested(const ServerConfig& cfg) {
    return g_stop_requested != 0 ||
           (cfg.external_stop && cfg.external_stop->load(std::memory_order_relaxed));
}

std::string current_hhmmss() {
    const std::time_t now = std::time(nullptr);
    struct tm tmv;
    std::memset(&tmv, 0, sizeof(tmv));
    localtime_r(&now, &tmv);
    char buf[16];
    std::strftime(buf, sizeof(buf), "%H:%M:%S", &tmv);
    return std::string(buf);
}

void log_request_stderr(const char* endpoint, const GenResult& r, double duration_s) {
    const double pp =
        r.prefill_s > 0.0 ? static_cast<double>(r.prompt_tokens) / r.prefill_s : 0.0;
    const double tg =
        r.decode_s > 0.0 ? static_cast<double>(r.completion_tokens) / r.decode_s : 0.0;
    std::fprintf(stderr,
                 "maple-engine: %s | cache %d/%d | pp %.1f tok/s | tg %.2f tok/s | %d tok | %.2fs\n",
                 endpoint, r.cached_tokens, r.prompt_tokens, pp, tg, r.completion_tokens,
                 duration_s);
    std::fflush(stderr);
}

void finish_telemetry(ServerTelemetry* tel, const char* endpoint, const Engine& engine,
                      const GenResult& res,
                      const std::chrono::steady_clock::time_point& t_req0,
                      const std::chrono::steady_clock::time_point& t_end) {
    if (!tel) return;
    if (!res.error.empty() || res.finish == GenFinish::Error ||
        res.finish == GenFinish::ServerStop || res.finish == GenFinish::ClientGone) {
        tel->abort_request();
        return;
    }
    tel->set_n_past(engine.n_past());
    RequestLogEntry e;
    e.timestamp = current_hhmmss();
    e.endpoint = endpoint ? endpoint : "";
    e.cached_tokens = res.cached_tokens;
    e.prompt_tokens = res.prompt_tokens;
    e.prefill_tok_s =
        res.prefill_s > 0.0 ? static_cast<double>(res.prompt_tokens) / res.prefill_s : 0.0;
    e.decode_tok_s =
        res.decode_s > 0.0 ? static_cast<double>(res.completion_tokens) / res.decode_s : 0.0;
    e.gen_tokens = res.completion_tokens;
    e.duration_s = std::chrono::duration<double>(t_end - t_req0).count();
    tel->record_request(e);
}

GenResult generate_locked(Engine& engine, const Tokenizer& tok, const ServerConfig& cfg,
                          const char* endpoint, const std::vector<TokenId>& prompt,
                          const GenParams& params, bool start_in_thinking,
                          const DeltaCallback& on_delta) {
    GenResult res;
    ServerTelemetry* tel = cfg.telemetry;
    const ModelConfig& mc = engine.config();
    const int n_vocab = mc.n_vocab;
    const int max_context = mc.max_context;
    const int prompt_len = static_cast<int>(prompt.size());
    res.prompt_tokens = prompt_len;
    const auto t_req0 = std::chrono::steady_clock::now();

    int max_new = params.max_tokens;
    if (max_new < 0) max_new = 0;
    const int remaining = max_context - prompt_len;
    if (max_new > remaining) max_new = remaining;
    if (max_new < 0) max_new = 0;

    std::string err;
    int cached_tokens = 0;
    if (tel) tel->begin_prefill(prompt_len, engine.n_past());
    const auto t_pre0 = std::chrono::steady_clock::now();
    if (!engine.prefill_cached(prompt, nullptr, &cached_tokens, &err)) {
        res.error = err.empty() ? "prefill failed" : err;
        res.finish = GenFinish::Error;
        if (tel) tel->abort_request();
        return res;
    }
    res.cached_tokens = cached_tokens;
    const auto t_pre1 = std::chrono::steady_clock::now();
    res.prefill_s = std::chrono::duration<double>(t_pre1 - t_pre0).count();
    if (tel) {
        tel->end_prefill(prompt_len, cached_tokens, res.prefill_s * 1000.0, engine.n_past());
        tel->set_snapshots(engine.snapshot_lengths());
    } else if (cached_tokens > 0) {
        std::fprintf(stderr, "maple-engine: prompt cache hit %d/%d tokens\n",
                     cached_tokens, prompt_len);
        std::fflush(stderr);
    }
    if (max_new == 0) {
        res.finish = GenFinish::Length;
        res.decode_s = 0.0;
        if (tel) {
            finish_telemetry(tel, endpoint, engine, res, t_req0, t_pre1);
        } else {
            log_request_stderr(endpoint, res,
                               std::chrono::duration<double>(t_pre1 - t_req0).count());
        }
        return res;
    }

    StopMatcher stop_matcher(params.stops);
    uint64_t rng = params.sampler.seed;
    // Generated-token history for repetition/presence/frequency penalties.
    std::vector<TokenId> recent_tokens;
    const int recent_window = std::max(params.sampler.repeat_last_n, 0);
    if (recent_window > 0) recent_tokens.reserve(static_cast<size_t>(recent_window));
    const auto history_ptr = [&](const TokenId** out, int* n) {
        if (recent_window <= 0 || recent_tokens.empty()) {
            *out = nullptr;
            *n = 0;
        } else {
            *out = recent_tokens.data();
            *n = static_cast<int>(recent_tokens.size());
        }
    };
    // Splits streamed tokens into thinking/answer for the live TUI preview.
    ThinkSplitParser preview_parser(start_in_thinking);
    const auto feed_preview = [&](const std::string& bytes) {
        if (!tel) return;
        const ThinkSplitParser::Delta d = preview_parser.feed(bytes);
        if (!d.reasoning_content.empty() || !d.content.empty()) {
            tel->append_preview(d.reasoning_content, d.content);
        }
    };
    if (tel) tel->begin_decode(engine.n_past());
    const TokenId* hist = nullptr;
    int n_hist = 0;
    const auto t_dec0 = std::chrono::steady_clock::now();
    history_ptr(&hist, &n_hist);
    TokenId next =
        Sampler::sample(engine.host_logits(), n_vocab, params.sampler, &rng, hist, n_hist);

    for (int i = 0; i < max_new; ++i) {
        if (stop_requested(cfg)) {
            res.finish = GenFinish::ServerStop;
            break;
        }
        if (mc.eos_id >= 0 && next == mc.eos_id) {
            res.finish = GenFinish::Eos;
            break;
        }
        ++res.completion_tokens;
        if (recent_window > 0) {
            recent_tokens.push_back(next);
            if (static_cast<int>(recent_tokens.size()) > recent_window) {
                recent_tokens.erase(recent_tokens.begin());
            }
        }
        const std::string piece = tok.decode(&next, 1);
        feed_preview(piece);
        std::string emit;
        bool stop_hit = false;
        stop_matcher.feed(piece, &emit, &stop_hit);
        if (!emit.empty()) {
            res.text += emit;
            if (on_delta && !on_delta(emit)) {
                res.finish = GenFinish::ClientGone;
                break;
            }
        }
        if (stop_hit) {
            res.finish = GenFinish::StopString;
            break;
        }
        if (i + 1 >= max_new) {
            res.finish = GenFinish::Length;
            break;
        }
        if (engine.n_past() >= max_context) {
            res.finish = GenFinish::Length;
            break;
        }
        const auto t_step0 = std::chrono::steady_clock::now();
        if (!engine.decode(next, engine.n_past(), &err)) {
            res.error = err.empty() ? "decode failed" : err;
            res.finish = GenFinish::Error;
            break;
        }
        const auto t_step1 = std::chrono::steady_clock::now();
        if (tel) {
            tel->decode_step(std::chrono::duration<double>(t_step1 - t_step0).count(),
                             engine.n_past());
        }
        history_ptr(&hist, &n_hist);
        next = Sampler::sample(engine.host_logits(), n_vocab, params.sampler, &rng, hist, n_hist);
    }

    if (res.finish != GenFinish::Error && res.finish != GenFinish::ClientGone &&
        res.finish != GenFinish::ServerStop) {
        const std::string tail = stop_matcher.finish();
        if (!tail.empty()) {
            res.text += tail;
            if (on_delta && !on_delta(tail)) res.finish = GenFinish::ClientGone;
        }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    res.decode_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    if (tel) {
        if (res.finish != GenFinish::Error && res.finish != GenFinish::ClientGone &&
            res.finish != GenFinish::ServerStop) {
            const ThinkSplitParser::Delta d = preview_parser.finish();
            if (!d.reasoning_content.empty() || !d.content.empty()) {
                tel->append_preview(d.reasoning_content, d.content);
            }
        }
        finish_telemetry(tel, endpoint, engine, res, t_req0, t_dec1);
    } else if (res.error.empty() && res.finish != GenFinish::ServerStop &&
               res.finish != GenFinish::ClientGone) {
        log_request_stderr(endpoint, res,
                           std::chrono::duration<double>(t_dec1 - t_req0).count());
    }
    return res;
}

Json make_usage(int prompt_tokens, int completion_tokens, int cached_tokens = 0) {
    Json u = json_object();
    u.set("prompt_tokens", json_int(prompt_tokens));
    u.set("completion_tokens", json_int(completion_tokens));
    u.set("total_tokens", json_int(prompt_tokens + completion_tokens));
    Json details = json_object();
    details.set("cached_tokens", json_int(cached_tokens));
    u.set("prompt_tokens_details", std::move(details));
    return u;
}

Json make_timings(int prompt_tokens, int completion_tokens, double prefill_s, double decode_s) {
    Json t = json_object();
    t.set("prompt_per_second",
          json_number(prefill_s > 0.0 ? static_cast<double>(prompt_tokens) / prefill_s : 0.0));
    t.set("predicted_per_second",
          json_number(decode_s > 0.0 ? static_cast<double>(completion_tokens) / decode_s : 0.0));
    return t;
}

Json make_completion_chunk(const std::string& id, long long created, const std::string& model,
                           size_t index, const std::string& text, const char* finish_reason) {
    Json chunk = json_object();
    chunk.set("id", json_string(id));
    chunk.set("object", json_string("text_completion"));
    chunk.set("created", json_int(created));
    chunk.set("model", json_string(model));
    Json choices = json_array();
    Json ch = json_object();
    ch.set("text", json_string(text));
    ch.set("index", json_int(static_cast<long long>(index)));
    ch.set("logprobs", json_null());
    ch.set("finish_reason", finish_reason ? json_string(finish_reason) : json_null());
    choices.push(std::move(ch));
    chunk.set("choices", std::move(choices));
    return chunk;
}

Json make_chat_chunk(const std::string& id, long long created, const std::string& model,
                     Json delta, const char* finish_reason) {
    Json chunk = json_object();
    chunk.set("id", json_string(id));
    chunk.set("object", json_string("chat.completion.chunk"));
    chunk.set("created", json_int(created));
    chunk.set("model", json_string(model));
    Json choices = json_array();
    Json ch = json_object();
    ch.set("index", json_int(0));
    ch.set("delta", std::move(delta));
    ch.set("logprobs", json_null());
    ch.set("finish_reason", finish_reason ? json_string(finish_reason) : json_null());
    choices.push(std::move(ch));
    chunk.set("choices", std::move(choices));
    return chunk;
}

bool send_sse_error(int fd, const std::string& message) {
    Json root = json_object();
    Json e = json_object();
    e.set("message", json_string(message));
    e.set("type", json_string("server_error"));
    root.set("error", std::move(e));
    const bool ok = send_sse_data(fd, root);
    send_sse_done(fd);
    return ok;
}

// ===========================================================================
// POST /v1/completions
// ===========================================================================

void handle_completions(ServerState& st, int fd, const HttpRequest& req) {
    Json root;
    std::string err;
    if (!parse_json(req.body, &root, &err) || !root.is_object()) {
        send_json_error(fd, 400, err.empty() ? "request body must be a JSON object" : err);
        return;
    }

    std::vector<std::string> prompt_texts;
    const Json* pj = root.find("prompt");
    if (!pj) {
        send_json_error(fd, 400, "missing required field 'prompt'");
        return;
    }
    if (pj->is_string()) {
        prompt_texts.push_back(pj->str);
    } else if (pj->is_array()) {
        if (pj->arr.empty()) {
            send_json_error(fd, 400, "'prompt' array must not be empty");
            return;
        }
        for (const Json& e : pj->arr) {
            if (!e.is_string()) {
                send_json_error(fd, 400, "'prompt' array entries must be strings");
                return;
            }
            prompt_texts.push_back(e.str);
        }
    } else {
        send_json_error(fd, 400, "'prompt' must be a string or array of strings");
        return;
    }
    if (prompt_texts.size() > 16) {
        send_json_error(fd, 400, "too many prompts in one request (max 16)");
        return;
    }

    GenParams gp;
    bool stream = false;
    if (!parse_common_params(st.cfg, root, false, &gp, &stream, &err)) {
        send_json_error(fd, 400, err);
        return;
    }

    std::vector<std::vector<TokenId>> tokenized(prompt_texts.size());
    for (size_t i = 0; i < prompt_texts.size(); ++i) {
        int status = 500;
        if (!encode_prompt(st, prompt_texts[i], &tokenized[i], &status, &err)) {
            send_json_error(fd, status, err,
                            status >= 500 ? "server_error" : "invalid_request_error");
            return;
        }
    }

    const long long created = static_cast<long long>(std::time(nullptr));
    const std::string id = make_request_id("cmpl");

    std::unique_lock<std::mutex> lock(st.infer_mutex);
    if (stop_requested(st.cfg)) {
        send_json_error(fd, 503, "server shutting down", "server_error");
        return;
    }

    if (!stream) {
        Json choices = json_array();
        int total_prompt = 0;
        int total_completion = 0;
        int total_cached = 0;
        double prefill_s = 0.0;
        double decode_s = 0.0;
        for (size_t i = 0; i < tokenized.size(); ++i) {
            const GenResult r =
                generate_locked(st.engine, st.tokenizer, st.cfg, "/v1/completions",
                                tokenized[i], gp, false, DeltaCallback());
            if (!r.error.empty()) {
                send_json_error(fd, 500, r.error, "server_error");
                return;
            }
            total_prompt += r.prompt_tokens;
            total_completion += r.completion_tokens;
            total_cached += r.cached_tokens;
            prefill_s += r.prefill_s;
            decode_s += r.decode_s;

            Json ch = json_object();
            ch.set("text", json_string(r.text));
            ch.set("index", json_int(static_cast<long long>(i)));
            ch.set("logprobs", json_null());
            ch.set("finish_reason", json_string(finish_reason_string(r.finish)));
            choices.push(std::move(ch));
        }
        Json out = json_object();
        out.set("id", json_string(id));
        out.set("object", json_string("text_completion"));
        out.set("created", json_int(created));
        out.set("model", json_string(st.cfg.model_name));
        out.set("choices", std::move(choices));
        out.set("usage", make_usage(total_prompt, total_completion, total_cached));
        out.set("timings", make_timings(total_prompt, total_completion, prefill_s, decode_s));
        send_json_obj(fd, 200, out);
        return;
    }

    if (!send_sse_headers(fd)) return;
    int total_prompt = 0;
    int total_completion = 0;
    int total_cached = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    for (size_t i = 0; i < tokenized.size(); ++i) {
        Utf8Chunker chunker;
        DeltaCallback cb = [&](const std::string& bytes) -> bool {
            const std::string complete = chunker.push(bytes);
            if (complete.empty()) return true;
            return send_sse_data(fd, make_completion_chunk(id, created, st.cfg.model_name, i,
                                                          complete, nullptr));
        };
        const GenResult r =
            generate_locked(st.engine, st.tokenizer, st.cfg, "/v1/completions",
                            tokenized[i], gp, false, cb);
        if (!r.error.empty()) {
            send_sse_error(fd, r.error);
            return;
        }
        if (r.finish == GenFinish::ClientGone) return;
        if (r.finish == GenFinish::ServerStop) return;

        const std::string tail = chunker.flush();
        if (!tail.empty()) {
            if (!send_sse_data(fd, make_completion_chunk(id, created, st.cfg.model_name, i, tail,
                                                        nullptr))) {
                return;
            }
        }
        total_prompt += r.prompt_tokens;
        total_completion += r.completion_tokens;
        total_cached += r.cached_tokens;
        prefill_s += r.prefill_s;
        decode_s += r.decode_s;

        Json final_chunk =
            make_completion_chunk(id, created, st.cfg.model_name, i, "",
                                  finish_reason_string(r.finish));
        if (i + 1 == tokenized.size()) {
            final_chunk.set("usage", make_usage(total_prompt, total_completion, total_cached));
            final_chunk.set("timings", make_timings(total_prompt, total_completion, prefill_s,
                                                    decode_s));
        }
        if (!send_sse_data(fd, final_chunk)) return;
    }
    send_sse_done(fd);
}

// ===========================================================================
// POST /v1/chat/completions
// ===========================================================================

void handle_chat_completions(ServerState& st, int fd, const HttpRequest& req) {
    Json root;
    std::string err;
    if (!parse_json(req.body, &root, &err) || !root.is_object()) {
        send_json_error(fd, 400, err.empty() ? "request body must be a JSON object" : err);
        return;
    }

    std::vector<ChatMessage> messages;
    if (!parse_chat_messages(root, &messages, &err)) {
        send_json_error(fd, 400, err);
        return;
    }

    std::vector<std::string> tools;
    if (!parse_tools(root.find("tools"), &tools, &err)) {
        send_json_error(fd, 400, err);
        return;
    }

    bool enable_thinking = true;
    if (!parse_enable_thinking(root, &enable_thinking, &err)) {
        send_json_error(fd, 400, err);
        return;
    }

    GenParams gp;
    bool stream = false;
    if (!parse_common_params(st.cfg, root, true, &gp, &stream, &err)) {
        send_json_error(fd, 400, err);
        return;
    }

    const std::string prompt_text = apply_chat_template(messages, tools, true, enable_thinking);
    std::vector<TokenId> prompt;
    {
        int status = 500;
        if (!encode_prompt(st, prompt_text, &prompt, &status, &err)) {
            send_json_error(fd, status, err,
                            status >= 500 ? "server_error" : "invalid_request_error");
            return;
        }
    }

    const long long created = static_cast<long long>(std::time(nullptr));
    const std::string id = make_request_id("chatcmpl");

    std::unique_lock<std::mutex> lock(st.infer_mutex);
    if (stop_requested(st.cfg)) {
        send_json_error(fd, 503, "server shutting down", "server_error");
        return;
    }

    if (!stream) {
        const GenResult r = generate_locked(st.engine, st.tokenizer, st.cfg,
                                            "/v1/chat/completions", prompt, gp,
                                            enable_thinking, DeltaCallback());
        if (!r.error.empty()) {
            send_json_error(fd, 500, r.error, "server_error");
            return;
        }
        std::string reasoning_content;
        std::string content;
        ThinkSplitParser::split(r.text, &reasoning_content, &content, enable_thinking);

        std::vector<ToolCallDelta> tool_calls;
        if (!tools.empty()) {
            ToolCallParseResult parsed = parse_tool_calls_from_content(content);
            content = std::move(parsed.content);
            tool_calls = std::move(parsed.tool_calls);
        }

        Json msg = json_object();
        msg.set("role", json_string("assistant"));
        msg.set("content", json_string(content));
        msg.set("reasoning_content", json_string(reasoning_content));
        if (!tool_calls.empty()) {
            Json tc_arr = json_array();
            for (const ToolCallDelta& tc : tool_calls) {
                Json call = json_object();
                call.set("id", json_string(tc.id));
                call.set("type", json_string("function"));
                Json fn = json_object();
                fn.set("name", json_string(tc.name));
                fn.set("arguments", json_string(tc.arguments));
                call.set("function", std::move(fn));
                tc_arr.push(std::move(call));
            }
            msg.set("tool_calls", std::move(tc_arr));
        }

        Json ch = json_object();
        ch.set("index", json_int(0));
        ch.set("message", std::move(msg));
        ch.set("logprobs", json_null());
        ch.set("finish_reason", json_string(!tool_calls.empty() ? "tool_calls"
                                                                : finish_reason_string(r.finish)));
        Json choices = json_array();
        choices.push(std::move(ch));

        Json out = json_object();
        out.set("id", json_string(id));
        out.set("object", json_string("chat.completion"));
        out.set("created", json_int(created));
        out.set("model", json_string(st.cfg.model_name));
        out.set("choices", std::move(choices));
        out.set("usage", make_usage(r.prompt_tokens, r.completion_tokens, r.cached_tokens));
        out.set("timings", make_timings(r.prompt_tokens, r.completion_tokens, r.prefill_s,
                                        r.decode_s));
        send_json_obj(fd, 200, out);
        return;
    }

    if (!send_sse_headers(fd)) return;
    {
        Json role_delta = json_object();
        role_delta.set("role", json_string("assistant"));
        role_delta.set("content", json_string(""));
        if (!send_sse_data(fd, make_chat_chunk(id, created, st.cfg.model_name,
                                               std::move(role_delta), nullptr))) {
            return;
        }
    }

    ThinkSplitParser parser(enable_thinking);
    ToolCallParser tool_parser(!tools.empty());
    Utf8Chunker chunker;

    auto send_content_delta = [&](const std::string& content) -> bool {
        if (content.empty()) return true;
        Json delta = json_object();
        delta.set("content", json_string(content));
        return send_sse_data(fd, make_chat_chunk(id, created, st.cfg.model_name,
                                                 std::move(delta), nullptr));
    };

    auto send_tool_call_delta = [&](const ToolCallDelta& tc) -> bool {
        Json delta = json_object();
        Json calls = json_array();
        Json call = json_object();
        call.set("index", json_int(tc.index));
        call.set("id", json_string(tc.id));
        call.set("type", json_string("function"));
        Json fn = json_object();
        fn.set("name", json_string(tc.name));
        fn.set("arguments", json_string(tc.arguments));
        call.set("function", std::move(fn));
        calls.push(std::move(call));
        delta.set("tool_calls", std::move(calls));
        return send_sse_data(fd, make_chat_chunk(id, created, st.cfg.model_name,
                                                 std::move(delta), nullptr));
    };

    auto emit_tool_parser_delta = [&](const ToolCallParser::Delta& td) -> bool {
        if (!td.content.empty() && !send_content_delta(td.content)) return false;
        for (const ToolCallDelta& tc : td.tool_calls) {
            if (!send_tool_call_delta(tc)) return false;
        }
        return true;
    };

    auto emit_parser_delta = [&](const ThinkSplitParser::Delta& d) -> bool {
        if (!d.reasoning_content.empty()) {
            Json delta = json_object();
            delta.set("reasoning_content", json_string(d.reasoning_content));
            if (!send_sse_data(fd, make_chat_chunk(id, created, st.cfg.model_name,
                                                   std::move(delta), nullptr))) {
                return false;
            }
        }
        if (!d.content.empty()) {
            if (!emit_tool_parser_delta(tool_parser.feed(d.content))) return false;
        }
        return true;
    };

    DeltaCallback cb = [&](const std::string& bytes) -> bool {
        const std::string complete = chunker.push(bytes);
        if (complete.empty()) return true;
        return emit_parser_delta(parser.feed(complete));
    };

    const GenResult r =
        generate_locked(st.engine, st.tokenizer, st.cfg, "/v1/chat/completions", prompt, gp,
                        enable_thinking, cb);
    if (!r.error.empty()) {
        send_sse_error(fd, r.error);
        return;
    }
    if (r.finish == GenFinish::ClientGone) return;
    if (r.finish == GenFinish::ServerStop) return;

    const std::string tail = chunker.flush();
    if (!tail.empty()) {
        if (!emit_parser_delta(parser.feed(tail))) return;
    }
    if (!emit_parser_delta(parser.finish())) return;
    if (!emit_tool_parser_delta(tool_parser.finish())) return;

    Json empty_delta = json_object();
    Json final_chunk = make_chat_chunk(
        id, created, st.cfg.model_name, std::move(empty_delta),
        tool_parser.has_tool_calls() ? "tool_calls" : finish_reason_string(r.finish));
    final_chunk.set("usage", make_usage(r.prompt_tokens, r.completion_tokens, r.cached_tokens));
    final_chunk.set("timings", make_timings(r.prompt_tokens, r.completion_tokens, r.prefill_s,
                                            r.decode_s));
    if (!send_sse_data(fd, final_chunk)) return;
    send_sse_done(fd);
}

// ===========================================================================
// HTTP server lifecycle
// ===========================================================================

void handle_client(ServerState& st, int fd) {
    HttpRequest req;
    int status = 0;
    std::string err;
    if (!read_http_request(fd, &req, &status, &err)) {
        if (status == 0) return; // client disconnected before a request was read
        send_json_error(fd, status, err,
                        status >= 500 ? "server_error" : "invalid_request_error");
        return;
    }

    if (req.method == "OPTIONS") {
        send_options_response(fd);
        return;
    }

    std::string path = req.path;
    while (path.size() > 1 && path.back() == '/') path.pop_back();

    if (path == "/health") {
        if (req.method != "GET") {
            send_json_error(fd, 405, "method not allowed");
            return;
        }
        Json obj = json_object();
        obj.set("status", json_string("ok"));
        send_json_obj(fd, 200, obj);
        return;
    }

    if (path == "/v1/models") {
        if (req.method != "GET") {
            send_json_error(fd, 405, "method not allowed");
            return;
        }
        Json model = json_object();
        model.set("id", json_string(st.cfg.model_name));
        model.set("object", json_string("model"));
        model.set("created", json_int(static_cast<long long>(std::time(nullptr))));
        model.set("owned_by", json_string("maple-engine"));
        Json data = json_array();
        data.push(std::move(model));
        Json root = json_object();
        root.set("object", json_string("list"));
        root.set("data", std::move(data));
        send_json_obj(fd, 200, root);
        return;
    }

    if (path == "/v1/completions") {
        if (req.method != "POST") {
            send_json_error(fd, 405, "method not allowed");
            return;
        }
        handle_completions(st, fd, req);
        return;
    }

    if (path == "/v1/chat/completions") {
        if (req.method != "POST") {
            send_json_error(fd, 405, "method not allowed");
            return;
        }
        handle_chat_completions(st, fd, req);
        return;
    }

    send_json_error(fd, 404, "not found: " + path);
}

int create_listen_socket(const std::string& host, int port, std::string* err) {
    struct addrinfo hints;
    std::memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    const std::string port_str = std::to_string(port);
    const char* node = (host.empty() || host == "*") ? nullptr : host.c_str();
    struct addrinfo* res = nullptr;
    const int rc = getaddrinfo(node, port_str.c_str(), &hints, &res);
    if (rc != 0) {
        if (err) *err = std::string("getaddrinfo failed: ") + gai_strerror(rc);
        return -1;
    }
    int fd = -1;
    std::string last_err = "no usable address";
    for (struct addrinfo* ai = res; ai; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) {
            last_err = std::strerror(errno);
            continue;
        }
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef IPV6_V6ONLY
        if (ai->ai_family == AF_INET6) {
            int v6only = 0;
            ::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
        }
#endif
        if (::bind(fd, ai->ai_addr, ai->ai_addrlen) != 0) {
            last_err = std::strerror(errno);
            ::close(fd);
            fd = -1;
            continue;
        }
        if (::listen(fd, 128) != 0) {
            last_err = std::strerror(errno);
            ::close(fd);
            fd = -1;
            continue;
        }
        break;
    }
    freeaddrinfo(res);
    if (fd < 0 && err) {
        *err = "failed to bind " + host + ":" + port_str + ": " + last_err;
    }
    return fd;
}

} // namespace

int run_http_server(Engine& engine, const ServerConfig& cfg, std::string* err) {
    if (cfg.port <= 0 || cfg.port > 65535) {
        if (err) *err = "invalid port " + std::to_string(cfg.port);
        return 1;
    }

    std::unique_ptr<GgufFile> owned_gguf;
    Tokenizer owned_tokenizer;
    const Tokenizer* tokenizer = cfg.tokenizer;
    if (!tokenizer) {
        std::string path = cfg.model_path;
        if (path.empty()) {
            const char* env = std::getenv("MAPLE_MODEL_PATH");
            if (env && *env) path = env;
        }
        if (path.empty()) path = "models/maple-preview-TQ1_0-head-Q4_K.gguf";
        std::string e;
        owned_gguf = GgufFile::open(path, &e);
        if (!owned_gguf) {
            if (err) *err = "failed to open tokenizer model '" + path + "': " + e;
            return 1;
        }
        if (!Tokenizer::load(*owned_gguf, engine.config().n_vocab, &owned_tokenizer, &e)) {
            if (err) *err = "failed to load tokenizer from '" + path + "': " + e;
            return 1;
        }
        tokenizer = &owned_tokenizer;
    }

    std::string e;
    const int listen_fd = create_listen_socket(cfg.host, cfg.port, &e);
    if (listen_fd < 0) {
        if (err) *err = e;
        return 1;
    }

    auto state = std::make_shared<ServerState>(engine, *tokenizer, cfg);

    g_stop_requested = 0;
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    struct sigaction old_int;
    struct sigaction old_term;
    struct sigaction old_pipe;
    const bool have_int = (sigaction(SIGINT, &sa, &old_int) == 0);
    const bool have_term = (sigaction(SIGTERM, &sa, &old_term) == 0);
    struct sigaction ign;
    std::memset(&ign, 0, sizeof(ign));
    ign.sa_handler = SIG_IGN;
    sigemptyset(&ign.sa_mask);
    const bool have_pipe = (sigaction(SIGPIPE, &ign, &old_pipe) == 0);

    if (!cfg.telemetry) {
        std::fprintf(stderr,
                     "maple-engine: OpenAI-compatible server listening on http://%s:%d "
                     "(model=%s, max_context=%d)\n",
                     cfg.host.c_str(), cfg.port, cfg.model_name.c_str(),
                     engine.config().max_context);
        std::fflush(stderr);
    }

    while (!stop_requested(cfg)) {
        if (cfg.external_reset_kv &&
            cfg.external_reset_kv->exchange(false, std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(state->infer_mutex);
            engine.reset();
            if (cfg.telemetry) {
                cfg.telemetry->set_n_past(0);
                cfg.telemetry->set_snapshots(engine.snapshot_lengths());
                cfg.telemetry->abort_request();
            } else {
                std::fprintf(stderr, "maple-engine: KV cache reset\n");
                std::fflush(stderr);
            }
        }
        struct pollfd pfd;
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        const int pr = ::poll(&pfd, 1, 100);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        if (!(pfd.revents & POLLIN)) {
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) break;
            continue;
        }
        struct sockaddr_storage ss;
        socklen_t sslen = sizeof(ss);
        const int cfd = ::accept(listen_fd, reinterpret_cast<struct sockaddr*>(&ss), &sslen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (stop_requested(cfg)) break;
            continue;
        }
        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        struct timeval snd_timeout;
        snd_timeout.tv_sec = 30;
        snd_timeout.tv_usec = 0;
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_timeout, sizeof(snd_timeout));

        {
            std::lock_guard<std::mutex> lk(state->active_mu);
            ++state->active_handlers;
        }
        try {
            std::thread([state, cfd]() {
                handle_client(*state, cfd);
                ::close(cfd);
                {
                    std::lock_guard<std::mutex> lk(state->active_mu);
                    --state->active_handlers;
                    state->active_cv.notify_all();
                }
            }).detach();
        } catch (...) {
            ::close(cfd);
            std::lock_guard<std::mutex> lk(state->active_mu);
            --state->active_handlers;
            state->active_cv.notify_all();
        }
    }

    // If the TUI requested the stop (not a signal), mirror it into the global
    // flag so any in-flight handler blocked in recv_some() exits promptly.
    if (cfg.external_stop && cfg.external_stop->load(std::memory_order_relaxed)) {
        g_stop_requested = 1;
    }
    ::close(listen_fd);
    if (have_int) sigaction(SIGINT, &old_int, nullptr);
    if (have_term) sigaction(SIGTERM, &old_term, nullptr);
    if (have_pipe) sigaction(SIGPIPE, &old_pipe, nullptr);

    {
        std::unique_lock<std::mutex> lk(state->active_mu);
        state->active_cv.wait(lk, [&state]() { return state->active_handlers == 0; });
    }
    return 0;
}

} // namespace maple
