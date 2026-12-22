// Shared test helpers for maple-engine verification.
// Owned by Agent E (tests only). Header-only, usable from C++ and CUDA TUs.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace maple_test {

inline int g_checks = 0;
inline int g_failures = 0;

inline void report_failure(const char* file, int line, const char* expr,
                           const std::string& detail = std::string()) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] %s:%d: %s%s%s\n", file, line, expr,
                 detail.empty() ? "" : " -- ", detail.c_str());
    if (g_failures > 200) {
        std::fprintf(stderr, "too many failures, aborting\n");
        std::exit(2);
    }
}

inline int summary(const char* name) {
    std::printf("%s: %d checks, %d failures\n", name, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

// Deterministic xorshift64* RNG.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0x9E3779B97F4A7C15ull) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}

    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32); }
    float uniform(float lo = -1.0f, float hi = 1.0f) {
        // 24 random bits in [0,1)
        const float u = static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    int range(int n) { return n <= 0 ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(n)); }
    bool coin() { return (next_u64() & 1ull) != 0; }
    float normal() {
        // Box-Muller, deterministic.
        float u1 = uniform(1e-7f, 1.0f);
        float u2 = uniform(0.0f, 1.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530717958647692f * u2);
    }
};

inline void fill_uniform(float* p, size_t n, Rng& r, float lo = -1.0f, float hi = 1.0f) {
    for (size_t i = 0; i < n; ++i) p[i] = r.uniform(lo, hi);
}

inline void fill_normal(float* p, size_t n, Rng& r, float mean = 0.0f, float stddev = 1.0f) {
    for (size_t i = 0; i < n; ++i) p[i] = mean + stddev * r.normal();
}

inline std::string source_dir() {
#ifdef MAPLE_SOURCE_DIR
    return MAPLE_SOURCE_DIR;
#else
    return ".";
#endif
}

inline std::string model_path() {
#ifdef MAPLE_GGUF_PATH
    return MAPLE_GGUF_PATH;
#else
    return source_dir() + "/models/maple-preview-TQ1_0-head-Q4_K.gguf";
#endif
}

inline bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

inline std::vector<uint8_t> read_file(const std::string& path, bool* ok = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (ok) *ok = false;
        return {};
    }
    f.seekg(0, std::ios::end);
    std::streamoff sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> out(static_cast<size_t>(std::max<std::streamoff>(sz, 0)));
    if (!out.empty()) f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (ok) *ok = true;
    return out;
}

inline bool write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (bytes) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    return f.good();
}

// Parses a very small JSON prompt file: {"tokens":[...]} or a bare [...] array.
// Returns false on parse error / no numbers.
inline bool parse_token_json(const std::string& text, std::vector<int32_t>* out) {
    out->clear();
    const char* p = text.c_str();
    // find first '['
    const char* b = std::strchr(p, '[');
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
            // Skip a string value (e.g. "name": "...") and keep scanning.
            ++b;
            while (*b && *b != '"') {
                if (*b == '\\' && b[1]) ++b;
                ++b;
            }
            if (*b) ++b;
        } else if (*b == '{' || *b == ':' || *b == '}') {
            ++b;
        } else {
            ++b;
        }
    }
    return !out->empty();
}

inline std::string arg_value(int argc, char** argv, const char* flag, const std::string& def = std::string()) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0 && i + 1 < argc) return argv[i + 1];
        std::string pref = std::string(flag) + "=";
        if (std::strncmp(argv[i], pref.c_str(), pref.size()) == 0) return argv[i] + pref.size();
    }
    return def;
}

inline bool arg_present(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return true;
        std::string pref = std::string(flag) + "=";
        if (std::strncmp(argv[i], pref.c_str(), pref.size()) == 0) return true;
    }
    return false;
}

}  // namespace maple_test

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++maple_test::g_checks;                                                  \
        if (!(cond)) maple_test::report_failure(__FILE__, __LINE__, #cond);      \
    } while (0)

#define CHECK_MSG(cond, msg)                                                     \
    do {                                                                         \
        ++maple_test::g_checks;                                                  \
        if (!(cond)) maple_test::report_failure(__FILE__, __LINE__, #cond, (msg)); \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                    \
    do {                                                                         \
        ++maple_test::g_checks;                                                  \
        const double _a = static_cast<double>(a);                                \
        const double _b = static_cast<double>(b);                                \
        if (!(std::isfinite(_a) && std::isfinite(_b) &&                          \
              std::fabs(_a - _b) <= static_cast<double>(tol))) {                 \
            char _buf[256];                                                      \
            std::snprintf(_buf, sizeof(_buf), "got %.9g expected %.9g (tol %.3g)", \
                          _a, _b, static_cast<double>(tol));                     \
            maple_test::report_failure(__FILE__, __LINE__, #a " ~= " #b, _buf);  \
        }                                                                        \
    } while (0)

// Relative error gate: |a-b| <= rel * max(1, |b|) (or custom scale).
#define CHECK_REL(a, b, rel)                                                     \
    do {                                                                         \
        ++maple_test::g_checks;                                                  \
        const double _a = static_cast<double>(a);                                \
        const double _b = static_cast<double>(b);                                \
        const double _scale = std::max(1.0, std::fabs(_b));                      \
        if (!(std::isfinite(_a) && std::isfinite(_b) &&                          \
              std::fabs(_a - _b) <= static_cast<double>(rel) * _scale)) {        \
            char _buf[256];                                                      \
            std::snprintf(_buf, sizeof(_buf), "got %.9g expected %.9g (rel %.3g, scale %.3g)", \
                          _a, _b, static_cast<double>(rel), _scale);             \
            maple_test::report_failure(__FILE__, __LINE__, #a " ~= " #b, _buf);  \
        }                                                                        \
    } while (0)

#define CHECK_EQ(a, b)                                                           \
    do {                                                                         \
        ++maple_test::g_checks;                                                  \
        const auto _a = (a);                                                     \
        const auto _b = (b);                                                     \
        if (!(_a == _b)) {                                                       \
            char _buf[256];                                                      \
            std::snprintf(_buf, sizeof(_buf), "got %lld expected %lld",          \
                          static_cast<long long>(_a), static_cast<long long>(_b)); \
            maple_test::report_failure(__FILE__, __LINE__, #a " == " #b, _buf);  \
        }                                                                        \
    } while (0)

#define CHECK_CUDA(call)                                                         \
    do {                                                                         \
        ++maple_test::g_checks;                                                  \
        cudaError_t _e = (call);                                                 \
        if (_e != cudaSuccess) {                                                 \
            char _buf[256];                                                      \
            std::snprintf(_buf, sizeof(_buf), "CUDA error %d: %s", (int)_e,      \
                          cudaGetErrorString(_e));                               \
            maple_test::report_failure(__FILE__, __LINE__, #call, _buf);         \
        }                                                                        \
    } while (0)

namespace maple_test {

inline bool cuda_available() {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count <= 0) {
        cudaGetLastError();
        return false;
    }
    return true;
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { alloc(n); }
    ~DeviceBuffer() { free_buf(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            free_buf();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        free_buf();
        count = n;
        if (n == 0) return;
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T));
        if (e != cudaSuccess) {
            ptr = nullptr;
            count = 0;
            std::fprintf(stderr, "cudaMalloc(%zu) failed: %s\n", n * sizeof(T), cudaGetErrorString(e));
        }
    }
    void free_buf() {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        count = 0;
    }
    void zero() {
        if (ptr && count) cudaMemset(ptr, 0, count * sizeof(T));
    }
    void upload(const T* host, size_t n) {
        if (n) cudaMemcpy(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice);
    }
    void download(T* host, size_t n) const {
        if (n) cudaMemcpy(host, ptr, n * sizeof(T), cudaMemcpyDeviceToHost);
    }
};

}  // namespace maple_test
