#include "gguf.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace maple {
namespace {

// GGUF value types.
enum : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

struct TypeInfo {
    uint32_t block_size;
    uint32_t type_size;
};

bool type_info(uint32_t type, TypeInfo* out) {
    switch (type) {
        case 0:  *out = {1, 4};   return true; // F32
        case 1:  *out = {1, 2};   return true; // F16
        case 2:  *out = {32, 18}; return true; // Q4_0
        case 3:  *out = {32, 20}; return true; // Q4_1
        case 6:  *out = {32, 22}; return true; // Q5_0
        case 7:  *out = {32, 24}; return true; // Q5_1
        case 8:  *out = {32, 34}; return true; // Q8_0
        case 9:  *out = {32, 40}; return true; // Q8_1
        case 10: *out = {256, 84};  return true; // Q2_K
        case 11: *out = {256, 110}; return true; // Q3_K
        case 12: *out = {256, 144}; return true; // Q4_K
        case 13: *out = {256, 176}; return true; // Q5_K
        case 14: *out = {256, 210}; return true; // Q6_K
        case 15: *out = {256, 292}; return true; // Q8_K
        case 24: *out = {1, 1};     return true; // I8
        case 25: *out = {1, 2};     return true; // I16
        case 26: *out = {1, 4};     return true; // I32
        case 27: *out = {1, 8};     return true; // I64
        case 28: *out = {1, 8};     return true; // F64
        case 30: *out = {1, 2};     return true; // BF16
        case 34: *out = {256, 54};  return true; // TQ1_0 (this fork)
        case 35: *out = {256, 66};  return true; // TQ2_0
        default: return false;
    }
}

bool is_int_type(uint32_t t) {
    return t == GGUF_TYPE_UINT8 || t == GGUF_TYPE_INT8 || t == GGUF_TYPE_UINT16 ||
           t == GGUF_TYPE_INT16 || t == GGUF_TYPE_UINT32 || t == GGUF_TYPE_INT32 ||
           t == GGUF_TYPE_UINT64 || t == GGUF_TYPE_INT64;
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

struct MetaValue {
    uint32_t type = 0;
    bool     is_array = false;
    uint32_t elem_type = 0;
    bool     b = false;
    int64_t  i = 0;
    double   f = 0.0;
    std::string s;
    std::vector<int64_t> ivals;
    std::vector<double> fvals;
    std::vector<uint8_t> bvals;
    std::vector<std::string> svals;
};

} // namespace

struct GgufFile::Impl {
    std::string path;
    int fd = -1;
    uint8_t* map = nullptr;
    size_t size = 0;
    uint64_t data_start = 0;
    std::vector<Tensor> tensors;
    std::unordered_map<std::string, size_t> tensor_index;
    std::unordered_map<std::string, MetaValue> meta;

    ~Impl() {
        if (map && map != MAP_FAILED) {
            ::munmap(map, size);
        }
        if (fd >= 0) {
            ::close(fd);
        }
    }
};

namespace {

class Cursor {
public:
    Cursor(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    size_t pos() const { return pos_; }
    size_t remaining() const { return size_ - pos_; }

    bool read_bytes(void* dst, size_t n) {
        if (n > remaining()) return false;
        if (n) std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }

    template <typename T>
    bool read(T* out) {
        return read_bytes(out, sizeof(T));
    }

    bool read_string(std::string* out) {
        uint64_t len = 0;
        if (!read(&len)) return false;
        if (len > remaining()) return false;
        if (len > (uint64_t)std::numeric_limits<size_t>::max()) return false;
        out->assign(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return true;
    }

    // Skips a value of type `t` (used only for unsupported nested arrays).
    bool skip_value(uint32_t t) {
        switch (t) {
            case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL:
                return skip(1);
            case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16:
                return skip(2);
            case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32:
                return skip(4);
            case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64:
                return skip(8);
            case GGUF_TYPE_STRING: {
                std::string tmp;
                return read_string(&tmp);
            }
            case GGUF_TYPE_ARRAY: {
                uint32_t et = 0;
                uint64_t n = 0;
                if (!read(&et) || !read(&n)) return false;
                for (uint64_t k = 0; k < n; ++k) {
                    if (!skip_value(et)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }

    bool skip(size_t n) {
        if (n > remaining()) return false;
        pos_ += n;
        return true;
    }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

bool parse_scalar(Cursor& c, uint32_t t, MetaValue* v) {
    v->type = t;
    v->is_array = false;
    switch (t) {
        case GGUF_TYPE_UINT8: { uint8_t x; if (!c.read(&x)) return false; v->i = x; return true; }
        case GGUF_TYPE_INT8:  { int8_t x;  if (!c.read(&x)) return false; v->i = x; return true; }
        case GGUF_TYPE_UINT16: { uint16_t x; if (!c.read(&x)) return false; v->i = x; return true; }
        case GGUF_TYPE_INT16:  { int16_t x;  if (!c.read(&x)) return false; v->i = x; return true; }
        case GGUF_TYPE_UINT32: { uint32_t x; if (!c.read(&x)) return false; v->i = x; return true; }
        case GGUF_TYPE_INT32:  { int32_t x;  if (!c.read(&x)) return false; v->i = x; return true; }
        case GGUF_TYPE_UINT64: { uint64_t x; if (!c.read(&x)) return false; v->i = (int64_t)x; return true; }
        case GGUF_TYPE_INT64:  { int64_t x;  if (!c.read(&x)) return false; v->i = x; return true; }
        case GGUF_TYPE_FLOAT32: { float x; if (!c.read(&x)) return false; v->f = x; return true; }
        case GGUF_TYPE_FLOAT64: { double x; if (!c.read(&x)) return false; v->f = x; return true; }
        case GGUF_TYPE_BOOL: { uint8_t x; if (!c.read(&x)) return false; v->b = (x != 0); return true; }
        case GGUF_TYPE_STRING: return c.read_string(&v->s);
        default: return false;
    }
}

bool parse_value(Cursor& c, uint32_t t, MetaValue* v, std::string* err) {
    if (t != GGUF_TYPE_ARRAY) {
        if (!parse_scalar(c, t, v)) {
            if (err) *err = "truncated or unsupported GGUF metadata value";
            return false;
        }
        return true;
    }

    uint32_t et = 0;
    uint64_t n = 0;
    if (!c.read(&et) || !c.read(&n)) {
        if (err) *err = "truncated GGUF array header";
        return false;
    }
    v->type = t;
    v->is_array = true;
    v->elem_type = et;
    if (n > (1ull << 32)) {
        if (err) *err = "GGUF array too large";
        return false;
    }
    if (et == GGUF_TYPE_STRING) {
        v->svals.reserve(static_cast<size_t>(n));
        for (uint64_t k = 0; k < n; ++k) {
            std::string s;
            if (!c.read_string(&s)) {
                if (err) *err = "truncated GGUF string array";
                return false;
            }
            v->svals.push_back(std::move(s));
        }
        return true;
    }
    if (et == GGUF_TYPE_FLOAT32 || et == GGUF_TYPE_FLOAT64) {
        v->fvals.reserve(static_cast<size_t>(n));
        for (uint64_t k = 0; k < n; ++k) {
            if (et == GGUF_TYPE_FLOAT32) {
                float x;
                if (!c.read(&x)) { if (err) *err = "truncated GGUF float array"; return false; }
                v->fvals.push_back(static_cast<double>(x));
            } else {
                double x;
                if (!c.read(&x)) { if (err) *err = "truncated GGUF double array"; return false; }
                v->fvals.push_back(x);
            }
        }
        return true;
    }
    if (is_int_type(et)) {
        v->ivals.reserve(static_cast<size_t>(n));
        for (uint64_t k = 0; k < n; ++k) {
            MetaValue tmp;
            if (!parse_scalar(c, et, &tmp)) {
                if (err) *err = "truncated GGUF integer array";
                return false;
            }
            v->ivals.push_back(tmp.i);
        }
        return true;
    }
    if (et == GGUF_TYPE_BOOL) {
        v->bvals.reserve(static_cast<size_t>(n));
        for (uint64_t k = 0; k < n; ++k) {
            uint8_t x;
            if (!c.read(&x)) { if (err) *err = "truncated GGUF bool array"; return false; }
            v->bvals.push_back(x != 0 ? 1 : 0);
        }
        return true;
    }
    // Nested arrays are not used by any supported GGUF; skip them.
    for (uint64_t k = 0; k < n; ++k) {
        if (!c.skip_value(et)) {
            if (err) *err = "truncated GGUF array";
            return false;
        }
    }
    return true;
}

} // namespace

GgufFile::GgufFile() = default;
GgufFile::~GgufFile() = default;
GgufFile::GgufFile(GgufFile&&) noexcept = default;
GgufFile& GgufFile::operator=(GgufFile&&) noexcept = default;

std::unique_ptr<GgufFile> GgufFile::open(const std::string& path, std::string* err) {
    auto fail = [&](const std::string& msg) -> std::unique_ptr<GgufFile> {
        if (err) *err = msg;
        return nullptr;
    };

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return fail("cannot open GGUF '" + path + "': " + std::strerror(errno));
    }
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        int e = errno;
        ::close(fd);
        return fail("cannot stat GGUF '" + path + "': " + std::strerror(e));
    }
    if (!S_ISREG(st.st_mode) || st.st_size <= 0) {
        ::close(fd);
        return fail("GGUF path is not a non-empty regular file: " + path);
    }
    size_t size = static_cast<size_t>(st.st_size);
    void* m = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
        int e = errno;
        ::close(fd);
        return fail("mmap failed for '" + path + "': " + std::strerror(e));
    }

    auto file = std::unique_ptr<GgufFile>(new GgufFile());
    file->impl_.reset(new Impl());
    Impl& im = *file->impl_;
    im.path = path;
    im.fd = fd;
    im.map = static_cast<uint8_t*>(m);
    im.size = size;

    Cursor c(im.map, im.size);

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!c.read(&magic) || !c.read(&version) || !c.read(&n_tensors) || !c.read(&n_kv)) {
        return fail("truncated GGUF header");
    }
    if (magic != 0x46554747u) { // "GGUF" little endian
        return fail("bad GGUF magic");
    }
    if (version != 3) {
        return fail("unsupported GGUF version " + std::to_string(version) + " (expected 3)");
    }
    if (n_kv > 100000 || n_tensors > 1000000) {
        return fail("GGUF header counts out of range");
    }

    im.meta.reserve(static_cast<size_t>(n_kv));
    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key;
        if (!c.read_string(&key)) return fail("truncated GGUF metadata key");
        uint32_t t = 0;
        if (!c.read(&t)) return fail("truncated GGUF metadata type");
        MetaValue v;
        std::string perr;
        if (!parse_value(c, t, &v, &perr)) {
            return fail("metadata key '" + key + "': " + perr);
        }
        im.meta[key] = std::move(v);
    }

    uint32_t alignment = 32;
    {
        auto it = im.meta.find("general.alignment");
        if (it != im.meta.end() && !it->second.is_array && it->second.type == GGUF_TYPE_UINT32) {
            uint32_t a = static_cast<uint32_t>(it->second.i);
            if (a == 0 || (a & (a - 1)) != 0) {
                return fail("invalid general.alignment in GGUF");
            }
            alignment = a;
        }
    }

    im.tensors.reserve(static_cast<size_t>(n_tensors));
    im.tensor_index.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t k = 0; k < n_tensors; ++k) {
        Tensor t;
        if (!c.read_string(&t.name)) return fail("truncated GGUF tensor name");
        if (!c.read(&t.n_dims)) return fail("truncated GGUF tensor n_dims");
        if (t.n_dims == 0 || t.n_dims > 4) {
            return fail("tensor '" + t.name + "': unsupported n_dims " + std::to_string(t.n_dims));
        }
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            uint64_t ne = 0;
            if (!c.read(&ne)) return fail("truncated GGUF tensor dims");
            if (ne == 0 || ne > (1ull << 40)) {
                return fail("tensor '" + t.name + "': invalid dimension");
            }
            t.ne[d] = static_cast<int64_t>(ne);
        }
        for (uint32_t d = t.n_dims; d < 4; ++d) t.ne[d] = 1;
        if (!c.read(&t.type)) return fail("truncated GGUF tensor type");
        if (!c.read(&t.offset)) return fail("truncated GGUF tensor offset");

        TypeInfo ti{};
        if (!type_info(t.type, &ti)) {
            return fail("tensor '" + t.name + "': unknown ggml type id " + std::to_string(t.type));
        }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            nelem *= static_cast<uint64_t>(t.ne[d]);
        }
        if (nelem % ti.block_size != 0) {
            return fail("tensor '" + t.name + "': element count not divisible by block size");
        }
        t.nbytes = (nelem / ti.block_size) * ti.type_size;
        if (im.tensor_index.count(t.name)) {
            return fail("duplicate tensor '" + t.name + "'");
        }
        im.tensor_index.emplace(t.name, im.tensors.size());
        im.tensors.push_back(std::move(t));
    }

    uint64_t header_end = c.pos();
    im.data_start = align_up(header_end, alignment);
    if (im.data_start > im.size) {
        return fail("GGUF data section starts past end of file");
    }
    for (const Tensor& t : im.tensors) {
        if (t.offset > im.size - im.data_start ||
            t.nbytes > im.size - im.data_start - t.offset) {
            return fail("tensor '" + t.name + "' data out of file bounds");
        }
    }
    return file;
}

const std::string& GgufFile::path() const { return impl_->path; }
const uint8_t* GgufFile::map() const { return impl_->map; }
size_t GgufFile::size() const { return impl_->size; }
uint64_t GgufFile::data_start() const { return impl_->data_start; }

const GgufFile::Tensor* GgufFile::find(const char* name) const {
    if (!name) return nullptr;
    auto it = impl_->tensor_index.find(name);
    if (it == impl_->tensor_index.end()) return nullptr;
    return &impl_->tensors[it->second];
}

const std::vector<GgufFile::Tensor>& GgufFile::tensors() const { return impl_->tensors; }

const uint8_t* GgufFile::tensor_data(const Tensor& t) const {
    return impl_->map + impl_->data_start + t.offset;
}

namespace {

const MetaValue* find_meta(const std::unordered_map<std::string, MetaValue>& meta, const char* key) {
    if (!key) return nullptr;
    auto it = meta.find(key);
    return it == meta.end() ? nullptr : &it->second;
}

bool to_u32(const MetaValue& v, uint32_t* out) {
    if (v.is_array) return false;
    switch (v.type) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_UINT16: case GGUF_TYPE_UINT32: {
            if (v.i < 0 || v.i > 0xFFFFFFFFll) return false;
            *out = static_cast<uint32_t>(v.i);
            return true;
        }
        case GGUF_TYPE_INT8: case GGUF_TYPE_INT16: case GGUF_TYPE_INT32:
        case GGUF_TYPE_INT64: {
            if (v.i < 0 || v.i > 0xFFFFFFFFll) return false;
            *out = static_cast<uint32_t>(v.i);
            return true;
        }
        case GGUF_TYPE_UINT64: {
            uint64_t u = static_cast<uint64_t>(v.i);
            if (u > 0xFFFFFFFFull) return false;
            *out = static_cast<uint32_t>(u);
            return true;
        }
        case GGUF_TYPE_BOOL:
            *out = v.b ? 1u : 0u;
            return true;
        default:
            return false;
    }
}

bool to_i32(const MetaValue& v, int32_t* out) {
    if (v.is_array) return false;
    switch (v.type) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16: case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32:
        case GGUF_TYPE_INT64: {
            if (v.i < std::numeric_limits<int32_t>::min() ||
                v.i > std::numeric_limits<int32_t>::max()) return false;
            *out = static_cast<int32_t>(v.i);
            return true;
        }
        case GGUF_TYPE_UINT64: {
            uint64_t u = static_cast<uint64_t>(v.i);
            if (u > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
            *out = static_cast<int32_t>(u);
            return true;
        }
        case GGUF_TYPE_BOOL:
            *out = v.b ? 1 : 0;
            return true;
        default:
            return false;
    }
}

} // namespace

bool GgufFile::get_u32(const char* key, uint32_t* out) const {
    const MetaValue* v = find_meta(impl_->meta, key);
    return v && out && to_u32(*v, out);
}

bool GgufFile::get_i32(const char* key, int32_t* out) const {
    const MetaValue* v = find_meta(impl_->meta, key);
    return v && out && to_i32(*v, out);
}

bool GgufFile::get_f32(const char* key, float* out) const {
    const MetaValue* v = find_meta(impl_->meta, key);
    if (!v || !out || v->is_array) return false;
    if (v->type == GGUF_TYPE_FLOAT32 || v->type == GGUF_TYPE_FLOAT64) {
        *out = static_cast<float>(v->f);
        return true;
    }
    return false;
}

bool GgufFile::get_bool(const char* key, bool* out) const {
    const MetaValue* v = find_meta(impl_->meta, key);
    if (!v || !out || v->is_array) return false;
    switch (v->type) {
        case GGUF_TYPE_BOOL:
            *out = v->b;
            return true;
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16: case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32:
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64:
            *out = (v->i != 0);
            return true;
        default:
            return false;
    }
}

bool GgufFile::get_string(const char* key, std::string* out) const {
    const MetaValue* v = find_meta(impl_->meta, key);
    if (!v || !out || v->is_array || v->type != GGUF_TYPE_STRING) return false;
    *out = v->s;
    return true;
}

bool GgufFile::get_u32_array(const char* key, std::vector<uint32_t>* out) const {
    const MetaValue* v = find_meta(impl_->meta, key);
    if (!v || !out || !v->is_array) return false;
    std::vector<uint32_t> res;
    if (v->elem_type == GGUF_TYPE_BOOL) {
        res.reserve(v->bvals.size());
        for (uint8_t b : v->bvals) res.push_back(b ? 1u : 0u);
    } else if (is_int_type(v->elem_type)) {
        res.reserve(v->ivals.size());
        for (int64_t x : v->ivals) {
            if (x < 0 || x > 0xFFFFFFFFll) return false;
            res.push_back(static_cast<uint32_t>(x));
        }
    } else {
        return false;
    }
    *out = std::move(res);
    return true;
}

bool GgufFile::get_f32_array(const char* key, std::vector<float>* out) const {
    const MetaValue* v = find_meta(impl_->meta, key);
    if (!v || !out || !v->is_array) return false;
    if (v->elem_type != GGUF_TYPE_FLOAT32 && v->elem_type != GGUF_TYPE_FLOAT64) return false;
    std::vector<float> res;
    res.reserve(v->fvals.size());
    for (double x : v->fvals) res.push_back(static_cast<float>(x));
    *out = std::move(res);
    return true;
}

bool GgufFile::get_bool_array(const char* key, std::vector<uint8_t>* out) const {
    const MetaValue* v = find_meta(impl_->meta, key);
    if (!v || !out || !v->is_array) return false;
    std::vector<uint8_t> res;
    if (v->elem_type == GGUF_TYPE_BOOL) {
        res = v->bvals;
    } else if (is_int_type(v->elem_type)) {
        res.reserve(v->ivals.size());
        for (int64_t x : v->ivals) res.push_back(x != 0 ? 1 : 0);
    } else {
        return false;
    }
    *out = std::move(res);
    return true;
}

bool GgufFile::get_string_array(const char* key, std::vector<std::string>* out) const {
    const MetaValue* v = find_meta(impl_->meta, key);
    if (!v || !out || !v->is_array || v->elem_type != GGUF_TYPE_STRING) return false;
    *out = v->svals;
    return true;
}

} // namespace maple
