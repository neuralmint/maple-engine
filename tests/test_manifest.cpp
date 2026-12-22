// L0 manifest / format / planning tests for Maple-Preview GGUF v3.
// Verifies header, metadata, every tensor descriptor, ModelConfig.load,
// and the byte-exact memory plans of §2.2 / §3 / §9.1.
#include "test_util.h"

#include "config.h"
#include "gguf.h"
#include "kv_cache.h"
#include "router.h"
#include "weights.h"
#include "workspace.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

using maple::GgufFile;
using maple::ModelConfig;
using maple::RouterFormat;

constexpr uint64_t kMiB = 1048576ull;

// §2.2 constants.
constexpr uint64_t kFileSize = 4984016416ull;
constexpr uint64_t kDataStart = 5951008ull;
constexpr uint64_t kDataBytes = 4978065408ull;
constexpr uint64_t kLmHeadBytes = 175030272ull;      // 166.921875 MiB
constexpr uint64_t kLayerBytes = 174195712ull;       // 166.1259765625 MiB
constexpr uint64_t kWeightsGpuBytes = 4355735552ull; // 4153.953125 MiB
constexpr uint64_t kLayersTotalBytes = 4180697088ull;
constexpr uint64_t kEmbedOffset = 175038464ull;
constexpr uint64_t kEmbedBytes = 622329856ull;       // 593.5 MiB

struct LayerTensorSpec {
    const char* suffix;
    uint32_t type;
    uint32_t n_dims;
    int64_t ne[4];
    uint64_t nbytes;
    uint64_t offset_in_layer0;
};

const LayerTensorSpec kLayerSpecs[] = {
    {"attn_k.weight",        34, 2, {2048, 512, 1, 1},       221184,   797368320},
    {"attn_k_norm.weight",    0, 1, {128, 1, 1, 1},             512,   797589504},
    {"attn_norm.weight",      0, 1, {2048, 1, 1, 1},           8192,   797590016},
    {"attn_output.weight",   34, 2, {2048, 2048, 1, 1},       884736,   797598208},
    {"attn_q.weight",        34, 2, {2048, 2048, 1, 1},       884736,   798482944},
    {"attn_q_norm.weight",    0, 1, {128, 1, 1, 1},             512,   799367680},
    {"attn_v.weight",        34, 2, {2048, 512, 1, 1},        221184,   799368192},
    {"ffn_down_exps.weight", 34, 3, {512, 2048, 256, 1},    56623104,   799589376},
    {"ffn_gate_exps.weight", 34, 3, {2048, 512, 256, 1},    56623104,   856212480},
    {"ffn_gate_inp.weight",   0, 2, {2048, 256, 1, 1},       2097152,   912835584},
    {"ffn_norm.weight",       0, 1, {2048, 1, 1, 1},           8192,   914932736},
    {"ffn_up_exps.weight",   34, 3, {2048, 512, 256, 1},    56623104,   914940928},
};

void fail_open(const char* what) {
    std::fprintf(stderr, "[FAIL] %s\n", what);
    ++maple_test::g_failures;
}

void test_open_errors() {
    std::string err = "sentinel";
    auto bad = GgufFile::open("/tmp/opencode/definitely_missing_manifest.gguf", &err);
    CHECK(bad == nullptr);
    CHECK(!err.empty());

    // Bad magic / truncated file.
    const uint8_t junk[16] = {'N', 'O', 'P', 'E', 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const std::string tmp = "/tmp/opencode/maple_bad_magic.gguf";
    CHECK(maple_test::write_file(tmp, junk, sizeof(junk)));
    err.clear();
    auto bad2 = GgufFile::open(tmp, &err);
    CHECK(bad2 == nullptr);
    CHECK(!err.empty());
    std::remove(tmp.c_str());
}

void test_header_and_tensors(GgufFile& g) {
    CHECK_EQ(g.size(), kFileSize);
    CHECK(g.map() != nullptr);
    CHECK_EQ(g.data_start(), kDataStart);
    CHECK(g.path() == maple_test::model_path());
    CHECK_EQ(g.tensors().size(), 291u);
    CHECK(g.find("does_not_exist") == nullptr);

    // Type histogram: 168 TQ1_0, 121 F32, 1 Q4_K, 1 F16.
    int n_tq1 = 0, n_f32 = 0, n_q4k = 0, n_f16 = 0, n_other = 0;
    uint64_t total_nbytes = 0;
    uint64_t gpu_bytes = 0;
    for (const auto& t : g.tensors()) {
        total_nbytes += t.nbytes;
        if (t.type == 34) ++n_tq1;
        else if (t.type == 0) ++n_f32;
        else if (t.type == 12) ++n_q4k;
        else if (t.type == 1) ++n_f16;
        else ++n_other;
        CHECK_MSG(t.name.rfind("blk.", 0) == 0 ||
                  t.name == "output.weight" || t.name == "output_norm.weight" ||
                  t.name == "token_embd.weight", t.name.c_str());
        CHECK_EQ(t.offset % 32, 0ull);
        CHECK(t.n_dims >= 1 && t.n_dims <= 3);
        CHECK(t.nbytes > 0);
        CHECK(t.offset + t.nbytes <= kDataBytes);
        if (t.name != "token_embd.weight") gpu_bytes += t.nbytes;
    }
    CHECK_EQ(n_tq1, 168);
    CHECK_EQ(n_f32, 121);
    CHECK_EQ(n_q4k, 1);
    CHECK_EQ(n_f16, 1);
    CHECK_EQ(n_other, 0);
    CHECK_EQ(total_nbytes, kDataBytes);
    CHECK_EQ(gpu_bytes, kWeightsGpuBytes);
    CHECK_EQ(g.data_start() + total_nbytes, kFileSize);

    // LM head.
    const auto* head = g.find("output.weight");
    CHECK(head != nullptr);
    if (head) {
        CHECK_EQ(head->type, 12u);
        CHECK_EQ(head->n_dims, 2u);
        CHECK_EQ(head->ne[0], 2048);
        CHECK_EQ(head->ne[1], 151936);
        CHECK_EQ(head->ne[2], 1);
        CHECK_EQ(head->ne[3], 1);
        CHECK_EQ(head->offset, 0ull);
        CHECK_EQ(head->nbytes, kLmHeadBytes);
        CHECK(g.tensor_data(*head) == g.map() + g.data_start());
    }

    const auto* onorm = g.find("output_norm.weight");
    CHECK(onorm != nullptr);
    if (onorm) {
        CHECK_EQ(onorm->type, 0u);
        CHECK_EQ(onorm->n_dims, 1u);
        CHECK_EQ(onorm->ne[0], 2048);
        CHECK_EQ(onorm->offset, kLmHeadBytes);
        CHECK_EQ(onorm->nbytes, 8192ull);
        CHECK(g.tensor_data(*onorm) == g.map() + g.data_start() + kLmHeadBytes);
    }

    // Host-resident embedding table.
    const auto* emb = g.find("token_embd.weight");
    CHECK(emb != nullptr);
    if (emb) {
        CHECK_EQ(emb->type, 1u);
        CHECK_EQ(emb->n_dims, 2u);
        CHECK_EQ(emb->ne[0], 2048);
        CHECK_EQ(emb->ne[1], 151936);
        CHECK_EQ(emb->offset, kEmbedOffset);
        CHECK_EQ(emb->nbytes, kEmbedBytes);
        CHECK(g.tensor_data(*emb) == g.map() + g.data_start() + kEmbedOffset);
    }

    // Every per-layer tensor: exact ne/type/nbytes and regular layer stride.
    uint64_t layers_total = 0;
    for (int l = 0; l < 24; ++l) {
        uint64_t layer_bytes = 0;
        for (const auto& spec : kLayerSpecs) {
            const std::string name =
                "blk." + std::to_string(l) + "." + spec.suffix;
            const auto* t = g.find(name.c_str());
            CHECK_MSG(t != nullptr, name.c_str());
            if (!t) continue;
            CHECK_MSG(t->type == spec.type, name.c_str());
            CHECK_MSG(t->n_dims == spec.n_dims, name.c_str());
            for (uint32_t d = 0; d < 4; ++d) {
                CHECK_MSG(t->ne[d] == spec.ne[d], name.c_str());
            }
            CHECK_MSG(t->nbytes == spec.nbytes, name.c_str());
            CHECK_MSG(t->offset == spec.offset_in_layer0 +
                                      static_cast<uint64_t>(l) * kLayerBytes,
                      name.c_str());
            layer_bytes += t->nbytes;
        }
        CHECK_EQ(layer_bytes, kLayerBytes);
        layers_total += layer_bytes;
    }
    CHECK_EQ(layers_total, kLayersTotalBytes);

    // getter type errors / absence.
    uint32_t u = 12345;
    CHECK(!g.get_u32("no.such.key", &u));
    CHECK_EQ(u, 12345u);
    CHECK(!g.get_u32("maple.rope.freq_base", &u));  // F32, not U32
    float f = 0.0f;
    CHECK(!g.get_f32("maple.block_count", &f));     // U32, not F32
    bool b = false;
    CHECK(!g.get_bool("no.such.key", &b));
    std::string s;
    CHECK(!g.get_string("maple.block_count", &s));
    std::vector<uint32_t> ua;
    CHECK(!g.get_u32_array("tokenizer.ggml.model", &ua));
    std::vector<float> fa;
    CHECK(!g.get_f32_array("no.such.key", &fa));
    std::vector<uint8_t> ba;
    CHECK(!g.get_bool_array("no.such.key", &ba));
    std::vector<std::string> sa;
    CHECK(!g.get_string_array("no.such.key", &sa));
}

void test_metadata(GgufFile& g) {
    uint32_t u = 0;
    int32_t i = 0;
    float f = 0;
    bool b = false;

    CHECK(g.get_u32("maple.block_count", &u)); CHECK_EQ(u, 24u);
    CHECK(g.get_u32("maple.embedding_length", &u)); CHECK_EQ(u, 2048u);
    CHECK(g.get_u32("maple.feed_forward_length", &u)); CHECK_EQ(u, 4096u);
    CHECK(g.get_u32("maple.attention.head_count", &u)); CHECK_EQ(u, 16u);
    CHECK(g.get_u32("maple.attention.head_count_kv", &u)); CHECK_EQ(u, 4u);
    CHECK(g.get_u32("maple.attention.key_length", &u)); CHECK_EQ(u, 128u);
    CHECK(g.get_u32("maple.attention.value_length", &u)); CHECK_EQ(u, 128u);
    CHECK(g.get_u32("maple.attention.sliding_window", &u)); CHECK_EQ(u, 512u);
    CHECK(g.get_u32("maple.expert_count", &u)); CHECK_EQ(u, 256u);
    CHECK(g.get_u32("maple.expert_used_count", &u)); CHECK_EQ(u, 8u);
    CHECK(g.get_u32("maple.expert_feed_forward_length", &u)); CHECK_EQ(u, 512u);
    CHECK(g.get_u32("maple.vocab_size", &u)); CHECK_EQ(u, 151936u);
    CHECK(g.get_u32("maple.context_length", &u)); CHECK_EQ(u, 131072u);
    CHECK(g.get_u32("maple.rope.dimension_count", &u)); CHECK_EQ(u, 64u);
    CHECK(g.get_u32("maple.expert_gating_func", &u)); CHECK_EQ(u, 1u);
    CHECK(g.get_u32("general.quantization_version", &u)); CHECK_EQ(u, 2u);
    CHECK(g.get_u32("general.file_type", &u)); CHECK_EQ(u, 36u);

    CHECK(g.get_f32("maple.rope.freq_base", &f)); CHECK_NEAR(f, 10000.0, 1e-3);
    CHECK(g.get_f32("maple.attention.layer_norm_rms_epsilon", &f));
    CHECK_NEAR(f, 1e-6, 1e-12);
    CHECK(g.get_f32("maple.expert_weights_scale", &f)); CHECK_NEAR(f, 1.0, 1e-6);

    CHECK(g.get_bool("maple.expert_weights_norm", &b)); CHECK(b);
    CHECK(g.get_bool("tokenizer.ggml.add_bos_token", &b)); CHECK(!b);

    CHECK(g.get_u32("tokenizer.ggml.eos_token_id", &u)); CHECK_EQ(u, 151645u);
    CHECK(g.get_u32("tokenizer.ggml.bos_token_id", &u)); CHECK_EQ(u, 151643u);
    CHECK(g.get_u32("tokenizer.ggml.padding_token_id", &u)); CHECK_EQ(u, 151643u);
    CHECK(g.get_i32("tokenizer.ggml.eos_token_id", &i)); CHECK_EQ(i, 151645);
    CHECK(g.get_i32("maple.block_count", &i)); CHECK_EQ(i, 24);

    std::string s;
    CHECK(g.get_string("general.architecture", &s)); CHECK(s == "maple");
    CHECK(g.get_string("tokenizer.ggml.model", &s)); CHECK(s == "gpt2");
    CHECK(g.get_string("tokenizer.ggml.pre", &s)); CHECK(s == "qwen2");
    CHECK(g.get_string("tokenizer.chat_template", &s)); CHECK(!s.empty());

    std::vector<uint8_t> pattern;
    CHECK(g.get_bool_array("maple.attention.sliding_window_pattern", &pattern));
    CHECK_EQ(pattern.size(), 24u);
    for (int l = 0; l < 24 && l < static_cast<int>(pattern.size()); ++l) {
        const bool should_slide = (l % 4) != 3;
        CHECK_EQ(pattern[static_cast<size_t>(l)], should_slide ? 1 : 0);
    }
    // Clockwise from 0: full attention at {3,7,11,15,19,23}.
    CHECK_EQ(pattern.size() > 3 ? pattern[3] : 9, 0);
    CHECK_EQ(pattern.size() > 23 ? pattern[23] : 9, 0);

    std::vector<float> clamps;
    CHECK(g.get_f32_array("maple.swiglu_clamp_exp", &clamps));
    CHECK_EQ(clamps.size(), 24u);
    for (float v : clamps) CHECK_NEAR(v, 7.0, 1e-6);

    std::vector<std::string> tokens, merges;
    CHECK(g.get_string_array("tokenizer.ggml.tokens", &tokens));
    CHECK_EQ(tokens.size(), 151936u);
    if (!tokens.empty()) CHECK(tokens[0] == "!");
    CHECK(g.get_string_array("tokenizer.ggml.merges", &merges));
    CHECK_EQ(merges.size(), 151387u);
}

void check_valid_config(const ModelConfig& c) {
    CHECK_EQ(c.n_layer, 24);
    CHECK_EQ(c.n_embd, 2048);
    CHECK_EQ(c.n_head, 16);
    CHECK_EQ(c.n_head_kv, 4);
    CHECK_EQ(c.head_dim, 128);
    CHECK_EQ(c.n_ff_exp, 512);
    CHECK_EQ(c.n_expert, 256);
    CHECK_EQ(c.n_expert_used, 8);
    CHECK_EQ(c.n_vocab, 151936);
    CHECK_EQ(c.rope_n_rot, 64);
    CHECK_EQ(c.sliding_window, 512);
    CHECK_EQ(c.max_context, 65536);
    CHECK_EQ(c.bos_id, 151643);
    CHECK_EQ(c.eos_id, 151645);
    CHECK(!c.add_bos_token);
    CHECK(c.norm_topk_prob);
    CHECK_NEAR(c.rope_theta, 10000.0, 1e-3);
    CHECK_NEAR(c.rms_eps, 1e-6, 1e-12);
    CHECK_NEAR(c.attn_scale, 0.08838834764831845, 1e-7);
    CHECK_EQ(c.layers.size(), 24u);
    for (int l = 0; l < 24 && l < static_cast<int>(c.layers.size()); ++l) {
        const bool full = (l % 4) == 3;
        CHECK_MSG(c.layers[static_cast<size_t>(l)].sliding == !full, "layer pattern");
        CHECK_NEAR(c.layers[static_cast<size_t>(l)].swiglu_clamp, 7.0, 1e-6);
    }
}

void test_model_config() {
    ModelConfig cfg;
    std::string err = "sentinel";
    CHECK_MSG(ModelConfig::load(maple_test::model_path(), &cfg, &err), err.c_str());
    check_valid_config(cfg);
    CHECK(cfg.validate(&err));

    // Missing file fails cleanly.
    ModelConfig dummy;
    std::string e2;
    CHECK(!ModelConfig::load("/tmp/opencode/no_such_model.gguf", &dummy, &e2));
    CHECK(!e2.empty());

    // Negative validate: each fixed dimension is rejected with a message.
    auto expect_invalid = [&](const char* tag, const std::function<void(ModelConfig&)>& mutate) {
        ModelConfig bad = cfg;
        mutate(bad);
        std::string msg;
        const bool ok = bad.validate(&msg);
        CHECK_MSG(!ok, tag);
        CHECK_MSG(!msg.empty(), tag);
    };
    expect_invalid("n_layer", [](ModelConfig& m) { m.n_layer = 23; });
    expect_invalid("n_embd", [](ModelConfig& m) { m.n_embd = 1024; });
    expect_invalid("n_head", [](ModelConfig& m) { m.n_head = 8; });
    expect_invalid("n_head_kv", [](ModelConfig& m) { m.n_head_kv = 8; });
    expect_invalid("head_dim", [](ModelConfig& m) { m.head_dim = 64; });
    expect_invalid("n_ff_exp", [](ModelConfig& m) { m.n_ff_exp = 1024; });
    expect_invalid("n_expert", [](ModelConfig& m) { m.n_expert = 128; });
    expect_invalid("n_expert_used", [](ModelConfig& m) { m.n_expert_used = 4; });
    expect_invalid("n_vocab", [](ModelConfig& m) { m.n_vocab = 151936 - 1; });
    expect_invalid("rope_n_rot", [](ModelConfig& m) { m.rope_n_rot = 128; });
    expect_invalid("sliding_window", [](ModelConfig& m) { m.sliding_window = 256; });
    expect_invalid("layers_size", [](ModelConfig& m) { m.layers.pop_back(); });
    expect_invalid("sliding_pattern", [](ModelConfig& m) {
        m.layers[3].sliding = true;
    });
    expect_invalid("sliding_pattern2", [](ModelConfig& m) {
        m.layers[0].sliding = false;
    });
}

void test_plans(const ModelConfig& cfg) {
    // plan_weights: FP32 default and FP16 router (24 MiB less).
    const auto wfp32 = maple::plan_weights(cfg, RouterFormat::FP32);
    CHECK_EQ(wfp32.lm_head_bytes, kLmHeadBytes);
    CHECK_EQ(wfp32.layers_bytes, kLayersTotalBytes);
    CHECK_EQ(wfp32.total_bytes, kWeightsGpuBytes);
    // total_bytes covers all uploaded tensors: lm_head + output_norm + layers.
    CHECK_EQ(wfp32.total_bytes, wfp32.lm_head_bytes + 8192ull + wfp32.layers_bytes);
    CHECK_EQ(wfp32.layers_bytes, 24ull * kLayerBytes);
    CHECK_EQ(wfp32.total_bytes, 4153ull * kMiB + 999424ull);  // 4153.953125 MiB

    const auto wfp16 = maple::plan_weights(cfg, RouterFormat::F16_F32Accum);
    CHECK_EQ(wfp16.total_bytes, 4330569728ull);
    CHECK_EQ(wfp16.lm_head_bytes, kLmHeadBytes);
    CHECK_EQ(wfp16.layers_bytes, 4155531264ull);
    CHECK_EQ(wfp32.total_bytes - wfp16.total_bytes, 24ull * kMiB);

    // kv plan: 6 full × 36 MiB + 18 sliding × 0.5625 MiB.
    const auto kv = maple::plan_kv_cache(cfg);
    CHECK_EQ(kv.full_slots, 65536);
    CHECK_EQ(kv.sliding_slots, 1024);
    CHECK_EQ(kv.slot_bytes, 576);
    CHECK_EQ(kv.full_layer_bytes, 65536ull * 576ull);
    CHECK_EQ(kv.full_layer_bytes, 36ull * kMiB);
    CHECK_EQ(kv.sliding_layer_bytes, 1024ull * 576ull);
    CHECK_EQ(kv.sliding_layer_bytes, 589824ull);
    CHECK_EQ(kv.full_bytes, 6ull * kv.full_layer_bytes);
    CHECK_EQ(kv.full_bytes, 226492416ull);
    CHECK_EQ(kv.sliding_bytes, 18ull * kv.sliding_layer_bytes);
    CHECK_EQ(kv.sliding_bytes, 10616832ull);
    CHECK_EQ(kv.total_bytes, 237109248ull);
    CHECK_EQ(kv.total_bytes, 226ull * kMiB + 131072ull);

    // Runtime n_kv rounding: ceil256 clamped to [256, n_slots].
    CHECK_EQ(maple::kv_runtime_len(0, false), 256);
    CHECK_EQ(maple::kv_runtime_len(1, false), 256);
    CHECK_EQ(maple::kv_runtime_len(256, false), 256);
    CHECK_EQ(maple::kv_runtime_len(257, false), 512);
    CHECK_EQ(maple::kv_runtime_len(65535, false), 65536);
    CHECK_EQ(maple::kv_runtime_len(65536, false), 65536);
    CHECK_EQ(maple::kv_runtime_len(65537, false), 65536);
    CHECK_EQ(maple::kv_runtime_len(0, true), 256);
    CHECK_EQ(maple::kv_runtime_len(1, true), 256);
    CHECK_EQ(maple::kv_runtime_len(769, true), 1024);
    CHECK_EQ(maple::kv_runtime_len(1024, true), 1024);
    CHECK_EQ(maple::kv_runtime_len(1025, true), 1024);
    CHECK_EQ(maple::kv_runtime_len(65536, true), 1024);

    // Workspace scratch allocation line.
    CHECK_EQ(maple::kFaRegionBytes, 132ull * kMiB);
    CHECK_EQ(maple::kFaPoolReserveBytes, 8ull * kMiB);
    CHECK_EQ(maple::kHostStateReserveBytes, 1ull * kMiB);
    const uint64_t scratch = maple::Workspace::compute_bytes(cfg);
    CHECK_EQ(scratch, 267994624ull);

    // Total memory plans: 4644.658 MiB (FP32) / 4620.658 MiB (FP16).
    const auto mfp32 = maple::plan_memory(cfg, RouterFormat::FP32);
    CHECK_EQ(mfp32.weights_bytes, 4355735552ull);
    CHECK_EQ(mfp32.kv_bytes, 237109248ull);
    CHECK_EQ(mfp32.scratch_alloc_bytes, 267994624ull);
    CHECK_EQ(mfp32.fa_pool_reserve_bytes, 8388608ull);
    CHECK_EQ(mfp32.state_bytes, 1048576ull);
    CHECK_EQ(mfp32.total_bytes, 4870276608ull);
    CHECK_EQ(mfp32.total_bytes, mfp32.weights_bytes + mfp32.kv_bytes +
                             mfp32.scratch_alloc_bytes +
                             mfp32.fa_pool_reserve_bytes + mfp32.state_bytes);
    CHECK(mfp32.total_bytes < 5120ull * kMiB);  // under the 5.0 GiB cap

    const auto mfp16 = maple::plan_memory(cfg, RouterFormat::F16_F32Accum);
    CHECK_EQ(mfp16.weights_bytes, 4330569728ull);
    CHECK_EQ(mfp16.kv_bytes, 237109248ull);
    CHECK_EQ(mfp16.scratch_alloc_bytes, 267994624ull);
    CHECK_EQ(mfp16.total_bytes, 4845110784ull);
    CHECK_EQ(mfp32.total_bytes - mfp16.total_bytes, 24ull * kMiB);
}

}  // namespace

int main() {
    if (!maple_test::file_exists(maple_test::model_path())) {
        std::fprintf(stderr, "model file not found: %s\n", maple_test::model_path().c_str());
        return 1;
    }
    test_open_errors();
    std::string err;
    auto g = GgufFile::open(maple_test::model_path(), &err);
    if (!g) {
        std::fprintf(stderr, "GgufFile::open failed: %s\n", err.c_str());
        return 1;
    }
    test_header_and_tensors(*g);
    test_metadata(*g);
    test_model_config();
    ModelConfig cfg;
    err.clear();
    if (ModelConfig::load(maple_test::model_path(), &cfg, &err)) {
        test_plans(cfg);
    } else {
        fail_open(("ModelConfig::load failed: " + err).c_str());
    }
    return maple_test::summary("test_manifest");
}
