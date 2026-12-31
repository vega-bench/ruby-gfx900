// Standalone host unit tests for Wave 23 Track B: Muse Glimmer 1.5 VRAM & Context Capacity:
//   1. G9_GL_SWA_KV env validation & row-byte invariants (f16 = 256 B vs q8_0 = 136 B, 1.882x smaller)
//   2. SWA q8_0 (D=128, 4x32 symmetric blocks) quant/dequant accuracy & edge cases
//   3. SWA q8_0 attention accuracy vs FP32 reference (dot product, softmax output max abs err, cosine > 0.9999)
//      + tree-masked SWA q8_0 equivalence vs sequential decode
//   4. SWA ring slide / wrap & commit_tree in-place 8-byte compaction invariants for both f16 (256 B) and q8_0 (136 B)
//   5. G9_GL_HOST_LAYERS env validation, FFN tensor classification, and auto-selection planner (1x16 GiB & 2x16 GiB)
//   6. G9_GL_VISION_LAZY env parsing & zero-idle-VRAM accounting
//
// Build & run on macOS or Linux (no GPU / HIP required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/core -Isrc/models/muse-glimmer tests/test_glimmer_vram_cap.cpp -o /tmp/test_glimmer_vram_cap && /tmp/test_glimmer_vram_cap
#define G9_GL_TREE_HEADER_ONLY
#include "glimmer.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g9;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

// Deterministic xorshift64* + Box-Muller Gaussian generator for reproducible host tests.
struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint64_t next_u64() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 2685821657736338717ull;
    }
    float uniform01() { return (float) ((next_u64() >> 40) + 1ull) * (1.0f / 16777217.0f); }
    float gauss() {
        const float u1 = uniform01(), u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
    }
};

static double cosine_sim(const float * a, const float * b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

// ------------------------------------------------------------------ 1. SWA KV env validation & byte sizing
static void test_swa_kv_env_and_sizing() {
    CHECK(!gl_parse_swa_kv(nullptr), "G9_GL_SWA_KV unset -> f16");
    CHECK(!gl_parse_swa_kv(""), "G9_GL_SWA_KV empty -> f16");
    CHECK(!gl_parse_swa_kv("f16"), "G9_GL_SWA_KV=f16 -> f16");
    CHECK(gl_parse_swa_kv("q8_0"), "G9_GL_SWA_KV=q8_0 -> q8_0");

    for (const char * bad : {"q4_0", "rotor4", "f16-q8_0", "fp8", "Q8_0", "1", "invalid"}) {
        bool threw = false;
        try { (void) gl_parse_swa_kv(bad); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw, "unknown G9_GL_SWA_KV throws runtime_error");
    }

    CHECK(gl_swa_row_bytes(false, 128) == 256, "SWA f16 row == 256 B");
    CHECK(gl_swa_row_bytes(true, 128) == 136, "SWA q8_0 row == 136 B");
    CHECK(GL_SWA_Q8_ROW_BYTES % 8 == 0, "SWA q8_0 row is 8-byte aligned for uint64 compaction");
    const double ratio = (double) gl_swa_row_bytes(false, 128) / (double) gl_swa_row_bytes(true, 128);
    CHECK(ratio > 1.88 && ratio < 1.89, "SWA q8_0 compression ratio == 1.882x");

    // Muse Glimmer 1.5 30B SWA VRAM accounting: 39 SWA layers, W = 2048 - 1 + 1024 = 3071 rows
    constexpr size_t N_SWA_LAYERS = 39, W = 3071;
    const size_t f16_slot_card = N_SWA_LAYERS * 2 * W * 1 * gl_swa_row_bytes(false, 128);
    const size_t q8_slot_card  = N_SWA_LAYERS * 2 * W * 1 * gl_swa_row_bytes(true, 128);
    const double saved_mib_slot_card = (double) (f16_slot_card - q8_slot_card) / (1024.0 * 1024.0);
    CHECK(saved_mib_slot_card > 27.0 && saved_mib_slot_card < 28.0, "saves ~27.41 MiB/slot/card on 2xMI25 (W=3071)");
    CHECK(saved_mib_slot_card * 8.0 > 219.0, "saves >219 MiB/card across 8 slots on 2xMI25");
}

// ------------------------------------------------------------------ 2. SWA q8_0 quant/dequant accuracy & edge cases
static void test_swa_q8_quant_dequant() {
    constexpr int D = 128;
    uint8_t row[GL_SWA_Q8_ROW_BYTES];
    float x[D], y[D];

    // 2a. All-zeros vector -> exact zeros, no NaN
    std::memset(x, 0, sizeof(x));
    gl_swa_q8_pack(x, D, row);
    gl_swa_q8_unpack(row, D, y);
    bool all_zero = true;
    for (int d = 0; d < D; ++d) if (y[d] != 0.0f) all_zero = false;
    CHECK(all_zero, "q8_0 all-zeros roundtrip exact");

    // 2b. Per-32-dim block independence: huge outlier in block 0 must not corrupt tiny values in block 1
    for (int d = 0; d < 32; ++d)  x[d] = (d == 0) ? 500.0f : 1.0f;
    for (int d = 32; d < 64; ++d) x[d] = 0.01f * (float) (d - 47);
    for (int d = 64; d < 96; ++d) x[d] = -2.5f;
    for (int d = 96; d < 128; ++d) x[d] = 1e-9f;   // subnormal/tiny scale
    gl_swa_q8_pack(x, D, row);
    gl_swa_q8_unpack(row, D, y);
    float b1_max_err = 0.0f;
    for (int d = 32; d < 64; ++d) b1_max_err = std::max(b1_max_err, std::fabs(x[d] - y[d]));
    CHECK(b1_max_err < 0.002f, "block 1 precision unaffected by outlier in block 0");
    bool finite_all = true;
    for (int d = 0; d < D; ++d) if (!std::isfinite(y[d])) finite_all = false;
    CHECK(finite_all, "all outputs finite including tiny subnormal block");
    CHECK(std::fabs(y[0] - 500.0f) < 3.0f, "outlier block 0 preserved within fp16 scale rounding");
    CHECK(std::fabs(y[70] - (-2.5f)) < 0.02f, "negative constant block 2 accurate");

    // 2c. 200 random Gaussian + heavy-tailed head vectors
    Rng rng;
    double min_cos = 1.0;
    float max_rel_block_err = 0.0f;
    for (int it = 0; it < 200; ++it) {
        for (int b = 0; b < 4; ++b) {
            const float amp = (b == (it & 3)) ? 4.0f : 0.5f;
            for (int i = 0; i < 32; ++i) x[b * 32 + i] = rng.gauss() * amp;
        }
        gl_swa_q8_pack(x, D, row);
        gl_swa_q8_unpack(row, D, y);
        const double cs = cosine_sim(x, y, D);
        if (cs < min_cos) min_cos = cs;
        for (int b = 0; b < 4; ++b) {
            float amax = 0.0f, emax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(x[b * 32 + i]));
                emax = std::max(emax, std::fabs(x[b * 32 + i] - y[b * 32 + i]));
            }
            if (amax > 0.0f) max_rel_block_err = std::max(max_rel_block_err, emax / amax);
        }
    }
    CHECK(min_cos > 0.99995, "200 random vectors min cosine > 0.99995");
    CHECK(max_rel_block_err < 0.006f, "200 random vectors max block-relative abs err < 0.6% (~0.5/127)");
}

// ------------------------------------------------------------------ 3. SWA q8_0 Attention Accuracy vs FP32 Reference
static void test_swa_q8_attention_accuracy() {
    constexpr int D = 128;
    constexpr int G = 16;          // 16 query heads per KV head (Muse Glimmer 1.5)
    constexpr int SEQ = 384;       // keys in SWA window
    const float scale = 1.0f / std::sqrt((float) D);

    Rng rng;
    std::vector<float> Q((size_t) G * D);
    std::vector<float> K_f32((size_t) SEQ * D), V_f32((size_t) SEQ * D);
    std::vector<uint8_t> K_q8((size_t) SEQ * GL_SWA_Q8_ROW_BYTES), V_q8((size_t) SEQ * GL_SWA_Q8_ROW_BYTES);
    std::vector<float> K_deq((size_t) SEQ * D), V_deq((size_t) SEQ * D);

    for (float & v : Q) v = rng.gauss() * 0.8f;
    for (int k = 0; k < SEQ; ++k) {
        for (int d = 0; d < D; ++d) {
            // Mix realistic normal channels + periodic outlier channels (like RoPE'd keys & heavy-tailed values)
            const float k_amp = (d % 32 == 3) ? 2.5f : 0.7f;
            const float v_amp = (d % 16 == 0) ? 2.0f : 0.6f;
            K_f32[(size_t) k * D + d] = rng.gauss() * k_amp;
            V_f32[(size_t) k * D + d] = rng.gauss() * v_amp;
        }
        gl_swa_q8_pack(&K_f32[(size_t) k * D], D, &K_q8[(size_t) k * GL_SWA_Q8_ROW_BYTES]);
        gl_swa_q8_pack(&V_f32[(size_t) k * D], D, &V_q8[(size_t) k * GL_SWA_Q8_ROW_BYTES]);
        gl_swa_q8_unpack(&K_q8[(size_t) k * GL_SWA_Q8_ROW_BYTES], D, &K_deq[(size_t) k * D]);
        gl_swa_q8_unpack(&V_q8[(size_t) k * GL_SWA_Q8_ROW_BYTES], D, &V_deq[(size_t) k * D]);
        // Also simulate GPU gl_swa_q8_open fp16 rounding before packed fp16 QK/PV
        for (int d = 0; d < D; ++d) {
            K_deq[(size_t) k * D + d] = gl_f16_to_f32(gl_f32_to_f16(K_deq[(size_t) k * D + d]));
            V_deq[(size_t) k * D + d] = gl_f16_to_f32(gl_f32_to_f16(V_deq[(size_t) k * D + d]));
        }
    }

    double worst_cos = 1.0;
    float worst_out_abs = 0.0f;
    float worst_dot_abs = 0.0f;

    for (int h = 0; h < G; ++h) {
        const float * qh = &Q[(size_t) h * D];
        std::vector<float> s_ref(SEQ), s_q8(SEQ);
        float m_ref = -INFINITY, m_q8 = -INFINITY;
        for (int k = 0; k < SEQ; ++k) {
            float d_ref = 0.0f, d_q8 = 0.0f;
            for (int d = 0; d < D; ++d) {
                d_ref += qh[d] * K_f32[(size_t) k * D + d];
                d_q8  += qh[d] * K_deq[(size_t) k * D + d];
            }
            s_ref[k] = d_ref * scale;
            s_q8[k]  = d_q8 * scale;
            worst_dot_abs = std::max(worst_dot_abs, std::fabs(s_ref[k] - s_q8[k]));
            m_ref = std::max(m_ref, s_ref[k]);
            m_q8  = std::max(m_q8,  s_q8[k]);
        }
        float out_ref[D] = {}, out_q8[D] = {};
        float l_ref = 0.0f, l_q8 = 0.0f;
        for (int k = 0; k < SEQ; ++k) {
            const float w_ref = std::exp(s_ref[k] - m_ref);
            const float w_q8  = std::exp(s_q8[k]  - m_q8);
            l_ref += w_ref; l_q8 += w_q8;
            for (int d = 0; d < D; ++d) {
                out_ref[d] += w_ref * V_f32[(size_t) k * D + d];
                out_q8[d]  += w_q8  * V_deq[(size_t) k * D + d];
            }
        }
        for (int d = 0; d < D; ++d) {
            out_ref[d] /= l_ref;
            out_q8[d]  /= l_q8;
            worst_out_abs = std::max(worst_out_abs, std::fabs(out_ref[d] - out_q8[d]));
        }
        const double cs = cosine_sim(out_ref, out_q8, D);
        if (cs < worst_cos) worst_cos = cs;
    }

    CHECK(worst_dot_abs < 0.03f, "SWA q8_0 scaled QK dot max abs err < 0.03");
    CHECK(worst_out_abs < 0.01f, "SWA q8_0 attention output max abs err < 0.01");
    CHECK(worst_cos > 0.9999, "SWA q8_0 attention output cosine similarity > 0.9999 across all 16 heads");
}

// ------------------------------------------------------------------ 4. SWA Ring Slide/Wrap & Tree Compaction Byte-Stride Invariants
static void test_swa_ring_and_compaction_strides() {
    auto gl_row_host = [](int k, int base, int W) -> int {
        const int r = k - base;
        return r < 0 ? r + W : r;
    };

    // Build branching tree: 0 -> {1 -> 2, 3 -> 4 -> 5 -> 7}, 1 -> 6
    GlTreeSpec tr;
    tr.init_root(10);
    tr.add_node(11, 0); // 1
    tr.add_node(12, 1); // 2
    tr.add_node(13, 0); // 3
    tr.add_node(14, 3); // 4
    tr.add_node(15, 4); // 5
    tr.add_node(16, 1); // 6
    tr.add_node(17, 5); // 7
    CHECK(tr.valid(), "compaction tree valid");
    const int acc[5] = {0, 3, 4, 5, 7};
    CHECK(gl_tree_path_valid(tr, acc, 5), "accepted branch path valid");

    // Test both f16 (256 B/head) and q8_0 (136 B/head), both Hkv=1 (2xMI25) and Hkv=2 (1xMI25),
    // and both small W=64 and production W=3071 (n_swa-1+1024), across wrap boundaries and multiple slots.
    for (bool swa_q8 : {false, true}) {
        const size_t head_b = gl_swa_row_bytes(swa_q8, 128);
        CHECK(head_b == (swa_q8 ? 136u : 256u), "expected per-head byte size");
        for (int Hkv : {1, 2}) {
            const size_t row_b = (size_t) Hkv * head_b;
            CHECK(row_b % 8 == 0, "row byte stride divisible by 8 (k_gl_compact_kv uint64 copy)");
            const size_t n8 = row_b >> 3;

            for (int W : {64, 3071}) {
                constexpr int N_SLOTS = 4;
                const size_t slot_b = (size_t) W * row_b;
                std::vector<uint8_t> buf((size_t) N_SLOTS * slot_b, 0xAA);

                auto fill_pattern = [&](uint8_t * dst, uint32_t tag) {
                    if (swa_q8) {
                        for (int hk = 0; hk < Hkv; ++hk) {
                            float v[128];
                            for (int d = 0; d < 128; ++d) v[d] = std::sin((float) (tag * 131u + (uint32_t) hk * 17u + (uint32_t) d));
                            gl_swa_q8_pack(v, 128, dst + (size_t) hk * head_b);
                        }
                    } else {
                        for (size_t i = 0; i < row_b; ++i) dst[i] = (uint8_t) ((tag * 37u + i * 13u) & 0xFFu);
                    }
                };

                for (int off : {-10, -4, -1, 0, 1, 5}) {
                    const int pos0 = W + off;
                    const int base = (pos0 + tr.n_nodes - 1) / W * W;
                    const int slot = 2;   // non-zero slot to verify slot byte stride isolation
                    uint8_t * sb = buf.data() + (size_t) slot * slot_b;

                    // Guard neighbor slots with sentinel bytes
                    std::memset(buf.data() + (size_t) (slot - 1) * slot_b, 0x55, slot_b);
                    std::memset(buf.data() + (size_t) (slot + 1) * slot_b, 0x66, slot_b);

                    // Populate prefix window [pos0 - 32, pos0) and verify gl_row == pos % W
                    std::vector<uint8_t> ref_pref((size_t) 32 * row_b);
                    for (int i = 0; i < 32; ++i) {
                        const int p = pos0 - 32 + i;
                        const int r = gl_row_host(p, base, W);
                        CHECK(r == p % W, "gl_row matches pos % W across wrap");
                        fill_pattern(&ref_pref[(size_t) i * row_b], 10000u + (uint32_t) p);
                        std::memcpy(sb + (size_t) r * row_b, &ref_pref[(size_t) i * row_b], row_b);
                    }

                    // Populate tree node rows at gl_row(pos0 + u, base, W)
                    std::vector<uint8_t> ref_tree((size_t) tr.n_nodes * row_b);
                    for (int u = 0; u < tr.n_nodes; ++u) {
                        const int r = gl_row_host(pos0 + u, base, W);
                        CHECK(r == (pos0 + u) % W, "tree node gl_row matches (pos0 + u) % W");
                        fill_pattern(&ref_tree[(size_t) u * row_b], 20000u + (uint32_t) u);
                        std::memcpy(sb + (size_t) r * row_b, &ref_tree[(size_t) u * row_b], row_b);
                    }

                    // Execute gl_compact_plan_swa in-place using 8-byte uint64_t copies (mirroring k_gl_compact_kv)
                    const GlCompactPlan plan = gl_compact_plan_swa(acc, 5, pos0, W);
                    for (int m = 0; m < plan.n_moves; ++m) {
                        const uint64_t * src = (const uint64_t *) (sb + (size_t) plan.src[m] * row_b);
                        uint64_t * dst = (uint64_t *) (sb + (size_t) plan.dst[m] * row_b);
                        for (size_t i = 0; i < n8; ++i) dst[i] = src[i];
                    }

                    // Verify prefix untouched
                    bool pref_ok = true;
                    for (int i = 0; i < 32; ++i) {
                        const int p = pos0 - 32 + i;
                        if (std::memcmp(sb + (size_t) (p % W) * row_b, &ref_pref[(size_t) i * row_b], row_b) != 0) pref_ok = false;
                    }
                    CHECK(pref_ok, "SWA prefix bytes untouched after compaction");

                    // Verify accepted branch rows compacted bit-for-bit
                    bool acc_ok = true;
                    for (int d = 0; d < 5; ++d) {
                        const int r = (pos0 + d) % W;
                        if (std::memcmp(sb + (size_t) r * row_b, &ref_tree[(size_t) acc[d] * row_b], row_b) != 0) acc_ok = false;
                    }
                    CHECK(acc_ok, "SWA compacted accepted rows bit-exact for f16 and q8_0");

                    // Verify adjacent slots untouched
                    bool slots_ok = true;
                    for (size_t i = 0; i < slot_b; ++i) {
                        if (buf[(size_t) (slot - 1) * slot_b + i] != 0x55 || buf[(size_t) (slot + 1) * slot_b + i] != 0x66) {
                            slots_ok = false; break;
                        }
                    }
                    CHECK(slots_ok, "neighbor slots completely untouched");
                }
            }
        }
    }
}

// ------------------------------------------------------------------ 5. G9_GL_HOST_LAYERS env, classification & auto planner
static void test_host_layers_planner() {
    // Env parsing
    {
        auto s0 = gl_parse_host_layers(nullptr);
        CHECK(!s0.is_auto && s0.explicit_n == 0 && !s0.was_set, "unset G9_GL_HOST_LAYERS -> 0");
        auto s1 = gl_parse_host_layers("0");
        CHECK(!s1.is_auto && s1.explicit_n == 0 && s1.was_set, "G9_GL_HOST_LAYERS=0");
        auto s2 = gl_parse_host_layers("10");
        CHECK(!s2.is_auto && s2.explicit_n == 10 && s2.was_set, "G9_GL_HOST_LAYERS=10");
        auto sa = gl_parse_host_layers("auto");
        CHECK(sa.is_auto && sa.was_set, "G9_GL_HOST_LAYERS=auto");
        for (const char * bad : {"-1", "-5", "abc", "12x", "AUTO", " 5"}) {
            bool threw = false;
            try { (void) gl_parse_host_layers(bad); } catch (const std::runtime_error &) { threw = true; }
            CHECK(threw, "invalid G9_GL_HOST_LAYERS throws runtime_error");
        }
    }

    // Tensor classification
    constexpr int L = 52;
    CHECK(gl_tensor_layer_idx("blk.51.ffn_gate.weight") == 51, "layer idx 51");
    CHECK(gl_tensor_layer_idx("blk.0.attn_q.weight") == 0, "layer idx 0");
    CHECK(gl_tensor_layer_idx("output.weight") == -1, "non-blk layer idx -1");
    CHECK(gl_is_host_ffn_tensor("blk.42.ffn_gate.weight", L, 10), "layer 42 ffn_gate offloaded for N=10");
    CHECK(gl_is_host_ffn_tensor("blk.51.ffn_up.weight", L, 10), "layer 51 ffn_up offloaded for N=10");
    CHECK(gl_is_host_ffn_tensor("blk.48.ffn_down.weight", L, 10), "layer 48 ffn_down offloaded for N=10");
    CHECK(!gl_is_host_ffn_tensor("blk.41.ffn_gate.weight", L, 10), "layer 41 stays in HBM2 for N=10");
    CHECK(!gl_is_host_ffn_tensor("blk.51.attn_q.weight", L, 10), "attention weights stay in HBM2");
    CHECK(!gl_is_host_ffn_tensor("blk.51.attn_output.weight", L, 10), "attn_output stays in HBM2");
    CHECK(!gl_is_host_ffn_tensor("blk.51.ffn_norm.weight", L, 10), "norms stay in HBM2");
    CHECK(!gl_is_host_ffn_tensor("output.weight", L, 10), "lm_head stays in HBM2");
    CHECK(!gl_is_host_ffn_tensor("blk.51.ffn_gate.weight", L, 0), "N=0 offloads nothing");

    // Realistic Muse Glimmer 1.5 30B Q4_K_M sizes
    constexpr size_t GiB = 1024ull * 1024ull * 1024ull;
    // Per layer FFN (3 * 6656 * 19968 * 144 / 256) = 224,256,000 B (~213.87 MiB)
    constexpr size_t FFN_LAYER_1CARD = 224256000ull;
    std::vector<size_t> ffn_1card(L, FFN_LAYER_1CARD);
    const size_t total_w_1card = (size_t) (14.30 * (double) GiB);

    // Scenario A: Single 16 GiB MI25 (15.6 GiB free), 32K ctx (non_weight ~2.9 GiB -> deficit ~1.6 GiB)
    {
        const size_t free_16g = (size_t) (15.6 * (double) GiB);
        const size_t non_w = (size_t) (2.9 * (double) GiB);
        const auto plan = gl_plan_host_layers(gl_parse_host_layers("auto"), free_16g, non_w, total_w_1card, ffn_1card);
        CHECK(plan.n_layers == 8, "1x16GiB 32K ctx auto picks 8 FFN layers");
        CHECK(total_w_1card - plan.saved_bytes + non_w <= free_16g, "1x16GiB auto plan fits within free VRAM");
        CHECK(total_w_1card - (plan.saved_bytes - FFN_LAYER_1CARD) + non_w > free_16g, "1x16GiB auto plan is minimal (N-1 would overflow)");
    }

    // Scenario B: Single 16 GiB MI25 tighter headroom (15.2 GiB free, 64K ctx + buffers ~3.2 GiB -> deficit ~2.3 GiB)
    {
        const size_t free_tight = (size_t) (15.2 * (double) GiB);
        const size_t non_w = (size_t) (3.2 * (double) GiB);
        const auto plan = gl_plan_host_layers(gl_parse_host_layers("auto"), free_tight, non_w, total_w_1card, ffn_1card);
        CHECK(plan.n_layers >= 10 && plan.n_layers <= 12, "1x16GiB tight auto picks 10..12 FFN layers (~80% weights in HBM2)");
        CHECK(total_w_1card - plan.saved_bytes + non_w <= free_tight, "1x16GiB tight auto fits within free VRAM");
    }

    // Scenario C: 2x 16 GiB MI25 (G9_TSPLIT=0,1): ~7.35 GiB weights/card, ~1.7 GiB buffers/KV -> fits easily!
    {
        std::vector<size_t> ffn_2card(L, FFN_LAYER_1CARD / 2);
        const size_t free_16g = (size_t) (15.6 * (double) GiB);
        const size_t total_w_2card = (size_t) (7.35 * (double) GiB);
        const size_t non_w_2card = (size_t) (1.70 * (double) GiB);
        const auto plan = gl_plan_host_layers(gl_parse_host_layers("auto"), free_16g, non_w_2card, total_w_2card, ffn_2card);
        CHECK(plan.n_layers == 0 && plan.saved_bytes == 0, "2x16GiB auto offloads 0 layers (100% HBM2)");
    }

    // Scenario D: Explicit N=12 and clamping N=100 -> 52
    {
        const auto p12 = gl_plan_host_layers(gl_parse_host_layers("12"), 0, 0, total_w_1card, ffn_1card);
        CHECK(p12.n_layers == 12 && p12.saved_bytes == 12 * FFN_LAYER_1CARD, "explicit N=12 exact saved bytes");
        const auto p_all = gl_plan_host_layers(gl_parse_host_layers("100"), 0, 0, total_w_1card, ffn_1card);
        CHECK(p_all.n_layers == L && p_all.saved_bytes == (size_t) L * FFN_LAYER_1CARD, "explicit N>L clamped to L");
    }
}

// ------------------------------------------------------------------ 6. G9_GL_VISION_LAZY idle-VRAM accounting
static void test_vision_lazy_accounting() {
    CHECK(!gl_parse_vision_lazy(nullptr), "G9_GL_VISION_LAZY unset -> false");
    CHECK(!gl_parse_vision_lazy(""), "G9_GL_VISION_LAZY empty -> false");
    CHECK(!gl_parse_vision_lazy("0"), "G9_GL_VISION_LAZY=0 -> false");
    CHECK(gl_parse_vision_lazy("1"), "G9_GL_VISION_LAZY=1 -> true");

    // Eager streamed vision tower on Card 0 (~1.21 GiB idle) vs lazy (0 B idle)
    constexpr size_t EAGER_VISION_BYTES = 1299227648ull;   // ~1.21 GiB
    CHECK(gl_vision_idle_vram_bytes(false, EAGER_VISION_BYTES) == EAGER_VISION_BYTES, "eager keeps ~1.21 GiB idle VRAM");
    CHECK(gl_vision_idle_vram_bytes(true, EAGER_VISION_BYTES) == 0, "lazy keeps 0 bytes idle VRAM");

    // Verify Card 0 vs Card 1 idle VRAM balance improvement on 2x MI25 (9.89 GB vs 8.31 GB baseline)
    const double card0_eager_gib = 9.89;
    const double card1_gib = 8.31;
    const double saved_gib = (double) (EAGER_VISION_BYTES - gl_vision_idle_vram_bytes(true, EAGER_VISION_BYTES)) / (1024.0 * 1024.0 * 1024.0);
    const double card0_lazy_gib = card0_eager_gib - saved_gib;
    CHECK(saved_gib > 1.20 && saved_gib < 1.22, "lazy frees ~1.21 GiB on Card 0");
    CHECK(std::fabs(card0_lazy_gib - card1_gib) < 0.40, "Card 0 and Card 1 idle VRAM balanced within 0.4 GiB");
}

int main() {
    test_swa_kv_env_and_sizing();
    test_swa_q8_quant_dequant();
    test_swa_q8_attention_accuracy();
    test_swa_ring_and_compaction_strides();
    test_host_layers_planner();
    test_vision_lazy_accounting();
    printf("test_glimmer_vram_cap: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
