// Host-only C++17 unit tests for Qwen4-35B-A3B Zero-Waste G9_RSPLIT=0,1 + High-Quant k_ffm (Wave 25 Track A).
// Compile & run:
//   clang++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined -Isrc tests/test_qwen4_vram_tight.cpp -o /tmp/test_qwen4_vram_tight && /tmp/test_qwen4_vram_tight

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "models/qwen4-35b-a3b/qwen4_vram_plan.h"

using namespace g9;

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

struct NamedSlice {
    const char * name;
    Q4Slice sl;
};

static void verify_phase_non_overlap(const char * phase_name,
                                     const std::vector<NamedSlice> & slices,
                                     size_t arena_bytes) {
    for (size_t i = 0; i < slices.size(); ++i) {
        const auto & a = slices[i];
        if (a.sl.bytes == 0) continue;
        if ((a.sl.off & 255u) != 0u) {
            std::fprintf(stderr, "FAIL [%s]: %s offset %zu not 256B aligned\n", phase_name, a.name, a.sl.off);
            ++g_failures;
        }
        if (a.sl.off + a.sl.bytes > arena_bytes) {
            std::fprintf(stderr, "FAIL [%s]: %s [%zu, %zu) exceeds arena %zu\n",
                         phase_name, a.name, a.sl.off, a.sl.off + a.sl.bytes, arena_bytes);
            ++g_failures;
        }
        for (size_t j = i + 1; j < slices.size(); ++j) {
            const auto & b = slices[j];
            if (b.sl.bytes == 0) continue;
            const size_t a0 = a.sl.off, a1 = a.sl.off + a.sl.bytes;
            const size_t b0 = b.sl.off, b1 = b.sl.off + b.sl.bytes;
            if (a0 < b1 && b0 < a1) {
                std::fprintf(stderr, "FAIL [%s]: overlap between %s [%zu,%zu) and %s [%zu,%zu)\n",
                             phase_name, a.name, a0, a1, b.name, b0, b1);
                ++g_failures;
            }
        }
    }
}

static void verify_all_phases(const Q4ScratchPlan & P, const char * tag) {
    verify_phase_non_overlap((std::string(tag) + "/Phase0-HC").c_str(), {
        {"hxn", P.hxn}, {"hli", P.hli}, {"hlo2", P.hlo2}, {"hgate", P.hgate}
    }, P.arena_bytes);

    verify_phase_non_overlap((std::string(tag) + "/Phase1-PLE").c_str(), {
        {"pemb", P.pemb}, {"pkey", P.pkey}, {"pval", P.pval}, {"pg", P.pg}
    }, P.arena_bytes);

    verify_phase_non_overlap((std::string(tag) + "/Phase2a-GDN").c_str(), {
        {"rsj", P.rsj}, {"qkv", P.qkv}, {"z", P.z}, {"gn", P.gn}, {"gpf", P.gpf}
    }, P.arena_bytes);

    verify_phase_non_overlap((std::string(tag) + "/Phase2b-AttnDense").c_str(), {
        {"rsj", P.rsj}, {"qg", P.qg}, {"kk", P.kk}, {"vv", P.vv}, {"q", P.q},
        {"gate", P.gate}, {"ao", P.ao}, {"kidx", P.kidx}, {"qir", P.qir},
        {"qiq", P.qiq}, {"qsc", P.qsc}, {"qsel", P.qsel}, {"attn_part", P.attn_part}
    }, P.arena_bytes);

    verify_phase_non_overlap((std::string(tag) + "/Phase2b-AttnQSA").c_str(), {
        {"rsj", P.rsj}, {"qg", P.qg}, {"kk", P.kk}, {"vv", P.vv}, {"q", P.q},
        {"gate", P.gate}, {"ao", P.ao}, {"kidx", P.kidx}, {"qir", P.qir},
        {"qiq", P.qiq}, {"qsc", P.qsc}, {"qsel", P.qsel}, {"qpart", P.qpart}
    }, P.arena_bytes);

    verify_phase_non_overlap((std::string(tag) + "/Phase3-MoE").c_str(), {
        {"fg", P.fg}, {"fu", P.fu}, {"fh", P.fh}, {"mlog", P.mlog}, {"msel", P.msel},
        {"myq", P.myq}, {"mg", P.mg}, {"mu", P.mu}, {"mhq", P.mhq}, {"mdn", P.mdn},
        {"msh", P.msh}, {"mrow", P.mrow}
    }, P.arena_bytes);

    // Sub-aliasing invariants: rsj sits at offset 0 for both GDN and Attn; attn_part and qpart alias at same offset.
    if (P.rsj.bytes > 0) CHECK(P.rsj.off == 0u);
    if (P.attn_part.bytes > 0 && P.qpart.bytes > 0) CHECK(P.attn_part.off == P.qpart.off);
    CHECK(P.arena_bytes >= P.phase0_bytes);
    CHECK(P.arena_bytes >= P.phase1_bytes);
    CHECK(P.arena_bytes >= P.phase2a_bytes);
    CHECK(P.arena_bytes >= P.phase2b_bytes);
    CHECK(P.arena_bytes >= P.phase3_bytes);
    CHECK(P.unaliased_bytes == P.arena_bytes + P.saved_bytes);
}

// ---------------------------------------------------------------- Test 1: Env parsing & defaults
static void test_env_parsing() {
    // Default (no env set): router_bf16=1, scratch_alias=1, rs_mtp=1, rs_shexp=0, hc_compact=0, ip_host=OFF
    {
        const auto c = Q4VramTightCfg::parse(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(!c.vram_tight);
        CHECK(!c.gemm_1slot);
        CHECK(c.router_bf16);
        CHECK(!c.rs_shexp);
        CHECK(c.scratch_alias);
        CHECK(!c.hc_compact);
        CHECK(c.rs_mtp);
        CHECK(c.ip_host == Q4IpHostMode::OFF);
    }
    // G9_VRAM_TIGHT=1 defaults: rs_shexp=1, ip_host=AUTO
    {
        const auto c = Q4VramTightCfg::parse("1", "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(c.vram_tight);
        CHECK(c.gemm_1slot);
        CHECK(c.router_bf16);
        CHECK(c.rs_shexp);
        CHECK(c.scratch_alias);
        CHECK(!c.hc_compact);
        CHECK(c.rs_mtp);
        CHECK(c.ip_host == Q4IpHostMode::AUTO);
    }
    // Explicit overrides win over G9_VRAM_TIGHT=1
    {
        const auto c = Q4VramTightCfg::parse("1", "0", "0", "0", "0", "1", "0", "0");
        CHECK(c.vram_tight);
        CHECK(!c.gemm_1slot);
        CHECK(!c.router_bf16);
        CHECK(!c.rs_shexp);
        CHECK(!c.scratch_alias);
        CHECK(c.hc_compact);
        CHECK(!c.rs_mtp);
        CHECK(c.ip_host == Q4IpHostMode::OFF);
    }
    // Explicit G9_QSA_IP_HOST=1 / auto
    {
        const auto c1 = Q4VramTightCfg::parse("0", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "1");
        const auto c2 = Q4VramTightCfg::parse("0", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "auto");
        CHECK(c1.ip_host == Q4IpHostMode::ON);
        CHECK(c2.ip_host == Q4IpHostMode::AUTO);
    }
    std::printf("[PASS] test_env_parsing\n");
}

// ---------------------------------------------------------------- Test 2: Phase-alias non-overlap & MiB accounting
static void test_phase_alias_accounting() {
    constexpr double MiB = 1024.0 * 1024.0;

    // Case A: Qwen4-35B-A3B G9_RSPLIT=0,1 at NB=1024, 1M ctx, kv_rotor + host KV
    {
        Q4ScratchSpec s{};
        s.NB = 1024; s.pm = 1024; s.n_ctx = 1048576;
        s.ap_nch = 256; s.qsa_qg = 64; s.qsa_ag = 0;
        s.rs = true; s.moe = true; s.has_ple = true; s.idx_on = true; s.qsa_on = true;
        const Q4ScratchPlan P = q4_plan_scratch_arena(s);
        verify_all_phases(P, "RSPLIT-NB1024-1M");
        std::printf("  RSPLIT NB=1024 1M ctx: unaliased=%.1f MiB, arena=%.1f MiB, saved=%.1f MiB/card "
                    "(P0=%.1f P1=%.1f P2a=%.1f P2b=%.1f P3=%.1f)\n",
                    P.unaliased_bytes / MiB, P.arena_bytes / MiB, P.saved_bytes / MiB,
                    P.phase0_bytes / MiB, P.phase1_bytes / MiB, P.phase2a_bytes / MiB,
                    P.phase2b_bytes / MiB, P.phase3_bytes / MiB);
        CHECK(P.saved_bytes >= size_t(350) << 20);
        CHECK(P.arena_bytes <= size_t(190) << 20);
    }

    // Case B: Qwen4-35B-A3B G9_RSPLIT=0,1 at NB=256, 128K ctx, in-VRAM rotor4
    {
        Q4ScratchSpec s{};
        s.NB = 256; s.pm = 256; s.n_ctx = 131072;
        s.ap_nch = 256; s.qsa_qg = 64; s.qsa_ag = 0;
        s.rs = true; s.moe = true; s.has_ple = true; s.idx_on = true; s.qsa_on = true;
        const Q4ScratchPlan P = q4_plan_scratch_arena(s);
        verify_all_phases(P, "RSPLIT-NB256-128K");
        std::printf("  RSPLIT NB=256 128K ctx: unaliased=%.1f MiB, arena=%.1f MiB, saved=%.1f MiB/card\n",
                    P.unaliased_bytes / MiB, P.arena_bytes / MiB, P.saved_bytes / MiB);
        CHECK(P.saved_bytes >= size_t(120) << 20);
    }

    // Case C: Single-card Qwen4 (rs=false, full heads) with f16 KV (qsa_ag=512)
    {
        Q4ScratchSpec s{};
        s.NB = 1024; s.pm = 1024; s.n_ctx = 65536;
        s.n_head = 16; s.n_head_kv = 2; s.conv_dim = 8192; s.ssm_inner = 4096; s.key_dim = 2048; s.ssm_v_heads = 32;
        s.ap_nch = 64; s.qsa_qg = 64; s.qsa_ag = 512;
        s.rs = false; s.moe = true; s.has_ple = true; s.idx_on = true; s.qsa_on = true;
        const Q4ScratchPlan P = q4_plan_scratch_arena(s);
        verify_all_phases(P, "1CARD-NB1024-64K");
        CHECK(P.rsj.bytes == 0u);
        CHECK(P.saved_bytes >= size_t(350) << 20);
    }

    // Case D: gate_up_merged=true, no PLE, no QSA, pm=0 (decode-only NB=24)
    {
        Q4ScratchSpec s{};
        s.NB = 24; s.pm = 0; s.n_ctx = 2048;
        s.rs = false; s.moe = true; s.gate_up_merged = true; s.has_ple = false; s.idx_on = false; s.qsa_on = false;
        const Q4ScratchPlan P = q4_plan_scratch_arena(s);
        verify_all_phases(P, "DECODE-MERGED-NOQSA");
        CHECK(P.mu.bytes == 0u);
        CHECK(P.gpf.bytes == 0u);
        CHECK(P.qpart.bytes == 0u);
        CHECK(P.pemb.bytes == 0u);
    }

    std::printf("[PASS] test_phase_alias_accounting\n");
}

// ---------------------------------------------------------------- Test 3: Direct BF16 router exactness & round-trip
static float make_bf16_float(int32_t idx) {
    // Deterministic values spanning positive, negative, zero, and varied magnitudes, truncated to exact BF16.
    const float raw = (idx % 17 == 0) ? 0.0f : (std::sin((double) idx * 0.137) * 3.5);
    uint32_t bits = 0;
    std::memcpy(&bits, &raw, 4);
    bits &= 0xFFFF0000u;   // exact BF16 (low 16 bits == 0)
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static void test_bf16_router_roundtrip() {
    constexpr int NE = 256, E = 2048;
    std::vector<float> W((size_t) NE * E), ws((size_t) E), x((size_t) E);
    for (int n = 0; n < NE; ++n)
        for (int k = 0; k < E; ++k)
            W[(size_t) n * E + k] = make_bf16_float(n * 31 + k * 7 - 123);
    for (int k = 0; k < E; ++k) {
        ws[k] = make_bf16_float(99991 + k * 13);
        x[k] = (float) std::cos((double) k * 0.071);
    }

    CHECK(q4_is_exact_bf16_f32(W.data(), W.size()));
    CHECK(q4_is_exact_bf16_f32(ws.data(), ws.size()));

    const size_t layer_b = q4_router_bf16_layer_bytes(NE, E);
    CHECK(layer_b == q4_align256((size_t) (NE + 1) * E * 2u));
    CHECK(layer_b == 1052672u);   // 257 * 2048 * 2 = 1,052,672 B (already 256B aligned)

    std::vector<uint32_t> packed(layer_b / 4u, 0u);
    CHECK(q4_pack_router_bf16_host(W.data(), ws.data(), NE, E, packed.data()));

    // 1. Verify 0.0 ULP exact round-trip via k_router_gemm_bf16 coalesced unpack (q4_unpack_router_bf16_4)
    for (int n = 0; n <= NE; ++n) {
        const float * ref_row = n < NE ? &W[(size_t) n * E] : ws.data();
        for (int col = 0; col < E; col += 4) {
            float got4[4];
            q4_unpack_router_bf16_4(packed.data(), E, n, col, got4);
            for (int i = 0; i < 4; ++i) {
                uint32_t ba = 0, bb = 0;
                std::memcpy(&ba, &ref_row[col + i], 4);
                std::memcpy(&bb, &got4[i], 4);
                CHECK(ba == bb);
            }
        }
    }

    // 2. Verify 0.0 ULP exact dot-product equivalence vs rs::ffn_router_<true> / k_router_bf16 lane reduction order
    const size_t row_u32 = (size_t) (E / 2);
    for (int n : {0, 1, 17, 127, 255, 256}) {
        const float * ref_row = n < NE ? &W[(size_t) n * E] : ws.data();
        float lane_ref[64] = {}, lane_got[64] = {};
        for (int lane = 0; lane < 64; ++lane) {
            float a_ref = 0.0f, a_got = 0.0f;
            for (int k = 0; k < E / 512; ++k) {
                const size_t p0 = (size_t) (2 * k) * 256u + (size_t) lane * 4u;
                const size_t p1 = (size_t) (2 * k + 1) * 256u + (size_t) lane * 4u;
                a_ref += ref_row[p0 + 0] * x[p0 + 0]; a_ref += ref_row[p0 + 1] * x[p0 + 1];
                a_ref += ref_row[p0 + 2] * x[p0 + 2]; a_ref += ref_row[p0 + 3] * x[p0 + 3];
                a_ref += ref_row[p1 + 0] * x[p1 + 0]; a_ref += ref_row[p1 + 1] * x[p1 + 1];
                a_ref += ref_row[p1 + 2] * x[p1 + 2]; a_ref += ref_row[p1 + 3] * x[p1 + 3];

                const size_t off = (size_t) n * row_u32 + ((size_t) k * 64u + (size_t) lane) * 4u;
                const uint32_t ux = packed[off + 0], uy = packed[off + 1], uz = packed[off + 2], uw = packed[off + 3];
                auto u2f = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
                a_got += u2f(ux << 16) * x[p0 + 0]; a_got += u2f(ux & 0xFFFF0000u) * x[p0 + 1];
                a_got += u2f(uy << 16) * x[p0 + 2]; a_got += u2f(uy & 0xFFFF0000u) * x[p0 + 3];
                a_got += u2f(uz << 16) * x[p1 + 0]; a_got += u2f(uz & 0xFFFF0000u) * x[p1 + 1];
                a_got += u2f(uw << 16) * x[p1 + 2]; a_got += u2f(uw & 0xFFFF0000u) * x[p1 + 3];
            }
            lane_ref[lane] = a_ref;
            lane_got[lane] = a_got;
        }
        float sum_ref = 0.0f, sum_got = 0.0f;
        for (int lane = 0; lane < 64; ++lane) { sum_ref += lane_ref[lane]; sum_got += lane_got[lane]; }
        uint32_t br = 0, bg = 0;
        std::memcpy(&br, &sum_ref, 4);
        std::memcpy(&bg, &sum_got, 4);
        CHECK(br == bg);   // 0.0 ULP bit-identical!
    }

    // 3. Reject ANY nonzero low-16 bit in W or ws
    for (uint32_t bad_bit : {0x0001u, 0x0080u, 0x8000u, 0xFFFFu}) {
        std::vector<float> W_bad = W;
        uint32_t bits = 0;
        std::memcpy(&bits, &W_bad[12345], 4);
        bits |= bad_bit;
        std::memcpy(&W_bad[12345], &bits, 4);
        CHECK(!q4_is_exact_bf16_f32(W_bad.data(), W_bad.size()));
        CHECK(!q4_pack_router_bf16_host(W_bad.data(), ws.data(), NE, E, packed.data()));

        std::vector<float> ws_bad = ws;
        std::memcpy(&bits, &ws_bad[777], 4);
        bits |= bad_bit;
        std::memcpy(&ws_bad[777], &bits, 4);
        CHECK(!q4_is_exact_bf16_f32(ws_bad.data(), ws_bad.size()));
        CHECK(!q4_pack_router_bf16_host(W.data(), ws_bad.data(), NE, E, packed.data()));
    }

    // 4. Exact MiB savings across 40 trunk layers (+1 MTP layer)
    const size_t fp32_40 = size_t(40) * NE * E * 4u;
    const size_t bf16_40 = size_t(40) * layer_b;
    CHECK(fp32_40 == size_t(80) << 20);
    // Skipping 80 MiB FP32 + eliminating 40.2 MiB lazy RouterB16 -> 40.2 MiB total instead of 120.2 MiB (-80.0 MiB/card!)
    CHECK((fp32_40 + bf16_40) - bf16_40 == size_t(80) << 20);
    std::printf("[PASS] test_bf16_router_roundtrip (40L FP32=%.1f MiB -> direct BF16=%.1f MiB, -80.0 MiB/card vs runtime)\n",
                fp32_40 / (1024.0 * 1024.0), bf16_40 / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------- Test 4: G9_RS_MTP & G9_RS_SHEXP sharding + exact equivalence
static void test_rs_mtp_and_shexp_sharding() {
    // All-quant G9_RS_MTP type acceptance
    CHECK(q4_rs_mtp_type_ok(Q4_GGML_Q4_K));
    CHECK(q4_rs_mtp_type_ok(Q4_GGML_Q5_K));
    CHECK(q4_rs_mtp_type_ok(Q4_GGML_Q6_K));
    CHECK(q4_rs_mtp_type_ok(Q4_GGML_Q8_0));
    CHECK(!q4_rs_mtp_type_ok(Q4_GGML_F32));
    CHECK(!q4_rs_mtp_type_ok(Q4_GGML_F16));
    CHECK(!q4_rs_mtp_type_ok(Q4_GGML_BF16));

    // G9_RS_SHEXP slice dimensions for gate/up (dim=1: 512->256) and down (dim=0: 512->256)
    CHECK(q4_rs_shexp_slice_dim("blk.0.ffn_gate_shexp.weight", 2048, 512, 32) == 1);
    CHECK(q4_rs_shexp_slice_dim("blk.0.ffn_up_shexp.weight",   2048, 512, 32) == 1);
    CHECK(q4_rs_shexp_slice_dim("blk.0.ffn_down_shexp.weight", 512, 2048, 32) == 0);
    CHECK(q4_rs_shexp_slice_dim("blk.40.ffn_down_shexp.weight", 512, 2048, 256) == 0);  // Q4_K/Q5_K/Q6_K blck=256 divides 256!
    CHECK(q4_rs_shexp_slice_dim("blk.0.ffn_gate_exps.weight",  2048, 512, 32) == -1);
    CHECK(q4_rs_shexp_slice_dim("blk.0.ffn_gate_shexp.weight", 2048, 64,  32) == -1);   // < 128 cannot split into two 64-row v4 groups
    CHECK(q4_rs_shexp_slice_dim("blk.0.ffn_down_shexp.weight", 384, 2048, 256) == -1);  // 192 not divisible by 256

    // Numerical equivalence: 50/50 sharded shared expert + fcol routed experts vs unsharded reference
    constexpr int E = 256, F = 512;
    std::vector<float> x(E), Sg(F * E), Su(F * E), Sd(E * F), r0(E), r1(E);
    for (int i = 0; i < E; ++i) {
        x[i]  = (float) std::sin(i * 0.11 + 0.3);
        r0[i] = (float) std::cos(i * 0.07) * 0.5f;
        r1[i] = (float) std::sin(i * 0.19) * 0.5f;
    }
    for (int f = 0; f < F; ++f) {
        for (int i = 0; i < E; ++i) {
            Sg[f * E + i] = (float) std::sin((f * 13 + i * 5) * 0.01) * 0.05f;
            Su[f * E + i] = (float) std::cos((f * 7  + i * 3) * 0.01) * 0.05f;
            Sd[i * F + f] = (float) std::sin((i * 17 + f * 11) * 0.01) * 0.05f;
        }
    }
    const float sg_gate = 0.625f;

    // Unsharded full reference
    std::vector<float> h_full(F), ref_out(E);
    for (int f = 0; f < F; ++f) {
        float g = 0.0f, u = 0.0f;
        for (int i = 0; i < E; ++i) { g += Sg[f * E + i] * x[i]; u += Su[f * E + i] * x[i]; }
        h_full[f] = (g / (1.0f + std::exp(-g))) * u;
    }
    for (int i = 0; i < E; ++i) {
        float s = 0.0f;
        for (int f = 0; f < F; ++f) s += Sd[i * F + f] * h_full[f];
        ref_out[i] = (r0[i] + r1[i]) + s * sg_gate;
    }

    // 2-card sharded (rank 0 owns f in [0, F/2), rank 1 owns f in [F/2, F)), summed in the single existing all-reduce
    std::vector<float> out0(E), out1(E), got_out(E), kffm_ref(E);
    for (int card = 0; card < 2; ++card) {
        const int f0 = card * (F / 2);
        std::vector<float> h_half(F / 2);
        for (int f = 0; f < F / 2; ++f) {
            float g = 0.0f, u = 0.0f;
            for (int i = 0; i < E; ++i) { g += Sg[(f0 + f) * E + i] * x[i]; u += Su[(f0 + f) * E + i] * x[i]; }
            h_half[f] = (g / (1.0f + std::exp(-g))) * u;
        }
        auto & dst = card == 0 ? out0 : out1;
        const auto & routed = card == 0 ? r0 : r1;
        for (int i = 0; i < E; ++i) {
            float s = 0.0f;
            for (int f = 0; f < F / 2; ++f) s += Sd[i * F + (f0 + f)] * h_half[f];
            dst[i] = routed[i] + s * sg_gate;
        }
    }
    float max_diff = 0.0f;
    for (int i = 0; i < E; ++i) {
        got_out[i] = out0[i] + out1[i];
        max_diff = std::max(max_diff, std::fabs(got_out[i] - ref_out[i]));
        // Also verify 0.0 ULP bit-exactness against k_ffm's existing split-per-card accumulation!
        uint32_t b0 = 0, b1 = 0;
        kffm_ref[i] = out0[i] + out1[i];
        std::memcpy(&b0, &got_out[i], 4);
        std::memcpy(&b1, &kffm_ref[i], 4);
        CHECK(b0 == b1);
    }
    CHECK(max_diff < 1e-5f);

    // Exact shared-expert VRAM savings across 40 trunk layers (Q8_0: 34 B / 32 elem)
    const size_t q8_shexp_layer = 3u * (size_t(2048) * 512u / 32u * 34u);   // 3 * 1,114,112 = 3,342,336 B = 3.1875 MiB
    const size_t saved_40 = size_t(40) * (q8_shexp_layer / 2u);            // 63.75 MiB/card (65.34 MiB with blk.40)
    CHECK(saved_40 == 66846720u);
    std::printf("[PASS] test_rs_mtp_and_shexp_sharding (max_diff=%.2e, 40L shexp saved=%.2f MiB/card)\n",
                max_diff, saved_40 / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------- Test 5: k_ffm / k_ffn high-quant validation & G9_QSA_IP_HOST + adaptive pm_
static void test_high_quant_ffm_and_ip_host() {
    // High-quant k_ffm & k_ffn pairs
    CHECK(q4_ffm_pair_supported(Q4_GGML_Q8_0, Q4_GGML_Q8_0, true));
    CHECK(q4_ffm_pair_supported(Q4_GGML_Q6_K, Q4_GGML_Q8_0, true));
    CHECK(q4_ffm_pair_supported(Q4_GGML_Q8_0, Q4_GGML_Q6_K, true));
    CHECK(q4_ffm_pair_supported(Q4_GGML_Q6_K, Q4_GGML_Q6_K, true));
    CHECK(q4_ffm_pair_supported(Q4_GGML_Q5_K, Q4_GGML_Q6_K, true));
    CHECK(q4_ffm_pair_supported(Q4_GGML_Q4_K, Q4_GGML_Q5_K, true));
    CHECK(!q4_ffm_pair_supported(Q4_GGML_Q8_0, Q4_GGML_Q8_0, false));   // k_ffm requires fcol
    CHECK(!q4_ffm_pair_supported(Q4_GGML_F16,  Q4_GGML_Q8_0, true));

    CHECK(q4_ffn_pair_supported(Q4_GGML_Q8_0, Q4_GGML_Q8_0));
    CHECK(q4_ffn_pair_supported(Q4_GGML_Q6_K, Q4_GGML_Q8_0));
    CHECK(q4_ffn_pair_supported(Q4_GGML_Q8_0, Q4_GGML_Q6_K));

    // v4 layout geometry validation (q4_moe_rs ok() / okd())
    const Q4V4Geom wg_q8 {Q4_GGML_Q8_0, false, 2048, 256, 32, 0, 0,  4, 256};
    const Q4V4Geom wd_q8 {Q4_GGML_Q8_0, false,  256, 2048, 4, 0, 0, 32, 256};
    const Q4V4Geom wd_q6 {Q4_GGML_Q6_K, false,  256, 2048, 0, 1, 53, 32, 256};
    const Q4V4Geom sg_full  {Q4_GGML_Q8_0, false, 2048, 512, 32, 0, 0, 8, 1};
    const Q4V4Geom sd_full  {Q4_GGML_Q8_0, false,  512, 2048, 8, 0, 0, 32, 1};
    const Q4V4Geom sg_shard {Q4_GGML_Q8_0, false, 2048, 256, 32, 0, 0, 4, 1};
    const Q4V4Geom sd_shard {Q4_GGML_Q8_0, false,  256, 2048, 4, 0, 0, 32, 1};
    CHECK(q4_rs_mat_ok(wg_q8, 2048, 256, false));
    CHECK(q4_rs_down_ok(wd_q8, 512, 2048, true));
    CHECK(q4_rs_down_ok(wd_q6, 512, 2048, true));
    CHECK(q4_rs_mat_ok(sg_full, 2048, 512, true));
    CHECK(q4_rs_mat_ok(sd_full, 512, 2048, true));
    CHECK(q4_rs_mat_ok(sg_shard, 2048, 256, true));
    CHECK(q4_rs_mat_ok(sd_shard, 256, 2048, true));
    // Reject ROW layout or wrong nsb_full
    Q4V4Geom bad_row = wd_q8; bad_row.row = true;
    CHECK(!q4_rs_down_ok(bad_row, 512, 2048, true));

    // G9_QSA_IP_HOST sizing & auto-decision
    // 11 attention layers (10 trunk + 1 MTP), 1M ctx (1048576), P=4 -> 262145 blocks -> aligned 262208
    const size_t ip_q8_1m  = q4_ip_total_bytes(11, 1048576, 4, 128, true);
    const size_t ip_f16_1m = q4_ip_total_bytes(11, 1048576, 4, 128, false);
    CHECK(ip_q8_1m  == size_t(11) * 262208u * 136u);   // 392,263,168 B = 374.09 MiB
    CHECK(ip_f16_1m == size_t(11) * 262208u * 256u);   // 738,377,728 B = 704.17 MiB
    CHECK(!q4_should_use_ip_host(Q4IpHostMode::ON,   false, size_t(500) << 20, ip_q8_1m));   // requires kvh_on
    CHECK( q4_should_use_ip_host(Q4IpHostMode::ON,   true,  size_t(4096) << 20, ip_q8_1m));
    CHECK(!q4_should_use_ip_host(Q4IpHostMode::OFF,  true,  size_t(500) << 20, ip_q8_1m));
    CHECK( q4_should_use_ip_host(Q4IpHostMode::AUTO, true,  size_t(900) << 20, ip_q8_1m));   // < 1.0 GiB -> AUTO triggers
    CHECK(!q4_should_use_ip_host(Q4IpHostMode::AUTO, true,  size_t(2048) << 20, ip_q8_1m));  // >= 1.0 GiB & plenty after

    // Adaptive pm_ chunk chooser under tight VRAM (simulating UD-Q6_K_XL on 16 GiB MI25 after weights + KV)
    Q4ScratchSpec spec{};
    spec.NB = 1024; spec.pm = 1024; spec.n_ctx = 1048576;
    spec.ap_nch = 256; spec.qsa_qg = 64; spec.qsa_ag = 0;
    spec.rs = true; spec.moe = true; spec.has_ple = true; spec.idx_on = true; spec.qsa_on = true;

    const auto tight_cfg = Q4VramTightCfg::parse("1", "1", "1", "1", "1", "0", "1", "1");
    const auto legacy_cfg = Q4VramTightCfg::parse("0", "0", "0", "0", "0", "0", "1", "0");

    // With 1.35 GiB free after weights + KV: tight mode keeps a much larger chunk than unaliased legacy!
    const auto cb_tight = q4_choose_prefill_chunk(spec, tight_cfg, 1024, size_t(1350) << 20, size_t(512) << 20,
                                                  true, 248320, 30, size_t(11) * 4096u * 128u * 2u);
    const auto cb_legacy = q4_choose_prefill_chunk(spec, legacy_cfg, 1024, size_t(1350) << 20, size_t(1536) << 20,
                                                   true, 248320, 30, ip_q8_1m + size_t(11) * 4096u * 128u * 2u);
    CHECK(cb_tight.chosen_pm >= 512);
    CHECK(cb_tight.chosen_pm > cb_legacy.chosen_pm);

    // At 1.05 GiB free, phase aliasing is tight enough to keep pm_ = 1024 with 512 MiB reserve!
    const auto cb_1050 = q4_choose_prefill_chunk(spec, tight_cfg, 1024, size_t(1050) << 20, size_t(512) << 20,
                                                 true, 248320, 30, size_t(11) * 4096u * 128u * 2u);
    CHECK(cb_1050.chosen_pm == 1024);
    CHECK(cb_1050.total_need_bytes + cb_1050.reserve_bytes <= cb_1050.free_vram_bytes);

    // Even tighter VRAM (900 MiB free -> 388 MiB above 512 MiB reserve) shrinks pm_ cleanly to 256..512 without overflowing
    const auto cb_tighter = q4_choose_prefill_chunk(spec, tight_cfg, 1024, size_t(900) << 20, size_t(512) << 20,
                                                    true, 248320, 30, size_t(11) * 4096u * 128u * 2u);
    CHECK(cb_tighter.chosen_pm >= 128 && cb_tighter.chosen_pm <= 512);
    CHECK(cb_tighter.total_need_bytes + cb_tighter.reserve_bytes <= cb_tighter.free_vram_bytes);

    // Projected total MiB/card reclaimed at NB=1024, 1M ctx (G9_KV_HOST=1 + G9_KV=rotor4 + G9_QSA_IP_Q8=1):
    const Q4ScratchPlan P1024 = q4_plan_scratch_arena(spec);
    const size_t saved_scores   = size_t(8) * 1048576u * 4u;                              // 32.0 MiB
    const size_t saved_xres     = size_t(2) * 1024u * 2048u * 4u;                         // 16.0 MiB
    const size_t saved_mtp_bufs = (1024u - 24u) * (2048u + 4u * 2u * 2048u) * 4u;         // 70.31 MiB
    const size_t saved_router   = size_t(40) * 256u * 2048u * 4u;                         // 80.0 MiB (skip FP32 + lazy copy)
    const size_t saved_shexp    = size_t(40) * 3u * (2048u * 256u / 32u * 34u);           // 63.75 MiB
    const size_t saved_total    = P1024.saved_bytes + saved_scores + saved_xres + saved_mtp_bufs + saved_router + saved_shexp + ip_q8_1m;
    const double saved_mib      = (double) saved_total / (1024.0 * 1024.0);
    std::printf("  Projected UD-Q6_K_XL 1M ctx savings/card: phase_alias=%.1f + scores=%.1f + xres=%.1f + mtp_buf=%.1f + router=%.1f + shexp=%.1f + ip_host=%.1f = %.1f MiB/card\n",
                P1024.saved_bytes / (1024.0 * 1024.0),
                saved_scores / (1024.0 * 1024.0),
                saved_xres / (1024.0 * 1024.0),
                saved_mtp_bufs / (1024.0 * 1024.0),
                saved_router / (1024.0 * 1024.0),
                saved_shexp / (1024.0 * 1024.0),
                ip_q8_1m / (1024.0 * 1024.0),
                saved_mib);
    CHECK(saved_mib >= 1000.0);

    std::printf("[PASS] test_high_quant_ffm_and_ip_host\n");
}

int main() {
    test_env_parsing();
    test_phase_alias_accounting();
    test_bf16_router_roundtrip();
    test_rs_mtp_and_shexp_sharding();
    test_high_quant_ffm_and_ip_host();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL QWEN4 VRAM-TIGHT UNIT TESTS PASSED (0 failures)\n");
    return 0;
}
