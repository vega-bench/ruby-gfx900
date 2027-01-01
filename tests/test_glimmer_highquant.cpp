// Standalone pure-C++17 host unit tests for Wave 25 Track B:
//   Muse Glimmer 1.5 30B Native High-Quant gl_w4 (Q5_K, Q6_K including odd K=9984 rem=1 W_tail=53, Q8_0)
//   + 1x MI25 Zero-Host-Layer UD-Q4_K_XL & 2x MI25 Q8_0 VRAM Savings & Budget Planner.
//
// Tests:
//   1. Env parsers (G9_GL_WHQ, G9_VRAM_TIGHT, G9_GEMM_1SLOT, G9_GL_GEMM_NOFUSE, G9_GL_SCRATCH_ALIAS) & gl_w4_layout_ok
//   2. Exact Q5_K packed-FP16 dequant + dot product emulation vs ggml dequantize_row_q5_K (random & edge cases, NMSE < 1e-4, 0-ULP width invariance)
//   3. Exact Q6_K packed-FP16 dequant + dot product emulation vs ggml dequantize_row_q6_K — including ODD K=256/768/9984 (rem=1, W_tail=53!)
//   4. Exact Q8_0 packed-FP16 (0x4800 - 9.0h exact int8/128 trick) dequant + dot product emulation vs ggml dequantize_row_q8_0
//   5. Fused gate+up+SwiGLU -> half2 w4y_out parity + downstream ffn_down chain for Q5_K, Q6_K (odd K=9984), and Q8_0
//   6. Mixed-type multi-job grouping (gl_w4_group_by_type) & shared-ylg mixed {Q4_K, Q5_K, Q6_K, Q8_0} matvec verification
//   7. Phase-aliased scratch non-overlap invariants (256B alignment, 1/2/4-card configs, T=256/512/1024)
//   8. 1x MI25 UD-Q4_K_XL (0 host layers, >1,230 MiB saved, ~350K rotor4 ctx) & 2x MI25 Q8_0 (>770 MiB/card saved, >710K rotor4 ctx) VRAM planner assertions
//
// Build & run on macOS or Linux (no GPU / HIP required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined tests/test_glimmer_highquant.cpp -o /tmp/test_glimmer_highquant && /tmp/test_glimmer_highquant
#define G9_GL_W4_HEADER_ONLY
#define G9_GL_TREE_HEADER_ONLY
#include "../src/models/muse-glimmer/gl_w4.h"
#include "../src/models/muse-glimmer/glimmer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace g9;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

struct Rng {
    uint64_t s = 0x2545f4914f6cdd1dull;
    uint64_t next_u64() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 2685821657736338717ull;
    }
    uint32_t next_u32() { return (uint32_t) (next_u64() >> 32); }
    float uniform01() { return (float) ((next_u64() >> 40) + 1ull) * (1.0f / 16777217.0f); }
    float gauss() {
        const float u1 = uniform01(), u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
    }
};

static double compute_nmse(const std::vector<float> & got, const std::vector<float> & ref) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = (double) got[i] - (double) ref[i];
        err2 += diff * diff;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    return ref2 > 0.0 ? err2 / ref2 : err2;
}

static void pack_k4_scales(const uint8_t sc[8], const uint8_t m[8], uint8_t out[12]) {
    for (int i = 0; i < 4; ++i) {
        out[i]     = (uint8_t) ((sc[i] & 63) | ((sc[i + 4] >> 4) << 6));
        out[i + 4] = (uint8_t) ((m[i]  & 63) | ((m[i + 4]  >> 4) << 6));
        out[i + 8] = (uint8_t) ((sc[i + 4] & 0xF) | ((m[i + 4] & 0xF) << 4));
    }
}

// ---- Exact ggml block builders & reference dequantizers (matching third_party/llama.cpp/ggml/src/ggml-quants.c) ----

// Q4_K (144 B / 256 weights)
static void make_q4k_block(Rng & rng, uint8_t blk[144], float scale_mag = 0.015f) {
    const uint16_t dh = glw4::f32_to_f16_rn(scale_mag * (0.25f + 1.5f * rng.uniform01()));
    const uint16_t dm = glw4::f32_to_f16_rn(scale_mag * (0.25f + 1.5f * rng.uniform01()));
    std::memcpy(blk + 0, &dh, 2);
    std::memcpy(blk + 2, &dm, 2);
    uint8_t sc[8], m[8];
    for (int i = 0; i < 8; ++i) { sc[i] = (uint8_t) (rng.next_u32() & 63u); m[i] = (uint8_t) (rng.next_u32() & 63u); }
    pack_k4_scales(sc, m, blk + 4);
    for (int i = 16; i < 144; ++i) blk[i] = (uint8_t) (rng.next_u32() & 0xFFu);
}
static void dequant_q4k_ref(const uint8_t * blk, float out[256]) {
    uint32_t hdr[4];
    std::memcpy(hdr, blk, 16);
    const float d = glw4::f16_to_f32((uint16_t) (hdr[0] & 0xFFFFu));
    const float dm = glw4::f16_to_f32((uint16_t) (hdr[0] >> 16));
    const uint8_t * qs = blk + 16;
    for (int sb = 0; sb < 8; ++sb) {
        int sc = 0, m = 0;
        glw4::scale_min(hdr, sb, sc, m);
        const float d1 = d * (float) sc, m1 = dm * (float) m;
        const uint8_t * qsb = qs + (sb >> 1) * 32;
        const int sh = 4 * (sb & 1);
        for (int l = 0; l < 32; ++l) out[sb * 32 + l] = d1 * (float) ((qsb[l] >> sh) & 0xF) - m1;
    }
}

// Q5_K (176 B / 256 weights): d(2), dmin(2), scales(12), qh(32), qs(128)
static void make_q5k_block(Rng & rng, uint8_t blk[176], float scale_mag = 0.0005f) {
    const uint16_t dh = glw4::f32_to_f16_rn(scale_mag * (0.25f + 1.5f * rng.uniform01()));
    const uint16_t dm = glw4::f32_to_f16_rn(scale_mag * (0.25f + 1.5f * rng.uniform01()));
    std::memcpy(blk + 0, &dh, 2);
    std::memcpy(blk + 2, &dm, 2);
    uint8_t sc[8], m[8];
    for (int i = 0; i < 8; ++i) { sc[i] = (uint8_t) (rng.next_u32() & 63u); m[i] = (uint8_t) (rng.next_u32() & 63u); }
    pack_k4_scales(sc, m, blk + 4);
    for (int i = 16; i < 176; ++i) blk[i] = (uint8_t) (rng.next_u32() & 0xFFu);
}
static void dequant_q5k_ref(const uint8_t * blk, float out[256]) {
    uint32_t hdr[4];
    std::memcpy(hdr, blk, 16);
    const float d = glw4::f16_to_f32((uint16_t) (hdr[0] & 0xFFFFu));
    const float min = glw4::f16_to_f32((uint16_t) (hdr[0] >> 16));
    const uint8_t * qh = blk + 16;
    const uint8_t * ql = blk + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    float * y = out;
    for (int j = 0; j < 256; j += 64) {
        int sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        glw4::scale_min(hdr, is + 0, sc0, m0);
        glw4::scale_min(hdr, is + 1, sc1, m1);
        const float d1 = d * (float) sc0, mm1 = min * (float) m0;
        const float d2 = d * (float) sc1, mm2 = min * (float) m1;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mm1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (float) ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - mm2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

// Q6_K (210 B / 256 weights): ql(128), qh(64), scales(16 int8), d(2)
static void make_q6k_block(Rng & rng, uint8_t blk[210], float scale_mag = 0.002f) {
    for (int i = 0; i < 192; ++i) blk[i] = (uint8_t) (rng.next_u32() & 0xFFu);
    for (int i = 0; i < 16; ++i) {
        // signed int8 scales across [-127, +127]
        const int s = (int) (rng.next_u32() % 255u) - 127;
        blk[192 + i] = (uint8_t) (int8_t) s;
    }
    const float d = ((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale_mag * (0.25f + 1.5f * rng.uniform01());
    const uint16_t dh = glw4::f32_to_f16_rn(d);
    std::memcpy(blk + 208, &dh, 2);
}
static void dequant_q6k_ref(const uint8_t * blk, float out[256]) {
    uint16_t dh;
    std::memcpy(&dh, blk + 208, 2);
    const float d = glw4::f16_to_f32(dh);
    const uint8_t * ql = blk;
    const uint8_t * qh = blk + 128;
    const int8_t  * sc = (const int8_t *) (blk + 192);
    float * y = out;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t) (((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4))) - 32;
            const int8_t q2 = (int8_t) (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4))) - 32;
            const int8_t q3 = (int8_t) (((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4))) - 32;
            const int8_t q4 = (int8_t) (((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4))) - 32;
            y[l +  0] = d * (float) sc[is + 0] * (float) q1;
            y[l + 32] = d * (float) sc[is + 2] * (float) q2;
            y[l + 64] = d * (float) sc[is + 4] * (float) q3;
            y[l + 96] = d * (float) sc[is + 6] * (float) q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

// Q8_0 (34 B / 32 weights): d(2), qs(32 int8)
static void make_q8_0_block(Rng & rng, uint8_t blk[34], float scale_mag = 0.005f) {
    const float d = ((rng.next_u32() & 1u) ? 1.0f : -1.0f) * scale_mag * (0.25f + 1.5f * rng.uniform01());
    const uint16_t dh = glw4::f32_to_f16_rn(d);
    std::memcpy(blk, &dh, 2);
    for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) (int8_t) ((int) (rng.next_u32() & 0xFFu) - 128);
}
static void dequant_q8_0_ref(const uint8_t * blk, float out[32]) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const float d = glw4::f16_to_f32(dh);
    const int8_t * qs = (const int8_t *) (blk + 2);
    for (int i = 0; i < 32; ++i) out[i] = d * (float) qs[i];
}

// ------------------------------------------------------------------ 1. Env parsers & gl_w4_layout_ok
static void test_env_and_layout_ok() {
    CHECK(gl_parse_w4_hq(nullptr), "G9_GL_WHQ unset -> true (default ON)");
    CHECK(gl_parse_w4_hq(""), "G9_GL_WHQ empty -> true (default ON)");
    CHECK(gl_parse_w4_hq("1"), "G9_GL_WHQ=1 -> true");
    CHECK(!gl_parse_w4_hq("0"), "G9_GL_WHQ=0 -> false (Q4_K-only A/B)");

    CHECK(!gl_parse_vram_tight(nullptr), "G9_VRAM_TIGHT unset -> false");
    CHECK(gl_parse_vram_tight("1"), "G9_VRAM_TIGHT=1 -> true");
    CHECK(!gl_parse_gemm_nofuse(nullptr, false), "G9_GL_GEMM_NOFUSE unset & !tight -> false");
    CHECK(gl_parse_gemm_nofuse(nullptr, true), "G9_GL_GEMM_NOFUSE unset & tight -> true");
    CHECK(!gl_parse_gemm_nofuse("0", true), "G9_GL_GEMM_NOFUSE=0 overrides tight");
    CHECK(gl_parse_gemm_nofuse("1", false), "G9_GL_GEMM_NOFUSE=1 overrides !tight");
    CHECK(gl_parse_scratch_alias(nullptr), "G9_GL_SCRATCH_ALIAS unset -> true");
    CHECK(!gl_parse_scratch_alias("0"), "G9_GL_SCRATCH_ALIAS=0 -> false");

    // Q4_K layout checks
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q4_K, 6656, 1, 1, 36, 26, 0, 0, false, 0, false, 0, true, true), "Q4_K v4 ok");
    CHECK(!gl_w4_layout_ok(GLW4_TYPE_Q4_K, 6656, 1, 1, 36, 26, 0, 0, true, 0, false, 26 * 144, true, true), "Q4_K ROW rejected under f16");
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q4_K, 6656, 1, 1, 36, 26, 0, 0, true, 0, false, 26 * 144, false, false), "Q4_K ROW ok when !f16");

    // Q5_K layout checks (g=1, W=44)
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q5_K, 6656, 1, 1, 44, 26, 0, 0, false, 0, false, 0, true, true), "Q5_K v4 E=6656 ok");
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q5_K, 9984, 1, 1, 44, 39, 0, 0, false, 0, false, 0, true, true), "Q5_K v4 F/2=9984 ok");
    CHECK(!gl_w4_layout_ok(GLW4_TYPE_Q5_K, 6656, 1, 1, 44, 26, 0, 0, false, 0, false, 0, true, false), "Q5_K rejected when G9_GL_WHQ=0");

    // Q6_K layout checks (g=2, W=105, INCLUDING odd K=9984 rem=1 W_tail=53!)
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q6_K, 6656, 1, 2, 105, 13, 0, 0, false, 0, false, 0, true, true), "Q6_K v4 E=6656 even ok");
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q6_K, 19968, 1, 2, 105, 39, 0, 0, false, 0, false, 0, true, true), "Q6_K v4 F=19968 even ok");
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q6_K, 9984, 1, 2, 105, 19, 1, 53, false, 0, false, 0, true, true), "Q6_K v4 F/2=9984 odd rem=1 W_tail=53 ok");
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q6_K, 256, 1, 2, 105, 0, 1, 53, false, 0, false, 0, true, true), "Q6_K v4 K=256 rem=1 W_tail=53 ok");
    CHECK(!gl_w4_layout_ok(GLW4_TYPE_Q6_K, 9984, 1, 2, 105, 19, 1, 52, false, 0, false, 0, true, true), "Q6_K bad W_tail rejected");
    CHECK(!gl_w4_layout_ok(GLW4_TYPE_Q6_K, 9984, 1, 2, 105, 19, 1, 53, false, 0, false, 0, true, false), "Q6_K rejected when G9_GL_WHQ=0");

    // Q8_0 layout checks (g=2, W=17)
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q8_0, 6656, 1, 2, 17, 104, 0, 0, false, 0, false, 0, true, true), "Q8_0 v4 E=6656 ok");
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q8_0, 9984, 1, 2, 17, 156, 0, 0, false, 0, false, 0, true, true), "Q8_0 v4 F/2=9984 ok");
    CHECK(gl_w4_layout_ok(GLW4_TYPE_Q8_0, 2048, 1, 2, 17, 32, 0, 0, false, 0, false, 0, true, true), "Q8_0 v4 Hq*HD=2048 ok");
    CHECK(!gl_w4_layout_ok(GLW4_TYPE_Q8_0, 6656, 1, 2, 17, 104, 0, 0, false, 0, false, 0, true, false), "Q8_0 rejected when G9_GL_WHQ=0");
    CHECK(!gl_w4_layout_ok(GLW4_TYPE_Q8_0, 6656, 1, 2, 17, 104, 0, 0, false, 0, true, 0, true, true), "R11 rejected");
}

// ------------------------------------------------------------------ 2. Q5_K packed-FP16 emulation
static void test_q5_k_emulation() {
    Rng rng;
    // 2a. Edge-case blocks (all-zero, max q=31 with qh=0xFF, min q=0, large dmin, alternating qh)
    {
        const int K = 1024, nsb = K / 256, N = 8, nt = 4;
        const size_t row_bytes = (size_t) nsb * 176;
        std::vector<uint8_t> raw((size_t) N * row_bytes, 0);
        // Row 0: all zeros
        // Row 1: all max q=31 (qs=0xFF, qh=0xFF), sc=63, m=0
        for (int b = 0; b < nsb; ++b) {
            uint8_t * p = raw.data() + 1 * row_bytes + b * 176;
            uint16_t dh = glw4::f32_to_f16_rn(0.002f), dm = glw4::f32_to_f16_rn(0.0f);
            std::memcpy(p, &dh, 2); std::memcpy(p + 2, &dm, 2);
            uint8_t sc[8] = {63, 63, 63, 63, 63, 63, 63, 63}, m[8] = {};
            pack_k4_scales(sc, m, p + 4);
            std::memset(p + 16, 0xFF, 160);
        }
        // Row 2: alternating qh=0xAA, qs=0x5A, large dmin
        for (int b = 0; b < nsb; ++b) {
            uint8_t * p = raw.data() + 2 * row_bytes + b * 176;
            uint16_t dh = glw4::f32_to_f16_rn(0.004f), dm = glw4::f32_to_f16_rn(0.01f);
            std::memcpy(p, &dh, 2); std::memcpy(p + 2, &dm, 2);
            uint8_t sc[8] = {1, 15, 31, 63, 7, 23, 47, 55}, m[8] = {63, 32, 16, 8, 4, 2, 1, 60};
            pack_k4_scales(sc, m, p + 4);
            std::memset(p + 16, 0xAA, 32);
            std::memset(p + 48, 0x5A, 128);
        }
        for (int r = 3; r < N; ++r)
            for (int b = 0; b < nsb; ++b) make_q5k_block(rng, raw.data() + r * row_bytes + b * 176);

        std::vector<uint8_t> v4_rg((size_t) nsb * 44 * 256);
        glw4::pack_v4_rg_host(raw.data(), N, row_bytes, 44, nsb, 0, v4_rg.data());

        std::vector<float> x((size_t) nt * K);
        for (float & v : x) v = rng.gauss() * 1.5f;
        std::vector<uint32_t> ylg((size_t) (K / 32) * gl_w4_ntl(nt) * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, nt, ylg.data());

        std::vector<float> got, ref;
        for (int r = 0; r < N; ++r) {
            std::vector<float> w(K);
            for (int b = 0; b < nsb; ++b) dequant_q5k_ref(raw.data() + r * row_bytes + b * 176, w.data() + b * 256);
            float out[GLW4_NT] = {};
            glw4::w5_f16_row_host(v4_rg.data(), r, nsb, ylg.data(), nt, 8, out);
            for (int t = 0; t < nt; ++t) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double) w[k] * (double) x[(size_t) t * K + k];
                got.push_back(out[t]);
                ref.push_back((float) s);
            }
            if (r == 0) for (int t = 0; t < nt; ++t) CHECK(out[t] == 0.0f, "Q5_K zero row exact zero");
        }
        const double nmse = compute_nmse(got, ref);
        CHECK(nmse < 1e-4, "Q5_K edge-case NMSE < 1e-4");
    }

    // 2b. Glimmer dimensions K=6656 & K=2048 across nt = 1..16 (incl. odd widths) & 0-ULP column invariance
    for (int K : {256, 2048, 6656}) {
        const int nsb = K / 256;
        const size_t row_bytes = (size_t) nsb * 176;
        const int N = 64;
        std::vector<uint8_t> raw((size_t) N * row_bytes);
        for (int r = 0; r < N; ++r)
            for (int b = 0; b < nsb; ++b) make_q5k_block(rng, raw.data() + r * row_bytes + b * 176);
        std::vector<uint8_t> v4_rg((size_t) nsb * 44 * 256);
        glw4::pack_v4_rg_host(raw.data(), N, row_bytes, 44, nsb, 0, v4_rg.data());

        const int nt = (K == 6656) ? 15 : 16;
        std::vector<float> x((size_t) nt * K);
        for (float & v : x) v = rng.gauss();
        std::vector<uint32_t> ylg((size_t) (K / 32) * gl_w4_ntl(nt) * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, nt, ylg.data());

        // Single-column decode for column 0 -> must be 0-ULP identical to column 0 of wide nt!
        std::vector<uint32_t> ylg1((size_t) (K / 32) * 1 * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, 1, ylg1.data());

        std::vector<float> got, ref;
        bool col0_bitexact = true;
        for (int lane : {0, 1, 17, 31, 63}) {
            std::vector<float> w(K);
            for (int b = 0; b < nsb; ++b) dequant_q5k_ref(raw.data() + lane * row_bytes + b * 176, w.data() + b * 256);
            float out_w[GLW4_NT] = {}, out_1[GLW4_NT] = {};
            glw4::w5_f16_row_host(v4_rg.data(), lane, nsb, ylg.data(), nt, 8, out_w);
            glw4::w5_f16_row_host(v4_rg.data(), lane, nsb, ylg1.data(), 1, 8, out_1);
            if (std::memcmp(&out_w[0], &out_1[0], 4) != 0) col0_bitexact = false;
            for (int t = 0; t < nt; ++t) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double) w[k] * (double) x[(size_t) t * K + k];
                got.push_back(out_w[t]);
                ref.push_back((float) s);
            }
        }
        const double nmse = compute_nmse(got, ref);
        CHECK(nmse < 1e-4, "Q5_K random K NMSE < 1e-4");
        CHECK(col0_bitexact, "Q5_K decode(nt=1) == verify(nt=15/16) bit-exact");
    }
}

// ------------------------------------------------------------------ 3. Q6_K packed-FP16 emulation (INCLUDING odd K=9984 rem=1 W_tail=53!)
static void test_q6_k_emulation() {
    Rng rng;
    // 3a. Edge-case blocks testing B=0, B=1, AND rem=1 tail (K=768 = 3 blocks = 1 full sb + 1 tail sb)
    {
        const int K = 768, nblk = K / 256, nsb_full = nblk / 2, rem = nblk & 1, W_tail = rem ? 53 : 0;
        const size_t row_bytes = (size_t) nblk * 210;
        const int N = 8, nt = 5;
        std::vector<uint8_t> raw((size_t) N * row_bytes, 0);
        // Row 0: all zero d -> exact zero
        // Row 1: q = 0 (-32) everywhere, negative scales (-128) & positive d
        for (int b = 0; b < nblk; ++b) {
            uint8_t * p = raw.data() + 1 * row_bytes + b * 210;
            std::memset(p, 0, 192);
            std::memset(p + 192, (uint8_t) (int8_t) -128, 16);
            const uint16_t dh = glw4::f32_to_f16_rn(0.001f);
            std::memcpy(p + 208, &dh, 2);
        }
        // Row 2: q = 63 (+31) everywhere, positive scales (+127) & negative d
        for (int b = 0; b < nblk; ++b) {
            uint8_t * p = raw.data() + 2 * row_bytes + b * 210;
            std::memset(p, 0xFF, 192);
            std::memset(p + 192, 127, 16);
            const uint16_t dh = glw4::f32_to_f16_rn(-0.001f);
            std::memcpy(p + 208, &dh, 2);
        }
        for (int r = 3; r < N; ++r)
            for (int b = 0; b < nblk; ++b) make_q6k_block(rng, raw.data() + r * row_bytes + b * 210);

        std::vector<uint8_t> v4_rg(((size_t) nsb_full * 105 + (size_t) W_tail) * 256);
        glw4::pack_v4_rg_host(raw.data(), N, row_bytes, 105, nsb_full, W_tail, v4_rg.data());

        std::vector<float> x((size_t) nt * K);
        for (float & v : x) v = rng.gauss() * 1.5f;
        std::vector<uint32_t> ylg((size_t) (K / 32) * gl_w4_ntl(nt) * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, nt, ylg.data());

        std::vector<float> got, ref;
        for (int r = 0; r < N; ++r) {
            std::vector<float> w(K);
            for (int b = 0; b < nblk; ++b) dequant_q6k_ref(raw.data() + r * row_bytes + b * 210, w.data() + b * 256);
            float out[GLW4_NT] = {};
            glw4::w6_f16_row_host(v4_rg.data(), r, nsb_full, rem, ylg.data(), nt, 8, out);
            for (int t = 0; t < nt; ++t) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double) w[k] * (double) x[(size_t) t * K + k];
                got.push_back(out[t]);
                ref.push_back((float) s);
            }
            if (r == 0) for (int t = 0; t < nt; ++t) CHECK(out[t] == 0.0f, "Q6_K zero row exact zero");
        }
        const double nmse = compute_nmse(got, ref);
        CHECK(nmse < 1e-4, "Q6_K edge-case (rem=1, B=0/1/tail) NMSE < 1e-4");
    }

    // 3b. CRITICAL: K=256 (nsb_full=0, rem=1), K=6656 (even: nsb_full=13, rem=0), AND K=9984 (ODD 2-card ffn_down: nsb_full=19, rem=1, W_tail=53!)
    for (int K : {256, 512, 6656, 9984}) {
        const int nblk = K / 256, nsb_full = nblk / 2, rem = nblk & 1, W_tail = rem ? 53 : 0;
        const size_t row_bytes = (size_t) nblk * 210;
        const int N = 64;
        std::vector<uint8_t> raw((size_t) N * row_bytes);
        for (int r = 0; r < N; ++r)
            for (int b = 0; b < nblk; ++b) make_q6k_block(rng, raw.data() + r * row_bytes + b * 210);
        std::vector<uint8_t> v4_rg(((size_t) nsb_full * 105 + (size_t) W_tail) * 256);
        glw4::pack_v4_rg_host(raw.data(), N, row_bytes, 105, nsb_full, W_tail, v4_rg.data());

        const int nt = (K == 9984) ? 16 : 11;
        std::vector<float> x((size_t) nt * K);
        for (float & v : x) v = rng.gauss();
        std::vector<uint32_t> ylg((size_t) (K / 32) * gl_w4_ntl(nt) * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, nt, ylg.data());
        std::vector<uint32_t> ylg1((size_t) (K / 32) * 1 * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, 1, ylg1.data());

        for (int W_TOT : {4, 8}) {
            std::vector<float> got, ref;
            bool col0_bitexact = true;
            for (int lane : {0, 2, 19, 31, 63}) {
                std::vector<float> w(K);
                for (int b = 0; b < nblk; ++b) dequant_q6k_ref(raw.data() + lane * row_bytes + b * 210, w.data() + b * 256);
                float out_w[GLW4_NT] = {}, out_1[GLW4_NT] = {};
                glw4::w6_f16_row_host(v4_rg.data(), lane, nsb_full, rem, ylg.data(), nt, W_TOT, out_w);
                glw4::w6_f16_row_host(v4_rg.data(), lane, nsb_full, rem, ylg1.data(), 1, W_TOT, out_1);
                if (std::memcmp(&out_w[0], &out_1[0], 4) != 0) col0_bitexact = false;
                for (int t = 0; t < nt; ++t) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += (double) w[k] * (double) x[(size_t) t * K + k];
                    got.push_back(out_w[t]);
                    ref.push_back((float) s);
                }
            }
            const double nmse = compute_nmse(got, ref);
            CHECK(nmse < 1e-4, K == 9984 ? "Q6_K ODD K=9984 (rem=1, W_tail=53) NMSE < 1e-4" : "Q6_K K NMSE < 1e-4");
            CHECK(col0_bitexact, "Q6_K decode(nt=1) == verify(nt) bit-exact");
        }
    }
}

// ------------------------------------------------------------------ 4. Q8_0 packed-FP16 (0x4800 - 9.0h exact trick) emulation
static void test_q8_0_emulation() {
    // 4a. Exhaustively verify 0x4800 - 9.0h is BIT-EXACT for all 256 int8 values (-128 .. +127)!
    bool all_256_exact = true;
    for (int q = -128; q <= 127; ++q) {
        const uint8_t u = (uint8_t) (int8_t) q;
        const uint32_t qs4[4] = {(uint32_t) u | ((uint32_t) u << 8) | ((uint32_t) u << 16) | ((uint32_t) u << 24), 0, 0, 0};
        uint32_t wq[8];
        glw4::dequant_q8_half_f16_host(qs4, wq);
        const float lo = glw4::f16_to_f32((uint16_t) (wq[0] & 0xFFFFu));
        const float hi = glw4::f16_to_f32((uint16_t) (wq[0] >> 16));
        const float expected = (float) q / 128.0f;
        if (lo != expected || hi != expected) all_256_exact = false;
    }
    CHECK(all_256_exact, "Q8_0 0x4800 - 9.0h unpack is BIT-EXACT for all 256 int8 values [-128..127]");

    Rng rng;
    // 4b. Edge cases: subnormal scale d=1e-5 (zero underflow!), large x=50 (zero overflow!), qs=-128/+127
    {
        const int K = 512, nsb = K / 64, nb = K / 32, N = 6, nt = 4;
        const size_t row_bytes = (size_t) nb * 34;
        std::vector<uint8_t> raw((size_t) N * row_bytes, 0);
        // Row 1: tiny subnormal d = 1e-5, alternating -128 / +127
        for (int b = 0; b < nb; ++b) {
            uint8_t * p = raw.data() + 1 * row_bytes + b * 34;
            const uint16_t dh = glw4::f32_to_f16_rn(1e-5f);
            std::memcpy(p, &dh, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) ((i & 1) ? 127 : -128);
        }
        // Row 2: large d = 0.05, qs = +127
        for (int b = 0; b < nb; ++b) {
            uint8_t * p = raw.data() + 2 * row_bytes + b * 34;
            const uint16_t dh = glw4::f32_to_f16_rn(0.05f);
            std::memcpy(p, &dh, 2);
            std::memset(p + 2, 127, 32);
        }
        for (int r = 3; r < N; ++r)
            for (int b = 0; b < nb; ++b) make_q8_0_block(rng, raw.data() + r * row_bytes + b * 34);

        std::vector<uint8_t> v4_rg((size_t) nsb * 17 * 256);
        glw4::pack_v4_rg_host(raw.data(), N, row_bytes, 17, nsb, 0, v4_rg.data());

        std::vector<float> x((size_t) nt * K);
        for (float & v : x) v = rng.gauss() * 50.0f;   // large activations!
        std::vector<uint32_t> ylg((size_t) (K / 32) * gl_w4_ntl(nt) * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, nt, ylg.data());

        std::vector<float> got, ref;
        bool all_finite = true;
        for (int r = 0; r < N; ++r) {
            std::vector<float> w(K);
            for (int b = 0; b < nb; ++b) dequant_q8_0_ref(raw.data() + r * row_bytes + b * 34, w.data() + b * 32);
            float out[GLW4_NT] = {};
            glw4::w8_f16_row_host(v4_rg.data(), r, nsb, ylg.data(), nt, 8, out);
            for (int t = 0; t < nt; ++t) {
                if (!std::isfinite(out[t])) all_finite = false;
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double) w[k] * (double) x[(size_t) t * K + k];
                got.push_back(out[t]);
                ref.push_back((float) s);
            }
            if (r == 0) for (int t = 0; t < nt; ++t) CHECK(out[t] == 0.0f, "Q8_0 zero row exact zero");
        }
        CHECK(all_finite, "Q8_0 large-activation & subnormal-scale outputs all finite");
        CHECK(compute_nmse(got, ref) < 1e-4, "Q8_0 edge-case NMSE < 1e-4");
    }

    // 4c. Glimmer dimensions K in {64, 2048, 6656, 9984}
    for (int K : {64, 2048, 6656, 9984}) {
        const int nsb = K / 64, nb = K / 32;
        const size_t row_bytes = (size_t) nb * 34;
        const int N = 64, nt = (K == 9984) ? 16 : 9;
        std::vector<uint8_t> raw((size_t) N * row_bytes);
        for (int r = 0; r < N; ++r)
            for (int b = 0; b < nb; ++b) make_q8_0_block(rng, raw.data() + r * row_bytes + b * 34);
        std::vector<uint8_t> v4_rg((size_t) nsb * 17 * 256);
        glw4::pack_v4_rg_host(raw.data(), N, row_bytes, 17, nsb, 0, v4_rg.data());

        std::vector<float> x((size_t) nt * K);
        for (float & v : x) v = rng.gauss();
        std::vector<uint32_t> ylg((size_t) (K / 32) * gl_w4_ntl(nt) * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, nt, ylg.data());
        std::vector<uint32_t> ylg1((size_t) (K / 32) * 1 * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, 1, ylg1.data());

        std::vector<float> got, ref;
        bool col0_bitexact = true;
        for (int lane : {0, 7, 31, 63}) {
            std::vector<float> w(K);
            for (int b = 0; b < nb; ++b) dequant_q8_0_ref(raw.data() + lane * row_bytes + b * 34, w.data() + b * 32);
            float out_w[GLW4_NT] = {}, out_1[GLW4_NT] = {};
            glw4::w8_f16_row_host(v4_rg.data(), lane, nsb, ylg.data(), nt, 8, out_w);
            glw4::w8_f16_row_host(v4_rg.data(), lane, nsb, ylg1.data(), 1, 8, out_1);
            if (std::memcmp(&out_w[0], &out_1[0], 4) != 0) col0_bitexact = false;
            for (int t = 0; t < nt; ++t) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double) w[k] * (double) x[(size_t) t * K + k];
                got.push_back(out_w[t]);
                ref.push_back((float) s);
            }
        }
        CHECK(compute_nmse(got, ref) < 1e-4, "Q8_0 random K NMSE < 1e-4");
        CHECK(col0_bitexact, "Q8_0 decode(nt=1) == verify(nt) bit-exact");
    }
}

// ------------------------------------------------------------------ 5. Fused gate+up+SwiGLU -> half2 w4y parity (Q5_K, Q6_K odd, Q8_0)
static void test_fused_glu_parity() {
    Rng rng;
    const int N = 64;   // 1 row group (multiple of 32 for store_lane_h -> ylg_out)
    const int nt = 7;   // odd width (tests zero-padding of column 7 in ntl=8!)
    const int ntl = gl_w4_ntl(nt);

    auto run_glu_case = [&](int type, int K, const char * label) {
        std::vector<float> x((size_t) nt * K);
        for (float & v : x) v = rng.gauss() * 0.8f;
        std::vector<uint32_t> ylg_in((size_t) (K / 32) * ntl * GLW4_REC_H);
        glw4::pack_f32_to_w4y_h_host(x.data(), K, nt, ylg_in.data());

        std::vector<float> g_got((size_t) nt * N), u_got((size_t) nt * N);
        std::vector<float> g_ref((size_t) nt * N), u_ref((size_t) nt * N);

        if (type == GLW4_TYPE_Q5_K) {
            const int nsb = K / 256;
            const size_t rb = (size_t) nsb * 176;
            std::vector<uint8_t> rg_raw((size_t) N * rb), ru_raw((size_t) N * rb);
            for (int r = 0; r < N; ++r)
                for (int b = 0; b < nsb; ++b) {
                    make_q5k_block(rng, rg_raw.data() + r * rb + b * 176);
                    make_q5k_block(rng, ru_raw.data() + r * rb + b * 176);
                }
            std::vector<uint8_t> vg((size_t) nsb * 44 * 256), vu((size_t) nsb * 44 * 256);
            glw4::pack_v4_rg_host(rg_raw.data(), N, rb, 44, nsb, 0, vg.data());
            glw4::pack_v4_rg_host(ru_raw.data(), N, rb, 44, nsb, 0, vu.data());
            for (int r = 0; r < N; ++r) {
                float og[GLW4_NT] = {}, ou[GLW4_NT] = {};
                glw4::w5_f16_row_host(vg.data(), r, nsb, ylg_in.data(), nt, 8, og);
                glw4::w5_f16_row_host(vu.data(), r, nsb, ylg_in.data(), nt, 8, ou);
                std::vector<float> wg(K), wu(K);
                for (int b = 0; b < nsb; ++b) {
                    dequant_q5k_ref(rg_raw.data() + r * rb + b * 176, wg.data() + b * 256);
                    dequant_q5k_ref(ru_raw.data() + r * rb + b * 176, wu.data() + b * 256);
                }
                for (int t = 0; t < nt; ++t) {
                    g_got[(size_t) t * N + r] = og[t];
                    u_got[(size_t) t * N + r] = ou[t];
                    double sg = 0.0, su = 0.0;
                    for (int k = 0; k < K; ++k) {
                        sg += (double) wg[k] * (double) x[(size_t) t * K + k];
                        su += (double) wu[k] * (double) x[(size_t) t * K + k];
                    }
                    g_ref[(size_t) t * N + r] = (float) sg;
                    u_ref[(size_t) t * N + r] = (float) su;
                }
            }
        } else if (type == GLW4_TYPE_Q6_K) {
            const int nblk = K / 256, nsb_full = nblk / 2, rem = nblk & 1, W_tail = rem ? 53 : 0;
            const size_t rb = (size_t) nblk * 210;
            std::vector<uint8_t> rg_raw((size_t) N * rb), ru_raw((size_t) N * rb);
            for (int r = 0; r < N; ++r)
                for (int b = 0; b < nblk; ++b) {
                    make_q6k_block(rng, rg_raw.data() + r * rb + b * 210);
                    make_q6k_block(rng, ru_raw.data() + r * rb + b * 210);
                }
            std::vector<uint8_t> vg(((size_t) nsb_full * 105 + (size_t) W_tail) * 256);
            std::vector<uint8_t> vu(vg.size());
            glw4::pack_v4_rg_host(rg_raw.data(), N, rb, 105, nsb_full, W_tail, vg.data());
            glw4::pack_v4_rg_host(ru_raw.data(), N, rb, 105, nsb_full, W_tail, vu.data());
            for (int r = 0; r < N; ++r) {
                float og[GLW4_NT] = {}, ou[GLW4_NT] = {};
                glw4::w6_f16_row_host(vg.data(), r, nsb_full, rem, ylg_in.data(), nt, 8, og);
                glw4::w6_f16_row_host(vu.data(), r, nsb_full, rem, ylg_in.data(), nt, 8, ou);
                std::vector<float> wg(K), wu(K);
                for (int b = 0; b < nblk; ++b) {
                    dequant_q6k_ref(rg_raw.data() + r * rb + b * 210, wg.data() + b * 256);
                    dequant_q6k_ref(ru_raw.data() + r * rb + b * 210, wu.data() + b * 256);
                }
                for (int t = 0; t < nt; ++t) {
                    g_got[(size_t) t * N + r] = og[t];
                    u_got[(size_t) t * N + r] = ou[t];
                    double sg = 0.0, su = 0.0;
                    for (int k = 0; k < K; ++k) {
                        sg += (double) wg[k] * (double) x[(size_t) t * K + k];
                        su += (double) wu[k] * (double) x[(size_t) t * K + k];
                    }
                    g_ref[(size_t) t * N + r] = (float) sg;
                    u_ref[(size_t) t * N + r] = (float) su;
                }
            }
        } else {
            const int nsb = K / 64, nb = K / 32;
            const size_t rb = (size_t) nb * 34;
            std::vector<uint8_t> rg_raw((size_t) N * rb), ru_raw((size_t) N * rb);
            for (int r = 0; r < N; ++r)
                for (int b = 0; b < nb; ++b) {
                    make_q8_0_block(rng, rg_raw.data() + r * rb + b * 34);
                    make_q8_0_block(rng, ru_raw.data() + r * rb + b * 34);
                }
            std::vector<uint8_t> vg((size_t) nsb * 17 * 256), vu((size_t) nsb * 17 * 256);
            glw4::pack_v4_rg_host(rg_raw.data(), N, rb, 17, nsb, 0, vg.data());
            glw4::pack_v4_rg_host(ru_raw.data(), N, rb, 17, nsb, 0, vu.data());
            for (int r = 0; r < N; ++r) {
                float og[GLW4_NT] = {}, ou[GLW4_NT] = {};
                glw4::w8_f16_row_host(vg.data(), r, nsb, ylg_in.data(), nt, 8, og);
                glw4::w8_f16_row_host(vu.data(), r, nsb, ylg_in.data(), nt, 8, ou);
                std::vector<float> wg(K), wu(K);
                for (int b = 0; b < nb; ++b) {
                    dequant_q8_0_ref(rg_raw.data() + r * rb + b * 34, wg.data() + b * 32);
                    dequant_q8_0_ref(ru_raw.data() + r * rb + b * 34, wu.data() + b * 32);
                }
                for (int t = 0; t < nt; ++t) {
                    g_got[(size_t) t * N + r] = og[t];
                    u_got[(size_t) t * N + r] = ou[t];
                    double sg = 0.0, su = 0.0;
                    for (int k = 0; k < K; ++k) {
                        sg += (double) wg[k] * (double) x[(size_t) t * K + k];
                        su += (double) wu[k] * (double) x[(size_t) t * K + k];
                    }
                    g_ref[(size_t) t * N + r] = (float) sg;
                    u_ref[(size_t) t * N + r] = (float) su;
                }
            }
        }

        // Pack fused SwiGLU -> ylg_out (half2 records)
        std::vector<uint32_t> ylg_out((size_t) (N / 32) * ntl * GLW4_REC_H, 0xDEADBEEFu);
        glw4::pack_glu_to_w4y_h_host(g_got.data(), u_got.data(), N, nt, ylg_out.data());

        // Verify odd padded column (t = 7) is exact zero
        bool pad_zero = true;
        for (int b = 0; b < N / 32; ++b)
            for (int w = 0; w < GLW4_REC_H; ++w)
                if (ylg_out[(size_t) (b * ntl + nt) * GLW4_REC_H + w] != 0u) pad_zero = false;
        CHECK(pad_zero, "fused GLU ylg_out padded odd column zeroed");

        // Unpack ylg_out back to fp32 and compare against exact FP32 reference silu(g_ref)*u_ref
        std::vector<float> glu_got((size_t) nt * N), glu_ref((size_t) nt * N);
        for (int t = 0; t < nt; ++t) {
            for (int b = 0; b < N / 32; ++b) {
                const uint32_t * rec = ylg_out.data() + (size_t) (b * ntl + t) * GLW4_REC_H;
                for (int c = 0; c < 8; ++c) {
                    const int base = b * 32 + 4 * c;
                    glu_got[(size_t) t * N + base + 0] = glw4::f16_to_f32((uint16_t) (rec[2 * c] & 0xFFFFu));
                    glu_got[(size_t) t * N + base + 2] = glw4::f16_to_f32((uint16_t) (rec[2 * c] >> 16));
                    glu_got[(size_t) t * N + base + 1] = glw4::f16_to_f32((uint16_t) (rec[2 * c + 1] & 0xFFFFu));
                    glu_got[(size_t) t * N + base + 3] = glw4::f16_to_f32((uint16_t) (rec[2 * c + 1] >> 16));
                }
            }
            for (int r = 0; r < N; ++r) {
                const float gr = g_ref[(size_t) t * N + r], ur = u_ref[(size_t) t * N + r];
                glu_ref[(size_t) t * N + r] = (gr / (1.0f + std::exp(-gr))) * ur;
            }
        }
        CHECK(compute_nmse(glu_got, glu_ref) < 1e-4, label);

        // Feed ylg_out directly into a downstream Q8_0 ffn_down projection (K_down = N = 64) with zero conversion!
        const size_t rb_dn = (size_t) (N / 32) * 34;
        std::vector<uint8_t> dn_raw((size_t) 4 * rb_dn);
        for (int r = 0; r < 4; ++r)
            for (int b = 0; b < N / 32; ++b) make_q8_0_block(rng, dn_raw.data() + r * rb_dn + b * 34);
        std::vector<uint8_t> v_dn((size_t) (N / 64) * 17 * 256);
        glw4::pack_v4_rg_host(dn_raw.data(), 4, rb_dn, 17, N / 64, 0, v_dn.data());
        std::vector<float> dn_got, dn_ref;
        for (int r = 0; r < 4; ++r) {
            float od[GLW4_NT] = {};
            glw4::w8_f16_row_host(v_dn.data(), r, N / 64, ylg_out.data(), nt, 4, od);
            std::vector<float> wd(N);
            for (int b = 0; b < N / 32; ++b) dequant_q8_0_ref(dn_raw.data() + r * rb_dn + b * 34, wd.data() + b * 32);
            for (int t = 0; t < nt; ++t) {
                double s = 0.0;
                for (int k = 0; k < N; ++k) s += (double) wd[k] * (double) glu_ref[(size_t) t * N + k];
                dn_got.push_back(od[t]);
                dn_ref.push_back((float) s);
            }
        }
        CHECK(compute_nmse(dn_got, dn_ref) < 1e-4, "fused GLU -> downstream w4y_direct ffn_down NMSE < 1e-4");
    };

    run_glu_case(GLW4_TYPE_Q5_K, 1024, "Q5_K fused SwiGLU -> ylg_out NMSE < 1e-4");
    run_glu_case(GLW4_TYPE_Q6_K, 768,  "Q6_K (odd rem=1) fused SwiGLU -> ylg_out NMSE < 1e-4");
    run_glu_case(GLW4_TYPE_Q8_0, 1024, "Q8_0 fused SwiGLU -> ylg_out NMSE < 1e-4");
}

// ------------------------------------------------------------------ 6. Mixed-type multi-job grouping (shared GLW4_REC_H ylg)
static void test_mixed_type_grouping() {
    // 6a. Grouping algorithm invariants
    {
        const int t_hom[4] = {GLW4_TYPE_Q4_K, GLW4_TYPE_Q4_K, GLW4_TYPE_Q4_K, GLW4_TYPE_Q4_K};
        GlW4TypeGroup gr[GLW4_JOBS];
        const int ng = gl_w4_group_by_type(t_hom, 4, gr);
        CHECK(ng == 1 && gr[0].type == GLW4_TYPE_Q4_K && gr[0].count == 4, "homogeneous 4x Q4_K -> 1 group");
    }
    {
        // UD-Q6_K_XL attention QKVG: attn_q=Q6_K, attn_k=Q8_0, attn_v=Q8_0, attn_gate=Q6_K
        const int t_xl[4] = {GLW4_TYPE_Q6_K, GLW4_TYPE_Q8_0, GLW4_TYPE_Q8_0, GLW4_TYPE_Q6_K};
        GlW4TypeGroup gr[GLW4_JOBS];
        const int ng = gl_w4_group_by_type(t_xl, 4, gr);
        CHECK(ng == 2, "Q6_K + 2xQ8_0 + Q6_K -> 2 groups");
        CHECK(gr[0].type == GLW4_TYPE_Q6_K && gr[0].count == 2 && gr[0].idx[0] == 0 && gr[0].idx[1] == 3, "group 0 = Q6_K {0, 3}");
        CHECK(gr[1].type == GLW4_TYPE_Q8_0 && gr[1].count == 2 && gr[1].idx[0] == 1 && gr[1].idx[1] == 2, "group 1 = Q8_0 {1, 2}");
    }
    {
        // All 4 quant types in one gl_w4_mv_y call: {Q6_K, Q8_0, Q4_K, Q5_K}
        const int t_all[4] = {GLW4_TYPE_Q6_K, GLW4_TYPE_Q8_0, GLW4_TYPE_Q4_K, GLW4_TYPE_Q5_K};
        GlW4TypeGroup gr[GLW4_JOBS];
        const int ng = gl_w4_group_by_type(t_all, 4, gr);
        CHECK(ng == 4 && gr[0].idx[0] == 0 && gr[1].idx[0] == 1 && gr[2].idx[0] == 2 && gr[3].idx[0] == 3,
              "4 distinct types -> 4 single-type groups preserving order");
    }

    // 6b. End-to-end shared-ylg mixed-type matvec: Q4_K + Q5_K + Q6_K (odd rem=1!) + Q8_0 all reading ONE ylg!
    Rng rng;
    const int K = 768;   // 3 * 256 -> odd for Q6_K (nsb_full=1, rem=1, W_tail=53), exact for Q4_K/Q5_K/Q8_0!
    const int nt = 6;
    std::vector<float> x((size_t) nt * K);
    for (float & v : x) v = rng.gauss();
    std::vector<uint32_t> ylg((size_t) (K / 32) * gl_w4_ntl(nt) * GLW4_REC_H);
    glw4::pack_f32_to_w4y_h_host(x.data(), K, nt, ylg.data());

    // Build 1 row of each quant type
    std::vector<uint8_t> r4((size_t) (K / 256) * 144), r5((size_t) (K / 256) * 176),
                         r6((size_t) (K / 256) * 210), r8((size_t) (K / 32) * 34);
    for (int b = 0; b < K / 256; ++b) {
        make_q4k_block(rng, r4.data() + b * 144);
        make_q5k_block(rng, r5.data() + b * 176);
        make_q6k_block(rng, r6.data() + b * 210);
    }
    for (int b = 0; b < K / 32; ++b) make_q8_0_block(rng, r8.data() + b * 34);

    std::vector<uint8_t> v5((size_t) (K / 256) * 44 * 256),
                         v6(((size_t) (K / 512) * 105 + 53) * 256),
                         v8((size_t) (K / 64) * 17 * 256);
    glw4::pack_v4_rg_host(r5.data(), 1, r5.size(), 44, K / 256, 0, v5.data());
    glw4::pack_v4_rg_host(r6.data(), 1, r6.size(), 105, K / 512, 53, v6.data());
    glw4::pack_v4_rg_host(r8.data(), 1, r8.size(), 17, K / 64, 0, v8.data());

    std::vector<uint32_t> q4_sbs((size_t) (K / 256) * 36);
    std::memcpy(q4_sbs.data(), r4.data(), r4.size());

    float o4[GLW4_NT] = {}, o5[GLW4_NT] = {}, o6[GLW4_NT] = {}, o8[GLW4_NT] = {};
    glw4::tile16_row_host(q4_sbs.data(), K / 256, ylg.data(), nt, 8, 1, o4);
    glw4::w5_f16_row_host(v5.data(), 0, K / 256, ylg.data(), nt, 8, o5);
    glw4::w6_f16_row_host(v6.data(), 0, K / 512, 1, ylg.data(), nt, 8, o6);
    glw4::w8_f16_row_host(v8.data(), 0, K / 64, ylg.data(), nt, 8, o8);

    std::vector<float> w4(K), w5(K), w6(K), w8(K);
    for (int b = 0; b < K / 256; ++b) {
        dequant_q4k_ref(r4.data() + b * 144, w4.data() + b * 256);
        dequant_q5k_ref(r5.data() + b * 176, w5.data() + b * 256);
        dequant_q6k_ref(r6.data() + b * 210, w6.data() + b * 256);
    }
    for (int b = 0; b < K / 32; ++b) dequant_q8_0_ref(r8.data() + b * 34, w8.data() + b * 32);

    auto check_row = [&](const float * o, const std::vector<float> & w, const char * msg) {
        std::vector<float> g(nt), rf(nt);
        for (int t = 0; t < nt; ++t) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double) w[k] * (double) x[(size_t) t * K + k];
            g[t] = o[t]; rf[t] = (float) s;
        }
        CHECK(compute_nmse(g, rf) < 1e-4, msg);
    };
    check_row(o4, w4, "shared-ylg mixed call: Q4_K NMSE < 1e-4");
    check_row(o5, w5, "shared-ylg mixed call: Q5_K NMSE < 1e-4");
    check_row(o6, w6, "shared-ylg mixed call: Q6_K (odd rem=1) NMSE < 1e-4");
    check_row(o8, w8, "shared-ylg mixed call: Q8_0 NMSE < 1e-4");
}

// ------------------------------------------------------------------ 7. Phase-aliased scratch non-overlap invariants
static void test_phase_alias_invariants() {
    struct Cfg { const char * name; size_t E, F, HQ, HK; };
    const Cfg cfgs[3] = {
        {"1-card Glimmer 30B", 6656, 19968, 4096, 256},
        {"2-card Glimmer 30B", 6656, 9984,  2048, 128},
        {"4-card Glimmer 30B", 6656, 4864,  1024, 128},
    };
    for (const Cfg & c : cfgs) {
        const size_t w4y_f = ((c.F + 255) / 256 + 8) * 8 * 16 * 20 * 4;
        for (size_t T : {256u, 512u, 1024u}) {
            for (bool pf16 : {false, true}) {
                for (bool nofuse : {false, true}) {
                    for (bool alias : {false, true}) {
                        const GlScratchLayout L = gl_plan_scratch_layout(T, c.E, c.F, c.HQ, c.HK, 24, w4y_f, pf16, nofuse, alias);
                        CHECK(gl_scratch_layout_valid(L), "scratch phase layout valid & 256B-aligned non-overlapping");
                        CHECK(L.total_bytes <= L.baseline_bytes, "aliased scratch <= baseline scratch");
                    }
                }
            }
        }
    }

    // Verify exact MiB savings on 1-card T=1024 & T=256
    const size_t w4y_f1 = ((19968 + 255) / 256 + 8) * 8 * 16 * 20 * 4;
    const GlScratchLayout s1024_nf = gl_plan_scratch_layout(1024, 6656, 19968, 4096, 256, 24, w4y_f1, true, true, true);
    const GlScratchLayout s1024_f  = gl_plan_scratch_layout(1024, 6656, 19968, 4096, 256, 24, w4y_f1, true, false, true);
    const double sav1024_nf = (double) (s1024_nf.baseline_bytes - s1024_nf.total_bytes) / 1048576.0;
    const double sav1024_f  = (double) (s1024_f.baseline_bytes - s1024_f.total_bytes) / 1048576.0;
    CHECK(sav1024_f > 100.0 && sav1024_f < 110.0, "1-card T=1024 fused scratch alias saves ~103.6 MiB");
    CHECK(sav1024_nf > 140.0 && sav1024_nf < 150.0, "1-card T=1024 nofuse scratch alias saves ~142.6 MiB");

    const GlScratchLayout s256_nf = gl_plan_scratch_layout(256, 6656, 19968, 4096, 256, 24, w4y_f1, true, true, true);
    const double sav256_nf = (double) (s256_nf.baseline_bytes - s256_nf.total_bytes) / 1048576.0;
    CHECK(sav256_nf > 35.0 && sav256_nf < 45.0, "1-card T=256 nofuse scratch alias saves ~35.7 MiB vs T=256 unaliased");
}

// ------------------------------------------------------------------ 8. 1x MI25 UD-Q4_K_XL (0 host layers!) & 2x MI25 Q8_0 VRAM planner
static void test_vram_budget_planners() {
    constexpr size_t MIB = (size_t) 1 << 20;

    // 8a. 1x MI25 UD-Q4_K_XL (16 GiB HBM2, ~15,800 MiB free at startup, ~14,220 MiB weights, 52 layers)
    {
        const size_t free_1x = 15800 * MIB;
        const size_t weights_1x = 14220 * MIB;
        const std::vector<size_t> ffn_b(52, 220 * MIB);   // ~220 MiB FFN/layer at UD-Q4_K_XL

        // Old baseline estimator (T=1024, 2 Gemm slots, fused 2*F*E, unaliased, phantom att_budget=256 MiB, eager blas 32 MiB, 512 MiB spare)
        GlVramBudgetInput old_in{};
        old_in.E = 6656; old_in.F = 19968; old_in.HQ = 4096; old_in.HK = 256;
        old_in.n_layer = 52; old_in.n_swa_layers = 39; old_in.n_swa = 2048;
        old_in.n_ctx = 4096; old_in.n_slots = 1; old_in.T = 1024; old_in.nmax = 24;
        old_in.v_loc = 202048; old_in.nchmax = 128; old_in.has_lm = true;
        old_in.swa_q8 = true; old_in.lowbit = true;
        old_in.gkv_k_row_bytes = 2 * 72; old_in.gkv_v_row_bytes = 2 * 72;   // rotor4: 72 B/head/tok each
        old_in.attn_fa_active = false; old_in.att_budget_fallback = 256 * MIB;
        old_in.all_pf_f16 = true; old_in.gemm_1slot = false; old_in.gemm_nofuse = false;
        old_in.scratch_alias = false; old_in.vram_tight = false;
        const GlVramBudget b_old = gl_estimate_vram_budget(old_in);
        const size_t old_non_w = b_old.total_non_weight + 256 * MIB;   // old glimmer.hip had 512 MiB hardcoded spare vs 256 MiB here
        const GlHostLayersPlan hp_old = gl_plan_host_layers(gl_parse_host_layers("auto"), free_1x, old_non_w, weights_1x, ffn_b);
        CHECK(hp_old.n_layers >= 2, "old baseline forced >= 2 host layers on 1x MI25 UD-Q4_K_XL");

        // New tight planner (G9_VRAM_TIGHT=1: FA2 active -> att_budget=0 & lazy blas=0, 1-slot, GEMM_NOFUSE, SCRATCH_ALIAS, auto-shrink T=256)
        GlVramBudgetInput new_in = old_in;
        new_in.n_ctx = 300000;
        new_in.attn_fa_active = true;
        new_in.gemm_1slot = true;
        new_in.gemm_nofuse = true;
        new_in.scratch_alias = true;
        new_in.vram_tight = true;
        const int auto_T = gl_auto_shrink_pchunk(1024, false, free_1x, weights_1x, new_in);
        CHECK(auto_T == 256, "1x MI25 tight auto-shrinks T_ 1024 -> 256 when G9_PCHUNK unset");
        CHECK(gl_auto_shrink_pchunk(1024, true, free_1x, weights_1x, new_in) == 1024, "explicit G9_PCHUNK never overridden");

        new_in.T = auto_T;
        new_in.include_global_kv = false;
        const GlVramBudget b_new_nogkv = gl_estimate_vram_budget(new_in);
        const GlVramBudget b_old_nogkv = [&] {
            GlVramBudgetInput t = old_in; t.include_global_kv = false; return gl_estimate_vram_budget(t);
        }();
        const double saved_1x_mib = (double) ((b_old_nogkv.total_non_weight + 256 * MIB) - b_new_nogkv.total_non_weight) / (double) MIB;
        CHECK(saved_1x_mib > 1230.0, "1x MI25 reclaims > 1,230 MiB vs baseline");

        // Check 0/52 host layers AND rotor4 context capacity on 1x MI25 UD-Q4_K_XL!
        const size_t avail_for_gkv = free_1x > (weights_1x + b_new_nogkv.total_non_weight)
                                     ? (free_1x - weights_1x - b_new_nogkv.total_non_weight) : 0;
        const size_t gkv_per_tok = 13 * (new_in.gkv_k_row_bytes + new_in.gkv_v_row_bytes);   // 3744 B/tok
        const size_t max_ctx_1x = avail_for_gkv / gkv_per_tok;
        CHECK(max_ctx_1x >= 280000, "1x MI25 UD-Q4_K_XL fits >= 280K rotor4 ctx with 0/52 host layers");

        new_in.include_global_kv = true;
        new_in.n_ctx = (int) std::min<size_t>(max_ctx_1x, 280000);
        const GlVramBudget b_new_fit = gl_estimate_vram_budget(new_in);
        const GlHostLayersPlan hp_new = gl_plan_host_layers(gl_parse_host_layers("auto"), free_1x, b_new_fit.total_non_weight, weights_1x, ffn_b);
        CHECK(hp_new.n_layers == 0, "1x MI25 UD-Q4_K_XL plans 0/52 host layers!");
        printf("  [1x MI25 UD-Q4_K_XL] reclaimed=%.1f MiB, non_gkv=%.1f MiB, max_rotor4_ctx=%zuK, host_layers=%d/52\n",
               saved_1x_mib, (double) b_new_nogkv.total_non_weight / (double) MIB, max_ctx_1x / 1000, hp_new.n_layers);
    }

    // 8b. 2x MI25 Q8_0 + DFlash-2 + G9_GL_VISION_LAZY=1 + rotor4 + SWA q8_0 + G9_GL_KV_PAGED=1
    {
        const size_t free_2x = 15800 * MIB;
        // 26.51B params * 34/32 / 2 cards = 13,432 MiB/card + ~350 MiB/card DFlash-2 split + 0 MiB lazy vision = 13,782 MiB/card
        const size_t weights_2x = 13782 * MIB;
        const std::vector<size_t> ffn_b(52, 204 * MIB);

        GlVramBudgetInput old2{};
        old2.E = 6656; old2.F = 9984; old2.HQ = 2048; old2.HK = 128;
        old2.n_layer = 52; old2.n_swa_layers = 39; old2.n_swa = 2048;
        old2.n_ctx = 710000; old2.n_slots = 1; old2.T = 1024; old2.nmax = 24;
        old2.v_loc = 101024; old2.nchmax = 256; old2.has_lm = true;
        old2.swa_q8 = true; old2.lowbit = true;
        old2.gkv_k_row_bytes = 72; old2.gkv_v_row_bytes = 72;   // 1 KV head/card, rotor4 = 144 B/layer/tok
        old2.include_global_kv = false;
        old2.attn_fa_active = false; old2.att_budget_fallback = 256 * MIB;
        old2.all_pf_f16 = true; old2.gemm_1slot = false; old2.gemm_nofuse = false;
        old2.scratch_alias = false; old2.vram_tight = false;
        const GlVramBudget b_old2 = gl_estimate_vram_budget(old2);

        GlVramBudgetInput new2 = old2;
        new2.T = 256;
        new2.attn_fa_active = true;
        new2.gemm_1slot = true;
        new2.gemm_nofuse = true;
        new2.gemm_transient = true;
        new2.scratch_alias = true;
        new2.vram_tight = true;
        const GlVramBudget b_new2 = gl_estimate_vram_budget(new2);

        const double saved_2x_mib = (double) ((b_old2.total_non_weight + 256 * MIB) - b_new2.total_non_weight) / (double) MIB;
        CHECK(saved_2x_mib > 770.0, "2x MI25 Q8_0 reclaims > 770 MiB/card vs baseline");

        // Account for 32 MiB/card tsplit P2P comm buffers + paged KV pool sizing
        const size_t tsplit_comm = 32 * MIB;
        const size_t avail_gkv_2x = free_2x > (weights_2x + b_new2.total_non_weight + tsplit_comm)
                                    ? (free_2x - weights_2x - b_new2.total_non_weight - tsplit_comm) : 0;
        const size_t bytes_per_page_2x = (size_t) GL_KV_PAGE_SIZE * 13 * (new2.gkv_k_row_bytes + new2.gkv_v_row_bytes);
        const size_t pages = gl_plan_kv_pages(gl_parse_kv_pages("auto"), 1048576, 1, bytes_per_page_2x, avail_gkv_2x, 0);
        const size_t ctx_2x = pages * (size_t) GL_KV_PAGE_SIZE;
        CHECK(ctx_2x >= 710000, "2x MI25 Q8_0 + DFlash-2 + lazy vision fits >= 710K rotor4 paged ctx 100% in VRAM");

        // Verify 0/52 host layers at 710K ctx
        GlVramBudgetInput fit2 = new2;
        fit2.include_global_kv = true;
        fit2.kv_paged = true;
        fit2.kv_pool_pages = 710000 / GL_KV_PAGE_SIZE;
        const GlVramBudget b_fit2 = gl_estimate_vram_budget(fit2);
        const GlHostLayersPlan hp2 = gl_plan_host_layers(gl_parse_host_layers("auto"), free_2x,
                                                         b_fit2.total_non_weight + tsplit_comm, weights_2x, ffn_b);
        CHECK(hp2.n_layers == 0, "2x MI25 Q8_0 plans 0/52 host layers at 710K ctx");
        printf("  [2x MI25 Q8_0] reclaimed=%.1f MiB/card, non_gkv=%.1f MiB/card, paged_rotor4_ctx=%zuK (%zu pages), host_layers=%d/52\n",
               saved_2x_mib, (double) (b_new2.total_non_weight + tsplit_comm) / (double) MIB, ctx_2x / 1000, pages, hp2.n_layers);
    }
}

int main() {
    printf("Running Wave 25 Track B: Muse Glimmer High-Quant gl_w4 & VRAM Budget Host Unit Tests...\n");
    test_env_and_layout_ok();
    test_q5_k_emulation();
    test_q6_k_emulation();
    test_q8_0_emulation();
    test_fused_glu_parity();
    test_mixed_type_grouping();
    test_phase_alias_invariants();
    test_vram_budget_planners();

    printf("Results: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
