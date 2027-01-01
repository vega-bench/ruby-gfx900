// Standalone host unit tests for Wave 24 Track E:
//   Muse Glimmer 1.5 True Register-Tiled W=9..16 Micro-GEMM (k_gl_w4_tile16 / k_gl_w4_tile16_glu)
//   + PEARL Overlapped Speculative DFlash-2 Drafting (PearlController + predict_pearl_continuation).
//
// Tests:
//   1. Env var parsing: G9_GL_W4_TILE16, G9_DFL_PEARL, G9_DFL_ASYNC_FEED, G9_DFL_PEARL_THRESH
//   2. LDS budget invariants (<= 16 KiB for all nt=9..16 and S in {4,8}, plain & fused GLU)
//   3. Exact Q4_K packed-FP16 half2 tiled matvec math vs FP32 reference (NMSE < 1e-4 across K=256..9984,
//      single-chunk & multi-chunk FLUSH_SB=4, W_TOT in {4, 8}, edge nt=9..16, R_BLK=4 remainder masking,
//      column independence, odd-nt padding zeroing)
//   4. Fused SwiGLU (silu(g)*u -> packed half2 ylg_out) exactness vs FP32 reference & unfused parity
//   5. PEARL state machine (PearlController): adaptive trigger gating, EMA hysteresis, miss-streak
//      exponential cooldown (2/4/8/16), hit reset, commit/ingest-hit/full-miss/discard invariants
//   6. predict_pearl_continuation on linear chains and branching GlTreeSpec (no child collision)
//   7. End-to-end 120-cycle speculative decode simulation: PEARL ON vs PEARL OFF bit-exact lossless (0 diffs)
//
// Build & run on macOS or Linux (no GPU / HIP required):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror tests/test_glimmer_tile_pearl.cpp -o /tmp/test_glimmer_tile_pearl && /tmp/test_glimmer_tile_pearl
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined tests/test_glimmer_tile_pearl.cpp -o /tmp/test_glimmer_tile_pearl_san && /tmp/test_glimmer_tile_pearl_san
#define G9_GL_W4_HEADER_ONLY
#define G9_GL_TREE_HEADER_ONLY
#include "../src/models/muse-glimmer/gl_w4.h"
#include "../src/models/muse-glimmer/dflash2.h"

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

// Deterministic xorshift64* + Box-Muller RNG for reproducible host tests.
struct Rng {
    uint64_t s = 0x517cc1b727220a95ull;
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

// Build a valid Q4_K superblock (36 dwords) with controlled realistic FP16 scales/mins & 4-bit nibbles.
static void make_q4k_superblock(Rng & rng, uint32_t r[36], float scale_mag = 0.015f) {
    const float d = scale_mag * (0.25f + 1.5f * rng.uniform01());
    const float dmin = scale_mag * (0.25f + 1.5f * rng.uniform01());
    r[0] = (uint32_t) glw4::f32_to_f16_rn(d) | ((uint32_t) glw4::f32_to_f16_rn(dmin) << 16);
    uint8_t sc[8], m[8];
    for (int sb = 0; sb < 8; ++sb) {
        sc[sb] = (uint8_t) (1 + (rng.next_u32() % 63));
        m[sb]  = (uint8_t) (1 + (rng.next_u32() % 63));
    }
    // Pack scales[12] per ggml Q4_K layout (inverse of glw4::scale_min)
    uint8_t sb_bytes[12] = {};
    for (int i = 0; i < 4; ++i) {
        sb_bytes[i]     = (uint8_t) ((sc[i] & 63) | ((sc[i + 4] >> 4) << 6));
        sb_bytes[i + 4] = (uint8_t) ((m[i]  & 63) | ((m[i + 4]  >> 4) << 6));
        sb_bytes[i + 8] = (uint8_t) ((sc[i + 4] & 0xF) | ((m[i + 4] & 0xF) << 4));
    }
    std::memcpy(&r[1], sb_bytes, 12);
    for (int i = 4; i < 36; ++i) r[i] = rng.next_u32();
}

// Exact FP64/FP32 Q4_K dequantization of one 256-weight superblock (ground truth reference).
static void dequant_q4k_ref_f32(const uint32_t r[36], float out[256]) {
    const float d = glw4::f16_to_f32((uint16_t) (r[0] & 0xFFFFu));
    const float dmin = glw4::f16_to_f32((uint16_t) (r[0] >> 16));
    const uint8_t * qs = (const uint8_t *) &r[4];
    for (int sb = 0; sb < 8; ++sb) {
        int sc = 0, mm = 0;
        glw4::scale_min(r, sb, sc, mm);
        const float dsc = d * (float) sc;
        const float dm  = dmin * (float) mm;
        const uint8_t * qsb = qs + (sb >> 1) * 32;
        const int shift = 4 * (sb & 1);
        for (int i = 0; i < 32; ++i) {
            const int nib = (qsb[i] >> shift) & 0xF;
            out[sb * 32 + i] = dsc * (float) nib - dm;
        }
    }
}

static double compute_nmse(const std::vector<float> & got, const std::vector<float> & ref) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = (double) got[i] - (double) ref[i];
        err2 += diff * diff;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    return ref2 > 0.0 ? err2 / ref2 : err2;
}

// ------------------------------------------------------------------ 1. Env var parsing & LDS budgets
static void test_env_and_lds_budgets() {
    // G9_GL_W4_TILE16 (default 0)
    CHECK(!gl_parse_w4_tile16(nullptr), "G9_GL_W4_TILE16 unset -> false");
    CHECK(!gl_parse_w4_tile16(""), "G9_GL_W4_TILE16 empty -> false");
    CHECK(!gl_parse_w4_tile16("0"), "G9_GL_W4_TILE16=0 -> false");
    CHECK(gl_parse_w4_tile16("1"), "G9_GL_W4_TILE16=1 -> true");
    CHECK(gl_parse_w4_tile16("2"), "G9_GL_W4_TILE16=2 -> true");

    // G9_DFL_PEARL (default 0)
    CHECK(!dfl2::PearlController::parse_enabled(nullptr), "G9_DFL_PEARL unset -> false");
    CHECK(!dfl2::PearlController::parse_enabled(""), "G9_DFL_PEARL empty -> false");
    CHECK(!dfl2::PearlController::parse_enabled("0"), "G9_DFL_PEARL=0 -> false");
    CHECK(dfl2::PearlController::parse_enabled("1"), "G9_DFL_PEARL=1 -> true");

    // G9_DFL_ASYNC_FEED
    CHECK(!dfl2::PearlController::parse_async_feed(nullptr, false), "G9_DFL_ASYNC_FEED unset & pearl off -> false");
    CHECK(dfl2::PearlController::parse_async_feed("1", false), "G9_DFL_ASYNC_FEED=1 & pearl off -> true");
    CHECK(dfl2::PearlController::parse_async_feed("0", true), "G9_DFL_ASYNC_FEED=0 & pearl on -> true (pearl includes async feed)");
    CHECK(dfl2::PearlController::parse_async_feed(nullptr, true), "G9_DFL_ASYNC_FEED unset & pearl on -> true");

    // G9_DFL_PEARL_THRESH (default 0.70, clamped [0.05, 1.0])
    CHECK(std::fabs(dfl2::PearlController::parse_thresh(nullptr) - 0.70f) < 1e-6f, "G9_DFL_PEARL_THRESH unset -> 0.70");
    CHECK(std::fabs(dfl2::PearlController::parse_thresh("") - 0.70f) < 1e-6f, "G9_DFL_PEARL_THRESH empty -> 0.70");
    CHECK(std::fabs(dfl2::PearlController::parse_thresh("0.85") - 0.85f) < 1e-6f, "G9_DFL_PEARL_THRESH=0.85 -> 0.85");
    CHECK(std::fabs(dfl2::PearlController::parse_thresh("0.01") - 0.05f) < 1e-6f, "G9_DFL_PEARL_THRESH=0.01 clamped to 0.05");
    CHECK(std::fabs(dfl2::PearlController::parse_thresh("-0.5") - 0.05f) < 1e-6f, "G9_DFL_PEARL_THRESH=-0.5 clamped to 0.05");
    CHECK(std::fabs(dfl2::PearlController::parse_thresh("2.5") - 1.00f) < 1e-6f, "G9_DFL_PEARL_THRESH=2.5 clamped to 1.0");
    CHECK(std::fabs(dfl2::PearlController::parse_thresh("notanumber") - 0.70f) < 1e-6f, "G9_DFL_PEARL_THRESH garbage -> 0.70");
    CHECK(std::fabs(dfl2::PearlController::parse_thresh("nan") - 0.70f) < 1e-6f, "G9_DFL_PEARL_THRESH nan -> 0.70");
    CHECK(std::fabs(dfl2::PearlController::parse_thresh("inf") - 0.70f) < 1e-6f, "G9_DFL_PEARL_THRESH inf -> 0.70");
    CHECK(std::fabs(dfl2::PearlController::parse_thresh("0.75x") - 0.70f) < 1e-6f, "G9_DFL_PEARL_THRESH trailing junk -> 0.70");

    // LDS budgets: <= 16 KiB across ALL nt=9..16 and S in {4, 8} (plain & GLU)
    for (int nt = GLW4_TILE16_MIN_NT; nt <= GLW4_NT; ++nt) {
        CHECK(gl_w4_tile16_lds_bytes(nt, 4) <= 8192, "tile16 S=4 LDS <= 8 KiB");
        CHECK(gl_w4_tile16_lds_bytes(nt, 8) <= 12288, "tile16 S=8 LDS <= 12 KiB");
        CHECK(gl_w4_tile16_glu_lds_bytes(nt, 4) <= 12288, "tile16_glu S=4 LDS <= 12 KiB");
        CHECK(gl_w4_tile16_glu_lds_bytes(nt, 8) <= 16384, "tile16_glu S=8 LDS <= 16 KiB");
    }
}

// ------------------------------------------------------------------ 2. Q4_K half-subblock dequant & tile16 matvec accuracy
static void test_tile16_q4k_matvec() {
    Rng rng;

    // 2a. Verify half-subblock dequantization exact element mapping against FP32 dequant
    {
        uint32_t sb_raw[36];
        make_q4k_superblock(rng, sb_raw, 0.0008f);   // realistic Q4_K d (~0.0008 * 63 * 15 ~ 0.75 weight range)
        float w_ref[256];
        dequant_q4k_ref_f32(sb_raw, w_ref);
        double max_abs = 0.0;
        for (int sb = 0; sb < 8; ++sb) {
            for (int h = 0; h < 2; ++h) {
                uint32_t wq[8];
                glw4::dequant_half_f16_host(sb_raw, sb, h, wq);
                for (int c = 0; c < 4; ++c) {
                    const int base = sb * 32 + h * 16 + 4 * c;
                    const float w0 = glw4::f16_to_f32((uint16_t) (wq[2 * c] & 0xFFFFu));
                    const float w2 = glw4::f16_to_f32((uint16_t) (wq[2 * c] >> 16));
                    const float w1 = glw4::f16_to_f32((uint16_t) (wq[2 * c + 1] & 0xFFFFu));
                    const float w3 = glw4::f16_to_f32((uint16_t) (wq[2 * c + 1] >> 16));
                    max_abs = std::max(max_abs, (double) std::fabs(w0 - w_ref[base + 0]));
                    max_abs = std::max(max_abs, (double) std::fabs(w1 - w_ref[base + 1]));
                    max_abs = std::max(max_abs, (double) std::fabs(w2 - w_ref[base + 2]));
                    max_abs = std::max(max_abs, (double) std::fabs(w3 - w_ref[base + 3]));
                }
            }
        }
        CHECK(max_abs < 2e-3, "half-subblock Q4_K fp16 dequant matches FP32 reference within fp16 precision");
    }

    // 2b. Test all wide-verify widths nt = 9..16 across multiple K sizes (1-chunk and multi-chunk FLUSH_SB=4)
    //     and both W_TOT = 4 (S=4, PARTS=1) and W_TOT = 8 (S=4, PARTS=2 / S=8, PARTS=1).
    const int k_list[] = {256, 2048, 6656, 9984};
    for (int K : k_list) {
        const int nsb = K / 256;
        const int N = 16;   // 16 output rows per K
        std::vector<uint32_t> W_q4((size_t) N * nsb * 36);
        std::vector<float> W_ref((size_t) N * K);
        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < nsb; ++j) {
                uint32_t * sb = &W_q4[((size_t) r * nsb + j) * 36];
                make_q4k_superblock(rng, sb, 0.0004f);
                dequant_q4k_ref_f32(sb, &W_ref[(size_t) r * K + (size_t) j * 256]);
            }
        }
        // RMS-normed activation columns x[16][K]
        std::vector<float> X((size_t) GLW4_NT * K);
        for (int t = 0; t < GLW4_NT; ++t) {
            for (int k = 0; k < K; ++k) X[(size_t) t * K + k] = rng.gauss();
        }
        // Reference FP32 matmul for all 16 columns
        std::vector<float> Y_ref_all((size_t) GLW4_NT * N, 0.0f);
        for (int t = 0; t < GLW4_NT; ++t) {
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double) W_ref[(size_t) r * K + k] * (double) X[(size_t) t * K + k];
                Y_ref_all[(size_t) t * N + r] = (float) acc;
            }
        }

        // Capture column 0..8 outputs at nt=16 to verify column independence across every nt = 9..16
        std::vector<float> Y_nt16_w8((size_t) GLW4_NT * N, 0.0f);
        for (int nt = GLW4_NT; nt >= GLW4_TILE16_MIN_NT; --nt) {
            const int ntl = gl_w4_ntl(nt);
            std::vector<uint32_t> ylg((size_t) (nsb + 8) * 8 * ntl * GLW4_REC_H, 0u);
            glw4::pack_f32_to_w4y_h_host(X.data(), K, nt, ylg.data());

            // Verify odd-nt padding column is strictly zeroed in ylg
            if (ntl > nt) {
                bool pad_zero = true;
                for (int b = 0; b < nsb * 8; ++b) {
                    const uint32_t * pad = &ylg[(size_t) (b * ntl + nt) * GLW4_REC_H];
                    for (int w = 0; w < GLW4_REC_H; ++w) if (pad[w] != 0u) pad_zero = false;
                }
                CHECK(pad_zero, "odd nt padding column in ylg is strictly zero");
            }

            for (int W_TOT : {4, 8}) {
                std::vector<float> Y_got((size_t) nt * N, 0.0f);
                std::vector<float> Y_ref((size_t) nt * N, 0.0f);
                for (int r = 0; r < N; ++r) {
                    float row_out[GLW4_NT] = {};
                    glw4::tile16_row_host(&W_q4[(size_t) r * nsb * 36], nsb, ylg.data(), nt, W_TOT, GLW4_TILE16_FLUSH_SB, row_out);
                    for (int t = 0; t < nt; ++t) {
                        Y_got[(size_t) t * N + r] = row_out[t];
                        Y_ref[(size_t) t * N + r] = Y_ref_all[(size_t) t * N + r];
                    }
                }
                const double nmse = compute_nmse(Y_got, Y_ref);
                if (nmse >= 1e-4) {
                    fprintf(stderr, "  DEBUG K=%d nt=%d W_TOT=%d nmse=%.3e\n", K, nt, W_TOT, nmse);
                }
                CHECK(nmse < 1e-4, "tile16 Q4_K half2 matvec NMSE < 1e-4 vs FP32 reference");

                if (W_TOT == 8) {
                    if (nt == GLW4_NT) {
                        Y_nt16_w8 = Y_got;
                    } else {
                        // Column independence: column t at width nt must be bit-identical to column t at width 16!
                        bool col_exact = true;
                        for (int t = 0; t < nt; ++t)
                            for (int r = 0; r < N; ++r)
                                if (Y_got[(size_t) t * N + r] != Y_nt16_w8[(size_t) t * N + r]) col_exact = false;
                        CHECK(col_exact, "tile16 column t is bit-identical across all nt=9..16 (M_TILE/R_BLK masking exact)");
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------ 3. Fused gate+up+SwiGLU -> half2 ylg_out parity
static void test_tile16_glu_parity() {
    Rng rng;
    const int K = 6656;   // Muse Glimmer 1.5 hidden dim (nsb = 26 -> 2 chunks at S=4, 1 chunk at S=8!)
    const int nsb = K / 256;
    const int N = 64;     // 1 row group = 64 rows (2 blocks of 32 for store_lane_h)

    std::vector<uint32_t> Wg_q4((size_t) N * nsb * 36), Wu_q4((size_t) N * nsb * 36);
    std::vector<float> Wg_ref((size_t) N * K), Wu_ref((size_t) N * K);
    for (int r = 0; r < N; ++r) {
        for (int j = 0; j < nsb; ++j) {
            uint32_t * sg = &Wg_q4[((size_t) r * nsb + j) * 36];
            uint32_t * su = &Wu_q4[((size_t) r * nsb + j) * 36];
            make_q4k_superblock(rng, sg, 0.0003f);   // realistic LLM Q4_K weight std ~1/sqrt(K)
            make_q4k_superblock(rng, su, 0.0003f);
            dequant_q4k_ref_f32(sg, &Wg_ref[(size_t) r * K + (size_t) j * 256]);
            dequant_q4k_ref_f32(su, &Wu_ref[(size_t) r * K + (size_t) j * 256]);
        }
    }
    std::vector<float> X((size_t) GLW4_NT * K);
    for (float & v : X) v = rng.gauss();

    for (int nt : {9, 10, 12, 13, 15, 16}) {
        const int ntl = gl_w4_ntl(nt);
        std::vector<uint32_t> ylg_in((size_t) (nsb + 8) * 8 * ntl * GLW4_REC_H, 0u);
        glw4::pack_f32_to_w4y_h_host(X.data(), K, nt, ylg_in.data());

        // Reference FP32 SwiGLU
        std::vector<float> glu_ref((size_t) nt * N, 0.0f);
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < N; ++r) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double xk = X[(size_t) t * K + k];
                    g += (double) Wg_ref[(size_t) r * K + k] * xk;
                    u += (double) Wu_ref[(size_t) r * K + k] * xk;
                }
                const float gf = (float) g, uf = (float) u;
                glu_ref[(size_t) t * N + r] = (gf / (1.0f + std::exp(-gf))) * uf;
            }
        }

        // Emulate k_gl_w4_tile16_glu (both S=4 -> 2 chunks and S=8 -> 1 chunk)
        for (int S : {4, 8}) {
            std::vector<float> glu_f32((size_t) nt * N, 0.0f);
            for (int r = 0; r < N; ++r) {
                float g_row[GLW4_NT] = {}, u_row[GLW4_NT] = {};
                glw4::tile16_row_host(&Wg_q4[(size_t) r * nsb * 36], nsb, ylg_in.data(), nt, S, GLW4_TILE16_FLUSH_SB, g_row);
                glw4::tile16_row_host(&Wu_q4[(size_t) r * nsb * 36], nsb, ylg_in.data(), nt, S, GLW4_TILE16_FLUSH_SB, u_row);
                for (int t = 0; t < nt; ++t) {
                    glu_f32[(size_t) t * N + r] = (g_row[t] / (1.0f + std::exp(-g_row[t]))) * u_row[t];
                }
            }
            // Pack via store_lane_h layout and unpack back to verify packed ylg_out parity
            std::vector<uint32_t> ylg_out((size_t) (N / 32) * ntl * GLW4_REC_H, 0xDEADBEEFu);
            glw4::pack_f32_to_w4y_h_host(glu_f32.data(), N, nt, ylg_out.data());
            std::vector<float> glu_unpacked((size_t) nt * N, 0.0f);
            for (int t = 0; t < nt; ++t) {
                for (int b = 0; b < N / 32; ++b) {
                    const uint32_t * rec = &ylg_out[(size_t) (b * ntl + t) * GLW4_REC_H];
                    for (int c = 0; c < 8; ++c) {
                        glu_unpacked[(size_t) t * N + b * 32 + 4 * c + 0] = glw4::f16_to_f32((uint16_t) (rec[2 * c] & 0xFFFFu));
                        glu_unpacked[(size_t) t * N + b * 32 + 4 * c + 2] = glw4::f16_to_f32((uint16_t) (rec[2 * c] >> 16));
                        glu_unpacked[(size_t) t * N + b * 32 + 4 * c + 1] = glw4::f16_to_f32((uint16_t) (rec[2 * c + 1] & 0xFFFFu));
                        glu_unpacked[(size_t) t * N + b * 32 + 4 * c + 3] = glw4::f16_to_f32((uint16_t) (rec[2 * c + 1] >> 16));
                    }
                }
            }
            const double nmse = compute_nmse(glu_unpacked, glu_ref);
            if (nmse >= 1e-4) {
                fprintf(stderr, "  DEBUG GLU nt=%d S=%d nmse=%.3e\n", nt, S, nmse);
            }
            CHECK(nmse < 1e-4, "fused tile16 SwiGLU packed half2 ylg_out NMSE < 1e-4 vs FP32 reference");
        }
    }
}

// ------------------------------------------------------------------ 4. PEARL Controller state machine & hysteresis
static void test_pearl_controller_state_machine() {
    using PC = dfl2::PearlController;

    // 4a. Disabled by default: never triggers pre-draft
    PC pc;
    CHECK(!pc.on && !pc.async_feed, "PearlController defaults off");
    CHECK(!pc.should_pre_draft(true, 1.0f), "disabled controller never pre-drafts");

    // 4b. Trigger gating & hysteresis
    pc.on = true;
    pc.async_feed = true;
    pc.thresh = 0.70f;
    pc.reset_reply();
    CHECK(!pc.gate_open && !pc.last_full_accept, "gate starts closed");
    CHECK(!pc.should_pre_draft(true, 0.9f), "does not pre-draft before acceptance evidence");
    CHECK(pc.pearl_skipped_low_acc == 1, "skipped_low_acc incremented");

    // Low acceptance (30%): gate stays closed
    pc.observe_verify(10, 3, false);
    CHECK(!pc.gate_open, "30% acceptance keeps gate closed");
    CHECK(!pc.should_pre_draft(true, 0.9f), "still gated off at 30%");

    // Full-depth acceptance opens gate immediately!
    pc.observe_verify(10, 10, true);
    CHECK(pc.gate_open && pc.last_full_accept, "full-depth acceptance opens PEARL gate");
    CHECK(pc.should_pre_draft(true, 0.85f), "triggers pre-draft when gate open");
    CHECK(!pc.should_pre_draft(false, 0.85f), "does not pre-draft without pred_next");

    // Hysteresis: EMA drops slightly below thresh (0.65 >= 0.70 - 0.10 = 0.60) -> stays OPEN!
    pc.acc_ema = 0.65f;
    pc.observe_verify(10, 6, false);   // EMA = 0.65 + (0.60 - 0.65)*0.2 = 0.64 >= 0.60
    CHECK(pc.gate_open, "hysteresis keeps gate open above thresh - hyst_off");

    // EMA drops below thresh - hyst_off (0.60) -> closes!
    pc.acc_ema = 0.55f;
    pc.observe_verify(10, 4, false);   // EMA = 0.52 < 0.60
    CHECK(!pc.gate_open, "gate closes when EMA falls below thresh - hyst_off");
    CHECK(!pc.should_pre_draft(true, 0.9f), "low-acceptance chat pays zero wasted pre-drafts");

    // 4c. Exponential cooldown on miss streaks (2, 4, 8, 16) + instant reset on hit
    pc.reset_reply();
    pc.acc_ema = 0.90f;
    pc.acc_init = true;
    pc.gate_open = true;
    const int expected_cool[4] = {2, 4, 8, 16};
    for (int round = 0; round < 4; ++round) {
        for (int m = 0; m < PC::MAX_MISS_STREAK; ++m) {
            CHECK(pc.should_pre_draft(true, 0.9f), "pre-draft allowed before miss streak reaches limit");
            pc.begin_cycle(100 + m * 5, 4, 42, true, 7);
            CHECK(pc.state == PC::State::PreDrafting, "state -> PreDrafting");
            const auto out = pc.resolve_verify(true, 4, 99 /* wrong next */, true, 12.7);
            CHECK(out == PC::Outcome::IngestHitOnly, "wrong next on contiguous branch -> IngestHitOnly");
            CHECK(pc.state == PC::State::Idle, "miss returns state -> Idle");
        }
        CHECK(pc.cooldown == expected_cool[round], "exponential cooldown matches 2/4/8/16");
        for (int c = 0; c < expected_cool[round]; ++c) {
            CHECK(!pc.should_pre_draft(true, 0.9f), "blocked during cooldown");
        }
        CHECK(pc.cooldown == 0, "cooldown exhausted after expected cycles");
    }
    CHECK(pc.pearl_skipped_cool == (2 + 4 + 8 + 16), "skipped_cool telemetry exact");

    // A single PEARL hit resets miss_streak, cooldown, and cooldown_step immediately!
    CHECK(pc.should_pre_draft(true, 0.9f), "allowed after cooldown expires");
    pc.begin_cycle(200, 5, 777, true, 11);
    const auto hit_out = pc.resolve_verify(true, 5, 777, true, 12.5);
    CHECK(hit_out == PC::Outcome::Hit, "exact match -> Outcome::Hit");
    CHECK(pc.state == PC::State::HitReady, "hit transitions state -> HitReady");
    CHECK(pc.miss_streak == 0 && pc.cooldown == 0 && pc.cooldown_step == 0, "hit resets cooldown backoff");
    CHECK(pc.pearl_hits == 1 && std::fabs(pc.saved_ms - 12.5) < 1e-6, "hit telemetry & saved_ms updated");
    pc.consume_hit();
    CHECK(pc.state == PC::State::Idle, "consume_hit transitions HitReady -> Idle");

    // Off-spine branch acceptance -> FullMiss (forces rollback + exact re-ingest)
    pc.begin_cycle(210, 5, 888, true, 11);
    const auto miss_out = pc.resolve_verify(false /* off-spine */, 3, 888, true, 12.5);
    CHECK(miss_out == PC::Outcome::FullMiss, "non-contiguous tree path -> Outcome::FullMiss");
    CHECK(pc.state == PC::State::Idle, "FullMiss returns state -> Idle");

    // Ingest-only mode (async_feed without pre-draft)
    pc.begin_cycle(220, 7, -1, false, 0);
    CHECK(pc.state == PC::State::IngestArmed, "ingest-only state -> IngestArmed");
    const auto ing_out = pc.resolve_verify(true, 4, 123, true, 12.5);
    CHECK(ing_out == PC::Outcome::IngestHitOnly, "ingest-only contiguous prefix -> IngestHitOnly");
    CHECK(pc.state == PC::State::Idle, "IngestHitOnly -> Idle");

    // discard() cleanly resets from HitReady / PreDrafting / IngestArmed
    pc.begin_cycle(230, 5, 555, true, 7);
    (void) pc.resolve_verify(true, 5, 555, true, 10.0);
    CHECK(pc.state == PC::State::HitReady, "ready before discard");
    pc.discard();
    CHECK(pc.state == PC::State::Idle && !pc.pred_has_draft, "discard resets to Idle");
}

// ------------------------------------------------------------------ 5. predict_pearl_continuation (linear & tree)
static dfl2::LatticeRow make_lat_row(int32_t top0, float s0, int32_t top1, float s1) {
    dfl2::LatticeRow r{};
    for (int c = 0; c < dfl2::TOP; ++c) r.id[c] = 5000 + c;
    r.id[0] = top0;
    r.id[1] = top1;
    for (int p = 0; p < dfl2::TOP; ++p) {
        for (int c = 0; c < dfl2::TOP; ++c) r.s[p][c] = -10.0f - 0.1f * (float) c;
        r.s[p][0] = s0;
        r.s[p][1] = s1;
    }
    return r;
}

static void test_predict_pearl_continuation() {
    dfl2::LatticeRow lat[dfl2::P];
    for (int i = 0; i < dfl2::P; ++i) {
        lat[i] = make_lat_row(100 + i, 5.0f, 200 + i, 0.0f);
    }

    // 5a. Linear chain shorter than lattice (nd = 7 < 15): predicts lat[7].top0 = 107!
    int32_t lin_d[7] = {100, 101, 102, 103, 104, 105, 106};
    int32_t pred_next = -1;
    float pred_prob = 0.0f;
    int depth = dfl2::predict_pearl_continuation(lat, dfl2::P, nullptr, 7, lin_d, 1.0f, pred_next, pred_prob);
    CHECK(depth == 7, "linear nd=7 pred_depth == 7");
    CHECK(pred_next == 107, "linear nd=7 predicts next bonus token 107 from lat[7]");
    CHECK(pred_prob > 0.90f, "high-confidence linear chain yields high pred_prob");

    // 5b. Full-length linear chain (nd = 15 == n_lat): no lattice row 15 -> pred_next == -1
    int32_t lin15[15];
    for (int i = 0; i < 15; ++i) lin15[i] = 100 + i;
    depth = dfl2::predict_pearl_continuation(lat, dfl2::P, nullptr, 15, lin15, 1.0f, pred_next, pred_prob);
    CHECK(depth == 15 && pred_next == -1, "full-length nd=15 returns pred_next == -1");

    // 5c. Branching tree whose contiguous spine ends at leaf u=4 (nodes 0->1->2->3->4, plus off-spine branch 1->5):
    //     lat[4] top0 = 104 is NOT a child of node 4 -> valid PEARL exit bonus token!
    GlTreeSpec tree;
    tree.init_root(99);
    int n1 = tree.add_node(100, 0);
    int n2 = tree.add_node(101, n1);
    int n3 = tree.add_node(102, n2);
    int n4 = tree.add_node(103, n3);
    int n5 = tree.add_node(201, n1);   // off-spine alternative at depth 2
    CHECK(n1 == 1 && n2 == 2 && n3 == 3 && n4 == 4 && n5 == 5 && tree.valid(), "branching tree valid");
    depth = dfl2::predict_pearl_continuation(lat, dfl2::P, &tree, 0, nullptr, 1.0f, pred_next, pred_prob);
    CHECK(depth == 4, "contiguous spine depth == 4");
    CHECK(pred_next == 104, "predicts bonus token 104 after leaf node 4");
    CHECK(pred_prob > 0.90f, "high-confidence spine yields high pred_prob");

    // 5d. Tree where node 2 is a sibling of node 1 (parent[2] == 0), and node 3 is child of node 1 with tok 101:
    //     Contiguous prefix stops at u=1, where lat[1].top0 == 101 IS ALREADY a child (node 3) of node 1!
    //     predict_pearl_continuation MUST refuse to propose 101 (so it can never cause a false-negative exit prediction).
    GlTreeSpec tree2;
    tree2.init_root(99);
    int a1 = tree2.add_node(100, 0);
    int a2 = tree2.add_node(200, 0);   // breaks contiguous chain at u=1
    int a3 = tree2.add_node(101, a1);  // already a child of node 1!
    CHECK(a1 == 1 && a2 == 2 && a3 == 3 && tree2.valid(), "wide-root tree valid");
    depth = dfl2::predict_pearl_continuation(lat, dfl2::P, &tree2, 0, nullptr, 1.0f, pred_next, pred_prob);
    CHECK(depth == 1 && pred_next == -1, "refuses to predict bonus token that is already a child in tree");
}

// ------------------------------------------------------------------ 6. End-to-end 120-cycle lossless parity simulation
static void test_pearl_end_to_end_lossless() {
    // Deterministic target oracle sequence of 400 tokens (mix of high-acc code stretches & low-acc chat stretches)
    std::vector<int32_t> truth(400);
    Rng rng;
    for (int i = 0; i < 400; ++i) truth[i] = 1000 + (int32_t) (rng.next_u32() % 5000);

    // Run speculative decode with PEARL OFF vs PEARL ON and verify:
    //  (a) 100% bit-exact identical output tokens (0 diffs)
    //  (b) Ring context bounds [lo, hi) match exact committed n_past at EVERY cycle
    //  (c) PEARL achieves high hit rate in high-acceptance regime and triggers cooldown in low-acceptance regime
    auto run_sim = [&](bool pearl_on, long & out_hits, long & out_attempts, long & out_skipped_cool) {
        dfl2::PearlController pc;
        pc.on = pearl_on;
        pc.async_feed = pearl_on;
        pc.thresh = 0.70f;
        pc.reset_reply();

        std::vector<int32_t> emitted;
        int n_past = 0;
        int ctx_lo = 0, ctx_hi = 0;
        int32_t pend = truth[0];
        emitted.push_back(pend);

        bool pre_draft_live = false;
        int32_t pre_draft_anchor = -1;
        int pre_draft_pos = -1;
        int32_t pre_draft_toks[15] = {};

        auto make_draft = [&](int pos, int32_t anchor, int32_t out_d[15], int & out_n, bool & high_acc_zone) {
            (void) anchor;
            // High-acc zone for pos < 200 (code/edits), low-acc zone for pos >= 200 (noisy chat)
            high_acc_zone = (pos < 200);
            out_n = 7;
            for (int k = 0; k < 15; ++k) {
                const int idx = pos + 1 + k;
                if (idx >= (int) truth.size()) { out_d[k] = 9999; continue; }
                if (high_acc_zone) {
                    // 90% perfect match across entire 8-token horizon (7 drafts + bonus token!)
                    out_d[k] = (pos % 17 == 13 && k == 3) ? (truth[idx] + 1) : truth[idx];
                } else {
                    // Low-acc chat: mostly mismatches
                    out_d[k] = (k == 0 && pos % 3 == 0) ? truth[idx] : (truth[idx] + 7);
                }
            }
        };

        for (int cyc = 0; cyc < 120 && n_past + 16 < (int) truth.size(); ++cyc) {
            int32_t full_d[15];
            int nd = 0;
            bool high_zone = false;
            if (pearl_on && pc.state == dfl2::PearlController::State::HitReady && pre_draft_live) {
                CHECK(pre_draft_anchor == pend && pre_draft_pos == n_past, "PEARL hit anchor & pos match exact target state");
                CHECK(ctx_hi == n_past, "PEARL hit dctx.hi == n_past");
                std::memcpy(full_d, pre_draft_toks, sizeof(full_d));
                nd = 7;
                pc.consume_hit();
                pre_draft_live = false;
            } else {
                if (pre_draft_live) { pre_draft_live = false; pc.discard(); }
                CHECK(ctx_hi == n_past, "normal draft dctx.hi == n_past");
                make_draft(n_past, pend, full_d, nd, high_zone);
            }

            // Build 8-node linear or branching verify tree (nd = 7, bonus token = full_d[7])
            const int32_t pred_next = full_d[nd];
            const int orig_lo = ctx_lo, orig_hi = ctx_hi;
            bool armed = false, do_pd = false;
            if (pearl_on) {
                do_pd = pc.should_pre_draft(true, 0.90f);
                pc.begin_cycle(n_past, nd, pred_next, do_pd, 7);
                // Speculative ingest of 1 + nd rows
                ctx_hi = n_past + 1 + nd;
                ctx_lo = std::max(ctx_lo, ctx_hi - dfl2::CAP);
                if (do_pd) {
                    int dummy_n = 0;
                    bool dummy_z = false;
                    make_draft(n_past + 1 + nd, pred_next, pre_draft_toks, dummy_n, dummy_z);
                    pre_draft_anchor = pred_next;
                    pre_draft_pos = n_past + 1 + nd;
                    pre_draft_live = true;
                }
                armed = true;
            }

            // Target exact verification against ground-truth oracle
            int a = 0;
            int32_t actual_next = -1;
            for (int k = 0; k < nd; ++k) {
                const int32_t tgt_tok = truth[n_past + 1 + k];
                if (full_d[k] == tgt_tok) {
                    ++a;
                } else {
                    actual_next = tgt_tok;
                    break;
                }
            }
            if (a == nd) actual_next = truth[n_past + 1 + nd];

            // Commit on target
            const int pos0 = n_past;
            n_past += 1 + a;

            // Resolve PEARL & sync dctx bounds
            if (armed) {
                const auto out = pc.resolve_verify(true, a, actual_next, true, 12.7);
                if (out == dfl2::PearlController::Outcome::Hit) {
                    CHECK(ctx_hi == n_past, "PEARL hit keeps ctx_hi == n_past");
                } else if (out == dfl2::PearlController::Outcome::IngestHitOnly) {
                    pre_draft_live = false;
                    ctx_hi = pos0 + 1 + a;
                    ctx_lo = std::max(orig_lo, ctx_hi - dfl2::CAP);
                } else {
                    pre_draft_live = false;
                    ctx_lo = orig_lo; ctx_hi = orig_hi;
                    ctx_hi = pos0 + 1 + a;
                    ctx_lo = std::max(ctx_lo, ctx_hi - dfl2::CAP);
                }
                pc.observe_verify(nd, a, a == nd);
            } else {
                ctx_hi = pos0 + 1 + a;
                ctx_lo = std::max(ctx_lo, ctx_hi - dfl2::CAP);
            }

            for (int k = 0; k < a; ++k) emitted.push_back(full_d[k]);
            pend = actual_next;
            emitted.push_back(pend);
        }

        out_hits = pc.pearl_hits;
        out_attempts = pc.pearl_attempts;
        out_skipped_cool = pc.pearl_skipped_cool;
        return emitted;
    };

    long h0 = 0, a0 = 0, sc0 = 0;
    long h1 = 0, a1 = 0, sc1 = 0;
    const auto tok_off = run_sim(false, h0, a0, sc0);
    const auto tok_on  = run_sim(true,  h1, a1, sc1);

    CHECK(tok_off == tok_on, "PEARL ON produces 100% bit-exact identical token sequence to PEARL OFF (0 diffs)");
    CHECK(h0 == 0 && a0 == 0, "PEARL OFF makes 0 attempts / 0 hits");
    CHECK(h1 >= 15 && a1 >= h1, "PEARL ON achieves strong hit count in high-acceptance code regime");
    CHECK(sc1 > 0, "PEARL ON engages cooldown in low-acceptance chat regime");
}

int main() {
    test_env_and_lds_budgets();
    test_tile16_q4k_matvec();
    test_tile16_glu_parity();
    test_pearl_controller_state_machine();
    test_predict_pearl_continuation();
    test_pearl_end_to_end_lossless();

    printf("test_glimmer_tile_pearl: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
