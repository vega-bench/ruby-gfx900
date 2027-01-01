// k_gl_w4 (gl_w4.hip): Q4_K matvecs of 1 .. 16 columns with the weights read once, shared by Muse Glimmer 1.5's passes
// (glimmer.hip: verify, decode with G9_GL_W4=1, the lm head) and its DFlash-2 drafter (dflash2.hip: every Q4_K product).
//
// Why: gfx900 has no v_dot4, and mv_q8's Q4_K kernels emulate it a column at a time (g9_dot.h: 4 v_mul_i32_i24_sdwa +
// 2 v_add3 for 4 weights, plus the activation byte sums), so a 16-column product costs ~16 decodes of ALU (and the ROW
// kernels take 4 columns a launch: 4 passes over the weights). Here one lane is one row (v4 or ROW layout), a wave takes
// every 8th 256-weight superblock, and the activations come in scalar registers, pre-packed (k_gl_w4y) as int16 pairs:
// a 32-weight sub-block's integer dot product with a column is 16 v_pk_mad_i16 (two products an instruction; nibble x q8
// sums of 16 stay below 2^15: 16 x 15 x 127 = 30480).
//
// Arithmetic, a column t and a row (audited against vec_dot_q4_K_q8_1 / dequantize_row_q4_K, test_dflash2 [4]):
//   for each superblock (d, dmin fp16) and sub-block sb (6-bit sc, m from get_scale_min_k4), q8_1 block (d8, q[32]):
//     acc = fmaf(d8 * (d * sc), dot, acc);  acc = fmaf(-(d8 * sum q), dmin * m, acc)
//   dot and sum q are exact integers (sum q from the int8s, not the fp16 ds.y); acc runs over the superblocks
//   wv, wv + 8, .. of each of the 8 waves, then the 8 wave sums are added in wave order. That is ggml's expression
//   d8 (d sc dot - dmin m sum) grouped differently: the result is the exact product to fp32 rounding (~1e-7 of the
//   row's |terms|), not mv_q8's bits. A column's sum depends on nothing but that column: any launch width, any split of
//   the columns into launches, gives the same bits (so decode and verify agree when both run here).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifndef G9_GL_W4_HEADER_ONLY
#include <hip/hip_runtime.h>
#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_fp16.h>
#endif
#include "device.h"
#include "mv.h"
#endif

#if defined(__HIPCC__) || defined(__HIP__)
#define G9_GLW4_HD __host__ __device__ __forceinline__
#else
#define G9_GLW4_HD inline
#endif

namespace g9 {

constexpr int GLW4_JOBS = 4;    // matrices a launch (one K, the same activations)
constexpr int GLW4_NT = 16;     // columns a launch at most (more: several launches, each reads the weights once)
constexpr int GLW4_REC = 20;    // dwords an activation record (q8_1): 16 int16 pairs, d, -(d * sum q), 2 pad
constexpr int GLW4_REC_H = 16;  // dwords an activation record (fp16): 16 half2 pairs (zero scales/padding)

// Wave 24 Track E: register-tiled wide-verify (nt = 9..16) packed-FP16 micro-GEMM constants (G9_GL_W4_TILE16=1, opt-in default 0)
constexpr int GLW4_TILE16_MIN_NT = 9;
constexpr int GLW4_TILE16_FLUSH_SB = 4;   // superblocks accumulated in half2 registers before staged FP32 LDS reduction
constexpr int GLW4_TILE16_RED_BLK = 4;    // columns reduced per LDS barrier (keeps LDS <= 8-16 KiB -> 4 waves/SIMD on gfx900)

// Host-safe env parser & LDS budget helpers for G9_GL_W4_TILE16 (default 0: baseline test_glimmer_state 0-ULP checks untouched)
inline bool gl_parse_w4_tile16(const char * v) { return v && *v && std::atoi(v) != 0; }
inline bool gl_env_w4_tile16() { return gl_parse_w4_tile16(std::getenv("G9_GL_W4_TILE16")); }

// Wave 26 Track E: 0-ULP bit-exact wide-verify acceleration (G9_GL_W4_WIDE, default 1 on gfx900, 0 elsewhere).
// Uses FLUSH_SB=1 + S=4/PARTS=2 up to nrg<=256 (Q4_K/Q5_K/Q6_K/Q8_0) and S=4/K_PHASES=2 (W_TOT=8) in k_gl_w4_f16_glu
// at ntl>=12, with exact 4+4 wave split-sum matching S=8/PARTS=1 decode() 0-ULP bit-for-bit.
inline bool gl_parse_w4_wide(const char * v) {
#ifdef G9_GFX900
    if (!v || !*v) return true;
#else
    if (!v || !*v) return false;
#endif
    return std::atoi(v) != 0;
}
inline bool gl_env_w4_wide() { return gl_parse_w4_wide(std::getenv("G9_GL_W4_WIDE")); }

// Wave 25 Track B: Native High-Quant packed-FP16 kernels (Q5_K, Q6_K including odd rem=1, Q8_0).
// G9_GL_WHQ=1 (default ON): enables Q5_K/Q6_K/Q8_0 in gl_w4_ok() and Glimmer's v4 loader; 0 restores Q4_K-only for A/B.
inline bool gl_parse_w4_hq(const char * v) { return !v || !*v || std::atoi(v) != 0; }
inline bool gl_env_w4_hq() { return gl_parse_w4_hq(std::getenv("G9_GL_WHQ")); }

// Type tags matching ggml_type enum values (header-only safe without ggml.h; static_assert-verified in gl_w4.hip)
constexpr int GLW4_TYPE_Q8_0 = 8;
constexpr int GLW4_TYPE_Q4_K = 12;
constexpr int GLW4_TYPE_Q5_K = 13;
constexpr int GLW4_TYPE_Q6_K = 14;

// Pure host-safe layout eligibility check (used by gl_w4_ok() and unit tests)
inline bool gl_w4_layout_ok(int type, int64_t K, int64_t n_mat, int g, int W, int64_t nsb_full, int rem, int W_tail,
                            bool row, int r4, bool r11, size_t row_bytes, bool use_f16, bool use_hq) {
    if (n_mat != 1 || r4 || r11 || K <= 0) return false;
    if (type == GLW4_TYPE_Q4_K) {
        if (rem || (K % 256) != 0 || K / 256 > 0x0fffffff) return false;
        if (row && use_f16) return false;
        return row ? (row_bytes == (size_t) (K / 256) * 144) : (g == 1 && W == 36 && nsb_full == K / 256);
    }
    if (!use_hq || !use_f16 || row) return false;
    if (type == GLW4_TYPE_Q5_K) {
        return !rem && (K % 256) == 0 && K / 256 <= 0x0fffffff && g == 1 && W == 44 && nsb_full == K / 256;
    }
    if (type == GLW4_TYPE_Q6_K) {
        if ((K % 256) != 0 || K / 256 > 0x0fffffff || g != 2 || W != 105) return false;
        const bool tail_ok = (rem == 0 && W_tail == 0) || (rem == 1 && W_tail == 53);
        return tail_ok && (nsb_full * 2 + rem == K / 256);
    }
    if (type == GLW4_TYPE_Q8_0) {
        return !rem && (K % 64) == 0 && K / 64 <= 0x0fffffff && g == 2 && W == 17 && nsb_full == K / 64;
    }
    return false;
}

// Mixed-type multi-job grouper: partitions nw (1..GLW4_JOBS) jobs by quant type while preserving original order.
struct GlW4TypeGroup {
    int type = 0;
    int count = 0;
    int idx[GLW4_JOBS] = {};
};
inline int gl_w4_group_by_type(const int * types, int nw, GlW4TypeGroup (&groups)[GLW4_JOBS]) {
    int ng = 0;
    bool done[GLW4_JOBS] = {};
    for (int i = 0; i < nw && i < GLW4_JOBS; ++i) {
        if (done[i]) continue;
        GlW4TypeGroup & g = groups[ng++];
        g.type = types[i];
        g.count = 0;
        for (int k = i; k < nw && k < GLW4_JOBS; ++k) {
            if (!done[k] && types[k] == g.type) {
                g.idx[g.count++] = k;
                done[k] = true;
            }
        }
    }
    return ng;
}
constexpr size_t gl_w4_tile16_lds_bytes(int act, int S) {
    return (size_t) (act * 64 + GLW4_TILE16_RED_BLK * S * 64) * sizeof(float);
}
constexpr size_t gl_w4_tile16_glu_lds_bytes(int act, int S) {
    return (size_t) (2 * act * 64 + GLW4_TILE16_RED_BLK * S * 64) * sizeof(float);
}
static_assert(gl_w4_tile16_lds_bytes(16, 4) == 8192, "tile16 S=4 LDS must be 8 KiB");
static_assert(gl_w4_tile16_lds_bytes(16, 8) == 12288, "tile16 S=8 LDS must be 12 KiB");
static_assert(gl_w4_tile16_glu_lds_bytes(16, 4) == 12288, "tile16_glu S=4 LDS must be 12 KiB");
static_assert(gl_w4_tile16_glu_lds_bytes(16, 8) == 16384, "tile16_glu S=8 LDS must be 16 KiB");

// the tensor split's all-reduce slots (tsplit.inc: two a rank, by the sum's number & 1), for the kernels that find their own
constexpr size_t GLTS_SLOT_BYTES = (size_t) 1 << 24;   // GTS_FLOATS floats
constexpr int GLTS_SLOT_FLAGS = 64 * 16;               // GTS_NB flags, GTS_FS ints apart

// columns a launch for cw real ones (<= GLW4_NT): 1, else even (the kernels instantiated)
inline int gl_w4_ntl(int cw) { return cw == 1 ? 1 : (cw + 1) & ~1; }

#ifndef G9_GL_W4_HEADER_ONLY
// true when k_gl_w4_f16 (packed v_pk_fma_f16, 16-dword half2 records) is active (G9_GL_W4_F16, default 1 on gfx900)
bool gl_w4_use_f16();
// true when fused gate + up + SwiGLU -> w4y_out (k_gl_w4_f16_glu) is enabled (G9_GL_W4_GLU, default 1 on gfx900)
bool gl_w4_use_glu();
// true when wide-verify (W=12..16) LDS & flush optimization is enabled (G9_GL_W4_FAST16, default 0; non-0-ULP FLUSH_SB=2)
bool gl_w4_use_fast16();
// true when 0-ULP bit-exact wide-verify acceleration (S=4/PARTS=2 nrg<=256 & GLU S=4/K_PHASES=2, FLUSH_SB=1) is enabled (G9_GL_W4_WIDE, default 1 on gfx900)
bool gl_w4_use_wide();
// true when Wave 24 register-tiled wide-verify micro-GEMM (k_gl_w4_tile16 / k_gl_w4_tile16_glu, nt=9..16) is enabled (G9_GL_W4_TILE16, default 0)
bool gl_w4_use_tile16();
// true when Wave 25 native high-quant packed-FP16 kernels (Q5_K, Q6_K including rem=1, Q8_0) are enabled (G9_GL_WHQ, default 1)
bool gl_w4_use_hq();
// Q4_K (v4 or ROW when !f16), or Q5_K / Q6_K (including odd K with rem=1, W_tail=53) / Q8_0 in v4 when gl_w4_use_hq() is on.
bool gl_w4_ok(const DevMat & W);
// scratch for the packed activations of nt columns at row length K (gl_w4_mv grows a smaller one, which syncs the device)
size_t gl_w4_rec_bytes(int64_t K, int nt);
// out[j][t * os[j] + row] = W[j] row . column t, for nw (1 .. GLW4_JOBS) matrices of one K on the same q8_1 columns xq
// (K / 32 blocks a column, columns contiguous), nt >= 1 columns. yl: this stream's activation scratch.
void gl_w4_mv(const DevMat * const * W, int nw, const void * xq, float * const * out, const int64_t * os, int nt, hipStream_t st, DevBuf & yl);
// same, from contiguous fp32 columns x [nt][K] using the fp16 k_gl_w4_f16 path (bit-identical to direct store_*_h + gl_w4_mv_y)
void gl_w4_mv_f32(const DevMat * const * W, int nw, const float * x, float * const * out, const int64_t * os, int nt, hipStream_t st, DevBuf & yl);
// same, when yl already holds the pre-packed activation records for 1 <= nt <= GLW4_NT columns (skips packing launch)
void gl_w4_mv_y(const DevMat * const * W, int nw, const uint32_t * ylg, float * const * out, const int64_t * os, int nt, hipStream_t st);
// fused gate + up + SwiGLU -> half2 activation records ylg_out for 1 <= nt <= GLW4_NT columns (v4 Q4_K only, same K and N
// with N % 32 == 0, ylg_in and ylg_out must not alias). Returns false if disabled or unsupported (caller falls back cleanly).
bool gl_w4_mv_glu_f16(const DevMat & Wg, const DevMat & Wu, const uint32_t * ylg_in, uint32_t * ylg_out, int nt, hipStream_t st);
// same, from contiguous fp32 columns x [nt][K] (packs x -> yl, then runs k_gl_w4_f16_glu -> ylg_out).
bool gl_w4_mv_glu_f32(const DevMat & Wg, const DevMat & Wu, const float * x, uint32_t * ylg_out, int nt, hipStream_t st, DevBuf & yl);
#endif // !G9_GL_W4_HEADER_ONLY

namespace glw4 {

// a superblock as 36 dwords r[]: r[0] = (d, dmin) fp16, r[1..3] = scales[12], r[4..35] = qs[128] (block_q4_K's bytes)

// get_scale_min_k4(sb, scales): 6-bit scale and min of sub-block sb (0 .. 7)
G9_GLW4_HD void scale_min(const uint32_t * r, int sb, int & sc, int & m) {
    const auto S = [&](int k) { return (int) (r[1 + k / 4] >> (8 * (k % 4)) & 255u); };
    sc = sb < 4 ? S(sb) & 63 : (S(sb + 4) & 0xF) | ((S(sb - 4) >> 6) << 4);
    m = sb < 4 ? S(sb + 4) & 63 : (S(sb + 4) >> 4) | ((S(sb) >> 6) << 4);
}

// sub-block sb's 32 nibbles as 16 int16 pairs: pair 2c = (w[4c], w[4c + 2]), 2c + 1 = (w[4c + 1], w[4c + 3]) (c < 8).
// Sub-blocks 2p / 2p + 1 are the low / high nibbles of qs bytes 32p .. 32p + 31.
G9_GLW4_HD void unpack(const uint32_t * r, int sb, uint32_t (&wq)[16]) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const uint32_t v = r[4 + 8 * (sb >> 1) + c] >> (4 * (sb & 1));
        wq[2 * c] = v & 0x000F000Fu;
        wq[2 * c + 1] = (v >> 8) & 0x000F000Fu;
    }
}

// the activation record of one q8_1 block, dword w < 16: (q[4c + o], q[4c + o + 2]) as int16, c = w / 2, o = w % 2 (unpack's order)
G9_GLW4_HD uint32_t rec_word(const int8_t * q, int w) {
    const int c = w >> 1, o = w & 1;
    return (uint32_t) (uint16_t) (int16_t) q[4 * c + o] | (uint32_t) (uint16_t) (int16_t) q[4 * c + o + 2] << 16;
}

#if !defined(__HIP_DEVICE_COMPILE__)
// Host IEEE-754 fp32 <-> fp16 (round-to-nearest-even) & exact CPU emulation of k_gl_w4_tile16 / k_gl_w4_tile16_glu
// (packed v_pk_fma_f16 half-subblock dequantization, FLUSH_SB=4 half2 register accumulation, and staged FP32 reduction).
inline uint16_t f32_to_f16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sg = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (sg | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a >= 0x477ff000u) return (uint16_t) (sg | 0x7c00u);
    if (a < 0x38800000u) {
        float af;
        std::memcpy(&af, &a, 4);
        return (uint16_t) (sg | (uint32_t) std::rintf(af * 16777216.0f));
    }
    const uint32_t m = a - 0x38000000u;
    return (uint16_t) (sg | ((m + 0x0fffu + ((m >> 13) & 1u)) >> 13));
}
inline float f16_to_f32(uint16_t h) {
    const uint32_t sg = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        const float sub = (float) m * (1.0f / 16777216.0f);
        std::memcpy(&u, &sub, 4);
        u |= sg;
    } else {
        u = sg | (e == 31u ? 0x7f800000u : (e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint32_t pack_h2(float lo, float hi) {
    return (uint32_t) f32_to_f16_rn(lo) | ((uint32_t) f32_to_f16_rn(hi) << 16);
}
inline uint32_t pk_fma_f16_host(uint32_t a, uint32_t b, uint32_t c) {
    const float lo = std::fmaf(f16_to_f32((uint16_t) (a & 0xFFFFu)), f16_to_f32((uint16_t) (b & 0xFFFFu)),
                               f16_to_f32((uint16_t) (c & 0xFFFFu)));
    const float hi = std::fmaf(f16_to_f32((uint16_t) (a >> 16)), f16_to_f32((uint16_t) (b >> 16)),
                               f16_to_f32((uint16_t) (c >> 16)));
    return pack_h2(lo, hi);
}
// Pack contiguous fp32 activation columns x[nt][K] into k_gl_w4_f16 / k_gl_w4_tile16's 16-dword half2 records.
inline void pack_f32_to_w4y_h_host(const float * x, int K, int nt, uint32_t * ylg) {
    const int nb = K / 32;
    const int ntl = gl_w4_ntl(nt);
    for (int b = 0; b < nb; ++b) {
        for (int t = 0; t < ntl; ++t) {
            uint32_t * dst = ylg + (size_t) (b * ntl + t) * GLW4_REC_H;
            if (t < nt) {
                const float * src = x + (size_t) t * K + (size_t) b * 32;
                for (int c = 0; c < 8; ++c) {
                    dst[2 * c]     = pack_h2(src[4 * c + 0], src[4 * c + 2]);
                    dst[2 * c + 1] = pack_h2(src[4 * c + 1], src[4 * c + 3]);
                }
            } else {
                for (int w = 0; w < GLW4_REC_H; ++w) dst[w] = 0u;
            }
        }
    }
}
// Dequantize one half (h=0: bytes 0..15 -> 8 half2s, h=1: bytes 16..31 -> 8 half2s) of Q4_K sub-block sb (0..7)
// using the exact gfx900 bit-hack (v | 0x6400) + (-1024.0h) -> v_pk_fma_f16(nibble, dsc_h2, ndm_h2).
inline void dequant_half_f16_host(const uint32_t * r, int sb, int h, uint32_t (&wq)[8]) {
    const float dx = f16_to_f32((uint16_t) (r[0] & 0xFFFFu));
    const float dy = f16_to_f32((uint16_t) (r[0] >> 16));
    int sc = 0, mm = 0;
    scale_min(r, sb, sc, mm);
    const uint32_t dsc_h2 = pack_h2(dx * (float) sc, dx * (float) sc);
    const uint32_t ndm_h2 = pack_h2(-(dy * (float) mm), -(dy * (float) mm));
    const int p = sb >> 1, u = sb & 1;
    const uint32_t * qs4 = r + 4 + 8 * p + 4 * h;
    for (int c = 0; c < 4; ++c) {
        const uint32_t v = qs4[c] >> (4 * u);
        const uint32_t a_raw = (v & 0x000F000Fu) | 0x64006400u;
        const uint32_t b_raw = ((v >> 8) & 0x000F000Fu) | 0x64006400u;
        const uint32_t a_nib = pack_h2(f16_to_f32((uint16_t) (a_raw & 0xFFFFu)) - 1024.0f,
                                       f16_to_f32((uint16_t) (a_raw >> 16)) - 1024.0f);
        const uint32_t b_nib = pack_h2(f16_to_f32((uint16_t) (b_raw & 0xFFFFu)) - 1024.0f,
                                       f16_to_f32((uint16_t) (b_raw >> 16)) - 1024.0f);
        wq[2 * c]     = pk_fma_f16_host(a_nib, dsc_h2, ndm_h2);
        wq[2 * c + 1] = pk_fma_f16_host(b_nib, dsc_h2, ndm_h2);
    }
}
// Exact 4+4 split wave reduction for W_TOT=8 matching GPU gl_reduce_waves<8>, S=4/PARTS=2, and S=4/K_PHASES=2 bit-for-bit.
inline float reduce_waves_host(const float * w, int W_TOT) {
    if (W_TOT == 8) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int v = 0; v < 4; ++v) s0 += w[v];
        for (int v = 4; v < 8; ++v) s1 += w[v];
        return s0 + s1;
    }
    float s = 0.0f;
    for (int v = 0; v < W_TOT; ++v) s += w[v];
    return s;
}

// Exact CPU reference model of k_gl_w4_f16 (FLUSH_SB=1) for S=8/PARTS=1, S=4/PARTS=2, or S=4/K_PHASES=2 (all W_TOT=8).
inline void w4_f16_row_host(const uint32_t * row_sbs, int nsb, const uint32_t * ylg, int nt, int S, int PARTS, float * out_cols) {
    const int ntl = gl_w4_ntl(nt);
    const int W_TOT = S * PARTS;
    float wave_sum[GLW4_NT][8] = {};
    for (int pt = 0; pt < PARTS; ++pt) {
        for (int wv = 0; wv < S; ++wv) {
            const int wave = pt * S + wv;
            for (int j = wave; j < nsb; j += W_TOT) {
                const uint32_t * r = row_sbs + (size_t) j * 36;
                const uint32_t * q = ylg + (size_t) j * 8 * (size_t) ntl * GLW4_REC_H;
                uint32_t hacc[GLW4_NT] = {};
                for (int sb = 0; sb < 8; ++sb) {
                    uint32_t wq[16];
                    dequant_half_f16_host(r, sb, 0, *(uint32_t (*)[8]) &wq[0]);
                    dequant_half_f16_host(r, sb, 1, *(uint32_t (*)[8]) &wq[8]);
                    for (int t = 0; t < nt; ++t) {
                        const uint32_t * yp = q + (size_t) (sb * ntl + t) * GLW4_REC_H;
                        for (int k = 0; k < 16; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                    }
                }
                for (int t = 0; t < nt; ++t)
                    wave_sum[t][wave] += f16_to_f32((uint16_t) (hacc[t] & 0xFFFFu)) + f16_to_f32((uint16_t) (hacc[t] >> 16));
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        if (PARTS == 2 && S == 4) {
            float p0 = 0.0f, p1 = 0.0f;
            for (int v = 0; v < 4; ++v) p0 += wave_sum[t][v];
            for (int v = 4; v < 8; ++v) p1 += wave_sum[t][v];
            out_cols[t] = p0 + p1;
        } else {
            out_cols[t] = reduce_waves_host(wave_sum[t], W_TOT);
        }
    }
}

// Exact CPU reference model of k_gl_w4_tile16 for one row (nsb superblocks of 36 dwords) across nt columns (1..16).
inline void tile16_row_host(const uint32_t * row_sbs, int nsb, const uint32_t * ylg, int nt, int W_TOT, int flush_sb, float * out_cols) {
    const int ntl = gl_w4_ntl(nt);
    const int act = nt;
    for (int t = 0; t < act; ++t) out_cols[t] = 0.0f;
    for (int jc = 0; jc < nsb; jc += W_TOT * flush_sb) {
        const int j_lim = jc + W_TOT * flush_sb < nsb ? jc + W_TOT * flush_sb : nsb;
        float chunk_red[GLW4_NT][8] = {};
        for (int w = 0; w < W_TOT; ++w) {
            uint32_t hacc[GLW4_NT] = {};
            for (int j = jc + w; j < j_lim; j += W_TOT) {
                const uint32_t * r = row_sbs + (size_t) j * 36;
                const uint32_t * q = ylg + (size_t) j * 8 * ntl * GLW4_REC_H;
                for (int sb = 0; sb < 8; ++sb) {
                    for (int h = 0; h < 2; ++h) {
                        uint32_t wq[8];
                        dequant_half_f16_host(r, sb, h, wq);
                        for (int t = 0; t < act; ++t) {
                            const uint32_t * yp = q + (size_t) (sb * ntl + t) * GLW4_REC_H + (size_t) h * 8;
                            for (int k = 0; k < 8; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                        }
                    }
                }
            }
            for (int t = 0; t < act; ++t)
                chunk_red[t][w] = f16_to_f32((uint16_t) (hacc[t] & 0xFFFFu)) + f16_to_f32((uint16_t) (hacc[t] >> 16));
        }
        for (int t = 0; t < act; ++t) {
            float s = 0.0f;
            for (int w = 0; w < W_TOT; ++w) s += chunk_red[t][w];
            out_cols[t] += s;
        }
    }
}

// ---- Wave 25 Track B: Exact CPU reference emulators for Q5_K, Q6_K (incl. rem=1 W_tail=53), and Q8_0 packed-FP16 kernels ----

inline uint32_t pk_add_f16_host(uint32_t a, uint32_t b) {
    return pack_h2(f16_to_f32((uint16_t) (a & 0xFFFFu)) + f16_to_f32((uint16_t) (b & 0xFFFFu)),
                   f16_to_f32((uint16_t) (a >> 16))      + f16_to_f32((uint16_t) (b >> 16)));
}
inline uint32_t pk_mul_f16_host(uint32_t a, uint32_t b) {
    return pack_h2(f16_to_f32((uint16_t) (a & 0xFFFFu)) * f16_to_f32((uint16_t) (b & 0xFFFFu)),
                   f16_to_f32((uint16_t) (a >> 16))      * f16_to_f32((uint16_t) (b >> 16)));
}
inline uint32_t cut_u32_host(uint32_t a, uint32_t b) { return (a >> 16) | (b << 16); }

// Pack 64 rows (or N <= 64, zero-padded) of raw ggml bytes into exact v4_layout bytes for one 64-row group.
// Matches src/core/repack.cpp v4_pack() / v4_word_offset() byte-for-byte, including partial tail superblocks (sb == nsb_full).
inline void pack_v4_rg_host(const uint8_t * raw_rows, int N_rows, size_t row_bytes, int W, int nsb_full, int W_tail, uint8_t * dst_rg) {
    const size_t rg_bytes = ((size_t) nsb_full * (size_t) W + (size_t) W_tail) * 256;
    std::memset(dst_rg, 0, rg_bytes);
    const int Q = W / 4;
    const int nsb_tot = nsb_full + (W_tail > 0 ? 1 : 0);
    for (int lane = 0; lane < N_rows && lane < 64; ++lane) {
        const uint8_t * row = raw_rows + (size_t) lane * row_bytes;
        for (int sb = 0; sb < nsb_tot; ++sb) {
            const int nw = (sb < nsb_full) ? W : W_tail;
            const size_t sb_base = (size_t) sb * (size_t) W * 256;
            for (int w = 0; w < nw; ++w) {
                const size_t src_off = ((size_t) sb * (size_t) W + (size_t) w) * 4;
                uint32_t val = 0u;
                if (src_off + 4 <= row_bytes) std::memcpy(&val, row + src_off, 4);
                else if (src_off < row_bytes) std::memcpy(&val, row + src_off, row_bytes - src_off);
                size_t dst_off;
                if (sb >= nsb_full) dst_off = sb_base + (size_t) w * 256 + (size_t) lane * 4;
                else if (w < 4 * Q) dst_off = sb_base + (size_t) (w / 4) * 1024 + (size_t) lane * 16 + (size_t) (w % 4) * 4;
                else                dst_off = sb_base + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256 + (size_t) lane * 4;
                std::memcpy(dst_rg + dst_off, &val, 4);
            }
        }
    }
}

// Read quad q (4 dwords) or single dword from a packed v4 row group for `lane`.
inline void v4_ld_quad_host(const uint8_t * sb_p, int q, int lane, uint32_t out[4]) {
    std::memcpy(out, sb_p + (size_t) q * 1024 + (size_t) lane * 16, 16);
}
inline uint32_t v4_ld_u32_host(const uint8_t * p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// Dequantize one half (16 weights -> 8 half2 pairs) of a Q5_K sub-block sb (0..7).
inline void dequant_q5_half_f16_host(const uint32_t qs4[4], const uint32_t qh4[4],
                                     uint32_t dsc_h2, uint32_t ndm_h2, int sb, int u, uint32_t wq[8]) {
    const uint32_t neg1024 = 0xE400E400u;
    for (int c = 0; c < 4; ++c) {
        const uint32_t h = qh4[c];
        const uint32_t hb = (sb <= 4 ? (h << (4 - sb)) : (h >> (sb - 4))) & 0x10101010u;
        const uint32_t v = ((qs4[c] >> (4 * u)) & 0x0F0F0F0Fu) | hb;
        const uint32_t a = pk_add_f16_host((v & 0x00FF00FFu) | 0x64006400u, neg1024);
        const uint32_t b = pk_add_f16_host(((v >> 8) & 0x00FF00FFu) | 0x64006400u, neg1024);
        wq[2 * c]     = pk_fma_f16_host(a, dsc_h2, ndm_h2);
        wq[2 * c + 1] = pk_fma_f16_host(b, dsc_h2, ndm_h2);
    }
}

// Exact CPU emulation of k_gl_w5_f16 for lane `lane` in a v4 Q5_K row group (W=44, g=1, nsb = K/256).
inline void w5_f16_row_host(const uint8_t * rg_v4, int lane, int nsb, const uint32_t * ylg, int nt, int W_TOT, float * out_cols) {
    const int ntl = gl_w4_ntl(nt);
    constexpr size_t SBS = 44 * 256;
    float wave_sum[GLW4_NT][8] = {};
    for (int wv = 0; wv < W_TOT; ++wv) {
        for (int j = wv; j < nsb; j += W_TOT) {
            const uint8_t * sb_p = rg_v4 + (size_t) j * SBS;
            uint32_t hdr[4], qh0[4], qh1[4];
            v4_ld_quad_host(sb_p, 0, lane, hdr);
            v4_ld_quad_host(sb_p, 1, lane, qh0);
            v4_ld_quad_host(sb_p, 2, lane, qh1);
            const float dx = f16_to_f32((uint16_t) (hdr[0] & 0xFFFFu));
            const float dy = f16_to_f32((uint16_t) (hdr[0] >> 16));
            uint32_t hacc[GLW4_NT] = {};
            const uint32_t * q = ylg + (size_t) j * 8 * (size_t) ntl * GLW4_REC_H;
            for (int p = 0; p < 4; ++p) {
                uint32_t qs0[4], qs1[4];
                v4_ld_quad_host(sb_p, 3 + 2 * p, lane, qs0);
                v4_ld_quad_host(sb_p, 4 + 2 * p, lane, qs1);
                for (int u = 0; u < 2; ++u) {
                    const int sb = 2 * p + u;
                    int sc = 0, mm = 0;
                    scale_min(hdr, sb, sc, mm);
                    const uint32_t dsc_h2 = pack_h2(dx * (float) sc, dx * (float) sc);
                    const uint32_t ndm_h2 = pack_h2(-(dy * (float) mm), -(dy * (float) mm));
                    uint32_t wq[8];
                    dequant_q5_half_f16_host(qs0, qh0, dsc_h2, ndm_h2, sb, u, wq);
                    for (int t = 0; t < nt; ++t) {
                        const uint32_t * yp = q + (size_t) (sb * ntl + t) * GLW4_REC_H;
                        for (int k = 0; k < 8; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                    }
                    dequant_q5_half_f16_host(qs1, qh1, dsc_h2, ndm_h2, sb, u, wq);
                    for (int t = 0; t < nt; ++t) {
                        const uint32_t * yp = q + (size_t) (sb * ntl + t) * GLW4_REC_H + 8;
                        for (int k = 0; k < 8; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                    }
                }
            }
            for (int t = 0; t < nt; ++t)
                wave_sum[t][wv] += f16_to_f32((uint16_t) (hacc[t] & 0xFFFFu)) + f16_to_f32((uint16_t) (hacc[t] >> 16));
        }
    }
    for (int t = 0; t < nt; ++t) out_cols[t] = reduce_waves_host(wave_sum[t], W_TOT);
}

// Dequantize one half (16 weights -> 8 half2 pairs) of a Q6_K sub-block (hs = 2*(sb&3), u = (sb>>1)&1).
inline void dequant_q6_half_f16_host(const uint32_t ql4[4], const uint32_t qh4[4],
                                     uint32_t s_h2, int hs, int u, uint32_t wq[8]) {
    const uint32_t neg1056 = 0xE420E420u;   // -(1024 + 32)
    for (int c = 0; c < 4; ++c) {
        const uint32_t h = qh4[c];
        const uint32_t hb = (hs <= 4 ? (h << (4 - hs)) : (h >> (hs - 4))) & 0x30303030u;
        const uint32_t v = ((ql4[c] >> (4 * u)) & 0x0F0F0F0Fu) | hb;
        const uint32_t a = pk_add_f16_host((v & 0x00FF00FFu) | 0x64006400u, neg1056);
        const uint32_t b = pk_add_f16_host(((v >> 8) & 0x00FF00FFu) | 0x64006400u, neg1056);
        wq[2 * c]     = pk_mul_f16_host(a, s_h2);
        wq[2 * c + 1] = pk_mul_f16_host(b, s_h2);
    }
}

// Exact CPU emulation of k_gl_w6_f16 for lane `lane` in a v4 Q6_K row group (W=105, g=2, nblk = 2*nsb_full + rem; handles rem=1 W_tail=53!).
inline void w6_f16_row_host(const uint8_t * rg_v4, int lane, int nsb_full, int rem, const uint32_t * ylg, int nt, int W_TOT, float * out_cols) {
    const int ntl = gl_w4_ntl(nt);
    constexpr size_t SBS = 105 * 256;
    const int nblk_even = 2 * nsb_full;
    const int nblk = nblk_even + rem;
    float wave_sum[GLW4_NT][8] = {};
    auto run_block = [&](const uint8_t * sb_p, int B, bool is_tail, int j, int wv) {
        auto ld_q = [&](int qidx, uint32_t out[4]) {
            if (is_tail) {
                const uint8_t * p = sb_p + (size_t) (4 * qidx) * 256 + (size_t) lane * 4;
                for (int k = 0; k < 4; ++k) out[k] = v4_ld_u32_host(p + (size_t) k * 256);
            } else {
                v4_ld_quad_host(sb_p, qidx, lane, out);
            }
        };
        uint32_t sc[4];
        float d = 0.0f;
        uint32_t w100 = 0u;
        if (B == 0) {
            ld_q(12, sc);
            const uint32_t dw = is_tail
                ? v4_ld_u32_host(sb_p + (size_t) 52 * 256 + (size_t) lane * 4)
                : v4_ld_u32_host(sb_p + (size_t) 13 * 1024 + (size_t) lane * 16);
            d = f16_to_f32((uint16_t) (dw & 0xFFFFu));
        } else {
            uint32_t scv[4];
            v4_ld_quad_host(sb_p, 25, lane, scv);
            const uint32_t w104 = v4_ld_u32_host(sb_p + (size_t) 26 * 1024 + (size_t) lane * 4);
            sc[0] = cut_u32_host(scv[0], scv[1]);
            sc[1] = cut_u32_host(scv[1], scv[2]);
            sc[2] = cut_u32_host(scv[2], scv[3]);
            sc[3] = cut_u32_host(scv[3], w104);
            d = f16_to_f32((uint16_t) (w104 >> 16));
            w100 = scv[0];
        }
        uint32_t hacc[GLW4_NT] = {};
        const uint32_t * q = ylg + (size_t) j * 8 * (size_t) ntl * GLW4_REC_H;
        for (int half128 = 0; half128 < 2; ++half128) {
            uint32_t qh0[4], qh1[4];
            if (B == 0) {
                ld_q(8 + 2 * half128, qh0);
                ld_q(9 + 2 * half128, qh1);
            } else {
                uint32_t h0[4], h1[4];
                v4_ld_quad_host(sb_p, 21 + 2 * half128, lane, h0);
                v4_ld_quad_host(sb_p, 22 + 2 * half128, lane, h1);
                const uint32_t hc = (half128 == 0) ? v4_ld_u32_host(sb_p + (size_t) 23 * 1024 + (size_t) lane * 16) : w100;
                qh0[0] = cut_u32_host(h0[0], h0[1]); qh0[1] = cut_u32_host(h0[1], h0[2]);
                qh0[2] = cut_u32_host(h0[2], h0[3]); qh0[3] = cut_u32_host(h0[3], h1[0]);
                qh1[0] = cut_u32_host(h1[0], h1[1]); qh1[1] = cut_u32_host(h1[1], h1[2]);
                qh1[2] = cut_u32_host(h1[2], h1[3]); qh1[3] = cut_u32_host(h1[3], hc);
            }
            for (int qh_idx = 0; qh_idx < 2; ++qh_idx) {
                const int p = 2 * half128 + qh_idx;
                uint32_t ql0[4], ql1[4];
                if (B == 0) {
                    ld_q(2 * p, ql0);
                    ld_q(2 * p + 1, ql1);
                } else {
                    uint32_t l0[4], l1[4];
                    v4_ld_quad_host(sb_p, 13 + 2 * p, lane, l0);
                    v4_ld_quad_host(sb_p, 14 + 2 * p, lane, l1);
                    const uint32_t lc = v4_ld_u32_host(sb_p + (size_t) (15 + 2 * p) * 1024 + (size_t) lane * 16);
                    ql0[0] = cut_u32_host(l0[0], l0[1]); ql0[1] = cut_u32_host(l0[1], l0[2]);
                    ql0[2] = cut_u32_host(l0[2], l0[3]); ql0[3] = cut_u32_host(l0[3], l1[0]);
                    ql1[0] = cut_u32_host(l1[0], l1[1]); ql1[1] = cut_u32_host(l1[1], l1[2]);
                    ql1[2] = cut_u32_host(l1[2], l1[3]); ql1[3] = cut_u32_host(l1[3], lc);
                }
                for (int u = 0; u < 2; ++u) {
                    const int sb = 4 * half128 + qh_idx + 2 * u;
                    const int hs = 2 * (sb & 3);
                    const uint32_t sc_w = sc[sb >> 1];
                    const int sc_lo = (int) (int8_t) ((sc_w >> ((sb & 1) * 16)) & 0xFFu);
                    const int sc_hi = (int) (int8_t) ((sc_w >> ((sb & 1) * 16 + 8)) & 0xFFu);
                    uint32_t wq[8];
                    const uint32_t s0_h2 = pack_h2(d * (float) sc_lo, d * (float) sc_lo);
                    dequant_q6_half_f16_host(ql0, qh0, s0_h2, hs, u, wq);
                    for (int t = 0; t < nt; ++t) {
                        const uint32_t * yp = q + (size_t) (sb * ntl + t) * GLW4_REC_H;
                        for (int k = 0; k < 8; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                    }
                    const uint32_t s1_h2 = pack_h2(d * (float) sc_hi, d * (float) sc_hi);
                    dequant_q6_half_f16_host(ql1, qh1, s1_h2, hs, u, wq);
                    for (int t = 0; t < nt; ++t) {
                        const uint32_t * yp = q + (size_t) (sb * ntl + t) * GLW4_REC_H + 8;
                        for (int k = 0; k < 8; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                    }
                }
            }
        }
        for (int t = 0; t < nt; ++t)
            wave_sum[t][wv] += f16_to_f32((uint16_t) (hacc[t] & 0xFFFFu)) + f16_to_f32((uint16_t) (hacc[t] >> 16));
    };
    for (int wv = 0; wv < W_TOT; ++wv) {
        if (wv >= nblk) continue;
        const int B = wv & 1;
        for (int j = wv; j < nblk_even; j += W_TOT) {
            run_block(rg_v4 + (size_t) (j >> 1) * SBS, B, false, j, wv);
        }
        if (rem && wv == (nblk_even % W_TOT)) {
            run_block(rg_v4 + (size_t) nsb_full * SBS, 0, true, nblk_even, wv);
        }
    }
    for (int t = 0; t < nt; ++t) out_cols[t] = reduce_waves_host(wave_sum[t], W_TOT);
}

// Dequantize 16 int8 Q8_0 weights (4 dwords) into 8 half2 pairs of exact (qs[i] / 128.0) via the 0x4800 - 9.0h trick.
inline void dequant_q8_half_f16_host(const uint32_t qs4[4], uint32_t wq[8]) {
    const uint32_t c80 = 0x80808080u;
    const uint32_t neg9 = 0xC880C880u;   // -9.0h
    for (int c = 0; c < 4; ++c) {
        const uint32_t q4 = qs4[c] ^ c80;
        const uint32_t a = (q4 & 0x00FF00FFu) | 0x48004800u;
        const uint32_t b = ((q4 >> 8) & 0x00FF00FFu) | 0x48004800u;
        wq[2 * c]     = pk_add_f16_host(a, neg9);
        wq[2 * c + 1] = pk_add_f16_host(b, neg9);
    }
}

// Exact CPU emulation of k_gl_w8_f16 for lane `lane` in a v4 Q8_0 row group (W=17, g=2, nsb = K/64).
inline void w8_f16_row_host(const uint8_t * rg_v4, int lane, int nsb, const uint32_t * ylg, int nt, int W_TOT, float * out_cols) {
    const int ntl = gl_w4_ntl(nt);
    constexpr size_t SBS = 17 * 256;
    float wave_sum[GLW4_NT][8] = {};
    for (int wv = 0; wv < W_TOT; ++wv) {
        for (int j = wv; j < nsb; j += W_TOT) {
            const uint8_t * sb_p = rg_v4 + (size_t) j * SBS;
            uint32_t a0[4], a1[4], b0[4], b1[4];
            v4_ld_quad_host(sb_p, 0, lane, a0);
            v4_ld_quad_host(sb_p, 1, lane, a1);
            v4_ld_quad_host(sb_p, 2, lane, b0);
            v4_ld_quad_host(sb_p, 3, lane, b1);
            const uint32_t b2 = v4_ld_u32_host(sb_p + 4096 + (size_t) lane * 4);
            const uint32_t * q = ylg + (size_t) j * 2 * (size_t) ntl * GLW4_REC_H;

            // Block 0 (bytes 0..33)
            {
                const float dw0 = f16_to_f32((uint16_t) (a0[0] & 0xFFFFu)) * 128.0f;
                const uint32_t qs0[4] = {cut_u32_host(a0[0], a0[1]), cut_u32_host(a0[1], a0[2]),
                                         cut_u32_host(a0[2], a0[3]), cut_u32_host(a0[3], a1[0])};
                const uint32_t qs1[4] = {cut_u32_host(a1[0], a1[1]), cut_u32_host(a1[1], a1[2]),
                                         cut_u32_host(a1[2], a1[3]), cut_u32_host(a1[3], b0[0])};
                uint32_t hacc[GLW4_NT] = {}, wq[8];
                dequant_q8_half_f16_host(qs0, wq);
                for (int t = 0; t < nt; ++t) {
                    const uint32_t * yp = q + (size_t) t * GLW4_REC_H;
                    for (int k = 0; k < 8; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                }
                dequant_q8_half_f16_host(qs1, wq);
                for (int t = 0; t < nt; ++t) {
                    const uint32_t * yp = q + (size_t) t * GLW4_REC_H + 8;
                    for (int k = 0; k < 8; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                }
                for (int t = 0; t < nt; ++t) {
                    const float s = f16_to_f32((uint16_t) (hacc[t] & 0xFFFFu)) + f16_to_f32((uint16_t) (hacc[t] >> 16));
                    wave_sum[t][wv] = std::fmaf(dw0, s, wave_sum[t][wv]);
                }
            }
            // Block 1 (bytes 34..67)
            {
                const float dw1 = f16_to_f32((uint16_t) (b0[0] >> 16)) * 128.0f;
                const uint32_t qs0[4] = {b0[1], b0[2], b0[3], b1[0]};
                const uint32_t qs1[4] = {b1[1], b1[2], b1[3], b2};
                uint32_t hacc[GLW4_NT] = {}, wq[8];
                dequant_q8_half_f16_host(qs0, wq);
                for (int t = 0; t < nt; ++t) {
                    const uint32_t * yp = q + (size_t) (ntl + t) * GLW4_REC_H;
                    for (int k = 0; k < 8; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                }
                dequant_q8_half_f16_host(qs1, wq);
                for (int t = 0; t < nt; ++t) {
                    const uint32_t * yp = q + (size_t) (ntl + t) * GLW4_REC_H + 8;
                    for (int k = 0; k < 8; ++k) hacc[t] = pk_fma_f16_host(wq[k], yp[k], hacc[t]);
                }
                for (int t = 0; t < nt; ++t) {
                    const float s = f16_to_f32((uint16_t) (hacc[t] & 0xFFFFu)) + f16_to_f32((uint16_t) (hacc[t] >> 16));
                    wave_sum[t][wv] = std::fmaf(dw1, s, wave_sum[t][wv]);
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) out_cols[t] = reduce_waves_host(wave_sum[t], W_TOT);
}

// Host fused SwiGLU -> packed GLW4_REC_H activation records (shared parity reference for Q5_K, Q6_K, Q8_0).
inline void pack_glu_to_w4y_h_host(const float * g_rows, const float * u_rows, int N, int nt, uint32_t * ylg_out) {
    const int ntl = gl_w4_ntl(nt);
    const int nb = N / 32;
    for (int b = 0; b < nb; ++b) {
        for (int t = 0; t < ntl; ++t) {
            uint32_t * dst = ylg_out + (size_t) (b * ntl + t) * GLW4_REC_H;
            if (t < nt) {
                float vals[32];
                for (int i = 0; i < 32; ++i) {
                    const float g = g_rows[(size_t) t * (size_t) N + (size_t) (b * 32 + i)];
                    const float u = u_rows[(size_t) t * (size_t) N + (size_t) (b * 32 + i)];
                    vals[i] = (g / (1.0f + std::exp(-g))) * u;
                }
                for (int c = 0; c < 8; ++c) {
                    dst[2 * c]     = pack_h2(vals[4 * c + 0], vals[4 * c + 2]);
                    dst[2 * c + 1] = pack_h2(vals[4 * c + 1], vals[4 * c + 3]);
                }
            } else {
                for (int w = 0; w < GLW4_REC_H; ++w) dst[w] = 0u;
            }
        }
    }
}
#endif // !__HIP_DEVICE_COMPILE__

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
// quantise 32 consecutive floats across 8 consecutive lanes (each lane c = 0..7 holds float4(4c..4c+3)) straight into
// k_gl_w4's activation record (b * ntl + t) * GLW4_REC (bit-identical to gl_q8_store + k_gl_w4y; zero cross-lane packing).
static __device__ __forceinline__ void store_f4(float4 v, uint32_t * __restrict__ ylg, int b, int t, int ntl, int nt, int c) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 8));
    const float d = amax / 127.0f;
    const int q0 = amax == 0.0f ? 0 : (int) (int8_t) roundf(v.x / d);
    const int q1 = amax == 0.0f ? 0 : (int) (int8_t) roundf(v.y / d);
    const int q2 = amax == 0.0f ? 0 : (int) (int8_t) roundf(v.z / d);
    const int q3 = amax == 0.0f ? 0 : (int) (int8_t) roundf(v.w / d);
    int sum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 8);
    const float dh = __half2float(__float2half(d));
    const uint32_t w0 = (uint32_t) (uint16_t) (int16_t) q0 | ((uint32_t) (uint16_t) (int16_t) q2 << 16);
    const uint32_t w1 = (uint32_t) (uint16_t) (int16_t) q1 | ((uint32_t) (uint16_t) (int16_t) q3 << 16);
    uint32_t * dst = ylg + (size_t) (b * ntl + t) * GLW4_REC;
    ((uint2 *) dst)[c] = make_uint2(w0, w1);
    if (c == 0) ((uint2 *) (dst + 16))[0] = make_uint2(__float_as_uint(dh), __float_as_uint(-(dh * (float) sum)));
    if (t == nt - 1 && ntl > nt) {
        uint32_t * pad = dst + GLW4_REC;
        ((uint2 *) pad)[c] = make_uint2(0u, 0u);
        if (c == 0) ((uint2 *) (pad + 16))[0] = make_uint2(0u, 0u);
    }
}

// quantise 32 consecutive floats across 32 consecutive lanes (lane l = 0..31 holds element l) straight into k_gl_w4's
// activation record (b * ntl + t) * GLW4_REC (bit-identical to gl_q8_store + k_gl_w4y).
static __device__ __forceinline__ void store_lane(float v, uint32_t * __restrict__ ylg, int b, int t, int ntl, int nt, int l) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int) (int8_t) roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    const float dh = __half2float(__float2half(d));
    const int q_hi = __shfl_xor(q, 2, 32);
    uint32_t * dst = ylg + (size_t) (b * ntl + t) * GLW4_REC;
    if ((l & 2) == 0) {
        const int w = ((l >> 2) << 1) | (l & 1);
        dst[w] = (uint32_t) (uint16_t) (int16_t) q | ((uint32_t) (uint16_t) (int16_t) q_hi << 16);
    } else if (l == 2) {
        dst[16] = __float_as_uint(dh);
    } else if (l == 3) {
        dst[17] = __float_as_uint(-(dh * (float) sum));
    }
    if (t == nt - 1 && ntl > nt) {
        uint32_t * pad = dst + GLW4_REC;
        if ((l & 2) == 0) pad[((l >> 2) << 1) | (l & 1)] = 0u;
        else if (l == 2) pad[16] = 0u;
        else if (l == 3) pad[17] = 0u;
    }
}

// quantise 32 consecutive floats across 16 consecutive lanes (lane c = 0..15 holds float2(2c, 2c+1)) straight into
// k_gl_w4's activation record (bit-identical to store_f4 / store_lane).
static __device__ __forceinline__ void store_f2(float2 v, uint32_t * __restrict__ ylg, int b, int t, int ntl, int nt, int c) {
    float amax = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 16));
    const float d = amax / 127.0f;
    const int q0 = amax == 0.0f ? 0 : (int) (int8_t) roundf(v.x / d);
    const int q1 = amax == 0.0f ? 0 : (int) (int8_t) roundf(v.y / d);
    int sum = q0 + q1;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 16);
    const float dh = __half2float(__float2half(d));
    const int q2 = __shfl_xor(q0, 1, 16);
    const int q3 = __shfl_xor(q1, 1, 16);
    uint32_t * dst = ylg + (size_t) (b * ntl + t) * GLW4_REC;
    if ((c & 1) == 0) {
        const uint32_t w0 = (uint32_t) (uint16_t) (int16_t) q0 | ((uint32_t) (uint16_t) (int16_t) q2 << 16);
        const uint32_t w1 = (uint32_t) (uint16_t) (int16_t) q1 | ((uint32_t) (uint16_t) (int16_t) q3 << 16);
        ((uint2 *) dst)[c >> 1] = make_uint2(w0, w1);
        if (c == 0) ((uint2 *) (dst + 16))[0] = make_uint2(__float_as_uint(dh), __float_as_uint(-(dh * (float) sum)));
    }
    if (t == nt - 1 && ntl > nt) {
        uint32_t * pad = dst + GLW4_REC;
        if ((c & 1) == 0) {
            ((uint2 *) pad)[c >> 1] = make_uint2(0u, 0u);
            if (c == 0) ((uint2 *) (pad + 16))[0] = make_uint2(0u, 0u);
        }
    }
}

// fp16 activation packers for k_gl_w4_f16: 16 half2 pairs (x[4c+o], x[4c+o+2]) per 32-element block, zero shuffles/scales.
static __device__ __forceinline__ void store_f4_h(float4 v, uint32_t * __restrict__ ylg, int b, int t, int ntl, int nt, int c) {
    const uint32_t w0 = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x, v.z));
    const uint32_t w1 = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.y, v.w));
    uint32_t * dst = ylg + (size_t) (b * ntl + t) * GLW4_REC_H;
    ((uint2 *) dst)[c] = make_uint2(w0, w1);
    if (t == nt - 1 && ntl > nt) ((uint2 *) (dst + GLW4_REC_H))[c] = make_uint2(0u, 0u);
}

static __device__ __forceinline__ void store_lane_h(float v, uint32_t * __restrict__ ylg, int b, int t, int ntl, int nt, int l) {
    const float v_hi = __shfl_xor(v, 2, 32);
    uint32_t * dst = ylg + (size_t) (b * ntl + t) * GLW4_REC_H;
    if ((l & 2) == 0) {
        const int w = ((l >> 2) << 1) | (l & 1);
        dst[w] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v, v_hi));
        if (t == nt - 1 && ntl > nt) dst[GLW4_REC_H + w] = 0u;
    }
}

static __device__ __forceinline__ void store_f2_h(float2 v, uint32_t * __restrict__ ylg, int b, int t, int ntl, int nt, int c) {
    const float v2x = __shfl_xor(v.x, 1, 16);
    const float v2y = __shfl_xor(v.y, 1, 16);
    uint32_t * dst = ylg + (size_t) (b * ntl + t) * GLW4_REC_H;
    if ((c & 1) == 0) {
        const uint32_t w0 = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x, v2x));
        const uint32_t w1 = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.y, v2y));
        ((uint2 *) dst)[c >> 1] = make_uint2(w0, w1);
        if (t == nt - 1 && ntl > nt) ((uint2 *) (dst + GLW4_REC_H))[c >> 1] = make_uint2(0u, 0u);
    }
}
#endif

} // namespace glw4
} // namespace g9
