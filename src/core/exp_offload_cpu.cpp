#include "exp_offload_cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && (defined(__GNUC__) || defined(__clang__))
#define G9_CPU_HAS_X86_AVX2_TARGET 1
#include <immintrin.h>
#else
#define G9_CPU_HAS_X86_AVX2_TARGET 0
#endif

namespace g9 {

namespace {

constexpr int kMaxUnionCols = 8;

inline float bits_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint32_t f32_to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// E2M1 table matching nemochonk.hip e2m1_hi4 (v_perm_b32 LUT):
// positive: 0, 0.5, 1, 1.5, 2, 3, 4, 6; negative: -0, -0.5, -1, -1.5, -2, -3, -4, -6.
alignas(64) constexpr float kE2M1F32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline void * aligned_host_alloc(size_t bytes) {
    const size_t sz = (bytes + 63u) & ~(size_t) 63u;
    void * p = nullptr;
    if (posix_memalign(&p, 64, sz ? sz : 64) != 0) throw std::bad_alloc();
    return p;
}

inline void aligned_host_free(void * p) {
    std::free(p);
}

inline size_t align64(size_t n) { return (n + 63u) & ~(size_t) 63u; }

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

// ---- K-quant 6-bit scale/min decoding (exact match to ggml & vecdotq.cuh) ----
inline void decode_q45_scales(const uint8_t * scales, int sc[8], int mn[8]) {
    for (int i = 0; i < 4; ++i) {
        sc[i] = scales[i] & 63;
        mn[i] = scales[i + 4] & 63;
    }
    for (int i = 4; i < 8; ++i) {
        sc[i] = (scales[i + 4] & 0x0F) | ((scales[i - 4] >> 6) << 4);
        mn[i] = (scales[i + 4] >> 4) | ((scales[i] >> 6) << 4);
    }
}

// ---- v4 lane extraction helpers ----
inline void v4_extract_q4k(const uint8_t * sb, int lane, uint8_t out[144]) {
    for (int q = 0; q < 9; ++q) {
        std::memcpy(out + q * 16, sb + q * 1024 + lane * 16, 16);
    }
}

inline void v4_extract_q5k(const uint8_t * sb, int lane, uint8_t out[176]) {
    for (int q = 0; q < 11; ++q) {
        std::memcpy(out + q * 16, sb + q * 1024 + lane * 16, 16);
    }
}

inline void v4_extract_q6k_pair(const uint8_t * sb, int lane, uint8_t out[420]) {
    for (int q = 0; q < 26; ++q) {
        std::memcpy(out + q * 16, sb + q * 1024 + lane * 16, 16);
    }
    std::memcpy(out + 416, sb + 26 * 1024 + lane * 4, 4);
}

inline void v4_extract_q6k_tail(const uint8_t * sb, int lane, uint8_t out[210]) {
    for (int w = 0; w < 52; ++w) {
        std::memcpy(out + w * 4, sb + w * 256 + lane * 4, 4);
    }
    std::memcpy(out + 208, sb + 52 * 256 + lane * 4, 2);
}

// ---- Portable scalar kernels ----

template <int NC>
void mx4_rg_portable_nc(const uint8_t * rg_p, int nsb,
                        const float * x_cols, int K, int n_cols,
                        float * acc_64xC) {
    const int nc = NC > 0 ? NC : n_cols;
    std::memset(acc_64xC, 0, (size_t) 64 * (size_t) nc * sizeof(float));
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t * sbp = rg_p + (size_t) sb * CPU_MX4_SB_BYTES;
        const uint8_t * ep = sbp + 4 * 1024;
        for (int b = 0; b < 4; ++b) {
            const uint8_t * qp = sbp + (size_t) b * 1024;
            const int k_off = sb * 128 + b * 32;
            for (int lane = 0; lane < 64; ++lane) {
                const uint8_t * qs = qp + lane * 16;
                const float sc = cpu_e8m0_to_f32(ep[lane * 4 + b]);
                float w[32];
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = qs[j];
                    w[j]      = kE2M1F32[byte & 0x0F];
                    w[j + 16] = kE2M1F32[byte >> 4];
                }
                float * dst = acc_64xC + lane * nc;
                for (int c = 0; c < nc; ++c) {
                    const float * xc = x_cols + (size_t) c * K + k_off;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        s0 += w[j]      * xc[j];
                        s1 += w[j + 8]  * xc[j + 8];
                        s2 += w[j + 16] * xc[j + 16];
                        s3 += w[j + 24] * xc[j + 24];
                    }
                    dst[c] += sc * ((s0 + s1) + (s2 + s3));
                }
            }
        }
    }
}

void mx4_rg_portable(const uint8_t * rg_p, int nsb,
                     const float * x_cols, int K, int n_cols,
                     float * acc_64xC) {
    switch (n_cols) {
        case 1: mx4_rg_portable_nc<1>(rg_p, nsb, x_cols, K, 1, acc_64xC); break;
        case 2: mx4_rg_portable_nc<2>(rg_p, nsb, x_cols, K, 2, acc_64xC); break;
        case 4: mx4_rg_portable_nc<4>(rg_p, nsb, x_cols, K, 4, acc_64xC); break;
        case 8: mx4_rg_portable_nc<8>(rg_p, nsb, x_cols, K, 8, acc_64xC); break;
        default: mx4_rg_portable_nc<0>(rg_p, nsb, x_cols, K, n_cols, acc_64xC); break;
    }
}

void q4k_block_dots_portable(const uint8_t * blk, const CpuBlockQ8_1 * y_cols,
                             int y_stride, int blk_idx, int n_cols, float * acc) {
    uint16_t d_h, dmin_h;
    std::memcpy(&d_h, blk, 2);
    std::memcpy(&dmin_h, blk + 2, 2);
    const float d = cpu_fp16_to_fp32(d_h);
    const float dmin = cpu_fp16_to_fp32(dmin_h);
    int sc[8], mn[8];
    decode_q45_scales(blk + 4, sc, mn);
    const uint8_t * qs = blk + 16;

    float sumf_d[kMaxUnionCols] = {};
    float sumf_m[kMaxUnionCols] = {};
    for (int p = 0; p < 4; ++p) {
        const uint8_t * qsp = qs + p * 32;
        uint8_t lo[32], hi[32];
        for (int k = 0; k < 32; ++k) {
            lo[k] = qsp[k] & 0x0F;
            hi[k] = qsp[k] >> 4;
        }
        const int i0 = 2 * p, i1 = 2 * p + 1;
        for (int c = 0; c < n_cols; ++c) {
            const CpuBlockQ8_1 & y0 = y_cols[(size_t) c * y_stride + blk_idx * 8 + i0];
            const CpuBlockQ8_1 & y1 = y_cols[(size_t) c * y_stride + blk_idx * 8 + i1];
            int32_t dot0 = 0, dot1 = 0;
            for (int k = 0; k < 32; ++k) {
                dot0 += (int32_t) lo[k] * (int32_t) y0.qs[k];
                dot1 += (int32_t) hi[k] * (int32_t) y1.qs[k];
            }
            sumf_d[c] += y0.d * (float) (dot0 * sc[i0]) + y1.d * (float) (dot1 * sc[i1]);
            sumf_m[c] += y0.d * (float) (y0.sum * mn[i0]) + y1.d * (float) (y1.sum * mn[i1]);
        }
    }
    for (int c = 0; c < n_cols; ++c) {
        acc[c] += d * sumf_d[c] - dmin * sumf_m[c];
    }
}

void q5k_block_dots_portable(const uint8_t * blk, const CpuBlockQ8_1 * y_cols,
                             int y_stride, int blk_idx, int n_cols, float * acc) {
    uint16_t d_h, dmin_h;
    std::memcpy(&d_h, blk, 2);
    std::memcpy(&dmin_h, blk + 2, 2);
    const float d = cpu_fp16_to_fp32(d_h);
    const float dmin = cpu_fp16_to_fp32(dmin_h);
    int sc[8], mn[8];
    decode_q45_scales(blk + 4, sc, mn);
    const uint8_t * qh = blk + 16;
    const uint8_t * qs = blk + 48;

    float sumf_d[kMaxUnionCols] = {};
    float sumf_m[kMaxUnionCols] = {};
    for (int p = 0; p < 4; ++p) {
        const uint8_t * qsp = qs + p * 32;
        uint8_t q0[32], q1[32];
        const int s0 = 2 * p, s1 = 2 * p + 1;
        for (int k = 0; k < 32; ++k) {
            q0[k] = (uint8_t) ((qsp[k] & 0x0F) | (((qh[k] >> s0) & 1u) << 4));
            q1[k] = (uint8_t) ((qsp[k] >> 4)   | (((qh[k] >> s1) & 1u) << 4));
        }
        for (int c = 0; c < n_cols; ++c) {
            const CpuBlockQ8_1 & y0 = y_cols[(size_t) c * y_stride + blk_idx * 8 + s0];
            const CpuBlockQ8_1 & y1 = y_cols[(size_t) c * y_stride + blk_idx * 8 + s1];
            int32_t dot0 = 0, dot1 = 0;
            for (int k = 0; k < 32; ++k) {
                dot0 += (int32_t) q0[k] * (int32_t) y0.qs[k];
                dot1 += (int32_t) q1[k] * (int32_t) y1.qs[k];
            }
            sumf_d[c] += y0.d * (float) (dot0 * sc[s0]) + y1.d * (float) (dot1 * sc[s1]);
            sumf_m[c] += y0.d * (float) (y0.sum * mn[s0]) + y1.d * (float) (y1.sum * mn[s1]);
        }
    }
    for (int c = 0; c < n_cols; ++c) {
        acc[c] += d * sumf_d[c] - dmin * sumf_m[c];
    }
}

void q6k_block_dots_portable(const uint8_t * blk, const CpuBlockQ8_1 * y_cols,
                             int y_stride, int blk_idx, int n_cols, float * acc) {
    const uint8_t * ql = blk;
    const uint8_t * qh = blk + 128;
    const int8_t * scales = reinterpret_cast<const int8_t *>(blk + 192);
    uint16_t d_h;
    std::memcpy(&d_h, blk + 208, 2);
    const float d = cpu_fp16_to_fp32(d_h);

    float sumf[kMaxUnionCols] = {};
    for (int h = 0; h < 2; ++h) {
        const uint8_t * qlh = ql + h * 64;
        const uint8_t * qhh = qh + h * 32;
        const int8_t * sch = scales + h * 8;
        int8_t q[4][32];
        for (int l = 0; l < 32; ++l) {
            q[0][l] = (int8_t) ((int) ((qlh[l] & 0x0F)      | (((qhh[l] >> 0) & 3u) << 4)) - 32);
            q[1][l] = (int8_t) ((int) ((qlh[l + 32] & 0x0F) | (((qhh[l] >> 2) & 3u) << 4)) - 32);
            q[2][l] = (int8_t) ((int) ((qlh[l] >> 4)        | (((qhh[l] >> 4) & 3u) << 4)) - 32);
            q[3][l] = (int8_t) ((int) ((qlh[l + 32] >> 4)   | (((qhh[l] >> 6) & 3u) << 4)) - 32);
        }
        for (int c = 0; c < n_cols; ++c) {
            const CpuBlockQ8_1 * yh = y_cols + (size_t) c * y_stride + blk_idx * 8 + h * 4;
            for (int g = 0; g < 4; ++g) {
                int32_t dot_lo = 0, dot_hi = 0;
                for (int l = 0; l < 16; ++l) {
                    dot_lo += (int32_t) q[g][l]      * (int32_t) yh[g].qs[l];
                    dot_hi += (int32_t) q[g][l + 16] * (int32_t) yh[g].qs[l + 16];
                }
                sumf[c] += yh[g].d * (float) (dot_lo * (int32_t) sch[2 * g] + dot_hi * (int32_t) sch[2 * g + 1]);
            }
        }
    }
    for (int c = 0; c < n_cols; ++c) {
        acc[c] += d * sumf[c];
    }
}

// ---- Runtime-dispatched x86-64 AVX2/FMA & AVX-512F/BW/VL kernels (RUBY_PORTABLE safe) ----
#if G9_CPU_HAS_X86_AVX2_TARGET

__attribute__((target("avx2,fma")))
inline float e8m0_half_f32_avx2(uint8_t x) {
    const uint32_t bits = (uint32_t) x << 23;
    const uint32_t clamped = bits > 0x00400000u ? bits : 0x00400000u;
    float sc;
    std::memcpy(&sc, &clamped, 4);
    return 0.5f * sc;
}

__attribute__((target("avx2,fma")))
inline float hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
inline int32_t hsum256_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
inline int32_t dot_u8_i8_32_avx2(__m256i u, __m256i q8) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i prod16 = _mm256_maddubs_epi16(u, q8);
    const __m256i sum32 = _mm256_madd_epi16(prod16, ones);
    return hsum256_epi32(sum32);
}

template <int NC>
__attribute__((target("avx2,fma")))
void mx4_rg_avx2_nc(const uint8_t * rg_p, int nsb,
                    const float * x_cols, int K, int n_cols,
                    float * acc_64xC) {
    const int nc = NC > 0 ? NC : n_cols;
    std::memset(acc_64xC, 0, (size_t) 64 * (size_t) nc * sizeof(float));
    // Exact 2x E2M1 LUT in signed int8: multiplying block dot by 0.5f * e8m0 is bit-exact.
    const __m128i lut2x = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t * sbp = rg_p + (size_t) sb * CPU_MX4_SB_BYTES;
        const uint8_t * ep = sbp + 4 * 1024;
        for (int b = 0; b < 4; ++b) {
            const uint8_t * qp = sbp + (size_t) b * 1024;
            const int k_off = sb * 128 + b * 32;
            __m256 x0[kMaxUnionCols], x1[kMaxUnionCols], x2[kMaxUnionCols], x3[kMaxUnionCols];
            for (int c = 0; c < nc; ++c) {
                const float * xc = x_cols + (size_t) c * K + k_off;
                x0[c] = _mm256_loadu_ps(xc + 0);
                x1[c] = _mm256_loadu_ps(xc + 8);
                x2[c] = _mm256_loadu_ps(xc + 16);
                x3[c] = _mm256_loadu_ps(xc + 24);
            }
            for (int lane = 0; lane < 64; ++lane) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qp + lane * 16));
                const __m128i lo_i8 = _mm_shuffle_epi8(lut2x, _mm_and_si128(raw, mask_lo));
                const __m128i hi_i8 = _mm_shuffle_epi8(lut2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));

                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
                const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

                const float half_sc = e8m0_half_f32_avx2(ep[lane * 4 + b]);
                float * dst = acc_64xC + lane * nc;
                for (int c = 0; c < nc; ++c) {
                    __m256 s0 = _mm256_mul_ps(w0, x0[c]);
                    __m256 s1 = _mm256_mul_ps(w1, x1[c]);
                    s0 = _mm256_fmadd_ps(w2, x2[c], s0);
                    s1 = _mm256_fmadd_ps(w3, x3[c], s1);
                    dst[c] += half_sc * hsum256_ps(_mm256_add_ps(s0, s1));
                }
            }
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline float e8m0_half_f32_avx512(uint8_t x) {
    const uint32_t bits = (uint32_t) x << 23;
    const uint32_t clamped = bits > 0x00400000u ? bits : 0x00400000u;
    float sc;
    std::memcpy(&sc, &clamped, 4);
    return 0.5f * sc;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline float hsum512_ps(__m512 v) {
    // Pure AVX-512F reduction (no AVX-512DQ needed): extract upper 256b via extractf64x4.
    const __m256 lo = _mm512_castps512_ps256(v);
    const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
    const __m256 s256 = _mm256_add_ps(lo, hi);
    const __m128 s128_lo = _mm256_castps256_ps128(s256);
    const __m128 s128_hi = _mm256_extractf128_ps(s256, 1);
    __m128 s = _mm_add_ps(s128_lo, s128_hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// AVX-512F/BW/VL MX4 row-group matvec: processes 4 lanes (1 full 64B cache line) per iteration via
// 512-bit vpshufb E2M1 LUT + 16-wide FP32 FMA, deferring horizontal reduction outside the K loop for NC <= 4.
template <int NC>
__attribute__((target("avx512f,avx512bw,avx512vl")))
void mxfp4_matvec_row_avx512_nc(const uint8_t * rg_p, int nsb,
                                const float * x_cols, int K, int n_cols,
                                float * acc_64xC) {
    const int nc = NC > 0 ? NC : n_cols;
    const __m128i lut2x_128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m512i lut2x_512 = _mm512_broadcast_i32x4(lut2x_128);
    const __m512i mask_lo_512 = _mm512_set1_epi8(0x0F);

    if constexpr (NC >= 1 && NC <= 4) {
        alignas(64) __m512 acc_v[64][NC];
        const __m512 z = _mm512_setzero_ps();
        for (int lane = 0; lane < 64; ++lane) {
            for (int c = 0; c < NC; ++c) acc_v[lane][c] = z;
        }

        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t * sbp = rg_p + (size_t) sb * CPU_MX4_SB_BYTES;
            const uint8_t * ep = sbp + 4 * 1024;
            for (int b = 0; b < 4; ++b) {
                const uint8_t * qp = sbp + (size_t) b * 1024;
                const int k_off = sb * 128 + b * 32;
                __m512 x_lo[NC], x_hi[NC];
                for (int c = 0; c < NC; ++c) {
                    const float * xc = x_cols + (size_t) c * K + k_off;
                    x_lo[c] = _mm512_loadu_ps(xc + 0);
                    x_hi[c] = _mm512_loadu_ps(xc + 16);
                }
                for (int lane = 0; lane < 64; lane += 4) {
                    const __m512i raw4 = _mm512_loadu_si512(reinterpret_cast<const void *>(qp + lane * 16));
                    const __m512i lo4 = _mm512_shuffle_epi8(lut2x_512, _mm512_and_si512(raw4, mask_lo_512));
                    const __m512i hi4 = _mm512_shuffle_epi8(lut2x_512, _mm512_and_si512(_mm512_srli_epi16(raw4, 4), mask_lo_512));

                    const __m128i lo_arr[4] = {
                        _mm512_castsi512_si128(lo4),
                        _mm512_extracti32x4_epi32(lo4, 1),
                        _mm512_extracti32x4_epi32(lo4, 2),
                        _mm512_extracti32x4_epi32(lo4, 3),
                    };
                    const __m128i hi_arr[4] = {
                        _mm512_castsi512_si128(hi4),
                        _mm512_extracti32x4_epi32(hi4, 1),
                        _mm512_extracti32x4_epi32(hi4, 2),
                        _mm512_extracti32x4_epi32(hi4, 3),
                    };
                    for (int k = 0; k < 4; ++k) {
                        const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_arr[k]));
                        const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_arr[k]));
                        const __m512 sc_v = _mm512_set1_ps(e8m0_half_f32_avx512(ep[(lane + k) * 4 + b]));
                        for (int c = 0; c < NC; ++c) {
                            const __m512 prod = _mm512_fmadd_ps(w_hi, x_hi[c], _mm512_mul_ps(w_lo, x_lo[c]));
                            acc_v[lane + k][c] = _mm512_fmadd_ps(sc_v, prod, acc_v[lane + k][c]);
                        }
                    }
                }
            }
        }
        for (int lane = 0; lane < 64; ++lane) {
            float * dst = acc_64xC + lane * NC;
            for (int c = 0; c < NC; ++c) dst[c] = hsum512_ps(acc_v[lane][c]);
        }
    } else {
        std::memset(acc_64xC, 0, (size_t) 64 * (size_t) nc * sizeof(float));
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t * sbp = rg_p + (size_t) sb * CPU_MX4_SB_BYTES;
            const uint8_t * ep = sbp + 4 * 1024;
            for (int b = 0; b < 4; ++b) {
                const uint8_t * qp = sbp + (size_t) b * 1024;
                const int k_off = sb * 128 + b * 32;
                __m512 x_lo[kMaxUnionCols], x_hi[kMaxUnionCols];
                for (int c = 0; c < nc; ++c) {
                    const float * xc = x_cols + (size_t) c * K + k_off;
                    x_lo[c] = _mm512_loadu_ps(xc + 0);
                    x_hi[c] = _mm512_loadu_ps(xc + 16);
                }
                for (int lane = 0; lane < 64; lane += 4) {
                    const __m512i raw4 = _mm512_loadu_si512(reinterpret_cast<const void *>(qp + lane * 16));
                    const __m512i lo4 = _mm512_shuffle_epi8(lut2x_512, _mm512_and_si512(raw4, mask_lo_512));
                    const __m512i hi4 = _mm512_shuffle_epi8(lut2x_512, _mm512_and_si512(_mm512_srli_epi16(raw4, 4), mask_lo_512));

                    const __m128i lo_arr[4] = {
                        _mm512_castsi512_si128(lo4),
                        _mm512_extracti32x4_epi32(lo4, 1),
                        _mm512_extracti32x4_epi32(lo4, 2),
                        _mm512_extracti32x4_epi32(lo4, 3),
                    };
                    const __m128i hi_arr[4] = {
                        _mm512_castsi512_si128(hi4),
                        _mm512_extracti32x4_epi32(hi4, 1),
                        _mm512_extracti32x4_epi32(hi4, 2),
                        _mm512_extracti32x4_epi32(hi4, 3),
                    };
                    for (int k = 0; k < 4; ++k) {
                        const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_arr[k]));
                        const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_arr[k]));
                        const float half_sc = e8m0_half_f32_avx512(ep[(lane + k) * 4 + b]);
                        float * dst = acc_64xC + (lane + k) * nc;
                        for (int c = 0; c < nc; ++c) {
                            const __m512 prod = _mm512_fmadd_ps(w_hi, x_hi[c], _mm512_mul_ps(w_lo, x_lo[c]));
                            dst[c] += half_sc * hsum512_ps(prod);
                        }
                    }
                }
            }
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
void mxfp4_matvec_row_avx512(const uint8_t * rg_p, int nsb,
                             const float * x_cols, int K, int n_cols,
                             float * acc_64xC) {
    switch (n_cols) {
        case 1: mxfp4_matvec_row_avx512_nc<1>(rg_p, nsb, x_cols, K, 1, acc_64xC); break;
        case 2: mxfp4_matvec_row_avx512_nc<2>(rg_p, nsb, x_cols, K, 2, acc_64xC); break;
        case 4: mxfp4_matvec_row_avx512_nc<4>(rg_p, nsb, x_cols, K, 4, acc_64xC); break;
        case 8: mxfp4_matvec_row_avx512_nc<8>(rg_p, nsb, x_cols, K, 8, acc_64xC); break;
        default: mxfp4_matvec_row_avx512_nc<0>(rg_p, nsb, x_cols, K, n_cols, acc_64xC); break;
    }
}

__attribute__((target("avx2,fma")))
void mx4_rg_avx2(const uint8_t * rg_p, int nsb,
                 const float * x_cols, int K, int n_cols,
                 float * acc_64xC) {
    switch (n_cols) {
        case 1: mx4_rg_avx2_nc<1>(rg_p, nsb, x_cols, K, 1, acc_64xC); break;
        case 2: mx4_rg_avx2_nc<2>(rg_p, nsb, x_cols, K, 2, acc_64xC); break;
        case 4: mx4_rg_avx2_nc<4>(rg_p, nsb, x_cols, K, 4, acc_64xC); break;
        case 8: mx4_rg_avx2_nc<8>(rg_p, nsb, x_cols, K, 8, acc_64xC); break;
        default: mx4_rg_avx2_nc<0>(rg_p, nsb, x_cols, K, n_cols, acc_64xC); break;
    }
}

__attribute__((target("avx2,fma")))
void q4k_block_dots_avx2(const uint8_t * blk, const CpuBlockQ8_1 * y_cols,
                         int y_stride, int blk_idx, int n_cols, float * acc) {
    uint16_t d_h, dmin_h;
    std::memcpy(&d_h, blk, 2);
    std::memcpy(&dmin_h, blk + 2, 2);
    const float d = cpu_fp16_to_fp32(d_h);
    const float dmin = cpu_fp16_to_fp32(dmin_h);
    int sc[8], mn[8];
    decode_q45_scales(blk + 4, sc, mn);
    const uint8_t * qs = blk + 16;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    float sumf_d[kMaxUnionCols] = {};
    float sumf_m[kMaxUnionCols] = {};
    for (int p = 0; p < 4; ++p) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs + p * 32));
        const __m256i lo = _mm256_and_si256(raw, mask_lo);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo);
        const int i0 = 2 * p, i1 = 2 * p + 1;
        for (int c = 0; c < n_cols; ++c) {
            const CpuBlockQ8_1 & y0 = y_cols[(size_t) c * y_stride + blk_idx * 8 + i0];
            const CpuBlockQ8_1 & y1 = y_cols[(size_t) c * y_stride + blk_idx * 8 + i1];
            const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y0.qs));
            const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y1.qs));
            const int32_t dot0 = dot_u8_i8_32_avx2(lo, q8_0);
            const int32_t dot1 = dot_u8_i8_32_avx2(hi, q8_1);
            sumf_d[c] += y0.d * (float) (dot0 * sc[i0]) + y1.d * (float) (dot1 * sc[i1]);
            sumf_m[c] += y0.d * (float) (y0.sum * mn[i0]) + y1.d * (float) (y1.sum * mn[i1]);
        }
    }
    for (int c = 0; c < n_cols; ++c) {
        acc[c] += d * sumf_d[c] - dmin * sumf_m[c];
    }
}

__attribute__((target("avx2,fma")))
void q5k_block_dots_avx2(const uint8_t * blk, const CpuBlockQ8_1 * y_cols,
                         int y_stride, int blk_idx, int n_cols, float * acc) {
    uint16_t d_h, dmin_h;
    std::memcpy(&d_h, blk, 2);
    std::memcpy(&dmin_h, blk + 2, 2);
    const float d = cpu_fp16_to_fp32(d_h);
    const float dmin = cpu_fp16_to_fp32(dmin_h);
    int sc[8], mn[8];
    decode_q45_scales(blk + 4, sc, mn);
    const __m256i qh_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk + 16));
    const uint8_t * qs = blk + 48;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i bit_hi = _mm256_set1_epi8(0x10);

    float sumf_d[kMaxUnionCols] = {};
    float sumf_m[kMaxUnionCols] = {};
    for (int p = 0; p < 4; ++p) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs + p * 32));
        const int s0 = 2 * p, s1 = 2 * p + 1;
        const __m256i h0 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(qh_raw, s0), 4), bit_hi);
        const __m256i h1 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(qh_raw, s1), 4), bit_hi);
        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(raw, mask_lo), h0);
        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo), h1);
        for (int c = 0; c < n_cols; ++c) {
            const CpuBlockQ8_1 & y0 = y_cols[(size_t) c * y_stride + blk_idx * 8 + s0];
            const CpuBlockQ8_1 & y1 = y_cols[(size_t) c * y_stride + blk_idx * 8 + s1];
            const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y0.qs));
            const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y1.qs));
            const int32_t dot0 = dot_u8_i8_32_avx2(q0, q8_0);
            const int32_t dot1 = dot_u8_i8_32_avx2(q1, q8_1);
            sumf_d[c] += y0.d * (float) (dot0 * sc[s0]) + y1.d * (float) (dot1 * sc[s1]);
            sumf_m[c] += y0.d * (float) (y0.sum * mn[s0]) + y1.d * (float) (y1.sum * mn[s1]);
        }
    }
    for (int c = 0; c < n_cols; ++c) {
        acc[c] += d * sumf_d[c] - dmin * sumf_m[c];
    }
}

__attribute__((target("avx2,fma")))
inline void q6k_dot16_pair_avx2(__m256i u6, __m256i q8, int32_t & dot_lo, int32_t & dot_hi) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i c32 = _mm256_set1_epi8(32);
    // u6 in [0..63], q8 in [-127..127]: maddubs exact without saturation; subtract 32*sum(q8) per 16-lane half.
    const __m256i p_u = _mm256_madd_epi16(_mm256_maddubs_epi16(u6, q8), ones16);
    const __m256i p_32 = _mm256_madd_epi16(_mm256_maddubs_epi16(c32, q8), ones16);
    const __m256i diff = _mm256_sub_epi32(p_u, p_32);
    __m128i lo = _mm256_castsi256_si128(diff);
    __m128i hi = _mm256_extracti128_si256(diff, 1);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    hi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, _MM_SHUFFLE(1, 0, 3, 2)));
    hi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, _MM_SHUFFLE(2, 3, 0, 1)));
    dot_lo = _mm_cvtsi128_si32(lo);
    dot_hi = _mm_cvtsi128_si32(hi);
}

__attribute__((target("avx2,fma")))
void q6k_block_dots_avx2(const uint8_t * blk, const CpuBlockQ8_1 * y_cols,
                         int y_stride, int blk_idx, int n_cols, float * acc) {
    const uint8_t * ql = blk;
    const uint8_t * qh = blk + 128;
    const int8_t * scales = reinterpret_cast<const int8_t *>(blk + 192);
    uint16_t d_h;
    std::memcpy(&d_h, blk + 208, 2);
    const float d = cpu_fp16_to_fp32(d_h);
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i mask_hi = _mm256_set1_epi8(0x30);

    float sumf[kMaxUnionCols] = {};
    for (int h = 0; h < 2; ++h) {
        const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + h * 64));
        const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + h * 64 + 32));
        const __m256i qhh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh + h * 32));
        const int8_t * sch = scales + h * 8;

        const __m256i u0 = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_and_si256(_mm256_slli_epi16(qhh, 4), mask_hi));
        const __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_and_si256(_mm256_slli_epi16(qhh, 2), mask_hi));
        const __m256i u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo), _mm256_and_si256(qhh, mask_hi));
        const __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo), _mm256_and_si256(_mm256_srli_epi16(qhh, 2), mask_hi));
        const __m256i ug[4] = {u0, u1, u2, u3};

        for (int c = 0; c < n_cols; ++c) {
            const CpuBlockQ8_1 * yh = y_cols + (size_t) c * y_stride + blk_idx * 8 + h * 4;
            for (int g = 0; g < 4; ++g) {
                const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(yh[g].qs));
                int32_t dot_lo = 0, dot_hi = 0;
                q6k_dot16_pair_avx2(ug[g], q8, dot_lo, dot_hi);
                sumf[c] += yh[g].d * (float) (dot_lo * (int32_t) sch[2 * g] + dot_hi * (int32_t) sch[2 * g + 1]);
            }
        }
    }
    for (int c = 0; c < n_cols; ++c) {
        acc[c] += d * sumf[c];
    }
}

#endif // G9_CPU_HAS_X86_AVX2_TARGET

enum class Mx4Simd { Portable, Avx2, Avx512 };

Mx4Simd pick_mx4_simd(bool force_portable) {
    if (force_portable) return Mx4Simd::Portable;
    const char * no_simd = std::getenv("G9_CPU_NO_SIMD");
    if (no_simd && *no_simd && std::atoi(no_simd) != 0) return Mx4Simd::Portable;
    const char * no_512 = std::getenv("G9_CPU_NO_AVX512");
    if (!(no_512 && *no_512 && std::atoi(no_512) != 0) && cpu_tier_has_avx512()) return Mx4Simd::Avx512;
    if (cpu_tier_has_avx2()) return Mx4Simd::Avx2;
    return Mx4Simd::Portable;
}

void mx4_rg_dispatch(const uint8_t * rg_p, int nsb,
                     const float * x_cols, int K, int n_cols,
                     float * acc_64xC, Mx4Simd simd) {
#if G9_CPU_HAS_X86_AVX2_TARGET
    if (simd == Mx4Simd::Avx512) { mxfp4_matvec_row_avx512(rg_p, nsb, x_cols, K, n_cols, acc_64xC); return; }
    if (simd == Mx4Simd::Avx2)   { mx4_rg_avx2(rg_p, nsb, x_cols, K, n_cols, acc_64xC); return; }
#else
    (void) simd;
#endif
    mx4_rg_portable(rg_p, nsb, x_cols, K, n_cols, acc_64xC);
}

void kquant_block_dispatch(ggml_type type, const uint8_t * blk, const CpuBlockQ8_1 * y_cols,
                           int y_stride, int blk_idx, int n_cols, float * acc, bool use_avx2) {
#if G9_CPU_HAS_X86_AVX2_TARGET
    if (use_avx2) {
        if (type == GGML_TYPE_Q4_K) { q4k_block_dots_avx2(blk, y_cols, y_stride, blk_idx, n_cols, acc); return; }
        if (type == GGML_TYPE_Q5_K) { q5k_block_dots_avx2(blk, y_cols, y_stride, blk_idx, n_cols, acc); return; }
        if (type == GGML_TYPE_Q6_K) { q6k_block_dots_avx2(blk, y_cols, y_stride, blk_idx, n_cols, acc); return; }
    }
#else
    (void) use_avx2;
#endif
    if (type == GGML_TYPE_Q4_K) q4k_block_dots_portable(blk, y_cols, y_stride, blk_idx, n_cols, acc);
    else if (type == GGML_TYPE_Q5_K) q5k_block_dots_portable(blk, y_cols, y_stride, blk_idx, n_cols, acc);
    else if (type == GGML_TYPE_Q6_K) q6k_block_dots_portable(blk, y_cols, y_stride, blk_idx, n_cols, acc);
    else throw std::runtime_error("exp_offload_cpu: unsupported K-quant type");
}

void kquant_rg_eval(const V4Layout & L, const uint8_t * mat_w, int64_t rg,
                    const CpuBlockQ8_1 * y_cols, int y_stride, int n_cols,
                    float * out_cols, int out_stride, bool use_avx2) {
    const int64_t r0 = rg * 64;
    const int rows = (int) std::min<int64_t>(64, L.N - r0);
    if (rows <= 0) return;

    float acc[64][kMaxUnionCols];
    std::memset(acc, 0, sizeof(acc));

    if (L.row) {
        const int nb = (int) (L.K / 256);
        for (int lane = 0; lane < rows; ++lane) {
            const uint8_t * row_p = mat_w + (size_t) (r0 + lane) * L.row_bytes;
            for (int b = 0; b < nb; ++b) {
                kquant_block_dispatch(L.type, row_p + (size_t) b * (size_t) L.bs, y_cols, y_stride, b, n_cols, acc[lane], use_avx2);
            }
        }
    } else {
        const uint8_t * group = mat_w + (size_t) rg * L.rg_bytes;
        for (int64_t sb = 0; sb < L.nsb_full; ++sb) {
            const uint8_t * sbp = group + (size_t) sb * (size_t) L.W * 256;
            if (L.type == GGML_TYPE_Q4_K) {
                uint8_t blk[144];
                for (int lane = 0; lane < rows; ++lane) {
                    v4_extract_q4k(sbp, lane, blk);
                    kquant_block_dispatch(L.type, blk, y_cols, y_stride, (int) sb, n_cols, acc[lane], use_avx2);
                }
            } else if (L.type == GGML_TYPE_Q5_K) {
                uint8_t blk[176];
                for (int lane = 0; lane < rows; ++lane) {
                    v4_extract_q5k(sbp, lane, blk);
                    kquant_block_dispatch(L.type, blk, y_cols, y_stride, (int) sb, n_cols, acc[lane], use_avx2);
                }
            } else if (L.type == GGML_TYPE_Q6_K) {
                uint8_t blk2[420];
                for (int lane = 0; lane < rows; ++lane) {
                    v4_extract_q6k_pair(sbp, lane, blk2);
                    kquant_block_dispatch(L.type, blk2,       y_cols, y_stride, (int) (sb * 2),     n_cols, acc[lane], use_avx2);
                    kquant_block_dispatch(L.type, blk2 + 210, y_cols, y_stride, (int) (sb * 2 + 1), n_cols, acc[lane], use_avx2);
                }
            }
        }
        if (L.rem && L.type == GGML_TYPE_Q6_K) {
            const uint8_t * sbp = group + (size_t) L.nsb_full * (size_t) L.W * 256;
            uint8_t blk[210];
            for (int lane = 0; lane < rows; ++lane) {
                v4_extract_q6k_tail(sbp, lane, blk);
                kquant_block_dispatch(L.type, blk, y_cols, y_stride, (int) (L.nsb_full * 2), n_cols, acc[lane], use_avx2);
            }
        }
    }

    for (int c = 0; c < n_cols; ++c) {
        float * dst = out_cols + (size_t) c * out_stride + r0;
        for (int lane = 0; lane < rows; ++lane) {
            dst[lane] = acc[lane][c];
        }
    }
}

} // namespace

// ---- Public helpers ----

uint16_t cpu_fp32_to_fp16(float f) {
    float base = (std::fabs(f) * bits_to_f32(0x77800000u)) * bits_to_f32(0x08800000u);
    const uint32_t w = f32_to_bits(f), shl1_w = w + w, sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    base = bits_to_f32((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = f32_to_bits(base);
    const uint32_t nonsign = ((bits >> 13) & 0x00007C00u) + (bits & 0x00000FFFu);
    return (uint16_t) ((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

float cpu_fp16_to_fp32(uint16_t h) {
    const uint32_t w = (uint32_t) h << 16, sign = w & 0x80000000u, two_w = w + w;
    const float normalized = bits_to_f32((two_w >> 4) + (0xE0u << 23)) * bits_to_f32(0x07800000u);
    const float denormalized = bits_to_f32((two_w >> 17) | (126u << 23)) - 0.5f;
    const uint32_t result = sign | (two_w < (1u << 27) ? f32_to_bits(denormalized) : f32_to_bits(normalized));
    return bits_to_f32(result);
}

float cpu_e8m0_to_f32(uint8_t x) {
    const uint32_t bits = (uint32_t) x << 23;
    return bits_to_f32(bits > 0x00400000u ? bits : 0x00400000u);
}

float cpu_clamp_relu_sqr(float x, float clamp_c) {
    if (x <= 0.0f) return 0.0f;
    const float r = clamp_c > 0.0f ? clamp_c * std::tanh(x / clamp_c) : x;
    return r * r;
}

bool cpu_tier_env_enabled() {
    const char * e = std::getenv("G9_CPU_TIER");
    return e && *e && std::atoi(e) != 0;
}

int cpu_tier_env_threads() {
    const char * e = std::getenv("G9_CPU_TIER_THREADS");
    if (e && *e) return std::max(1, std::atoi(e));
    return 0;
}

bool cpu_tier_has_avx2() {
#if G9_CPU_HAS_X86_AVX2_TARGET
    static const bool ok = ([] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    })();
    return ok;
#else
    return false;
#endif
}

bool cpu_tier_has_avx512() {
#if G9_CPU_HAS_X86_AVX2_TARGET
    static const bool ok = ([] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
    })();
    return ok;
#else
    return false;
#endif
}

bool cpu_tier_simd_active() {
    const char * e = std::getenv("G9_CPU_NO_SIMD");
    if (e && *e && std::atoi(e) != 0) return false;
    return cpu_tier_has_avx512() || cpu_tier_has_avx2();
}

const char * cpu_tier_simd_name() {
    const Mx4Simd s = pick_mx4_simd(false);
    return s == Mx4Simd::Avx512 ? "AVX-512" : s == Mx4Simd::Avx2 ? "AVX2+FMA" : "portable";
}

void cpu_repack_mxfp4_slice(const uint8_t * raw_mat, int full_K, int row0, int k0, int K, int N, uint8_t * dst) {
    const size_t full_rb = (size_t) (full_K / 32) * 17;
    const size_t k0_bytes = (size_t) (k0 / 32) * 17;
    const int nsb = K / 128;
    const int nrg = N / 64;
    const size_t rg_bytes = (size_t) nsb * CPU_MX4_SB_BYTES;
    for (int rg = 0; rg < nrg; ++rg) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t * sbp = dst + (size_t) rg * rg_bytes + (size_t) sb * CPU_MX4_SB_BYTES;
            for (int lane = 0; lane < 64; ++lane) {
                const uint8_t * row = raw_mat + (size_t) (row0 + rg * 64 + lane) * full_rb + k0_bytes + (size_t) (sb * 4) * 17;
                uint32_t e4 = 0;
                for (int b = 0; b < 4; ++b) {
                    const uint8_t * blk = row + b * 17;
                    e4 |= ((uint32_t) blk[0]) << (8 * b);
                    std::memcpy(sbp + (size_t) b * 1024 + (size_t) lane * 16, blk + 1, 16);
                }
                std::memcpy(sbp + 4 * 1024 + (size_t) lane * 4, &e4, 4);
            }
        }
    }
}

void cpu_quantize_q8_1(const float * x, CpuBlockQ8_1 * out, int64_t K) {
    const int64_t nb = K / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float d = amax / 127.0f;
        int32_t sum = 0;
        CpuBlockQ8_1 & dst = out[b];
        for (int i = 0; i < 32; ++i) {
            // Match GPU k_quantize_q8_1: roundf(xi / d)
            const int q = amax == 0.0f ? 0 : (int) std::round(xb[i] / d);
            const int8_t qc = (int8_t) std::max(-127, std::min(127, q));
            dst.qs[i] = qc;
            sum += (int32_t) qc;
        }
        dst.d_h = cpu_fp32_to_fp16(d);
        dst.s_h = cpu_fp32_to_fp16(d * (float) sum);
        dst.d = cpu_fp16_to_fp32(dst.d_h);
        dst.sum = sum;
    }
}

// ---- Standalone multi-column kernels ----

void cpu_mv_mx4(const uint8_t * mat_mx4, int K, int N,
                const float * x_cols, int n_cols,
                float * out_cols, int out_stride,
                bool round_x_f16, bool force_portable) {
    if (!mat_mx4 || !x_cols || !out_cols || K <= 0 || N <= 0 || n_cols <= 0) return;
    const Mx4Simd simd = pick_mx4_simd(force_portable);
    const int nsb = K / 128;
    const int nrg = N / 64;
    const size_t rg_bytes = (size_t) nsb * CPU_MX4_SB_BYTES;

    std::vector<float> x_f16;
    const float * xp = x_cols;
    if (round_x_f16) {
        x_f16.resize((size_t) n_cols * K);
        for (size_t i = 0; i < x_f16.size(); ++i) x_f16[i] = cpu_fp16_to_fp32(cpu_fp32_to_fp16(x_cols[i]));
        xp = x_f16.data();
    }

    for (int c0 = 0; c0 < n_cols; c0 += kMaxUnionCols) {
        const int nc = std::min(kMaxUnionCols, n_cols - c0);
        const float * x_sub = xp + (size_t) c0 * K;
        float * o_sub = out_cols + (size_t) c0 * out_stride;

        #pragma omp parallel for schedule(static) if (nrg >= 4)
        for (int rg = 0; rg < nrg; ++rg) {
            float acc[64 * kMaxUnionCols];
            mx4_rg_dispatch(mat_mx4 + (size_t) rg * rg_bytes, nsb, x_sub, K, nc, acc, simd);
            for (int c = 0; c < nc; ++c) {
                float * dst = o_sub + (size_t) c * out_stride + rg * 64;
                for (int lane = 0; lane < 64; ++lane) dst[lane] = acc[lane * nc + c];
            }
        }
    }
}

void cpu_eval_mxfp4_expert(const uint8_t * up_mx4, const uint8_t * dn_mx4,
                           int K_in, int N_ff, int K_out, float clamp_c,
                           const float * x_cols, const float * col_weights, int n_cols,
                           float * out_cols, int out_stride,
                           bool round_x_f16, bool force_portable) {
    if (!up_mx4 || !dn_mx4 || !x_cols || !out_cols || n_cols <= 0) return;
    std::vector<float> h((size_t) n_cols * N_ff);
    std::vector<float> part((size_t) n_cols * K_out);

    cpu_mv_mx4(up_mx4, K_in, N_ff, x_cols, n_cols, h.data(), N_ff, round_x_f16, force_portable);

    const float inv_c = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    for (size_t i = 0; i < h.size(); ++i) {
        const float v = h[i];
        if (v <= 0.0f) {
            h[i] = 0.0f;
        } else {
            const float r = clamp_c > 0.0f ? clamp_c * std::tanh(v * inv_c) : v;
            h[i] = r * r;
        }
    }

    cpu_mv_mx4(dn_mx4, N_ff, K_out, h.data(), n_cols, part.data(), K_out, round_x_f16, force_portable);

    for (int c = 0; c < n_cols; ++c) {
        const float w = col_weights ? col_weights[c] : 1.0f;
        const float * src = part.data() + (size_t) c * K_out;
        float * dst = out_cols + (size_t) c * out_stride;
        for (int i = 0; i < K_out; ++i) dst[i] += w * src[i];
    }
}

void cpu_mv_v4_kquant(const V4Layout & L, const uint8_t * mat_w,
                      const CpuBlockQ8_1 * y_cols, int y_stride_blocks, int n_cols,
                      float * out_cols, int out_stride,
                      bool force_portable) {
    if (!mat_w || !y_cols || !out_cols || n_cols <= 0) return;
    const bool use_avx2 = !force_portable && cpu_tier_simd_active();

    for (int c0 = 0; c0 < n_cols; c0 += kMaxUnionCols) {
        const int nc = std::min(kMaxUnionCols, n_cols - c0);
        const CpuBlockQ8_1 * y_sub = y_cols + (size_t) c0 * y_stride_blocks;
        float * o_sub = out_cols + (size_t) c0 * out_stride;

        #pragma omp parallel for schedule(static) if (L.n_rg >= 4)
        for (int64_t rg = 0; rg < L.n_rg; ++rg) {
            kquant_rg_eval(L, mat_w, rg, y_sub, y_stride_blocks, nc, o_sub, out_stride, use_avx2);
        }
    }
}

void cpu_eval_kquant_expert(const V4Layout & L_gate, const uint8_t * gate_w,
                            const V4Layout & L_up,   const uint8_t * up_w,
                            const V4Layout & L_down, const uint8_t * dn_w,
                            const CpuBlockQ8_1 * y_cols, int y_stride_blocks,
                            const float * col_weights, int n_cols,
                            float * out_cols, int out_stride,
                            bool force_portable) {
    if (!gate_w || !up_w || !dn_w || !y_cols || !out_cols || n_cols <= 0) return;
    const int n_ff = (int) L_up.N;
    const int k_out = (int) L_down.N;
    std::vector<float> g((size_t) n_cols * n_ff);
    std::vector<float> u((size_t) n_cols * n_ff);
    std::vector<float> h((size_t) n_cols * n_ff);
    std::vector<float> part((size_t) n_cols * k_out);

    cpu_mv_v4_kquant(L_gate, gate_w, y_cols, y_stride_blocks, n_cols, g.data(), n_ff, force_portable);
    cpu_mv_v4_kquant(L_up,   up_w,   y_cols, y_stride_blocks, n_cols, u.data(), n_ff, force_portable);

    for (size_t i = 0; i < h.size(); ++i) h[i] = silu_f32(g[i]) * u[i];

    const int h_stride = n_ff / 32;
    std::vector<CpuBlockQ8_1> yh((size_t) n_cols * h_stride);
    for (int c = 0; c < n_cols; ++c) {
        cpu_quantize_q8_1(h.data() + (size_t) c * n_ff, yh.data() + (size_t) c * h_stride, n_ff);
    }

    cpu_mv_v4_kquant(L_down, dn_w, yh.data(), h_stride, n_cols, part.data(), k_out, force_portable);

    for (int c = 0; c < n_cols; ++c) {
        const float w = col_weights ? col_weights[c] : 1.0f;
        const float * src = part.data() + (size_t) c * k_out;
        float * dst = out_cols + (size_t) c * out_stride;
        for (int i = 0; i < k_out; ++i) dst[i] += w * src[i];
    }
}

// ---- CpuExpTier implementation ----

CpuExpTier::~CpuExpTier() {
    shutdown();
}

void CpuExpTier::init(const Config & cfg) {
    shutdown();
    cfg_ = cfg;
    if (cfg_.n_threads > 0) {
        n_threads_ = cfg_.n_threads;
    } else if (const int env_t = cpu_tier_env_threads(); env_t > 0) {
        n_threads_ = env_t;
    } else {
#ifdef _OPENMP
        n_threads_ = std::max(1, omp_get_max_threads());
#else
        n_threads_ = 1;
#endif
    }

    const size_t in_bytes  = align64((size_t) cfg_.max_cols * (size_t) cfg_.max_k_in * sizeof(float));
    const size_t id_bytes  = align64((size_t) cfg_.max_cols * (size_t) cfg_.max_top_k * sizeof(int));
    const size_t wt_bytes  = align64((size_t) cfg_.max_cols * (size_t) cfg_.max_top_k * sizeof(float));
    const size_t out_bytes = align64((size_t) cfg_.max_cols * (size_t) cfg_.max_k_out * sizeof(float));
    mb_arena_bytes_ = in_bytes + id_bytes + wt_bytes + out_bytes;
    mb_arena_ = cfg_.alloc_fn ? cfg_.alloc_fn(mb_arena_bytes_) : aligned_host_alloc(mb_arena_bytes_);
    std::memset(mb_arena_, 0, mb_arena_bytes_);

    uint8_t * p = static_cast<uint8_t *>(mb_arena_);
    mb_.inputs     = reinterpret_cast<float *>(p); p += in_bytes;
    mb_.expert_ids = reinterpret_cast<int *>(p);   p += id_bytes;
    mb_.weights    = reinterpret_cast<float *>(p); p += wt_bytes;
    mb_.outputs    = reinterpret_cast<float *>(p);
    mb_.max_cols   = cfg_.max_cols;
    mb_.max_k_in   = cfg_.max_k_in;
    mb_.max_k_out  = cfg_.max_k_out;
    mb_.max_top_k  = cfg_.max_top_k;
    mb_.req_seq.store(0, std::memory_order_relaxed);
    mb_.done_seq.store(0, std::memory_order_relaxed);

    stop_.store(false, std::memory_order_relaxed);
    running_ = true;
    worker_ = std::thread([this] { worker_loop(); });
}

void CpuExpTier::shutdown() {
    if (running_) {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
        }
        wake_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        running_ = false;
    }
    if (mb_arena_) {
        if (cfg_.free_fn) cfg_.free_fn(mb_arena_);
        else aligned_host_free(mb_arena_);
        mb_arena_ = nullptr;
        mb_arena_bytes_ = 0;
    }
    mb_.inputs = nullptr;
    mb_.expert_ids = nullptr;
    mb_.weights = nullptr;
    mb_.outputs = nullptr;
}

void CpuExpTier::register_layer(CpuExpLayerView view) {
    if (view.layer_idx < 0) throw std::runtime_error("exp_offload_cpu: negative layer_idx");
    if ((int) layer_map_.size() <= view.layer_idx) {
        layer_map_.resize((size_t) view.layer_idx + 1, -1);
    }
    const int li = layer_map_[(size_t) view.layer_idx];
    if (li >= 0) {
        layers_[(size_t) li] = std::move(view);
    } else {
        layer_map_[(size_t) view.layer_idx] = (int) layers_.size();
        layers_.push_back(std::move(view));
    }
}

uint64_t CpuExpTier::submit_async(int layer_idx, int n_cols, int top_k,
                                  const float * inputs, const int * expert_ids, const float * weights) {
    if (!running_ || n_cols <= 0 || top_k <= 0 || !inputs || !expert_ids || !weights) return 0;
    int n_missed = 0;
    const int total_slots = n_cols * top_k;
    for (int i = 0; i < total_slots; ++i) {
        if (expert_ids[i] >= 0) ++n_missed;
    }
    // Zero-sync fast path on all-hit layers: do not touch mailbox atomics or wake the worker.
    if (n_missed == 0) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        ++stats_.all_hit_skipped;
        return 0;
    }
    if (layer_idx < 0 || layer_idx >= (int) layer_map_.size() || layer_map_[(size_t) layer_idx] < 0) return 0;
    const CpuExpLayerView & L = layers_[(size_t) layer_map_[(size_t) layer_idx]];
    if (n_cols > mb_.max_cols || top_k > mb_.max_top_k || L.k_in > mb_.max_k_in || L.k_out > mb_.max_k_out) {
        throw std::runtime_error("exp_offload_cpu: request exceeds mailbox capacity");
    }

    std::memcpy(mb_.inputs, inputs, (size_t) n_cols * (size_t) L.k_in * sizeof(float));
    std::memcpy(mb_.expert_ids, expert_ids, (size_t) total_slots * sizeof(int));
    std::memcpy(mb_.weights, weights, (size_t) total_slots * sizeof(float));
    return notify_mailbox(layer_idx, n_cols, top_k, n_missed);
}

uint64_t CpuExpTier::notify_mailbox(int layer_idx, int n_cols, int top_k, int n_missed) {
    if (!running_ || n_missed <= 0) {
        if (running_ && n_missed == 0) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            ++stats_.all_hit_skipped;
        }
        return 0;
    }
    mb_.layer_idx = layer_idx;
    mb_.n_cols = n_cols;
    mb_.top_k = top_k;
    mb_.n_missed = n_missed;
    const uint64_t next_seq = mb_.req_seq.load(std::memory_order_relaxed) + 1;
    mb_.req_seq.store(next_seq, std::memory_order_release);
    { std::lock_guard<std::mutex> lk(wake_mu_); }
    wake_cv_.notify_one();
    return next_seq;
}

void CpuExpTier::wait_seq(uint64_t seq) {
    if (seq == 0 || !running_) return;
    const auto t0 = std::chrono::steady_clock::now();
    while (mb_.done_seq.load(std::memory_order_acquire) < seq) {
        if (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(cfg_.spin_us)) {
            cpu_pause();
        } else {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] {
                return mb_.done_seq.load(std::memory_order_acquire) >= seq || stop_.load(std::memory_order_acquire);
            });
            break;
        }
    }
}

bool CpuExpTier::run_sync(int layer_idx, int n_cols, int top_k,
                          const float * inputs, const int * expert_ids, const float * weights,
                          float * out_cols) {
    const uint64_t seq = submit_async(layer_idx, n_cols, top_k, inputs, expert_ids, weights);
    if (seq == 0) return false;
    wait_seq(seq);
    const CpuExpLayerView & L = layers_[(size_t) layer_map_[(size_t) layer_idx]];
    std::memcpy(out_cols, mb_.outputs, (size_t) n_cols * (size_t) L.k_out * sizeof(float));
    return true;
}

CpuExpTierStats CpuExpTier::stats() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return stats_;
}

void CpuExpTier::reset_stats() {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_ = CpuExpTierStats{};
}

void CpuExpTier::worker_loop() {
    uint64_t last_seq = 0;
    for (;;) {
        const auto t0 = std::chrono::steady_clock::now();
        while (mb_.req_seq.load(std::memory_order_acquire) == last_seq && !stop_.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(cfg_.spin_us)) {
                cpu_pause();
            } else {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [&] {
                    return mb_.req_seq.load(std::memory_order_acquire) != last_seq || stop_.load(std::memory_order_acquire);
                });
                break;
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;

        const uint64_t cur_seq = mb_.req_seq.load(std::memory_order_acquire);
        if (cur_seq == last_seq) continue;

        execute_mailbox_request();
        last_seq = cur_seq;
        mb_.done_seq.store(cur_seq, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(done_mu_); }
        done_cv_.notify_all();
    }
}

void CpuExpTier::execute_mailbox_request() {
    const auto t0 = std::chrono::steady_clock::now();
    const int layer_idx = mb_.layer_idx;
    const int n_cols = mb_.n_cols;
    const int top_k = mb_.top_k;
    if (layer_idx < 0 || layer_idx >= (int) layer_map_.size() || layer_map_[(size_t) layer_idx] < 0) return;
    const CpuExpLayerView & L = layers_[(size_t) layer_map_[(size_t) layer_idx]];

    // Zero output accumulator for all columns in this request.
    std::memset(mb_.outputs, 0, (size_t) n_cols * (size_t) L.k_out * sizeof(float));

    // Multi-column verify window union: group all missed (col, slot) picks by unique expert_id so each cold expert is
    // read ONCE from host RAM across all columns that selected it.
    struct UnionGroup {
        int expert_id = -1;
        int n_picks = 0;
        int cols[kMaxUnionCols] = {};
        float wts[kMaxUnionCols] = {};
    };
    std::vector<UnionGroup> groups;
    groups.reserve((size_t) mb_.n_missed);
    uint64_t missed_slots = 0;

    for (int c = 0; c < n_cols; ++c) {
        const int * ids_c = mb_.expert_ids + (size_t) c * top_k;
        const float * wts_c = mb_.weights + (size_t) c * top_k;
        for (int k = 0; k < top_k; ++k) {
            const int e = ids_c[k];
            if (e < 0 || e >= L.n_experts) continue;
            ++missed_slots;
            int found = -1;
            for (int g = 0; g < (int) groups.size(); ++g) {
                if (groups[(size_t) g].expert_id == e && groups[(size_t) g].n_picks < kMaxUnionCols) {
                    found = g;
                    break;
                }
            }
            if (found >= 0) {
                UnionGroup & G = groups[(size_t) found];
                G.cols[G.n_picks] = c;
                G.wts[G.n_picks] = wts_c[k];
                ++G.n_picks;
            } else {
                UnionGroup G;
                G.expert_id = e;
                G.cols[0] = c;
                G.wts[0] = wts_c[k];
                G.n_picks = 1;
                groups.push_back(G);
            }
        }
    }

    if (groups.empty()) return;

    const Mx4Simd mx4_simd = pick_mx4_simd(cfg_.force_portable);
    const bool use_avx2 = !cfg_.force_portable && cpu_tier_simd_active();
    uint64_t bytes_read = 0;

    if (L.kind == CpuExpKind::MXFP4_RELU2) {
        // Optional fp16 activation rounding once per column for tight GPU pk_vperm parity.
        const float * x_src = mb_.inputs;
        if (cfg_.round_x_f16) {
            const size_t x_sz = (size_t) n_cols * (size_t) L.k_in;
            if (scr_x_f16_.size() < x_sz) scr_x_f16_.resize(x_sz);
            for (size_t i = 0; i < x_sz; ++i) scr_x_f16_[i] = cpu_fp16_to_fp32(cpu_fp32_to_fp16(mb_.inputs[i]));
            x_src = scr_x_f16_.data();
        }

        const int n_slices = std::max(1, L.n_slices);
        const int up_nsb = L.k_in / 128, up_nrg = L.n_ff / 64;
        const int dn_nsb = L.n_ff / 128, dn_nrg = L.k_out / 64;
        const size_t up_rg_bytes = (size_t) up_nsb * CPU_MX4_SB_BYTES;
        const size_t dn_rg_bytes = (size_t) dn_nsb * CPU_MX4_SB_BYTES;
        const size_t slice_exp_bytes = cpu_mx4_mat_bytes(L.k_in, L.n_ff) + cpu_mx4_mat_bytes(L.n_ff, L.k_out);
        const float inv_c = L.clamp_c > 0.0f ? (1.0f / L.clamp_c) : 0.0f;

        const int ng = (int) groups.size();
        const int ng_s = ng * n_slices;
        // Reuse persistent scratch buffers across MoE layers (zero steady-state heap allocations).
        const size_t need_gx  = (size_t) ng * kMaxUnionCols * (size_t) L.k_in;
        const size_t need_gh  = (size_t) ng_s * kMaxUnionCols * (size_t) L.n_ff;
        const size_t need_go  = (size_t) ng_s * kMaxUnionCols * (size_t) L.k_out;
        if (scr_grp_x_.size() < need_gx) scr_grp_x_.resize(need_gx);
        if (scr_grp_h_.size() < need_gh) scr_grp_h_.resize(need_gh);
        if (scr_grp_out_.size() < need_go) scr_grp_out_.resize(need_go);
        if (scr_p0_.size() < (size_t) ng_s) scr_p0_.resize((size_t) ng_s);
        if (scr_p1_.size() < (size_t) ng_s) scr_p1_.resize((size_t) ng_s);

        float * grp_x = scr_grp_x_.data();
        float * grp_h = scr_grp_h_.data();
        float * grp_out = scr_grp_out_.data();
        const uint8_t ** up_ptrs = scr_p0_.data();
        const uint8_t ** dn_ptrs = scr_p1_.data();

        for (int g = 0; g < ng; ++g) {
            const UnionGroup & G = groups[(size_t) g];
            bool any_slice = false;
            for (int s = 0; s < n_slices; ++s) {
                const int gs = g * n_slices + s;
                up_ptrs[gs] = L.weight_ptr(G.expert_id, s * 2 + 0);
                dn_ptrs[gs] = L.weight_ptr(G.expert_id, s * 2 + 1);
                if (up_ptrs[gs] && dn_ptrs[gs]) {
                    bytes_read += slice_exp_bytes;
                    any_slice = true;
                }
            }
            if (!any_slice) continue;
            float * gx = grp_x + (size_t) g * kMaxUnionCols * L.k_in;
            for (int p = 0; p < G.n_picks; ++p) {
                std::memcpy(gx + (size_t) p * L.k_in, x_src + (size_t) G.cols[p] * L.k_in, (size_t) L.k_in * sizeof(float));
            }
        }

        const int total_up = ng_s * up_nrg;
        const int total_dn = ng_s * dn_nrg;

        #pragma omp parallel num_threads(n_threads_)
        {
            // Phase 1: Up projection + fused clamp_relu_sqr across all (unique_expert, slice, row_group) tasks.
            #pragma omp for schedule(static)
            for (int task = 0; task < total_up; ++task) {
                const int gs = task / up_nrg;
                const int rg = task % up_nrg;
                if (!up_ptrs[gs] || !dn_ptrs[gs]) continue;
                const int g = gs / n_slices;
                const int nc = groups[(size_t) g].n_picks;
                const float * gx = grp_x + (size_t) g * kMaxUnionCols * L.k_in;
                float * gh = grp_h + (size_t) gs * kMaxUnionCols * L.n_ff;
                float acc[64 * kMaxUnionCols];
                mx4_rg_dispatch(up_ptrs[gs] + (size_t) rg * up_rg_bytes, up_nsb, gx, L.k_in, nc, acc, mx4_simd);
                for (int p = 0; p < nc; ++p) {
                    float * dst = gh + (size_t) p * L.n_ff + rg * 64;
                    for (int lane = 0; lane < 64; ++lane) {
                        const float v = acc[lane * nc + p];
                        float a = 0.0f;
                        if (v > 0.0f) {
                            const float r = L.clamp_c > 0.0f ? L.clamp_c * std::tanh(v * inv_c) : v;
                            a = r * r;
                        }
                        dst[lane] = cfg_.round_x_f16 ? cpu_fp16_to_fp32(cpu_fp32_to_fp16(a)) : a;
                    }
                }
            }

            // Phase 2: Down projection across all (unique_expert, slice, row_group) tasks.
            #pragma omp for schedule(static)
            for (int task = 0; task < total_dn; ++task) {
                const int gs = task / dn_nrg;
                const int rg = task % dn_nrg;
                if (!up_ptrs[gs] || !dn_ptrs[gs]) continue;
                const int g = gs / n_slices;
                const int nc = groups[(size_t) g].n_picks;
                const float * gh = grp_h + (size_t) gs * kMaxUnionCols * L.n_ff;
                float * go = grp_out + (size_t) gs * kMaxUnionCols * L.k_out;
                float acc[64 * kMaxUnionCols];
                mx4_rg_dispatch(dn_ptrs[gs] + (size_t) rg * dn_rg_bytes, dn_nsb, gh, L.n_ff, nc, acc, mx4_simd);
                for (int p = 0; p < nc; ++p) {
                    float * dst = go + (size_t) p * L.k_out + rg * 64;
                    for (int lane = 0; lane < 64; ++lane) dst[lane] = acc[lane * nc + p];
                }
            }
        }

        // Deterministic weighted accumulation across unique groups & slices into mailbox outputs.
        for (int g = 0; g < ng; ++g) {
            const UnionGroup & G = groups[(size_t) g];
            for (int s = 0; s < n_slices; ++s) {
                const int gs = g * n_slices + s;
                if (!up_ptrs[gs] || !dn_ptrs[gs]) continue;
                const float * go = grp_out + (size_t) gs * kMaxUnionCols * L.k_out;
                for (int p = 0; p < G.n_picks; ++p) {
                    const float w = G.wts[p];
                    const float * src = go + (size_t) p * L.k_out;
                    float * dst = mb_.outputs + (size_t) G.cols[p] * L.k_out;
                    for (int i = 0; i < L.k_out; ++i) dst[i] += w * src[i];
                }
            }
        }
    } else {
        // KQUANT_SILU: gate + up + silu(gate)*up + down with exact q8_1 activations.
        const int y_stride = L.k_in / 32;
        const int h_stride = L.n_ff / 32;
        std::vector<CpuBlockQ8_1> y_all((size_t) n_cols * y_stride);
        for (int c = 0; c < n_cols; ++c) {
            cpu_quantize_q8_1(mb_.inputs + (size_t) c * L.k_in, y_all.data() + (size_t) c * y_stride, L.k_in);
        }

        const int ng = (int) groups.size();
        const int ff_nrg = (int) L.L_up.n_rg;
        const int dn_nrg = (int) L.L_down.n_rg;
        const size_t exp_bytes = L.L_gate.mat_bytes + L.L_up.mat_bytes + L.L_down.mat_bytes;

        std::vector<CpuBlockQ8_1> grp_y((size_t) ng * kMaxUnionCols * y_stride);
        std::vector<float> grp_g((size_t) ng * kMaxUnionCols * L.n_ff);
        std::vector<float> grp_u((size_t) ng * kMaxUnionCols * L.n_ff);
        std::vector<CpuBlockQ8_1> grp_yh((size_t) ng * kMaxUnionCols * h_stride);
        std::vector<float> grp_out((size_t) ng * kMaxUnionCols * L.k_out);
        std::vector<const uint8_t *> g_ptrs((size_t) ng, nullptr), u_ptrs((size_t) ng, nullptr), d_ptrs((size_t) ng, nullptr);

        for (int g = 0; g < ng; ++g) {
            const UnionGroup & G = groups[(size_t) g];
            g_ptrs[(size_t) g] = L.weight_ptr(G.expert_id, 0);
            u_ptrs[(size_t) g] = L.weight_ptr(G.expert_id, 1);
            d_ptrs[(size_t) g] = L.weight_ptr(G.expert_id, 2);
            if (!g_ptrs[(size_t) g] || !u_ptrs[(size_t) g] || !d_ptrs[(size_t) g]) continue;
            bytes_read += exp_bytes;
            CpuBlockQ8_1 * gy = grp_y.data() + (size_t) g * kMaxUnionCols * y_stride;
            for (int p = 0; p < G.n_picks; ++p) {
                std::memcpy(gy + (size_t) p * y_stride, y_all.data() + (size_t) G.cols[p] * y_stride,
                            (size_t) y_stride * sizeof(CpuBlockQ8_1));
            }
        }

        const int total_ff = ng * ff_nrg;
        const int total_dn = ng * dn_nrg;

        #pragma omp parallel num_threads(n_threads_)
        {
            // Phase 1: Gate + Up projections across all (unique_expert, row_group) tasks.
            #pragma omp for schedule(static)
            for (int task = 0; task < total_ff; ++task) {
                const int g = task / ff_nrg;
                const int rg = task % ff_nrg;
                if (!g_ptrs[(size_t) g] || !u_ptrs[(size_t) g] || !d_ptrs[(size_t) g]) continue;
                const int nc = groups[(size_t) g].n_picks;
                const CpuBlockQ8_1 * gy = grp_y.data() + (size_t) g * kMaxUnionCols * y_stride;
                float * gg = grp_g.data() + (size_t) g * kMaxUnionCols * L.n_ff;
                float * gu = grp_u.data() + (size_t) g * kMaxUnionCols * L.n_ff;
                kquant_rg_eval(L.L_gate, g_ptrs[(size_t) g], rg, gy, y_stride, nc, gg, L.n_ff, use_avx2);
                kquant_rg_eval(L.L_up,   u_ptrs[(size_t) g], rg, gy, y_stride, nc, gu, L.n_ff, use_avx2);
            }

            // Phase 2: Fused SiLU(gate)*up + q8_1 quantization per (unique_expert, pick).
            #pragma omp for schedule(static)
            for (int g = 0; g < ng; ++g) {
                if (!g_ptrs[(size_t) g] || !u_ptrs[(size_t) g] || !d_ptrs[(size_t) g]) continue;
                const int nc = groups[(size_t) g].n_picks;
                const float * gg = grp_g.data() + (size_t) g * kMaxUnionCols * L.n_ff;
                const float * gu = grp_u.data() + (size_t) g * kMaxUnionCols * L.n_ff;
                CpuBlockQ8_1 * gyh = grp_yh.data() + (size_t) g * kMaxUnionCols * h_stride;
                std::vector<float> tmp((size_t) L.n_ff);
                for (int p = 0; p < nc; ++p) {
                    const float * gp = gg + (size_t) p * L.n_ff;
                    const float * up = gu + (size_t) p * L.n_ff;
                    for (int i = 0; i < L.n_ff; ++i) tmp[(size_t) i] = silu_f32(gp[i]) * up[i];
                    cpu_quantize_q8_1(tmp.data(), gyh + (size_t) p * h_stride, L.n_ff);
                }
            }

            // Phase 3: Down projection across all (unique_expert, row_group) tasks.
            #pragma omp for schedule(static)
            for (int task = 0; task < total_dn; ++task) {
                const int g = task / dn_nrg;
                const int rg = task % dn_nrg;
                if (!g_ptrs[(size_t) g] || !u_ptrs[(size_t) g] || !d_ptrs[(size_t) g]) continue;
                const int nc = groups[(size_t) g].n_picks;
                const CpuBlockQ8_1 * gyh = grp_yh.data() + (size_t) g * kMaxUnionCols * h_stride;
                float * go = grp_out.data() + (size_t) g * kMaxUnionCols * L.k_out;
                kquant_rg_eval(L.L_down, d_ptrs[(size_t) g], rg, gyh, h_stride, nc, go, L.k_out, use_avx2);
            }
        }

        // Deterministic weighted accumulation across unique groups into mailbox outputs.
        for (int g = 0; g < ng; ++g) {
            if (!g_ptrs[(size_t) g] || !u_ptrs[(size_t) g] || !d_ptrs[(size_t) g]) continue;
            const UnionGroup & G = groups[(size_t) g];
            const float * go = grp_out.data() + (size_t) g * kMaxUnionCols * L.k_out;
            for (int p = 0; p < G.n_picks; ++p) {
                const float w = G.wts[p];
                const float * src = go + (size_t) p * L.k_out;
                float * dst = mb_.outputs + (size_t) G.cols[p] * L.k_out;
                for (int i = 0; i < L.k_out; ++i) dst[i] += w * src[i];
            }
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_.requests;
    stats_.total_missed_slots += missed_slots;
    stats_.unique_experts_eval += (uint64_t) groups.size();
    stats_.slots_saved_by_union += missed_slots > (uint64_t) groups.size() ? (missed_slots - (uint64_t) groups.size()) : 0;
    stats_.weight_bytes_read += bytes_read;
    stats_.compute_ms += ms;
}

} // namespace g9
