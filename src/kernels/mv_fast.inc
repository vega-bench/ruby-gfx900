// Fast v4 matvecs (included by the mv_fast_*.hip units, mv_mmq.inc and mv_wide.hip). Same integer math per 32-weight sub-block as vecdotq.cuh, same float
// summation order as the generic kernel, so the output is bit-identical to it; the speed comes from:
//  - codebook grids in LDS (from global: 259 vs 550 GB/s in E1b),
//  - signs decoded in ALU (parity bit + v_perm byte masks) instead of the ksigns table,
//  - activations through scalar loads (address space 4), shared by the 64 lanes (rows) of a wave,
//  - compile-time byte offsets into the superblock registers (alignbyte for 2-byte aligned fields).

#pragma once
#include "mv_common.cuh"
#include "iq3_items_math.h"

namespace g9 {

#define CAS __attribute__((address_space(4)))
#ifndef G9_FAST_WPE
#define G9_FAST_WPE 4   // waves per SIMD the fast kernels are built for (4: <= 64 VGPRs, 3: <= 84)
#endif

// byte reads from the superblock registers; offsets are compile-time after unrolling
static __device__ __forceinline__ uint32_t rd32_(const uint32_t * w, int B) {
    return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4);
}
static __device__ __forceinline__ uint32_t rd16_(const uint32_t * w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFFFu; }
static __device__ __forceinline__ uint32_t rd8_(const uint32_t * w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFu; }
#define rd32(B) rd32_(w, (B))
#define rd16(B) rd16_(w, (B))
#define rd8(B) rd8_(w, (B))

static __device__ __forceinline__ float h2f_bits(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }

// 4 sign bits -> bytes of 0/1 (t) and 0x00/0xFF (m); (g ^ m) + t negates the bytes whose bit is set (no byte is 0)
static __device__ __forceinline__ uint32_t sgn_t(uint32_t nib) { return __umul24(nib, 0x00204081u) & 0x01010101u; }
static __device__ __forceinline__ uint32_t sgn_m(uint32_t t) { return __builtin_amdgcn_perm(0u, 0u, t | 0x0C0C0C0Cu); }
static __device__ __forceinline__ int apply_sgn(uint32_t g, uint32_t nib) { const uint32_t t = sgn_t(nib); return (int) ((g ^ sgn_m(t)) + t); }
// vecdotq unpack_ksigns: 7 stored bits + parity as the 8th
static __device__ __forceinline__ uint32_t ksigns8(uint32_t s7) { return s7 | ((__builtin_popcount(s7) & 1u) << 7); }

// y: the block's q8_1 sub-blocks as ints (9 per sub-block: ds, 8 x qs)
#define YQ(ib, i) yq[(ib) * 9 + 1 + (i)]
#define YD(ib) h2f_bits((uint32_t) yq[(ib) * 9] & 0xFFFFu)

#if !G9_HAS_DOT && !defined(G9_NO_PK16_FAST)
#define G9_FAST_PK16 1
#else
#define G9_FAST_PK16 0
#endif

// Packed-16 dot helpers for gfx900 (!G9_HAS_DOT): when SY is true (CAS scalar loads), y is sign-extended in SALU
// (0 VALU ops, 0 VGPRs) and multiplied with v_pk_mad_u16 taking y in an SGPR. All sums stay strictly within int16
// (|y| <= 127) so the 32-bit integer sums are bit-identical to g9_sdot4.
template <bool SY> static __device__ __forceinline__ uint32_t fast_pk_mad(uint32_t w, uint32_t y, uint32_t c) {
    if constexpr (SY) return g9_pkmad(w, y, c); else return g9_pkmadv(w, y, c);
}
template <bool SY> static __device__ __forceinline__ uint32_t fast_pk_mul(uint32_t w, uint32_t y) {
    if constexpr (SY) return g9_pkmul(w, y); else return g9_pkmulv(w, y);
}
template <bool SY> static __device__ __forceinline__ void fast_pk_sy(uint32_t y, uint32_t & ye, uint32_t & yo) {
    if constexpr (SY) { ye = g9_sx_even_s(y); yo = g9_sx_odd_s(y); }
    else              { ye = g9_sx_even(y);   yo = g9_sx_odd(y); }
}
// 2 weight dwords (4 products/half, max |w| <= 62 -> 4*62*127 = 31496 <= 32767) biased by 0x80008000 -> v_sad_u16 (+65536)
template <bool SY> static __device__ __forceinline__ uint32_t fast_pk_dot2(uint32_t e0, uint32_t o0, uint32_t e1, uint32_t o1,
                                                                           uint32_t y0, uint32_t y1, uint32_t bias, uint32_t sumu) {
    uint32_t ye0, yo0, ye1, yo1;
    fast_pk_sy<SY>(y0, ye0, yo0);
    fast_pk_sy<SY>(y1, ye1, yo1);
    uint32_t a = fast_pk_mad<SY>(e0, ye0, bias);
    a = fast_pk_mad<SY>(o0, yo0, a);
    a = fast_pk_mad<SY>(e1, ye1, a);
    a = fast_pk_mad<SY>(o1, yo1, a);
    return g9_sad_u16(a, sumu);
}
// 1 weight dword (2 products/half, max |w| <= 128 -> 2*128*127 = 32512 <= 32767) biased by 0x80008000 -> v_sad_u16 (+65536)
template <bool SY> static __device__ __forceinline__ uint32_t fast_pk_dot1(uint32_t e0, uint32_t o0, uint32_t y0, uint32_t bias, uint32_t sumu) {
    uint32_t ye0, yo0;
    fast_pk_sy<SY>(y0, ye0, yo0);
    uint32_t a = fast_pk_mad<SY>(e0, ye0, bias);
    a = fast_pk_mad<SY>(o0, yo0, a);
    return g9_sad_u16(a, sumu);
}

template <ggml_type T> struct Fast { static constexpr bool ok = false; };

// ---- IQ3_XXS: d@0, qs[64]@2, aux32[8]@66 (7-bit signs x4 + 4-bit scale)
template <> struct Fast<GGML_TYPE_IQ3_XXS> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 256;
    static __device__ void init(uint32_t * lds) { for (int i = threadIdx.x; i < 256; i += blockDim.x) lds[i] = iq3xxs_grid[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
#if G9_FAST_PK16
        const uint32_t bias = g9_pkbias_v();
#endif
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = rd32(BO + 66 + 4 * ib);
#if G9_FAST_PK16
            uint32_t sumu = 0xFFFC0000u;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = lds[rd8(BO + 2 + 8 * ib + 2 * l)], g2 = lds[rd8(BO + 2 + 8 * ib + 2 * l + 1)];
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                const uint32_t w1 = (uint32_t) apply_sgn(g1, s8 & 15), w2 = (uint32_t) apply_sgn(g2, s8 >> 4);
                sumu = fast_pk_dot2<true>(g9_sx_even(w1), g9_sx_odd(w1), g9_sx_even(w2), g9_sx_odd(w2),
                                          (uint32_t) YQ(ib, 2 * l), (uint32_t) YQ(ib, 2 * l + 1), bias, sumu);
            }
            const int sumi = (int) sumu;
#else
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = lds[rd8(BO + 2 + 8 * ib + 2 * l)], g2 = lds[rd8(BO + 2 + 8 * ib + 2 * l + 1)];
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                sumi = g9_sdot4(apply_sgn(g1, s8 & 15), YQ(ib, 2 * l), sumi, false);
                sumi = g9_sdot4(apply_sgn(g2, s8 >> 4), YQ(ib, 2 * l + 1), sumi, false);
            }
#endif
            const int ls = aux >> 28;
            s += iq3_items_term<true>(dw, YD(ib), ls, sumi);
        }
        return s;
    }
};

// ---- IQ3_S: d@0, qs[64]@2, qh[8]@66, signs[32]@74, scales[4]@106
template <> struct Fast<GGML_TYPE_IQ3_S> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 512;
    static __device__ void init(uint32_t * lds) { for (int i = threadIdx.x; i < 512; i += blockDim.x) lds[i] = iq3s_grid[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qh = rd8(BO + 66 + ib);
            const uint32_t sg = rd32(BO + 74 + 4 * ib);
            const uint32_t qa = rd32(BO + 2 + 8 * ib), qb = rd32(BO + 2 + 8 * ib + 4);
#if G9_FAST_PK16
            // |w| <= 15 -> 16 * 15 * 127 = 30480 <= 32767: all 8 dwords fit in one packed-16 accumulator
            uint32_t a = 0u;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = l < 2 ? qa : qb;
                const uint32_t i1 = ((qq >> (16 * (l & 1))) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
                const uint32_t i2 = ((qq >> (16 * (l & 1) + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                const uint32_t w1 = (uint32_t) apply_sgn(lds[i1], sp & 15), w2 = (uint32_t) apply_sgn(lds[i2], sp >> 4);
                const uint32_t y1 = (uint32_t) YQ(ib, 2 * l), y2 = (uint32_t) YQ(ib, 2 * l + 1);
                a = l == 0 ? g9_pkmul(g9_sx_even(w1), g9_sx_even_s(y1)) : g9_pkmad(g9_sx_even(w1), g9_sx_even_s(y1), a);
                a = g9_pkmad(g9_sx_odd(w1), g9_sx_odd_s(y1), a);
                a = g9_pkmad(g9_sx_even(w2), g9_sx_even_s(y2), a);
                a = g9_pkmad(g9_sx_odd(w2), g9_sx_odd_s(y2), a);
            }
            const int sumi = g9_hadd16(a);
#else
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = l < 2 ? qa : qb;
                const uint32_t i1 = ((qq >> (16 * (l & 1))) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
                const uint32_t i2 = ((qq >> (16 * (l & 1) + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                sumi = g9_sdot4(apply_sgn(lds[i1], sp & 15), YQ(ib, 2 * l), sumi, false);
                sumi = g9_sdot4(apply_sgn(lds[i2], sp >> 4), YQ(ib, 2 * l + 1), sumi, false);
            }
#endif
            const int ls = (rd8(BO + 106 + ib / 2) >> (4 * (ib & 1))) & 0x0F;
            s += iq3_items_term<false>(dw, YD(ib), ls, sumi);
        }
        return s;
    }
};

// ---- IQ2_S: d@0, qs[32]@2 (grid low bytes), signs[32]@34, qh[8]@66, scales[8]@74
template <> struct Fast<GGML_TYPE_IQ2_S> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 2048;
    static __device__ void init(uint32_t * lds) { const uint32_t * g = (const uint32_t *) iq2s_grid; for (int i = threadIdx.x; i < 2048; i += blockDim.x) lds[i] = g[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
#if G9_FAST_PK16
        const uint32_t bias = g9_pkbias_v();
#endif
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qs = rd32(BO + 2 + 4 * ib), sg = rd32(BO + 34 + 4 * ib);
            const uint32_t qh = rd8(BO + 66 + ib), sc = rd8(BO + 74 + ib);
#if G9_FAST_PK16
            uint32_t u0 = 0xFFFE0000u, u1 = 0xFFFE0000u;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                const uint32_t w1 = (uint32_t) apply_sgn(lds[2 * gi], sp & 15), w2 = (uint32_t) apply_sgn(lds[2 * gi + 1], sp >> 4);
                uint32_t & acc = l < 2 ? u0 : u1;
                acc = fast_pk_dot2<true>(g9_sx_even(w1), g9_sx_odd(w1), g9_sx_even(w2), g9_sx_odd(w2),
                                         (uint32_t) YQ(ib, 2 * l), (uint32_t) YQ(ib, 2 * l + 1), bias, acc);
            }
            const int s0 = (int) u0, s1 = (int) u1;
#else
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                int & acc = l < 2 ? s0 : s1;
                acc = g9_sdot4(apply_sgn(lds[2 * gi], sp & 15), YQ(ib, 2 * l), acc, false);
                acc = g9_sdot4(apply_sgn(lds[2 * gi + 1], sp >> 4), YQ(ib, 2 * l + 1), acc, false);
            }
#endif
            const int ls0 = sc & 0x0F, ls1 = sc >> 4;
            const int sumi = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// ---- IQ2_XXS: d@0, then per sub-block 8 bytes @2+8ib: 4 grid indices + aux32 (7-bit signs x4, scale in the top 4 bits)
template <> struct Fast<GGML_TYPE_IQ2_XXS> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 512;
    static __device__ void init(uint32_t * lds) { const uint32_t * g = (const uint32_t *) iq2xxs_grid; for (int i = threadIdx.x; i < 512; i += blockDim.x) lds[i] = g[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
#if G9_FAST_PK16
        const uint32_t bias = g9_pkbias_v();
#endif
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t q2 = rd32(BO + 2 + 8 * ib), aux = rd32(BO + 2 + 8 * ib + 4);
#if G9_FAST_PK16
            uint32_t sumu = 0xFFFC0000u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t gi = (q2 >> (8 * k)) & 0xFF;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * k, 7));
                const uint32_t w1 = (uint32_t) apply_sgn(lds[2 * gi], s8 & 15), w2 = (uint32_t) apply_sgn(lds[2 * gi + 1], s8 >> 4);
                sumu = fast_pk_dot2<true>(g9_sx_even(w1), g9_sx_odd(w1), g9_sx_even(w2), g9_sx_odd(w2),
                                          (uint32_t) YQ(ib, 2 * k), (uint32_t) YQ(ib, 2 * k + 1), bias, sumu);
            }
            int sumi = (int) sumu;
#else
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t gi = (q2 >> (8 * k)) & 0xFF;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * k, 7));
                sumi = g9_sdot4(apply_sgn(lds[2 * gi], s8 & 15), YQ(ib, 2 * k), sumi, false);
                sumi = g9_sdot4(apply_sgn(lds[2 * gi + 1], s8 >> 4), YQ(ib, 2 * k + 1), sumi, false);
            }
#endif
            const int ls = aux >> 27 | 1;
            sumi = sumi * ls / 8;
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// ---- IQ2_XS: d@0, qs[32] uint16 @2 (9-bit grid index + 7-bit signs), scales[8]@66
template <> struct Fast<GGML_TYPE_IQ2_XS> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 1024;
    static __device__ void init(uint32_t * lds) { const uint32_t * g = (const uint32_t *) iq2xs_grid; for (int i = threadIdx.x; i < 1024; i += blockDim.x) lds[i] = g[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
#if G9_FAST_PK16
        const uint32_t bias = g9_pkbias_v();
#endif
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qa = rd32(BO + 2 + 8 * ib), qb = rd32(BO + 2 + 8 * ib + 4);
            const uint32_t sc = rd8(BO + 66 + ib);
#if G9_FAST_PK16
            uint32_t u0 = 0xFFFE0000u, u1 = 0xFFFE0000u;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t q = ((l < 2 ? qa : qb) >> (16 * (l & 1))) & 0xFFFF;
                const uint32_t gi = q & 0x1FF;
                const uint32_t s8 = ksigns8(q >> 9);
                const uint32_t w1 = (uint32_t) apply_sgn(lds[2 * gi], s8 & 15), w2 = (uint32_t) apply_sgn(lds[2 * gi + 1], s8 >> 4);
                uint32_t & acc = l < 2 ? u0 : u1;
                acc = fast_pk_dot2<true>(g9_sx_even(w1), g9_sx_odd(w1), g9_sx_even(w2), g9_sx_odd(w2),
                                         (uint32_t) YQ(ib, 2 * l), (uint32_t) YQ(ib, 2 * l + 1), bias, acc);
            }
            const int s0 = (int) u0, s1 = (int) u1;
#else
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t q = ((l < 2 ? qa : qb) >> (16 * (l & 1))) & 0xFFFF;
                const uint32_t gi = q & 0x1FF;
                const uint32_t s8 = ksigns8(q >> 9);
                int & acc = l < 2 ? s0 : s1;
                acc = g9_sdot4(apply_sgn(lds[2 * gi], s8 & 15), YQ(ib, 2 * l), acc, false);
                acc = g9_sdot4(apply_sgn(lds[2 * gi + 1], s8 >> 4), YQ(ib, 2 * l + 1), acc, false);
            }
#endif
            const int ls0 = sc & 0x0F, ls1 = sc >> 4;
            const int sumi = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// 16-entry signed byte table lookup of the 4 nibbles in the bytes of n (n & 0x0F0F0F0F); tab = 4 words of the table
static __device__ __forceinline__ int tab16(uint32_t n, const uint32_t (&tab)[4]) {
    const uint32_t lo = __builtin_amdgcn_perm(tab[1], tab[0], n & 0x07070707u);
    const uint32_t hi = __builtin_amdgcn_perm(tab[3], tab[2], n & 0x07070707u);
    const uint32_t m = __builtin_amdgcn_perm(0u, 0u, ((n >> 3) & 0x01010101u) | 0x0C0C0C0Cu);
    return (int) ((hi & m) | (lo & ~m));
}

// ---- IQ4_XS: d@0, scales_h@2 (u16), scales_l[4]@4, qs[128]@8
template <> struct Fast<GGML_TYPE_IQ4_XS> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 0;
    static __device__ void init(uint32_t *) {}
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t *) {
        const uint32_t t[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};   // kvalues_iq4nl
        const float dw = h2f_bits(rd16(BO));
        const uint32_t sh = rd16(BO + 2);
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = rd32(BO + 8 + 16 * ib + 4 * j);
                sumi = g9_sdot4(tab16(q & 0x0F0F0F0Fu, t), YQ(ib, j), sumi, false);
                sumi = g9_sdot4(tab16((q >> 4) & 0x0F0F0F0Fu, t), YQ(ib, j + 4), sumi, false);
            }
            const int ls = ((rd8(BO + 4 + ib / 2) >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 0x03) << 4);
            sumi *= ls - 32;
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// ---- IQ4_NL (32-weight blocks, g = 2): d@0, qs[16]@2; one "block" call = one 32-sub-block
template <> struct Fast<GGML_TYPE_IQ4_NL> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 0;
    static __device__ void init(uint32_t *) {}
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t *) {
        const uint32_t t[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};   // kvalues_iq4nl
        // generic: 2 vec_dot calls (iqs 0, 2), each 2 qs ints; summed in float
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const uint32_t q = rd32(BO + 2 + 4 * (2 * h + l));
                sumi = g9_sdot4(tab16(q & 0x0F0F0F0Fu, t), YQ(0, 2 * h + l), sumi, false);
                sumi = g9_sdot4(tab16((q >> 4) & 0x0F0F0F0Fu, t), YQ(0, 2 * h + l + 4), sumi, false);
            }
            s += h2f_bits(rd16(BO)) * YD(0) * sumi;
        }
        return s;
    }
};

// ---- Q8_0 (32-weight blocks, g = 2): d@0, qs[32]@2; one "block" call = one 32-sub-block
// generic: 4 vec_dot calls (iqs 0, 2, 4, 6), each 2 dp4a, d * dy * sumi summed in float
template <> struct Fast<GGML_TYPE_Q8_0> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 0;
    static __device__ void init(uint32_t *) {}
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t *) {
        const float dw = h2f_bits(rd16(BO));
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int sumi = g9_sdot4((int) rd32(BO + 2 + 8 * h), YQ(0, 2 * h), 0, false);
            sumi = g9_sdot4((int) rd32(BO + 6 + 8 * h), YQ(0, 2 * h + 1), sumi, false);
            s += dw * YD(0) * sumi;
        }
        return s;
    }
};

// ---- NVFP4 (64-weight blocks, g = 1): d[4] (ue4m3, one a 16 weights)@0, qs[32]@4
// generic: 2 vec_dot calls (iqs 0, 4), each 2 16-sub-blocks: sum += (ue4m3(d[is]) * dy) * sumi; the ue4m3 values come
// from an LDS table filled with ggml's own conversion (bit-identical), the fp4 values from tab16 (kvalues_fp4)
template <> struct Fast<GGML_TYPE_NVFP4> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 256;
    static __device__ void init(uint32_t * lds) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) lds[i] = __float_as_uint(ggml_cuda_ue4m3_to_fp32((uint8_t) i));
    }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const uint32_t t[4] = {0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu};   // kvalues_fp4
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float c = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int is = 2 * h + i, ib = is >> 1, i8 = (is & 1) * 4;
                const uint32_t q0 = rd32(BO + 4 + 8 * is), q1 = rd32(BO + 8 + 8 * is);
#if G9_FAST_PK16
                // |kvalues_fp4| <= 12 -> 8 * 12 * 127 = 12192 <= 32767: all 4 dwords fit in one accumulator
                const uint32_t w0 = (uint32_t) tab16(q0 & 0x0F0F0F0Fu, t), w2 = (uint32_t) tab16((q0 >> 4) & 0x0F0F0F0Fu, t);
                const uint32_t w1 = (uint32_t) tab16(q1 & 0x0F0F0F0Fu, t), w3 = (uint32_t) tab16((q1 >> 4) & 0x0F0F0F0Fu, t);
                const uint32_t y0 = (uint32_t) YQ(ib, i8 + 0), y2 = (uint32_t) YQ(ib, i8 + 2);
                const uint32_t y1 = (uint32_t) YQ(ib, i8 + 1), y3 = (uint32_t) YQ(ib, i8 + 3);
                uint32_t a = g9_pkmul(g9_sx_even(w0), g9_sx_even_s(y0));
                a = g9_pkmad(g9_sx_odd(w0), g9_sx_odd_s(y0), a);
                a = g9_pkmad(g9_sx_even(w2), g9_sx_even_s(y2), a);
                a = g9_pkmad(g9_sx_odd(w2), g9_sx_odd_s(y2), a);
                a = g9_pkmad(g9_sx_even(w1), g9_sx_even_s(y1), a);
                a = g9_pkmad(g9_sx_odd(w1), g9_sx_odd_s(y1), a);
                a = g9_pkmad(g9_sx_even(w3), g9_sx_even_s(y3), a);
                a = g9_pkmad(g9_sx_odd(w3), g9_sx_odd_s(y3), a);
                const int sumi = g9_hadd16(a);
#else
                int sumi = g9_sdot4(tab16(q0 & 0x0F0F0F0Fu, t), YQ(ib, i8 + 0), 0, false);
                sumi = g9_sdot4(tab16((q0 >> 4) & 0x0F0F0F0Fu, t), YQ(ib, i8 + 2), sumi, false);
                sumi = g9_sdot4(tab16(q1 & 0x0F0F0F0Fu, t), YQ(ib, i8 + 1), sumi, false);
                sumi = g9_sdot4(tab16((q1 >> 4) & 0x0F0F0F0Fu, t), YQ(ib, i8 + 3), sumi, false);
#endif
                const float d = __uint_as_float(lds[rd8(BO + is)]) * YD(ib);
                c += d * (float) sumi;
            }
            s += c;
        }
        return s;
    }
};

// ---- multi-column bodies (ruby, MTP verify): each 4-weight group is decoded once (grid lookup, signs) and dotted
// against all NT columns. Per column the integer sums and the float order (s += d * dy * sumi over the 8 sub-blocks,
// then acc += s) are Fast<T>::block's, so every column is bit-identical to the one-column kernel.
// yq: column 0's q8_1 data for this block (ints, 9 a sub-block); ys: ints between columns.
// Variants (template V, picked at run time by G9_FASTN_V; A/B on the hardware): 0 = Fast<T>::block once a column;
// 1 = decode once, scalar activation loads; 2 = 1 + a scheduling barrier a sub-block; 3 = decode once, vector
// activation loads (one global address a wave); 4 = 3 + the barrier.
#define YQT(t, ib, i) yq[(t) * ys + (ib) * 9 + 1 + (i)]
#define YDT(t, ib) h2f_bits((uint32_t) yq[(t) * ys + (ib) * 9] & 0xFFFFu)
template <ggml_type T> struct FastN { static constexpr bool ok = false; };

template <> struct FastN<GGML_TYPE_IQ3_XXS> {
    static constexpr bool ok = true;
    template <int BO, int NT, bool SB, bool SY = true, class YP> static __device__ __forceinline__ void run(const uint32_t * w, YP yq, int64_t ys, const uint32_t * lds, float (&acc)[NT]) {
        const float dw = h2f_bits(rd16(BO));
#if G9_FAST_PK16
        const uint32_t bias = g9_pkbias_v();
#endif
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = rd32(BO + 66 + 4 * ib);
#if G9_FAST_PK16
            uint32_t ge[8], go[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                const uint32_t w0 = (uint32_t) apply_sgn(lds[rd8(BO + 2 + 8 * ib + 2 * l)], s8 & 15);
                const uint32_t w1 = (uint32_t) apply_sgn(lds[rd8(BO + 2 + 8 * ib + 2 * l + 1)], s8 >> 4);
                ge[2 * l] = g9_sx_even(w0); go[2 * l] = g9_sx_odd(w0);
                ge[2 * l + 1] = g9_sx_even(w1); go[2 * l + 1] = g9_sx_odd(w1);
            }
            const int ls = aux >> 28;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t sumu = 0xFFFC0000u;
#pragma unroll
                for (int l = 0; l < 4; ++l)
                    sumu = fast_pk_dot2<SY>(ge[2 * l], go[2 * l], ge[2 * l + 1], go[2 * l + 1],
                                            (uint32_t) YQT(t, ib, 2 * l), (uint32_t) YQT(t, ib, 2 * l + 1), bias, sumu);
                int sumi = (int) sumu;
                sumi = (ls * sumi + sumi / 2) / 2;
                s[t] += dw * YDT(t, ib) * sumi;
            }
#else
            int g[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                g[2 * l] = apply_sgn(lds[rd8(BO + 2 + 8 * ib + 2 * l)], s8 & 15);
                g[2 * l + 1] = apply_sgn(lds[rd8(BO + 2 + 8 * ib + 2 * l + 1)], s8 >> 4);
            }
            const int ls = aux >> 28;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) sumi = g9_sdot4(g[i], YQT(t, ib, i), sumi, false);
                sumi = (ls * sumi + sumi / 2) / 2;
                s[t] += dw * YDT(t, ib) * sumi;
            }
#endif
            if constexpr (SB) __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += s[t];
    }
};

template <> struct FastN<GGML_TYPE_IQ3_S> {
    static constexpr bool ok = true;
    template <int BO, int NT, bool SB, bool SY = true, class YP> static __device__ __forceinline__ void run(const uint32_t * w, YP yq, int64_t ys, const uint32_t * lds, float (&acc)[NT]) {
        const float dw = h2f_bits(rd16(BO));
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qh = rd8(BO + 66 + ib);
            const uint32_t sg = rd32(BO + 74 + 4 * ib);
            const uint32_t qa = rd32(BO + 2 + 8 * ib), qb = rd32(BO + 2 + 8 * ib + 4);
#if G9_FAST_PK16
            uint32_t ge[8], go[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = l < 2 ? qa : qb;
                const uint32_t i1 = ((qq >> (16 * (l & 1))) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
                const uint32_t i2 = ((qq >> (16 * (l & 1) + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                const uint32_t w0 = (uint32_t) apply_sgn(lds[i1], sp & 15), w1 = (uint32_t) apply_sgn(lds[i2], sp >> 4);
                ge[2 * l] = g9_sx_even(w0); go[2 * l] = g9_sx_odd(w0);
                ge[2 * l + 1] = g9_sx_even(w1); go[2 * l + 1] = g9_sx_odd(w1);
            }
            const int sc = 1 + 2 * ((rd8(BO + 106 + ib / 2) >> (4 * (ib & 1))) & 0x0F);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t ye, yo;
                fast_pk_sy<SY>((uint32_t) YQT(t, ib, 0), ye, yo);
                uint32_t a = fast_pk_mul<SY>(ge[0], ye);
                a = fast_pk_mad<SY>(go[0], yo, a);
#pragma unroll
                for (int i = 1; i < 8; ++i) {
                    fast_pk_sy<SY>((uint32_t) YQT(t, ib, i), ye, yo);
                    a = fast_pk_mad<SY>(ge[i], ye, a);
                    a = fast_pk_mad<SY>(go[i], yo, a);
                }
                const int sumi = g9_hadd16(a) * sc;
                s[t] += dw * YDT(t, ib) * sumi;
            }
#else
            int g[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = l < 2 ? qa : qb;
                const uint32_t i1 = ((qq >> (16 * (l & 1))) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
                const uint32_t i2 = ((qq >> (16 * (l & 1) + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                g[2 * l] = apply_sgn(lds[i1], sp & 15);
                g[2 * l + 1] = apply_sgn(lds[i2], sp >> 4);
            }
            const int sc = 1 + 2 * ((rd8(BO + 106 + ib / 2) >> (4 * (ib & 1))) & 0x0F);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) sumi = g9_sdot4(g[i], YQT(t, ib, i), sumi, false);
                sumi *= sc;
                s[t] += dw * YDT(t, ib) * sumi;
            }
#endif
            if constexpr (SB) __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += s[t];
    }
};

// IQ2_S / IQ2_XS: two half sums (s0: groups 0-3, s1: 4-7) with 4-bit scales; G: the decoded groups of a sub-block
template <int NT, bool SY = true, class YP> static __device__ __forceinline__ void fastn_iq2h(const int (&g)[8], uint32_t sc, float dw, YP yq, int64_t ys, int ib, float (&s)[NT]) {
    const int ls0 = sc & 0x0F, ls1 = sc >> 4;
#if G9_FAST_PK16
    const uint32_t bias = g9_pkbias_v();
    uint32_t ge[8], go[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { ge[i] = g9_sx_even((uint32_t) g[i]); go[i] = g9_sx_odd((uint32_t) g[i]); }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        uint32_t u0 = 0xFFFE0000u, u1 = 0xFFFE0000u;
        u0 = fast_pk_dot2<SY>(ge[0], go[0], ge[1], go[1], (uint32_t) YQT(t, ib, 0), (uint32_t) YQT(t, ib, 1), bias, u0);
        u0 = fast_pk_dot2<SY>(ge[2], go[2], ge[3], go[3], (uint32_t) YQT(t, ib, 2), (uint32_t) YQT(t, ib, 3), bias, u0);
        u1 = fast_pk_dot2<SY>(ge[4], go[4], ge[5], go[5], (uint32_t) YQT(t, ib, 4), (uint32_t) YQT(t, ib, 5), bias, u1);
        u1 = fast_pk_dot2<SY>(ge[6], go[6], ge[7], go[7], (uint32_t) YQT(t, ib, 6), (uint32_t) YQT(t, ib, 7), bias, u1);
        const int s0 = (int) u0, s1 = (int) u1;
        const int sumi = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
        s[t] += dw * YDT(t, ib) * sumi;
    }
#else
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) s0 = g9_sdot4(g[i], YQT(t, ib, i), s0, false);
#pragma unroll
        for (int i = 4; i < 8; ++i) s1 = g9_sdot4(g[i], YQT(t, ib, i), s1, false);
        const int sumi = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
        s[t] += dw * YDT(t, ib) * sumi;
    }
#endif
}

template <> struct FastN<GGML_TYPE_IQ2_S> {
    static constexpr bool ok = true;
    template <int BO, int NT, bool SB, bool SY = true, class YP> static __device__ __forceinline__ void run(const uint32_t * w, YP yq, int64_t ys, const uint32_t * lds, float (&acc)[NT]) {
        const float dw = h2f_bits(rd16(BO));
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qs = rd32(BO + 2 + 4 * ib), sg = rd32(BO + 34 + 4 * ib);
            const uint32_t qh = rd8(BO + 66 + ib), sc = rd8(BO + 74 + ib);
            int g[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                if constexpr (NT == 4) {
                    // Nonzero IQ2 grid bytes each borrow. Cancel the incoming
                    // borrow in bytes 1..3 and select signed bytes with v_perm.
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t v = lds[2 * gi + h];
                        const uint32_t sel = (__umul24((sp >> (4*h)) & 15u, 0x00810204u) & 0x04040404u) | 0x03020100u;
                        g[2 * l + h] = (int) __builtin_amdgcn_perm(0x01010100u - v, v, sel);
                    }
                } else {
                    g[2 * l] = apply_sgn(lds[2 * gi], sp & 15);
                    g[2 * l + 1] = apply_sgn(lds[2 * gi + 1], sp >> 4);
                }
            }
            fastn_iq2h<NT, SY>(g, sc, dw, yq, ys, ib, s);
            if constexpr (SB) __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += s[t];
    }
};

template <> struct FastN<GGML_TYPE_IQ2_XS> {
    static constexpr bool ok = true;
    template <int BO, int NT, bool SB, bool SY = true, class YP> static __device__ __forceinline__ void run(const uint32_t * w, YP yq, int64_t ys, const uint32_t * lds, float (&acc)[NT]) {
        const float dw = h2f_bits(rd16(BO));
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qa = rd32(BO + 2 + 8 * ib), qb = rd32(BO + 2 + 8 * ib + 4);
            const uint32_t sc = rd8(BO + 66 + ib);
            int g[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t q = ((l < 2 ? qa : qb) >> (16 * (l & 1))) & 0xFFFF;
                const uint32_t gi = q & 0x1FF;
                const uint32_t s8 = ksigns8(q >> 9);
                g[2 * l] = apply_sgn(lds[2 * gi], s8 & 15);
                g[2 * l + 1] = apply_sgn(lds[2 * gi + 1], s8 >> 4);
            }
            fastn_iq2h<NT, SY>(g, sc, dw, yq, ys, ib, s);
            if constexpr (SB) __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += s[t];
    }
};

template <> struct FastN<GGML_TYPE_IQ2_XXS> {
    static constexpr bool ok = true;
    template <int BO, int NT, bool SB, bool SY = true, class YP> static __device__ __forceinline__ void run(const uint32_t * w, YP yq, int64_t ys, const uint32_t * lds, float (&acc)[NT]) {
        const float dw = h2f_bits(rd16(BO));
#if G9_FAST_PK16
        const uint32_t bias = g9_pkbias_v();
#endif
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t q2 = rd32(BO + 2 + 8 * ib), aux = rd32(BO + 2 + 8 * ib + 4);
#if G9_FAST_PK16
            uint32_t ge[8], go[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t gi = (q2 >> (8 * k)) & 0xFF;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * k, 7));
                const uint32_t w0 = (uint32_t) apply_sgn(lds[2 * gi], s8 & 15), w1 = (uint32_t) apply_sgn(lds[2 * gi + 1], s8 >> 4);
                ge[2 * k] = g9_sx_even(w0); go[2 * k] = g9_sx_odd(w0);
                ge[2 * k + 1] = g9_sx_even(w1); go[2 * k + 1] = g9_sx_odd(w1);
            }
            const int ls = aux >> 27 | 1;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t sumu = 0xFFFC0000u;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    sumu = fast_pk_dot2<SY>(ge[2 * k], go[2 * k], ge[2 * k + 1], go[2 * k + 1],
                                            (uint32_t) YQT(t, ib, 2 * k), (uint32_t) YQT(t, ib, 2 * k + 1), bias, sumu);
                const int sumi = (int) sumu * ls / 8;
                s[t] += dw * YDT(t, ib) * sumi;
            }
#else
            int g[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t gi = (q2 >> (8 * k)) & 0xFF;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * k, 7));
                g[2 * k] = apply_sgn(lds[2 * gi], s8 & 15);
                g[2 * k + 1] = apply_sgn(lds[2 * gi + 1], s8 >> 4);
            }
            const int ls = aux >> 27 | 1;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) sumi = g9_sdot4(g[i], YQT(t, ib, i), sumi, false);
                sumi = sumi * ls / 8;
                s[t] += dw * YDT(t, ib) * sumi;
            }
#endif
            if constexpr (SB) __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += s[t];
    }
};

template <> struct FastN<GGML_TYPE_IQ4_XS> {
    static constexpr bool ok = true;
    template <int BO, int NT, bool SB, bool SY = true, class YP> static __device__ __forceinline__ void run(const uint32_t * w, YP yq, int64_t ys, const uint32_t *, float (&acc)[NT]) {
        const uint32_t tb[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};   // kvalues_iq4nl
        const float dw = h2f_bits(rd16(BO));
        const uint32_t sh = rd16(BO + 2);
#if G9_FAST_PK16
        const uint32_t bias = g9_pkbias_v();
#endif
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
#if G9_FAST_PK16
            uint32_t loe[4], loo[4], hie[4], hio[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = rd32(BO + 8 + 16 * ib + 4 * j);
                const uint32_t wl = (uint32_t) tab16(q & 0x0F0F0F0Fu, tb), wh = (uint32_t) tab16((q >> 4) & 0x0F0F0F0Fu, tb);
                loe[j] = g9_sx_even(wl); loo[j] = g9_sx_odd(wl);
                hie[j] = g9_sx_even(wh); hio[j] = g9_sx_odd(wh);
            }
            const int ls = ((rd8(BO + 4 + ib / 2) >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 0x03) << 4);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t sumu = 0xFFF80000u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumu = fast_pk_dot1<SY>(loe[j], loo[j], (uint32_t) YQT(t, ib, j), bias, sumu);
                    sumu = fast_pk_dot1<SY>(hie[j], hio[j], (uint32_t) YQT(t, ib, j + 4), bias, sumu);
                }
                const int sumi = (int) sumu * (ls - 32);
                s[t] += dw * YDT(t, ib) * sumi;
            }
#else
            int lo[4], hi[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = rd32(BO + 8 + 16 * ib + 4 * j);
                lo[j] = tab16(q & 0x0F0F0F0Fu, tb); hi[j] = tab16((q >> 4) & 0x0F0F0F0Fu, tb);
            }
            const int ls = ((rd8(BO + 4 + ib / 2) >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 0x03) << 4);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = g9_sdot4(lo[j], YQT(t, ib, j), sumi, false);
                    sumi = g9_sdot4(hi[j], YQT(t, ib, j + 4), sumi, false);
                }
                sumi *= ls - 32;
                s[t] += dw * YDT(t, ib) * sumi;
            }
#endif
            if constexpr (SB) __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += s[t];
    }
};

#ifdef G9_GFX900
// Q8_0 multi-column (gfx900): unpack each pair of weight dwords once across all NT columns (3 VALU ops/dword/col vs 6)
template <> struct FastN<GGML_TYPE_Q8_0> {
    static constexpr bool ok = true;
    template <int BO, int NT, bool SB, bool SY = true, class YP> static __device__ __forceinline__ void run(const uint32_t * w, YP yq, int64_t ys, const uint32_t *, float (&acc)[NT]) {
        const float dw = h2f_bits(rd16(BO));
#if G9_FAST_PK16
        const uint32_t bias = g9_pkbias_v();
#endif
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t w0 = rd32(BO + 2 + 8 * h), w1 = rd32(BO + 6 + 8 * h);
#if G9_FAST_PK16
            const uint32_t e0 = g9_sx_even(w0), o0 = g9_sx_odd(w0);
            const uint32_t e1 = g9_sx_even(w1), o1 = g9_sx_odd(w1);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t sumu = 0xFFFE0000u;
                sumu = fast_pk_dot1<SY>(e0, o0, (uint32_t) YQT(t, 0, 2 * h), bias, sumu);
                sumu = fast_pk_dot1<SY>(e1, o1, (uint32_t) YQT(t, 0, 2 * h + 1), bias, sumu);
                s[t] += dw * YDT(t, 0) * (int) sumu;
            }
#else
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int sumi = g9_sdot4((int) w0, YQT(t, 0, 2 * h), 0, false);
                sumi = g9_sdot4((int) w1, YQT(t, 0, 2 * h + 1), sumi, false);
                s[t] += dw * YDT(t, 0) * sumi;
            }
#endif
        }
        if constexpr (SB) __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += s[t];
    }
};
#endif
// IQ4_NL: the one-column body is already cheap to decode (3 v_perm a word) and keeps its own order (two halves)
#undef YQT
#undef YDT

// load the words [LO, HI) of a full superblock (every quad that holds one of them; tail dwords one by one)
template <int W, int LO, int HI>
static __device__ __forceinline__ void load_words(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = LO / 4; q <= (HI - 1) / 4 && q < Q; ++q) {
#ifdef G9_GFX900
        const u32x4 v = g9_nt_load((const GAS u32x4 *) (sb + q * 1024) + lane);
#elif defined(__HIP_DEVICE_COMPILE__)
        const u32x4 v = __builtin_nontemporal_load((const GAS u32x4 *) (sb + q * 1024) + lane);
#else
        const u32x4 v = *((const GAS u32x4 *) (sb + q * 1024) + lane);
#endif
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int w = 4 * Q > LO ? 4 * Q : LO; w < HI; ++w)
#ifdef G9_GFX900
        wv[w] = g9_nt_load((const GAS uint32_t *) (sb + Q * 1024 + (w - 4 * Q) * 256) + lane);
#elif defined(__HIP_DEVICE_COMPILE__)
        wv[w] = __builtin_nontemporal_load((const GAS uint32_t *) (sb + Q * 1024 + (w - 4 * Q) * 256) + lane);
#else
        wv[w] = *((const GAS uint32_t *) (sb + Q * 1024 + (w - 4 * Q) * 256) + lane);
#endif
}

// one block's products for NT columns (variant V); yb: column 0's q8_1 ints for the block
template <ggml_type T, int NT, int V, int BO>
static __device__ __forceinline__ void fast_blk(const uint32_t * wv, const CAS int * yb, int64_t ystride, const uint32_t * lds, float (&acc)[NT]) {
    if constexpr (V == 0 || NT == 1 || !FastN<T>::ok) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += Fast<T>::template block<BO>(wv, yb + t * ystride * 9, lds);
    } else if constexpr (V <= 2) {
        FastN<T>::template run<BO, NT, V == 2, true>(wv, yb, ystride * 9, lds, acc);
    } else {
        const GAS int * yv = (const GAS int *) (const int *) yb;
        asm volatile("" : "+v"(yv));   // hide the uniform address: vector (global) loads, not scalar
        FastN<T>::template run<BO, NT, V == 4, false>(wv, yv, ystride * 9, lds, acc);
    }
}

// one ggml block at a time: only its words are live (a whole g = 2 superblock in registers costs occupancy)
template <ggml_type T, int NT, int V, int B, int G, int BS, int BPQ, int W>
static __device__ __forceinline__ void fast_blocks(const uint8_t * sb, int lane, const CAS int * y0, int64_t ystride, int64_t yoff,
                                                   float (&acc)[NT], const uint32_t * lds) {
    if constexpr (B < G) {
        uint32_t wv[W];
        load_words<W, B * BS / 4, ((B + 1) * BS + 3) / 4>(sb, lane, wv);
        fast_blk<T, NT, V, B * BS>(wv, y0 + (yoff + B * BPQ) * 9, ystride, lds, acc);
        fast_blocks<T, NT, V, B + 1, G, BS, BPQ, W>(sb, lane, y0, ystride, yoff, acc, lds);
    }
}

// a whole superblock already in registers: its G blocks' products in block order (as fast_blocks)
template <ggml_type T, int NT, int V, int B, int G, int BS, int BPQ, int W>
static __device__ __forceinline__ void fast_sb(const uint32_t * wv, const CAS int * y0, int64_t ystride, int64_t yoff, float (&acc)[NT],
                                               const uint32_t * lds) {
    if constexpr (B < G) {
        fast_blk<T, NT, V, B * BS>(wv, y0 + (yoff + B * BPQ) * 9, ystride, lds, acc);
        fast_sb<T, NT, V, B + 1, G, BS, BPQ, W>(wv, y0, ystride, yoff, acc, lds);
    }
}

// one column, Q8_0 and NVFP4 (IQ4_NL measured slower with it: Inkling GSQ expert down 21.6 -> 23.9 us): the next superblock's words are loaded
// before this one's products (two register sets), so a wave keeps a load in flight while it computes. The products
// and their order are fast_blocks', so the output is unchanged. G9_FAST_PF=0 at build time: off.
#ifndef G9_FAST_PF
#define G9_FAST_PF 1
#endif

// the multi-column tail (a partial superblock group): one block's words at a time (dword layout of the tail), so the
// tail does not set the kernel's VGPR count
template <ggml_type T, int NT, int V, int B, int G, int BS, int BPQ, int W>
static __device__ __forceinline__ void fast_blocks_tailn(const uint8_t * sb, int lane, const CAS int * y0, int64_t ystride, int64_t yoff,
                                                         float (&acc)[NT], const uint32_t * lds, int rem, int W_tail) {
    if constexpr (B < G - 1) {
        if (B < rem) {
            uint32_t wv[W];
            constexpr int LO = B * BS / 4, HI = ((B + 1) * BS + 3) / 4;
#pragma unroll
            for (int w = LO; w < HI; ++w) wv[w] = w < W_tail ? g9_nt_load((const GAS uint32_t *) (sb + w * 256) + lane) : 0u;
            fast_blk<T, NT, V, B * BS>(wv, y0 + (yoff + B * BPQ) * 9, ystride, lds, acc);
        }
        fast_blocks_tailn<T, NT, V, B + 1, G, BS, BPQ, W>(sb, lane, y0, ystride, yoff, acc, lds, rem, W_tail);
    }
}

template <ggml_type T, int B, int G, int BS, int BPQ>
static __device__ __forceinline__ void fast_blocks_tail(const uint32_t * wv, const CAS int * yb, float & acc, const uint32_t * lds, int rem) {
    if constexpr (B < G - 1) {
        if (B < rem) acc += Fast<T>::template block<B * BS>(wv, yb + B * BPQ * 9, lds);
        fast_blocks_tail<T, B + 1, G, BS, BPQ>(wv, yb, acc, lds, rem);
    }
}

// NT > 1 (MTP verify, chunked prefill): fewer waves a SIMD, more registers (at 4 waves / 64 VGPRs the 2..8-column
// kernels spilled 300-1000 registers to scratch: 2-4x the one-column time)
#ifndef G9_FASTN_WPE
#define G9_FASTN_WPE 2
#endif
template <ggml_type T, int NT, int V>
static __device__ __forceinline__ void mv_fast_body(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride);
template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    mv_fast_body<T, NT, 0>(Wm, y, ystride, out, ostride, N, nsb_full, rem, W_tail, rg_bytes, pstride);
}
template <ggml_type T, int NT, int V>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FASTN_WPE))) k_mv_fastn(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    mv_fast_body<T, NT, V>(Wm, y, ystride, out, ostride, N, nsb_full, rem, W_tail, rg_bytes, pstride);
}
template <ggml_type T, int NT, int V>
static __device__ __forceinline__ void mv_fast_body(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    extern __shared__ float red[];
    __shared__ uint32_t lds[Fast<T>::lds_words > 0 ? Fast<T>::lds_words : 1];
    Fast<T>::init(lds);
    __syncthreads();
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) y;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if constexpr (G9_FAST_PF && NT == 1 && (T == GGML_TYPE_Q8_0 || T == GGML_TYPE_NVFP4)) {
        uint32_t wa[W], wb[W];
        int j = wg;
        if (j < nsb_full) load_words<W, 0, W>(base + (size_t) j * W * 256, lane, wa);
        while (j < nsb_full) {
            const int j1 = j + SG;
            if (j1 < nsb_full) load_words<W, 0, W>(base + (size_t) j1 * W * 256, lane, wb);
            fast_sb<T, NT, V, 0, G, BS, BPQ, W>(wa, y0, ystride, (int64_t) j * G * BPQ, acc, lds);
            if (j1 >= nsb_full) break;
            const int j2 = j1 + SG;
            if (j2 < nsb_full) load_words<W, 0, W>(base + (size_t) j2 * W * 256, lane, wa);
            fast_sb<T, NT, V, 0, G, BS, BPQ, W>(wb, y0, ystride, (int64_t) j1 * G * BPQ, acc, lds);
            j = j2;
        }
    } else
        for (int j = wg; j < nsb_full; j += SG)
            fast_blocks<T, NT, V, 0, G, BS, BPQ, W>(base + (size_t) j * W * 256, lane, y0, ystride, (int64_t) j * G * BPQ, acc, lds);
    if (rem && wg == nsb_full % SG) {
        const int j = nsb_full;
        const uint8_t * sb = base + (size_t) j * W * 256;
        if constexpr (NT > 1) {
            fast_blocks_tailn<T, NT, V, 0, G, BS, BPQ, W>(sb, lane, y0, ystride, (int64_t) j * G * BPQ, acc, lds, rem, W_tail);
        } else {
            uint32_t wv[W];
#pragma unroll
            for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? g9_nt_load((const GAS uint32_t *) (sb + w * 256) + lane) : 0u;
#pragma unroll
            for (int t = 0; t < NT; ++t) fast_blocks_tail<T, 0, G, BS, BPQ>(wv, y0 + (t * ystride + (int64_t) j * G * BPQ) * 9, acc[t], lds, rem);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
            if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
        }
    }
}

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_ids(const uint8_t * __restrict__ W0, const uint8_t * const * __restrict__ exps, size_t mat_bytes,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    const int e = ids[z];
    mv_fast_body<T, 1, 0>(exps ? exps[e] : W0 + (size_t) e * mat_bytes, y + z * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

// two expert matrices of one type and layout (MoE gate and up) in one launch: blockIdx.z < nz the first, else the second
template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_ids2(const uint8_t * __restrict__ Wa,
        const uint8_t * __restrict__ Wb, const uint8_t * const * __restrict__ expsa, const uint8_t * const * __restrict__ expsb, size_t mat_bytes, const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, int64_t yz,
        float * __restrict__ oa, float * __restrict__ ob, int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    const int e = ids[z];
    const uint8_t * const * ex = b ? expsb : expsa;
    mv_fast_body<T, 1, 0>(ex ? ex[e] : (b ? Wb : Wa) + (size_t) e * mat_bytes, y + z * yz, 0, (b ? ob : oa) + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}
template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_pair(const uint8_t * __restrict__ W0,
        const uint8_t * __restrict__ W1, const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1, float * __restrict__ o0,
        float * __restrict__ o1, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = blockIdx.z != 0;
    mv_fast_body<T, 1, 0>(b ? W1 : W0, b ? y1 : y0, 0, b ? o1 : o0, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

struct QuadArgs { const uint8_t * W[4]; const block_q8_1 * y[4]; float * o[4]; int N[4]; int nrg[4]; F32Jobs f; int64_t ys[4]; };
// z >= 4: the fp32 jobs, RB = blockDim / 256 rows a block; each row's 256 threads sum as k_mv_f32_multi (thread t:
// k = t, t + 256, .. in 9-stride batches, one FMA chain; then the wave sums, then the 4 waves in order)
__device__ __forceinline__ void quad_f32(const F32Jobs & f, int z) {
    __shared__ float sh[8];
    const int RB = blockDim.x >> 8, h = threadIdx.x >> 8, t = threadIdx.x & 255, nr = f.n0[f.nj], nc = f.nt > 1 ? f.nt : 1;
    const int r0 = ((z - 4) * (int) gridDim.x + (int) blockIdx.x) * RB;
    if (r0 >= nr * nc) return;   // the whole block
    const int ra = r0 + h, col = ra / nr, rg = ra - col * nr;   // nt columns: rows nr apart a column
    const bool ok = ra < nr * nc;
    int i = 0;
    float s = 0.0f;
    if (ok) {
        while (i + 1 < f.nj && rg >= f.n0[i + 1]) ++i;
        const float * __restrict__ w = f.W[i] + (int64_t) (rg - f.n0[i]) * f.K, * __restrict__ x = f.x[i] + (int64_t) col * f.K;
        const int n = f.K;
        for (int k0 = t; k0 < n; k0 += 9 * 256) {
            float va[9], vb[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) { const int k = k0 + u * 256; va[u] = k < n ? g9_nt_load(w + k) : 0.0f; vb[u] = k < n ? x[k] : 0.0f; }
#pragma unroll
            for (int u = 0; u < 9; ++u) if (k0 + u * 256 < n) s = fmaf(va[u], vb[u], s);   // mv.hip is built without contraction: the FMA of inkling.hip's strided_dot by hand
        }
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = s;
    __syncthreads();
    if (t == 0 && ok) {
        float a = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) a += sh[4 * h + j];
        f.y[i][(int64_t) col * (f.n0[i + 1] - f.n0[i]) + rg - f.n0[i]] = a;
    }
}
template <ggml_type T, int NT = 1>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_quad(QuadArgs a, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    if (z >= 4) { quad_f32(a.f, z); return; }
    if ((int) blockIdx.x >= a.nrg[z]) return;   // the whole block: past this matrix's row groups
    mv_fast_body<T, NT, 0>(a.W[z], a.y[z], NT > 1 ? a.ys[z] : 0, a.o[z], NT > 1 ? a.N[z] : 0, a.N[z], nsb_full, rem, W_tail, rg_bytes, 0);
}

// MoE prefill: items (expert, first row) of NT rows each, blockIdx.z = the item
template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FASTN_WPE))) k_mv_fastn_items(const uint8_t * __restrict__ W0,
        const uint8_t * const * __restrict__ exps, size_t mat_bytes, const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N,
        int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int2 it = items[blockIdx.z];
    mv_fast_body<T, NT, 0>(exps ? exps[it.x] : W0 + (size_t) it.x * mat_bytes, y + (int64_t) it.y * ys, ys, out + (int64_t) it.y * os, os, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_gate8(const uint8_t * __restrict__ W0, const uint8_t * const * __restrict__ exps, size_t mat_bytes,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    const int e = ids[z];
    mv_fast_body<T, 1, 0>(exps ? exps[e] : W0 + (size_t) e * mat_bytes, y + (z / 8) * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

// ---- launches
template <ggml_type T, int NT>
void mvk_fast(const DevMat & Wd, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    static const bool nt_old = NT > 1 && getenv("G9_FASTN_OLD") != nullptr;   // A/B: 2..8 columns in the 4-wave kernel
    if (NT == 1 || nt_old)
        k_mv_fast<T, NT><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
            (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
    else if constexpr (NT > 1) {
        static const int fv = getenv("G9_FASTN_V") ? atoi(getenv("G9_FASTN_V")) : 2;   // mv_fast.inc variants (NT 2..4)
#define G9_FN(V) k_mv_fastn<T, NT, V><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,                     (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps)
        // a type without a FastN body runs Fast<T>::block in every variant (fast_blk): only variant 0 is built
        if (NT > 4 || !FastN<T>::ok || fv == 0) G9_FN(0);
        else if constexpr (NT <= 4 && FastN<T>::ok) { if (fv == 1) G9_FN(1); else if (fv == 2) G9_FN(2); else if (fv == 3) G9_FN(3); else G9_FN(4); }
#undef G9_FN
    }
}

template <ggml_type T, int NT>
void mvk_fast_wide(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps) {
    const V4Layout & L = W.L;
    const int S = waves_for(L);
    k_mv_fastn<T, NT, 2><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(W.mat(m), y, ys, out, os, (int) L.N, (int) L.nsb_full,
        L.rem, L.W_tail, L.rg_bytes, ps);
}

template <ggml_type T>
void mvk_fast_ids(const DevMat & W, const int * ids, int nz, const block_q8_1 * y, int64_t yz, float * out, int64_t oz, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) nz);
    k_mv_fast_ids<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(W.d, W.exps, L.mat_bytes, ids, y, yz, out, oz, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail,
        L.rg_bytes);
}
template <ggml_type T>
void mvk_fast_ids2(const DevMat & A, const DevMat & B, const int * ids, int nz, const block_q8_1 * y, int64_t yz, float * oa, float * ob, int64_t oz,
                   hipStream_t s) {
    const V4Layout & L = A.L;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) (2 * nz));
    k_mv_fast_ids2<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(A.d, B.d, A.exps, B.exps, L.mat_bytes, ids, nz, y, yz, oa, ob, oz, (int) L.N, (int) L.nsb_full,
        L.rem, L.W_tail, L.rg_bytes);
}
template <ggml_type T>
void mvk_fast_gate8(const DevMat & W, const int * ids, int rows, const block_q8_1 * y, float * out, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) (8 * rows));
    k_mv_gate8<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(W.d, W.exps, L.mat_bytes, ids, y, L.K / QK8, out, L.N, (int) L.N, (int) L.nsb_full, L.rem,
        L.W_tail, L.rg_bytes);
}
template <ggml_type T>
void mvk_fast_items(const DevMat & W, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = waves_for(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) n);
    k_mv_fastn_items<T, 8><<<grid, 64 * S, 8 * S * 64 * sizeof(float), s>>>(W.d, W.exps, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem,
        L.W_tail, L.rg_bytes);
}
template <ggml_type T>
void mvk_fast_items_w(const DevMat & W, int w, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = waves_for(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) n);
    if (w == 1) k_mv_fastn_items<T, 1><<<grid, 64 * S, 1 * S * 64 * sizeof(float), s>>>(W.d, W.exps, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
    else if (w == 2) k_mv_fastn_items<T, 2><<<grid, 64 * S, 2 * S * 64 * sizeof(float), s>>>(W.d, W.exps, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
    else k_mv_fastn_items<T, 4><<<grid, 64 * S, 4 * S * 64 * sizeof(float), s>>>(W.d, W.exps, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
}
template <ggml_type T>
bool mvk_fast_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f, int nt) {
    if (nt < 1 || nt > 8) return false;
    QuadArgs a{};
    int mx = 0;
    const int S = waves_for(W[0]->L);
    if (f && (64 * S) % 256 != 0) return false;
    for (int i = 0; i < 4; ++i) {
        if (waves_for(W[i]->L) != S) return false;
        a.W[i] = W[i]->mat(0); a.y[i] = (const block_q8_1 *) y[i]; a.o[i] = o[i]; a.N[i] = (int) W[i]->L.N; a.nrg[i] = (int) W[i]->L.n_rg;
        a.ys[i] = W[i]->L.K / 32;
        mx = std::max(mx, a.nrg[i]);
    }
    const V4Layout & L = W[0]->L;
    int zf = 0;
    if (f) {   // the fp32 rows in extra z slices of mx blocks, RB rows a block
        a.f = *f;
        a.f.nt = nt;
        const int RB = 64 * S / 256, nfb = (f->n0[f->nj] * nt + RB - 1) / RB;
        zf = (nfb + mx - 1) / mx;
    }
    const dim3 g((unsigned) mx, 1, 4 + zf);
    const size_t sm = (size_t) nt * S * 64 * sizeof(float);
    const int nsb = (int) L.nsb_full;
    switch (nt) {
        case 1: k_mv_fast_quad<T, 1><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        case 2: k_mv_fast_quad<T, 2><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        case 3: k_mv_fast_quad<T, 3><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        case 4: k_mv_fast_quad<T, 4><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        case 5: k_mv_fast_quad<T, 5><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        case 6: k_mv_fast_quad<T, 6><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        case 7: k_mv_fast_quad<T, 7><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        default: k_mv_fast_quad<T, 8><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
    }
    return true;
}
template <ggml_type T>
void mvk_fast_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s) {
    const V4Layout & L = A.L;
    const int S = waves_for(L);
    k_mv_fast_pair<T><<<dim3((unsigned) L.n_rg, 1, 2), 64 * S, S * 64 * sizeof(float), s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya,
        (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
}

#define G9_INST_FAST(T, NT) \
    static_assert(Fast<T>::ok && fast_type(T), "mv_common.cuh fast_type and Fast<T> differ"); \
    template void mvk_fast<T, NT>(const DevMat &, int64_t, const void *, int64_t, float *, int64_t, int, int64_t, hipStream_t);
#define G9_INST_FAST_WIDE(T, NT) \
    template void mvk_fast_wide<T, NT>(const DevMat &, int64_t, const block_q8_1 *, int64_t, float *, int64_t, hipStream_t, int, int64_t);
// the MoE decode launches, the prefill items, the pair
#define G9_INST_FAST_MOE(T) \
    template void mvk_fast_ids<T>(const DevMat &, const int *, int, const block_q8_1 *, int64_t, float *, int64_t, hipStream_t); \
    template void mvk_fast_ids2<T>(const DevMat &, const DevMat &, const int *, int, const block_q8_1 *, int64_t, float *, float *, int64_t, hipStream_t); \
    template void mvk_fast_items<T>(const DevMat &, const int2 *, int, const block_q8_1 *, int64_t, float *, int64_t, hipStream_t); \
    template void mvk_fast_items_w<T>(const DevMat &, int, const int2 *, int, const block_q8_1 *, int64_t, float *, int64_t, hipStream_t); \
    template void mvk_fast_pair<T>(const DevMat &, const void *, float *, const DevMat &, const void *, float *, hipStream_t);
#define G9_INST_FAST_GATE8(T) \
    template void mvk_fast_gate8<T>(const DevMat &, const int *, int, const block_q8_1 *, float *, hipStream_t);
#define G9_INST_FAST_QUAD(T) \
    template bool mvk_fast_quad<T>(const DevMat * const[4], const void * const[4], float * const[4], hipStream_t, const F32Jobs *, int);

} // namespace g9
