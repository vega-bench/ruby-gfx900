// mv_row.inc - the gfx906 decode matvec of the llama.cpp gfx906 patch (G0ldd1/mi50-playground,
// llama.cpp/gfx906-kernels.patch, ggml/src/ggml-cuda/g906-mmvq.cuh), ported as is for the ROW layout
// (ggml's own row-major bytes). Included by the mv_row_*.hip units.
//
// Copyright (c) 2023-2026 The ggml authors. MIT License: permission is hereby granted, free of charge, to any person
// obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software
// without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions: The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
//
// Why a second layout: this kernel gives each lane a 32-weight chunk of one row (activations in registers across R
// rows, the super-block header shared by shuffles), which the v4 lane = row layout cannot express. Decoders, LDS grid
// and sign tables, rows-a-block table (pick_r) are unchanged from the fork; the host side keeps the fork's launch
// rules (launch1) minus the off-by-default variants (WIDE, PIPE).
#define G906_DEVICE 1

#include "mv_common.cuh"

namespace g9 {
namespace fk {

typedef unsigned int u4v __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ int dot4(int a, int b, int c) { return g9_sdot4(a, b, c, false); }   // g9_dot.h
// a 16-byte load at a 4-byte aligned address (gfx9's unaligned mode)
static __device__ __forceinline__ u4v ld16(const void * p) { return *(const u4v *) p; }
// weight loads: streamed once, so nontemporal (slc/glc via g9_nt_load on gfx900) keeps them from evicting the hot activations;
// G906_NT=0/1 overrides explicitly; G9_NO_NT_LOAD disables on gfx900.
template <class T> static __device__ __forceinline__ T ldw(const void * p) {
#if defined(G906_NT)
#  if G906_NT && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load((const T *) p);
#  else
    return *(const T *) p;
#  endif
#else
    return g9_nt_load((const T *) p);
#endif
}
static __device__ __forceinline__ u4v ldw16(const void * p) { return ldw<u4v>(p); }
template <> __device__ __forceinline__ uint2 ldw<uint2>(const void * p) {
    const unsigned long long v = ldw<unsigned long long>(p); uint2 r; r.x = (uint32_t) v; r.y = (uint32_t) (v >> 32); return r;
}
static __device__ __forceinline__ float h2f_lo(uint32_t w) {
    const unsigned short b = (unsigned short) (w & 0xffffu);
    half h;
    __builtin_memcpy(&h, &b, 2);
    return __half2float(h);
}
static __device__ __forceinline__ float h2f_hi(uint32_t w) { return h2f_lo(w >> 16); }

// Packed-16 dot products for gfx900 (!G9_HAS_DOT): activations are pre-unpacked into signed 16-bit (even, odd) pairs
// once in load_y_pk and reused across all R rows (and GATE), and for NC > 1 each chunk's weights are unpacked once
// per half (8 VGPRs reused across halves A and B) across all NC columns. Gated by a compile-time VGPR budget so
// long-K / multi-column shapes stay at 2+ waves/SIMD without spilling.
#if !G9_HAS_DOT && !defined(G9_NO_PK16_ROW)
#define G9_ROW_PK16 1
#else
#define G9_ROW_PK16 0
#endif
template <bool C, class A, class B> struct cond_t { using type = A; };
template <class A, class B> struct cond_t<false, A, B> { using type = B; };

// 4-dword half-chunk packed-16 dots (8 products/half):
//  - pk_dot4_1:  |w| <= 31 (8*31*127 = 31496 <= 32767), 1 accumulator
//  - pk_dot4_1b: centered q-32 (|q-32| <= 32 -> 8*32*127 = 32512 <= 32767), initial packed-16 bias a0
//  - pk_dot4_2:  |w| <= 62 (4*62*127 = 31496 <= 32767), 2 biased accumulators + 2 v_sad_u16
//  - pk_dot4_4:  |w| <= 128 (2*128*127 = 32512 <= 32767), 4 biased accumulators + 4 v_sad_u16
static __device__ __forceinline__ int pk_dot4_1(const uint32_t (&e)[4], const uint32_t (&o)[4],
                                                const uint32_t (&ye)[4], const uint32_t (&yo)[4]) {
    uint32_t a = g9_pkmulv(e[0], ye[0]);
    a = g9_pkmadv(o[0], yo[0], a);
#pragma unroll
    for (int k = 1; k < 4; ++k) { a = g9_pkmadv(e[k], ye[k], a); a = g9_pkmadv(o[k], yo[k], a); }
    return g9_hadd16(a);
}
static __device__ __forceinline__ int pk_dot4_1b(const uint32_t (&e)[4], const uint32_t (&o)[4],
                                                 const uint32_t (&ye)[4], const uint32_t (&yo)[4], uint32_t a0) {
    uint32_t a = a0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { a = g9_pkmadv(e[k], ye[k], a); a = g9_pkmadv(o[k], yo[k], a); }
    return g9_hadd16(a);
}
static __device__ __forceinline__ int pk_dot4_2(const uint32_t (&e)[4], const uint32_t (&o)[4],
                                                const uint32_t (&ye)[4], const uint32_t (&yo)[4]) {
    const uint32_t bias = g9_pkbias_s();
    uint32_t a = g9_pkmadv(o[0], yo[0], g9_pkmadvs(e[0], ye[0], bias));
    a = g9_pkmadv(o[1], yo[1], g9_pkmadv(e[1], ye[1], a));
    uint32_t b = g9_pkmadv(o[2], yo[2], g9_pkmadvs(e[2], ye[2], bias));
    b = g9_pkmadv(o[3], yo[3], g9_pkmadv(e[3], ye[3], b));
    return (int) g9_sad_u16(b, g9_sad_u16(a, 0xFFFE0000u));
}
static __device__ __forceinline__ int pk_dot4_4(const uint32_t (&e)[4], const uint32_t (&o)[4],
                                                const uint32_t (&ye)[4], const uint32_t (&yo)[4]) {
    const uint32_t bias = g9_pkbias_s();
    uint32_t sumu = 0xFFFC0000u;
#pragma unroll
    for (int k = 0; k < 4; ++k) sumu = g9_sad_u16(g9_pkmadv(o[k], yo[k], g9_pkmadvs(e[k], ye[k], bias)), sumu);
    return (int) sumu;
}
struct YK_pk { uint32_t ae[4], ao[4], be[4], bo[4]; float da, db; int16_t xa, xb; };   // 19 VGPRs
struct Y4_pk { uint32_t ae[4], ao[4], be[4], bo[4]; float d; };                        // 17 VGPRs
struct Y3_pk { uint32_t e[4][2], o[4][2]; float d[4]; int16_t s[4]; };                 // 22 VGPRs
static __device__ __forceinline__ void load_yk_pk(const block_q8_1 * y, int c, YK_pk & Y) {
    const int p = c >> 1, l0 = (c & 1) * 16;
    const block_q8_1 * ya = y + 2 * p;
    const u4v a = ld16(ya->qs + l0), b = ld16(ya[1].qs + l0);
    uint32_t sa = 0u, sb = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        Y.ae[k] = g9_sx_even(a[k]); Y.ao[k] = g9_sx_odd(a[k]); sa = g9_pkadd(sa, g9_pkadd(Y.ae[k], Y.ao[k]));
        Y.be[k] = g9_sx_even(b[k]); Y.bo[k] = g9_sx_odd(b[k]); sb = g9_pkadd(sb, g9_pkadd(Y.be[k], Y.bo[k]));
    }
    Y.da = __low2float(ya->ds);
    Y.db = __low2float(ya[1].ds);
    Y.xa = (int16_t) g9_hadd16(sa);
    Y.xb = (int16_t) g9_hadd16(sb);
}
static __device__ __forceinline__ void load_y4_pk(const block_q8_1 * y, int c, Y4_pk & v) {
    const block_q8_1 * yc = y + c;
    const u4v a = ld16(yc->qs), b = ld16(yc->qs + 16);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v.ae[k] = g9_sx_even(a[k]); v.ao[k] = g9_sx_odd(a[k]);
        v.be[k] = g9_sx_even(b[k]); v.bo[k] = g9_sx_odd(b[k]);
    }
    v.d = __low2float(yc->ds);
}
static __device__ __forceinline__ void load_y3_pk(const block_q8_1 * y, int c, Y3_pk & v) {
    const int hh = c >> 2, l0 = 8 * (c & 3);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const block_q8_1 * b = y + 4 * hh + j;
        const uint32_t u0 = *(const uint32_t *) (b->qs + l0), u1 = *(const uint32_t *) (b->qs + l0 + 4);
        v.e[j][0] = g9_sx_even(u0); v.o[j][0] = g9_sx_odd(u0);
        v.e[j][1] = g9_sx_even(u1); v.o[j][1] = g9_sx_odd(u1);
        v.d[j] = __low2float(b->ds);
        const uint32_t ps = g9_pkadd(g9_pkadd(v.e[j][0], v.o[j][0]), g9_pkadd(v.e[j][1], v.o[j][1]));
        v.s[j] = (int16_t) g9_hadd16(ps);
    }
}

// K-quant activations for a chunk: 16 values of q8_1 block 2p (offset l0) and of block 2p+1, and their scales
struct YK { u4v a, b; float da, db; };
static __device__ __forceinline__ void load_yk(const block_q8_1 * y, int c, YK & Y) {
    const int p = c >> 1, l0 = (c & 1) * 16;
    const block_q8_1 * ya = y + 2 * p;
    Y.a = ld16(ya->qs + l0);
    Y.b = ld16(ya[1].qs + l0);
    Y.da = __low2float(ya->ds);
    Y.db = __low2float(ya[1].ds);
}
// get_scale_min_k4 for sub-blocks 2p and 2p+1 (scale bytes = dwords 1..3 of the header)
struct SK { float d, dmin; int sa, ma, sb, mb; };
static __device__ __forceinline__ void prep_k(const u4v h, int c, SK & S) {
    auto byte = [&](int k) { const uint32_t w = k < 4 ? h[1] : k < 8 ? h[2] : h[3]; return (int) ((w >> (8 * (k & 3))) & 255u); };
    auto smin = [&](int j, int & s, int & m) {
        if (j < 4) { s = byte(j) & 63; m = byte(j + 4) & 63; }
        else { s = (byte(j + 4) & 15) | ((byte(j - 4) >> 6) << 4); m = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4); }
    };
    const int p = c >> 1;
    smin(2 * p, S.sa, S.ma);
    smin(2 * p + 1, S.sb, S.mb);
    S.d = h2f_lo(h[0]);
    S.dmin = h2f_hi(h[0]);
}
static __device__ __forceinline__ float fin_k(const SK & S, const YK & Y, int ia, int ib) {
    int xa = 0, xb = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xa = dot4(0x01010101, (int) Y.a[k], xa); xb = dot4(0x01010101, (int) Y.b[k], xb); }
    return Y.da * (S.d * (float) (S.sa * ia) - S.dmin * (float) (S.ma * xa)) +
           Y.db * (S.d * (float) (S.sb * ib) - S.dmin * (float) (S.mb * xb));
}
static __device__ __forceinline__ float fin_k_pk(const SK & S, const YK_pk & Y, int ia, int ib) {
    return Y.da * (S.d * (float) (S.sa * ia) - S.dmin * (float) (S.ma * (int) Y.xa)) +
           Y.db * (S.d * (float) (S.sb * ib) - S.dmin * (float) (S.mb * (int) Y.xb));
}

template <ggml_type type> struct kq;

// Q4_K: 144-byte super-block (dm, scales[12], qs[128]); chunk c (0..7) = qs bytes 16c..16c+15: pair p = c/2, l0 =
// (c%2)*16; the low nibbles are sub-block 2p's values l0.., the high nibbles sub-block 2p+1's.
template <> struct kq<GGML_TYPE_Q4_K> {
    static constexpr int BS = 144;
    typedef YK Y;
    typedef YK_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    typedef SK S;
    struct W { u4v h, q; };
    static __device__ __forceinline__ void load_w(const uint8_t * blk, int c, W & w) { w.h = ldw16(blk); w.q = ldw16(blk + 16 + 16 * c); }
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { load_yk(y, c, v); }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_yk_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) { prep_k(w.h, c, s); }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int ia = 0, ib = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = (int) w.q[k];
            ia = dot4(q & 0x0F0F0F0F, (int) v.a[k], ia);
            ib = dot4((q >> 4) & 0x0F0F0F0F, (int) v.b[k], ib);
        }
        return fin_k(s, v, ia, ib);
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t aa = 0u, ab = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = w.q[k];
            aa = k == 0 ? g9_pkmulv(q & 0x000F000Fu, v.ae[0]) : g9_pkmadv(q & 0x000F000Fu, v.ae[k], aa);
            aa = g9_pkmadv((q >> 8) & 0x000F000Fu, v.ao[k], aa);
            ab = k == 0 ? g9_pkmulv((q >> 4) & 0x000F000Fu, v.be[0]) : g9_pkmadv((q >> 4) & 0x000F000Fu, v.be[k], ab);
            ab = g9_pkmadv(g9_pklshr(q, 12), v.bo[k], ab);
        }
        return fin_k_pk(s, v, g9_hadd16(aa), g9_hadd16(ab));
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ia[NC];
#pragma unroll
        for (int k = 0; k < 4; ++k) { e[k] = w.q[k] & 0x000F000Fu; o[k] = (w.q[k] >> 8) & 0x000F000Fu; }
#pragma unroll
        for (int j = 0; j < NC; ++j) ia[j] = pk_dot4_1(e, o, Y[j].ae, Y[j].ao);
#pragma unroll
        for (int k = 0; k < 4; ++k) { e[k] = (w.q[k] >> 4) & 0x000F000Fu; o[k] = g9_pklshr(w.q[k], 12); }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int ib = pk_dot4_1(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? fin_k_pk(s, Y[j], ia[j], ib) : 0.0f;
        }
    }
};

// Q5_K: 176-byte super-block (dm, scales[12], qh[32], qs[128]); as Q4_K plus a 5th bit from qh[l0 + i] bits 2p / 2p+1.
template <> struct kq<GGML_TYPE_Q5_K> {
    static constexpr int BS = 176;
    typedef YK Y;
    typedef YK_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    typedef SK S;
    struct W { u4v h, qh, q; };
    static __device__ __forceinline__ void load_w(const uint8_t * blk, int c, W & w) {
        w.h = ldw16(blk); w.qh = ldw16(blk + 16 + (c & 1) * 16); w.q = ldw16(blk + 48 + 16 * c);
    }
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { load_yk(y, c, v); }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_yk_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) { prep_k(w.h, c, s); }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int c) {
        const int ja = 2 * (c >> 1), jb = ja + 1;
        int ia = 0, ib = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = (int) w.q[k], h = (int) w.qh[k];
            ia = dot4((q & 0x0F0F0F0F) | (((h >> ja) & 0x01010101) << 4), (int) v.a[k], ia);
            ib = dot4(((q >> 4) & 0x0F0F0F0F) | (((h >> jb) & 0x01010101) << 4), (int) v.b[k], ib);
        }
        return fin_k(s, v, ia, ib);
    }
    // 8 weights per half -> 8 * 31 * 127 = 31496 <= 32767: fits signed int16 directly with no bias
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int c) {
        const int ja = 2 * (c >> 1), jb = ja + 1;
        uint32_t aa = 0u, ab = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = w.q[k], h = w.qh[k];
            const uint32_t qa = (q & 0x0F0F0F0Fu) | (((h >> ja) & 0x01010101u) << 4);
            const uint32_t qb = ((q >> 4) & 0x0F0F0F0Fu) | (((h >> jb) & 0x01010101u) << 4);
            aa = k == 0 ? g9_pkmulv(qa & 0x00FF00FFu, v.ae[0]) : g9_pkmadv(qa & 0x00FF00FFu, v.ae[k], aa);
            aa = g9_pkmadv(g9_pklshr(qa, 8), v.ao[k], aa);
            ab = k == 0 ? g9_pkmulv(qb & 0x00FF00FFu, v.be[0]) : g9_pkmadv(qb & 0x00FF00FFu, v.be[k], ab);
            ab = g9_pkmadv(g9_pklshr(qb, 8), v.bo[k], ab);
        }
        return fin_k_pk(s, v, g9_hadd16(aa), g9_hadd16(ab));
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int c, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        const int ja = 2 * (c >> 1), jb = ja + 1;
        uint32_t e[4], o[4];
        int ia[NC];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qa = (w.q[k] & 0x0F0F0F0Fu) | (((w.qh[k] >> ja) & 0x01010101u) << 4);
            e[k] = qa & 0x00FF00FFu; o[k] = g9_pklshr(qa, 8);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) ia[j] = pk_dot4_1(e, o, Y[j].ae, Y[j].ao);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = ((w.q[k] >> 4) & 0x0F0F0F0Fu) | (((w.qh[k] >> jb) & 0x01010101u) << 4);
            e[k] = qb & 0x00FF00FFu; o[k] = g9_pklshr(qb, 8);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int ib = pk_dot4_1(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? fin_k_pk(s, Y[j], ia[j], ib) : 0.0f;
        }
    }
};

// IQ4_XS: 136-byte super-block (d, scales_h, scales_l[4], qs[128]); chunk c = sub-block c: 16 bytes at 8 + 16c, low
// nibbles = values 0..15, high = 16..31, through the 16-entry non-linear table.
template <> struct kq<GGML_TYPE_IQ4_XS> {
    static constexpr int BS = 136;
    struct Y { u4v a, b; float d; };
    typedef Y4_pk Y_pk;
    static constexpr bool pk_nc1 = false;   // |w| <= 127: 1-col ties sdot4, multi-col wins by unpacking once
    struct S { float dl; };
    struct W { uint2 h; u4v q; };
    static __device__ __forceinline__ void load_w(const uint8_t * blk, int c, W & w) { w.h = ldw<uint2>(blk); w.q = ldw16(blk + 8 + 16 * c); }
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) {
        const block_q8_1 * yc = y + c;
        v.a = ld16(yc->qs); v.b = ld16(yc->qs + 16); v.d = __low2float(yc->ds);
    }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_y4_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) {
        const int sh = (int) (w.h.x >> 16);
        const int sl = (int) ((w.h.y >> (8 * (c >> 1))) & 255u);
        const int ls = ((sl >> (4 * (c & 1))) & 15) | (((sh >> (2 * c)) & 3) << 4);
        s.dl = h2f_lo(w.h.x) * (float) (ls - 32);
    }
    // the table lookup for the low nibble of each byte (the high nibbles are ignored): two v_perm picks from the two
    // 8-entry halves, then a third v_perm picks hi or lo per byte by bit 3 (fewer ops than a mask + select)
    static __device__ __forceinline__ int lut_s(uint32_t q) {
#if G9_HAS_PERM && !defined(G906_LUT_OLD)
        const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
        const uint32_t sel = q & 0x07070707u;
        const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
        const uint32_t fs = ((q >> 1) & 0x04040404u) | 0x03020100u;
        return (int) __builtin_amdgcn_perm(hi, lo, fs);
#else
        return lut((int) (q & 0x0F0F0F0Fu));
#endif
    }
    static __device__ __forceinline__ int lut(int idx) {
        // kvalues_iq4nl {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113} as 4 little-endian dwords
        const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
        const uint32_t sel = (uint32_t) idx & 0x07070707u;
#if G9_HAS_PERM
        const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
#else
        uint32_t lo = 0, hi = 0;
        for (int b = 0; b < 4; ++b) {
            const int s = (sel >> (8 * b)) & 7;
            lo |= ((s < 4 ? t0 >> (8 * s) : t1 >> (8 * (s - 4))) & 255u) << (8 * b);
            hi |= ((s < 4 ? t2 >> (8 * s) : t3 >> (8 * (s - 4))) & 255u) << (8 * b);
        }
#endif
        const uint32_t m = (((uint32_t) idx >> 3) & 0x01010101u) * 0xFFu;
        return (int) ((hi & m) | (lo & ~m));
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = w.q[k];
            r = dot4(lut_s(q), (int) v.a[k], r);
            r = dot4(lut_s(q >> 4), (int) v.b[k], r);
        }
        return v.d * s.dl * (float) r;
    }
    static __device__ __forceinline__ void dec(const W & w, const S &, int (&g)[8]) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { g[k] = lut_s(w.q[k]); g[4 + k] = lut_s(w.q[k] >> 4); }
    }
    static __device__ __forceinline__ float comb(int ra, int rb, const S & s, const Y & v) { return v.d * s.dl * (float) (ra + rb); }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t e[4], o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t g = (uint32_t) lut_s(w.q[k]); e[k] = g9_sx_even(g); o[k] = g9_sx_odd(g); }
        const int ra = pk_dot4_4(e, o, v.ae, v.ao);
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t g = (uint32_t) lut_s(w.q[k] >> 4); e[k] = g9_sx_even(g); o[k] = g9_sx_odd(g); }
        const int rb = pk_dot4_4(e, o, v.be, v.bo);
        return v.d * s.dl * (float) (ra + rb);
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ra[NC];
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t g = (uint32_t) lut_s(w.q[k]); e[k] = g9_sx_even(g); o[k] = g9_sx_odd(g); }
#pragma unroll
        for (int j = 0; j < NC; ++j) ra[j] = pk_dot4_4(e, o, Y[j].ae, Y[j].ao);
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t g = (uint32_t) lut_s(w.q[k] >> 4); e[k] = g9_sx_even(g); o[k] = g9_sx_odd(g); }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int rb = pk_dot4_4(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? Y[j].d * s.dl * (float) (ra[j] + rb) : 0.0f;
        }
    }
};

// ruby R4 (repack.h): V = 0 from IQ3_XXS (magnitudes {4, 12, ..., 52, 62}, value d (1 + 2 s) m / 4), 1 from IQ3_S
// ({1, 3, ..., 15}, x 1), 2 from the IQ2 types ({8, 25, 43}, / 8); H: a scale a 16 weights (IQ2_XS / IQ2_S, 144-byte
// blocks). IQ4_XS's 3-perm lookup with the sign in bit 3 of the code.
template <int V, bool H> struct kq_r4 {
    static constexpr int BS = H ? 144 : 136, QO = H ? 16 : 8;
    typedef kq<GGML_TYPE_IQ4_XS>::Y Y;
    typedef Y4_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    struct W { uint32_t hx, s0, s1; u4v q; };
    struct S { float da, db; };
    static __device__ __forceinline__ void load_w(const uint8_t * blk, int c, W & w) {
        w.hx = ldw<uint32_t>(blk); w.s0 = ldw<uint32_t>(blk + 4); w.s1 = H ? ldw<uint32_t>(blk + 8) : 0u; w.q = ldw16(blk + QO + 16 * c);
    }
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { kq<GGML_TYPE_IQ4_XS>::load_y(y, c, v); }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_y4_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) {
        const float f = h2f_lo(w.hx) * (V == 0 ? 0.25f : V == 1 ? 1.0f : 0.125f);
        if constexpr (H) {
            const uint32_t x = (c < 4 ? w.s0 : w.s1) >> (8 * (c & 3));
            s.da = f * (float) (1 + 2 * (int) (x & 15u)); s.db = f * (float) (1 + 2 * (int) ((x >> 4) & 15u));
        } else {
            s.da = f * (float) (1 + 2 * (int) ((w.s0 >> (4 * c)) & 15u)); s.db = s.da;
        }
    }
    static __device__ __forceinline__ int lut_s(uint32_t q) {
        const uint32_t t0 = V == 0 ? 0x1C140C04u : V == 1 ? 0x07050301u : 0x002B1908u;
        const uint32_t t1 = V == 0 ? 0x3E342C24u : V == 1 ? 0x0F0D0B09u : 0u;
        const uint32_t t2 = V == 0 ? 0xE4ECF4FCu : V == 1 ? 0xF9FBFDFFu : 0x00D5E7F8u;
        const uint32_t t3 = V == 0 ? 0xC2CCD4DCu : V == 1 ? 0xF1F3F5F7u : 0u;
#if G9_HAS_PERM
        const uint32_t sel = q & 0x07070707u;
        if constexpr (V == 2) {   // codes 0-2 / 8-10: bits 0-1 pick from t0 or t2 (bytes 0..3 of perm(hi, lo) = lo)
            const uint32_t fs = (q & 0x03030303u) | ((q >> 1) & 0x04040404u);
            return (int) __builtin_amdgcn_perm(t2, t0, fs);
        }
        const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
        const uint32_t fs = ((q >> 1) & 0x04040404u) | 0x03020100u;
        return (int) __builtin_amdgcn_perm(hi, lo, fs);
#else
        uint32_t r = 0;
        for (int b = 0; b < 4; ++b) {
            const int i = (q >> (8 * b)) & 15;
            const uint32_t t = i < 4 ? t0 : i < 8 ? t1 : i < 12 ? t2 : t3;
            r |= ((t >> (8 * (i & 3))) & 255u) << (8 * b);
        }
        return (int) r;
#endif
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int ra = 0, rb = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = w.q[k];
            ra = dot4(lut_s(q), (int) v.a[k], ra);
            if constexpr (H) rb = dot4(lut_s(q >> 4), (int) v.b[k], rb);
            else             ra = dot4(lut_s(q >> 4), (int) v.b[k], ra);
        }
        if constexpr (H) return v.d * (s.da * (float) ra + s.db * (float) rb);
        else             return v.d * s.da * (float) ra;
    }
    static __device__ __forceinline__ void dec(const W & w, const S &, int (&g)[8]) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { g[k] = lut_s(w.q[k]); g[4 + k] = lut_s(w.q[k] >> 4); }
    }
    static __device__ __forceinline__ float comb(int ra, int rb, const S & s, const Y & v) {
        if constexpr (H) return v.d * (s.da * (float) ra + s.db * (float) rb);
        else             return v.d * s.da * (float) (ra + rb);
    }
    static __device__ __forceinline__ float comb_pk(int ra, int rb, const S & s, const Y_pk & v) {
        if constexpr (H) return v.d * (s.da * (float) ra + s.db * (float) rb);
        else             return v.d * s.da * (float) (ra + rb);
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t e[4], o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t g = (uint32_t) lut_s(w.q[k]); e[k] = g9_sx_even(g); o[k] = g9_sx_odd(g); }
        const int ra = V == 1 ? pk_dot4_1(e, o, v.ae, v.ao) : pk_dot4_2(e, o, v.ae, v.ao);
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t g = (uint32_t) lut_s(w.q[k] >> 4); e[k] = g9_sx_even(g); o[k] = g9_sx_odd(g); }
        const int rb = V == 1 ? pk_dot4_1(e, o, v.be, v.bo) : pk_dot4_2(e, o, v.be, v.bo);
        return comb_pk(ra, rb, s, v);
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ra[NC];
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t g = (uint32_t) lut_s(w.q[k]); e[k] = g9_sx_even(g); o[k] = g9_sx_odd(g); }
#pragma unroll
        for (int j = 0; j < NC; ++j) ra[j] = V == 1 ? pk_dot4_1(e, o, Y[j].ae, Y[j].ao) : pk_dot4_2(e, o, Y[j].ae, Y[j].ao);
#pragma unroll
        for (int k = 0; k < 4; ++k) { const uint32_t g = (uint32_t) lut_s(w.q[k] >> 4); e[k] = g9_sx_even(g); o[k] = g9_sx_odd(g); }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int rb = V == 1 ? pk_dot4_1(e, o, Y[j].be, Y[j].bo) : pk_dot4_2(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? comb_pk(ra[j], rb, s, Y[j]) : 0.0f;
        }
    }
};
template <> struct kq<G9_R4X>  : kq_r4<0, false> {};
template <> struct kq<G9_R4S>  : kq_r4<1, false> {};
template <> struct kq<G9_R42>  : kq_r4<2, false> {};
template <> struct kq<G9_R42H> : kq_r4<2, true> {};

// Q6_K: 210-byte super-block (ql[128], qh[64], scales[16] int8, d). Chunk c: n = c/4 (128-weight half), sub = c%4;
// ql bytes 64n+16sub..+15: low nibbles = weights 128n+16sub+i, high = 128n+64+16sub+i; their 2 high bits come from
// qh[32n+16(sub&1)+i] at shifts 2(sub>>1) and 2(sub>>1)+4; scales 8n+sub and 8n+4+sub. Values are q-32: the dot
// uses q in 0..63 and subtracts 32 * the activation sum. The block is only 2-byte aligned (gfx9 unaligned mode).
template <> struct kq<GGML_TYPE_Q6_K> {
    static constexpr int BS = 210;
    struct Y { u4v a, b; float da, db; int sa, sb; };
    struct Y_pk { uint32_t ae[4], ao[4], be[4], bo[4]; float da, db; uint32_t ia0, ib0; };   // 20 VGPRs
    static constexpr bool pk_nc1 = true;
    struct S { float fa, fb; int sh; };
    struct W { u4v sc; uint32_t dd; u4v qh, q; };
    static __device__ __forceinline__ void load_w(const uint8_t * blk, int c, W & w) {
        const int n = c >> 2, sub = c & 3;
        w.sc = ldw16(blk + 192); w.dd = ldw<unsigned short>(blk + 208);
        w.qh = ldw16(blk + 128 + 32 * n + 16 * (sub & 1)); w.q = ldw16(blk + 64 * n + 16 * sub);
    }
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) {
        const int n = c >> 2, sub = c & 3, off = 16 * (sub & 1);
        const block_q8_1 * ya = y + 4 * n + (sub >> 1), * yb = ya + 2;
        v.a = ld16(ya->qs + off); v.b = ld16(yb->qs + off);
        v.da = __low2float(ya->ds); v.db = __low2float(yb->ds);
        int sa = 0, sb = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) { sa = dot4(0x01010101, (int) v.a[k], sa); sb = dot4(0x01010101, (int) v.b[k], sb); }
        v.sa = sa; v.sb = sb;
    }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) {
        const int n = c >> 2, sub = c & 3, off = 16 * (sub & 1);
        const block_q8_1 * ya = y + 4 * n + (sub >> 1), * yb = ya + 2;
        const u4v a = ld16(ya->qs + off), b = ld16(yb->qs + off);
        uint32_t pa = 0u, pb = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v.ae[k] = g9_sx_even(a[k]); v.ao[k] = g9_sx_odd(a[k]); pa = g9_pkadd(pa, g9_pkadd(v.ae[k], v.ao[k]));
            v.be[k] = g9_sx_even(b[k]); v.bo[k] = g9_sx_odd(b[k]); pb = g9_pkadd(pb, g9_pkadd(v.be[k], v.bo[k]));
        }
        v.da = __low2float(ya->ds); v.db = __low2float(yb->ds);
        auto neg32 = [](uint32_t x) { return __builtin_bit_cast(uint32_t, (g9_us2) ((g9_us2) {0, 0} - __builtin_bit_cast(g9_us2, x) * (g9_us2) {32, 32})); };
        v.ia0 = neg32(pa); v.ib0 = neg32(pb);
    }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) {
        const int n = c >> 2, sub = c & 3;
        const int ka = 8 * n + sub, kb = ka + 4;
        const int sa = (int) (int8_t) (w.sc[ka >> 2] >> (8 * (ka & 3))), sb = (int) (int8_t) (w.sc[kb >> 2] >> (8 * (kb & 3)));
        const float d = h2f_lo(w.dd);
        s.fa = d * (float) sa; s.fb = d * (float) sb; s.sh = 2 * (sub >> 1);
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int ia = 0, ib = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = (int) w.q[k], h = (int) (w.qh[k] >> s.sh);
            ia = dot4((q & 0x0F0F0F0F) | ((h & 0x03030303) << 4), (int) v.a[k], ia);
            ib = dot4(((q >> 4) & 0x0F0F0F0F) | (((h >> 4) & 0x03030303) << 4), (int) v.b[k], ib);
        }
        return v.da * s.fa * (float) (ia - 32 * v.sa) + v.db * s.fb * (float) (ib - 32 * v.sb);
    }
    // ia0 / ib0 carry -32 * sum(y) per half, so each half holds sum((q - 32) * y) in [-32512, 32512]
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t aa = v.ia0, ab = v.ib0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = w.q[k], h = w.qh[k] >> s.sh;
            const uint32_t qa = (q & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
            const uint32_t qb = ((q >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
            aa = g9_pkmadv(qa & 0x00FF00FFu, v.ae[k], aa); aa = g9_pkmadv(g9_pklshr(qa, 8), v.ao[k], aa);
            ab = g9_pkmadv(qb & 0x00FF00FFu, v.be[k], ab); ab = g9_pkmadv(g9_pklshr(qb, 8), v.bo[k], ab);
        }
        return v.da * s.fa * (float) g9_hadd16(aa) + v.db * s.fb * (float) g9_hadd16(ab);
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ia[NC];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qa = (w.q[k] & 0x0F0F0F0Fu) | (((w.qh[k] >> s.sh) & 0x03030303u) << 4);
            e[k] = qa & 0x00FF00FFu; o[k] = g9_pklshr(qa, 8);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) ia[j] = pk_dot4_1b(e, o, Y[j].ae, Y[j].ao, Y[j].ia0);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = ((w.q[k] >> 4) & 0x0F0F0F0Fu) | ((((w.qh[k] >> s.sh) >> 4) & 0x03030303u) << 4);
            e[k] = qb & 0x00FF00FFu; o[k] = g9_pklshr(qb, 8);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int ib = pk_dot4_1b(e, o, Y[j].be, Y[j].bo, Y[j].ib0);
            acc[j] += live ? (Y[j].da * s.fa * (float) ia[j] + Y[j].db * s.fb * (float) ib) : 0.0f;
        }
    }
};

// Q3_K: 110-byte super-block (hmask[32], qs[64], scales[12], d). Weight 128h + 32j + l (h 0..1, j 0..3, l 0..31) =
// ((qs[32h + l] >> 2j) & 3) + 4 * (bit 4h + j of hmask[l]) - 4, scale 2(4h + j) + (l >= 16) (6 bits: 4 low from scales
// 0..7, 2 high from 8..11). Chunk c = qs bytes 8c..8c+7 (h = c / 4, l0 = 8 (c % 4)): 8 weights of each of 4 groups j,
// so its activations are 4 runs of 8 (q8_1 blocks 4h + j at l0) and the -4 comes off as 4 x their sum.
template <> struct kq<GGML_TYPE_Q3_K> {
    static constexpr int BS = 110;
    struct Y { uint2 u[4]; float d[4]; int s[4]; };
    typedef Y3_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    struct S { float d; int sc[4]; };
    struct W { uint32_t sc0, sc1, sc2, dd; uint2 q, h; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) {
        const int hh = c >> 2, l0 = 8 * (c & 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const block_q8_1 * b = y + 4 * hh + j;
            v.u[j].x = *(const uint32_t *) (b->qs + l0);
            v.u[j].y = *(const uint32_t *) (b->qs + l0 + 4);
            v.d[j] = __low2float(b->ds);
            v.s[j] = dot4(0x01010101, (int) v.u[j].x, dot4(0x01010101, (int) v.u[j].y, 0));
        }
    }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_y3_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) {
        const int hh = c >> 2, hi = (c & 3) >> 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = 8 * hh + 2 * j + hi;
            const uint32_t lw = (k & 4) ? w.sc1 : w.sc0;
            const int lo4 = (int) ((lw >> (8 * (k & 3) + 4 * (k >> 3))) & 15u);
            const int hi2 = (int) ((w.sc2 >> (8 * (k & 3) + 2 * (k >> 2))) & 3u);
            s.sc[j] = (lo4 | (hi2 << 4)) - 32;
        }
        s.d = h2f_lo(w.dd);
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int c) {
        const int hb0 = 4 * (c >> 2);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q0 = (int) (((w.q.x >> (2 * j)) & 0x03030303u) | (((w.h.x >> (hb0 + j)) & 0x01010101u) << 2));
            const int q1 = (int) (((w.q.y >> (2 * j)) & 0x03030303u) | (((w.h.y >> (hb0 + j)) & 0x01010101u) << 2));
            const int si = dot4(q0, (int) v.u[j].x, dot4(q1, (int) v.u[j].y, 0)) - 4 * v.s[j];
            acc += v.d[j] * (float) (si * s.sc[j]);
        }
        return s.d * acc;
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int c) {
        const int hb0 = 4 * (c >> 2);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q0 = ((w.q.x >> (2 * j)) & 0x03030303u) | (((w.h.x >> (hb0 + j)) & 0x01010101u) << 2);
            const uint32_t q1 = ((w.q.y >> (2 * j)) & 0x03030303u) | (((w.h.y >> (hb0 + j)) & 0x01010101u) << 2);
            uint32_t a = g9_pkmulv(q0 & 0x00FF00FFu, v.e[j][0]);
            a = g9_pkmadv(g9_pklshr(q0, 8), v.o[j][0], a);
            a = g9_pkmadv(q1 & 0x00FF00FFu, v.e[j][1], a);
            a = g9_pkmadv(g9_pklshr(q1, 8), v.o[j][1], a);
            const int si = g9_hadd16(a) - 4 * (int) v.s[j];
            acc += v.d[j] * (float) (si * s.sc[j]);
        }
        return s.d * acc;
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int c, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        const int hb0 = 4 * (c >> 2);
        float a_c[NC];
#pragma unroll
        for (int t = 0; t < NC; ++t) a_c[t] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q0 = ((w.q.x >> (2 * j)) & 0x03030303u) | (((w.h.x >> (hb0 + j)) & 0x01010101u) << 2);
            const uint32_t q1 = ((w.q.y >> (2 * j)) & 0x03030303u) | (((w.h.y >> (hb0 + j)) & 0x01010101u) << 2);
            const uint32_t e0 = q0 & 0x00FF00FFu, o0 = g9_pklshr(q0, 8), e1 = q1 & 0x00FF00FFu, o1 = g9_pklshr(q1, 8);
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                uint32_t a = g9_pkmulv(e0, Y[t].e[j][0]);
                a = g9_pkmadv(o0, Y[t].o[j][0], a);
                a = g9_pkmadv(e1, Y[t].e[j][1], a);
                a = g9_pkmadv(o1, Y[t].o[j][1], a);
                const int si = g9_hadd16(a) - 4 * (int) Y[t].s[j];
                a_c[t] += Y[t].d[j] * (float) (si * s.sc[j]);
            }
        }
#pragma unroll
        for (int t = 0; t < NC; ++t) acc[t] += live ? s.d * a_c[t] : 0.0f;
    }
};

// G906_IQ_SGN=1: the signs as byte masks from LDS tables (8 signs -> 2 dwords of 0x00 / 0xFF) instead of computed
#ifndef G906_IQ_SGN
#define G906_IQ_SGN 1   // isolated kernel benchmark: x1.07 on the IQ2 / IQ3_XXS matvecs
#endif
__shared__ uint2 g906_sb_tab[256];   // a sign byte -> its masks
__shared__ uint2 g906_ks_tab[128];   // a 7-bit sign index -> the masks of its 8 signs (the 8th = parity)
static __device__ __forceinline__ uint2 g906_smask(uint32_t b) {
    return make_uint2(((((b & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu), (((((b >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu));
}
static __device__ __forceinline__ void g906_sgn_fill(int t, int n, bool sb) {
#if G906_IQ_SGN
    if (sb) { for (int i = t; i < 256; i += n) g906_sb_tab[i] = g906_smask((uint32_t) i); }
    else    { for (int i = t; i < 128; i += n) g906_ks_tab[i] = g906_smask((uint32_t) i | (((uint32_t) __builtin_popcount(i) & 1u) << 7)); }
#endif
}
static __device__ __forceinline__ uint32_t g906_sapply(uint32_t g, uint32_t m) { return (g ^ m) + (m & 0x01010101u); }

#ifndef G906_IQ3S_SB
#define G906_IQ3S_SB 1   // IQ3_S signs from the sign-byte table (needs G906_IQ_SGN); isolated kernel benchmark x1.02
#endif
// IQ3_S: 110-byte super-block (d, qs[64], qh[8], signs[32], scales[4]). Group g of 32 (chunk c = g, one q8_1 block):
// quad m (0..7) = iq3s_grid[qs[8g + m] | bit m of qh[g] << 8] (4 odd magnitudes), signed by bits 4m..4m+3 of signs
// dword g, times d (1 + 2 x nibble g of the scales). The grid is copied into LDS once a block (ktab).
__shared__ uint32_t g906_iq3s_tab[512];
template <> struct kq<GGML_TYPE_IQ3_S> {
    static constexpr int BS = 110;
    typedef kq<GGML_TYPE_IQ4_XS>::Y Y;
    typedef Y4_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    struct S { float dl; uint32_t qh; };
    struct W { uint32_t d, sc, qhw, sg; uint2 q; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { kq<GGML_TYPE_IQ4_XS>::load_y(y, c, v); }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_y4_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) {
        s.dl = h2f_lo(w.d) * (float) (1 + 2 * (int) ((w.sc >> (4 * c)) & 15u));
        s.qh = (w.qhw >> (8 * (c & 3))) & 255u;
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t qb = ((m < 4 ? w.q.x : w.q.y) >> (8 * (m & 3))) & 255u;
            const uint32_t g = g906_iq3s_tab[qb | (((s.qh >> m) & 1u) << 8)];
#if G906_IQ3S_SB
            const uint2 sm = g906_sb_tab[(w.sg >> (8 * (m >> 1))) & 255u];
            const uint32_t msk = (m & 1) ? sm.y : sm.x;
#else
            const uint32_t msk = ((((w.sg >> (4 * m)) & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
#endif
            const uint32_t gv = (g ^ msk) + (msk & 0x01010101u);   // per-byte negate: magnitudes are odd, never 0, so no carry
            r = dot4((int) gv, (int) (m < 4 ? v.a[m] : v.b[m - 4]), r);
        }
        return v.d * s.dl * (float) r;
    }
    static __device__ __forceinline__ void dec(const W & w, const S & s, int (&g)[8]) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t qb = ((m < 4 ? w.q.x : w.q.y) >> (8 * (m & 3))) & 255u;
            const uint32_t gg = g906_iq3s_tab[qb | (((s.qh >> m) & 1u) << 8)];
#if G906_IQ3S_SB
            const uint2 sm = g906_sb_tab[(w.sg >> (8 * (m >> 1))) & 255u];
            const uint32_t msk = (m & 1) ? sm.y : sm.x;
#else
            const uint32_t msk = ((((w.sg >> (4 * m)) & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
#endif
            g[m] = (int) ((gg ^ msk) + (msk & 0x01010101u));
        }
    }
    static __device__ __forceinline__ float comb(int ra, int rb, const S & s, const Y & v) { return v.d * s.dl * (float) (ra + rb); }
    static __device__ __forceinline__ void dec_half_pk(const W & w, const S & s, int m0, uint32_t (&e)[4], uint32_t (&o)[4]) {
        const uint32_t qw = m0 == 0 ? w.q.x : w.q.y;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int m = m0 + k;
            const uint32_t qb = (qw >> (8 * k)) & 255u;
            const uint32_t gg = g906_iq3s_tab[qb | (((s.qh >> m) & 1u) << 8)];
#if G906_IQ3S_SB
            const uint2 sm = g906_sb_tab[(w.sg >> (8 * (m >> 1))) & 255u];
            const uint32_t msk = (m & 1) ? sm.y : sm.x;
#else
            const uint32_t msk = ((((w.sg >> (4 * m)) & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
#endif
            const uint32_t gv = (gg ^ msk) + (msk & 0x01010101u);
            e[k] = g9_sx_even(gv); o[k] = g9_sx_odd(gv);
        }
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t e[4], o[4];
        dec_half_pk(w, s, 0, e, o);
        const int ra = pk_dot4_1(e, o, v.ae, v.ao);
        dec_half_pk(w, s, 4, e, o);
        const int rb = pk_dot4_1(e, o, v.be, v.bo);
        return v.d * s.dl * (float) (ra + rb);
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ra[NC];
        dec_half_pk(w, s, 0, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) ra[j] = pk_dot4_1(e, o, Y[j].ae, Y[j].ao);
        dec_half_pk(w, s, 4, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int rb = pk_dot4_1(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? Y[j].d * s.dl * (float) (ra[j] + rb) : 0.0f;
        }
    }
};
// a per-type LDS table filled at the start of a block (N entries; 0 = none)
template <ggml_type type> struct ktab { static constexpr int N = 0; static __device__ __forceinline__ void fill(int, int) {} };
template <> struct ktab<GGML_TYPE_IQ3_S> {
    static constexpr int N = 512;
    static __device__ __forceinline__ void fill(int t, int n) {
#if G906_IQ3S_SB
        g906_sgn_fill(t, n, true);
#endif
        for (int i = t; i < N; i += n) g906_iq3s_tab[i] = iq3s_grid[i];
    }
};

// Activations for the low-bit types: a whole q8_1 block (32 values), its scale and the exact sum of its quants
struct YS { u4v a, b; float d; int sy; };
static __device__ __forceinline__ void load_ys(const block_q8_1 * y, int c, YS & v) {
    const block_q8_1 * yc = y + c;
    v.a = ld16(yc->qs); v.b = ld16(yc->qs + 16); v.d = __low2float(yc->ds);
    int sy = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { sy = dot4(0x01010101, (int) v.a[k], sy); sy = dot4(0x01010101, (int) v.b[k], sy); }
    v.sy = sy;
}

// Q1_0 (Bonsai): 18-byte blocks of 128 (d, 16 bytes of sign bits: bit j of byte i = weight 8i + j, 1 = +d, 0 = -d).
// 2 blocks make a virtual 256-weight super-block (36 bytes): chunk c = 32 bits at 18 (c / 4) + 2 + 4 (c % 4). The dot is
// 2 x (sum of the activations where the bit is set) - (sum of all 32), exact in integers; the scale comes from the lane
// that owns the block's first chunk (shuffle), so a lane loads 4 bytes of quants and nothing else.
template <> struct kq<GGML_TYPE_Q1_0> {
    static constexpr int BS = 36;
    typedef YS Y;
    struct S { float d; };
    struct W { uint32_t d, q; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { load_ys(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int, S & s) { s.d = h2f_lo(w.d); }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t bits = ((((w.q >> (4 * m)) & 15u) * 0x00204081u) & 0x01010101u);   // 4 bits -> 4 bytes of 0/1
            r = dot4((int) bits, (int) (m < 4 ? v.a[m] : v.b[m - 4]), r);
        }
        return s.d * v.d * (float) (2 * r - v.sy);
    }
};

// Q2_0 (Ternary Bonsai): 18-byte blocks of 64 (d, 16 bytes: crumb k of byte i = weight 4i + k, value crumb - 1).
// 4 blocks make a virtual super-block (72 bytes): chunk c = 8 bytes at 18 (c / 2) + 2 + 8 (c % 2); dot = sum(q y) - sum(y).
template <> struct kq<GGML_TYPE_Q2_0> {
    static constexpr int BS = 72;
    typedef YS Y;
    struct S { float d; };
    struct W { uint32_t d; uint2 q; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { load_ys(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int, S & s) { s.d = h2f_lo(w.d); }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t b = ((m < 4 ? w.q.x : w.q.y) >> (8 * (m & 3))) & 255u;
            const uint32_t q = (b | (b << 6) | (b << 12) | (b << 18)) & 0x03030303u;   // 4 crumbs -> 4 bytes
            r = dot4((int) q, (int) (m < 4 ? v.a[m] : v.b[m - 4]), r);
        }
        return s.d * v.d * (float) (r - v.sy);
    }
};

// IQ4_NL: 18-byte blocks of 32 (d, qs[16]: low nibbles = values 0..15, high = 16..31) through IQ4_XS's table. 8 blocks
// make a virtual 256-weight super-block (144 bytes): chunk c = block c, its quants at 18c + 2 (2-byte aligned).
template <> struct kq<GGML_TYPE_IQ4_NL> {
    static constexpr int BS = 144;
    typedef kq<GGML_TYPE_IQ4_XS>::Y Y;
    struct S { float dl; };
    struct W { uint32_t d; u4v q; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { kq<GGML_TYPE_IQ4_XS>::load_y(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int, S & s) { s.dl = h2f_lo(w.d); }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = w.q[k];
            r = dot4(kq<GGML_TYPE_IQ4_XS>::lut_s(q), (int) v.a[k], r);
            r = dot4(kq<GGML_TYPE_IQ4_XS>::lut_s(q >> 4), (int) v.b[k], r);
        }
        return v.d * s.dl * (float) r;
    }
};

// Lanes own fixed K chunks (activations kept in registers across R rows); a super-block's
// header comes as one dword a lane and is shared inside the 8-lane group by shuffles (a 16-byte header load per lane
// cost as much L1 throughput as the quants themselves).

// G906_IQ_LDS: the IQ2 / IQ3_XXS grids in LDS (1, filled by each block) or read from global memory through the caches (0)
#ifndef G906_IQ_LDS
#define G906_IQ_LDS 1
#endif
#if G906_IQ_LDS
#define G906_TAB(lds, glob, T, i) (lds[i])
#else
#define G906_TAB(lds, glob, T, i) (((const T *) glob)[i])
#endif
// per-byte sign flip of 4 int8 magnitudes by a 4-bit mask (bit j = byte j): magnitudes are never 0, so no carry
static __device__ __forceinline__ uint32_t g906_sflip(uint32_t g, uint32_t nib) {
    const uint32_t msk = (((nib & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (g ^ msk) + (msk & 0x01010101u);
}


// IQ3_XXS: 98-byte super-block (d, qs[64] grid indices, 8 dwords of scales and signs). Chunk c = 32 weights: index
// bytes 8c..8c+7 (each picks 4 magnitudes from iq3xxs_grid) and tail dword c: 4 x 7-bit sign indices (the 8th sign of
// a group is the parity) and the scale in bits 28..31; value = d * (0.5 + ls) / 2 * grid * sign.
__shared__ uint32_t g906_iq3xxs_tab[256];
template <> struct kq<GGML_TYPE_IQ3_XXS> {
    static constexpr int BS = 98;
    typedef kq<GGML_TYPE_IQ4_XS>::Y Y;
    typedef Y4_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    struct S { float dl; };
    struct W { uint32_t d, sg; uint2 q; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { kq<GGML_TYPE_IQ4_XS>::load_y(y, c, v); }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_y4_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int, S & s) {
        s.dl = h2f_lo(w.d) * (float) (2 * (int) (w.sg >> 28) + 1) * 0.25f;
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7 = (w.sg >> (7 * l)) & 127u;
#if G906_IQ_SGN
            const uint2 sm = g906_ks_tab[s7];
#else
            const uint32_t s8 = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
#endif
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 2 * l + h;
                const uint32_t qb = ((m < 4 ? w.q.x : w.q.y) >> (8 * (m & 3))) & 255u;
#if G906_IQ_SGN
                const uint32_t gv = g906_sapply(G906_TAB(g906_iq3xxs_tab, iq3xxs_grid, uint32_t, qb), h ? sm.y : sm.x);
#else
                const uint32_t gv = g906_sflip(G906_TAB(g906_iq3xxs_tab, iq3xxs_grid, uint32_t, qb), s8 >> (4 * h));
#endif
                r = dot4((int) gv, (int) (m < 4 ? v.a[m] : v.b[m - 4]), r);
            }
        }
        return v.d * s.dl * (float) r;
    }
    static __device__ __forceinline__ void dec(const W & w, const S &, int (&g)[8]) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7 = (w.sg >> (7 * l)) & 127u;
#if G906_IQ_SGN
            const uint2 sm = g906_ks_tab[s7];
#else
            const uint32_t s8 = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
#endif
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = 2 * l + h;
                const uint32_t qb = ((m < 4 ? w.q.x : w.q.y) >> (8 * (m & 3))) & 255u;
#if G906_IQ_SGN
                g[m] = (int) g906_sapply(G906_TAB(g906_iq3xxs_tab, iq3xxs_grid, uint32_t, qb), h ? sm.y : sm.x);
#else
                g[m] = (int) g906_sflip(G906_TAB(g906_iq3xxs_tab, iq3xxs_grid, uint32_t, qb), s8 >> (4 * h));
#endif
            }
        }
    }
    static __device__ __forceinline__ float comb(int ra, int rb, const S & s, const Y & v) { return v.d * s.dl * (float) (ra + rb); }
    static __device__ __forceinline__ void dec_half_pk(const W & w, int l0, uint32_t (&e)[4], uint32_t (&o)[4]) {
        const uint32_t qw = l0 == 0 ? w.q.x : w.q.y;
#pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = l0 + ll;
            const uint32_t s7 = (w.sg >> (7 * l)) & 127u;
#if G906_IQ_SGN
            const uint2 sm = g906_ks_tab[s7];
#else
            const uint32_t s8 = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
#endif
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k = 2 * ll + h;
                const uint32_t qb = (qw >> (8 * k)) & 255u;
#if G906_IQ_SGN
                const uint32_t gv = g906_sapply(G906_TAB(g906_iq3xxs_tab, iq3xxs_grid, uint32_t, qb), h ? sm.y : sm.x);
#else
                const uint32_t gv = g906_sflip(G906_TAB(g906_iq3xxs_tab, iq3xxs_grid, uint32_t, qb), s8 >> (4 * h));
#endif
                e[k] = g9_sx_even(gv); o[k] = g9_sx_odd(gv);
            }
        }
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t e[4], o[4];
        dec_half_pk(w, 0, e, o);
        const int ra = pk_dot4_2(e, o, v.ae, v.ao);
        dec_half_pk(w, 2, e, o);
        const int rb = pk_dot4_2(e, o, v.be, v.bo);
        return v.d * s.dl * (float) (ra + rb);
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ra[NC];
        dec_half_pk(w, 0, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) ra[j] = pk_dot4_2(e, o, Y[j].ae, Y[j].ao);
        dec_half_pk(w, 2, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int rb = pk_dot4_2(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? Y[j].d * s.dl * (float) (ra[j] + rb) : 0.0f;
        }
    }
};
template <> struct ktab<GGML_TYPE_IQ3_XXS> {
    static constexpr int N = G906_IQ_LDS ? 256 : 0;
    static __device__ __forceinline__ void fill(int t, int n) { g906_sgn_fill(t, n, false); for (int i = t; i < N; i += n) g906_iq3xxs_tab[i] = iq3xxs_grid[i]; }
};

// IQ2_S: 82-byte super-block (d, qs[32] grid index low bytes, qs[32] signs, qh[8], scales[8]). Chunk c = 32 weights:
// index bytes 4c..4c+3, with 2 high bits each from qh[c] (bits 2l, 2l+1), pick 8 magnitudes from iq2s_grid; sign byte
// 32+4c+l; scales[c]: low nibble for the first 16 weights, high nibble for the rest; value = d * (0.5 + ls) / 4.
__shared__ uint2 g906_iq2s_tab[1024];
template <> struct kq<GGML_TYPE_IQ2_S> {
    static constexpr int BS = 82;
    typedef kq<GGML_TYPE_IQ4_XS>::Y Y;
    typedef Y4_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    struct S { float d0, d1; uint32_t qh; };
    struct W { uint32_t d, qhw, scw, q, sg; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { kq<GGML_TYPE_IQ4_XS>::load_y(y, c, v); }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_y4_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) {
        const float d = h2f_lo(w.d) * 0.125f;
        const uint32_t sc = (w.scw >> (8 * (c & 3))) & 255u;
        s.d0 = d * (float) (2 * (int) (sc & 15u) + 1);
        s.d1 = d * (float) (2 * (int) (sc >> 4) + 1);
        s.qh = (w.qhw >> (8 * (c & 3))) & 255u;
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r0 = 0, r1 = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((w.q >> (8 * l)) & 255u) | (((s.qh >> (2 * l)) & 3u) << 8);
            const uint2 g = G906_TAB(g906_iq2s_tab, iq2s_grid, uint2, idx);
            const uint32_t sb = (w.sg >> (8 * l)) & 255u;
#if G906_IQ_SGN
            const uint2 sm = g906_sb_tab[sb];
            const int g0 = (int) g906_sapply(g.x, sm.x), g1 = (int) g906_sapply(g.y, sm.y);
#else
            const int g0 = (int) g906_sflip(g.x, sb), g1 = (int) g906_sflip(g.y, sb >> 4);
#endif
            if (l < 2) { r0 = dot4(g0, (int) v.a[2 * l], r0); r0 = dot4(g1, (int) v.a[2 * l + 1], r0); }
            else       { r1 = dot4(g0, (int) v.b[2 * l - 4], r1); r1 = dot4(g1, (int) v.b[2 * l - 3], r1); }
        }
        return v.d * (s.d0 * (float) r0 + s.d1 * (float) r1);
    }
    static __device__ __forceinline__ void dec(const W & w, const S & s, int (&g)[8]) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((w.q >> (8 * l)) & 255u) | (((s.qh >> (2 * l)) & 3u) << 8);
            const uint2 gg = G906_TAB(g906_iq2s_tab, iq2s_grid, uint2, idx);
            const uint32_t sb = (w.sg >> (8 * l)) & 255u;
#if G906_IQ_SGN
            const uint2 sm = g906_sb_tab[sb];
            g[2 * l] = (int) g906_sapply(gg.x, sm.x); g[2 * l + 1] = (int) g906_sapply(gg.y, sm.y);
#else
            g[2 * l] = (int) g906_sflip(gg.x, sb); g[2 * l + 1] = (int) g906_sflip(gg.y, sb >> 4);
#endif
        }
    }
    static __device__ __forceinline__ float comb(int ra, int rb, const S & s, const Y & v) { return v.d * (s.d0 * (float) ra + s.d1 * (float) rb); }
    static __device__ __forceinline__ void dec_half_pk(const W & w, const S & s, int l0, uint32_t (&e)[4], uint32_t (&o)[4]) {
#pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = l0 + ll;
            const uint32_t idx = ((w.q >> (8 * l)) & 255u) | (((s.qh >> (2 * l)) & 3u) << 8);
            const uint2 gg = G906_TAB(g906_iq2s_tab, iq2s_grid, uint2, idx);
            const uint32_t sb = (w.sg >> (8 * l)) & 255u;
#if G906_IQ_SGN
            const uint2 sm = g906_sb_tab[sb];
            const uint32_t g0 = g906_sapply(gg.x, sm.x), g1 = g906_sapply(gg.y, sm.y);
#else
            const uint32_t g0 = g906_sflip(gg.x, sb), g1 = g906_sflip(gg.y, sb >> 4);
#endif
            e[2 * ll] = g9_sx_even(g0); o[2 * ll] = g9_sx_odd(g0);
            e[2 * ll + 1] = g9_sx_even(g1); o[2 * ll + 1] = g9_sx_odd(g1);
        }
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t e[4], o[4];
        dec_half_pk(w, s, 0, e, o);
        const int ra = pk_dot4_2(e, o, v.ae, v.ao);
        dec_half_pk(w, s, 2, e, o);
        const int rb = pk_dot4_2(e, o, v.be, v.bo);
        return v.d * (s.d0 * (float) ra + s.d1 * (float) rb);
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ra[NC];
        dec_half_pk(w, s, 0, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) ra[j] = pk_dot4_2(e, o, Y[j].ae, Y[j].ao);
        dec_half_pk(w, s, 2, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int rb = pk_dot4_2(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? Y[j].d * (s.d0 * (float) ra[j] + s.d1 * (float) rb) : 0.0f;
        }
    }
};
template <> struct ktab<GGML_TYPE_IQ2_S> {
    static constexpr int N = G906_IQ_LDS ? 1024 : 0;
    static __device__ __forceinline__ void fill(int t, int n) { g906_sgn_fill(t, n, true);
        for (int i = t; i < N; i += n) { const uint64_t g = iq2s_grid[i]; g906_iq2s_tab[i] = make_uint2((uint32_t) g, (uint32_t) (g >> 32)); }
    }
};


// 7-bit sign index -> 8 signs (the 8th is the parity of the 7)
static __device__ __forceinline__ uint32_t g906_ks8(uint32_t s7) { s7 &= 127u; return s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7); }

// IQ2_XXS: 66-byte super-block (d, 8 x (4 grid index bytes, dword of 4 x 7-bit signs + scale in bits 28..31)). Chunk c
// = 32 weights = bytes 2+8c..9+8c; each index picks 8 magnitudes from iq2xxs_grid; value = d * (0.5 + ls) / 4.
__shared__ uint2 g906_iq2xxs_tab[256];
template <> struct kq<GGML_TYPE_IQ2_XXS> {
    static constexpr int BS = 66;
    typedef kq<GGML_TYPE_IQ4_XS>::Y Y;
    typedef Y4_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    struct S { float dl; };
    struct W { uint32_t d; uint2 q; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { kq<GGML_TYPE_IQ4_XS>::load_y(y, c, v); }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_y4_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int, S & s) {
        s.dl = h2f_lo(w.d) * (float) (2 * (int) (w.q.y >> 28) + 1) * 0.125f;
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = G906_TAB(g906_iq2xxs_tab, iq2xxs_grid, uint2, (w.q.x >> (8 * l)) & 255u);
#if G906_IQ_SGN
            const uint2 sm = g906_ks_tab[(w.q.y >> (7 * l)) & 127u];
            const int g0 = (int) g906_sapply(g.x, sm.x), g1 = (int) g906_sapply(g.y, sm.y);
#else
            const uint32_t s8 = g906_ks8(w.q.y >> (7 * l));
            const int g0 = (int) g906_sflip(g.x, s8), g1 = (int) g906_sflip(g.y, s8 >> 4);
#endif
            if (l < 2) { r = dot4(g0, (int) v.a[2 * l], r); r = dot4(g1, (int) v.a[2 * l + 1], r); }
            else       { r = dot4(g0, (int) v.b[2 * l - 4], r); r = dot4(g1, (int) v.b[2 * l - 3], r); }
        }
        return v.d * s.dl * (float) r;
    }
    static __device__ __forceinline__ void dec_half_pk(const W & w, int l0, uint32_t (&e)[4], uint32_t (&o)[4]) {
#pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = l0 + ll;
            const uint2 g = G906_TAB(g906_iq2xxs_tab, iq2xxs_grid, uint2, (w.q.x >> (8 * l)) & 255u);
#if G906_IQ_SGN
            const uint2 sm = g906_ks_tab[(w.q.y >> (7 * l)) & 127u];
            const uint32_t g0 = g906_sapply(g.x, sm.x), g1 = g906_sapply(g.y, sm.y);
#else
            const uint32_t s8 = g906_ks8(w.q.y >> (7 * l));
            const uint32_t g0 = g906_sflip(g.x, s8), g1 = g906_sflip(g.y, s8 >> 4);
#endif
            e[2 * ll] = g9_sx_even(g0); o[2 * ll] = g9_sx_odd(g0);
            e[2 * ll + 1] = g9_sx_even(g1); o[2 * ll + 1] = g9_sx_odd(g1);
        }
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t e[4], o[4];
        dec_half_pk(w, 0, e, o);
        const int ra = pk_dot4_2(e, o, v.ae, v.ao);
        dec_half_pk(w, 2, e, o);
        const int rb = pk_dot4_2(e, o, v.be, v.bo);
        return v.d * s.dl * (float) (ra + rb);
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ra[NC];
        dec_half_pk(w, 0, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) ra[j] = pk_dot4_2(e, o, Y[j].ae, Y[j].ao);
        dec_half_pk(w, 2, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int rb = pk_dot4_2(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? Y[j].d * s.dl * (float) (ra[j] + rb) : 0.0f;
        }
    }
};
template <> struct ktab<GGML_TYPE_IQ2_XXS> {
    static constexpr int N = G906_IQ_LDS ? 256 : 0;
    static __device__ __forceinline__ void fill(int t, int n) { g906_sgn_fill(t, n, false);
        for (int i = t; i < N; i += n) { const uint64_t g = iq2xxs_grid[i]; g906_iq2xxs_tab[i] = make_uint2((uint32_t) g, (uint32_t) (g >> 32)); }
    }
};

// IQ2_XS: 74-byte super-block (d, qs[32] uint16: 9-bit index into iq2xs_grid + 7-bit signs, scales[8]). Chunk c = 32
// weights = qs[4c..4c+3] (bytes 2+8c..9+8c) and scales[c]: low nibble for the first 16 weights, high nibble for the
// rest; value = d * (0.5 + ls) / 4.
__shared__ uint2 g906_iq2xs_tab[512];
template <> struct kq<GGML_TYPE_IQ2_XS> {
    static constexpr int BS = 74;
    typedef kq<GGML_TYPE_IQ4_XS>::Y Y;
    typedef Y4_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    struct S { float d0, d1; };
    struct W { uint32_t d, scw; uint2 q; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { kq<GGML_TYPE_IQ4_XS>::load_y(y, c, v); }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_y4_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) {
        const float d = h2f_lo(w.d) * 0.125f;
        const uint32_t sc = (w.scw >> (8 * (c & 3))) & 255u;
        s.d0 = d * (float) (2 * (int) (sc & 15u) + 1);
        s.d1 = d * (float) (2 * (int) (sc >> 4) + 1);
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r0 = 0, r1 = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = ((l < 2 ? w.q.x : w.q.y) >> (16 * (l & 1))) & 0xFFFFu;
            const uint2 g = G906_TAB(g906_iq2xs_tab, iq2xs_grid, uint2, q & 511u);
#if G906_IQ_SGN
            const uint2 sm = g906_ks_tab[q >> 9];
            const int g0 = (int) g906_sapply(g.x, sm.x), g1 = (int) g906_sapply(g.y, sm.y);
#else
            const uint32_t s8 = g906_ks8(q >> 9);
            const int g0 = (int) g906_sflip(g.x, s8), g1 = (int) g906_sflip(g.y, s8 >> 4);
#endif
            if (l < 2) { r0 = dot4(g0, (int) v.a[2 * l], r0); r0 = dot4(g1, (int) v.a[2 * l + 1], r0); }
            else       { r1 = dot4(g0, (int) v.b[2 * l - 4], r1); r1 = dot4(g1, (int) v.b[2 * l - 3], r1); }
        }
        return v.d * (s.d0 * (float) r0 + s.d1 * (float) r1);
    }
    static __device__ __forceinline__ void dec_half_pk(const W & w, int l0, uint32_t (&e)[4], uint32_t (&o)[4]) {
        const uint32_t qw = l0 == 0 ? w.q.x : w.q.y;
#pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const uint32_t q = (qw >> (16 * ll)) & 0xFFFFu;
            const uint2 g = G906_TAB(g906_iq2xs_tab, iq2xs_grid, uint2, q & 511u);
#if G906_IQ_SGN
            const uint2 sm = g906_ks_tab[q >> 9];
            const uint32_t g0 = g906_sapply(g.x, sm.x), g1 = g906_sapply(g.y, sm.y);
#else
            const uint32_t s8 = g906_ks8(q >> 9);
            const uint32_t g0 = g906_sflip(g.x, s8), g1 = g906_sflip(g.y, s8 >> 4);
#endif
            e[2 * ll] = g9_sx_even(g0); o[2 * ll] = g9_sx_odd(g0);
            e[2 * ll + 1] = g9_sx_even(g1); o[2 * ll + 1] = g9_sx_odd(g1);
        }
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t e[4], o[4];
        dec_half_pk(w, 0, e, o);
        const int ra = pk_dot4_2(e, o, v.ae, v.ao);
        dec_half_pk(w, 2, e, o);
        const int rb = pk_dot4_2(e, o, v.be, v.bo);
        return v.d * (s.d0 * (float) ra + s.d1 * (float) rb);
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ra[NC];
        dec_half_pk(w, 0, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) ra[j] = pk_dot4_2(e, o, Y[j].ae, Y[j].ao);
        dec_half_pk(w, 2, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int rb = pk_dot4_2(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? Y[j].d * (s.d0 * (float) ra[j] + s.d1 * (float) rb) : 0.0f;
        }
    }
};
template <> struct ktab<GGML_TYPE_IQ2_XS> {
    static constexpr int N = G906_IQ_LDS ? 512 : 0;
    static __device__ __forceinline__ void fill(int t, int n) { g906_sgn_fill(t, n, false);
        for (int i = t; i < N; i += n) { const uint64_t g = iq2xs_grid[i]; g906_iq2xs_tab[i] = make_uint2((uint32_t) g, (uint32_t) (g >> 32)); }
    }
};


// IQ1_S (ruby, the ROW form of ggml's vec_dot_iq1_s_q8_1): 50-byte super-block (d, qs[32] low grid index bytes, qh[8]
// uint16: 4 x 3 high index bits, the scale in bits 12..14, the delta sign in bit 15). Chunk c = 32 weights = qs bytes
// 4c..4c+3 and qh[c]; each index picks 8 values from iq1s_grid_gpu (nibbles, stored + 1); value = d (2 ls + 1)
// (grid - 1 +- IQ1S_DELTA), the delta term through the q8_1 block sum (ds.y).
__shared__ uint32_t g906_iq1s_tab[2048];
template <> struct kq<GGML_TYPE_IQ1_S> {
    static constexpr int BS = 50;
    struct Y { u4v a, b; float d, s; };
    struct Y_pk { uint32_t ae[4], ao[4], be[4], bo[4]; float d, s; };   // 18 VGPRs
    static constexpr bool pk_nc1 = true;
    struct S { float dl, delta; };
    struct W { uint32_t d, q, qh; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) {
        const block_q8_1 * yc = y + c;
        v.a = ld16(yc->qs); v.b = ld16(yc->qs + 16); v.d = __low2float(yc->ds); v.s = __high2float(yc->ds);
    }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) {
        const block_q8_1 * yc = y + c;
        const u4v a = ld16(yc->qs), b = ld16(yc->qs + 16);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v.ae[k] = g9_sx_even(a[k]); v.ao[k] = g9_sx_odd(a[k]);
            v.be[k] = g9_sx_even(b[k]); v.bo[k] = g9_sx_odd(b[k]);
        }
        v.d = __low2float(yc->ds); v.s = __high2float(yc->ds);
    }
    static __device__ __forceinline__ void prep(const W & w, int, S & s) {
        s.dl = h2f_lo(w.d) * (float) (((w.qh >> 11) & 0x0Eu) + 1);
        s.delta = -1.0f + IQ1S_DELTA - (float) (w.qh & 0x8000u) * (2.0f * IQ1S_DELTA / 0x8000);
    }
    static __device__ __forceinline__ void dec(const W & w, const S &, int (&g)[8]) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t gr = G906_TAB(g906_iq1s_tab, iq1s_grid_gpu, uint32_t, ((w.q >> (8 * l)) & 255u) | (((w.qh >> (3 * l)) & 7u) << 8));
            g[2 * l] = (int) (gr & 0x0F0F0F0Fu); g[2 * l + 1] = (int) ((gr >> 4) & 0x0F0F0F0Fu);
        }
    }
    static __device__ __forceinline__ float comb(int ra, int rb, const S & s, const Y & v) { return s.dl * (v.d * (float) (ra + rb) + v.s * s.delta); }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int g[8];
        dec(w, s, g);
        int r = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) { r = dot4(g[k], (int) v.a[k], r); r = dot4(g[4 + k], (int) v.b[k], r); }
        return s.dl * (v.d * (float) r + v.s * s.delta);
    }
    static __device__ __forceinline__ void dec_half_pk(const W & w, int l0, uint32_t (&e)[4], uint32_t (&o)[4]) {
#pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = l0 + ll;
            const uint32_t gr = G906_TAB(g906_iq1s_tab, iq1s_grid_gpu, uint32_t, ((w.q >> (8 * l)) & 255u) | (((w.qh >> (3 * l)) & 7u) << 8));
            e[2 * ll] = gr & 0x000F000Fu; o[2 * ll] = (gr >> 8) & 0x000F000Fu;
            e[2 * ll + 1] = (gr >> 4) & 0x000F000Fu; o[2 * ll + 1] = g9_pklshr(gr, 12);
        }
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int) {
        uint32_t e[4], o[4];
        dec_half_pk(w, 0, e, o);
        const int ra = pk_dot4_1(e, o, v.ae, v.ao);
        dec_half_pk(w, 2, e, o);
        const int rb = pk_dot4_1(e, o, v.be, v.bo);
        return s.dl * (v.d * (float) (ra + rb) + v.s * s.delta);
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        uint32_t e[4], o[4];
        int ra[NC];
        dec_half_pk(w, 0, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) ra[j] = pk_dot4_1(e, o, Y[j].ae, Y[j].ao);
        dec_half_pk(w, 2, e, o);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int rb = pk_dot4_1(e, o, Y[j].be, Y[j].bo);
            acc[j] += live ? s.dl * (Y[j].d * (float) (ra[j] + rb) + Y[j].s * s.delta) : 0.0f;
        }
    }
};
template <> struct ktab<GGML_TYPE_IQ1_S> {
    static constexpr int N = G906_IQ_LDS ? 2048 : 0;
    static __device__ __forceinline__ void fill(int t, int n) { for (int i = t; i < N; i += n) g906_iq1s_tab[i] = iq1s_grid_gpu[i]; }
};

// Q2_K: 84-byte super-block (scales[16]: low nibble scale, high nibble min of 16 weights; qs[64]; d, dmin). Weight
// 128n + 32j + l is (qs[32n + l] >> 2j) & 3 with sub-block 8n + 2j + l / 16. Chunk c = 4n + m takes qs bytes 8c..8c+7
// and all 4 shifts: 4 groups of 8 weights (l = 8m..8m+7) from 4 different q8_1 blocks (4n + j), so a lane loads 8 bytes
// of quants and 4 x 8 activations; the scale bytes come from lanes 0..3 of the group and d / dmin from lane 4.
template <> struct kq<GGML_TYPE_Q2_K> {
    static constexpr int BS = 84;
    struct Y { uint2 a[4]; float d[4]; int s[4]; };
    typedef Y3_pk Y_pk;
    static constexpr bool pk_nc1 = true;
    struct S { float d, dmin; };
    struct W { uint32_t dm, s0, s1; uint2 q; };
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) {
        const int n = c >> 2, m = c & 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const block_q8_1 * yb = y + 4 * n + j;
            v.a[j] = *(const uint2 *) (yb->qs + 8 * m);
            v.d[j] = __low2float(yb->ds);
            v.s[j] = dot4(0x01010101, (int) v.a[j].x, dot4(0x01010101, (int) v.a[j].y, 0));
        }
    }
    static __device__ __forceinline__ void load_y_pk(const block_q8_1 * y, int c, Y_pk & v) { load_y3_pk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int, S & s) { s.d = h2f_lo(w.dm); s.dmin = h2f_hi(w.dm); }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int c) {
        const int hb = (c & 3) >> 1;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = hb + 2 * j;
            const uint32_t sc = ((k < 4 ? w.s0 : w.s1) >> (8 * (k & 3))) & 255u;
            const int qi = dot4((int) ((w.q.x >> (2 * j)) & 0x03030303u), (int) v.a[j].x,
                                dot4((int) ((w.q.y >> (2 * j)) & 0x03030303u), (int) v.a[j].y, 0));
            acc += v.d[j] * (s.d * (float) ((int) (sc & 15u) * qi) - s.dmin * (float) ((int) (sc >> 4) * v.s[j]));
        }
        return acc;
    }
    static __device__ __forceinline__ float dot_pk(const W & w, const S & s, const Y_pk & v, int c) {
        const int hb = (c & 3) >> 1;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = hb + 2 * j;
            const uint32_t sc = ((k < 4 ? w.s0 : w.s1) >> (8 * (k & 3))) & 255u;
            uint32_t a = g9_pkmulv((w.q.x >> (2 * j)) & 0x00030003u, v.e[j][0]);
            a = g9_pkmadv((w.q.x >> (8 + 2 * j)) & 0x00030003u, v.o[j][0], a);
            a = g9_pkmadv((w.q.y >> (2 * j)) & 0x00030003u, v.e[j][1], a);
            a = g9_pkmadv((w.q.y >> (8 + 2 * j)) & 0x00030003u, v.o[j][1], a);
            const int qi = g9_hadd16(a);
            acc += v.d[j] * (s.d * (float) ((int) (sc & 15u) * qi) - s.dmin * (float) ((int) (sc >> 4) * (int) v.s[j]));
        }
        return acc;
    }
    template <int NC> static __device__ __forceinline__ void dot_pk_n(const W & w, const S & s, int c, const Y_pk (&Y)[NC], bool live, float (&acc)[NC]) {
        const int hb = (c & 3) >> 1;
        float a_c[NC];
#pragma unroll
        for (int t = 0; t < NC; ++t) a_c[t] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = hb + 2 * j;
            const uint32_t sc = ((k < 4 ? w.s0 : w.s1) >> (8 * (k & 3))) & 255u;
            const uint32_t e0 = (w.q.x >> (2 * j)) & 0x00030003u, o0 = (w.q.x >> (8 + 2 * j)) & 0x00030003u;
            const uint32_t e1 = (w.q.y >> (2 * j)) & 0x00030003u, o1 = (w.q.y >> (8 + 2 * j)) & 0x00030003u;
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                uint32_t a = g9_pkmulv(e0, Y[t].e[j][0]);
                a = g9_pkmadv(o0, Y[t].o[j][0], a);
                a = g9_pkmadv(e1, Y[t].e[j][1], a);
                a = g9_pkmadv(o1, Y[t].o[j][1], a);
                const int qi = g9_hadd16(a);
                a_c[t] += Y[t].d[j] * (s.d * (float) ((int) (sc & 15u) * qi) - s.dmin * (float) ((int) (sc >> 4) * (int) Y[t].s[j]));
            }
        }
#pragma unroll
        for (int t = 0; t < NC; ++t) acc[t] += live ? a_c[t] : 0.0f;
    }
};
template <ggml_type type> struct kq2;
template <> struct kq2<GGML_TYPE_Q4_K> {
    typedef kq<GGML_TYPE_Q4_K> Q;
    struct Wr { uint32_t hd; u4v q; };   // this lane's header dword (c & 3) + its quants
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.hd = ldw<uint32_t>(blk + 4 * (c & 3)); w.q = ldw16(blk + 16 + 16 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int, Q::W & w) {
        w.h[0] = __shfl(r.hd, base + 0, 64); w.h[1] = __shfl(r.hd, base + 1, 64);
        w.h[2] = __shfl(r.hd, base + 2, 64); w.h[3] = __shfl(r.hd, base + 3, 64);
        w.q = r.q;
    }
};
template <> struct kq2<GGML_TYPE_Q5_K> {
    typedef kq<GGML_TYPE_Q5_K> Q;
    struct Wr { uint32_t hd, qhd; u4v q; };   // header dword (c & 3), qh dword c (of 8)
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.hd = ldw<uint32_t>(blk + 4 * (c & 3)); w.qhd = ldw<uint32_t>(blk + 16 + 4 * c);
        w.q = ldw16(blk + 48 + 16 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int c, Q::W & w) {
        w.h[0] = __shfl(r.hd, base + 0, 64); w.h[1] = __shfl(r.hd, base + 1, 64);
        w.h[2] = __shfl(r.hd, base + 2, 64); w.h[3] = __shfl(r.hd, base + 3, 64);
        const int o = (c & 1) * 4;   // this chunk's qh half: dwords o..o+3 of the 8
        w.qh[0] = __shfl(r.qhd, base + o + 0, 64); w.qh[1] = __shfl(r.qhd, base + o + 1, 64);
        w.qh[2] = __shfl(r.qhd, base + o + 2, 64); w.qh[3] = __shfl(r.qhd, base + o + 3, 64);
        w.q = r.q;
    }
};
template <> struct kq2<GGML_TYPE_IQ4_XS> {
    typedef kq<GGML_TYPE_IQ4_XS> Q;
    struct Wr { uint32_t hd; u4v q; };
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.hd = ldw<uint32_t>(blk + 4 * (c & 1)); w.q = ldw16(blk + 8 + 16 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int, Q::W & w) {
        w.h.x = __shfl(r.hd, base + 0, 64); w.h.y = __shfl(r.hd, base + 1, 64); w.q = r.q;
    }
};

template <int V, bool H> struct kq2_r4 {   // header dwords (d, scales[, scales]) on lanes c % 4, shared by shuffles
    typedef kq_r4<V, H> Q;
    struct Wr { uint32_t hd; u4v q; };
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.hd = ldw<uint32_t>(blk + 4 * (c & (H ? 3 : 1))); w.q = ldw16(blk + Q::QO + 16 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int, typename Q::W & w) {
        w.hx = __shfl(r.hd, base + 0, 64); w.s0 = __shfl(r.hd, base + 1, 64); w.s1 = H ? __shfl(r.hd, base + 2, 64) : 0u; w.q = r.q;
    }
};
template <> struct kq2<G9_R4X>  : kq2_r4<0, false> {};
template <> struct kq2<G9_R4S>  : kq2_r4<1, false> {};
template <> struct kq2<G9_R42>  : kq2_r4<2, false> {};
template <> struct kq2<G9_R42H> : kq2_r4<2, true> {};

template <> struct kq2<GGML_TYPE_Q3_K> {
    typedef kq<GGML_TYPE_Q3_K> Q;
    struct Wr { uint32_t hd; uint2 q, h; };   // lanes 0..2: scales dword c; lanes 3..7: d
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.hd = c < 3 ? ldw<uint32_t>(blk + 96 + 4 * c) : (uint32_t) ldw<unsigned short>(blk + 108);
        w.q = ldw<uint2>(blk + 32 + 8 * c); w.h = ldw<uint2>(blk + 8 * (c & 3));
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int, Q::W & w) {
        w.sc0 = __shfl(r.hd, base + 0, 64); w.sc1 = __shfl(r.hd, base + 1, 64); w.sc2 = __shfl(r.hd, base + 2, 64);
        w.dd = __shfl(r.hd, base + 3, 64); w.q = r.q; w.h = r.h;
    }
};
template <> struct kq2<GGML_TYPE_IQ3_S> {
    typedef kq<GGML_TYPE_IQ3_S> Q;
    struct Wr { uint32_t hd, sg; uint2 q; };   // lanes c % 4 = 0: d, 1: scales, 2-3: qh dwords
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        const int k = c & 3;
        w.hd = k == 0 ? (uint32_t) ldw<unsigned short>(blk) : ldw<uint32_t>(blk + (k == 1 ? 106 : 66 + 4 * (k - 2)));
        w.q = ldw<uint2>(blk + 2 + 8 * c); w.sg = ldw<uint32_t>(blk + 74 + 4 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int c, Q::W & w) {
        w.d = __shfl(r.hd, base + 0, 64); w.sc = __shfl(r.hd, base + 1, 64); w.qhw = __shfl(r.hd, base + 2 + (c >> 2), 64);
        w.sg = r.sg; w.q = r.q;
    }
};
template <> struct kq2<GGML_TYPE_Q1_0> {
    typedef kq<GGML_TYPE_Q1_0> Q;
    struct Wr { uint32_t hd, q; };   // hd: the block's d on its first lane (c % 4 == 0)
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        const uint8_t * b = blk + 18 * (c >> 2);
        w.hd = (c & 3) == 0 ? (uint32_t) ldw<unsigned short>(b) : 0u;
        w.q = ldw<uint32_t>(b + 2 + 4 * (c & 3));
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int c, Q::W & w) {
        w.d = __shfl(r.hd, base + (c & 4), 64); w.q = r.q;
    }
};
template <> struct kq2<GGML_TYPE_Q2_0> {
    typedef kq<GGML_TYPE_Q2_0> Q;
    struct Wr { uint32_t hd; uint2 q; };   // hd: the block's d on its first lane (c % 2 == 0)
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        const uint8_t * b = blk + 18 * (c >> 1);
        w.hd = (c & 1) == 0 ? (uint32_t) ldw<unsigned short>(b) : 0u;
        w.q = ldw<uint2>(b + 2 + 8 * (c & 1));
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int c, Q::W & w) {
        w.d = __shfl(r.hd, base + (c & 6), 64); w.q = r.q;
    }
};
template <> struct kq2<GGML_TYPE_IQ4_NL> {
    typedef kq<GGML_TYPE_IQ4_NL> Q;
    typedef Q::W Wr;   // (no header to share: a block's d is its own)
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.d = ldw<unsigned short>(blk + 18 * c); w.q = ldw16(blk + 18 * c + 2);
    }
    static __device__ __forceinline__ void full(const Wr & r, int, int, Q::W & w) { w = r; }
};
template <> struct kq2<GGML_TYPE_IQ3_XXS> {
    typedef kq<GGML_TYPE_IQ3_XXS> Q;
    struct Wr { uint32_t d, sg; uint2 q; };
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.d = ldw<uint32_t>(blk); w.q = ldw<uint2>(blk + 2 + 8 * c); w.sg = ldw<uint32_t>(blk + 66 + 4 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int, int, Q::W & w) { w.d = r.d; w.sg = r.sg; w.q = r.q; }
};
template <> struct kq2<GGML_TYPE_IQ2_S> {
    typedef kq<GGML_TYPE_IQ2_S> Q;
    struct Wr { uint32_t hd, q, sg; };   // lanes c % 8 = 0: d, 1-2: qh dwords, 3-4: scale dwords, 5-7: d again
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        const int k = c & 7;
        w.hd = ldw<uint32_t>(blk + (k >= 1 && k <= 4 ? 66 + 4 * (k - 1) : 0));
        w.q = ldw<uint32_t>(blk + 2 + 4 * c); w.sg = ldw<uint32_t>(blk + 34 + 4 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int c, Q::W & w) {
        w.d = __shfl(r.hd, base + 0, 64); w.qhw = __shfl(r.hd, base + 1 + (c >> 2), 64); w.scw = __shfl(r.hd, base + 3 + (c >> 2), 64);
        w.q = r.q; w.sg = r.sg;
    }
};
template <> struct kq2<GGML_TYPE_IQ2_XXS> {
    typedef kq<GGML_TYPE_IQ2_XXS> Q;
    struct Wr { uint32_t d; uint2 q; };
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) { w.d = ldw<uint32_t>(blk); w.q = ldw<uint2>(blk + 2 + 8 * c); }
    static __device__ __forceinline__ void full(const Wr & r, int, int, Q::W & w) { w.d = r.d; w.q = r.q; }
};
template <> struct kq2<GGML_TYPE_IQ2_XS> {
    typedef kq<GGML_TYPE_IQ2_XS> Q;
    struct Wr { uint32_t hd; uint2 q; };   // lanes c % 8 = 1-2: scale dwords, others: d
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        const int k = c & 7;
        w.hd = ldw<uint32_t>(blk + (k == 1 ? 66 : k == 2 ? 70 : 0)); w.q = ldw<uint2>(blk + 2 + 8 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int c, Q::W & w) {
        w.d = __shfl(r.hd, base + 0, 64); w.scw = __shfl(r.hd, base + 1 + (c >> 2), 64); w.q = r.q;
    }
};
template <> struct kq2<GGML_TYPE_IQ1_S> {
    typedef kq<GGML_TYPE_IQ1_S> Q;
    struct Wr { uint32_t d, q, qh; };
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.d = ldw<unsigned short>(blk); w.q = ldw<uint32_t>(blk + 2 + 4 * c); w.qh = ldw<unsigned short>(blk + 34 + 2 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int, int, Q::W & w) { w.d = r.d; w.q = r.q; w.qh = r.qh; }
};
template <> struct kq2<GGML_TYPE_Q2_K> {
    typedef kq<GGML_TYPE_Q2_K> Q;
    struct Wr { uint32_t hd; uint2 q; };   // lanes c % 8 = 0..3: scale dwords, 4..7: d / dmin
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        const int k = c & 7;
        w.hd = ldw<uint32_t>(blk + (k < 4 ? 4 * k : 80)); w.q = ldw<uint2>(blk + 16 + 8 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int c, Q::W & w) {
        const int n = c >> 2;
        w.dm = __shfl(r.hd, base + 4, 64); w.s0 = __shfl(r.hd, base + 2 * n, 64); w.s1 = __shfl(r.hd, base + 2 * n + 1, 64);
        w.q = r.q;
    }
};
template <> struct kq2<GGML_TYPE_Q6_K> {
    typedef kq<GGML_TYPE_Q6_K> Q;
    struct Wr { uint32_t hd; u4v qh, q; };   // lanes 0..3: scales dword c; lanes 4..7: d
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        const int n = c >> 2, sub = c & 3;
        w.hd = c < 4 ? ldw<uint32_t>(blk + 192 + 4 * c) : (uint32_t) ldw<unsigned short>(blk + 208);
        w.qh = ldw16(blk + 128 + 32 * n + 16 * (sub & 1)); w.q = ldw16(blk + 64 * n + 16 * sub);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int, Q::W & w) {
        w.sc[0] = __shfl(r.hd, base + 0, 64); w.sc[1] = __shfl(r.hd, base + 1, 64);
        w.sc[2] = __shfl(r.hd, base + 2, 64); w.sc[3] = __shfl(r.hd, base + 3, 64);
        w.dd = __shfl(r.hd, base + 4, 64); w.qh = r.qh; w.q = r.q;
    }
};

// decode once, dot NC times (ruby, MTP verify / batched decode): a type with dec() (its chunk as 8 int8x4 words, the
// first 4 against the activation's a half, the last 4 against b) and comb() (the float scaling of the two integer
// sums) is decoded once a chunk for all NC columns. Integer sums are order-free and comb() is dot()'s float math, so
// every column is bit-identical to the one-column kernel. G906_ROW_DEC=0: dot() a column (A/B).
#ifndef G906_ROW_DEC
#define G906_ROW_DEC 1
#endif
template <class Q, class = void> struct has_dec { static constexpr bool value = false; };
template <class Q> struct has_dec<Q, decltype((void) &Q::dec)> { static constexpr bool value = G906_ROW_DEC != 0; };
template <class Q> static __device__ __forceinline__ float dotd(const int (&g)[8], const typename Q::S & s, const typename Q::Y & v) {
    int ra = 0, rb = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { ra = dot4(g[k], (int) v.a[k], ra); rb = dot4(g[4 + k], (int) v.b[k], rb); }
    return Q::comb(ra, rb, s, v);
}

// reduce-scatter epilogue (ruby): the block is launched as whole waves (dead lanes past the chunk stride add exact
// zeros) and the R x NV partials of a lane are summed over the wave by halving: round O (32, 16, ...) has the lane
// with bit O set keep the upper half of what it holds and add its partner's copy, so M - 1 shuffles in all instead of
// 6 x M, then the remaining rounds on one value. Each add is (own partial) + (partner's partial) over the same lane
// pairs in the same order as the 6-round all-reduce, so the result is bit-identical. A count that is not a power of
// 2 runs as two reduce-scatters (12 = 8 + 4; padding 12 to 16 measured slower than the all-reduce). Isolated
// kernel benchmark, time over the stock 1-column time on the UD shapes: 1 column 0.98x, 2 columns 1.27x (was 1.34x),
// 3 columns 1.38x (was 1.45x), 4 columns 1.52x (was 1.70x). G906_ROW_RS=0: the all-reduce everywhere (A/B).
#ifndef G906_ROW_RS
#define G906_ROW_RS 1
#endif
#ifndef G906_ROW_RS3
#define G906_ROW_RS3 1   // 0: NC = 3 keeps the all-reduce (A/B)
#endif
#ifndef G906_ROW_RS_SPLIT
#define G906_ROW_RS_SPLIT 1   // a partial count that is not a power of 2 runs as two reduce-scatters (8 + 4) instead of padding
#endif
template <int NC> static constexpr bool row_rs() { return G906_ROW_RS != 0 && (NC != 3 || G906_ROW_RS3 != 0); }
template <int M, int O> struct rs_red {
    static __device__ __forceinline__ void go(float * v, int lane, int & idx) {
        if constexpr (O > 0) {
            if constexpr (M > 1) {
                constexpr int h = M / 2;
                const bool hi = (lane & O) != 0;
#pragma unroll
                for (int i = 0; i < h; ++i) {
                    const float keep = hi ? v[h + i] : v[i];
                    const float send = hi ? v[i] : v[h + i];
                    v[i] = keep + __shfl_xor(send, O, 64);
                }
                idx += hi ? h : 0;
                rs_red<h, O / 2>::go(v, lane, idx);
            } else {
                v[0] += __shfl_xor(v[0], O, 64);
                rs_red<1, O / 2>::go(v, lane, idx);
            }
        }
    }
};

// A block of TPB (<= 256, a multiple of 8) threads takes R rows; thread t owns chunks t, t + TPB, ... (CPT of them,
// clamped and masked past the row's end), loads their activations for all NC columns once, then every row's weights
// for them (all R rows issued before any math), and the block sums each (row, column) partial. The weights are read
// once for all columns. GATE / BIAS (llama.cpp's fused gate + SWIGLU, the fused residual add) with NC == 1 only.
// G906_WPE: ask the compiler for at least this many waves a SIMD (caps VGPRs: 4 -> 64, 5 -> 48), 0 = its own choice
#ifndef G906_WPE
#define G906_WPE 0   // 4 measured 15-60% slower on long rows: the compiler spills to scratch
#endif
#if G906_WPE > 0
#define G906_WPE_ATTR __attribute__((amdgpu_waves_per_eu(G906_WPE)))
#else
#define G906_WPE_ATTR
#endif
template <class Q, class = void> struct has_pk { static constexpr bool value = false; };
template <class Q> struct has_pk<Q, decltype((void) sizeof(typename Q::Y_pk))> { static constexpr bool value = G9_ROW_PK16 != 0; };
template <class Q, bool HPK> struct pk_info { using Y_t = typename Q::Y; static constexpr bool nc1 = false; static constexpr int yregs = 0; };
template <class Q> struct pk_info<Q, true> {
    using Y_t = typename Q::Y_pk;
    static constexpr bool nc1 = Q::pk_nc1;
    static constexpr int yregs = (int) ((sizeof(typename Q::Y_pk) + 3) / 4);
};

template <ggml_type type, int NC, bool GATE, bool BIAS, int R, int CPT, int MAXT = 256>
__global__ void __launch_bounds__(MAXT) G906_WPE_ATTR mmvq1_kernel(const void * vx, const void * vgate, const float * bias, const block_q8_1 * y,
                                                    float * dst, int nch, int nrows, int stride_row_bytes, int stride_col_y,
                                                    int stride_col_dst) {
#if G906_DEVICE
    using Q = kq<type>;
    using Q2 = kq2<type>;
    constexpr bool hpk = has_pk<Q>::value;
    using PI = pk_info<Q, hpk>;
    constexpr int pk_est_vgpr = (int) ((sizeof(typename Q2::Wr) + 3) / 4) * R * CPT * (GATE ? 2 : 1)
                              + PI::yregs * CPT * NC + R * (NC + (GATE ? 1 : 0)) + (NC > 1 ? 16 : 12);
    constexpr bool PK = hpk && (NC > 1 || PI::nc1) && (CPT * NC <= 4) && (pk_est_vgpr <= 124);
    using Y_t = typename cond_t<PK, typename PI::Y_t, typename Q::Y>::type;
    const int t = threadIdx.x, lane = t & 63, base = lane & ~7;
    constexpr bool RS = row_rs<NC>();
    const int TPB = RS ? ((nch + CPT - 1) / CPT + 7) / 8 * 8 : (int) blockDim.x;   // RS: the chunk stride (block = whole waves)
    const int row0 = blockIdx.x * R;
    if constexpr (ktab<type>::N > 0) ktab<type>::fill(t, blockDim.x);
    Y_t Y[CPT][NC];
    int cc[CPT], sbk[CPT];
    bool live[CPT];
#pragma unroll
    for (int k = 0; k < CPT; ++k) {
        const int i = t + TPB * k;
        live[k] = (!RS || t < TPB) && i < nch;
        const int ic = live[k] ? i : nch - 1;
        cc[k] = ic & 7;
        sbk[k] = ic >> 3;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if constexpr (PK) Q::load_y_pk(y + (size_t) j * stride_col_y + sbk[k] * 8, cc[k], Y[k][j]);
            else              Q::load_y(y + (size_t) j * stride_col_y + sbk[k] * 8, cc[k], Y[k][j]);
        }
    }
    typename Q2::Wr W[R][CPT], WG[GATE ? R : 1][GATE ? CPT : 1];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, nrows - 1);
        const uint8_t * wx = (const uint8_t *) vx + (size_t) row * stride_row_bytes;
#pragma unroll
        for (int k = 0; k < CPT; ++k) Q2::load(wx + (size_t) sbk[k] * Q::BS, cc[k], W[r][k]);
        if constexpr (GATE) {
            const uint8_t * wg = (const uint8_t *) vgate + (size_t) row * stride_row_bytes;
#pragma unroll
            for (int k = 0; k < CPT; ++k) Q2::load(wg + (size_t) sbk[k] * Q::BS, cc[k], WG[r][k]);
        }
    }
    if constexpr (ktab<type>::N > 0) g9_lsync();
    float acc[R][NC], accg[GATE ? R : 1];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
        if constexpr (GATE) accg[r] = 0.0f;
#pragma unroll
        for (int k = 0; k < CPT; ++k) {
            typename Q::W w;
            typename Q::S sc;
            Q2::full(W[r][k], base, cc[k], w);
            Q::prep(w, cc[k], sc);
            if constexpr (PK) {
                if constexpr (NC > 1) {
                    Q::template dot_pk_n<NC>(w, sc, cc[k], Y[k], live[k], acc[r]);
                } else {
                    const float v = Q::dot_pk(w, sc, Y[k][0], cc[k]);
                    acc[r][0] += live[k] ? v : 0.0f;
                }
            } else if constexpr (NC > 1 && has_dec<Q>::value) {
                int g[8];
                Q::dec(w, sc, g);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const float v = dotd<Q>(g, sc, Y[k][j]);
                    acc[r][j] += live[k] ? v : 0.0f;
                }
            } else {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float v = Q::dot(w, sc, Y[k][j], cc[k]);
                acc[r][j] += live[k] ? v : 0.0f;
            }
            }
            if constexpr (GATE) {
                Q2::full(WG[r][k], base, cc[k], w);
                Q::prep(w, cc[k], sc);
                float vg;
                if constexpr (PK) vg = Q::dot_pk(w, sc, Y[k][0], cc[k]);
                else              vg = Q::dot(w, sc, Y[k][0], cc[k]);
                accg[r] += live[k] ? vg : 0.0f;
            }
        }
    }
    constexpr int NV = NC + (GATE ? 1 : 0);
    __shared__ float part[MAXT / 64][R][NV];
    const int wv = t >> 6, nw = ((int) blockDim.x + 63) >> 6;
    if constexpr (RS) {
        constexpr int N0 = R * NV;
        static_assert(N0 <= 64, "reduce-scatter: at most 64 partials a lane");
        constexpr int P = N0 <= 1 ? 1 : N0 <= 2 ? 2 : N0 <= 4 ? 4 : N0 <= 8 ? 8 : N0 <= 16 ? 16 : N0 <= 32 ? 32 : 64;
        constexpr int P1 = P == N0 ? P : P / 2, N1 = N0 - P1;   // N0 not a power of 2: P1 + the rest, padded
        constexpr int P2 = N1 <= 1 ? 1 : N1 <= 2 ? 2 : N1 <= 4 ? 4 : N1 <= 8 ? 8 : N1 <= 16 ? 16 : 32;
        float f[N0];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < NC; ++j) f[r * NV + j] = acc[r][j];
            if constexpr (GATE) f[r * NV + NC] = accg[r];
        }
        if constexpr (G906_ROW_RS_SPLIT && N1 > 0) {
            float v[P1], u[P2];
#pragma unroll
            for (int i = 0; i < P1; ++i) v[i] = f[i];
#pragma unroll
            for (int i = 0; i < P2; ++i) u[i] = i < N1 ? f[P1 + i] : 0.0f;
            int idx = 0, idx2 = 0;
            rs_red<P1, 32>::go(v, lane, idx);
            rs_red<P2, 32>::go(u, lane, idx2);
            if ((lane & (64 / P1 - 1)) == 0) (&part[wv][0][0])[idx] = v[0];
            if (idx2 < N1 && (lane & (64 / P2 - 1)) == 0) (&part[wv][0][0])[P1 + idx2] = u[0];
        } else {
            float v[P];
#pragma unroll
            for (int i = 0; i < P; ++i) v[i] = i < N0 ? f[i] : 0.0f;
            int idx = 0;
            rs_red<P, 32>::go(v, lane, idx);
            if (idx < N0 && (lane & (64 / P - 1)) == 0) (&part[wv][0][0])[idx] = v[0];
        }
    } else {
#pragma unroll
        for (int o = 32; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[r][j] += __shfl_xor(acc[r][j], o, 64);
                if constexpr (GATE) accg[r] += __shfl_xor(accg[r], o, 64);
            }
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < NC; ++j) part[wv][r][j] = acc[r][j];
                if constexpr (GATE) part[wv][r][NC] = accg[r];
            }
    }
    __syncthreads();
    if (t < R * NC) {
        const int r = t / NC, j = t - r * NC;
        if (row0 + r < nrows) {
            float a = 0.0f, g = 0.0f;
            for (int w = 0; w < nw; ++w) {
                a += part[w][r][j];
                if constexpr (GATE) g += part[w][r][NC];
            }
            if constexpr (BIAS) a += bias[row0 + r];
            if constexpr (GATE) a *= g / (1.0f + __expf(-g));
            dst[(size_t) j * stride_col_dst + row0 + r] = a;
        }
    }
#endif
}

template <ggml_type type, int NC, bool GATE, bool BIAS, int R, int CPT, int MAXT = 256>
__global__ void __launch_bounds__(MAXT) G906_WPE_ATTR mmvq1_persist(const void * vx, const void * vgate, const float * bias, const block_q8_1 * y,
                                                    float * dst, int nch, int nrows, int stride_row_bytes, int stride_col_y,
                                                    int stride_col_dst) {
#if G906_DEVICE
    using Q = kq<type>;
    using Q2 = kq2<type>;
    constexpr bool hpk = has_pk<Q>::value;
    using PI = pk_info<Q, hpk>;
    constexpr int pk_est_vgpr = (int) ((sizeof(typename Q2::Wr) + 3) / 4) * R * CPT * (GATE ? 2 : 1)
                              + PI::yregs * CPT * NC + R * (NC + (GATE ? 1 : 0)) + (NC > 1 ? 16 : 12);
    constexpr bool PK = hpk && (NC > 1 || PI::nc1) && (CPT * NC <= 4) && (pk_est_vgpr <= 124);
    using Y_t = typename cond_t<PK, typename PI::Y_t, typename Q::Y>::type;
    const int t = threadIdx.x, lane = t & 63, base = lane & ~7;
    const int TPB = blockDim.x;
    if constexpr (ktab<type>::N > 0) { ktab<type>::fill(t, TPB); __syncthreads(); }
    Y_t Y[CPT][NC];
    int cc[CPT], sbk[CPT];
    bool live[CPT];
#pragma unroll
    for (int k = 0; k < CPT; ++k) {
        const int i = t + TPB * k;
        live[k] = i < nch;
        const int ic = live[k] ? i : nch - 1;
        cc[k] = ic & 7;
        sbk[k] = ic >> 3;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if constexpr (PK) Q::load_y_pk(y + (size_t) j * stride_col_y + sbk[k] * 8, cc[k], Y[k][j]);
            else              Q::load_y(y + (size_t) j * stride_col_y + sbk[k] * 8, cc[k], Y[k][j]);
        }
    }
    constexpr int NV = NC + (GATE ? 1 : 0);
    __shared__ float part[2][MAXT / 64][R][NV];
    int pp = 0;
    for (int row0 = blockIdx.x * R; row0 < nrows; row0 += gridDim.x * R, pp ^= 1) {
    typename Q2::Wr W[R][CPT], WG[GATE ? R : 1][GATE ? CPT : 1];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, nrows - 1);
        const uint8_t * wx = (const uint8_t *) vx + (size_t) row * stride_row_bytes;
#pragma unroll
        for (int k = 0; k < CPT; ++k) Q2::load(wx + (size_t) sbk[k] * Q::BS, cc[k], W[r][k]);
        if constexpr (GATE) {
            const uint8_t * wg = (const uint8_t *) vgate + (size_t) row * stride_row_bytes;
#pragma unroll
            for (int k = 0; k < CPT; ++k) Q2::load(wg + (size_t) sbk[k] * Q::BS, cc[k], WG[r][k]);
        }
    }
    float acc[R][NC], accg[GATE ? R : 1];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
        if constexpr (GATE) accg[r] = 0.0f;
#pragma unroll
        for (int k = 0; k < CPT; ++k) {
            typename Q::W w;
            typename Q::S sc;
            Q2::full(W[r][k], base, cc[k], w);
            Q::prep(w, cc[k], sc);
            if constexpr (PK) {
                if constexpr (NC > 1) {
                    Q::template dot_pk_n<NC>(w, sc, cc[k], Y[k], live[k], acc[r]);
                } else {
                    const float v = Q::dot_pk(w, sc, Y[k][0], cc[k]);
                    acc[r][0] += live[k] ? v : 0.0f;
                }
            } else {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float v = Q::dot(w, sc, Y[k][j], cc[k]);
                acc[r][j] += live[k] ? v : 0.0f;
            }
            }
            if constexpr (GATE) {
                Q2::full(WG[r][k], base, cc[k], w);
                Q::prep(w, cc[k], sc);
                float vg;
                if constexpr (PK) vg = Q::dot_pk(w, sc, Y[k][0], cc[k]);
                else              vg = Q::dot(w, sc, Y[k][0], cc[k]);
                accg[r] += live[k] ? vg : 0.0f;
            }
        }
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1)
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[r][j] += __shfl_xor(acc[r][j], o, 64);
            if constexpr (GATE) accg[r] += __shfl_xor(accg[r], o, 64);
        }
    const int wv = t >> 6, nw = (TPB + 63) >> 6;
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < NC; ++j) part[pp][wv][r][j] = acc[r][j];
            if constexpr (GATE) part[pp][wv][r][NC] = accg[r];
        }
    __syncthreads();
    if (t < R * NC) {
        const int r = t / NC, j = t - r * NC;
        if (row0 + r < nrows) {
            float a = 0.0f, g = 0.0f;
            for (int w = 0; w < nw; ++w) {
                a += part[pp][w][r][j];
                if constexpr (GATE) g += part[pp][w][r][NC];
            }
            if constexpr (BIAS) a += bias[row0 + r];
            if constexpr (GATE) a *= g / (1.0f + __expf(-g));
            dst[(size_t) j * stride_col_dst + row0 + r] = a;
        }
    }
    }   // part[] ping-pongs: one barrier a pass
#endif
}

// rows a block for 1 column, by type and shape (isolated kernel benchmark, MI50): more rows share the activations in registers,
// but long rows (the down projections, 3 chunks a thread) run out of registers above 3
static constexpr int pick_r(ggml_type type, bool gate, bool bias, int ncols_x, int nrows_x) {
    if (nrows_x < 4096 || ncols_x > 8192 && !bias) return 2;
    switch (type) {
        case GGML_TYPE_IQ4_XS: return bias ? 3 : gate ? 4 : nrows_x >= 8192 ? 8 : 4;
        case G9_R4X: case G9_R4S: case G9_R42: case G9_R42H: return bias ? 3 : gate ? 4 : nrows_x >= 8192 ? 8 : 4;   // (ruby: as IQ4_XS, first guess)
        case GGML_TYPE_Q4_K:   return bias ? 3 : gate ? 2 : 4;
        case GGML_TYPE_Q5_K:   return bias || gate ? 2 : 3;
        case GGML_TYPE_Q6_K:   return bias || gate ? 2 : nrows_x >= 65536 ? 8 : 4;
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S:
            return bias || gate ? 4 : 8;   // isolated kernel benchmark: the LDS grid fill is shared by more rows (x1.17 at K 5120-6144)
        default:               return 2;
    }
}

// the fork's pipelined fixed-grid variant (off in the fork: GGML_G906_MMVQ_PIPE), for the ruby megakernel test
// pipelined: a fixed grid (a few blocks a CU); each block loops over its row groups and issues the next
// group's weight loads before the math of the current one, so a CU always has loads in flight
template <ggml_type type, int NC, bool GATE, bool BIAS, int R, int CPT, int MAXT = 256>
__global__ void __launch_bounds__(MAXT) mmvq1p_kernel(const void * vx, const void * vgate, const float * bias, const block_q8_1 * y,
                                                     float * dst, int nch, int nrows, int stride_row_bytes, int stride_col_y,
                                                     int stride_col_dst) {
#if G906_DEVICE
    using Q = kq<type>;
    using Q2 = kq2<type>;
    using Wr = typename Q2::Wr;
    constexpr int RG = GATE ? R : 1, CG = GATE ? CPT : 1;
    const int t = threadIdx.x, lane = t & 63, base = lane & ~7;
    const int TPB = blockDim.x;
    typename Q::Y Y[CPT][NC];
    int cc[CPT], sbk[CPT];
    bool live[CPT];
#pragma unroll
    for (int k = 0; k < CPT; ++k) {
        const int i = t + TPB * k;
        live[k] = i < nch;
        const int ic = live[k] ? i : nch - 1;
        cc[k] = ic & 7;
        sbk[k] = ic >> 3;
#pragma unroll
        for (int j = 0; j < NC; ++j) Q::load_y(y + (size_t) j * stride_col_y + sbk[k] * 8, cc[k], Y[k][j]);
    }
    Wr W[R][CPT], WG[RG][CG];
    auto loadw = [&](int row0, Wr (&Wd)[R][CPT], Wr (&WGd)[RG][CG]) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, nrows - 1);
            const uint8_t * wx = (const uint8_t *) vx + (size_t) row * stride_row_bytes;
#pragma unroll
            for (int k = 0; k < CPT; ++k) Q2::load(wx + (size_t) sbk[k] * Q::BS, cc[k], Wd[r][k]);
            if constexpr (GATE) {
                const uint8_t * wg = (const uint8_t *) vgate + (size_t) row * stride_row_bytes;
#pragma unroll
                for (int k = 0; k < CPT; ++k) Q2::load(wg + (size_t) sbk[k] * Q::BS, cc[k], WGd[r][k]);
            }
        }
    };
    constexpr int NV = NC + (GATE ? 1 : 0);
    __shared__ float part[2][MAXT / 64][R][NV];
    const int wv = t >> 6, nw = (TPB + 63) >> 6;
    const int step = gridDim.x * R;
    int row0 = blockIdx.x * R;
    if (row0 >= nrows) return;
    loadw(row0, W, WG);
    for (int it = 0; row0 < nrows; row0 += step, ++it) {
        Wr Wn[R][CPT], WGn[RG][CG];
        const bool more = row0 + step < nrows;
        if (more) loadw(row0 + step, Wn, WGn);
        float acc[R][NC], accg[RG];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
            if constexpr (GATE) accg[r] = 0.0f;
#pragma unroll
            for (int k = 0; k < CPT; ++k) {
                typename Q::W w;
                typename Q::S sc;
                Q2::full(W[r][k], base, cc[k], w);
                Q::prep(w, cc[k], sc);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const float v = Q::dot(w, sc, Y[k][j], cc[k]);
                    acc[r][j] += live[k] ? v : 0.0f;
                }
                if constexpr (GATE) {
                    Q2::full(WG[r][k], base, cc[k], w);
                    Q::prep(w, cc[k], sc);
                    const float vg = Q::dot(w, sc, Y[k][0], cc[k]);
                    accg[r] += live[k] ? vg : 0.0f;
                }
            }
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[r][j] += __shfl_xor(acc[r][j], o, 64);
                if constexpr (GATE) accg[r] += __shfl_xor(accg[r], o, 64);
            }
        const int p = it & 1;
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < NC; ++j) part[p][wv][r][j] = acc[r][j];
                if constexpr (GATE) part[p][wv][r][NC] = accg[r];
            }
        __syncthreads();
        if (t < R * NC) {
            const int r = t / NC, j = t - r * NC;
            if (row0 + r < nrows) {
                float a = 0.0f, g = 0.0f;
                for (int w2 = 0; w2 < nw; ++w2) {
                    a += part[p][w2][r][j];
                    if constexpr (GATE) g += part[p][w2][r][NC];
                }
                if constexpr (BIAS) a += bias[row0 + r];
                if constexpr (GATE) a *= g / (1.0f + __expf(-g));
                dst[(size_t) j * stride_col_dst + row0 + r] = a;
            }
        }
        if (more) {
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < CPT; ++k) W[r][k] = Wn[r][k];
            if constexpr (GATE) {
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int k = 0; k < CPT; ++k) WG[r][k] = WGn[r][k];
            }
        }
    }
#endif
}

} // namespace fk

// fork launch1 (NC columns, R rows a block); false when the row is too long for the activations in registers
template <ggml_type T, int NC, bool GATE, int R>
static bool row_launch1(const uint8_t * vx, const uint8_t * vgate, const block_q8_1 * y, float * dst, int K, int N,
                        size_t row_bytes, int64_t ys, int64_t os, hipStream_t s) {
    const int nch = K / 256 * 8;
    const int cpt = (nch + 255) / 256;
    if (cpt * NC > 8) return false;
    constexpr bool c1 = GATE && R > 2;   // GLU: pick_r gives more than 2 rows only up to K 8192, one chunk a thread
    if (c1 && cpt > 1) return false;
    const int tpb = ((nch + cpt - 1) / cpt + 7) / 8 * 8;
    static const int pb = getenv("G9_ROW_PERSIST") ? atoi(getenv("G9_ROW_PERSIST")) : 0;
    const dim3 grid(pb > 0 ? std::min((N + R - 1) / R, 60 * pb) : (N + R - 1) / R),
               block(pb == 0 && fk::row_rs<NC>() ? (tpb + 63) / 64 * 64 : tpb);
#define G9_L1(C) if (pb < 0) fk::mmvq1p_kernel<T, NC, GATE, false, R, C><<<dim3(std::min((N + R - 1) / R, -60 * pb)), block, 0, s>>>(vx, vgate, nullptr, y, dst, nch, N, \
                                                                                   (int) row_bytes, (int) ys, (int) os); else \
                 if (pb > 0) fk::mmvq1_persist<T, NC, GATE, false, R, C><<<grid, block, 0, s>>>(vx, vgate, nullptr, y, dst, nch, N, \
                                                                                   (int) row_bytes, (int) ys, (int) os); else \
                 fk::mmvq1_kernel<T, NC, GATE, false, R, C><<<grid, block, 0, s>>>(vx, vgate, nullptr, y, dst, nch, N, \
                                                                                   (int) row_bytes, (int) ys, (int) os)
    switch (cpt) {
        case 1: G9_L1(1); break;
        case 2: if constexpr (NC <= 4 && !(R == 8 && NC > 1) && !c1) { G9_L1(2); } break;
        case 3: if constexpr (NC <= 2 && !(R == 8 && NC > 1) && !c1) { G9_L1(3); } break;
        default: if constexpr (NC <= 2 && !(R == 8 && NC > 1) && !c1) { G9_L1(4); } break;
    }
#undef G9_L1
    return true;
}

static int g_rnc_default = 0;   // rows a block for 2..4 columns; 0 = auto (row_rnc_auto)

// VGPRs of the plain NC-column kernel (hipFuncGetAttributes, once per instance)
template <ggml_type T, int NC, int R, int C>
static int row_regs() {
    static const int r = [] {
        hipFuncAttributes a{};
        if (hipFuncGetAttributes(&a, (const void *) fk::mmvq1_kernel<T, NC, false, false, R, C>) != hipSuccess) return 0;
        return a.numRegs;
    }();
    return r;
}
static int row_waves(int regs) { return regs <= 0 ? 10 : std::min(10, 256 / ((regs + 3) / 4 * 4)); }

// 4 rows a block unless that drops the kernel to 1 wave a SIMD where 2 rows keep 2+ (measured: IQ3_S / Q4_K at
// K 17408, Q6_K at K 10240 run 1.3-1.5x slower at 4 rows; types that stay at 2+ waves, or drop to 1 either way, are faster at 4)
template <ggml_type T, int NC>
static int row_rnc_auto(int K) {
    const int cpt = (K / 256 * 8 + 255) / 256;
    int r4 = 0, r2 = 0;
    switch (cpt) {
        case 1: r4 = row_regs<T, NC, 4, 1>(); r2 = row_regs<T, NC, 2, 1>(); break;
        case 2: if constexpr (NC <= 4) { r4 = row_regs<T, NC, 4, 2>(); r2 = row_regs<T, NC, 2, 2>(); } break;
        case 3: if constexpr (NC <= 2) { r4 = row_regs<T, NC, 4, 3>(); r2 = row_regs<T, NC, 2, 3>(); } break;
        default: if constexpr (NC <= 2) { r4 = row_regs<T, NC, 4, 4>(); r2 = row_regs<T, NC, 2, 4>(); } break;
    }
    const int rnc = row_waves(r4) == 1 && row_waves(r2) >= 2 ? 2 : 4;
    static const bool log = getenv("G9_ROW_RNC_LOG") != nullptr;
    if (log) fprintf(stderr, "row rnc: type %d nc %d K %d cpt %d regs R4 %d R2 %d -> %d\n", (int) T, NC, K, cpt, r4, r2, rnc);
    return rnc;
}
static int row_r_override() { static const int r = getenv("G9_ROW_R") ? atoi(getenv("G9_ROW_R")) : 0; return r; }

template <ggml_type T, int NC>
bool mvk_row(const uint8_t * vx, const block_q8_1 * y, float * dst, int K, int N, size_t rb, int64_t ys, int64_t os,
                       hipStream_t s) {
    static_assert(RowOk<T>::ok, "no ROW kernel for this type");
    if constexpr (NC > 1) {   // fork: 2 rows for 2..4 columns; ruby: auto 2 / 4, G9_ROW_RNC=2/4 forces (ruby: 8 measured slower: the LDS grid fill shared by more rows)
        static const int rnc_env = getenv("G9_ROW_RNC") ? atoi(getenv("G9_ROW_RNC")) : 0;
        if constexpr (NC == 2) {   // (ruby) 8 rows a block at cpt 1 (one chunk a thread), as the 1-column table: --mtp 1
            // trace, Qwen UD: R4X / R4S / IQ4_XS / IQ2_XXS / Q2_K 7-22 % faster a call at N 5120-17408, slower at N 1024;
            // Q3_K / Q4_K / Q5_K slower, Q6_K even (those stay auto). G9_ROW_RNC=8: every type; G9_ROW_R8=0: off
            static const bool r8_off = getenv("G9_ROW_R8") && !strcmp(getenv("G9_ROW_R8"), "0");
            constexpr bool r8t = T == G9_R4X || T == G9_R4S || T == GGML_TYPE_IQ4_XS || T == GGML_TYPE_IQ2_XXS || T == GGML_TYPE_Q2_K;
            if ((K / 256 * 8 + 255) / 256 == 1 &&
                (rnc_env == 8 || (!rnc_env && !g_rnc_default && !r8_off && r8t && N >= 4096)))
                return row_launch1<T, NC, false, 8>(vx, nullptr, y, dst, K, N, rb, ys, os, s);
        }
        const int rnc = rnc_env && rnc_env != 8 ? rnc_env : g_rnc_default ? g_rnc_default : row_rnc_auto<T, NC>(K);
        if (rnc == 4) return row_launch1<T, NC, false, 4>(vx, nullptr, y, dst, K, N, rb, ys, os, s);
        return row_launch1<T, NC, false, 2>(vx, nullptr, y, dst, K, N, rb, ys, os, s);
    } else {
        const int r = row_r_override() ? row_r_override() : fk::pick_r(T, false, false, K, N);
        switch (r) {
            case 8: return row_launch1<T, 1, false, 8>(vx, nullptr, y, dst, K, N, rb, ys, os, s);
            case 4: return row_launch1<T, 1, false, 4>(vx, nullptr, y, dst, K, N, rb, ys, os, s);
            case 3: return row_launch1<T, 1, false, 3>(vx, nullptr, y, dst, K, N, rb, ys, os, s);
            case 1: return row_launch1<T, 1, false, 1>(vx, nullptr, y, dst, K, N, rb, ys, os, s);
            default: return row_launch1<T, 1, false, 2>(vx, nullptr, y, dst, K, N, rb, ys, os, s);
        }
    }
}

// the fork's fused gate + up + SWIGLU (one column): out = up . x * silu(gate . x)
template <ggml_type T>
bool mvk_row_glu(const uint8_t * vup, const uint8_t * vgate, const block_q8_1 * y, float * dst, int K, int N, size_t rb,
                           hipStream_t s) {
    static_assert(RowOk<T>::ok, "no ROW kernel for this type");
    constexpr int wide = fk::pick_r(T, true, false, 8192, 1 << 30);   // the type's rows a block; small or long shapes: 2
    if constexpr (wide != 2)
        if (fk::pick_r(T, true, false, K, N) == wide) return row_launch1<T, 1, true, wide>(vup, vgate, y, dst, K, N, rb, K / 32, N, s);
    return row_launch1<T, 1, true, 2>(vup, vgate, y, dst, K, N, rb, K / 32, N, s);
}

#define G9_INST_ROW(T, NC) \
    template bool mvk_row<T, NC>(const uint8_t *, const block_q8_1 *, float *, int, int, size_t, int64_t, int64_t, hipStream_t);
#define G9_INST_ROW_GLU(T) \
    template bool mvk_row_glu<T>(const uint8_t *, const uint8_t *, const block_q8_1 *, float *, int, int, size_t, hipStream_t);

} // namespace g9
