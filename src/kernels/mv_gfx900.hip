// Q8_0 (v4), BF16 (v4) and Q6_K lm-head matvecs of 1 to 24 columns for gfx900 (Vega 10 / MI25: no v_dot4), the weights read once.
//
// Q8_0: mv_fast.inc's kernel emulates v_dot4 a column at a time (SDWA products, 6 to 7 vector instructions and ~50 bytes of code
// for 4 weights), and 9 or more columns take several launches. Here the weight bytes are converted to fp32 once, and a column is one
// v_mac_f32 a weight (4 bytes of code) with the activation, unpacked to fp32 beforehand, in a scalar register: sums of 8
// products of two int8 values are integers below 2^24, exact in fp32. Scales and the order of the float sums are
// Fast<Q8_0>::block's and mv_fast_body's at 8 waves a row group, so the output is bit-identical to mv_q8's for every width.
// BF16: k_mv_f's fma chains, 8 waves a row group. Several matrices on the same input run in one launch (the attention layers' q,
// k, v and the QSA indexer's two projections: 5 launches, four of them of 2 to 4 row groups on a card of 64 units).
#include "mv_gfx900.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace g9 {

#define CAS __attribute__((address_space(4)))
#define GAS __attribute__((address_space(1)))
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x16 __attribute__((ext_vector_type(16)));

struct q81 { uint32_t ds; int8_t qs[32]; };   // q8_1: ds = half2 (d, d * sum q)
static_assert(sizeof(q81) == Q8_BYTES, "q8_1");

static __device__ __forceinline__ float h2f9(uint32_t h) { return (float) __builtin_bit_cast(_Float16, (uint16_t) h); }

constexpr int Q8W = 17;   // a superblock: 2 blocks of 34 bytes
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef float f32x16 __attribute__((ext_vector_type(16)));

// the activations, unpacked to fp32 for scalar loads, in the order a wave reads them: lines of 16 floats, for each block of 32
// weights one line of the columns' scales, then two lines a column
__global__ void __launch_bounds__(256) k_mv9_y(const q81 * __restrict__ y, int64_t ys, float * __restrict__ yl, int K, int nt) {
    const int n = K * nt, lpb = mv9_lpb(nt);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const int t = i / 32 % nt, b = i / 32 / nt, k = i % 32;
        const q81 * q = y + t * ys + b;
        float * const o = yl + (size_t) b * lpb * 16;
        o[mv9_v0(lpb) + 32 * t + k] = (float) q->qs[k];
        if (k == 0) o[t] = h2f9(q->ds & 0xFFFFu);
    }
}

// packed-FP16 activations for k_mv9_pk16 (G9_MV9_PK16=1, NT >= 6): lines of 16 dwords per 32-weight block:
// 1 line (nt <= 16) or 2 lines (nt > 16) of FP32 scales (dy * 128.0f), then 1 line per column of 16 half2 pairs
// in even/odd order: pair 2k = (q[4k], q[4k+2]) / 128, pair 2k+1 = (q[4k+1], q[4k+3]) / 128.
// Exact power-of-2 pre-scaling (1/128) keeps every product <= 127 and every 16-term FP16 lane sum <= 2032 (zero FP16 overflow).
static constexpr int mv9_pk16_lpb(int nt) { return (nt > 16 ? 2 : 1) + nt; }
static constexpr int mv9_pk16_v0(int nt) { return nt > 16 ? 32 : 16; }

__global__ void __launch_bounds__(256) k_mv9_y_h2(const q81 * __restrict__ y, int64_t ys, uint32_t * __restrict__ yl, int K, int nt) {
    const int nb = K / 32, n = nb * nt * 8, lpb = mv9_pk16_lpb(nt), v0 = mv9_pk16_v0(nt);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const int k = i & 7, t = (i >> 3) % nt, b = (i >> 3) / nt;
        const q81 * q = y + t * ys + b;
        uint32_t * const o = yl + (size_t) b * lpb * 16;
        const int8_t * const qs = q->qs + 4 * k;
        constexpr float inv128 = 1.0f / 128.0f;
        uint32_t * const dst = o + v0 + 16 * t + 2 * k;
        *(uint2 *) dst = make_uint2(
            __builtin_bit_cast(uint32_t, __floats2half2_rn((float) qs[0] * inv128, (float) qs[2] * inv128)),
            __builtin_bit_cast(uint32_t, __floats2half2_rn((float) qs[1] * inv128, (float) qs[3] * inv128)));
        if (k == 0) ((float *) o)[t] = h2f9(q->ds & 0xFFFFu) * 128.0f;
    }
}

// Scalar loads return in any order, so a wait for one is a wait for all that are out: take what was loaded before (the wait goes
// here), and only then issue the next load. p comes out of the asm, so the loads from it cannot move above the wait.
template <typename P, typename V> static __device__ __forceinline__ void sync_s(P & p, const V & v) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(p) : "s"(v));
#endif
}

// byte B of w as a signed value, float
template <int B> static __device__ __forceinline__ float sb2f(uint32_t w) {
#ifdef __HIP_DEVICE_COMPILE__
    float r;
    if constexpr (B == 0) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0" : "=v"(r) : "v"(w));
    if constexpr (B == 1) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1" : "=v"(r) : "v"(w));
    if constexpr (B == 2) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2" : "=v"(r) : "v"(w));
    if constexpr (B == 3) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3" : "=v"(r) : "v"(w));
    return r;
#else
    return 0.0f;
#endif
}
template <int B, int I = 0> static __device__ __forceinline__ void cvt32(const uint32_t * w, float (&f)[32]) {   // the 32 weights from byte B on
    if constexpr (I < 32) { f[I] = sb2f<(B + I) % 4>(w[(B + I) / 4]); cvt32<B, I + 1>(w, f); }
}

// Unpack 32 int8 Q8_0 weights (starting at byte B = 2 or 4 in w[0..8]) directly to 16 half2 pairs
// (even/odd: (w[4k], w[4k+2]) and (w[4k+1], w[4k+3])) using the exact FP16 0x6400 + 128 bias trick:
// (w_i8 ^ 0x80) | 0x6400 = 1152 + w_i8, then v_pk_add_f16(..., -1152 = 0xE480) = exact half(w_i8).
static __device__ __forceinline__ uint32_t mv9_pk_add16(uint32_t v, uint32_t bias) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_add_f16 %0, %0, %1" : "+v"(v) : "s"(bias));
#else
    (void) bias;
#endif
    return v;
}
template <int B>
static __device__ __forceinline__ void cvt32_h2(const uint32_t (&w)[9], uint32_t (&h)[16], uint32_t c64, uint32_t c80, uint32_t neg1152) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t u;
        if constexpr (B == 2) {
#ifdef __HIP_DEVICE_COMPILE__
            u = __builtin_amdgcn_alignbyte(w[k + 1], w[k], 2);
#else
            u = (w[k] >> 16) | (w[k + 1] << 16);
#endif
        } else {
            u = w[k + 1];
        }
        const uint32_t q4 = u ^ c80;
#ifdef __HIP_DEVICE_COMPILE__
        const uint32_t e = __builtin_amdgcn_perm(c64, q4, 0x04020400u);
        const uint32_t o = __builtin_amdgcn_perm(c64, q4, 0x04030401u);
#else
        const uint32_t e = (q4 & 0x00FF00FFu) | 0x64006400u;
        const uint32_t o = ((q4 >> 8) & 0x00FF00FFu) | 0x64006400u;
#endif
        h[2 * k]     = mv9_pk_add16(e, neg1152);
        h[2 * k + 1] = mv9_pk_add16(o, neg1152);
    }
}

// 16 packed FP16 dot pairs (32 weights) -> half2 accumulator (v_pk_mul_f16 + 15x v_pk_fma_f16, 2x ALU rate on gfx900)
static __device__ __forceinline__ uint32_t mv9_pk_dot0(const uint32_t (&w)[16], const u32x16 & y) {
    uint32_t h = 0u;
#ifdef __HIP_DEVICE_COMPILE__
#define G9_PK0 "v_pk_mul_f16 %0, %1, %9\n\tv_pk_fma_f16 %0, %2, %10, %0\n\tv_pk_fma_f16 %0, %3, %11, %0\n\tv_pk_fma_f16 %0, %4, %12, %0\n\t" \
               "v_pk_fma_f16 %0, %5, %13, %0\n\tv_pk_fma_f16 %0, %6, %14, %0\n\tv_pk_fma_f16 %0, %7, %15, %0\n\tv_pk_fma_f16 %0, %8, %16, %0"
#define G9_PK1 "v_pk_fma_f16 %0, %1, %9, %0\n\tv_pk_fma_f16 %0, %2, %10, %0\n\tv_pk_fma_f16 %0, %3, %11, %0\n\tv_pk_fma_f16 %0, %4, %12, %0\n\t" \
               "v_pk_fma_f16 %0, %5, %13, %0\n\tv_pk_fma_f16 %0, %6, %14, %0\n\tv_pk_fma_f16 %0, %7, %15, %0\n\tv_pk_fma_f16 %0, %8, %16, %0"
#define G9_PKI(o) "v"(w[o]), "v"(w[o + 1]), "v"(w[o + 2]), "v"(w[o + 3]), "v"(w[o + 4]), "v"(w[o + 5]), "v"(w[o + 6]), "v"(w[o + 7]), \
                  "s"(y[o]), "s"(y[o + 1]), "s"(y[o + 2]), "s"(y[o + 3]), "s"(y[o + 4]), "s"(y[o + 5]), "s"(y[o + 6]), "s"(y[o + 7])
    asm volatile(G9_PK0 : "=&v"(h) : G9_PKI(0));
    asm volatile(G9_PK1 : "+&v"(h) : G9_PKI(8));
#undef G9_PK0
#undef G9_PK1
#undef G9_PKI
#endif
    return h;
}

// s += d * sum_i f[i] * q[i] over 8 weights (f in vector, q in scalar registers): the sum of products is an integer below 2^24,
// exact in f32. One asm block: VOP2 only (40 bytes of code for 8 weights), and the compiler cannot mix columns (it spilled).
template <bool FIRST>
static __device__ __forceinline__ void grp8(const float * f, const f32x8 & q, float d, float & s) {
#ifdef __HIP_DEVICE_COMPILE__
    float m;
#define G9_M "v_mul_f32_e32 %0, %10, %2\n\tv_mac_f32_e32 %0, %11, %3\n\tv_mac_f32_e32 %0, %12, %4\n\tv_mac_f32_e32 %0, %13, %5\n\t" \
             "v_mac_f32_e32 %0, %14, %6\n\tv_mac_f32_e32 %0, %15, %7\n\tv_mac_f32_e32 %0, %16, %8\n\tv_mac_f32_e32 %0, %17, %9\n\t"
#define G9_I "v"(f[0]), "v"(f[1]), "v"(f[2]), "v"(f[3]), "v"(f[4]), "v"(f[5]), "v"(f[6]), "v"(f[7]), \
             "s"(q[0]), "s"(q[1]), "s"(q[2]), "s"(q[3]), "s"(q[4]), "s"(q[5]), "s"(q[6]), "s"(q[7]), "v"(d)
    if constexpr (FIRST) asm volatile(G9_M "v_mul_f32_e32 %1, %18, %0" : "=&v"(m), "=&v"(s) : G9_I);
    else                 asm volatile(G9_M "v_mul_f32_e32 %0, %18, %0\n\tv_add_f32_e32 %1, %1, %0" : "=&v"(m), "+&v"(s) : G9_I);
#undef G9_M
#undef G9_I
#endif
}
static __device__ __forceinline__ float vmul(float sy, float vw) {   // in place: volatile, so it stays with its column
    float r = 0.0f;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "s"(sy), "v"(vw));
#endif
    return r;
}
static __device__ __forceinline__ float vmulv(float a, float b) {
    float r = 0.0f;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
#endif
    return r;
}
static __device__ __forceinline__ void vadd(float & a, float b) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_add_f32_e32 %0, %0, %1" : "+v"(a) : "v"(b));
#endif
}

// 16 steps of k_mv_f's fma chain: a = fma(w[i], x[i], a) in the order i = 0 .. 15
static __device__ __forceinline__ void fma16(const float * w, const f32x16 & x, float & a) {
#ifdef __HIP_DEVICE_COMPILE__
#define G9_F "v_fma_f32 %0, %1, %9, %0\n\tv_fma_f32 %0, %2, %10, %0\n\tv_fma_f32 %0, %3, %11, %0\n\tv_fma_f32 %0, %4, %12, %0\n\t" \
             "v_fma_f32 %0, %5, %13, %0\n\tv_fma_f32 %0, %6, %14, %0\n\tv_fma_f32 %0, %7, %15, %0\n\tv_fma_f32 %0, %8, %16, %0"
#define G9_O(o) "v"(w[o]), "v"(w[o + 1]), "v"(w[o + 2]), "v"(w[o + 3]), "v"(w[o + 4]), "v"(w[o + 5]), "v"(w[o + 6]), "v"(w[o + 7]), \
                "s"(x[o]), "s"(x[o + 1]), "s"(x[o + 2]), "s"(x[o + 3]), "s"(x[o + 4]), "s"(x[o + 5]), "s"(x[o + 6]), "s"(x[o + 7])
    asm volatile(G9_F : "+&v"(a) : G9_O(0));
    asm volatile(G9_F : "+&v"(a) : G9_O(8));
#undef G9_F
#undef G9_O
#endif
}

__device__ int g_mv9_step;
__global__ void k_mv9_step(int ** out) { if (blockIdx.x == 0 && threadIdx.x == 0) *out = &g_mv9_step; }
int * mv9_step(hipStream_t s) {
    DevBuf b(8); int * p = nullptr;
    k_mv9_step<<<1, 1, 0, s>>>(b.as<int *>());
    G9_CK(hipStreamSynchronize(s)); G9_CK(hipMemcpy(&p, b.p, 8, hipMemcpyDeviceToHost));
    return p;
}

struct Mv9A {
    const uint8_t * W[MV9_JOBS]; float * out[MV9_JOBS]; int64_t os[MV9_JOBS];
    int N[MV9_JOBS], t0[MV9_JOBS], rg0[MV9_JOBS + 1];   // job i: row groups rg0[i] .. rg0[i + 1] - 1 of the launch
    int nq, nsb, nsbf;                                  // the first nq jobs are Q8_0
    size_t rgb, rgbf;
    const float * yl, * x; int64_t xs;
    int * flag; DInt seq;
};

// wave `wave` of 8: the superblocks wave, wave + 8, .. (2 blocks of 32 weights)
template <int NT>
static __device__ __forceinline__ void mv9_q8_acc(const uint8_t * base, const CAS float * yl, int nsb, int wave, int lane, float (&acc)[NT]) {
    constexpr int S = 8, LPB = mv9_lpb(NT), V0 = mv9_v0(LPB) / 8;
    u32x4 a0, a1, b0, b1; uint32_t b2;
    const uint8_t * sb = base + (size_t) wave * (Q8W * 256);
#define G9_LA(p) a0 = g9_nt_load((const GAS u32x4 *) (p) + lane); a1 = g9_nt_load((const GAS u32x4 *) ((p) + 1024) + lane)
#define G9_LB(p) b0 = g9_nt_load((const GAS u32x4 *) ((p) + 2048) + lane); b1 = g9_nt_load((const GAS u32x4 *) ((p) + 3072) + lane); \
                 b2 = g9_nt_load((const GAS uint32_t *) ((p) + 4096) + lane)
    G9_LA(sb); G9_LB(sb);
    const CAS f32x8 * q = (const CAS f32x8 *) yl + 4 * LPB * wave;
    f32x8 n0 = q[V0], n1 = q[V0 + 1], n2 = q[V0 + 2], n3 = q[V0 + 3]; float dn = *(const CAS float *) q;   // the next column's 32 activations, its scale
#pragma clang loop unroll(disable)
    for (int j = wave; j < nsb; j += S) {
        // past the last superblock the read ahead goes to the activations (in the cache already): no branch, the loop stays one
        // block and the scalar register tuples do not spill
        const uint8_t * sn = j + S < nsb ? base + (size_t) (j + S) * (Q8W * 256) : (const uint8_t *) yl;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            float f[32], dw;
            if (b == 0) {
                const uint32_t w[9] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, b0.x};
                cvt32<2>(w, f);
                dw = h2f9(w[0] & 0xFFFFu);
                G9_LA(sn);
            } else {
                const uint32_t w[9] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w, b2};
                cvt32<4>(w, f);
                dw = h2f9(w[0] >> 16);
                G9_LB(sn);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                sync_s(q, n3); sync_s(q, dn);
                const f32x8 y0 = n0, y1 = n1, y2 = n2, y3 = n3;
                const float d = vmul(dn, dw);
                // the next column's lines: this block's, the next block's, or the next superblock's (past the last one: the
                // buffer has the room)
                const int l = t + 1 < NT ? b * LPB : b == 0 ? LPB : 2 * LPB * S, u = t + 1 < NT ? t + 1 : 0;
                dn = ((const CAS float *) (q + 2 * l))[u];
                n0 = q[2 * l + V0 + 4 * u]; n1 = q[2 * l + V0 + 1 + 4 * u]; n2 = q[2 * l + V0 + 2 + 4 * u]; n3 = q[2 * l + V0 + 3 + 4 * u];
                float s;
                grp8<true>(f, y0, d, s); grp8<false>(f + 8, y1, d, s); grp8<false>(f + 16, y2, d, s); grp8<false>(f + 24, y3, d, s);
                vadd(acc[t], s);
            }
        }
        q += 4 * LPB * S;
    }
#undef G9_LA
#undef G9_LB
}

// Packed-FP16 Q8_0 accumulator for wide column counts (G9_MV9_PK16=1, NT = 6..24):
// 16x v_pk_fma_f16 per 32-weight block per column, flushed to FP32 acc[t] every block (zero FP16 drift across K).
// Peak VGPRs: 16 (w16) + 17 (superblock) + NT (acc) + ~8 <= 65 at NT=24 (0 spills at wpe=3).
template <int NT>
static __device__ __forceinline__ void mv9_q8_pk16_acc(const uint8_t * base, const CAS uint32_t * yl, int nsb, int wave, int lane, float (&acc)[NT]) {
    constexpr int S = 8, LPB = mv9_pk16_lpb(NT), V0L = mv9_pk16_v0(NT) / 16;
    u32x4 a0, a1, b0, b1; uint32_t b2;
    const uint8_t * sb = base + (size_t) wave * (Q8W * 256);
#define G9_LA(p) a0 = g9_nt_load((const GAS u32x4 *) (p) + lane); a1 = g9_nt_load((const GAS u32x4 *) ((p) + 1024) + lane)
#define G9_LB(p) b0 = g9_nt_load((const GAS u32x4 *) ((p) + 2048) + lane); b1 = g9_nt_load((const GAS u32x4 *) ((p) + 3072) + lane); \
                 b2 = g9_nt_load((const GAS uint32_t *) ((p) + 4096) + lane)
    G9_LA(sb); G9_LB(sb);
    const CAS u32x16 * q = (const CAS u32x16 *) yl + 2 * LPB * wave;
    u32x16 n = q[V0L];
    float dn = *(const CAS float *) q;
    uint32_t c64 = 0x64646464u, c80 = 0x80808080u, neg1152 = 0xE480E480u;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_mov_b32 %0, 0x64646464" : "=v"(c64));
    asm volatile("" : "+s"(c80), "+s"(neg1152));
#endif
#pragma clang loop unroll(disable)
    for (int j = wave; j < nsb; j += S) {
        const uint8_t * sn = j + S < nsb ? base + (size_t) (j + S) * (Q8W * 256) : (const uint8_t *) yl;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint32_t w16[16];
            float dw;
            if (b == 0) {
                const uint32_t w[9] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, b0.x};
                cvt32_h2<2>(w, w16, c64, c80, neg1152);
                dw = h2f9(w[0] & 0xFFFFu);
                G9_LA(sn);
            } else {
                const uint32_t w[9] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w, b2};
                cvt32_h2<4>(w, w16, c64, c80, neg1152);
                dw = h2f9(w[0] >> 16);
                G9_LB(sn);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                sync_s(q, n); sync_s(q, dn);
                const u32x16 y = n;
                const float d = vmul(dn, dw);
                const int l = t + 1 < NT ? b * LPB : b == 0 ? LPB : 2 * LPB * S, u = t + 1 < NT ? t + 1 : 0;
                dn = ((const CAS float *) (q + l))[u];
                n = q[l + V0L + u];
                const uint32_t h = mv9_pk_dot0(w16, y);
                const float2 f2 = __half22float2(__builtin_bit_cast(__half2, h));
                vadd(acc[t], vmulv(d, f2.x + f2.y));
            }
        }
        q += 2 * LPB * S;
    }
#undef G9_LA
#undef G9_LB
}

// BF16, superblocks of 64 weights (8 quads a lane)
template <int NT>
static __device__ __forceinline__ void mv9_bf_acc(const uint8_t * base, const CAS float * x, int64_t xs, int nsb, int wave, int lane, float (&acc)[NT]) {
    constexpr int S = 8;
    u32x4 w[8];
    const uint8_t * sb = base + (size_t) wave * 8192;
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = g9_nt_load((const GAS u32x4 *) (sb + i * 1024) + lane);
    const CAS float * q = x + 64 * wave;
    f32x16 n = *(const CAS f32x16 *) q;
#pragma clang loop unroll(disable)
    for (int j = wave; j < nsb; j += S) {
        const bool more = j + S < nsb;
        const uint8_t * sn = base + (size_t) (j + S) * 8192;
#pragma unroll
        for (int c = 0; c < 4; ++c) {   // 16 weights
            float f[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) { const uint32_t v = w[2 * c + i / 4][i % 4]; f[2 * i] = __uint_as_float(v << 16); f[2 * i + 1] = __uint_as_float(v & 0xFFFF0000u); }
            if (more) { w[2 * c] = g9_nt_load((const GAS u32x4 *) (sn + 2 * c * 1024) + lane); w[2 * c + 1] = g9_nt_load((const GAS u32x4 *) (sn + (2 * c + 1) * 1024) + lane); }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                sync_s(q, n);
                const f32x16 y = n;
                n = *(const CAS f32x16 *) (t + 1 < NT ? q + (t + 1) * xs + 16 * c : c < 3 ? q + 16 * (c + 1) : q + (more ? 64 * S : 0));
                fma16(f, y, acc[t]);
            }
        }
        q += 64 * S;
    }
}

// A row group's 8 partial sums (superblock j goes to partial j % 8, added in the order 0 .. 7) over PARTS (1, 2, 4 or 8) blocks of
// 8 / PARTS waves: the waves spread across PARTSx compute units while preserving exact 0..7 left-associative float summation order.
// Block p adds its partials onto the sum of block p - 1, which it waits for (flag = seq * 8 + p; fixed stride 8 keeps every launch's
// flag values disjoint across all PARTS values and k_lm9); lower p blocks are dispatched first and never wait for a later one.
static constexpr int mv9_wpe(int nt) { return nt <= 4 ? 4 : 3; }
template <int NT, int PARTS>
__global__ void __launch_bounds__(64 * (8 / PARTS)) __attribute__((amdgpu_waves_per_eu(mv9_wpe(NT)))) k_mv9(Mv9A A) {
    constexpr int SW = 8 / PARTS;
    __shared__ float red[NT][SW * 64];
    const int base = PARTS > 1 ? dint_base(g_mv9_step) : 0;   // first: beside the arguments
    const int lane = threadIdx.x % 64, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), wave = blockIdx.y * SW + wv;
    int i = 0;
#pragma unroll
    for (int z = 1; z < MV9_JOBS; ++z) i += (int) blockIdx.x >= A.rg0[z];
    const int rg = blockIdx.x - A.rg0[i];
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (i < A.nq) {
        if (wave < A.nsb) mv9_q8_acc<NT>(A.W[i] + (size_t) rg * A.rgb, (const CAS float *) A.yl, A.nsb, wave, lane, acc);
    } else if (wave < A.nsbf) mv9_bf_acc<NT>(A.W[i] + (size_t) rg * A.rgbf, (const CAS float *) A.x, A.xs, A.nsbf, wave, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) red[t][wv * 64 + lane] = acc[t];
    if constexpr (SW > 1) __syncthreads();
    if (wv == 0) {
        const int row = rg * 64 + lane, N = A.N[i], t0 = A.t0[i];
        float * const out = A.out[i];
        const int64_t os = A.os[i];
        int * const fl = A.flag + blockIdx.x * 16;
        const int sq = (int) ((PARTS > 1 ? (uint32_t) A.seq.get(base) : 0u) * 8u + blockIdx.y);
        if (PARTS > 1 && blockIdx.y > 0) {
            if (lane == 0)
                while (__hip_atomic_load(fl, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != sq) __builtin_amdgcn_s_sleep(1);
#ifdef __HIP_DEVICE_COMPILE__
            asm volatile("" ::: "memory");
#endif
        }
#pragma clang loop unroll(disable)
        for (int t = t0; t < NT; ++t) {
            float * const o = out + (t - t0) * os + row;
            float s = PARTS > 1 && blockIdx.y > 0 && row < N ? *o : 0.0f;
#pragma unroll
            for (int v = 0; v < SW; ++v) s += red[t][v * 64 + lane];
            if (row < N) *o = s;
        }
        if (PARTS > 1 && blockIdx.y + 1 < PARTS) {
            __threadfence();
            if (lane == 0) __hip_atomic_store(fl, sq + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// Double-rate packed-FP16 variant of k_mv9 for wide Q8_0 launches (G9_MV9_PK16=1, NT = 6..24).
// Same split-K PARTS reduction and flag protocol as k_mv9 (HIP graph safe via g_mv9_step).
template <int NT, int PARTS>
__global__ void __launch_bounds__(64 * (8 / PARTS)) __attribute__((amdgpu_waves_per_eu(mv9_wpe(NT)))) k_mv9_pk16(Mv9A A) {
    constexpr int SW = 8 / PARTS;
    __shared__ float red[NT][SW * 64];
    const int base = PARTS > 1 ? dint_base(g_mv9_step) : 0;
    const int lane = threadIdx.x % 64, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), wave = blockIdx.y * SW + wv;
    int i = 0;
#pragma unroll
    for (int z = 1; z < MV9_JOBS; ++z) i += (int) blockIdx.x >= A.rg0[z];
    const int rg = blockIdx.x - A.rg0[i];
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (i < A.nq) {
        if (wave < A.nsb) mv9_q8_pk16_acc<NT>(A.W[i] + (size_t) rg * A.rgb, (const CAS uint32_t *) A.yl, A.nsb, wave, lane, acc);
    } else if (wave < A.nsbf) mv9_bf_acc<NT>(A.W[i] + (size_t) rg * A.rgbf, (const CAS float *) A.x, A.xs, A.nsbf, wave, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) red[t][wv * 64 + lane] = acc[t];
    if constexpr (SW > 1) __syncthreads();
    if (wv == 0) {
        const int row = rg * 64 + lane, N = A.N[i], t0 = A.t0[i];
        float * const out = A.out[i];
        const int64_t os = A.os[i];
        int * const fl = A.flag + blockIdx.x * 16;
        const int sq = (int) ((PARTS > 1 ? (uint32_t) A.seq.get(base) : 0u) * 8u + blockIdx.y);
        if (PARTS > 1 && blockIdx.y > 0) {
            if (lane == 0)
                while (__hip_atomic_load(fl, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != sq) __builtin_amdgcn_s_sleep(1);
#ifdef __HIP_DEVICE_COMPILE__
            asm volatile("" ::: "memory");
#endif
        }
#pragma clang loop unroll(disable)
        for (int t = t0; t < NT; ++t) {
            float * const o = out + (t - t0) * os + row;
            float s = PARTS > 1 && blockIdx.y > 0 && row < N ? *o : 0.0f;
#pragma unroll
            for (int v = 0; v < SW; ++v) s += red[t][v * 64 + lane];
            if (row < N) *o = s;
        }
        if (PARTS > 1 && blockIdx.y + 1 < PARTS) {
            __threadfence();
            if (lane == 0) __hip_atomic_store(fl, sq + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ---- the Q6_K lm head, 1 to 24 columns, the weights read once ------------------------------------------------------------
// mv_row.inc's Q6_K kernel (one lane a 32-weight chunk of one row) takes at most 4 columns a launch: a 16-column check read
// the head 4 times. Here one lane is one row, so the activations are scalar, and a wave takes one of the 8 chunks of every
// 256-weight block. The numbers are the ROW kernel's bit for bit: a chunk's value is
//   da fa (float) sum (q - 32) y + db fb (float) sum (q - 32) y   (16 weights each, fa = d scale)
// and the 64 chunk values are added as its wave reduction adds lanes: i ^ 32, ^ 16, ^ 8 (blocks), ^ 4, ^ 2, ^ 1 (chunks of a
// block). A wave walks its 8 blocks in bit-reversed order, which makes the first three rounds a running pairwise sum.
// Products: v_pk_mad_i16, two a instruction. |q - 32| <= 32 and |y| <= 127, so 8 products a half fit 16 bits (32512).
//
// Layout (lossless, the size of the ROW rows; lm9_pack): per 64-row group, for each chunk class c: a 16-byte plane of the
// 8 blocks' scale pairs, then per block (bit-reversed order) the 16 nibble bytes (low: the a half, high: b) and 8 bytes of
// the 2 high bits (a word a half: weight 4 k + j at byte j, bits 2 k); last a 16-byte plane of the 8 blocks' d (fp16).
constexpr int LM_K = 2048, LM_BLK = 8, LM_CB = 1024 + LM_BLK * 1536, LM_RG = 8 * LM_CB + 1024;   // bytes of a class, a row group
static_assert(LM_RG == 64 * LM_BLK * 210, "lm9: the ROW size");
static constexpr int lm_br(int i) { return (i & 1) << 2 | (i & 2) | (i & 4) >> 2; }
// the activations: lines of 16 dwords in the order a wave reads them: class c, block i, then per 8 columns one line of
// (da, db) pairs and a line a column: the a half's 16 values, the b half's, int16 pairs (4 k + 0, + 2), (4 k + 1, + 3)
constexpr size_t LM9_LINE = 64;   // bytes
static constexpr int lm_lines(int nt) { return nt + (nt + 7) / 8; }

__global__ void __launch_bounds__(256) k_lm9_y(const q81 * __restrict__ y, int64_t ys, uint32_t * __restrict__ o, int nt) {
    const int lpc = lm_lines(nt), n = 64 * nt * 16;   // a thread a dword of a column line
    for (int x = blockIdx.x * 256 + threadIdx.x; x < n; x += gridDim.x * 256) {
        const int ci = x / (nt * 16), t = x / 16 % nt, w = x % 16;
        const int c = ci >> 3, i = ci & 7, bk = lm_br(i), half = w >> 3, k = (w & 7) >> 1, od = w & 1;
        const q81 * b = y + t * ys + 8 * bk + 4 * (c >> 2) + ((c & 3) >> 1) + 2 * half;
        const int off = 16 * (c & 1) + 4 * k + od;
        uint32_t * const ln = o + (size_t) (ci * lpc + t / 8 * 9) * 16;
        ln[(1 + t % 8) * 16 + w] = ((uint32_t) (int) b->qs[off] & 0xFFFFu) | (uint32_t) (int) b->qs[off + 2] << 16;
        if ((w & 7) == 0) ln[t % 8 * 2 + half] = __float_as_uint(h2f9(b->ds & 0xFFFFu));
    }
}

// (q & 15 | 2 high bits << 4) - 32 of weights 4 k + {0, 2} (e) and {1, 3} (o); qn: the nibbles in the low half of each byte,
// hk: the high bits moved to bits 4, 5 of each byte
static __device__ __forceinline__ void lm_dec(uint32_t qn, uint32_t hk, uint32_t & e, uint32_t & o, uint32_t m0f, uint32_t m3f, uint32_t c32) {
#ifdef __HIP_DEVICE_COMPILE__
    uint32_t x;
    asm("v_bfi_b32 %0, %3, %4, %5\n\tv_and_b32_e32 %1, %6, %0\n\tv_lshrrev_b32_e32 %0, 8, %0\n\tv_and_b32_e32 %2, %6, %0\n\t"
        "v_pk_sub_i16 %1, %1, %7\n\tv_pk_sub_i16 %2, %2, %7"
        : "=&v"(x), "=&v"(e), "=&v"(o) : "s"(m0f), "v"(qn), "v"(hk), "s"(m3f), "s"(c32));
#endif
}
// (float) sum w[i] . y[i] over 8 pairs
template <int I0>
static __device__ __forceinline__ float lm_dot(const uint32_t * w, const u32x16 & y) {
    float r = 0.0f;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_pk_mul_lo_u16 %0, %1, %9\n\tv_pk_mad_i16 %0, %2, %10, %0\n\tv_pk_mad_i16 %0, %3, %11, %0\n\tv_pk_mad_i16 %0, %4, %12, %0\n\t"
        "v_pk_mad_i16 %0, %5, %13, %0\n\tv_pk_mad_i16 %0, %6, %14, %0\n\tv_pk_mad_i16 %0, %7, %15, %0\n\tv_pk_mad_i16 %0, %8, %16, %0\n\t"
        "v_add_u32_sdwa %0, sext(%0), sext(%0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1\n\tv_cvt_f32_i32_e32 %0, %0"
        : "=&v"(r) : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]),
          "s"(y[I0]), "s"(y[I0 + 1]), "s"(y[I0 + 2]), "s"(y[I0 + 3]), "s"(y[I0 + 4]), "s"(y[I0 + 5]), "s"(y[I0 + 6]), "s"(y[I0 + 7]));
#endif
    return r;
}

#ifndef LM9_WPE
#define LM9_WPE 3
#endif
// PARTS 2: a row group over two blocks of 4 waves, block 0 the chunk classes 0, 4, 2, 6 (the sum a), block 1 the classes 1, 5, 3, 7
// (b, added onto a once block 0 has stored it: k_mv9's flags): 12 waves a compute unit instead of 8. The same sums in the same order
template <int NT, int PARTS>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(LM9_WPE))) k_lm9(const uint8_t * __restrict__ Wm, const uint32_t * __restrict__ yl,
        float * __restrict__ out, int64_t os, int * __restrict__ flag, DInt sq_) {   // sq_: the launch number, two flag values each
    constexpr int SW = 8 / PARTS;
    __shared__ float red[SW][NT][64];
    const int lane = threadIdx.x % 64, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 64),
              c = PARTS == 1 ? wv : (int) blockIdx.y + 4 * (wv & 1) + (wv & 2);
    const uint8_t * rg = Wm + (size_t) blockIdx.x * LM_RG, * cb = rg + (size_t) c * LM_CB;
    constexpr int LPC = lm_lines(NT);
    const CAS u32x16 * yp = (const CAS u32x16 *) yl + c * 8 * LPC;
    const u32x4 sc = g9_nt_load((const GAS u32x4 *) cb + lane);
    const u32x4 dd = g9_nt_load((const GAS u32x4 *) (rg + 8 * LM_CB) + lane);
    u32x4 q[2]; u32x2 h[2];
#define G9_LC(x, i) q[x] = g9_nt_load((const GAS u32x4 *) (cb + 1024 + (i) * 1536) + lane); h[x] = g9_nt_load((const GAS u32x2 *) (cb + 2048 + (i) * 1536) + lane)
    G9_LC(0, 0); G9_LC(1, 1);
    u32x16 yn = *yp++;
#define G9_POP(v) sync_s(yp, yn); const u32x16 v = yn; yn = *yp++
    uint32_t m0f = 0x0F0F0F0Fu, m3f = 0x003F003Fu, c32 = 0x00200020u;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(m0f), "+s"(m3f), "+s"(c32));
#endif
    float p[NT];
#pragma clang loop unroll(disable)
    for (int m = 0; m < 4; ++m) {   // the pairs of blocks (0, 4) (2, 6) (1, 5) (3, 7)
        float v[NT];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int i = 2 * m + x;
            uint32_t w[16];
            float fa, fb;
            {
                const u32x4 qq = q[x]; const u32x2 hh = h[x];
                const uint32_t s2 = (m & 1 ? (m & 2 ? sc.w : sc.y) : (m & 2 ? sc.z : sc.x)) >> (16 * x), d2 = (m & 1 ? (m & 2 ? dd.w : dd.y) : (m & 2 ? dd.z : dd.x)) >> (16 * x);
                const float d = h2f9(d2 & 0xFFFFu);
                fa = d * (float) (int) (int8_t) s2; fb = d * (float) (int) (int8_t) (s2 >> 8);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ha = k == 0 ? hh.x << 4 : k == 1 ? hh.x << 2 : k == 2 ? hh.x : hh.x >> 2;
                    const uint32_t hb = k == 0 ? hh.y << 4 : k == 1 ? hh.y << 2 : k == 2 ? hh.y : hh.y >> 2;
                    lm_dec(qq[k], ha, w[2 * k], w[2 * k + 1], m0f, m3f, c32);
                    lm_dec(qq[k] >> 4, hb, w[8 + 2 * k], w[9 + 2 * k], m0f, m3f, c32);
                }
            }
            if (m < 3) { G9_LC(x, i + 2); }
#pragma unroll
            for (int t0 = 0; t0 < NT; t0 += 8) {
                G9_POP(dy);
#pragma unroll
                for (int t = t0; t < NT && t < t0 + 8; ++t) {
                    G9_POP(yy);
                    const float ia = lm_dot<0>(w, yy), ib = lm_dot<8>(w + 8, yy);
                    const float pa = vmul(__uint_as_float(dy[2 * (t - t0)]), fa), pb = vmul(__uint_as_float(dy[2 * (t - t0) + 1]), fb);
                    float r = vmulv(pa, ia);
                    vadd(r, vmulv(pb, ib));
                    if (x == 0) v[t] = r; else vadd(v[t], r);
                }
            }
        }
        if (!(m & 1)) {
#pragma unroll
            for (int t = 0; t < NT; ++t) p[t] = v[t];
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) { const float a = p[t] + v[t]; red[wv][t][lane] = m == 1 ? a : red[wv][t][lane] + a; }
        }
    }
    __syncthreads();
    if constexpr (PARTS == 2) {
        const int row = blockIdx.x * 64 + lane, p = blockIdx.y;
        const int seq = (int) ((uint32_t) sq_.get(dint_base(g_mv9_step)) * 8u);
        int * const fl = flag + blockIdx.x * 16;
        if (p) {
            if (threadIdx.x == 0) while (__hip_atomic_load(fl, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != seq) __builtin_amdgcn_s_sleep(1);
            __syncthreads();
        }
        for (int t = wv; t < NT; t += 4) {
            const float h = (red[0][t][lane] + red[1][t][lane]) + (red[2][t][lane] + red[3][t][lane]);
            float * const o = out + t * os + row;
            *o = p ? 0.0f + (*o + h) : h;
        }
        if (!p) {
            __threadfence(); __syncthreads();
            if (threadIdx.x == 0) __hip_atomic_store(fl, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else if (c < 4) {   // a wave of the first half writes every 4th column
        const int row = blockIdx.x * 64 + lane;
        for (int t = c; t < NT; t += 4) {
            const float a = (red[0][t][lane] + red[4][t][lane]) + (red[2][t][lane] + red[6][t][lane]);
            const float b = (red[1][t][lane] + red[5][t][lane]) + (red[3][t][lane] + red[7][t][lane]);
            out[t * os + row] = 0.0f + (a + b);
        }
    }
#undef G9_LC
#undef G9_POP
}

void lm9_pack(const uint8_t * src, uint8_t * dst, int64_t n_rg) {   // src: 64 n_rg ROW rows of 8 Q6_K blocks
#pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < n_rg; ++g)
        for (int l = 0; l < 64; ++l) {
            const uint8_t * row = src + (size_t) (g * 64 + l) * LM_BLK * 210;
            uint8_t * rg = dst + (size_t) g * LM_RG;
            for (int i = 0; i < 8; ++i) {
                const uint8_t * b = row + lm_br(i) * 210;
                memcpy(rg + 8 * LM_CB + l * 16 + 2 * i, b + 208, 2);
                for (int c = 0; c < 8; ++c) {
                    const int n = c >> 2, sub = c & 3, sh = 2 * (sub >> 1);
                    uint8_t * cb = rg + (size_t) c * LM_CB;
                    cb[l * 16 + 2 * i] = b[192 + 8 * n + sub]; cb[l * 16 + 2 * i + 1] = b[192 + 8 * n + 4 + sub];
                    memcpy(cb + 1024 + i * 1536 + l * 16, b + 64 * n + 16 * sub, 16);
                    uint8_t hh[8] = {};
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t q = b[128 + 32 * n + 16 * (sub & 1) + j] >> sh;
                        hh[j & 3] |= (uint8_t) ((q & 3) << (2 * (j >> 2))); hh[4 + (j & 3)] |= (uint8_t) (((q >> 4) & 3) << (2 * (j >> 2)));
                    }
                    memcpy(cb + 2048 + i * 1536 + l * 8, hh, 8);
                }
            }
        }
}

bool lm9_ok(const DevMat & W) { return W.L.row && !W.L.r4 && W.L.type == GGML_TYPE_Q6_K && W.L.K == LM_K && W.L.n_mat == 1 && W.L.N % 64 == 0; }
void lm9(Mv9Buf & b, const uint8_t * W, int64_t n_rg, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s) {
    if (nt > 16) {
        const int n = (nt + 1) / 2;
        lm9(b, W, n_rg, y, ys, out, os, n, s);
        lm9(b, W, n_rg, (const q81 *) y + n * ys, ys, out + n * os, os, nt - n, s);
        return;
    }
    b.alloc();
    k_lm9_y<<<std::min(64, 4 * nt), 256, 0, s>>>((const q81 *) y, ys, b.yl.as<uint32_t>(), nt);
    static const int p2 = getenv("G9_LM9_P2") ? atoi(getenv("G9_LM9_P2")) : 9;   // from this many columns 2 blocks a row group
    const DInt seq = b.next();   // mv9's flags, its sequence numbers (never equal to an earlier launch's)
    switch (nt) {
#define C(T) case T: if (T < p2 || n_rg > 16384) k_lm9<T, 1><<<(unsigned) n_rg, 512, 0, s>>>(W, b.yl.as<uint32_t>(), out, os, nullptr, seq); \
                     else k_lm9<T, 2><<<dim3((unsigned) n_rg, 2), 256, 0, s>>>(W, b.yl.as<uint32_t>(), out, os, b.fl.as<int>(), seq); return;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16)
#undef C
        default: throw std::runtime_error("lm9: columns");
    }
}

void Mv9Buf::alloc() {
    if (yf.p) return;
    yf.alloc((size_t) (MV9_K / 32 + 16) * mv9_lpb(MV9_COLS) * 64);   // the stream reads up to 16 blocks past its end
    fl.alloc((size_t) 1 << 20); yl.alloc(64 * LM9_LINE * 18);
    G9_CK(hipMemset(fl.p, 0, fl.n));
}
// mv.hip adds a row's superblocks up in as many partial sums as a block has waves (its waves_for: fewer than 8 from 121 row groups
// of the whole matrix on, or by the tune table). k_mv9 has 8: any other number is another rounding order, so not here
static bool mv9_sums8(const V4Layout & L) {
    static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;
    const int tv = tune_get(TUNE_MV_S, L.type, L.Nf(), L.K);
    return tv > 0 ? tv >= 8 : (target + L.rgf() - 1) / L.rgf() >= 8;
}
static bool mv9_ok(const V4Layout & L) { return !L.row && !L.rem && L.nsb_full >= 8 && L.n_rg <= 4096 && mv9_sums8(L); }
bool mv9_ok_q8(const DevMat & W) { return W.L.type == GGML_TYPE_Q8_0 && W.L.K <= MV9_K && mv9_ok(W.L); }
bool mv9_ok_bf(const DevMat & W) { return W.L.type == GGML_TYPE_BF16 && mv9_ok(W.L); }

// Split-K factor for k_mv9 (1, 2, 4 or 8 blocks per row-group). Depends ONLY on (nq, rg, nsb), NEVER on nt,
// so decode() (nt=1) and forward_n()/verify_n() (nt=2..24) always take the identical reduction path (bit-identical).
// Env overrides for A/B testing: G9_MV9_PARTS=1|2|4|8 (all launches), G9_MV9_SMALL_P=1|2|4|8 (small/medium rg <= 32).
static int mv9_parts(int nq, int rg, int nsb) {
    static const int env = getenv("G9_MV9_PARTS") ? atoi(getenv("G9_MV9_PARTS")) : 0;
    if (env == 1 || env == 2 || env == 4 || env == 8) return env;
    if (!nq) return 1;
    static const int sm = getenv("G9_MV9_SMALL_P") ? atoi(getenv("G9_MV9_SMALL_P")) : 0;
    if (rg <= 32 && (sm == 1 || sm == 2 || sm == 4 || sm == 8)) return sm;
    // Small-N (rg <= 16, N <= 1024) with K >= 2048 (nsb >= 32): 4 blocks/RG (2 waves/block) boosts MI25 CU occupancy 4x.
    // Medium-N (rg <= 32, N <= 2048) with K >= 1024 (nsb >= 16): 2 blocks/RG (4 waves/block) fills up to 64 CUs.
    // Large-N (rg >= 64): 2 blocks/RG (4 waves/block) reaches 12 waves/CU (vs 8 waves/CU for 1 block of 8 waves).
    if (rg <= 16 && nsb >= 32) return 4;
    if (rg <= 32 && nsb >= 16) return 2;
    if (rg >= 64) return 2;
    return 1;
}

bool mv9_pk16_on(bool auto_on) {
    static const int env = [] {
        const char * e = getenv("G9_MV9_PK16");
        return (e && *e) ? (atoi(e) != 0 ? 1 : 0) : -1;
    }();
    return env < 0 ? auto_on : env != 0;
}

void mv9(Mv9Buf & b, const Mv9Job * q, int nq, const void * y, int64_t ys, const Mv9Job * f, int nf, const float * x, int64_t xs, int nt,
         hipStream_t s, int parts) {
    if (nq + nf < 1 || nq + nf > MV9_JOBS || nt < 1 || nt > MV9_COLS) throw std::runtime_error("mv9: jobs");
    b.alloc();
    Mv9A A{};
    int rg = 0, n = 0;
    auto add = [&](const Mv9Job & j) {
        A.W[n] = j.W->mat(0); A.out[n] = j.out; A.os[n] = j.os; A.N[n] = (int) j.W->L.N; A.t0[n] = j.t0; A.rg0[n++] = rg;
        rg += (int) j.W->L.n_rg;
    };
    for (int i = 0; i < nq; ++i) add(q[i]);
    for (int i = 0; i < nf; ++i) add(f[i]);
    for (int i = n; i <= MV9_JOBS; ++i) A.rg0[i] = rg;
    A.nq = nq; A.flag = b.fl.as<int>(); A.seq = b.next();
    const uint32_t pre = b.pre; b.pre = 0;   // good for one launch
    const bool use_pk16 = mv9_pk16_on(b.pk16_auto) && nq > 0 && nt >= 6;
    if (nq) {
        const V4Layout & L = q[0].W->L;
        const int K = (int) L.K;
        A.nsb = (int) L.nsb_full; A.rgb = L.rg_bytes; A.yl = b.yf.as<float>();
        if (use_pk16)
            k_mv9_y_h2<<<std::min(64, ((K / 32) * nt * 8 + 255) / 256), 256, 0, s>>>((const q81 *) y, ys, b.yf.as<uint32_t>(), K, nt);
        else if (!pre || pre != Mv9Buf::tag(y, K, nt) || ys != K / 32)
            k_mv9_y<<<std::min(64, (K * nt + 255) / 256), 256, 0, s>>>((const q81 *) y, ys, b.yf.as<float>(), K, nt);
    }
    if (nf) { const V4Layout & L = f[0].W->L; A.nsbf = (int) L.nsb_full; A.rgbf = L.rg_bytes; A.x = x; A.xs = xs; }
    if (!parts) parts = mv9_parts(nq, rg, A.nsb);
    else parts = parts >= 8 ? 8 : parts >= 4 ? 4 : parts >= 2 ? 2 : 1;
    const dim3 g(rg, parts);
    const int tpb = 64 * (8 / parts);
    if (use_pk16) {
        switch (nt) {
#define C(T) case T: \
            if (parts == 1) k_mv9_pk16<T, 1><<<g, tpb, 0, s>>>(A); \
            else if (parts == 2) k_mv9_pk16<T, 2><<<g, tpb, 0, s>>>(A); \
            else if (parts == 4) k_mv9_pk16<T, 4><<<g, tpb, 0, s>>>(A); \
            else k_mv9_pk16<T, 8><<<g, tpb, 0, s>>>(A); return;
            C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16) C(17) C(18) C(19) C(20) C(21) C(22) C(23) C(24)
#undef C
        }
    }
    switch (nt) {
#define C(T) case T: \
        if (parts == 1) k_mv9<T, 1><<<g, tpb, 0, s>>>(A); \
        else if (parts == 2) k_mv9<T, 2><<<g, tpb, 0, s>>>(A); \
        else if (parts == 4) k_mv9<T, 4><<<g, tpb, 0, s>>>(A); \
        else k_mv9<T, 8><<<g, tpb, 0, s>>>(A); return;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16) C(17) C(18) C(19) C(20) C(21) C(22) C(23) C(24)
#undef C
    }
}

// ---- packed fp16 K-quant matvecs (mv_gfx900.h: pk16) ---------------------------------------------------------------------
// After Muse Glimmer's k_gl_w4_f16 (gl_w4.hip), with Q5_K and Q6_K, and a row group's K spread over 1..PK_MAX_PARTS blocks of 4 waves.
// One lane is one row, a wave takes every (4 parts)th ggml block of 256 weights, the activations come in scalar registers as pairs
// of halves (x[4c + o], x[4c + o + 2]): the order the bytes of a weight dword fall into two packed halves.
// A block is 4 steps of 64 weights (2 sub-blocks of 32); a step's weights are asked for one step ahead.
constexpr int PK_S = 4, PK_REC = 16, PK_PART_RG = 192, PK_MAX_PARTS = 8;   // waves/block; dwords/record; max RGs & parts of a split launch
template <ggml_type T> struct PkT;
template <> struct PkT<GGML_TYPE_Q4_K> { static constexpr int W = 36, G = 1; };
template <> struct PkT<GGML_TYPE_Q5_K> { static constexpr int W = 44, G = 1; };
template <> struct PkT<GGML_TYPE_Q6_K> { static constexpr int W = 105, G = 2; };

struct PkJob { const uint8_t * W; float * out; int64_t os; int N; };
struct PkA { PkJob j[PK16_JOBS]; int rg0[PK16_JOBS + 1]; int nblk, nt, parts; size_t rgb; const uint32_t * y; int * fl; float * part; };

__global__ void __launch_bounds__(256) k_pk_y(const float * __restrict__ x, int64_t xs, uint32_t * __restrict__ y, int K, int nt, int ntl) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;   // 4 activations a thread
    if (i >= K / 4) return;
    uint32_t * const o = y + ((size_t) (i / 8) * ntl + t) * PK_REC + 2 * (i % 8);
    if (t < nt) {
        const float4 v = ((const float4 *) (x + t * xs))[i];
        *(uint2 *) o = make_uint2(__builtin_bit_cast(uint32_t, __floats2half2_rn(v.x, v.z)), __builtin_bit_cast(uint32_t, __floats2half2_rn(v.y, v.w)));
    } else *(uint2 *) o = make_uint2(0u, 0u);
}

// ROW -> v4: superblock words, bytes unchanged
__global__ void __launch_bounds__(256) k_pk_relayout(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, size_t row_bytes, size_t rg_bytes, int W, int nsb) {
    const int64_t row = (int64_t) blockIdx.x * 64 + (threadIdx.x & 63);
    const int Q = W / 4, ln = threadIdx.x & 63;
    for (int i = threadIdx.x >> 6; i < nsb * W; i += 4) {
        const int sb = i / W, w = i % W;
        const uint32_t v = ((const uint32_t *) (src + (size_t) row * row_bytes))[i];
        uint8_t * const b = dst + (size_t) blockIdx.x * rg_bytes + (size_t) sb * W * 256;
        *(uint32_t *) (w < 4 * Q ? b + (size_t) (w / 4) * 1024 + ln * 16 + (w % 4) * 4 : b + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256 + ln * 4) = v;
    }
}

// h += w[i] . y[i] over 16 pairs of halves
static __device__ __forceinline__ void pk_dot(const uint32_t (&w)[16], const u32x16 & y, uint32_t & h) {
#ifdef __HIP_DEVICE_COMPILE__
#define G9_P "v_pk_fma_f16 %0, %1, %9, %0\n\tv_pk_fma_f16 %0, %2, %10, %0\n\tv_pk_fma_f16 %0, %3, %11, %0\n\tv_pk_fma_f16 %0, %4, %12, %0\n\t" \
             "v_pk_fma_f16 %0, %5, %13, %0\n\tv_pk_fma_f16 %0, %6, %14, %0\n\tv_pk_fma_f16 %0, %7, %15, %0\n\tv_pk_fma_f16 %0, %8, %16, %0"
#define G9_PO(o) "v"(w[o]), "v"(w[o + 1]), "v"(w[o + 2]), "v"(w[o + 3]), "v"(w[o + 4]), "v"(w[o + 5]), "v"(w[o + 6]), "v"(w[o + 7]), \
                 "s"(y[o]), "s"(y[o + 1]), "s"(y[o + 2]), "s"(y[o + 3]), "s"(y[o + 4]), "s"(y[o + 5]), "s"(y[o + 6]), "s"(y[o + 7])
    asm volatile(G9_P : "+&v"(h) : G9_PO(0));
    asm volatile(G9_P : "+&v"(h) : G9_PO(8));
#undef G9_P
#undef G9_PO
#endif
}
// the two halves of v are 1024 + an integer below 64 (0x6400 | q): (v - bias) scale + add, the difference exact
static __device__ __forceinline__ uint32_t pk_wt(uint32_t v, uint32_t bias, uint32_t sc, uint32_t add) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_add_f16 %0, %0, %1\n\tv_pk_fma_f16 %0, %0, %2, %3" : "+v"(v) : "s"(bias), "v"(sc), "v"(add));
#endif
    return v;
}
static __device__ __forceinline__ uint32_t pk_wt0(uint32_t v, uint32_t bias, uint32_t sc) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_add_f16 %0, %0, %1\n\tv_pk_mul_f16 %0, %0, %2" : "+v"(v) : "s"(bias), "v"(sc));
#endif
    return v;
}
static __device__ __forceinline__ uint32_t pk_h2(float f) { return __builtin_bit_cast(uint32_t, __float2half2_rn(f)); }

// the registers of a step: hd the block's header, hi the high bits, lo the 8 dwords of low nibbles (and one more word, Q6_K's
// second block: it starts at half a dword, so its words are cut from two neighbours)
template <ggml_type T> struct PkR;
template <> struct PkR<GGML_TYPE_Q4_K> { u32x4 hd, lo[2]; };
template <> struct PkR<GGML_TYPE_Q5_K> { u32x4 hd, hi[2], lo[2]; };
template <> struct PkR<GGML_TYPE_Q6_K> { u32x4 hd, hi[2], lo[2]; uint32_t d, hc, lc; };

#define G9_LQ(q) g9_nt_load((const GAS u32x4 *) (sb + (q) * 1024 + loff))
#define G9_LD(q) g9_nt_load((const GAS uint32_t *) (sb + (q) * 1024 + loff))
// ask for step P of the block at sb: r's fields that change with P
template <ggml_type T, int B, int P> static __device__ __forceinline__ void pk_load(PkR<T> & r, const uint8_t * sb, uint32_t loff, uint32_t loff4) {
    if constexpr (T == GGML_TYPE_Q4_K) {
        if constexpr (P == 0) r.hd = G9_LQ(0);
        r.lo[0] = G9_LQ(1 + 2 * P); r.lo[1] = G9_LQ(2 + 2 * P);
    } else if constexpr (T == GGML_TYPE_Q5_K) {
        if constexpr (P == 0) { r.hd = G9_LQ(0); r.hi[0] = G9_LQ(1); r.hi[1] = G9_LQ(2); }
        r.lo[0] = G9_LQ(3 + 2 * P); r.lo[1] = G9_LQ(4 + 2 * P);
    } else if constexpr (B == 0) {
        if constexpr (P == 0) { r.hd = G9_LQ(12); r.d = G9_LD(13); }
        if constexpr (P % 2 == 0) { r.hi[0] = G9_LQ(8 + P); r.hi[1] = G9_LQ(9 + P); }
        r.lo[0] = G9_LQ(2 * P); r.lo[1] = G9_LQ(1 + 2 * P);
    } else {   // backwards: a window's last half dword is the first word of the window before it, which is here already
        if constexpr (P == 0) { r.hd = G9_LQ(25); r.d = g9_nt_load((const GAS uint32_t *) (sb + 26 * 1024 + loff4)); r.lc = G9_LD(21); }
        else r.lc = r.lo[0].x;
        if constexpr (P == 0) { r.hi[0] = G9_LQ(23); r.hi[1] = G9_LQ(24); }
        if constexpr (P == 2) { r.hc = r.hi[0].x; r.hi[0] = G9_LQ(21); r.hi[1] = G9_LQ(22); }
        r.lo[0] = G9_LQ(19 - 2 * P); r.lo[1] = G9_LQ(20 - 2 * P);
    }
}
#undef G9_LQ
#undef G9_LD
// the sub-block (of the block's 8, in the file's order) that step P's half U is
template <ggml_type T, int B, int P, int U> static constexpr int pk_sub() {
    if constexpr (T == GGML_TYPE_Q6_K) { const int p = B ? 3 - P : P; return 4 * (p >> 1) + (p & 1) + 2 * U; }
    else return 2 * P + U;
}
// a dword cut at half: the high half of a, the low half of b
static __device__ __forceinline__ uint32_t pk_cut(uint32_t a, uint32_t b) { return __builtin_amdgcn_alignbyte(b, a, 2); }

template <ggml_type T, int B, int P, int U> static __device__ __forceinline__ void pk_dec(const PkR<T> & r, uint32_t (&w)[16]) {
    constexpr int SUB = pk_sub<T, B, P, U>();
    const uint32_t lo[8] = {r.lo[0].x, r.lo[0].y, r.lo[0].z, r.lo[0].w, r.lo[1].x, r.lo[1].y, r.lo[1].z, r.lo[1].w};
    if constexpr (T != GGML_TYPE_Q6_K) {
        const float d = h2f9(r.hd.x & 0xFFFFu), dm = h2f9(r.hd.x >> 16);
        const uint32_t s0 = r.hd.y, s1 = r.hd.z, s2 = r.hd.w;   // scales[12]
        uint32_t sc, m;
        if constexpr (SUB < 4) { sc = s0 >> (8 * SUB) & 63u; m = s1 >> (8 * SUB) & 63u; }
        else {
            constexpr int s = 8 * (SUB - 4);
            sc = (s2 >> s & 15u) | (s0 >> (s + 6) & 3u) << 4; m = (s2 >> (s + 4) & 15u) | (s1 >> (s + 6) & 3u) << 4;
        }
        const uint32_t ds = pk_h2(d * (float) sc), nm = pk_h2(-(dm * (float) m));
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t v = lo[c] >> (4 * U) & 0x0F0F0F0Fu;
            if constexpr (T == GGML_TYPE_Q5_K) { const uint32_t h = r.hi[c >> 2][c & 3]; v |= (SUB <= 4 ? h << (4 - SUB) : h >> (SUB - 4)) & 0x10101010u; }
            w[2 * c]     = pk_wt((v & 0x00FF00FFu) | 0x64006400u, 0xE400E400u, ds, nm);
            w[2 * c + 1] = pk_wt((v >> 8 & 0x00FF00FFu) | 0x64006400u, 0xE400E400u, ds, nm);
        }
    } else {
        const float d = h2f9(B ? r.d >> 16 : r.d & 0xFFFFu);
        // scales[16] (int8): B 0 the 4 words of hd; B 1 from the second half of hd's first word on
        constexpr int by = 2 * SUB + (B ? 2 : 0), wi = by >> 2;
        const uint32_t sw = wi == 4 ? r.d : r.hd[wi & 3];
        const uint32_t sa = pk_h2(d * (float) (int) (int8_t) (sw >> (8 * (by & 3)))), sb = pk_h2(d * (float) (int) (int8_t) (sw >> (8 * (by & 3) + 8)));
        constexpr int hs = 2 * (SUB & 3);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t l = lo[c], h = r.hi[c >> 2][c & 3];
            if constexpr (B) { l = pk_cut(l, c < 7 ? lo[c + 1] : r.lc); h = pk_cut(h, c == 7 ? (P < 2 ? r.hd.x : r.hc) : r.hi[(c + 1) >> 2][(c + 1) & 3]); }
            const uint32_t v = (l >> (4 * U) & 0x0F0F0F0Fu) | ((hs <= 4 ? h << (4 - hs) : h >> (hs - 4)) & 0x30303030u);
            const uint32_t s = c < 4 ? sa : sb;
            w[2 * c]     = pk_wt0((v & 0x00FF00FFu) | 0x64006400u, 0xE420E420u, s);   // - 1024 - 32
            w[2 * c + 1] = pk_wt0((v >> 8 & 0x00FF00FFu) | 0x64006400u, 0xE420E420u, s);
        }
    }
}

template <ggml_type T, int NT, int B, int P, int U>
static __device__ __forceinline__ void pk_half(const PkR<T> & r, const CAS uint32_t * & q, u32x16 & n, int64_t qstep, uint32_t (&h)[NT]) {
    uint32_t w[16];
    pk_dec<T, B, P, U>(r, w);
    constexpr int SUB = pk_sub<T, B, P, U>(), NXT = U == 0 ? pk_sub<T, B, P, 1>() : pk_sub<T, B, (P + 1) & 3, 0>();
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        sync_s(q, n);
        const u32x16 y = n;
        n = *(const CAS u32x16 *) (t + 1 < NT ? q + (SUB * NT + t + 1) * PK_REC : q + (P == 3 && U == 1 ? qstep : 0) + NXT * NT * PK_REC);
        pk_dot(w, y, h[t]);
    }
}
// the registers of the next step over the current one's; what does not change with P stays
template <ggml_type T, int NT, int B, int P>
static __device__ __forceinline__ void pk_step(PkR<T> & r, const uint8_t * sb, const uint8_t * sn, uint32_t loff, uint32_t loff4,
                                               const CAS uint32_t * & q, u32x16 & n, int64_t qstep, uint32_t (&h)[NT]) {
    PkR<T> x = r;
    pk_load<T, B, (P + 1) & 3>(x, P == 3 ? sn : sb, loff, loff4);
    pk_half<T, NT, B, P, 0>(r, q, n, qstep, h);
    __builtin_amdgcn_sched_barrier(0);
    pk_half<T, NT, B, P, 1>(r, q, n, qstep, h);
    __builtin_amdgcn_sched_barrier(0);
    r = x;
}

template <ggml_type T, int NT, int B>
static __device__ __forceinline__ void pk_acc(const PkA & A, const uint8_t * base, int wave, int W_TOT, uint32_t lane, float (&acc)[NT]) {
    constexpr int G = PkT<T>::G, SBB = PkT<T>::W * 256;
    const uint32_t loff = lane << 4, loff4 = lane << 2;
    const int64_t qstep = (int64_t) W_TOT * 8 * NT * PK_REC;
    const CAS uint32_t * q = (const CAS uint32_t *) A.y + (int64_t) wave * 8 * NT * PK_REC;
    u32x16 n = *(const CAS u32x16 *) (q + pk_sub<T, B, 0, 0>() * NT * PK_REC);
    const uint8_t * sb = base + (int64_t) (wave / G) * SBB;
    PkR<T> r{};
    pk_load<T, B, 0>(r, sb, loff, loff4);
#pragma clang loop unroll(disable)
    for (int j = wave; j < A.nblk; j += W_TOT) {
        const uint8_t * const sn = j + W_TOT < A.nblk ? sb + (int64_t) (W_TOT / G) * SBB : sb;
        uint32_t h[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) h[t] = 0u;
        pk_step<T, NT, B, 0>(r, sb, sn, loff, loff4, q, n, qstep, h);
        pk_step<T, NT, B, 1>(r, sb, sn, loff, loff4, q, n, qstep, h);
        pk_step<T, NT, B, 2>(r, sb, sn, loff, loff4, q, n, qstep, h);
        pk_step<T, NT, B, 3>(r, sb, sn, loff, loff4, q, n, qstep, h);
#pragma unroll
        for (int t = 0; t < NT; ++t) { const float2 f = __half22float2(__builtin_bit_cast(__half2, h[t])); acc[t] += f.x + f.y; }
        sb = sn; q += qstep;
    }
}

// 64 VGPRs hold Q6_K's and Q5_K's registers for one column only (2 .. 4 spill there), 84 up to 8 columns
static constexpr int pk_wpe(int nt) { return nt <= 1 ? 4 : nt <= 8 ? 3 : 2; }
template <ggml_type T, int NT>
__global__ void __launch_bounds__(PK_S * 64) __attribute__((amdgpu_waves_per_eu(pk_wpe(NT)))) k_mv_pk16(PkA A) {
    __shared__ float red[NT][PK_S * 64];
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), pt = blockIdx.y, parts = A.parts;
    const int wave = pt * PK_S + wv, W_TOT = parts * PK_S;
    int i = 0;
#pragma unroll
    for (int z = 1; z < PK16_JOBS; ++z) i += (int) blockIdx.x >= A.rg0[z];
    i = __builtin_amdgcn_readfirstlane(i);
    const int rg = blockIdx.x - A.rg0[i];
    const uint8_t * const base = A.j[i].W + (size_t) rg * A.rgb;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (wave < A.nblk) {
        if (PkT<T>::G == 1 || !(wave & 1)) pk_acc<T, NT, 0>(A, base, wave, W_TOT, lane, acc);   // W_TOT is even: a wave stays with one of a pair's blocks
        else if constexpr (PkT<T>::G == 2) pk_acc<T, NT, 1>(A, base, wave, W_TOT, lane, acc);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[t][wv * 64 + lane] = acc[t];
    __syncthreads();
    if (wv) return;
    const int row = rg * 64 + lane;
    float * const out = A.j[i].out;
    const int64_t os = A.j[i].os;
    const bool in = row < A.j[i].N;
    float * const pb = A.part + (size_t) blockIdx.x * PK_MAX_PARTS * PK16_COLS * 64;
#pragma clang loop unroll(disable)
    for (int t = 0; t < A.nt; ++t) {
        const float s = (red[t][lane] + red[t][64 + lane]) + (red[t][128 + lane] + red[t][192 + lane]);
        if (parts > 1) __builtin_nontemporal_store(s, pb + (pt * PK16_COLS + t) * 64 + lane);
        else if (in) out[t * os + row] = s;
    }
    if (parts == 1) return;
    // the block that finishes last adds the parts, in their order: no block waits for another
    __threadfence();
    int old = 0;
    int * const fl = A.fl + blockIdx.x * 16;
    if (lane == 0) old = __hip_atomic_fetch_add(fl, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (__shfl(old, 0, 64) != parts - 1) return;
    if (lane == 0) __hip_atomic_store(fl, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (in)
#pragma clang loop unroll(disable)
        for (int t = 0; t < A.nt; ++t) {
            float s = __builtin_nontemporal_load(pb + t * 64 + lane);
            for (int p = 1; p < parts; ++p) s += __builtin_nontemporal_load(pb + (p * PK16_COLS + t) * 64 + lane);
            out[t * os + row] = s;
        }
}

bool pk16_on(bool mtp) {
    static const int v = getenv("G9_MV_PK16") ? atoi(getenv("G9_MV_PK16")) != 0 : -1;
    return v < 0 ? mtp : v != 0;
}
bool pk16_type(const DevMat & W) {
    const V4Layout & L = W.L;
    return (L.type == GGML_TYPE_Q4_K || L.type == GGML_TYPE_Q5_K || L.type == GGML_TYPE_Q6_K) && L.n_mat == 1 && !L.r4 && !L.r11 &&
           L.K % (L.type == GGML_TYPE_Q6_K ? 512 : 256) == 0 && L.K <= 32768 && L.N % 64 == 0;
}
bool pk16_ok(const DevMat & W) { return pk16_type(W) && !W.L.row && !W.L.rem; }

bool pk16_relayout(DevMat & W, DevBuf & tmp, hipStream_t s) {
    if (!pk16_type(W)) return false;
    if (!W.L.row) return pk16_ok(W);
    V4Layout L = v4_layout(W.L.type, W.L.K, W.L.N, 1);
    // Exact 1-to-1 per-row-group byte-range identity (64 * row_bytes == rg_bytes) lets us stream in <= 16 MiB chunks in place.
    if (L.rem || L.bytes != W.L.bytes || L.rg_bytes != (size_t) 64 * W.L.row_bytes) return false;
    L.cut = W.L.cut;
    const int64_t chunk_rgs = pk16_relayout_chunk_rgs(L.rg_bytes, L.n_rg);
    if (chunk_rgs <= 0) return false;
    const size_t need = (size_t) chunk_rgs * L.rg_bytes;
    if (tmp.n < need) { G9_CK(hipStreamSynchronize(s)); tmp.alloc(need); }
    for (int64_t rg0 = 0; rg0 < L.n_rg; rg0 += chunk_rgs) {
        const int64_t n = std::min(chunk_rgs, L.n_rg - rg0);
        const size_t off = (size_t) rg0 * L.rg_bytes;
        const size_t bytes = (size_t) n * L.rg_bytes;
        k_pk_relayout<<<(unsigned) n, 256, 0, s>>>(W.mat(0) + off, tmp.as<uint8_t>(), W.L.row_bytes, L.rg_bytes, L.W, (int) L.nsb_full);
        G9_CK(hipMemcpyAsync((void *) (W.d + off), tmp.p, bytes, hipMemcpyDeviceToDevice, s));
    }
    G9_CK(hipStreamSynchronize(s));
    W.L = L;
    return true;
}

// how many blocks share a row group's K. By the matrix alone (its order of a sum must not depend on the launch or nt)
static int pk_parts(const V4Layout & L) {
    static const int env = getenv("G9_MV_PK16_P") ? atoi(getenv("G9_MV_PK16_P")) : 0;
    if (L.n_rg > PK_PART_RG) return 1;
    const int nblk = (int) (L.K / 256);
    const int maxp = std::min(PK_MAX_PARTS, std::max(1, nblk / PK_S));
    if (env > 0) return std::min(env, maxp);
    // Small-N (n_rg <= 16, N <= 1024): up to 8 blocks/RG to fill MI25's 64 CUs; for K=5120/6144 (nblk=20/24) pick exact 5/6 (1 blk/wave).
    // Medium-N (n_rg <= 32, N <= 2048): exact 5/6 for nblk=20..24 (eliminates 2:1 wave imbalance), else 4.
    int want = L.n_rg <= 16 ? 8 : L.n_rg <= 32 ? (nblk >= 20 && nblk <= 24 ? nblk / PK_S : 4) : L.n_rg <= 48 ? 4 : L.n_rg <= 128 ? 2 : 1;
    if (L.n_rg <= 16 && nblk > 16 && nblk < 32) want = nblk / PK_S;
    return std::min(want, maxp);
}

template <ggml_type T> static void pk_launch(const PkA & A, int ntl, hipStream_t s) {
    const dim3 g((unsigned) A.rg0[PK16_JOBS], (unsigned) A.parts);
    switch (ntl) {
#define C(N) case N: k_mv_pk16<T, N><<<g, PK_S * 64, 0, s>>>(A); return;
        C(1) C(2) C(3) C(4) C(5) C(6) C(8) C(12) C(16)
#undef C
        default: throw std::runtime_error("pk16: columns");
    }
}

// scratch of a stream: the packed activations, the parts of a split launch and their counters. A column of K = 32768 at most, so
// nothing is allocated after a stream's first launch
struct Pk16Buf { DevBuf y, part, fl; int dev = -1; };
static std::mutex g_pk_mu;
static std::map<hipStream_t, Pk16Buf> g_pk_buf;
static Pk16Buf & pk_buf(hipStream_t s) {
    int dev = 0;
    G9_CK(hipGetDevice(&dev));
    std::lock_guard<std::mutex> lk(g_pk_mu);
    Pk16Buf & b = g_pk_buf[s];
    if (b.dev != dev) {
        b.y.alloc((size_t) (32768 / 32 + PK_MAX_PARTS * PK_S * 8) * PK16_COLS * PK_REC * 4);   // the read ahead goes a step of W_TOT blocks past the end
        b.part.alloc((size_t) PK_PART_RG * PK_MAX_PARTS * PK16_COLS * 64 * 4);
        b.fl.alloc((size_t) PK_PART_RG * 64);
        G9_CK(hipMemsetAsync(b.fl.p, 0, b.fl.n, s));
        b.dev = dev;
    }
    return b;
}
void pk16_drop(hipStream_t s) {
    std::lock_guard<std::mutex> lk(g_pk_mu);
    g_pk_buf.erase(s);
}

void pk16_mv(const Pk16Job * job, int n, const float * x, int64_t xs, int nt, hipStream_t s) {
    if (n < 1 || n > PK16_JOBS || nt < 1) throw std::runtime_error("pk16: jobs");
    const int64_t K = job[0].W->L.K;
    for (int i = 0; i < n; ++i) if (job[i].W->L.K != K || !pk16_ok(*job[i].W)) throw std::runtime_error("pk16: matrix");
    Pk16Buf & b = pk_buf(s);
    const int nl = (nt + PK16_COLS - 1) / PK16_COLS;
    for (int l = 0, c0 = 0; l < nl; ++l) {
        const int cw = (nt - c0) / (nl - l), ntl = cw <= 6 ? cw : cw <= 8 ? 8 : cw <= 12 ? 12 : 16;
        k_pk_y<<<dim3((unsigned) ((K / 4 + 255) / 256), ntl), 256, 0, s>>>(x + (size_t) c0 * xs, xs, b.y.as<uint32_t>(), (int) K, cw, ntl);
        bool done[PK16_JOBS] = {};
        for (int i = 0; i < n; ++i) {   // a launch: the matrices of one type and one split
            if (done[i]) continue;
            const V4Layout & L = job[i].W->L;
            PkA A{};
            A.parts = pk_parts(L); A.nblk = (int) (K / 256); A.nt = cw; A.rgb = L.rg_bytes; A.y = b.y.as<uint32_t>(); A.fl = b.fl.as<int>(); A.part = b.part.as<float>();
            int m = 0, rg = 0;
            for (int k = i; k < n; ++k) {
                const V4Layout & Lk = job[k].W->L;
                if (done[k] || Lk.type != L.type || pk_parts(Lk) != A.parts || (A.parts > 1 && rg + Lk.n_rg > PK_PART_RG)) continue;
                A.j[m] = PkJob{job[k].W->mat(0), job[k].out + (size_t) c0 * job[k].os, job[k].os, (int) Lk.N};
                A.rg0[m++] = rg; rg += (int) Lk.n_rg; done[k] = true;
            }
            for (int k = m; k <= PK16_JOBS; ++k) A.rg0[k] = rg;
            if (L.type == GGML_TYPE_Q6_K) pk_launch<GGML_TYPE_Q6_K>(A, ntl, s);
            else if (L.type == GGML_TYPE_Q5_K) pk_launch<GGML_TYPE_Q5_K>(A, ntl, s);
            else pk_launch<GGML_TYPE_Q4_K>(A, ntl, s);
        }
        c0 += cw;
    }
}

} // namespace g9
