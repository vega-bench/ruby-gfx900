// Internals shared by the prefill GEMM translation units (gemm.hip, gemm_f16_fused.hip, gemm_skinny.hip,
// gemm_mmqk_pk.hip, gemm_i8.hip). Not a public header: callers include gemm.h.
//
// Each kernel family lives in its own .hip translation unit so Clang/HIP builds them in parallel across CPU cores
// (as mv/*.hip does for mv.hip). Every __global__ kernel is instantiated in exactly one TU.
#pragma once
#include "common.cuh"
#include "gemm.h"
#include <hip/hip_fp16.h>
#include "device.h"
#include "g9_dot.h"
#include "mv.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace g9 {

// ---- code objects
// HIP loads a unit's code object at its first launch on a card. Pre-load all gemm units together on the first call on
// each device (as mv_units_load does for mv/*.hip) so multi-GPU row-split never stalls on lazy code-object loading.
void gemm_unit_add(const void * kernel);
void gemm_units_load();
static __global__ void k_gemm_unit() {}
static const bool g_gemm_unit_added = (gemm_unit_add((const void *) k_gemm_unit), true);

#define G9_GAS __attribute__((address_space(1)))
typedef uint32_t g9_u2 __attribute__((ext_vector_type(2)));
typedef uint32_t g9_u4 __attribute__((ext_vector_type(4)));
typedef float g9_f4 __attribute__((ext_vector_type(4)));
typedef _Float16 g9_h4 __attribute__((ext_vector_type(4)));

struct DqP {
    int64_t N, K;
    size_t row_bytes;      // ROW / R4: bytes a row
    int layout;            // 0 ROW, 1 v4, 2 R4
    int r4;                // R4 kind (row4_layout)
    int W;                 // v4: dwords a full superblock
    int64_t nsb_full;
    size_t rg_bytes;
    int blck, bs;          // ggml block: elements, bytes
    int64_t ldo;           // trans: fp16 values between k rows of out
};

struct SplitOut { float * y[4]; int64_t c0[5]; int n; };   // output j: columns c0[j] .. c0[j + 1] - 1 (ld = its width)
struct Q8Src { const uint8_t * base[4]; size_t rg_bytes[4]; int64_t c0[5]; int n; };

template <class Bytes>
static __device__ __forceinline__ uint32_t ld16(Bytes p) { return (uint32_t) p[0] | (uint32_t) p[1] << 8; }
template <class Bytes>
static __device__ __forceinline__ uint32_t ld32(Bytes p) { return ld16(p) | ld16(p + 2) << 16; }
template <class Bytes>
static __device__ __forceinline__ float ldh(Bytes p) { __half_raw h; h.x = (uint16_t) ld16(p); return __half2float(__half(h)); }

// byte offset of (row, superblock sb, word w) in a v4 matrix (repack.h v4_word_offset)
static __device__ __forceinline__ size_t v4_off(const DqP & p, int64_t row, int64_t sb, int w) {
    const int64_t rg = row / 64, lane = row % 64;
    const size_t base = (size_t) rg * p.rg_bytes + (size_t) sb * p.W * 256;
    if (sb >= p.nsb_full) return base + (size_t) w * 256 + lane * 4;
    const int Q = p.W / 4;
    if (w < 4 * Q) return base + (size_t) (w / 4) * 1024 + lane * 16 + (w % 4) * 4;
    return base + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256 + lane * 4;
}
// the dword holding byte `byte` of row `row` (GGUF row order) in a v4 matrix
static __device__ __forceinline__ uint32_t v4_word(const uint8_t * mat, const DqP & p, int64_t row, int64_t byte) {
    const int64_t w = byte / 4;
    return *(const uint32_t *) (mat + v4_off(p, row, w / p.W, (int) (w % p.W)));
}

template <ggml_type T> struct DQ;
#define G9_DQ(T, QK, BS) template <> struct DQ<T> { static constexpr int qk = QK, bs = BS; \
    static __device__ __forceinline__ void run(const uint8_t * b, int s, float * y); }; \
    __device__ __forceinline__ void DQ<T>::run(const uint8_t * b, int s, float * y)

// These decoders also accept a v4 byte reader so the fused path only
// loads fields used by its sub-block, without a thread-local block copy.
#define G9_DQ_BYTES(T, QK, BS) template <> struct DQ<T> { static constexpr int qk = QK, bs = BS; \
    template <class Bytes, class Values> static __device__ __forceinline__ void run(Bytes b, int s, Values y); }; \
    template <class Bytes, class Values> __device__ __forceinline__ void DQ<T>::run(Bytes b, int s, Values y)

G9_DQ_BYTES(GGML_TYPE_Q8_0, 32, 34) {
    const float d = ldh(b);
#pragma unroll
    for (int j = 0; j < 32; ++j) y[j] = (float) (int8_t) b[2 + j] * d;
}
G9_DQ(GGML_TYPE_Q4_0, 32, 18) {
    const float d = ldh(b);
    for (int j = 0; j < 16; ++j) { y[j] = ((int) (b[2 + j] & 0xF) - 8) * d; y[j + 16] = ((int) (b[2 + j] >> 4) - 8) * d; }
}
G9_DQ(GGML_TYPE_Q4_1, 32, 20) {
    const float d = ldh(b), m = ldh(b + 2);
    for (int j = 0; j < 16; ++j) { y[j] = (b[4 + j] & 0xF) * d + m; y[j + 16] = (b[4 + j] >> 4) * d + m; }
}
G9_DQ(GGML_TYPE_Q5_0, 32, 22) {
    const float d = ldh(b); const uint32_t qh = ld32(b + 2);
    for (int j = 0; j < 16; ++j) {
        const int x0 = ((b[6 + j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16, x1 = ((b[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
        y[j] = x0 * d; y[j + 16] = x1 * d;
    }
}
G9_DQ(GGML_TYPE_Q5_1, 32, 24) {
    const float d = ldh(b), m = ldh(b + 2); const uint32_t qh = ld32(b + 4);
    for (int j = 0; j < 16; ++j) {
        const int x0 = (b[8 + j] & 0xF) | (((qh >> j) << 4) & 0x10), x1 = (b[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10);
        y[j] = x0 * d + m; y[j + 16] = x1 * d + m;
    }
}
G9_DQ(GGML_TYPE_IQ4_NL, 32, 18) {
    const float d = ldh(b);
    for (int j = 0; j < 16; ++j) { y[j] = d * kvalues_iq4nl[b[2 + j] & 0xF]; y[j + 16] = d * kvalues_iq4nl[b[2 + j] >> 4]; }
}
G9_DQ_BYTES(GGML_TYPE_IQ4_XS, 256, 136) {
    const float d = ldh(b);
    const int ls = ((b[4 + s / 2] >> 4 * (s % 2)) & 0xF) | (((ld16(b + 2) >> 2 * s) & 3) << 4);
    const float dl = d * (ls - 32);
    const auto q = b + 8 + 16 * s;
#pragma unroll
    for (int j = 0; j < 16; ++j) { y[j] = dl * kvalues_iq4nl[q[j] & 0xF]; y[j + 16] = dl * kvalues_iq4nl[q[j] >> 4]; }
}
// Q2_0 (ggml-common.h QK2_0 = 64): one fp16 scale, then 16 packed bytes - 64 two-bit codes, 18 B a block and two
// 32-value sub-blocks. Codes 00, 01, 10, 11 give -d, 0, +d, +2d (ggml-quants.c dequantize_row_q2_0).
G9_DQ(GGML_TYPE_Q2_0, 64, 18) {
    const float d = ldh(b);
    const uint8_t * q = b + 2 + 8 * s;
    for (int j = 0; j < 32; ++j) y[j] = (float) ((int) ((q[j >> 2] >> (2 * (j & 3))) & 3) - 1) * d;
}
G9_DQ(GGML_TYPE_Q2_K, 256, 84) {
    const float d = ldh(b + 80), mn = ldh(b + 82);
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    for (int h = 0; h < 2; ++h) {
        const uint8_t sc = b[8 * n + 2 * j4 + h];
        const float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
        const uint8_t * q = b + 16 + 32 * n + 16 * h;
        for (int l = 0; l < 16; ++l) y[16 * h + l] = dl * ((int8_t) ((q[l] >> sh) & 3)) - ml;
    }
}
G9_DQ(GGML_TYPE_Q3_K, 256, 110) {
    const float dall = ldh(b + 108);
    uint32_t aux[4];
    aux[0] = ld32(b + 96); aux[1] = ld32(b + 100); const uint32_t tmp = ld32(b + 104);
    const uint32_t km1 = 0x03030303, km2 = 0x0f0f0f0f;
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    const int8_t * sc = (const int8_t *) aux;
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    const uint8_t m = (uint8_t) (1u << (4 * n + j4));
    for (int h = 0; h < 2; ++h) {
        const float dl = dall * (sc[8 * n + 2 * j4 + h] - 32);
        const uint8_t * q = b + 32 + 32 * n + 16 * h, * hm = b + 16 * h;
        for (int l = 0; l < 16; ++l) y[16 * h + l] = dl * ((int8_t) ((q[l] >> sh) & 3) - ((hm[l] & m) ? 0 : 4));
    }
}
template <class Bytes>
static __device__ __forceinline__ void scale_min_k4(int j, Bytes q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
G9_DQ_BYTES(GGML_TYPE_Q4_K, 256, 144) {
    const float d = ldh(b), mn = ldh(b + 2);
    int sc, m; scale_min_k4(s, b + 4, sc, m);
    const float d1 = d * sc, m1 = mn * m;
    const auto q = b + 16 + 32 * (s / 2);
#pragma unroll
    for (int l = 0; l < 32; ++l) y[l] = d1 * ((s & 1) ? q[l] >> 4 : q[l] & 0xF) - m1;
}
G9_DQ(GGML_TYPE_Q5_K, 256, 176) {
    const float d = ldh(b), mn = ldh(b + 2);
    int sc, m; scale_min_k4(s, b + 4, sc, m);
    const float d1 = d * sc, m1 = mn * m;
    const uint8_t * q = b + 48 + 32 * (s / 2), * qh = b + 16;
    for (int l = 0; l < 32; ++l) y[l] = d1 * (((s & 1) ? q[l] >> 4 : q[l] & 0xF) + ((qh[l] >> s) & 1 ? 16 : 0)) - m1;
}
G9_DQ_BYTES(GGML_TYPE_Q6_K, 256, 210) {
    const float d = ldh(b + 208);
    const int n = s / 4, k = s % 4;
    const auto ql = b + 64 * n + (k & 1) * 32, qh = b + 128 + 32 * n;
    const auto sc = b + 192 + 8 * n;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int nib = k >= 2 ? ql[l] >> 4 : ql[l] & 0xF;
        const int q = (int8_t) ((nib | (((qh[l] >> (2 * k)) & 3) << 4))) - 32;
        y[l] = d * (int8_t) sc[l / 16 + 2 * k] * q;
    }
}
G9_DQ_BYTES(GGML_TYPE_IQ2_XXS, 256, 66) {
    const float d = ldh(b);
    const uint32_t a0 = ld32(b + 2 + 8 * s), a1 = ld32(b + 6 + 8 * s);
    const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2xxs_grid + ((a0 >> 8 * l) & 255));
        const uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
#pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ_BYTES(GGML_TYPE_IQ2_XS, 256, 74) {
    const float d = ldh(b);
    const float db[2] = {d * (0.5f + (b[66 + s] & 0xF)) * 0.25f, d * (0.5f + (b[66 + s] >> 4)) * 0.25f};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t q = ld16(b + 2 + 2 * (4 * s + l));
        const uint8_t * grid = (const uint8_t *) (iq2xs_grid + (q & 511));
        const uint8_t signs = ksigns_iq2xs[q >> 9];
#pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ_BYTES(GGML_TYPE_IQ2_S, 256, 82) {
    const float d = ldh(b);
    const float db[2] = {d * (0.5f + (b[74 + s] & 0xF)) * 0.25f, d * (0.5f + (b[74 + s] >> 4)) * 0.25f};
    const auto qs = b + 2 + 4 * s, sg = b + 34 + 4 * s;
    const uint32_t qh = b[66 + s];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));
#pragma unroll
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db[l / 2] * grid[j] * (sg[l] & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ_BYTES(GGML_TYPE_IQ3_XXS, 256, 98) {
    const float d = ldh(b);
    const auto qs = b + 2 + 8 * s;
    const uint32_t a = ld32(b + 66 + 4 * s);
    const float db = d * (0.5f + (a >> 28)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = ksigns_iq2xs[(a >> 7 * l) & 127];
        const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + qs[2 * l]), * g2 = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[8 * l + j] = db * g1[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y[8 * l + j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
    }
}
G9_DQ(GGML_TYPE_IQ3_S, 256, 110) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s, * sg = b + 74 + 4 * s;
    const uint32_t qh = b[66 + s];
    const float db = d * (1 + 2 * ((b[106 + s / 2] >> 4 * (s & 1)) & 0xF));
    for (int l = 0; l < 4; ++l) {
        const uint8_t * g1 = (const uint8_t *) (iq3s_grid + (qs[2 * l] | ((qh << (8 - 2 * l)) & 256)));
        const uint8_t * g2 = (const uint8_t *) (iq3s_grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
            y[8 * l + j] = db * g1[j] * (sg[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y[8 * l + j + 4] = db * g2[j] * (sg[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
    }
}

// iq1s_grid value j (-1, 0, 1) from the GPU table (nibbles: values 0-3 low, 4-7 high; stored + 1)
static __device__ __forceinline__ int g1(uint32_t g, int j) { return (int) ((g >> (j < 4 ? 8 * j : 8 * (j - 4) + 4)) & 0xF) - 1; }
G9_DQ(GGML_TYPE_IQ1_S, 256, 50) {
    const float d = ldh(b);
    const uint32_t qh = ld16(b + 34 + 2 * s);
    const float dl = d * (2 * ((qh >> 12) & 7) + 1), delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[b[2 + 4 * s + l] | (((qh >> 3 * l) & 7) << 8)];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = dl * (g1(g, j) + delta);
    }
}
G9_DQ(GGML_TYPE_IQ1_M, 256, 56) {
    uint32_t sc[4];
    for (int k = 0; k < 4; ++k) sc[k] = ld16(b + 48 + 2 * k);
    __half_raw hr; hr.x = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = __half2float(__half(hr));
    const float dl1 = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 0)) & 7) + 1), dl2 = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 3)) & 7) + 1);
    const uint8_t * qs = b + 4 * s, * qh = b + 32 + 2 * s;
    const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    const float dlt[4] = {qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA,
                          qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA};
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[idx[l]];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = (l < 2 ? dl1 : dl2) * (g1(g, j) + dlt[l]);
    }
}
#undef G9_DQ
#undef G9_DQ_BYTES

// R4 super-block (repack.h): d, 2 zero bytes, scales, then 16 code bytes a sub-block.
static __device__ __forceinline__ float r4_value(int kind, float d, int scale, int code) {
    const float db = kind == 1 ? d * (0.5f + (float) scale) * 0.5f :
                     kind == 2 ? d * (float) (1 + 2 * scale) : d * (0.5f + (float) scale) * 0.25f;
    const int mi = code & 7;
    const int mag = kind == 1 ? (mi == 7 ? 62 : 4 + 8 * mi) :
                    kind == 2 ? 1 + 2 * mi : (mi == 0 ? 8 : mi == 1 ? 25 : 43);   // repack.cpp MX / MS / M2
    return db * (float) (code & 8 ? -mag : mag);
}

template <class Values>
static __device__ __forceinline__ void dq_r4(const uint8_t * b, int kind, int s, Values y) {
    const float d = ldh(b);
    const bool H = kind >= 4;
    const int scales = H ? b[4 + s] : (ld32(b + 4) >> (4 * s)) & 15;
    const uint8_t * q = b + (H ? 16 : 8) + 16 * s;
    for (int j = 0; j < 32; ++j) {
        const int shift = j < 16 ? 0 : 4;
        const int scale = (H ? scales >> shift : scales) & 15;
        y[j] = r4_value(kind, d, scale, (q[j & 15] >> shift) & 15);
    }
}

// ---- gemm_f16_fused.hip (wraps gemm_f16_fused.inc)
bool gemm_f16_fused_supported(const V4Layout & L);
void gemm_f16_fused_run(bool fp16_io, const DevMat * const * W, int nw, const void * x, int64_t ldx,
                        void * const * out_ptrs, const int64_t * ldos, int nt, int x_trans, hipStream_t st);

// ---- gemm_skinny.hip (wraps gemm_skinny.inc)
enum class GemmSkinnyRoute { None, Direct, Tile };
GemmSkinnyRoute gemm_skinny_route(const V4Layout & L, int64_t ldx, int nt, bool force);
void gemm_skinny_run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt,
                     GemmSkinnyRoute route, hipStream_t st);

// ---- gemm_i8.hip (int8 dequant + MMQ GEMM kernels)
bool dq8_s16(const V4Layout & L);
bool dq8_min(const V4Layout & L);
void gemm_i8_qx(const float * x, int64_t ldx, int64_t K, int64_t n, int8_t * xq, float * xd, float * xs, hipStream_t st);
void gemm_i8_wr(const float * wsd, float * wr, int N, int nsb, hipStream_t st);
void gemm_i8_mmq(int sp, bool ld, bool q8v, dim3 grk, const int8_t * wq, const float * ws, const int8_t * xq,
                 const float * xd, SplitOut so, int N, int K, int T, int swz, int kc, float * part, Q8Src q8, hipStream_t st);
void gemm_i8_mmq3(bool ld, dim3 gr, const int8_t * wq, const int8_t * wsi, const float * wr, const int8_t * xq,
                  const float * xd, SplitOut so, int N, int K, int T, int swz, hipStream_t st);
void gemm_i8_mmq_red(const float * part, int ks, int N, int T, SplitOut so, hipStream_t st);

} // namespace g9
