// Batched prefill matmuls (ruby): fp16 dequantisation of any weight layout + rocBLAS GEMM. The per-type value
// formulas are ggml's dequantize_row_* (ggml-quants.c, MIT), one 32-weight sub-block a thread.
#include "common.cuh"
#include "gemm.h"
#include <hip/hip_fp16.h>
#include "device.h"
#include "g9_dot.h"
#include "mv.h"
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

namespace g9 {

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

static __device__ __forceinline__ void put32(__half * out, const DqP & p, int64_t n, int s, const float * y, bool trans) {
    if (trans) {
        __half * o = out + (int64_t) s * 32 * p.ldo + n;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.ldo] = __float2half(y[j]);
    } else {
        __half2 * o = (__half2 *) (out + n * p.K + (int64_t) s * 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = __floats2half2_rn(y[2 * j], y[2 * j + 1]);
    }
}

// one 32-weight sub-block a thread; trans: consecutive threads take consecutive rows (coalesced [K][N] stores)
template <ggml_type T>
__global__ void __launch_bounds__(256) k_dq(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out, int trans) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= p.N * ns) return;
    const int64_t n = trans ? i % p.N : i / ns;
    const int s = (int) (trans ? i / p.N : i % ns);
    float y[32];
    if (p.layout == 2) {
        const int rbs = p.r4 >= 4 ? 144 : 136;
        dq_r4(mat + n * p.row_bytes + (int64_t) (s / 8) * rbs, p.r4, s % 8, y);
    } else {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs;
        const int64_t blk = (int64_t) s * 32 / QK;
        const int sub = (s * 32 % QK) / 32;
        if (p.layout == 0) DQ<T>::run(mat + n * p.row_bytes + blk * BS, sub, y);
        else {
            uint32_t lb[(BS + 3) / 4 + 1];
            const int64_t off = blk * BS, w0 = off / 4, w1 = (off + BS - 1) / 4;
            for (int64_t w = w0; w <= w1; ++w) lb[w - w0] = v4_word(mat, p, n, 4 * w);
            DQ<T>::run((const uint8_t *) lb + (off & 3), sub, y);
        }
    }
    put32(out, p, n, s, y, trans);
}

#undef G9_DQ_BYTES
#include "gemm_skinny.inc"

// transposed dequant of ROW / R4 matrices, tiled: a block takes 64 rows x 256 k; the tile's raw bytes are staged in LDS
// with coalesced 16-bit loads (each row's 256 k are contiguous), then wave w decodes sub-blocks 2w, 2w + 1 of every
// row (lane = row) and stores them as [k][N] (a wave writes 128 contiguous bytes an instruction).
template <ggml_type T, bool R4>
__global__ void __launch_bounds__(256) k_dqt(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out) {
    constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs, RB = R4 ? 144 : (256 / QK) * BS;
    __shared__ uint16_t raw[64 * RB / 2];
    const int t = threadIdx.x;
    const int64_t n0 = (int64_t) blockIdx.x * 64, kt = blockIdx.y;
    const int rbt = R4 ? (p.r4 >= 4 ? 144 : 136) : RB;   // bytes of this tile in a row
    for (int i = t; i < 64 * rbt / 2; i += 256) {
        const int r = i / (rbt / 2), c = i % (rbt / 2);
        if (n0 + r < p.N) raw[r * (RB / 2) + c] = ((const uint16_t *) (mat + (n0 + r) * p.row_bytes + kt * rbt))[c];
    }
    __syncthreads();
    const int r = t & 63, w = t >> 6;
    if (n0 + r >= p.N) return;
    const uint8_t * rb = (const uint8_t *) raw + r * RB;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int sl = 2 * w + u;
        float y[32];
        if (R4) dq_r4(rb, p.r4, sl, y);
        else if (QK == 32) DQ<T>::run(rb + sl * BS, 0, y);
        else if (QK == 64) DQ<T>::run(rb + (sl >> 1) * BS, sl & 1, y);   // a 256-k tile is 4 blocks of 18 B: hand over the block, pass the sub-block
        else DQ<T>::run(rb, sl, y);                                       // QK == 256: a 256-k tile IS one block, so rb is already its first byte
        __half * o = out + (kt * 256 + sl * 32) * p.ldo + n0 + r;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.ldo] = __float2half(y[j]);
    }
}

// fp32 / fp16 / bf16 weights
template <int E>   // 0 f32, 1 f16, 2 bf16
__global__ void __launch_bounds__(256) k_dq_f(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out, int trans) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= p.N * ns) return;
    const int64_t n = trans ? i % p.N : i / ns;
    const int s = (int) (trans ? i / p.N : i % ns);
    constexpr int ES = E == 0 ? 4 : 2;
    float y[32];
    for (int j = 0; j < 32; ++j) {
        const int64_t byte = ((int64_t) s * 32 + j) * ES;
        uint32_t u;
        if (p.layout == 0) u = ES == 4 ? ld32(mat + n * p.row_bytes + byte) : ld16(mat + n * p.row_bytes + byte);
        else { u = v4_word(mat, p, n, byte); if (ES == 2) u = (byte & 2) ? u >> 16 : u & 0xFFFF; }
        if (E == 0) y[j] = __uint_as_float(u);
        else if (E == 1) { __half_raw h; h.x = (uint16_t) u; y[j] = __half2float(__half(h)); }
        else y[j] = __uint_as_float(u << 16);
    }
    put32(out, p, n, s, y, trans);
}

// k_dq<Q8_0> of a v4 matrix, transposed, in the layout's own shape: a wave takes one 64-row group and two superblocks (64 weights
// a row each), reads their 17 words a row with coalesced loads and stores each k's 64 values as one 128-byte run
#define G9_GAS __attribute__((address_space(1)))
typedef uint32_t g9_u2 __attribute__((ext_vector_type(2)));
typedef uint32_t g9_u4 __attribute__((ext_vector_type(4)));
typedef float g9_f4 __attribute__((ext_vector_type(4)));
typedef _Float16 g9_h4 __attribute__((ext_vector_type(4)));
__global__ void __launch_bounds__(64) k_dq_q8v4(const uint8_t * __restrict__ mat, size_t rg_bytes, int nsb, int N, int64_t ldo, __half * __restrict__ out) {
    const unsigned lane = threadIdx.x & 63u;
    const int r0 = blockIdx.x * 64;
    if (r0 + (int) lane >= N) return;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int sb = blockIdx.y * 2 + u;
        if (sb >= nsb) return;
        const uint8_t * b = mat + (size_t) blockIdx.x * rg_bytes + (size_t) sb * 17 * 256;
        uint32_t w[17];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const g9_u4 v = ((const G9_GAS g9_u4 *) (b + q * 1024))[lane];
            w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
        }
        w[16] = ((const G9_GAS uint32_t *) (b + 4096))[lane];
        __half_raw h0, h1; h0.x = (uint16_t) w[0]; h1.x = (uint16_t) (w[8] >> 16);
        const float d[2] = {__half2float(__half(h0)), __half2float(__half(h1))};
        __half * o = out + (int64_t) (sb * 64) * ldo + r0;
#pragma unroll
        for (int j = 0; j < 64; ++j) {
            const int B = j < 32 ? 2 + j : 4 + j;   // block 1 starts at byte 34
            const float y = (float) (int8_t) (w[B / 4] >> (8 * (B % 4))) * d[j / 32];
            ((G9_GAS uint16_t *) (o + (int64_t) j * ldo))[lane] = __builtin_bit_cast(uint16_t, __float2half(y));
        }
    }
}

// k_dq<Q4_K> of a v4 matrix, transposed, in the layout's own shape: 4 waves/block (256 threads), each wave takes one
// 64-row group and one 256-weight superblock, streaming 2 qs quads at a time (~24 VGPRs instead of ~52) with
// non-temporal loads and stores so concurrent rocBLAS GEMMs keep L2 cache intact.
__global__ void __launch_bounds__(256) k_dq_q4kv4(const uint8_t * __restrict__ mat, size_t rg_bytes, int N, int nsb, int64_t ldo, __half * __restrict__ out) {
    const unsigned lane = threadIdx.x & 63u;
    const int wv = threadIdx.x >> 6;
    const int r0 = blockIdx.x * 64;
    const int sb = blockIdx.y * 4 + wv;
    if (r0 + (int) lane >= N || sb >= nsb) return;
    const uint8_t * b = mat + (size_t) blockIdx.x * rg_bytes + (size_t) sb * 36 * 256;
    const g9_u4 hdr = __builtin_nontemporal_load((const G9_GAS g9_u4 *) b + lane);
    __half_raw hd, hm;
    hd.x = (uint16_t) (hdr.x & 0xFFFFu);
    hm.x = (uint16_t) (hdr.x >> 16);
    const float d = __half2float(__half(hd)), mn = __half2float(__half(hm));
    const uint32_t scw[3] = {hdr.y, hdr.z, hdr.w};
    const auto S = [&](int k) { return (int) ((scw[k >> 2] >> (8 * (k & 3))) & 255u); };
    __half * o = out + (int64_t) (sb * 256) * ldo + r0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const g9_u4 q0 = __builtin_nontemporal_load((const G9_GAS g9_u4 *) (b + (1 + 2 * p) * 1024) + lane);
        const g9_u4 q1 = __builtin_nontemporal_load((const G9_GAS g9_u4 *) (b + (2 + 2 * p) * 1024) + lane);
        const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int s = 2 * p + u;
            const int sc = s < 4 ? (S(s) & 63) : ((S(s + 4) & 0xF) | ((S(s - 4) >> 6) << 4));
            const int m  = s < 4 ? (S(s + 4) & 63) : ((S(s + 4) >> 4) | ((S(s) >> 6) << 4));
            const float d1 = d * (float) sc, nm1 = -(mn * (float) m);
            const int sh = 4 * u;
            __half * os = o + (int64_t) (s * 32) * ldo;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t v = qs[c] >> sh;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float y = fmaf(d1, (float) ((v >> (8 * e)) & 0xFu), nm1);
                    __builtin_nontemporal_store(__builtin_bit_cast(uint16_t, __float2half(y)),
                        (G9_GAS uint16_t *) (os + (int64_t) (4 * c + e) * ldo) + lane);
                }
            }
        }
    }
}

// k_dqt of a v4 matrix (Q5_K, Q6_K: what pk16_relayout leaves of ROW ones): the same tile, 64 rows x 256 k, staged in LDS in the
// layout's own runs (a wave loads one quad of all 64 rows, 1 KB), then decoded by the same DQ<T>: the same numbers as k_dq
template <ggml_type T, int W, int G>
__global__ void __launch_bounds__(256) k_dqt_v4(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out) {
    constexpr int BS = DQ<T>::bs, Q = W / 4, NW = (BS + 3) / 4;   // G ggml blocks a superblock of W dwords; NW dwords cover one of them
    __shared__ uint32_t raw[64 * NW];
    const int lane = threadIdx.x & 63, wv = threadIdx.x >> 6, kt = blockIdx.y, h = kt % G;
    const int64_t n = (int64_t) blockIdx.x * 64 + lane;
    const uint8_t * const b = mat + (size_t) blockIdx.x * p.rg_bytes + (size_t) (kt / G) * W * 256;
    const int w0 = h * BS / 4, w1 = (h * BS + BS - 1) / 4, off = (h * BS) & 3;
#pragma clang loop unroll(disable)
    for (int q = w0 / 4 + wv; q < Q && q <= w1 / 4; q += 4) {
        const g9_u4 v = ((const G9_GAS g9_u4 *) (b + (size_t) q * 1024))[lane];
#pragma unroll
        for (int c = 0; c < 4; ++c) { const int w = 4 * q + c - w0; if (w >= 0 && w < NW) raw[lane * NW + w] = v[c]; }
    }
#pragma clang loop unroll(disable)
    for (int w = 4 * Q + wv; w < W && w <= w1; w += 4) raw[lane * NW + w - w0] = ((const G9_GAS uint32_t *) (b + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256))[lane];
    __syncthreads();
    if (n >= p.N) return;
    const uint8_t * const rb = (const uint8_t *) (raw + lane * NW) + off;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int sl = 2 * wv + u;
        float y[32];
        DQ<T>::run(rb, sl, y);
        __half * const o = out + ((int64_t) kt * 256 + sl * 32) * p.ldo + n;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.ldo] = __float2half(y[j]);
    }
}

bool dq_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M:
        case GGML_TYPE_Q2_0: return true;
        default: return false;
    }
}

// G9_PF_FAST=0: the general prefill conversions (k_dq, k_f2h, k_h2f, k_h2f_split) instead of k_dq_q8v4 / k_f2h4 / k_h2f4; the same numbers
static bool pf_fast() {
    static const bool v = !getenv("G9_PF_FAST") || atoi(getenv("G9_PF_FAST")) != 0;
    return v;
}

void dq_f16(const DevMat & W, int64_t m, void * outv, bool trans, hipStream_t st, int64_t ldo) {
    __half * out = (__half *) outv;
    const V4Layout & L = W.L;
    if (L.K % 32) throw std::runtime_error("dq_f16: K % 32");
    DqP p{L.N, L.K, L.row_bytes, L.row ? (L.r4 ? 2 : 0) : 1, L.r4, L.W, L.nsb_full, L.rg_bytes, L.blck, L.bs, ldo > 0 ? ldo : L.N};
    const int64_t n = L.N * (L.K / 32);
    const dim3 gr((unsigned) ((n + 255) / 256));
    const uint8_t * mat = W.mat(m);
    const int tr = trans ? 1 : 0;
    if (pf_fast() && trans && L.type == GGML_TYPE_Q8_0 && !L.row && L.g == 2 && L.W == 17 && L.rem == 0 && L.n_rg <= 65535) {
        k_dq_q8v4<<<dim3((unsigned) L.n_rg, (unsigned) ((L.nsb_full + 1) / 2)), 64, 0, st>>>(mat, L.rg_bytes, (int) L.nsb_full, (int) L.N, p.ldo, out);
        return;
    }
    if (pf_fast() && trans && L.type == GGML_TYPE_Q4_K && !L.row && L.g == 1 && L.W == 36 && L.rem == 0 && L.n_rg <= 65535 && L.nsb_full <= 65535) {
        k_dq_q4kv4<<<dim3((unsigned) L.n_rg, (unsigned) ((L.nsb_full + 3) / 4)), 256, 0, st>>>(mat, L.rg_bytes, (int) L.N, (int) L.nsb_full, p.ldo, out);
        return;
    }
    static const bool tiled = getenv("G9_DQ_UNTILED") == nullptr;
    if (pf_fast() && tiled && trans && !L.row && L.rem == 0 && L.K % 256 == 0 && L.n_rg <= 65535) {
        const dim3 gt((unsigned) L.n_rg, (unsigned) (L.K / 256));
        if (L.type == GGML_TYPE_Q6_K && L.g == 2 && L.W == 105) { k_dqt_v4<GGML_TYPE_Q6_K, 105, 2><<<gt, 256, 0, st>>>(mat, p, out); return; }
        if (L.type == GGML_TYPE_Q5_K && L.g == 1 && L.W == 44) { k_dqt_v4<GGML_TYPE_Q5_K, 44, 1><<<gt, 256, 0, st>>>(mat, p, out); return; }
    }
    // Q3_K: the tiled kernel's results differ from ggml (cause not found yet; the untiled kernel is exact) -> untiled
    if (tiled && trans && L.row && L.K % 256 == 0 && L.type != GGML_TYPE_F32 && L.type != GGML_TYPE_F16 && L.type != GGML_TYPE_BF16 &&
        L.type != GGML_TYPE_Q3_K) {
        const dim3 gt((unsigned) ((L.N + 63) / 64), (unsigned) (L.K / 256));
        if (L.r4) { k_dqt<GGML_TYPE_IQ3_XXS, true><<<gt, 256, 0, st>>>(mat, p, out); return; }
        switch (L.type) {
#define G9_C(T) case T: k_dqt<T, false><<<gt, 256, 0, st>>>(mat, p, out); return;
            G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
            G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
            G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
            G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M) G9_C(GGML_TYPE_Q2_0)
#undef G9_C
            default: break;
        }
    }
    switch (L.type) {
#define G9_C(T) case T: k_dq<T><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M) G9_C(GGML_TYPE_Q2_0)
#undef G9_C
        case GGML_TYPE_F32:  k_dq_f<0><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        case GGML_TYPE_F16:  k_dq_f<1><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        case GGML_TYPE_BF16: k_dq_f<2><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        default: throw std::runtime_error(std::string("dq_f16: type ") + ggml_type_name(L.type));
    }
}

__global__ void k_f2h(const float * __restrict__ x, int64_t ldx, __half * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = __float2half(x[(i / K) * ldx + i % K]);
}
__global__ void k_h2f(const __half * __restrict__ x, int64_t N, float * __restrict__ y, int64_t ldo, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[(i / N) * ldo + i % N] = __half2float(x[i]);
}
// nt rows of n values, n % 4 == 0: 4 values a thread, a block's row is blockIdx.y (no division a value)
__global__ void __launch_bounds__(256) k_f2h4(const float * __restrict__ x, int64_t ldx, __half * __restrict__ y, int64_t ldy, int n) {
    const unsigned i = blockIdx.x * 256u + threadIdx.x;
    if ((int) i >= n / 4) return;
    const g9_f4 v = ((const G9_GAS g9_f4 *) (x + (int64_t) blockIdx.y * ldx))[i];
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    ((G9_GAS g9_u2 *) (y + (int64_t) blockIdx.y * ldy))[i] = (g9_u2) {__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b)};
}
__global__ void __launch_bounds__(256) k_h2f4(const __half * __restrict__ x, int64_t ldx, float * __restrict__ y, int64_t ldy, int n) {
    const unsigned i = blockIdx.x * 256u + threadIdx.x;
    if ((int) i >= n / 4) return;
    // (not a __builtin_bit_cast of v.y to __half2: this clang reads v.x for it)
    ((G9_GAS g9_f4 *) (y + (int64_t) blockIdx.y * ldy))[i] = __builtin_convertvector(((const G9_GAS g9_h4 *) (x + (int64_t) blockIdx.y * ldx))[i], g9_f4);
}
// vectorized 64x64 tiled fp16 transpose (uint2 = 4 halves/lane -> 128-byte coalesced lines on both read & write)
__global__ void __launch_bounds__(256) k_h_trans64(const __half * __restrict__ src, __half * __restrict__ dst, int rows, int cols) {
    __shared__ uint16_t tile[64][65];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int c0 = blockIdx.x * 64, r0 = blockIdx.y * 64;
    const int c_in = c0 + tx * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = ty + u * 16;
        const int gr = r0 + r;
        if (gr < rows && c_in < cols) {
            const uint2 v = *(const uint2 *) (src + (int64_t) gr * cols + c_in);
            tile[r][tx * 4]     = (uint16_t) (v.x & 0xFFFFu);
            tile[r][tx * 4 + 1] = (uint16_t) (v.x >> 16);
            tile[r][tx * 4 + 2] = (uint16_t) (v.y & 0xFFFFu);
            tile[r][tx * 4 + 3] = (uint16_t) (v.y >> 16);
        }
    }
    __syncthreads();
    const int r_out = r0 + tx * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = ty + u * 16;
        const int gc = c0 + c;
        if (gc < cols && r_out < rows) {
            const uint32_t w0 = (uint32_t) tile[tx * 4][c]     | ((uint32_t) tile[tx * 4 + 1][c] << 16);
            const uint32_t w1 = (uint32_t) tile[tx * 4 + 2][c] | ((uint32_t) tile[tx * 4 + 3][c] << 16);
            *(uint2 *) (dst + (int64_t) gc * rows + r_out) = make_uint2(w0, w1);
        }
    }
}
// bank-conflict-free 32x32 tiled fp16 transpose fallback (arbitrary rows/cols): src [rows][cols] -> dst [cols][rows]
__global__ void __launch_bounds__(256) k_h_trans(const __half * __restrict__ src, __half * __restrict__ dst, int rows, int cols) {
    __shared__ __half tile[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int c_in = blockIdx.x * 32 + tx, r0_in = blockIdx.y * 32 + ty;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = r0_in + u * 8;
        if (r < rows && c_in < cols) tile[ty + u * 8][tx] = src[(int64_t) r * cols + c_in];
    }
    __syncthreads();
    const int r_out = blockIdx.y * 32 + tx, c0_out = blockIdx.x * 32 + ty;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = c0_out + u * 8;
        if (c < cols && r_out < rows) dst[(int64_t) c * rows + r_out] = tile[tx][ty + u * 8];
    }
}
void h_trans(const void * src, void * dst, int rows, int cols, hipStream_t s) {
    if (rows <= 0 || cols <= 0) return;
    if ((rows & 3) == 0 && (cols & 3) == 0) {
        k_h_trans64<<<dim3((unsigned) ((cols + 63) / 64), (unsigned) ((rows + 63) / 64)), 256, 0, s>>>(
            (const __half *) src, (__half *) dst, rows, cols);
        return;
    }
    k_h_trans<<<dim3((unsigned) ((cols + 31) / 32), (unsigned) ((rows + 31) / 32)), dim3(32, 8), 0, s>>>(
        (const __half *) src, (__half *) dst, rows, cols);
}
// fp16 GEMM for a long K and a narrow N (the hc mixers' down: 260 x 8192) in one launch: block (n tile, t tile, chunk) sums kc k-steps for 96
// rows x 64 tokens into part[chunk][t][N] (fp16). rocBLAS: one fp32 GEMM, or a launch a chunk with fewer blocks than CUs. Products and sums
// are v_pk_fma_f16, a thread 3 row pairs x 4 tokens; every 256 steps the fp16 sums go to fp32 ones. W [K][N] (N even), x [nt][K].
typedef uint32_t hk_u2 __attribute__((ext_vector_type(2), aligned(4)));
typedef uint32_t hk_u4 __attribute__((ext_vector_type(4), aligned(4)));
static __device__ __forceinline__ uint32_t hk_fma_lo(uint32_t w, uint32_t x, uint32_t a) {   // both halves: a += w * x.lo
    asm("v_pk_fma_f16 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,1]" : "+v"(a) : "v"(w), "v"(x));
    return a;
}
static __device__ __forceinline__ uint32_t hk_fma_hi(uint32_t w, uint32_t x, uint32_t a) {
    asm("v_pk_fma_f16 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[1,1,1]" : "+v"(a) : "v"(w), "v"(x));
    return a;
}
static __device__ __forceinline__ float hk_f(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }
__global__ void __launch_bounds__(256) k_gemm_hk(const __half * __restrict__ W, const __half * __restrict__ x, int N, int K, int nt, int kc, __half * __restrict__ part) {
    constexpr int KU = 32, RN = 3, RT = 4;   // k steps a tile
    __shared__ uint32_t ws[KU][48], xs[KU / 2][64];
    const int tid = threadIdx.x, n0 = blockIdx.x * 96, t0 = blockIdx.y * 64, k0 = blockIdx.z * kc, a = tid % 16, b = tid / 16;
    float sum[2 * RN][RT] = {};
    uint32_t acc[RN][RT] = {};
    hk_u2 rw[3]; hk_u4 rx;
    auto fetch = [&](int k) {
#pragma unroll
        for (int u = 0; u < 3; ++u) {   // 32 rows of 24 pairs of words
            const int i = tid + 256 * u, kk = i / 24, q = i % 24, n = n0 + 4 * q;
            rw[u] = n + 4 <= N ? *(const hk_u2 *) (W + (int64_t) (k + kk) * N + n) : (hk_u2) {n + 2 <= N ? *(const uint32_t *) (W + (int64_t) (k + kk) * N + n) : 0u, 0u};
        }
        const int t = t0 + tid / 4;   // 64 tokens x 4 quads of words (8 k steps each)
        rx = t < nt ? *(const hk_u4 *) (x + (int64_t) t * K + k + 8 * (tid % 4)) : (hk_u4) {0, 0, 0, 0};
    };
    fetch(k0);
    for (int k = 0; k < kc; k += KU) {
#pragma unroll
        for (int u = 0; u < 3; ++u) { const int i = tid + 256 * u, kk = i / 24, q = i % 24; ws[kk][2 * q] = rw[u].x; ws[kk][2 * q + 1] = rw[u].y; }
        { const int t = tid / 4, q = 4 * (tid % 4); xs[q][t] = rx.x; xs[q + 1][t] = rx.y; xs[q + 2][t] = rx.z; xs[q + 3][t] = rx.w; }
        __syncthreads();
        if (k + KU < kc) fetch(k0 + k + KU);
#pragma unroll
        for (int h = 0; h < KU / 2; ++h) {
            uint32_t w0[RN], w1[RN], xv[RT];
#pragma unroll
            for (int i = 0; i < RN; ++i) { w0[i] = ws[2 * h][a + 16 * i]; w1[i] = ws[2 * h + 1][a + 16 * i]; }
#pragma unroll
            for (int j = 0; j < RT; ++j) xv[j] = xs[h][b + 16 * j];
#pragma unroll
            for (int i = 0; i < RN; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) acc[i][j] = hk_fma_hi(w1[i], xv[j], hk_fma_lo(w0[i], xv[j], acc[i][j]));
        }
        if (((k + KU) & 255) == 0 || k + KU >= kc) {
#pragma unroll
            for (int i = 0; i < RN; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) { sum[2 * i][j] += hk_f(acc[i][j]); sum[2 * i + 1][j] += hk_f(acc[i][j] >> 16); acc[i][j] = 0; }
        }
        __syncthreads();
    }
    __half * o = part + (int64_t) blockIdx.z * nt * N;
#pragma unroll
    for (int j = 0; j < RT; ++j) {
        const int t = t0 + b + 16 * j;
        if (t >= nt) continue;
#pragma unroll
        for (int i = 0; i < RN; ++i) {
            const int n = n0 + 2 * (a + 16 * i);
            if (n < N) *(uint32_t *) (o + (int64_t) t * N + n) = __builtin_bit_cast(uint32_t, __floats2half2_rn(sum[2 * i][j], sum[2 * i + 1][j]));
        }
    }
}
// y = the sum of nc fp16 partials ps halves apart (the fp16 GEMMs of a long K, G9_GEMM_KC), added in order in fp32
__global__ void __launch_bounds__(256) k_h2f_sum(const __half * __restrict__ x, int64_t ps, int nc, float * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float a = __half2float(x[i]);
    for (int c = 1; c < nc; ++c) a += __half2float(x[c * ps + i]);
    y[i] = a;
}
__global__ void __launch_bounds__(256) k_h2h_sum(const __half * __restrict__ x, int64_t ps, int nc, __half * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float a = __half2float(x[i]);
    for (int c = 1; c < nc; ++c) a += __half2float(x[c * ps + i]);
    y[i] = __float2half(a);
}
struct SplitOut { float * y[4]; int64_t c0[5]; int n; };   // output j: columns c0[j] .. c0[j + 1] - 1 (ld = its width)
__global__ void k_h2f_split(const __half * __restrict__ x, int64_t N, SplitOut so, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / N, col = i % N;
    int j = 0;
    while (j + 1 < so.n && col >= so.c0[j + 1]) ++j;
    const int64_t w = so.c0[j + 1] - so.c0[j];
    so.y[j][t * w + col - so.c0[j]] = __half2float(x[i]);
}

// a group's piece c (fp16 [nt][N]) added in fp32 to each matrix's own output (add 0: the first piece, stored): k_h2f_sum's order,
// one piece of scratch instead of all of them (gate + up of Qwen3.8-27B: 71 MB instead of 356)
__global__ void __launch_bounds__(256) k_h2f_acc(const __half * __restrict__ x, int64_t N, SplitOut so, int64_t n, int add) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / N, col = i % N;
    int j = 0;
    while (j + 1 < so.n && col >= so.c0[j + 1]) ++j;
    float * const y = so.y[j] + t * (so.c0[j + 1] - so.c0[j]) + col - so.c0[j];
    const float v = __half2float(x[i]);
    *y = add ? *y + v : v;
}

#include "gemm_f16_fused.inc"

// ---- int8 weights (ruby): sub-block s (32 weights) of a ggml block -> q[32] (|q| <= 127), sc[2] (scale of weights
// 0-15, 16-31), mn[2] (added constant, affine types). w = sc * q + mn is ggml's value (same scale formula).
template <ggml_type T> struct DQ8;
#define G9_DQ8(T, S16, MIN) template <> struct DQ8<T> { static constexpr bool s16 = S16, mn = MIN; \
    static __device__ __forceinline__ void run(const uint8_t * b, int s, int * q, float * sc, float * mn_); }; \
    __device__ __forceinline__ void DQ8<T>::run(const uint8_t * b, int s, int * q, float * sc, float * mn_)

G9_DQ8(GGML_TYPE_Q8_0, false, false) { sc[0] = sc[1] = ldh(b); for (int j = 0; j < 32; ++j) q[j] = (int8_t) b[2 + j]; }
G9_DQ8(GGML_TYPE_Q4_0, false, false) {
    sc[0] = sc[1] = ldh(b);
    for (int j = 0; j < 16; ++j) { q[j] = (int) (b[2 + j] & 0xF) - 8; q[j + 16] = (int) (b[2 + j] >> 4) - 8; }
}
G9_DQ8(GGML_TYPE_Q4_1, false, true) {
    sc[0] = sc[1] = ldh(b); mn_[0] = mn_[1] = ldh(b + 2);
    for (int j = 0; j < 16; ++j) { q[j] = b[4 + j] & 0xF; q[j + 16] = b[4 + j] >> 4; }
}
G9_DQ8(GGML_TYPE_Q5_0, false, false) {
    sc[0] = sc[1] = ldh(b); const uint32_t qh = ld32(b + 2);
    for (int j = 0; j < 16; ++j) {
        q[j] = ((b[6 + j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16; q[j + 16] = ((b[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
    }
}
G9_DQ8(GGML_TYPE_Q5_1, false, true) {
    sc[0] = sc[1] = ldh(b); mn_[0] = mn_[1] = ldh(b + 2); const uint32_t qh = ld32(b + 4);
    for (int j = 0; j < 16; ++j) {
        q[j] = (b[8 + j] & 0xF) | (((qh >> j) << 4) & 0x10); q[j + 16] = (b[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10);
    }
}
G9_DQ8(GGML_TYPE_IQ4_NL, false, false) {
    sc[0] = sc[1] = ldh(b);
    for (int j = 0; j < 16; ++j) { q[j] = kvalues_iq4nl[b[2 + j] & 0xF]; q[j + 16] = kvalues_iq4nl[b[2 + j] >> 4]; }
}
G9_DQ8(GGML_TYPE_IQ4_XS, false, false) {
    const float d = ldh(b);
    const int ls = ((b[4 + s / 2] >> 4 * (s % 2)) & 0xF) | (((ld16(b + 2) >> 2 * s) & 3) << 4);
    sc[0] = sc[1] = d * (ls - 32);
    const uint8_t * qq = b + 8 + 16 * s;
    for (int j = 0; j < 16; ++j) { q[j] = kvalues_iq4nl[qq[j] & 0xF]; q[j + 16] = kvalues_iq4nl[qq[j] >> 4]; }
}
G9_DQ8(GGML_TYPE_Q2_K, true, true) {
    const float d = ldh(b + 80), mn = ldh(b + 82);
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    for (int h = 0; h < 2; ++h) {
        const uint8_t scb = b[8 * n + 2 * j4 + h];
        sc[h] = d * (scb & 0xF); mn_[h] = -(mn * (scb >> 4));
        const uint8_t * qq = b + 16 + 32 * n + 16 * h;
        for (int l = 0; l < 16; ++l) q[16 * h + l] = (qq[l] >> sh) & 3;
    }
}
G9_DQ8(GGML_TYPE_Q3_K, true, false) {
    const float dall = ldh(b + 108);
    uint32_t aux[4];
    aux[0] = ld32(b + 96); aux[1] = ld32(b + 100); const uint32_t tmp = ld32(b + 104);
    const uint32_t km1 = 0x03030303, km2 = 0x0f0f0f0f;
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    const int8_t * scs = (const int8_t *) aux;
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    const uint8_t m = (uint8_t) (1u << (4 * n + j4));
    for (int h = 0; h < 2; ++h) {
        sc[h] = dall * (scs[8 * n + 2 * j4 + h] - 32);
        const uint8_t * qq = b + 32 + 32 * n + 16 * h, * hm = b + 16 * h;
        for (int l = 0; l < 16; ++l) q[16 * h + l] = (int) ((qq[l] >> sh) & 3) - ((hm[l] & m) ? 0 : 4);
    }
}
G9_DQ8(GGML_TYPE_Q4_K, false, true) {
    const float d = ldh(b), mn = ldh(b + 2);
    int scv, m; scale_min_k4(s, b + 4, scv, m);
    sc[0] = sc[1] = d * scv; mn_[0] = mn_[1] = -(mn * m);
    const uint8_t * qq = b + 16 + 32 * (s / 2);
    for (int l = 0; l < 32; ++l) q[l] = (s & 1) ? qq[l] >> 4 : qq[l] & 0xF;
}
G9_DQ8(GGML_TYPE_Q5_K, false, true) {
    const float d = ldh(b), mn = ldh(b + 2);
    int scv, m; scale_min_k4(s, b + 4, scv, m);
    sc[0] = sc[1] = d * scv; mn_[0] = mn_[1] = -(mn * m);
    const uint8_t * qq = b + 48 + 32 * (s / 2), * qh = b + 16;
    for (int l = 0; l < 32; ++l) q[l] = ((s & 1) ? qq[l] >> 4 : qq[l] & 0xF) + ((qh[l] >> s) & 1 ? 16 : 0);
}
G9_DQ8(GGML_TYPE_Q6_K, true, false) {
    const float d = ldh(b + 208);
    const int n = s / 4, k = s % 4;
    const uint8_t * ql = b + 64 * n + (k & 1) * 32, * qh = b + 128 + 32 * n;
    const int8_t * scs = (const int8_t *) (b + 192 + 8 * n);
    sc[0] = d * scs[2 * k]; sc[1] = d * scs[1 + 2 * k];
    for (int l = 0; l < 32; ++l) {
        const int nib = k >= 2 ? ql[l] >> 4 : ql[l] & 0xF;
        q[l] = (int8_t) ((nib | (((qh[l] >> (2 * k)) & 3) << 4))) - 32;
    }
}
G9_DQ8(GGML_TYPE_IQ2_XXS, false, false) {
    const float d = ldh(b);
    const uint32_t a0 = ld32(b + 2 + 8 * s), a1 = ld32(b + 6 + 8 * s);
    sc[0] = sc[1] = d * (0.5f + (a1 >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2xxs_grid + ((a0 >> 8 * l) & 255));
        const uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = signs & kmask_iq2xs[j] ? -(int) grid[j] : (int) grid[j];
    }
}
G9_DQ8(GGML_TYPE_IQ2_XS, true, false) {
    const float d = ldh(b);
    sc[0] = d * (0.5f + (b[66 + s] & 0xF)) * 0.25f; sc[1] = d * (0.5f + (b[66 + s] >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint32_t qv = ld16(b + 2 + 2 * (4 * s + l));
        const uint8_t * grid = (const uint8_t *) (iq2xs_grid + (qv & 511));
        const uint8_t signs = ksigns_iq2xs[qv >> 9];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = signs & kmask_iq2xs[j] ? -(int) grid[j] : (int) grid[j];
    }
}
G9_DQ8(GGML_TYPE_IQ2_S, true, false) {
    const float d = ldh(b);
    sc[0] = d * (0.5f + (b[74 + s] & 0xF)) * 0.25f; sc[1] = d * (0.5f + (b[74 + s] >> 4)) * 0.25f;
    const uint8_t * qs = b + 2 + 4 * s, * sg = b + 34 + 4 * s;
    const uint32_t qh = b[66 + s];
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));
        for (int j = 0; j < 8; ++j) q[8 * l + j] = sg[l] & kmask_iq2xs[j] ? -(int) grid[j] : (int) grid[j];
    }
}
G9_DQ8(GGML_TYPE_IQ3_XXS, false, false) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s;
    const uint32_t a = ld32(b + 66 + 4 * s);
    sc[0] = sc[1] = d * (0.5f + (a >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = ksigns_iq2xs[(a >> 7 * l) & 127];
        const uint8_t * g1p = (const uint8_t *) (iq3xxs_grid + qs[2 * l]), * g2p = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
        for (int j = 0; j < 4; ++j) {
            q[8 * l + j] = signs & kmask_iq2xs[j] ? -(int) g1p[j] : (int) g1p[j];
            q[8 * l + j + 4] = signs & kmask_iq2xs[j + 4] ? -(int) g2p[j] : (int) g2p[j];
        }
    }
}
G9_DQ8(GGML_TYPE_IQ3_S, false, false) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s, * sg = b + 74 + 4 * s;
    const uint32_t qh = b[66 + s];
    sc[0] = sc[1] = d * (1 + 2 * ((b[106 + s / 2] >> 4 * (s & 1)) & 0xF));
    for (int l = 0; l < 4; ++l) {
        const uint8_t * g1p = (const uint8_t *) (iq3s_grid + (qs[2 * l] | ((qh << (8 - 2 * l)) & 256)));
        const uint8_t * g2p = (const uint8_t *) (iq3s_grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
            q[8 * l + j] = sg[l] & kmask_iq2xs[j] ? -(int) g1p[j] : (int) g1p[j];
            q[8 * l + j + 4] = sg[l] & kmask_iq2xs[j + 4] ? -(int) g2p[j] : (int) g2p[j];
        }
    }
}
// IQ1: value dl (g + delta), g in {-1, 0, 1}, delta = +-1/8 -> q = 8 g +- 1, scale dl / 8 (exact: a power of two)
G9_DQ8(GGML_TYPE_IQ1_S, false, false) {
    const float d = ldh(b);
    const uint32_t qh = ld16(b + 34 + 2 * s);
    const float dl = d * (2 * ((qh >> 12) & 7) + 1);
    const int dq = qh & 0x8000 ? -1 : 1;
    sc[0] = sc[1] = dl * 0.125f;
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[b[2 + 4 * s + l] | (((qh >> 3 * l) & 7) << 8)];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = 8 * g1(g, j) + dq;
    }
}
G9_DQ8(GGML_TYPE_IQ1_M, true, false) {
    uint32_t scw[4];
    for (int k = 0; k < 4; ++k) scw[k] = ld16(b + 48 + 2 * k);
    __half_raw hr; hr.x = (uint16_t) ((scw[0] >> 12) | ((scw[1] >> 8) & 0x00f0) | ((scw[2] >> 4) & 0x0f00) | (scw[3] & 0xf000));
    const float d = __half2float(__half(hr));
    sc[0] = d * (2 * ((scw[s / 2] >> (6 * (s % 2) + 0)) & 7) + 1) * 0.125f;
    sc[1] = d * (2 * ((scw[s / 2] >> (6 * (s % 2) + 3)) & 7) + 1) * 0.125f;
    const uint8_t * qs = b + 4 * s, * qh = b + 32 + 2 * s;
    const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    const int dq[4] = {qh[0] & 0x08 ? -1 : 1, qh[0] & 0x80 ? -1 : 1, qh[1] & 0x08 ? -1 : 1, qh[1] & 0x80 ? -1 : 1};
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[idx[l]];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = 8 * g1(g, j) + dq[l];
    }
}
// V3 (ruby): D of the 256-weight superblock at b such that every sub-block scale is D times a small integer, exactly
// (the 0.5 / 0.25 / 0.125 factors are powers of two). The per-16 GEMM then accumulates integer sub-scale products in
// units of D and rescales once a superblock. QK-32 types (Q8_0, Q4_0, ...) have a scale a block: not V3.
template <ggml_type T> struct DQ8D { static constexpr bool ok = false; static __device__ __forceinline__ float d(const uint8_t *) { return 0.0f; } };
#define G9_DQ8D(T, EXPR) template <> struct DQ8D<T> { static constexpr bool ok = true; \
    static __device__ __forceinline__ float d(const uint8_t * b) { return EXPR; } };
G9_DQ8D(GGML_TYPE_Q2_K, ldh(b + 80))
G9_DQ8D(GGML_TYPE_Q3_K, ldh(b + 108))
G9_DQ8D(GGML_TYPE_Q4_K, ldh(b))
G9_DQ8D(GGML_TYPE_Q5_K, ldh(b))
G9_DQ8D(GGML_TYPE_Q6_K, ldh(b + 208))
G9_DQ8D(GGML_TYPE_IQ4_XS, ldh(b))
G9_DQ8D(GGML_TYPE_IQ2_XXS, ldh(b) * 0.125f)
G9_DQ8D(GGML_TYPE_IQ2_XS, ldh(b) * 0.125f)
G9_DQ8D(GGML_TYPE_IQ2_S, ldh(b) * 0.125f)
G9_DQ8D(GGML_TYPE_IQ3_XXS, ldh(b) * 0.25f)
G9_DQ8D(GGML_TYPE_IQ3_S, ldh(b))
G9_DQ8D(GGML_TYPE_IQ1_S, ldh(b) * 0.125f)
#undef G9_DQ8D
template <> struct DQ8D<GGML_TYPE_IQ1_M> { static constexpr bool ok = true;
    static __device__ __forceinline__ float d(const uint8_t * b) {
        uint32_t scw[4];
        for (int k = 0; k < 4; ++k) scw[k] = ld16(b + 48 + 2 * k);
        __half_raw hr; hr.x = (uint16_t) ((scw[0] >> 12) | ((scw[1] >> 8) & 0x00f0) | ((scw[2] >> 4) & 0x0f00) | (scw[3] & 0xf000));
        return __half2float(__half(hr)) * 0.125f;
    } };
static __device__ __forceinline__ float dq8d_r4(const uint8_t * b, int kind) {   // R4: kind 1 IQ3_XXS, 2 IQ3_S, else IQ2
    const float d = ldh(b);
    return kind == 1 ? d * 0.25f : kind == 2 ? d : d * 0.125f;
}

static __device__ __forceinline__ void dq8_r4(const uint8_t * b, int kind, int s, int * q, float * sc) {
    const float d = ldh(b);
    const bool H = kind >= 4;
    int s0, s1;
    if (H) { s0 = b[4 + s] & 15; s1 = b[4 + s] >> 4; }
    else   { s0 = s1 = (ld32(b + 4) >> 4 * s) & 15; }
    for (int h = 0; h < 2; ++h) {
        const int sh = h ? s1 : s0;
        sc[h] = kind == 1 ? d * (0.5f + (float) sh) * 0.5f : kind == 2 ? d * (float) (1 + 2 * sh) : d * (0.5f + (float) sh) * 0.25f;
    }
    const uint8_t * qq = b + (H ? 16 : 8) + 16 * s;
    for (int j = 0; j < 32; ++j) {
        const int code = (qq[j & 15] >> (j < 16 ? 0 : 4)) & 15, mi = code & 7;
        const int mag = kind == 1 ? (mi == 7 ? 62 : 4 + 8 * mi) : kind == 2 ? 1 + 2 * mi : (mi == 0 ? 8 : mi == 1 ? 25 : 43);
        q[j] = code & 8 ? -mag : mag;
    }
}

// one 32-weight sub-block a thread (consecutive threads: consecutive sub-blocks of a row). wq [N][K]; ws [N][K/32 * SP];
// wm [N][K/16] (nullptr: none)
// V3 (wsi != nullptr): wsi int8 [N][K/16] sub-scales and wsd [N][K/256] superblock D instead of ws
// STG (ruby): the block's ggml blocks (R4: superblocks) are first staged in LDS, one load a word (the 8 threads of a
// superblock each read all of it before, and v4 went through a 64-bit division a word into a scratch array), then
// decoded from LDS. Same bytes, same decode. ROW needs row_bytes % 4 == 0 (dq8 checks).
template <ggml_type T, bool STG>
__global__ void __launch_bounds__(256) k_q8w(const uint8_t * __restrict__ mat, DqP p, int8_t * __restrict__ wq, float * __restrict__ ws,
                                             float * __restrict__ wm, int sp, int8_t * __restrict__ wsi, float * __restrict__ wsd) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    int q[32];
    float sc[2], mn[2] = {0.0f, 0.0f}, D = 0.0f;
    int64_t n;
    int s;
    if (STG) {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs, SPB = QK / 32, NB = 256 / SPB;
        constexpr int WPB = QK == 256 && (BS + 3) / 4 + 1 < 36 ? 36 : (BS + 3) / 4 + 1;
        __shared__ uint32_t sw[NB][WPB];
        const int nbr = (int) (p.K / QK), NR = (int) p.N, gb0 = blockIdx.x * NB, n0 = gb0 / nbr, r0 = gb0 % nbr;
        const int rbs = p.r4 >= 4 ? 144 : 136;
        for (int u = threadIdx.x; u < NB * WPB; u += 256) {
            const int lb = u / WPB, w = u % WPB;
            int rr = r0 + lb, nn = n0;
            while (rr >= nbr) { rr -= nbr; ++nn; }
            if (nn >= NR) continue;
            uint32_t v = 0;
            if (p.layout == 2) {
                if (w < rbs / 4) v = *(const uint32_t *) (mat + (int64_t) nn * p.row_bytes + (int64_t) rr * rbs + 4 * w);
            } else {
                const int off = rr * BS, wb = off / 4 + w;
                if (wb <= (off + BS - 1) / 4) {
                    if (p.layout == 0) v = *(const uint32_t *) (mat + (int64_t) nn * p.row_bytes + 4 * (int64_t) wb);
                    else v = *(const uint32_t *) (mat + v4_off(p, nn, wb / p.W, wb % p.W));
                }
            }
            sw[lb][w] = v;
        }
        __syncthreads();
        if (i >= p.N * ns) return;
        n = (int) i / (int) ns; s = (int) i % (int) ns;
        const uint8_t * sb = (const uint8_t *) sw[threadIdx.x / SPB];
        if (p.layout == 2) {
            dq8_r4(sb, p.r4, s % 8, q, sc);
            if (wsi) D = dq8d_r4(sb, p.r4);
        } else {
            const int blk = s * 32 / QK, sub = (s * 32 % QK) / 32;
            sb += (blk * BS) & 3;
            DQ8<T>::run(sb, sub, q, sc, mn);
            if (wsi) D = DQ8D<T>::d(sb);
        }
    } else {
    if (i >= p.N * ns) return;
    n = i / ns;
    s = (int) (i % ns);
    if (p.layout == 2) {
        const int rbs = p.r4 >= 4 ? 144 : 136;
        const uint8_t * b = mat + n * p.row_bytes + (int64_t) (s / 8) * rbs;
        dq8_r4(b, p.r4, s % 8, q, sc);
        if (wsi) D = dq8d_r4(b, p.r4);
    } else {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs;
        const int64_t blk = (int64_t) s * 32 / QK;
        const int sub = (s * 32 % QK) / 32;
        if (p.layout == 0) {
            DQ8<T>::run(mat + n * p.row_bytes + blk * BS, sub, q, sc, mn);
            if (wsi) D = DQ8D<T>::d(mat + n * p.row_bytes + blk * BS);
        } else {
            uint32_t lb[(BS + 3) / 4 + 1];
            const int64_t off = blk * BS, w0 = off / 4, w1 = (off + BS - 1) / 4;
            for (int64_t w = w0; w <= w1; ++w) lb[w - w0] = v4_word(mat, p, n, 4 * w);
            DQ8<T>::run((const uint8_t *) lb + (off & 3), sub, q, sc, mn);
            if (wsi) D = DQ8D<T>::d((const uint8_t *) lb + (off & 3));
        }
    }
    }
    int pk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) pk[k] = (q[4 * k] & 0xFF) | (q[4 * k + 1] & 0xFF) << 8 | (q[4 * k + 2] & 0xFF) << 16 | (q[4 * k + 3] & 0xFF) << 24;
    int4 * o = (int4 *) (wq + n * p.K + (int64_t) s * 32);
    o[0] = make_int4(pk[0], pk[1], pk[2], pk[3]); o[1] = make_int4(pk[4], pk[5], pk[6], pk[7]);
    if (wsi) {   // sc = D * integer exactly; a zero superblock gets zero sub-scales (k_wr replaces its D)
        wsi[n * (p.K / 16) + 2 * s] = (int8_t) (D == 0.0f ? 0 : (int) rintf(sc[0] / D));
        wsi[n * (p.K / 16) + 2 * s + 1] = (int8_t) (D == 0.0f ? 0 : (int) rintf(sc[1] / D));
        if (s % 8 == 0) wsd[n * (p.K / 256) + s / 8] = D;
    } else {
        float * so = ws + n * (ns * sp) + (int64_t) s * sp;
        so[0] = sc[0];
        if (sp == 2) so[1] = sc[1];
    }
    if (wm) { wm[n * (p.K / 16) + 2 * s] = mn[0]; wm[n * (p.K / 16) + 2 * s + 1] = mn[1]; }
}

// activations: x [T][K] (ldx) -> xq int8 [T][K], xd [T][K/32] (amax / 127, q8_1's math), xs [T][K/16] = xd * sum16 q
__global__ void k_qx(const float * __restrict__ x, int64_t ldx, int64_t K, int64_t n, int8_t * __restrict__ xq, float * __restrict__ xd,
                     float * __restrict__ xs) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;   // (t, 32-block)
    if (i >= n) return;
    const int64_t ns = K / 32, t = i / ns, b = i % ns;
    const float * xr = x + t * ldx + b * 32;
    float v[32], amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) { v[j] = xr[j]; amax = fmaxf(amax, fabsf(v[j])); }
    const float d = amax / 127.0f;
    int q[32], s0 = 0, s1 = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) { q[j] = amax == 0.0f ? 0 : (int) roundf(v[j] / d); if (j < 16) s0 += q[j]; else s1 += q[j]; }
    int pk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) pk[k] = (q[4 * k] & 0xFF) | (q[4 * k + 1] & 0xFF) << 8 | (q[4 * k + 2] & 0xFF) << 16 | (q[4 * k + 3] & 0xFF) << 24;
    int4 * o = (int4 *) (xq + t * K + b * 32);
    o[0] = make_int4(pk[0], pk[1], pk[2], pk[3]); o[1] = make_int4(pk[4], pk[5], pk[6], pk[7]);
    xd[i] = d;
    if (xs) { xs[2 * i] = d * (float) s0; xs[2 * i + 1] = d * (float) s1; }
}

// out (split by rows into SplitOut) [t][n] = sum_b ws[n][b] * xd[t][b] * (int8 dot of the 32 (SP 1) or 16 (SP 2) weights)
// tile 128 rows x 64 tokens, 128 k a step; thread: rows rg + 16 i (i < 8), tokens tg + 16 j (j < 4). K % 128 == 0.
// LD (ruby): every global load of a k-slice is issued before the LDS stores (the copy loops waited on each load in
// turn: ~9 dependent round trips a step). swz: 1-D grid, token tiles fastest, so the resident blocks share weight rows.
// Both leave each output's order unchanged. Isolated kernel benchmark: -11 to -13 % on the big Qwen shapes.
// Split-K (ruby): part != nullptr: block z = blockIdx.z sums k in [z kc, z kc + kc) into part [z][T][N]; k_mmq_red adds
// the ks partials in z order (a few-block shape such as N 260 x K 8192 otherwise runs 24 blocks on 60 CUs).
// Q8V (ruby): the weights come straight from Q8_0 v4 matrices (q8: up to 4 stacked; superblock = 2 blocks, 17 words a
// lane: 4 dword-4 groups + a tail word), realigned in registers into the same LDS tiles and scales k_q8w would have
// written (block 0's qs start at byte 2): the same products and sums, without the per-chunk int8 copy.
struct Q8Src { const uint8_t * base[4]; size_t rg_bytes[4]; int64_t c0[5]; int n; };
template <int SP, bool LD, bool Q8V = false>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2), amdgpu_num_vgpr(128)))
k_mmq(const int8_t * __restrict__ wq, const float * __restrict__ ws, const int8_t * __restrict__ xq, const float * __restrict__ xd,
      SplitOut so, int N, int K, int T, int swz, int kc, float * __restrict__ part, Q8Src q8) {
    constexpr int BN = 128, BT = 64, KS = 128, KB = KS / 32;
    __shared__ int4 lw[BN][KS / 16 + 1];
    __shared__ int4 lx[BT][KS / 16 + 1];
    __shared__ float lws[KB * SP][BN], lxd[KB][BT];   // transposed: no padding needed; 32 KB in all -> 2 blocks a CU
    const int tid = threadIdx.x, gy = (T + BT - 1) / BT;
    const int n0 = (swz ? blockIdx.x / gy : blockIdx.x) * BN, t0 = (swz ? blockIdx.x % gy : blockIdx.y) * BT;
    const int rg = tid % 16, tg = tid / 16;
    float acc[8][4] = {};
    const int kb = blockIdx.z * kc, ke = min(K, kb + kc);
    for (int k0 = kb; k0 < ke; k0 += KS) {
      if constexpr (Q8V) {   // unit: row tid % BN, superblock tid / BN of this k step (2 x 64 k)
        static_assert(SP == 1 && KS == 128 && BN * 2 == 256, "Q8V tiles");
        const int r = tid % BN, s = tid / BN;
        const int64_t n = min(n0 + r, N - 1);
        int jj = 0;
        while (jj + 1 < q8.n && n >= q8.c0[jj + 1]) ++jj;
        const int64_t nr = n - q8.c0[jj];
        const int lane = (int) (nr % 64);
        const uint8_t * sb = q8.base[jj] + (size_t) (nr / 64) * q8.rg_bytes[jj] + (size_t) (k0 / 64 + s) * (17 * 256);
        uint32_t w[17];
#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int4 v = ((const int4 *) (sb + gi * 1024))[lane];
            w[4 * gi] = v.x; w[4 * gi + 1] = v.y; w[4 * gi + 2] = v.z; w[4 * gi + 3] = v.w;
        }
        w[16] = ((const uint32_t *) (sb + 4096))[lane];
        int4 rx[BT * KS / 16 / 256];
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, rr = i / (KS / 16), c = i % (KS / 16);
            rx[u] = *(const int4 *) (xq + (size_t) min(t0 + rr, T - 1) * K + k0 + c * 16);
        }
        const float rd = xd[(size_t) min(t0 + tid / KB, T - 1) * (K / 32) + k0 / 32 + tid % KB];
        int q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = (int) __builtin_amdgcn_alignbyte(w[i + 1], w[i], 2);
        __half_raw h0, h1; h0.x = (uint16_t) (w[0] & 0xFFFFu); h1.x = (uint16_t) (w[8] >> 16);
        lw[r][4 * s] = make_int4(q[0], q[1], q[2], q[3]);
        lw[r][4 * s + 1] = make_int4(q[4], q[5], q[6], q[7]);
        lw[r][4 * s + 2] = make_int4((int) w[9], (int) w[10], (int) w[11], (int) w[12]);
        lw[r][4 * s + 3] = make_int4((int) w[13], (int) w[14], (int) w[15], (int) w[16]);
        lws[2 * s][r] = __half2float(__half(h0));
        lws[2 * s + 1][r] = __half2float(__half(h1));
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lx[i / (KS / 16)][i % (KS / 16)] = rx[u]; }
        lxd[tid % KB][tid / KB] = rd;
      } else if (LD) {
        int4 rw[BN * KS / 16 / 256], rx[BT * KS / 16 / 256];
        float rs[BN * KB * SP / 256], rd;
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rw[u] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rx[u] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
#pragma unroll
        for (int u = 0; u < BN * KB * SP / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KB * SP), c = i % (KB * SP);
            rs[u] = ws[(size_t) min(n0 + r, N - 1) * (K / 32 * SP) + k0 / 32 * SP + c];
        }
        rd = xd[(size_t) min(t0 + tid / KB, T - 1) * (K / 32) + k0 / 32 + tid % KB];
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lw[i / (KS / 16)][i % (KS / 16)] = rw[u]; }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lx[i / (KS / 16)][i % (KS / 16)] = rx[u]; }
#pragma unroll
        for (int u = 0; u < BN * KB * SP / 256; ++u) { const int i = tid + 256 * u; lws[i % (KB * SP)][i / (KB * SP)] = rs[u]; }
        lxd[tid % KB][tid / KB] = rd;
      } else {
        for (int i = tid; i < BN * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lw[r][c] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
        for (int i = tid; i < BT * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lx[r][c] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
        for (int i = tid; i < BN * KB * SP; i += 256) {
            const int r = i / (KB * SP), c = i % (KB * SP);
            lws[c][r] = ws[(size_t) min(n0 + r, N - 1) * (K / 32 * SP) + k0 / 32 * SP + c];
        }
        for (int i = tid; i < BT * KB; i += 256) { const int r = i / KB, c = i % KB; lxd[c][r] = xd[(size_t) min(t0 + r, T - 1) * (K / 32) + k0 / 32 + c]; }
      }
        __syncthreads();
        if (SP == 1) {
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                int4 x[4][2];
                float d[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { x[j][0] = lx[tg + 16 * j][2 * b]; x[j][1] = lx[tg + 16 * j][2 * b + 1]; d[j] = lxd[b][tg + 16 * j]; }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int4 w0 = lw[rg + 16 * i][2 * b], w1 = lw[rg + 16 * i][2 * b + 1];
                    const float sa = lws[b][rg + 16 * i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int s0 = 0;
                        s0 = g9_sdot4(w0.x, x[j][0].x, s0, false);
                        s0 = g9_sdot4(w0.y, x[j][0].y, s0, false);
                        s0 = g9_sdot4(w0.z, x[j][0].z, s0, false);
                        s0 = g9_sdot4(w0.w, x[j][0].w, s0, false);
                        s0 = g9_sdot4(w1.x, x[j][1].x, s0, false);
                        s0 = g9_sdot4(w1.y, x[j][1].y, s0, false);
                        s0 = g9_sdot4(w1.z, x[j][1].z, s0, false);
                        s0 = g9_sdot4(w1.w, x[j][1].w, s0, false);
                        acc[i][j] = fmaf(sa * d[j], (float) s0, acc[i][j]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int hb = 0; hb < 2 * KB; ++hb) {
                int4 x[4];
                float d[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { x[j] = lx[tg + 16 * j][hb]; d[j] = lxd[hb / 2][tg + 16 * j]; }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int4 w = lw[rg + 16 * i][hb];
                    const float sa = lws[hb][rg + 16 * i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int s0 = 0;
                        s0 = g9_sdot4(w.x, x[j].x, s0, false);
                        s0 = g9_sdot4(w.y, x[j].y, s0, false);
                        s0 = g9_sdot4(w.z, x[j].z, s0, false);
                        s0 = g9_sdot4(w.w, x[j].w, s0, false);
                        acc[i][j] = fmaf(sa * d[j], (float) s0, acc[i][j]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (part) {
        float * pz = part + (size_t) blockIdx.z * T * N;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int n = n0 + rg + 16 * i;
            if (n >= N) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = t0 + tg + 16 * j;
                if (t < T) pz[(int64_t) t * N + n] = acc[i][j];
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = n0 + rg + 16 * i;
        if (n >= N) continue;
        int jj = 0;
        while (jj + 1 < so.n && n >= so.c0[jj + 1]) ++jj;
        const int64_t w = so.c0[jj + 1] - so.c0[jj];
        float * y = so.y[jj] + (n - so.c0[jj]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + tg + 16 * j;
            if (t < T) y[(int64_t) t * w] = acc[i][j];
        }
    }
}

// split-K: out (SplitOut) [t][n] = sum over z = 0 .. ks - 1 in order of part [z][t][n]
__global__ void k_mmq_red(const float * __restrict__ part, int ks, int N, int T, SplitOut so) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, NT = (int64_t) N * T;
    if (i >= NT) return;
    const int t = (int) (i / N), n = (int) (i % N);
    float s = part[i];
    for (int z = 1; z < ks; ++z) s += part[z * NT + i];
    int jj = 0;
    while (jj + 1 < so.n && n >= so.c0[jj + 1]) ++jj;
    so.y[jj][(int64_t) t * (so.c0[jj + 1] - so.c0[jj]) + (n - so.c0[jj])] = s;
}

// V3: wr [N][nsb + 1] from wsd [N][nsb]: wr[s] = D'(s - 1) / D'(s) (wr[0] = 1), wr[nsb] = D'(nsb - 1); D' = the last
// nonzero D (zero superblocks have zero sub-scales, so any D' works for them)
__global__ void k_wr(const float * __restrict__ wsd, float * __restrict__ wr, int N, int nsb) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    float prev = 1.0f;
    for (int s = 0; s < nsb; ++s) {
        const float d = wsd[(size_t) n * nsb + s], de = d != 0.0f ? d : prev;
        wr[(size_t) n * (nsb + 1) + s] = s ? prev / de : 1.0f;
        prev = de;
    }
    wr[(size_t) n * (nsb + 1) + nsb] = prev;
}

// V3 per-16 GEMM (ruby): as k_mmq<2>, but the sub-scales are int8 in units of the superblock D: a 16-weight dot times
// its sub-scale is an integer, the two of a 32-block are summed as ints and take one fmaf with the activation scale;
// acc is rescaled by D_prev / D_cur at every superblock and multiplied by the last D at the end. 18.1 vs 15.5 TOPS in
// isolation (scratch mmq5). K % 256 == 0.
template <bool LD>   // LD and swz: as k_mmq
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2), amdgpu_num_vgpr(128)))
k_mmq3(const int8_t * __restrict__ wq, const int8_t * __restrict__ wsi, const float * __restrict__ wr, const int8_t * __restrict__ xq,
       const float * __restrict__ xd, SplitOut so, int N, int K, int T, int swz) {
    constexpr int BN = 128, BT = 64, KS = 128, KB = KS / 32;
    __shared__ int4 lw[BN][KS / 16 + 1];
    __shared__ int4 lx[BT][KS / 16 + 1];
    __shared__ short lsm[KB * 2][BN];
    __shared__ float lxd[KB][BT], lr[BN];
    const int tid = threadIdx.x, gy = (T + BT - 1) / BT;
    const int n0 = (swz ? blockIdx.x / gy : blockIdx.x) * BN, t0 = (swz ? blockIdx.x % gy : blockIdx.y) * BT;
    const int rg = tid % 16, tg = tid / 16;
    const int nsb = K / 256;
    float acc[8][4] = {};
    for (int k0 = 0; k0 < K; k0 += KS) {
      const bool sb = (k0 & 255) == 0;
      if (LD) {
        int4 rw[BN * KS / 16 / 256], rx[BT * KS / 16 / 256];
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rw[u] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rx[u] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
        const int v = *(const int *) (wsi + (size_t) min(n0 + tid / 2, N - 1) * (K / 16) + k0 / 16 + 4 * (tid % 2));
        const float rd = xd[(size_t) min(t0 + tid / KB, T - 1) * (K / 32) + k0 / 32 + tid % KB];
        float rr = 0.0f;
        if (sb && tid < BN) rr = wr[(size_t) min(n0 + tid, N - 1) * (nsb + 1) + k0 / 256];
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lw[i / (KS / 16)][i % (KS / 16)] = rw[u]; }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lx[i / (KS / 16)][i % (KS / 16)] = rx[u]; }
#pragma unroll
        for (int e = 0; e < 4; ++e) lsm[4 * (tid % 2) + e][tid / 2] = (short) (int8_t) (v >> 8 * e);
        lxd[tid % KB][tid / KB] = rd;
        if (sb && tid < BN) lr[tid] = rr;
      } else {
        for (int i = tid; i < BN * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lw[r][c] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
        for (int i = tid; i < BT * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lx[r][c] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
        {   // 8 sub-scales a row: two ints a row, one a thread
            const int r = tid / 2, c = tid % 2;
            const int v = *(const int *) (wsi + (size_t) min(n0 + r, N - 1) * (K / 16) + k0 / 16 + 4 * c);
#pragma unroll
            for (int e = 0; e < 4; ++e) lsm[4 * c + e][r] = (short) (int8_t) (v >> 8 * e);
        }
        for (int i = tid; i < BT * KB; i += 256) { const int r = i / KB, c = i % KB; lxd[c][r] = xd[(size_t) min(t0 + r, T - 1) * (K / 32) + k0 / 32 + c]; }
        if (sb && tid < BN) lr[tid] = wr[(size_t) min(n0 + tid, N - 1) * (nsb + 1) + k0 / 256];
      }
        __syncthreads();
        if (sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float r = lr[rg + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] *= r;
            }
        }
#pragma unroll
        for (int b = 0; b < KB; ++b) {
            int4 x[4][2];
            float d[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { x[j][0] = lx[tg + 16 * j][2 * b]; x[j][1] = lx[tg + 16 * j][2 * b + 1]; d[j] = lxd[b][tg + 16 * j]; }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int4 w0 = lw[rg + 16 * i][2 * b], w1 = lw[rg + 16 * i][2 * b + 1];
                const int m0 = lsm[2 * b][rg + 16 * i], m1 = lsm[2 * b + 1][rg + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int s0 = 0, s1 = 0;
                    s0 = g9_sdot4(w0.x, x[j][0].x, s0, false); s0 = g9_sdot4(w0.y, x[j][0].y, s0, false);
                    s0 = g9_sdot4(w0.z, x[j][0].z, s0, false); s0 = g9_sdot4(w0.w, x[j][0].w, s0, false);
                    s1 = g9_sdot4(w1.x, x[j][1].x, s1, false); s1 = g9_sdot4(w1.y, x[j][1].y, s1, false);
                    s1 = g9_sdot4(w1.z, x[j][1].z, s1, false); s1 = g9_sdot4(w1.w, x[j][1].w, s1, false);
                    const int sm = __mul24(s0, m0) + __mul24(s1, m1);   // |sm| < 2^24 for every V3 type: exact as a float
                    acc[i][j] = fmaf((float) sm, d[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = n0 + rg + 16 * i;
        if (n >= N) continue;
        const float D = wr[(size_t) n * (nsb + 1) + nsb];
        int jj = 0;
        while (jj + 1 < so.n && n >= so.c0[jj + 1]) ++jj;
        const int64_t w = so.c0[jj + 1] - so.c0[jj];
        float * y = so.y[jj] + (n - so.c0[jj]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + tg + 16 * j;
            if (t < T) y[(int64_t) t * w] = acc[i][j] * D;
        }
    }
}

bool dq8_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: return true;
        default: return false;
    }
}
static bool dq8_s16(const V4Layout & L) {
    if (L.row && L.r4) return L.r4 >= 4;
    switch (L.type) {
#define G9_C(T) case T: return DQ8<T>::s16;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        default: return true;
    }
}
static bool dq8_min(const V4Layout & L) {
    if (L.row && L.r4) return false;
    switch (L.type) {
        case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_1: case GGML_TYPE_Q2_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: return true;
        default: return false;
    }
}
bool dq8_v3(const V4Layout & L) {   // superblock D x integer sub-scales (k_mmq3)
    if (L.K % 256) return false;
    if (L.row && L.r4) return true;
    switch (L.type) {
#define G9_C(T) case T: return DQ8D<T>::ok;
        G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K) G9_C(GGML_TYPE_IQ4_XS)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        default: return false;
    }
}
// matrix 0 of W -> int8 weights at wq (+ scales ws, SP a 32-block; mins wm if not null). V3 (wsi): int8 sub-scales a 16
// at wsi [N][K/16] and the superblock D at wsd [N][K/256] instead of ws (sp must be 2)
void dq8(const DevMat & W, int8_t * wq, float * ws, float * wm, int sp, hipStream_t st, int8_t * wsi, float * wsd) {
    const V4Layout & L = W.L;
    if (L.K % 32) throw std::runtime_error("dq8: K % 32");
    if (sp == 1 && dq8_s16(L)) throw std::runtime_error("dq8: a scale a 16 weights needs SP 2");
    if (wsi && (sp != 2 || !dq8_v3(L))) throw std::runtime_error("dq8: V3 needs SP 2 and a superblock type");
    DqP p{L.N, L.K, L.row_bytes, L.row ? (L.r4 ? 2 : 0) : 1, L.r4, L.W, L.nsb_full, L.rg_bytes, L.blck, L.bs, L.N};
    const int64_t n = L.N * (L.K / 32);
    const dim3 gr((unsigned) ((n + 255) / 256));
    const uint8_t * mat = W.mat(0);
    float * m = dq8_min(L) ? wm : nullptr;
    static const bool stg_env = !(getenv("G9_Q8W_STG") && !strcmp(getenv("G9_Q8W_STG"), "0"));   // LDS-staged k_q8w
    const bool stg = stg_env && (p.layout != 0 || p.row_bytes % 4 == 0);
    switch (L.type) {
#define G9_C(T) case T: if (stg) k_q8w<T, true><<<gr, 256, 0, st>>>(mat, p, wq, ws, m, sp, wsi, wsd); \
                        else k_q8w<T, false><<<gr, 256, 0, st>>>(mat, p, wq, ws, m, sp, wsi, wsd); break;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        default: throw std::runtime_error(std::string("dq8: type ") + ggml_type_name(L.type));
    }
}

#include "mmqk_pk.inc"

void f32_to_f16(const float * x, void * y, int64_t n, hipStream_t s) {
    k_f2h<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, n, (__half *) y, n, n);
}

#define G9_RB(x) do { rocblas_status e_ = (x); if (e_ != rocblas_status_success) \
    throw std::runtime_error(std::string("rocblas: ") + rocblas_status_to_string(e_) + " at " #x); } while (0)

hipStream_t stream_own_queue(int n) {
    int dev = 0, cu = 60;
    G9_CK(hipGetDevice(&dev));
    G9_CK(hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev));
    if (n <= 0 || n > cu) n = cu;
    uint32_t mk[2] = {0, 0};   // bit i: CU i in the driver's order, round robin over the shader engines
    for (int i = 0; i < n && i < 64; ++i) mk[i / 32] |= 1u << (i % 32);
    hipStream_t s = nullptr;
    G9_CK(hipExtStreamCreateWithCUMask(&s, 2, mk));
    return s;
}

Gemm::Gemm(hipStream_t s, bool own_queue) : st_(s) {
    rocblas_handle h;
    G9_RB(rocblas_create_handle(&h));
    G9_RB(rocblas_set_stream(h, s));
    G9_RB(rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed));   // the same bits every run (and on both cards of a split)
    h_ = h;
    prof_ = getenv("G9_GEMM_PROF") != nullptr;
    const char * skinny = getenv("G9_GEMM_SKINNY");
#ifdef G9_GFX900
    skinny_ = !skinny || !*skinny || strcmp(skinny, "0") != 0;
#else
    skinny_ = skinny && !strcmp(skinny, "1");
#endif
    const char * fused = getenv("G9_GEMM_FUSED");
    fused_ = fused && *fused && strcmp(fused, "0") != 0;
    pipe_ = getenv("G9_GEMM_SYNC") == nullptr && !prof_;
    {
#ifdef G9_GFX900
        static const int dq_cus_def = 16;
#else
        static const int dq_cus_def = 0;
#endif
        static const int dq_cus = getenv("G9_GEMM_DQ_CUS") ? atoi(getenv("G9_GEMM_DQ_CUS")) : dq_cus_def;
        // G9_GEMM_DQ_CUS set: every instance, not only the ones that ask for a queue of their own
        static const bool dq_all = getenv("G9_GEMM_DQ_CUS") != nullptr;
        if (own_queue || dq_all) sdq_ = stream_own_queue(dq_cus);
        else G9_CK(hipStreamCreateWithFlags(&sdq_, hipStreamNonBlocking));
    }
    for (int i = 0; i < 2; ++i) { G9_CK(hipEventCreateWithFlags(&ev_dq_[i], hipEventDisableTiming)); G9_CK(hipEventCreateWithFlags(&ev_mm_[i], hipEventDisableTiming)); }
}
void Gemm::set_stream(hipStream_t s) {
    st_ = s;
    if (h_ && rocblas_set_stream((rocblas_handle) h_, s) != rocblas_status_success) throw std::runtime_error("gemm: rocblas_set_stream");
}

Gemm::~Gemm() {
    if (getenv("G9_GEMM_SKINNY_TRACE")) {
        std::fprintf(stderr, "gemm: fused skinny launches %llu\n", skinny_dispatches_);
    }
    if (h_) rocblas_destroy_handle((rocblas_handle) h_);
    for (int i = 0; i < 2; ++i) { (void) hipEventDestroy(ev_dq_[i]); (void) hipEventDestroy(ev_mm_[i]); }
    if (sdq_) (void) hipStreamDestroy(sdq_);
}

static void grow(DevBuf & b, size_t bytes, hipStream_t s) {
    if (b.n >= bytes) return;
    G9_CK(hipStreamSynchronize(s));
    b.alloc(bytes);
}

size_t Gemm::Grp::bytes() const {
    const int64_t Nt = N(), K = w[0]->L.K;
    if (!i8) return (size_t) Nt * K * 2;
    if (v3) return (size_t) Nt * K + (mn ? (size_t) Nt * (K / 16) * 4 : 0) + (size_t) Nt * (K / 16) + (size_t) Nt * (K / 256) * 4 +
                   (size_t) Nt * (K / 256 + 1) * 4;
    return (size_t) Nt * K + (size_t) Nt * (K / 32) * sp * 4 + (mn ? (size_t) Nt * (K / 16) * 4 : 0);
}

void Gemm::dq_group(const Grp & g, void * dst, bool trans, hipStream_t s) {
    const int64_t Nt = g.N(), K = g.w[0]->L.K;
    if (g.i8 && g.v3) {   // [wq Nt x K][wm Nt x K/16 f32 (affine only)][wsi Nt x K/16 i8][wsd Nt x K/256][wr Nt x (K/256 + 1)]
        int8_t * wq = (int8_t *) dst;
        float * wm = (float *) (wq + (size_t) Nt * K);
        int8_t * wsi = (int8_t *) (wm + (g.mn ? (size_t) Nt * (K / 16) : 0));
        float * wsd = (float *) (wsi + (size_t) Nt * (K / 16)), * wr = wsd + (size_t) Nt * (K / 256);
        int64_t c = 0;
        for (int j = 0; j < g.n; ++j) {
            dq8(*g.w[j], wq + (size_t) c * K, nullptr, g.mn ? wm + (size_t) c * (K / 16) : nullptr, 2, s, wsi + (size_t) c * (K / 16),
                wsd + (size_t) c * (K / 256));
            c += g.w[j]->L.N;
        }
        k_wr<<<(unsigned) ((Nt + 255) / 256), 256, 0, s>>>(wsd, wr, (int) Nt, (int) (K / 256));
        return;
    }
    if (g.i8) {   // [wq Nt x K][ws Nt x K/32 sp][wm Nt x K/16]
        int8_t * wq = (int8_t *) dst;
        float * ws = (float *) (wq + (size_t) Nt * K), * wm = g.mn ? ws + (size_t) Nt * (K / 32) * g.sp : nullptr;
        int64_t c = 0;
        for (int j = 0; j < g.n; ++j) {
            dq8(*g.w[j], wq + (size_t) c * K, ws + (size_t) c * (K / 32) * g.sp, wm ? wm + (size_t) c * (K / 16) : nullptr, g.sp, s);
            c += g.w[j]->L.N;
        }
        return;
    }
    int64_t c = 0;
    for (int j = 0; j < g.n; ++j) {
        dq_f16(*g.w[j], 0, (__half *) dst + (trans ? c : c * K), trans, s, trans ? Nt : 0);
        c += g.w[j]->L.N;
    }
}

// slot i & 1 <- group i of the schedule, on the dequant stream, once GEMM i - 2 (the slot's last reader) is done
void Gemm::prefetch(int i) {
    if (!pipe_ || i >= (int) sched_.size()) return;
    const int s = i & 1;
    const Grp & g = sched_[i];
    if (g.q8v || g.fused) return;   // read in place: nothing to dequantise; caller prefetches i + 1 when it runs
    const size_t bytes = g.bytes();
    if (slot_[s].n < bytes) {   // grow: both streams idle first
        G9_CK(hipStreamSynchronize(st_)); G9_CK(hipStreamSynchronize(sdq_));
        slot_[s].alloc(bytes);
    }
    G9_CK(hipStreamWaitEvent(sdq_, ev_mm_[s], 0));
    dq_group(g, slot_[s].p, true, sdq_);
    G9_CK(hipEventRecord(ev_dq_[s], sdq_));
    slot_mat_[s] = g; slot_pos_[s] = i;
}

const void * Gemm::take(const Grp & g, bool trans, int & slot) {
    const int i = pos_++;
    cur_.push_back(g);
    slot = -1;
    if (pipe_ && trans && !off_ && slot_pos_[i & 1] == i && slot_mat_[i & 1] == g) {   // prefetched
        slot = i & 1;
        G9_CK(hipStreamWaitEvent(st_, ev_dq_[slot], 0));
        prefetch(i + 1);
        return slot_[slot].p;
    }
    // off the schedule (first chunk, or a different order): dequantise here into slot 0, no more prefetch this chunk
    if (!off_) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
    grow(slot_[0], g.bytes(), st_);
    dq_group(g, slot_[0].p, trans, st_);
    return slot_[0].p;
}

void Gemm::begin() {
    if (!cur_.empty()) sched_ = cur_;   // the order the last chunk ran its matmuls in
    cur_.clear(); pos_ = 0; off_ = false;
    slot_mat_[0] = slot_mat_[1] = Grp(); slot_pos_[0] = slot_pos_[1] = -1;
    prefetch(0);
}

static bool gemm_i8on();

void Gemm::run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt) {
#ifdef G9_GFX900
    const bool skinny_ok = skinny_force_ || !gemm_i8on() || int8_path(W);
#else
    const bool skinny_ok = skinny_force_ || int8_path(W);
#endif
    if (ldo != W.L.N && ldo >= W.L.N && skinny_ && !xjoin && skinny_ok) {
        const auto route = skinny_route(W.L, ldx, nt, skinny_force_);
        if (route != SkinnyRoute::None) {
            run_skinny(W, x, ldx, out, ldo, nt, route, st_);
            ++skinny_dispatches_;
            return;
        }
    }
    if (ldo != W.L.N) throw std::runtime_error("gemm: ldo != N");
    const DevMat * w1 = &W;
    run_multi(&w1, 1, x, ldx, &out, nt);
}

// the int8 GEMM (k_mmq / k_mmq3) needs v_dot4_i32_i8 to be fast. gfx900 (MI25) has no dot instructions (g9_dot.h emulates
// them at ~3 ALU ops a byte), but it has packed fp16 FMA, so there the default is the fp16 dequant + rocBLAS path.
// G9_GEMM_I8=1 / 0 forces either. Row-split prefill without the int8 path falls back to the float join (rs_out_i8).
static bool gemm_i8_default() {
    int dev = 0;
    hipDeviceProp_t pr;
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&pr, dev) != hipSuccess) return true;
    return strncmp(pr.gcnArchName, "gfx900", 6) != 0;
}
static bool gemm_i8on() {
    static const bool v = [] {
        const char * e = getenv("G9_GEMM_I8");
        if (e && *e) return strcmp(e, "0") != 0;
        return gemm_i8_default();
    }();
    return v;
}
// G9_GEMM_F16: the matmuls' products and sums in fp16 (v_pk_fma_f16: two a lane and clock) instead of fp32 (v_mad_mix: one), for
// K <= the value. 1: every K, 0: off. On by default on gfx900 only, the one measured (the others mostly run the int8 path).
#ifdef G9_GFX900
static constexpr long GEMM_F16 = 4096, GEMM_KC = 1024;
#else
static constexpr long GEMM_F16 = 0, GEMM_KC = 0;
#endif
static bool gemm_f16(int64_t K) {
    static const long v = getenv("G9_GEMM_F16") ? atol(getenv("G9_GEMM_F16")) : GEMM_F16;
    return v == 1 || K <= v;
}
// G9_GEMM_KC: a matmul too long for that: fp16 GEMMs of this many k each, their outputs added in fp32 (0: one fp32 GEMM)
static int64_t gemm_kc() {
    static const long v = getenv("G9_GEMM_KC") ? atol(getenv("G9_GEMM_KC")) : GEMM_KC;
    return v;
}
// G9_GEMM_HK=0: those through rocBLAS, a call a chunk, not k_gemm_hk
static bool gemm_hk(int64_t N, int64_t kc) {
    static const bool v = !getenv("G9_GEMM_HK") || atoi(getenv("G9_GEMM_HK")) != 0;
    return v && N % 2 == 0 && N <= 1024 && kc % 32 == 0;
}
// G9_GEMM_KCG: those pieces for a group of matrices too (gate + up, q + k + v); 0: a group that long is one fp32 GEMM
static bool gemm_kcg() {
    static const bool v = !getenv("G9_GEMM_KCG") || atoi(getenv("G9_GEMM_KCG")) != 0;
    return v;
}
// run_multi's Tensile solution: G9_GEMM_NN_SOL only when it is set (no gain measured on Qwen4 or Qwen3.8-27B). run_multi_h (Muse Glimmer)
// has its own default, gemm_nn_sol_h
static int gemm_nn_sol_multi() {
    static const int v = getenv("G9_GEMM_NN_SOL") ? atoi(getenv("G9_GEMM_NN_SOL")) : 0;
    return v;
}
// fp16 C[nt][N] = x[nt][K] . W[K][N], ldx between x's rows, on the Tensile solution of G9_GEMM_NN_SOL if set, else on rocBLAS's own
// choice. rocBLAS checks a forced solution against the shape (canSolve) and launches nothing when it does not fit, so what is
// remembered is the shape, not a global "off": both cards of a split then take the same kernel for the same matmul.
static void gemm16_nn(rocblas_handle h, int64_t N, int nt, int64_t K, const __half * w, const __half * x, int64_t ldx, void * o) {
    const uint16_t ah = 0x3C00, bh = 0;
    auto call = [&](rocblas_gemm_algo algo, int sol) {
        return rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &ah, w,
            rocblas_datatype_f16_r, (rocblas_int) N, x, rocblas_datatype_f16_r, (rocblas_int) ldx, &bh, o, rocblas_datatype_f16_r, (rocblas_int) N,
            o, rocblas_datatype_f16_r, (rocblas_int) N, rocblas_datatype_f16_r, algo, sol, 0);
    };
    const int sol = gemm_nn_sol_multi();
    if (sol > 0 && nt >= 64 && (nt & 3) == 0 && N >= 2048) {   // N = 1024: the solution is slower than rocBLAS's choice (0.85)
        static std::mutex mu;
        static std::set<std::tuple<int64_t, int, int64_t>> bad;
        const auto key = std::make_tuple(N, nt, K);
        bool ok;
        { std::lock_guard<std::mutex> lk(mu); ok = !bad.count(key); }
        if (ok) {
            if (call(rocblas_gemm_algo_solution_index, sol) == rocblas_status_success) return;
            std::lock_guard<std::mutex> lk(mu);
            bad.insert(key);
        }
    }
    G9_RB(call(rocblas_gemm_algo_standard, 0));
}
bool Gemm::int8_path(const DevMat & W) { return gemm_i8on() && W.L.K % 128 == 0 && dq8_supported(W.L.type); }

void Gemm::run_multi(const DevMat * const * W, int nw, const float * x, int64_t ldx, float * const * out, int nt) {
    if (nw < 1 || nw > 4) throw std::runtime_error("gemm: 1 .. 4 matrices");
    Grp g; g.n = nw;
    g.i8 = gemm_i8on() && W[0]->L.K % 128 == 0;
    for (int j = 0; j < nw; ++j) {
        g.w[j] = W[j];
        if (W[j]->L.K != W[0]->L.K) throw std::runtime_error("gemm: K differs in a group");
        g.i8 = g.i8 && dq8_supported(W[j]->L.type);
    }
    // Benchmark controls can force a route. Normal dispatch admits the
    // entire group against the crossover table before any launch.
#ifdef G9_GFX900
    const bool skinny_ok = skinny_force_ || !gemm_i8on() || g.i8;
#else
    const bool skinny_ok = skinny_force_ || g.i8;
#endif
    if (skinny_ && !xjoin && skinny_ok) {
        SkinnyRoute routes[4];
        bool supported = true;
        for (int j = 0; j < nw; ++j) {
            routes[j] = skinny_route(W[j]->L, ldx, nt, skinny_force_);
            supported &= routes[j] != SkinnyRoute::None;
        }
        if (supported) {
            for (int j = 0; j < nw; ++j) run_skinny(*W[j], x, ldx, out[j], W[j]->L.N, nt, routes[j], st_);
            skinny_dispatches_ += nw;
            return;
        }
    }
    if (g.i8)
        for (int j = 0; j < nw; ++j) { if (dq8_s16(W[j]->L)) g.sp = 2; if (dq8_min(W[j]->L)) g.mn = true; }
    static const bool v3on = !(getenv("G9_GEMM_V3") && !strcmp(getenv("G9_GEMM_V3"), "0"));   // per-16 groups on k_mmq3
    if (g.i8 && g.sp == 2 && v3on) {
        g.v3 = true;
        for (int j = 0; j < nw; ++j) g.v3 = g.v3 && dq8_v3(W[j]->L);
    }
    static const bool q8von = !(getenv("G9_MMQ_Q8V") && !strcmp(getenv("G9_MMQ_Q8V"), "0"));   // Q8_0 v4 read in k_mmq
    if (g.i8 && !g.v3 && g.sp == 1 && !g.mn && q8von) {
        g.q8v = true;
        for (int j = 0; j < nw; ++j) {
            const V4Layout & L = W[j]->L;
            g.q8v = g.q8v && L.type == GGML_TYPE_Q8_0 && !L.row && L.g == 2 && L.W == 17 && L.rem == 0 && L.K % 128 == 0;
        }
    }
    const int64_t N = g.N(), K = W[0]->L.K;
    static const bool f32out = getenv("G9_GEMM_OUT") && !strcmp(getenv("G9_GEMM_OUT"), "f32");
    static const bool notrans = getenv("G9_GEMM_NT") != nullptr;   // weights [N][K] (T, N GEMM) instead of [K][N] (N, N)
    if (f32out && nw > 1) throw std::runtime_error("gemm: G9_GEMM_OUT=f32 with a group");
    if (g.i8) { run_i8(g, x, ldx, out, nt); return; }
    if (xjoin) throw std::runtime_error("gemm: a split input needs the int8 path");
    if (fused_) {
        bool ok = true;
        for (int j = 0; j < nw; ++j) ok = ok && fused_f16::supported_mat(W[j]->L);
        if (ok) {
            g.fused = true;
            hipEvent_t e0 = nullptr, e2 = nullptr;
            if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
            const int i = pos_++;
            cur_.push_back(g);
            if (pipe_ && !off_ && i < (int) sched_.size() && sched_[i] == g) prefetch(i + 1);
            else if (!off_ && slot_pos_[i & 1] == i) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
            void * out_ptrs[4];
            int64_t ldos[4];
            for (int j = 0; j < nw; ++j) { out_ptrs[j] = out[j]; ldos[j] = W[j]->L.N; }
            fused_f16::run<false>(W, nw, x, ldx, out_ptrs, ldos, nt, 0, st_);
            if (prof_) {
                G9_CK(hipEventRecord(e2, st_)); G9_CK(hipEventSynchronize(e2));
                float t2; G9_CK(hipEventElapsedTime(&t2, e0, e2));
                mm_ms += t2;
                (void) hipEventDestroy(e0); (void) hipEventDestroy(e2);
            }
            return;
        }
    }
    grow(xh_, (size_t) nt * K * 2, st_);
    if (!f32out) grow(oh_, (size_t) nt * N * 2, st_);
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
    const int64_t nx = (int64_t) nt * K;
    if (pf_fast() && K % 4 == 0 && nt <= 65535) k_f2h4<<<dim3((unsigned) ((K + 1023) / 1024), (unsigned) nt), 256, 0, st_>>>(x, ldx, xh_.as<__half>(), K, (int) K);
    else k_f2h<<<(unsigned) ((nx + 255) / 256), 256, 0, st_>>>(x, ldx, xh_.as<__half>(), K, nx);
    int slot = -1;
    const void * wp = take(g, !notrans, slot);
    if (prof_) G9_CK(hipEventRecord(e1, st_));
    const float a = 1.0f, b = 0.0f;
    const rocblas_operation opA = notrans ? rocblas_operation_transpose : rocblas_operation_none;
    const rocblas_int lda = notrans ? (rocblas_int) K : (rocblas_int) N;
    rocblas_handle h = (rocblas_handle) h_;
    if (f32out)
        G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &a, wp, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, &b, out[0], rocblas_datatype_f32_r, (rocblas_int) N, out[0], rocblas_datatype_f32_r,
            (rocblas_int) N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    else if (const int64_t kc = gemm_kc(); kc > 0 && !gemm_f16(K) && K > kc && K % kc == 0 && (nw == 1 || gemm_kcg()) && !notrans) {
        const int nc = (int) (K / kc);
        const int64_t ps = (int64_t) nt * N;
        if (nw == 1) grow(oh_, (size_t) nc * ps * 2, st_);
        if (nw > 1) {
            SplitOut so{};
            so.n = nw; so.c0[0] = 0;
            for (int j = 0; j < nw; ++j) { so.y[j] = out[j]; so.c0[j + 1] = so.c0[j] + W[j]->L.N; }
            for (int c = 0; c < nc; ++c) {
                gemm16_nn(h, N, nt, kc, (const __half *) wp + c * kc * N, xh_.as<__half>() + c * kc, K, oh_.p);
                k_h2f_acc<<<(unsigned) ((ps + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, so, ps, c > 0);
            }
        }
        else if (gemm_hk(N, kc)) k_gemm_hk<<<dim3((unsigned) ((N + 95) / 96), (unsigned) ((nt + 63) / 64), (unsigned) nc), 256, 0, st_>>>((const __half *) wp, xh_.as<__half>(), (int) N, (int) K, nt, (int) kc, oh_.as<__half>());
        else for (int c = 0; c < nc; ++c)
            gemm16_nn(h, N, nt, kc, (const __half *) wp + c * kc * N, xh_.as<__half>() + c * kc, K, oh_.as<__half>() + c * ps);
        if (nw == 1) k_h2f_sum<<<(unsigned) ((ps + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), ps, nc, out[0], ps);
    }
    else {
        const uint16_t ah = 0x3C00, bh = 0;   // 1, 0 in fp16: rocBLAS reads alpha and beta in the compute type
        const bool f16c = gemm_f16(K);
        const void * pa = f16c ? (const void *) &ah : &a, * pb = f16c ? (const void *) &bh : &b;
        if (f16c && !notrans) gemm16_nn(h, N, nt, K, (const __half *) wp, xh_.as<__half>(), K, oh_.p);
        else G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, pa, wp, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, pb, oh_.p, rocblas_datatype_f16_r, (rocblas_int) N, oh_.p, rocblas_datatype_f16_r,
            (rocblas_int) N, f16c ? rocblas_datatype_f16_r : rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        const int64_t no = (int64_t) nt * N;
        bool f4 = pf_fast() && nt <= 65535;
        for (int j = 0; j < nw; ++j) f4 = f4 && W[j]->L.N % 4 == 0;
        if (f4) {
            int64_t c = 0;
            for (int j = 0; j < nw; ++j) {
                const int64_t Nj = W[j]->L.N;
                k_h2f4<<<dim3((unsigned) ((Nj + 1023) / 1024), (unsigned) nt), 256, 0, st_>>>(oh_.as<__half>() + c, N, out[j], Nj, (int) Nj);
                c += Nj;
            }
        } else if (nw == 1) k_h2f<<<(unsigned) ((no + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, out[0], N, no);
        else {
            SplitOut so{};
            so.n = nw; so.c0[0] = 0;
            for (int j = 0; j < nw; ++j) { so.y[j] = out[j]; so.c0[j + 1] = so.c0[j] + W[j]->L.N; }
            k_h2f_split<<<(unsigned) ((no + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, so, no);
        }
    }
    // slot 0 on the off path too: a later prefetch into it (the next chunk's begin) must wait for this read
    G9_CK(hipEventRecord(ev_mm_[slot >= 0 ? slot : 0], st_));
    if (prof_) {
        G9_CK(hipEventRecord(e2, st_)); G9_CK(hipEventSynchronize(e2));
        float t1, t2; G9_CK(hipEventElapsedTime(&t1, e0, e1)); G9_CK(hipEventElapsedTime(&t2, e1, e2));
        dq_ms += t1; mm_ms += t2;
        (void) hipEventDestroy(e0); (void) hipEventDestroy(e1); (void) hipEventDestroy(e2);
    }
}


// gfx900 (ROCm 6.3.4): Tensile NN solution 603980426 hits 18.2-20+ TF across ffngu/ffndn/qkvg/Wo with zero transpose
// (ABBA pp1024 on dual MI25s: 559.5 tok/s uncapped vs 546.5 tok/s capped at 16384). G9_GEMM_NN_MAXN caps N if set (>0; 0: any).
static int gemm_nn_sol_h() {
#ifdef G9_GFX900
    static const int v = getenv("G9_GEMM_NN_SOL") ? atoi(getenv("G9_GEMM_NN_SOL")) : 603980426;
#else
    static const int v = getenv("G9_GEMM_NN_SOL") ? atoi(getenv("G9_GEMM_NN_SOL")) : 0;
#endif
    return v;
}
static bool gemm_nn_width(int64_t N) {
    static const long mx = getenv("G9_GEMM_NN_MAXN") ? atol(getenv("G9_GEMM_NN_MAXN")) : 0;
    return mx <= 0 || N <= mx;
}
// the shapes rocBLAS refused that solution for (it launched nothing): only they fall back. The two ranks' threads share it
struct NnRefused {
    std::mutex mu;
    std::set<std::tuple<int64_t, int, int64_t>> s;
    bool has(int64_t N, int nt, int64_t K) { std::lock_guard<std::mutex> l(mu); return s.count(std::make_tuple(N, nt, K)) != 0; }
    void add(int64_t N, int nt, int64_t K) { std::lock_guard<std::mutex> l(mu); s.insert(std::make_tuple(N, nt, K)); }
};
static NnRefused g_nn_refused;

bool Gemm::wants_nt_h(int64_t N, int64_t K, int nt) {
#ifdef G9_GFX900
    static const int btrans_def = 1;
#else
    static const int btrans_def = 0;
#endif
    static const int btrans_env = getenv("G9_GEMM_BTRANS") ? atoi(getenv("G9_GEMM_BTRANS")) : btrans_def;
    const bool f16c = gemm_f16(K);
    if (!f16c || (nt & 3) != 0) return false;
    // N past G9_GEMM_NN_MAXN stays on NN too (rocBLAS's own choice); a shape the solution was refused for may go NT
    if (btrans_env != 2 && gemm_nn_sol_h() > 0 && !g_nn_refused.has(N, nt, K)) return false;
    return btrans_env == 2 || (btrans_env == 1 && nt >= 32 && N <= 20480 && (nt <= 1536 || N > 12288) && !(K <= 2048 && nt >= 1024));
}

void Gemm::run_h(const DevMat & W, const void * x, void * out, int nt, bool x_trans) {
    const DevMat * w1 = &W;
    run_multi_h(&w1, 1, x, out, nt, x_trans);
}

void Gemm::run_multi_h(const DevMat * const * W, int nw, const void * x, void * out, int nt, bool x_trans) {
    if (nw < 1 || nw > 4) throw std::runtime_error("gemm: 1 .. 4 matrices");
    Grp g; g.n = nw;
    for (int j = 0; j < nw; ++j) {
        g.w[j] = W[j];
        if (W[j]->L.K != W[0]->L.K) throw std::runtime_error("gemm: K differs in a group");
    }
    const int64_t N = g.N(), K = W[0]->L.K, ps = (int64_t) nt * N;
    if (fused_) {
        bool ok = true;
        for (int j = 0; j < nw; ++j) ok = ok && fused_f16::supported_mat(W[j]->L);
        if (ok) {
            g.fused = true;
            const int i = pos_++;
            cur_.push_back(g);
            if (pipe_ && !off_ && i < (int) sched_.size() && sched_[i] == g) prefetch(i + 1);
            else if (!off_ && slot_pos_[i & 1] == i) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
            void * out_ptrs[4];
            int64_t ldos[4];
            int64_t col = 0;
            for (int j = 0; j < nw; ++j) {
                out_ptrs[j] = (__half *) out + col;
                ldos[j] = N;
                col += W[j]->L.N;
            }
            fused_f16::run<true>(W, nw, x, x_trans ? nt : K, out_ptrs, ldos, nt, x_trans ? 1 : 0, st_);
            return;
        }
    }
    int slot = -1;
    const __half * wp = (const __half *) take(g, true, slot), * xh = (const __half *) x;
    const uint16_t ah = 0x3C00, bh = 0;
    const float a = 1.0f, b = 0.0f;
    const int64_t kc = gemm_kc();
    const bool f16c = gemm_f16(K), ch = !f16c && kc > 0 && K > kc && K % kc == 0 && nw == 1;
    const int nc = ch ? (int) (K / kc) : 1;
    const int64_t kk = K / nc;
    bool ran_nn_sol = false;
    const int nn_sol = gemm_nn_sol_h();
    if (!ch && f16c && !x_trans && nn_sol > 0 && gemm_nn_width(N) && nt >= 64 && (nt & 3) == 0 && !g_nn_refused.has(N, nt, K) && !wants_nt_h(N, K, nt)) {
        const rocblas_status st_sol = rocblas_gemm_ex((rocblas_handle) h_, rocblas_operation_none, rocblas_operation_none,
            (rocblas_int) N, nt, (rocblas_int) K, &ah, wp, rocblas_datatype_f16_r, (rocblas_int) N, xh, rocblas_datatype_f16_r, (rocblas_int) K,
            &bh, out, rocblas_datatype_f16_r, (rocblas_int) N, out, rocblas_datatype_f16_r, (rocblas_int) N,
            rocblas_datatype_f16_r, rocblas_gemm_algo_solution_index, nn_sol, 0);
        if (st_sol == rocblas_status_success) ran_nn_sol = true;
        else g_nn_refused.add(N, nt, K);   // not for this shape (or this ROCm / GPU): it falls back below, the others keep it
    }
    const bool use_nt = !ran_nn_sol && !ch && (x_trans || wants_nt_h(N, K, nt));
    if (ch) grow(oh_, (size_t) nc * ps * 2, st_);
    if (ran_nn_sol) {
        // already executed above
    } else if (use_nt) {
        const void * xb = xh;
        if (!x_trans) {
            grow(xh_, (size_t) nt * K * 2, st_);
            h_trans(xh, xh_.p, nt, (int) K, st_);
            xb = xh_.p;
        }
        G9_RB(rocblas_gemm_ex((rocblas_handle) h_, rocblas_operation_none, rocblas_operation_transpose, (rocblas_int) N, nt, (rocblas_int) K,
            &ah, wp, rocblas_datatype_f16_r, (rocblas_int) N, xb, rocblas_datatype_f16_r, nt,
            &bh, out, rocblas_datatype_f16_r, (rocblas_int) N, out, rocblas_datatype_f16_r, (rocblas_int) N,
            rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0));
    } else if (ch && gemm_hk(N, kc)) k_gemm_hk<<<dim3((unsigned) ((N + 95) / 96), (unsigned) ((nt + 63) / 64), (unsigned) nc), 256, 0, st_>>>(wp, xh, (int) N, (int) K, nt, (int) kc, oh_.as<__half>());
    else for (int c = 0; c < nc; ++c) {
        void * o = ch ? oh_.as<__half>() + c * ps : (__half *) out;
        const bool h16 = f16c || ch;
        G9_RB(rocblas_gemm_ex((rocblas_handle) h_, rocblas_operation_none, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) kk,
            h16 ? (const void *) &ah : &a, wp + c * kk * N, rocblas_datatype_f16_r, (rocblas_int) N, xh + c * kk, rocblas_datatype_f16_r, (rocblas_int) K,
            h16 ? (const void *) &bh : &b, o, rocblas_datatype_f16_r, (rocblas_int) N, o, rocblas_datatype_f16_r, (rocblas_int) N,
            h16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    }
    if (ch) k_h2h_sum<<<(unsigned) ((ps + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), ps, nc, (__half *) out, ps);
    G9_CK(hipEventRecord(ev_mm_[slot >= 0 ? slot : 0], st_));
}

void Gemm::run_i8(const Grp & g, const float * x, int64_t ldx, float * const * out, int nt) {
    const int64_t N = g.N(), K = g.w[0]->L.K;
    const size_t xqb = (size_t) nt * K, xdb = (size_t) nt * (K / 32) * 4, xsb = g.mn ? (size_t) nt * (K / 16) * 4 : 0;
    grow(qx_, xqb + xdb + xsb + 64, st_);
    int8_t * xq = qx_.as<int8_t>();
    float * xd = (float *) (xq + xqb), * xs = g.mn ? (float *) ((uint8_t *) xd + xdb) : nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
    const int64_t nb = (int64_t) nt * (K / 32);
    if (xjoin) {
        grow(qh_, (xqb + xdb + xsb) / 2 + 64, st_);
        int8_t * hq = qh_.as<int8_t>();
        float * hd = (float *) (hq + xqb / 2), * hs = g.mn ? (float *) ((uint8_t *) hd + xdb / 2) : nullptr;
        k_qx<<<(unsigned) ((nb / 2 + 255) / 256), 256, 0, st_>>>(x, K / 2, K / 2, nb / 2, hq, hd, hs);
        const int nr = (int) (nt * (K / 2 / xj_kd));
        xjoin(hq, xq, xj_kd / 4, nr);
        xjoin(hd, xd, xj_kd / 32, nr);
        if (g.mn) xjoin(hs, xs, xj_kd / 16, nr);
    } else
    k_qx<<<(unsigned) ((nb + 255) / 256), 256, 0, st_>>>(x, ldx, K, nb, xq, xd, xs);
    const int i = pos_++;
    cur_.push_back(g);
    const void * wp = nullptr;
    int slot = -1;
    if (g.q8v) {   // no slot: matmul i + 1's weights may go into slot (i + 1) & 1 now (its last reader, i - 1, is queued)
        if (pipe_ && !off_ && i < (int) sched_.size() && sched_[i] == g) prefetch(i + 1);
    } else if (pipe_ && !off_ && slot_pos_[i & 1] == i && slot_mat_[i & 1] == g) {   // prefetched
        slot = i & 1;
        G9_CK(hipStreamWaitEvent(st_, ev_dq_[slot], 0));
        wp = slot_[slot].p;
        prefetch(i + 1);
    } else {
        if (!off_) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
        grow(slot_[0], g.bytes(), st_);
        dq_group(g, slot_[0].p, true, st_);
        wp = slot_[0].p;
    }
    if (prof_) G9_CK(hipEventRecord(e1, st_));
    const int8_t * wq = (const int8_t *) wp;
    const float * ws = wq ? (const float *) (wq + (size_t) N * K) : nullptr, * wm = !ws || g.v3 ? ws : ws + (size_t) N * (K / 32) * g.sp;
    Q8Src q8{};
    if (g.q8v) {
        q8.n = g.n; q8.c0[0] = 0;
        for (int j = 0; j < g.n; ++j) { q8.base[j] = g.w[j]->mat(0); q8.rg_bytes[j] = g.w[j]->L.rg_bytes; q8.c0[j + 1] = q8.c0[j] + g.w[j]->L.N; }
    }
    SplitOut so{};
    so.n = g.n; so.c0[0] = 0;
    for (int j = 0; j < g.n; ++j) { so.y[j] = out[j]; so.c0[j + 1] = so.c0[j] + g.w[j]->L.N; }
    static const bool ld = !(getenv("G9_MMQ_LD") && !strcmp(getenv("G9_MMQ_LD"), "0"));     // slice loads in flight
    static const int swz = !(getenv("G9_MMQ_SWZ") && !strcmp(getenv("G9_MMQ_SWZ"), "0"));   // token tiles fastest
    const unsigned gx = (unsigned) ((N + 127) / 128), gy = (unsigned) ((nt + 63) / 64);
    const dim3 gr = swz ? dim3(gx * gy) : dim3(gx, gy);
    // split-K (k_mmq only): tune gks (type/NxK), else G9_GEMM_KS (1 = off), else double ks while the grid is under two
    // rounds of resident blocks (2 a CU) and each split keeps >= 2 k-steps of 128
    int ks = 1, kc = (int) K;
    if (!g.v3) {
        static const int ks_env = getenv("G9_GEMM_KS") ? atoi(getenv("G9_GEMM_KS")) : -1;
        static int slots = 0;
        if (!slots) { int dev = 0, cu = 60; (void) hipGetDevice(&dev); (void) hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev); slots = 2 * cu; }
        int64_t Nf = 0;   // the whole matrices' rows (row split: a cut one sums in the same order)
        for (int j = 0; j < g.n; ++j) Nf += g.w[j]->L.Nf();
        const int64_t gf = (Nf + 127) / 128;
        const int nsl = (int) (K / 128), tk = tune_get(TUNE_GKS, g.w[0]->L.type, Nf, K);
        if (tk >= 1) ks = tk;
        else if (ks_env >= 1) ks = ks_env;
        else while (gf * gy * ks < 2 * slots && ks < 16 && nsl / (2 * ks) >= 2) ks *= 2;
        ks = std::max(1, std::min(ks, std::min(nsl, 16)));
        if (ks > 1) { const int spl = (nsl + ks - 1) / ks; kc = spl * 128; ks = (nsl + spl - 1) / spl; }
    }
    float * part = nullptr;
    if (ks > 1) { grow(part_, (size_t) ks * nt * N * 4, st_); part = part_.as<float>(); }
    const dim3 grk(gr.x, gr.y, (unsigned) ks);
    if (g.v3) {
        const int8_t * wsi = (const int8_t *) (ws + (g.mn ? (size_t) N * (K / 16) : 0));
        const float * wr = (const float *) (wsi + (size_t) N * (K / 16)) + (size_t) N * (K / 256);
        if (ld) k_mmq3<true><<<gr, 256, 0, st_>>>(wq, wsi, wr, xq, xd, so, (int) N, (int) K, nt, swz);
        else k_mmq3<false><<<gr, 256, 0, st_>>>(wq, wsi, wr, xq, xd, so, (int) N, (int) K, nt, swz);
    } else if (g.q8v) {
        k_mmq<1, true, true><<<grk, 256, 0, st_>>>(nullptr, nullptr, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
    } else if (g.sp == 2) {
        if (ld) k_mmq<2, true><<<grk, 256, 0, st_>>>(wq, ws, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
        else k_mmq<2, false><<<grk, 256, 0, st_>>>(wq, ws, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
    } else {
        if (ld) k_mmq<1, true><<<grk, 256, 0, st_>>>(wq, ws, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
        else k_mmq<1, false><<<grk, 256, 0, st_>>>(wq, ws, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8);
    }
    if (part) k_mmq_red<<<(unsigned) (((int64_t) N * nt + 255) / 256), 256, 0, st_>>>(part, ks, (int) N, nt, so);
    if (g.mn) {   // + sum_k16 wm[n][k16] xs[t][k16], per affine member
        rocblas_handle h = (rocblas_handle) h_;
        const float one = 1.0f;
        for (int j = 0; j < g.n; ++j) {
            if (!dq8_min(g.w[j]->L)) continue;
            const int Nj = (int) g.w[j]->L.N, K16 = (int) (K / 16);
            G9_RB(rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, Nj, nt, K16, &one, wm + (size_t) so.c0[j] * K16, K16,
                                xs, K16, &one, out[j], Nj));
        }
    }
    // slot 0 on the off path too: a later prefetch into it (the next chunk's begin) must wait for this read
    if (!g.q8v) G9_CK(hipEventRecord(ev_mm_[slot >= 0 ? slot : 0], st_));   // q8v read no slot
    if (prof_) {
        G9_CK(hipEventRecord(e2, st_)); G9_CK(hipEventSynchronize(e2));
        float t1, t2; G9_CK(hipEventElapsedTime(&t1, e0, e1)); G9_CK(hipEventElapsedTime(&t2, e1, e2));
        dq_ms += t1; mm_ms += t2;
        (void) hipEventDestroy(e0); (void) hipEventDestroy(e1); (void) hipEventDestroy(e2);
    }
}

// ---- prefill attention (ruby) ----
// qh[r][d], r = (tk - t0) * G + j: query head g * G + j of token tk
__global__ void k_attn_q2h(const float * __restrict__ q, __half * __restrict__ qh, int t0, int rows, int G, int g, int n_head, int hd) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * hd) return;
    const int r = (int) (i / hd), d = (int) (i % hd), tk = t0 + r / G, j = r % G;
    qh[i] = __float2half(q[((int64_t) tk * n_head + g * G + j) * hd + d]);
}
// row r: keys 0 .. pbase + tk; p = exp(s - max) / sum (fp16), 0 past the causal edge (up to nk)
__global__ void __launch_bounds__(256) k_attn_softmax(const float * __restrict__ S, __half * __restrict__ P, int nk, int pbase, int t0, int G) {
    __shared__ float red[4];
    const int r = blockIdx.x, t = threadIdx.x;
    const int nv = pbase + t0 + r / G + 1;
    const float * s = S + (int64_t) r * nk;
    __half * p = P + (int64_t) r * nk;
    float m = -INFINITY;
    for (int k = t; k < nv; k += 256) m = fmaxf(m, s[k]);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    if ((t & 63) == 0) red[t / 64] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float sum = 0.0f;
    for (int k = t; k < nv; k += 256) sum += expf(s[k] - m);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
    if ((t & 63) == 0) red[t / 64] = sum;
    __syncthreads();
    const float inv = 1.0f / (red[0] + red[1] + red[2] + red[3]);
    for (int k = t; k < nk; k += 256) p[k] = __float2half(k < nv ? expf(s[k] - m) * inv : 0.0f);
}
__global__ void k_attn_gate(const float * __restrict__ O, const float * __restrict__ gate, float * __restrict__ ao, int t0, int rows,
                            int G, int g, int n_head, int hd) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * hd) return;
    const int r = (int) (i / hd), d = (int) (i % hd), tk = t0 + r / G, j = r % G;
    const int64_t o = ((int64_t) tk * n_head + g * G + j) * hd + d;
    ao[o] = gate ? O[i] * (1.0f / (1.0f + expf(-gate[o]))) : O[i];   // no gate (plain attention): the output as is
}

// ---- FlashAttention-2 prefill (G9_PF_FA2): Muse Glimmer's k_gl_flash_attn (glimmer.hip) for heads of 256 and any group size.
// A block is 64 query rows of one kv head (row r = token * G + head of the group) against its own causal keys, 64 at a time: the
// scores, a running softmax and P . V all in LDS, so neither S nor P is ever written and nothing past the diagonal is computed.
// Products are v_pk_fma_f16 (two a lane and clock); the scores go to fp32 every 128 dimensions, P . V every 64 keys. 44 KB of LDS:
// one block a CU, 4 waves, so the keys and values are asked for one stage ahead.
#ifdef G9_GFX900
static __device__ __forceinline__ void fa_fma(uint32_t & c, uint32_t a0, uint32_t a1, uint32_t b) {   // c += a0 b.lo + a1 b.hi
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_fma_f16 %0, %1, %3, %0 op_sel:[0,0,0] op_sel_hi:[1,0,1]\n\tv_pk_fma_f16 %0, %2, %3, %0 op_sel:[0,1,0] op_sel_hi:[1,1,1]" : "+&v"(c) : "v"(a0), "v"(a1), "v"(b));
#endif
}
constexpr int FA_HD = 256, FA_BR = 64, FA_BC = 64;
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(1)))
k_attn_fa2(const float * __restrict__ Q, const __half * __restrict__ K, const __half * __restrict__ V, const float * __restrict__ gate,
           float * __restrict__ ao, int nt, int pbase, int n_head, int G, int64_t kvrow, float scale) {
    constexpr int HD = FA_HD, BR = FA_BR, BC = FA_BC;
    __shared__ uint4 qs[HD / 2][16];   // 32 KB: [dimension pair][wave * 4 + b] = 4 rows
    __shared__ uint4 ps[BC / 2][16];   //  8 KB: [key pair][wave * 4 + b] = 4 rows
    __shared__ uint4 kvs[256];         //  4 KB: K as halves [32 dimensions][64 keys], then V [8 keys][256]
    const int tid = threadIdx.x, wv = tid >> 6, lane = tid & 63, a = lane & 15, b = lane >> 4, wb = wv * 4 + b;
    const int r0 = ((int) gridDim.x - 1 - (int) blockIdx.x) * BR, g = blockIdx.y, rows = G * nt;   // the blocks with the most keys first
    const __half * const Kg = K + (int64_t) g * HD, * const Vg = V + (int64_t) g * HD;
    auto qrow = [&](int gr) { return ((int64_t) (gr / G) * n_head + g * G + gr % G) * HD; };
    {
        const int rl = tid >> 4, c4 = tid & 15;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int gr = r0 + u * 16 + rl;
            const float4 * const q = (const float4 *) (Q + qrow(min(gr, rows - 1)));
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float4 v = q[e * 16 + c4];
                const int d2 = (e * 16 + c4) * 2, m = rl >> 2, w = u * 4 + (rl & 3);
                ((uint32_t *) &qs[d2][w])[m]     = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x * scale, v.y * scale));
                ((uint32_t *) &qs[d2 + 1][w])[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.z * scale, v.w * scale));
            }
        }
    }
    const int k_end = pbase + min(nt - 1, (r0 + BR - 1) / G) + 1;
    int hi[4];   // the last key of this lane's 4 rows
    float O[4][16], mr[4], lr[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        hi[m] = pbase + min(rows - 1, r0 + wv * 16 + b + 4 * m) / G;
        mr[m] = -3e30f; lr[m] = 0.0f;
#pragma unroll
        for (int d = 0; d < 16; ++d) O[m][d] = 0.0f;
    }
    constexpr float LOG2E = 1.4426950408889634f;
    const int kk = tid >> 2, kc = tid & 3, vk = tid >> 5, vc = tid & 31;
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    auto fk = [&](int k0, int d0) { return k0 + kk < k_end ? *(const uint4 *) (Kg + (int64_t) (k0 + kk) * kvrow + d0 + kc * 8) : z4; };
    auto fv = [&](int k) { return k + vk < k_end ? ((const uint4 *) (Vg + (int64_t) (k + vk) * kvrow))[vc] : z4; };
    uint4 kn = fk(0, 0);
#pragma clang loop unroll(disable)
    for (int k0 = 0; k0 < k_end; k0 += BC) {
        float s[4][4] = {};
        uint32_t as[2][4] = {};
        uint4 vn;
#pragma clang loop unroll(disable)
        for (int d0 = 0; d0 < HD; d0 += 32) {
            g9_lsync();
            uint16_t * const kh = (uint16_t *) kvs + kc * 512 + kk;
            kh[0]   = (uint16_t) kn.x; kh[64]  = (uint16_t) (kn.x >> 16); kh[128] = (uint16_t) kn.y; kh[192] = (uint16_t) (kn.y >> 16);
            kh[256] = (uint16_t) kn.z; kh[320] = (uint16_t) (kn.z >> 16); kh[384] = (uint16_t) kn.w; kh[448] = (uint16_t) (kn.w >> 16);
            g9_lsync();
            if (d0 + 32 < HD) kn = fk(k0, d0 + 32); else vn = fv(k0);
            const uint2 * const k2 = (const uint2 *) kvs + a;
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                const uint2 x0 = k2[2 * h * 16], x1 = k2[(2 * h + 1) * 16];
                const uint4 q = qs[(d0 >> 1) + h][wb];
                fa_fma(as[0][0], x0.x, x1.x, q.x); fa_fma(as[1][0], x0.y, x1.y, q.x);
                fa_fma(as[0][1], x0.x, x1.x, q.y); fa_fma(as[1][1], x0.y, x1.y, q.y);
                fa_fma(as[0][2], x0.x, x1.x, q.z); fa_fma(as[1][2], x0.y, x1.y, q.z);
                fa_fma(as[0][3], x0.x, x1.x, q.w); fa_fma(as[1][3], x0.y, x1.y, q.w);
            }
            if ((d0 & 127) == 96) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float2 u = __half22float2(__builtin_bit_cast(__half2, as[0][m])), v = __half22float2(__builtin_bit_cast(__half2, as[1][m]));
                    s[m][0] += u.x; s[m][1] += u.y; s[m][2] += v.x; s[m][3] += v.y;
                    as[0][m] = as[1][m] = 0u;
                }
            }
        }
        const int c0 = k0 + 4 * a;
        uint32_t pl[4], ph[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float mt = -3e30f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { if (c0 + j > hi[m]) s[m][j] = -3e30f; mt = fmaxf(mt, s[m][j]); }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 16));
            const float mo = mr[m], mn = fmaxf(mo, mt), corr = mo < -1e29f ? 0.0f : exp2f((mo - mn) * LOG2E);
            float e[4], ls = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { e[j] = s[m][j] > -1e29f ? exp2f((s[m][j] - mn) * LOG2E) : 0.0f; ls += e[j]; }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 16);
            lr[m] = lr[m] * corr + ls; mr[m] = mn;
#pragma unroll
            for (int d = 0; d < 16; ++d) O[m][d] *= corr;
            pl[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e[0], e[1])); ph[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e[2], e[3]));
        }
        ps[2 * a][wb] = make_uint4(pl[0], pl[1], pl[2], pl[3]); ps[2 * a + 1][wb] = make_uint4(ph[0], ph[1], ph[2], ph[3]);
        uint32_t ov[8][4] = {};
#pragma clang loop unroll(disable)
        for (int k = 0; k < BC; k += 8) {
            g9_lsync();
            kvs[tid] = vn;
            g9_lsync();
            if (k + 8 < BC) vn = fv(k0 + k + 8); else kn = fk(k0 + BC, 0);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint4 p = ps[(k >> 1) + h][wb];
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint4 x0 = kvs[2 * h * 32 + 2 * a + c], x1 = kvs[(2 * h + 1) * 32 + 2 * a + c];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const uint32_t pm = m == 0 ? p.x : m == 1 ? p.y : m == 2 ? p.z : p.w;
                        fa_fma(ov[4 * c][m], x0.x, x1.x, pm); fa_fma(ov[4 * c + 1][m], x0.y, x1.y, pm);
                        fa_fma(ov[4 * c + 2][m], x0.z, x1.z, pm); fa_fma(ov[4 * c + 3][m], x0.w, x1.w, pm);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int n = 0; n < 8; ++n) { const float2 f = __half22float2(__builtin_bit_cast(__half2, ov[n][m])); O[m][2 * n] += f.x; O[m][2 * n + 1] += f.y; }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int gr = r0 + wv * 16 + b + 4 * m;
        if (gr >= rows) continue;
        const int64_t o = qrow(gr) + 16 * a;
        const float inv = 1.0f / lr[m];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float4 v = make_float4(O[m][4 * c] * inv, O[m][4 * c + 1] * inv, O[m][4 * c + 2] * inv, O[m][4 * c + 3] * inv);
            if (gate) {
                const float4 y = *(const float4 *) (gate + o + 4 * c);
                v.x *= 1.0f / (1.0f + expf(-y.x)); v.y *= 1.0f / (1.0f + expf(-y.y)); v.z *= 1.0f / (1.0f + expf(-y.z)); v.w *= 1.0f / (1.0f + expf(-y.w));
            }
            *(float4 *) (ao + o + 4 * c) = v;
        }
    }
}
static bool pf_fa2() {   // G9_PF_FA2 (default 1 on gfx900; G9_PF_FA2=0: off)
    static const bool v = [] {
        const char * e = getenv("G9_PF_FA2");
        return !e || !*e || atoi(e) != 0;
    }();
    return v;
}
#endif

void Gemm::attn(const float * q, const void * kc, const void * vc, const float * gate, float * ao, int nt, int pbase,
                int n_head, int n_head_kv, int hd, float scale) {
    const int G = n_head / n_head_kv;
    const int64_t L = (int64_t) n_head_kv * hd, nkmax = pbase + nt;
#ifdef G9_GFX900
    if (pf_fa2() && hd == FA_HD) {
        k_attn_fa2<<<dim3((unsigned) ((G * nt + FA_BR - 1) / FA_BR), (unsigned) n_head_kv), 256, 0, st_>>>(q, (const __half *) kc, (const __half *) vc, gate, ao, nt, pbase,
                                                                                                         n_head, G, L, scale);
        return;
    }
#endif
    static const size_t budget = (getenv("G9_ATTN_PF_MB") ? atoll(getenv("G9_ATTN_PF_MB")) : 512) << 20;   // S + P bytes
    int tb = (int) std::min<int64_t>(nt, std::max<int64_t>(1, (int64_t) (budget / ((size_t) G * nkmax * 6))));
    grow(aq_, (size_t) G * tb * hd * 2, st_);
    grow(as_, (size_t) G * tb * nkmax * 4, st_);
    grow(ap_, (size_t) G * tb * nkmax * 2, st_);
    grow(ao_, (size_t) G * tb * hd * 4, st_);
    rocblas_handle h = (rocblas_handle) h_;
    const float one = 1.0f, zero = 0.0f;
    for (int g = 0; g < n_head_kv; ++g)
        for (int t0 = 0; t0 < nt; t0 += tb) {
            const int t1 = std::min(nt, t0 + tb), rows = G * (t1 - t0);
            const int nk = pbase + t1;
            const int64_t nq = (int64_t) rows * hd;
            k_attn_q2h<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(q, aq_.as<__half>(), t0, rows, G, g, n_head, hd);
            // S[r][key] (column-major C(key, r)) = K(key, :) . Q(r, :)
            G9_RB(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, nk, rows, hd, &scale,
                (const __half *) kc + (int64_t) g * hd, rocblas_datatype_f16_r, (rocblas_int) L, aq_.p, rocblas_datatype_f16_r, hd,
                &zero, as_.p, rocblas_datatype_f32_r, nk, as_.p, rocblas_datatype_f32_r, nk, rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0));
            k_attn_softmax<<<rows, 256, 0, st_>>>(as_.as<float>(), ap_.as<__half>(), nk, pbase, t0, G);
            // O[r][d] (column-major C(d, r)) = sum_key V(key, d) P(r, key)
            G9_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, hd, rows, nk, &one,
                (const __half *) vc + (int64_t) g * hd, rocblas_datatype_f16_r, (rocblas_int) L, ap_.p, rocblas_datatype_f16_r, nk,
                &zero, ao_.p, rocblas_datatype_f32_r, hd, ao_.p, rocblas_datatype_f32_r, hd, rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0));
            k_attn_gate<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(ao_.as<float>(), gate, ao, t0, rows, G, g, n_head, hd);
        }
}

} // namespace g9
