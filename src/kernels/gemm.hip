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
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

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

static __device__ __forceinline__ uint32_t ld16(const uint8_t * p) { return (uint32_t) p[0] | (uint32_t) p[1] << 8; }
static __device__ __forceinline__ uint32_t ld32(const uint8_t * p) { return ld16(p) | ld16(p + 2) << 16; }
static __device__ __forceinline__ float ldh(const uint8_t * p) { __half_raw h; h.x = (uint16_t) ld16(p); return __half2float(__half(h)); }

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

G9_DQ(GGML_TYPE_Q8_0, 32, 34) { const float d = ldh(b); for (int j = 0; j < 32; ++j) y[j] = (float) (int8_t) b[2 + j] * d; }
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
G9_DQ(GGML_TYPE_IQ4_XS, 256, 136) {
    const float d = ldh(b);
    const int ls = ((b[4 + s / 2] >> 4 * (s % 2)) & 0xF) | (((ld16(b + 2) >> 2 * s) & 3) << 4);
    const float dl = d * (ls - 32);
    const uint8_t * q = b + 8 + 16 * s;
    for (int j = 0; j < 16; ++j) { y[j] = dl * kvalues_iq4nl[q[j] & 0xF]; y[j + 16] = dl * kvalues_iq4nl[q[j] >> 4]; }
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
static __device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
G9_DQ(GGML_TYPE_Q4_K, 256, 144) {
    const float d = ldh(b), mn = ldh(b + 2);
    int sc, m; scale_min_k4(s, b + 4, sc, m);
    const float d1 = d * sc, m1 = mn * m;
    const uint8_t * q = b + 16 + 32 * (s / 2);
    for (int l = 0; l < 32; ++l) y[l] = d1 * ((s & 1) ? q[l] >> 4 : q[l] & 0xF) - m1;
}
G9_DQ(GGML_TYPE_Q5_K, 256, 176) {
    const float d = ldh(b), mn = ldh(b + 2);
    int sc, m; scale_min_k4(s, b + 4, sc, m);
    const float d1 = d * sc, m1 = mn * m;
    const uint8_t * q = b + 48 + 32 * (s / 2), * qh = b + 16;
    for (int l = 0; l < 32; ++l) y[l] = d1 * (((s & 1) ? q[l] >> 4 : q[l] & 0xF) + ((qh[l] >> s) & 1 ? 16 : 0)) - m1;
}
G9_DQ(GGML_TYPE_Q6_K, 256, 210) {
    const float d = ldh(b + 208);
    const int n = s / 4, k = s % 4;
    const uint8_t * ql = b + 64 * n + (k & 1) * 32, * qh = b + 128 + 32 * n;
    const int8_t * sc = (const int8_t *) (b + 192 + 8 * n);
    for (int l = 0; l < 32; ++l) {
        const int nib = k >= 2 ? ql[l] >> 4 : ql[l] & 0xF;
        const int q = (int8_t) ((nib | (((qh[l] >> (2 * k)) & 3) << 4))) - 32;
        y[l] = d * sc[l / 16 + 2 * k] * q;
    }
}
G9_DQ(GGML_TYPE_IQ2_XXS, 256, 66) {
    const float d = ldh(b);
    const uint32_t a0 = ld32(b + 2 + 8 * s), a1 = ld32(b + 6 + 8 * s);
    const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2xxs_grid + ((a0 >> 8 * l) & 255));
        const uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ(GGML_TYPE_IQ2_XS, 256, 74) {
    const float d = ldh(b);
    const float db[2] = {d * (0.5f + (b[66 + s] & 0xF)) * 0.25f, d * (0.5f + (b[66 + s] >> 4)) * 0.25f};
    for (int l = 0; l < 4; ++l) {
        const uint32_t q = ld16(b + 2 + 2 * (4 * s + l));
        const uint8_t * grid = (const uint8_t *) (iq2xs_grid + (q & 511));
        const uint8_t signs = ksigns_iq2xs[q >> 9];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ(GGML_TYPE_IQ2_S, 256, 82) {
    const float d = ldh(b);
    const float db[2] = {d * (0.5f + (b[74 + s] & 0xF)) * 0.25f, d * (0.5f + (b[74 + s] >> 4)) * 0.25f};
    const uint8_t * qs = b + 2 + 4 * s, * sg = b + 34 + 4 * s;
    const uint32_t qh = b[66 + s];
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db[l / 2] * grid[j] * (sg[l] & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ(GGML_TYPE_IQ3_XXS, 256, 98) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s;
    const uint32_t a = ld32(b + 66 + 4 * s);
    const float db = d * (0.5f + (a >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = ksigns_iq2xs[(a >> 7 * l) & 127];
        const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + qs[2 * l]), * g2 = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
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

// R4 super-block (repack.h): d, 2 zero bytes, scales, then 16 code bytes a sub-block
static __device__ __forceinline__ void dq_r4(const uint8_t * b, int kind, int s, float * y) {
    const float d = ldh(b);
    const bool H = kind >= 4;
    int s0, s1;
    if (H) { s0 = b[4 + s] & 15; s1 = b[4 + s] >> 4; }
    else   { s0 = s1 = (ld32(b + 4) >> 4 * s) & 15; }
    const uint8_t * q = b + (H ? 16 : 8) + 16 * s;
    for (int j = 0; j < 32; ++j) {
        const int sh = j < 16 ? s0 : s1;
        const float db = kind == 1 ? d * (0.5f + (float) sh) * 0.5f : kind == 2 ? d * (float) (1 + 2 * sh) : d * (0.5f + (float) sh) * 0.25f;
        const int code = (q[j & 15] >> (j < 16 ? 0 : 4)) & 15, mi = code & 7;
        const int mag = kind == 1 ? (mi == 7 ? 62 : 4 + 8 * mi) : kind == 2 ? 1 + 2 * mi : (mi == 0 ? 8 : mi == 1 ? 25 : 43);   // repack.cpp MX / MS / M2
        y[j] = db * (float) (code & 8 ? -mag : mag);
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
        else DQ<T>::run(rb, sl, y);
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

bool dq_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: return true;
        default: return false;
    }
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
    static const bool tiled = getenv("G9_DQ_UNTILED") == nullptr;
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
            G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
            default: break;
        }
    }
    switch (L.type) {
#define G9_C(T) case T: k_dq<T><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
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
    h_ = h;
    prof_ = getenv("G9_GEMM_PROF") != nullptr;
    pipe_ = getenv("G9_GEMM_SYNC") == nullptr && !prof_;
    { if (own_queue) sdq_ = stream_own_queue(0); else G9_CK(hipStreamCreateWithFlags(&sdq_, hipStreamNonBlocking)); }
    for (int i = 0; i < 2; ++i) { G9_CK(hipEventCreateWithFlags(&ev_dq_[i], hipEventDisableTiming)); G9_CK(hipEventCreateWithFlags(&ev_mm_[i], hipEventDisableTiming)); }
}
void Gemm::set_stream(hipStream_t s) {
    st_ = s;
    if (h_ && rocblas_set_stream((rocblas_handle) h_, s) != rocblas_status_success) throw std::runtime_error("gemm: rocblas_set_stream");
}

Gemm::~Gemm() {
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
    if (g.q8v) return;   // read in place: nothing to dequantise; run_i8 prefetches i + 1 when it runs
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

void Gemm::begin() {
    if (!cur_.empty()) sched_ = cur_;   // the order the last chunk ran its matmuls in
    cur_.clear(); pos_ = 0; off_ = false;
    slot_mat_[0] = slot_mat_[1] = Grp(); slot_pos_[0] = slot_pos_[1] = -1;
    prefetch(0);
}

void Gemm::run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt) {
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
    grow(xh_, (size_t) nt * K * 2, st_);
    if (!f32out) grow(oh_, (size_t) nt * N * 2, st_);
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
    const int64_t nx = (int64_t) nt * K;
    k_f2h<<<(unsigned) ((nx + 255) / 256), 256, 0, st_>>>(x, ldx, xh_.as<__half>(), K, nx);
    const int i = pos_++;
    cur_.push_back(g);
    const void * wp;
    int slot = -1;
    if (pipe_ && !notrans && !off_ && slot_pos_[i & 1] == i && slot_mat_[i & 1] == g) {   // prefetched
        slot = i & 1;
        G9_CK(hipStreamWaitEvent(st_, ev_dq_[slot], 0));
        wp = slot_[slot].p;
        prefetch(i + 1);
    } else {   // off the schedule (first chunk, or a different order): dequantise here into slot 0, no more prefetch this chunk
        if (!off_) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
        grow(slot_[0], (size_t) N * K * 2, st_);
        dq_group(g, slot_[0].p, !notrans, st_);
        wp = slot_[0].p;
    }
    if (prof_) G9_CK(hipEventRecord(e1, st_));
    const float a = 1.0f, b = 0.0f;
    const rocblas_operation opA = notrans ? rocblas_operation_transpose : rocblas_operation_none;
    const rocblas_int lda = notrans ? (rocblas_int) K : (rocblas_int) N;
    rocblas_handle h = (rocblas_handle) h_;
    if (f32out)
        G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &a, wp, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, &b, out[0], rocblas_datatype_f32_r, (rocblas_int) N, out[0], rocblas_datatype_f32_r,
            (rocblas_int) N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    else {
        G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &a, wp, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, &b, oh_.p, rocblas_datatype_f16_r, (rocblas_int) N, oh_.p, rocblas_datatype_f16_r,
            (rocblas_int) N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        const int64_t no = (int64_t) nt * N;
        if (nw == 1) k_h2f<<<(unsigned) ((no + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, out[0], N, no);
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


void Gemm::run_i8(const Grp & g, const float * x, int64_t ldx, float * const * out, int nt) {
    const int64_t N = g.N(), K = g.w[0]->L.K;
    const size_t xqb = (size_t) nt * K, xdb = (size_t) nt * (K / 32) * 4, xsb = (size_t) nt * (K / 16) * 4;
    grow(qx_, xqb + xdb + xsb + 64, st_);
    int8_t * xq = qx_.as<int8_t>();
    float * xd = (float *) (xq + xqb), * xs = (float *) ((uint8_t *) xd + xdb);
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
    const int64_t nb = (int64_t) nt * (K / 32);
    if (xjoin) {
        grow(qh_, (xqb + xdb + xsb) / 2 + 64, st_);
        int8_t * hq = qh_.as<int8_t>();
        float * hd = (float *) (hq + xqb / 2), * hs = (float *) ((uint8_t *) hd + xdb / 2);
        k_qx<<<(unsigned) ((nb / 2 + 255) / 256), 256, 0, st_>>>(x, K / 2, K / 2, nb / 2, hq, hd, g.mn ? hs : nullptr);
        const int nr = (int) (nt * (K / 2 / xj_kd));
        xjoin(hq, xq, xj_kd / 4, nr);
        xjoin(hd, xd, xj_kd / 32, nr);
        if (g.mn) xjoin(hs, xs, xj_kd / 16, nr);
    } else
    k_qx<<<(unsigned) ((nb + 255) / 256), 256, 0, st_>>>(x, ldx, K, nb, xq, xd, g.mn ? xs : nullptr);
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

void Gemm::attn(const float * q, const void * kc, const void * vc, const float * gate, float * ao, int nt, int pbase,
                int n_head, int n_head_kv, int hd, float scale) {
    const int G = n_head / n_head_kv;
    const int64_t L = (int64_t) n_head_kv * hd, nkmax = pbase + nt;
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
