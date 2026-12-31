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
#include <hip/hip_runtime.h>
#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_fp16.h>
#endif
#include <cstddef>
#include <cstdint>
#include "device.h"
#include "mv.h"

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

// the tensor split's all-reduce slots (tsplit.inc: two a rank, by the sum's number & 1), for the kernels that find their own
constexpr size_t GLTS_SLOT_BYTES = (size_t) 1 << 24;   // GTS_FLOATS floats
constexpr int GLTS_SLOT_FLAGS = 64 * 16;               // GTS_NB flags, GTS_FS ints apart

// columns a launch for cw real ones (<= GLW4_NT): 1, else even (the kernels instantiated)
inline int gl_w4_ntl(int cw) { return cw == 1 ? 1 : (cw + 1) & ~1; }

// true when k_gl_w4_f16 (packed v_pk_fma_f16, 16-dword half2 records) is active (G9_GL_W4_F16, default 1 on gfx900)
bool gl_w4_use_f16();
// true when fused gate + up + SwiGLU -> w4y_out (k_gl_w4_f16_glu) is enabled (G9_GL_W4_GLU, default 1 on gfx900)
bool gl_w4_use_glu();
// true when wide-verify (W=12..16) LDS & flush optimization is enabled (G9_GL_W4_FAST16, default 0)
bool gl_w4_use_fast16();
// Q4_K, one matrix, whole 256-weight superblocks, in v4 with one block a superblock (g 1, W 36), or in ROW (ggml rows) while
// gl_w4_use_f16() is off: k_gl_w4_f16 reads v4 only (gl_w4_mv_f32, and gl_w4_mv_y with fp16 records, throw on a ROW matrix)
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
