// k_gl_w4: Q4_K matvecs of 1 .. 16 columns, the weights read once (gl_w4.h has the why and the arithmetic). Moved out of
// glimmer.hip (Wave 2A) so Glimmer's passes and the DFlash-2 drafter run the same kernel. Built -ffp-contract=off (CMake).
#include "gl_w4.h"
#include "g9_dot.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace g9 {
namespace {

struct w4_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml block_q8_1 (36 bytes)
static_assert(sizeof(w4_q8_1) == 36, "q8_1");

#define GL_CAS __attribute__((address_space(4)))
#define GL_GAS __attribute__((address_space(1)))
typedef uint32_t gl_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t gl_u32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t gl_u32x16 __attribute__((ext_vector_type(16)));
typedef uint32_t gl_u32x2 __attribute__((ext_vector_type(2)));

constexpr int GW_SMAX = 8;     // maximum waves a block (used for read-ahead scratch sizing)
constexpr int GW_REC = GLW4_REC;
constexpr int GW_REC_H = GLW4_REC_H;
constexpr int GW_JOBS = GLW4_JOBS;
constexpr int GW_NT = GLW4_NT;

struct GlW4Job { const uint8_t * W; float * out; int64_t os; int64_t rowb; int64_t rgb; int N; int row; };
struct GlW4A { GlW4Job j[GW_JOBS]; int rg0[GW_JOBS + 1]; int nsb, nt; };
struct GlW4GluA { const uint8_t * Wg; const uint8_t * Wu; int64_t rgb; int N; int nsb; int nt; };

// record (32-block b, column t) at dword (b ntl + t) GW_REC: dwords 0 .. 15 glw4::rec_word; 16: d, 17: -(d * sum q)
// (fp32, the sum of the int8s). 16 threads a (b, t) record: coalesced writes, warp-shuffle sum, no divergence.
__global__ void __launch_bounds__(256) k_gl_w4y(const w4_q8_1 * __restrict__ y, int64_t ys, uint32_t * __restrict__ yl, int nb, int nt, int ntl) {
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int r = gid >> 4, w = gid & 15;
    if (r >= nb * ntl) return;
    const int t = r % ntl, b = r / ntl;
    uint32_t * dst = yl + (size_t) r * GW_REC;
    if (t < nt) {
        const w4_q8_1 * q = y + t * ys + b;
        const int c = w >> 1, o = w & 1;
        const int8_t a = q->qs[4 * c + o], bb = q->qs[4 * c + o + 2];
        dst[w] = (uint32_t) (uint16_t) (int16_t) a | ((uint32_t) (uint16_t) (int16_t) bb << 16);
        int sum = (int) a + (int) bb;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
        if (w == 0) {
            const float d = __low2float(q->ds);
            dst[16] = __float_as_uint(d);
            dst[17] = __float_as_uint(-(d * (float) sum));
        }
    } else {
        dst[w] = 0;
        if (w == 0) { dst[16] = 0; dst[17] = 0; }
    }
}

// contiguous fp32 columns x [nt][K] -> k_gl_w4_f16's 16-dword half2 records (bit-identical to glw4::store_f4_h).
__global__ void __launch_bounds__(256) k_gl_w4y_f32h(const float * __restrict__ x, int64_t K, uint32_t * __restrict__ yl, int nt, int ntl) {
    const int j4 = blockIdx.x * 256 + threadIdx.x;
    const int K4 = (int) (K >> 2);
    if (j4 >= K4) return;
    const int t = blockIdx.y;
    const float4 v = ((const float4 *) (x + (int64_t) t * K))[j4];
    glw4::store_f4_h(v, yl, j4 >> 3, t, ntl, nt, j4 & 7);
}

// scalar loads return in any order: a wait for one is a wait for all (mv_gfx900.hip's sync_s). Take the loaded value here,
// then issue the next load from p, which comes out of the asm: the next loads cannot move above the wait.
template <typename P, typename V> static __device__ __forceinline__ void gl_sync_s(P & p, const V & v) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(p) : "s"(v));
#endif
}

// (float) sum over 16 pairs of w[k] . y[k] (int16 halves): v_pk_mad_i16 chains, the halves added (sign-extended) at the end
static __device__ __forceinline__ float gl_dot16(const uint32_t (&w)[16], const gl_u32x16 & y) {
    uint32_t r = 0;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_pk_mul_lo_u16 %0, %1, %9\n\tv_pk_mad_i16 %0, %2, %10, %0\n\tv_pk_mad_i16 %0, %3, %11, %0\n\tv_pk_mad_i16 %0, %4, %12, %0\n\t"
        "v_pk_mad_i16 %0, %5, %13, %0\n\tv_pk_mad_i16 %0, %6, %14, %0\n\tv_pk_mad_i16 %0, %7, %15, %0\n\tv_pk_mad_i16 %0, %8, %16, %0"
        : "=&v"(r) : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]),
          "s"(y[0]), "s"(y[1]), "s"(y[2]), "s"(y[3]), "s"(y[4]), "s"(y[5]), "s"(y[6]), "s"(y[7]));
    asm volatile("v_pk_mad_i16 %0, %1, %9, %0\n\tv_pk_mad_i16 %0, %2, %10, %0\n\tv_pk_mad_i16 %0, %3, %11, %0\n\tv_pk_mad_i16 %0, %4, %12, %0\n\t"
        "v_pk_mad_i16 %0, %5, %13, %0\n\tv_pk_mad_i16 %0, %6, %14, %0\n\tv_pk_mad_i16 %0, %7, %15, %0\n\tv_pk_mad_i16 %0, %8, %16, %0\n\t"
        "v_add_u32_sdwa %0, sext(%0), sext(%0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1\n\tv_cvt_f32_i32_e32 %0, %0"
        : "+&v"(r) : "v"(w[8]), "v"(w[9]), "v"(w[10]), "v"(w[11]), "v"(w[12]), "v"(w[13]), "v"(w[14]), "v"(w[15]),
          "s"(y[8]), "s"(y[9]), "s"(y[10]), "s"(y[11]), "s"(y[12]), "s"(y[13]), "s"(y[14]), "s"(y[15]));
#else
    (void) w; (void) y;
#endif
    return __uint_as_float(r);
}

// packed fp16 16-pair dot product accumulation: 16 v_pk_fma_f16 into hacc (two fp16 lanes summed at superblock flush)
static __device__ __forceinline__ void gl_dot16_f16(const uint32_t (&w)[16], const gl_u32x16 & y, uint32_t & hacc) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile(
        "v_pk_fma_f16 %0, %1, %9, %0\n\tv_pk_fma_f16 %0, %2, %10, %0\n\tv_pk_fma_f16 %0, %3, %11, %0\n\tv_pk_fma_f16 %0, %4, %12, %0\n\t"
        "v_pk_fma_f16 %0, %5, %13, %0\n\tv_pk_fma_f16 %0, %6, %14, %0\n\tv_pk_fma_f16 %0, %7, %15, %0\n\tv_pk_fma_f16 %0, %8, %16, %0"
        : "+v"(hacc) : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]),
          "s"(y[0]), "s"(y[1]), "s"(y[2]), "s"(y[3]), "s"(y[4]), "s"(y[5]), "s"(y[6]), "s"(y[7]));
    asm volatile(
        "v_pk_fma_f16 %0, %1, %9, %0\n\tv_pk_fma_f16 %0, %2, %10, %0\n\tv_pk_fma_f16 %0, %3, %11, %0\n\tv_pk_fma_f16 %0, %4, %12, %0\n\t"
        "v_pk_fma_f16 %0, %5, %13, %0\n\tv_pk_fma_f16 %0, %6, %14, %0\n\tv_pk_fma_f16 %0, %7, %15, %0\n\tv_pk_fma_f16 %0, %8, %16, %0"
        : "+v"(hacc) : "v"(w[8]), "v"(w[9]), "v"(w[10]), "v"(w[11]), "v"(w[12]), "v"(w[13]), "v"(w[14]), "v"(w[15]),
          "s"(y[8]), "s"(y[9]), "s"(y[10]), "s"(y[11]), "s"(y[12]), "s"(y[13]), "s"(y[14]), "s"(y[15]));
#else
    (void) w; (void) y; (void) hacc;
#endif
}

// packed fp16 8-pair dot product accumulation: 8 v_pk_fma_f16 into hacc (half-subblock streaming for k_gl_w4_tile16)
static __device__ __forceinline__ void gl_dot8_f16(const uint32_t (&w)[8], const gl_u32x8 & y, uint32_t & hacc) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile(
        "v_pk_fma_f16 %0, %1, %9, %0\n\tv_pk_fma_f16 %0, %2, %10, %0\n\tv_pk_fma_f16 %0, %3, %11, %0\n\tv_pk_fma_f16 %0, %4, %12, %0\n\t"
        "v_pk_fma_f16 %0, %5, %13, %0\n\tv_pk_fma_f16 %0, %6, %14, %0\n\tv_pk_fma_f16 %0, %7, %15, %0\n\tv_pk_fma_f16 %0, %8, %16, %0"
        : "+v"(hacc) : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]),
          "s"(y[0]), "s"(y[1]), "s"(y[2]), "s"(y[3]), "s"(y[4]), "s"(y[5]), "s"(y[6]), "s"(y[7]));
#else
    (void) w; (void) y; (void) hacc;
#endif
}

// Dequantize one half (16 weights = 8 half2 pairs) of a Q4_K sub-block using only 8 VGPRs for wq[].
static __device__ __forceinline__ void gl_dequant_half_f16(
        const uint32_t (&qs4)[4], uint32_t dsc_h2, uint32_t ndm_h2, int u, uint32_t (&wq)[8]) {
    const uint32_t neg1024 = 0xE400E400u;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t v = qs4[c] >> (4 * u);
        uint32_t a = (v & 0x000F000Fu) | 0x64006400u;
        uint32_t b = ((v >> 8) & 0x000F000Fu) | 0x64006400u;
#ifdef __HIP_DEVICE_COMPILE__
        asm("v_pk_add_f16 %0, %0, %1\n\tv_pk_fma_f16 %0, %0, %2, %3" : "+v"(a) : "s"(neg1024), "v"(dsc_h2), "v"(ndm_h2));
        asm("v_pk_add_f16 %0, %0, %1\n\tv_pk_fma_f16 %0, %0, %2, %3" : "+v"(b) : "s"(neg1024), "v"(dsc_h2), "v"(ndm_h2));
#else
        (void) neg1024; (void) dsc_h2; (void) ndm_h2;
#endif
        wq[2 * c] = a; wq[2 * c + 1] = b;
    }
}

// Scalar-pipelined CF-column 8-pair dot step (s_load_dwordx8 per column, 16-32 SGPRs total).
template <int CF>
static __device__ __forceinline__ void gl_cols8_f16(
        const uint32_t (&wq)[8], const GL_CAS uint32_t * & q, gl_u32x8 (&n)[CF], int64_t nx, uint32_t * hacc) {
    gl_u32x8 y[CF];
#pragma unroll
    for (int k = 0; k < CF; ++k) gl_sync_s(q, n[k][7]);
#pragma unroll
    for (int k = 0; k < CF; ++k) { y[k] = n[k]; n[k] = *(const GL_CAS gl_u32x8 *) (q + nx + k * GW_REC_H); }
#pragma unroll
    for (int k = 0; k < CF; ++k) gl_dot8_f16(wq, y[k], hacc[k]);
}

// Sweep all active columns across one half (h=0: dwords 0..7, h=1: dwords 8..15) of sub-block sb,
// prefetching the next column group or next half-subblock via scalar K-cache loads.
template <int NT, int CF, bool ODD>
static __device__ __forceinline__ void gl_half_subblock_f16(
        const uint32_t (&wq)[8], const GL_CAS uint32_t * & q, gl_u32x8 (&n)[CF], int sb, int h, int64_t wrap_nx, uint32_t * hacc) {
    const int64_t next_half_nx = (h == 0)
        ? ((int64_t) (sb * NT) * GW_REC_H + 8)
        : (sb < 7 ? (int64_t) ((sb + 1) * NT) * GW_REC_H : wrap_nx);
    if constexpr (!ODD) {
#pragma unroll
        for (int t = 0; t < NT; t += CF) {
            const int64_t nx = (t + CF < NT) ? ((int64_t) (sb * NT + t + CF) * GW_REC_H + h * 8) : next_half_nx;
            gl_cols8_f16<CF>(wq, q, n, nx, hacc + t);
        }
    } else {
        static_assert(CF == 2 && NT >= 10, "tile16 ODD requires CF == 2, NT >= 10");
        constexpr int ACT = NT - 1;
#pragma unroll
        for (int t = 0; t < ACT - 1; t += 2) {
            if (t + 2 < ACT - 1) {
                const int64_t nx = (int64_t) (sb * NT + t + 2) * GW_REC_H + h * 8;
                gl_cols8_f16<2>(wq, q, n, nx, hacc + t);
            } else {
                const int64_t nx = (int64_t) (sb * NT + (ACT - 1)) * GW_REC_H + h * 8;
                gl_sync_s(q, n[0][7]); gl_sync_s(q, n[1][7]);
                const gl_u32x8 y0 = n[0], y1 = n[1];
                n[0] = *(const GL_CAS gl_u32x8 *) (q + nx);
                gl_dot8_f16(wq, y0, hacc[t]);
                gl_dot8_f16(wq, y1, hacc[t + 1]);
            }
        }
        {
            gl_sync_s(q, n[0][7]);
            const gl_u32x8 y0 = n[0];
            n[0] = *(const GL_CAS gl_u32x8 *) (q + next_half_nx);
            n[1] = *(const GL_CAS gl_u32x8 *) (q + next_half_nx + GW_REC_H);
            gl_dot8_f16(wq, y0, hacc[ACT - 1]);
        }
    }
}

// Streaming/nontemporal weight quad load helper: NT_LOAD=true uses __builtin_nontemporal_load (lowers to slc/glc on AMDGCN
// so 15 GB of Q4_K weights bypass Vega 10's 4 MB L2 without evicting w4y activations and KV cache); false uses normal cached loads.
template <bool NT_LOAD>
static __device__ __forceinline__ gl_u32x4 gl_w4_ld_w(const uint8_t * p) {
    const GL_GAS gl_u32x4 * gp = (const GL_GAS gl_u32x4 *) p;
    if constexpr (NT_LOAD) return __builtin_nontemporal_load(gp);
    else                   return *gp;
}

// a superblock's 9 quads of this lane's row: ROW (ggml rows, 144 B blocks) or v4 (lane-major quads 1 KiB apart)
static __device__ __forceinline__ void gl_w4_load(gl_u32x4 (&w)[9], const uint8_t * p, int64_t qst) {
#pragma unroll
    for (int q = 0; q < 9; ++q) w[q] = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (p + q * qst));
}

// S waves a block, PARTS blocks along K (S * PARTS = 8 total waves when PARTS == 2).
// TOP_PREF: top-of-loop 9-quad prefetch hides full HBM2 latency on wide matrices (ffngu/lm_head at NT <= 4).
// Streaming (12 VGPRs: hdr + 2 qs quads): 39 VGPRs (6 waves/EU) at NT <= 4 on small-N matrices (qkvg/attno/ffndn,
// eliminating 1-block/CU tail effect), and 63 VGPRs (4 waves/EU, 0 spills) at NT >= 6.
// PARTS == 2: splits 8 waves across 2 blocks of 4 waves (blockIdx.y = 0, 1) with ordered atomic-flag handoff,
// doubling grid size on narrow matrices (qkvg 68 -> 136 blocks, DFlash-2 qkv 48 -> 96 blocks) while keeping
// decode (NT=1) and forward_n (NT=2..16) bit-for-bit identical.
template <int NT, int S, bool TOP_PREF, int PARTS = 1>
__global__ void __launch_bounds__(S * 64)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(TOP_PREF ? 2 : 4)))
#endif
k_gl_w4(GlW4A A, const uint32_t * __restrict__ ylg, int * __restrict__ flag, float * __restrict__ pbuf) {
    constexpr int W_TOT = S * PARTS;
    __shared__ float red[NT == 1 ? 1 : 2][S * 64];
    const int lane = threadIdx.x % 64, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int pt = (PARTS > 1) ? __builtin_amdgcn_readfirstlane((int) blockIdx.y) : 0;
    const int wave = pt * S + wv;
    int i_v = 0;
#pragma unroll
    for (int z = 1; z < GW_JOBS; ++z) i_v += (int) blockIdx.x >= A.rg0[z];
    const int i = __builtin_amdgcn_readfirstlane(i_v);
    const uint8_t * Wm = A.j[i].W;
    const int rg = __builtin_amdgcn_readfirstlane((int) blockIdx.x - A.rg0[i]);
    const uint8_t * lp;
    int64_t sbs, qst;
    if (A.j[i].row) { lp = Wm + (int64_t) min(rg * 64 + lane, A.j[i].N - 1) * A.j[i].rowb; sbs = 144; qst = 16; }
    else { lp = Wm + (int64_t) rg * A.j[i].rgb + lane * 16; sbs = 36 * 256; qst = 1024; }
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const int nsb = A.nsb;
    if (wave < nsb) {
        constexpr int64_t SBR = 8 * NT * GW_REC;   // dwords of a superblock's records
        const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg + (int64_t) wave * SBR;
        gl_u32x16 n = *(const GL_CAS gl_u32x16 *) q;
        gl_u32x2 nd = *(const GL_CAS gl_u32x2 *) (q + 16);
        if constexpr (TOP_PREF) {
            gl_u32x4 wn[9];
            gl_w4_load(wn, lp + wave * sbs, qst);
#pragma clang loop unroll(disable)
            for (int j = wave; j < nsb; j += W_TOT) {
                const uint8_t * lp_next = j + W_TOT < nsb ? lp + (j + W_TOT) * sbs : lp;
                gl_u32x4 cur[9];
#pragma unroll
                for (int qq = 0; qq < 9; ++qq) cur[qq] = wn[qq];
                if (j + W_TOT < nsb) gl_w4_load(wn, lp_next, qst);
                const float dx = __half2float(__ushort_as_half((unsigned short) (cur[0].x & 0xFFFFu)));
                const float dy = __half2float(__ushort_as_half((unsigned short) (cur[0].x >> 16)));
                const uint32_t hr[4] = {cur[0].x, cur[0].y, cur[0].z, cur[0].w};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t qs[8] = {cur[1 + 2 * p].x, cur[1 + 2 * p].y, cur[1 + 2 * p].z, cur[1 + 2 * p].w,
                                            cur[2 + 2 * p].x, cur[2 + 2 * p].y, cur[2 + 2 * p].z, cur[2 + 2 * p].w};
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int sb = 2 * p + u;
                        int sc, mm;
                        glw4::scale_min(hr, sb, sc, mm);
                        const float dsc = dx * (float) sc, dm = dy * (float) mm;
                        uint32_t wq[16];
#pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            const uint32_t v = qs[c] >> (4 * u);
                            wq[2 * c]     = v & 0x000F000Fu;
                            wq[2 * c + 1] = (v >> 8) & 0x000F000Fu;
                        }
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            gl_sync_s(q, n[15]); gl_sync_s(q, nd[1]);
                            const gl_u32x16 y = n;
                            const gl_u32x2 yd = nd;
                            const int64_t nx = sb == 7 && t == NT - 1 ? W_TOT * SBR : (int64_t) (sb * NT + t + 1) * GW_REC;
                            n = *(const GL_CAS gl_u32x16 *) (q + nx);
                            nd = *(const GL_CAS gl_u32x2 *) (q + nx + 16);
                            const float f = gl_dot16(wq, y);
                            acc[t] = fmaf(__uint_as_float(yd[0]) * dsc, f, acc[t]);
                            acc[t] = fmaf(__uint_as_float(yd[1]), dm, acc[t]);
                        }
                    }
                }
                q += W_TOT * SBR;
            }
        } else {
            const int is_row = __builtin_amdgcn_readfirstlane(A.j[i].row);
            const uint8_t * base_p = is_row ? Wm : (Wm + (int64_t) rg * A.j[i].rgb);
            const int64_t loff = is_row ? (int64_t) min(rg * 64 + lane, A.j[i].N - 1) * A.j[i].rowb : (int64_t) (lane << 4);
            const int64_t sbs_u = __builtin_amdgcn_readfirstlane(sbs);
            const int64_t qst_u = __builtin_amdgcn_readfirstlane(qst);
            const int64_t step_u = (int64_t) W_TOT * sbs_u;
            int64_t sb_off = (int64_t) wave * sbs_u;
            gl_u32x4 hdr = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + sb_off + loff));
            gl_u32x4 q0  = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + sb_off + 1 * qst_u + loff));
            gl_u32x4 q1  = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + sb_off + 2 * qst_u + loff));
#pragma clang loop unroll(disable)
            for (int j = wave; j < nsb; j += W_TOT) {
                const float dx = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xFFFFu)));
                const float dy = __half2float(__ushort_as_half((unsigned short) (hdr.x >> 16)));
                const uint32_t h1 = hdr.y, h2 = hdr.z, h3 = hdr.w;
                const int64_t next_sb = j + W_TOT < nsb ? sb_off + step_u : sb_off;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int sb = 2 * p + u;
                        const uint32_t hr[4] = {0u, h1, h2, h3};
                        int sc, mm;
                        glw4::scale_min(hr, sb, sc, mm);
                        const float dsc = dx * (float) sc, dm = dy * (float) mm;
                        uint32_t wq[16];
#pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            const uint32_t v = qs[c] >> (4 * u);
                            wq[2 * c]     = v & 0x000F000Fu;
                            wq[2 * c + 1] = (v >> 8) & 0x000F000Fu;
                        }
                        if (u == 1) {
                            if (sb == 7) hdr = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + next_sb + loff));
                            const int64_t nq = p < 3 ? sb_off + (int64_t) (1 + 2 * (p + 1)) * qst_u : next_sb + qst_u;
                            q0 = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + nq + loff));
                            q1 = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (base_p + nq + qst_u + loff));
                        }
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            gl_sync_s(q, n[15]); gl_sync_s(q, nd[1]);
                            const gl_u32x16 y = n;
                            const gl_u32x2 yd = nd;
                            const int64_t nx = sb == 7 && t == NT - 1 ? W_TOT * SBR : (int64_t) (sb * NT + t + 1) * GW_REC;
                            n = *(const GL_CAS gl_u32x16 *) (q + nx);
                            nd = *(const GL_CAS gl_u32x2 *) (q + nx + 16);
                            const float f = gl_dot16(wq, y);
                            acc[t] = fmaf(__uint_as_float(yd[0]) * dsc, f, acc[t]);
                            acc[t] = fmaf(__uint_as_float(yd[1]), dm, acc[t]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                sb_off = next_sb;
                q += W_TOT * SBR;
            }
        }
    }
    const int N = A.j[i].N, row = rg * 64 + lane;
    float * const out = A.j[i].out;
    const int64_t os = A.j[i].os;
    if constexpr (PARTS > 1) {
        // Wait-free deterministic ordered 2-part reduction via L2 scratch (zero spin-wait, exact part0 + part1 order).
        int * const fl = flag + (int) blockIdx.x * 16;
        const int rg_gl = (int) blockIdx.x;
        float * const p_mine = pbuf + (size_t) (rg_gl * 2 + pt) * GW_NT * 64;
        if constexpr (NT == 1) {
            red[0][wv * 64 + lane] = acc[0];
            __syncthreads();
            if (wv == 0) {
                if (row < N && A.nt > 0) {
                    float s0 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
                    __builtin_nontemporal_store(s0, p_mine + lane);
                }
                __threadfence();
                int old = 0;
                if (lane == 0) old = __hip_atomic_fetch_add(fl, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                old = __shfl(old, 0, 64);
                if (old == 1) {
                    if (lane == 0) __hip_atomic_store(fl, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (row < N && A.nt > 0) {
                        const float * const p0 = pbuf + (size_t) (rg_gl * 2) * GW_NT * 64;
                        const float * const p1 = p0 + (size_t) GW_NT * 64;
                        out[row] = __builtin_nontemporal_load(p0 + lane) + __builtin_nontemporal_load(p1 + lane);
                    }
                }
            }
        } else {
            static_assert(NT % 2 == 0, "NT even");
#pragma unroll
            for (int t0 = 0; t0 < NT; t0 += 2) {
                red[0][wv * 64 + lane] = acc[t0];
                red[1][wv * 64 + lane] = acc[t0 + 1];
                __syncthreads();
                if (wv == 0 && row < N) {
                    if (t0 < A.nt) {
                        float s0 = 0.0f;
#pragma unroll
                        for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
                        __builtin_nontemporal_store(s0, p_mine + t0 * 64 + lane);
                    }
                    if (t0 + 1 < A.nt) {
                        float s1 = 0.0f;
#pragma unroll
                        for (int v = 0; v < S; ++v) s1 += red[1][v * 64 + lane];
                        __builtin_nontemporal_store(s1, p_mine + (t0 + 1) * 64 + lane);
                    }
                }
                if (t0 + 2 < NT) __syncthreads();
            }
            if (wv == 0) {
                __threadfence();
                int old = 0;
                if (lane == 0) old = __hip_atomic_fetch_add(fl, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                old = __shfl(old, 0, 64);
                if (old == 1) {
                    if (lane == 0) __hip_atomic_store(fl, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (row < N) {
                        const float * const p0 = pbuf + (size_t) (rg_gl * 2) * GW_NT * 64;
                        const float * const p1 = p0 + (size_t) GW_NT * 64;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (t < A.nt)
                                out[t * os + row] = __builtin_nontemporal_load(p0 + t * 64 + lane)
                                                  + __builtin_nontemporal_load(p1 + t * 64 + lane);
                        }
                    }
                }
            }
        }
    } else if constexpr (NT == 1) {
        red[0][wv * 64 + lane] = acc[0];
        g9_lsync();
        if (wv == 0 && row < N && A.nt > 0) {
            float s0 = 0.0f;
#pragma unroll
            for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
            out[row] = s0;
        }
    } else {
        static_assert(NT % 2 == 0, "NT even");
#pragma unroll
        for (int t0 = 0; t0 < NT; t0 += 2) {
            red[0][wv * 64 + lane] = acc[t0];
            red[1][wv * 64 + lane] = acc[t0 + 1];
            g9_lsync();
            if (wv == 0 && row < N) {
                if (t0 < A.nt) {
                    float s0 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) s0 += red[0][v * 64 + lane];
                    out[t0 * os + row] = s0;
                }
                if (t0 + 1 < A.nt) {
                    float s1 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) s1 += red[1][v * 64 + lane];
                    out[(t0 + 1) * os + row] = s1;
                }
            }
            if (t0 + 2 < NT) g9_lsync();
        }
    }
}

// CF columns' (1 or 2) records come out of n and the next CF's are asked for, at q + nx, before the dots: scalar loads return in any
// order, so a wait is for all of them, and two columns a wait give the next records 32 v_pk_fma_f16 to arrive in instead of 16.
template <int CF>
static __device__ __forceinline__ void gl_cols_f16(const uint32_t (&wq)[16], const GL_CAS uint32_t * & q, gl_u32x16 (&n)[CF], int64_t nx, uint32_t * hacc) {
    gl_u32x16 y[CF];
#pragma unroll
    for (int k = 0; k < CF; ++k) gl_sync_s(q, n[k][15]);
#pragma unroll
    for (int k = 0; k < CF; ++k) { y[k] = n[k]; n[k] = *(const GL_CAS gl_u32x16 *) (q + nx + k * GW_REC_H); }
#pragma unroll
    for (int k = 0; k < CF; ++k) gl_dot16_f16(wq, y[k], hacc[k]);
}

// Dequantize one 32-weight Q4_K sub-block into 16 packed fp16 pairs (shared by k_gl_w4_f16 and k_gl_w4_f16_glu).
static __device__ __forceinline__ void gl_dequant_sb_f16(
        const uint32_t (&hr)[4], const uint32_t (&qs)[8], float dx, float dy, int sb, int u, uint32_t (&wq)[16]) {
    int sc, mm;
    glw4::scale_min(hr, sb, sc, mm);
    const uint32_t neg1024 = 0xE400E400u;
    const uint32_t dsc_h2 = __builtin_bit_cast(uint32_t, __float2half2_rn(dx * (float) sc));
    const uint32_t ndm_h2 = __builtin_bit_cast(uint32_t, __float2half2_rn(-(dy * (float) mm)));
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const uint32_t v = qs[c] >> (4 * u);
        uint32_t a = (v & 0x000F000Fu) | 0x64006400u;
        uint32_t b = ((v >> 8) & 0x000F000Fu) | 0x64006400u;
#ifdef __HIP_DEVICE_COMPILE__
        asm("v_pk_add_f16 %0, %0, %1\n\tv_pk_fma_f16 %0, %0, %2, %3" : "+v"(a) : "s"(neg1024), "v"(dsc_h2), "v"(ndm_h2));
        asm("v_pk_add_f16 %0, %0, %1\n\tv_pk_fma_f16 %0, %0, %2, %3" : "+v"(b) : "s"(neg1024), "v"(dsc_h2), "v"(ndm_h2));
#else
        (void) neg1024; (void) dsc_h2; (void) ndm_h2;
#endif
        wq[2 * c] = a; wq[2 * c + 1] = b;
    }
}

// Run all active columns of sub-block sb: when ODD is true (CF == 2, a.nt == NT - 1 for odd verify widths 3, 5, 7, ..., 15),
// skips the padded zero column in ylg (saving 12-25% dot ALU, SMEM loads, VGPRs, and LDS while keeping ylg stride == NT).
// wrap_nx: dword offset from q to prefetch at (sb == 7, last column group).
template <int NT, int CF, bool ODD>
static __device__ __forceinline__ void gl_subblock_f16_nx(const uint32_t (&wq)[16], const GL_CAS uint32_t * & q,
        gl_u32x16 (&n)[CF], int sb, int64_t wrap_nx, uint32_t * hacc) {
    if constexpr (!ODD) {
#pragma unroll
        for (int t = 0; t < NT; t += CF) {
            const int64_t nx = (sb == 7 && t == NT - CF) ? wrap_nx : (int64_t) (sb * NT + t + CF) * GW_REC_H;
            gl_cols_f16<CF>(wq, q, n, nx, hacc + t);
        }
    } else {
        static_assert(CF == 2 && NT >= 4, "ODD requires CF == 2, NT >= 4");
        constexpr int ACT = NT - 1;
#pragma unroll
        for (int t = 0; t < ACT - 1; t += 2) {
            if (t + 2 < ACT - 1) {
                const int64_t nx = (int64_t) (sb * NT + t + 2) * GW_REC_H;
                gl_cols_f16<2>(wq, q, n, nx, hacc + t);
            } else {
                const int64_t nx = (int64_t) (sb * NT + (ACT - 1)) * GW_REC_H;
                gl_sync_s(q, n[0][15]); gl_sync_s(q, n[1][15]);
                const gl_u32x16 y0 = n[0], y1 = n[1];
                n[0] = *(const GL_CAS gl_u32x16 *) (q + nx);
                gl_dot16_f16(wq, y0, hacc[t]);
                gl_dot16_f16(wq, y1, hacc[t + 1]);
            }
        }
        {
            const int64_t nx = (sb == 7) ? wrap_nx : (int64_t) ((sb + 1) * NT) * GW_REC_H;
            gl_sync_s(q, n[0][15]);
            const gl_u32x16 y0 = n[0];
            n[0] = *(const GL_CAS gl_u32x16 *) (q + nx);
            n[1] = *(const GL_CAS gl_u32x16 *) (q + nx + GW_REC_H);
            gl_dot16_f16(wq, y0, hacc[ACT - 1]);
        }
    }
}

template <int NT, int W_TOT, int64_t SBR, int CF, bool ODD>
static __device__ __forceinline__ void gl_subblock_f16(const uint32_t (&wq)[16], const GL_CAS uint32_t * & q,
        gl_u32x16 (&n)[CF], int sb, uint32_t * hacc) {
    gl_subblock_f16_nx<NT, CF, ODD>(wq, q, n, sb, (int64_t) W_TOT * SBR, hacc);
}

// k_gl_w4_f16: packed v_pk_fma_f16 Q4_K matvec for v4 layout only (1 .. 16 columns, 16-dword half2 activation records, 0 spills).
// Dequantizes 32 nibbles per sub-block to 16 half2s in 32 packed fp16 ops, accumulates FLUSH_SB superblocks (default 1 = 256 weights;
// 2 under G9_GL_W4_FAST16=1 at NT=12..16, halving LDS RMWs with 0 extra VGPRs) in half2 hacc[ACT] (1 VGPR/col -> <= 64 VGPRs, 0 spills,
// 4 waves/SIMD at NT=16), and flushes to fp32 LDS.
// CF: columns' records in flight (gl_cols_f16), 2 with G9_GL_W4_DB (default) at NT >= 4; ODD: true when A.nt == NT - 1.
template <int NT, int S, bool TOP_PREF, int PARTS, int CF, bool ODD = false, bool NT_LOAD = true, int FLUSH_SB = 1>
__global__ void __launch_bounds__(S * 64)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(TOP_PREF ? 2 : 4)))
#endif
k_gl_w4_f16(GlW4A A, const uint32_t * __restrict__ ylg, int * __restrict__ flag, float * __restrict__ pbuf) {
    static_assert(NT % CF == 0, "whole groups of columns");
    static_assert(!ODD || (CF == 2 && NT >= 4), "ODD requires CF == 2, NT >= 4");
    constexpr int ACT = NT - (ODD ? 1 : 0);
    constexpr int W_TOT = S * PARTS;
    constexpr bool REG_ACC = (ACT <= 4);
    constexpr int64_t SBS = 36 * 256;
    constexpr int64_t QST = 1024;
    constexpr int64_t STEP = (int64_t) W_TOT * SBS;
    __shared__ float red[ACT][S * 64];
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int pt = (PARTS > 1) ? __builtin_amdgcn_readfirstlane((int) blockIdx.y) : 0;
    const int wave = pt * S + wv;
    int i_v = 0;
#pragma unroll
    for (int z = 1; z < GW_JOBS; ++z) i_v += (int) blockIdx.x >= A.rg0[z];
    const int i = __builtin_amdgcn_readfirstlane(i_v);
    const int rg = __builtin_amdgcn_readfirstlane((int) blockIdx.x - A.rg0[i]);
    const uint8_t * const base_p = A.j[i].W + (int64_t) rg * A.j[i].rgb;
    const uint32_t loff = (uint32_t) (lane << 4);

    float facc[REG_ACC ? ACT : 1];
    if constexpr (REG_ACC) {
#pragma unroll
        for (int t = 0; t < ACT; ++t) facc[t] = 0.0f;
    } else {
#pragma unroll
        for (int t = 0; t < ACT; ++t) red[t][wv * 64 + lane] = 0.0f;
    }

    const int nsb = A.nsb;
    if (wave < nsb) {
        constexpr int64_t SBR = 8 * NT * GW_REC_H;
        const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg + (int64_t) wave * SBR;
        gl_u32x16 n[CF];
#pragma unroll
        for (int k = 0; k < CF; ++k) n[k] = *(const GL_CAS gl_u32x16 *) (q + k * GW_REC_H);
        const uint8_t * sb_p = base_p + (int64_t) wave * SBS;
        uint32_t hacc[ACT];
        // Pull the unrolled loop's code lines into L2 while waiting on the first superblock (0 VGPRs live inside the loop)
        uint32_t cpf = 0u;
        if constexpr (NT >= 8) cpf = g9_code_pf<8>(threadIdx.x);
        else if constexpr (NT >= 4) cpf = g9_code_pf<4>(threadIdx.x);
        if constexpr (TOP_PREF) {
            gl_u32x4 wn[9];
#pragma unroll
            for (int qq = 0; qq < 9; ++qq) wn[qq] = gl_w4_ld_w<NT_LOAD>(sb_p + qq * QST + loff);
            if constexpr (NT >= 4) g9_code_pf_done(cpf);
            if constexpr (FLUSH_SB > 1) {
#pragma unroll
                for (int t = 0; t < ACT; ++t) hacc[t] = 0u;
            }
            int fl_cnt = 0;
#pragma clang loop unroll(disable)
            for (int j = wave; j < nsb; j += W_TOT) {
                const bool has_next = (j + W_TOT < nsb);
                const uint8_t * const next_p = has_next ? sb_p + STEP : sb_p;
                gl_u32x4 cur[9];
#pragma unroll
                for (int qq = 0; qq < 9; ++qq) cur[qq] = wn[qq];
                if (has_next) {
#pragma unroll
                    for (int qq = 0; qq < 9; ++qq) wn[qq] = gl_w4_ld_w<NT_LOAD>(next_p + qq * QST + loff);
                }
                const float dx = __half2float(__ushort_as_half((unsigned short) (cur[0].x & 0xFFFFu)));
                const float dy = __half2float(__ushort_as_half((unsigned short) (cur[0].x >> 16)));
                const uint32_t hr[4] = {cur[0].x, cur[0].y, cur[0].z, cur[0].w};
                if constexpr (FLUSH_SB == 1) {
#pragma unroll
                    for (int t = 0; t < ACT; ++t) hacc[t] = 0u;
                }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t qs[8] = {cur[1 + 2 * p].x, cur[1 + 2 * p].y, cur[1 + 2 * p].z, cur[1 + 2 * p].w,
                                            cur[2 + 2 * p].x, cur[2 + 2 * p].y, cur[2 + 2 * p].z, cur[2 + 2 * p].w};
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int sb = 2 * p + u;
                        uint32_t wq[16];
                        gl_dequant_sb_f16(hr, qs, dx, dy, sb, u, wq);
                        gl_subblock_f16<NT, W_TOT, SBR, CF, ODD>(wq, q, n, sb, hacc);
                    }
                }
                if constexpr (FLUSH_SB == 1) {
#pragma unroll
                    for (int t = 0; t < ACT; ++t) {
                        const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t]));
                        if constexpr (REG_ACC) facc[t] += f.x + f.y;
                        else red[t][wv * 64 + lane] += f.x + f.y;
                    }
                } else if (++fl_cnt == FLUSH_SB || !has_next) {
#pragma unroll
                    for (int t = 0; t < ACT; ++t) {
                        const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t]));
                        if constexpr (REG_ACC) facc[t] += f.x + f.y;
                        else red[t][wv * 64 + lane] += f.x + f.y;
                        hacc[t] = 0u;
                    }
                    fl_cnt = 0;
                }
                sb_p = next_p;
                q += (int64_t) W_TOT * SBR;
            }
        } else {
            gl_u32x4 hdr = gl_w4_ld_w<NT_LOAD>(sb_p + loff);
            gl_u32x4 q0  = gl_w4_ld_w<NT_LOAD>(sb_p + 1 * QST + loff);
            gl_u32x4 q1  = gl_w4_ld_w<NT_LOAD>(sb_p + 2 * QST + loff);
            if constexpr (NT >= 4) g9_code_pf_done(cpf);
            if constexpr (FLUSH_SB > 1) {
#pragma unroll
                for (int t = 0; t < ACT; ++t) hacc[t] = 0u;
            }
            int fl_cnt = 0;
#pragma clang loop unroll(disable)
            for (int j = wave; j < nsb; j += W_TOT) {
                const float dx = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xFFFFu)));
                const float dy = __half2float(__ushort_as_half((unsigned short) (hdr.x >> 16)));
                const uint32_t h1 = hdr.y, h2 = hdr.z, h3 = hdr.w;
                const bool has_next = (j + W_TOT < nsb);
                const uint8_t * const next_p = has_next ? sb_p + STEP : sb_p;
                if constexpr (FLUSH_SB == 1) {
#pragma unroll
                    for (int t = 0; t < ACT; ++t) hacc[t] = 0u;
                }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int sb = 2 * p + u;
                        const uint32_t hr[4] = {0u, h1, h2, h3};
                        uint32_t wq[16];
                        gl_dequant_sb_f16(hr, qs, dx, dy, sb, u, wq);
                        if (u == 1 && (p < 3 || has_next)) {
                            if (sb == 7) hdr = gl_w4_ld_w<NT_LOAD>(next_p + loff);
                            const uint8_t * const nq_p = p < 3 ? (sb_p + (int64_t) (1 + 2 * (p + 1)) * QST) : (next_p + QST);
                            q0 = gl_w4_ld_w<NT_LOAD>(nq_p + loff);
                            q1 = gl_w4_ld_w<NT_LOAD>(nq_p + QST + loff);
                        }
                        gl_subblock_f16<NT, W_TOT, SBR, CF, ODD>(wq, q, n, sb, hacc);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                if constexpr (FLUSH_SB == 1) {
#pragma unroll
                    for (int t = 0; t < ACT; ++t) {
                        const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t]));
                        if constexpr (REG_ACC) facc[t] += f.x + f.y;
                        else red[t][wv * 64 + lane] += f.x + f.y;
                    }
                } else if (++fl_cnt == FLUSH_SB || !has_next) {
#pragma unroll
                    for (int t = 0; t < ACT; ++t) {
                        const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t]));
                        if constexpr (REG_ACC) facc[t] += f.x + f.y;
                        else red[t][wv * 64 + lane] += f.x + f.y;
                        hacc[t] = 0u;
                    }
                    fl_cnt = 0;
                }
                sb_p = next_p;
                q += (int64_t) W_TOT * SBR;
            }
        }
    }
    if constexpr (REG_ACC) {
#pragma unroll
        for (int t = 0; t < ACT; ++t) red[t][wv * 64 + lane] = facc[t];
    }
    const int N = A.j[i].N, row = rg * 64 + lane;
    float * const out = A.j[i].out;
    const int64_t os = A.j[i].os;
    g9_lsync();
    if (wv != 0) return;
    if constexpr (PARTS > 1) {
        const int rg_gl = (int) blockIdx.x;
        int * const fl = flag + rg_gl * 16;
        float * const p_mine = pbuf + (size_t) (rg_gl * 2 + pt) * GW_NT * 64;
        const float * const p_other = pbuf + (size_t) (rg_gl * 2 + (1 - pt)) * GW_NT * 64;
        float s_arr[ACT];
        if (row < N) {
#pragma unroll
            for (int t = 0; t < ACT; ++t) {
                if (t < A.nt) {
                    float s0 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) s0 += red[t][v * 64 + lane];
                    s_arr[t] = s0;
                    __builtin_nontemporal_store(s0, p_mine + t * 64 + lane);
                }
            }
        }
        __threadfence();
        int old = 0;
        if (lane == 0) old = __hip_atomic_fetch_add(fl, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        old = __shfl(old, 0, 64);
        if (old == 1) {
            if (lane == 0) __hip_atomic_store(fl, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (row < N) {
                float o_arr[ACT];
#pragma unroll
                for (int t = 0; t < ACT; ++t)
                    if (t < A.nt) o_arr[t] = __builtin_nontemporal_load(p_other + t * 64 + lane);
#pragma unroll
                for (int t = 0; t < ACT; ++t)
                    if (t < A.nt) out[t * os + row] = (pt == 0) ? (s_arr[t] + o_arr[t]) : (o_arr[t] + s_arr[t]);
            }
        }
    } else if (row < N) {
#pragma unroll
        for (int t = 0; t < ACT; ++t) {
            if (t < A.nt) {
                float s0 = 0.0f;
#pragma unroll
                for (int v = 0; v < S; ++v) s0 += red[t][v * 64 + lane];
                out[t * os + row] = s0;
            }
        }
    }
}

// k_gl_w4_f16_glu: fused gate + up + SwiGLU -> half2 activation records ylg_out (single launch, zero fg_/fu_ HBM2 traffic).
// - ACT <= 8 (INTERLEAVED): processes Wg and Wu superblock-by-superblock with a single copy of the inner loop (zero I-cache bloat,
//   100% K-cache hit on ylg_in for Wu, continuous weight prefetch across Wg/Wu, single g9_lsync(), <= 32 KB LDS -> 4 waves/SIMD).
// - ACT = 9..16: two K-passes with a single copy of the inner loop, reducing Wg into a 2.25..4 KB LDS gate_out slice before Wu
//   (<= 64 VGPRs, 0 spills, 4 waves/SIMD up to NT=14, 2 waves/SIMD at NT=15..16, L2 hit on ylg_in thanks to NT weight loads).
// Bit-for-bit identical to separate k_gl_w4_f16(Wg, Wu) + (g / (1 + expf(-g))) * u + store_f4_h under -ffp-contract=off.
template <int NT, int S, bool TOP_PREF, int CF, bool ODD, bool NT_LOAD, int FLUSH_SB = 1>
__global__ void __launch_bounds__(S * 64)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu((TOP_PREF || ((NT - (ODD ? 1 : 0) > 8) && ((NT - (ODD ? 1 : 0)) * (S + 1) * 64 * 4 > 32768))) ? 2 : 4)))
#endif
k_gl_w4_f16_glu(GlW4GluA A, const uint32_t * __restrict__ ylg_in, uint32_t * __restrict__ ylg_out) {
    static_assert(NT % CF == 0, "whole groups of columns");
    static_assert(!ODD || (CF == 2 && NT >= 4), "ODD requires CF == 2, NT >= 4");
    constexpr int ACT = NT - (ODD ? 1 : 0);
    constexpr int W_TOT = S;
    constexpr bool INTERLEAVED = (ACT <= 8);
    constexpr bool REG_ACC = (ACT <= 4);
    constexpr int64_t SBS = 36 * 256;
    constexpr int64_t QST = 1024;
    constexpr int64_t STEP = (int64_t) W_TOT * SBS;
    constexpr int64_t SBR = 8 * NT * GW_REC_H;
    constexpr int RED_STRIDE = S * 64;
    constexpr int SH_FLOATS = INTERLEAVED ? (2 * ACT * RED_STRIDE) : (ACT * RED_STRIDE + ACT * 64);
    __shared__ float sh[SH_FLOATS];

    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int rg = __builtin_amdgcn_readfirstlane((int) blockIdx.x);
    const uint8_t * const base_g = A.Wg + (int64_t) rg * A.rgb;
    const uint8_t * const base_u = A.Wu + (int64_t) rg * A.rgb;
    const uint32_t loff = (uint32_t) (lane << 4);
    const int nsb = A.nsb;
    const int N = A.N, row = rg * 64 + lane;

    if constexpr (INTERLEAVED) {
        float facc_g[REG_ACC ? ACT : 1];
        float facc_u[REG_ACC ? ACT : 1];
        if constexpr (REG_ACC) {
#pragma unroll
            for (int t = 0; t < ACT; ++t) { facc_g[t] = 0.0f; facc_u[t] = 0.0f; }
        } else {
#pragma unroll
            for (int t = 0; t < ACT; ++t) {
                sh[t * RED_STRIDE + wv * 64 + lane] = 0.0f;
                sh[(ACT + t) * RED_STRIDE + wv * 64 + lane] = 0.0f;
            }
        }
        if (wv < nsb) {
            const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg_in + (int64_t) wv * SBR;
            gl_u32x16 n[CF];
#pragma unroll
            for (int k = 0; k < CF; ++k) n[k] = *(const GL_CAS gl_u32x16 *) (q + k * GW_REC_H);
            const uint8_t * sb_g = base_g + (int64_t) wv * SBS;
            const uint8_t * sb_u = base_u + (int64_t) wv * SBS;
            uint32_t hacc[ACT];
            uint32_t cpf = 0u;
            if constexpr (NT >= 8) cpf = g9_code_pf<8>(threadIdx.x);
            else if constexpr (NT >= 4) cpf = g9_code_pf<4>(threadIdx.x);
            if constexpr (TOP_PREF) {
                gl_u32x4 wn[9];
#pragma unroll
                for (int qq = 0; qq < 9; ++qq) wn[qq] = gl_w4_ld_w<NT_LOAD>(sb_g + qq * QST + loff);
                if constexpr (NT >= 4) g9_code_pf_done(cpf);
#pragma clang loop unroll(disable)
                for (int j = wv; j < nsb; j += W_TOT) {
                    const bool has_next = (j + W_TOT < nsb);
#pragma clang loop unroll(disable)
                    for (int gu = 0; gu < 2; ++gu) {
                        gl_u32x4 cur[9];
#pragma unroll
                        for (int qq = 0; qq < 9; ++qq) cur[qq] = wn[qq];
                        if (gu == 0 || has_next) {
                            const uint8_t * const pref_p = (gu == 0) ? sb_u : (sb_g + STEP);
#pragma unroll
                            for (int qq = 0; qq < 9; ++qq) wn[qq] = gl_w4_ld_w<NT_LOAD>(pref_p + qq * QST + loff);
                        }
                        const float dx = __half2float(__ushort_as_half((unsigned short) (cur[0].x & 0xFFFFu)));
                        const float dy = __half2float(__ushort_as_half((unsigned short) (cur[0].x >> 16)));
                        const uint32_t hr[4] = {cur[0].x, cur[0].y, cur[0].z, cur[0].w};
                        const int64_t wrap_nx = (gu == 0) ? 0 : (int64_t) W_TOT * SBR;
#pragma unroll
                        for (int t = 0; t < ACT; ++t) hacc[t] = 0u;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const uint32_t qs[8] = {cur[1 + 2 * p].x, cur[1 + 2 * p].y, cur[1 + 2 * p].z, cur[1 + 2 * p].w,
                                                    cur[2 + 2 * p].x, cur[2 + 2 * p].y, cur[2 + 2 * p].z, cur[2 + 2 * p].w};
#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                const int sb = 2 * p + u;
                                uint32_t wq[16];
                                gl_dequant_sb_f16(hr, qs, dx, dy, sb, u, wq);
                                gl_subblock_f16_nx<NT, CF, ODD>(wq, q, n, sb, wrap_nx, hacc);
                            }
                        }
#pragma unroll
                        for (int t = 0; t < ACT; ++t) {
                            const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t]));
                            const float fv = f.x + f.y;
                            if constexpr (REG_ACC) {
                                if (gu == 0) facc_g[t] += fv;
                                else         facc_u[t] += fv;
                            } else {
                                sh[(gu * ACT + t) * RED_STRIDE + wv * 64 + lane] += fv;
                            }
                        }
                    }
                    sb_g += STEP;
                    sb_u += STEP;
                    q += (int64_t) W_TOT * SBR;
                }
            } else {
                gl_u32x4 hdr = gl_w4_ld_w<NT_LOAD>(sb_g + loff);
                gl_u32x4 q0  = gl_w4_ld_w<NT_LOAD>(sb_g + 1 * QST + loff);
                gl_u32x4 q1  = gl_w4_ld_w<NT_LOAD>(sb_g + 2 * QST + loff);
                if constexpr (NT >= 4) g9_code_pf_done(cpf);
#pragma clang loop unroll(disable)
                for (int j = wv; j < nsb; j += W_TOT) {
                    const bool has_next = (j + W_TOT < nsb);
#pragma clang loop unroll(disable)
                    for (int gu = 0; gu < 2; ++gu) {
                        const float dx = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xFFFFu)));
                        const float dy = __half2float(__ushort_as_half((unsigned short) (hdr.x >> 16)));
                        const uint32_t h1 = hdr.y, h2 = hdr.z, h3 = hdr.w;
                        const uint8_t * const cur_p = (gu == 0) ? sb_g : sb_u;
                        const uint8_t * const nxt_p = (gu == 0) ? sb_u : (sb_g + STEP);
                        const bool has_nxt_sb = (gu == 0) || has_next;
                        const int64_t wrap_nx = (gu == 0) ? 0 : (int64_t) W_TOT * SBR;
#pragma unroll
                        for (int t = 0; t < ACT; ++t) hacc[t] = 0u;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                const int sb = 2 * p + u;
                                const uint32_t hr[4] = {0u, h1, h2, h3};
                                uint32_t wq[16];
                                gl_dequant_sb_f16(hr, qs, dx, dy, sb, u, wq);
                                if (u == 1 && (p < 3 || has_nxt_sb)) {
                                    if (sb == 7) hdr = gl_w4_ld_w<NT_LOAD>(nxt_p + loff);
                                    const uint8_t * const nq_p = p < 3 ? (cur_p + (int64_t) (1 + 2 * (p + 1)) * QST) : (nxt_p + QST);
                                    q0 = gl_w4_ld_w<NT_LOAD>(nq_p + loff);
                                    q1 = gl_w4_ld_w<NT_LOAD>(nq_p + QST + loff);
                                }
                                gl_subblock_f16_nx<NT, CF, ODD>(wq, q, n, sb, wrap_nx, hacc);
                                __builtin_amdgcn_sched_barrier(0);
                            }
                        }
#pragma unroll
                        for (int t = 0; t < ACT; ++t) {
                            const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t]));
                            const float fv = f.x + f.y;
                            if constexpr (REG_ACC) {
                                if (gu == 0) facc_g[t] += fv;
                                else         facc_u[t] += fv;
                            } else {
                                sh[(gu * ACT + t) * RED_STRIDE + wv * 64 + lane] += fv;
                            }
                        }
                    }
                    sb_g += STEP;
                    sb_u += STEP;
                    q += (int64_t) W_TOT * SBR;
                }
            }
        }
        if constexpr (REG_ACC) {
#pragma unroll
            for (int t = 0; t < ACT; ++t) {
                sh[t * RED_STRIDE + wv * 64 + lane] = facc_g[t];
                sh[(ACT + t) * RED_STRIDE + wv * 64 + lane] = facc_u[t];
            }
        }
        g9_lsync();
        if (wv == 0 && row < N) {
#pragma unroll
            for (int t = 0; t < ACT; ++t) {
                if (t < A.nt) {
                    float g0 = 0.0f, u0 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) g0 += sh[t * RED_STRIDE + v * 64 + lane];
#pragma unroll
                    for (int v = 0; v < S; ++v) u0 += sh[(ACT + t) * RED_STRIDE + v * 64 + lane];
                    const float val = (g0 / (1.0f + expf(-g0))) * u0;
                    glw4::store_lane_h(val, ylg_out, row >> 5, t, NT, A.nt, lane & 31);
                }
            }
        }
    } else {
        float * const gate_out = sh + ACT * RED_STRIDE;
        uint32_t cpf = 0u;
        if constexpr (NT >= 8) cpf = g9_code_pf<8>(threadIdx.x);
        else if constexpr (NT >= 4) cpf = g9_code_pf<4>(threadIdx.x);
#pragma clang loop unroll(disable)
        for (int gu = 0; gu < 2; ++gu) {
#pragma unroll
            for (int t = 0; t < ACT; ++t) sh[t * RED_STRIDE + wv * 64 + lane] = 0.0f;
            if (wv < nsb) {
                const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg_in + (int64_t) wv * SBR;
                gl_u32x16 n[CF];
#pragma unroll
                for (int k = 0; k < CF; ++k) n[k] = *(const GL_CAS gl_u32x16 *) (q + k * GW_REC_H);
                const uint8_t * sb_p = (gu == 0 ? base_g : base_u) + (int64_t) wv * SBS;
                uint32_t hacc[ACT];
                gl_u32x4 hdr = gl_w4_ld_w<NT_LOAD>(sb_p + loff);
                gl_u32x4 q0  = gl_w4_ld_w<NT_LOAD>(sb_p + 1 * QST + loff);
                gl_u32x4 q1  = gl_w4_ld_w<NT_LOAD>(sb_p + 2 * QST + loff);
                if (gu == 0 && NT >= 4) g9_code_pf_done(cpf);
                if constexpr (FLUSH_SB > 1) {
#pragma unroll
                    for (int t = 0; t < ACT; ++t) hacc[t] = 0u;
                }
                int fl_cnt = 0;
#pragma clang loop unroll(disable)
                for (int j = wv; j < nsb; j += W_TOT) {
                    const float dx = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xFFFFu)));
                    const float dy = __half2float(__ushort_as_half((unsigned short) (hdr.x >> 16)));
                    const uint32_t h1 = hdr.y, h2 = hdr.z, h3 = hdr.w;
                    const bool has_next = (j + W_TOT < nsb);
                    const uint8_t * const next_p = has_next ? sb_p + STEP : sb_p;
                    if constexpr (FLUSH_SB == 1) {
#pragma unroll
                        for (int t = 0; t < ACT; ++t) hacc[t] = 0u;
                    }
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int sb = 2 * p + u;
                            const uint32_t hr[4] = {0u, h1, h2, h3};
                            uint32_t wq[16];
                            gl_dequant_sb_f16(hr, qs, dx, dy, sb, u, wq);
                            if (u == 1 && (p < 3 || has_next)) {
                                if (sb == 7) hdr = gl_w4_ld_w<NT_LOAD>(next_p + loff);
                                const uint8_t * const nq_p = p < 3 ? (sb_p + (int64_t) (1 + 2 * (p + 1)) * QST) : (next_p + QST);
                                q0 = gl_w4_ld_w<NT_LOAD>(nq_p + loff);
                                q1 = gl_w4_ld_w<NT_LOAD>(nq_p + QST + loff);
                            }
                            gl_subblock_f16<NT, W_TOT, SBR, CF, ODD>(wq, q, n, sb, hacc);
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                    if constexpr (FLUSH_SB == 1) {
#pragma unroll
                        for (int t = 0; t < ACT; ++t) {
                            const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t]));
                            sh[t * RED_STRIDE + wv * 64 + lane] += f.x + f.y;
                        }
                    } else if (++fl_cnt == FLUSH_SB || !has_next) {
#pragma unroll
                        for (int t = 0; t < ACT; ++t) {
                            const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t]));
                            sh[t * RED_STRIDE + wv * 64 + lane] += f.x + f.y;
                            hacc[t] = 0u;
                        }
                        fl_cnt = 0;
                    }
                    sb_p = next_p;
                    q += (int64_t) W_TOT * SBR;
                }
            }
            g9_lsync();
            if (gu == 0) {
                if (wv == 0 && row < N) {
#pragma unroll
                    for (int t = 0; t < ACT; ++t) {
                        if (t < A.nt) {
                            float s0 = 0.0f;
#pragma unroll
                            for (int v = 0; v < S; ++v) s0 += sh[t * RED_STRIDE + v * 64 + lane];
                            gate_out[t * 64 + lane] = s0;
                        }
                    }
                }
                g9_lsync();
            }
        }
        if (wv == 0 && row < N) {
#pragma unroll
            for (int t = 0; t < ACT; ++t) {
                if (t < A.nt) {
                    float u0 = 0.0f;
#pragma unroll
                    for (int v = 0; v < S; ++v) u0 += sh[t * RED_STRIDE + v * 64 + lane];
                    const float g0 = gate_out[t * 64 + lane];
                    const float val = (g0 / (1.0f + expf(-g0))) * u0;
                    glw4::store_lane_h(val, ylg_out, row >> 5, t, NT, A.nt, lane & 31);
                }
            }
        }
    }
}

// Wave 24 Track E: k_gl_w4_tile16 — register-tiled wide-verify (nt = 9..16) packed-FP16 Q4_K micro-GEMM for gfx900.
// Key breakthroughs vs k_gl_w4_f16 at W=12..16:
//   1. Half-subblock dequantization (wq[8] = 8 VGPRs vs 16) + zero facc VGPRs -> ~48 VGPRs total (0 B scratch spills, 4 waves/SIMD).
//   2. Accumulates FLUSH_SB=4 superblocks (1024 weights) purely in half2 hacc[ACT] registers -> ZERO LDS traffic inside the K-loop
//      (for K=6656 with W_TOT=8, the entire matrix completes in a single chunk with 0 mid-loop flushes!).
//   3. Compact staged 4-column LDS reduction: out_acc[ACT][64] (<=4 KiB) + red_lds[4][S*64] (4 KiB at S=4, 8 KiB at S=8)
//      = 8 KiB (S=4) / 12 KiB (S=8) total LDS (vs 32 KiB in k_gl_w4_f16 -> full 4 waves/SIMD occupancy on Vega 10!).
//   4. Nontemporal weight quad loads (NT_LOAD) keep 4 MB L2 clean for w4y activations & KV cache; single weight read across all columns.
template <int NT, int S, int PARTS, int CF, bool ODD, bool NT_LOAD, int FLUSH_SB = GLW4_TILE16_FLUSH_SB>
__global__ void __launch_bounds__(S * 64)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(4)))
#endif
k_gl_w4_tile16(GlW4A A, const uint32_t * __restrict__ ylg, int * __restrict__ flag, float * __restrict__ pbuf) {
    static_assert(NT >= 10 && NT <= GW_NT && (NT % CF == 0), "tile16 NT in {10,12,14,16}");
    static_assert(!ODD || CF == 2, "tile16 ODD requires CF == 2");
    constexpr int ACT = NT - (ODD ? 1 : 0);
    constexpr int W_TOT = S * PARTS;
    constexpr int R_BLK = GLW4_TILE16_RED_BLK;
    constexpr int64_t SBS = 36 * 256;
    constexpr int64_t QST = 1024;
    constexpr int64_t STEP = (int64_t) W_TOT * SBS;
    constexpr int64_t SBR = 8 * NT * GW_REC_H;
    constexpr int64_t WRAP_NX = (int64_t) W_TOT * SBR;
    static_assert(gl_w4_tile16_lds_bytes(ACT, S) <= 16384, "k_gl_w4_tile16 LDS must stay <= 16 KiB");

    __shared__ float out_acc[ACT][64];
    __shared__ float red_lds[R_BLK][S * 64];

    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int pt = (PARTS > 1) ? __builtin_amdgcn_readfirstlane((int) blockIdx.y) : 0;
    const int wave = pt * S + wv;
    int i_v = 0;
#pragma unroll
    for (int z = 1; z < GW_JOBS; ++z) i_v += (int) blockIdx.x >= A.rg0[z];
    const int i = __builtin_amdgcn_readfirstlane(i_v);
    const int rg = __builtin_amdgcn_readfirstlane((int) blockIdx.x - A.rg0[i]);
    const uint8_t * const base_p = A.j[i].W + (int64_t) rg * A.j[i].rgb;
    const uint32_t loff = (uint32_t) (lane << 4);
    const int nsb = A.nsb;
    const int N = A.j[i].N, row = rg * 64 + lane;
    float * const out = A.j[i].out;
    const int64_t os = A.j[i].os;

    const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg + (int64_t) wave * SBR;
    const uint8_t * sb_p = base_p + (int64_t) wave * SBS;
    gl_u32x8 n[CF];
    gl_u32x4 hdr{}, q0{}, q1{};
    const uint32_t cpf = g9_code_pf<8>(threadIdx.x);
    if (wave < nsb) {
#pragma unroll
        for (int k = 0; k < CF; ++k) n[k] = *(const GL_CAS gl_u32x8 *) (q + k * GW_REC_H);
        hdr = gl_w4_ld_w<NT_LOAD>(sb_p + loff);
        q0  = gl_w4_ld_w<NT_LOAD>(sb_p + 1 * QST + loff);
        q1  = gl_w4_ld_w<NT_LOAD>(sb_p + 2 * QST + loff);
    }
    g9_code_pf_done(cpf);

    int j = wave;
    const int rg_gl = (int) blockIdx.x;
    float * const p_mine = (PARTS > 1) ? (pbuf + (size_t) (rg_gl * 2 + pt) * GW_NT * 64) : nullptr;

#pragma clang loop unroll(disable)
    for (int jc = 0; jc < nsb; jc += W_TOT * FLUSH_SB) {
        const int j_lim = (jc + W_TOT * FLUSH_SB < nsb) ? (jc + W_TOT * FLUSH_SB) : nsb;
        const bool first_chunk = (jc == 0);
        const bool last_chunk = (j_lim >= nsb);
        uint32_t hacc[ACT];
#pragma unroll
        for (int t = 0; t < ACT; ++t) hacc[t] = 0u;

#pragma clang loop unroll(disable)
        for (; j < j_lim; j += W_TOT) {
            const float dx = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xFFFFu)));
            const float dy = __half2float(__ushort_as_half((unsigned short) (hdr.x >> 16)));
            const uint32_t h1 = hdr.y, h2 = hdr.z, h3 = hdr.w;
            const bool has_next = (j + W_TOT < nsb);
            const uint8_t * const next_p = has_next ? (sb_p + STEP) : sb_p;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t qs0[4] = {q0.x, q0.y, q0.z, q0.w};
                const uint32_t qs1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int sb = 2 * p + u;
                    const uint32_t hr[4] = {0u, h1, h2, h3};
                    int sc, mm;
                    glw4::scale_min(hr, sb, sc, mm);
                    const uint32_t dsc_h2 = __builtin_bit_cast(uint32_t, __float2half2_rn(dx * (float) sc));
                    const uint32_t ndm_h2 = __builtin_bit_cast(uint32_t, __float2half2_rn(-(dy * (float) mm)));
                    uint32_t wq[8];
                    gl_dequant_half_f16(qs0, dsc_h2, ndm_h2, u, wq);
                    if (u == 1 && (p < 3 || has_next)) {
                        const uint8_t * const nq_p = p < 3 ? (sb_p + (int64_t) (1 + 2 * (p + 1)) * QST) : (next_p + QST);
                        q0 = gl_w4_ld_w<NT_LOAD>(nq_p + loff);
                    }
                    gl_half_subblock_f16<NT, CF, ODD>(wq, q, n, sb, 0, WRAP_NX, hacc);
                    gl_dequant_half_f16(qs1, dsc_h2, ndm_h2, u, wq);
                    if (u == 1 && (p < 3 || has_next)) {
                        if (sb == 7) hdr = gl_w4_ld_w<NT_LOAD>(next_p + loff);
                        const uint8_t * const nq_p = p < 3 ? (sb_p + (int64_t) (1 + 2 * (p + 1)) * QST) : (next_p + QST);
                        q1 = gl_w4_ld_w<NT_LOAD>(nq_p + QST + loff);
                    }
                    gl_half_subblock_f16<NT, CF, ODD>(wq, q, n, sb, 1, WRAP_NX, hacc);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            sb_p = next_p;
            q += WRAP_NX;
        }

        // Staged 4-column wave reduction into out_acc (or directly to out/pbuf on last_chunk).
#pragma unroll
        for (int t0 = 0; t0 < ACT; t0 += R_BLK) {
#pragma unroll
            for (int k = 0; k < R_BLK; ++k) {
                if (t0 + k < ACT) {
                    const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t0 + k]));
                    red_lds[k][wv * 64 + lane] = f.x + f.y;
                }
            }
            g9_lsync();
            if (wv == 0) {
#pragma unroll
                for (int k = 0; k < R_BLK; ++k) {
                    if (t0 + k < ACT) {
                        const int t = t0 + k;
                        float s = 0.0f;
#pragma unroll
                        for (int v = 0; v < S; ++v) s += red_lds[k][v * 64 + lane];
                        const float tot = first_chunk ? s : (out_acc[t][lane] + s);
                        if (!last_chunk) {
                            out_acc[t][lane] = tot;
                        } else if constexpr (PARTS > 1) {
                            out_acc[t][lane] = tot;
                            if (row < N && t < A.nt) __builtin_nontemporal_store(tot, p_mine + t * 64 + lane);
                        } else {
                            if (row < N && t < A.nt) out[t * os + row] = tot;
                        }
                    }
                }
            }
            if (t0 + R_BLK < ACT || !last_chunk) g9_lsync();
        }
    }

    if constexpr (PARTS > 1) {
        if (wv != 0) return;
        int * const fl = flag + rg_gl * 16;
        const float * const p_other = pbuf + (size_t) (rg_gl * 2 + (1 - pt)) * GW_NT * 64;
        __threadfence();
        int old = 0;
        if (lane == 0) old = __hip_atomic_fetch_add(fl, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        old = __shfl(old, 0, 64);
        if (old == 1) {
            if (lane == 0) __hip_atomic_store(fl, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (row < N) {
#pragma unroll
                for (int t = 0; t < ACT; ++t) {
                    if (t < A.nt) {
                        const float o0 = __builtin_nontemporal_load(p_other + t * 64 + lane);
                        const float s0 = out_acc[t][lane];
                        out[t * os + row] = (pt == 0) ? (s0 + o0) : (o0 + s0);
                    }
                }
            }
        }
    }
}

// Wave 24 Track E: k_gl_w4_tile16_glu — fused register-tiled gate + up + SwiGLU -> half2 w4y_out (nt = 9..16).
// Uses chunk-interleaved Wg/Wu tiles (FLUSH_SB=4 superblocks/chunk, 100% ylg_in L2/K-cache reuse between Wg and Wu)
// with staged 4-column LDS reduction: total LDS = 12 KiB (S=4) / 16 KiB (S=8) vs 36 KiB in baseline k_gl_w4_f16_glu
// (2.25x-3x less LDS -> doubles occupancy to 4 waves/SIMD, 0 VGPR spills, zero g_/u_ HBM2 traffic).
template <int NT, int S, int CF, bool ODD, bool NT_LOAD, int FLUSH_SB = GLW4_TILE16_FLUSH_SB>
__global__ void __launch_bounds__(S * 64)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(4)))
#endif
k_gl_w4_tile16_glu(GlW4GluA A, const uint32_t * __restrict__ ylg_in, uint32_t * __restrict__ ylg_out) {
    static_assert(NT >= 10 && NT <= GW_NT && (NT % CF == 0), "tile16_glu NT in {10,12,14,16}");
    static_assert(!ODD || CF == 2, "tile16_glu ODD requires CF == 2");
    constexpr int ACT = NT - (ODD ? 1 : 0);
    constexpr int W_TOT = S;
    constexpr int R_BLK = GLW4_TILE16_RED_BLK;
    constexpr int64_t SBS = 36 * 256;
    constexpr int64_t QST = 1024;
    constexpr int64_t STEP = (int64_t) W_TOT * SBS;
    constexpr int64_t SBR = 8 * NT * GW_REC_H;
    constexpr int64_t WRAP_NX = (int64_t) W_TOT * SBR;
    static_assert(gl_w4_tile16_glu_lds_bytes(ACT, S) <= 16384, "k_gl_w4_tile16_glu LDS must stay <= 16 KiB");

    __shared__ float gate_acc[ACT][64];
    __shared__ float up_acc[ACT][64];
    __shared__ float red_lds[R_BLK][S * 64];

    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int rg = __builtin_amdgcn_readfirstlane((int) blockIdx.x);
    const uint8_t * const base_g = A.Wg + (int64_t) rg * A.rgb;
    const uint8_t * const base_u = A.Wu + (int64_t) rg * A.rgb;
    const uint32_t loff = (uint32_t) (lane << 4);
    const int nsb = A.nsb;
    const int N = A.N, row = rg * 64 + lane;
    const uint32_t cpf = g9_code_pf<8>(threadIdx.x);

#pragma clang loop unroll(disable)
    for (int jc = 0; jc < nsb; jc += W_TOT * FLUSH_SB) {
        const int j_lim = (jc + W_TOT * FLUSH_SB < nsb) ? (jc + W_TOT * FLUSH_SB) : nsb;
        const bool first_chunk = (jc == 0);
        const bool last_chunk = (j_lim >= nsb);
        const int j_start = jc + wv;

#pragma clang loop unroll(disable)
        for (int gu = 0; gu < 2; ++gu) {
            uint32_t hacc[ACT];
#pragma unroll
            for (int t = 0; t < ACT; ++t) hacc[t] = 0u;

            if (j_start < j_lim) {
                const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg_in + (int64_t) j_start * SBR;
                gl_u32x8 n[CF];
#pragma unroll
                for (int k = 0; k < CF; ++k) n[k] = *(const GL_CAS gl_u32x8 *) (q + k * GW_REC_H);
                const uint8_t * sb_p = (gu == 0 ? base_g : base_u) + (int64_t) j_start * SBS;
                gl_u32x4 hdr = gl_w4_ld_w<NT_LOAD>(sb_p + loff);
                gl_u32x4 q0  = gl_w4_ld_w<NT_LOAD>(sb_p + 1 * QST + loff);
                gl_u32x4 q1  = gl_w4_ld_w<NT_LOAD>(sb_p + 2 * QST + loff);
                if (first_chunk && gu == 0) g9_code_pf_done(cpf);

#pragma clang loop unroll(disable)
                for (int j = j_start; j < j_lim; j += W_TOT) {
                    const float dx = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xFFFFu)));
                    const float dy = __half2float(__ushort_as_half((unsigned short) (hdr.x >> 16)));
                    const uint32_t h1 = hdr.y, h2 = hdr.z, h3 = hdr.w;
                    const bool has_next = (j + W_TOT < j_lim);
                    const uint8_t * const next_p = has_next ? (sb_p + STEP) : sb_p;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t qs0[4] = {q0.x, q0.y, q0.z, q0.w};
                        const uint32_t qs1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int sb = 2 * p + u;
                            const uint32_t hr[4] = {0u, h1, h2, h3};
                            int sc, mm;
                            glw4::scale_min(hr, sb, sc, mm);
                            const uint32_t dsc_h2 = __builtin_bit_cast(uint32_t, __float2half2_rn(dx * (float) sc));
                            const uint32_t ndm_h2 = __builtin_bit_cast(uint32_t, __float2half2_rn(-(dy * (float) mm)));
                            uint32_t wq[8];
                            gl_dequant_half_f16(qs0, dsc_h2, ndm_h2, u, wq);
                            if (u == 1 && (p < 3 || has_next)) {
                                const uint8_t * const nq_p = p < 3 ? (sb_p + (int64_t) (1 + 2 * (p + 1)) * QST) : (next_p + QST);
                                q0 = gl_w4_ld_w<NT_LOAD>(nq_p + loff);
                            }
                            gl_half_subblock_f16<NT, CF, ODD>(wq, q, n, sb, 0, WRAP_NX, hacc);
                            gl_dequant_half_f16(qs1, dsc_h2, ndm_h2, u, wq);
                            if (u == 1 && (p < 3 || has_next)) {
                                if (sb == 7) hdr = gl_w4_ld_w<NT_LOAD>(next_p + loff);
                                const uint8_t * const nq_p = p < 3 ? (sb_p + (int64_t) (1 + 2 * (p + 1)) * QST) : (next_p + QST);
                                q1 = gl_w4_ld_w<NT_LOAD>(nq_p + QST + loff);
                            }
                            gl_half_subblock_f16<NT, CF, ODD>(wq, q, n, sb, 1, WRAP_NX, hacc);
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                    sb_p = next_p;
                    q += WRAP_NX;
                }
            }

#pragma unroll
            for (int t0 = 0; t0 < ACT; t0 += R_BLK) {
#pragma unroll
                for (int k = 0; k < R_BLK; ++k) {
                    if (t0 + k < ACT) {
                        const float2 f = __half22float2(__builtin_bit_cast(__half2, hacc[t0 + k]));
                        red_lds[k][wv * 64 + lane] = f.x + f.y;
                    }
                }
                g9_lsync();
                if (wv == 0) {
#pragma unroll
                    for (int k = 0; k < R_BLK; ++k) {
                        if (t0 + k < ACT) {
                            const int t = t0 + k;
                            float s = 0.0f;
#pragma unroll
                            for (int v = 0; v < S; ++v) s += red_lds[k][v * 64 + lane];
                            if (gu == 0) {
                                gate_acc[t][lane] = first_chunk ? s : (gate_acc[t][lane] + s);
                            } else if (!last_chunk) {
                                up_acc[t][lane] = first_chunk ? s : (up_acc[t][lane] + s);
                            } else if (row < N && t < A.nt) {
                                const float u0 = first_chunk ? s : (up_acc[t][lane] + s);
                                const float g0 = gate_acc[t][lane];
                                const float val = (g0 / (1.0f + expf(-g0))) * u0;
                                glw4::store_lane_h(val, ylg_out, row >> 5, t, NT, A.nt, lane & 31);
                            }
                        }
                    }
                }
                if (t0 + R_BLK < ACT || gu == 0 || !last_chunk) g9_lsync();
            }
        }
    }
}

// the PARTS == 2 launches' flags and part sums (2 MiB), one set a stream: launches of one stream follow each other, those of two streams
// on a card (G9_TSPLIT=a,a: both ranks; a drafter's own stream) run at the same time. Never freed: graphs hold the pointers.
struct W4PartPool {
    static constexpr int MAX_RG = 256;
    struct Buf { int * fl = nullptr; float * pb = nullptr; };
    std::mutex mu;
    std::map<std::pair<int, hipStream_t>, Buf> m;
    Buf get(hipStream_t st) {
        int dev = 0;
        G9_CK(hipGetDevice(&dev));
        std::lock_guard<std::mutex> lk(mu);
        Buf & b = m[{dev, st}];
        if (!b.fl) {
            // the flags are zeroed on st, ahead of its launches. No wait for the card here: with both ranks on it, the other one's
            // all-reduce may be spinning there for a sum this thread has yet to launch
            constexpr size_t fb = (size_t) MAX_RG * 16 * sizeof(int);
            G9_CK(hipMalloc((void **) &b.pb, (size_t) MAX_RG * 2 * GW_NT * 64 * sizeof(float)));
            G9_CK(hipMalloc((void **) &b.fl, fb));
            G9_CK(hipMemsetAsync(b.fl, 0, fb, st));
        }
        return b;
    }
};
static W4PartPool g_w4_parts;

template <int S, bool TOP_PREF_SMALL, int PARTS>
static void launch_w4_impl(int ntl, dim3 g, const GlW4A & a, const uint32_t * y, int * fl, float * pb, hipStream_t st) {
    switch (ntl) {
        case 1:  k_gl_w4<1,  S, TOP_PREF_SMALL, PARTS><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
        case 2:  k_gl_w4<2,  S, TOP_PREF_SMALL, PARTS><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
        case 4:  k_gl_w4<4,  S, TOP_PREF_SMALL, PARTS><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
        case 6:  k_gl_w4<6,  S, false, PARTS><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
        case 8:  k_gl_w4<8,  S, false, PARTS><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
        case 10: k_gl_w4<10, S, false, PARTS><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
        case 12: k_gl_w4<12, S, false, PARTS><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
        case 14: k_gl_w4<14, S, false, PARTS><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
        default: k_gl_w4<16, S, false, PARTS><<<g, S * 64, 0, st>>>(a, y, fl, pb); break;
    }
}

static bool gl_w4_use_nt() {
    // G9_GL_W4_NT (default 1 on gfx900 and generic): nontemporal/streaming weight loads (L2 bypass for weights, cached w4y)
    static const bool on = !getenv("G9_GL_W4_NT") || atoi(getenv("G9_GL_W4_NT")) != 0;
    return on;
}

template <int NT, int S, bool TOP_PREF, int PARTS, bool NT_LOAD, int FLUSH_SB = 1>
static void launch_w4_f16_nt(dim3 g, const GlW4A & a, const uint32_t * y, int * fl, float * pb, hipStream_t st) {
    if constexpr (NT >= 4) {
        // G9_GL_W4_DB (default 1): two columns' activation records in flight; 0: one (A/B, the same bits)
        static const bool db = !getenv("G9_GL_W4_DB") || atoi(getenv("G9_GL_W4_DB")) != 0;
        if (db) {
            if (a.nt < NT) { k_gl_w4_f16<NT, S, TOP_PREF, PARTS, 2, true, NT_LOAD, FLUSH_SB><<<g, S * 64, 0, st>>>(a, y, fl, pb); return; }
            k_gl_w4_f16<NT, S, TOP_PREF, PARTS, 2, false, NT_LOAD, FLUSH_SB><<<g, S * 64, 0, st>>>(a, y, fl, pb);
            return;
        }
    }
    k_gl_w4_f16<NT, S, TOP_PREF, PARTS, 1, false, NT_LOAD, FLUSH_SB><<<g, S * 64, 0, st>>>(a, y, fl, pb);
}

template <int S, bool TOP_PREF_SMALL, int PARTS, bool NT_LOAD>
static void launch_w4_f16_impl(int ntl, dim3 g, const GlW4A & a, const uint32_t * y, int * fl, float * pb, hipStream_t st) {
    switch (ntl) {
        case 1:  launch_w4_f16_nt<1,  S, TOP_PREF_SMALL, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        case 2:  launch_w4_f16_nt<2,  S, TOP_PREF_SMALL, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        case 4:  launch_w4_f16_nt<4,  S, TOP_PREF_SMALL, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        case 6:  launch_w4_f16_nt<6,  S, false, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        case 8:  launch_w4_f16_nt<8,  S, false, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        case 10: launch_w4_f16_nt<10, S, false, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        case 12: launch_w4_f16_nt<12, S, false, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        case 14: launch_w4_f16_nt<14, S, false, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        default: launch_w4_f16_nt<16, S, false, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
    }
}

// G9_GL_W4_FAST16=1 wide-verify dispatcher (ntl in {12, 14, 16}): FLUSH_SB = 2 (halves LDS RMWs), S=4/PARTS=2 up to 256 rg
template <int S, int PARTS, bool NT_LOAD>
static void launch_w4_f16_fast16(int ntl, dim3 g, const GlW4A & a, const uint32_t * y, int * fl, float * pb, hipStream_t st) {
    switch (ntl) {
        case 12: launch_w4_f16_nt<12, S, false, PARTS, NT_LOAD, 2>(g, a, y, fl, pb, st); break;
        case 14: launch_w4_f16_nt<14, S, false, PARTS, NT_LOAD, 2>(g, a, y, fl, pb, st); break;
        default: launch_w4_f16_nt<16, S, false, PARTS, NT_LOAD, 2>(g, a, y, fl, pb, st); break;
    }
}

// G9_GL_W4_TILE16=1 register-tiled wide-verify dispatcher (nt = 9..16 -> ntl in {10, 12, 14, 16})
template <int NT, int S, int PARTS, bool NT_LOAD>
static void launch_w4_tile16_nt(dim3 g, const GlW4A & a, const uint32_t * y, int * fl, float * pb, hipStream_t st) {
    static const bool db = !getenv("G9_GL_W4_DB") || atoi(getenv("G9_GL_W4_DB")) != 0;
    if (db) {
        if (a.nt < NT) { k_gl_w4_tile16<NT, S, PARTS, 2, true,  NT_LOAD><<<g, S * 64, 0, st>>>(a, y, fl, pb); return; }
        k_gl_w4_tile16<NT, S, PARTS, 2, false, NT_LOAD><<<g, S * 64, 0, st>>>(a, y, fl, pb);
        return;
    }
    k_gl_w4_tile16<NT, S, PARTS, 1, false, NT_LOAD><<<g, S * 64, 0, st>>>(a, y, fl, pb);
}

template <int S, int PARTS, bool NT_LOAD>
static void launch_w4_tile16(int ntl, dim3 g, const GlW4A & a, const uint32_t * y, int * fl, float * pb, hipStream_t st) {
    switch (ntl) {
        case 10: launch_w4_tile16_nt<10, S, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        case 12: launch_w4_tile16_nt<12, S, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        case 14: launch_w4_tile16_nt<14, S, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
        default: launch_w4_tile16_nt<16, S, PARTS, NT_LOAD>(g, a, y, fl, pb, st); break;
    }
}

template <int NT, int S, bool NT_LOAD>
static void launch_w4_tile16_glu_nt(dim3 g, const GlW4GluA & a, const uint32_t * yin, uint32_t * yout, hipStream_t st) {
    static const bool db = !getenv("G9_GL_W4_DB") || atoi(getenv("G9_GL_W4_DB")) != 0;
    if (db) {
        if (a.nt < NT) { k_gl_w4_tile16_glu<NT, S, 2, true,  NT_LOAD><<<g, S * 64, 0, st>>>(a, yin, yout); return; }
        k_gl_w4_tile16_glu<NT, S, 2, false, NT_LOAD><<<g, S * 64, 0, st>>>(a, yin, yout);
        return;
    }
    k_gl_w4_tile16_glu<NT, S, 1, false, NT_LOAD><<<g, S * 64, 0, st>>>(a, yin, yout);
}

template <int S, bool NT_LOAD>
static void launch_w4_tile16_glu(int ntl, dim3 g, const GlW4GluA & a, const uint32_t * yin, uint32_t * yout, hipStream_t st) {
    switch (ntl) {
        case 10: launch_w4_tile16_glu_nt<10, S, NT_LOAD>(g, a, yin, yout, st); break;
        case 12: launch_w4_tile16_glu_nt<12, S, NT_LOAD>(g, a, yin, yout, st); break;
        case 14: launch_w4_tile16_glu_nt<14, S, NT_LOAD>(g, a, yin, yout, st); break;
        default: launch_w4_tile16_glu_nt<16, S, NT_LOAD>(g, a, yin, yout, st); break;
    }
}

template <int NT, int S, bool TOP_PREF, bool NT_LOAD, int FLUSH_SB = 1>
static void launch_w4_glu_nt(dim3 g, const GlW4GluA & a, const uint32_t * yin, uint32_t * yout, hipStream_t st) {
    if constexpr (NT >= 4) {
        static const bool db = !getenv("G9_GL_W4_DB") || atoi(getenv("G9_GL_W4_DB")) != 0;
        if (db) {
            if (a.nt < NT) { k_gl_w4_f16_glu<NT, S, TOP_PREF, 2, true, NT_LOAD, FLUSH_SB><<<g, S * 64, 0, st>>>(a, yin, yout); return; }
            k_gl_w4_f16_glu<NT, S, TOP_PREF, 2, false, NT_LOAD, FLUSH_SB><<<g, S * 64, 0, st>>>(a, yin, yout);
            return;
        }
    }
    k_gl_w4_f16_glu<NT, S, TOP_PREF, 1, false, NT_LOAD, FLUSH_SB><<<g, S * 64, 0, st>>>(a, yin, yout);
}

template <int S, bool TOP_PREF_SMALL, bool NT_LOAD>
static void launch_w4_glu_impl(int ntl, dim3 g, const GlW4GluA & a, const uint32_t * yin, uint32_t * yout, hipStream_t st) {
    switch (ntl) {
        case 1:  launch_w4_glu_nt<1,  S, TOP_PREF_SMALL, NT_LOAD>(g, a, yin, yout, st); break;
        case 2:  launch_w4_glu_nt<2,  S, TOP_PREF_SMALL, NT_LOAD>(g, a, yin, yout, st); break;
        case 4:  launch_w4_glu_nt<4,  S, TOP_PREF_SMALL, NT_LOAD>(g, a, yin, yout, st); break;
        case 6:  launch_w4_glu_nt<6,  S, false, NT_LOAD>(g, a, yin, yout, st); break;
        case 8:  launch_w4_glu_nt<8,  S, false, NT_LOAD>(g, a, yin, yout, st); break;
        case 10: launch_w4_glu_nt<10, S, false, NT_LOAD>(g, a, yin, yout, st); break;
        case 12: launch_w4_glu_nt<12, S, false, NT_LOAD>(g, a, yin, yout, st); break;
        case 14: launch_w4_glu_nt<14, S, false, NT_LOAD>(g, a, yin, yout, st); break;
        default: launch_w4_glu_nt<16, S, false, NT_LOAD>(g, a, yin, yout, st); break;
    }
}

// G9_GL_W4_FAST16=1 wide-verify GLU dispatcher (ntl in {12, 14, 16}): S=4 cuts LDS from 36 KiB -> 20 KiB (3-4 waves/EU vs 2) + FLUSH_SB=2
template <bool NT_LOAD>
static void launch_w4_glu_fast16(int ntl, dim3 g, const GlW4GluA & a, const uint32_t * yin, uint32_t * yout, hipStream_t st) {
    switch (ntl) {
        case 12: launch_w4_glu_nt<12, 4, false, NT_LOAD, 2>(g, a, yin, yout, st); break;
        case 14: launch_w4_glu_nt<14, 4, false, NT_LOAD, 2>(g, a, yin, yout, st); break;
        default: launch_w4_glu_nt<16, 4, false, NT_LOAD, 2>(g, a, yin, yout, st); break;
    }
}

static void dispatch_w4(int S, int ntl, const GlW4A & a, const uint32_t * y, hipStream_t st) {
    const int nrg = a.rg0[GW_JOBS];
    static const int p2_max = getenv("G9_GL_W4_P2") ? atoi(getenv("G9_GL_W4_P2")) : 96;
    if (S == 8 && nrg <= p2_max && nrg <= W4PartPool::MAX_RG && a.nsb >= 12) {
        const W4PartPool::Buf b = g_w4_parts.get(st);
        launch_w4_impl<4, false, 2>(ntl, dim3((unsigned) nrg, 2), a, y, b.fl, b.pb, st);
        return;
    }
    const dim3 g((unsigned) nrg);
    if (S == 4) {
        launch_w4_impl<4, true, 1>(ntl, g, a, y, nullptr, nullptr, st);
    } else if (nrg <= 72 || a.nsb <= 16) {
        launch_w4_impl<8, false, 1>(ntl, g, a, y, nullptr, nullptr, st);
    } else {
        launch_w4_impl<8, true, 1>(ntl, g, a, y, nullptr, nullptr, st);
    }
}

template <bool NT_LOAD>
static void dispatch_w4_f16_nt(int S, int ntl, const GlW4A & a, const uint32_t * y, hipStream_t st) {
    const int nrg = a.rg0[GW_JOBS];
    static const int p2_max = getenv("G9_GL_W4_P2") ? atoi(getenv("G9_GL_W4_P2")) : 96;
    if (gl_w4_use_tile16() && a.nt >= GLW4_TILE16_MIN_NT) {
        // S=4/PARTS=2 (8 KiB LDS, W_TOT=8 waves -> single chunk for K=6656, <=256 blocks fits 64 CUs with zero tail)
        if (S == 8 && nrg <= W4PartPool::MAX_RG && a.nsb >= 8) {
            const W4PartPool::Buf b = g_w4_parts.get(st);
            launch_w4_tile16<4, 2, NT_LOAD>(ntl, dim3((unsigned) nrg, 2), a, y, b.fl, b.pb, st);
            return;
        }
        const dim3 g((unsigned) nrg);
        if (S == 4 || nrg > 128) launch_w4_tile16<4, 1, NT_LOAD>(ntl, g, a, y, nullptr, nullptr, st);
        else                     launch_w4_tile16<8, 1, NT_LOAD>(ntl, g, a, y, nullptr, nullptr, st);
        return;
    }
    const bool fast16 = gl_w4_use_fast16() && ntl >= 12;
    const int p2_lim = fast16 ? (p2_max > W4PartPool::MAX_RG ? p2_max : W4PartPool::MAX_RG) : p2_max;
    if (S == 8 && nrg <= p2_lim && nrg <= W4PartPool::MAX_RG && a.nsb >= 12) {
        const W4PartPool::Buf b = g_w4_parts.get(st);
        if (fast16) launch_w4_f16_fast16<4, 2, NT_LOAD>(ntl, dim3((unsigned) nrg, 2), a, y, b.fl, b.pb, st);
        else        launch_w4_f16_impl<4, false, 2, NT_LOAD>(ntl, dim3((unsigned) nrg, 2), a, y, b.fl, b.pb, st);
        return;
    }
    const dim3 g((unsigned) nrg);
    if (fast16) {
        if (S == 4) launch_w4_f16_fast16<4, 1, NT_LOAD>(ntl, g, a, y, nullptr, nullptr, st);
        else        launch_w4_f16_fast16<8, 1, NT_LOAD>(ntl, g, a, y, nullptr, nullptr, st);
        return;
    }
    if (S == 4) {
        launch_w4_f16_impl<4, true, 1, NT_LOAD>(ntl, g, a, y, nullptr, nullptr, st);
    } else if (nrg <= 128) {
        launch_w4_f16_impl<8, false, 1, NT_LOAD>(ntl, g, a, y, nullptr, nullptr, st);
    } else {
        launch_w4_f16_impl<8, true, 1, NT_LOAD>(ntl, g, a, y, nullptr, nullptr, st);
    }
}

static void dispatch_w4_f16(int S, int ntl, const GlW4A & a, const uint32_t * y, hipStream_t st) {
    if (gl_w4_use_nt()) dispatch_w4_f16_nt<true>(S, ntl, a, y, st);
    else                dispatch_w4_f16_nt<false>(S, ntl, a, y, st);
}

static bool glu_args_ok(const DevMat & Wg, const DevMat & Wu, int nt, GlW4GluA & A, int & nrg) {
    if (!gl_w4_use_glu() || nt < 1 || nt > GW_NT) return false;
    if (!gl_w4_ok(Wg) || !gl_w4_ok(Wu)) return false;
    const V4Layout & Lg = Wg.L, & Lu = Wu.L;
    if (Lg.row || Lu.row || Lg.K != Lu.K || Lg.N != Lu.N || Lg.rg_bytes != Lu.rg_bytes || (Lg.N & 31) != 0) return false;
    nrg = (int) ((Lg.N + 63) / 64);
    const int nrg2 = 2 * nrg;
    const int nsb = (int) (Lg.K / 256);
    static const int s_env = getenv("G9_GL_W4_S") ? atoi(getenv("G9_GL_W4_S")) : 0;
    const int S = s_env == 4 ? 4 : s_env == 8 ? 8 : (nrg2 >= 1024 ? 4 : 8);
    static const int p2_max = getenv("G9_GL_W4_P2") ? atoi(getenv("G9_GL_W4_P2")) : 96;
    // Match G9_GL_W4_GLU=0's S and PARTS exactly so fused vs unfused are bit-for-bit identical everywhere.
    if (S != 8 || (nrg2 <= p2_max && nrg2 <= W4PartPool::MAX_RG && nsb >= 12)) return false;
    A = GlW4GluA{Wg.mat(0), Wu.mat(0), (int64_t) Lg.rg_bytes, (int) Lg.N, nsb, nt};
    return true;
}

static void dispatch_w4_glu(int nrg, int ntl, const GlW4GluA & a, const uint32_t * yin, uint32_t * yout, hipStream_t st) {
    const dim3 g((unsigned) nrg);
    if (gl_w4_use_tile16() && a.nt >= GLW4_TILE16_MIN_NT) {
        // S=8 (16 KiB LDS) when nrg <= 128 (fits 64 CUs at 2 blocks/CU = 4 waves/SIMD, 1 chunk for K=6656);
        // S=4 (12 KiB LDS) when nrg > 128 (e.g. dual-MI25 FFN nrg=156 fits all 156 blocks on 64 CUs with zero tail wave).
        if (gl_w4_use_nt()) {
            if (nrg <= 128) launch_w4_tile16_glu<8, true>(ntl, g, a, yin, yout, st);
            else            launch_w4_tile16_glu<4, true>(ntl, g, a, yin, yout, st);
        } else {
            if (nrg <= 128) launch_w4_tile16_glu<8, false>(ntl, g, a, yin, yout, st);
            else            launch_w4_tile16_glu<4, false>(ntl, g, a, yin, yout, st);
        }
        return;
    }
    if (gl_w4_use_fast16() && ntl >= 12) {
        if (gl_w4_use_nt()) launch_w4_glu_fast16<true>(ntl, g, a, yin, yout, st);
        else                launch_w4_glu_fast16<false>(ntl, g, a, yin, yout, st);
        return;
    }
    if (gl_w4_use_nt()) {
        if (nrg <= 128) launch_w4_glu_impl<8, false, true>(ntl, g, a, yin, yout, st);
        else            launch_w4_glu_impl<8, true,  true>(ntl, g, a, yin, yout, st);
    } else {
        if (nrg <= 128) launch_w4_glu_impl<8, false, false>(ntl, g, a, yin, yout, st);
        else            launch_w4_glu_impl<8, true,  false>(ntl, g, a, yin, yout, st);
    }
}

// columns a launch for cw real ones: 1, else even (the kernels instantiated)
int ntl_of(int cw) { return gl_w4_ntl(cw); }

static void build_w4_args(const DevMat * const * W, int nw, float * const * out, const int64_t * os, GlW4A & A, int & S) {
    if (nw < 1 || nw > GW_JOBS) throw std::runtime_error("gl_w4_mv: 1 .. 4 matrices");
    const int64_t K = W[0]->L.K;
    A = GlW4A{};
    A.nsb = (int) (K / 256);
    A.rg0[0] = 0;
    for (int j = 0; j < nw; ++j) {
        const V4Layout & L = W[j]->L;
        if (L.K != K) throw std::runtime_error("gl_w4_mv: K differs");
        A.j[j] = GlW4Job{W[j]->mat(0), out[j], os[j], (int64_t) L.row_bytes, (int64_t) L.rg_bytes, (int) L.N, L.row ? 1 : 0};
        A.rg0[j + 1] = A.rg0[j] + (int) ((L.N + 63) / 64);
    }
    for (int j = nw; j < GW_JOBS; ++j) A.rg0[j + 1] = A.rg0[nw];
    // S depends only on the matrices' total row groups (never on nt), so decode (G9_GL_W4=1) and forward_n match bit for bit.
    // Very wide matrices (lm_head: 1579..3157 rg) win with S=4; layer matrices (<= 624 rg) win with S=8.
    static const int s_env = getenv("G9_GL_W4_S") ? atoi(getenv("G9_GL_W4_S")) : 0;
    S = s_env == 4 ? 4 : s_env == 8 ? 8 : (A.rg0[GW_JOBS] >= 1024 ? 4 : 8);
}

// k_gl_w4_f16 would read a ROW matrix as v4: wrong numbers, reads past its end. gl_w4_ok keeps callers away; this is for one that did not ask
static void need_v4(const DevMat * const * W, int nw) {
    for (int j = 0; j < nw; ++j)
        if (W[j]->L.row) throw std::runtime_error("gl_w4: the fp16 kernel needs the v4 layout, not ROW (gl_w4_ok)");
}

} // namespace

bool gl_w4_use_f16() {
#ifdef G9_GFX900
    static const bool on = (!getenv("G9_GL_W4_F16") || atoi(getenv("G9_GL_W4_F16")) != 0)
                        && (!getenv("G9_GL_V4") || atoi(getenv("G9_GL_V4")) != 0);
#else
    static const bool on = (getenv("G9_GL_W4_F16") && atoi(getenv("G9_GL_W4_F16")) != 0)
                        && (!getenv("G9_GL_V4") || atoi(getenv("G9_GL_V4")) != 0);
#endif
    return on;
}

bool gl_w4_use_glu() {
#ifdef G9_GFX900
    static const bool on = !getenv("G9_GL_W4_GLU") || atoi(getenv("G9_GL_W4_GLU")) != 0;
#else
    static const bool on = getenv("G9_GL_W4_GLU") && atoi(getenv("G9_GL_W4_GLU")) != 0;
#endif
    return on && gl_w4_use_f16();
}

bool gl_w4_use_fast16() {
    // Opt-in default 0: FLUSH_SB=2 + S=4 gives +9.0% W=16 verify (+11.0% with G9_GL_TREE=1, 0/160 token diffs),
    // but differs by ~1 ULP from FLUSH_SB=1 decode() in bit-exact test_glimmer_state.
    static const bool on = getenv("G9_GL_W4_FAST16") && atoi(getenv("G9_GL_W4_FAST16")) != 0;
    return on && gl_w4_use_f16();
}

bool gl_w4_use_tile16() {
    // Wave 24 Track E opt-in default 0: register-tiled nt=9..16 micro-GEMM (FLUSH_SB=4, <=16 KiB LDS, 0 spills).
    static const bool on = gl_env_w4_tile16();
    return on && gl_w4_use_f16();
}

bool gl_w4_ok(const DevMat & W) {
    const V4Layout & L = W.L;
    if (L.type != GGML_TYPE_Q4_K || L.n_mat != 1 || L.r4 || L.rem || L.K % 256 || L.K / 256 > INT_MAX / GW_SMAX) return false;
    if (L.row && gl_w4_use_f16()) return false;   // k_gl_w4_f16 reads v4 only: such a matrix takes the callers' q8_1 path (mv_q8)
    return L.row ? L.row_bytes == (size_t) (L.K / 256) * 144 : L.g == 1 && L.W == 36 && L.nsb_full == L.K / 256;
}

size_t gl_w4_rec_bytes(int64_t K, int nt) {
    // records for nsb + GW_SMAX superblocks (the read ahead past the last one)
    return (size_t) (K / 256 + GW_SMAX) * 8 * ntl_of(nt < GW_NT ? nt : GW_NT) * GW_REC * 4;
}

void gl_w4_mv_y(const DevMat * const * W, int nw, const uint32_t * ylg, float * const * out, const int64_t * os, int nt, hipStream_t st) {
    if (nt < 1) return;
    if (nt > GW_NT) throw std::runtime_error("gl_w4_mv_y: nt > GLW4_NT");
    GlW4A A;
    int S = 8;
    build_w4_args(W, nw, out, os, A, S);
    A.nt = nt;
    const int ntl = ntl_of(nt);
    if (gl_w4_use_f16()) { need_v4(W, nw); dispatch_w4_f16(S, ntl, A, ylg, st); }
    else                 dispatch_w4(S, ntl, A, ylg, st);
}

void gl_w4_mv_f32(const DevMat * const * W, int nw, const float * x, float * const * out, const int64_t * os, int nt, hipStream_t st, DevBuf & yl) {
    if (nt < 1) return;
    GlW4A A;
    int S = 8;
    build_w4_args(W, nw, out, os, A, S);
    need_v4(W, nw);
    const int64_t K = W[0]->L.K;
    const int nl = (nt + GW_NT - 1) / GW_NT;
    for (int l = 0, c0 = 0; l < nl; ++l) {
        const int cw = (nt - c0) / (nl - l), ntl = ntl_of(cw);
        const size_t need = gl_w4_rec_bytes(K, cw);
        if (yl.n < need) yl.alloc(need);
        const dim3 pg((unsigned) ((K / 4 + 255) / 256), (unsigned) cw);
        k_gl_w4y_f32h<<<pg, 256, 0, st>>>(x + (size_t) c0 * K, K, yl.as<uint32_t>(), cw, ntl);
        GlW4A a = A;
        a.nt = cw;
        for (int j = 0; j < nw; ++j) a.j[j].out = out[j] + (size_t) c0 * os[j];
        dispatch_w4_f16(S, ntl, a, yl.as<uint32_t>(), st);
        c0 += cw;
    }
}

void gl_w4_mv(const DevMat * const * W, int nw, const void * xq, float * const * out, const int64_t * os, int nt, hipStream_t st, DevBuf & yl) {
    if (nt < 1) return;
    GlW4A A;
    int S = 8;
    build_w4_args(W, nw, out, os, A, S);
    const int64_t K = W[0]->L.K, nb = K / 32;
    const int nl = (nt + GW_NT - 1) / GW_NT;
    for (int l = 0, c0 = 0; l < nl; ++l) {
        const int cw = (nt - c0) / (nl - l), ntl = ntl_of(cw);
        const size_t need = gl_w4_rec_bytes(K, cw);
        if (yl.n < need) yl.alloc(need);
        const int nrec = (int) (nb * ntl);
        k_gl_w4y<<<(nrec + 15) / 16, 256, 0, st>>>((const w4_q8_1 *) xq + (size_t) c0 * nb, nb, yl.as<uint32_t>(), (int) nb, cw, ntl);
        GlW4A a = A;
        a.nt = cw;
        for (int j = 0; j < nw; ++j) a.j[j].out = out[j] + (size_t) c0 * os[j];
        dispatch_w4(S, ntl, a, yl.as<uint32_t>(), st);
        c0 += cw;
    }
}

bool gl_w4_mv_glu_f16(const DevMat & Wg, const DevMat & Wu, const uint32_t * ylg_in, uint32_t * ylg_out, int nt, hipStream_t st) {
    if (!ylg_in || !ylg_out || ylg_in == ylg_out) return false;
    GlW4GluA A;
    int nrg = 0;
    if (!glu_args_ok(Wg, Wu, nt, A, nrg)) return false;
    dispatch_w4_glu(nrg, ntl_of(nt), A, ylg_in, ylg_out, st);
    return true;
}

bool gl_w4_mv_glu_f32(const DevMat & Wg, const DevMat & Wu, const float * x, uint32_t * ylg_out, int nt, hipStream_t st, DevBuf & yl) {
    if (!x || !ylg_out) return false;
    GlW4GluA A;
    int nrg = 0;
    if (!glu_args_ok(Wg, Wu, nt, A, nrg)) return false;
    const int64_t K = Wg.L.K;
    const int ntl = ntl_of(nt);
    const size_t need = gl_w4_rec_bytes(K, nt);
    if (yl.n < need) yl.alloc(need);
    if (yl.as<uint32_t>() == ylg_out) return false;
    const dim3 pg((unsigned) ((K / 4 + 255) / 256), (unsigned) nt);
    k_gl_w4y_f32h<<<pg, 256, 0, st>>>(x, K, yl.as<uint32_t>(), nt, ntl);
    dispatch_w4_glu(nrg, ntl, A, yl.as<uint32_t>(), ylg_out, st);
    return true;
}

} // namespace g9
