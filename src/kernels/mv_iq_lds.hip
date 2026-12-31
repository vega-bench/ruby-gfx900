// Native gfx900 (Vega 10 / MI25) LDS-LUT packed-FP16 matvecs for IQ3_XXS and IQ2_S (G9_MV_IQ_LDS=1).
//
// Why this is fast on gfx900:
//   - Vega 10 has no v_dot4_i32_i8, 64 KiB LDS/CU, and 2x-rate packed FP16 FMA (v_pk_fma_f16).
//   - Both IQ3_XXS and IQ2_S grid magnitudes are exact in FP16 after pre-scaling:
//       * IQ3_XXS grid bytes {4,12,20,28,36,44,52,62} * 0.25  -> {1,3,5,7,9,11,13,15.5} (exact FP16; max 32-wt half2
//         acc = 16 * 15.5 * 127 = 31496 <= 65504, impossible to overflow FP16!)
//       * IQ2_S   grid bytes {8,25,43}                * 0.125 -> {1.0, 3.125, 5.375}    (exact FP16; max 16-wt half2
//         acc = 8 * 5.375 * 127 = 5461 <= 65504, impossible to overflow FP16!)
//   - Pre-converted half2 tables live in LDS (2 KiB for IQ3_XXS, 16 KiB for IQ2_S) alongside pre-expanded
//     0x80008000 IEEE-754 FP16 sign-flip masks (2 KiB / 4 KiB).
//   - Inner loop: g9_nt_load weight stream -> 4-cycle LDS lookup -> 1-op v_xor_b32 sign flip -> v_pk_fma_f16
//     across NT in {1, 2, 4, 8} columns (scalar activation loads in v4 mode -> ~36-48 VGPRs, 0 VGPR spills).
#include "common.cuh"
#include "mv_iq_lds.h"
#include "device.h"
#include "g9_dot.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>

namespace g9 {

#define IQ_CAS __attribute__((address_space(4)))
#define IQ_GAS __attribute__((address_space(1)))
typedef uint32_t iq_u32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 iq_f16x2 __attribute__((ext_vector_type(2)));

static constexpr int IQ_LDS_WAVES   = 4;   // 4 waves (256 threads) per block
static constexpr int IQ_LDS_MAX_NT  = 8;   // max columns per launch (larger nt chunked cleanly)

// ---- low-level packed FP16 & AMDGCN helpers -------------------------------------------------------------------------

static __device__ __forceinline__ uint32_t iq_pack_h2(float a, float b) {
    return __builtin_bit_cast(uint32_t, __floats2half2_rn(a, b));
}

static __device__ __forceinline__ float iq_h2f_lo(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w & 0xFFFFu));
}

static __device__ __forceinline__ float iq_h2f_hi(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w >> 16));
}

static __device__ __forceinline__ float iq_h2_sum(uint32_t h) {
    const float2 f = __half22float2(__builtin_bit_cast(__half2, h));
    return f.x + f.y;
}

static __device__ __forceinline__ uint32_t iq_align2(uint32_t hi, uint32_t lo) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbyte(hi, lo, 2);
#else
    return (lo >> 16) | (hi << 16);
#endif
}

// Branchless 1-instruction FP16 pair sign flip via v_xor_b32 (0x80008000 bitmask)
static __device__ __forceinline__ uint32_t iq_xor_sign(uint32_t h2_bits, uint32_t sign_mask) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r;
    asm("v_xor_b32 %0, %1, %2" : "=v"(r) : "v"(h2_bits), "v"(sign_mask));
    return r;
#else
    return h2_bits ^ sign_mask;
#endif
}

// 4 packed-FP16 FMAs (8 weights) with scalar activation quad in SGPRs (0 VGPRs for activations)
static __device__ __forceinline__ void iq_dot4_s(const uint32_t (&w)[4], const iq_u32x4 & y, uint32_t & acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("v_pk_fma_f16 %0, %1, %5, %0\n\t"
        "v_pk_fma_f16 %0, %2, %6, %0\n\t"
        "v_pk_fma_f16 %0, %3, %7, %0\n\t"
        "v_pk_fma_f16 %0, %4, %8, %0"
        : "+&v"(acc)
        : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]),
          "s"(y.x), "s"(y.y), "s"(y.z), "s"(y.w));
#else
    const uint32_t ys[4] = {y.x, y.y, y.z, y.w};
    for (int k = 0; k < 4; ++k) {
        const iq_f16x2 a = __builtin_bit_cast(iq_f16x2, w[k]);
        const iq_f16x2 b = __builtin_bit_cast(iq_f16x2, ys[k]);
        const iq_f16x2 c = __builtin_bit_cast(iq_f16x2, acc);
        const iq_f16x2 r = {(_Float16) ((float) a.x * (float) b.x + (float) c.x),
                            (_Float16) ((float) a.y * (float) b.y + (float) c.y)};
        acc = __builtin_bit_cast(uint32_t, r);
    }
#endif
}

// 4 packed-FP16 FMAs (8 weights) with vector activation quad in VGPRs (used by ROW 8-lanes-per-row kernel)
static __device__ __forceinline__ void iq_dot4_v(const uint32_t (&w)[4], const iq_u32x4 & y, uint32_t & acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("v_pk_fma_f16 %0, %1, %5, %0\n\t"
        "v_pk_fma_f16 %0, %2, %6, %0\n\t"
        "v_pk_fma_f16 %0, %3, %7, %0\n\t"
        "v_pk_fma_f16 %0, %4, %8, %0"
        : "+&v"(acc)
        : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]),
          "v"(y.x), "v"(y.y), "v"(y.z), "v"(y.w));
#else
    iq_dot4_s(w, y, acc);
#endif
}

// 8 sign bits -> 4 FP16 half2 sign-flip bitmasks (bit 15 = lo sign, bit 31 = hi sign)
static __device__ __forceinline__ uint4 iq_smask8_f16(uint32_t s8) {
    auto pair = [](uint32_t s2) -> uint32_t {
        return ((s2 & 1u) << 15) | ((s2 & 2u) << 30);
    };
    return make_uint4(pair(s8 & 3u), pair((s8 >> 2) & 3u), pair((s8 >> 4) & 3u), pair((s8 >> 6) & 3u));
}

static __device__ __forceinline__ void iq_fill_iq3xxs_lds(uint2 * sh_grid, uint4 * sh_ks, int tid, int nthr) {
    for (int i = tid; i < 256; i += nthr) {
        const uint32_t g = iq3xxs_grid[i];
        const float g0 = (float) (g & 0xFFu) * 0.25f;
        const float g1 = (float) ((g >> 8) & 0xFFu) * 0.25f;
        const float g2 = (float) ((g >> 16) & 0xFFu) * 0.25f;
        const float g3 = (float) ((g >> 24) & 0xFFu) * 0.25f;
        sh_grid[i] = make_uint2(iq_pack_h2(g0, g1), iq_pack_h2(g2, g3));
    }
    for (int i = tid; i < 128; i += nthr) {
        const uint32_t s8 = (uint32_t) i | (((uint32_t) __builtin_popcount(i) & 1u) << 7);
        sh_ks[i] = iq_smask8_f16(s8);
    }
}

static __device__ __forceinline__ void iq_fill_iq2s_lds(uint4 * sh_grid, uint4 * sh_sb, int tid, int nthr) {
    for (int i = tid; i < 1024; i += nthr) {
        const uint64_t g = iq2s_grid[i];
        const uint32_t lo = (uint32_t) g;
        const uint32_t hi = (uint32_t) (g >> 32);
        sh_grid[i] = make_uint4(
            iq_pack_h2((float) (lo & 0xFFu) * 0.125f,         (float) ((lo >> 8) & 0xFFu) * 0.125f),
            iq_pack_h2((float) ((lo >> 16) & 0xFFu) * 0.125f, (float) ((lo >> 24) & 0xFFu) * 0.125f),
            iq_pack_h2((float) (hi & 0xFFu) * 0.125f,         (float) ((hi >> 8) & 0xFFu) * 0.125f),
            iq_pack_h2((float) ((hi >> 16) & 0xFFu) * 0.125f, (float) ((hi >> 24) & 0xFFu) * 0.125f));
    }
    for (int i = tid; i < 256; i += nthr) {
        sh_sb[i] = iq_smask8_f16((uint32_t) i);
    }
}

// ---- q8_1 -> packed half2 activation conversion ---------------------------------------------------------------------
// Layout: for 32-element block b (0..nblk32-1) and padded column t (0..ntl-1):
//   y_h2[(b * ntl + t) * 16 + k] = half2(qs[2k], qs[2k+1])  (64 bytes per (b, t), 1 scalar cache line)
//   y_d[b * ntl + t]             = dy = __low2float(ds)
__global__ void __launch_bounds__(256)
k_iq_lds_q8_to_h2(const block_q8_1 * __restrict__ y, int64_t ys,
                  uint32_t * __restrict__ y_h2, float * __restrict__ y_d,
                  int nblk32, int nt, int ntl) {
    const int total = nblk32 * ntl * 16;
    for (int idx = blockIdx.x * 256 + threadIdx.x; idx < total; idx += gridDim.x * 256) {
        const int k = idx & 15;
        const int bt = idx >> 4;
        const int t = bt % ntl;
        const int b = bt / ntl;
        if (t < nt) {
            const block_q8_1 * q = y + (int64_t) t * ys + b;
            y_h2[idx] = iq_pack_h2((float) q->qs[2 * k], (float) q->qs[2 * k + 1]);
            if (k == 0) y_d[bt] = __low2float(q->ds);
        } else {
            y_h2[idx] = 0u;
            if (k == 0) y_d[bt] = 0.0f;
        }
    }
}

// ---- v4 nontemporal word load (repack.h layout) ---------------------------------------------------------------------
template <int W, bool PARTIAL>
static __device__ __forceinline__ uint32_t iq_v4_ldw(const uint8_t * sb, int lane, int w) {
    if constexpr (PARTIAL) {
        return g9_nt_load((const IQ_GAS uint32_t *) (sb + (size_t) w * 256) + lane);
    } else {
        constexpr int Q = W / 4;
        if (w < 4 * Q) {
            return g9_nt_load((const IQ_GAS uint32_t *) (sb + (size_t) (w >> 2) * 1024 + (size_t) lane * 16 + (size_t) (w & 3) * 4));
        }
        return g9_nt_load((const IQ_GAS uint32_t *) (sb + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256) + lane);
    }
}

// ---- IQ3_XXS sub-block (32 weights) packed-FP16 dot across NT columns (scalar activations) --------------------------
template <int NT>
static __device__ __forceinline__ void iq3xxs_sub32_s(
    uint32_t q_lo, uint32_t q_hi, uint32_t aux, float dw,
    const uint2 * __restrict__ sh_grid, const uint4 * __restrict__ sh_ks,
    const IQ_CAS uint32_t * y_h2_blk, const IQ_CAS float * y_d_blk,
    float (&acc)[NT]) {
    uint32_t hacc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) hacc[t] = 0u;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qw = l < 2 ? q_lo : q_hi;
        const uint32_t i0 = (qw >> (16 * (l & 1))) & 0xFFu;
        const uint32_t i1 = (qw >> (16 * (l & 1) + 8)) & 0xFFu;
        const uint32_t s7 = (aux >> (7 * l)) & 0x7Fu;
        const uint2 g0 = sh_grid[i0];
        const uint2 g1 = sh_grid[i1];
        const uint4 sm = sh_ks[s7];
        uint32_t w[4];
        w[0] = iq_xor_sign(g0.x, sm.x);
        w[1] = iq_xor_sign(g0.y, sm.y);
        w[2] = iq_xor_sign(g1.x, sm.z);
        w[3] = iq_xor_sign(g1.y, sm.w);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const iq_u32x4 yv = *(const IQ_CAS iq_u32x4 *) (y_h2_blk + t * 16 + l * 4);
            iq_dot4_s(w, yv, hacc[t]);
        }
    }

    const int ls = (int) (aux >> 28);
    const float dl = dw * (float) (2 * ls + 1);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float dy = y_d_blk[t];
        acc[t] += (dl * dy) * iq_h2_sum(hacc[t]);
    }
}

// ---- IQ2_S sub-block (32 weights = 2 x 16 halves) packed-FP16 dot across NT columns (scalar activations) ------------
template <int NT>
static __device__ __forceinline__ void iq2s_sub32_s(
    uint32_t qs, uint32_t sg, uint32_t qh, uint32_t sc, float dw,
    const uint4 * __restrict__ sh_grid, const uint4 * __restrict__ sh_sb,
    const IQ_CAS uint32_t * y_h2_blk, const IQ_CAS float * y_d_blk,
    float (&acc)[NT]) {
    const float d0 = dw * (float) (2 * (int) (sc & 0xFu) + 1);
    const float d1 = dw * (float) (2 * (int) (sc >> 4) + 1);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t hacc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) hacc[t] = 0u;

#pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = half * 2 + ll;
            const uint32_t idx = ((qs >> (8 * l)) & 0xFFu) | (((qh >> (2 * l)) & 3u) << 8);
            const uint32_t sb  = (sg >> (8 * l)) & 0xFFu;
            const uint4 g  = sh_grid[idx];
            const uint4 sm = sh_sb[sb];
            uint32_t w[4];
            w[0] = iq_xor_sign(g.x, sm.x);
            w[1] = iq_xor_sign(g.y, sm.y);
            w[2] = iq_xor_sign(g.z, sm.z);
            w[3] = iq_xor_sign(g.w, sm.w);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const iq_u32x4 yv = *(const IQ_CAS iq_u32x4 *) (y_h2_blk + t * 16 + l * 4);
                iq_dot4_s(w, yv, hacc[t]);
            }
        }

        const float dh = half == 0 ? d0 : d1;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float dy = y_d_blk[t];
            acc[t] += (dh * dy) * iq_h2_sum(hacc[t]);
        }
    }
}

// ---- v4 kernels: 1 lane = 1 row, 4 waves/block across K superblocks, 0 VGPR spills ----------------------------------
// Total LDS:
//   IQ3_XXS: 2 KiB (grid) + 2 KiB (ks) + 1 KiB (reusable red[4*64]) =  5 KiB/block
//   IQ2_S:  16 KiB (grid) + 4 KiB (sb) + 1 KiB (reusable red[4*64]) = 21 KiB/block (<= 21.33 KiB -> 3 blocks/CU!)
static constexpr int iq_v4_wpe(int nt) { return nt <= 4 ? 4 : 3; }

template <int NT>
__global__ void __launch_bounds__(IQ_LDS_WAVES * 64) __attribute__((amdgpu_waves_per_eu(iq_v4_wpe(NT))))
k_mv_iq3_xxs_v4_lds(const uint8_t * __restrict__ Wm,
                    const uint32_t * __restrict__ y_h2, const float * __restrict__ y_d,
                    float * __restrict__ out, int64_t os,
                    int N, int nt_live, int nsb_full, int rem, size_t rg_bytes, int64_t ps) {
    __shared__ uint2 sh_grid[256];            // 2 KiB: 256 x 2 half2
    __shared__ uint4 sh_ks[128];              // 2 KiB: 128 x 4 FP16 sign masks
    __shared__ float sh_red[IQ_LDS_WAVES * 64]; // 1 KiB: reused across columns

    iq_fill_iq3xxs_lds(sh_grid, sh_ks, threadIdx.x, IQ_LDS_WAVES * 64);
    g9_lsync();

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int wg   = blockIdx.y * IQ_LDS_WAVES + wave;
    const int SG   = gridDim.y * IQ_LDS_WAVES;
    const uint8_t * const base = Wm + (size_t) blockIdx.x * rg_bytes;
    const IQ_CAS uint32_t * const yh = (const IQ_CAS uint32_t *) y_h2;
    const IQ_CAS float    * const yd = (const IQ_CAS float *)    y_d;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    // Full superblocks: g = 2 blocks of 98 bytes (W = 49 dwords, 512 weights = 16 q8_1 blocks)
#pragma clang loop unroll(disable)
    for (int j = wg; j < nsb_full; j += SG) {
        const uint8_t * const sb = base + (size_t) j * 49u * 256u;
        const int b0 = j * 16;

        // Block 0 (bytes 0..97, 2-byte aligned inside dwords)
        uint32_t w_prev = iq_v4_ldw<49, false>(sb, lane, 0);
        const float dw0 = iq_h2f_lo(w_prev);
        uint32_t a_prev = iq_v4_ldw<49, false>(sb, lane, 16);
#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t w1   = iq_v4_ldw<49, false>(sb, lane, 2 * ib + 1);
            const uint32_t w2   = iq_v4_ldw<49, false>(sb, lane, 2 * ib + 2);
            const uint32_t q_lo = iq_align2(w1, w_prev);
            const uint32_t q_hi = iq_align2(w2, w1);
            w_prev = w2;
            const uint32_t a_next = iq_v4_ldw<49, false>(sb, lane, 17 + ib);
            const uint32_t aux    = iq_align2(a_next, a_prev);
            a_prev = a_next;
            const int blk32 = b0 + ib;
            iq3xxs_sub32_s<NT>(q_lo, q_hi, aux, dw0, sh_grid, sh_ks,
                               yh + (size_t) blk32 * NT * 16, yd + (size_t) blk32 * NT, acc);
        }

        // Block 1 (bytes 98..195: d in high 16 bits of word 24 = a_prev; qs & aux are 4-byte aligned!)
        const float dw1 = iq_h2f_hi(a_prev);
#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t q_lo = iq_v4_ldw<49, false>(sb, lane, 25 + 2 * ib);
            const uint32_t q_hi = iq_v4_ldw<49, false>(sb, lane, 26 + 2 * ib);
            const uint32_t aux  = iq_v4_ldw<49, false>(sb, lane, 41 + ib);
            const int blk32 = b0 + 8 + ib;
            iq3xxs_sub32_s<NT>(q_lo, q_hi, aux, dw1, sh_grid, sh_ks,
                               yh + (size_t) blk32 * NT * 16, yd + (size_t) blk32 * NT, acc);
        }
    }

    // Optional partial last superblock (rem == 1 block of 98 bytes = 25 dwords)
    if (rem && wg == (nsb_full % SG)) {
        const uint8_t * const sb = base + (size_t) nsb_full * 49u * 256u;
        const int b0 = nsb_full * 16;
        uint32_t w_prev = iq_v4_ldw<49, true>(sb, lane, 0);
        const float dw0 = iq_h2f_lo(w_prev);
        uint32_t a_prev = iq_v4_ldw<49, true>(sb, lane, 16);
#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t w1   = iq_v4_ldw<49, true>(sb, lane, 2 * ib + 1);
            const uint32_t w2   = iq_v4_ldw<49, true>(sb, lane, 2 * ib + 2);
            const uint32_t q_lo = iq_align2(w1, w_prev);
            const uint32_t q_hi = iq_align2(w2, w1);
            w_prev = w2;
            const uint32_t a_next = iq_v4_ldw<49, true>(sb, lane, 17 + ib);
            const uint32_t aux    = iq_align2(a_next, a_prev);
            a_prev = a_next;
            const int blk32 = b0 + ib;
            iq3xxs_sub32_s<NT>(q_lo, q_hi, aux, dw0, sh_grid, sh_ks,
                               yh + (size_t) blk32 * NT * 16, yd + (size_t) blk32 * NT, acc);
        }
    }

    // Reduce across the 4 waves using a single 1 KiB LDS buffer (preserves 0..3 summation order)
    const int row = (int) blockIdx.x * 64 + lane;
    const bool in = row < N;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= nt_live) break;
        sh_red[wave * 64 + lane] = acc[t];
        g9_lsync();
        if (wave == 0 && in) {
            const float s = (sh_red[lane] + sh_red[64 + lane]) + (sh_red[128 + lane] + sh_red[192 + lane]);
            out[blockIdx.y * ps + (int64_t) t * os + row] = s;
        }
        if (t + 1 < nt_live) g9_lsync();
    }
}

template <int NT>
__global__ void __launch_bounds__(IQ_LDS_WAVES * 64) __attribute__((amdgpu_waves_per_eu(iq_v4_wpe(NT))))
k_mv_iq2_s_v4_lds(const uint8_t * __restrict__ Wm,
                  const uint32_t * __restrict__ y_h2, const float * __restrict__ y_d,
                  float * __restrict__ out, int64_t os,
                  int N, int nt_live, int nsb_full, int rem, size_t rg_bytes, int64_t ps) {
    __shared__ uint4 sh_grid[1024];           // 16 KiB: 1024 x 4 half2
    __shared__ uint4 sh_sb[256];              //  4 KiB:  256 x 4 FP16 sign masks
    __shared__ float sh_red[IQ_LDS_WAVES * 64]; // 1 KiB: reused across columns (total 21 KiB <= 64/3 KiB!)

    iq_fill_iq2s_lds(sh_grid, sh_sb, threadIdx.x, IQ_LDS_WAVES * 64);
    g9_lsync();

    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int wg   = blockIdx.y * IQ_LDS_WAVES + wave;
    const int SG   = gridDim.y * IQ_LDS_WAVES;
    const uint8_t * const base = Wm + (size_t) blockIdx.x * rg_bytes;
    const IQ_CAS uint32_t * const yh = (const IQ_CAS uint32_t *) y_h2;
    const IQ_CAS float    * const yd = (const IQ_CAS float *)    y_d;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    // Full superblocks: g = 2 blocks of 82 bytes (W = 41 dwords, 512 weights = 16 q8_1 blocks)
#pragma clang loop unroll(disable)
    for (int j = wg; j < nsb_full; j += SG) {
        const uint8_t * const sb = base + (size_t) j * 41u * 256u;
        const int b0 = j * 16;

        // Block 0 (bytes 0..81, 2-byte aligned inside dwords)
        uint32_t q_prev = iq_v4_ldw<41, false>(sb, lane, 0);
        const float dw0 = iq_h2f_lo(q_prev);
        uint32_t s_prev = iq_v4_ldw<41, false>(sb, lane, 8);
        const uint32_t w16 = iq_v4_ldw<41, false>(sb, lane, 16);
        const uint32_t w17 = iq_v4_ldw<41, false>(sb, lane, 17);
        const uint32_t w18 = iq_v4_ldw<41, false>(sb, lane, 18);
        const uint32_t w19 = iq_v4_ldw<41, false>(sb, lane, 19);
        const uint32_t w20 = iq_v4_ldw<41, false>(sb, lane, 20);
        const uint32_t qh0_lo = iq_align2(w17, w16);
        const uint32_t qh0_hi = iq_align2(w18, w17);
        const uint32_t sc0_lo = iq_align2(w19, w18);
        const uint32_t sc0_hi = iq_align2(w20, w19);
#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t q_next = iq_v4_ldw<41, false>(sb, lane, 1 + ib);
            const uint32_t qs     = iq_align2(q_next, q_prev);
            q_prev = q_next;
            const uint32_t s_next = iq_v4_ldw<41, false>(sb, lane, 9 + ib);
            const uint32_t sg     = iq_align2(s_next, s_prev);
            s_prev = s_next;
            const uint32_t qh = ((ib < 4 ? qh0_lo : qh0_hi) >> (8 * (ib & 3))) & 0xFFu;
            const uint32_t sc = ((ib < 4 ? sc0_lo : sc0_hi) >> (8 * (ib & 3))) & 0xFFu;
            const int blk32 = b0 + ib;
            iq2s_sub32_s<NT>(qs, sg, qh, sc, dw0, sh_grid, sh_sb,
                             yh + (size_t) blk32 * NT * 16, yd + (size_t) blk32 * NT, acc);
        }

        // Block 1 (bytes 82..163: d in high 16 bits of word 20; qs, signs, qh, scales are 4-byte aligned!)
        const float dw1 = iq_h2f_hi(w20);
        const uint32_t qh1_lo = iq_v4_ldw<41, false>(sb, lane, 37);
        const uint32_t qh1_hi = iq_v4_ldw<41, false>(sb, lane, 38);
        const uint32_t sc1_lo = iq_v4_ldw<41, false>(sb, lane, 39);
        const uint32_t sc1_hi = iq_v4_ldw<41, false>(sb, lane, 40);
#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qs = iq_v4_ldw<41, false>(sb, lane, 21 + ib);
            const uint32_t sg = iq_v4_ldw<41, false>(sb, lane, 29 + ib);
            const uint32_t qh = ((ib < 4 ? qh1_lo : qh1_hi) >> (8 * (ib & 3))) & 0xFFu;
            const uint32_t sc = ((ib < 4 ? sc1_lo : sc1_hi) >> (8 * (ib & 3))) & 0xFFu;
            const int blk32 = b0 + 8 + ib;
            iq2s_sub32_s<NT>(qs, sg, qh, sc, dw1, sh_grid, sh_sb,
                             yh + (size_t) blk32 * NT * 16, yd + (size_t) blk32 * NT, acc);
        }
    }

    // Optional partial last superblock (rem == 1 block of 82 bytes = 21 dwords)
    if (rem && wg == (nsb_full % SG)) {
        const uint8_t * const sb = base + (size_t) nsb_full * 41u * 256u;
        const int b0 = nsb_full * 16;
        uint32_t q_prev = iq_v4_ldw<41, true>(sb, lane, 0);
        const float dw0 = iq_h2f_lo(q_prev);
        uint32_t s_prev = iq_v4_ldw<41, true>(sb, lane, 8);
        const uint32_t w16 = iq_v4_ldw<41, true>(sb, lane, 16);
        const uint32_t w17 = iq_v4_ldw<41, true>(sb, lane, 17);
        const uint32_t w18 = iq_v4_ldw<41, true>(sb, lane, 18);
        const uint32_t w19 = iq_v4_ldw<41, true>(sb, lane, 19);
        const uint32_t w20 = iq_v4_ldw<41, true>(sb, lane, 20);
        const uint32_t qh0_lo = iq_align2(w17, w16);
        const uint32_t qh0_hi = iq_align2(w18, w17);
        const uint32_t sc0_lo = iq_align2(w19, w18);
        const uint32_t sc0_hi = iq_align2(w20, w19);
#pragma clang loop unroll(disable)
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t q_next = iq_v4_ldw<41, true>(sb, lane, 1 + ib);
            const uint32_t qs     = iq_align2(q_next, q_prev);
            q_prev = q_next;
            const uint32_t s_next = iq_v4_ldw<41, true>(sb, lane, 9 + ib);
            const uint32_t sg     = iq_align2(s_next, s_prev);
            s_prev = s_next;
            const uint32_t qh = ((ib < 4 ? qh0_lo : qh0_hi) >> (8 * (ib & 3))) & 0xFFu;
            const uint32_t sc = ((ib < 4 ? sc0_lo : sc0_hi) >> (8 * (ib & 3))) & 0xFFu;
            const int blk32 = b0 + ib;
            iq2s_sub32_s<NT>(qs, sg, qh, sc, dw0, sh_grid, sh_sb,
                             yh + (size_t) blk32 * NT * 16, yd + (size_t) blk32 * NT, acc);
        }
    }

    const int row = (int) blockIdx.x * 64 + lane;
    const bool in = row < N;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= nt_live) break;
        sh_red[wave * 64 + lane] = acc[t];
        g9_lsync();
        if (wave == 0 && in) {
            const float s = (sh_red[lane] + sh_red[64 + lane]) + (sh_red[128 + lane] + sh_red[192 + lane]);
            out[blockIdx.y * ps + (int64_t) t * os + row] = s;
        }
        if (t + 1 < nt_live) g9_lsync();
    }
}

// ---- ROW layout kernels: 8 lanes/row (1 lane = 1 32-wt sub-block), 32 rows/block, 0 LDS reduction buffer ------------
static __device__ __forceinline__ float iq_sum8(float v) {
    v += g9_dppf<0xB1>(v);     // xor 1 inside quad
    v += g9_dppf<0x4E>(v);     // xor 2 inside quad
    v += __shfl_xor(v, 4, 64); // xor 4 inside 8-lane group
    return v;
}

template <int NT>
__global__ void __launch_bounds__(IQ_LDS_WAVES * 64) __attribute__((amdgpu_waves_per_eu(iq_v4_wpe(NT))))
k_mv_iq3_xxs_row_lds(const uint8_t * __restrict__ Wm, size_t row_bytes,
                     const uint32_t * __restrict__ y_h2, const float * __restrict__ y_d,
                     float * __restrict__ out, int64_t os,
                     int N, int nblk256, int nt_live) {
    __shared__ uint2 sh_grid[256]; // 2 KiB
    __shared__ uint4 sh_ks[128];   // 2 KiB

    iq_fill_iq3xxs_lds(sh_grid, sh_ks, threadIdx.x, IQ_LDS_WAVES * 64);
    g9_lsync();

    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    const int sub  = lane & 7;            // sub-block 0..7 of each 256-weight block
    const int row  = (int) blockIdx.x * 32 + wave * 8 + (lane >> 3);
    const bool in  = row < N;
    const uint8_t * const rptr = Wm + (size_t) (in ? row : 0) * row_bytes;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

#pragma clang loop unroll(disable)
    for (int bk = 0; bk < nblk256; ++bk) {
        const uint8_t * const blk = rptr + (size_t) bk * 98u;
        const float dw    = iq_h2f_lo((uint32_t) g9_nt_load((const IQ_GAS uint16_t *) blk));
        const uint32_t q0 = g9_nt_load((const IQ_GAS uint32_t *) (blk + 2 + 8 * sub));
        const uint32_t q1 = g9_nt_load((const IQ_GAS uint32_t *) (blk + 6 + 8 * sub));
        const uint32_t aux = g9_nt_load((const IQ_GAS uint32_t *) (blk + 66 + 4 * sub));

        const int blk32 = bk * 8 + sub;
        const uint32_t * const yh_blk = y_h2 + (size_t) blk32 * NT * 16;
        const float    * const yd_blk = y_d  + (size_t) blk32 * NT;

        uint32_t hacc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) hacc[t] = 0u;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = l < 2 ? q0 : q1;
            const uint32_t i0 = (qw >> (16 * (l & 1))) & 0xFFu;
            const uint32_t i1 = (qw >> (16 * (l & 1) + 8)) & 0xFFu;
            const uint32_t s7 = (aux >> (7 * l)) & 0x7Fu;
            const uint2 g0 = sh_grid[i0];
            const uint2 g1 = sh_grid[i1];
            const uint4 sm = sh_ks[s7];
            uint32_t w[4];
            w[0] = iq_xor_sign(g0.x, sm.x);
            w[1] = iq_xor_sign(g0.y, sm.y);
            w[2] = iq_xor_sign(g1.x, sm.z);
            w[3] = iq_xor_sign(g1.y, sm.w);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const iq_u32x4 yv = *(const iq_u32x4 *) (yh_blk + t * 16 + l * 4);
                iq_dot4_v(w, yv, hacc[t]);
            }
        }
        const float dl = dw * (float) (2 * (int) (aux >> 28) + 1);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += (dl * yd_blk[t]) * iq_h2_sum(hacc[t]);
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= nt_live) break;
        const float s = iq_sum8(acc[t]);
        if (sub == 0 && in) out[(int64_t) t * os + row] = s;
    }
}

template <int NT>
__global__ void __launch_bounds__(IQ_LDS_WAVES * 64) __attribute__((amdgpu_waves_per_eu(iq_v4_wpe(NT))))
k_mv_iq2_s_row_lds(const uint8_t * __restrict__ Wm, size_t row_bytes,
                   const uint32_t * __restrict__ y_h2, const float * __restrict__ y_d,
                   float * __restrict__ out, int64_t os,
                   int N, int nblk256, int nt_live) {
    __shared__ uint4 sh_grid[1024]; // 16 KiB
    __shared__ uint4 sh_sb[256];    //  4 KiB (total 20 KiB <= 64/3 KiB -> 3 blocks/CU!)

    iq_fill_iq2s_lds(sh_grid, sh_sb, threadIdx.x, IQ_LDS_WAVES * 64);
    g9_lsync();

    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    const int sub  = lane & 7;
    const int row  = (int) blockIdx.x * 32 + wave * 8 + (lane >> 3);
    const bool in  = row < N;
    const uint8_t * const rptr = Wm + (size_t) (in ? row : 0) * row_bytes;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

#pragma clang loop unroll(disable)
    for (int bk = 0; bk < nblk256; ++bk) {
        const uint8_t * const blk = rptr + (size_t) bk * 82u;
        const float dw    = iq_h2f_lo((uint32_t) g9_nt_load((const IQ_GAS uint16_t *) blk));
        const uint32_t qs = g9_nt_load((const IQ_GAS uint32_t *) (blk + 2 + 4 * sub));
        const uint32_t sg = g9_nt_load((const IQ_GAS uint32_t *) (blk + 34 + 4 * sub));
        const uint32_t qh = (uint32_t) g9_nt_load((const IQ_GAS uint8_t *) (blk + 66 + sub));
        const uint32_t sc = (uint32_t) g9_nt_load((const IQ_GAS uint8_t *) (blk + 74 + sub));

        const int blk32 = bk * 8 + sub;
        const uint32_t * const yh_blk = y_h2 + (size_t) blk32 * NT * 16;
        const float    * const yd_blk = y_d  + (size_t) blk32 * NT;

        const float d0 = dw * (float) (2 * (int) (sc & 0xFu) + 1);
        const float d1 = dw * (float) (2 * (int) (sc >> 4) + 1);

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t hacc[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) hacc[t] = 0u;

#pragma unroll
            for (int ll = 0; ll < 2; ++ll) {
                const int l = half * 2 + ll;
                const uint32_t idx = ((qs >> (8 * l)) & 0xFFu) | (((qh >> (2 * l)) & 3u) << 8);
                const uint32_t sb  = (sg >> (8 * l)) & 0xFFu;
                const uint4 g  = sh_grid[idx];
                const uint4 sm = sh_sb[sb];
                uint32_t w[4];
                w[0] = iq_xor_sign(g.x, sm.x);
                w[1] = iq_xor_sign(g.y, sm.y);
                w[2] = iq_xor_sign(g.z, sm.z);
                w[3] = iq_xor_sign(g.w, sm.w);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const iq_u32x4 yv = *(const iq_u32x4 *) (yh_blk + t * 16 + l * 4);
                    iq_dot4_v(w, yv, hacc[t]);
                }
            }
            const float dh = half == 0 ? d0 : d1;
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += (dh * yd_blk[t]) * iq_h2_sum(hacc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= nt_live) break;
        const float s = iq_sum8(acc[t]);
        if (sub == 0 && in) out[(int64_t) t * os + row] = s;
    }
}

// ---- per-stream scratch buffer management ---------------------------------------------------------------------------
struct IqLdsBuf {
    DevBuf y_h2;
    DevBuf y_d;
    size_t cap_blk32 = 0;
    int dev = -1;
};

static std::mutex g_iq_lds_mu;
static std::map<hipStream_t, IqLdsBuf> g_iq_lds_buf;

static IqLdsBuf & iq_lds_scratch(hipStream_t s, size_t nblk32) {
    int dev = 0;
    G9_CK(hipGetDevice(&dev));
    std::lock_guard<std::mutex> lk(g_iq_lds_mu);
    IqLdsBuf & b = g_iq_lds_buf[s];
    const size_t need = std::max<size_t>(nblk32, 1024u);
    if (b.dev != dev || b.cap_blk32 < need) {
        b.y_h2.alloc(need * IQ_LDS_MAX_NT * 16u * sizeof(uint32_t));
        b.y_d.alloc(need * IQ_LDS_MAX_NT * sizeof(float));
        b.cap_blk32 = need;
        b.dev = dev;
    }
    return b;
}

void mv_iq_lds_drop(hipStream_t s) {
    std::lock_guard<std::mutex> lk(g_iq_lds_mu);
    g_iq_lds_buf.erase(s);
}

// ---- public host dispatch -------------------------------------------------------------------------------------------
static int iq_lds_mode() {
    static const int m = [] {
        const char * e = std::getenv("G9_MV_IQ_LDS");
        return (e && *e) ? std::atoi(e) : 0;   // opt-in (1: win-only crossover nt>=4 && N>=4096 -> 1.33x-3.08x; 2: force all nt)
    }();
    return m;
}

bool mv_iq_lds_enabled() {
    return iq_lds_mode() != 0;
}

bool mv_iq_lds_ok(const DevMat & W, int nt, int ks) {
    const V4Layout & L = W.L;
    if (L.type != GGML_TYPE_IQ3_XXS && L.type != GGML_TYPE_IQ2_S) return false;
    if (L.r4 != 0 || L.r11) return false;
    if (L.K <= 0 || L.K % 256 != 0 || L.N <= 0) return false;
    if (nt < 1 || ks < 1) return false;
    if (L.row && ks > 1) return false;
    if (!L.row && L.rem > 1) return false;
    // Verified MI25 crossover: base_v4 wins at nt=1..3; LDS-LUT packed-FP16 wins 1.33x-3.08x at nt >= 4 on wide matrices.
    // G9_MV_IQ_LDS=2 forces all nt for testing.
    if (iq_lds_mode() == 1) {
        if (nt < 4) return false;
        if (L.N < 4096 && nt < 8) return false;
    }
    return true;
}

static int iq_lds_pad_nt(int c) {
    return c <= 1 ? 1 : c <= 2 ? 2 : c <= 4 ? 4 : 8;
}

template <ggml_type T>
static bool mv_iq_lds_dispatch(const DevMat & W, int64_t mat, const void * y, int64_t ys,
                               float * out, int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    if (W.L.type != T || !mv_iq_lds_ok(W, nt, ks)) return false;
    const V4Layout & L = W.L;
    const int nblk32  = (int) (L.K / 32);
    const int nblk256 = (int) (L.K / 256);
    const uint8_t * const wm = W.mat(mat);
    const block_q8_1 * yb = (const block_q8_1 *) y;
    IqLdsBuf & buf = iq_lds_scratch(s, (size_t) nblk32);

    while (nt > 0) {
        const int cw  = std::min(nt, IQ_LDS_MAX_NT);
        const int ntl = iq_lds_pad_nt(cw);
        const int total_pairs = nblk32 * ntl * 16;
        const unsigned conv_grid = std::min<unsigned>(256u, (unsigned) ((total_pairs + 255) / 256));
        k_iq_lds_q8_to_h2<<<conv_grid, 256, 0, s>>>(
            yb, ys, buf.y_h2.as<uint32_t>(), buf.y_d.as<float>(), nblk32, cw, ntl);

        if (L.row) {
            const unsigned gr = (unsigned) ((L.N + 31) / 32);
            switch (ntl) {
#define LAUNCH_ROW(NT) \
                case NT: \
                    if constexpr (T == GGML_TYPE_IQ3_XXS) \
                        k_mv_iq3_xxs_row_lds<NT><<<gr, IQ_LDS_WAVES * 64, 0, s>>>( \
                            wm, L.row_bytes, buf.y_h2.as<uint32_t>(), buf.y_d.as<float>(), out, os, (int) L.N, nblk256, cw); \
                    else \
                        k_mv_iq2_s_row_lds<NT><<<gr, IQ_LDS_WAVES * 64, 0, s>>>( \
                            wm, L.row_bytes, buf.y_h2.as<uint32_t>(), buf.y_d.as<float>(), out, os, (int) L.N, nblk256, cw); \
                    break;
                LAUNCH_ROW(1) LAUNCH_ROW(2) LAUNCH_ROW(4) LAUNCH_ROW(8)
#undef LAUNCH_ROW
            }
        } else {
            const dim3 gr((unsigned) L.n_rg, (unsigned) ks);
            switch (ntl) {
#define LAUNCH_V4(NT) \
                case NT: \
                    if constexpr (T == GGML_TYPE_IQ3_XXS) \
                        k_mv_iq3_xxs_v4_lds<NT><<<gr, IQ_LDS_WAVES * 64, 0, s>>>( \
                            wm, buf.y_h2.as<uint32_t>(), buf.y_d.as<float>(), out, os, (int) L.N, cw, (int) L.nsb_full, L.rem, L.rg_bytes, ps); \
                    else \
                        k_mv_iq2_s_v4_lds<NT><<<gr, IQ_LDS_WAVES * 64, 0, s>>>( \
                            wm, buf.y_h2.as<uint32_t>(), buf.y_d.as<float>(), out, os, (int) L.N, cw, (int) L.nsb_full, L.rem, L.rg_bytes, ps); \
                    break;
                LAUNCH_V4(1) LAUNCH_V4(2) LAUNCH_V4(4) LAUNCH_V4(8)
#undef LAUNCH_V4
            }
        }
        yb  += (int64_t) cw * ys;
        out += (int64_t) cw * os;
        nt  -= cw;
    }
    return true;
}

bool mv_iq3_xxs_lds(const DevMat & W, int64_t mat, const void * y, int64_t y_stride_blocks,
                    float * out, int64_t out_stride, int nt, hipStream_t s, int ks, int64_t ps) {
    return mv_iq_lds_dispatch<GGML_TYPE_IQ3_XXS>(W, mat, y, y_stride_blocks, out, out_stride, nt, s, ks, ps);
}

bool mv_iq2_s_lds(const DevMat & W, int64_t mat, const void * y, int64_t y_stride_blocks,
                  float * out, int64_t out_stride, int nt, hipStream_t s, int ks, int64_t ps) {
    return mv_iq_lds_dispatch<GGML_TYPE_IQ2_S>(W, mat, y, y_stride_blocks, out, out_stride, nt, s, ks, ps);
}

} // namespace g9
