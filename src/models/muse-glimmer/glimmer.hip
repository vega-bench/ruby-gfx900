// Muse Glimmer 1.5 forward pass (glimmer.h). Small ops follow ggml-cuda's formulas (rms_norm rsqrtf(mean + eps), silu
// x / (1 + exp(-x)), rope_norm theta = p * powf(powf(base, -2 / n_dims), i), tanh softcap) so the KLD gate measures the
// kernels, not formula drift. Layer order from llama.cpp src/models/muse-glimmer.cpp (see GlimmerConfig in config.h).
#include "glimmer.h"
#include "comm_n.h"
#include "g9_dot.h"
#include "gemm.h"
#include "gl_w4.h"
#include "mv.h"
#include "device.h"
#include "dgraph.h"
#include "tsplit_cut.h"
#include "../../text/glimmer_vision.h"
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

#define GL_RB(x) do { rocblas_status e_ = (x); if (e_ != rocblas_status_success) { \
    fprintf(stderr, "rocBLAS error %d at %s:%d: %s\n", (int) e_, __FILE__, __LINE__, #x); abort(); } } while (0)

namespace g9 {

bool glimmer_is_mat(const TensorInfo & t) { return t.n_dims >= 2; }

namespace {

struct gl_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml block_q8_1 (36 bytes)
static_assert(sizeof(gl_q8_1) == 36, "q8_1");

constexpr int HD = 128;        // head dim (load_glimmer checks)
constexpr int NBS = 1024;      // fallback norm block size (E > 8192)
constexpr int MBS = 512;       // single-block-per-row norm (up to E = 8192 in registers)
constexpr int MMAXJ = 16;

// what changes from pass to pass in a decode / verify graph (docs/dev/decode-graphs.md): written on the device by a pass's
// k_gl_step, read by the kernels through DInt::rel arguments. One a card, so one Glimmer a card has graphs (GlGraphs::own).
struct GlStep { int p0, sb, seq, pad; };   // first position; the ring's wrap (gl_row's base); the all-reduce count at the pass's start
__device__ GlStep g_gl_step;
__global__ void k_gl_step(GlStep v) { g_gl_step = v; }

// Token-tree metadata for HIP-graph-safe verify_tree: written before graph replay when graph_on(), else passed inline by value
// (avoiding any race on g_gl_tree when two ranks share one card under G9_TSPLIT=a,a).
__device__ GlTreeMeta g_gl_tree;
__global__ void k_gl_tree_step(GlTreeMeta v) { g_gl_tree = v; }
struct GlTreeArg {
    GlTreeMeta meta;
    int use_dev;
    __device__ __forceinline__ int depth_of(int col) const { return use_dev ? (int) g_gl_tree.depth[col] : (int) meta.depth[col]; }
    __device__ __forceinline__ uint16_t mask_of(int col) const { return use_dev ? g_gl_tree.mask[col] : meta.mask[col]; }
};

// the sliding-window layers' KV is a ring of W rows: position k is in row k % W. A pass touches fewer than W consecutive
// positions, so with base = the last multiple of W at or below its last position one compare gives the row (base 0: row = k)
__host__ __device__ __forceinline__ int gl_row(int k, int base, int W) { const int r = k - base; return r < 0 ? r + W : r; }

// Wave-uniform physical row base for 64-token paged global KV (compiles to 1 scalar s_load_dword, 0 extra VGPRs).
static __device__ __forceinline__ int gl_paged_base(const int32_t * __restrict__ ptbl, int k_aligned) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int pg = __builtin_amdgcn_readfirstlane(k_aligned >> GL_KV_PAGE_SHIFT);
    return __builtin_amdgcn_readfirstlane(ptbl[pg]) << GL_KV_PAGE_SHIFT;
#else
    return ptbl[k_aligned >> GL_KV_PAGE_SHIFT] << GL_KV_PAGE_SHIFT;
#endif
}
template <bool PAGED>
static __device__ __forceinline__ int gl_kv_row(int k, int base, int W, const int32_t * __restrict__ ptbl) {
    if constexpr (PAGED) return (ptbl[k >> GL_KV_PAGE_SHIFT] << GL_KV_PAGE_SHIFT) | (k & GL_KV_PAGE_MASK);
    else return gl_row(k, base, W);
}

// DPP + ds_swizzle subgroup reductions (bit-identical to __shfl_xor loops on gfx900/gfx906; every lane in subgroup active)
template <int CTRL> static __device__ __forceinline__ int gl_dppi(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_update_dpp(0, v, CTRL, 0xf, 0xf, false);
#else
    return v;
#endif
}
template <int MASK> static __device__ __forceinline__ float gl_swzf(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), MASK));
#else
    return v;
#endif
}
template <int MASK> static __device__ __forceinline__ int gl_swzi(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ds_swizzle(v, MASK);
#else
    return v;
#endif
}
// 8-lane subgroup (o = 4, 2, 1): ds_swizzle xor-4 (0x101F) + DPP xor-2 (0x4E) + DPP xor-1 (0xB1)
static __device__ __forceinline__ float gl_max8(float v) {
    v = fmaxf(v, gl_swzf<0x101F>(v));
    v = fmaxf(v, g9_dppf<0x4E>(v));
    v = fmaxf(v, g9_dppf<0xB1>(v));
    return v;
}
static __device__ __forceinline__ int gl_isum8(int v) {
    v += gl_swzi<0x101F>(v);
    v += gl_dppi<0x4E>(v);
    v += gl_dppi<0xB1>(v);
    return v;
}
// 16-lane subgroup (o = 8, 4, 2, 1): pure VALU DPP within one 16-lane row (exact bit-for-bit match to __shfl_xor 8..1)
static __device__ __forceinline__ float gl_max16(float v) {
    v = fmaxf(v, g9_dppf<0x128>(v));
    v = fmaxf(v, g9_dppf<0x124>(v));
    v = fmaxf(v, g9_dppf<0x4E>(v));
    v = fmaxf(v, g9_dppf<0xB1>(v));
    return v;
}
static __device__ __forceinline__ float gl_sum16(float v) {
    v += g9_dppf<0x128>(v);
    v += g9_dppf<0x124>(v);
    v += g9_dppf<0x4E>(v);
    v += g9_dppf<0xB1>(v);
    return v;
}
// 32-lane subgroup (o = 16, 8, 4, 2, 1): ds_swizzle xor-16 (0x401F) + 4 DPP ops
static __device__ __forceinline__ float gl_max32(float v) {
    v = fmaxf(v, gl_swzf<0x401F>(v));
    return gl_max16(v);
}
static __device__ __forceinline__ int gl_isum32(int v) {
    v += gl_swzi<0x401F>(v);
    v += gl_dppi<0x128>(v);
    v += gl_dppi<0x124>(v);
    v += gl_dppi<0x4E>(v);
    v += gl_dppi<0xB1>(v);
    return v;
}

// q8_1 of v at element i of rows of q8 blocks (i % 32 == lane within 32 consecutive lanes): k_quantize_q8_1's math
__device__ __forceinline__ void gl_q8_store(float v, int64_t i, gl_q8_1 * __restrict__ yq) {
    const float amax = gl_max32(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    const int sum = gl_isum32((int) q);
    gl_q8_1 * bq = yq + i / 32;
    bq->qs[i % 32] = q;
    if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
}

template <int BS>
__device__ __forceinline__ float gl_block_sum(float v, float * sh) {
    v = g9_sum64(v);
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        g9_lsync();
        if (l == 0) sh[w] = v;
        g9_lsync();
        v = 0.0f;
        for (int i = 0; i < BS / 64; ++i) v += sh[i];
    }
    return v;
}

// single-block-per-row vectorized norm+add+norm (float4/uint2 loads & stores; OUT_MODE: 0=f32, 1=f16, 2=f32+q8, 3=w4y direct, 4=w4y fp16)
// Preloads xi4/wp4 ahead of the first block reduction and wn4 ahead of the second: g9_lsync() leaves global loads in flight across the barriers.
template <int MODE, bool T_F16, int OUT_MODE>
__global__ void __launch_bounds__(MBS) k_gl_mix_row4(const float * __restrict__ xi, const void * __restrict__ tv,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo, const float * __restrict__ wn, float eps2,
        void * __restrict__ yv, gl_q8_1 * __restrict__ yq, uint32_t * __restrict__ ylg, int n, int nt, int ntl) {
    __shared__ float sh[MBS / 64];
    const int tk = blockIdx.x, tid = threadIdx.x;
    const int n4 = n >> 2;
    const int64_t ro4 = (int64_t) tk * n4;
    const float4 * xi4 = (const float4 *) xi + ro4;
    float4 * xo4 = (float4 *) xo + ro4;
    const float4 * wp4 = (const float4 *) wp;
    const float4 * wn4 = (const float4 *) wn;
    const float4 * tf4 = (!T_F16 && tv) ? (const float4 *) tv + ro4 : nullptr;
    const uint2 * th4  = (T_F16 && tv)  ? (const uint2 *) tv + ro4  : nullptr;
    float4 * yf4 = (OUT_MODE == 0 || OUT_MODE == 2) ? (float4 *) yv + ro4 : nullptr;
    uint2 * yh4  = (OUT_MODE == 1) ? (uint2 *) yv + ro4 : nullptr;
    if constexpr (OUT_MODE == 2) yq += (int64_t) tk * (n >> 5);

    float4 buf[4];
    float4 xib[MODE == 0 ? 1 : 4], wpb[MODE == 0 ? 1 : 4];
    // Issue all 4 input loads together before accumulating s, and prefetch xi/wp ahead of the first reduction
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) {
            if constexpr (MODE == 0) {
                buf[j] = xi4[i4];
            } else if constexpr (T_F16) {
                const uint2 u = th4[i4];
                const float2 f0 = __half22float2(__builtin_bit_cast(__half2, u.x));
                const float2 f1 = __half22float2(__builtin_bit_cast(__half2, u.y));
                buf[j] = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                buf[j] = tf4[i4];
            }
        }
    }
    if constexpr (MODE != 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i4 = tid + j * MBS;
            if (i4 < n4) { xib[j] = xi4[i4]; wpb[j] = wp4[i4]; }
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) {
            const float4 a = buf[j];
            s += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
    }
    s = gl_block_sum<MBS>(s, sh);
    const float r1 = rsqrtf(s / n + eps1);

    float s2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) {
            float4 v;
            if constexpr (MODE == 0) {
                v = make_float4(buf[j].x * r1, buf[j].y * r1, buf[j].z * r1, buf[j].w * r1);
            } else {
                const float4 x = xib[j], w = wpb[j];
                v = make_float4(x.x + (buf[j].x * r1) * w.x, x.y + (buf[j].y * r1) * w.y,
                                x.z + (buf[j].z * r1) * w.z, x.w + (buf[j].w * r1) * w.w);
            }
            buf[j] = v;
            xo4[i4] = v;
            s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    // Prefetch wn4 ahead of the second reduction (xib/wpb are dead: 32 VGPRs live across barrier)
    float4 wnb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) wnb[j] = wn4[i4];
    }
    s2 = gl_block_sum<MBS>(s2, sh);
    const float r2 = rsqrtf(s2 / n + eps2);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i4 = tid + j * MBS;
        if (i4 < n4) {
            const float4 w = wnb[j];
            const float4 yi = make_float4((buf[j].x * r2) * w.x, (buf[j].y * r2) * w.y,
                                          (buf[j].z * r2) * w.z, (buf[j].w * r2) * w.w);
            if constexpr (OUT_MODE == 1) {
                const __half2 h0 = __floats2half2_rn(yi.x, yi.y);
                const __half2 h1 = __floats2half2_rn(yi.z, yi.w);
                yh4[i4] = make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
            } else if constexpr (OUT_MODE == 0 || OUT_MODE == 2) {
                yf4[i4] = yi;
                if constexpr (OUT_MODE == 2) {
                    const int b = i4 >> 3, c = tid & 7;
                    const float amax = gl_max8(fmaxf(fmaxf(fabsf(yi.x), fabsf(yi.y)), fmaxf(fabsf(yi.z), fabsf(yi.w))));
                    const float d = amax / 127.0f;
                    const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(yi.x / d);
                    const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(yi.y / d);
                    const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(yi.z / d);
                    const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(yi.w / d);
                    const int sum = gl_isum8((int) q0 + (int) q1 + (int) q2 + (int) q3);
                    gl_q8_1 * bq = yq + b;
                    bq->qs[4 * c] = q0; bq->qs[4 * c + 1] = q1; bq->qs[4 * c + 2] = q2; bq->qs[4 * c + 3] = q3;
                    if (c == 0) bq->ds = make_half2(d, d * sum);
                }
            } else if constexpr (OUT_MODE == 3) {
                glw4::store_f4(yi, ylg, i4 >> 3, tk, ntl, nt, tid & 7);
            } else if constexpr (OUT_MODE == 4) {
                glw4::store_f4_h(yi, ylg, i4 >> 3, tk, ntl, nt, tid & 7);
            }
        }
    }
}

// single-block-per-row scalar fallback (E not a multiple of 32 or > 8192) with 4-way load-ahead
template <int MODE, bool T_F16, bool Y_F16, bool WRITE_Q8>
__global__ void __launch_bounds__(MBS) k_gl_mix_row(const float * __restrict__ xi, const void * __restrict__ tv,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo, const float * __restrict__ wn, float eps2,
        void * __restrict__ yv, gl_q8_1 * __restrict__ yq, int n) {
    __shared__ float sh[MBS / 64];
    const int64_t ro = (int64_t) blockIdx.x * n;
    xi += ro; xo += ro;
    if constexpr (WRITE_Q8) yq += ro / 32;
    const float * tf = (!T_F16 && tv) ? (const float *) tv + ro : nullptr;
    const __half * th = (T_F16 && tv) ? (const __half *) tv + ro : nullptr;
    float * yf = Y_F16 ? nullptr : (float *) yv + ro;
    __half * yh = Y_F16 ? (__half *) yv + ro : nullptr;

    float buf[MMAXJ];
    int nj = 0;
    for (int i = threadIdx.x; i < n; i += MBS, ++nj)
        buf[nj] = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
    float s = 0.0f;
    for (int j = 0; j < nj; ++j) s += buf[j] * buf[j];
    s = gl_block_sum<MBS>(s, sh);
    const float r1 = rsqrtf(s / n + eps1);

    float s2 = 0.0f;
    for (int j = 0, i = threadIdx.x; j < nj; ++j, i += MBS) {
        const float v = MODE == 0 ? buf[j] * r1 : xi[i] + (buf[j] * r1) * wp[i];
        buf[j] = v;
        xo[i] = v;
        s2 += v * v;
    }
    s2 = gl_block_sum<MBS>(s2, sh);
    const float r2 = rsqrtf(s2 / n + eps2);

    for (int j = 0, i = threadIdx.x; j < nj; ++j, i += MBS) {
        const float yi = (buf[j] * r2) * wn[i];
        if constexpr (Y_F16) yh[i] = __float2half(yi);
        else yf[i] = yi;
        if constexpr (WRITE_Q8) gl_q8_store(yi, (int64_t) i, yq);
    }
}

// fallback for n > MBS * MMAXJ (8192)
template <int MODE, bool T_F16, bool Y_F16, bool WRITE_Q8>
__global__ void __launch_bounds__(NBS) k_gl_mix(const float * __restrict__ xi, const void * __restrict__ tv,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo, const float * __restrict__ wn, float eps2,
        void * __restrict__ yv, gl_q8_1 * __restrict__ yq, int n) {
    __shared__ float sh[NBS / 64];
    const int64_t ro = (int64_t) blockIdx.y * n;
    xi += ro; xo += ro;
    if constexpr (WRITE_Q8) yq += ro / 32;
    const float * tf = (!T_F16 && tv) ? (const float *) tv + ro : nullptr;
    const __half * th = (T_F16 && tv) ? (const __half *) tv + ro : nullptr;
    float * yf = Y_F16 ? nullptr : (float *) yv + ro;
    __half * yh = Y_F16 ? (__half *) yv + ro : nullptr;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += NBS) {
        const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
        s += a * a;
    }
    s = gl_block_sum<NBS>(s, sh);
    const float r1 = rsqrtf(s / n + eps1);
    float s2 = 0.0f;
    for (int i = threadIdx.x; i < n; i += NBS) {
        const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
        const float v = MODE == 0 ? a * r1 : xi[i] + (a * r1) * wp[i];
        s2 += v * v;
    }
    s2 = gl_block_sum<NBS>(s2, sh);
    const float r2 = rsqrtf(s2 / n + eps2);
    const int i = blockIdx.x * NBS + threadIdx.x;
    if (i >= n) return;
    const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
    const float v = MODE == 0 ? a * r1 : xi[i] + (a * r1) * wp[i];
    xo[i] = v;
    const float yi = (v * r2) * wn[i];
    if constexpr (Y_F16) yh[i] = __float2half(yi);
    else yf[i] = yi;
    if constexpr (WRITE_Q8) gl_q8_store(yi, (int64_t) i, yq);
}

template <int MODE, bool T_F16, bool Y_F16, bool WRITE_Q8>
static void launch_mix(int nt, int E, const float * xi, const void * tv, const float * wp, float eps1,
                       float * xo, const float * wn, float eps2, void * yv, gl_q8_1 * yq, hipStream_t st,
                       uint32_t * ylg = nullptr) {
    if (ylg && E % 32 == 0 && E <= MBS * 16) {
        if (gl_w4_use_f16())
            k_gl_mix_row4<MODE, T_F16, 4><<<nt, MBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, ylg, E, nt, gl_w4_ntl(nt));
        else
            k_gl_mix_row4<MODE, T_F16, 3><<<nt, MBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, ylg, E, nt, gl_w4_ntl(nt));
    } else if (E % 32 == 0 && E <= MBS * 16) {
        constexpr int OM = Y_F16 ? 1 : (WRITE_Q8 ? 2 : 0);
        k_gl_mix_row4<MODE, T_F16, OM><<<nt, MBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, nullptr, E, nt, 0);
    } else if (E <= MBS * MMAXJ)
        k_gl_mix_row<MODE, T_F16, Y_F16, WRITE_Q8><<<nt, MBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, E);
    else
        k_gl_mix<MODE, T_F16, Y_F16, WRITE_Q8><<<dim3((E + NBS - 1) / NBS, nt), NBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, E);
}

// SWA q8_0 per-32-dim symmetric quantise / load / dequantise (G9_GL_SWA_KV=q8_0, 136 B/head/tok: int8 q[128] + fp16 sc[4]).
static __device__ __forceinline__ void gl_swa_q8_store(float val, uint8_t * __restrict__ row, int d) {
    const float amax = gl_max32(fabsf(val));
    const uint16_t sh = kvr_f2h(amax * (1.0f / 127.0f));
    const float sf = kvr_h2f(sh);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const int q = (int) fminf(fmaxf(rintf(val * inv), -127.0f), 127.0f);
    row[d] = (uint8_t) (int8_t) q;
    if ((d & 31) == 0) ((uint16_t *) (row + HD))[d >> 5] = sh;
}
static __device__ __forceinline__ uint4 gl_swa_q8_load(const uint8_t * __restrict__ row, int d8) {
    const uint2 q = ((const uint2 *) row)[d8];
    const uint16_t sc = ((const uint16_t *) (row + HD))[d8 >> 2];
    return make_uint4(q.x, q.y, 0u, (uint32_t) sc);
}
static __device__ __forceinline__ uint4 gl_swa_q8_open(uint4 r) {
    const float s = kvr_h2f((uint16_t) r.w);
    uint32_t h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = i < 2 ? r.x : r.y;
        const float c0 = (float) (int8_t) (w >> (16 * (i & 1)));
        const float c1 = (float) (int8_t) (w >> (16 * (i & 1) + 8));
        h[i] = __builtin_bit_cast(uint32_t, __floats2half2_rn(s * c0, s * c1));
    }
    return make_uint4(h[0], h[1], h[2], h[3]);
}
// rocBLAS prefill fallback: dequantise a tile of nk SWA q8_0 rows for KV head g into contiguous fp16 [nk][HD].
__global__ void __launch_bounds__(256) k_gl_swa_q8_deq_tile(const uint8_t * __restrict__ src, __half * __restrict__ dst,
        int k0, int nk, int base, int W, int64_t kv_rbytes, int g) {
    const int i8 = blockIdx.x * 256 + threadIdx.x;
    const int r = i8 >> 4, d8 = i8 & 15;
    if (r >= nk) return;
    const uint8_t * row = src + (int64_t) gl_row(k0 + r, base, W) * kv_rbytes + (int64_t) g * GL_SWA_Q8_ROW_BYTES;
    ((uint4 *) (dst + (int64_t) r * HD))[d8] = gl_swa_q8_open(gl_swa_q8_load(row, d8));
}

// per (head, token): q / k head rms norm * attn_q_norm / attn_k_norm; RoPE NORM (consecutive pairs via __shfl_xor,
// precomputed inv_freq, zero powf / LDS) on sliding-window layers; K and V rows to the f16 (or SWA q8_0 / paged global) cache.
// p_rope: position for RoPE; p_kv: physical KV slot position (equal except in verify_tree, where p_rope = p0 + depth[col], p_kv = p0 + col).
template <bool SWA_Q8 = false, bool PAGED = false>
static __device__ __forceinline__ void gl_qk_body(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ qn, const float * __restrict__ kn, void * __restrict__ kc, void * __restrict__ vc,
        const float * __restrict__ inv_freq, int Hq, int Hkv, float eps, int p_rope, int p_kv, int base, int W, int rope, int64_t kvrow,
        const int32_t * __restrict__ ptbl = nullptr) {
    __shared__ float sh[HD / 64 > 0 ? HD / 64 : 1];
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const bool isq = h < Hq;
    const int hk = h - Hq;
    const float x = isq ? q[((int64_t) tk * Hq + h) * HD + d] : k[((int64_t) tk * Hkv + hk) * HD + d];
    const float s = gl_block_sum<HD>(x * x, sh);
    const float r = rsqrtf(s / HD + eps);
    float y = (x * r) * (isq ? qn[d] : kn[d]);
    if (rope) {
        const float th = (float) p_rope * inv_freq[d >> 1];
        float sn, c;
        sincosf(th, &sn, &c);
        const float yp = g9_dppf<0xB1>(y);
        y = (d & 1) ? (yp * sn + y * c) : (y * c - yp * sn);
    }
    if (isq) { q[((int64_t) tk * Hq + h) * HD + d] = y; return; }
    if constexpr (SWA_Q8) {
        const int64_t ro = (int64_t) gl_row(p_kv, base, W) * kvrow + (int64_t) hk * GL_SWA_Q8_ROW_BYTES;
        gl_swa_q8_store(y, (uint8_t *) kc + ro, d);
        gl_swa_q8_store(v[((int64_t) tk * Hkv + hk) * HD + d], (uint8_t *) vc + ro, d);
    } else {
        const int64_t o = (int64_t) gl_kv_row<PAGED>(p_kv, base, W, ptbl) * kvrow + (int64_t) hk * HD + d;
        ((__half *) kc)[o] = __float2half(y);
        ((__half *) vc)[o] = __float2half(v[((int64_t) tk * Hkv + hk) * HD + d]);
    }
}
template <bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(HD) k_gl_qk(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ qn, const float * __restrict__ kn, void * __restrict__ kc, void * __restrict__ vc,
        const float * __restrict__ inv_freq, int Hq, int Hkv, float eps, DInt p0_, DInt base_, int W, int rope, int64_t kvrow,
        const int32_t * __restrict__ ptbl = nullptr) {
    const int p0 = p0_.get(dint_base(g_gl_step.p0)), base = base_.get(dint_base(g_gl_step.sb));
    const int p = p0 + (int) blockIdx.y;
    gl_qk_body<SWA_Q8, PAGED>(q, k, v, qn, kn, kc, vc, inv_freq, Hq, Hkv, eps, p, p, base, W, rope, kvrow, ptbl);
}
// token-tree verify: RoPE uses p0 + depth[col], KV cache writes temporary tree slot p0 + col
template <bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(HD) k_gl_qk_tree(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ qn, const float * __restrict__ kn, void * __restrict__ kc, void * __restrict__ vc,
        const float * __restrict__ inv_freq, int Hq, int Hkv, float eps, DInt p0_, DInt base_, int W, int rope, int64_t kvrow, GlTreeArg tr,
        const int32_t * __restrict__ ptbl = nullptr) {
    const int p0 = p0_.get(dint_base(g_gl_step.p0)), base = base_.get(dint_base(g_gl_step.sb));
    const int tk = (int) blockIdx.y;
    gl_qk_body<SWA_Q8, PAGED>(q, k, v, qn, kn, kc, vc, inv_freq, Hq, Hkv, eps, p0 + tr.depth_of(tk), p0 + tk, base, W, rope, kvrow, ptbl);
}
// a pass of several slots: column b at its own slot's position, into that slot's K and V (kvslot halves or bytes apart in kc / vc, or paged pool)
template <bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(HD) k_gl_qk_batch(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ qn, const float * __restrict__ kn, void * __restrict__ kc, void * __restrict__ vc,
        const float * __restrict__ inv_freq, int Hq, int Hkv, float eps, GlBatchMeta m, int64_t kvslot, int W, int rope, int64_t kvrow,
        const int32_t * __restrict__ ptbl = nullptr, int ptbl_stride = 0) {
    const int b = blockIdx.y;
    void * kc_s = kc;
    void * vc_s = vc;
    const int32_t * ptbl_s = nullptr;
    if constexpr (PAGED) {
        ptbl_s = ptbl + (int64_t) m.slot[b] * ptbl_stride;
    } else {
        const int64_t so = (int64_t) m.slot[b] * kvslot;
        kc_s = SWA_Q8 ? (void *) ((uint8_t *) kc + so) : (void *) ((__half *) kc + so);
        vc_s = SWA_Q8 ? (void *) ((uint8_t *) vc + so) : (void *) ((__half *) vc + so);
    }
    gl_qk_body<SWA_Q8, PAGED>(q, k, v, qn, kn, kc_s, vc_s, inv_freq, Hq, Hkv, eps, m.pos[b], m.pos[b], rope ? m.ring[b] : 0, W, rope, kvrow, ptbl_s);
}

// fused prefill fp16 variant: 1 block of HD threads per token tk; computes RoPE sincosf ONCE per (tk, pair) into LDS
// (34x fewer sincosf calls than per-head launch), caches qn/kn in registers, writes pre-scaled fp16 Q in [Hkv][nt][G][HD]
// layout for attn_pf_h and K / V straight to the f16 (or SWA q8_0 / paged global) KV cache.
template <bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(HD) k_gl_qk_h(const __half * __restrict__ qkvg, int64_t ntot,
        const float * __restrict__ qn, const float * __restrict__ kn, __half * __restrict__ qh_out,
        void * __restrict__ kc, void * __restrict__ vc, const float * __restrict__ inv_freq, int nt, int Hq, int Hkv,
        float eps, int p0, int base, int W, int rope, float attn_scale, int64_t kvrow,
        const int32_t * __restrict__ ptbl = nullptr) {
    __shared__ float sh[HD / 64 > 0 ? HD / 64 : 1];
    __shared__ float sn_s[HD / 2], cs_s[HD / 2];
    const int tk = blockIdx.x, d = threadIdx.x;
    const int p = p0 + tk;
    if (rope) {
        if (d < HD / 2) {
            float sn, cs;
            sincosf((float) p * inv_freq[d], &sn, &cs);
            sn_s[d] = sn; cs_s[d] = cs;
        }
        __syncthreads();
    }
    const float sn = rope ? sn_s[d >> 1] : 0.0f;
    const float cs = rope ? cs_s[d >> 1] : 1.0f;
    const float qnd = qn[d], knd = kn[d];
    const int64_t row_off = (int64_t) tk * ntot;
    const int64_t nq = (int64_t) Hq * HD, nk = (int64_t) Hkv * HD;
    const int G = Hq / Hkv;
    for (int h = 0; h < Hq; ++h) {
        const float x = __half2float(qkvg[row_off + (int64_t) h * HD + d]);
        const float s = gl_block_sum<HD>(x * x, sh);
        const float r = rsqrtf(s / HD + eps);
        float y = (x * r) * qnd;
        if (rope) {
            const float yp = g9_dppf<0xB1>(y);
            y = (d & 1) ? (yp * sn + y * cs) : (y * cs - yp * sn);
        }
        const int g = h / G, j = h % G;
        qh_out[(((int64_t) g * nt + tk) * G + j) * HD + d] = __float2half(y * attn_scale);
    }
    for (int hk = 0; hk < Hkv; ++hk) {
        const float x = __half2float(qkvg[row_off + nq + (int64_t) hk * HD + d]);
        const float s = gl_block_sum<HD>(x * x, sh);
        const float r = rsqrtf(s / HD + eps);
        float y = (x * r) * knd;
        if (rope) {
            const float yp = g9_dppf<0xB1>(y);
            y = (d & 1) ? (yp * sn + y * cs) : (y * cs - yp * sn);
        }
        if constexpr (SWA_Q8) {
            const int64_t ro = (int64_t) gl_row(p, base, W) * kvrow + (int64_t) hk * GL_SWA_Q8_ROW_BYTES;
            gl_swa_q8_store(y, (uint8_t *) kc + ro, d);
            gl_swa_q8_store(__half2float(qkvg[row_off + nq + nk + (int64_t) hk * HD + d]), (uint8_t *) vc + ro, d);
        } else {
            const int64_t o = (int64_t) gl_kv_row<PAGED>(p, base, W, ptbl) * kvrow + (int64_t) hk * HD + d;
            ((__half *) kc)[o] = __float2half(y);
            ((__half *) vc)[o] = qkvg[row_off + nq + nk + (int64_t) hk * HD + d];
        }
    }
}

// keys a chunk of a token whose key range has R keys: at least 64, at most nchmax chunks (depends on the token's own
// range only, so a forward_n column splits as decode() does: bit-identical)
__host__ __device__ __forceinline__ int gl_ch(int R, int nchmax) {
    int ch = (R + nchmax - 1) / nchmax;
    ch = (ch + 31) & ~31;
    return ch < 64 ? 64 : ch;
}

// split-K attention for decode / forward_n: block (token, chunk, kv head), 256 threads; the G q heads of the kv head
// share every K / V load. F16Q: QK^T in packed fp16 (v_pk_fma_f16) blocked in 4-head tiles (zero register spills,
// FUSED_W4Y: 0 = write part_, 1 = direct q8 w4y, 2 = direct fp16 w4y (when nch == 1 & w4y_direct).
// p: the token's position, base: its ring's wrap, K / V its sequence's (k_gl_attn: tokens of one sequence, k_gl_attn_batch1: of a slot each).
template <int G, bool F16Q, int FUSED_W4Y, bool TREE = false, bool SWA_Q8 = false, bool PAGED = false>
static __device__ __forceinline__ void gl_attn_body(const float * __restrict__ q, const void * __restrict__ K, const void * __restrict__ V,
        float * __restrict__ part, const float * __restrict__ gate, uint32_t * __restrict__ ylg,
        int p, int base, int W, int swa, int64_t kvrow, int Hq, int nt, int ntl, int nchmax, float scale, GlTreeArg tr = {},
        const int32_t * __restrict__ ptbl = nullptr) {
    static_assert(G % 2 == 0 && G <= 16, "G");
    constexpr int GH = G / 2;
    constexpr bool USE_G4 = (G >= 4);
    constexpr int GQ = USE_G4 ? G / 4 : 1;
    __shared__ float qs[F16Q ? 1 : G][F16Q ? 1 : HD];
    __shared__ __half2 qsh[F16Q ? G : 1][F16Q ? HD / 2 : 1];
    alignas(16) __shared__ __half2 vs[32][HD / 2];
    __shared__ float sc[G][32], cr[G], ml[G][2];
    const int kvh = blockIdx.z, ch = blockIdx.y, nch = gridDim.y, tk = blockIdx.x;
    const int t = threadIdx.x, key = t >> 3, part8 = t & 7;
    const int p_eff = TREE ? p + tr.depth_of(tk) : p;
    const int p_hi  = TREE ? p + tk : p;
    const uint16_t tmask = TREE ? tr.mask_of(tk) : 0u;
    const int lo = swa > 0 ? max(0, p_eff - swa + 1) : 0, R = p_hi + 1 - lo;
    const int CH = gl_ch(R, nchmax);
    const int k0 = lo + ch * CH, k1 = min(p_hi + 1, k0 + CH);
    if (k0 >= k1) {   // no keys (another column needs more chunks, or a graph's grid is made for its largest position)
        float * pm = part + (int64_t) gridDim.x * Hq * nch * HD;
        const int64_t row0 = (int64_t) tk * Hq + kvh * G;
        if (t < G) { pm[((row0 + t) * nch + ch) * 2] = -INFINITY; pm[((row0 + t) * nch + ch) * 2 + 1] = 0.0f; }
        return;
    }
    const float * qb = q + ((int64_t) tk * Hq + kvh * G) * HD;
    if constexpr (F16Q) {
        for (int i2 = t; i2 < G * (HD / 2); i2 += 256) {
            const int h = i2 / (HD / 2), d2 = i2 % (HD / 2);
            qsh[h][d2] = __floats2half2_rn(qb[h * HD + 2 * d2] * scale, qb[h * HD + 2 * d2 + 1] * scale);
        }
    } else {
        for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = qb[i];
    }
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    const int d = t & (HD - 1), hh = t >> 7;
    const int d2 = t & 63, hh4 = t >> 6;
    float acc1[USE_G4 ? 1 : GH];
    float2 acc2[USE_G4 ? GQ : 1];
    if constexpr (USE_G4) {
#pragma unroll
        for (int j = 0; j < GQ; ++j) acc2[j] = make_float2(0.0f, 0.0f);
    } else {
#pragma unroll
        for (int j = 0; j < GH; ++j) acc1[j] = 0.0f;
    }
    __syncthreads();
    for (int pb = k0; pb < k1; pb += 32) {
        const int pk = pb + key;
        int pbase = 0;
        if constexpr (PAGED) pbase = gl_paged_base(ptbl, pb);
        uint4 kw0, kw1;
        if constexpr (SWA_Q8) {
            const uint8_t * kr = (const uint8_t *) K + (int64_t) gl_row(min(pk, k1 - 1), base, W) * kvrow + (int64_t) kvh * GL_SWA_Q8_ROW_BYTES;
            kw0 = gl_swa_q8_open(gl_swa_q8_load(kr, part8));
            kw1 = gl_swa_q8_open(gl_swa_q8_load(kr, part8 + 8));
        } else {
            const int pkc = min(pk, k1 - 1);
            int kr_row;
            if constexpr (PAGED) kr_row = pbase | (pkc & GL_KV_PAGE_MASK);
            else kr_row = gl_row(pkc, base, W);
            const uint4 * kr = (const uint4 *) ((const __half *) K + (int64_t) kr_row * kvrow + (int64_t) kvh * HD);
            kw0 = kr[part8]; kw1 = kr[part8 + 8];
        }
        if constexpr (F16Q) {
            constexpr int HB = (G >= 4) ? 4 : G;
            const __half2 k00 = __builtin_bit_cast(__half2, kw0.x), k01 = __builtin_bit_cast(__half2, kw0.y);
            const __half2 k02 = __builtin_bit_cast(__half2, kw0.z), k03 = __builtin_bit_cast(__half2, kw0.w);
            const __half2 k10 = __builtin_bit_cast(__half2, kw1.x), k11 = __builtin_bit_cast(__half2, kw1.y);
            const __half2 k12 = __builtin_bit_cast(__half2, kw1.z), k13 = __builtin_bit_cast(__half2, kw1.w);
            const int b0 = 4 * part8, b1 = 4 * (part8 + 8);
#pragma clang loop unroll(disable)
            for (int h0 = 0; h0 < G; h0 += HB) {
                __half2 s2[HB];
#pragma unroll
                for (int h = 0; h < HB; ++h) {
                    __half2 a = __hmul2(qsh[h0 + h][b0],     k00);
                    a = __hfma2(qsh[h0 + h][b0 + 1], k01, a);
                    a = __hfma2(qsh[h0 + h][b0 + 2], k02, a);
                    a = __hfma2(qsh[h0 + h][b0 + 3], k03, a);
                    a = __hfma2(qsh[h0 + h][b1],     k10, a);
                    a = __hfma2(qsh[h0 + h][b1 + 1], k11, a);
                    a = __hfma2(qsh[h0 + h][b1 + 2], k12, a);
                    a = __hfma2(qsh[h0 + h][b1 + 3], k13, a);
                    s2[h] = a;
                }
#pragma unroll
                for (int h = 0; h < HB; ++h) {
                    const float2 sf = __half22float2(s2[h]);
                    float sh = sf.x + sf.y;
                    sh += __shfl_xor(sh, 1, 64); sh += __shfl_xor(sh, 2, 64); sh += __shfl_xor(sh, 4, 64);
                    const bool vis = pk < k1 && (!TREE || pk < p || (((tmask >> (pk - p)) & 1u) != 0));
                    if (part8 == 0) sc[h0 + h][key] = vis ? sh : -INFINITY;
                }
            }
        } else {
            float s[G];
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] = 0.0f;
            auto acc_u = [&](uint4 kwu, int u) {
                const uint32_t wu[4] = {kwu.x, kwu.y, kwu.z, kwu.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(__builtin_bit_cast(__half2, wu[e]));
                    const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                    for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
                }
            };
            acc_u(kw0, 0);
            acc_u(kw1, 1);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
            }
            const bool vis = pk < k1 && (!TREE || pk < p || (((tmask >> (pk - p)) & 1u) != 0));
            if (part8 == 0)
#pragma unroll
                for (int h = 0; h < G; ++h) sc[h][key] = vis ? s[h] * scale : -INFINITY;
        }
        // cooperatively load 32 keys of V (2 scalar uint4s/thread -> 0 scratch spills) while waiting for sc sync
        const int kk0 = (t >> 4), kk1 = kk0 + 16, c4 = t & 15;
        uint4 vq0, vq1;
        if constexpr (SWA_Q8) {
            const uint8_t * vr0 = (const uint8_t *) V + (int64_t) gl_row(min(pb + kk0, k1 - 1), base, W) * kvrow + (int64_t) kvh * GL_SWA_Q8_ROW_BYTES;
            const uint8_t * vr1 = (const uint8_t *) V + (int64_t) gl_row(min(pb + kk1, k1 - 1), base, W) * kvrow + (int64_t) kvh * GL_SWA_Q8_ROW_BYTES;
            vq0 = gl_swa_q8_open(gl_swa_q8_load(vr0, c4));
            vq1 = gl_swa_q8_open(gl_swa_q8_load(vr1, c4));
        } else {
            const int pv0 = min(pb + kk0, k1 - 1), pv1 = min(pb + kk1, k1 - 1);
            const int vr0 = PAGED ? (pbase | (pv0 & GL_KV_PAGE_MASK)) : gl_row(pv0, base, W);
            const int vr1 = PAGED ? (pbase | (pv1 & GL_KV_PAGE_MASK)) : gl_row(pv1, base, W);
            vq0 = ((const uint4 *) ((const __half *) V + (int64_t) vr0 * kvrow + (int64_t) kvh * HD))[c4];
            vq1 = ((const uint4 *) ((const __half *) V + (int64_t) vr1 * kvrow + (int64_t) kvh * HD))[c4];
        }
        __syncthreads();
        ((uint4 *) vs[kk0])[c4] = vq0;
        ((uint4 *) vs[kk1])[c4] = vq1;
        for (int hb = 0; hb < G; hb += 8) {
            const int h = hb + (t >> 5), kk = t & 31;
            if (h < G) {
                const float x = sc[h][kk];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[h][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[h][kk] = e;
                if (kk == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
            }
        }
        __syncthreads();
        // PV: fmaf by name, -ffp-contract=off makes acc + w * v two instructions
        if constexpr (USE_G4) {
#pragma unroll
            for (int j = 0; j < GQ; ++j) { const float c = cr[hh4 * GQ + j]; acc2[j].x *= c; acc2[j].y *= c; }
#pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                const float2 vf = __half22float2(vs[kk][d2]);
#pragma unroll
                for (int j = 0; j < GQ; ++j) {
                    const float w = sc[hh4 * GQ + j][kk];
                    acc2[j].x = fmaf(w, vf.x, acc2[j].x); acc2[j].y = fmaf(w, vf.y, acc2[j].y);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < GH; ++j) acc1[j] *= cr[hh * GH + j];
            const __half * vsh = (const __half *) vs;
#pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                const float vv = __half2float(vsh[kk * HD + d]);
#pragma unroll
                for (int j = 0; j < GH; ++j) acc1[j] = fmaf(sc[hh * GH + j][kk], vv, acc1[j]);
            }
        }
        __syncthreads();
    }
    const int64_t row0 = (int64_t) tk * Hq + kvh * G;
    if constexpr (FUSED_W4Y != 0 && USE_G4) {
#pragma unroll
        for (int j = 0; j < GQ; ++j) {
            const int lh = hh4 * GQ + j;
            const int h = kvh * G + lh;
            const float L = ml[lh][1];
            const float2 gv = ((const float2 *) (gate + (row0 + lh) * HD))[d2];
            const float2 v = make_float2(
                (acc2[j].x / L) * (1.0f / (1.0f + expf(-gv.x))),
                (acc2[j].y / L) * (1.0f / (1.0f + expf(-gv.y))));
            if constexpr (FUSED_W4Y == 2) glw4::store_f2_h(v, ylg, (h * HD + 2 * d2) >> 5, tk, ntl, nt, d2 & 15);
            else                          glw4::store_f2(v, ylg, (h * HD + 2 * d2) >> 5, tk, ntl, nt, d2 & 15);
        }
        return;
    }
    if constexpr (USE_G4) {
#pragma unroll
        for (int j = 0; j < GQ; ++j) ((float2 *) (part + ((row0 + hh4 * GQ + j) * nch + ch) * HD))[d2] = acc2[j];
    } else {
#pragma unroll
        for (int j = 0; j < GH; ++j) part[((row0 + hh * GH + j) * nch + ch) * HD + d] = acc1[j];
    }
    float * pm = part + (int64_t) gridDim.x * Hq * nch * HD;
    if (t < G) { pm[((row0 + t) * nch + ch) * 2] = ml[t][0]; pm[((row0 + t) * nch + ch) * 2 + 1] = ml[t][1]; }
}
template <int G, bool F16Q, int FUSED_W4Y = 0, bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(256) k_gl_attn(const float * __restrict__ q, const void * __restrict__ K, const void * __restrict__ V,
        float * __restrict__ part, const float * __restrict__ gate, uint32_t * __restrict__ ylg,
        DInt p0_, DInt base_, int W, int swa, int64_t kvrow, int Hq, int nt, int ntl, int nchmax, float scale,
        const int32_t * __restrict__ ptbl = nullptr) {
    const int p0 = p0_.get(dint_base(g_gl_step.p0)), base = base_.get(dint_base(g_gl_step.sb));
    gl_attn_body<G, F16Q, FUSED_W4Y, false, SWA_Q8, PAGED>(q, K, V, part, gate, ylg, p0 + (int) blockIdx.x, base, W, swa, kvrow, Hq, nt, ntl, nchmax, scale, {}, ptbl);
}
template <int G, bool F16Q, int FUSED_W4Y = 0, bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(256) k_gl_attn_tree(const float * __restrict__ q, const void * __restrict__ K, const void * __restrict__ V,
        float * __restrict__ part, const float * __restrict__ gate, uint32_t * __restrict__ ylg,
        DInt p0_, DInt base_, int W, int swa, int64_t kvrow, int Hq, int nt, int ntl, int nchmax, float scale, GlTreeArg tr,
        const int32_t * __restrict__ ptbl = nullptr) {
    const int p0 = p0_.get(dint_base(g_gl_step.p0)), base = base_.get(dint_base(g_gl_step.sb));
    gl_attn_body<G, F16Q, FUSED_W4Y, true, SWA_Q8, PAGED>(q, K, V, part, gate, ylg, p0, base, W, swa, kvrow, Hq, nt, ntl, nchmax, scale, tr, ptbl);
}
// a pass of several slots with G9_GL_ATTN_V2=0: token b attends to its own slot's K and V (kvslot halves or bytes apart, or paged pool) from its own position
template <int G, bool F16Q, int FUSED_W4Y = 0, bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(256) k_gl_attn_batch1(const float * __restrict__ q, const void * __restrict__ K, const void * __restrict__ V,
        float * __restrict__ part, const float * __restrict__ gate, uint32_t * __restrict__ ylg,
        GlBatchMeta m, int64_t kvslot, int W, int swa, int64_t kvrow, int Hq, int nt, int ntl, int nchmax, float scale,
        const int32_t * __restrict__ ptbl = nullptr, int ptbl_stride = 0) {
    const int b = blockIdx.x;
    const void * Ks = K;
    const void * Vs = V;
    const int32_t * ptbl_s = nullptr;
    if constexpr (PAGED) {
        ptbl_s = ptbl + (int64_t) m.slot[b] * ptbl_stride;
    } else {
        const int64_t so = (int64_t) m.slot[b] * kvslot;
        Ks = SWA_Q8 ? (const void *) ((const uint8_t *) K + so) : (const void *) ((const __half *) K + so);
        Vs = SWA_Q8 ? (const void *) ((const uint8_t *) V + so) : (const void *) ((const __half *) V + so);
    }
    gl_attn_body<G, F16Q, FUSED_W4Y, false, SWA_Q8, PAGED>(q, Ks, Vs, part, gate, ylg, m.pos[b], swa > 0 ? m.ring[b] : 0, W, swa, kvrow, Hq, nt, ntl, nchmax, scale, {}, ptbl_s);
}

// merge the chunks of (q head, token) in chunk order, times sigmoid(gate): W4Y 1 = q8 w4y, 2 = fp16 w4y, 0 = ao_ + optional q8_1.
// For nch <= COMB_LDS (256: covers all default 1- and 2-card runs), the 128 threads cooperatively compute the chunk max M and
// expf(m - M) weights once into LDS (128x fewer expf calls), skip HBM loads on empty / zero-weight chunks, and sum 8-chunk
// batches in exact chunk order (bit-identical to the scalar fallback used above COMB_LDS).
typedef float gl_f32x16 __attribute__((ext_vector_type(16), aligned(4)));
template <int W4Y>
__global__ void __launch_bounds__(HD) k_gl_comb(const float * __restrict__ part, const float * __restrict__ gate, float * __restrict__ ao,
        int nch, int Hq, int nt, int ntl, gl_q8_1 * __restrict__ aq, uint32_t * __restrict__ ylg) {
    constexpr int COMB_LDS = 256, CB = 8;
    __shared__ float sw[COMB_LDS], sl[COMB_LDS], sm[2];
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const int64_t row = (int64_t) tk * Hq + h;
    const float * pm = part + (int64_t) nt * Hq * nch * HD + row * nch * 2;
    const float * pr = part + row * nch * HD + d;
    // Prefetch gate ahead of LDS barriers (g9_lsync leaves global loads in flight)
    const float g = gate[row * HD + d];
    float L = 0.0f, o = 0.0f;
    if (nch <= COMB_LDS) {
        const float2 ml0 = d < nch ? ((const float2 *) pm)[d] : make_float2(-INFINITY, 0.0f);
        const float2 ml1 = d + HD < nch ? ((const float2 *) pm)[d + HD] : make_float2(-INFINITY, 0.0f);
        const float wm = g9_max64(fmaxf(ml0.x, ml1.x));
        if ((d & 63) == 0) sm[d >> 6] = wm;
        g9_lsync();
        const float M = fmaxf(sm[0], sm[1]);
        sw[d] = (d < nch && ml0.x != -INFINITY) ? expf(ml0.x - M) : 0.0f;
        sl[d] = (d < nch && ml0.x != -INFINITY) ? ml0.y : 0.0f;
        if (d + HD < nch) {
            sw[d + HD] = ml1.x != -INFINITY ? expf(ml1.x - M) : 0.0f;
            sl[d + HD] = ml1.x != -INFINITY ? ml1.y : 0.0f;
        }
        g9_lsync();
        const int n8 = nch & ~(CB - 1);
#pragma clang loop unroll(disable)
        for (int c = 0; c < n8; c += CB) {
            float w[CB], p[CB];
            bool any = false;
#pragma unroll
            for (int k = 0; k < CB; ++k) { w[k] = sw[c + k]; any |= (w[k] != 0.0f); }
            if (!any) continue;
#pragma unroll
            for (int k = 0; k < CB; ++k) p[k] = w[k] != 0.0f ? pr[(int64_t) (c + k) * HD] : 0.0f;
#pragma unroll
            for (int k = 0; k < CB; ++k) {
                if (w[k] != 0.0f) {
                    L += sl[c + k] * w[k];
                    o += p[k] * w[k];
                }
            }
        }
#pragma clang loop unroll(disable)
        for (int c = n8; c < nch; ++c) {
            const float w = sw[c];
            if (w != 0.0f) {
                L += sl[c] * w;
                o += pr[(int64_t) c * HD] * w;
            }
        }
    } else {
        const auto pm8 = [&](int c) { return *(const __attribute__((address_space(4))) gl_f32x16 *) (pm + 2 * c); };
        const int n8 = nch & ~(CB - 1);
        float M = -INFINITY;
#pragma clang loop unroll(disable)
        for (int c = 0; c < n8; c += CB) {
            const gl_f32x16 ml = pm8(c);
#pragma unroll
            for (int k = 0; k < CB; ++k) M = fmaxf(M, ml[2 * k]);
        }
#pragma clang loop unroll(disable)
        for (int c = n8; c < nch; ++c) M = fmaxf(M, pm[2 * c]);
        auto add = [&](float m, float l, float p) {
            if (m == -INFINITY) return;   // an empty chunk: its part was never written
            const float w = expf(m - M);
            L += l * w;
            o += p * w;
        };
#pragma clang loop unroll(disable)
        for (int c = 0; c < n8; c += CB) {
            const gl_f32x16 ml = pm8(c);
            float p[CB];
#pragma unroll
            for (int k = 0; k < CB; ++k) p[k] = pr[(int64_t) (c + k) * HD];
#pragma unroll
            for (int k = 0; k < CB; ++k) add(ml[2 * k], ml[2 * k + 1], p[k]);
        }
#pragma clang loop unroll(disable)
        for (int c = n8; c < nch; ++c) add(pm[2 * c], pm[2 * c + 1], pr[(int64_t) c * HD]);
    }
    const float v = (o / L) * (1.0f / (1.0f + expf(-g)));
    if constexpr (W4Y == 2) {
        glw4::store_lane_h(v, ylg, (h * HD + d) >> 5, tk, ntl, nt, d & 31);
    } else if constexpr (W4Y == 1) {
        glw4::store_lane(v, ylg, (h * HD + d) >> 5, tk, ntl, nt, d & 31);
    } else {
        ao[row * HD + d] = v;
        if (aq) gl_q8_store(v, row * HD + d, aq);
    }
}

// ---- fused v_pk_fma_f16 FlashAttention-2 prefill kernel for gfx900 (HD=128, Br=64, Bc=64, 28 KB LDS, 117 VGPRs, 0 spills) ----
static __device__ __forceinline__ uint32_t gl_fa_fma_lo(uint32_t a, uint32_t b, uint32_t c) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_fma_f16 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,1]" : "+v"(c) : "v"(a), "v"(b));
#else
    (void) a; (void) b;
#endif
    return c;
}
static __device__ __forceinline__ uint32_t gl_fa_fma_hi(uint32_t a, uint32_t b, uint32_t c) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_fma_f16 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[1,1,1]" : "+v"(c) : "v"(a), "v"(b));
#else
    (void) a; (void) b;
#endif
    return c;
}

template <int G, bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_flash_attn(const __half * __restrict__ Q, const void * __restrict__ K, const void * __restrict__ V,
        const __half * __restrict__ fg_gate, int64_t fg_stride, int64_t gate_off, __half * __restrict__ ao_h,
        int nt, int p0, int base, int W, int swa, int Hq, int64_t kvrow, const int32_t * __restrict__ ptbl = nullptr) {
    constexpr int BR = 64, BC = 64;
    __shared__ uint4 qs[HD / 2][16];   // 16 KB: qs[d/2][wv*4 + b] = 4 rows
    __shared__ uint4 ps[BC / 2][16];   //  8 KB: ps[k/2][wv*4 + b] = 4 rows
    __shared__ uint4 kvs[256];         //  4 KB: reused for K[32][64] and V[16][128]

    const int tid = threadIdx.x;
    const int wv = tid >> 6;
    const int lane = tid & 63;
    const int a = lane & 15;
    const int b = lane >> 4;
    const int wb = wv * 4 + b;
    const int bx = (int) gridDim.x - 1 - (int) blockIdx.x;   // heaviest causal query blocks launch first
    const int r0 = bx * BR;
    const int g = blockIdx.y;
    const int rows_tot = G * nt;

    const __half * Qg = Q + (int64_t) g * rows_tot * HD;
    const __half * Kg = SWA_Q8 ? nullptr : ((const __half *) K + (int64_t) g * HD);
    const __half * Vg = SWA_Q8 ? nullptr : ((const __half *) V + (int64_t) g * HD);
    const uint8_t * Kq = SWA_Q8 ? ((const uint8_t *) K + (int64_t) g * GL_SWA_Q8_ROW_BYTES) : nullptr;
    const uint8_t * Vq = SWA_Q8 ? ((const uint8_t *) V + (int64_t) g * GL_SWA_Q8_ROW_BYTES) : nullptr;

    {
        uint32_t * qs_u32 = (uint32_t *) qs;
        const int r_ld = tid >> 4;
        const int c4   = tid & 15;
        const int b_q  = r_ld & 3, m_q = r_ld >> 2;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = u * 16 + r_ld;
            const int gr = r0 + r;
            const uint4 qv = gr < rows_tot ? ((const uint4 *) (Qg + (int64_t) gr * HD))[c4] : make_uint4(0, 0, 0, 0);
            const int dst_wb = u * 4 + b_q;
            qs_u32[((4 * c4 + 0) * 16 + dst_wb) * 4 + m_q] = qv.x;
            qs_u32[((4 * c4 + 1) * 16 + dst_wb) * 4 + m_q] = qv.y;
            qs_u32[((4 * c4 + 2) * 16 + dst_wb) * 4 + m_q] = qv.z;
            qs_u32[((4 * c4 + 3) * 16 + dst_wb) * 4 + m_q] = qv.w;
        }
    }
    __syncthreads();

    const int r_base = wv * 16 + b;
    const int tk_wv = __builtin_amdgcn_readfirstlane(min(nt - 1, (r0 + wv * 16) / G));
    const int pos_wv = p0 + tk_wv;
    const int lo_wv  = swa > 0 ? max(0, pos_wv - swa + 1) : 0;
    // G 8 / 4: a wave has the rows of 16 / G tokens, row b + 4 m the wave's token 4 m / G (scalars: no VGPR a row)
    const int pos_we = G == 8 || G == 4 ? p0 + __builtin_amdgcn_readfirstlane(min(nt - 1, (r0 + wv * 16 + 15) / G)) : pos_wv;

    const int tk_first = r0 / G;
    const int tk_last  = min(nt - 1, (r0 + BR - 1) / G);
    const int k_beg = swa > 0 ? max(0, p0 + tk_first - swa + 1) : 0;
    const int k_end = p0 + tk_last + 1;

    float O_f[4][8];
    float m_row[4], l_row[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        m_row[m] = -3e30f;
        l_row[m] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) O_f[m][d] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    const int kk_k = tid >> 2, c4_k = tid & 3;
    const int kk_v = tid >> 4, c4_v = tid & 15;

    for (int k0 = k_beg; k0 < k_end; k0 += BC) {
        int pbase = 0;
        if constexpr (PAGED) pbase = gl_paged_base(ptbl, k0);
        uint32_t acc_s[2][4] = {};

        auto fetch_k = [&](int d0) -> uint4 {
            const int gk = k0 + kk_k;
            if (gk >= k_end) return make_uint4(0, 0, 0, 0);
            if constexpr (SWA_Q8) return gl_swa_q8_load(Kq + (int64_t) gl_row(gk, base, W) * kvrow, (d0 >> 3) + c4_k);
            else if constexpr (PAGED) return *(const uint4 *) (Kg + (int64_t) (pbase + kk_k) * kvrow + d0 + c4_k * 8);
            else return *(const uint4 *) (Kg + (int64_t) gl_row(gk, base, W) * kvrow + d0 + c4_k * 8);
        };
        uint4 kv_cur = fetch_k(0);
#pragma clang loop unroll(disable)
        for (int d0 = 0; d0 < HD; d0 += 32) {
            {
                const uint4 kv_o = SWA_Q8 ? gl_swa_q8_open(kv_cur) : kv_cur;
                uint16_t * ksh = (uint16_t *) kvs;
                ksh[(c4_k * 8 + 0) * 64 + kk_k] = (uint16_t) (kv_o.x & 0xFFFFu);
                ksh[(c4_k * 8 + 1) * 64 + kk_k] = (uint16_t) (kv_o.x >> 16);
                ksh[(c4_k * 8 + 2) * 64 + kk_k] = (uint16_t) (kv_o.y & 0xFFFFu);
                ksh[(c4_k * 8 + 3) * 64 + kk_k] = (uint16_t) (kv_o.y >> 16);
                ksh[(c4_k * 8 + 4) * 64 + kk_k] = (uint16_t) (kv_o.z & 0xFFFFu);
                ksh[(c4_k * 8 + 5) * 64 + kk_k] = (uint16_t) (kv_o.z >> 16);
                ksh[(c4_k * 8 + 6) * 64 + kk_k] = (uint16_t) (kv_o.w & 0xFFFFu);
                ksh[(c4_k * 8 + 7) * 64 + kk_k] = (uint16_t) (kv_o.w >> 16);
            }
            __syncthreads();
            if (d0 + 32 < HD) kv_cur = fetch_k(d0 + 32);
            const uint2 * ks2 = (const uint2 *) kvs;
            const int dp0 = d0 >> 1;
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                const uint2 k0p = ks2[(2 * h)     * 16 + a];
                const uint2 k1p = ks2[(2 * h + 1) * 16 + a];
                const uint4 qv  = qs[dp0 + h][wb];
                acc_s[0][0] = gl_fa_fma_hi(k1p.x, qv.x, gl_fa_fma_lo(k0p.x, qv.x, acc_s[0][0]));
                acc_s[1][0] = gl_fa_fma_hi(k1p.y, qv.x, gl_fa_fma_lo(k0p.y, qv.x, acc_s[1][0]));
                acc_s[0][1] = gl_fa_fma_hi(k1p.x, qv.y, gl_fa_fma_lo(k0p.x, qv.y, acc_s[0][1]));
                acc_s[1][1] = gl_fa_fma_hi(k1p.y, qv.y, gl_fa_fma_lo(k0p.y, qv.y, acc_s[1][1]));
                acc_s[0][2] = gl_fa_fma_hi(k1p.x, qv.z, gl_fa_fma_lo(k0p.x, qv.z, acc_s[0][2]));
                acc_s[1][2] = gl_fa_fma_hi(k1p.y, qv.z, gl_fa_fma_lo(k0p.y, qv.z, acc_s[1][2]));
                acc_s[0][3] = gl_fa_fma_hi(k1p.x, qv.w, gl_fa_fma_lo(k0p.x, qv.w, acc_s[0][3]));
                acc_s[1][3] = gl_fa_fma_hi(k1p.y, qv.w, gl_fa_fma_lo(k0p.y, qv.w, acc_s[1][3]));
            }
            __syncthreads();
        }

        const int kc0 = k0 + 4 * a;
        const bool full_valid = (G >= 4) && (k0 >= (G >= 16 ? lo_wv : swa > 0 ? max(0, pos_we - swa + 1) : 0)) && (k0 + BC <= pos_wv + 1);
        uint32_t p_lo[4], p_hi[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float2 s01 = __half22float2(__builtin_bit_cast(__half2, acc_s[0][m]));
            const float2 s23 = __half22float2(__builtin_bit_cast(__half2, acc_s[1][m]));
            float s0 = s01.x, s1 = s01.y, s2 = s23.x, s3 = s23.y;
            if (!full_valid) {
                int lo, hi;
                if constexpr (G >= 16) { lo = lo_wv; hi = pos_wv; }
                else if constexpr (G >= 4) { hi = min(pos_we, pos_wv + 4 * m / G); lo = swa > 0 ? max(0, hi - swa + 1) : 0; }
                else {
                    const int gr = min(rows_tot - 1, r0 + r_base + 4 * m);
                    hi = p0 + gr / G;
                    lo = swa > 0 ? max(0, hi - swa + 1) : 0;
                }
                if (kc0     < lo || kc0     > hi) s0 = -3e30f;
                if (kc0 + 1 < lo || kc0 + 1 > hi) s1 = -3e30f;
                if (kc0 + 2 < lo || kc0 + 2 > hi) s2 = -3e30f;
                if (kc0 + 3 < lo || kc0 + 3 > hi) s3 = -3e30f;
            }
            float mt = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 16));
            const float mo = m_row[m];
            const float mn = fmaxf(mo, mt);
            const float corr = (mo < -1e29f || mn < -1e29f) ? 0.0f : exp2f((mo - mn) * LOG2E);
            const float e0 = s0 > -1e29f ? exp2f((s0 - mn) * LOG2E) : 0.0f;
            const float e1 = s1 > -1e29f ? exp2f((s1 - mn) * LOG2E) : 0.0f;
            const float e2 = s2 > -1e29f ? exp2f((s2 - mn) * LOG2E) : 0.0f;
            const float e3 = s3 > -1e29f ? exp2f((s3 - mn) * LOG2E) : 0.0f;
            float ls = (e0 + e1) + (e2 + e3);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 16);
            l_row[m] = l_row[m] * corr + ls;
            m_row[m] = mn;
#pragma unroll
            for (int d = 0; d < 8; ++d) O_f[m][d] *= corr;
            p_lo[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e0, e1));
            p_hi[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e2, e3));
        }
        ps[2 * a][wb]     = make_uint4(p_lo[0], p_lo[1], p_lo[2], p_lo[3]);
        ps[2 * a + 1][wb] = make_uint4(p_hi[0], p_hi[1], p_hi[2], p_hi[3]);

        auto fetch_v = [&](int ks0) -> uint4 {
            const int gk = k0 + ks0 + kk_v;
            if (gk >= k_end) return make_uint4(0, 0, 0, 0);
            if constexpr (SWA_Q8) return gl_swa_q8_load(Vq + (int64_t) gl_row(gk, base, W) * kvrow, c4_v);
            else if constexpr (PAGED) return ((const uint4 *) (Vg + (int64_t) (pbase + ks0 + kk_v) * kvrow))[c4_v];
            else return ((const uint4 *) (Vg + (int64_t) gl_row(gk, base, W) * kvrow))[c4_v];
        };
        uint4 vv_cur = fetch_v(0);
        uint32_t acc_o[4][4] = {};

#pragma clang loop unroll(disable)
        for (int ks0 = 0; ks0 < BC; ks0 += 16) {
            kvs[kk_v * 16 + c4_v] = SWA_Q8 ? gl_swa_q8_open(vv_cur) : vv_cur;
            __syncthreads();
            if (ks0 + 16 < BC) vv_cur = fetch_v(ks0 + 16);
            const int kp0 = ks0 >> 1;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const uint4 v0 = kvs[(2 * h)     * 16 + a];
                const uint4 v1 = kvs[(2 * h + 1) * 16 + a];
                const uint4 pv = ps[kp0 + h][wb];
                const uint32_t va0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t va1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t pa[4]  = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
                for (int n = 0; n < 4; ++n)
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                        acc_o[n][m] = gl_fa_fma_hi(va1[n], pa[m], gl_fa_fma_lo(va0[n], pa[m], acc_o[n][m]));
            }
            __syncthreads();
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float2 f = __half22float2(__builtin_bit_cast(__half2, acc_o[n][m]));
                O_f[m][2 * n]     += f.x;
                O_f[m][2 * n + 1] += f.y;
            }
        }
    }

    // Fused epilogue: normalize O_f / l_row * sigmoid(gate) -> coalesced uint4 write to ao_h[tk][Hq][HD]
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int gr = r0 + r_base + 4 * m;
        if (gr >= rows_tot) continue;
        const int tk = gr / G, j = gr % G;
        const int64_t h_off = (int64_t) (g * G + j) * HD;
        const uint4 gv = ((const uint4 *) (fg_gate + (int64_t) tk * fg_stride + gate_off + h_off))[a];
        const uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
        const float inv = l_row[m] > 0.0f ? 1.0f / l_row[m] : 0.0f;
        uint32_t oa[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float2 gf = __half22float2(__builtin_bit_cast(__half2, ga[n]));
            const float o0 = (O_f[m][2 * n]     * inv) * (1.0f / (1.0f + __expf(-gf.x)));
            const float o1 = (O_f[m][2 * n + 1] * inv) * (1.0f / (1.0f + __expf(-gf.y)));
            oa[n] = __builtin_bit_cast(uint32_t, __floats2half2_rn(o0, o1));
        }
        ((uint4 *) (ao_h + (int64_t) tk * Hq * HD + h_off))[a] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
    }
}

// ---- split-K attention of decode / forward_n, v2 (G9_GL_ATTN_V2, G = 16 q heads a kv head; 8 on a rank of a four-card split) ----
// One load of a K / V tile serves the G q heads of a block's TB tokens (k_gl_attn: of one token, a column at a time).
//
// verify == decode, bit for bit: what a token computes depends on its own position only.
//  - Chunks and key tiles sit at absolute positions: chunk j of a token is keys [j * CH, (j + 1) * CH), CH = gl_ch2(the token's own
//    key range), a multiple of the BK-key tile, cut to the token's range by masking.
//  - A row (token, head) is worked the same way whatever MR is (MR is only the rows a lane holds): dot products along d in fp16, 32
//    dims at a time into fp32; the tile's exps in one fixed tree; PV along the keys in fp16, a tile at a time into fp32.
//  - A tile that holds none of a token's keys (its neighbours' only) leaves the token's sums as they are: corr 1, weight 0.
//  - Tokens of one block whose CH differ (a verify across a step of gl_ch2) are done in two sweeps, one a CH.
// Which grid row (blockIdx.y) a chunk is in does not matter: k_gl_comb adds the chunks that have keys, in order.
__host__ __device__ __forceinline__ int gl_ch2(int R, int cap) { return ((R + cap - 1) / cap + 63) & ~63; }
__host__ __device__ __forceinline__ int gl_lo(int p, int swa) { return swa > 0 && p >= swa ? p - swa + 1 : 0; }
// rows (tokens) a lane holds in a block of TB tokens of G heads
constexpr int gl_v2_rows(int G, int TB) { return TB * G > 16 ? TB * G / 16 : 1; }
// Safe natural-alignment LDS row loader for MR in {1, 2, 3, 4}: MR == 3 reads 12 bytes at 4-byte alignment
// (coalescing to ds_read_b96 without ext_vector_type(3)'s 16-byte alignment hazard).
template <int MR> struct GlRowV { uint32_t v[MR]; };
template <int MR> static __device__ __forceinline__ GlRowV<MR> gl_v2_load_row(const uint32_t (&src)[MR]) {
    GlRowV<MR> r;
    if constexpr (MR == 1) {
        r.v[0] = src[0];
    } else if constexpr (MR == 2) {
        const uint2 u = *(const uint2 *) src;
        r.v[0] = u.x; r.v[1] = u.y;
    } else if constexpr (MR == 3) {
        r.v[0] = src[0]; r.v[1] = src[1]; r.v[2] = src[2];
    } else if constexpr (MR == 4) {
        const uint4 u = *(const uint4 *) src;
        r.v[0] = u.x; r.v[1] = u.y; r.v[2] = u.z; r.v[3] = u.w;
    } else {
#pragma unroll
        for (int m = 0; m < MR; ++m) r.v[m] = src[m];
    }
    return r;
}
// chunks a token's keys are cut in at most. A window that slides over absolute chunks touches one more, a pass's later columns another
__host__ __device__ __forceinline__ int gl_cap2(int nchmax, int swa) { return swa > 0 ? nchmax - 2 : nchmax; }

// acc + (fp16 low / high half of h) * w
static __device__ __forceinline__ float gl_mix_lo(uint32_t h, float w, float acc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx900__)
    asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(h), "v"(w));
    return acc;
#else
    return acc + __half22float2(__builtin_bit_cast(__half2, h)).x * w;
#endif
}
static __device__ __forceinline__ float gl_mix_hi(uint32_t h, float w, float acc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx900__)
    asm("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(h), "v"(w));
    return acc;
#else
    return acc + __half22float2(__builtin_bit_cast(__half2, h)).y * w;
#endif
}

// block (TB tokens, chunk, kv head), 256 threads: lane (a, h) = (tid % 16, tid / 16) has q head h of each token; in QK it takes
// keys 4a .. 4a + 3 of the tile, in PV dims 8a .. 8a + 7. Writes k_gl_attn's part_ layout. LDS 6 MR + 4 KB.
// A lane holds MR rows. G = 16: head h of the MR = TB tokens. G = 8: h = 8 (token group) + (head): lanes h < 8 have the first MR
// tokens, h >= 8 the next MR (none when TB = 1: they load K and V for the others). A row's arithmetic does not depend on where it sits.
// The block's tokens are the pass's columns t0 .. t1 (at most TB, of one sequence); column t is at position p0 + t. lo0: the first key grid
// row 0 counts its chunks from, base: the ring's wrap, nt: the pass's columns.
template <int G, int TB, bool TREE = false, bool SWA_Q8 = false, bool PAGED = false>
static __device__ __forceinline__ void gl_attn_v2_body(const float * __restrict__ q, const void * __restrict__ K, const void * __restrict__ V,
        float * __restrict__ part, int t0, int t1, int p0, int lo0, int base, int W, int swa, int64_t kvrow, int Hq, int nt, int nch, int cap, float scale, GlTreeArg tr = {},
        const int32_t * __restrict__ ptbl = nullptr) {
    constexpr int BK = 64, MR = gl_v2_rows(G, TB);
    static_assert(G == 16 || G == 8, "G");
    static_assert(G == 16 || TB == 1 || (TB & 1) == 0, "G=8 requires TB == 1 or even TB");
    constexpr int UK = 8, UV = 4;   // iterations of the QK / PV loops unrolled together: 16 / 8 have more loads in flight than 128 VGPRs hold (spills)
    alignas(16) __shared__ uint32_t qs[HD / 2][16][MR];   // q * scale, dims (2i, 2i + 1)
    alignas(16) __shared__ uint32_t ps[BK / 2][16][MR];   // the tile's exps, keys (2i, 2i + 1)
    __shared__ uint4 kv[256];                            // K [32 dims][64 keys], then V [16 keys][128 dims]
    const int tid = threadIdx.x, a = tid & 15, h = tid >> 4;
    const int c = blockIdx.y, kvh = blockIdx.z;
    int min_d = t0, max_d = t1;
    if constexpr (TREE) {
        min_d = max_d = tr.depth_of(t0);
        for (int tk = t0 + 1; tk <= t1; ++tk) {
            const int dd = tr.depth_of(tk);
            min_d = min(min_d, dd);
            max_d = max(max_d, dd);
        }
    }
    const int kb = gl_lo(p0 + min_d, swa), ke = p0 + t1 + 1;   // the keys of all its tokens
    const auto ch_of = [&](int tk) {
        const int d_eff = TREE ? tr.depth_of(tk) : tk;
        return gl_ch2(p0 + tk + 1 - gl_lo(p0 + d_eff, swa), cap);
    };
    int chs[2];
    if constexpr (!TREE) {
        chs[0] = ch_of(t0); chs[1] = ch_of(t1);
    } else {
        int c0 = ch_of(t0), c1 = c0;
        for (int tk = t0 + 1; tk <= t1; ++tk) {
            const int cc = ch_of(tk);
            c0 = min(c0, cc);
            c1 = max(c1, cc);
        }
        chs[0] = c0; chs[1] = c1;
    }
    const int nsw = chs[0] == chs[1] ? 1 : 2;
    int sa[2], sb[2];                                    // the sweeps' keys, from a tile's start
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int s = (lo0 / chs[u] + c) * chs[u];
        sa[u] = max(s, kb & ~(BK - 1));
        sb[u] = min(s + chs[u], ke);
    }
    const int tl = G == 16 ? t0 : t0 + (h >> 3) * MR;       // the lane's first token
    const int64_t row0 = (int64_t) tl * Hq + kvh * G + (G == 16 ? h : h & 7);   // of token t0; the next token's: + Hq
    float2 * pm = (float2 *) (part + (int64_t) nt * Hq * nch * HD);
    if (sa[0] >= sb[0] && (nsw == 1 || sa[1] >= sb[1])) {   // no keys (a graph's grid is made for its largest position)
        if (a == 0)
            for (int m = 0; m <= (G == 16 ? t1 - t0 : min(MR - 1, t1 - tl)); ++m) pm[(row0 + m * Hq) * nch + c] = make_float2(-INFINITY, 0.0f);
        return;
    }
#pragma unroll
    for (int m = 0; m < MR; ++m)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int i4 = tid + 256 * u, hq = i4 >> 5, d2 = 2 * (i4 & 31);
            const int tk = G == 16 ? t0 + m : t0 + (hq >> 3) * MR + m, ro = G == 16 ? i4 : i4 & 255;   // rows of G heads
            const bool on = tk <= t1;
            const float4 v = on ? ((const float4 *) (q + ((int64_t) tk * Hq + kvh * G) * HD))[ro] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qs[d2][hq][m]     = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x * scale, v.y * scale));
            qs[d2 + 1][hq][m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.z * scale, v.w * scale));
        }

    constexpr float LOG2E = 1.4426950408889634f, NONE = -3e30f, ISNONE = -1e29f;
    const __half * Kh = SWA_Q8 ? nullptr : ((const __half *) K + (int64_t) kvh * HD);
    const __half * Vh = SWA_Q8 ? nullptr : ((const __half *) V + (int64_t) kvh * HD);
    const uint8_t * Kq = SWA_Q8 ? ((const uint8_t *) K + (int64_t) kvh * GL_SWA_Q8_ROW_BYTES) : nullptr;
    const uint8_t * Vq = SWA_Q8 ? ((const uint8_t *) V + (int64_t) kvh * GL_SWA_Q8_ROW_BYTES) : nullptr;
    // zeros outside the block's keys: those rows may never have been written (a weight of 0 does not hide a NaN)
    const auto fetch_k = [&](int k0, int d0) -> uint4 {      // key tid / 4 of the tile, dims d0 + 8 (tid % 4) ..
        const int k = k0 + (tid >> 2);
        if (k < kb || k >= ke) return make_uint4(0, 0, 0, 0);
        if constexpr (SWA_Q8) return gl_swa_q8_load(Kq + (int64_t) gl_row(k, base, W) * kvrow, (d0 >> 3) + (tid & 3));
        else if constexpr (PAGED) {
            const int prow = gl_paged_base(ptbl, k0) | (k & GL_KV_PAGE_MASK);
            return *(const uint4 *) (Kh + (int64_t) prow * kvrow + d0 + (tid & 3) * 8);
        } else {
            return *(const uint4 *) (Kh + (int64_t) gl_row(k, base, W) * kvrow + d0 + (tid & 3) * 8);
        }
    };
    const auto fetch_v = [&](int k0) -> uint4 {              // key k0 + tid / 16, dims 8 (tid % 16) ..
        const int k = k0 + (tid >> 4);
        if (k < kb || k >= ke) return make_uint4(0, 0, 0, 0);
        if constexpr (SWA_Q8) return gl_swa_q8_load(Vq + (int64_t) gl_row(k, base, W) * kvrow, a);
        else if constexpr (PAGED) {
            const int prow = gl_paged_base(ptbl, k0) | (k & GL_KV_PAGE_MASK);
            return ((const uint4 *) (Vh + (int64_t) prow * kvrow))[a];
        } else {
            return ((const uint4 *) (Vh + (int64_t) gl_row(k, base, W) * kvrow))[a];
        }
    };
    float O[MR][8], mx[MR], l[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        mx[m] = NONE; l[m] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) O[m][d] = 0.0f;
    }
    g9_lsync();

#pragma clang loop unroll(disable)
    for (int u = 0; u < nsw; ++u) {
        const int ch = chs[u], k1 = sb[u];
        if (sa[u] >= k1) continue;
        uint4 cur = fetch_k(sa[u], 0);   // the next LDS fill, always loaded while the one before it is worked on
#pragma clang loop unroll(disable)
        for (int k0 = sa[u]; k0 < k1; k0 += BK) {
            // ---- s = K q
            float s[MR][4];
#pragma unroll
            for (int m = 0; m < MR; ++m) s[m][0] = s[m][1] = s[m][2] = s[m][3] = 0.0f;
#pragma clang loop unroll(disable)
            for (int d0 = 0; d0 < HD; d0 += 32) {
                {
                    uint16_t * ks = (uint16_t *) kv + (tid & 3) * 8 * BK + (tid >> 2);
                    const uint4 x = SWA_Q8 ? gl_swa_q8_open(cur) : cur;
                    const uint32_t w[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) { ks[2 * i * BK] = (uint16_t) w[i]; ks[(2 * i + 1) * BK] = (uint16_t) (w[i] >> 16); }
                }
                g9_lsync();
                cur = d0 + 32 < HD ? fetch_k(k0, d0 + 32) : fetch_v(k0);
                const uint2 * ks2 = (const uint2 *) kv;
                uint32_t acc[2][MR] = {};
#pragma clang loop unroll(disable)
                for (int i0 = G != 16 && tl > t1 ? 16 : 0; i0 < 16; i0 += UK) {   // a lane without a token: nothing to add
#pragma unroll
                    for (int i = i0; i < i0 + UK; ++i) {
                        const uint2 e = ks2[2 * i * 16 + a], o = ks2[(2 * i + 1) * 16 + a];
                        const GlRowV<MR> qv = gl_v2_load_row<MR>(qs[(d0 >> 1) + i][h]);
#pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            acc[0][m] = gl_fa_fma_hi(o.x, qv.v[m], gl_fa_fma_lo(e.x, qv.v[m], acc[0][m]));
                            acc[1][m] = gl_fa_fma_hi(o.y, qv.v[m], gl_fa_fma_lo(e.y, qv.v[m], acc[1][m]));
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MR; ++m) {
                    s[m][0] = gl_mix_lo(acc[0][m], 1.0f, s[m][0]); s[m][1] = gl_mix_hi(acc[0][m], 1.0f, s[m][1]);
                    s[m][2] = gl_mix_lo(acc[1][m], 1.0f, s[m][2]); s[m][3] = gl_mix_hi(acc[1][m], 1.0f, s[m][3]);
                }
                g9_lsync();
            }
            // ---- online softmax. The tile's exps are relative to its own maximum: fp16 keeps their 11 bits however far the tile is
            // below the chunk's maximum (a long context's tail)
            const bool all = nsw == 1 && t1 - t0 == TB - 1 && k0 >= gl_lo(p0 + max_d, swa) && k0 + BK <= (TREE ? p0 : p0 + t0 + 1);   // nothing to mask
            float wt[MR];
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (!all) {
                    if constexpr (!TREE) {
                        const int p = p0 + tl + m, lo = gl_lo(p, swa);
                        const bool on = tl + m <= t1 && ch_of(tl + m) == ch;
#pragma unroll
                        for (int i = 0; i < 4; ++i) { const int k = k0 + 4 * a + i; if (!on || k < lo || k > p) s[m][i] = NONE; }
                    } else {
                        const int col = tl + m;
                        const bool on = col <= t1 && ch_of(col) == ch;
                        const int p_eff = on ? p0 + tr.depth_of(col) : 0;
                        const int lo = gl_lo(p_eff, swa);
                        const uint16_t msk = on ? tr.mask_of(col) : 0u;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int k = k0 + 4 * a + i;
                            const bool vis = k >= lo && (k < p0 || (k <= p0 + col && ((msk >> (k - p0)) & 1u) != 0));
                            if (!on || !vis) s[m][i] = NONE;
                        }
                    }
                }
                const float mt = gl_max16(fmaxf(fmaxf(s[m][0], s[m][1]), fmaxf(s[m][2], s[m][3])));
                const bool none = mt < ISNONE;
                const float mo = mx[m], mn = fmaxf(mo, mt), m0 = none ? 0.0f : mt;
                const float corr = mo < ISNONE ? 0.0f : exp2f((mo - mn) * LOG2E);
                wt[m] = none ? 0.0f : exp2f((mt - mn) * LOG2E);
                const float e0 = exp2f((s[m][0] - m0) * LOG2E), e1 = exp2f((s[m][1] - m0) * LOG2E);
                const float e2 = exp2f((s[m][2] - m0) * LOG2E), e3 = exp2f((s[m][3] - m0) * LOG2E);
                const float ls = gl_sum16((e0 + e1) + (e2 + e3));
                l[m] = l[m] * corr + ls * wt[m];
                mx[m] = mn;
#pragma unroll
                for (int d = 0; d < 8; ++d) O[m][d] *= corr;
                ps[2 * a][h][m]     = __builtin_bit_cast(uint32_t, __floats2half2_rn(e0, e1));
                ps[2 * a + 1][h][m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e2, e3));
            }
            // ---- o += p V
            uint32_t acc[4][MR] = {};
#pragma clang loop unroll(disable)
            for (int ks0 = 0; ks0 < BK; ks0 += 16) {
                kv[tid] = SWA_Q8 ? gl_swa_q8_open(cur) : cur;
                g9_lsync();
                if (ks0 + 16 < BK) cur = fetch_v(k0 + ks0 + 16);
                else if (k0 + BK < k1) cur = fetch_k(k0 + BK, 0);
#pragma clang loop unroll(disable)
                for (int i0 = G != 16 && tl > t1 ? 8 : 0; i0 < 8; i0 += UV) {
#pragma unroll
                    for (int i = i0; i < i0 + UV; ++i) {
                        const uint4 e = kv[2 * i * 16 + a], o = kv[(2 * i + 1) * 16 + a];
                        const GlRowV<MR> pv = gl_v2_load_row<MR>(ps[(ks0 >> 1) + i][h]);
                        const uint32_t ea[4] = {e.x, e.y, e.z, e.w}, oa[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
                        for (int n = 0; n < 4; ++n)
#pragma unroll
                            for (int m = 0; m < MR; ++m) acc[n][m] = gl_fa_fma_hi(oa[n], pv.v[m], gl_fa_fma_lo(ea[n], pv.v[m], acc[n][m]));
                    }
                }
                g9_lsync();
            }
#pragma unroll
            for (int m = 0; m < MR; ++m)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    O[m][2 * n]     = gl_mix_lo(acc[n][m], wt[m], O[m][2 * n]);
                    O[m][2 * n + 1] = gl_mix_hi(acc[n][m], wt[m], O[m][2 * n + 1]);
                }
        }
    }
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        if (tl + m > t1) continue;
        const int64_t r = (row0 + m * Hq) * nch + c;
        const bool none = mx[m] < ISNONE;
        if (a == 0) pm[r] = make_float2(none ? -INFINITY : mx[m], l[m]);
        if (none) continue;   // no keys of this token: k_gl_comb does not read its part
        float4 * pr = (float4 *) (part + r * HD) + 2 * a;
        pr[0] = make_float4(O[m][0], O[m][1], O[m][2], O[m][3]);
        pr[1] = make_float4(O[m][4], O[m][5], O[m][6], O[m][7]);
    }
}
template <int G, int TB, bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_attn_v2(const float * __restrict__ q, const void * __restrict__ K, const void * __restrict__ V, float * __restrict__ part,
        DInt p0_, DInt base_, int W, int swa, int64_t kvrow, int Hq, int nt, int nch, int cap, float scale,
        const int32_t * __restrict__ ptbl = nullptr) {
    const int p0 = p0_.get(dint_base(g_gl_step.p0)), base = base_.get(dint_base(g_gl_step.sb));
    // grid row 0 has the first chunk of the pass's first token
    const int t0 = blockIdx.x * TB;
    gl_attn_v2_body<G, TB, false, SWA_Q8, PAGED>(q, K, V, part, t0, min(nt, t0 + TB) - 1, p0, gl_lo(p0, swa), base, W, swa, kvrow, Hq, nt, nch, cap, scale, {}, ptbl);
}
template <int G, int TB, bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_attn_v2_tree(const float * __restrict__ q, const void * __restrict__ K, const void * __restrict__ V, float * __restrict__ part,
        DInt p0_, DInt base_, int W, int swa, int64_t kvrow, int Hq, int nt, int nch, int cap, float scale, GlTreeArg tr,
        const int32_t * __restrict__ ptbl = nullptr) {
    const int p0 = p0_.get(dint_base(g_gl_step.p0)), base = base_.get(dint_base(g_gl_step.sb));
    const int t0 = blockIdx.x * TB;
    gl_attn_v2_body<G, TB, true, SWA_Q8, PAGED>(q, K, V, part, t0, min(nt, t0 + TB) - 1, p0, gl_lo(p0, swa), base, W, swa, kvrow, Hq, nt, nch, cap, scale, tr, ptbl);
}
// a pass of several slots: block m.blk[x] has up to TB columns of one slot, which attend to that slot's K and V (kvslot halves or bytes apart, or paged pool) from
// their own positions, over the chunks and in the arithmetic of a decode() there; its grid rows count from its first column's first chunk
template <int G, int TB, bool SWA_Q8 = false, bool PAGED = false>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_attn_batch(const float * __restrict__ q, const void * __restrict__ K, const void * __restrict__ V, float * __restrict__ part,
        GlBatchMeta m, int64_t kvslot, int W, int swa, int64_t kvrow, int Hq, int nt, int nch, int cap, float scale,
        const int32_t * __restrict__ ptbl = nullptr, int ptbl_stride = 0) {
    const int k = m.blk[blockIdx.x], b = k & 255, p = m.pos[b];
    const void * Ks = K;
    const void * Vs = V;
    const int32_t * ptbl_s = nullptr;
    if constexpr (PAGED) {
        ptbl_s = ptbl + (int64_t) m.slot[b] * ptbl_stride;
    } else {
        const int64_t so = (int64_t) m.slot[b] * kvslot;
        Ks = SWA_Q8 ? (const void *) ((const uint8_t *) K + so) : (const void *) ((const __half *) K + so);
        Vs = SWA_Q8 ? (const void *) ((const uint8_t *) V + so) : (const void *) ((const __half *) V + so);
    }
    gl_attn_v2_body<G, TB, false, SWA_Q8, PAGED>(q, Ks, Vs, part, b, k >> 8, p - b, gl_lo(p, swa), swa > 0 ? m.ring[b] : 0, W, swa, kvrow, Hq, nt, nch, cap, scale, {}, ptbl_s);
}

// ---- the global layers' K and V in low-bit rows (G9_GL_KV=q8_0 | rotor4; rows, rotation and fp16 window: kv_rotor.h) ----
// q is rotated as the rows are (k_gl_qk_lb, k_gl_qk_h_lb), the scan runs on rotated values and its sums are rotated back at the end of it.
// A decoded or verified token at p reads keys 0 .. LB_SINK - 1 and the last LB_RECENT (its own included) from the fp16 window, the keys
// between from the low-bit rows. These layers have no RoPE and no sliding window.
constexpr int LB_SINK = 8, LB_RECENT = 64, LB_RING = 96, LB_ROWS = LB_SINK + LB_RING, LB_STAGE = 4;
static_assert(LB_RING >= LB_RECENT + Glimmer::NMAX, "a forward_n of NMAX tokens, rolled back, leaves the window whole");
static_assert(LB_STAGE >= 1 && LB_STAGE <= 4, "gl_unrot8 / gl_rot1: a row's rotation within 64 lanes");
__constant__ KvRotorTab g_gl_rot = kv_rotor_make_tab();

// R x of a row, a dim a lane (d = the lane's; kv_rotor_ref_rotate)
static __device__ __forceinline__ float gl_rot1(float x, int d, int kvh, int seed) {
    const int i = d & 3, j = d >> 2;
    const float o1 = __shfl_xor(x, 1, 64), o2 = __shfl_xor(x, 2, 64), o3 = __shfl_xor(x, 3, 64);
    const auto dim = [&](int k) { const int e = i ^ k; return e == 0 ? x : e == 1 ? o1 : e == 2 ? o2 : o3; };   // of the lane's 4-tuple
    const float * m = g_gl_rot.m[kvr_rotor_of(j, kvh, seed)][i];
    float y = fmaf(m[3], dim(3), fmaf(m[2], dim(2), fmaf(m[1], dim(1), m[0] * dim(0))));
#pragma unroll
    for (int s = 0; s < LB_STAGE; ++s) { const float o = __shfl_xor(y, 4 << s, 64); y = (j >> s) & 1 ? o - y : y + o; }
    return y * kvr_stage_scale(LB_STAGE);
}
// x = R^T x of a row, dims 8a .. 8a + 7 in lane a of 16 (kv_rotor_ref_inv_rotate)
static __device__ __forceinline__ void gl_unrot8(float (& x)[8], int a, int kvh, int seed) {
#pragma unroll
    for (int s = LB_STAGE - 1; s > 0; --s)
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float o = __shfl_xor(x[i], 1 << (s - 1), 64); x[i] = (a >> (s - 1)) & 1 ? o - x[i] : x[i] + o; }
    const float sc = kvr_stage_scale(LB_STAGE);
    float t[2][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { t[0][i] = (x[i] + x[i + 4]) * sc; t[1][i] = (x[i] - x[i + 4]) * sc; }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        float y[4];
        kvr_so4_t(g_gl_rot.m[kvr_rotor_of(2 * a + u, kvh, seed)], t[u], y);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[4 * u + i] = y[i];
    }
}

// dims 8 d8 .. 8 d8 + 7 of a low-bit (or fp16) row as loaded: the codes, their group's header in w; and as fp16
template <KvQuantType TY> static __device__ __forceinline__ uint4 gl_lb_load(const uint8_t * row, int d8) {
    if constexpr (TY == KvQuantType::F16) return ((const uint4 *) row)[d8];
    const uint32_t hdr = ((const uint32_t *) (row + (TY == KvQuantType::Q8_0 ? HD : HD / 2)))[d8 >> 3];
    if constexpr (TY == KvQuantType::Q8_0) { const uint2 u = ((const uint2 *) row)[d8]; return make_uint4(u.x, u.y, 0, hdr); }
    else return make_uint4(((const uint32_t *) row)[d8], 0, 0, hdr);
}
template <KvQuantType TY> static __device__ __forceinline__ uint4 gl_lb_open(uint4 r) {
    if constexpr (TY == KvQuantType::F16) return r;
    const float s = kvr_h2f((uint16_t) r.w), z = kvr_h2f((uint16_t) (r.w >> 16));
    uint32_t h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float c0, c1;
        if constexpr (TY == KvQuantType::Q8_0) {
            const uint32_t w = i < 2 ? r.x : r.y;
            c0 = (float) (int8_t) (w >> (16 * (i & 1))); c1 = (float) (int8_t) (w >> (16 * (i & 1) + 8));
        } else { c0 = (float) ((r.x >> (8 * i)) & 15u); c1 = (float) ((r.x >> (8 * i + 4)) & 15u); }
        h[i] = __builtin_bit_cast(uint32_t, __floats2half2_rn(fmaf(s, c0, z), fmaf(s, c1, z)));
    }
    return make_uint4(h[0], h[1], h[2], h[3]);
}

// a slot's rows of a layer as the kernels take them: low-bit [position][kv heads][row], the fp16 window [LB_ROWS][kv heads][HD]
struct GlLbKv { const uint8_t * k, * v; const __half * kf, * vf; int seed; const int32_t * ptbl; };

// Paged low-bit global KV store (bit-identical to kv_rotor.hip's k_kv_rotor_store<TY, HD>, writing low-bit rows at
// physical row (ptbl[pos >> 6] << 6) | (pos & 63) while keeping the per-slot fp16 sink+recent window unchanged).
template <KvQuantType RT>
static __device__ __forceinline__ void gl_lb_store_row(const float (& x)[4], uint32_t h01, uint32_t h23, int j, uint8_t * out) {
    if constexpr (RT == KvQuantType::F16) {
        ((uint2 *) out)[j] = make_uint2(h01, h23);
    } else {
        float lo = x[0], hi = x[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) { lo = x[i] < lo ? x[i] : lo; hi = x[i] > hi ? x[i] : hi; }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const float l = __shfl_xor(lo, o, 64), h = __shfl_xor(hi, o, 64);
            lo = l < lo ? l : lo; hi = h > hi ? h : hi;
        }
        const KvrQ q = kvr_fit(RT, lo, hi);
        uint32_t * w = (uint32_t *) out;
        if constexpr (RT == KvQuantType::ROTOR4) {
            const uint32_t c = kvr_code4(x[0], q) | (kvr_code4(x[1], q) << 4) | (kvr_code4(x[2], q) << 8) | (kvr_code4(x[3], q) << 12);
            const uint32_t c1 = __shfl_xor(c, 1, 64);
            if (!(j & 1)) w[j >> 1] = c | (c1 << 16);
            if (!(j & 15)) w[HD / 8 + (j >> 4)] = q.hdr;
        } else {
            w[j] = ((uint32_t) kvr_code8(x[0], q) & 255u) | (((uint32_t) kvr_code8(x[1], q) & 255u) << 8) |
                   (((uint32_t) kvr_code8(x[2], q) & 255u) << 16) | ((uint32_t) kvr_code8(x[3], q) << 24);
            if (!(j & 15)) w[HD / 4 + (j >> 4)] = q.hdr;
        }
    }
}

template <KvQuantType TY>
__global__ void __launch_bounds__(256)
k_gl_lb_store_paged(const float * __restrict__ k, const float * __restrict__ v, uint8_t * __restrict__ kq, uint8_t * __restrict__ vq,
                    uint16_t * __restrict__ kf, uint16_t * __restrict__ vf, const int32_t * __restrict__ ptbl,
                    const int * __restrict__ d_pos, int p0, int T, int n_kvh, int seed) {
    constexpr int NT = HD / 4;
    constexpr KvQuantType KTY = kv_rotor_k_type(TY), VTY = kv_rotor_v_type(TY);
    const int64_t gl = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int row = (int) (gl / NT), j = (int) (gl % NT);
    const int kv = row >> 1, t = kv / n_kvh, kvh = kv % n_kvh;
    const bool is_v = (row & 1) != 0;
    if (t >= T) return;
    const int pos = (d_pos ? *d_pos : p0) + t;

    const float4 in = ((const float4 *) ((is_v ? v : k) + (size_t) kv * HD))[j];
    float x[4] = {in.x, in.y, in.z, in.w};
    {
        const float xin[4] = {x[0], x[1], x[2], x[3]};
        kvr_so4(g_gl_rot.m[kvr_rotor_of(j, kvh, seed)], xin, x);
#pragma unroll
        for (int s = 0; s < LB_STAGE; ++s) {
            const bool up = ((j >> s) & 1) != 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float o = __shfl_xor(x[i], 1 << s, 64);
                x[i] = up ? (o - x[i]) : (x[i] + o);
            }
        }
        const float sc = kvr_stage_scale(LB_STAGE);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= sc;
    }
    const uint32_t h01 = (uint32_t) kvr_f2h(x[0]) | ((uint32_t) kvr_f2h(x[1]) << 16);
    const uint32_t h23 = (uint32_t) kvr_f2h(x[2]) | ((uint32_t) kvr_f2h(x[3]) << 16);

    const int phys = (ptbl[pos >> GL_KV_PAGE_SHIFT] << GL_KV_PAGE_SHIFT) | (pos & GL_KV_PAGE_MASK);
    const size_t at = (size_t) phys * (size_t) n_kvh + (size_t) kvh;
    if (is_v) gl_lb_store_row<VTY>(x, h01, h23, j, vq + at * kv_rotor_row_bytes(VTY, HD));
    else      gl_lb_store_row<KTY>(x, h01, h23, j, kq + at * kv_rotor_row_bytes(KTY, HD));
    if (kf && (pos < LB_SINK || T - 1 - t < LB_RING)) {
        const size_t r = (size_t) kvr_win_row(pos, LB_SINK, LB_RING) * (size_t) n_kvh + (size_t) kvh;
        ((uint2 *) ((is_v ? vf : kf) + r * HD))[j] = make_uint2(h01, h23);
    }
}

// Paged low-bit dequant to raw rotated fp32 rows (for lb_window reconstruction after deep rewind).
template <KvQuantType RT>
__global__ void __launch_bounds__(256)
k_gl_lb_dequant_paged(const uint8_t * __restrict__ rq, const int32_t * __restrict__ ptbl,
                      float * __restrict__ out, int t0, int n, int n_kvh) {
    constexpr int NT = HD / 4;
    const int64_t gl = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int row = (int) (gl / NT), j = (int) (gl % NT);
    if (row >= n * n_kvh) return;
    const int t = row / n_kvh, kvh = row % n_kvh;
    const int pos = t0 + t;
    const int phys = (ptbl[pos >> GL_KV_PAGE_SHIFT] << GL_KV_PAGE_SHIFT) | (pos & GL_KV_PAGE_MASK);
    const uint8_t * p = rq + ((size_t) phys * (size_t) n_kvh + (size_t) kvh) * kv_rotor_row_bytes(RT, HD);
    float x[4];
    if constexpr (RT == KvQuantType::F16) {
        const uint2 h = ((const uint2 *) p)[j];
        x[0] = kvr_h2f((uint16_t) h.x); x[1] = kvr_h2f((uint16_t) (h.x >> 16));
        x[2] = kvr_h2f((uint16_t) h.y); x[3] = kvr_h2f((uint16_t) (h.y >> 16));
    } else {
        constexpr bool Q4 = RT == KvQuantType::ROTOR4;
        const uint32_t * w = (const uint32_t *) p;
        const uint32_t hdr = w[(Q4 ? HD / 8 : HD / 4) + (j >> 4)];
        const uint32_t c = Q4 ? (w[j >> 1] >> (16 * (j & 1))) : w[j];
        const float s = kvr_h2f((uint16_t) hdr), z = kvr_h2f((uint16_t) (hdr >> 16));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = fmaf(s, Q4 ? (float) ((c >> (4 * i)) & 15u) : (float) (int8_t) (c >> (8 * i)), z);
    }
    ((float4 *) (out + (size_t) row * HD))[j] = make_float4(x[0], x[1], x[2], x[3]);
}

// gl_qk_body for such a layer, but the rows are not written: q normed and rotated, k normed, both in place (kv_rotor_store_f32 takes k_
// and v_ from there). Knows no position: the same launch in a graph and for decode_batch
__global__ void __launch_bounds__(HD) k_gl_qk_lb(float * __restrict__ q, float * __restrict__ k, const float * __restrict__ qn,
        const float * __restrict__ kn, int Hq, int Hkv, float eps, int seed) {
    __shared__ float sh[HD / 64];
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const bool isq = h < Hq;
    float * x = isq ? q + ((int64_t) tk * Hq + h) * HD + d : k + ((int64_t) tk * Hkv + h - Hq) * HD + d;
    const float v = *x;
    const float r = rsqrtf(gl_block_sum<HD>(v * v, sh) / HD + eps);
    float y = (v * r) * (isq ? qn[d] : kn[d]);
    if (isq) y = gl_rot1(y, d, h / (Hq / Hkv), seed);
    *x = y;
}
// k_gl_qk_h for such a layer: q scaled, rotated fp16 in attn_pf_h's layout, k and v fp32 for kv_rotor_store_f32
__global__ void __launch_bounds__(HD) k_gl_qk_h_lb(const __half * __restrict__ qkvg, int64_t ntot, const float * __restrict__ qn,
        const float * __restrict__ kn, __half * __restrict__ qh_out, float * __restrict__ k, float * __restrict__ v, int nt, int Hq, int Hkv,
        float eps, float attn_scale, int seed) {
    __shared__ float sh[HD / 64];
    const int tk = blockIdx.x, d = threadIdx.x, G = Hq / Hkv;
    const __half * row = qkvg + (int64_t) tk * ntot + d;
    const float qnd = qn[d], knd = kn[d];
    for (int h = 0; h < Hq; ++h) {
        const float x = __half2float(row[(int64_t) h * HD]);
        const float r = rsqrtf(gl_block_sum<HD>(x * x, sh) / HD + eps);
        const int g = h / G, j = h % G;
        qh_out[(((int64_t) g * nt + tk) * G + j) * HD + d] = __float2half(gl_rot1((x * r) * qnd, d, g, seed) * attn_scale);
    }
    for (int hk = 0; hk < Hkv; ++hk) {
        const float x = __half2float(row[(int64_t) (Hq + hk) * HD]);
        const float r = rsqrtf(gl_block_sum<HD>(x * x, sh) / HD + eps);
        const int64_t o = ((int64_t) tk * Hkv + hk) * HD + d;
        k[o] = (x * r) * knd;
        v[o] = __half2float(row[(int64_t) (Hq + Hkv + hk) * HD]);
    }
}

// gl_attn_v2_body on such rows (its blocks, lanes, chunks and arithmetic; read that first). What is different: a chunk's keys are read in
// up to three runs of tiles, the same order for every token: tile 0 of the window (the sinks), the low-bit rows, the window's ring. A tile
// that holds window keys of some of a token's keys and low-bit ones of others is thus read once from each side, masked by the token's own
// position, so what a token computes still does not depend on the block's other tokens (a run without keys of its own changes nothing).
template <KvQuantType TY, int G, int TB, bool TREE = false, bool PAGED = false>
static __device__ __forceinline__ void gl_attn_lb_body(const float * __restrict__ q, const GlLbKv kvp, float * __restrict__ part, int t0, int t1, int p0,
        int Hq, int Hkv, int nt, int nch, int cap, float scale, GlTreeArg tr = {}) {
    constexpr int BK = 64, MR = gl_v2_rows(G, TB);
    static_assert(G == 16 || G == 8, "G");
    static_assert(G == 16 || TB == 1 || (TB & 1) == 0, "G=8 requires TB == 1 or even TB");
    constexpr int UK = 8, UV = 4;
    constexpr KvQuantType KTY = kv_rotor_k_type(TY), VTY = kv_rotor_v_type(TY);
    constexpr int RBK = (int) kv_rotor_row_bytes(KTY, HD), RBV = (int) kv_rotor_row_bytes(VTY, HD);
    alignas(16) __shared__ uint32_t qs[HD / 2][16][MR];
    alignas(16) __shared__ uint32_t ps[BK / 2][16][MR];
    __shared__ uint4 kv[256];
    const int tid = threadIdx.x, a = tid & 15, h = tid >> 4;
    const int c = blockIdx.y, kvh = blockIdx.z;
    const int ke = p0 + t1 + 1;
    const auto ch_of = [&](int tk) { return gl_ch2(p0 + tk + 1, cap); };
    const int chs[2] = {ch_of(t0), ch_of(t1)};
    const int nsw = chs[0] == chs[1] ? 1 : 2;
    const int sa[2] = {c * chs[0], c * chs[1]}, sb[2] = {min(sa[0] + chs[0], ke), min(sa[1] + chs[1], ke)};
    const int tl = G == 16 ? t0 : t0 + (h >> 3) * MR;       // the lane's first token
    const int64_t row0 = (int64_t) tl * Hq + kvh * G + (G == 16 ? h : h & 7);
    float2 * pm = (float2 *) (part + (int64_t) nt * Hq * nch * HD);
    if (sa[0] >= sb[0] && (nsw == 1 || sa[1] >= sb[1])) {
        if (a == 0)
            for (int m = 0; m <= (G == 16 ? t1 - t0 : min(MR - 1, t1 - tl)); ++m) pm[(row0 + m * Hq) * nch + c] = make_float2(-INFINITY, 0.0f);
        return;
    }
#pragma unroll
    for (int m = 0; m < MR; ++m)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int i4 = tid + 256 * u, hq = i4 >> 5, d2 = 2 * (i4 & 31);
            const int tk = G == 16 ? t0 + m : t0 + (hq >> 3) * MR + m, ro = G == 16 ? i4 : i4 & 255;   // rows of G heads
            const bool on = tk <= t1;
            const float4 v = on ? ((const float4 *) (q + ((int64_t) tk * Hq + kvh * G) * HD))[ro] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qs[d2][hq][m]     = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x * scale, v.y * scale));
            qs[d2 + 1][hq][m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.z * scale, v.w * scale));
        }

    constexpr float LOG2E = 1.4426950408889634f, NONE = -3e30f, ISNONE = -1e29f;
    // token tk's low-bit keys are LB_SINK .. recent(tk) - 1; those of the block's tokens: up to r1, their ring rows: from r0
    const auto recent = [&](int tk) {
        const int d_eff = TREE ? tr.depth_of(tk) : tk;
        return max(LB_SINK, p0 + d_eff + 1 - LB_RECENT);
    };
    int r0 = recent(t0), r1 = recent(t1);
    if constexpr (TREE) {
        r1 = r0;
        for (int tk = t0 + 1; tk <= t1; ++tk) {
            const int rr = recent(tk);
            r0 = min(r0, rr);
            r1 = max(r1, rr);
        }
    }
    const int rb = (ke - 1) / LB_RING * LB_RING;
    const int rsk = Hkv * RBK, rsv = Hkv * RBV, ws = Hkv * HD;
    const uint8_t * Kl = kvp.k + kvh * RBK, * Vl = kvp.v + kvh * RBV;        // the kv head's, low-bit (or f16 K)
    const __half * Kw = kvp.kf + kvh * HD, * Vw = kvp.vf + kvh * HD;         // and of the window
    // the runs: 0 tile 0 of the window, 1 the low-bit rows, 2 the ring, 3 none left
    struct Tile { int run, k0; };
    const auto low = [](Tile t) { return t.run == 1; };
    // dims 8 d8 .. of key k in t's rows, as loaded; zeros where the block's tokens have no key there (that row may never have been written)
    const auto fetch_k = [&](Tile t, int d0) -> uint4 {
        const int k = t.k0 + (tid >> 2), d8 = (d0 >> 3) + (tid & 3);
        if (low(t)) {
            if (!(k >= LB_SINK && k < r1)) return make_uint4(0, 0, 0, 0);
            int kr;
            if constexpr (PAGED) kr = gl_paged_base(kvp.ptbl, t.k0) | (k & GL_KV_PAGE_MASK);
            else kr = k;
            return gl_lb_load<KTY>(Kl + (int64_t) kr * rsk, d8);
        }
        if (!((k < LB_SINK || k >= r0) && k < ke)) return make_uint4(0, 0, 0, 0);
        const int w = k < LB_SINK ? k : LB_SINK + gl_row(k, rb, LB_RING);
        return ((const uint4 *) (Kw + (int64_t) w * ws))[d8];
    };
    const auto fetch_v = [&](Tile t, int ks0) -> uint4 {
        const int k = t.k0 + ks0 + (tid >> 4);
        if (low(t)) {
            if (!(k >= LB_SINK && k < r1)) return make_uint4(0, 0, 0, 0);
            int kr;
            if constexpr (PAGED) kr = gl_paged_base(kvp.ptbl, t.k0) | (k & GL_KV_PAGE_MASK);
            else kr = k;
            return gl_lb_load<VTY>(Vl + (int64_t) kr * rsv, a);
        }
        if (!((k < LB_SINK || k >= r0) && k < ke)) return make_uint4(0, 0, 0, 0);
        const int w = k < LB_SINK ? k : LB_SINK + gl_row(k, rb, LB_RING);
        return ((const uint4 *) (Vw + (int64_t) w * ws))[a];
    };
    float O[MR][8], mx[MR], l[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        mx[m] = NONE; l[m] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) O[m][d] = 0.0f;
    }
    g9_lsync();

#pragma clang loop unroll(disable)
    for (int u = 0; u < nsw; ++u) {
        const int ch = chs[u], k1 = sb[u];
        if (sa[u] >= k1) continue;
        const int l1 = r1 > LB_SINK ? min(k1, r1) : 0, w0 = max(max(sa[u], BK), r0 & ~(BK - 1));
        const auto from = [&](int run, int k0) -> Tile {   // that tile, or the first one of the next run that has any
            if (run == 1 && k0 >= l1) { run = 2; k0 = w0; }
            if (run == 2 && k0 >= k1) run = 3;
            return {run, k0};
        };
        Tile t = sa[u] == 0 ? Tile{0, 0} : from(1, sa[u]);
        uint4 cur = fetch_k(t, 0);   // the next LDS fill
#pragma clang loop unroll(disable)
        while (t.run < 3) {
            const Tile nx = t.run == 0 ? from(1, 0) : from(t.run, t.k0 + BK);
            // ---- s = K q
            float s[MR][4];
#pragma unroll
            for (int m = 0; m < MR; ++m) s[m][0] = s[m][1] = s[m][2] = s[m][3] = 0.0f;
#pragma clang loop unroll(disable)
            for (int d0 = 0; d0 < HD; d0 += 32) {
                {
                    uint16_t * ks = (uint16_t *) kv + (tid & 3) * 8 * BK + (tid >> 2);
                    const uint4 x = low(t) ? gl_lb_open<KTY>(cur) : cur;
                    const uint32_t w[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) { ks[2 * i * BK] = (uint16_t) w[i]; ks[(2 * i + 1) * BK] = (uint16_t) (w[i] >> 16); }
                }
                g9_lsync();
                cur = d0 + 32 < HD ? fetch_k(t, d0 + 32) : fetch_v(t, 0);
                const uint2 * ks2 = (const uint2 *) kv;
                uint32_t acc[2][MR] = {};
#pragma clang loop unroll(disable)
                for (int i0 = G != 16 && tl > t1 ? 16 : 0; i0 < 16; i0 += UK) {   // a lane without a token: nothing to add
#pragma unroll
                    for (int i = i0; i < i0 + UK; ++i) {
                        const uint2 e = ks2[2 * i * 16 + a], o = ks2[(2 * i + 1) * 16 + a];
                        const GlRowV<MR> qv = gl_v2_load_row<MR>(qs[(d0 >> 1) + i][h]);
#pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            acc[0][m] = gl_fa_fma_hi(o.x, qv.v[m], gl_fa_fma_lo(e.x, qv.v[m], acc[0][m]));
                            acc[1][m] = gl_fa_fma_hi(o.y, qv.v[m], gl_fa_fma_lo(e.y, qv.v[m], acc[1][m]));
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MR; ++m) {
                    s[m][0] = gl_mix_lo(acc[0][m], 1.0f, s[m][0]); s[m][1] = gl_mix_hi(acc[0][m], 1.0f, s[m][1]);
                    s[m][2] = gl_mix_lo(acc[1][m], 1.0f, s[m][2]); s[m][3] = gl_mix_hi(acc[1][m], 1.0f, s[m][3]);
                }
                g9_lsync();
            }
            // ---- online softmax
            const bool all = nsw == 1 && t1 - t0 == TB - 1 && low(t) && t.k0 >= LB_SINK && t.k0 + BK <= r0;   // nothing to mask
            float wt[MR];
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (!all) {
                    if constexpr (!TREE) {
                        const int p = p0 + tl + m, rc = recent(tl + m);
                        const bool on = tl + m <= t1 && ch_of(tl + m) == ch;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int k = t.k0 + 4 * a + i;
                            const bool lowk = k >= LB_SINK && k < rc;
                            if (!on || k > p || lowk != low(t)) s[m][i] = NONE;
                        }
                    } else {
                        const int col = tl + m;
                        const bool on = col <= t1 && ch_of(col) == ch;
                        const int rc = on ? recent(col) : LB_SINK;
                        const uint16_t msk = on ? tr.mask_of(col) : 0u;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int k = t.k0 + 4 * a + i;
                            const bool lowk = k >= LB_SINK && k < rc;
                            const bool vis = k < p0 || (k <= p0 + col && ((msk >> (k - p0)) & 1u) != 0);
                            if (!on || !vis || lowk != low(t)) s[m][i] = NONE;
                        }
                    }
                }
                const float mt = gl_max16(fmaxf(fmaxf(s[m][0], s[m][1]), fmaxf(s[m][2], s[m][3])));
                const bool none = mt < ISNONE;
                const float mo = mx[m], mn = fmaxf(mo, mt), m0 = none ? 0.0f : mt;
                const float corr = mo < ISNONE ? 0.0f : exp2f((mo - mn) * LOG2E);
                wt[m] = none ? 0.0f : exp2f((mt - mn) * LOG2E);
                const float e0 = exp2f((s[m][0] - m0) * LOG2E), e1 = exp2f((s[m][1] - m0) * LOG2E);
                const float e2 = exp2f((s[m][2] - m0) * LOG2E), e3 = exp2f((s[m][3] - m0) * LOG2E);
                const float ls = gl_sum16((e0 + e1) + (e2 + e3));
                l[m] = l[m] * corr + ls * wt[m];
                mx[m] = mn;
#pragma unroll
                for (int d = 0; d < 8; ++d) O[m][d] *= corr;
                ps[2 * a][h][m]     = __builtin_bit_cast(uint32_t, __floats2half2_rn(e0, e1));
                ps[2 * a + 1][h][m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e2, e3));
            }
            // ---- o += p V
            uint32_t acc[4][MR] = {};
#pragma clang loop unroll(disable)
            for (int ks0 = 0; ks0 < BK; ks0 += 16) {
                kv[tid] = low(t) ? gl_lb_open<VTY>(cur) : cur;
                g9_lsync();
                if (ks0 + 16 < BK) cur = fetch_v(t, ks0 + 16);
                else if (nx.run < 3) cur = fetch_k(nx, 0);
#pragma clang loop unroll(disable)
                for (int i0 = G != 16 && tl > t1 ? 8 : 0; i0 < 8; i0 += UV) {
#pragma unroll
                    for (int i = i0; i < i0 + UV; ++i) {
                        const uint4 e = kv[2 * i * 16 + a], o = kv[(2 * i + 1) * 16 + a];
                        const GlRowV<MR> pv = gl_v2_load_row<MR>(ps[(ks0 >> 1) + i][h]);
                        const uint32_t ea[4] = {e.x, e.y, e.z, e.w}, oa[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
                        for (int n = 0; n < 4; ++n)
#pragma unroll
                            for (int m = 0; m < MR; ++m) acc[n][m] = gl_fa_fma_hi(oa[n], pv.v[m], gl_fa_fma_lo(ea[n], pv.v[m], acc[n][m]));
                    }
                }
                g9_lsync();
            }
#pragma unroll
            for (int m = 0; m < MR; ++m)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    O[m][2 * n]     = gl_mix_lo(acc[n][m], wt[m], O[m][2 * n]);
                    O[m][2 * n + 1] = gl_mix_hi(acc[n][m], wt[m], O[m][2 * n + 1]);
                }
            t = nx;
        }
    }
    // the chunk's sums rotated back here, a token's own: k_gl_comb adds chunks as it does those of fp16 rows
#pragma unroll
    for (int m = 0; m < MR; ++m) gl_unrot8(O[m], a, kvh, kvp.seed);
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        if (tl + m > t1) continue;
        const int64_t r = (row0 + m * Hq) * nch + c;
        const bool none = mx[m] < ISNONE;
        if (a == 0) pm[r] = make_float2(none ? -INFINITY : mx[m], l[m]);
        if (none) continue;
        float4 * pr = (float4 *) (part + r * HD) + 2 * a;
        pr[0] = make_float4(O[m][0], O[m][1], O[m][2], O[m][3]);
        pr[1] = make_float4(O[m][4], O[m][5], O[m][6], O[m][7]);
    }
}
template <KvQuantType TY, int G, int TB, bool PAGED = false>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_attn_lb(const float * __restrict__ q, GlLbKv kv, float * __restrict__ part, DInt p0_, int Hq, int Hkv, int nt, int nch, int cap, float scale) {
    const int p0 = p0_.get(dint_base(g_gl_step.p0)), t0 = blockIdx.x * TB;
    gl_attn_lb_body<TY, G, TB, false, PAGED>(q, kv, part, t0, min(nt, t0 + TB) - 1, p0, Hq, Hkv, nt, nch, cap, scale);
}
template <KvQuantType TY, int G, int TB, bool PAGED = false>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_attn_lb_tree(const float * __restrict__ q, GlLbKv kv, float * __restrict__ part, DInt p0_, int Hq, int Hkv, int nt, int nch, int cap, float scale, GlTreeArg tr) {
    const int p0 = p0_.get(dint_base(g_gl_step.p0)), t0 = blockIdx.x * TB;
    gl_attn_lb_body<TY, G, TB, true, PAGED>(q, kv, part, t0, min(nt, t0 + TB) - 1, p0, Hq, Hkv, nt, nch, cap, scale, tr);
}
// a pass of several slots: k_gl_attn_batch's blocks, each with its own slot's rows (a slot's: kvslot_k/v bytes, its window's: wslot halves further)
template <KvQuantType TY, int G, int TB, bool PAGED = false>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_attn_lb_batch(const float * __restrict__ q, GlLbKv kv, float * __restrict__ part, GlBatchMeta m, int64_t kvslot_k, int64_t kvslot_v, int64_t wslot,
        int Hq, int Hkv, int nt, int nch, int cap, float scale, int ptbl_stride = 0) {
    const int k = m.blk[blockIdx.x], b = k & 255;
    const int64_t s = m.slot[b];
    const GlLbKv own = PAGED
        ? GlLbKv{kv.k, kv.v, kv.kf + s * wslot, kv.vf + s * wslot, kv.seed, kv.ptbl + s * ptbl_stride}
        : GlLbKv{kv.k + s * kvslot_k, kv.v + s * kvslot_v, kv.kf + s * wslot, kv.vf + s * wslot, kv.seed, nullptr};
    gl_attn_lb_body<TY, G, TB, false, PAGED>(q, own, part, b, k >> 8, m.pos[b] - b, Hq, Hkv, nt, nch, cap, scale);
}

// k_gl_flash_attn on such rows (G = 16 or 8). All of the chunk's own keys (Kc, Vc: its rows rotated, fp16) and the LB_RECENT before it are read as
// fp16, so its tokens see at least as many fp16 keys as decoded ones. Runs before the chunk goes to the cache: the ring still ends at p0
template <KvQuantType TY, int G, bool PAGED = false>
__global__ void __launch_bounds__(256)
#ifdef __HIP_DEVICE_COMPILE__
__attribute__((amdgpu_waves_per_eu(2)))
#endif
k_gl_flash_attn_lb(const __half * __restrict__ Q, GlLbKv kvp, const __half * __restrict__ Kc, const __half * __restrict__ Vc,
        const __half * __restrict__ fg_gate, int64_t fg_stride, int64_t gate_off, __half * __restrict__ ao_h, int nt, int p0, int Hq, int Hkv) {
    static_assert(G == 16 || G == 8, "G");
    constexpr int BR = 64, BC = 64;
    constexpr KvQuantType KTY = kv_rotor_k_type(TY), VTY = kv_rotor_v_type(TY);
    constexpr int RBK = (int) kv_rotor_row_bytes(KTY, HD), RBV = (int) kv_rotor_row_bytes(VTY, HD);
    __shared__ uint4 qs[HD / 2][16];
    __shared__ uint4 ps[BC / 2][16];
    __shared__ uint4 kvs[256];

    const int tid = threadIdx.x, wv = tid >> 6, lane = tid & 63, a = lane & 15, b = lane >> 4, wb = wv * 4 + b;
    const int bx = (int) gridDim.x - 1 - (int) blockIdx.x;
    const int r0 = bx * BR, g = blockIdx.y, rows_tot = G * nt;
    const __half * Qg = Q + (int64_t) g * rows_tot * HD;
    {
        uint32_t * qs_u32 = (uint32_t *) qs;
        const int r_ld = tid >> 4, c4 = tid & 15, b_q = r_ld & 3, m_q = r_ld >> 2;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int gr = r0 + u * 16 + r_ld;
            const uint4 qv = gr < rows_tot ? ((const uint4 *) (Qg + (int64_t) gr * HD))[c4] : make_uint4(0, 0, 0, 0);
            const int dst_wb = u * 4 + b_q;
            qs_u32[((4 * c4 + 0) * 16 + dst_wb) * 4 + m_q] = qv.x;
            qs_u32[((4 * c4 + 1) * 16 + dst_wb) * 4 + m_q] = qv.y;
            qs_u32[((4 * c4 + 2) * 16 + dst_wb) * 4 + m_q] = qv.z;
            qs_u32[((4 * c4 + 3) * 16 + dst_wb) * 4 + m_q] = qv.w;
        }
    }
    __syncthreads();

    const int r_base = wv * 16 + b;
    const int pos_wv = p0 + __builtin_amdgcn_readfirstlane(min(nt - 1, (r0 + wv * 16) / G));   // the wave's token (its 16 rows)
    // G = 8: its first one; rows b + 4 m, m >= 2, are the next one's
    const int pos_we = G == 16 ? pos_wv : p0 + __builtin_amdgcn_readfirstlane(min(nt - 1, (r0 + wv * 16 + 15) / G));
    const int k_end = p0 + min(nt - 1, (r0 + BR - 1) / G) + 1;
    // key k: the sinks and the last LB_RECENT before the chunk in the window, low-bit ones between, then the chunk's own
    const int rc = p0 - LB_RECENT, rb = p0 > 0 ? (p0 - 1) / LB_RING * LB_RING : 0, rsk = Hkv * RBK, rsv = Hkv * RBV, ws = Hkv * HD;
    const auto is_f16 = [&](int k) { return k < LB_SINK || k >= rc; };
    const auto fetch_k_row = [&](bool low, int pbase, int k, int d8) -> uint4 {
        if (k >= k_end) return make_uint4(0, 0, 0, 0);
        if (low || !is_f16(k)) {
            const int kr = PAGED ? (pbase | (k & GL_KV_PAGE_MASK)) : k;
            return gl_lb_load<KTY>(kvp.k + (int64_t) kr * rsk + g * RBK, d8);
        }
        const __half * r = k >= p0 ? Kc + (int64_t) (k - p0) * ws : kvp.kf + (int64_t) (k < LB_SINK ? k : LB_SINK + gl_row(k, rb, LB_RING)) * ws;
        return ((const uint4 *) (r + g * HD))[d8];
    };
    const auto fetch_v_row = [&](bool low, int pbase, int k, int d8) -> uint4 {
        if (k >= k_end) return make_uint4(0, 0, 0, 0);
        if (low || !is_f16(k)) {
            const int kr = PAGED ? (pbase | (k & GL_KV_PAGE_MASK)) : k;
            return gl_lb_load<VTY>(kvp.v + (int64_t) kr * rsv + g * RBV, d8);
        }
        const __half * r = k >= p0 ? Vc + (int64_t) (k - p0) * ws : kvp.vf + (int64_t) (k < LB_SINK ? k : LB_SINK + gl_row(k, rb, LB_RING)) * ws;
        return ((const uint4 *) (r + g * HD))[d8];
    };
    const auto open_k = [&](bool low, uint4 x, int k) { return low || (!is_f16(k) && k < k_end) ? gl_lb_open<KTY>(x) : x; };
    const auto open_v = [&](bool low, uint4 x, int k) { return low || (!is_f16(k) && k < k_end) ? gl_lb_open<VTY>(x) : x; };

    float O_f[4][8];
    float m_row[4], l_row[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        m_row[m] = -3e30f;
        l_row[m] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) O_f[m][d] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    const int kk_k = tid >> 2, c4_k = tid & 3;
    const int kk_v = tid >> 4, c4_v = tid & 15;

    for (int k0 = 0; k0 < k_end; k0 += BC) {
        const bool low = k0 >= LB_SINK && k0 + BC <= rc;   // the whole tile
        int pbase = 0;
        if constexpr (PAGED) pbase = gl_paged_base(kvp.ptbl, k0);
        uint32_t acc_s[2][4] = {};

        const auto fetch_k = [&](int d0) { return fetch_k_row(low, pbase, k0 + kk_k, (d0 >> 3) + c4_k); };
        uint4 kv_cur = fetch_k(0);
#pragma clang loop unroll(disable)
        for (int d0 = 0; d0 < HD; d0 += 32) {
            {
                uint16_t * ksh = (uint16_t *) kvs + c4_k * 8 * 64 + kk_k;
                const uint4 x = open_k(low, kv_cur, k0 + kk_k);
                const uint32_t w[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) { ksh[2 * i * 64] = (uint16_t) w[i]; ksh[(2 * i + 1) * 64] = (uint16_t) (w[i] >> 16); }
            }
            __syncthreads();
            if (d0 + 32 < HD) kv_cur = fetch_k(d0 + 32);
            const uint2 * ks2 = (const uint2 *) kvs;
            const int dp0 = d0 >> 1;
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                const uint2 k0p = ks2[(2 * h)     * 16 + a];
                const uint2 k1p = ks2[(2 * h + 1) * 16 + a];
                const uint4 qv  = qs[dp0 + h][wb];
                const uint32_t qa[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc_s[0][m] = gl_fa_fma_hi(k1p.x, qa[m], gl_fa_fma_lo(k0p.x, qa[m], acc_s[0][m]));
                    acc_s[1][m] = gl_fa_fma_hi(k1p.y, qa[m], gl_fa_fma_lo(k0p.y, qa[m], acc_s[1][m]));
                }
            }
            __syncthreads();
        }

        const int kc0 = k0 + 4 * a;
        const bool full_valid = k0 + BC <= pos_wv + 1;
        uint32_t p_lo[4], p_hi[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float2 s01 = __half22float2(__builtin_bit_cast(__half2, acc_s[0][m]));
            const float2 s23 = __half22float2(__builtin_bit_cast(__half2, acc_s[1][m]));
            float s0 = s01.x, s1 = s01.y, s2 = s23.x, s3 = s23.y;
            if (!full_valid) {
                const int hi = G == 16 || m < 2 ? pos_wv : pos_we;
                if (kc0     > hi) s0 = -3e30f;
                if (kc0 + 1 > hi) s1 = -3e30f;
                if (kc0 + 2 > hi) s2 = -3e30f;
                if (kc0 + 3 > hi) s3 = -3e30f;
            }
            float mt = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 16));
            const float mo = m_row[m];
            const float mn = fmaxf(mo, mt);
            const float corr = (mo < -1e29f || mn < -1e29f) ? 0.0f : exp2f((mo - mn) * LOG2E);
            const float e0 = s0 > -1e29f ? exp2f((s0 - mn) * LOG2E) : 0.0f;
            const float e1 = s1 > -1e29f ? exp2f((s1 - mn) * LOG2E) : 0.0f;
            const float e2 = s2 > -1e29f ? exp2f((s2 - mn) * LOG2E) : 0.0f;
            const float e3 = s3 > -1e29f ? exp2f((s3 - mn) * LOG2E) : 0.0f;
            float ls = (e0 + e1) + (e2 + e3);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 16);
            l_row[m] = l_row[m] * corr + ls;
            m_row[m] = mn;
#pragma unroll
            for (int d = 0; d < 8; ++d) O_f[m][d] *= corr;
            p_lo[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e0, e1));
            p_hi[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e2, e3));
        }
        ps[2 * a][wb]     = make_uint4(p_lo[0], p_lo[1], p_lo[2], p_lo[3]);
        ps[2 * a + 1][wb] = make_uint4(p_hi[0], p_hi[1], p_hi[2], p_hi[3]);

        const auto fetch_v = [&](int ks0) { return fetch_v_row(low, pbase, k0 + ks0 + kk_v, c4_v); };
        uint4 vv_cur = fetch_v(0);
        uint32_t acc_o[4][4] = {};

#pragma clang loop unroll(disable)
        for (int ks0 = 0; ks0 < BC; ks0 += 16) {
            kvs[kk_v * 16 + c4_v] = open_v(low, vv_cur, k0 + ks0 + kk_v);
            __syncthreads();
            if (ks0 + 16 < BC) vv_cur = fetch_v(ks0 + 16);
            const int kp0 = ks0 >> 1;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const uint4 v0 = kvs[(2 * h)     * 16 + a];
                const uint4 v1 = kvs[(2 * h + 1) * 16 + a];
                const uint4 pv = ps[kp0 + h][wb];
                const uint32_t va0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t va1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t pa[4]  = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
                for (int n = 0; n < 4; ++n)
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                        acc_o[n][m] = gl_fa_fma_hi(va1[n], pa[m], gl_fa_fma_lo(va0[n], pa[m], acc_o[n][m]));
            }
            __syncthreads();
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float2 f = __half22float2(__builtin_bit_cast(__half2, acc_o[n][m]));
                O_f[m][2 * n]     += f.x;
                O_f[m][2 * n + 1] += f.y;
            }
        }
    }

    // normalised, rotated back, times sigmoid(gate)
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float inv = l_row[m] > 0.0f ? 1.0f / l_row[m] : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) O_f[m][d] *= inv;
        gl_unrot8(O_f[m], a, g, kvp.seed);
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int gr = r0 + r_base + 4 * m;
        if (gr >= rows_tot) continue;
        const int tk = gr / G, j = gr % G;
        const int64_t h_off = (int64_t) (g * G + j) * HD;
        const uint4 gv = ((const uint4 *) (fg_gate + (int64_t) tk * fg_stride + gate_off + h_off))[a];
        const uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t oa[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float2 gf = __half22float2(__builtin_bit_cast(__half2, ga[n]));
            oa[n] = __builtin_bit_cast(uint32_t, __floats2half2_rn(O_f[m][2 * n]     * (1.0f / (1.0f + __expf(-gf.x))),
                                                                   O_f[m][2 * n + 1] * (1.0f / (1.0f + __expf(-gf.y)))));
        }
        ((uint4 *) (ao_h + (int64_t) tk * Hq * HD + h_off))[a] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
    }
}

__global__ void k_gl_pos(int * p, int v) { *p = v; }   // the position kv_rotor_store_f32 reads in a graph

// ---- prefill attention (K-tiled online softmax + rocBLAS fp16/fp32) ----
__global__ void k_gl_q2h_scale(const float * __restrict__ q, __half * __restrict__ qh, int t0, int rows, int G, int g, int Hq, float scale) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = t0 + r / G, j = r % G;
    qh[i] = __float2half(q[((int64_t) tk * Hq + g * G + j) * HD + d] * scale);
}

__global__ void k_gl_ml_init(float2 * __restrict__ ml, int rows) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < rows) ml[i] = make_float2(-INFINITY, 0.0f);
}

// single-pass register-held online softmax for a key tile [k0, k0 + nk), nk <= 2048 (8 elements/thread).
// F16S: S is fp16 (fp16 rocBLAS compute); SINGLE: only 1 tile covers all keys (no ml / tile_w traffic).
template <bool F16S, bool SINGLE>
__global__ void __launch_bounds__(256) k_gl_softmax_tile(const void * __restrict__ Sv, __half * __restrict__ P,
        float2 * __restrict__ ml, float2 * __restrict__ tile_w, int nk, int k0, int p0, int r_lo, int G, int swa) {
    __shared__ float red[4];
    const int r = blockIdx.x, t = threadIdx.x;
    const int r_abs = r_lo + r, tk = r_abs / G, p = p0 + tk;
    const int lo = swa > 0 ? max(0, p - swa + 1) : 0;
    const int a = max(0, lo - k0), b = min(nk, p - k0 + 1);
    __half * pr = P + (int64_t) r * nk;
    if (a >= b) {
        for (int k = t; k < nk; k += 256) pr[k] = __float2half(0.0f);
        if constexpr (!SINGLE) if (t == 0) tile_w[r] = make_float2(1.0f, 0.0f);
        return;
    }
    const __half * sh = F16S ? (const __half *) Sv + (int64_t) r * nk : nullptr;
    const float * sf = F16S ? nullptr : (const float *) Sv + (int64_t) r * nk;
    float sv[8];
    float mt = -INFINITY;
    int nj = 0;
    for (int k = t; k < nk; k += 256, ++nj) {
        const float x = (k >= a && k < b) ? (F16S ? __half2float(sh[k]) : sf[k]) : -INFINITY;
        sv[nj] = x;
        mt = fmaxf(mt, x);
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 64));
    if ((t & 63) == 0) red[t >> 6] = mt;
    __syncthreads();
    mt = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();

    float mo = -INFINITY, lo_v = 0.0f, mn = mt;
    if constexpr (!SINGLE) {
        const float2 prev = ml[r_abs];
        mo = prev.x; lo_v = prev.y;
        mn = fmaxf(mo, mt);
    }
    float ev[8];
    float sum = 0.0f;
    for (int j = 0, k = t; j < nj; ++j, k += 256) {
        const float e = (k >= a && k < b) ? expf(sv[j] - mn) : 0.0f;
        ev[j] = e;
        sum += e;
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
    if ((t & 63) == 0) red[t >> 6] = sum;
    __syncthreads();
    const float sum_tile = red[0] + red[1] + red[2] + red[3];
    const float inv = sum_tile > 0.0f ? 1.0f / sum_tile : 0.0f;
    for (int j = 0, k = t; j < nj; ++j, k += 256) pr[k] = __float2half(ev[j] * inv);
    if constexpr (!SINGLE) {
        if (t == 0) {
            const float corr = (mo == -INFINITY) ? 0.0f : expf(mo - mn);
            const float l_old_s = lo_v * corr;
            const float l_new = l_old_s + sum_tile;
            const float alpha = l_new > 0.0f ? l_old_s / l_new : 0.0f;
            const float beta  = l_new > 0.0f ? sum_tile / l_new : 0.0f;
            ml[r_abs] = make_float2(mn, l_new);
            tile_w[r] = make_float2(alpha, beta);
        }
    }
}

template <bool F16O>
__global__ void __launch_bounds__(HD) k_gl_acc_tile(const void * __restrict__ Ov, const float2 * __restrict__ tile_w,
        float * __restrict__ ao_acc, int r_lo) {
    const int r = blockIdx.x, d = threadIdx.x, r_abs = r_lo + r;
    const float2 ab = tile_w[r];
    const float ot = F16O ? __half2float(((const __half *) Ov)[(int64_t) r * HD + d])
                          : ((const float *) Ov)[(int64_t) r * HD + d];
    float * dst = ao_acc + (int64_t) r_abs * HD + d;
    if (ab.x == 0.0f) *dst = ab.y * ot;
    else *dst = (*dst) * ab.x + ab.y * ot;
}

template <bool F16O>
__global__ void k_gl_gate(const void * __restrict__ Ov, const float * __restrict__ gate, float * __restrict__ ao,
        int rows, int G, int g, int Hq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = r / G, j = r % G;
    const int64_t o = ((int64_t) tk * Hq + g * G + j) * HD + d;
    const float ov = F16O ? __half2float(((const __half *) Ov)[i]) : ((const float *) Ov)[i];
    ao[o] = ov * (1.0f / (1.0f + expf(-gate[o])));
}

// fused fp16 prefill gate: reads gate from concatenated fp16 qkvg (stride fg_stride, offset gate_off), writes fp16 ao_h
template <bool F16O>
__global__ void k_gl_gate_h(const void * __restrict__ Ov, const __half * __restrict__ fg, int64_t fg_stride, int64_t gate_off,
        __half * __restrict__ ao_h, int rows, int G, int g, int Hq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = r / G, j = r % G;
    const int64_t h_off = (int64_t) (g * G + j) * HD + d;
    const float gv = __half2float(fg[(int64_t) tk * fg_stride + gate_off + h_off]);
    const float ov = F16O ? __half2float(((const __half *) Ov)[i]) : ((const float *) Ov)[i];
    ao_h[(int64_t) tk * Hq * HD + h_off] = __float2half(ov * (1.0f / (1.0f + expf(-gv))));
}

// fused prefill fp16 SwiGLU + 64x64 transpose: reads [nt][2*F], writes transposed [F][nt] directly (skips k_h_trans for ffndn)
__global__ void __launch_bounds__(256) k_gl_silu_mul_ht(const __half * __restrict__ gu, __half * __restrict__ yt, int nt, int F) {
    __shared__ uint16_t tile[64][65];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int f0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    const int f_in = f0 + tx * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = ty + u * 16;
        const int tk = t0 + r;
        if (tk < nt && f_in < F) {
            const uint2 gv = *(const uint2 *) (gu + (int64_t) tk * 2 * F + f_in);
            const uint2 uv = *(const uint2 *) (gu + (int64_t) tk * 2 * F + F + f_in);
            const float2 gf0 = __half22float2(__builtin_bit_cast(__half2, gv.x));
            const float2 uf0 = __half22float2(__builtin_bit_cast(__half2, uv.x));
            const float2 gf1 = __half22float2(__builtin_bit_cast(__half2, gv.y));
            const float2 uf1 = __half22float2(__builtin_bit_cast(__half2, uv.y));
            const uint32_t o0 = __builtin_bit_cast(uint32_t, __floats2half2_rn((gf0.x / (1.0f + __expf(-gf0.x))) * uf0.x,
                                                                               (gf0.y / (1.0f + __expf(-gf0.y))) * uf0.y));
            const uint32_t o1 = __builtin_bit_cast(uint32_t, __floats2half2_rn((gf1.x / (1.0f + __expf(-gf1.x))) * uf1.x,
                                                                               (gf1.y / (1.0f + __expf(-gf1.y))) * uf1.y));
            tile[r][tx * 4]     = (uint16_t) (o0 & 0xFFFFu);
            tile[r][tx * 4 + 1] = (uint16_t) (o0 >> 16);
            tile[r][tx * 4 + 2] = (uint16_t) (o1 & 0xFFFFu);
            tile[r][tx * 4 + 3] = (uint16_t) (o1 >> 16);
        }
    }
    __syncthreads();
    const int t_out = t0 + tx * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = ty + u * 16;
        const int gf = f0 + c;
        if (gf < F && t_out < nt) {
            const uint32_t w0 = (uint32_t) tile[tx * 4][c]     | ((uint32_t) tile[tx * 4 + 1][c] << 16);
            const uint32_t w1 = (uint32_t) tile[tx * 4 + 2][c] | ((uint32_t) tile[tx * 4 + 3][c] << 16);
            *(uint2 *) (yt + (int64_t) gf * nt + t_out) = make_uint2(w0, w1);
        }
    }
}

// fused prefill fp16 SwiGLU: vectorized 8 halfs/thread (uint4) + hardware __expf; fallback for F % 8 != 0
__global__ void __launch_bounds__(256) k_gl_silu_mul_h8(const __half * __restrict__ gu, __half * __restrict__ y, int F) {
    const int j8 = blockIdx.x * 256 + threadIdx.x, F8 = F >> 3;
    if (j8 >= F8) return;
    const int tk = blockIdx.y;
    const uint4 gv = ((const uint4 *) (gu + (int64_t) tk * 2 * F))[j8];
    const uint4 uv = ((const uint4 *) (gu + (int64_t) tk * 2 * F + F))[j8];
    const uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
    const uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
    uint32_t oa[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 gf = __half22float2(__builtin_bit_cast(__half2, ga[k]));
        const float2 uf = __half22float2(__builtin_bit_cast(__half2, ua[k]));
        const float o0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        const float o1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        oa[k] = __builtin_bit_cast(uint32_t, __floats2half2_rn(o0, o1));
    }
    ((uint4 *) (y + (int64_t) tk * F))[j8] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
}
__global__ void __launch_bounds__(256) k_gl_silu_mul_h(const __half * __restrict__ gu, __half * __restrict__ y, int F) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= F) return;
    const int tk = blockIdx.y;
    const float g = __half2float(gu[(int64_t) tk * 2 * F + j]);
    const float u = __half2float(gu[(int64_t) tk * 2 * F + F + j]);
    y[(int64_t) tk * F + j] = __float2half((g / (1.0f + expf(-g))) * u);
}

// separate-buffer fp16 SwiGLU for G9_GL_GEMM_NOFUSE=1: reads g[nt][F], u[nt][F], writes y[nt][F] (y may alias u).
__global__ void __launch_bounds__(256) k_gl_silu_mul_h8_sep(const __half * __restrict__ g, const __half * u, __half * y, int F) {
    const int j8 = blockIdx.x * 256 + threadIdx.x, F8 = F >> 3;
    if (j8 >= F8) return;
    const int tk = blockIdx.y;
    const uint4 gv = ((const uint4 *) (g + (int64_t) tk * F))[j8];
    const uint4 uv = ((const uint4 *) (u + (int64_t) tk * F))[j8];
    const uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
    const uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
    uint32_t oa[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 gf = __half22float2(__builtin_bit_cast(__half2, ga[k]));
        const float2 uf = __half22float2(__builtin_bit_cast(__half2, ua[k]));
        const float o0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        const float o1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        oa[k] = __builtin_bit_cast(uint32_t, __floats2half2_rn(o0, o1));
    }
    ((uint4 *) (y + (int64_t) tk * F))[j8] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
}
__global__ void __launch_bounds__(256) k_gl_silu_mul_h_sep(const __half * __restrict__ g, const __half * u, __half * y, int F) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= F) return;
    const int tk = blockIdx.y;
    const float gv = __half2float(g[(int64_t) tk * F + j]);
    const float uv = __half2float(u[(int64_t) tk * F + j]);
    y[(int64_t) tk * F + j] = __float2half((gv / (1.0f + expf(-gv))) * uv);
}

// vectorized float4 SwiGLU straight into k_gl_w4's activation records (F16: half2 records for k_gl_w4_f16)
template <bool GLU, bool F16>
__global__ void __launch_bounds__(256) k_gl_silu_w4y(const float * __restrict__ g, const float * __restrict__ u,
        uint32_t * __restrict__ ylg, int F, int nt, int ntl) {
    const int j4 = blockIdx.x * 256 + threadIdx.x, F4 = F >> 2;
    if (j4 >= F4) return;
    const int tk = blockIdx.y;
    const float4 gv = ((const float4 *) (g + (int64_t) tk * F))[j4];
    const float4 uv = ((const float4 *) (u + (int64_t) tk * F))[j4];
    auto act = [](float gg, float uu) {
        if constexpr (GLU) return uu * (gg / (1.0f + __expf(-gg)));
        else return (gg / (1.0f + expf(-gg))) * uu;
    };
    const float4 v = make_float4(act(gv.x, uv.x), act(gv.y, uv.y), act(gv.z, uv.z), act(gv.w, uv.w));
    if constexpr (F16) glw4::store_f4_h(v, ylg, j4 >> 3, tk, ntl, nt, j4 & 7);
    else               glw4::store_f4(v, ylg, j4 >> 3, tk, ntl, nt, j4 & 7);
}

__global__ void k_gl_silu_mul(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}
// the fused GLU's epilogue (mv_row.inc GATE: a *= g / (1 + __expf(-g))): forward_n's separate gate / up, when decode fuses them
__global__ void k_gl_silu_mul_glu(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); y[i] = a; }
}

// the two above with the q8_1 of the product as the output instead (n % 32 == 0; blocks of 256: whole 32-groups)
template <bool GLU>
__global__ void k_gl_silu_q8(const float * __restrict__ g, const float * __restrict__ u, gl_q8_1 * __restrict__ yq, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a;
    if (GLU) { a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); }
    else a = (g[i] / (1.0f + expf(-g[i]))) * u[i];
    gl_q8_store(a, i, yq);
}

// logits * logit_scale, then cap * tanh(. / cap) (ggml_scale, ggml_scale, ggml_tanh, ggml_scale)
__global__ void k_gl_softcap(float * __restrict__ x, int64_t n, float ls, float cap) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * ls;
    if (cap > 0.0f) { v = v * (1.0f / cap); v = tanhf(v); v = v * cap; }
    x[i] = v;
}

// the largest value of each row (lowest id among equal ones); v_off added to id; optional out_val for cross-rank merge
__global__ void __launch_bounds__(1024) k_gl_argmax(const float * __restrict__ x, int64_t V, int v_off, int * __restrict__ out,
        float * __restrict__ out_val) {
    __shared__ float bv[16];
    __shared__ int bi[16];
    const float * r = x + (int64_t) blockIdx.x * V;
    float m = -INFINITY;
    int id = INT_MAX;
    for (int64_t i = threadIdx.x; i < V; i += 1024) { const float v = r[i]; if (v > m) { m = v; id = (int) i; } }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float m2 = __shfl_xor(m, o, 64);
        const int i2 = __shfl_xor(id, o, 64);
        if (m2 > m || (m2 == m && i2 < id)) { m = m2; id = i2; }
    }
    if ((threadIdx.x & 63) == 0) { bv[threadIdx.x / 64] = m; bi[threadIdx.x / 64] = id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 16; ++w) if (bv[w] > m || (bv[w] == m && bi[w] < id)) { m = bv[w]; id = bi[w]; }
        out[blockIdx.x] = id + v_off;
        if (out_val) out_val[blockIdx.x] = m;
    }
}

// batched two-pass GPU top-K (K <= 64, ties: lower id, NaN ignored): grid (nb, nrows), 1024 threads x P values
template <int P>
__global__ void __launch_bounds__(1024) k_gl_topk(const float * __restrict__ x, const int * __restrict__ xi,
        int64_t xstride, int n, int v_off, int K, float * __restrict__ ov, int * __restrict__ oi, int64_t ostride) {
    __shared__ float rv[16]; __shared__ int ri[16]; __shared__ int win;
    const int t = threadIdx.x, row = blockIdx.y, base = blockIdx.x * 1024 * P;
    const float * xr = x + (int64_t) row * xstride;
    const int * xir = xi ? xi + (int64_t) row * xstride : nullptr;
    float * ovr = ov + (int64_t) row * ostride + (int64_t) blockIdx.x * K;
    int * oir = oi + (int64_t) row * ostride + (int64_t) blockIdx.x * K;
    float v[P]; int id[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = base + p * 1024 + t;
        const float xv = i < n ? xr[i] : -INFINITY;
        v[p] = (xv == xv) ? xv : -INFINITY;
        id[p] = i < n ? (xir ? xir[i] : (i + v_off)) : 0x7fffffff;
    }
    for (int k = 0; k < K; ++k) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int p = 1; p < P; ++p) if (v[p] > bv || (v[p] == bv && id[p] < bi)) { bv = v[p]; bi = id[p]; }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        if ((t & 63) == 0) { rv[t >> 6] = bv; ri[t >> 6] = bi; }
        __syncthreads();
        if (t < 64) {
            bv = t < 16 ? rv[t] : -INFINITY; bi = t < 16 ? ri[t] : 0x7fffffff;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
                if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
            }
            if (t == 0) { ovr[k] = bv; oir[k] = bi; win = bi; }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < P; ++p) if (id[p] == win) v[p] = -INFINITY;
        __syncthreads();
    }
}

// a tap: nt rows of E floats into column block j of rows of nj blocks (hipMemcpy2DAsync's work, as a launch a graph can hold)
__global__ void __launch_bounds__(256) k_gl_tap(const float4 * __restrict__ x, float4 * __restrict__ d, int E4, int nj) {
    const int tk = blockIdx.y;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < E4; i += gridDim.x * 256) d[(int64_t) tk * nj * E4 + i] = x[(int64_t) tk * E4 + i];
}

// KV cache / low-bit fp16 window compaction for commit_tree: executes ascending row moves across up to MAX_L layers
// in one launch (blockIdx.x = layer, blockIdx.y = 0 K / 1 V). Row sizes are multiples of 8 bytes (f16, q8_0, rotor4).
struct GlCompactPtrs {
    static constexpr int MAX_L = 80;
    uint8_t * ptr[MAX_L];
};
__global__ void __launch_bounds__(256) k_gl_compact_kv(GlCompactPtrs kp, GlCompactPtrs vp,
        size_t k_rb, size_t v_rb, GlCompactPlan plan) {
    const int l = blockIdx.x, is_v = blockIdx.y;
    uint8_t * base = is_v ? vp.ptr[l] : kp.ptr[l];
    const size_t rb = is_v ? v_rb : k_rb;
    const size_t n8 = rb >> 3;
    for (int m = 0; m < plan.n_moves; ++m) {
        const uint64_t * src = (const uint64_t *) (base + (size_t) plan.src[m] * rb);
        uint64_t * dst = (uint64_t *) (base + (size_t) plan.dst[m] * rb);
        for (size_t i = threadIdx.x; i < n8; i += 256) dst[i] = src[i];
        if (m + 1 < plan.n_moves) __syncthreads();
    }
}
// Single-buffer row compaction (tapb_): disjoint column slices across gridDim.x blocks, ascending moves per block.
__global__ void __launch_bounds__(256) k_gl_compact_rows(uint8_t * base, size_t row_bytes, GlCompactPlan plan) {
    const size_t n8 = row_bytes >> 3;
    const size_t ch = (n8 + gridDim.x - 1) / gridDim.x;
    const size_t lo = (size_t) blockIdx.x * ch;
    const size_t hi = lo + ch < n8 ? lo + ch : n8;
    for (int m = 0; m < plan.n_moves; ++m) {
        const uint64_t * src = (const uint64_t *) (base + (size_t) plan.src[m] * row_bytes);
        uint64_t * dst = (uint64_t *) (base + (size_t) plan.dst[m] * row_bytes);
        for (size_t i = lo + threadIdx.x; i < hi; i += 256) dst[i] = src[i];
        if (m + 1 < plan.n_moves) __syncthreads();
    }
}

// Small graph-safe device page-table patch (<= 8 entries, zero host-memory reads, Rule-3 compliant).
struct GlPtblPatch {
    int n = 0;
    int32_t idx[8] = {};
    int32_t val[8] = {};
};
__global__ void __launch_bounds__(64) k_gl_ptbl_patch(int32_t * __restrict__ ptbl, GlPtblPatch p) {
    const int i = threadIdx.x;
    if (i < p.n) ptbl[p.idx[i]] = p.val[i];
}

// CoW single-page GPU D2D copy across up to MAX_L global layers in one launch (grid: (n_global_layers, 2), block: 256).
// Copies 1 physical page (64 rows) from `old_phys` to `new_phys`. Page byte sizes are multiples of 8.
__global__ void __launch_bounds__(256) k_gl_copy_kv_page(GlCompactPtrs kp, GlCompactPtrs vp,
        size_t k_page_bytes, size_t v_page_bytes, int32_t old_phys, int32_t new_phys) {
    const int l = blockIdx.x, is_v = blockIdx.y;
    uint8_t * base = is_v ? vp.ptr[l] : kp.ptr[l];
    const size_t pb = is_v ? v_page_bytes : k_page_bytes;
    const size_t n8 = pb >> 3;
    const uint64_t * src = (const uint64_t *) (base + (size_t) old_phys * pb);
    uint64_t * dst = (uint64_t *) (base + (size_t) new_phys * pb);
    for (size_t i = threadIdx.x; i < n8; i += 256) dst[i] = src[i];
}

// k_gl_w4 (Q4_K matvecs of 1 .. 16 columns, the weights read once) is in gl_w4.{h,hip}, shared with dflash2.hip

int env_int(const char * n, int d) { const char * v = getenv(n); return v && *v ? atoi(v) : d; }
const char * kv_name(KvQuantType t) {
    return t == KvQuantType::F16 ? "f16" : t == KvQuantType::Q8_0 ? "q8_0" : t == KvQuantType::F16_Q8 ? "f16-q8_0" : "rotor4";
}
KvQuantType env_kv(KvQuantType d) {   // G9_GL_KV
    const char * v = getenv("G9_GL_KV");
    if (!v || !*v) return d;
    for (KvQuantType t : {KvQuantType::F16, KvQuantType::Q8_0, KvQuantType::F16_Q8, KvQuantType::ROTOR4}) if (!strcmp(v, kv_name(t))) return t;
    throw std::runtime_error(std::string("G9_GL_KV=") + v + ": f16, q8_0, f16-q8_0 or rotor4");
}

// rows of the fp16 prefill's GEMMs for a chunk of nt tokens: whole fours (the fast Tensile solution takes no others: pp354 311 tok/s,
// pp356 458), the rows past nt zeros in and out. Everything but the GEMMs keeps to the nt real rows. G9_GL_PF_PAD=0: nt rows
int pf_pad_rows(int nt) { return (nt + 3) & ~3; }
int pf_gemm_rows(int nt) {
    static const bool on = env_int("G9_GL_PF_PAD", 1) != 0;
    return on ? pf_pad_rows(nt) : nt;
}

} // namespace

#include "tsplit.inc"
#include "glimmer_graph.inc"

// ------------------------------------------------------------------ construction

Glimmer::Glimmer(const GGUFFile & f, const GlimmerConfig & c, const GlimmerOptions & o) : Glimmer(f, c, o, nullptr) {}

Glimmer::Glimmer(const GGUFFile & f, const GlimmerConfig & c0, const GlimmerOptions & o, const RankArg * peer_of)
    : f_(f), c0_(c0), c_(c0), o_(o) {
    // fp16 GEMM products for every K (gemm.hip's gfx900 default stops at K 4096: Glimmer's 6656 / 9984 matmuls ran in fp32 at half
    // rate; pp1024 133 -> 254 tok/s, mean KLD 0.000848, 100 % same top-1 with G9_GEMM_F16=1). Before rank 1's thread starts (setenv).
    if (!peer_of && env_int("G9_GL_GEMM_F16", 1) != 0 && !getenv("G9_GEMM_F16")) setenv("G9_GEMM_F16", "1", 0);
    const bool vram_tight = gl_env_vram_tight();
    if (!peer_of && vram_tight && !getenv("G9_GEMM_1SLOT")) setenv("G9_GEMM_1SLOT", "1", 0);
    const bool use_v4 = env_int("G9_GL_V4", 1) != 0;
    const bool use_whq = use_v4 && gl_w4_use_hq();
    w4min_ = env_int("G9_GL_W4", use_v4 ? 1 : 2);
    vgemm_ = env_int("G9_GL_VERIFY_GEMM", 0);
    gemm_nofuse_ = gl_env_gemm_nofuse();
    scratch_alias_ = gl_env_scratch_alias();
    attn_bk_ = std::max(256, std::min(2048, (env_int("G9_GL_ATTN_BK", 1024) + 255) & ~255));
    attn_f16_ = env_int("G9_GL_ATTN_F16", 1) != 0;
    pf_f16_ = env_int("G9_GL_PF_F16", 1) != 0;
    attn_dec_f16_ = env_int("G9_GL_ATTN_F16_DEC", 1) != 0;
#ifdef G9_GFX900
    attn_fa_ = env_int("G9_GL_FA", 1) != 0;
#else
    attn_fa_ = env_int("G9_GL_FA", 0) != 0;
#endif
    const bool pchunk_explicit = getenv("G9_PCHUNK") != nullptr && *getenv("G9_PCHUNK") != '\0';
    pm_ = (peer_of && peer_of->prefill_chunk > 0) ? peer_of->prefill_chunk
        : std::max(NMAX + 1, env_int("G9_PCHUNK", o.prefill_chunk));
    T_ = std::max(pm_, NMAX);
    const char * tse = getenv("G9_TSPLIT");
    std::vector<int> devs;   // the split's cards, rank by rank
    if (peer_of) {
        comm_ = peer_of->comm; commn_ = peer_of->commn; rank_ = peer_of->rank; ranks_ = peer_of->n; dev_ = peer_of->dev;
        G9_CK(hipSetDevice(dev_));
    } else if (tse && *tse) {
        int nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        // a,a: both halves on one card, for testing; more ranks than cards: G9_ALLOW_DUP_DEVS=1
        devs = parse_card_list("G9_TSPLIT", tse, nd, std::count(tse, tse + strlen(tse), ',') == 1);
        ranks_ = (int) devs.size();
        (void) gl_rank_config(c0, 0, ranks_);   // refused before anything is allocated
        if (const char * sp = getenv("G9_SPLIT"); sp && *sp) throw std::runtime_error("G9_TSPLIT and G9_SPLIT exclude each other");
        if (const char * rs = getenv("G9_RSPLIT"); rs && *rs) throw std::runtime_error("glimmer: no row split (G9_RSPLIT); use G9_TSPLIT");
        ts_ = std::make_unique<GlTsGroup>(devs, std::min(GTS_FLOATS, (size_t) T_ * c0.n_embd));
        comm_ = ts_->comm.get(); commn_ = ts_->commn.get(); rank_ = 0; dev_ = devs[0];
        G9_CK(hipSetDevice(dev_));
        if (ranks_ == 2) fprintf(stderr, "g9: glimmer tensor split: half of every layer on card %d and half on card %d\n", devs[0], devs[1]);
        else {
            std::string s;
            for (int d : devs) s += (s.empty() ? "" : ", ") + std::to_string(d);
            fprintf(stderr, "g9: glimmer tensor split: 1/%d of every layer on each of cards %s%s\n", ranks_, s.c_str(),
                    commn_->c.host_sync() ? " (all-reduces on the host, for testing: slow, no decode graphs)" : "");
            // DFlash-2's own split is for two ranks (it exchanges with one peer and knows two halves of the head): whole on the home card,
            // with this object's lm_head_raw. It reads the setting when it is made, after the target
            setenv("G9_DFL_TS", "0", 1);
            setenv("G9_DFL_TSPLIT", "0", 1);
        }
        if (const char * e = getenv("G9_GL_W4"); e || getenv("G9_GL_VERIFY_GEMM"))
            fprintf(stderr, "g9: glimmer: G9_GL_W4=%d G9_GL_VERIFY_GEMM=%d\n", env_int("G9_GL_W4", 2), env_int("G9_GL_VERIFY_GEMM", 0));
    } else
        G9_CK(hipGetDevice(&dev_));
    if (tsplit()) c_ = gl_rank_config(c0, rank_, ranks_);
    const bool ff_own = tsplit() && !gl_ff_even(c0.n_ff, ranks_);
    ff_min_ = ff_own ? gl_ff_cut(c0.n_ff, 0, ranks_).n : c_.n_ff;
    const GlimmerConfig & c = c_;
    o_.n_slots = std::max(1, std::min(MAX_SLOTS, o_.n_slots));
    ss_.assign(o_.n_slots, SlotState{});
    if (o_.n_ctx < 1 || o_.n_ctx > c.n_ctx_train) throw std::runtime_error("glimmer: n_ctx " + std::to_string(o_.n_ctx) + " (1 .. " +
                                                                           std::to_string(c.n_ctx_train) + ")");
    // Parse and validate KV / host-offload / prefetch / paged / prefill options BEFORE spawning worker threads or uploading weights
    pf_min_ = gl_env_pf_min(NMAX + 1);
    pf_fused_ = gl_env_pf_fused(vram_tight);
    const int E = c.n_embd, F = c.n_ff, Hq = c.n_head, Hkv = c.n_head_kv;
    kvrow_ = (int64_t) Hkv * HD;
    W_ = std::min(o_.n_ctx, c.n_swa - 1 + T_);
    kvq_ = env_kv(o_.kv_type);
    swa_q8_ = gl_env_swa_kv_q8();
    const GlHostLayersSpec host_spec = gl_env_host_layers();
    const GlHostPrefetchSpec pf_spec = gl_env_host_prefetch();
    kv_paged_ = gl_env_kv_paged();
    const GlKvPagesSpec kv_pages_spec = gl_env_kv_pages();
    max_pages_per_slot_ = (o_.n_ctx + GL_KV_PAGE_MASK) >> GL_KV_PAGE_SHIFT;
    const bool gq = Hq == 16 * Hkv || (ranks_ > 2 && Hq == 8 * Hkv);   // what k_gl_attn_v2 and the low-bit kernels are made for
    if (lowbit() && !gq) throw std::runtime_error("glimmer: G9_GL_KV=" + std::string(kv_name(kvq_)) + " needs 16 q heads a kv head (8 a card on a split over more than two), here " +
                                                  std::to_string(Hq / Hkv));
    size_t bytes_per_page_global = 0;
    size_t gkv_k_rb = 0, gkv_v_rb = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        if (!c.is_swa[il]) {
            gkv_k_rb = k_row_bytes(il);
            gkv_v_rb = v_row_bytes(il);
            bytes_per_page_global += (size_t) GL_KV_PAGE_SIZE * (gkv_k_rb + gkv_v_rb);
        }
    }
    emb_ = &f.at("token_embd.weight");
    const bool tied = f.find("output.weight") == nullptr;
    lm_split_ = tsplit() && !tied && glimmer_ts_lm_on() && (c0_.n_vocab % ranks_ == 0);
    v_loc_ = lm_split_ ? c0_.n_vocab / ranks_ : c0_.n_vocab;
    v_off_ = lm_split_ ? rank_ * v_loc_ : 0;
    const bool has_lm = (rank_ == 0) || lm_split_;
    nchmax_ = env_int("G9_GL_NCH", tsplit() ? 256 : 128);
    att_budget_ = (size_t) env_int("G9_GL_ATTN_MB", 256) << 20;
    const int rk = tsplit() ? rank_ : -1, parts = std::max(2, ranks_);
    std::function<TensorSlice(const TensorInfo &)> cut;
    if (tsplit()) cut = [&](const TensorInfo & t) { return glimmer_ts_slice(c0, t, parts); };
    std::function<V4Layout(const TensorInfo &)> lfn;
    if (use_v4) {
        // v4 layout for Q4_K (and Q5_K/Q6_K/Q8_0 when G9_GL_WHQ=1): same VRAM bytes as ROW, coalesced loads in gl_w4 & Gemm
        lfn = [use_whq](const TensorInfo & t) {
            if (t.ne[2] * t.ne[3] == 1) {
                if (t.type == GGML_TYPE_Q4_K && t.ne[0] % 256 == 0)
                    return v4_layout(t.type, t.ne[0], t.ne[1], 1);
                if (use_whq) {
                    if ((t.type == GGML_TYPE_Q5_K || t.type == GGML_TYPE_Q6_K) && t.ne[0] % 256 == 0)
                        return v4_layout(t.type, t.ne[0], t.ne[1], 1);
                    if (t.type == GGML_TYPE_Q8_0 && t.ne[0] % 64 == 0)
                        return v4_layout(t.type, t.ne[0], t.ne[1], 1);
                }
            }
            return weight_layout(t);
        };
    }

    // Compute exact per-rank weight bytes and per-layer FFN bytes once for auto-chunk shrink, host_layers_, and kv_pool_pages_.
    size_t total_w = 0;
    std::vector<size_t> ffn_layer_b((size_t) c0_.n_layer, 0);
    {
        const GlFfCut ffc = ff_own ? gl_ff_cut(c0_.n_ff, rank_, ranks_) : GlFfCut{0, c_.n_ff};
        for (const TensorInfo & t : f_.tensors()) {
            if (glimmer_skip(t, rk, tied, parts)) continue;
            TensorInfo sh = t;
            if (ff_own && gl_is_ffn(t.name)) {
                const int d = t.ne[0] == c0_.n_ff ? 0 : 1;
                sh.ne[d] = ffc.n;
            } else if (cut) {
                const TensorSlice sl = cut(t);
                if (sl.dim >= 0) {
                    const SlicePart kp = slice_part(sl, t.ne, ggml_blck_size(t.type), rank_, parts, t.name);
                    sh.ne[sl.dim] = t.ne[sl.dim] / kp.parts;
                }
            }
            size_t b = 0;
            if (glimmer_is_mat(t)) {
                const V4Layout L = lfn ? lfn(sh) : weight_layout(sh);
                b = ((L.bytes + 255) & ~(size_t) 255) + 256;
            } else {
                const size_t nb = (size_t) sh.ne[0] * sh.ne[1] * sh.ne[2] * sh.ne[3] * 4;
                b = ((nb + 255) & ~(size_t) 255) + 256;
            }
            total_w += b;
            if (gl_is_ffn_weight_name(t.name)) {
                const int il = gl_tensor_layer_idx(t.name);
                if (il >= 0 && il < c0_.n_layer) ffn_layer_b[(size_t) il] += b;
            }
        }
    }

    const int G_heads = Hq / Hkv;
    const bool attn_fa_active = attn_fa_ && attn_f16_ && (G_heads == 16 || G_heads == 8 || G_heads == 4 || G_heads == 2);
    const bool gemm_1slot = gl_env_gemm_1slot();
    const bool gemm_transient = gl_env_gemm_transient();
    const int64_t kmax_w4 = std::max({(int64_t) E, (int64_t) F, (int64_t) Hq * HD});
    const size_t w4y_max_b = gl_w4_rec_bytes(kmax_w4, GLW4_NT) + (has_lm ? gl_w4_rec_bytes(c0_.n_embd, GLW4_NT) : 0);
    const size_t w4y_f_b = gl_w4_rec_bytes(F, GLW4_NT);
    const bool est_all_pf_f16 = pf_f16_ && vgemm_ <= 0 &&
                                (int64_t) (c.n_head + c.n_head_kv) * HD <= ff_min_ && c.n_embd <= 2 * ff_min_;
    auto make_budget_in = [&](int T_cand, bool include_gkv, size_t pool_pages) -> GlVramBudgetInput {
        GlVramBudgetInput bi{};
        bi.E = (size_t) E; bi.F = (size_t) F; bi.HQ = (size_t) Hq * HD; bi.HK = (size_t) Hkv * HD;
        bi.n_layer = c.n_layer; bi.n_swa_layers = c.n_swa_layers(); bi.n_swa = c.n_swa;
        bi.n_ctx = o_.n_ctx; bi.n_slots = o_.n_slots; bi.T = T_cand; bi.nmax = NMAX;
        bi.v_loc = (size_t) v_loc_; bi.nchmax = nchmax_; bi.has_lm = has_lm;
        bi.swa_q8 = swa_q8_; bi.lowbit = lowbit();
        bi.gkv_k_row_bytes = gkv_k_rb; bi.gkv_v_row_bytes = gkv_v_rb;
        bi.kv_paged = kv_paged_; bi.kv_pool_pages = pool_pages; bi.include_global_kv = include_gkv;
        bi.attn_fa_active = attn_fa_active; bi.att_budget_fallback = att_budget_;
        bi.all_pf_f16 = est_all_pf_f16;
        bi.pf_fused = pf_fused_;
        bi.gemm_1slot = gemm_1slot; bi.gemm_nofuse = gemm_nofuse_; bi.gemm_transient = gemm_transient;
        bi.scratch_alias = scratch_alias_; bi.vram_tight = vram_tight;
        bi.w4y_max_bytes = w4y_max_b; bi.w4y_f_bytes = w4y_f_b;
        return bi;
    };

    // Auto-shrink T_ (1024 -> 512 -> 256) on rank 0 when G9_PCHUNK is unset and free VRAM is tight,
    // before computing shared kv_pool_pages_ and spawning tensor-split peers (so all ranks match pm_/T_/W_).
    if (!peer_of && !pchunk_explicit && pm_ > 256) {
        const size_t free_v = device_free_bytes();
        const size_t est_pages = (kv_paged_ && !kv_pages_spec.is_auto) ? kv_pages_spec.explicit_pages : 0;
        const int shrunk = gl_auto_shrink_pchunk(pm_, false, free_v, total_w,
                                                 make_budget_in(pm_, true, est_pages));
        if (shrunk != pm_) {
            fprintf(stderr, "glimmer: auto-shrunk prefill chunk T_ %d -> %d (free %.0f MiB, weights %.0f MiB, G9_PCHUNK unset)\n",
                    pm_, shrunk, (double) free_v / 1048576.0, (double) total_w / 1048576.0);
            pm_ = shrunk;
            T_ = std::max(pm_, NMAX);
            W_ = std::min(o_.n_ctx, c.n_swa - 1 + T_);
        }
    }

    if (kv_paged_) {
        if (peer_of) {
            kv_pool_pages_ = peer_of->kv_pool_pages;
        } else if (!kv_pages_spec.is_auto) {
            kv_pool_pages_ = kv_pages_spec.explicit_pages;
        } else if (ts_) {
            // Compute shared pool size on rank 0 before spawning peers so all tensor-split ranks share exact page IDs.
            const size_t free_v = device_free_bytes();
            const GlVramBudget nb = gl_estimate_vram_budget(make_budget_in(T_, false, 0));
            const size_t est_non_gkv = total_w + nb.total_non_weight;
            kv_pool_pages_ = gl_plan_kv_pages(kv_pages_spec, o_.n_ctx, o_.n_slots, bytes_per_page_global,
                                              free_v > est_non_gkv ? free_v - est_non_gkv : 1, 0);
        }
    }
    // the other ranks' parts load on their worker threads while rank 0 loads here
    if (ts_) {
        GlTsGroup * g = ts_.get();
        for (int r = 1; r < ranks_; ++r) {
            const RankArg arg{comm_, commn_, r, ranks_, devs[r], kv_pool_pages_, pm_};
            g->workers.push_back(std::make_unique<GlTsWorker>(devs[r]));
            g->workers.back()->post([g, &f, c0, o, arg] { g->peers[arg.rank - 1].reset(new Glimmer(f, c0, o, &arg)); });
        }
    }
    G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    // G9_GL_HOST_LAYERS=N|auto: plan trailing FFN layers to place in zero-copy mapped pinned GTT RAM before w_.load()
    if (host_spec.is_auto || host_spec.explicit_n > 0) {
        size_t free_vram = 0, non_weight = 0;
        if (host_spec.is_auto) {
            free_vram = device_free_bytes();
            const GlVramBudget nb = gl_estimate_vram_budget(make_budget_in(T_, true, kv_pool_pages_));
            non_weight = nb.total_non_weight;
        }
        const GlHostLayersPlan hp = gl_plan_host_layers(host_spec, free_vram, non_weight, total_w, ffn_layer_b);
        host_layers_ = hp.n_layers;
    }
    w_.load(f, glimmer_is_mat, [&](const TensorInfo & t) {
        return glimmer_skip(t, rk, tied, parts) || (ff_own && gl_is_ffn(t.name)) || gl_is_host_ffn_tensor(t.name, c0_.n_layer, host_layers_);
    }, true, cut, rank_, {}, lfn, parts);
    if (ff_own) load_ffn(lfn);
    if (host_layers_ > 0) load_host_ffn(lfn, cut, ff_own, parts);
    if ((host_spec.was_set || host_layers_ > 0) && (rank_ == 0 || host_layers_ > 0)) {
        const char * env_s = getenv("G9_GL_HOST_LAYERS");
        fprintf(stderr, "glimmer: G9_GL_HOST_LAYERS=%s (%d/%d FFN layers in pinned GTT, %.2f GiB HBM2 saved)\n",
                env_s && *env_s ? env_s : "0", host_layers_, c0_.n_layer, (double) host_ffn_bytes_ / (1024.0 * 1024.0 * 1024.0));
    }
    if (has_lm) lm_ = &w_.mat(tied ? "token_embd.weight" : "output.weight");

    // KV: global layers n_ctx rows per slot (or shared kv_pool_pages_ * 64 rows when G9_GL_KV_PAGED=1);
    // sliding-window layers a ring of a window + a pass (never more than n_ctx: it cannot wrap then)
    if (kv_paged_ && kv_pool_pages_ == 0) {
        const GlVramBudget nb = gl_estimate_vram_budget(make_budget_in(T_, false, 0));
        const size_t free_now = device_free_bytes();
        kv_pool_pages_ = gl_plan_kv_pages(kv_pages_spec, o_.n_ctx, o_.n_slots, bytes_per_page_global,
                                          free_now > nb.total_non_weight ? free_now - nb.total_non_weight : 1, 0);
    }
    kc_.resize(c.n_layer); vc_.resize(c.n_layer);
    for (int il = 0; il < c.n_layer; ++il) {
        if (kv_paged_ && !c.is_swa[il]) {
            kc_[il].alloc(kv_pool_pages_ * (size_t) GL_KV_PAGE_SIZE * k_row_bytes(il));
            vc_[il].alloc(kv_pool_pages_ * (size_t) GL_KV_PAGE_SIZE * v_row_bytes(il));
        } else {
            kc_[il].alloc((size_t) o_.n_slots * k_bytes(il));
            vc_[il].alloc((size_t) o_.n_slots * v_bytes(il));
        }
    }
    if (kv_paged_) {
        arena_.reset(kv_pool_pages_, (size_t) o_.n_slots, GL_KV_PAGE_SIZE, true);
        for (int s = 0; s < o_.n_slots; ++s) {
            const int got = arena_.acquire_slot();
            if (got != s) throw std::runtime_error("glimmer: KvBlockArena slot id mismatch");
        }
        const size_t ptbl_elems = (size_t) o_.n_slots * (size_t) max_pages_per_slot_;
        d_page_tbl_.alloc(ptbl_elems * sizeof(int32_t));
        G9_CK(hipMemsetAsync(d_page_tbl_.p, 0, ptbl_elems * sizeof(int32_t), st_));
        G9_CK(hipHostMalloc((void **) &pin_ptbl_, ptbl_elems * sizeof(int32_t), hipHostMallocDefault));
        memset(pin_ptbl_, 0, ptbl_elems * sizeof(int32_t));
        G9_CK(hipEventCreateWithFlags(&ptbl_ev_, hipEventDisableTiming));
        G9_CK(hipEventRecord(ptbl_ev_, st_));
        paged_meta_.assign((size_t) o_.n_slots, PagedSlotMeta{});
        if (rank_ == 0) {
            const double gkv_mb = (double) kv_pool_pages_ * (double) bytes_per_page_global / 1048576.0;
            const double lin_mb = (double) o_.n_slots * (double) max_pages_per_slot_ * (double) bytes_per_page_global / 1048576.0;
            fprintf(stderr, "glimmer: G9_GL_KV_PAGED=1 (pool %zu pages x %d tok = %zu tok across %d slots, %.1f MiB%s vs %.1f MiB linear, %.1f KiB page tables, %s)\n",
                    kv_pool_pages_, GL_KV_PAGE_SIZE, kv_pool_pages_ * (size_t) GL_KV_PAGE_SIZE, o_.n_slots,
                    gkv_mb, tsplit() ? " a card" : "", lin_mb, (double) (ptbl_elems * sizeof(int32_t)) / 1024.0, kv_name(kvq_));
        }
    }
    if (swa_q8_ && rank_ == 0) {
        const int n_swa_l = c.n_swa_layers();
        const double q8_mb = (double) o_.n_slots * n_swa_l * 2 * W_ * Hkv * GL_SWA_Q8_ROW_BYTES / 1048576.0;
        const double f16_mb = (double) o_.n_slots * n_swa_l * 2 * W_ * Hkv * (HD * 2) / 1048576.0;
        fprintf(stderr, "glimmer: G9_GL_SWA_KV=q8_0 (%d SWA layers, 136 B/head/tok, %.1f MiB%s vs %.1f MiB f16, %.1f MiB saved)\n",
                n_swa_l, q8_mb, tsplit() ? " a card" : "", f16_mb, f16_mb - q8_mb);
    }
    if (lowbit()) {
        lb_at_.assign(c.n_layer, -1);
        int ng = 0;
        for (int il = 0; il < c.n_layer; ++il) if (lowbit(il)) lb_at_[il] = ng++;
        lbw_slot_ = (size_t) ng * 2 * LB_ROWS * kvrow_ * 2;
        lbw_.alloc((size_t) o_.n_slots * lbw_slot_); lbs_.alloc((size_t) o_.n_slots * lbw_slot_);
        lbk_.alloc((size_t) T_ * kvrow_ * 2); lbv_.alloc((size_t) T_ * kvrow_ * 2);
        lbp_.alloc(4);
        if (rank_ == 0) {
            const double mb = (double) o_.n_slots * ng * o_.n_ctx * Hkv / 1048576.0;
            fprintf(stderr, "g9: glimmer: global layers' KV in %s rows: %.0f MB%s (f16: %.0f MB), fp16 windows %.1f MB\n", kv_name(kvq_),
                    mb * (kv_rotor_k_row_bytes(kvq_, HD) + kv_rotor_v_row_bytes(kvq_, HD)), tsplit() ? " a card" : "",
                    mb * 2 * kv_rotor_row_bytes(KvQuantType::F16, HD), 2.0 * o_.n_slots * lbw_slot_ / 1048576.0);
        }
    }
    const size_t T = pf_pad_rows(T_);   // rows a pass buffer holds: a pass's T_ at most, and its GEMMs' padding
    for (auto & x : xres_) x.alloc(T * E * 4);
    xn_.alloc(T * E * 4); t_.alloc(T * E * 4);
    all_pf_f16_ = est_all_pf_f16 && !Gemm::int8_path(M(0, "attn_q.weight"));
    {
        const GlScratchLayout sl = gl_plan_scratch_layout(T, (size_t) E, (size_t) F, (size_t) Hq * HD, (size_t) Hkv * HD,
                                                          (size_t) NMAX, w4y_f_b, all_pf_f16_, gemm_nofuse_, scratch_alias_);
        q8_.alloc(sl.q8_bytes);
        if (sl.aliased) {
            scratch_own_[0].alloc(gl_align256(sl.fg_bytes));
            scratch_own_[1].alloc(sl.arena_bytes);
            uint8_t * ab = scratch_own_[1].as<uint8_t>();
            fg_ = GlPtrView{scratch_own_[0].p, sl.fg_bytes};
            fu_ = GlPtrView{ab, sl.fu_bytes};
            q_  = GlPtrView{ab + sl.q_off,  sl.q_bytes};
            g_  = GlPtrView{ab + sl.g_off,  sl.g_bytes};
            ao_ = GlPtrView{ab + sl.ao_off, sl.ao_bytes};
            k_  = GlPtrView{ab + sl.k_off,  sl.k_bytes};
            v_  = GlPtrView{ab + sl.v_off,  sl.v_bytes};
            if (rank_ == 0 && sl.baseline_bytes > sl.total_bytes) {
                fprintf(stderr, "glimmer: G9_GL_SCRATCH_ALIAS=1 (%.1f MiB vs %.1f MiB baseline, %.1f MiB saved%s%s)\n",
                        (double) sl.total_bytes / 1048576.0, (double) sl.baseline_bytes / 1048576.0,
                        (double) (sl.baseline_bytes - sl.total_bytes) / 1048576.0,
                        tsplit() ? " a card" : "", gemm_nofuse_ ? ", G9_GL_GEMM_NOFUSE=1" : "");
            }
        } else {
            scratch_own_[0].alloc(sl.q_bytes);  q_  = GlPtrView{scratch_own_[0].p, sl.q_bytes};
            scratch_own_[1].alloc(sl.g_bytes);  g_  = GlPtrView{scratch_own_[1].p, sl.g_bytes};
            scratch_own_[2].alloc(sl.ao_bytes); ao_ = GlPtrView{scratch_own_[2].p, sl.ao_bytes};
            scratch_own_[3].alloc(sl.k_bytes);  k_  = GlPtrView{scratch_own_[3].p, sl.k_bytes};
            scratch_own_[4].alloc(sl.v_bytes);  v_  = GlPtrView{scratch_own_[4].p, sl.v_bytes};
            scratch_own_[5].alloc(sl.fg_bytes); fg_ = GlPtrView{scratch_own_[5].p, sl.fg_bytes};
            scratch_own_[6].alloc(sl.fu_bytes); fu_ = GlPtrView{scratch_own_[6].p, sl.fu_bytes};
        }
    }
    if (has_lm) logits_.alloc((size_t) NMAX * v_loc_ * 4);
    part_.alloc((size_t) NMAX * Hq * nchmax_ * (HD + 2) * 4);
    // k_gl_attn_v2: fp16 QK, 16 (or 8) q heads a kv head, a grid with room for a sliding window's extra chunks. 128 chunks unless G9_GL_NCH
    // says otherwise: 512 waves a decode (2 a SIMD), and the partials k_gl_comb reads stay below the K / V they come from
    attn_v2_ = env_int("G9_GL_ATTN_V2", 1) != 0 && attn_dec_f16_ && gq && nchmax_ >= 4;
    nch2_ = getenv("G9_GL_NCH") ? nchmax_ : std::min(nchmax_, 128);
    G9_CK(hipHostMalloc((void **) &pin_, T * E * 4, hipHostMallocDefault));
    G9_CK(hipEventCreateWithFlags(&pin_ev_, hipEventDisableTiming));
    G9_CK(hipEventRecord(pin_ev_, st_));
    amax_.alloc(NMAX * 4);
    amax_val_.alloc(NMAX * 4);
    if (has_lm) {
        lmq8_.alloc((size_t) NMAX * q8_bytes(c0_.n_embd)); lmq8_rows_ = NMAX;   // lm_head_raw (drafter blocks <= 16 rows)
        tk_nb_ = (int) ((v_loc_ + 4095) / 4096);
        const size_t tks = (size_t) NMAX * (size_t) (tk_nb_ + 1) * 64 * 4;
        tkv_.alloc(tks); tki_.alloc(tks);
        G9_CK(hipHostMalloc((void **) &tkv_h_, (size_t) NMAX * 64 * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &tki_h_, (size_t) NMAX * 64 * 4, hipHostMallocDefault));
    }
    G9_CK(hipHostMalloc((void **) &amax_h_, NMAX * 4, hipHostMallocDefault));
    G9_CK(hipHostMalloc((void **) &amax_val_h_, NMAX * 4, hipHostMallocDefault));
    {   // k_gl_w4's activation records at the widest K and launch (gl_w4_mv grows them past that; a grow syncs the device)
        const int64_t kmax = std::max({(int64_t) E, (int64_t) F, (int64_t) Hq * HD});
        w4y_.alloc(gl_w4_rec_bytes(kmax, GLW4_NT));
        if (has_lm) lmw4y_.alloc(gl_w4_rec_bytes(c0_.n_embd, GLW4_NT));
    }
    {   // precomputed RoPE inv_freq [2][HD/2]: row 0 global, row 1 swa (matches powf(powf(base, -2/HD), i) bit-for-bit)
        float inv[HD];
        const float ts_g = powf(c.rope_base, -2.0f / HD), ts_s = powf(c.rope_base_swa, -2.0f / HD);
        for (int i = 0; i < HD / 2; ++i) {
            inv[i] = powf(ts_g, (float) i);
            inv[HD / 2 + i] = powf(ts_s, (float) i);
        }
        rope_inv_.alloc(sizeof(inv));
        G9_CK(hipMemcpyAsync(rope_inv_.p, inv, sizeof(inv), hipMemcpyHostToDevice, st_));
    }
    {   // check if every layer matrix (and lm_head when present) supports k_gl_w4 for direct w4y packing (skips k_gl_w4y)
        bool ok = (E % 32 == 0) && (E <= MBS * 16) && (F % 32 == 0) && (Hq * HD % 32 == 0);
        for (int il = 0; il < c.n_layer && ok; ++il) {
            for (const char * nm : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                                    "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
                ok = ok && gl_w4_ok(M(il, nm));
        }
        batch1_ = ok && w4min_ == 1 && vgemm_ <= 0;   // the lm head may be of any type: its columns are one column's bits in mv_q8 too
        if (has_lm && lm_) ok = ok && gl_w4_ok(*lm_);
        all_w4_ = ok;
    }
    gemm_ = std::make_unique<Gemm>(st_, env_int("G9_GL_GEMM_OWNQ", 1) != 0);   // dequantise on a hardware queue of its own
    gemm_->set_fused(pf_fused_);
    if (rank_ == 0 && (pf_fused_ || pf_min_ != NMAX + 1)) {
        fprintf(stderr, "glimmer: prefill tuning: G9_GL_PF_FUSED=%d%s, G9_GL_PF_MIN=%d\n",
                pf_fused_ ? 1 : 0, pf_fused_ ? " (zero-slot fused v_pk_fma_f16 GEMM)" : "", pf_min_);
    }
    // blas_ (rocblas_handle for legacy non-FA2 prefill attention) is created lazily in ensure_blas() (-32 MiB/card when FA2 is active).
    tap_of_.assign(c.n_layer, -1);
    if (commn_ && graphs_ok()) {
        dseq_.alloc(4);
        commn_->r[rank_].d_seq = dseq_.as<int>();
    }
    // G9_GL_HOST_PREFETCH=1: allocate 1 or 2 HBM2 staging buffers + async DMA copy stream for offloaded host FFN layers
    if (pf_spec.enabled && host_layers_ > 0 && !host_layer_info_.empty()) {
        size_t max_lb = 0;
        for (const HostLayerInfo & hi : host_layer_info_) max_lb = std::max(max_lb, hi.bytes);
        const size_t free_v = device_free_bytes();
        pf_plan_ = gl_plan_host_prefetch(pf_spec, c_.n_layer, host_layers_, max_lb, free_v);
        if (pf_plan_.active) {
            int allocated = 0;
            for (int s = 0; s < pf_plan_.n_slots; ++s) {
                void * ptr = nullptr;
                const hipError_t he = hipMalloc(&ptr, pf_plan_.slot_bytes);
                if (he != hipSuccess) {
                    (void) hipGetLastError();
                    break;
                }
                pf_slots_[s].p = ptr;
                pf_slots_[s].n = pf_plan_.slot_bytes;
                ++allocated;
            }
            if (allocated == 0) {
                pf_plan_.active = false;
                pf_plan_.fallback_oom = true;
                pf_plan_.n_slots = 0;
                pf_plan_.total_vram_bytes = 0;
            } else {
                pf_plan_.n_slots = allocated;
                pf_plan_.total_vram_bytes = (size_t) allocated * pf_plan_.slot_bytes;
                G9_CK(hipStreamCreateWithFlags(&copy_st_, hipStreamNonBlocking));
                for (int s = 0; s < allocated; ++s) {
                    G9_CK(hipEventCreateWithFlags(&pf_ready_ev_[s], hipEventDisableTiming));
                    G9_CK(hipEventCreateWithFlags(&pf_done_ev_[s], hipEventDisableTiming));
                    G9_CK(hipEventRecord(pf_done_ev_[s], st_));
                }
                pf_mats_.resize((size_t) host_layers_);
                for (int i = 0; i < host_layers_; ++i) {
                    const int il = pf_plan_.first_host + i;
                    const int s = pf_plan_.slot_for(il);
                    uint8_t * base = pf_slots_[s].as<uint8_t>();
                    for (int k = 0; k < 3; ++k) {
                        pf_mats_[(size_t) i][(size_t) k] = DevMat{host_layer_info_[(size_t) i].L[k], base + host_layer_info_[(size_t) i].rel[k]};
                    }
                }
                if (rank_ == 0 || tsplit()) {
                    fprintf(stderr, "glimmer: G9_GL_HOST_PREFETCH=1 (%d-slot HBM2 ping-pong, %.1f MiB/slot, %.1f MiB total, trigger layer %d -> first host layer %d, %d host layers)\n",
                            pf_plan_.n_slots, (double) pf_plan_.slot_bytes / 1048576.0, (double) pf_plan_.total_vram_bytes / 1048576.0,
                            pf_plan_.trigger_layer, pf_plan_.first_host, host_layers_);
                }
            }
        }
        if (pf_plan_.fallback_oom && (rank_ == 0 || tsplit())) {
            fprintf(stderr, "glimmer: WARNING: G9_GL_HOST_PREFETCH=1 falling back to direct zero-copy GTT (need >= %.1f MiB + 64 MiB headroom, free %.1f MiB)\n",
                    (double) max_lb / 1048576.0, (double) free_v / 1048576.0);
        }
    }
    G9_CK(hipStreamSynchronize(st_));
    if (ts_) {
        if (std::exception_ptr e = ts_->wait()) std::rethrow_exception(e);
        G9_CK(hipSetDevice(dev_));
        for (auto & p : ts_->peers) batch1_ = batch1_ && p->batch1_;   // one decision: the ranks' all-reduces must pair up
        for (auto & p : ts_->peers) p->batch1_ = batch1_;
        for (auto & p : ts_->peers) p->lm_p2p_ = can_p2p(dev_, p->dev_);
    }
}

// The FFN matrices of a rank when the width does not divide over the ranks (gl_ff_cut), which Weights::load cannot cut: the same
// layouts and packing, in a buffer of their own, under their names in w_
void Glimmer::load_ffn(const std::function<V4Layout(const TensorInfo &)> & layout_fn) {
    const GlFfCut k = gl_ff_cut(c0_.n_ff, rank_, ranks_);
    struct Item { const TensorInfo * t; V4Layout L; size_t off; };
    std::vector<Item> items;
    size_t total = 0, stage = 0;
    for (const TensorInfo & t : f_.tensors()) {
        if (t.name.rfind("blk.", 0) != 0 || !gl_is_ffn(t.name)) continue;
        if (gl_is_host_ffn_tensor(t.name, c0_.n_layer, host_layers_)) continue;
        const int d = t.ne[0] == c0_.n_ff ? 0 : 1;   // down: columns; gate, up: rows (load_glimmer checked the shapes)
        if (d == 0 && 256 % ggml_blck_size(t.type)) throw std::runtime_error("tensor split: cannot cut " + t.name + " (" + ggml_type_name(t.type) + ")");
        TensorInfo sh = t;
        sh.ne[d] = k.n;
        items.push_back({&t, layout_fn ? layout_fn(sh) : weight_layout(sh), total});
        total += (items.back().L.bytes + 255) / 256 * 256 + 256;   // slack, as Weights::load: kernels may read past a partial superblock
        stage = std::max(stage, items.back().L.bytes);
    }
    if (items.empty()) return;
    ffn_.alloc(total);
    uint8_t * h = nullptr;
    G9_CK(hipHostMalloc((void **) &h, stage, hipHostMallocDefault));
    std::vector<uint8_t> cut;
    for (const Item & it : items) {
        const TensorInfo & t = *it.t;
        const uint8_t * src = f_.data(t);
        const size_t rb = t.row_bytes();
        if (t.ne[0] == c0_.n_ff) {
            const size_t cb = ggml_row_size(t.type, k.n), o = ggml_row_size(t.type, k.off);
            cut.resize((size_t) t.ne[1] * cb);
            for (int64_t r = 0; r < t.ne[1]; ++r) memcpy(cut.data() + (size_t) r * cb, src + (size_t) r * rb + o, cb);
            src = cut.data();
        } else src += (size_t) k.off * rb;
        v4_pack(it.L, src, h);
        uint8_t * d = ffn_.as<uint8_t>() + it.off;
        G9_CK(hipMemcpy(d, h, it.L.bytes, hipMemcpyHostToDevice));
        w_.add_mat(t.name, DevMat{it.L, d});
    }
    G9_CK(hipHostFree(h));
    fprintf(stderr, "g9: glimmer: rank %d: feed-forward columns %d .. %d of %d, %.2f GB\n", rank_, k.off, k.off + k.n - 1, c0_.n_ff, total / 1e9);
}

// G9_GL_HOST_LAYERS: pack trailing layers' FFN matrices (gate, up, down) directly into one contiguous zero-copy
// mapped pinned host slab (hipHostMallocMapped | hipHostMallocPortable) sorted by (layer, gate/up/down) so each
// offloaded layer occupies a single contiguous byte slice (for 1-DMA async HBM2 prefetch) and register GPU-addressable
// GTT device pointers (hipHostGetDevicePointer) in w_ so gl_w4, mv_q8 and Gemm read them transparently.
void Glimmer::load_host_ffn(const std::function<V4Layout(const TensorInfo &)> & layout_fn,
                            const std::function<TensorSlice(const TensorInfo &)> & cut, bool ff_own, int parts) {
    const GlFfCut ffc = ff_own ? gl_ff_cut(c0_.n_ff, rank_, ranks_) : GlFfCut{0, c_.n_ff};
    auto ffn_kind = [](const std::string & name) -> int {
        if (name.size() >= 16 && name.compare(name.size() - 16, 16, ".ffn_gate.weight") == 0) return 0;
        if (name.size() >= 14 && name.compare(name.size() - 14, 14, ".ffn_up.weight") == 0) return 1;
        return 2; // .ffn_down.weight
    };
    struct Item { const TensorInfo * t; TensorInfo sh; TensorSlice sl; SlicePart kp; V4Layout L; size_t off; int il; int kind; };
    std::vector<Item> items;
    for (const TensorInfo & t : f_.tensors()) {
        if (!gl_is_host_ffn_tensor(t.name, c0_.n_layer, host_layers_)) continue;
        Item it{&t, t, {}, {}, {}, 0, gl_tensor_layer_idx(t.name), ffn_kind(t.name)};
        if (ff_own) {
            const int d = t.ne[0] == c0_.n_ff ? 0 : 1;
            if (d == 0 && 256 % ggml_blck_size(t.type))
                throw std::runtime_error("tensor split: cannot cut " + t.name + " (" + ggml_type_name(t.type) + ")");
            it.sh.ne[d] = ffc.n;
        } else if (cut) {
            it.sl = cut(t);
            if (it.sl.dim >= 0) {
                it.kp = slice_part(it.sl, t.ne, ggml_blck_size(t.type), rank_, parts, t.name);
                it.sh.ne[it.sl.dim] = t.ne[it.sl.dim] / it.kp.parts;
            }
        }
        it.L = layout_fn ? layout_fn(it.sh) : weight_layout(it.sh);
        items.push_back(it);
    }
    if (items.empty()) return;
    std::sort(items.begin(), items.end(), [](const Item & a, const Item & b) {
        return a.il != b.il ? a.il < b.il : a.kind < b.kind;
    });
    const int first_host = c0_.n_layer - host_layers_;
    host_layer_info_.assign((size_t) host_layers_, HostLayerInfo{});
    std::vector<uint8_t> seen_mask((size_t) host_layers_, 0);
    size_t total = 0;
    for (Item & it : items) {
        it.off = total;
        const size_t stride = ((it.L.bytes + 255) & ~(size_t) 255) + 256;   // 256B alignment + 256B slack, matching Weights::load
        const int idx = it.il - first_host;
        HostLayerInfo & hi = host_layer_info_[(size_t) idx];
        if (seen_mask[(size_t) idx] == 0) hi.host_off = it.off;
        hi.rel[it.kind] = it.off - hi.host_off;
        hi.L[it.kind] = it.L;
        hi.bytes = (it.off + stride) - hi.host_off;
        seen_mask[(size_t) idx] |= (uint8_t) (1u << it.kind);
        total += stride;
    }
    for (int i = 0; i < host_layers_; ++i) {
        if (seen_mask[(size_t) i] != 7u) {
            host_layer_info_.clear();
            break;
        }
    }
    const hipError_t he = hipHostMalloc(&ffn_host_, total, hipHostMallocMapped | hipHostMallocPortable);
    if (he != hipSuccess) {
        (void) hipGetLastError();
        throw std::runtime_error("glimmer: G9_GL_HOST_LAYERS hipHostMalloc(" + std::to_string(total >> 20) +
                                 " MiB mapped pinned GTT) failed: " + hipGetErrorString(he));
    }
    void * d_base = nullptr;
    G9_CK(hipHostGetDevicePointer(&d_base, ffn_host_, 0));
    std::vector<uint8_t> cutbuf;
    for (const Item & it : items) {
        const TensorInfo & t = *it.t;
        const uint8_t * src = f_.data(t);
        if (ff_own) {
            const size_t rb = t.row_bytes();
            if (t.ne[0] == c0_.n_ff) {
                const size_t cb = ggml_row_size(t.type, ffc.n), o = ggml_row_size(t.type, ffc.off);
                cutbuf.resize((size_t) t.ne[1] * cb);
                for (int64_t r = 0; r < t.ne[1]; ++r) memcpy(cutbuf.data() + (size_t) r * cb, src + (size_t) r * rb + o, cb);
                src = cutbuf.data();
            } else src += (size_t) ffc.off * rb;
        } else if (it.sl.dim >= 0) {
            cutbuf.resize(ggml_row_size(it.sh.type, it.sh.ne[0]) * (size_t) it.sh.nrows());
            slice_copy(it.sl, it.kp, t.ne, ggml_blck_size(t.type), ggml_type_size(t.type), src, cutbuf.data());
            src = cutbuf.data();
        }
        uint8_t * h_dst = (uint8_t *) ffn_host_ + it.off;
        v4_pack(it.L, src, h_dst);
        memset(h_dst + it.L.bytes, 0, 256);   // zero slack tail
        uint8_t * d_ptr = (uint8_t *) d_base + it.off;
        w_.add_mat(t.name, DevMat{it.L, d_ptr});
    }
    host_ffn_bytes_ = total;
}

void Glimmer::prefetch_enqueue(int il) {
    const int idx = il - pf_plan_.first_host;
    const int s = pf_plan_.slot_for(il);
    const HostLayerInfo & hi = host_layer_info_[(size_t) idx];
    G9_CK(hipStreamWaitEvent(copy_st_, pf_done_ev_[s], 0));
    G9_CK(hipMemcpyAsync(pf_slots_[s].p, (const uint8_t *) ffn_host_ + hi.host_off, hi.bytes, hipMemcpyHostToDevice, copy_st_));
    G9_CK(hipEventRecord(pf_ready_ev_[s], copy_st_));
}

Glimmer::~Glimmer() {
    if (kv_paged_ && rank_ == 0 && (arena_.used_pages() > 0 || arena_.cached_pages() > 0 || paged_lru_hits_ > 0 || paged_cow_copies_ > 0)) {
        fprintf(stderr, "glimmer: paged KV stats: pages_used=%zu/%zu cached=%zu shared_pages_saved=%zu lru_hits=%llu cow_copies=%llu\n",
                arena_.used_pages(), arena_.max_pages(), arena_.cached_pages(), arena_.shared_pages_saved(),
                (unsigned long long) paged_lru_hits_, (unsigned long long) paged_cow_copies_);
    }
    if (st_) (void) hipStreamSynchronize(st_);
    if (copy_st_) (void) hipStreamSynchronize(copy_st_);
    gg_.reset();   // the graphs, before what they point to
    ts_.reset();   // the other ranks (their workers joined first)
    if (blas_) { (void) rocblas_destroy_handle((rocblas_handle) blas_); blas_ = nullptr; }
    gemm_.reset();
    for (int s = 0; s < 2; ++s) {
        if (pf_ready_ev_[s]) { (void) hipEventDestroy(pf_ready_ev_[s]); pf_ready_ev_[s] = nullptr; }
        if (pf_done_ev_[s])  { (void) hipEventDestroy(pf_done_ev_[s]);  pf_done_ev_[s]  = nullptr; }
        pf_slots_[s].release();
    }
    if (copy_st_) { (void) hipStreamDestroy(copy_st_); copy_st_ = nullptr; }
    if (ffn_host_) { (void) hipHostFree(ffn_host_); ffn_host_ = nullptr; }
    if (ptbl_ev_) { (void) hipEventDestroy(ptbl_ev_); ptbl_ev_ = nullptr; }
    if (pin_ptbl_) { (void) hipHostFree(pin_ptbl_); pin_ptbl_ = nullptr; }
    if (pin_) (void) hipHostFree(pin_);
    if (amax_h_) (void) hipHostFree(amax_h_);
    if (amax_val_h_) (void) hipHostFree(amax_val_h_);
    if (tkv_h_) (void) hipHostFree(tkv_h_);
    if (tki_h_) (void) hipHostFree(tki_h_);
    if (lmq8_h_) (void) hipHostFree(lmq8_h_);
    if (lmraw_h_) (void) hipHostFree(lmraw_h_);
    if (pin_ev_) (void) hipEventDestroy(pin_ev_);
    if (st_) (void) hipStreamDestroy(st_);
}

// ------------------------------------------------------------------ tensor split plumbing

bool Glimmer::ts_fan() const { return ts_ && !ts_->inside; }

const Glimmer & Glimmer::at(int rank) const { return rank > 0 && ts_ && rank < ranks_ ? *ts_->peers[rank - 1] : *this; }

template <class F> auto Glimmer::ts_run(F f) {
    GlTsGroup & g = *ts_;
    G9_CK(hipSetDevice(dev_));   // the caller may be a new thread
    GlTsJoin join{g, "tensor split", true};
    g.inside = true;
    for (int r = 1; r < ranks_; ++r) {
        Glimmer * p = g.peers[r - 1].get();
        g.workers[r - 1]->post([f, p] { f(*p); });
    }
    return f(*this);
}

template <class F> void Glimmer::ts_each(F f) {
    GlTsGroup & g = *ts_;
    G9_CK(hipSetDevice(dev_));
    GlTsJoin join{g, "tensor split"};
    for (int r = 1; r < ranks_; ++r) {
        Glimmer * p = g.peers[r - 1].get();
        g.workers[r - 1]->post([&f, p, r] { f(r, *p); });
    }
    f(0, *this);
}

void Glimmer::set_graphs(bool on) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_graphs(on); }); return; }
    gr_on_ = on;
}

void Glimmer::ts_sum(float * x, size_t n) {
    if (comm_) comm_->sum(rank_, x, n, st_);
    else if (commn_) commn_->sum(rank_, x, n, st_);
}

void Glimmer::ts_sum_h(const void * x_in, float * out, size_t n) {
    if (comm_) comm_->sum_h(rank_, (const __half *) x_in, out, n, st_);
    else if (commn_) commn_->sum_h(rank_, (const __half *) x_in, out, n, st_);
}

int Glimmer::peer_device() const { return ts_ ? at(1).dev_ : -1; }
std::vector<int> Glimmer::peer_devices() const { return ts_ ? std::vector<int>(ts_->devs.begin() + 1, ts_->devs.end()) : std::vector<int>{}; }
hipStream_t Glimmer::peer_stream() const { return ts_ ? at(1).st_ : nullptr; }

void Glimmer::ts_sum_rank(int rank, float * x, size_t n, hipStream_t s) {
    if (comm_) comm_->sum(rank, x, n, s);
    else if (commn_) commn_->sum(rank, x, n, s);
}

GlTsSlot Glimmer::ts_next_slot(int rank) {
    if (commn_) throw std::runtime_error("glimmer: ts_next_slot is the two-card split's");
    return comm_ ? comm_->next_slot(rank) : GlTsSlot{};
}

void Glimmer::ts_exec(const std::function<void()> & f0, const std::function<void()> & f1) {
    if (!ts_) { f0(); return; }
    GlTsGroup & g = *ts_;
    G9_CK(hipSetDevice(dev_));
    GlTsJoin join{g, "ts_exec"};
    g.workers[0]->post(f1);
    f0();
}

int64_t Glimmer::lm_local_vocab(int rank) const { return at(rank).v_loc_; }
int64_t Glimmer::lm_vocab_off(int rank) const { return at(rank).v_off_; }
const float * Glimmer::tap_buffer_rank(int rank) const { return at(rank).tapb_.as<float>(); }
void Glimmer::set_tap_enabled(bool on) {
    if (ts_fan()) { ts_run([on](Glimmer & r) { r.set_tap_enabled(on); }); return; }
    tap_on_ = on;
}
void Glimmer::set_tap_both(bool on) {
    if (ts_fan()) { ts_run([on](Glimmer & r) { r.set_tap_both(on); }); return; }
    tap_both_ = on;
    if (rank_ != 0 && on && !taps_.empty() && tapb_.n == 0)
        tapb_.alloc((size_t) T_ * taps_.size() * c_.n_embd * 4);
}
void Glimmer::set_on_tap_rank(std::function<void(int rank, const float * rows, int n, int pos0)> fn) {
    if (ts_fan()) { ts_run([fn](Glimmer & r) { r.set_on_tap_rank(fn); }); return; }
    on_tap_rank = std::move(fn);
}

// ------------------------------------------------------------------ state

void Glimmer::reset() {
    if (ts_fan()) { ts_run([](Glimmer & r) { r.reset(); }); return; }
    n_past_ = 0; last_n_ = 0; vb_ns_ = 0; sbase_ = 0; tap_n_ = 0; win_ = LbWin();
    if (kv_paged_) paged_rollback(slot_, 0);
    G9_CK(hipStreamSynchronize(st_));
}

// the active slot: every call but decode_batch and verify_batch works on it. A verify not committed yet is dropped, as by set_n_past
void Glimmer::set_slot(int s) {
    if (s < 0 || s >= o_.n_slots) throw std::runtime_error("glimmer: slot " + std::to_string(s) + " of " + std::to_string(o_.n_slots));
    if (s == slot_) return;
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_slot(s); }); return; }
    if (kv_paged_ && arena_.slot_tokens(slot_) > n_past_) paged_rollback(slot_, n_past_);
    ss_[slot_] = {n_past_, sbase_, win_};
    slot_ = s;
    n_past_ = ss_[s].n_past; sbase_ = ss_[s].sbase; win_ = ss_[s].win;
    last_n_ = 0; vb_ns_ = 0;
}

int Glimmer::min_rewind() const { return sbase_ > 0 ? sbase_ + c_.n_swa - 1 : 0; }

void Glimmer::set_n_past(int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_n_past(n); }); return; }
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("glimmer: set_n_past out of range");
    if (n > 0 && n < min_rewind())
        throw std::runtime_error("glimmer: cannot rewind to " + std::to_string(n) + " tokens: the sliding-window layers hold positions from " +
                                 std::to_string(sbase_) + " only (rewind to >= " + std::to_string(min_rewind()) + ", or reset and read again)");
    if (n == 0) sbase_ = 0;
    n_past_ = n; last_n_ = 0; vb_ns_ = 0;
    if (kv_paged_) paged_rollback(slot_, n);
}

// the ring rows a pass of nt tokens at p0 needs and writes: its window is still held, the oldest rows go
void Glimmer::swa_ring(int p0, int nt) { ring_ = swa_ring(p0, nt, sbase_); }
int Glimmer::swa_ring(int p0, int nt, int & sbase) const {   // -> the pass's wrap; sbase: the slot's
    if (!c_.n_swa_layers()) return 0;
    if (p0 > 0 && sbase > 0 && p0 < sbase + c_.n_swa - 1) throw std::runtime_error("glimmer: position below the sliding window's rows");
    if (W_ >= o_.n_ctx) return 0;   // every position has its row
    if (std::min(p0, c_.n_swa - 1) + nt > W_) throw std::runtime_error("glimmer: pass longer than the sliding window's room");
    sbase = std::max(sbase, p0 + nt - W_);
    return (p0 + nt - 1) / W_ * W_;
}

std::vector<StateRegion> Glimmer::state_regions(int rank) const {
    std::vector<StateRegion> r;
    if (rank != 0) {   // 1: all the other ranks'
        if (ts_ && rank == 1)
            for (auto & p : ts_->peers) for (StateRegion x : p->state_regions(0)) { x.s = p->st_; r.push_back(x); }
        return r;
    }
    for (int il = 0; il < c_.n_layer; ++il)
        if (c_.is_swa[il]) { r.push_back({Kc(il), k_bytes(il)}); r.push_back({Vc(il), v_bytes(il)}); }
    if (lowbit()) r.push_back({lbw_.as<char>() + slot_ * lbw_slot_, lbw_slot_});
    return r;
}

std::vector<StateRegion> Glimmer::seq_regions(int rank, int n) const {
    if (kv_paged_ && n > 0) throw std::runtime_error("glimmer: seq_regions is not supported with G9_GL_KV_PAGED=1");
    std::vector<StateRegion> r;
    if (rank != 0) {
        if (ts_ && rank == 1)
            for (auto & p : ts_->peers) {
                if (p->rank_ > 1) G9_CK(hipStreamSynchronize(p->st_));   // ConvArchive copies on rank 1's stream only
                for (StateRegion x : p->seq_regions(0, n)) { x.s = p->st_; r.push_back(x); }
            }
        return r;
    }
    for (int il = 0; il < c_.n_layer; ++il)
        if (!c_.is_swa[il]) {
            r.push_back({Kc(il), (size_t) n * k_row_bytes(il)});
            r.push_back({Vc(il), (size_t) n * v_row_bytes(il)});
        }
    return r;
}

void Glimmer::set_restored(int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_restored(n); }); return; }
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("glimmer: set_restored out of range");
    sbase_ = W_ >= o_.n_ctx ? 0 : std::max(0, n - (c_.n_swa - 1));
    n_past_ = n; last_n_ = 0; vb_ns_ = 0; tap_n_ = 0;
    win_ = LbWin{std::max(0, n - LB_RECENT), 0, 0};
    if (kv_paged_) {
        if (arena_.slot_tokens(slot_) > n) paged_rollback(slot_, n);
        else if (arena_.slot_tokens(slot_) < n) {
            const int prev_p = (int) arena_.slot_pages(slot_);
            if (!arena_.grow_to(slot_, n)) throw std::runtime_error("glimmer: paged KV pool exhausted in set_restored");
            paged_mark_dirty(slot_, prev_p, (int) arena_.slot_pages(slot_));
            paged_sync_ptbl(slot_);
        }
    }
}

void Glimmer::copy_seq(int from, int n, bool rings) {
    if (from == slot_ || from < 0 || from >= o_.n_slots) throw std::runtime_error("glimmer: copy_seq from slot " + std::to_string(from));
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.copy_seq(from, n, rings); }); return; }
    const SlotState & a = ss_[(size_t) from];
    if (n <= 0 || n > a.n_past) throw std::runtime_error("glimmer: copy_seq of " + std::to_string(n) + " tokens, the slot holds " + std::to_string(a.n_past));
    if (rings && a.sbase > 0 && n < a.sbase + c_.n_swa - 1) throw std::runtime_error("glimmer: copy_seq below the sliding window's rows");
    if (kv_paged_) {
        if (rings && n == a.n_past) {
            paged_fork_slot(slot_, from);
            G9_CK(hipStreamSynchronize(st_));
            return;
        }
        // Prefix copy with n < a.n_past or !rings: copy physical pages [0 .. pages_for_tokens(n)) into fresh pages of slot_
        paged_rollback(slot_, 0);
        if (!arena_.grow_to(slot_, n)) throw std::runtime_error("glimmer: paged KV pool exhausted in copy_seq");
        const int np = arena_.pages_for_tokens(n);
        for (int lp = 0; lp < np; ++lp) {
            paged_copy_phys_page(arena_.phys_page(from, lp), arena_.phys_page(slot_, lp));
        }
        paged_mark_dirty(slot_, 0, np);
        paged_sync_ptbl(slot_);
        if (rings) {
            for (int il = 0; il < c_.n_layer; ++il) {
                if (!c_.is_swa[il]) continue;
                G9_CK(hipMemcpyAsync(Kc(il), kc_[il].as<char>() + (size_t) from * k_bytes(il), k_bytes(il), hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(Vc(il), vc_[il].as<char>() + (size_t) from * v_bytes(il), v_bytes(il), hipMemcpyDeviceToDevice, st_));
            }
            if (lowbit()) {
                G9_CK(hipMemcpyAsync(lbw_.as<char>() + (size_t) slot_ * lbw_slot_, lbw_.as<char>() + (size_t) from * lbw_slot_, lbw_slot_, hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(lbs_.as<char>() + (size_t) slot_ * lbw_slot_, lbs_.as<char>() + (size_t) from * lbw_slot_, lbw_slot_, hipMemcpyDeviceToDevice, st_));
            }
        }
        G9_CK(hipStreamSynchronize(st_));
        last_n_ = 0; vb_ns_ = 0; tap_n_ = 0;
        if (rings) { sbase_ = a.sbase; ring_ = 0; n_past_ = n; win_ = a.win; }
        return;
    }
    for (int il = 0; il < c_.n_layer; ++il) {
        const size_t kb = !c_.is_swa[il] ? (size_t) n * k_row_bytes(il) : rings ? k_bytes(il) : 0;
        const size_t vb = !c_.is_swa[il] ? (size_t) n * v_row_bytes(il) : rings ? v_bytes(il) : 0;
        if (kb) G9_CK(hipMemcpyAsync(Kc(il), kc_[il].as<char>() + (size_t) from * k_bytes(il), kb, hipMemcpyDeviceToDevice, st_));
        if (vb) G9_CK(hipMemcpyAsync(Vc(il), vc_[il].as<char>() + (size_t) from * v_bytes(il), vb, hipMemcpyDeviceToDevice, st_));
    }
    if (rings && lowbit()) {
        G9_CK(hipMemcpyAsync(lbw_.as<char>() + (size_t) slot_ * lbw_slot_, lbw_.as<char>() + (size_t) from * lbw_slot_, lbw_slot_, hipMemcpyDeviceToDevice, st_));
        G9_CK(hipMemcpyAsync(lbs_.as<char>() + (size_t) slot_ * lbw_slot_, lbs_.as<char>() + (size_t) from * lbw_slot_, lbw_slot_, hipMemcpyDeviceToDevice, st_));
    }
    G9_CK(hipStreamSynchronize(st_));
    last_n_ = 0; vb_ns_ = 0; tap_n_ = 0;
    if (rings) { sbase_ = a.sbase; ring_ = 0; n_past_ = n; win_ = a.win; }   // as from after set_n_past(n): the ring rows past n are written again
}

// ------------------------------------------------------------------ live GPU paged CoW global KV (G9_GL_KV_PAGED=1)

void Glimmer::paged_mark_dirty(int s, int lp_lo, int lp_hi) {
    if (!kv_paged_ || lp_lo >= lp_hi) return;
    PagedSlotMeta & pm = paged_meta_[(size_t) s];
    pm.dirty_lo = std::min(pm.dirty_lo, std::max(0, lp_lo));
    pm.dirty_hi = std::max(pm.dirty_hi, std::min(max_pages_per_slot_, lp_hi));
}

void Glimmer::paged_sync_ptbl(int s) {
    if (!kv_paged_) return;
    PagedSlotMeta & pm = paged_meta_[(size_t) s];
    if (pm.dirty_lo >= pm.dirty_hi) return;
    const auto & pt = arena_.page_table(s);
    const int lo = pm.dirty_lo;
    const int hi = std::min(pm.dirty_hi, (int) pt.size());
    pm.dirty_lo = INT_MAX;
    pm.dirty_hi = 0;
    if (lo >= hi) return;
    const int count = hi - lo;
    int32_t * d_ptbl = d_page_tbl_of(s);
    if (count <= 8) {
        GlPtblPatch patch{};
        patch.n = count;
        for (int i = 0; i < count; ++i) {
            patch.idx[i] = lo + i;
            patch.val[i] = pt[(size_t) (lo + i)];
        }
        k_gl_ptbl_patch<<<1, 64, 0, st_>>>(d_ptbl, patch);
    } else {
        G9_CK(hipEventSynchronize(ptbl_ev_));
        int32_t * h_ptbl = pin_ptbl_ + (size_t) s * (size_t) max_pages_per_slot_;
        for (int i = lo; i < hi; ++i) h_ptbl[i] = pt[(size_t) i];
        G9_CK(hipMemcpyAsync(d_ptbl + lo, h_ptbl + lo, (size_t) count * sizeof(int32_t), hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(ptbl_ev_, st_));
    }
}

void Glimmer::paged_copy_phys_page(int32_t old_phys, int32_t new_phys) {
    if (old_phys == new_phys || old_phys < 0 || new_phys < 0) return;
    GlCompactPtrs kp{}, vp{};
    int ng = 0;
    size_t kpb = 0, vpb = 0;
    auto flush = [&] {
        if (ng > 0) k_gl_copy_kv_page<<<dim3((unsigned) ng, 2), 256, 0, st_>>>(kp, vp, kpb, vpb, old_phys, new_phys);
        ng = 0;
    };
    for (int il = 0; il < c_.n_layer; ++il) {
        if (c_.is_swa[il]) continue;
        kpb = (size_t) GL_KV_PAGE_SIZE * k_row_bytes(il);
        vpb = (size_t) GL_KV_PAGE_SIZE * v_row_bytes(il);
        kp.ptr[ng] = kc_[il].as<uint8_t>();
        vp.ptr[ng] = vc_[il].as<uint8_t>();
        if (++ng == GlCompactPtrs::MAX_L) flush();
    }
    flush();
}

void Glimmer::paged_prepare_write(int s, int p0, int nt) {
    if (!kv_paged_ || nt <= 0) return;
    if (arena_.slot_tokens(s) > p0) paged_rollback(s, p0);
    if ((p0 & GL_KV_PAGE_MASK) != 0) {
        const int lp = p0 >> GL_KV_PAGE_SHIFT;
        const KvCowResult cow = arena_.ensure_writable(s, lp);
        if (!cow.ok) {
            throw std::runtime_error("glimmer: paged KV pool exhausted during CoW copy (used=" +
                                     std::to_string(arena_.used_pages()) + "/" + std::to_string(arena_.max_pages()) + ")");
        }
        if (cow.copied) {
            paged_copy_phys_page(cow.old_phys, cow.new_phys);
            ++paged_cow_copies_;
            paged_mark_dirty(s, lp, lp + 1);
        }
    }
    const int prev_pages = (int) arena_.slot_pages(s);
    if (!arena_.grow_to(s, p0 + nt)) {
        throw std::runtime_error("glimmer: paged KV pool exhausted (need " +
                                 std::to_string(arena_.pages_for_tokens(p0 + nt)) + " pages for slot " + std::to_string(s) +
                                 ", used=" + std::to_string(arena_.used_pages()) + "/" + std::to_string(arena_.max_pages()) + ")");
    }
    const int new_pages = (int) arena_.slot_pages(s);
    if (new_pages > prev_pages) paged_mark_dirty(s, prev_pages, new_pages);
    paged_sync_ptbl(s);
}

void Glimmer::paged_rollback(int s, int n_tokens) {
    if (!kv_paged_) return;
    if (arena_.slot_tokens(s) > n_tokens) {
        arena_.rollback_to(s, n_tokens);
    }
    PagedSlotMeta & pm = paged_meta_[(size_t) s];
    const size_t keep_full = (size_t) (n_tokens >> GL_KV_PAGE_SHIFT);
    if (pm.page_hashes.size() > keep_full) {
        pm.page_hashes.resize(keep_full);
        pm.tail_len = 0;
    } else if (pm.page_hashes.size() == keep_full) {
        const int keep_tail = n_tokens & GL_KV_PAGE_MASK;
        if (pm.tail_len > keep_tail) pm.tail_len = keep_tail;
    }
}

int Glimmer::paged_match_prefix(int slot, const int32_t * tokens, int n) {
    if (!kv_paged_ || !tokens || n < GL_KV_PAGE_SIZE) return 0;
    if (slot < 0 || slot >= o_.n_slots) throw std::runtime_error("glimmer: paged_match_prefix slot " + std::to_string(slot) + " out of range");
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.paged_match_prefix(slot, tokens, n); });

    ss_[slot_] = {n_past_, sbase_, win_};
    const int n_full = std::min(n, o_.n_ctx) >> GL_KV_PAGE_SHIFT;
    if (n_full <= 0) return 0;

    std::vector<uint64_t> hashes((size_t) n_full);
    uint64_t prev_h = 0;
    for (int i = 0; i < n_full; ++i) {
        prev_h = KvBlockArena::hash_prefix_page(prev_h, tokens + (size_t) i * GL_KV_PAGE_SIZE, GL_KV_PAGE_SIZE);
        hashes[(size_t) i] = prev_h;
    }
    // Release slot's existing mappings (hashed pages enter clean LRU cache so own prefix pages re-attach in O(1))
    paged_rollback(slot, 0);

    // Count how many leading pages are promoted from the clean LRU cache (refcnt == 0)
    uint64_t lru_promoted = 0;
    for (int i = 0; i < n_full; ++i) {
        const int32_t p = arena_.lookup_hash(hashes[(size_t) i]);
        if (p < 0) break;
        if (arena_.page_refcnt(p) == 0) ++lru_promoted;
    }
    const size_t attached = arena_.attach_prefix(slot, hashes.data(), (size_t) n_full);
    paged_lru_hits_ += lru_promoted;

    PagedSlotMeta & pm = paged_meta_[(size_t) slot];
    pm.page_hashes.assign(hashes.begin(), hashes.begin() + (ptrdiff_t) attached);
    pm.tail_len = 0;
    const int matched_toks = (int) attached * GL_KV_PAGE_SIZE;
    if (attached > 0) {
        paged_mark_dirty(slot, 0, (int) attached);
        paged_sync_ptbl(slot);
        if (lowbit()) {
            // Reconstruct the per-slot FP16 attention sink rows [0 .. min(LB_SINK, matched_toks)) from paged low-bit rows;
            // setting win.base = matched_toks ensures lb_window() populates the recent FP16 ring on the next pass.
            const int n_sink_fill = std::min(LB_SINK, matched_toks);
            const int32_t * ptbl = d_page_tbl_of(slot);
            for (int il = 0; il < c_.n_layer; ++il) {
                if (!lowbit(il)) continue;
                const KvRotorCache k = lb_cache(il, slot);
                KvRotorCache sink_dst;
                sink_dst.type = KvQuantType::F16; sink_dst.D = HD; sink_dst.n_kvh = k.n_kvh; sink_dst.p.n_stage = -1;
                sink_dst.k = (uint8_t *) k.kf; sink_dst.v = (uint8_t *) k.vf;
                const int grid = (int) (((int64_t) n_sink_fill * k.n_kvh * (HD / 4) + 255) / 256);
                auto dq_one = [&](KvQuantType rt, const uint8_t * src, float * dst) {
                    if (rt == KvQuantType::F16) k_gl_lb_dequant_paged<KvQuantType::F16><<<grid, 256, 0, st_>>>(src, ptbl, dst, 0, n_sink_fill, k.n_kvh);
                    else if (rt == KvQuantType::Q8_0) k_gl_lb_dequant_paged<KvQuantType::Q8_0><<<grid, 256, 0, st_>>>(src, ptbl, dst, 0, n_sink_fill, k.n_kvh);
                    else k_gl_lb_dequant_paged<KvQuantType::ROTOR4><<<grid, 256, 0, st_>>>(src, ptbl, dst, 0, n_sink_fill, k.n_kvh);
                };
                dq_one(kv_rotor_k_type(kvq_), k.k, k_.as<float>());
                dq_one(kv_rotor_v_type(kvq_), k.v, v_.as<float>());
                kv_rotor_store_f32(st_, sink_dst, k_.as<float>(), v_.as<float>(), n_sink_fill, 0);
            }
        }
    }
    ss_[(size_t) slot].n_past = matched_toks;
    ss_[(size_t) slot].sbase = W_ >= o_.n_ctx ? 0 : std::max(0, matched_toks - (c_.n_swa - 1));
    ss_[(size_t) slot].win = LbWin{matched_toks, 0, 0};
    if (slot == slot_) {
        n_past_ = ss_[(size_t) slot].n_past;
        sbase_ = ss_[(size_t) slot].sbase;
        win_ = ss_[(size_t) slot].win;
        last_n_ = 0; vb_ns_ = 0; tap_n_ = 0;
    }
    return matched_toks;
}

void Glimmer::paged_commit_tokens(int slot, const int32_t * tokens, int n_start, int n_count) {
    if (!kv_paged_ || !tokens || n_count <= 0) return;
    if (slot < 0 || slot >= o_.n_slots) throw std::runtime_error("glimmer: paged_commit_tokens slot " + std::to_string(slot) + " out of range");
    if (n_start < 0) throw std::runtime_error("glimmer: paged_commit_tokens negative n_start");
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.paged_commit_tokens(slot, tokens, n_start, n_count); }); return; }

    const int slot_npast = (slot == slot_) ? n_past_ : ss_[(size_t) slot].n_past;
    const int eff_count = std::min(n_count, std::max(0, slot_npast - n_start));
    const int max_commit_pages = std::min((int) arena_.slot_pages(slot), slot_npast >> GL_KV_PAGE_SHIFT);
    PagedSlotMeta & pm = paged_meta_[(size_t) slot];
    const int have = (int) pm.page_hashes.size() * GL_KV_PAGE_SIZE + pm.tail_len;
    if (n_start > have || eff_count <= 0) return;   // gap or nothing committed yet

    const int skip = have - n_start;
    if (skip >= eff_count) return;
    uint64_t prev_h = pm.page_hashes.empty() ? 0ull : pm.page_hashes.back();
    bool any_dedup = false;

    for (int i = skip; i < eff_count; ++i) {
        pm.tail_toks[pm.tail_len++] = tokens[i];
        if (pm.tail_len == GL_KV_PAGE_SIZE) {
            const int lp = (int) pm.page_hashes.size();
            if (lp >= max_commit_pages) {
                // Token page not yet computed in KV cache; stop before exceeding committed KV length.
                pm.tail_len = GL_KV_PAGE_SIZE - 1;
                break;
            }
            const uint64_t h = KvBlockArena::hash_prefix_page(prev_h, pm.tail_toks, GL_KV_PAGE_SIZE);
            const KvCommitResult res = arena_.commit_page(slot, lp, h);
            if (res.ok) {
                pm.page_hashes.push_back(h);
                prev_h = h;
                if (res.deduplicated) {
                    paged_mark_dirty(slot, lp, lp + 1);
                    any_dedup = true;
                }
            }
            pm.tail_len = 0;
        }
    }
    if (any_dedup) paged_sync_ptbl(slot);
}

bool Glimmer::paged_fork_slot(int dst_slot, int src_slot) {
    if (!kv_paged_) return false;
    if (src_slot < 0 || src_slot >= o_.n_slots || dst_slot < 0 || dst_slot >= o_.n_slots || dst_slot == src_slot)
        throw std::runtime_error("glimmer: paged_fork_slot invalid slots (" + std::to_string(dst_slot) + " <- " + std::to_string(src_slot) + ")");
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.paged_fork_slot(dst_slot, src_slot); });

    ss_[slot_] = {n_past_, sbase_, win_};
    const int src_npast = ss_[(size_t) src_slot].n_past;
    if (arena_.slot_tokens(src_slot) > src_npast) paged_rollback(src_slot, src_npast);

    // O(1)-per-page zero-copy CoW fork in KvBlockArena: release dst_slot (makes it the lone free slot) then fork src_slot into it.
    arena_.release_slot(dst_slot);
    const int got = arena_.fork_slot(src_slot);
    if (got != dst_slot) throw std::runtime_error("glimmer: paged_fork_slot arena slot mismatch");

    // Copy tiny per-slot SWA rings and (when lowbit) per-slot FP16 sink+recent windows on GPU stream.
    for (int il = 0; il < c_.n_layer; ++il) {
        if (!c_.is_swa[il]) continue;
        G9_CK(hipMemcpyAsync(kc_[il].as<char>() + (size_t) dst_slot * k_bytes(il),
                             kc_[il].as<char>() + (size_t) src_slot * k_bytes(il), k_bytes(il), hipMemcpyDeviceToDevice, st_));
        G9_CK(hipMemcpyAsync(vc_[il].as<char>() + (size_t) dst_slot * v_bytes(il),
                             vc_[il].as<char>() + (size_t) src_slot * v_bytes(il), v_bytes(il), hipMemcpyDeviceToDevice, st_));
    }
    if (lowbit()) {
        G9_CK(hipMemcpyAsync(lbw_.as<char>() + (size_t) dst_slot * lbw_slot_,
                             lbw_.as<char>() + (size_t) src_slot * lbw_slot_, lbw_slot_, hipMemcpyDeviceToDevice, st_));
        G9_CK(hipMemcpyAsync(lbs_.as<char>() + (size_t) dst_slot * lbw_slot_,
                             lbs_.as<char>() + (size_t) src_slot * lbw_slot_, lbw_slot_, hipMemcpyDeviceToDevice, st_));
    }

    ss_[(size_t) dst_slot] = ss_[(size_t) src_slot];
    paged_meta_[(size_t) dst_slot] = paged_meta_[(size_t) src_slot];
    paged_meta_[(size_t) dst_slot].dirty_lo = INT_MAX;
    paged_meta_[(size_t) dst_slot].dirty_hi = 0;
    const int np = (int) arena_.slot_pages(dst_slot);
    if (np > 0) {
        paged_mark_dirty(dst_slot, 0, np);
        paged_sync_ptbl(dst_slot);
    }
    if (dst_slot == slot_) {
        n_past_ = ss_[(size_t) dst_slot].n_past;
        sbase_ = ss_[(size_t) dst_slot].sbase;
        win_ = ss_[(size_t) dst_slot].win;
        last_n_ = 0; vb_ns_ = 0; tap_n_ = 0;
    }
    return true;
}

GlPagedStats Glimmer::paged_stats() const {
    GlPagedStats s{};
    if (!kv_paged_) return s;
    s.max_pages = arena_.max_pages();
    s.used_pages = arena_.used_pages();
    s.cached_pages = arena_.cached_pages();
    s.free_pages = arena_.free_pages();
    s.total_logical_pages = arena_.total_logical_pages();
    s.shared_pages_saved = arena_.shared_pages_saved();
    s.lru_hits = paged_lru_hits_;
    s.cow_copies = paged_cow_copies_;
    return s;
}

// ------------------------------------------------------------------ the global layers' low-bit rows (G9_GL_KV)

KvRotorCache Glimmer::lb_cache(int il, int slot) const {
    KvRotorCache k;
    k.type = kvq_; k.D = HD; k.n_kvh = c_.n_head_kv;
    k.k = kv_paged_ ? kc_[il].as<uint8_t>() : (kc_[il].as<uint8_t>() + slot * k_bytes(il));
    k.v = kv_paged_ ? vc_[il].as<uint8_t>() : (vc_[il].as<uint8_t>() + slot * v_bytes(il));
    k.kf = (uint16_t *) (lbw_.as<char>() + slot * lbw_slot_) + (int64_t) lb_at_[il] * 2 * LB_ROWS * kvrow_;
    k.vf = k.kf + LB_ROWS * kvrow_;
    k.p.seed = il; k.p.n_stage = LB_STAGE; k.p.n_sink = LB_SINK; k.p.n_recent = LB_RECENT; k.p.n_ring = LB_RING;
    return k;
}

// Before a pass of nt tokens at p0: the ring must hold the LB_RECENT positions below p0. It does after any forward_n and its commit; not
// after a longer rewind (other positions are in those rows then). They come back from the copy of the last prompt's end where it has
// them (the same request again: the same bits), else from their low-bit rows.
void Glimmer::lb_window(int slot, int p0, int nt, LbWin & w) {
    if (!lowbit()) return;
    const int need = std::max(LB_SINK, p0 - LB_RECENT);
    if (w.base > need) {
        if (w.cb <= need && p0 <= w.cn) {
            G9_CK(hipMemcpyAsync(lbw_.as<char>() + slot * lbw_slot_, lbs_.as<char>() + slot * lbw_slot_, lbw_slot_, hipMemcpyDeviceToDevice, st_));
            w.base = w.cb;
        } else {
            for (int il = 0; il < c_.n_layer; ++il) {
                if (!lowbit(il)) continue;
                const KvRotorCache k = lb_cache(il, slot);
                KvRotorCache ring;   // the ring as an fp16 cache: rows go in as they are, they are rotated already
                ring.type = KvQuantType::F16; ring.D = HD; ring.n_kvh = k.n_kvh; ring.p.n_stage = -1;
                ring.k = (uint8_t *) (k.kf + LB_SINK * kvrow_); ring.v = (uint8_t *) (k.vf + LB_SINK * kvrow_);
                for (int q = need, n; q < std::min(p0, w.base); q += n) {
                    n = std::min({std::min(p0, w.base) - q, LB_RING - q % LB_RING, T_});
                    if (kv_paged_) {
                        const int32_t * ptbl = d_page_tbl_of(slot);
                        const int grid = (int) (((int64_t) n * k.n_kvh * (HD / 4) + 255) / 256);
                        auto dq_one = [&](KvQuantType rt, const uint8_t * src, float * dst) {
                            if (rt == KvQuantType::F16) k_gl_lb_dequant_paged<KvQuantType::F16><<<grid, 256, 0, st_>>>(src, ptbl, dst, q, n, k.n_kvh);
                            else if (rt == KvQuantType::Q8_0) k_gl_lb_dequant_paged<KvQuantType::Q8_0><<<grid, 256, 0, st_>>>(src, ptbl, dst, q, n, k.n_kvh);
                            else k_gl_lb_dequant_paged<KvQuantType::ROTOR4><<<grid, 256, 0, st_>>>(src, ptbl, dst, q, n, k.n_kvh);
                        };
                        dq_one(kv_rotor_k_type(kvq_), k.k, k_.as<float>());
                        dq_one(kv_rotor_v_type(kvq_), k.v, v_.as<float>());
                    } else {
                        kv_rotor_dequant_row(st_, k, false, q, n, k_.as<float>(), true);
                        kv_rotor_dequant_row(st_, k, true, q, n, v_.as<float>(), true);
                    }
                    kv_rotor_store_f32(st_, ring, k_.as<float>(), v_.as<float>(), n, q % LB_RING);
                }
            }
            w.base = need;
        }
    }
    w.cn = std::min(w.cn, p0);   // the pass writes the rows from p0 on
    w.base = std::max(w.base, p0 + nt - LB_RING);
}

void Glimmer::lb_keep() {
    if (!lowbit()) return;
    G9_CK(hipMemcpyAsync(lbs_.as<char>() + slot_ * lbw_slot_, lbw_.as<char>() + slot_ * lbw_slot_, lbw_slot_, hipMemcpyDeviceToDevice, st_));
    win_.cb = win_.base; win_.cn = n_past_;
}

// ------------------------------------------------------------------ taps

void Glimmer::set_tap_layers(std::vector<int> layers) {
    if (ts_fan()) { ts_run([layers](Glimmer & r) { r.set_tap_layers(layers); }); return; }
    if ((int) layers.size() > MAX_TAPS) throw std::runtime_error("glimmer: more than 8 tap layers");
    for (int il : layers) if (il < 0 || il >= c_.n_layer) throw std::runtime_error("glimmer: tap layer " + std::to_string(il) + " out of range");
    G9_CK(hipStreamSynchronize(st_));
    taps_ = std::move(layers);
    tap_of_.assign(c_.n_layer, -1);
    for (size_t j = 0; j < taps_.size(); ++j) {
        if (tap_of_[taps_[j]] >= 0) throw std::runtime_error("glimmer: a tap layer twice");
        tap_of_[taps_[j]] = (int) j;
    }
    tap_n_ = 0;
    if (rank_ == 0 || tap_both_) tapb_.alloc(taps_.empty() ? 0 : (size_t) T_ * taps_.size() * c_.n_embd * 4);
}

const float * Glimmer::tap_buffer() const { return tapb_.as<float>(); }

void Glimmer::tap(int il, int nt) {
    if (!tap_on_ || (bat_.n && !bat_tap_) || (rank_ != 0 && !tap_both_) || tap_of_[il] < 0) return;
    const size_t E = c_.n_embd, nj = taps_.size();
    if (E % 4 == 0)
        k_gl_tap<<<dim3((unsigned) std::min<size_t>(4, (E / 4 + 255) / 256), (unsigned) nt), 256, 0, st_>>>(xres_[cur_].as<float4>(),
            (float4 *) (tapb_.as<float>() + (size_t) tap_of_[il] * E), (int) (E / 4), (int) nj);
    else {
        rec_ok_ = false;   // a copy: no graph
        G9_CK(hipMemcpy2DAsync(tapb_.as<float>() + (size_t) tap_of_[il] * E, nj * E * 4, xres_[cur_].as<float>(), E * 4, E * 4, nt,
                               hipMemcpyDeviceToDevice, st_));
    }
}

// ------------------------------------------------------------------ the pass

const DevMat & Glimmer::M(int il, const char * n) const { return w_.mat("blk." + std::to_string(il) + "." + n); }
const float * Glimmer::V(int il, const char * n) const { return w_.vec("blk." + std::to_string(il) + "." + n); }

void Glimmer::embed_host(const int32_t * toks, int n, float * out) const {
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], out + (size_t) i * c0_.n_embd);
}

void Glimmer::upload_rows(const float * rows, int nt) {
    const size_t bytes = (size_t) nt * c_.n_embd * 4;
    G9_CK(hipEventSynchronize(pin_ev_));   // the last upload from pin_ is done
    if (rows != pin_) memcpy(pin_, rows, bytes);
    G9_CK(hipMemcpyAsync(t_.p, pin_, bytes, hipMemcpyHostToDevice, st_));
    G9_CK(hipEventRecord(pin_ev_, st_));
}

void Glimmer::mv(const DevMat & W, const float * x, const void * xq, float * out, int nt) {
    const int64_t K = W.L.K;
    if (!W.quant()) { mv_f32(W, 0, x ? x : xn_.as<float>(), K, out, W.L.N, nt, st_); return; }
    if (use_w4(W, nt)) {
        const DevMat * w1 = &W;
        const int64_t os = W.L.N;
        if (gl_w4_use_f16() && x) {
            gl_w4_mv_f32(&w1, 1, x, &out, &os, nt, st_, w4y_);
            return;
        }
        if (!xq) { quantize_q8_1(x, q8_.p, K, nt, st_); xq = q8_.p; }
        gl_w4_mv(&w1, 1, xq, &out, &os, nt, st_, w4y_);
        return;
    }
    if (!xq) { quantize_q8_1(x, q8_.p, K, nt, st_); xq = q8_.p; }
    const int64_t ys = K / QK8;
    if (nt <= CMAX) { mv_q8(W, 0, xq, ys, out, W.L.N, nt, st_); return; }
    // past CMAX: launches of nearly equal width (each column's sums are those of one column)
    const int nl = (nt + CMAX - 1) / CMAX;
    for (int l = 0, r = 0; l < nl; ++l) {
        const int cw = (nt - r) / (nl - l);
        mv_q8(W, 0, (const gl_q8_1 *) xq + (size_t) r * ys, ys, out + (size_t) r * W.L.N, W.L.N, cw, st_);
        r += cw;
    }
}

int Glimmer::dec_nch(int nt, int p0, int swa) const {
    int nch = 1;
    if (attn_v2_ || (!swa && lowbit())) {   // absolute chunks, counted from the first one of column 0 (<= nch2_: gl_cap2)
        for (int t = 0; t < nt; ++t) {
            const int p = p0 + t, CH = gl_ch2(p + 1 - gl_lo(p, swa), gl_cap2(nch2_, swa));
            nch = std::max(nch, p / CH - gl_lo(p0, swa) / CH + 1);
        }
        return nch;
    }
    for (int t = 0; t < nt; ++t) {
        const int p = p0 + t, lo = swa ? std::max(0, p - swa + 1) : 0, R = p + 1 - lo;
        nch = std::max(nch, (R + gl_ch(R, nchmax_) - 1) / gl_ch(R, nchmax_));
    }
    return nch;
}

int Glimmer::dec_nch_tree(int nt, int p0, int swa) const {
    int nch = 1;
    if (attn_v2_ || (!swa && lowbit())) {
        const int cap = gl_cap2(nch2_, swa);
        const int lo0 = gl_lo(p0, swa);
        for (int t = 0; t < nt; ++t) {
            const int p_hi = p0 + t;
            const int d_eff = (tree_.n > t) ? (int) tree_.depth[t] : t;
            const int lo = swa ? gl_lo(p0 + d_eff, swa) : 0;
            const int CH = gl_ch2(p_hi + 1 - lo, cap);
            nch = std::max(nch, p_hi / CH - lo0 / CH + 1);
            // Topology-independent bound for graph_begin (depth[t] >= 0 => lo >= lo0)
            const int CH0 = gl_ch2(p_hi + 1 - lo0, cap);
            nch = std::max(nch, p_hi / CH0 - lo0 / CH0 + 1);
        }
        return std::min(nch, nchmax_);
    }
    for (int t = 0; t < nt; ++t) {
        const int p_hi = p0 + t;
        const int d_eff = (tree_.n > t) ? (int) tree_.depth[t] : 0;
        const int lo = swa ? gl_lo(p0 + d_eff, swa) : 0;
        const int R = p_hi + 1 - lo;
        nch = std::max(nch, (R + gl_ch(R, nchmax_) - 1) / gl_ch(R, nchmax_));
        const int R0 = p_hi + 1 - (swa ? gl_lo(p0, swa) : 0);
        nch = std::max(nch, (R0 + gl_ch(R0, nchmax_) - 1) / gl_ch(R0, nchmax_));
    }
    return std::min(nch, nchmax_);
}

// q heads a kv head and tokens a block of the v2 kernels, as constants for nt columns; any block size gives the same bits
template <class F> static void gl_with_g(int G, F f) {
    if (G == 8) f(std::integral_constant<int, 8>{}); else f(std::integral_constant<int, 16>{});
}
template <int MAX8 = 8, int MAX16 = 4, class F> static void gl_with_block(int G, int nt, F f) {
    gl_with_g(G, [&](auto g) {
        if (nt == 1) f(g, std::integral_constant<int, 1>{});
        else if (nt == 2) f(g, std::integral_constant<int, 2>{});
        else if constexpr (decltype(g)::value == 8) {
            if (nt <= 4) f(g, std::integral_constant<int, 4>{}); else f(g, std::integral_constant<int, MAX8>{});
        } else if constexpr (MAX16 >= 3) {
            // 3-column blocks for nt in {3, 5, 6, 9} launch the same number of K/V-reading blocks as TB=4 with 25% less ALU/LDS
            if (nt == 3 || nt == 5 || nt == 6 || nt == 9) f(g, std::integral_constant<int, 3>{});
            else f(g, std::integral_constant<int, MAX16>{});
        } else f(g, std::integral_constant<int, MAX16>{});
    });
}

// a pass of several slots: each slot's columns cut into blocks of at most `most`; the columns of the widest block; the grid's key chunks.
// k_gl_attn_batch takes 4 columns (116 VGPRs with 16 q heads a kv head), k_gl_attn_lb_batch 2 with 16 heads and 4 with 8 (127; 4 with 16
// spills scalars)
constexpr int BAT_BLK = 4;
static constexpr int gl_lb_blk(int G) { return G == 16 ? 2 : 4; }
static void gl_batch_blocks(GlBatchMeta & m, int most) {
    m.nblk = 0;
    for (int b = 0, e; b < m.n; b = e) {
        for (e = b + 1; e < m.n && e - b < most && m.slot[e] == m.slot[b]; ++e) {}
        m.blk[m.nblk++] = b | (e - 1) << 8;
    }
}
static int gl_batch_tb(const GlBatchMeta & m) {
    int w = 1;
    for (int k = 0; k < m.nblk; ++k) w = std::max(w, (m.blk[k] >> 8) - (m.blk[k] & 255) + 1);
    return w;
}
int Glimmer::bat_nch(const GlBatchMeta & m, int swa) const {
    int nch = 1;
    for (int k = 0; k < m.nblk; ++k) {
        const int b = m.blk[k] & 255, e = m.blk[k] >> 8;
        nch = std::max(nch, dec_nch(e - b + 1, m.pos[b], swa));   // chunks counted from the block's first column
    }
    return nch;
}

void Glimmer::attn_dec(int il, int nt, int p0, bool w4y_direct) {
    const GlimmerConfig & c = c_;
    const int swa = c.is_swa[il] ? c.n_swa : 0, G = c.n_head / c.n_head_kv;
    const bool sq8 = swa > 0 && swa_q8_;
    const bool paged = kv_paged_ && swa == 0;
    const bool bat = bat_.n > 0;   // columns of several slots (nt = bat_.n, p0 unused)
    const bool tr = tree_.n > 0;
    const GlTreeArg targ{tree_, graph_on() ? 1 : 0};
    const int nch = graph_on() ? gg_->nch[swa ? 1 : 0] : bat ? bat_nch(bat_, swa) : tr ? dec_nch_tree(nt, p0, swa) : dec_nch(nt, p0, swa);
    const int64_t kvs = sq8 ? (int64_t) k_bytes(il) : kv_slot(il);
    const int64_t kvr = sq8 ? (int64_t) k_row_bytes(il) : kvrow_;
    const DInt dp0 = gd_p0(p0), base = swa ? gd_sb() : DInt(0);
    const dim3 grid(nt, nch, c.n_head_kv);
    const void * K = bat ? kc_[il].p : Kc(il), * Vv = bat ? vc_[il].p : Vc(il);
    const int32_t * ptbl = paged ? d_page_tbl_of(bat ? 0 : slot_) : nullptr;
    float * part = part_.as<float>();
    const float * gate = g_.as<float>();
    uint32_t * ylg = w4y_.as<uint32_t>();
    const int ntl = w4y_direct ? gl_w4_ntl(nt) : 0;
    const bool f16_w4 = gl_w4_use_f16();
    const bool fused_w4y = !attn_v2_ && w4y_direct && nch == 1 && G >= 4;
    auto launch_dec_sq = [&](auto f16_tag, auto fw_tag, auto sq_tag, auto pg_tag) {
        constexpr bool F16 = decltype(f16_tag)::value;
        constexpr int FW   = decltype(fw_tag)::value;
        constexpr bool SQ  = decltype(sq_tag)::value;
        constexpr bool PG  = decltype(pg_tag)::value;
        if (bat) switch (G) {
            case 16: k_gl_attn_batch1<16, F16, FW, SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, bat_, kvs, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, ptbl, max_pages_per_slot_); return;
            case 8:  k_gl_attn_batch1<8,  F16, FW, SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, bat_, kvs, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, ptbl, max_pages_per_slot_); return;
            case 4:  k_gl_attn_batch1<4,  F16, FW, SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, bat_, kvs, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, ptbl, max_pages_per_slot_); return;
            case 2:  k_gl_attn_batch1<2,  F16, 0,  SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, bat_, kvs, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, ptbl, max_pages_per_slot_); return;
        }
        if (tr) switch (G) {
            case 16: k_gl_attn_tree<16, F16, FW, SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, dp0, base, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, targ, ptbl); return;
            case 8:  k_gl_attn_tree<8,  F16, FW, SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, dp0, base, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, targ, ptbl); return;
            case 4:  k_gl_attn_tree<4,  F16, FW, SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, dp0, base, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, targ, ptbl); return;
            case 2:  k_gl_attn_tree<2,  F16, 0,  SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, dp0, base, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, targ, ptbl); return;
        }
        switch (G) {
            case 16: k_gl_attn<16, F16, FW, SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, dp0, base, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, ptbl); break;
            case 8:  k_gl_attn<8,  F16, FW, SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, dp0, base, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, ptbl); break;
            case 4:  k_gl_attn<4,  F16, FW, SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, dp0, base, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, ptbl); break;
            case 2:  k_gl_attn<2,  F16, 0,  SQ, PG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, gate, ylg, dp0, base, W_, swa, kvr, c.n_head, nt, ntl, nchmax_, c.attn_scale, ptbl); break;
            default: throw std::runtime_error("glimmer: " + std::to_string(G) + " q heads a kv head (2, 4, 8 or 16)");
        }
    };
    auto launch_dec = [&](auto f16_tag, auto fw_tag) {
        if (sq8)        launch_dec_sq(f16_tag, fw_tag, std::true_type{},  std::false_type{});
        else if (paged) launch_dec_sq(f16_tag, fw_tag, std::false_type{}, std::true_type{});
        else            launch_dec_sq(f16_tag, fw_tag, std::false_type{}, std::false_type{});
    };
    if (fused_w4y) {
        if (attn_dec_f16_) {
            if (f16_w4) launch_dec(std::true_type{},  std::integral_constant<int, 2>{});
            else        launch_dec(std::true_type{},  std::integral_constant<int, 1>{});
        } else {
            if (f16_w4) launch_dec(std::false_type{}, std::integral_constant<int, 2>{});
            else        launch_dec(std::false_type{}, std::integral_constant<int, 1>{});
        }
        return;
    }
    if (attn_v2_) {
        const int cap = gl_cap2(nch2_, swa);
        auto launch_v2 = [&](auto sq_tag, auto pg_tag) {
            constexpr bool SQ = decltype(sq_tag)::value;
            constexpr bool PG = decltype(pg_tag)::value;
            if (bat) gl_with_block<4, BAT_BLK>(G, gl_batch_tb(bat_), [&](auto g, auto tb) {
                const dim3 g2(bat_.nblk, nch, c.n_head_kv);
                k_gl_attn_batch<decltype(g)::value, decltype(tb)::value, SQ, PG><<<g2, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, bat_, kvs, W_, swa, kvr, c.n_head, nt, nch, cap, c.attn_scale, ptbl, max_pages_per_slot_);
            });
            else if (tr) gl_with_block<SQ ? 4 : 8, 4>(G, nt, [&](auto g, auto tb) {
                constexpr int TB = decltype(tb)::value;
                const dim3 g2((nt + TB - 1) / TB, nch, c.n_head_kv);
                k_gl_attn_v2_tree<decltype(g)::value, TB, SQ, PG><<<g2, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, dp0, base, W_, swa, kvr, c.n_head, nt, nch, cap, c.attn_scale, targ, ptbl);
            });
            else gl_with_block<SQ ? 4 : 8, 4>(G, nt, [&](auto g, auto tb) {
                constexpr int TB = decltype(tb)::value;
                const dim3 g2((nt + TB - 1) / TB, nch, c.n_head_kv);
                k_gl_attn_v2<decltype(g)::value, TB, SQ, PG><<<g2, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, dp0, base, W_, swa, kvr, c.n_head, nt, nch, cap, c.attn_scale, ptbl);
            });
        };
        if (sq8)        launch_v2(std::true_type{},  std::false_type{});
        else if (paged) launch_v2(std::false_type{}, std::true_type{});
        else            launch_v2(std::false_type{}, std::false_type{});
    } else if (attn_dec_f16_) launch_dec(std::true_type{},  std::integral_constant<int, 0>{});
    else                      launch_dec(std::false_type{}, std::integral_constant<int, 0>{});
    attn_comb(0, nt, nch, w4y_direct);
}

void Glimmer::attn_comb(int r, int nt, int nch, bool w4y_direct) {
    const int Hq = c_.n_head, ntl = w4y_direct ? gl_w4_ntl(nt) : 0;
    const int64_t o = (int64_t) r * Hq * HD;
    const float * part = part_.as<float>(), * gate = g_.as<float>() + o;
    float * ao = ao_.as<float>() + o;
    uint32_t * ylg = w4y_.as<uint32_t>();
    const dim3 grid(Hq, nt);
    if (w4y_direct) {
        if (gl_w4_use_f16()) k_gl_comb<2><<<grid, HD, 0, st_>>>(part, gate, ao, nch, Hq, nt, ntl, nullptr, ylg);
        else                 k_gl_comb<1><<<grid, HD, 0, st_>>>(part, gate, ao, nch, Hq, nt, ntl, nullptr, ylg);
    } else
        k_gl_comb<0><<<grid, HD, 0, st_>>>(part, gate, ao, nch, Hq, nt, 0, (gl_q8_1 *) q8_.p + o / 32, nullptr);
}

template <KvQuantType V> using GlKvType = std::integral_constant<KvQuantType, V>;
template <class F> static void gl_with_kv(KvQuantType t, F f) {
    if (t == KvQuantType::Q8_0) f(GlKvType<KvQuantType::Q8_0>{});
    else if (t == KvQuantType::F16_Q8) f(GlKvType<KvQuantType::F16_Q8>{});
    else f(GlKvType<KvQuantType::ROTOR4>{});
}
static GlLbKv gl_lb_rows(const KvRotorCache & k, const int32_t * ptbl = nullptr) {
    return {k.k, k.v, (const __half *) k.kf, (const __half *) k.vf, k.p.seed, ptbl};
}

static void gl_lb_store_paged(hipStream_t st, const KvRotorCache & k, const float * kf32, const float * vf32,
                              const int32_t * ptbl, int T, int p0, const int * d_pos = nullptr) {
    if (T < 1) return;
    const int grid = (int) (((int64_t) T * k.n_kvh * 2 * (HD / 4) + 255) / 256);
    gl_with_kv(k.type, [&](auto ty) {
        k_gl_lb_store_paged<decltype(ty)::value><<<grid, 256, 0, st>>>(
            kf32, vf32, k.k, k.v, k.kf, k.vf, ptbl, d_pos, p0, T, k.n_kvh, k.p.seed);
    });
}

// k_, v_ (k_gl_qk_lb) into the cache, then the attention: NMAX tokens at a time, a pass has more only in a prefill without G9_GL_PF_F16 (the
// ring holds what a token reads only until LB_RING - LB_RECENT more are stored)
void Glimmer::attn_lb(int il, int nt, int p0, bool w4y_direct) {
    const GlimmerConfig & c = c_;
    const int Hq = c.n_head, Hkv = c.n_head_kv, cap = nch2_;
    const bool bat = bat_.n > 0, gr = graph_on(), tr = tree_.n > 0;
    const GlTreeArg targ{tree_, gr ? 1 : 0};
    for (int r = 0; r < nt; r += NMAX) {
        const int n = std::min(NMAX, nt - r);
        const float * k = k_.as<float>() + r * kvrow_, * v = v_.as<float>() + r * kvrow_, * q = q_.as<float>() + (int64_t) r * Hq * HD;
        float * part = part_.as<float>();
        const int nch = gr ? gg_->nch[0] : bat ? bat_nch(bat_lb_, 0) : tr ? dec_nch_tree(n, p0 + r, 0) : dec_nch(n, p0 + r, 0);
        if (bat) for (int b = 0, e; b < n; b = e) {   // a slot's columns together, as a forward_n's
            for (e = b + 1; e < n && bat_.slot[e] == bat_.slot[b]; ++e) {}
            const int s = bat_.slot[b];
            if (kv_paged_) gl_lb_store_paged(st_, lb_cache(il, s), k + b * kvrow_, v + b * kvrow_, d_page_tbl_of(s), e - b, bat_.pos[b]);
            else kv_rotor_store_f32(st_, lb_cache(il, s), k + b * kvrow_, v + b * kvrow_, e - b, bat_.pos[b]);
        } else {
            if (kv_paged_) gl_lb_store_paged(st_, lb_cache(il, slot_), k, v, d_page_tbl_of(slot_), n, gr ? 0 : p0 + r, gr ? lbp_.as<int>() : nullptr);
            else kv_rotor_store_f32(st_, lb_cache(il, slot_), k, v, n, gr ? 0 : p0 + r, gr ? lbp_.as<int>() : nullptr);
        }
        const GlLbKv kv = gl_lb_rows(lb_cache(il, bat ? 0 : slot_), kv_paged_ ? d_page_tbl_of(bat ? 0 : slot_) : nullptr);
        const DInt dp0 = gd_p0(p0 + r);
        auto launch_lb = [&](auto pg_tag) {
            constexpr bool PG = decltype(pg_tag)::value;
            gl_with_kv(kvq_, [&](auto ty) {
                constexpr KvQuantType TY = decltype(ty)::value;
                if (bat) gl_with_block<gl_lb_blk(8), gl_lb_blk(16)>(Hq / Hkv, gl_batch_tb(bat_lb_), [&](auto g, auto tb) {
                    k_gl_attn_lb_batch<TY, decltype(g)::value, decltype(tb)::value, PG><<<dim3(bat_lb_.nblk, nch, Hkv), 256, 0, st_>>>(
                        q, kv, part, bat_lb_, (int64_t) k_bytes(il), (int64_t) v_bytes(il), (int64_t) (lbw_slot_ / 2), Hq, Hkv, n, nch, cap, c.attn_scale, max_pages_per_slot_);
                });
                else if (tr) gl_with_block<4>(Hq / Hkv, n, [&](auto g, auto tb) {
                    constexpr int TB = decltype(tb)::value;
                    k_gl_attn_lb_tree<TY, decltype(g)::value, TB, PG><<<dim3((n + TB - 1) / TB, nch, Hkv), 256, 0, st_>>>(q, kv, part, dp0, Hq, Hkv, n, nch, cap, c.attn_scale, targ);
                });
                else gl_with_block<4>(Hq / Hkv, n, [&](auto g, auto tb) {   // as k_gl_attn_v2 (8 heads: blocks of 8 tokens would spill)
                    constexpr int TB = decltype(tb)::value;
                    k_gl_attn_lb<TY, decltype(g)::value, TB, PG><<<dim3((n + TB - 1) / TB, nch, Hkv), 256, 0, st_>>>(q, kv, part, dp0, Hq, Hkv, n, nch, cap, c.attn_scale);
                });
            });
        };
        if (kv_paged_) launch_lb(std::true_type{});
        else           launch_lb(std::false_type{});
        attn_comb(r, n, nch, w4y_direct);
    }
}

// q_ (rotated fp16), k_, v_ of k_gl_qk_h_lb and the gate in fg_ -> ao_ (fp16), and the chunk into the cache
void Glimmer::attn_pf_lb(int il, int nt, int p0, int64_t fg_stride, int64_t gate_off) {
    const KvRotorCache k = lb_cache(il, slot_);
    KvRotorCache own = k;   // the chunk's rows as an fp16 cache of their own
    own.type = KvQuantType::F16; own.kf = own.vf = nullptr;
    own.k = lbk_.as<uint8_t>(); own.v = lbv_.as<uint8_t>();
    kv_rotor_store_f32(st_, own, k_.as<float>(), v_.as<float>(), nt, 0);
    const int G = c_.n_head / c_.n_head_kv;
    const GlLbKv kv = gl_lb_rows(k, kv_paged_ ? d_page_tbl_of(slot_) : nullptr);
    gl_with_kv(kvq_, [&](auto ty) { gl_with_g(G, [&](auto g) {
        if (kv_paged_)
            k_gl_flash_attn_lb<decltype(ty)::value, decltype(g)::value, true><<<dim3((unsigned) ((G * nt + 63) / 64), (unsigned) c_.n_head_kv), 256, 0, st_>>>(q_.as<__half>(), kv,
                lbk_.as<__half>(), lbv_.as<__half>(), fg_.as<__half>(), fg_stride, gate_off, ao_.as<__half>(), nt, p0, c_.n_head, c_.n_head_kv);
        else
            k_gl_flash_attn_lb<decltype(ty)::value, decltype(g)::value, false><<<dim3((unsigned) ((G * nt + 63) / 64), (unsigned) c_.n_head_kv), 256, 0, st_>>>(q_.as<__half>(), kv,
                lbk_.as<__half>(), lbv_.as<__half>(), fg_.as<__half>(), fg_stride, gate_off, ao_.as<__half>(), nt, p0, c_.n_head, c_.n_head_kv);
    }); });
    if (kv_paged_) gl_lb_store_paged(st_, k, k_.as<float>(), v_.as<float>(), d_page_tbl_of(slot_), nt, p0);
    else kv_rotor_store_f32(st_, k, k_.as<float>(), v_.as<float>(), nt, p0);
}

static void grow(DevBuf & b, size_t n) { if (b.n < n) b.alloc(n); }

// K-tiled online-softmax prefill attention: reads each K/V row ONCE across all nt query tokens (regardless of context
// length) and runs QK^T and PV in fp16 compute (rocblas_datatype_f16_r) when attn_f16_ is set.
void Glimmer::attn_pf_h(int il, int nt, int p0, const void * q_scaled, const void * fg_gate, int64_t fg_stride,
                        int64_t gate_off, void * ao_h) {
    const GlimmerConfig & c = c_;
    const int swa = c.is_swa[il] ? c.n_swa : 0, base = swa ? ring_ : 0, G = c.n_head / c.n_head_kv;
    const bool sq8 = swa > 0 && swa_q8_;
    const bool paged = kv_paged_ && swa == 0;
    const int rows = G * nt;
    if (attn_fa_ && attn_f16_ && q_scaled && ao_h && (G == 16 || G == 8 || G == 4 || G == 2)) {
        const dim3 gr((unsigned) ((rows + 63) / 64), (unsigned) c.n_head_kv);
        const __half * Q = (const __half *) q_scaled;
        const void * K = Kc(il), * V = Vc(il);
        const int64_t kvr = sq8 ? (int64_t) k_row_bytes(il) : kvrow_;
        const __half * fg = (const __half *) fg_gate;
        __half * ao = (__half *) ao_h;
        const int32_t * ptbl = paged ? d_page_tbl_of(slot_) : nullptr;
        if (sq8) {
            switch (G) {
                case 16: k_gl_flash_attn<16, true, false><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr); return;
                case 8:  k_gl_flash_attn<8,  true, false><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr); return;
                case 4:  k_gl_flash_attn<4,  true, false><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr); return;
                case 2:  k_gl_flash_attn<2,  true, false><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr); return;
            }
        } else if (paged) {
            switch (G) {
                case 16: k_gl_flash_attn<16, false, true><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr, ptbl); return;
                case 8:  k_gl_flash_attn<8,  false, true><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr, ptbl); return;
                case 4:  k_gl_flash_attn<4,  false, true><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr, ptbl); return;
                case 2:  k_gl_flash_attn<2,  false, true><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr, ptbl); return;
            }
        } else {
            switch (G) {
                case 16: k_gl_flash_attn<16, false, false><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr); return;
                case 8:  k_gl_flash_attn<8,  false, false><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr); return;
                case 4:  k_gl_flash_attn<4,  false, false><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr); return;
                case 2:  k_gl_flash_attn<2,  false, false><<<gr, 256, 0, st_>>>(Q, K, V, fg, fg_stride, gate_off, ao, nt, p0, base, W_, swa, c.n_head, kvr); return;
            }
        }
    }
    const int klo_all = swa ? std::max(0, p0 - swa + 1) : 0, khi_all = p0 + nt;
    const int total_k = khi_all - klo_all;
    const int BK = paged ? GL_KV_PAGE_SIZE : attn_bk_;
    const bool f16 = attn_f16_;
    const int nk_cap = std::min(BK, total_k);
    grow(as_, (size_t) rows * nk_cap * (f16 ? 2 : 4));
    grow(ap_, (size_t) rows * nk_cap * 2);
    grow(ao2_, (size_t) rows * HD * (f16 ? 2 : 4));
    if (sq8) {
        grow(swa_dk_, (size_t) nk_cap * HD * 2);
        grow(swa_dv_, (size_t) nk_cap * HD * 2);
    }
    const int wrap = paged ? khi_all : (base > klo_all ? base : khi_all);   // the key whose row is 0 again: the GEMMs read consecutive rows, so no tile crosses it
    const bool single = total_k <= BK && wrap == khi_all;
    if (!single) {
        grow(ml_, (size_t) rows * 8);
        grow(tile_w_, (size_t) rows * 8);
        grow(ao_acc_, (size_t) rows * HD * 4);
    }
    rocblas_handle h = (rocblas_handle) ensure_blas();
    const uint16_t h1 = 0x3C00, h0 = 0x0000;
    const float f1 = 1.0f, f0 = 0.0f;
    const void * pa = f16 ? (const void *) &h1 : &f1, * pb = f16 ? (const void *) &h0 : &f0;
    const rocblas_datatype dt_o = f16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    const rocblas_datatype dt_c = f16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;

    for (int g = 0; g < c.n_head_kv; ++g) {
        const __half * qg = q_scaled ? ((const __half *) q_scaled + (int64_t) g * rows * HD) : aq_.as<__half>();
        if (!q_scaled) {
            grow(aq_, (size_t) rows * HD * 2);
            qg = aq_.as<__half>();
            const int64_t nq = (int64_t) rows * HD;
            k_gl_q2h_scale<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(q_.as<float>(), aq_.as<__half>(), 0, rows, G, g, c.n_head, c.attn_scale);
        }
        if (!single) k_gl_ml_init<<<(rows + 255) / 256, 256, 0, st_>>>(ml_.as<float2>(), rows);
        for (int k0 = klo_all, k1; k0 < khi_all; k0 = k1) {
            k1 = std::min(k0 < wrap ? wrap : khi_all, k0 + BK);
            const int nk = k1 - k0;
            const int tk_lo = std::max(0, k0 - p0);
            const int tk_hi = swa ? std::min(nt, k1 + swa - 1 - p0) : nt;
            if (tk_lo >= tk_hi) continue;
            const int r_lo = G * tk_lo, nrows = G * (tk_hi - tk_lo);
            const __half * kp = nullptr, * vp = nullptr;
            rocblas_int ld_kv = (rocblas_int) kvrow_;
            if (sq8) {
                const int64_t kvr = (int64_t) k_row_bytes(il);
                const unsigned nb = (unsigned) ((nk * 16 + 255) / 256);
                k_gl_swa_q8_deq_tile<<<nb, 256, 0, st_>>>((const uint8_t *) Kc(il), swa_dk_.as<__half>(), k0, nk, base, W_, kvr, g);
                k_gl_swa_q8_deq_tile<<<nb, 256, 0, st_>>>((const uint8_t *) Vc(il), swa_dv_.as<__half>(), k0, nk, base, W_, kvr, g);
                kp = swa_dk_.as<__half>();
                vp = swa_dv_.as<__half>();
                ld_kv = HD;
            } else {
                const int kv_r = paged ? (arena_.phys_page(slot_, k0 >> GL_KV_PAGE_SHIFT) << GL_KV_PAGE_SHIFT) : gl_row(k0, base, W_);
                kp = (const __half *) Kc(il) + (int64_t) kv_r * kvrow_ + (int64_t) g * HD;
                vp = (const __half *) Vc(il) + (int64_t) kv_r * kvrow_ + (int64_t) g * HD;
            }
            // S[r][key] = K(key, :) . Q_scaled(r, :)
            GL_RB(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, nk, nrows, HD, pa,
                kp, rocblas_datatype_f16_r, ld_kv, qg + (int64_t) r_lo * HD, rocblas_datatype_f16_r, HD,
                pb, as_.p, dt_o, nk, as_.p, dt_o, nk, dt_c, rocblas_gemm_algo_standard, 0, 0));
            if (single) {
                if (f16) k_gl_softmax_tile<true,  true><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), nullptr, nullptr, nk, k0, p0, r_lo, G, swa);
                else     k_gl_softmax_tile<false, true><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), nullptr, nullptr, nk, k0, p0, r_lo, G, swa);
            } else {
                if (f16) k_gl_softmax_tile<true,  false><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), ml_.as<float2>(), tile_w_.as<float2>(), nk, k0, p0, r_lo, G, swa);
                else     k_gl_softmax_tile<false, false><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), ml_.as<float2>(), tile_w_.as<float2>(), nk, k0, p0, r_lo, G, swa);
            }
            // O_tile[r][d] = sum_key V(key, d) P(r, key). On gfx900, rocBLAS PV NN hits a 3.1 TF fallback at nk >= 512;
            // transposing P into dead S buffer (as_) and running PV NT hits ~15 TF (4.7x faster, zero extra VRAM).
            static const bool pv_nt_on = env_int("G9_GEMM_BTRANS", 1) != 0;
            if (f16 && pv_nt_on && nrows >= 256 && nk >= 512) {
                h_trans(ap_.p, as_.p, nrows, nk, st_);
                GL_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_transpose, HD, nrows, nk, pa,
                    vp, rocblas_datatype_f16_r, ld_kv, as_.p, rocblas_datatype_f16_r, nrows,
                    pb, ao2_.p, dt_o, HD, ao2_.p, dt_o, HD, dt_c, rocblas_gemm_algo_standard, 0, 0));
            } else {
                GL_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, HD, nrows, nk, pa,
                    vp, rocblas_datatype_f16_r, ld_kv, ap_.p, rocblas_datatype_f16_r, nk,
                    pb, ao2_.p, dt_o, HD, ao2_.p, dt_o, HD, dt_c, rocblas_gemm_algo_standard, 0, 0));
            }
            if (!single) {
                if (f16) k_gl_acc_tile<true><<<nrows, HD, 0, st_>>>(ao2_.p, tile_w_.as<float2>(), ao_acc_.as<float>(), r_lo);
                else     k_gl_acc_tile<false><<<nrows, HD, 0, st_>>>(ao2_.p, tile_w_.as<float2>(), ao_acc_.as<float>(), r_lo);
            }
        }
        const int64_t nq = (int64_t) rows * HD;
        const void * O_src = single ? ao2_.p : ao_acc_.p;
        const bool o_f16 = single && f16;
        if (ao_h) {
            if (o_f16) k_gl_gate_h<true><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, (const __half *) fg_gate, fg_stride, gate_off, (__half *) ao_h, rows, G, g, c.n_head);
            else       k_gl_gate_h<false><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, (const __half *) fg_gate, fg_stride, gate_off, (__half *) ao_h, rows, G, g, c.n_head);
        } else {
            if (o_f16) k_gl_gate<true><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, g_.as<float>(), ao_.as<float>(), rows, G, g, c.n_head);
            else       k_gl_gate<false><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, g_.as<float>(), ao_.as<float>(), rows, G, g, c.n_head);
        }
    }
}

void * Glimmer::ensure_blas() {
    if (!blas_) {
        rocblas_handle h = nullptr;
        GL_RB(rocblas_create_handle(&h));
        GL_RB(rocblas_set_stream(h, st_));
        GL_RB(rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed));   // the same bits every run (and on both cards)
        blas_ = h;
    }
    return blas_;
}

void Glimmer::attn_pf(int il, int nt, int p0) {
    attn_pf_h(il, nt, p0, nullptr, nullptr, 0, 0, nullptr);
}

void Glimmer::layer(int il, int nt, int p0, bool gemm, bool pf_f16, bool w4y_direct) {
    const GlimmerConfig & c = c_;
    const int E = c.n_embd, F = c.n_ff, Hq = c.n_head, Hkv = c.n_head_kv;
    const bool swa = c.is_swa[il], lb = lowbit(il), paged = kv_paged_ && !swa;
    const float * inv_freq = rope_inv_.as<float>() + (swa ? HD / 2 : 0);
    const bool last = il + 1 == c.n_layer;
    const bool pf_host = pf_plan_.active && il >= pf_plan_.first_host;
    if (pf_plan_.active && il == pf_plan_.trigger_layer) {
        const int init_n = std::min(pf_plan_.n_slots, c.n_layer - pf_plan_.first_host);
        for (int s = 0; s < init_n; ++s) prefetch_enqueue(pf_plan_.first_host + s);
    }
    if (pf_host && gemm) {
        // Order st_ after copy_st_ before attn_qkvg so Gemm's async sdq_ dequant prefetch of FFN (which waits on attn_qkvg's ev_mm_) is transitively ordered after ready_ev_.
        G9_CK(hipStreamWaitEvent(st_, pf_ready_ev_[pf_plan_.slot_for(il)], 0));
    }
    tap(il, nt);
    const DevMat & Wq = M(il, "attn_q.weight"), & Wk = M(il, "attn_k.weight"), & Wv = M(il, "attn_v.weight"), & Wg = M(il, "attn_gate.weight");
    const DevMat & Wo = M(il, "attn_output.weight");
    const DevMat & Wfg = pf_host ? pf_mats_[(size_t) (il - pf_plan_.first_host)][0] : M(il, "ffn_gate.weight");
    const DevMat & Wfu = pf_host ? pf_mats_[(size_t) (il - pf_plan_.first_host)][1] : M(il, "ffn_up.weight");
    const DevMat & Wfd = pf_host ? pf_mats_[(size_t) (il - pf_plan_.first_host)][2] : M(il, "ffn_down.weight");

    if (pf_f16) {
        // ---- fused fp16 prefill path: zero k_f2h4 / k_h2f4, zero wasted q8_, fp16 P2P all-reduce
        // the GEMMs run ntg >= nt rows: xn_'s and ao_'s past nt are zeros (pass()), so fg_'s and fu_'s are too
        const int ntg = pf_gemm_rows(nt);
        const DevMat * W4[4] = {&Wq, &Wk, &Wv, &Wg};
        gemm_->run_multi_h(W4, 4, xn_.p, fg_.p, ntg);
        const int64_t nq = (int64_t) Hq * HD, nk = (int64_t) Hkv * HD, ntot = 2 * nq + 2 * nk;
        if (lb) {
            k_gl_qk_h_lb<<<nt, HD, 0, st_>>>(fg_.as<__half>(), ntot, V(il, "attn_q_norm.weight"), V(il, "attn_k_norm.weight"), q_.as<__half>(),
                k_.as<float>(), v_.as<float>(), nt, Hq, Hkv, c.eps, c.attn_scale, il);
            attn_pf_lb(il, nt, p0, ntot, nq + 2 * nk);
        } else {
            if (swa && swa_q8_)
                k_gl_qk_h<true, false><<<nt, HD, 0, st_>>>(fg_.as<__half>(), ntot, V(il, "attn_q_norm.weight"),
                    V(il, "attn_k_norm.weight"), q_.as<__half>(), Kc(il), Vc(il),
                    inv_freq, nt, Hq, Hkv, c.eps, p0, ring_, W_, 1, c.attn_scale, (int64_t) k_row_bytes(il));
            else if (paged)
                k_gl_qk_h<false, true><<<nt, HD, 0, st_>>>(fg_.as<__half>(), ntot, V(il, "attn_q_norm.weight"),
                    V(il, "attn_k_norm.weight"), q_.as<__half>(), Kc(il), Vc(il),
                    inv_freq, nt, Hq, Hkv, c.eps, p0, 0, W_, 0, c.attn_scale, kvrow_, d_page_tbl_of(slot_));
            else
                k_gl_qk_h<false, false><<<nt, HD, 0, st_>>>(fg_.as<__half>(), ntot, V(il, "attn_q_norm.weight"),
                    V(il, "attn_k_norm.weight"), q_.as<__half>(), Kc(il), Vc(il),
                    inv_freq, nt, Hq, Hkv, c.eps, p0, swa ? ring_ : 0, W_, swa ? 1 : 0, c.attn_scale, kvrow_);
            attn_pf_h(il, nt, p0, q_.p, fg_.p, ntot, nq + 2 * nk, ao_.p);
        }
        if (scratch_alias_ && ntg > nt) {
            const size_t ab = (size_t) Hq * HD * 2;
            G9_CK(hipMemsetAsync(ao_.as<char>() + (size_t) nt * ab, 0, (size_t) (ntg - nt) * ab, st_));
        }
        gemm_->run_h(Wo, ao_.p, fg_.p, ntg);
        if (tsplit()) {
            if (!comm_ || !comm_->sum_mix_h<1>(rank_, nt, E, xres_[cur_].as<float>(), fg_.as<__half>(), V(il, "post_attention_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_)) {
                ts_sum_h(fg_.p, t_.as<float>(), (size_t) nt * E);
                launch_mix<1, false, true, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_attention_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_);
            }
        } else {
            launch_mix<1, true, true, false>(nt, E, xres_[cur_].as<float>(), fg_.p, V(il, "post_attention_norm.weight"), c.post_eps,
                xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_);
        }
        cur_ ^= 1;
        // ---- FFN
        if (gemm_nofuse_) {
            gemm_->run_h(Wfg, xn_.p, fg_.p, ntg);
            gemm_->run_h(Wfu, xn_.p, fu_.p, ntg);
            if (F % 8 == 0)
                k_gl_silu_mul_h8_sep<<<dim3((F / 8 + 255) / 256, ntg), 256, 0, st_>>>(fg_.as<__half>(), fu_.as<__half>(), fu_.as<__half>(), F);
            else
                k_gl_silu_mul_h_sep<<<dim3((F + 255) / 256, ntg), 256, 0, st_>>>(fg_.as<__half>(), fu_.as<__half>(), fu_.as<__half>(), F);
            gemm_->run_h(Wfd, fu_.p, fg_.p, ntg, false);
        } else {
            const DevMat * W2[2] = {&Wfg, &Wfu};
            gemm_->run_multi_h(W2, 2, xn_.p, fg_.p, ntg);
            const bool fd_nt = !pf_fused_ && (ntg & 3) == 0 && (F & 3) == 0 && Gemm::wants_nt_h(E, F, ntg);
            if (fd_nt) {
                k_gl_silu_mul_ht<<<dim3((unsigned) ((F + 63) / 64), (unsigned) ((ntg + 63) / 64)), 256, 0, st_>>>(fg_.as<__half>(), fu_.as<__half>(), ntg, F);
                gemm_->run_h(Wfd, fu_.p, fg_.p, ntg, true);
            } else {
                if (F % 8 == 0)
                    k_gl_silu_mul_h8<<<dim3((F / 8 + 255) / 256, ntg), 256, 0, st_>>>(fg_.as<__half>(), fu_.as<__half>(), F);
                else
                    k_gl_silu_mul_h<<<dim3((F + 255) / 256, ntg), 256, 0, st_>>>(fg_.as<__half>(), fu_.as<__half>(), F);
                gemm_->run_h(Wfd, fu_.p, fg_.p, ntg);
            }
        }
        if (pf_host) {
            const int s = pf_plan_.slot_for(il);
            G9_CK(hipEventRecord(pf_done_ev_[s], st_));
            const int nx = pf_plan_.next_after(il, c.n_layer);
            if (nx >= 0) prefetch_enqueue(nx);
        }
        const float * wn_next = last ? w_.vec("output_norm.weight") : V(il + 1, "attn_norm.weight");
        if (tsplit()) {
            const bool fused = !comm_ ? false : last
                ? comm_->sum_mix_h<2>(rank_, nt, E, xres_[cur_].as<float>(), fg_.as<__half>(), V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_)
                : comm_->sum_mix_h<1>(rank_, nt, E, xres_[cur_].as<float>(), fg_.as<__half>(), V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, st_);
            if (!fused) {
                ts_sum_h(fg_.p, t_.as<float>(), (size_t) nt * E);
                if (last)
                    launch_mix<1, false, false, true>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                        xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_);
                else
                    launch_mix<1, false, true, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                        xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, st_);
            }
        } else {
            if (last)
                launch_mix<1, true, false, true>(nt, E, xres_[cur_].as<float>(), fg_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_);
            else
                launch_mix<1, true, true, false>(nt, E, xres_[cur_].as<float>(), fg_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, st_);
        }
        cur_ ^= 1;
        return;
    }

    // ---- attention on xn_ (= rms(x) * attn_norm, q8_ its q8_1, or w4y_ pre-packed when w4y_direct)
    if (gemm) {
        const DevMat * W[4] = {&Wq, &Wk, &Wv, &Wg};
        float * out[4] = {q_.as<float>(), k_.as<float>(), v_.as<float>(), g_.as<float>()};
        gemm_->run_multi(W, 4, xn_.as<float>(), E, out, nt);
    } else if (w4y_direct) {
        const DevMat * W[4] = {&Wq, &Wk, &Wv, &Wg};
        float * out[4] = {q_.as<float>(), k_.as<float>(), v_.as<float>(), g_.as<float>()};
        const int64_t os[4] = {Wq.L.N, Wk.L.N, Wv.L.N, Wg.L.N};
        gl_w4_mv_y(W, 4, w4y_.as<uint32_t>(), out, os, nt, st_);
    } else if (use_w4(Wq, nt) && gl_w4_ok(Wk) && gl_w4_ok(Wv) && gl_w4_ok(Wg) && Wk.L.K == Wq.L.K && Wv.L.K == Wq.L.K && Wg.L.K == Wq.L.K) {
        const DevMat * W[4] = {&Wq, &Wk, &Wv, &Wg};   // one launch: the four read the same activations
        float * out[4] = {q_.as<float>(), k_.as<float>(), v_.as<float>(), g_.as<float>()};
        const int64_t os[4] = {Wq.L.N, Wk.L.N, Wv.L.N, Wg.L.N};
        if (gl_w4_use_f16()) gl_w4_mv_f32(W, 4, xn_.as<float>(), out, os, nt, st_, w4y_);
        else                 gl_w4_mv(W, 4, q8_.p, out, os, nt, st_, w4y_);
    } else {
        // same numbers, one launch (or nothing run); not when mv() would take q / gate to k_gl_w4 (G9_GL_W4=1: decode = verify)
        if (!(nt == 1 && !use_w4(Wq, nt) && !use_w4(Wg, nt) && mv_q8_pair(Wq, q8_.p, q_.as<float>(), Wg, q8_.p, g_.as<float>(), st_))) {
            mv(Wq, nullptr, q8_.p, q_.as<float>(), nt);
            mv(Wg, nullptr, q8_.p, g_.as<float>(), nt);
        }
        mv(Wk, nullptr, q8_.p, k_.as<float>(), nt);
        mv(Wv, nullptr, q8_.p, v_.as<float>(), nt);
    }
    if (lb)
        k_gl_qk_lb<<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), V(il, "attn_q_norm.weight"), V(il, "attn_k_norm.weight"), Hq, Hkv, c.eps, il);
    else if (swa && swa_q8_) {
        const int64_t kvr = (int64_t) k_row_bytes(il);
        if (bat_.n)
            k_gl_qk_batch<true, false><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
                V(il, "attn_k_norm.weight"), kc_[il].p, vc_[il].p, inv_freq, Hq, Hkv, c.eps, bat_, (int64_t) k_bytes(il), W_, 1, kvr);
        else if (tree_.n)
            k_gl_qk_tree<true, false><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
                V(il, "attn_k_norm.weight"), Kc(il), Vc(il), inv_freq, Hq, Hkv, c.eps, gd_p0(p0), gd_sb(), W_, 1, kvr,
                GlTreeArg{tree_, graph_on() ? 1 : 0});
        else
            k_gl_qk<true, false><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
                V(il, "attn_k_norm.weight"), Kc(il), Vc(il), inv_freq, Hq, Hkv, c.eps, gd_p0(p0), gd_sb(), W_, 1, kvr);
    } else if (paged) {
        if (bat_.n)
            k_gl_qk_batch<false, true><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
                V(il, "attn_k_norm.weight"), kc_[il].p, vc_[il].p, inv_freq, Hq, Hkv, c.eps, bat_, 0, W_, 0, kvrow_, d_page_tbl_of(0), max_pages_per_slot_);
        else if (tree_.n)
            k_gl_qk_tree<false, true><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
                V(il, "attn_k_norm.weight"), Kc(il), Vc(il), inv_freq, Hq, Hkv, c.eps, gd_p0(p0), DInt(0), W_, 0, kvrow_,
                GlTreeArg{tree_, graph_on() ? 1 : 0}, d_page_tbl_of(slot_));
        else
            k_gl_qk<false, true><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
                V(il, "attn_k_norm.weight"), Kc(il), Vc(il), inv_freq, Hq, Hkv, c.eps, gd_p0(p0), DInt(0), W_, 0, kvrow_, d_page_tbl_of(slot_));
    } else if (bat_.n)
        k_gl_qk_batch<false, false><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
            V(il, "attn_k_norm.weight"), kc_[il].p, vc_[il].p, inv_freq, Hq, Hkv, c.eps, bat_, kv_slot(il), W_, swa ? 1 : 0, kvrow_);
    else if (tree_.n)
        k_gl_qk_tree<false, false><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
            V(il, "attn_k_norm.weight"), Kc(il), Vc(il), inv_freq, Hq, Hkv, c.eps, gd_p0(p0), swa ? gd_sb() : DInt(0), W_, swa ? 1 : 0, kvrow_,
            GlTreeArg{tree_, graph_on() ? 1 : 0});
    else k_gl_qk<false, false><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
        V(il, "attn_k_norm.weight"), Kc(il), Vc(il), inv_freq, Hq, Hkv, c.eps, gd_p0(p0), swa ? gd_sb() : DInt(0), W_, swa ? 1 : 0, kvrow_);
    const bool pf = nt > NMAX;
    // G9_GL_COMB_W4Y (default 1): k_gl_comb / k_gl_attn write w4y_ directly for Wo (eliminates ao_ round-trip + k_gl_w4y)
    static const bool comb_w4y = env_int("G9_GL_COMB_W4Y", 1) != 0;
    const bool wo_w4y = comb_w4y && (w4y_direct || (!gemm && !pf && nt <= GLW4_NT && use_w4(Wo, nt) && (Hq * HD) % 32 == 0));
    if (lb) attn_lb(il, nt, p0, wo_w4y);
    else if (pf) attn_pf(il, nt, p0);
    else attn_dec(il, nt, p0, wo_w4y);   // also writes w4y_ directly (or q8_ of ao_)
    if (gemm) gemm_->run(Wo, ao_.as<float>(), (int64_t) Hq * HD, t_.as<float>(), E, nt);
    else if (wo_w4y) {
        const DevMat * w1 = &Wo;
        float * o1 = t_.as<float>();
        const int64_t os1 = Wo.L.N;
        gl_w4_mv_y(&w1, 1, w4y_.as<uint32_t>(), &o1, &os1, nt, st_);
    } else mv(Wo, ao_.as<float>(), Wo.quant() ? q8_.p : nullptr, t_.as<float>(), nt);
    {
        const bool w4f16 = gl_w4_use_f16();
        const bool fused = comm_ && (
            gemm       ? comm_->sum_mix<0>(rank_, nt, E, xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_attention_norm.weight"), c.post_eps,
                             xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, nullptr, 0, st_) :
            w4y_direct ? (w4f16
                             ? comm_->sum_mix<4>(rank_, nt, E, xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_attention_norm.weight"), c.post_eps,
                                   xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, w4y_.as<uint32_t>(), gl_w4_ntl(nt), st_)
                             : comm_->sum_mix<3>(rank_, nt, E, xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_attention_norm.weight"), c.post_eps,
                                   xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, w4y_.as<uint32_t>(), gl_w4_ntl(nt), st_)) :
                         comm_->sum_mix<2>(rank_, nt, E, xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_attention_norm.weight"), c.post_eps,
                             xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, nullptr, 0, st_));
        if (!fused) {
            ts_sum(t_.as<float>(), (size_t) nt * E);
            if (gemm)
                launch_mix<1, false, false, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_attention_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_);
            else
                launch_mix<1, false, false, true>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_attention_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_,
                    w4y_direct ? w4y_.as<uint32_t>() : nullptr);
        }
    }
    cur_ ^= 1;
    // ---- FFN: down(silu(gate . xn) * (up . xn))
    if (pf_host && !gemm) {
        G9_CK(hipStreamWaitEvent(st_, pf_ready_ev_[pf_plan_.slot_for(il)], 0));
    }
    static const bool glu_on = env_int("G9_NO_GLU", 0) == 0;
    const bool glu = glu_on && mv_q8_glu_ok(Wfu, Wfg);
    const int n = nt * F;
    if (gemm) {
        if (gemm_nofuse_) {
            gemm_->run(Wfg, xn_.as<float>(), E, fg_.as<float>(), F, nt);
            gemm_->run(Wfu, xn_.as<float>(), E, fu_.as<float>(), F, nt);
        } else {
            const DevMat * W[2] = {&Wfg, &Wfu};
            float * out[2] = {fg_.as<float>(), fu_.as<float>()};
            gemm_->run_multi(W, 2, xn_.as<float>(), E, out, nt);
        }
        k_gl_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
        gemm_->run(Wfd, fg_.as<float>(), F, t_.as<float>(), E, nt);
    } else if (w4y_direct) {
        const bool w4f16 = gl_w4_use_f16();
        // Reuse fg_ as non-aliasing w4y_out (fixed pre-allocated buffer, >= gl_w4_rec_bytes(F, GLW4_NT), 0 extra VRAM, graph-safe)
        if (w4f16 && !glu && gl_w4_mv_glu_f16(Wfg, Wfu, w4y_.as<uint32_t>(), fg_.as<uint32_t>(), nt, st_)) {
            const DevMat * w1 = &Wfd;
            float * o1 = t_.as<float>();
            const int64_t os1 = Wfd.L.N;
            gl_w4_mv_y(&w1, 1, fg_.as<uint32_t>(), &o1, &os1, nt, st_);
        } else {
            const DevMat * W[2] = {&Wfg, &Wfu};
            float * out[2] = {fg_.as<float>(), fu_.as<float>()};
            const int64_t os[2] = {Wfg.L.N, Wfu.L.N};
            gl_w4_mv_y(W, 2, w4y_.as<uint32_t>(), out, os, nt, st_);
            const dim3 sg((unsigned) ((F / 4 + 255) / 256), (unsigned) nt);
            if (w4f16) {
                if (glu) k_gl_silu_w4y<true, true><<<sg, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), w4y_.as<uint32_t>(), F, nt, gl_w4_ntl(nt));
                else     k_gl_silu_w4y<false, true><<<sg, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), w4y_.as<uint32_t>(), F, nt, gl_w4_ntl(nt));
            } else {
                if (glu) k_gl_silu_w4y<true, false><<<sg, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), w4y_.as<uint32_t>(), F, nt, gl_w4_ntl(nt));
                else     k_gl_silu_w4y<false, false><<<sg, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), w4y_.as<uint32_t>(), F, nt, gl_w4_ntl(nt));
            }
            const DevMat * w1 = &Wfd;
            float * o1 = t_.as<float>();
            const int64_t os1 = Wfd.L.N;
            gl_w4_mv_y(&w1, 1, w4y_.as<uint32_t>(), &o1, &os1, nt, st_);
        }
    } else {
        const bool w4gu = use_w4(Wfg, nt) && gl_w4_ok(Wfu) && Wfu.L.K == Wfg.L.K;
        const bool w4f16 = gl_w4_use_f16();
        if (w4gu && w4f16 && !glu && use_w4(Wfd, nt) && nt <= GLW4_NT
                && gl_w4_mv_glu_f32(Wfg, Wfu, xn_.as<float>(), fg_.as<uint32_t>(), nt, st_, w4y_)) {
            const DevMat * w1 = &Wfd;
            float * o1 = t_.as<float>();
            const int64_t os1 = Wfd.L.N;
            gl_w4_mv_y(&w1, 1, fg_.as<uint32_t>(), &o1, &os1, nt, st_);
        } else if (nt == 1 && glu && !w4gu && mv_q8_glu(Wfu, Wfg, q8_.p, fg_.as<float>(), st_)) {   // decode: gate + up + SwiGLU in one kernel
            mv(Wfd, fg_.as<float>(), nullptr, t_.as<float>(), nt);
        } else {
            if (w4gu) {
                const DevMat * W[2] = {&Wfg, &Wfu};
                float * out[2] = {fg_.as<float>(), fu_.as<float>()};
                const int64_t os[2] = {Wfg.L.N, Wfu.L.N};
                if (w4f16) gl_w4_mv_f32(W, 2, xn_.as<float>(), out, os, nt, st_, w4y_);
                else       gl_w4_mv(W, 2, q8_.p, out, os, nt, st_, w4y_);
            } else {
                mv(Wfg, nullptr, q8_.p, fg_.as<float>(), nt);
                mv(Wfu, nullptr, q8_.p, fu_.as<float>(), nt);
            }
            if (Wfd.quant() && n % 256 == 0 && !(w4f16 && use_w4(Wfd, nt))) {   // the product straight to q8_1 (k_quantize_q8_1's numbers, one launch less)
                if (glu) k_gl_silu_q8<true><<<n / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), (gl_q8_1 *) q8_.p, n);
                else k_gl_silu_q8<false><<<n / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), (gl_q8_1 *) q8_.p, n);
                mv(Wfd, nullptr, q8_.p, t_.as<float>(), nt);
            } else {
                if (glu) k_gl_silu_mul_glu<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
                else k_gl_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
                mv(Wfd, fg_.as<float>(), nullptr, t_.as<float>(), nt);
            }
        }
    }
    if (pf_host) {
        const int s = pf_plan_.slot_for(il);
        G9_CK(hipEventRecord(pf_done_ev_[s], st_));
        const int nx = pf_plan_.next_after(il, c.n_layer);
        if (nx >= 0) prefetch_enqueue(nx);
    }
    {
        const float * wn_next = last ? w_.vec("output_norm.weight") : V(il + 1, "attn_norm.weight");
        const bool w4f16 = gl_w4_use_f16();
        const bool fused = comm_ && (
            (gemm && !last) ? comm_->sum_mix<0>(rank_, nt, E, xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_ffw_norm.weight"), c.post_eps,
                                  xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, nullptr, 0, st_) :
            w4y_direct      ? (w4f16
                                  ? comm_->sum_mix<4>(rank_, nt, E, xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_ffw_norm.weight"), c.post_eps,
                                        xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, w4y_.as<uint32_t>(), gl_w4_ntl(nt), st_)
                                  : comm_->sum_mix<3>(rank_, nt, E, xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_ffw_norm.weight"), c.post_eps,
                                        xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, w4y_.as<uint32_t>(), gl_w4_ntl(nt), st_)) :
                              comm_->sum_mix<2>(rank_, nt, E, xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_ffw_norm.weight"), c.post_eps,
                                  xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, (gl_q8_1 *) q8_.p, nullptr, 0, st_));
        if (!fused) {
            ts_sum(t_.as<float>(), (size_t) nt * E);
            if (gemm && !last)
                launch_mix<1, false, false, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, st_);
            else
                launch_mix<1, false, false, true>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_,
                    w4y_direct ? w4y_.as<uint32_t>() : nullptr);
        }
    }
    cur_ ^= 1;
}

// the final norm's output is in xn_ / q8_ (or w4y_ when w4y_ready). lm 1: the last row's logits into row 0;
// lm 2: every row's (host: also copied out). Returns the last row's device logits.
const float * Glimmer::pass_head(int nt, int lm, float * host, bool w4y_ready) {
    if ((rank_ != 0 && !lm_split_) || lm == 0) return logits_.as<float>();
    const int64_t V = v_loc_, Vfull = c0_.n_vocab, ys = c_.n_embd / QK8;
    const gl_q8_1 * q8 = (const gl_q8_1 *) q8_.p;
    float * lg = logits_.as<float>();
    if (lm == 1) {
        if (w4y_ready && nt == 1) {
            const DevMat * w1 = lm_;
            gl_w4_mv_y(&w1, 1, w4y_.as<uint32_t>(), &lg, &V, 1, st_);
        } else {
            mv(*lm_, xn_.as<float>() + (size_t) (nt - 1) * c_.n_embd, q8 + (size_t) (nt - 1) * ys, lg, 1);
        }
        k_gl_softcap<<<(unsigned) ((V + 255) / 256), 256, 0, st_>>>(lg, V, c_.logit_scale, c_.softcap);
        return lg;
    }
    if (w4y_ready && nt <= GLW4_NT && !host) {
        const DevMat * w1 = lm_;
        gl_w4_mv_y(&w1, 1, w4y_.as<uint32_t>(), &lg, &V, nt, st_);
        k_gl_softcap<<<(unsigned) ((nt * V + 255) / 256), 256, 0, st_>>>(lg, (int64_t) nt * V, c_.logit_scale, c_.softcap);
        return lg + (size_t) (nt - 1) * V;
    }
    int m = 0;
    for (int r0 = 0; r0 < nt; r0 += NMAX) {
        m = std::min(NMAX, nt - r0);
        if (w4y_ready && r0 == 0 && nt <= GLW4_NT) {
            const DevMat * w1 = lm_;
            gl_w4_mv_y(&w1, 1, w4y_.as<uint32_t>(), &lg, &V, m, st_);
        } else {
            mv(*lm_, xn_.as<float>() + (size_t) r0 * c_.n_embd, q8 + (size_t) r0 * ys, lg, m);
        }
        k_gl_softcap<<<(unsigned) ((m * V + 255) / 256), 256, 0, st_>>>(lg, m * V, c_.logit_scale, c_.softcap);
        if (host) {
            if (lm_split_) {
                // Stage into a per-rank host buffer first so the ranks never DMA concurrently into overlapping
                // 4 KiB pages of the same pageable destination array (v_loc_ * 4 = 404096 B is not page-aligned).
                std::vector<float> tmp((size_t) m * V);
                G9_CK(hipMemcpyAsync(tmp.data(), lg, (size_t) m * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
                for (int r = 0; r < m; ++r)
                    memcpy(host + (size_t) (r0 + r) * Vfull + v_off_, tmp.data() + (size_t) r * V, (size_t) V * 4);
            } else {
                G9_CK(hipMemcpyAsync(host + (size_t) r0 * V, lg, (size_t) m * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
        }
    }
    return lg + (size_t) (m - 1) * V;
}

const float * Glimmer::pass(const float * rows, int nt, int lm, float * host, bool pf_gemm) {
    const GlimmerConfig & c = c_;
    if (nt < 1 || nt > T_) throw std::runtime_error("glimmer: pass of " + std::to_string(nt) + " tokens (1 .. " + std::to_string(T_) + ")");
    const int p0 = n_past_;
    if (p0 + nt > o_.n_ctx) throw std::runtime_error("glimmer: context full (" + std::to_string(o_.n_ctx) + " tokens)");
    const bool gemm = pf_gemm || nt > NMAX || (vgemm_ > 0 && nt >= vgemm_);   // prefill chunks; G9_GL_VERIFY_GEMM: verify too (attention stays attn_dec)
    const bool pf_f16 = pf_f16_ && gemm && (pf_gemm || nt > NMAX) && !Gemm::int8_path(M(0, "attn_q.weight")) &&
                        (int64_t) (c.n_head + c.n_head_kv) * HD <= ff_min_ && c.n_embd <= 2 * ff_min_;   // alike on all ranks
    // direct w4y packing: every producer writes k_gl_w4's records directly (skips q8_1 and all 208 k_gl_w4y launches/pass)
    // note: lm == 1 with nt > 1 (short prefill < pf_min_) only computes logits for row nt - 1, so keep q8_ on the last layer there
    const bool w4y_direct = !gemm && all_w4_ && w4min_ > 0 && nt >= w4min_ && nt <= GLW4_NT && !(lm == 1 && nt > 1);
    vb_ns_ = 0;
    if (gemm) gemm_->begin();
    if (kv_paged_) paged_prepare_write(slot_, p0, nt);
    swa_ring(p0, nt);
    lb_window(slot_, p0, nt, win_);
    const bool gr = !pf_plan_.active && graph_begin(nt, lm, host, gemm, w4y_direct);   // its kernels take their positions and counts from g_gl_step
    if (gr && lowbit()) k_gl_pos<<<1, 1, 0, st_>>>(lbp_.as<int>(), p0);   // kv_rotor's from there
    upload_rows(rows, nt);
    // x = rms(embd) (no weight); xn = rms(x) * attn_norm of layer 0
    if (pf_f16) {
        launch_mix<0, false, true, false>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c.eps, xn_.p, nullptr, st_);
        // the GEMMs' padding rows (pf_gemm_rows), once a pass: every kernel that writes the two stops at row nt, but for the last layer's
        // final norm (fp32 rows in xn_), and no GEMM comes after that
        if (const size_t npad = (size_t) (pf_gemm_rows(nt) - nt); npad > 0) {
            const size_t eb = (size_t) c.n_embd * 2, ab = (size_t) c.n_head * HD * 2;   // bytes an fp16 row
            G9_CK(hipMemsetAsync(xn_.as<char>() + nt * eb, 0, npad * eb, st_));
            if (!scratch_alias_) G9_CK(hipMemsetAsync(ao_.as<char>() + nt * ab, 0, npad * ab, st_));
        }
    } else if (gemm)
        launch_mix<0, false, false, false>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c.eps, xn_.p, nullptr, st_);
    else
        launch_mix<0, false, false, true>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_, w4y_direct ? w4y_.as<uint32_t>() : nullptr);
    auto layers = [&] { for (int il = 0; il < c.n_layer; ++il) layer(il, nt, p0, gemm, pf_f16, w4y_direct); };
    auto taps = [&] {
        if (!tap_on_ || taps_.empty() || (rank_ != 0 && !tap_both_)) return;
        tap_n_ = nt; tap_p0_ = p0;
        if (on_tap_rank) on_tap_rank(rank_, tapb_.as<float>(), nt, p0);
        else if (rank_ == 0 && on_tap) on_tap(tapb_.as<float>(), nt, p0);
    };
    if (gr) {   // the layers and the head are the graph; the drafter's ingest comes after it (on every rank)
        const float * lg = nullptr;
        graph_run([&] { layers(); lg = pass_head(nt, lm, nullptr, w4y_direct); });
        taps();
        return lm == 1 ? logits_.as<float>() : logits_n(nt - 1);
    }
    layers();
    taps();
    return pass_head(nt, lm, host, w4y_direct);
}

// ------------------------------------------------------------------ public passes

const float * Glimmer::decode(int32_t token) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.decode(token); });
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(&token, 1, pin_);
    const float * lg = pass(pin_, 1, 1, nullptr);
    ++n_past_; last_n_ = 0;
    return lg;
}

// n[b] tokens of each of ns slots in one pass: the matvecs, norms and the head are a forward_n's of as many columns (a column's bits do not
// depend on the others), the RoPE, the KV rows and the attention each column's own slot's (bat_). A slot's rings are wrapped once, for all of
// its columns, as a forward_n does. No graph (a key for every mix of slots and widths): the kernels take bat_ by value. n_past is as it was.
void Glimmer::batch_pass(const int * slots, const int * n, const int32_t * toks, int ns, bool taps) {
    const GlimmerConfig & c = c_;
    struct End { Glimmer & m; ~End() { m.bat_.n = 0; m.bat_tap_ = false; } } end{*this};
    int nt = 0;
    if (kv_paged_) {
        int prepared = 0;
        try {
            for (int b = 0; b < ns; ++b) {
                paged_prepare_write(slots[b], ss_[slots[b]].n_past, n[b]);
                ++prepared;
            }
        } catch (...) {
            for (int b = 0; b < prepared; ++b) paged_rollback(slots[b], ss_[slots[b]].n_past);
            throw;
        }
    }
    for (int b = 0; b < ns; ++b) {
        SlotState & s = ss_[slots[b]];
        const int ring = swa_ring(s.n_past, n[b], s.sbase);
        lb_window(slots[b], s.n_past, n[b], s.win);
        for (int t = 0; t < n[b]; ++t, ++nt) { bat_.slot[nt] = slots[b]; bat_.pos[nt] = s.n_past + t; bat_.ring[nt] = ring; }
    }
    bat_.n = nt;
    if (lowbit()) { bat_lb_ = bat_; gl_batch_blocks(bat_lb_, gl_lb_blk(c.n_head / c.n_head_kv)); }
    gl_batch_blocks(bat_, BAT_BLK);
    bat_tap_ = taps && tap_on_ && !taps_.empty();
    const bool w4y_direct = all_w4_;   // as pass()
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(toks, nt, pin_);
    upload_rows(pin_, nt);
    launch_mix<0, false, false, true>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
        V(0, "attn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_, w4y_direct ? w4y_.as<uint32_t>() : nullptr);
    for (int il = 0; il < c.n_layer; ++il) layer(il, nt, 0, false, false, w4y_direct);
    pass_head(nt, 2, nullptr, w4y_direct);
    sbase_ = ss_[slot_].sbase; win_ = ss_[slot_].win;
    last_n_ = 0; tap_p0_ = bat_.pos[0];
    tap_n_ = bat_tap_ && (rank_ == 0 || tap_both_) ? nt : 0;
}

// all that can be refused, before anything is launched or counted
void Glimmer::batch_check(const char * what, const int * slots, const int * n, int ns) const {
    const std::string w = std::string("glimmer: ") + what;
    if (ns < 1 || ns > o_.n_slots) throw std::runtime_error(w + " of " + std::to_string(ns) + " slots (1 .. " + std::to_string(o_.n_slots) + ")");
    int nt = 0;
    for (int b = 0; b < ns; ++b) {
        const int s = slots[b], k = n ? n[b] : 1;
        if (s < 0 || s >= o_.n_slots) throw std::runtime_error("glimmer: slot " + std::to_string(s) + " of " + std::to_string(o_.n_slots));
        for (int j = 0; j < b; ++j) if (slots[j] == s) throw std::runtime_error(w + ": slot " + std::to_string(s) + " twice");
        if (k < 1 || k > BMAX || (nt += k) > BMAX) throw std::runtime_error(w + ": 1 .. " + std::to_string(BMAX) + " columns in all, one or more a slot");
        const int p = s == slot_ ? n_past_ : ss_[s].n_past;
        if (p + k > o_.n_ctx) throw std::runtime_error("glimmer: context full (" + std::to_string(o_.n_ctx) + " tokens) in slot " + std::to_string(s));
    }
}

// Where a forward_n column is not decode()'s bits (batch1_ false: G9_GL_W4 other than 1, G9_GL_VERIFY_GEMM, a layer's matrix k_gl_w4 does
// not take), and for one slot, it is a decode() a slot instead: the logits are decode()'s whatever the settings.
void Glimmer::decode_batch(const int * slots, const int32_t * toks, int nb) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.decode_batch(slots, toks, nb); }); return; }
    batch_check("decode_batch", slots, nullptr, nb);
    ss_[slot_] = {n_past_, sbase_, win_};
    vb_ns_ = 0;
    const int was = slot_;
    if (nb == 1 || !batch1_) {
        struct Back { Glimmer & m; int s; ~Back() { m.set_slot(s); } } back{*this, was};
        for (int b = nb - 1; b >= 0; --b) {   // column 0 last: its logits stay in row 0
            set_slot(slots[b]);
            const bool on = tap_on_;
            tap_on_ = on && nb == 1;
            struct Taps { bool & t; bool v; ~Taps() { t = v; } } taps{tap_on_, on};
            decode(toks[b]);
            if (b > 0 && logits_.p) G9_CK(hipMemcpyAsync(logits_.as<float>() + (size_t) b * v_loc_, logits_.p, (size_t) v_loc_ * 4, hipMemcpyDeviceToDevice, st_));
        }
        return;
    }
    int one[MAX_SLOTS];
    std::fill(one, one + nb, 1);
    batch_pass(slots, one, toks, nb, false);
    for (int b = 0; b < nb; ++b) ++ss_[slots[b]].n_past;
    n_past_ = ss_[was].n_past;
}

// batch1_ false: a forward_n a slot, whose rows then go to their places
void Glimmer::verify_batch(const int * slots, const int * n, const int32_t * toks, int ns, bool taps) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.verify_batch(slots, n, toks, ns, taps); }); return; }
    batch_check("verify_batch", slots, n, ns);
    ss_[slot_] = {n_past_, sbase_, win_};
    vb_ns_ = 0;
    if (batch1_) batch_pass(slots, n, toks, ns, taps);
    else {
        struct Back { Glimmer & m; int s; bool on; ~Back() { m.tap_on_ = on; m.set_slot(s); } } back{*this, slot_, tap_on_};
        tap_on_ = false;
        int off = std::accumulate(n, n + ns, 0);
        for (int b = ns - 1; b >= 0; --b) {   // slot 0 last: its rows stay where they are, and no pass writes over a row in its place
            off -= n[b];
            set_slot(slots[b]);
            forward_n(toks + off, n[b]);
            for (int i = n[b] - 1; off > 0 && i >= 0 && logits_.p; --i)
                G9_CK(hipMemcpyAsync(logits_.as<float>() + (size_t) (off + i) * v_loc_, logits_.as<float>() + (size_t) i * v_loc_, (size_t) v_loc_ * 4,
                                     hipMemcpyDeviceToDevice, st_));
        }
        last_n_ = 0; tap_n_ = 0;
    }
    for (int b = 0; b < ns; ++b) { vb_slot_[b] = slots[b]; vb_n_[b] = n[b]; }
    vb_ns_ = ns;
}

void Glimmer::commit_batch(const int * a) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.commit_batch(a); }); return; }
    if (vb_ns_ < 1) throw std::runtime_error("glimmer: commit_batch without a verify_batch");
    for (int b = 0; b < vb_ns_; ++b)
        if (a[b] < 0 || a[b] > vb_n_[b])
            throw std::runtime_error("glimmer: commit_batch " + std::to_string(a[b]) + " of " + std::to_string(vb_n_[b]) + " in slot " + std::to_string(vb_slot_[b]));
    ss_[slot_] = {n_past_, sbase_, win_};
    for (int b = 0; b < vb_ns_; ++b) {
        ss_[vb_slot_[b]].n_past += a[b];
        if (kv_paged_) paged_rollback(vb_slot_[b], ss_[vb_slot_[b]].n_past);
    }
    n_past_ = ss_[slot_].n_past;
    vb_ns_ = 0;
}

const float * Glimmer::step_embd(const float * embd) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.step_embd(embd); });
    const float * lg = pass(embd, 1, 1, nullptr);
    ++n_past_; last_n_ = 0;
    return lg;
}

void Glimmer::forward_n(const int32_t * toks, int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_n(toks, n); }); return; }
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: forward_n of 1 .. 24 tokens");
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(toks, n, pin_);
    pass(pin_, n, 2, nullptr);
    last_n_ = n;
}

void Glimmer::forward_n_embd(const float * rows, int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_n_embd(rows, n); }); return; }
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: forward_n of 1 .. 24 rows");
    pass(rows, n, 2, nullptr);
    last_n_ = n;
}

void Glimmer::commit(int a) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.commit(a); }); return; }
    if (a < 0 || a > last_n_) throw std::runtime_error("glimmer: commit " + std::to_string(a) + " of a forward_n of " + std::to_string(last_n_));
    n_past_ += a; last_n_ = 0;
    if (kv_paged_) paged_rollback(slot_, n_past_);
}

void Glimmer::verify_tree(const GlTreeSpec & tree, int pos0) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.verify_tree(tree, pos0); }); return; }
    if (!tree.valid()) throw std::runtime_error("glimmer: verify_tree: invalid GlTreeSpec");
    if (pos0 >= 0 && pos0 != n_past_)
        throw std::runtime_error("glimmer: verify_tree pos0 " + std::to_string(pos0) + " != n_past " + std::to_string(n_past_));
    static const bool force_kern = env_int("G9_GL_TREE_FORCE_KERNEL", 0) != 0;
    if (!force_kern && tree.is_linear()) {
        forward_n(tree.tok, tree.n_nodes);
        return;
    }
    struct End { Glimmer & m; ~End() { m.tree_.n = 0; } } end{*this};
    tree_ = GlTreeMeta::from(tree);
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(tree.tok, tree.n_nodes, pin_);
    pass(pin_, tree.n_nodes, 2, nullptr);
    last_n_ = tree.n_nodes;
}

void Glimmer::commit_tree(const GlTreeSpec & tree, const int * accepted_nodes, int n_acc, int pos0) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.commit_tree(tree, accepted_nodes, n_acc, pos0); }); return; }
    if (pos0 < 0) pos0 = n_past_;
    if (pos0 != n_past_)
        throw std::runtime_error("glimmer: commit_tree pos0 " + std::to_string(pos0) + " != n_past " + std::to_string(n_past_));
    if (tree.n_nodes != last_n_)
        throw std::runtime_error("glimmer: commit_tree tree.n_nodes " + std::to_string(tree.n_nodes) + " != last verify " + std::to_string(last_n_));
    if (!gl_tree_path_valid(tree, accepted_nodes, n_acc))
        throw std::runtime_error("glimmer: commit_tree: invalid accepted_nodes path");
    if (n_acc > 0) {
        const GlCompactPlan pg = kv_paged_
            ? gl_compact_plan_paged(accepted_nodes, n_acc, pos0, arena_.page_table(slot_).data())
            : gl_compact_plan_global(accepted_nodes, n_acc, pos0);
        const GlCompactPlan ps = gl_compact_plan_swa(accepted_nodes, n_acc, pos0, W_);
        if (pg.n_moves > 0) {
            GlCompactPtrs kp{}, vp{};
            int ng = 0;
            size_t krb = 0, vrb = 0;
            auto flush_g = [&] {
                if (ng > 0) k_gl_compact_kv<<<dim3((unsigned) ng, 2), 256, 0, st_>>>(kp, vp, krb, vrb, pg);
                ng = 0;
            };
            for (int il = 0; il < c_.n_layer; ++il) {
                if (c_.is_swa[il]) continue;
                krb = k_row_bytes(il); vrb = v_row_bytes(il);
                kp.ptr[ng] = (uint8_t *) Kc(il);
                vp.ptr[ng] = (uint8_t *) Vc(il);
                if (++ng == GlCompactPtrs::MAX_L) flush_g();
            }
            flush_g();
            if (lowbit()) {
                const GlCompactPlan pl = gl_compact_plan_lbwin(accepted_nodes, n_acc, pos0, LB_SINK, LB_RING);
                if (pl.n_moves > 0) {
                    const size_t wrb = (size_t) kvrow_ * 2;
                    ng = 0;
                    auto flush_l = [&] {
                        if (ng > 0) k_gl_compact_kv<<<dim3((unsigned) ng, 2), 256, 0, st_>>>(kp, vp, wrb, wrb, pl);
                        ng = 0;
                    };
                    for (int il = 0; il < c_.n_layer; ++il) {
                        if (!lowbit(il)) continue;
                        const KvRotorCache lc = lb_cache(il, slot_);
                        kp.ptr[ng] = (uint8_t *) lc.kf;
                        vp.ptr[ng] = (uint8_t *) lc.vf;
                        if (++ng == GlCompactPtrs::MAX_L) flush_l();
                    }
                    flush_l();
                }
            }
        }
        if (ps.n_moves > 0) {
            GlCompactPtrs kp{}, vp{};
            int ns = 0;
            const size_t srb = swa_q8_ ? (size_t) c_.n_head_kv * GL_SWA_Q8_ROW_BYTES : (size_t) kvrow_ * 2;
            auto flush_s = [&] {
                if (ns > 0) k_gl_compact_kv<<<dim3((unsigned) ns, 2), 256, 0, st_>>>(kp, vp, srb, srb, ps);
                ns = 0;
            };
            for (int il = 0; il < c_.n_layer; ++il) {
                if (!c_.is_swa[il]) continue;
                kp.ptr[ns] = (uint8_t *) Kc(il);
                vp.ptr[ns] = (uint8_t *) Vc(il);
                if (++ns == GlCompactPtrs::MAX_L) flush_s();
            }
            flush_s();
        }
        if (tap_n_ > 0 && !taps_.empty() && (rank_ == 0 || tap_both_)) {
            const GlCompactPlan pt = gl_compact_plan_taps(accepted_nodes, n_acc);
            if (pt.n_moves > 0) {
                const size_t trb = taps_.size() * (size_t) c_.n_embd * 4;
                k_gl_compact_rows<<<16, 256, 0, st_>>>(tapb_.as<uint8_t>(), trb, pt);
            }
            tap_n_ = n_acc;
        }
    }
    n_past_ += n_acc;
    last_n_ = 0;
    if (kv_paged_) paged_rollback(slot_, n_past_);
}

const float * Glimmer::logits_n(int i) const { return logits_.as<float>() + (size_t) i * v_loc_; }

// n rows (host): token ids (toks) or embedding rows (rows), in chunks; committed
const float * Glimmer::prefill_any(const int32_t * toks, const float * rows, int n, float * all_logits) {
    if (n < 1) throw std::runtime_error("glimmer: empty prefill");
    const int E = c_.n_embd;
    const GlPrefillChunkPlan plan = gl_prefill_chunk_plan(n, pf_min_, pm_, NMAX, all_w4_ && w4min_ > 0);
    const int ch = plan.chunk;
    const float * lg = nullptr;
    std::vector<float> buf;
    for (int j0 = 0; j0 < n; j0 += ch) {
        const int nt = std::min(ch, n - j0);
        const float * r;
        if (toks) {
            G9_CK(hipEventSynchronize(pin_ev_));
            embed_host(toks + j0, nt, pin_);
            r = pin_;
        } else r = rows + (size_t) j0 * E;
        const bool lastc = j0 + nt == n;
        const bool use_gemm = plan.chunk_gemm(nt, pf_min_, NMAX);
        lg = pass(r, nt, all_logits ? 2 : lastc ? 1 : 0, all_logits ? all_logits + (size_t) j0 * c0_.n_vocab : nullptr, use_gemm);
        n_past_ += nt;
    }
    last_n_ = 0;
    lb_keep();
    if (gemm_) gemm_->end_prefill();
    return lg;
}

const float * Glimmer::prefill(const int32_t * toks, int n, float * all_logits) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.prefill(toks, n, (r.rank_ == 0 || r.lm_split_) ? all_logits : nullptr); });
    return prefill_any(toks, nullptr, n, all_logits);
}

const float * Glimmer::prefill_embd(const float * rows, int n, float * all_logits) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.prefill_embd(rows, n, (r.rank_ == 0 || r.lm_split_) ? all_logits : nullptr); });
    return prefill_any(nullptr, rows, n, all_logits);
}

// ------------------------------------------------------------------ logits out

void Glimmer::row_to_host(const float * row, float * out) const {
    if (lm_split_ && ts_ && !ts_->inside) {
        const int row_idx = (int) ((row - logits_.as<float>()) / v_loc_);
        GlTsGroup & g = *ts_;
        std::vector<std::vector<float>> tmp(ranks_ - 1, std::vector<float>((size_t) v_loc_));   // not into out from several cards at once: pass_head
        for (int r = 1; r < ranks_; ++r) {
            const Glimmer * p = g.peers[r - 1].get();
            float * dst = tmp[r - 1].data();
            g.workers[r - 1]->post([p, row_idx, dst] {
                G9_CK(hipMemcpyAsync(dst, p->logits_n(row_idx), (size_t) p->v_loc_ * 4, hipMemcpyDeviceToHost, p->st_));
                G9_CK(hipStreamSynchronize(p->st_));
            });
        }
        G9_CK(hipSetDevice(dev_));
        G9_CK(hipMemcpyAsync(out + v_off_, logits_n(row_idx), (size_t) v_loc_ * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        if (std::exception_ptr e = g.wait()) std::rethrow_exception(e);
        for (int r = 1; r < ranks_; ++r) memcpy(out + at(r).v_off_, tmp[r - 1].data(), (size_t) v_loc_ * 4);
        return;
    }
    G9_CK(hipMemcpyAsync(out, row, (size_t) v_loc_ * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

void Glimmer::argmax_local(int n, int32_t * ids, float * vals) {
    k_gl_argmax<<<n, 1024, 0, st_>>>(logits_.as<float>(), v_loc_, (int) v_off_, amax_.as<int>(), vals ? amax_val_.as<float>() : nullptr);
    G9_CK(hipMemcpyAsync(amax_h_, amax_.p, (size_t) n * 4, hipMemcpyDeviceToHost, st_));
    if (vals) G9_CK(hipMemcpyAsync(amax_val_h_, amax_val_.p, (size_t) n * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    for (int i = 0; i < n; ++i) {
        ids[i] = amax_h_[i];
        if (vals) vals[i] = amax_val_h_[i];
    }
}

void Glimmer::argmax_rows(int n, int32_t * ids) {
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: argmax_rows of 1 .. 24 rows");
    if (lm_split_ && ts_fan()) {
        int32_t id[G9_MAX_CARDS][NMAX];
        float v[G9_MAX_CARDS][NMAX];
        ts_each([&](int r, Glimmer & g) { g.argmax_local(n, id[r], v[r]); });
        for (int i = 0; i < n; ++i) {
            int b = 0;
            for (int r = 1; r < ranks_; ++r) if (v[r][i] > v[b][i] || (v[r][i] == v[b][i] && id[r][i] < id[b][i])) b = r;
            ids[i] = id[b][i];
        }
        return;
    }
    argmax_local(n, ids, nullptr);
}

void Glimmer::topk_local(const float * src, int nrows, int K, int32_t * ids, float * vals) {
    const int V = (int) v_loc_;
    const int nb = tk_nb_, m = nb * K;
    const int64_t p1s = (int64_t) nb * 64;
    float * cv = tkv_.as<float>();
    int * ci = tki_.as<int>();
    float * fv = cv + (size_t) NMAX * p1s;
    int * fi = ci + (size_t) NMAX * p1s;
    k_gl_topk<4><<<dim3((unsigned) nb, (unsigned) nrows), 1024, 0, st_>>>(src, nullptr, V, V, (int) v_off_, K, cv, ci, p1s);
    if (m <= 4096)
        k_gl_topk<4><<<dim3(1, (unsigned) nrows), 1024, 0, st_>>>(cv, ci, p1s, m, 0, K, fv, fi, K);
    else
        k_gl_topk<16><<<dim3(1, (unsigned) nrows), 1024, 0, st_>>>(cv, ci, p1s, m, 0, K, fv, fi, K);
    const size_t bytes = (size_t) nrows * K * 4;
    G9_CK(hipMemcpyAsync(tkv_h_, fv, bytes, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(tki_h_, fi, bytes, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    memcpy(vals, tkv_h_, bytes);
    memcpy(ids, tki_h_, bytes);
}

void Glimmer::topk_rows(const float * src, int nrows, int K, int32_t * ids, float * vals) {
    if (K < 1 || K > 64) throw std::runtime_error("glimmer: top-k of 1 .. 64");
    if (nrows < 1) return;
    if (nrows > NMAX) {
        const int64_t stride = v_loc_;
        for (int r = 0; r < nrows; r += NMAX) {
            const int m = std::min(NMAX, nrows - r);
            topk_rows(src + (size_t) r * stride, m, K, ids + (size_t) r * K, vals + (size_t) r * K);
        }
        return;
    }
    if (lm_split_ && ts_fan() && src >= logits_.as<float>() && src < logits_.as<float>() + (size_t) NMAX * v_loc_) {
        const int row0 = (int) ((src - logits_.as<float>()) / v_loc_);
        const size_t m = (size_t) nrows * K;
        std::vector<int32_t> id(ranks_ * m);
        std::vector<float> v(ranks_ * m);
        ts_each([&](int r, Glimmer & g) { g.topk_local(g.logits_n(row0), nrows, K, id.data() + r * m, v.data() + r * m); });
        for (int row = 0; row < nrows; ++row) {   // merge the ranks' lists, each largest first
            size_t at[G9_MAX_CARDS];
            for (int r = 0; r < ranks_; ++r) at[r] = r * m + (size_t) row * K;
            const auto left = [&](int r) { return at[r] < r * m + (size_t) (row + 1) * K; };
            for (int k = 0; k < K; ++k) {
                int b = 0;
                while (!left(b)) ++b;
                for (int r = b + 1; r < ranks_; ++r)
                    if (left(r) && !(v[at[b]] > v[at[r]] || (v[at[b]] == v[at[r]] && id[at[b]] < id[at[r]]))) b = r;
                ids[row * K + k] = id[at[b]]; vals[row * K + k] = v[at[b]]; ++at[b];
            }
        }
        return;
    }
    topk_local(src, nrows, K, ids, vals);
}

void Glimmer::topk_to_host(int K, int32_t * ids, float * vals) { topk_rows(logits_.as<float>(), 1, K, ids, vals); }

void Glimmer::lm_head_local(int rank, const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st) {
    if (rank > 0) {
        if (!ts_ || rank >= ranks_) throw std::runtime_error("glimmer: lm_head_local: no rank " + std::to_string(rank));
        ts_->peers[rank - 1]->lm_head_local(0, d_h, hq8, n, d_out, ld, st);
        return;
    }
    if (!lm_) throw std::runtime_error("glimmer: lm_head_local on a rank without the lm head");
    if (n < 1) return;
    if (!st) st = st_;
    const int64_t E = c0_.n_embd, V = v_loc_;
    if (ld <= 0) ld = V;
    if (!lm_->quant()) { mv_f32(*lm_, 0, d_h, E, d_out, ld, n, st); return; }
    if (use_w4(*lm_, n)) {
        const DevMat * w1 = lm_;
        if (gl_w4_use_f16() && d_h && lm_->L.type != GGML_TYPE_Q4_K) {
            gl_w4_mv_f32(&w1, 1, d_h, &d_out, &ld, n, st, lmw4y_);
            return;
        }
        if (!hq8) {
            if (n > lmq8_rows_) { lmq8_.alloc((size_t) n * q8_bytes(E)); lmq8_rows_ = n; }
            quantize_q8_1(d_h, lmq8_.p, E, n, st);
            hq8 = lmq8_.p;
        }
        gl_w4_mv(&w1, 1, hq8, &d_out, &ld, n, st, lmw4y_);
        return;
    }
    if (!hq8) {
        if (n > lmq8_rows_) { lmq8_.alloc((size_t) n * q8_bytes(E)); lmq8_rows_ = n; }
        quantize_q8_1(d_h, lmq8_.p, E, n, st);
        hq8 = lmq8_.p;
    }
    mv_q8(*lm_, 0, hq8, E / QK8, d_out, ld, n, st);
}

void Glimmer::lm_head_local_y(int rank, const uint32_t * ylg, int n, float * d_out, int64_t ld, hipStream_t st) {
    if (rank > 0) {
        if (!ts_ || rank >= ranks_) throw std::runtime_error("glimmer: lm_head_local_y: no rank " + std::to_string(rank));
        ts_->peers[rank - 1]->lm_head_local_y(0, ylg, n, d_out, ld, st);
        return;
    }
    if (!lm_) throw std::runtime_error("glimmer: lm_head_local_y on a rank without the lm head");
    if (n < 1) return;
    if (!st) st = st_;
    if (ld <= 0) ld = v_loc_;
    const DevMat * w1 = lm_;
    gl_w4_mv_y(&w1, 1, ylg, &d_out, &ld, n, st);
}

void Glimmer::lm_head_raw(const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st) {
    if (rank_ != 0 || !lm_) throw std::runtime_error("glimmer: lm_head_raw on a rank without the lm head");
    if (n < 1) return;
    if (!st) st = st_;
    const int64_t E = c0_.n_embd, V = c0_.n_vocab;
    if (ld <= 0) ld = V;
    if (!lm_split_) {
        lm_head_local(0, d_h, hq8, n, d_out, ld, st);
        return;
    }
    G9_CK(hipSetDevice(dev_));
    // fallback when lm_head is tensor-split but a single-card caller (e.g. non-split DFlash-2) asks for full [n][V] on card 0:
    // run the ranks' parts in parallel and copy those of the ranks past 0 into d_out + v_off_.
    if (!hq8) {
        if (n > lmq8_rows_) { lmq8_.alloc((size_t) n * q8_bytes(E)); lmq8_rows_ = n; }
        quantize_q8_1(d_h, lmq8_.p, E, n, st);
        hq8 = lmq8_.p;
    }
    const size_t qbytes = (size_t) n * q8_bytes(E);
    bool need_host = false;
    for (int r = 1; r < ranks_; ++r) if (!at(r).lm_p2p_) { need_host = true; break; }
    if (need_host) {
        if (lmq8_h_cap_ < qbytes) {
            G9_CK(hipStreamSynchronize(st));
            if (lmq8_h_) { (void) hipHostFree(lmq8_h_); lmq8_h_ = nullptr; lmq8_h_cap_ = 0; }
            const size_t cap = std::max(qbytes, (size_t) NMAX * q8_bytes(E));
            G9_CK(hipHostMalloc(&lmq8_h_, cap, hipHostMallocPortable));
            lmq8_h_cap_ = cap;
        }
        for (int r = 1; r < ranks_; ++r) {
            Glimmer & p = *ts_->peers[r - 1];
            if (p.lm_p2p_) continue;
            const size_t pbytes = (size_t) n * p.v_loc_ * 4;
            if (p.lmraw_h_cap_ < pbytes) {
                G9_CK(hipStreamSynchronize(st));
                G9_CK(hipSetDevice(p.dev_));
                G9_CK(hipStreamSynchronize(p.st_));
                G9_CK(hipSetDevice(dev_));
                if (p.lmraw_h_) { (void) hipHostFree(p.lmraw_h_); p.lmraw_h_ = nullptr; p.lmraw_h_cap_ = 0; }
                const size_t cap = std::max(pbytes, (size_t) NMAX * p.v_loc_ * 4);
                G9_CK(hipHostMalloc((void **) &p.lmraw_h_, cap, hipHostMallocPortable));
                p.lmraw_h_cap_ = cap;
            }
        }
        G9_CK(hipMemcpyAsync(lmq8_h_, hq8, qbytes, hipMemcpyDeviceToHost, st));
    }
    const float * part[G9_MAX_CARDS] = {};
    hipEvent_t ev[G9_MAX_CARDS] = {};   // [0]: hq8 is there; [r]: rank r's part is
    G9_CK(hipEventCreateWithFlags(&ev[0], hipEventDisableTiming | hipEventReleaseToSystem));
    G9_CK(hipEventRecord(ev[0], st));
    ts_each([&](int r, Glimmer & p) {
        if (r == 0) { lm_head_local(0, d_h, hq8, n, d_out, ld, st); return; }
        G9_CK(hipSetDevice(p.dev_));
        G9_CK(hipStreamWaitEvent(p.st_, ev[0], 0));
        if (n > p.lmq8_rows_) { p.lmq8_.alloc(qbytes); p.lmq8_rows_ = n; }
        if (p.lm_p2p_) G9_CK(hipMemcpyPeerAsync(p.lmq8_.p, p.dev_, hq8, dev_, qbytes, p.st_));
        else G9_CK(hipMemcpyAsync(p.lmq8_.p, lmq8_h_, qbytes, hipMemcpyHostToDevice, p.st_));
        const size_t need = (size_t) std::max(n, NMAX) * p.v_loc_ * 4;
        if (p.lmraw_.n < need) p.lmraw_.alloc(need);
        float * out = p.lmraw_.as<float>();
        p.lm_head_local(0, nullptr, p.lmq8_.p, n, out, p.v_loc_, p.st_);
        part[r] = out;
        if (!p.lm_p2p_) G9_CK(hipMemcpyAsync(p.lmraw_h_, out, (size_t) n * p.v_loc_ * 4, hipMemcpyDeviceToHost, p.st_));
        G9_CK(hipEventCreateWithFlags(&ev[r], hipEventDisableTiming | hipEventReleaseToSystem));
        G9_CK(hipEventRecord(ev[r], p.st_));
    });
    G9_CK(hipSetDevice(dev_));
    for (int r = 1; r < ranks_; ++r) {
        const Glimmer & p = at(r);
        G9_CK(hipStreamWaitEvent(st, ev[r], 0));
        if (p.lm_p2p_)
            G9_CK(hipMemcpy2DAsync(d_out + p.v_off_, (size_t) ld * 4, part[r], (size_t) p.v_loc_ * 4, (size_t) p.v_loc_ * 4, n, hipMemcpyDefault, st));
        else
            G9_CK(hipMemcpy2DAsync(d_out + p.v_off_, (size_t) ld * 4, p.lmraw_h_, (size_t) p.v_loc_ * 4, (size_t) p.v_loc_ * 4, n, hipMemcpyHostToDevice, st));
    }
    for (int r = 0; r < ranks_; ++r) {
        G9_CK(hipSetDevice(at(r).dev_));
        G9_CK(hipEventDestroy(ev[r]));
    }
    G9_CK(hipSetDevice(dev_));
}

#include "glimmer_vision_gpu.inc"   // the vision tower on a card (G9_VISION_GPU)

} // namespace g9
