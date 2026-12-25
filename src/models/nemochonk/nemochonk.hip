// NemoChonk-Nano-95B-A7B-Preview (arch "nemochonk") forward pass for gfx900 (MI25).
// Implements:
//   - 3-stream wide residual (hc_mult = 3, shortcut MoE ordering)
//   - Full dual-MI25 Trunk Tensor-Split (GDP by heads, MQA Q/O by heads, dense & shared FFN by hidden dim,
//     output.weight by vocab rows) -> ~2.28 GB trunk/card, freeing ~1.8 GiB HBM2/card for ~59% expert residency!
//   - Gated DeltaProduct (GDP: 24 heads [12/card], d_k=128, d_v=64, P=3 Householder steps, fused L2-norm+gate+RMSNorm)
//   - NoPE Sparse-MQA (16 Q [8/card] / 1 KV x 256, scale 1/16) + 4-head Lightning Indexer (exact GPU top-2048)
//   - Clamped ReLU^2 FFN (16 * tanh(relu(x) / 16))^2 for dense, shared, and routed experts
//   - gfx900 mv9 fast multi-matrix Q8_0 matvecs + HIP Decode Graphs (DGraphs) on both cards
//   - Bundled HBM2 + mapped zero-copy GTT MXFP4 ExpCache with zero-LDS pk_vperm (v_perm_b32 + v_pk_fma_f16)
//     and dynamic decaying-LFU promotion (graph-compatible via fixed-address HBM2 pointer tables).

#include "nemochonk.h"
#include "dgraph.h"
#include "gemm.h"
#include "mv.h"
#ifdef G9_GFX900
#include "mv_gfx900.h"
#endif
#include "repack.h"
#include <hip/hip_fp16.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g9 {

namespace {

struct ScopedDev {
    int prev = 0;
    explicit ScopedDev(int dev) {
        G9_CK(hipGetDevice(&prev));
        if (prev != dev) G9_CK(hipSetDevice(dev));
    }
    ~ScopedDev() { (void) hipSetDevice(prev); }
};

// ---- Aligned 4-block MXFP4 ("MX4") layout: 128 weights = 4 blocks = 17 dwords/lane = 4,352 B/sb ----
constexpr size_t MX4_SB_BYTES = 17 * 256;

static size_t mx4_mat_bytes(int K, int N) {
    return (size_t) (N / 64) * (size_t) (K / 128) * MX4_SB_BYTES;
}

static void repack_mxfp4_slice(const uint8_t * raw_mat, int full_K, int row0, int k0, int K, int N, uint8_t * dst) {
    const size_t full_rb = (size_t) (full_K / 32) * 17;
    const size_t k0_bytes = (size_t) (k0 / 32) * 17;
    const int nsb = K / 128;
    const int nrg = N / 64;
    const size_t rg_bytes = (size_t) nsb * MX4_SB_BYTES;
    for (int rg = 0; rg < nrg; ++rg) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t * sbp = dst + (size_t) rg * rg_bytes + (size_t) sb * MX4_SB_BYTES;
            uint4 * q0 = (uint4 *) (sbp + 0 * 1024);
            uint4 * q1 = (uint4 *) (sbp + 1 * 1024);
            uint4 * q2 = (uint4 *) (sbp + 2 * 1024);
            uint4 * q3 = (uint4 *) (sbp + 3 * 1024);
            uint32_t * ep = (uint32_t *) (sbp + 4 * 1024);
            for (int lane = 0; lane < 64; ++lane) {
                const uint8_t * row = raw_mat + (size_t) (row0 + rg * 64 + lane) * full_rb + k0_bytes + (size_t) (sb * 4) * 17;
                uint32_t e4 = 0;
                uint4 qs[4];
                for (int b = 0; b < 4; ++b) {
                    const uint8_t * blk = row + b * 17;
                    e4 |= ((uint32_t) blk[0]) << (8 * b);
                    memcpy(&qs[b], blk + 1, 16);
                }
                q0[lane] = qs[0];
                q1[lane] = qs[1];
                q2[lane] = qs[2];
                q3[lane] = qs[3];
                ep[lane] = e4;
            }
        }
    }
}

// ---- Device helpers ----
static __device__ __forceinline__ float e8m0_to_f32(uint8_t x) {
    const uint32_t bits = (uint32_t) x << 23;   // x = 0: 2^-127, the denormal 0x00400000 (below every other x's bits)
    return __uint_as_float(bits > 0x00400000u ? bits : 0x00400000u);
}

static __device__ __forceinline__ __half2 pk_fma_f16(__half2 a, __half2 b, __half2 c) {
    __half2 r;
    asm("v_pk_fma_f16 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

static __device__ __forceinline__ uint32_t e2m1_hi4(uint32_t nib4) {
    const uint32_t hi = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, nib4 & 0x07070707u);
    return hi | ((nib4 & 0x08080808u) << 4);
}

static __device__ __forceinline__ float clamp_relu_sqr(float x, float c, float inv_c) {
    if (x <= 0.0f) return 0.0f;
    const float r = c > 0.0f ? c * tanhf(x * inv_c) : x;
    return r * r;
}

static __device__ __forceinline__ float wave_sum64(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

static __device__ __forceinline__ float block_sum256(float v, float * sh4) {
    v = wave_sum64(v);
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    if (lane == 0) sh4[wave] = v;
    __syncthreads();
    return (sh4[0] + sh4[1]) + (sh4[2] + sh4[3]);
}

// ---- Kernels (100% graph-safe: no per-token host-varying args) ----

// Pre-replay 1-thread setup: updates device pos and mv9 step base
__global__ void k_nemo_step_prep(int * __restrict__ d_pos, int pos, int * __restrict__ m9_step, int m9_base) {
    *d_pos = pos;
    if (m9_step) *m9_step = m9_base;
}

// Init 3-stream residual from mapped pinned host embedding
__global__ void k_nemo_init_streams(const float * __restrict__ emb, float * __restrict__ streams, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        const float v = emb[i];
        streams[i] = v;
        streams[D + i] = v;
        streams[2 * D + i] = v;
    }
}

// Read 3-stream weighted sum + RMSNorm
__global__ void __launch_bounds__(256)
k_nemo_hc_read(const float * __restrict__ streams, const float * __restrict__ w3,
               const float * __restrict__ norm_w, float * __restrict__ out, int D, float eps) {
    __shared__ float sh[4];
    const float w0 = w3[0], w1 = w3[1], w2 = w3[2];
    const float * s0 = streams;
    const float * s1 = streams + D;
    const float * s2 = streams + 2 * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = w0 * s0[i] + w1 * s1[i] + w2 * s2[i];
        out[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum256(ss, sh) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += 256) out[i] = out[i] * inv * norm_w[i];
}

// Fused 3-stream write with optional cross-card PCIe sum of `upd` (D=3072) + optional `+ extra` (e.g. lat_up_out).
// 1 block, 256 threads (12 iterations/thread for D=3072) -> lock-free single-block exchange, 100% graph-safe!
__global__ void __launch_bounds__(256)
k_nemo_hc_write(float * __restrict__ streams, const float * __restrict__ mix,
                const float * __restrict__ w3, const float * __restrict__ upd,
                const float * __restrict__ extra, int D, int xchg_stride,
                float * __restrict__ mine, const float * __restrict__ other,
                int * __restrict__ fm, const int * __restrict__ fo,
                int * __restrict__ d_seq, int * __restrict__ err, unsigned long long lim) {
    const int tid = threadIdx.x;
    const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
    const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
    const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
    const float w0 = w3[0], w1 = w3[1], w2 = w3[2];

    if (mine) {
        __shared__ int sh_seq;
        if (tid == 0) { const int sq = *d_seq + 1; *d_seq = sq; sh_seq = sq; }
        __syncthreads();
        const int seq = sh_seq;
        const int slot = seq & 1;
        float * mptr = mine + (size_t) slot * xchg_stride;
        const float * optr = other + (size_t) slot * xchg_stride;
        for (int i = tid; i < D; i += 256) mptr[i] = upd[i];
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(fm + slot * 16, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(fo + slot * 16, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq < 0) {
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > lim) { atomicAdd(err, 1); break; }
            }
        }
        __syncthreads();
        __threadfence_system();
        for (int i = tid; i < D; i += 256) {
            float u = upd[i] + optr[i];
            if (extra) u += extra[i];
            const float x0 = streams[i], x1 = streams[D + i], x2 = streams[2 * D + i];
            streams[i]         = m0 * x0 + m1 * x1 + m2 * x2 + w0 * u;
            streams[D + i]     = m3 * x0 + m4 * x1 + m5 * x2 + w1 * u;
            streams[2 * D + i] = m6 * x0 + m7 * x1 + m8 * x2 + w2 * u;
        }
    } else {
        for (int i = tid; i < D; i += 256) {
            const float u = extra ? (upd[i] + extra[i]) : upd[i];
            const float x0 = streams[i], x1 = streams[D + i], x2 = streams[2 * D + i];
            streams[i]         = m0 * x0 + m1 * x1 + m2 * x2 + w0 * u;
            streams[D + i]     = m3 * x0 + m4 * x1 + m5 * x2 + w1 * u;
            streams[2 * D + i] = m6 * x0 + m7 * x1 + m8 * x2 + w2 * u;
        }
    }
}

// Causal depthwise conv1d (kernel=4) + SiLU over C local channels (8448/card on 2 cards, 16896 on 1 card)
__global__ void k_nemo_conv_silu(const float * __restrict__ qkv, float * __restrict__ state,
                                 const float * __restrict__ w, float * __restrict__ out, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float * st = state + c * 3;
    const float * wc = w + c * 4;
    const float x0 = st[0], x1 = st[1], x2 = st[2], x3 = qkv[c];
    st[0] = x1; st[1] = x2; st[2] = x3;
    const float s = wc[0] * x0 + wc[1] * x1 + wc[2] * x2 + wc[3] * x3;
    out[c] = s / (1.0f + expf(-s));
}

// Fused Gated DeltaProduct (GDP) step for H_loc heads (12/card on 2 cards, 24 on 1 card)
__global__ void __launch_bounds__(256)
k_nemo_gdp_step(const float * __restrict__ mixed, const float * __restrict__ gate,
                const float * __restrict__ alpha, const float * __restrict__ beta_raw,
                const float * __restrict__ ssm_a, const float * __restrict__ ssm_dt_b,
                const float * __restrict__ ssm_norm, float * __restrict__ state,
                float * __restrict__ out, int H, float decay_min, float eps_rms) {
    constexpr int D = 128, V = 64, P = 3;
    __shared__ float sh_q[D];
    __shared__ float sh_k[P][D];
    __shared__ float sh_out[V];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;

    // 1. Load & L2-normalize q[h][0..127] and k[p=0..2][h][0..127] (eps = 1e-6f)
    {
        const int wave = tid >> 6, lane = tid & 63;
        const float * src = (wave == 0)
            ? (mixed + h * D)
            : (mixed + (H + (wave - 1) * H + h) * D);
        const float v0 = src[lane];
        const float v1 = src[lane + 64];
        const float ss = wave_sum64(v0 * v0 + v1 * v1);
        const float inv = rsqrtf(ss + 1e-6f);
        if (wave == 0) {
            sh_q[lane] = v0 * inv;
            sh_q[lane + 64] = v1 * inv;
        } else {
            sh_k[wave - 1][lane] = v0 * inv;
            sh_k[wave - 1][lane + 64] = v1 * inv;
        }
    }
    __syncthreads();

    // 2. Compute g[h] and beta[0..2][h]
    const float x_dt = alpha[h] + ssm_dt_b[h];
    const float sp = x_dt > 20.0f ? x_dt : log1pf(expf(x_dt));
    float g_h = sp * ssm_a[h];
    if (decay_min < 0.0f) g_h = fminf(0.0f, fmaxf(decay_min, g_h));
    const float g0 = expf(g_h);
    const float betas[3] = {
        1.0f / (1.0f + expf(-beta_raw[0 * H + h])),
        1.0f / (1.0f + expf(-beta_raw[1 * H + h])),
        1.0f / (1.0f + expf(-beta_raw[2 * H + h]))
    };

    // 3. Load S[h][j][0..127]: j = tid >> 2, lan = tid & 3, 32 i-elements per thread
    const int j = tid >> 2;
    const int lan = tid & 3;
    float * S_row = state + ((size_t) h * V + j) * D;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = S_row[r * 4 + lan];

    const float * val_base = mixed + 4 * H * D;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const float gv = (p == 0) ? g0 : 1.0f;
        const float bv = betas[p];
        const float vj = val_base[(p * H + h) * V + j];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kv = fmaf(s[r], sh_k[p][r * 4 + lan], kv);
        kv += __shfl_xor(kv, 1, 64);
        kv += __shfl_xor(kv, 2, 64);
        const float delta = (vj - gv * kv) * bv;
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = fmaf(sh_k[p][r * 4 + lan], delta, gv * s[r]);
    }

    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        S_row[r * 4 + lan] = s[r];
        o = fmaf(s[r], sh_q[r * 4 + lan], o);
    }
    o += __shfl_xor(o, 1, 64);
    o += __shfl_xor(o, 2, 64);
    if (lan == 0) {
        const float gv = gate[h * V + j];
        const float sg = gv / (1.0f + expf(-gv));
        sh_out[j] = o * 0.08838834764831844f * sg;   // 1/sqrt(128) * silu(gate)
    }
    __syncthreads();

    if (tid < V) {
        const float v = sh_out[tid];
        const float ss = wave_sum64(v * v);
        const float inv = rsqrtf(ss * (1.0f / (float) V) + eps_rms);
        out[h * V + tid] = v * inv * ssm_norm[h * V + tid];
    }
}

// Graph-safe LayerNorm (LLM_NORM): writes either out_f (if != nullptr) or out_h_base + (*d_pos) * N (if != nullptr)
__global__ void __launch_bounds__(256)
k_nemo_layernorm(const float * __restrict__ x, const float * __restrict__ w,
                 const float * __restrict__ b, float * __restrict__ out_f,
                 __half * __restrict__ out_h_base, const int * __restrict__ d_pos, int N, float eps) {
    __shared__ float sh[4];
    float s = 0.0f;
    for (int i = threadIdx.x; i < N; i += 256) s += x[i];
    const float mean = block_sum256(s, sh) / (float) N;
    float vv = 0.0f;
    for (int i = threadIdx.x; i < N; i += 256) {
        const float d = x[i] - mean;
        vv = fmaf(d, d, vv);
    }
    const float inv = rsqrtf(block_sum256(vv, sh) / (float) N + eps);
    __half * out_h = out_h_base ? (out_h_base + (size_t) (*d_pos) * N) : nullptr;
    for (int i = threadIdx.x; i < N; i += 256) {
        const float y = (x[i] - mean) * inv * w[i] + b[i];
        if (out_f) out_f[i] = y;
        if (out_h) out_h[i] = __float2half(y);
    }
}

__global__ void k_nemo_store_kv_f16(const float * __restrict__ k, const float * __restrict__ v,
                                    __half * __restrict__ kc, __half * __restrict__ vc,
                                    const int * __restrict__ d_pos, int D) {
    const int i = threadIdx.x;
    if (i < D) {
        const size_t off = (size_t) (*d_pos) * D + i;
        kc[off] = __float2half(k[i]);
        vc[off] = __float2half(v[i]);
    }
}

// Indexer weights: iw[h] = dot(proj[h], x) / sqrt(4 * 128), Grid=4, Block=256
__global__ void __launch_bounds__(256)
k_nemo_idx_proj(const float * __restrict__ proj, const float * __restrict__ x,
                float * __restrict__ iw, int D, float inv_scale) {
    __shared__ float sh[4];
    const float * pr = proj + (size_t) blockIdx.x * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) s = fmaf(pr[i], x[i], s);
    const float tot = block_sum256(s, sh);
    if (threadIdx.x == 0) iw[blockIdx.x] = tot * inv_scale;
}

// Graph-safe Indexer score kernel: fixed grid (256 blocks x 4 waves = 1024 waves) striding over 0 .. *d_pos
__global__ void __launch_bounds__(256)
k_nemo_idx_score(const float * __restrict__ iq, const float * __restrict__ iw,
                 const __half * __restrict__ ik_cache, float * __restrict__ scores, const int * __restrict__ d_pos) {
    __shared__ float sh_q[4][128];
    __shared__ float sh_w[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    for (int i = tid; i < 512; i += 256) sh_q[i >> 7][i & 127] = iq[i];
    if (tid < 4) sh_w[tid] = iw[tid];
    __syncthreads();

    const int n_kv = *d_pos + 1;
    const int stride = gridDim.x * 4;
    for (int t = blockIdx.x * 4 + wave; t < n_kv; t += stride) {
        const __half * ik = ik_cache + (size_t) t * 128;
        const float k0 = __half2float(ik[lane]);
        const float k1 = __half2float(ik[lane + 64]);
        float tot = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float d = wave_sum64(sh_q[h][lane] * k0 + sh_q[h][lane + 64] * k1);
            if (d > 0.0f) tot = fmaf(sh_w[h], d, tot);
        }
        if (lane == 0) scores[t] = tot;
    }
}

static __device__ __forceinline__ uint32_t f32_to_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Graph-safe exact GPU top-K selection (K=2048) via uint64_t overflow-free binary search
__global__ void __launch_bounds__(256)
k_nemo_idx_topk(const float * __restrict__ scores, const int * __restrict__ d_pos, int topk, int * __restrict__ out_idx) {
    __shared__ uint32_t sh_cnt[4];
    __shared__ uint32_t sh_pos;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n_kv = *d_pos + 1;

    uint64_t lo = 0ULL, hi = 0xFFFFFFFFULL;
    for (int bit = 0; bit < 32; ++bit) {
        const uint64_t mid = (lo + hi + 1ULL) >> 1;
        uint32_t c = 0;
        for (int t = tid; t < n_kv; t += 256) c += ((uint64_t) f32_to_key(scores[t]) >= mid) ? 1u : 0u;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) c += __shfl_xor(c, o, 64);
        if (lane == 0) sh_cnt[wave] = c;
        __syncthreads();
        const uint32_t tot = (sh_cnt[0] + sh_cnt[1]) + (sh_cnt[2] + sh_cnt[3]);
        if ((int) tot >= topk) lo = mid;
        else hi = mid - 1ULL;
        __syncthreads();
    }
    const uint32_t thresh = (uint32_t) lo;
    if (tid == 0) sh_pos = 0u;
    __syncthreads();
    for (int t = tid; t < n_kv; t += 256) {
        if (f32_to_key(scores[t]) > thresh) {
            const uint32_t p = atomicAdd(&sh_pos, 1u);
            if ((int) p < topk) out_idx[p] = t;
        }
    }
    __syncthreads();
    for (int t = tid; t < n_kv; t += 256) {
        if (f32_to_key(scores[t]) == thresh) {
            const uint32_t p = atomicAdd(&sh_pos, 1u);
            if ((int) p < topk) out_idx[p] = t;
        }
    }
}

// Graph-safe NoPE MQA (n_head_loc Q heads, 1 KV head, D=256, scale=1/16)
__global__ void __launch_bounds__(256)
k_nemo_mqa(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
           const int * __restrict__ idx, const int * __restrict__ d_pos, int fixed_len, float scale, float * __restrict__ out) {
    constexpr int D = 256;
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][D];

    const int h = blockIdx.x;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int len = idx ? fixed_len : (*d_pos + 1);
    const float * qh = q + h * D;
    const float q0 = qh[lane + 0];
    const float q1 = qh[lane + 64];
    const float q2 = qh[lane + 128];
    const float q3 = qh[lane + 192];

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int j = wave; j < len; j += 4) {
        const int t = idx ? idx[j] : j;
        const __half * kt = kc + (size_t) t * D;
        const __half * vt = vc + (size_t) t * D;
        float dot = q0 * __half2float(kt[lane + 0])
                  + q1 * __half2float(kt[lane + 64])
                  + q2 * __half2float(kt[lane + 128])
                  + q3 * __half2float(kt[lane + 192]);
        const float sc = wave_sum64(dot) * scale;
        const float m_new = fmaxf(m_val, sc);
        const float alpha = expf(m_val - m_new);
        const float w = expf(sc - m_new);
        l_val = l_val * alpha + w;
        o0 = o0 * alpha + w * __half2float(vt[lane + 0]);
        o1 = o1 * alpha + w * __half2float(vt[lane + 64]);
        o2 = o2 * alpha + w * __half2float(vt[lane + 128]);
        o3 = o3 * alpha + w * __half2float(vt[lane + 192]);
        m_val = m_new;
    }

    if (lane == 0) { sh_m[wave] = m_val; sh_l[wave] = l_val; }
    sh_o[wave][lane + 0] = o0;
    sh_o[wave][lane + 64] = o1;
    sh_o[wave][lane + 128] = o2;
    sh_o[wave][lane + 192] = o3;
    __syncthreads();

    const float m_all = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
    float l_all = 0.0f, acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sh_l[w] > 0.0f) {
            const float f = expf(sh_m[w] - m_all);
            l_all += sh_l[w] * f;
            acc += sh_o[w][tid] * f;
        }
    }
    out[h * D + tid] = l_all > 0.0f ? (acc / l_all) : 0.0f;
}

__global__ void k_nemo_relu_sqr_clamp(float * __restrict__ x, int N, float c, float inv_c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] = clamp_relu_sqr(x[i], c, inv_c);
}

// Router top-10 of 512 experts (1 block, 512 threads) + atomic hit counter update
__global__ void __launch_bounds__(512)
k_nemo_router512(const float * __restrict__ logits, const float * __restrict__ bias,
                 int * __restrict__ ids, float * __restrict__ wts, uint32_t * __restrict__ hits,
                 int n_exp, int topk, bool bias_on_logits, bool norm_w, float scale) {
    __shared__ float sh_sel[512];
    __shared__ float sh_prob[512];
    const int tid = threadIdx.x;
    if (tid < n_exp) {
        const float lg = logits[tid];
        const float b = bias ? bias[tid] : 0.0f;
        if (bias_on_logits) {
            const float p = 1.0f / (1.0f + expf(-(lg + b)));
            sh_prob[tid] = p;
            sh_sel[tid] = p;
        } else {
            const float p = 1.0f / (1.0f + expf(-lg));
            sh_prob[tid] = p;
            sh_sel[tid] = p + b;
        }
    }
    __syncthreads();
    __shared__ float sh_best_v[8];
    __shared__ int sh_best_i[8];
    __shared__ float sh_wsum;
    if (tid == 0) sh_wsum = 0.0f;
    __syncthreads();
    const int wave = tid >> 6, lane = tid & 63;
    for (int k = 0; k < topk; ++k) {
        float v = tid < n_exp ? sh_sel[tid] : -1e30f;
        int idx = tid;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 64);
            const int oi = __shfl_xor(idx, o, 64);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { sh_best_v[wave] = v; sh_best_i[wave] = idx; }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_best_v[0];
            int bi = sh_best_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sh_best_v[w] > bv || (sh_best_v[w] == bv && sh_best_i[w] < bi)) { bv = sh_best_v[w]; bi = sh_best_i[w]; }
            }
            ids[k] = bi;
            const float pk = sh_prob[bi];
            wts[k] = pk;
            sh_wsum += pk;
            sh_sel[bi] = -1e30f;
            if (hits) atomicAdd(&hits[bi], 1u);
        }
        __syncthreads();
    }
    if (tid < topk) {
        const float inv = (norm_w && sh_wsum > 0.0f) ? (scale / sh_wsum) : scale;
        wts[tid] *= inv;
    }
}

// ---- MXFP4 decode helpers (pk_vperm: v_perm_b32 as a 16-entry e2m1 -> fp16 table, then v_pk_fma_f16) ----
// Every value the decoders keep is a named scalar or an array with compile-time indices only, so all of it is promoted to
// registers: a run-time index into a private array would put the array (and the wave's hot loop) into scratch memory.

struct Mx4W { __half2 a, b, c, d; };   // 8 weights: pairs (0, 1), (2, 3) of the low nibbles, the same of the high ones

// a x b + 0 (the constant inline: no register for it)
static __device__ __forceinline__ __half2 pk_fma0_f16(__half2 a, __half2 b) {
    __half2 r;
    asm("v_pk_fma_f16 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
// v_perm_b32(0, hi, sel), the selector kept in an SGPR
static __device__ __forceinline__ __half2 mx4_pair(uint32_t hi, uint32_t sel) {
    __half2 r;
    asm("v_perm_b32 %0, 0, %1, %2" : "=v"(r) : "v"(hi), "s"(sel));
    return r;
}

// No LDS read behind this moves in front of it, and it needs h0 and h1: the 16 activation pairs of a block come 8 at a time. The
// scheduler would read all 16 at once, 8 registers more at the point of the highest pressure.
static __device__ __forceinline__ void mx4_split(__half2 & h0, __half2 & h1) { asm volatile("" : "+v"(h0), "+v"(h1)); }

static __device__ __forceinline__ Mx4W mx4_word(uint32_t u) {
    const uint32_t hlo = e2m1_hi4(u & 0x0F0F0F0Fu);
    const uint32_t hhi = e2m1_hi4((u >> 4) & 0x0F0F0F0Fu);
    return {mx4_pair(hlo, 0x01040004u), mx4_pair(hlo, 0x03040204u), mx4_pair(hhi, 0x01040004u), mx4_pair(hhi, 0x03040204u)};
}

// 32 weights . 32 activations (xc: 16 half2), before the block's scale
static __device__ __forceinline__ float mx4_dot32(uint4 q, const __half2 * xc) {
    __half2 h0, h1;
#pragma unroll
    for (int iw = 0; iw < 4; ++iw) {
        const Mx4W w = mx4_word(iw == 0 ? q.x : iw == 1 ? q.y : iw == 2 ? q.z : q.w);
        h0 = iw == 0 ? pk_fma0_f16(w.a, xc[0]) : pk_fma_f16(w.a, xc[2 * iw + 0], h0);
        h0 = pk_fma_f16(w.b, xc[2 * iw + 1], h0);
        h1 = iw == 0 ? pk_fma0_f16(w.c, xc[8]) : pk_fma_f16(w.c, xc[8 + 2 * iw + 0], h1);
        h1 = pk_fma_f16(w.d, xc[8 + 2 * iw + 1], h1);
        if (iw == 1) mx4_split(h0, h1);
    }
    const __half2 hs = __hadd2(h0, h1);
    return __low2float(hs) + __high2float(hs);
}

// Block b (32 weights a lane) of superblock sb of row group rg_p, its e8m0 scale, and the scales of all 4 blocks. rg_p is the same
// for the whole wave and the lane's part is an unsigned 32-bit offset: global_load with an SGPR base, one address VGPR.
static __device__ __forceinline__ uint4 mx4_q(const uint8_t * rg_p, int sb, int b, int lane) {
    return *(const uint4 *) (rg_p + b * 1024 + (size_t) ((uint32_t) sb * (uint32_t) MX4_SB_BYTES + (uint32_t) lane * 16u));
}
static __device__ __forceinline__ float mx4_scale(const uint8_t * rg_p, int sb, int b, int lane) {
    return e8m0_to_f32(*(rg_p + 4 * 1024 + (size_t) ((uint32_t) sb * (uint32_t) MX4_SB_BYTES + (uint32_t) (lane * 4 + b))));
}
static __device__ __forceinline__ uint32_t mx4_e4(const uint8_t * rg_p, int sb, int lane) {
    return *(const uint32_t *) (rg_p + 4 * 1024 + (size_t) ((uint32_t) sb * (uint32_t) MX4_SB_BYTES + (uint32_t) lane * 4u));
}

// ---- MXFP4 MoE up + fused clamped ReLU^2 ----
// The nsb * 4 blocks are dealt to the 4 waves round robin (nsb = 6: 6 blocks each; whole superblocks would be 2 / 2 / 1 / 1), so
// wave w takes block w of every superblock. In all four kernels a wave has its next block's load in flight while it computes: one
// block ahead (5 registers) keeps the memory busy with this many waves resident, more would cost occupancy.
__global__ void __launch_bounds__(256)
k_nemo_mxfp4_up_act(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
                    const float * __restrict__ lat, float * __restrict__ out_h,
                    int K, int N, int nsb, size_t rg_bytes, float clamp_c, float inv_clamp) {
    __shared__ __half2 xs[768 / 2];
    __shared__ float red[4][64];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int pairs = K >> 1;
    for (int i = tid; i < pairs; i += 256) xs[i] = __halves2half2(__float2half(lat[2 * i]), __float2half(lat[2 * i + 1]));
    __syncthreads();

    const int z = blockIdx.y;
    const uint8_t * rg_p = exps[ids[z]] + (size_t) blockIdx.x * rg_bytes;
    float acc = 0.0f;

    uint4 q = mx4_q(rg_p, 0, wave, lane);
    float sc = mx4_scale(rg_p, 0, wave, lane);
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        uint4 qn = q;
        float scn = sc;
        if (sb + 1 < nsb) { qn = mx4_q(rg_p, sb + 1, wave, lane); scn = mx4_scale(rg_p, sb + 1, wave, lane); }
        acc = fmaf(sc, mx4_dot32(q, &xs[(sb * 4 + wave) * 16]), acc);
        q = qn; sc = scn;
    }

    red[wave][lane] = acc;
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        const float s = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        out_h[(size_t) z * N + row] = clamp_relu_sqr(s, clamp_c, inv_clamp);
    }
}

// ---- MXFP4 MoE down * routing weight ----
// WAVES 8 (nsb >= 8) or 4 a block: the grid is only N / 64 * top-k = 120 blocks for 64 CUs
template <int WAVES>
__global__ void __launch_bounds__(WAVES * 64) __attribute__((amdgpu_num_vgpr(40)))   // 6 waves a SIMD, no spill
k_nemo_mxfp4_down_w(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
                    const float * __restrict__ wts, const float * __restrict__ h,
                    float * __restrict__ out_part, int K, int N, int nsb, size_t rg_bytes) {
    __shared__ __half2 xs[4096 / 2];
    __shared__ float red[WAVES][64];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int z = blockIdx.y;
    const float * hz = h + (size_t) z * K;
    const int pairs = K >> 1;
    for (int i = tid; i < pairs; i += WAVES * 64) xs[i] = __halves2half2(__float2half(hz[2 * i]), __float2half(hz[2 * i + 1]));
    __syncthreads();

    const uint8_t * rg_p = exps[ids[z]] + (size_t) blockIdx.x * rg_bytes;
    float acc = 0.0f;

    uint4 q;
    uint32_t e4;
    if (wave < nsb) { q = mx4_q(rg_p, wave, 0, lane); e4 = mx4_e4(rg_p, wave, lane); }
#pragma unroll 1
    for (int sb = wave; sb < nsb; sb += WAVES) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint4 qn = q;
            uint32_t en = e4;
            if (b < 3) qn = mx4_q(rg_p, sb, b + 1, lane);
            else if (sb + WAVES < nsb) { qn = mx4_q(rg_p, sb + WAVES, 0, lane); en = mx4_e4(rg_p, sb + WAVES, lane); }
            acc = fmaf(e8m0_to_f32((uint8_t) (e4 >> (8 * b))), mx4_dot32(q, &xs[(sb * 4 + b) * 16]), acc);
            q = qn; e4 = en;
        }
    }

    red[wave][lane] = acc;
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        float s = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        if constexpr (WAVES == 8) s += (red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]);
        out_part[(size_t) z * N + row] = s * wts[z];
    }
}

// Graph-safe fused top-10 sum + optional cross-card 768-float PCIe exchange + RMSNorm (ffn_routed_norm)
__global__ void __launch_bounds__(256)
k_nemo_xchg_rmsnorm(const float * __restrict__ out_part, const float * __restrict__ norm_w,
                    float * __restrict__ lat_out, int D, int topk, float eps, int xchg_stride,
                    float * __restrict__ mine, const float * __restrict__ other,
                    int * __restrict__ fm, const int * __restrict__ fo,
                    int * __restrict__ d_seq, int * __restrict__ err, unsigned long long lim) {
    __shared__ float sh_lat[768];
    __shared__ float sh4[4];
    const int tid = threadIdx.x;
    for (int i = tid; i < D; i += 256) {
        float s = 0.0f;
        for (int z = 0; z < topk; ++z) s += out_part[(size_t) z * D + i];
        sh_lat[i] = s;
    }
    __syncthreads();

    if (mine) {
        __shared__ int sh_seq;
        if (tid == 0) { const int sq = *d_seq + 1; *d_seq = sq; sh_seq = sq; }
        __syncthreads();
        const int seq = sh_seq;
        const int slot = seq & 1;
        float * mptr = mine + (size_t) slot * xchg_stride;
        const float * optr = other + (size_t) slot * xchg_stride;
        for (int i = tid; i < D; i += 256) mptr[i] = sh_lat[i];
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(fm + slot * 16, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(fo + slot * 16, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq < 0) {
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > lim) { atomicAdd(err, 1); break; }
            }
        }
        __syncthreads();
        __threadfence_system();
        for (int i = tid; i < D; i += 256) sh_lat[i] += optr[i];
        __syncthreads();
    }

    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { const float v = sh_lat[i]; ss = fmaf(v, v, ss); }
    const float inv = rsqrtf(block_sum256(ss, sh4) / (float) D + eps);
    for (int i = tid; i < D; i += 256) lat_out[i] = sh_lat[i] * inv * norm_w[i];
}

struct PatchPair { uint8_t ** table; int idx; uint8_t * ptr; };
struct PatchBatch { int n = 0; PatchPair items[64]; };
__global__ void k_nemo_patch_ptrs(PatchBatch b) {
    const int i = threadIdx.x;
    if (i < b.n) b.items[i].table[b.items[i].idx] = b.items[i].ptr;
}

__global__ void __launch_bounds__(256)
k_nemo_argmax_part(const float * __restrict__ logits, int V, int id_off, float * __restrict__ out_v, int32_t * __restrict__ out_i) {
    __shared__ float sh_v[4];
    __shared__ int32_t sh_i[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    float bv = -1e30f;
    int32_t bi = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += gridDim.x * 256) {
        const float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 64);
        const int32_t oi = __shfl_xor(bi, o, 64);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sh_v[wave] = bv; sh_i[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        float v = sh_v[0]; int32_t idx = sh_i[0];
        for (int w = 1; w < 4; ++w) if (sh_v[w] > v || (sh_v[w] == v && sh_i[w] < idx)) { v = sh_v[w]; idx = sh_i[w]; }
        out_v[blockIdx.x] = v;
        out_i[blockIdx.x] = idx + id_off;
    }
}

static std::vector<int> choose_devs() {
    int nd = 0;
    G9_CK(hipGetDeviceCount(&nd));
    if (nd < 1) throw std::runtime_error("nemochonk: no HIP GPU found");
    if (const char * e = getenv("G9_RSPLIT"); e && *e) {
        std::vector<int> r;
        for (const char * p = e; p && *p;) {
            r.push_back(atoi(p));
            p = strchr(p, ',');
            if (p) ++p;
        }
        if (r.size() >= 2) return {r[0], r[1]};
        if (r.size() == 1) return {r[0]};
    }
    if (nd >= 2) return {0, 1};
    return {0};
}

static size_t env_bytes_pct(size_t free_b, size_t total_exp_b) {
    if (const char * p = getenv("G9_EXP_CACHE_PCT"); p && *p) {
        const double pct = std::max(0.0, std::min(100.0, atof(p)));
        return (size_t) ((double) total_exp_b * (pct / 100.0));
    }
    if (const char * g = getenv("G9_EXP_CACHE_GB"); g && *g) {
        return (size_t) (std::max(0.0, atof(g)) * (double) (1ULL << 30));
    }
    const size_t margin = (size_t) 640 << 20;   // headroom for rocBLAS Gemm + runtime
    return free_b > margin ? (free_b - margin) : 0;
}

// ---- Batched Prefill Kernels (T tokens at once) ----

// Init streams[T][3][D] from emb[T][D]
__global__ void k_nemo_init_streams_n(const float * __restrict__ emb, float * __restrict__ streams, int D, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D, d = idx % D;
    const float v = emb[idx];
    float * st = streams + (size_t) t * 3 * D;
    st[d] = v; st[D + d] = v; st[2 * D + d] = v;
}

// Batched hc_read: Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_hc_read_n(const float * __restrict__ streams, const float * __restrict__ w3,
                 const float * __restrict__ norm_w, float * __restrict__ out, int D, float eps) {
    __shared__ float sh[4];
    const int t = blockIdx.x;
    const float w0 = w3[0], w1 = w3[1], w2 = w3[2];
    const float * s0 = streams + (size_t) t * 3 * D;
    const float * s1 = s0 + D;
    const float * s2 = s0 + 2 * D;
    float * ot = out + (size_t) t * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = w0 * s0[i] + w1 * s1[i] + w2 * s2[i];
        ot[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum256(ss, sh) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += 256) ot[i] = ot[i] * inv * norm_w[i];
}

// Batched hc_write: updates streams[T][3][D] with upd[T][D] (+ optional other[T][D], the other card's half, mapped host memory:
// a + b == b + a, so both cards get the same bits) (+ optional extra[T][D])
__global__ void k_nemo_hc_write_n(float * __restrict__ streams, const float * __restrict__ mix,
                                  const float * __restrict__ w3, const float * __restrict__ upd,
                                  const float * __restrict__ other, const float * __restrict__ extra, int D, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D, i = idx % D;
    float * st = streams + (size_t) t * 3 * D;
    const float x0 = st[i], x1 = st[D + i], x2 = st[2 * D + i];
    float u = upd[idx];
    if (other) u += other[idx];
    if (extra) u += extra[idx];
    st[i]         = mix[0] * x0 + mix[1] * x1 + mix[2] * x2 + w3[0] * u;
    st[D + i]     = mix[3] * x0 + mix[4] * x1 + mix[5] * x2 + w3[1] * u;
    st[2 * D + i] = mix[6] * x0 + mix[7] * x1 + mix[8] * x2 + w3[2] * u;
}

// Batched causal depthwise conv1d + SiLU reading directly from separate q[T][dq], k[T][dk], v[T][dv]
__global__ void k_nemo_conv_silu_n(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                                   float * __restrict__ state, const float * __restrict__ w, float * __restrict__ mixed,
                                   int dq, int dk, int dv, int C, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float * st = state + c * 3;
    const float * wc = w + c * 4;
    float x0 = st[0], x1 = st[1], x2 = st[2];
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int t = 0; t < T; ++t) {
        float x3;
        if (c < dq)           x3 = q[(size_t) t * dq + c];
        else if (c < dq + dk) x3 = k[(size_t) t * dk + (c - dq)];
        else                  x3 = v[(size_t) t * dv + (c - dq - dk)];
        const float s = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        mixed[(size_t) t * C + c] = s / (1.0f + expf(-s));
        x0 = x1; x1 = x2; x2 = x3;
    }
    st[0] = x0; st[1] = x1; st[2] = x2;
}

// Batched GDP recurrence over T tokens keeping S[h][j][0..127] in registers across the entire chunk!
__global__ void __launch_bounds__(256)
k_nemo_gdp_step_n(const float * __restrict__ mixed, const float * __restrict__ gate,
                  const float * __restrict__ alpha, const float * __restrict__ beta_raw,
                  const float * __restrict__ ssm_a, const float * __restrict__ ssm_dt_b,
                  const float * __restrict__ ssm_norm, float * __restrict__ state,
                  float * __restrict__ out, int H, int conv_dim, int T, float decay_min, float eps_rms) {
    constexpr int D = 128, V = 64, P = 3;
    __shared__ float sh_q[D];
    __shared__ float sh_k[P][D];
    __shared__ float sh_out[V];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int j = tid >> 2, lan = tid & 3;
    const int wave = tid >> 6, lane = tid & 63;

    float * S_row = state + ((size_t) h * V + j) * D;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = S_row[r * 4 + lan];

    const float a_h = ssm_a[h];
    const float dt_b_h = ssm_dt_b[h];
    const float norm_v = (tid < V) ? ssm_norm[h * V + tid] : 0.0f;

    for (int t = 0; t < T; ++t) {
        const float * mt = mixed + (size_t) t * conv_dim;
        {
            const float * src = (wave == 0) ? (mt + h * D) : (mt + (H + (wave - 1) * H + h) * D);
            const float v0 = src[lane], v1 = src[lane + 64];
            const float inv = rsqrtf(wave_sum64(v0 * v0 + v1 * v1) + 1e-6f);
            if (wave == 0) { sh_q[lane] = v0 * inv; sh_q[lane + 64] = v1 * inv; }
            else           { sh_k[wave - 1][lane] = v0 * inv; sh_k[wave - 1][lane + 64] = v1 * inv; }
        }
        __syncthreads();

        const float x_dt = alpha[(size_t) t * H + h] + dt_b_h;
        const float sp = x_dt > 20.0f ? x_dt : log1pf(expf(x_dt));
        float g_h = sp * a_h;
        if (decay_min < 0.0f) g_h = fminf(0.0f, fmaxf(decay_min, g_h));
        const float g0 = expf(g_h);
        const float * bt = beta_raw + (size_t) t * 3 * H;
        const float betas[3] = {
            1.0f / (1.0f + expf(-bt[0 * H + h])),
            1.0f / (1.0f + expf(-bt[1 * H + h])),
            1.0f / (1.0f + expf(-bt[2 * H + h]))
        };

        const float * val_base = mt + 4 * H * D;
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const float gv = (p == 0) ? g0 : 1.0f;
            const float bv = betas[p];
            const float vj = val_base[(p * H + h) * V + j];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(s[r], sh_k[p][r * 4 + lan], kv);
            kv += __shfl_xor(kv, 1, 64);
            kv += __shfl_xor(kv, 2, 64);
            const float delta = (vj - gv * kv) * bv;
#pragma unroll
            for (int r = 0; r < 32; ++r) s[r] = fmaf(sh_k[p][r * 4 + lan], delta, gv * s[r]);
        }

        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) o = fmaf(s[r], sh_q[r * 4 + lan], o);
        o += __shfl_xor(o, 1, 64);
        o += __shfl_xor(o, 2, 64);
        if (lan == 0) {
            const float gv = gate[(size_t) t * H * V + h * V + j];
            sh_out[j] = o * 0.08838834764831844f * (gv / (1.0f + expf(-gv)));
        }
        __syncthreads();

        if (tid < V) {
            const float v = sh_out[tid];
            const float inv = rsqrtf(wave_sum64(v * v) * (1.0f / (float) V) + eps_rms);
            out[(size_t) t * H * V + h * V + tid] = v * inv * norm_v;
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 32; ++r) S_row[r * 4 + lan] = s[r];
}

// Batched store K/V fp16 for T tokens starting at pos0
__global__ void k_nemo_store_kv_n(const float * __restrict__ k, const float * __restrict__ v,
                                  __half * __restrict__ kc, __half * __restrict__ vc, int pos0, int D) {
    const int t = blockIdx.x, i = threadIdx.x;
    if (i < D) {
        const size_t dst = (size_t) (pos0 + t) * D + i;
        const size_t src = (size_t) t * D + i;
        kc[dst] = __float2half(k[src]);
        vc[dst] = __float2half(v[src]);
    }
}

// Batched LayerNorm: Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_layernorm_n(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b,
                   float * __restrict__ out_f, __half * __restrict__ out_h_base, int pos0, int N, float eps) {
    __shared__ float sh[4];
    const int t = blockIdx.x;
    const float * xt = x + (size_t) t * N;
    float s = 0.0f;
    for (int i = threadIdx.x; i < N; i += 256) s += xt[i];
    const float mean = block_sum256(s, sh) / (float) N;
    float vv = 0.0f;
    for (int i = threadIdx.x; i < N; i += 256) { const float d = xt[i] - mean; vv = fmaf(d, d, vv); }
    const float inv = rsqrtf(block_sum256(vv, sh) / (float) N + eps);
    float * of = out_f ? (out_f + (size_t) t * N) : nullptr;
    __half * oh = out_h_base ? (out_h_base + (size_t) (pos0 + t) * N) : nullptr;
    for (int i = threadIdx.x; i < N; i += 256) {
        const float y = (xt[i] - mean) * inv * w[i] + b[i];
        if (of) of[i] = y;
        if (oh) oh[i] = __float2half(y);
    }
}

// Batched Indexer proj: Grid=(4, T), Block=256
__global__ void __launch_bounds__(256)
k_nemo_idx_proj_n(const float * __restrict__ proj, const float * __restrict__ x, float * __restrict__ iw, int D, float inv_scale) {
    __shared__ float sh[4];
    const int h = blockIdx.x, t = blockIdx.y;
    const float * pr = proj + (size_t) h * D;
    const float * xt = x + (size_t) t * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) s = fmaf(pr[i], xt[i], s);
    const float tot = block_sum256(s, sh);
    if (threadIdx.x == 0) iw[(size_t) t * 4 + h] = tot * inv_scale;
}

// Batched Indexer scores: Grid=(up to 256, rows), Block=256. Row r is token t0 + r of the chunk: its keys 0 .. pos0 + t0 + r,
// scores[r][stride]
__global__ void __launch_bounds__(256)
k_nemo_idx_score_n(const float * __restrict__ iq_all, const float * __restrict__ iw_all,
                   const __half * __restrict__ ik_cache, float * __restrict__ scores_all, int pos0, int t0, int row_stride) {
    __shared__ float sh_q[4][128];
    __shared__ float sh_w[4];
    const int row = blockIdx.y, tq = t0 + row, n_kv = pos0 + tq + 1;
    const float * iq = iq_all + (size_t) tq * 512;
    const float * iw = iw_all + (size_t) tq * 4;
    float * scores = scores_all + (size_t) row * row_stride;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    for (int i = tid; i < 512; i += 256) sh_q[i >> 7][i & 127] = iq[i];
    if (tid < 4) sh_w[tid] = iw[tid];
    __syncthreads();
    const int stride = gridDim.x * 4;
    for (int t = blockIdx.x * 4 + wave; t < n_kv; t += stride) {
        const __half * ik = ik_cache + (size_t) t * 128;
        const float k0 = __half2float(ik[lane]), k1 = __half2float(ik[lane + 64]);
        float tot = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float d = wave_sum64(sh_q[h][lane] * k0 + sh_q[h][lane + 64] * k1);
            if (d > 0.0f) tot = fmaf(sh_w[h], d, tot);
        }
        if (lane == 0) scores[t] = tot;
    }
}

// Batched exact top-K of k_nemo_idx_score_n's rows: Grid=rows, Block=256
__global__ void __launch_bounds__(256)
k_nemo_idx_topk_n(const float * __restrict__ scores_all, int pos0, int t0, int row_stride, int topk, int * __restrict__ out_all) {
    __shared__ uint32_t sh_cnt[4];
    __shared__ uint32_t sh_pos;
    const int row = blockIdx.x, tq = t0 + row, n_kv = pos0 + tq + 1;
    const float * scores = scores_all + (size_t) row * row_stride;
    int * out_idx = out_all + (size_t) tq * topk;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    uint64_t lo = 0ULL, hi = 0xFFFFFFFFULL;
    for (int bit = 0; bit < 32; ++bit) {
        const uint64_t mid = (lo + hi + 1ULL) >> 1;
        uint32_t c = 0;
        for (int t = tid; t < n_kv; t += 256) c += ((uint64_t) f32_to_key(scores[t]) >= mid) ? 1u : 0u;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) c += __shfl_xor(c, o, 64);
        if (lane == 0) sh_cnt[wave] = c;
        __syncthreads();
        const uint32_t tot = (sh_cnt[0] + sh_cnt[1]) + (sh_cnt[2] + sh_cnt[3]);
        if ((int) tot >= topk) lo = mid; else hi = mid - 1ULL;
        __syncthreads();
    }
    const uint32_t thresh = (uint32_t) lo;
    if (tid == 0) sh_pos = 0u;
    __syncthreads();
    for (int t = tid; t < n_kv; t += 256) {
        if (f32_to_key(scores[t]) > thresh) {
            const uint32_t p = atomicAdd(&sh_pos, 1u);
            if ((int) p < topk) out_idx[p] = t;
        }
    }
    __syncthreads();
    for (int t = tid; t < n_kv; t += 256) {
        if (f32_to_key(scores[t]) == thresh) {
            const uint32_t p = atomicAdd(&sh_pos, 1u);
            if ((int) p < topk) out_idx[p] = t;
        }
    }
}

// Batched causal NoPE MQA: Grid=(n_head_loc, T), Block=256
__global__ void __launch_bounds__(256)
k_nemo_mqa_n(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
             const int * __restrict__ idx_all, int pos0, int topk, float scale, float * __restrict__ out) {
    constexpr int D = 256;
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][D];

    const int h = blockIdx.x, t_q = blockIdx.y;
    const int n_head = gridDim.x;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n_kv = pos0 + t_q + 1;
    const int * idx = (idx_all && n_kv > topk) ? (idx_all + (size_t) t_q * topk) : nullptr;
    const int len = idx ? topk : n_kv;

    const float * qh = q + ((size_t) t_q * n_head + h) * D;
    const float q0 = qh[lane + 0], q1 = qh[lane + 64], q2 = qh[lane + 128], q3 = qh[lane + 192];

    float m_val = -1e30f, l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int j = wave; j < len; j += 4) {
        const int t = idx ? idx[j] : j;
        const __half * kt = kc + (size_t) t * D;
        const __half * vt = vc + (size_t) t * D;
        float dot = q0 * __half2float(kt[lane + 0]) + q1 * __half2float(kt[lane + 64])
                  + q2 * __half2float(kt[lane + 128]) + q3 * __half2float(kt[lane + 192]);
        const float sc = wave_sum64(dot) * scale;
        const float m_new = fmaxf(m_val, sc);
        const float alpha = expf(m_val - m_new);
        const float w = expf(sc - m_new);
        l_val = l_val * alpha + w;
        o0 = o0 * alpha + w * __half2float(vt[lane + 0]);
        o1 = o1 * alpha + w * __half2float(vt[lane + 64]);
        o2 = o2 * alpha + w * __half2float(vt[lane + 128]);
        o3 = o3 * alpha + w * __half2float(vt[lane + 192]);
        m_val = m_new;
    }
    if (lane == 0) { sh_m[wave] = m_val; sh_l[wave] = l_val; }
    sh_o[wave][lane + 0] = o0; sh_o[wave][lane + 64] = o1; sh_o[wave][lane + 128] = o2; sh_o[wave][lane + 192] = o3;
    __syncthreads();
    const float m_all = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
    float l_all = 0.0f, acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sh_l[w] > 0.0f) {
            const float f = expf(sh_m[w] - m_all);
            l_all += sh_l[w] * f; acc += sh_o[w][tid] * f;
        }
    }
    out[((size_t) t_q * n_head + h) * D + tid] = l_all > 0.0f ? (acc / l_all) : 0.0f;
}

// Batched router top-10 of 512 experts: Grid=T, Block=512
__global__ void __launch_bounds__(512)
k_nemo_router512_n(const float * __restrict__ logits, const float * __restrict__ bias,
                   int * __restrict__ ids, float * __restrict__ wts, uint32_t * __restrict__ hits,
                   int n_exp, int topk, bool bias_on_logits, bool norm_w, float scale) {
    __shared__ float sh_sel[512];
    __shared__ float sh_prob[512];
    __shared__ float sh_best_v[8];
    __shared__ int sh_best_i[8];
    __shared__ float sh_wsum;

    const int t = blockIdx.x, tid = threadIdx.x;
    const float * lgt = logits + (size_t) t * n_exp;
    int * idt = ids + (size_t) t * topk;
    float * wtt = wts + (size_t) t * topk;

    if (tid < n_exp) {
        const float lg = lgt[tid];
        const float b = bias ? bias[tid] : 0.0f;
        if (bias_on_logits) {
            const float p = 1.0f / (1.0f + expf(-(lg + b)));
            sh_prob[tid] = p; sh_sel[tid] = p;
        } else {
            const float p = 1.0f / (1.0f + expf(-lg));
            sh_prob[tid] = p; sh_sel[tid] = p + b;
        }
    }
    if (tid == 0) sh_wsum = 0.0f;
    __syncthreads();
    const int wave = tid >> 6, lane = tid & 63;
    for (int k = 0; k < topk; ++k) {
        float v = tid < n_exp ? sh_sel[tid] : -1e30f;
        int idx = tid;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 64);
            const int oi = __shfl_xor(idx, o, 64);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { sh_best_v[wave] = v; sh_best_i[wave] = idx; }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_best_v[0]; int bi = sh_best_i[0];
            for (int w = 1; w < 8; ++w)
                if (sh_best_v[w] > bv || (sh_best_v[w] == bv && sh_best_i[w] < bi)) { bv = sh_best_v[w]; bi = sh_best_i[w]; }
            idt[k] = bi;
            const float pk = sh_prob[bi];
            wtt[k] = pk;
            sh_wsum += pk;
            sh_sel[bi] = -1e30f;
            if (hits) atomicAdd(&hits[bi], 1u);
        }
        __syncthreads();
    }
    if (tid < topk) {
        const float inv = (norm_w && sh_wsum > 0.0f) ? (scale / sh_wsum) : scale;
        wtt[tid] *= inv;
    }
}

// Grouped multi-column (up to 8 tokens/expert) pk_vperm MXFP4 prefill kernels!
struct NemoExpGrp {
    int eid;
    int cnt;
    int tok[8];
    int item[8];
};

constexpr int NEMO_GRP = 8;   // columns a group

// acc[c] += sc * (32 weights . column c) for C <= c < cnt, the weights decoded once; x: column C's 16 half2, xstride to the next one's.
// Recursion over C, not a loop: the index of acc is then a constant whatever the optimiser does, and acc stays in registers. cnt is
// the same for the whole block, so the tests are scalar branches.
struct Mx4Q { Mx4W x, y, z, w; };

template <int C>
static __device__ __forceinline__ void mx4_dot32_cols(const Mx4Q & w, float sc, const __half2 * x, int xstride, int cnt, float * acc) {
    if (C < cnt) {
        __half2 h0 = pk_fma0_f16(w.x.a, x[0]),  h1 = pk_fma0_f16(w.x.c, x[8]);
        h0 = pk_fma_f16(w.x.b, x[1], h0);       h1 = pk_fma_f16(w.x.d, x[9], h1);
        h0 = pk_fma_f16(w.y.a, x[2], h0);       h1 = pk_fma_f16(w.y.c, x[10], h1);
        h0 = pk_fma_f16(w.y.b, x[3], h0);       h1 = pk_fma_f16(w.y.d, x[11], h1);
        mx4_split(h0, h1);
        h0 = pk_fma_f16(w.z.a, x[4], h0);       h1 = pk_fma_f16(w.z.c, x[12], h1);
        h0 = pk_fma_f16(w.z.b, x[5], h0);       h1 = pk_fma_f16(w.z.d, x[13], h1);
        h0 = pk_fma_f16(w.w.a, x[6], h0);       h1 = pk_fma_f16(w.w.c, x[14], h1);
        h0 = pk_fma_f16(w.w.b, x[7], h0);       h1 = pk_fma_f16(w.w.d, x[15], h1);
        const __half2 hs = __hadd2(h0, h1);
        float a = fmaf(sc, __low2float(hs) + __high2float(hs), acc[C]);
        asm volatile("" : "+v"(a));   // added here: LLVM sinks the sums below the last column and keeps h0, h1 of every column until then
        acc[C] = a;
        if constexpr (C + 1 < NEMO_GRP) mx4_dot32_cols<C + 1>(w, sc, x + xstride, xstride, cnt, acc);
    }
}
static __device__ __forceinline__ Mx4Q mx4_decode(uint4 q) { return {mx4_word(q.x), mx4_word(q.y), mx4_word(q.z), mx4_word(q.w)}; }

// red[c * stride] = acc[c] for C <= c < cnt
template <int C>
static __device__ __forceinline__ void mx4_put_cols(float * red, int stride, int cnt, const float * acc) {
    if (C < cnt) {
        red[C * stride] = acc[C];
        if constexpr (C + 1 < NEMO_GRP) mx4_put_cols<C + 1>(red, stride, cnt, acc);
    }
}

// Grid: (N / 64, n_grp), Block: 256. Reads expert MX4 weights ONCE for up to 8 tokens! The blocks are dealt to the waves as in
// k_nemo_mxfp4_up_act (and summed in its order). The waves' sums reuse the activations' LDS: 12 KiB in all, 5 blocks a CU.
__global__ void __launch_bounds__(256)
k_nemo_mxfp4_up_grp(const uint8_t * const * __restrict__ exps, const NemoExpGrp * __restrict__ grps,
                    const float * __restrict__ lat, float * __restrict__ out_h,
                    int K, int N, int nsb, size_t rg_bytes, float clamp_c, float inv_clamp) {
    __shared__ __half2 xs[NEMO_GRP][768 / 2];
    float (* const red)[4][64] = (float (*)[4][64]) xs;   // [c][wave][lane]
    static_assert(sizeof(float[NEMO_GRP][4][64]) <= sizeof(__half2[NEMO_GRP][768 / 2]), "red does not fit in xs");
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const NemoExpGrp * g = grps + blockIdx.y;
    const int cnt = g->cnt;
    const uint8_t * rg_p = exps[g->eid] + (size_t) blockIdx.x * rg_bytes;
    const int pairs = K >> 1;
    for (int c = 0; c < cnt; ++c) {
        const float * lt = lat + (size_t) g->tok[c] * K;
        for (int i = tid; i < pairs; i += 256) xs[c][i] = __halves2half2(__float2half(lt[2 * i]), __float2half(lt[2 * i + 1]));
    }
    __syncthreads();

    float acc[NEMO_GRP] = {};
    uint4 q = mx4_q(rg_p, 0, wave, lane);
    float sc = mx4_scale(rg_p, 0, wave, lane);
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        uint4 qn = q;
        float scn = sc;
        if (sb + 1 < nsb) { qn = mx4_q(rg_p, sb + 1, wave, lane); scn = mx4_scale(rg_p, sb + 1, wave, lane); }
        mx4_dot32_cols<0>(mx4_decode(q), sc, &xs[0][(sb * 4 + wave) * 16], 768 / 2, cnt, acc);
        q = qn; sc = scn;
    }

    __syncthreads();   // every wave is done with xs
    mx4_put_cols<0>(&red[0][wave][lane], 4 * 64, cnt, acc);
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        for (int c = 0; c < cnt; ++c) {
            const float s = (red[c][0][lane] + red[c][1][lane]) + (red[c][2][lane] + red[c][3][lane]);
            out_h[(size_t) g->item[c] * N + row] = clamp_relu_sqr(s, clamp_c, inv_clamp);
        }
    }
}

// Grid: (768 / 64 = 12, n_grp), Block: 256. Uses per-wave superblock LDS -> supports 8 columns for any K! A wave's sums go into its
// own part of xs once it is done with it: 8 KiB in all, 8 blocks a CU.
__global__ void __launch_bounds__(256)
k_nemo_mxfp4_down_grp(const uint8_t * const * __restrict__ exps, const NemoExpGrp * __restrict__ grps,
                      const float * __restrict__ wts, const float * __restrict__ h,
                      float * __restrict__ out_part, int K, int N, int nsb, size_t rg_bytes) {
    __shared__ __half2 xs[4][NEMO_GRP][64];   // [wave][c][pair] (per-wave 128-elem superblock)
    float (* const red)[NEMO_GRP][64] = (float (*)[NEMO_GRP][64]) xs;   // [wave][c][lane]
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const NemoExpGrp * g = grps + blockIdx.y;
    const int cnt = g->cnt;
    const uint8_t * rg_p = exps[g->eid] + (size_t) blockIdx.x * rg_bytes;
    float acc[NEMO_GRP] = {};

    uint4 q;
    uint32_t e4;
    if (wave < nsb) { q = mx4_q(rg_p, wave, 0, lane); e4 = mx4_e4(rg_p, wave, lane); }
#pragma unroll 1
    for (int sb = wave; sb < nsb; sb += 4) {
        // Cooperatively load 128 activations (64 half2) per column for this wave's superblock (no __syncthreads needed!)
        const uint32_t kbase = (uint32_t) (sb * 128 + 2 * lane) * 4u;   // bytes
        for (int c = 0; c < cnt; ++c) {
            const float2 v = *(const float2 *) ((const uint8_t *) (h + (size_t) g->item[c] * K) + (size_t) kbase);
            xs[wave][c][lane] = __halves2half2(__float2half(v.x), __float2half(v.y));
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint4 qn = q;
            uint32_t en = e4;
            if (b < 3) qn = mx4_q(rg_p, sb, b + 1, lane);
            else if (sb + 4 < nsb) { qn = mx4_q(rg_p, sb + 4, 0, lane); en = mx4_e4(rg_p, sb + 4, lane); }
            mx4_dot32_cols<0>(mx4_decode(q), e8m0_to_f32((uint8_t) (e4 >> (8 * b))), &xs[wave][0][b * 16], 64, cnt, acc);
            q = qn; e4 = en;
        }
    }

    mx4_put_cols<0>(&red[wave][0][lane], 64, cnt, acc);
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        for (int c = 0; c < cnt; ++c) {
            const int item = g->item[c];
            const float s = (red[0][c][lane] + red[1][c][lane]) + (red[2][c][lane] + red[3][c][lane]);
            out_part[(size_t) item * N + row] = s * wts[item];
        }
    }
}

// Sum top-10 weighted outputs per token: Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_sum_top10_n(const float * __restrict__ part, float * __restrict__ out, int D, int topk) {
    const int t = blockIdx.x;
    const float * pt = part + (size_t) t * topk * D;
    float * ot = out + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += 256) {
        float s = 0.0f;
        for (int k = 0; k < topk; ++k) s += pt[(size_t) k * D + i];
        ot[i] = s;
    }
}

// Batched RMSNorm of x[T][D] (+ optional other[T][D], the other card's half, mapped host memory: read once): Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_rmsnorm_n(const float * __restrict__ x, const float * __restrict__ other, const float * __restrict__ w,
                 float * __restrict__ out, int D, float eps) {
    __shared__ float sh[4];
    const int t = blockIdx.x;
    const float * xt = x + (size_t) t * D;
    const float * yt = other ? other + (size_t) t * D : nullptr;
    float * ot = out + (size_t) t * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = yt ? xt[i] + yt[i] : xt[i];
        ot[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum256(ss, sh) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += 256) ot[i] = ot[i] * inv * w[i];
}

} // namespace

bool nemochonk_is_mat(const TensorInfo & t) {
    if (t.n_dims < 2) return false;
    if (t.name == "token_embd.weight") return false;
    if (t.name.find("hc_") != std::string::npos) return false;
    if (t.name.find("ssm_conv1d") != std::string::npos) return false;
    if (t.name.find("indexer.proj") != std::string::npos) return false;
    if (t.name.find("ffn_up_exps") != std::string::npos || t.name.find("ffn_down_exps") != std::string::npos) return false;
    return true;
}

// Buffers of the prefill's cross-card exchange, used in turn. A slot is read by the other card's kernels after the sync that ends
// its exchange, so it may be written again only when one more sync is past them. Per MoE layer: mixer (sync), shared expert (no sync
// of its own), latent (sync): three slots.
constexpr int PF_SLOTS = 3;
// all_logits: rows of output.weight a GEMM. The GEMM dequantises its matrix to fp16 in VRAM (HEAD_ROWS x 3072 x 2 = 48 MiB, about
// the GDP q/k/v/gate group's slot); the whole matrix would take hundreds of MiB that the ExpCache has already filled.
constexpr int64_t HEAD_ROWS = 8192;

// ---- Per-card state ----
struct NemoCard {
    int dev = 0;
    int rank = 0;
    int n_cards = 1;
    int v_loc = 0, v_off = 0;
    int ff_loc = 0;          // routed & shared expert local hidden dim (2048 on 2 cards, 4096 on 1)
    int gdp_h_loc = 0;       // 12 on 2 cards, 24 on 1
    int gdp_h_off = 0;       // 0 or 12
    int gdp_inner_loc = 0;   // 768 on 2 cards, 1536 on 1
    int conv_dim_loc = 0;    // 8448 on 2 cards, 16896 on 1
    int attn_h_loc = 0;      // 8 on 2 cards, 16 on 1
    hipStream_t st = nullptr;
    Weights W;
    std::unique_ptr<Gemm> gemm;

    // HIP Decode Graphs & gfx900 fast Q8_0 matvec scratch
    DGraphs graphs;
    DevBuf d_pos;
    DevBuf d_xchg_seq;
    int * m9_step = nullptr;
    int mv9_launches[2] = {0, 0};
#ifdef G9_GFX900
    Mv9Buf mv9b;
#endif
    bool use_mv9 = true;

    // Layer indices
    int n_moe = 0, n_attn = 0, n_gdp = 0;
    std::vector<int> moe_idx, attn_idx, gdp_idx;
    std::vector<int> moe_layer;

    struct LayerRef {
        bool is_recr = false;
        bool has_ffn = false;
        bool is_moe = false;
        int sub_idx = -1;
        int m_idx = -1;
        const float * hc_attn_read = nullptr, * hc_attn_write = nullptr, * hc_attn_mix = nullptr;
        const float * hc_ffn_read = nullptr, * hc_ffn_write = nullptr, * hc_ffn_mix = nullptr;
        const float * hc_moe_read = nullptr;
        const float * attn_norm = nullptr, * ffn_norm = nullptr, * ffn_pre_exp_norm = nullptr, * ffn_routed_norm = nullptr;
        const DevMat * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr, * wg = nullptr;
        const DevMat * ssm_alpha = nullptr, * ssm_beta = nullptr;
        const float * ssm_conv1d = nullptr, * ssm_a = nullptr, * ssm_dt_b = nullptr, * ssm_norm = nullptr;
        const DevMat * idx_q_b = nullptr, * idx_k = nullptr;
        const float * idx_proj = nullptr, * idx_q_norm = nullptr, * idx_q_norm_b = nullptr;
        const float * idx_k_norm = nullptr, * idx_k_norm_b = nullptr;
        const DevMat * ffn_up = nullptr, * ffn_down = nullptr;
        const DevMat * ffn_gate_inp = nullptr, * ffn_lat_down = nullptr, * ffn_lat_up = nullptr;
        const DevMat * ffn_up_sh = nullptr, * ffn_down_sh = nullptr;
        const float * exp_probs_b = nullptr;
    };
    std::vector<LayerRef> L;
    const float * hc_head_read = nullptr, * output_norm = nullptr;
    const DevMat * output_w = nullptr;
    DevBuf conv_w_sliced;    // [n_gdp][conv_dim_loc * 4] contiguous sliced conv1d weights (when n_cards == 2)

    // Recurrent & KV/Indexer state
    DevBuf conv_state;
    DevBuf ssm_state;
    DevBuf k_cache;
    DevBuf v_cache;
    DevBuf ik_cache;

    // Scratch buffers
    DevBuf streams;
    DevBuf cur, shortcut, tmp_embd;
    DevBuf q8_buf;
    DevBuf qkv, mixed, gdp_gate, gdp_alpha, gdp_beta, gdp_out;
    DevBuf attn_q, attn_k, attn_v, attn_out;
    DevBuf idx_ik, idx_qn, idx_iq, idx_iw, idx_scores, idx_topk;
    DevBuf dense_h;
    DevBuf router_logits, exp_ids, exp_wts;
    DevBuf lat_in, moe_h, moe_part, lat_norm, sh_h, sh_out, lat_up_out;
    DevBuf logits;
    DevBuf argmax_v, argmax_i;

    // Batched prefill scratch (sized for o_.n_ubatch tokens)
    DevBuf pf_emb, pf_streams, pf_cur, pf_shortcut, pf_tmp;
    DevBuf pf_q, pf_k, pf_v, pf_mixed, pf_gate, pf_alpha, pf_beta, pf_gdp_out;
    DevBuf pf_aq, pf_ak, pf_av, pf_aout;
    DevBuf pf_ik, pf_qn, pf_iq, pf_iw, pf_topk_all;
    DevBuf pf_dense_h, pf_rlogits, pf_ids, pf_wts, pf_grps;
    DevBuf pf_lat_in, pf_moe_h, pf_moe_part, pf_lat_sum, pf_lat_norm, pf_sh_h, pf_sh_out, pf_lat_up;
    const float * d_pf_other = nullptr;          // [PF_SLOTS][n_ubatch * n_embd], the other card's halves
    DevBuf pf_scores;                            // [pf_score_rows][n_ctx] indexer scores
    int pf_score_rows = 0;
    std::vector<DevMat> head_part;               // output_w in pieces of HEAD_ROWS rows (all_logits)
    DevBuf pf_logits;                            // [n_ubatch][HEAD_ROWS], allocated by the first all_logits call
    hipEvent_t ev_ids = nullptr;                 // card 0: the routed expert ids of a prefill layer are on the host

    // MXFP4 Bundled HBM2 + Mapped Non-Coherent GTT ExpCache
    size_t up_bytes = 0, dn_bytes = 0, slab_bytes = 0;
    size_t up_rg_bytes = 0, dn_rg_bytes = 0;
    int up_nsb = 0, dn_nsb = 0;
    int h_per_layer = 0, c_per_layer = 0;
    uint8_t * hbm_pool = nullptr;
    uint8_t * gtt_host = nullptr;
    uint8_t * gtt_dev = nullptr;
    DevBuf d_up_ptrs;
    DevBuf d_dn_ptrs;
    DevBuf d_hits;

    // Mapped cross-card & pinned embedding device aliases
    float * d_xchg_mine = nullptr, * d_xchg_other = nullptr;
    int * d_flag_mine = nullptr, * d_flag_other = nullptr, * d_xchg_err = nullptr;
    const float * d_emb_pin = nullptr;
    unsigned long long wait_lim = 0;

    ~NemoCard() {
        ScopedDev sd(dev);
        graphs.invalidate();
        gemm.reset();
        if (ev_ids) (void) hipEventDestroy(ev_ids);
        if (st) (void) hipStreamDestroy(st);
        if (hbm_pool) (void) hipFree(hbm_pool);
        if (gtt_host) (void) hipHostFree(gtt_host);
    }

    uint8_t * hbm_slot_ptr(int m, int slot) const {
        return hbm_pool + ((size_t) m * h_per_layer + slot) * slab_bytes;
    }
    uint8_t * gtt_slot_host(int m, int slot) const {
        return gtt_host + ((size_t) m * (c_per_layer + 1) + slot) * slab_bytes;
    }
    uint8_t * gtt_slot_dev(int m, int slot) const {
        return gtt_dev + ((size_t) m * (c_per_layer + 1) + slot) * slab_bytes;
    }
};

// Fast Q8_0 matvec dispatch: uses gfx900 mv9 (multi-matrix fused!) whenever supported, else mv_q8
static void nemo_mv_q8_multi(NemoCard & C, const DevMat * const * mats, float * const * outs, const int64_t * os,
                             int nq, const void * y, int64_t ys, int nt, bool reuse_y = false) {
#ifdef G9_GFX900
    if (C.use_mv9 && nq >= 1 && nq <= MV9_JOBS && nt >= 1 && nt <= MV9_COLS) {
        bool ok = true;
        const int64_t K0 = mats[0]->L.K;
        for (int i = 0; i < nq; ++i) {
            const V4Layout & L = mats[i]->L;
            if (L.type != GGML_TYPE_Q8_0 || L.row || L.rem || L.K != K0 || L.K > MV9_K || L.nsb_full < 8 || L.n_rg > 4096) {
                ok = false; break;
            }
        }
        if (ok) {
            Mv9Job jobs[MV9_JOBS];
            for (int i = 0; i < nq; ++i) jobs[i] = {mats[i], outs[i], os[i], 0};
            if (reuse_y) C.mv9b.pre = Mv9Buf::tag(y, (int) K0, nt);
            mv9(C.mv9b, jobs, nq, y, ys, nullptr, 0, nullptr, 0, nt, C.st);
            return;
        }
    }
#endif
    (void) reuse_y;
    for (int i = 0; i < nq; ++i) mv_q8(*mats[i], 0, y, ys, outs[i], os[i], nt, C.st);
}

static void nemo_mv_q8_one(NemoCard & C, const DevMat & W, const void * y, int64_t ys, float * out, int64_t os, int nt, bool reuse_y = false) {
    const DevMat * m[1] = {&W};
    float * o[1] = {out};
    int64_t s[1] = {os};
    nemo_mv_q8_multi(C, m, o, s, 1, y, ys, nt, reuse_y);
}

// Host scratch of the batched prefill, reused by every chunk and layer
struct NemoChonk::PfScratch {
    int * ids = nullptr;                             // pinned [n_ubatch * n_expert_used]
    std::vector<float> emb;                          // [T * n_embd]
    std::vector<NemoExpGrp> grps;
    std::vector<std::vector<int>> b_tok, b_item;     // per expert
    std::vector<float> logits[2];                    // all_logits: [T][HEAD_ROWS] blocks per card
    int slot = 0;                                    // next exchange slot
    ~PfScratch() { if (ids) (void) hipHostFree(ids); }
};

// Shared dynamic LFU ExpCache bookkeeping
struct NemoChonk::ExpState {
    int n_moe = 0, n_exp = 0, h_per = 0, c_per = 0;
    int promote_every = 16;
    int max_swaps = 16;
    bool print_stats_env = false;
    int steps = 0;
    uint64_t total_hits = 0, total_misses = 0, total_swaps = 0;
    double swap_ms = 0.0;
    std::vector<int8_t> in_hbm;
    std::vector<int32_t> slot_of;
    std::vector<int32_t> spare_slot;
    std::vector<float> score;
    std::vector<uint32_t> seen;
    std::vector<uint32_t> h_hits;
};

NemoChonk::NemoChonk(const GGUFFile & f, const NemoChonkConfig & c, const NemoOptions & o)
    : f_(f), c_(c), o_(o) {
    emb_ = &f_.at("token_embd.weight");
    h_emb_.resize(c_.n_embd);

    const auto devs = choose_devs();
    n_cards_ = (int) devs.size();
    for (int r = 0; r < n_cards_; ++r) devs_[r] = devs[r];
    const int ff_full = [&]() {
        for (int i = 0; i < c_.n_layer; ++i) if (c_.ffn_exp[i] > 0) return c_.ffn_exp[i];
        return 4096;
    }();
    if (ff_full % (n_cards_ * 128) != 0) throw std::runtime_error("nemochonk: expert ff not divisible by 128 * n_cards");
    // The kernels' LDS arrays have fixed sizes: a model past them would overwrite LDS silently
    auto fits = [](bool ok, const char * what) { if (!ok) throw std::runtime_error(std::string("nemochonk: unsupported shape: ") + what); };
    fits(c_.moe_latent > 0 && c_.moe_latent <= 768 && c_.moe_latent % 128 == 0, "moe_latent must be a multiple of 128, at most 768");
    fits(c_.n_expert > 0 && c_.n_expert <= 512, "more than 512 experts");
    fits(c_.n_expert_used > 0 && c_.n_expert_used <= c_.n_expert, "expert_used_count");
    fits(ff_full / n_cards_ <= 4096, "expert ff per card over 4096");
    for (int i = 0; i < c_.n_layer; ++i) fits(c_.ffn_exp[i] <= 0 || c_.ffn_exp[i] == ff_full, "expert ff differs between layers");
    fits(c_.head_dim == 256 && c_.idx_heads == 4 && c_.idx_dim == 128, "attention head 256, indexer 4 x 128 expected");

    fprintf(stderr, "nemochonk: %d card%s (", n_cards_, n_cards_ > 1 ? "s" : "");
    for (int r = 0; r < n_cards_; ++r) fprintf(stderr, "%sdev %d", r ? ", " : "", devs_[r]);
    fprintf(stderr, "), ctx %d, trunk %s, expert ff %d (%d/card)\n",
            o_.n_ctx, n_cards_ == 2 ? "tensor-split" : "single", ff_full, ff_full / n_cards_);

    // Allocate mapped coherent pinned host buffers (embedding + cross-card 3072-float exchange + prefill exchange)
    {
        ScopedDev sd(devs_[0]);
        G9_CK(hipHostMalloc(&h_emb_pin_, (size_t) c_.n_embd * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
        if (n_cards_ == 2) {
            for (int r = 0; r < 2; ++r) {
                G9_CK(hipHostMalloc(&h_xchg_[r], (size_t) 2 * c_.n_embd * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
                G9_CK(hipHostMalloc(&h_flag_[r], (size_t) 2 * 16 * sizeof(int), hipHostMallocMapped | hipHostMallocPortable));
                G9_CK(hipHostMalloc(&h_pf_xchg_[r], (size_t) PF_SLOTS * o_.n_ubatch * c_.n_embd * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
                memset(h_xchg_[r], 0, (size_t) 2 * c_.n_embd * sizeof(float));
                memset(h_flag_[r], 0, (size_t) 2 * 16 * sizeof(int));
            }
            G9_CK(hipHostMalloc(&h_xchg_err_, sizeof(int), hipHostMallocMapped | hipHostMallocPortable));
            *h_xchg_err_ = 0;
        }
    }

    pf_ = std::make_unique<PfScratch>();
    pf_->b_tok.resize(c_.n_expert);
    pf_->b_item.resize(c_.n_expert);
    {
        ScopedDev sd(devs_[0]);
        G9_CK(hipHostMalloc(&pf_->ids, (size_t) o_.n_ubatch * c_.n_expert_used * sizeof(int), hipHostMallocMapped | hipHostMallocPortable));
    }

    const bool use_mv9_env = !(getenv("G9_NEMO_MV9") && atoi(getenv("G9_NEMO_MV9")) == 0);
    size_t min_free = SIZE_MAX;

    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        card_[r] = std::make_unique<NemoCard>();
        NemoCard & C = *card_[r];
        C.dev = devs_[r];
        C.rank = r;
        C.n_cards = n_cards_;
        C.v_loc = c_.n_vocab / n_cards_;
        C.v_off = r * C.v_loc;
        C.ff_loc = ff_full / n_cards_;
        C.gdp_h_loc = c_.ssm_groups / n_cards_;
        C.gdp_h_off = r * C.gdp_h_loc;
        C.gdp_inner_loc = c_.ssm_inner / n_cards_;
        C.conv_dim_loc = c_.gdp_conv_dim() / n_cards_;
        C.attn_h_loc = c_.n_head / n_cards_;
        C.use_mv9 = use_mv9_env;
        G9_CK(hipStreamCreate(&C.st));
        C.gemm = std::make_unique<Gemm>(C.st);
        C.d_pos.alloc(sizeof(int));
        C.d_xchg_seq.alloc(sizeof(int));
        G9_CK(hipMemset(C.d_pos.p, 0, sizeof(int)));
        G9_CK(hipMemset(C.d_xchg_seq.p, 0, sizeof(int)));
#ifdef G9_GFX900
        C.mv9b.alloc();
        C.m9_step = mv9_step(C.st);
#endif

        C.moe_idx.assign(c_.n_layer, -1);
        C.attn_idx.assign(c_.n_layer, -1);
        C.gdp_idx.assign(c_.n_layer, -1);
        for (int i = 0; i < c_.n_layer; ++i) {
            if (c_.is_recr(i)) C.gdp_idx[i] = C.n_gdp++;
            else C.attn_idx[i] = C.n_attn++;
            if (c_.ffn_exp[i] > 0) { C.moe_idx[i] = C.n_moe++; C.moe_layer.push_back(i); }
        }

        auto skip = [&](const TensorInfo & t) {
            if (t.name == "token_embd.weight") return true;
            if (t.name.find("ffn_up_exps") != std::string::npos || t.name.find("ffn_down_exps") != std::string::npos) return true;
            const int b = blk_index(t.name);
            if (b >= c_.n_layer) return true;
            if (n_cards_ == 2 && t.name.find("ssm_conv1d") != std::string::npos) return true;   // uploaded sliced below
            return false;
        };
        auto slice = [&](const TensorInfo & t) -> TensorSlice {
            if (n_cards_ != 2) return TensorSlice{};
            if (t.name == "output.weight") return TensorSlice{1, c_.n_vocab, false, true};
            const int b = blk_index(t.name);
            if (b < 0 || b >= c_.n_layer) return TensorSlice{};
            const bool recr = c_.is_recr(b);
            if (recr) {
                const int dq = c_.ssm_groups * c_.ssm_state;   // 3072
                const int dv = c_.ssm_inner;                   // 1536
                if (t.name.find("attn_q.weight") != std::string::npos)      return TensorSlice{1, dq, false, false};
                if (t.name.find("attn_k.weight") != std::string::npos)      return TensorSlice{1, dq, false, false};
                if (t.name.find("attn_v.weight") != std::string::npos)      return TensorSlice{1, dv, false, false};
                if (t.name.find("attn_gate.weight") != std::string::npos)   return TensorSlice{1, dv, false, false};
                if (t.name.find("ssm_alpha.weight") != std::string::npos)   return TensorSlice{1, c_.ssm_groups, false, false};
                if (t.name.find("ssm_beta.weight") != std::string::npos)    return TensorSlice{1, c_.ssm_groups, false, false};
                if (t.name.find("attn_output.weight") != std::string::npos) return TensorSlice{0, dv, false, false};
            } else {
                const int hq = c_.n_head * c_.head_dim;        // 4096
                if (t.name.find("attn_q.weight") != std::string::npos)      return TensorSlice{1, hq, false, false};
                if (t.name.find("attn_output.weight") != std::string::npos) return TensorSlice{0, hq, false, false};
            }
            if (c_.ffn_dense[b] > 0) {
                const int ff = c_.ffn_dense[b];
                if (t.name.find("ffn_up.weight") != std::string::npos)      return TensorSlice{1, ff, false, false};
                if (t.name.find("ffn_down.weight") != std::string::npos)    return TensorSlice{0, ff, false, false};
            }
            if (c_.ffn_exp[b] > 0) {
                const int ff = c_.ffn_exp[b];
                if (t.name.find("ffn_up_shexp.weight") != std::string::npos)   return TensorSlice{1, ff, false, false};
                if (t.name.find("ffn_down_shexp.weight") != std::string::npos) return TensorSlice{0, ff, false, false};
            }
            return TensorSlice{};
        };
        auto layout_fn = [](const TensorInfo & t) -> V4Layout {
            return v4_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]);
        };
        C.W.load(f_, nemochonk_is_mat, skip, r == 0, slice, r, {}, layout_fn);

        // Upload contiguous sliced ssm_conv1d weights when n_cards == 2
        if (n_cards_ == 2) {
            C.conv_w_sliced.alloc((size_t) C.n_gdp * C.conv_dim_loc * 4 * sizeof(float));
            std::vector<float> tmp((size_t) C.conv_dim_loc * 4);
            const int dq_full = c_.ssm_groups * c_.ssm_state;      // 3072
            const int dq_loc  = C.gdp_h_loc * c_.ssm_state;        // 1536
            const int dv_full = c_.ssm_inner;                      // 1536
            const int dv_loc  = C.gdp_inner_loc;                   // 768
            for (int il = 0; il < c_.n_layer; ++il) {
                if (!c_.is_recr(il)) continue;
                const int g = C.gdp_idx[il];
                const TensorInfo & tc = f_.at("blk." + std::to_string(il) + ".ssm_conv1d.weight");
                const float * src = (const float *) f_.data(tc);
                int out_c = 0;
                // q (1 segment) + k (3 segments)
                for (int seg = 0; seg < 1 + c_.ssm_householder; ++seg) {
                    const int src_c0 = seg * dq_full + r * dq_loc;
                    memcpy(tmp.data() + (size_t) out_c * 4, src + (size_t) src_c0 * 4, (size_t) dq_loc * 4 * sizeof(float));
                    out_c += dq_loc;
                }
                // v (3 segments)
                const int v_base = (1 + c_.ssm_householder) * dq_full;
                for (int seg = 0; seg < c_.ssm_householder; ++seg) {
                    const int src_c0 = v_base + seg * dv_full + r * dv_loc;
                    memcpy(tmp.data() + (size_t) out_c * 4, src + (size_t) src_c0 * 4, (size_t) dv_loc * 4 * sizeof(float));
                    out_c += dv_loc;
                }
                G9_CK(hipMemcpy(C.conv_w_sliced.as<float>() + (size_t) g * C.conv_dim_loc * 4,
                                tmp.data(), tmp.size() * sizeof(float), hipMemcpyHostToDevice));
            }
        }

        // Bind layer pointers
        C.L.resize(c_.n_layer);
        for (int il = 0; il < c_.n_layer; ++il) {
            auto & lr = C.L[il];
            const std::string p = "blk." + std::to_string(il) + ".";
            lr.is_recr = c_.is_recr(il);
            lr.has_ffn = (c_.ffn_dense[il] > 0 || c_.ffn_exp[il] > 0);
            lr.is_moe = (c_.ffn_exp[il] > 0);
            lr.sub_idx = lr.is_recr ? C.gdp_idx[il] : C.attn_idx[il];
            lr.m_idx = C.moe_idx[il];
            lr.hc_attn_read  = C.W.vec(p + "hc_attn_read.weight");
            lr.hc_attn_write = C.W.vec(p + "hc_attn_write.weight");
            lr.hc_attn_mix   = C.W.vec(p + "hc_attn_mix.weight");
            lr.attn_norm     = C.W.vec(p + "attn_norm.weight");
            lr.wq = &C.W.mat(p + "attn_q.weight");
            lr.wk = &C.W.mat(p + "attn_k.weight");
            lr.wv = &C.W.mat(p + "attn_v.weight");
            lr.wo = &C.W.mat(p + "attn_output.weight");
            if (lr.is_recr) {
                lr.wg        = &C.W.mat(p + "attn_gate.weight");
                lr.ssm_alpha = &C.W.mat(p + "ssm_alpha.weight");
                lr.ssm_beta  = &C.W.mat(p + "ssm_beta.weight");
                lr.ssm_conv1d = (n_cards_ == 2)
                    ? (C.conv_w_sliced.as<float>() + (size_t) lr.sub_idx * C.conv_dim_loc * 4)
                    : C.W.vec(p + "ssm_conv1d.weight");
                lr.ssm_a      = C.W.vec(p + "ssm_a.weight") + C.gdp_h_off;
                lr.ssm_dt_b   = C.W.vec(p + "ssm_dt.bias") + C.gdp_h_off;
                lr.ssm_norm   = C.W.vec(p + "ssm_norm.weight") + C.gdp_h_off * c_.ssm_v_dim();
            } else {
                lr.idx_q_b      = &C.W.mat(p + "indexer.attn_q_b.weight");
                lr.idx_k        = &C.W.mat(p + "indexer.attn_k.weight");
                lr.idx_proj     = C.W.vec(p + "indexer.proj.weight");
                lr.idx_q_norm   = C.W.vec(p + "indexer.q_norm.weight");
                lr.idx_q_norm_b = C.W.vec(p + "indexer.q_norm.bias");
                lr.idx_k_norm   = C.W.vec(p + "indexer.k_norm.weight");
                lr.idx_k_norm_b = C.W.vec(p + "indexer.k_norm.bias");
            }
            if (lr.has_ffn) {
                lr.ffn_norm     = C.W.vec(p + "ffn_norm.weight");
                lr.hc_ffn_read  = C.W.vec(p + "hc_ffn_read.weight");
                lr.hc_ffn_write = C.W.vec(p + "hc_ffn_write.weight");
                lr.hc_ffn_mix   = C.W.vec(p + "hc_ffn_mix.weight");
                if (lr.is_moe) {
                    lr.hc_moe_read      = C.W.vec(p + "hc_moe_read.weight");
                    lr.ffn_pre_exp_norm = C.W.vec(p + "ffn_pre_exp_norm.weight");
                    lr.ffn_routed_norm  = C.W.vec(p + "ffn_routed_norm.weight");
                    lr.ffn_gate_inp     = &C.W.mat(p + "ffn_gate_inp.weight");
                    lr.ffn_lat_down     = &C.W.mat(p + "ffn_latent_down.weight");
                    lr.ffn_lat_up       = &C.W.mat(p + "ffn_latent_up.weight");
                    lr.ffn_up_sh        = &C.W.mat(p + "ffn_up_shexp.weight");
                    lr.ffn_down_sh      = &C.W.mat(p + "ffn_down_shexp.weight");
                    lr.exp_probs_b      = C.W.vec(p + "exp_probs_b.bias");
                } else {
                    lr.ffn_up   = &C.W.mat(p + "ffn_up.weight");
                    lr.ffn_down = &C.W.mat(p + "ffn_down.weight");
                }
            }
        }
        C.hc_head_read = C.W.vec("hc_head_read.weight");
        C.output_norm  = C.W.vec("output_norm.weight");
        C.output_w     = &C.W.mat("output.weight");
        for (int64_t row = 0; row < C.output_w->L.N; row += HEAD_ROWS) {   // v4 layout: whole 64-row groups, one after the other
            DevMat W = *C.output_w;
            W.d += (size_t) (row / 64) * W.L.rg_bytes;
            W.L.N = std::min<int64_t>(HEAD_ROWS, C.output_w->L.N - row);
            W.L.n_rg = (W.L.N + 63) / 64;
            W.L.mat_bytes = W.L.bytes = (size_t) W.L.n_rg * W.L.rg_bytes;
            C.head_part.push_back(W);
        }

        // Allocate state & scratch buffers
        C.conv_state.alloc((size_t) C.n_gdp * 3 * C.conv_dim_loc * sizeof(float));
        C.ssm_state.alloc((size_t) C.n_gdp * C.gdp_h_loc * c_.ssm_v_dim() * c_.ssm_state * sizeof(float));
        C.k_cache.alloc((size_t) C.n_attn * o_.n_ctx * c_.head_dim * sizeof(__half));
        C.v_cache.alloc((size_t) C.n_attn * o_.n_ctx * c_.head_dim * sizeof(__half));
        C.ik_cache.alloc((size_t) C.n_attn * o_.n_ctx * c_.idx_dim * sizeof(__half));

        C.streams.alloc((size_t) 3 * c_.n_embd * sizeof(float));
        C.cur.alloc((size_t) c_.n_embd * sizeof(float));
        C.shortcut.alloc((size_t) c_.n_embd * sizeof(float));
        C.tmp_embd.alloc((size_t) c_.n_embd * sizeof(float));
        int max_k = std::max(c_.n_embd, C.ff_loc);
        for (int ffd : c_.ffn_dense) max_k = std::max(max_k, ffd / n_cards_);
        C.q8_buf.alloc(q8_bytes(max_k));
        C.qkv.alloc((size_t) C.conv_dim_loc * sizeof(float));
        C.mixed.alloc((size_t) C.conv_dim_loc * sizeof(float));
        C.gdp_gate.alloc((size_t) C.gdp_inner_loc * sizeof(float));
        C.gdp_alpha.alloc((size_t) C.gdp_h_loc * sizeof(float));
        C.gdp_beta.alloc((size_t) C.gdp_h_loc * c_.ssm_householder * sizeof(float));
        C.gdp_out.alloc((size_t) C.gdp_inner_loc * sizeof(float));
        C.attn_q.alloc((size_t) C.attn_h_loc * c_.head_dim * sizeof(float));
        C.attn_k.alloc((size_t) c_.head_dim * sizeof(float));
        C.attn_v.alloc((size_t) c_.head_dim * sizeof(float));
        C.attn_out.alloc((size_t) C.attn_h_loc * c_.head_dim * sizeof(float));
        C.idx_ik.alloc((size_t) c_.idx_dim * sizeof(float));
        C.idx_qn.alloc((size_t) c_.n_embd * sizeof(float));
        C.idx_iq.alloc((size_t) c_.idx_heads * c_.idx_dim * sizeof(float));
        C.idx_iw.alloc((size_t) c_.idx_heads * sizeof(float));
        C.idx_scores.alloc((size_t) o_.n_ctx * sizeof(float));
        C.idx_topk.alloc((size_t) c_.idx_topk * sizeof(int));
        C.dense_h.alloc((size_t) max_k * sizeof(float));
        C.router_logits.alloc((size_t) c_.n_expert * sizeof(float));
        C.exp_ids.alloc((size_t) c_.n_expert_used * sizeof(int));
        C.exp_wts.alloc((size_t) c_.n_expert_used * sizeof(float));
        C.lat_in.alloc((size_t) c_.moe_latent * sizeof(float));
        C.moe_h.alloc((size_t) c_.n_expert_used * C.ff_loc * sizeof(float));
        C.moe_part.alloc((size_t) c_.n_expert_used * c_.moe_latent * sizeof(float));
        C.lat_norm.alloc((size_t) c_.moe_latent * sizeof(float));
        C.sh_h.alloc((size_t) C.ff_loc * sizeof(float));
        C.sh_out.alloc((size_t) c_.n_embd * sizeof(float));
        C.lat_up_out.alloc((size_t) c_.n_embd * sizeof(float));
        C.logits.alloc((size_t) C.v_loc * sizeof(float));
        C.argmax_v.alloc(64 * sizeof(float));
        C.argmax_i.alloc(64 * sizeof(int32_t));

        // Batched prefill scratch (allocated BEFORE hipMemGetInfo so ExpCache budget stays exact!)
        const int U = o_.n_ubatch;
        const int dq_l = C.gdp_h_loc * c_.ssm_state;
        const int dk_l = dq_l * c_.ssm_householder;
        const int dv_l = C.gdp_inner_loc * c_.ssm_householder;
        C.pf_emb.alloc((size_t) U * c_.n_embd * sizeof(float));
        C.pf_streams.alloc((size_t) U * 3 * c_.n_embd * sizeof(float));
        C.pf_cur.alloc((size_t) U * c_.n_embd * sizeof(float));
        C.pf_shortcut.alloc((size_t) U * c_.n_embd * sizeof(float));
        C.pf_tmp.alloc((size_t) U * c_.n_embd * sizeof(float));
        C.pf_q.alloc((size_t) U * dq_l * sizeof(float));
        C.pf_k.alloc((size_t) U * dk_l * sizeof(float));
        C.pf_v.alloc((size_t) U * dv_l * sizeof(float));
        C.pf_mixed.alloc((size_t) U * C.conv_dim_loc * sizeof(float));
        C.pf_gate.alloc((size_t) U * C.gdp_inner_loc * sizeof(float));
        C.pf_alpha.alloc((size_t) U * C.gdp_h_loc * sizeof(float));
        C.pf_beta.alloc((size_t) U * C.gdp_h_loc * c_.ssm_householder * sizeof(float));
        C.pf_gdp_out.alloc((size_t) U * C.gdp_inner_loc * sizeof(float));
        C.pf_aq.alloc((size_t) U * C.attn_h_loc * c_.head_dim * sizeof(float));
        C.pf_ak.alloc((size_t) U * c_.head_dim * sizeof(float));
        C.pf_av.alloc((size_t) U * c_.head_dim * sizeof(float));
        C.pf_aout.alloc((size_t) U * C.attn_h_loc * c_.head_dim * sizeof(float));
        C.pf_ik.alloc((size_t) U * c_.idx_dim * sizeof(float));
        C.pf_qn.alloc((size_t) U * c_.n_embd * sizeof(float));
        C.pf_iq.alloc((size_t) U * c_.idx_heads * c_.idx_dim * sizeof(float));
        C.pf_iw.alloc((size_t) U * c_.idx_heads * sizeof(float));
        C.pf_topk_all.alloc((size_t) U * c_.idx_topk * sizeof(int));
        if (o_.n_ctx > c_.idx_topk) {   // up to 16 tokens' scores at once, within 4 MiB (always one row)
            C.pf_score_rows = std::max(1, (int) std::min<size_t>(std::min(16, U), ((size_t) 4 << 20) / ((size_t) o_.n_ctx * sizeof(float))));
            C.pf_scores.alloc((size_t) C.pf_score_rows * o_.n_ctx * sizeof(float));
        }
        C.pf_dense_h.alloc((size_t) U * max_k * sizeof(float));
        C.pf_rlogits.alloc((size_t) U * c_.n_expert * sizeof(float));
        C.pf_ids.alloc((size_t) U * c_.n_expert_used * sizeof(int));
        C.pf_wts.alloc((size_t) U * c_.n_expert_used * sizeof(float));
        C.pf_grps.alloc((size_t) (U * c_.n_expert_used + c_.n_expert) * sizeof(NemoExpGrp));
        C.pf_lat_in.alloc((size_t) U * c_.moe_latent * sizeof(float));
        C.pf_moe_h.alloc((size_t) U * c_.n_expert_used * C.ff_loc * sizeof(float));
        C.pf_moe_part.alloc((size_t) U * c_.n_expert_used * c_.moe_latent * sizeof(float));
        C.pf_lat_sum.alloc((size_t) U * c_.moe_latent * sizeof(float));
        C.pf_lat_norm.alloc((size_t) U * c_.moe_latent * sizeof(float));
        C.pf_sh_h.alloc((size_t) U * C.ff_loc * sizeof(float));
        C.pf_sh_out.alloc((size_t) U * c_.n_embd * sizeof(float));
        C.pf_lat_up.alloc((size_t) U * c_.n_embd * sizeof(float));

        C.d_up_ptrs.alloc((size_t) C.n_moe * c_.n_expert * sizeof(uint8_t *));
        C.d_dn_ptrs.alloc((size_t) C.n_moe * c_.n_expert * sizeof(uint8_t *));
        if (r == 0) {
            G9_CK(hipEventCreateWithFlags(&C.ev_ids, hipEventDisableTiming));
            C.d_hits.alloc((size_t) C.n_moe * c_.n_expert * sizeof(uint32_t));
            G9_CK(hipMemset(C.d_hits.p, 0, C.d_hits.n));
        }

        G9_CK(hipHostGetDevicePointer((void **) &C.d_emb_pin, h_emb_pin_, 0));
        if (n_cards_ == 2) {
            G9_CK(hipHostGetDevicePointer((void **) &C.d_xchg_mine, h_xchg_[r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_xchg_other, h_xchg_[1 - r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_flag_mine, h_flag_[r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_flag_other, h_flag_[1 - r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_xchg_err, h_xchg_err_, 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_pf_other, h_pf_xchg_[1 - r], 0));
            int wall_khz = 25000;
            (void) hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, C.dev);
            C.wait_lim = (unsigned long long) std::max(1000, wall_khz) * 10000ULL;
        }

        size_t fr = 0, tot = 0;
        G9_CK(hipMemGetInfo(&fr, &tot));
        min_free = std::min(min_free, fr);
    }

    // ---- Build Bundled MXFP4 HBM2 + Zero-Copy GTT ExpCache ----
    const int n_moe = card_[0]->n_moe;
    const int ff_loc = card_[0]->ff_loc;
    const size_t up_b = mx4_mat_bytes(c_.moe_latent, ff_loc);
    const size_t dn_b = mx4_mat_bytes(ff_loc, c_.moe_latent);
    const size_t slab_b = up_b + dn_b;
    const size_t total_exp_b = (size_t) n_moe * c_.n_expert * slab_b;
    const size_t hbm_budget = env_bytes_pct(min_free, total_exp_b);
    const int h_per = std::min(c_.n_expert, (int) (hbm_budget / ((size_t) n_moe * slab_b)));
    const int c_per = c_.n_expert - h_per;

    exp_ = std::make_unique<ExpState>();
    exp_->n_moe = n_moe;
    exp_->n_exp = c_.n_expert;
    exp_->h_per = h_per;
    exp_->c_per = c_per;
    if (const char * e = getenv("G9_EXP_PROMOTE"); e && *e) exp_->promote_every = std::max(0, atoi(e));
    if (const char * e = getenv("G9_EXP_MAX_SWAPS"); e && *e) exp_->max_swaps = std::max(1, std::min(64, atoi(e)));
    exp_->print_stats_env = (getenv("G9_EXP_STATS") && atoi(getenv("G9_EXP_STATS")) != 0);
    exp_->in_hbm.assign((size_t) n_moe * c_.n_expert, 0);
    exp_->slot_of.assign((size_t) n_moe * c_.n_expert, 0);
    exp_->spare_slot.assign(n_moe, c_per);
    exp_->score.assign((size_t) n_moe * c_.n_expert, 0.0f);
    exp_->seen.assign((size_t) n_moe * c_.n_expert, 0u);
    exp_->h_hits.assign((size_t) n_moe * c_.n_expert, 0u);
    for (int m = 0; m < n_moe; ++m) {
        for (int e = 0; e < c_.n_expert; ++e) {
            const size_t id = (size_t) m * c_.n_expert + e;
            if (e < h_per) { exp_->in_hbm[id] = 1; exp_->slot_of[id] = e; }
            else           { exp_->in_hbm[id] = 0; exp_->slot_of[id] = e - h_per; }
        }
    }

    auto t_exp0 = std::chrono::steady_clock::now();
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        C.up_bytes = up_b;
        C.dn_bytes = dn_b;
        C.slab_bytes = slab_b;
        C.up_nsb = c_.moe_latent / 128;
        C.dn_nsb = ff_loc / 128;
        C.up_rg_bytes = (size_t) C.up_nsb * MX4_SB_BYTES;
        C.dn_rg_bytes = (size_t) C.dn_nsb * MX4_SB_BYTES;
        C.h_per_layer = h_per;
        C.c_per_layer = c_per;
        if (h_per > 0) G9_CK(hipMalloc(&C.hbm_pool, (size_t) n_moe * h_per * slab_b));
        if (c_per > 0) {
            const size_t gtt_sz = (size_t) n_moe * (c_per + 1) * slab_b;
            G9_CK(hipHostMalloc(&C.gtt_host, gtt_sz, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocNonCoherent));
            G9_CK(hipHostGetDevicePointer((void **) &C.gtt_dev, C.gtt_host, 0));
        }
    }

    const size_t stage_bytes = (size_t) std::max(1, h_per) * slab_b;
    std::vector<uint8_t> stage(stage_bytes);
    std::vector<uint8_t *> up_ptrs[2], dn_ptrs[2];
    for (int r = 0; r < n_cards_; ++r) {
        up_ptrs[r].resize((size_t) n_moe * c_.n_expert);
        dn_ptrs[r].resize((size_t) n_moe * c_.n_expert);
    }
    for (int m = 0; m < n_moe; ++m) {
        const int il = card_[0]->moe_layer[m];
        const std::string p = "blk." + std::to_string(il) + ".";
        const TensorInfo & tu = f_.at(p + "ffn_up_exps.weight");
        const TensorInfo & td = f_.at(p + "ffn_down_exps.weight");
        if (tu.type != GGML_TYPE_MXFP4 || td.type != GGML_TYPE_MXFP4)
            throw std::runtime_error("nemochonk: expected MXFP4 experts in " + p);
        const uint8_t * raw_u = f_.data(tu);
        const uint8_t * raw_d = f_.data(td);
        const size_t raw_u_mat = (size_t) tu.ne[1] * (size_t) (tu.ne[0] / 32) * 17;
        const size_t raw_d_mat = (size_t) td.ne[1] * (size_t) (td.ne[0] / 32) * 17;

        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            const int row0 = r * ff_loc;
            const int k0 = r * ff_loc;
            if (h_per > 0) {
#pragma omp parallel for schedule(static)
                for (int e = 0; e < h_per; ++e) {
                    uint8_t * dst = stage.data() + (size_t) e * slab_b;
                    repack_mxfp4_slice(raw_u + (size_t) e * raw_u_mat, c_.moe_latent, row0, 0, c_.moe_latent, ff_loc, dst);
                    repack_mxfp4_slice(raw_d + (size_t) e * raw_d_mat, ff_full, 0, k0, ff_loc, c_.moe_latent, dst + up_b);
                }
                G9_CK(hipMemcpy(C.hbm_slot_ptr(m, 0), stage.data(), (size_t) h_per * slab_b, hipMemcpyHostToDevice));
            }
            if (c_per > 0) {
#pragma omp parallel for schedule(static)
                for (int e = h_per; e < c_.n_expert; ++e) {
                    uint8_t * dst = C.gtt_slot_host(m, e - h_per);
                    repack_mxfp4_slice(raw_u + (size_t) e * raw_u_mat, c_.moe_latent, row0, 0, c_.moe_latent, ff_loc, dst);
                    repack_mxfp4_slice(raw_d + (size_t) e * raw_d_mat, ff_full, 0, k0, ff_loc, c_.moe_latent, dst + up_b);
                }
            }
            for (int e = 0; e < c_.n_expert; ++e) {
                const size_t id = (size_t) m * c_.n_expert + e;
                uint8_t * base = (e < h_per) ? C.hbm_slot_ptr(m, e) : C.gtt_slot_dev(m, e - h_per);
                up_ptrs[r][id] = base;
                dn_ptrs[r][id] = base + up_b;
            }
        }
    }
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        G9_CK(hipMemcpy(C.d_up_ptrs.p, up_ptrs[r].data(), up_ptrs[r].size() * sizeof(uint8_t *), hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(C.d_dn_ptrs.p, dn_ptrs[r].data(), dn_ptrs[r].size() * sizeof(uint8_t *), hipMemcpyHostToDevice));
    }
    const double t_exp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count();
    fprintf(stderr, "nemochonk: MXFP4 ExpCache %d/%d experts/layer in HBM2 (%.1f%%), %.2f GiB HBM2 + %.2f GiB GTT/card, repacked in %.1f s (promote=%d, max_swaps=%d, mv9=%d, graph=%d)\n",
            h_per, c_.n_expert, 100.0 * h_per / c_.n_expert,
            (double) ((size_t) n_moe * h_per * slab_b) / (double) (1ULL << 30),
            (double) ((size_t) n_moe * (c_per > 0 ? c_per + 1 : 0) * slab_b) / (double) (1ULL << 30),
            t_exp, exp_->promote_every, exp_->max_swaps, use_mv9_env ? 1 : 0, DGraphs::enabled() ? 1 : 0);

    reset();
}

NemoChonk::~NemoChonk() {
    if (exp_ && exp_->print_stats_env) print_stats();
    for (int r = 0; r < n_cards_; ++r) card_[r].reset();
    if (h_emb_pin_) (void) hipHostFree(h_emb_pin_);
    for (int r = 0; r < 2; ++r) {
        if (h_xchg_[r]) (void) hipHostFree(h_xchg_[r]);
        if (h_flag_[r]) (void) hipHostFree(h_flag_[r]);
        if (h_pf_xchg_[r]) (void) hipHostFree(h_pf_xchg_[r]);
    }
    if (h_xchg_err_) (void) hipHostFree(h_xchg_err_);
}

void NemoChonk::sync_all() const {
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        G9_CK(hipStreamSynchronize(card_[r]->st));
    }
    emb_busy_ = false;
    if (h_xchg_err_ && *h_xchg_err_) throw std::runtime_error("nemochonk: cross-card exchange timeout");
}

void NemoChonk::reset() {
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        G9_CK(hipStreamSynchronize(card_[r]->st));
    }
    emb_busy_ = false;
    if (h_xchg_err_ && *h_xchg_err_) {
        *h_xchg_err_ = 0;
        for (int r = 0; r < n_cards_; ++r) {
            memset(h_flag_[r], 0, (size_t) 2 * 16 * sizeof(int));
            ScopedDev sd(devs_[r]);
            G9_CK(hipMemset(card_[r]->d_xchg_seq.p, 0, sizeof(int)));
        }
    }
    n_past_ = 0;
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        G9_CK(hipMemset(card_[r]->conv_state.p, 0, card_[r]->conv_state.n));
        G9_CK(hipMemset(card_[r]->ssm_state.p, 0, card_[r]->ssm_state.n));
    }
}

void NemoChonk::maybe_promote(bool force_stats) {
    if (!exp_ || exp_->c_per == 0) return;
    const bool force_promo = (exp_->steps < 0);
    if (force_promo) exp_->steps = 0;
    if (!force_stats && !force_promo) {
        ++exp_->steps;
        const int iv = exp_->promote_every > 0 ? exp_->promote_every : 16;
        if (exp_->steps % iv != 0) return;
    }

    const int n_moe = exp_->n_moe, n_exp = exp_->n_exp;
    sync_all();
    {
        ScopedDev sd(devs_[0]);
        G9_CK(hipMemcpy(exp_->h_hits.data(), card_[0]->d_hits.p, (size_t) n_moe * n_exp * sizeof(uint32_t), hipMemcpyDeviceToHost));
        G9_CK(hipMemset(card_[0]->d_hits.p, 0, (size_t) n_moe * n_exp * sizeof(uint32_t)));
    }

    for (int m = 0; m < n_moe; ++m) {
        for (int e = 0; e < n_exp; ++e) {
            const size_t id = (size_t) m * n_exp + e;
            const uint32_t d = exp_->h_hits[id];
            if (exp_->in_hbm[id]) exp_->total_hits += d;
            else                  exp_->total_misses += d;
            exp_->score[id] = exp_->score[id] * 0.90f + (float) d;
            exp_->seen[id] += d;
        }
    }
    if (force_stats || exp_->promote_every == 0 || exp_->h_per == 0) return;

    // Per layer: the coldest residents against the hottest GTT experts, pair by pair while the gain passes the hysteresis. An expert
    // is in one pair at most, so every pointer is patched at most once a cycle.
    struct Cand { float gain; int m, cold_e, hot_e; };
    std::vector<Cand> cands;
    std::vector<int> hots, colds;
    auto worth = [](float sc_c, float sc_h) { return sc_c > sc_h * 1.15f + 0.5f; };
    for (int m = 0; m < n_moe; ++m) {
        const float * sc = exp_->score.data() + (size_t) m * n_exp;
        const int8_t * hot = exp_->in_hbm.data() + (size_t) m * n_exp;
        const uint32_t * seen = exp_->seen.data() + (size_t) m * n_exp;
        hots.clear(); colds.clear();
        float lo = 1e30f;
        for (int e = 0; e < n_exp; ++e) if (hot[e]) { hots.push_back(e); lo = std::min(lo, sc[e]); }
        for (int e = 0; e < n_exp; ++e) if (!hot[e] && seen[e] >= 2u && worth(sc[e], lo)) colds.push_back(e);
        const int lim = std::min({(int) hots.size(), (int) colds.size(), exp_->max_swaps});
        if (lim == 0) continue;
        std::partial_sort(hots.begin(), hots.begin() + lim, hots.end(), [&](int a, int b) { return sc[a] != sc[b] ? sc[a] < sc[b] : a < b; });
        std::partial_sort(colds.begin(), colds.begin() + lim, colds.end(), [&](int a, int b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; });
        for (int i = 0; i < lim && worth(sc[colds[i]], sc[hots[i]]); ++i)
            cands.push_back({sc[colds[i]] - sc[hots[i]], m, colds[i], hots[i]});
    }
    if (cands.empty()) return;
    std::stable_sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.gain > b.gain; });
    const int n_sw = std::min((int) cands.size(), exp_->max_swaps);

    auto t0 = std::chrono::steady_clock::now();
    PatchBatch pb[2];
    auto flush = [&](int r) {   // behind the copies on the card's stream; the batch is a kernel argument, so it can be filled again
        if (pb[r].n == 0) return;
        ScopedDev sd(devs_[r]);
        k_nemo_patch_ptrs<<<1, 64, 0, card_[r]->st>>>(pb[r]);
        pb[r].n = 0;
    };
    for (int i = 0; i < n_sw; ++i) {
        const auto & ca = cands[i];
        const size_t ic = (size_t) ca.m * n_exp + ca.cold_e;
        const size_t ih = (size_t) ca.m * n_exp + ca.hot_e;
        const int h_slot = exp_->slot_of[ih];
        const int c_slot = exp_->slot_of[ic];
        const int sp_slot = exp_->spare_slot[ca.m];   // a second swap of the layer: the GTT slot the first one emptied

        for (int r = 0; r < n_cards_; ++r) {
            if (pb[r].n + 4 > 64) flush(r);
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            uint8_t * hbm_p = C.hbm_slot_ptr(ca.m, h_slot);
            uint8_t * sp_h  = C.gtt_slot_host(ca.m, sp_slot);
            uint8_t * c_h   = C.gtt_slot_host(ca.m, c_slot);
            uint8_t * sp_d  = C.gtt_slot_dev(ca.m, sp_slot);
            G9_CK(hipMemcpyAsync(sp_h, hbm_p, C.slab_bytes, hipMemcpyDeviceToHost, C.st));
            G9_CK(hipMemcpyAsync(hbm_p, c_h, C.slab_bytes, hipMemcpyHostToDevice, C.st));
            uint8_t ** up_tbl = C.d_up_ptrs.as<uint8_t *>() + (size_t) ca.m * n_exp;
            uint8_t ** dn_tbl = C.d_dn_ptrs.as<uint8_t *>() + (size_t) ca.m * n_exp;
            pb[r].items[pb[r].n++] = {up_tbl, ca.cold_e, hbm_p};
            pb[r].items[pb[r].n++] = {dn_tbl, ca.cold_e, hbm_p + C.up_bytes};
            pb[r].items[pb[r].n++] = {up_tbl, ca.hot_e, sp_d};
            pb[r].items[pb[r].n++] = {dn_tbl, ca.hot_e, sp_d + C.up_bytes};
        }
        exp_->in_hbm[ic] = 1; exp_->slot_of[ic] = h_slot;
        exp_->in_hbm[ih] = 0; exp_->slot_of[ih] = sp_slot;
        exp_->spare_slot[ca.m] = c_slot;
        ++exp_->total_swaps;
    }
    for (int r = 0; r < n_cards_; ++r) flush(r);
    sync_all();
    exp_->swap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void NemoChonk::print_stats() const {
    if (!exp_) return;
    const_cast<NemoChonk *>(this)->maybe_promote(true);
    const uint64_t tot = exp_->total_hits + exp_->total_misses;
    fprintf(stderr, "exp_cache: %llu / %llu hits (%.2f%%), %llu swaps (%.2f ms total), graphs %d cap / %lld rep\n",
            (unsigned long long) exp_->total_hits, (unsigned long long) tot,
            tot ? 100.0 * (double) exp_->total_hits / (double) tot : 100.0,
            (unsigned long long) exp_->total_swaps, exp_->swap_ms,
            card_[0]->graphs.captures(), (long long) card_[0]->graphs.replays());
}

const float * NemoChonk::decode(int token) {
    if (n_past_ >= o_.n_ctx) throw std::runtime_error("nemochonk: context length exceeded");
    maybe_promote(false);
    if (emb_busy_) sync_all();

    embed_row(f_, *emb_, token, h_emb_pin_);
    const int pos = n_past_;
    const int var = (pos + 1 > c_.idx_topk) ? 1 : 0;
    const int D = c_.n_embd;
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    const float mqa_scale = 1.0f / sqrtf((float) c_.head_dim);
    const float idx_scale = 1.0f / sqrtf((float) (c_.idx_heads * c_.idx_dim));

    auto record_step = [&](NemoCard & C, int variant) {
        hipStream_t st = C.st;
        const int r = C.rank;
        const int * d_pos = C.d_pos.as<int>();
        int * d_seq = C.d_xchg_seq.as<int>();

        k_nemo_init_streams<<<(D + 255) / 256, 256, 0, st>>>(C.d_emb_pin, C.streams.as<float>(), D);

        for (int il = 0; il < c_.n_layer; ++il) {
            const auto & lr = C.L[il];

            // 1. Wide-residual read: attn input AND (if MoE) shortcut input BEFORE mixer!
            k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_attn_read, lr.attn_norm, C.cur.as<float>(), D, c_.eps_rms);
            if (lr.is_moe) {
                k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_moe_read, lr.ffn_pre_exp_norm, C.shortcut.as<float>(), D, c_.eps_rms);
            }

            // 2. Mixer: GDP or Sparse-MQA (tensor-split across heads!)
            quantize_q8_1(C.cur.as<float>(), C.q8_buf.p, D, 1, st);
            if (lr.is_recr) {
                const int g = lr.sub_idx;
                float * qkv = C.qkv.as<float>();
                const int dq = C.gdp_h_loc * c_.ssm_state;                     // 1536/card
                const int dk = dq * c_.ssm_householder;                        // 4608/card
                const int dv = C.gdp_inner_loc * c_.ssm_householder;           // 2304/card
                // 5-matrix fused mv9 on `cur`!
                const DevMat * gm[5] = {lr.wq, lr.wk, lr.wv, lr.wg, lr.ssm_beta};
                float * go[5] = {qkv, qkv + dq, qkv + dq + dk, C.gdp_gate.as<float>(), C.gdp_beta.as<float>()};
                const int64_t gs[5] = {dq, dk, dv, C.gdp_inner_loc, C.gdp_h_loc * c_.ssm_householder};
                nemo_mv_q8_multi(C, gm, go, gs, 5, C.q8_buf.p, D / QK8, 1, false);
                nemo_mv_q8_one(C, *lr.ssm_alpha, C.q8_buf.p, D / QK8, C.gdp_alpha.as<float>(), C.gdp_h_loc, 1, true);

                float * c_st = C.conv_state.as<float>() + (size_t) g * 3 * C.conv_dim_loc;
                k_nemo_conv_silu<<<(C.conv_dim_loc + 255) / 256, 256, 0, st>>>(qkv, c_st, lr.ssm_conv1d, C.mixed.as<float>(), C.conv_dim_loc);

                float * s_st = C.ssm_state.as<float>() + (size_t) g * C.gdp_h_loc * c_.ssm_v_dim() * c_.ssm_state;
                k_nemo_gdp_step<<<C.gdp_h_loc, 256, 0, st>>>(
                    C.mixed.as<float>(), C.gdp_gate.as<float>(), C.gdp_alpha.as<float>(), C.gdp_beta.as<float>(),
                    lr.ssm_a, lr.ssm_dt_b, lr.ssm_norm, s_st, C.gdp_out.as<float>(),
                    C.gdp_h_loc, c_.ssm_decay_min, c_.eps_rms);

                quantize_q8_1(C.gdp_out.as<float>(), C.q8_buf.p, C.gdp_inner_loc, 1, st);
                nemo_mv_q8_one(C, *lr.wo, C.q8_buf.p, C.gdp_inner_loc / QK8, C.tmp_embd.as<float>(), D, 1);
            } else {
                const int a = lr.sub_idx;
                // 4-matrix fused mv9 on `cur`!
                const DevMat * am[4] = {lr.wq, lr.wk, lr.wv, lr.idx_k};
                float * ao[4] = {C.attn_q.as<float>(), C.attn_k.as<float>(), C.attn_v.as<float>(), C.idx_ik.as<float>()};
                const int64_t as[4] = {C.attn_h_loc * c_.head_dim, c_.head_dim, c_.head_dim, c_.idx_dim};
                nemo_mv_q8_multi(C, am, ao, as, 4, C.q8_buf.p, D / QK8, 1, false);

                __half * kc = C.k_cache.as<__half>() + (size_t) a * o_.n_ctx * c_.head_dim;
                __half * vc = C.v_cache.as<__half>() + (size_t) a * o_.n_ctx * c_.head_dim;
                __half * ikc = C.ik_cache.as<__half>() + (size_t) a * o_.n_ctx * c_.idx_dim;

                k_nemo_store_kv_f16<<<1, 256, 0, st>>>(C.attn_k.as<float>(), C.attn_v.as<float>(), kc, vc, d_pos, c_.head_dim);
                k_nemo_layernorm<<<1, 256, 0, st>>>(C.idx_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b,
                                                     nullptr, ikc, d_pos, c_.idx_dim, c_.eps_ln);

                if (variant == 0) {
                    k_nemo_mqa<<<C.attn_h_loc, 256, 0, st>>>(C.attn_q.as<float>(), kc, vc, nullptr, d_pos, 0, mqa_scale, C.attn_out.as<float>());
                } else {
                    k_nemo_layernorm<<<1, 256, 0, st>>>(C.cur.as<float>(), lr.idx_q_norm, lr.idx_q_norm_b,
                                                         C.idx_qn.as<float>(), nullptr, nullptr, D, c_.eps_ln);
                    quantize_q8_1(C.idx_qn.as<float>(), C.q8_buf.p, D, 1, st);
                    nemo_mv_q8_one(C, *lr.idx_q_b, C.q8_buf.p, D / QK8, C.idx_iq.as<float>(), c_.idx_heads * c_.idx_dim, 1);
                    k_nemo_idx_proj<<<c_.idx_heads, 256, 0, st>>>(lr.idx_proj, C.cur.as<float>(), C.idx_iw.as<float>(), D, idx_scale);
                    k_nemo_idx_score<<<256, 256, 0, st>>>(C.idx_iq.as<float>(), C.idx_iw.as<float>(), ikc, C.idx_scores.as<float>(), d_pos);
                    k_nemo_idx_topk<<<1, 256, 0, st>>>(C.idx_scores.as<float>(), d_pos, c_.idx_topk, C.idx_topk.as<int>());
                    k_nemo_mqa<<<C.attn_h_loc, 256, 0, st>>>(C.attn_q.as<float>(), kc, vc, C.idx_topk.as<int>(), d_pos, c_.idx_topk, mqa_scale, C.attn_out.as<float>());
                }
                const int ao_k = C.attn_h_loc * c_.head_dim;
                quantize_q8_1(C.attn_out.as<float>(), C.q8_buf.p, ao_k, 1, st);
                nemo_mv_q8_one(C, *lr.wo, C.q8_buf.p, ao_k / QK8, C.tmp_embd.as<float>(), D, 1);
            }

            // 3. Fused 3-stream write + cross-card sum of mixer output (3072 floats = 12 KiB)
            k_nemo_hc_write<<<1, 256, 0, st>>>(
                C.streams.as<float>(), lr.hc_attn_mix, lr.hc_attn_write, C.tmp_embd.as<float>(), nullptr, D, D,
                C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);

            // 4. FFN (Dense or Latent Shortcut MoE)
            if (lr.has_ffn) {
                k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.cur.as<float>(), D, c_.eps_rms);
                if (!lr.is_moe) {
                    const int ff_loc = c_.ffn_dense[il] / C.n_cards;
                    quantize_q8_1(C.cur.as<float>(), C.q8_buf.p, D, 1, st);
                    nemo_mv_q8_one(C, *lr.ffn_up, C.q8_buf.p, D / QK8, C.dense_h.as<float>(), ff_loc, 1);
                    k_nemo_relu_sqr_clamp<<<(ff_loc + 255) / 256, 256, 0, st>>>(C.dense_h.as<float>(), ff_loc, clamp_c, inv_clamp);
                    quantize_q8_1(C.dense_h.as<float>(), C.q8_buf.p, ff_loc, 1, st);
                    nemo_mv_q8_one(C, *lr.ffn_down, C.q8_buf.p, ff_loc / QK8, C.tmp_embd.as<float>(), D, 1);
                    k_nemo_hc_write<<<1, 256, 0, st>>>(
                        C.streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.tmp_embd.as<float>(), nullptr, D, D,
                        C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);
                } else {
                    const int m = lr.m_idx;
                    const int ff_sh_loc = C.ff_loc;

                    // Router + Latent Down (both read pre-mixer `shortcut`!)
                    mv_f32(*lr.ffn_gate_inp, 0, C.shortcut.as<float>(), D, C.router_logits.as<float>(), c_.n_expert, 1, st);
                    uint32_t * hits_m = (r == 0) ? (C.d_hits.as<uint32_t>() + (size_t) m * c_.n_expert) : nullptr;
                    k_nemo_router512<<<1, 512, 0, st>>>(
                        C.router_logits.as<float>(), lr.exp_probs_b,
                        C.exp_ids.as<int>(), C.exp_wts.as<float>(), hits_m,
                        c_.n_expert, c_.n_expert_used, c_.router_bias_on_logits, c_.expert_weights_norm, c_.expert_weights_scale);

                    quantize_q8_1(C.shortcut.as<float>(), C.q8_buf.p, D, 1, st);
                    nemo_mv_q8_one(C, *lr.ffn_lat_down, C.q8_buf.p, D / QK8, C.lat_in.as<float>(), c_.moe_latent, 1);

                    // Routed MXFP4 experts (up + clamped ReLU^2, then weighted down)
                    const uint8_t * const * up_tbl = C.d_up_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
                    const uint8_t * const * dn_tbl = C.d_dn_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
                    k_nemo_mxfp4_up_act<<<dim3(C.ff_loc / 64, c_.n_expert_used), 256, 0, st>>>(
                        up_tbl, C.exp_ids.as<int>(), C.lat_in.as<float>(), C.moe_h.as<float>(),
                        c_.moe_latent, C.ff_loc, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp);
                    const dim3 dn_grid(c_.moe_latent / 64, c_.n_expert_used);
                    if (C.dn_nsb >= 8) {
                        k_nemo_mxfp4_down_w<8><<<dn_grid, 512, 0, st>>>(
                            dn_tbl, C.exp_ids.as<int>(), C.exp_wts.as<float>(), C.moe_h.as<float>(), C.moe_part.as<float>(),
                            C.ff_loc, c_.moe_latent, C.dn_nsb, C.dn_rg_bytes);
                    } else {
                        k_nemo_mxfp4_down_w<4><<<dn_grid, 256, 0, st>>>(
                            dn_tbl, C.exp_ids.as<int>(), C.exp_wts.as<float>(), C.moe_h.as<float>(), C.moe_part.as<float>(),
                            C.ff_loc, c_.moe_latent, C.dn_nsb, C.dn_rg_bytes);
                    }

                    // Sum top-10 + Cross-card 768-float exchange + RMSNorm (ffn_routed_norm)
                    k_nemo_xchg_rmsnorm<<<1, 256, 0, st>>>(
                        C.moe_part.as<float>(), lr.ffn_routed_norm, C.lat_norm.as<float>(),
                        c_.moe_latent, c_.n_expert_used, c_.eps_rms, D,
                        C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);

                    // Latent Up (768 -> 3072, identical on both cards)
                    quantize_q8_1(C.lat_norm.as<float>(), C.q8_buf.p, c_.moe_latent, 1, st);
                    nemo_mv_q8_one(C, *lr.ffn_lat_up, C.q8_buf.p, c_.moe_latent / QK8, C.lat_up_out.as<float>(), D, 1);

                    // Shared Expert (tensor-split 4096 -> 2048/card, reads post-mixer `cur`!)
                    quantize_q8_1(C.cur.as<float>(), C.q8_buf.p, D, 1, st);
                    nemo_mv_q8_one(C, *lr.ffn_up_sh, C.q8_buf.p, D / QK8, C.sh_h.as<float>(), ff_sh_loc, 1);
                    k_nemo_relu_sqr_clamp<<<(ff_sh_loc + 255) / 256, 256, 0, st>>>(C.sh_h.as<float>(), ff_sh_loc, clamp_c, inv_clamp);
                    quantize_q8_1(C.sh_h.as<float>(), C.q8_buf.p, ff_sh_loc, 1, st);
                    nemo_mv_q8_one(C, *lr.ffn_down_sh, C.q8_buf.p, ff_sh_loc / QK8, C.sh_out.as<float>(), D, 1);

                    // Fused cross-card sum of sh_out + add lat_up_out + 3-stream write!
                    k_nemo_hc_write<<<1, 256, 0, st>>>(
                        C.streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.sh_out.as<float>(), C.lat_up_out.as<float>(), D, D,
                        C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);
                }
            }
        }

        // Final head: read(hc_head_read, output_norm) -> row-split output.weight
        k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), C.hc_head_read, C.output_norm, C.cur.as<float>(), D, c_.eps_rms);
        quantize_q8_1(C.cur.as<float>(), C.q8_buf.p, D, 1, st);
        nemo_mv_q8_one(C, *C.output_w, C.q8_buf.p, D / QK8, C.logits.as<float>(), C.v_loc, 1);
    };

    if (DGraphs::enabled()) {
        const uint64_t gkey = DGraphs::key(1, var);
        // Capture both cards BEFORE launching either (avoids any cross-card capture skew!)
        for (int r = 0; r < n_cards_; ++r) {
            if (!card_[r]->graphs.has(gkey)) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
#ifdef G9_GFX900
                const uint32_t s0 = C.mv9b.seq;
                C.mv9b.rel = true; C.mv9b.seq0 = s0;
#endif
                C.graphs.capture(gkey, C.st, [&]() { record_step(C, var); });
#ifdef G9_GFX900
                C.mv9_launches[var] = (int) (C.mv9b.seq - s0);
                C.mv9b.seq = s0;
                C.mv9b.rel = false;
#endif
            }
        }
        // Launch BOTH cards back-to-back (~5 us skew!)
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            int m9_base = 0;
#ifdef G9_GFX900
            m9_base = (int) C.mv9b.seq;
#endif
            k_nemo_step_prep<<<1, 1, 0, C.st>>>(C.d_pos.as<int>(), pos, C.m9_step, m9_base);
            C.graphs.launch(gkey, C.st, [&]() {});
#ifdef G9_GFX900
            C.mv9b.seq += (uint32_t) C.mv9_launches[var];
#endif
        }
    } else {
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            k_nemo_step_prep<<<1, 1, 0, C.st>>>(C.d_pos.as<int>(), pos, C.m9_step, 0);
            record_step(C, var);
        }
    }

    emb_busy_ = true;
    ++n_past_;
    return card_[0]->logits.as<float>();
}

void NemoChonk::forward(const int32_t * tokens, int n, bool need_logits, float * all_logits) {
    if (n <= 0) return;
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("nemochonk: context length exceeded");
    if (n == 1 && !all_logits) { decode(tokens[0]); return; }
    for (int off = 0; off < n; off += o_.n_ubatch) {
        const int T = std::min(o_.n_ubatch, n - off);
        const bool last = (off + T == n);
        forward_chunk(tokens + off, T, (last && need_logits) || all_logits != nullptr,
                      all_logits ? (all_logits + (size_t) off * c_.n_vocab) : nullptr);
    }
}

void NemoChonk::forward_chunk(const int32_t * tokens, int T, bool need_logits, float * all_logits) {
    sync_all();
    const int pos0 = n_past_;
    const int D = c_.n_embd;
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    const float mqa_scale = 1.0f / sqrtf((float) c_.head_dim);
    const float idx_scale = 1.0f / sqrtf((float) (c_.idx_heads * c_.idx_dim));

    // 1. CPU embedding lookup for T tokens -> upload to both cards
    std::vector<float> & h_eb = pf_->emb;
    h_eb.resize((size_t) T * D);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) embed_row(f_, *emb_, tokens[t], h_eb.data() + (size_t) t * D);

    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        C.gemm->begin();
        G9_CK(hipMemcpyAsync(C.pf_emb.p, h_eb.data(), h_eb.size() * sizeof(float), hipMemcpyHostToDevice, C.st));
        k_nemo_init_streams_n<<<(T * D + 255) / 256, 256, 0, C.st>>>(C.pf_emb.as<float>(), C.pf_streams.as<float>(), D, T);
    }

    // Cross-card sum of n_floats: each card's half goes to pinned host memory (slot of h_pf_xchg_), and once a sync_all() is past,
    // the kernel that needs the sum reads the other card's half from there (PF_SLOTS).
    auto xchg_start = [&](float * buf0, float * buf1, int n_floats) {
        if (n_cards_ != 2) return 0;
        const int slot = pf_->slot;
        pf_->slot = (slot + 1) % PF_SLOTS;
        float * const buf[2] = {buf0, buf1};
        for (int r = 0; r < 2; ++r) {
            ScopedDev sd(devs_[r]);
            G9_CK(hipMemcpyAsync(h_pf_xchg_[r] + (size_t) slot * o_.n_ubatch * D, buf[r], (size_t) n_floats * sizeof(float), hipMemcpyDeviceToHost, card_[r]->st));
        }
        return slot;
    };
    auto xchg_other = [&](const NemoCard & C, int slot) -> const float * {
        return C.d_pf_other ? C.d_pf_other + (size_t) slot * o_.n_ubatch * D : nullptr;
    };

    int * const h_ids = pf_->ids;
    std::vector<NemoExpGrp> & h_grps = pf_->grps;
    auto & b_tok = pf_->b_tok;
    auto & b_item = pf_->b_item;

    for (int il = 0; il < c_.n_layer; ++il) {
        // ---- Mixer on both cards ----
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            const auto & lr = C.L[il];
            hipStream_t st = C.st;

            k_nemo_hc_read_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_attn_read, lr.attn_norm, C.pf_cur.as<float>(), D, c_.eps_rms);
            if (lr.is_moe) {
                k_nemo_hc_read_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_moe_read, lr.ffn_pre_exp_norm, C.pf_shortcut.as<float>(), D, c_.eps_rms);
            }

            if (lr.is_recr) {
                const int g = lr.sub_idx;
                const DevMat * gm4[4] = {lr.wq, lr.wk, lr.wv, lr.wg};
                float * go4[4] = {C.pf_q.as<float>(), C.pf_k.as<float>(), C.pf_v.as<float>(), C.pf_gate.as<float>()};
                C.gemm->run_multi(gm4, 4, C.pf_cur.as<float>(), D, go4, T);
                const DevMat * gm2[2] = {lr.ssm_alpha, lr.ssm_beta};
                float * go2[2] = {C.pf_alpha.as<float>(), C.pf_beta.as<float>()};
                C.gemm->run_multi(gm2, 2, C.pf_cur.as<float>(), D, go2, T);

                const int dq = C.gdp_h_loc * c_.ssm_state;
                const int dk = dq * c_.ssm_householder;
                const int dv = C.gdp_inner_loc * c_.ssm_householder;
                float * c_st = C.conv_state.as<float>() + (size_t) g * 3 * C.conv_dim_loc;
                k_nemo_conv_silu_n<<<(C.conv_dim_loc + 255) / 256, 256, 0, st>>>(
                    C.pf_q.as<float>(), C.pf_k.as<float>(), C.pf_v.as<float>(),
                    c_st, lr.ssm_conv1d, C.pf_mixed.as<float>(), dq, dk, dv, C.conv_dim_loc, T);

                float * s_st = C.ssm_state.as<float>() + (size_t) g * C.gdp_h_loc * c_.ssm_v_dim() * c_.ssm_state;
                k_nemo_gdp_step_n<<<C.gdp_h_loc, 256, 0, st>>>(
                    C.pf_mixed.as<float>(), C.pf_gate.as<float>(), C.pf_alpha.as<float>(), C.pf_beta.as<float>(),
                    lr.ssm_a, lr.ssm_dt_b, lr.ssm_norm, s_st, C.pf_gdp_out.as<float>(),
                    C.gdp_h_loc, C.conv_dim_loc, T, c_.ssm_decay_min, c_.eps_rms);

                C.gemm->run(*lr.wo, C.pf_gdp_out.as<float>(), C.gdp_inner_loc, C.pf_tmp.as<float>(), D, T);
            } else {
                const int a = lr.sub_idx;
                const DevMat * am4[4] = {lr.wq, lr.wk, lr.wv, lr.idx_k};
                float * ao4[4] = {C.pf_aq.as<float>(), C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_ik.as<float>()};
                C.gemm->run_multi(am4, 4, C.pf_cur.as<float>(), D, ao4, T);

                __half * kc = C.k_cache.as<__half>() + (size_t) a * o_.n_ctx * c_.head_dim;
                __half * vc = C.v_cache.as<__half>() + (size_t) a * o_.n_ctx * c_.head_dim;
                __half * ikc = C.ik_cache.as<__half>() + (size_t) a * o_.n_ctx * c_.idx_dim;

                k_nemo_store_kv_n<<<T, 256, 0, st>>>(C.pf_ak.as<float>(), C.pf_av.as<float>(), kc, vc, pos0, c_.head_dim);
                k_nemo_layernorm_n<<<T, 256, 0, st>>>(C.pf_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b,
                                                      nullptr, ikc, pos0, c_.idx_dim, c_.eps_ln);

                const int * idx_all = nullptr;
                if (pos0 + T > c_.idx_topk) {
                    k_nemo_layernorm_n<<<T, 256, 0, st>>>(C.pf_cur.as<float>(), lr.idx_q_norm, lr.idx_q_norm_b,
                                                          C.pf_qn.as<float>(), nullptr, 0, D, c_.eps_ln);
                    C.gemm->run(*lr.idx_q_b, C.pf_qn.as<float>(), D, C.pf_iq.as<float>(), c_.idx_heads * c_.idx_dim, T);
                    k_nemo_idx_proj_n<<<dim3(c_.idx_heads, T), 256, 0, st>>>(lr.idx_proj, C.pf_cur.as<float>(), C.pf_iw.as<float>(), D, idx_scale);
                    // tokens with more than top-K keys (k_nemo_mqa_n reads no index list for the others)
                    for (int t0 = std::max(0, c_.idx_topk - pos0); t0 < T; t0 += C.pf_score_rows) {
                        const int rows = std::min(C.pf_score_rows, T - t0);
                        const int n_kv = pos0 + t0 + rows;   // of the last row
                        k_nemo_idx_score_n<<<dim3(std::min(256, (n_kv + 3) / 4), rows), 256, 0, st>>>(
                            C.pf_iq.as<float>(), C.pf_iw.as<float>(), ikc, C.pf_scores.as<float>(), pos0, t0, o_.n_ctx);
                        k_nemo_idx_topk_n<<<rows, 256, 0, st>>>(C.pf_scores.as<float>(), pos0, t0, o_.n_ctx, c_.idx_topk, C.pf_topk_all.as<int>());
                    }
                    idx_all = C.pf_topk_all.as<int>();
                }
                k_nemo_mqa_n<<<dim3(C.attn_h_loc, T), 256, 0, st>>>(
                    C.pf_aq.as<float>(), kc, vc, idx_all, pos0, c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                C.gemm->run(*lr.wo, C.pf_aout.as<float>(), C.attn_h_loc * c_.head_dim, C.pf_tmp.as<float>(), D, T);
            }
        }

        // Cross-card sum mixer output & update streams
        const int sl_mix = xchg_start(card_[0]->pf_tmp.as<float>(), n_cards_ == 2 ? card_[1]->pf_tmp.as<float>() : nullptr, T * D);
        if (n_cards_ == 2) sync_all();
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            const auto & lr = C.L[il];
            k_nemo_hc_write_n<<<(T * D + 255) / 256, 256, 0, C.st>>>(
                C.pf_streams.as<float>(), lr.hc_attn_mix, lr.hc_attn_write, C.pf_tmp.as<float>(), xchg_other(C, sl_mix), nullptr, D, T);
        }

        // ---- FFN (Dense or Latent Shortcut MoE) ----
        if (!card_[0]->L[il].has_ffn) continue;

        if (!card_[0]->L[il].is_moe) {
            for (int r = 0; r < n_cards_; ++r) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                const auto & lr = C.L[il];
                const int ff_loc = c_.ffn_dense[il] / C.n_cards;
                k_nemo_hc_read_n<<<T, 256, 0, C.st>>>(C.pf_streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.pf_cur.as<float>(), D, c_.eps_rms);
                C.gemm->run(*lr.ffn_up, C.pf_cur.as<float>(), D, C.pf_dense_h.as<float>(), ff_loc, T);
                k_nemo_relu_sqr_clamp<<<(T * ff_loc + 255) / 256, 256, 0, C.st>>>(C.pf_dense_h.as<float>(), T * ff_loc, clamp_c, inv_clamp);
                C.gemm->run(*lr.ffn_down, C.pf_dense_h.as<float>(), ff_loc, C.pf_tmp.as<float>(), D, T);
            }
            const int sl_ffn = xchg_start(card_[0]->pf_tmp.as<float>(), n_cards_ == 2 ? card_[1]->pf_tmp.as<float>() : nullptr, T * D);
            if (n_cards_ == 2) sync_all();
            for (int r = 0; r < n_cards_; ++r) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                const auto & lr = C.L[il];
                k_nemo_hc_write_n<<<(T * D + 255) / 256, 256, 0, C.st>>>(
                    C.pf_streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.pf_tmp.as<float>(), xchg_other(C, sl_ffn), nullptr, D, T);
            }
        } else {
            const int m = card_[0]->L[il].m_idx;
            // 1. Router + Latent Down + Shared Expert on both cards
            for (int r = 0; r < n_cards_; ++r) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                const auto & lr = C.L[il];
                hipStream_t st = C.st;

                k_nemo_hc_read_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.pf_cur.as<float>(), D, c_.eps_rms);
                C.gemm->run(*lr.ffn_gate_inp, C.pf_shortcut.as<float>(), D, C.pf_rlogits.as<float>(), c_.n_expert, T);
                uint32_t * hits_m = (r == 0) ? (C.d_hits.as<uint32_t>() + (size_t) m * c_.n_expert) : nullptr;
                k_nemo_router512_n<<<T, 512, 0, st>>>(
                    C.pf_rlogits.as<float>(), lr.exp_probs_b, C.pf_ids.as<int>(), C.pf_wts.as<float>(), hits_m,
                    c_.n_expert, c_.n_expert_used, c_.router_bias_on_logits, c_.expert_weights_norm, c_.expert_weights_scale);
                if (r == 0) {   // the ids start for the host now: it groups them while the cards run the matmuls below
                    G9_CK(hipMemcpyAsync(h_ids, C.pf_ids.p, (size_t) T * c_.n_expert_used * sizeof(int), hipMemcpyDeviceToHost, st));
                    G9_CK(hipEventRecord(C.ev_ids, st));
                }

                C.gemm->run(*lr.ffn_lat_down, C.pf_shortcut.as<float>(), D, C.pf_lat_in.as<float>(), c_.moe_latent, T);
                C.gemm->run(*lr.ffn_up_sh, C.pf_cur.as<float>(), D, C.pf_sh_h.as<float>(), C.ff_loc, T);
                k_nemo_relu_sqr_clamp<<<(T * C.ff_loc + 255) / 256, 256, 0, st>>>(C.pf_sh_h.as<float>(), T * C.ff_loc, clamp_c, inv_clamp);
                C.gemm->run(*lr.ffn_down_sh, C.pf_sh_h.as<float>(), C.ff_loc, C.pf_sh_out.as<float>(), D, T);
            }

            // Shared expert halves: on their way during the routed experts, complete at the sync of the latent exchange (4.)
            const int sl_sh = xchg_start(card_[0]->pf_sh_out.as<float>(), n_cards_ == 2 ? card_[1]->pf_sh_out.as<float>() : nullptr, T * D);

            // 2. Group active (token, slot) items by expert id (up to 8 tokens/group) so each expert is read ONCE!
            {
                ScopedDev sd(devs_[0]);
                G9_CK(hipEventSynchronize(card_[0]->ev_ids));
            }
            for (int e = 0; e < c_.n_expert; ++e) { b_tok[e].clear(); b_item[e].clear(); }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < c_.n_expert_used; ++k) {
                    const int item = t * c_.n_expert_used + k;
                    const int e = h_ids[item];
                    b_tok[e].push_back(t);
                    b_item[e].push_back(item);
                }
            }
            h_grps.clear();
            for (int e = 0; e < c_.n_expert; ++e) {
                const int sz = (int) b_tok[e].size();
                for (int i = 0; i < sz; i += 8) {
                    NemoExpGrp g{};
                    g.eid = e;
                    g.cnt = std::min(8, sz - i);
                    for (int c = 0; c < g.cnt; ++c) { g.tok[c] = b_tok[e][i + c]; g.item[c] = b_item[e][i + c]; }
                    h_grps.push_back(g);
                }
            }
            const int n_grp = (int) h_grps.size();

            // 3. Grouped MXFP4 up + down on both cards in parallel
            for (int r = 0; r < n_cards_; ++r) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                hipStream_t st = C.st;
                G9_CK(hipMemcpyAsync(C.pf_grps.p, h_grps.data(), (size_t) n_grp * sizeof(NemoExpGrp), hipMemcpyHostToDevice, st));
                const uint8_t * const * up_tbl = C.d_up_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
                const uint8_t * const * dn_tbl = C.d_dn_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
                k_nemo_mxfp4_up_grp<<<dim3(C.ff_loc / 64, n_grp), 256, 0, st>>>(
                    up_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_lat_in.as<float>(), C.pf_moe_h.as<float>(),
                    c_.moe_latent, C.ff_loc, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp);
                k_nemo_mxfp4_down_grp<<<dim3(c_.moe_latent / 64, n_grp), 256, 0, st>>>(
                    dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_wts.as<float>(), C.pf_moe_h.as<float>(), C.pf_moe_part.as<float>(),
                    C.ff_loc, c_.moe_latent, C.dn_nsb, C.dn_rg_bytes);
                k_nemo_sum_top10_n<<<T, 256, 0, st>>>(C.pf_moe_part.as<float>(), C.pf_lat_sum.as<float>(), c_.moe_latent, c_.n_expert_used);
            }

            // 4. Cross-card sum latent (T * 768) + RMSNorm + Latent Up
            const int sl_lat = xchg_start(card_[0]->pf_lat_sum.as<float>(), n_cards_ == 2 ? card_[1]->pf_lat_sum.as<float>() : nullptr, T * c_.moe_latent);
            if (n_cards_ == 2) sync_all();
            for (int r = 0; r < n_cards_; ++r) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                const auto & lr = C.L[il];
                k_nemo_rmsnorm_n<<<T, 256, 0, C.st>>>(C.pf_lat_sum.as<float>(), xchg_other(C, sl_lat), lr.ffn_routed_norm, C.pf_lat_norm.as<float>(), c_.moe_latent, c_.eps_rms);
                C.gemm->run(*lr.ffn_lat_up, C.pf_lat_norm.as<float>(), c_.moe_latent, C.pf_lat_up.as<float>(), D, T);
            }

            // 5. Cross-card sum shared expert (T * 3072, on the host since 4.) + add lat_up + update streams
            for (int r = 0; r < n_cards_; ++r) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                const auto & lr = C.L[il];
                k_nemo_hc_write_n<<<(T * D + 255) / 256, 256, 0, C.st>>>(
                    C.pf_streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.pf_sh_out.as<float>(), xchg_other(C, sl_sh), C.pf_lat_up.as<float>(), D, T);
            }
        }
    }

    // Final head logits (all tokens if all_logits != nullptr, else only last token T-1 if need_logits)
    if (all_logits) {
        size_t n_part = 0;
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            const size_t need = (size_t) o_.n_ubatch * (size_t) std::min<int64_t>(HEAD_ROWS, C.v_loc) * sizeof(float);
            if (C.pf_logits.n < need) C.pf_logits.alloc(need);
            pf_->logits[r].resize((size_t) T * C.v_loc);
            n_part = std::max(n_part, C.head_part.size());
            k_nemo_hc_read_n<<<T, 256, 0, C.st>>>(C.pf_streams.as<float>(), C.hc_head_read, C.output_norm, C.pf_cur.as<float>(), D, c_.eps_rms);
        }
        for (size_t p = 0; p < n_part; ++p) {
            const size_t row = p * (size_t) HEAD_ROWS;
            for (int r = 0; r < n_cards_; ++r) {   // both cards' GEMMs are queued before a copy that may block
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                if (p >= C.head_part.size()) continue;
                const int64_t n = C.head_part[p].L.N;
                C.gemm->run(C.head_part[p], C.pf_cur.as<float>(), D, C.pf_logits.as<float>(), n, T);
                // the last token's row stays on the card for logits_to_host() / topk_to_host()
                G9_CK(hipMemcpyAsync(C.logits.as<float>() + row, C.pf_logits.as<float>() + (size_t) (T - 1) * n, (size_t) n * sizeof(float), hipMemcpyDeviceToDevice, C.st));
            }
            for (int r = 0; r < n_cards_; ++r) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                if (p >= C.head_part.size()) continue;
                G9_CK(hipMemcpyAsync(pf_->logits[r].data() + (size_t) T * row, C.pf_logits.p, (size_t) T * C.head_part[p].L.N * sizeof(float), hipMemcpyDeviceToHost, C.st));
            }
        }
        sync_all();
#pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < n_cards_; ++r) {
                const NemoCard & C = *card_[r];
                for (size_t p = 0; p < C.head_part.size(); ++p) {
                    const size_t row = p * (size_t) HEAD_ROWS, n = (size_t) C.head_part[p].L.N;
                    memcpy(all_logits + (size_t) t * c_.n_vocab + C.v_off + row, pf_->logits[r].data() + (size_t) T * row + (size_t) t * n, n * sizeof(float));
                }
            }
        }
    } else if (need_logits) {
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            k_nemo_hc_read<<<1, 256, 0, C.st>>>(C.pf_streams.as<float>() + (size_t) (T - 1) * 3 * D, C.hc_head_read, C.output_norm, C.cur.as<float>(), D, c_.eps_rms);
            quantize_q8_1(C.cur.as<float>(), C.q8_buf.p, D, 1, C.st);
            nemo_mv_q8_one(C, *C.output_w, C.q8_buf.p, D / QK8, C.logits.as<float>(), C.v_loc, 1);
        }
    }

    n_past_ += T;
    // Warm ExpCache on the prompt's active experts right after prefill!
    if (exp_ && exp_->promote_every > 0 && T >= exp_->promote_every) {
        exp_->steps = -1;
        maybe_promote(false);
    }
}

void NemoChonk::logits_to_host(float * out) const {
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        const NemoCard & C = *card_[r];
        G9_CK(hipMemcpyAsync(out + C.v_off, C.logits.p, (size_t) C.v_loc * sizeof(float), hipMemcpyDeviceToHost, C.st));
    }
    sync_all();
}

void NemoChonk::topk_to_host(int K, int32_t * ids, float * vals) const {
    if (K == 1) {
        float hv[2][64];
        int32_t hi[2][64];
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            const NemoCard & C = *card_[r];
            k_nemo_argmax_part<<<64, 256, 0, C.st>>>(C.logits.as<float>(), C.v_loc, C.v_off, C.argmax_v.as<float>(), C.argmax_i.as<int32_t>());
            G9_CK(hipMemcpyAsync(hv[r], C.argmax_v.p, 64 * sizeof(float), hipMemcpyDeviceToHost, C.st));
            G9_CK(hipMemcpyAsync(hi[r], C.argmax_i.p, 64 * sizeof(int32_t), hipMemcpyDeviceToHost, C.st));
        }
        sync_all();
        float bv = -1e30f;
        int32_t bi = 0;
        for (int r = 0; r < n_cards_; ++r) {
            for (int i = 0; i < 64; ++i) {
                if (hv[r][i] > bv || (hv[r][i] == bv && hi[r][i] < bi)) { bv = hv[r][i]; bi = hi[r][i]; }
            }
        }
        ids[0] = bi;
        vals[0] = bv;
        return;
    }
    std::vector<float> all(c_.n_vocab);
    logits_to_host(all.data());
    std::vector<int32_t> ord(c_.n_vocab);
    for (int i = 0; i < c_.n_vocab; ++i) ord[i] = i;
    std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int32_t a, int32_t b) { return all[a] > all[b]; });
    for (int i = 0; i < K; ++i) { ids[i] = ord[i]; vals[i] = all[ord[i]]; }
}

} // namespace g9
