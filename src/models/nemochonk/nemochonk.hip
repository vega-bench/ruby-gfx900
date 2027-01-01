// NemoChonk-Nano-95B-A7B-Preview (arch "nemochonk") forward pass for gfx900 (MI25).
// Implements:
//   - 3-stream wide residual (hc_mult = 3, shortcut MoE ordering)
//   - Full Trunk Tensor-Split over 2, 4 or 8 MI25s (GDP by heads, MQA Q/O by heads, dense & shared FFN by hidden dim,
//     output.weight by vocab rows) -> ~2.28 GB trunk/card on two, freeing ~1.8 GiB HBM2/card for ~59% expert residency!
//     Two cards trade halves inside the kernels that need the sum; more go through CommN (nemochonk.h)
//   - Gated DeltaProduct (GDP: 24 heads [12/card on 2 cards], d_k=128, d_v=64, P=3 Householder steps, fused L2-norm+gate+RMSNorm)
//   - NoPE Sparse-MQA (16 Q [8/card] / 1 KV x 256, scale 1/16) + 4-head Lightning Indexer (exact GPU top-2048)
//   - Clamped ReLU^2 FFN (16 * tanh(relu(x) / 16))^2 for dense, shared, and routed experts
//   - gfx900 mv9 fast multi-matrix Q8_0 matvecs + HIP Decode Graphs (DGraphs) on both cards
//   - Bundled HBM2 + mapped zero-copy GTT MXFP4 ExpCache with zero-LDS pk_vperm (v_perm_b32 + v_pk_fma_f16)
//     and dynamic decaying-LFU promotion (graph-compatible via fixed-address HBM2 pointer tables), started from an expert
//     frequency profile of earlier runs when there is one (G9_EXP_PROFILE, exp_cache_plan.h)
//   - K / V rows of the sparse-MQA layers and the MTP block as fp16, or (G9_KV=q8_0 / rotor4) rotated low-bit rows with an fp16
//     window of the first and the latest tokens (kv_rotor.h)

#include "nemochonk.h"
#include "nemo_hq_tier.h"
#include "nemo_stage_budget.h"
#include "comm_n.h"
#include "dgraph.h"
#include "exp_cache_plan.h"
#include "exp_offload_cpu.h"
#include "gemm.h"
#include "mv.h"
#ifdef G9_GFX900
#include "mv_gfx900.h"
#endif
#include "repack.h"
#include <hip/hip_fp16.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>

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

// Bit-exact ggml block_q8_1 (36 bytes) matching k_quantize_q8_1 in src/kernels/mv.hip
struct nemo_block_q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(nemo_block_q8_1) == 36, "q8_1");

static __device__ __forceinline__ void nemo_q8_store32(float yi, nemo_block_q8_1 * yq, int k) {
    float amax = fabsf(yi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    nemo_block_q8_1 * b = yq + (k >> 5);
    b->qs[k & 31] = q;
    if ((k & 31) == 0) b->ds = make_half2(d, d * sum);
}

#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_NO_NT_LOAD)
#define NEMO_GAS __attribute__((address_space(1)))
typedef uint32_t nemo_u32x4 __attribute__((ext_vector_type(4)));
#endif

// ---- Kernels (100% graph-safe: no per-token host-varying args) ----

// Pre-replay 1-thread setup: updates device pos and mv9 step base
__global__ void k_nemo_step_prep(int * __restrict__ d_pos, int pos, int * __restrict__ m9_step, int m9_base) {
    *d_pos = pos;
    if (m9_step) *m9_step = m9_base;
}

// Low-bit KV: d_pos[t] = d_pos[0] + t, the positions of a captured step's K columns (kv_rotor's launches read one each). 1 block of 64
__global__ void k_nemo_pos_cols(int * d_pos, int K) {
    const int t = threadIdx.x;
    if (t > 0 && t < K) d_pos[t] = d_pos[0] + t;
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

// Read 3-stream weighted sum + RMSNorm + optional fused bit-exact q8_1 quantization
__global__ void __launch_bounds__(256)
k_nemo_hc_read(const float * __restrict__ streams, const float * __restrict__ w3,
               const float * __restrict__ norm_w, float * __restrict__ out, int D, float eps,
               void * __restrict__ q8_out = nullptr) {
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
    nemo_block_q8_1 * yq = (nemo_block_q8_1 *) q8_out;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float yi = out[i] * inv * norm_w[i];
        out[i] = yi;
        if (yq) nemo_q8_store32(yi, yq, i);
    }
}

// Column t's half of a cross-card sum: v[0 .. D) goes to mapped host memory, and the other card's half is there when this returns
// (where). A column has two slots, two flags and a sequence number of its own, so blocks wait for their partner alone. 256 threads.
static __device__ __forceinline__ const float * xchg_col(const float * v, int D, int t, int stride, float * mine, const float * other,
                                                         int * fm, const int * fo, int * d_seq, int * err, unsigned long long lim, int * sh_seq) {
    const int tid = threadIdx.x;
    if (tid == 0) { const int sq = d_seq[t] + 1; d_seq[t] = sq; *sh_seq = sq; }
    __syncthreads();
    const int seq = *sh_seq;
    const int slot = 2 * t + (seq & 1);
    float * mptr = mine + (size_t) slot * stride;
    for (int i = tid; i < D; i += 256) mptr[i] = v[i];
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
    return other + (size_t) slot * stride;
}

// Fused 3-stream write with optional cross-card PCIe sum of `upd` (D=3072) + optional `+ extra` (e.g. lat_up_out).
// 1 block a column, 256 threads (12 iterations/thread for D=3072) -> lock-free single-block exchange, 100% graph-safe!
// Grid: 1 (decode) or T (verify_n): streams[T][3][D], upd / extra [T][D]
__global__ void __launch_bounds__(256)
k_nemo_hc_write(float * __restrict__ streams, const float * __restrict__ mix,
                const float * __restrict__ w3, const float * __restrict__ upd,
                const float * __restrict__ extra, int D, int xchg_stride,
                float * __restrict__ mine, const float * __restrict__ other,
                int * __restrict__ fm, const int * __restrict__ fo,
                int * __restrict__ d_seq, int * __restrict__ err, unsigned long long lim) {
    const int tid = threadIdx.x, t = blockIdx.x;
    streams += (size_t) t * 3 * D;
    upd += (size_t) t * D;
    if (extra) extra += (size_t) t * D;
    const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
    const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
    const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
    const float w0 = w3[0], w1 = w3[1], w2 = w3[2];

    if (mine) {
        __shared__ int sh_seq;
        const float * optr = xchg_col(upd, D, t, xchg_stride, mine, other, fm, fo, d_seq, err, lim, &sh_seq);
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

// Compressed symmetric int8 indexer key row (G9_NEMO_IK_Q8=1): 128 int8s + 4 per-32-dim fp16 scales = 136 B (8-byte aligned, 1.88x smaller than fp16).
struct alignas(8) NemoIkQ8Row {
    int8_t q[128];
    __half scale[4];
};
static_assert(sizeof(NemoIkQ8Row) == 136, "NemoIkQ8Row must be 136 bytes");
static_assert(alignof(NemoIkQ8Row) == 8, "NemoIkQ8Row must be 8-byte aligned");

// Shared device body: LayerNorm(128) + per-32-dim symmetric int8 quantization into NemoIkQ8Row (128 threads = 2 waves, pure coalesced stores).
static __device__ __forceinline__ void nemo_ln_ik_q8_body(
    float xi, const float * __restrict__ w, const float * __restrict__ b,
    float eps, NemoIkQ8Row * __restrict__ dst) {
    __shared__ float sh[2];
    alignas(4) __shared__ int8_t sh_q[128];
    __shared__ __half sh_sc[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    const float s = wave_sum64(xi);
    if (lane == 0) sh[wave] = s;
    __syncthreads();
    const float mean = (sh[0] + sh[1]) * (1.0f / 128.0f);

    const float diff = xi - mean;
    const float vv = wave_sum64(diff * diff);
    if (lane == 0) sh[wave] = vv;
    __syncthreads();
    const float inv = rsqrtf((sh[0] + sh[1]) * (1.0f / 128.0f) + eps);

    const float y = diff * inv * w[tid] + b[tid];
    float amax = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));

    const __half h_scale = __float2half(fminf(amax * (1.0f / 127.0f), 65504.0f));
    const float f_scale = __half2float(h_scale);
    const float inv_s = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;
    const int qi = (f_scale > 0.0f) ? (int) fminf(fmaxf(rintf(y * inv_s), -127.0f), 127.0f) : 0;
    sh_q[tid] = (int8_t) qi;
    if ((tid & 31) == 0) sh_sc[tid >> 5] = h_scale;
    __syncthreads();

    if (tid < 32) {
        ((uint32_t *) dst->q)[tid] = ((const uint32_t *) sh_q)[tid];
    } else if (tid == 32) {
        dst->scale[0] = sh_sc[0];
        dst->scale[1] = sh_sc[1];
        dst->scale[2] = sh_sc[2];
        dst->scale[3] = sh_sc[3];
    }
}

// Graph-safe LayerNorm + symmetric int8 quantization into ik_cache / mt_ikc (Grid=1, Block=128)
__global__ void __launch_bounds__(128)
k_nemo_layernorm_ik_q8(const float * __restrict__ x, const float * __restrict__ w,
                       const float * __restrict__ b, NemoIkQ8Row * __restrict__ out_q8_base,
                       const int * __restrict__ d_pos, float eps) {
    nemo_ln_ik_q8_body(x[threadIdx.x], w, b, eps, out_q8_base + (size_t) (*d_pos));
}

// Graph-safe Indexer score kernel (int8 keys): 0 LDS, 0 VGPR spills, 128-byte coalesced wave loads.
__global__ void __launch_bounds__(256)
k_nemo_idx_score_q8(const float * __restrict__ iq, const float * __restrict__ iw,
                    const NemoIkQ8Row * __restrict__ ik_cache, float * __restrict__ scores,
                    const int * __restrict__ d_pos) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    float q0[4], q1[4], w[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        q0[h] = iq[h * 128 + 2 * lane];
        q1[h] = iq[h * 128 + 2 * lane + 1];
        w[h]  = iw[h];
    }

    const int n_kv = *d_pos + 1;
    const int stride = gridDim.x * 4;
    for (int t = blockIdx.x * 4 + wave; t < n_kv; t += stride) {
        const NemoIkQ8Row * row = ik_cache + (size_t) t;
        const uint16_t packed = ((const uint16_t *) row->q)[lane];
        const float sc = __half2float(row->scale[lane >> 4]);
        const float k0 = (float) (int8_t) (packed & 0xFFu) * sc;
        const float k1 = (float) (int8_t) (packed >> 8) * sc;
        float tot = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float d = wave_sum64(fmaf(q0[h], k0, q1[h] * k1));
            if (d > 0.0f) tot = fmaf(w[h], d, tot);
        }
        if (lane == 0) scores[t] = tot;
    }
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

// sum of v over the lanes 0 .. this one of a wave
static __device__ __forceinline__ uint32_t wave_scan64(uint32_t v) {
    const int lane = threadIdx.x & 63;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        const uint32_t p = __shfl_up(v, o, 64);
        if (lane >= o) v += p;
    }
    return v;
}

// k[i] = the key of scores[t0 + 256 i], N loads in flight (past the end: the last score's, for the caller to leave out)
template <int N>
static __device__ __forceinline__ void idx_topk_keys(const float * scores, int n_kv, int t0, uint32_t (&k)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) k[i] = f32_to_key(scores[min(t0 + i * 256, n_kv - 1)]);
}

// The topk-th largest key of scores[0 .. n_kv), 0 if there are fewer: a binary search, 32 passes over the scores (G9_NEMO_TOPK_RADIX=0)
static __device__ __forceinline__ uint32_t idx_topk_bsearch(const float * scores, int n_kv, int topk, uint32_t * sh_a) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    uint64_t lo = 0ULL, hi = 0xFFFFFFFFULL;
    for (int bit = 0; bit < 32; ++bit) {
        const uint64_t mid = (lo + hi + 1ULL) >> 1;
        uint32_t c = 0;
        for (int t = tid; t < n_kv; t += 256) c += ((uint64_t) f32_to_key(scores[t]) >= mid) ? 1u : 0u;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) c += __shfl_xor(c, o, 64);
        if (lane == 0) sh_a[wave] = c;
        __syncthreads();
        const uint32_t tot = (sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3]);
        if ((int) tot >= topk) lo = mid;
        else hi = mid - 1ULL;
        __syncthreads();
    }
    return (uint32_t) lo;
}

// The same key from histograms of its 4 bytes, the top one first: 4 passes over the scores. hist: RADIX_BINS words of LDS, 8 counters a
// byte value, a lane's by its number: scores are close to each other, so most of a wave would add to one counter, one lane after the other
constexpr int RADIX_BINS = 256 * 8;
static __device__ __forceinline__ uint32_t idx_topk_radix(const float * scores, int n_kv, int topk, uint32_t * hist, uint32_t * sh_a, uint32_t * sh_b) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (n_kv < topk) return 0u;
    uint32_t prefix = 0u, need = (uint32_t) topk;   // the key's upper bytes; its rank among the keys that share them
#pragma unroll 1
    for (int sh = 24; sh >= 0; sh -= 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) hist[tid * 8 + i] = 0u;
        __syncthreads();
        for (int t0 = tid; t0 < n_kv; t0 += 8 * 256) {
            uint32_t k[8];
            idx_topk_keys(scores, n_kv, t0, k);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (t0 + i * 256 < n_kv && ((k[i] ^ prefix) >> sh) < 256u) atomicAdd(&hist[((k[i] >> sh) & 255u) * 8u + (uint32_t) (lane & 7)], 1u);
        }
        __syncthreads();
        const uint32_t d = 255u - (uint32_t) tid;   // a thread a byte value, from the largest: s = the keys with this byte or a larger one
        uint32_t c = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) c += hist[d * 8u + i];
        uint32_t s = wave_scan64(c);
        if (lane == 63) sh_a[wave] = s;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 3; ++w) if (w < wave) s += sh_a[w];
        if (s >= need && s - c < need) { sh_b[0] = d; sh_b[1] = s - c; }   // one thread: need is in 1 .. the keys counted
        __syncthreads();
        prefix |= sh_b[0] << sh;
        need -= sh_b[1];
        __syncthreads();
    }
    return prefix;
}

// Exact top-K of scores[0 .. n_kv) into out_idx, 256 threads. The order of the indices (and which of the keys equal to the K-th are
// taken) depends on the scores alone: attention adds its terms up in this order, so with places handed out by an atomic counter the
// same step gave other bits from run to run. RADIX: how the K-th key is found, the picks are the same. sh_a, sh_b: 4 words of LDS;
// hist: RADIX_BINS (RADIX)
template <bool RADIX>
static __device__ __forceinline__ void idx_topk_pick(const float * scores, int n_kv, int topk, int * out_idx, uint32_t * sh_a, uint32_t * sh_b, uint32_t * hist) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    uint32_t thresh;
    if constexpr (RADIX) thresh = idx_topk_radix(scores, n_kv, topk, hist, sh_a, sh_b);
    else thresh = idx_topk_bsearch(scores, n_kv, topk, sh_a);
    constexpr int N = RADIX ? 8 : 1;
    // places: the keys above the K-th by thread, then those equal to it by thread
    uint32_t gt = 0, eq = 0;
    for (int t0 = tid; t0 < n_kv; t0 += N * 256) {
        uint32_t k[N];
        idx_topk_keys(scores, n_kv, t0, k);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const bool in = t0 + i * 256 < n_kv;
            gt += in && k[i] > thresh ? 1u : 0u;
            eq += in && k[i] == thresh ? 1u : 0u;
        }
    }
    const uint32_t sg = wave_scan64(gt), se = wave_scan64(eq);
    if (lane == 63) { sh_a[wave] = sg; sh_b[wave] = se; }
    __syncthreads();
    uint32_t pg = sg - gt, pe = se - eq;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < wave) { pg += sh_a[w]; pe += sh_b[w]; }
        pe += sh_a[w];
    }
    for (int t0 = tid; t0 < n_kv; t0 += N * 256) {
        uint32_t k[N];
        idx_topk_keys(scores, n_kv, t0, k);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int t = t0 + i * 256;
            if (t >= n_kv) break;
            if (k[i] > thresh) { if ((int) pg < topk) out_idx[pg] = t; ++pg; }
            else if (k[i] == thresh) { if ((int) pe < topk) out_idx[pe] = t; ++pe; }
        }
    }
}

// Graph-safe exact GPU top-K selection (K=2048)
template <bool RADIX>
__global__ void __launch_bounds__(256)
k_nemo_idx_topk(const float * __restrict__ scores, const int * __restrict__ d_pos, int topk, int * __restrict__ out_idx) {
    __shared__ uint32_t sh_h[RADIX ? RADIX_BINS : 1];
    __shared__ uint32_t sh_a[4];
    __shared__ uint32_t sh_b[4];
    idx_topk_pick<RADIX>(scores, *d_pos + 1, topk, out_idx, sh_a, sh_b, sh_h);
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

__global__ void k_nemo_relu_sqr_clamp(float * __restrict__ x, int N, float c, float inv_c,
                                      void * __restrict__ q8_out = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float yi = clamp_relu_sqr(x[i], c, inv_c);
    x[i] = yi;
    if (q8_out) nemo_q8_store32(yi, (nemo_block_q8_1 *) q8_out, i);
}

// Router top-10 of 512 experts (1 block, 512 threads) + atomic hit counter update + optional last_ids snapshot + opt-in tail pruning
__global__ void __launch_bounds__(512)
k_nemo_router512(const float * __restrict__ logits, const float * __restrict__ bias,
                 int * __restrict__ ids, float * __restrict__ wts, uint32_t * __restrict__ hits,
                 int n_exp, int topk, bool bias_on_logits, bool norm_w, float scale,
                 int * __restrict__ last_ids = nullptr, float prune_thresh = 0.0f) {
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
            if (last_ids) last_ids[k] = bi;
            const float pk = sh_prob[bi];
            wts[k] = pk;
            sh_wsum += pk;
            sh_sel[bi] = -1e30f;
            if (hits) atomicAdd(&hits[bi], 1u);
        }
        __syncthreads();
    }
    if (prune_thresh > 0.0f) {
        if (tid == 0 && topk > 1 && sh_wsum > 0.0f) {
            const float cut = prune_thresh * sh_wsum;
            float kept_sum = wts[0];
            for (int k = 1; k < topk; ++k) {
                if (wts[k] < cut) {
                    ids[k] = -1;
                    wts[k] = 0.0f;
                } else {
                    kept_sum += wts[k];
                }
            }
            sh_wsum = kept_sum;
        }
        __syncthreads();
    }
    if (tid < topk) {
        const float inv = (norm_w && sh_wsum > 0.0f) ? (scale / sh_wsum) : scale;
        wts[tid] = (ids[tid] >= 0) ? (wts[tid] * inv) : 0.0f;
    }
}

// HBM2-only self-speculation router (1 block, 512 threads, 0 VGPR spills, HIP-graph safe):
// Scans the true unmasked top-`ku` experts; records ALL `ku` true expert IDs into `oracle_ids` (rank 0) for async copy_st
// oracle prefetch; keeps ONLY HBM2-resident experts (pointer in [hbm_lo, hbm_lo + hbm_bytes)) up to `draft_k`; applies
// optional tail pruning (`prune_thresh > 0`, never pruning slot 0) and renormalizes kept weights to `scale`.
// Unused/skipped slots receive `ids[k] = -1, wts[k] = 0.0f` so MoE kernels touch ZERO GTT/PCIe memory.
__global__ void __launch_bounds__(512)
k_nemo_router512_hbm_draft(const float * __restrict__ logits, const float * __restrict__ bias,
                           const uint8_t * const * __restrict__ up_tbl,
                           const uint8_t * hbm_lo, size_t hbm_bytes,
                           int * __restrict__ ids, float * __restrict__ wts,
                           int n_exp, int ku, int draft_k,
                           bool bias_on_logits, bool norm_w, float scale, float prune_thresh,
                           int * __restrict__ oracle_ids) {
    __shared__ float sh_sel[512];
    __shared__ float sh_prob[512];
    __shared__ float sh_best_v[8];
    __shared__ int sh_best_i[8];
    __shared__ float sh_kept_p[32];
    __shared__ int sh_kept_id[32];
    __shared__ int sh_n_kept;
    __shared__ float sh_wsum;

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
    if (tid == 0) { sh_n_kept = 0; sh_wsum = 0.0f; }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    for (int k = 0; k < ku; ++k) {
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
            if (oracle_ids) oracle_ids[k] = bi;
            const uint8_t * exp_p = up_tbl[bi];
            const bool is_hot = hbm_bytes > 0 && (size_t) ((uintptr_t) exp_p - (uintptr_t) hbm_lo) < hbm_bytes;
            if (is_hot && sh_n_kept < draft_k && sh_n_kept < 32) {
                const float pk = sh_prob[bi];
                sh_kept_id[sh_n_kept] = bi;
                sh_kept_p[sh_n_kept] = pk;
                sh_wsum += pk;
                ++sh_n_kept;
            }
            sh_sel[bi] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int nk = sh_n_kept;
        float final_sum = sh_wsum;
        if (prune_thresh > 0.0f && nk > 1 && sh_wsum > 0.0f) {
            const float cut = prune_thresh * sh_wsum;
            final_sum = sh_kept_p[0];
            for (int k = 1; k < nk; ++k) {
                if (sh_kept_p[k] < cut) {
                    sh_kept_id[k] = -1;
                    sh_kept_p[k] = 0.0f;
                } else {
                    final_sum += sh_kept_p[k];
                }
            }
        }
        sh_wsum = final_sum;
    }
    __syncthreads();

    if (tid < draft_k) {
        const int nk = sh_n_kept;
        const int eid = (tid < nk) ? sh_kept_id[tid] : -1;
        const float inv = (norm_w && sh_wsum > 0.0f) ? (scale / sh_wsum) : scale;
        ids[tid] = eid;
        wts[tid] = (eid >= 0) ? (sh_kept_p[tid] * inv) : 0.0f;
    }
}

// Batched HBM2-only self-speculation router for verify_hbm_draft_batch (Grid=T, Block=512, HIP-graph safe).
// Each block routes column t = blockIdx.x, recording its true unmasked top-ku IDs at oracle_ids + t * oracle_stride.
__global__ void __launch_bounds__(512)
k_nemo_router512_hbm_draft_n(const float * __restrict__ logits, const float * __restrict__ bias,
                             const uint8_t * const * __restrict__ up_tbl,
                             const uint8_t * hbm_lo, size_t hbm_bytes,
                             int * __restrict__ ids, float * __restrict__ wts,
                             int n_exp, int ku, int draft_k,
                             bool bias_on_logits, bool norm_w, float scale, float prune_thresh,
                             int * __restrict__ oracle_ids, int oracle_stride) {
    __shared__ float sh_sel[512];
    __shared__ float sh_prob[512];
    __shared__ float sh_best_v[8];
    __shared__ int sh_best_i[8];
    __shared__ float sh_kept_p[32];
    __shared__ int sh_kept_id[32];
    __shared__ int sh_n_kept;
    __shared__ float sh_wsum;

    const int t = blockIdx.x, tid = threadIdx.x;
    const float * lgt = logits + (size_t) t * n_exp;
    int * idt = ids + (size_t) t * draft_k;
    float * wtt = wts + (size_t) t * draft_k;
    int * oids = oracle_ids ? (oracle_ids + (size_t) t * oracle_stride) : nullptr;

    if (tid < n_exp) {
        const float lg = lgt[tid];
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
    if (tid == 0) { sh_n_kept = 0; sh_wsum = 0.0f; }
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    for (int k = 0; k < ku; ++k) {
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
            if (oids) oids[k] = bi;
            const uint8_t * exp_p = up_tbl[bi];
            const bool is_hot = hbm_bytes > 0 && (size_t) ((uintptr_t) exp_p - (uintptr_t) hbm_lo) < hbm_bytes;
            if (is_hot && sh_n_kept < draft_k && sh_n_kept < 32) {
                const float pk = sh_prob[bi];
                sh_kept_id[sh_n_kept] = bi;
                sh_kept_p[sh_n_kept] = pk;
                sh_wsum += pk;
                ++sh_n_kept;
            }
            sh_sel[bi] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int nk = sh_n_kept;
        float final_sum = sh_wsum;
        if (prune_thresh > 0.0f && nk > 1 && sh_wsum > 0.0f) {
            const float cut = prune_thresh * sh_wsum;
            final_sum = sh_kept_p[0];
            for (int k = 1; k < nk; ++k) {
                if (sh_kept_p[k] < cut) {
                    sh_kept_id[k] = -1;
                    sh_kept_p[k] = 0.0f;
                } else {
                    final_sum += sh_kept_p[k];
                }
            }
        }
        sh_wsum = final_sum;
    }
    __syncthreads();

    if (tid < draft_k) {
        const int nk = sh_n_kept;
        const int eid = (tid < nk) ? sh_kept_id[tid] : -1;
        const float inv = (norm_w && sh_wsum > 0.0f) ? (scale / sh_wsum) : scale;
        idt[tid] = eid;
        wtt[tid] = (eid >= 0) ? (sh_kept_p[tid] * inv) : 0.0f;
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
// Uses nontemporal streaming loads (!defined(G9_NO_NT_LOAD)) so expert weights never evict KV/SSM/activations from L2.
static __device__ __forceinline__ uint4 mx4_q(const uint8_t * rg_p, int sb, int b, int lane) {
    const uint8_t * p = rg_p + b * 1024 + (size_t) ((uint32_t) sb * (uint32_t) MX4_SB_BYTES + (uint32_t) lane * 16u);
#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_NO_NT_LOAD)
    const nemo_u32x4 v = __builtin_nontemporal_load((const NEMO_GAS nemo_u32x4 *) p);
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return *(const uint4 *) p;
#endif
}
static __device__ __forceinline__ float mx4_scale(const uint8_t * rg_p, int sb, int b, int lane) {
    const uint8_t * p = rg_p + 4 * 1024 + (size_t) ((uint32_t) sb * (uint32_t) MX4_SB_BYTES + (uint32_t) (lane * 4 + b));
#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_NO_NT_LOAD)
    return e8m0_to_f32(__builtin_nontemporal_load((const NEMO_GAS uint8_t *) p));
#else
    return e8m0_to_f32(*p);
#endif
}
static __device__ __forceinline__ uint32_t mx4_e4(const uint8_t * rg_p, int sb, int lane) {
    const uint8_t * p = rg_p + 4 * 1024 + (size_t) ((uint32_t) sb * (uint32_t) MX4_SB_BYTES + (uint32_t) lane * 4u);
#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_NO_NT_LOAD)
    return __builtin_nontemporal_load((const NEMO_GAS uint32_t *) p);
#else
    return *(const uint32_t *) p;
#endif
}

// ---- Direct BF16 Router kernel (G9_NEMO_ROUTER_BF16, default 1): 0 LDS, ~16 VGPRs, 0 spills, HIP-graph safe ----
// W is row-major BF16 [N][K] (compact 2 B/elem, halving router VRAM: 84-87 MiB/card reclaimed on NemoChonk-95B!).
// Grid: ((N + 3) / 4, T), Block: 256 (4 waves = 4 rows/block). Identical wave64 reduction for T=1 and T=K -> bit-exact verify == decode.
__global__ void __launch_bounds__(256)
k_nemo_router_bf16(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 6), l = threadIdx.x & 63;
    if (r >= N) return;
    x += (size_t) blockIdx.y * K;
    y += (size_t) blockIdx.y * N;
    const uint4 * w = (const uint4 *) (W + (size_t) r * K);
    const float4 * x4 = (const float4 *) x;
    const int n8 = K >> 3;
    float a = 0.0f;
#pragma unroll 4
    for (int c = l; c < n8; c += 64) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_NO_NT_LOAD)
        const nemo_u32x4 qv = __builtin_nontemporal_load((const NEMO_GAS nemo_u32x4 *) (w + c));
        const uint4 q = make_uint4(qv.x, qv.y, qv.z, qv.w);
#else
        const uint4 q = w[c];
#endif
        const float4 x0 = x4[2 * c], x1 = x4[2 * c + 1];
        a = fmaf(__uint_as_float(q.x << 16),        x0.x, a);
        a = fmaf(__uint_as_float(q.x & 0xFFFF0000u), x0.y, a);
        a = fmaf(__uint_as_float(q.y << 16),        x0.z, a);
        a = fmaf(__uint_as_float(q.y & 0xFFFF0000u), x0.w, a);
        a = fmaf(__uint_as_float(q.z << 16),        x1.x, a);
        a = fmaf(__uint_as_float(q.z & 0xFFFF0000u), x1.y, a);
        a = fmaf(__uint_as_float(q.w << 16),        x1.z, a);
        a = fmaf(__uint_as_float(q.w & 0xFFFF0000u), x1.w, a);
    }
    for (int k = (n8 << 3) + l; k < K; k += 64) {
        a = fmaf(__uint_as_float((uint32_t) W[(size_t) r * K + k] << 16), x[k], a);
    }
    a = wave_sum64(a);
    if (l == 0) y[r] = a;
}

// ---- Sharded moe_latent helpers (G9_NEMO_SHARD_LAT=1): bit-exact all-gather for lat_down + zero-exchange fold for lat_up ----

// 2-card fused all-gather for dim-1 sharded ffn_latent_down: local[T][lat_loc] -> full_out[T][L] (0 FP ops -> bit-exact).
// Grid: T, Block: 256.
__global__ void __launch_bounds__(256)
k_nemo_lat_down_allgather(const float * __restrict__ local_in, float * __restrict__ full_out,
                          int lat_loc, int L, int rank, int xchg_stride,
                          float * __restrict__ mine, const float * __restrict__ other,
                          int * __restrict__ fm, const int * __restrict__ fo,
                          int * __restrict__ d_seq, int * __restrict__ err, unsigned long long lim) {
    __shared__ int sh_seq;
    const int tid = threadIdx.x, t = blockIdx.x;
    const float * loc = local_in + (size_t) t * lat_loc;
    float * dst = full_out + (size_t) t * L;
    const float * optr = xchg_col(loc, lat_loc, t, xchg_stride, mine, other, fm, fo, d_seq, err, lim, &sh_seq);
    const int off_me = rank * lat_loc, off_peer = (1 - rank) * lat_loc;
    for (int i = tid; i < lat_loc; i += 256) {
        dst[off_me + i]   = loc[i];
        dst[off_peer + i] = optr[i];
    }
}

// CommN scatter-zero for dim-1 sharded ffn_latent_down (2/4/8 cards): rank writes its slice, zeros others -> CommN sum is bit-exact.
// Grid: T, Block: 256.
template <bool F16_IN = false>
__global__ void __launch_bounds__(256)
k_nemo_lat_down_scatter_zero(const void * __restrict__ local_in, float * __restrict__ full_out,
                             int lat_loc, int L, int rank) {
    const int tid = threadIdx.x, t = blockIdx.x;
    const int lo = rank * lat_loc, hi = lo + lat_loc;
    float * dst = full_out + (size_t) t * L;
    for (int i = tid; i < L; i += 256) {
        if (i >= lo && i < hi) {
            if constexpr (F16_IN) dst[i] = __half2float(((const __half *) local_in)[(size_t) t * lat_loc + (i - lo)]);
            else                  dst[i] = ((const float *) local_in)[(size_t) t * lat_loc + (i - lo)];
        } else {
            dst[i] = 0.0f;
        }
    }
}

// Fold dim-1 sharded ffn_latent_up slice [T][d_loc] into sh_out[T][D] at [rank * d_loc .. (rank + 1) * d_loc)
// BEFORE the existing sh_out cross-card all-reduce -> ZERO extra cross-card exchanges!
template <bool F16>
__global__ void __launch_bounds__(256)
k_nemo_add_lat_up_slice(void * __restrict__ sh_out, const void * __restrict__ lat_up_loc,
                        int D, int d_loc, int rank, int T) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * d_loc) return;
    const int t = idx / d_loc;
    const int j = idx - t * d_loc;
    const size_t dst_i = (size_t) t * D + (size_t) (rank * d_loc + j);
    if constexpr (F16) {
        __half * sh = (__half *) sh_out;
        const __half * lu = (const __half *) lat_up_loc;
        sh[dst_i] = __float2half(__half2float(sh[dst_i]) + __half2float(lu[idx]));
    } else {
        float * sh = (float *) sh_out;
        const float * lu = (const float *) lat_up_loc;
        sh[dst_i] += lu[idx];
    }
}

// ---- MXFP4 MoE up + fused clamped ReLU^2 ----
// The nsb * 4 blocks are dealt to the 4 waves round robin (nsb = 6: 6 blocks each; whole superblocks would be 2 / 2 / 1 / 1), so
// wave w takes block w of every superblock. In all four kernels a wave has its next block's load in flight while it computes: one
// block ahead (5 registers) keeps the memory busy with this many waves resident, more would cost occupancy.
// HBM_ONLY=true (G9_CPU_TIER=1): skip cold GTT experts immediately without touching PCIe (CPU evaluates them concurrently).
// ALLOW_SKIP=true (HBM2 draft / tail pruning): skip ids[z] < 0 or null pointer immediately (uniform scalar branch, 0 extra VGPRs).
// HAS_HQ=true (G9_NEMO_HQ_HBM): skip Zone-0 HQ experts (handled by dedicated zero-spill HQ kernels).
// Grid: (N / 64, top-k, T): column t's experts ids[t][top-k] on lat[t][K], out_h[t][top-k][N]
template <bool HBM_ONLY = false, bool ALLOW_SKIP = false, bool HAS_HQ = false>
__global__ void __launch_bounds__(256)
k_nemo_mxfp4_up_act(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
                    const float * __restrict__ lat, float * __restrict__ out_h,
                    int K, int N, int nsb, size_t rg_bytes, float clamp_c, float inv_clamp,
                    const uint8_t * hbm_lo = nullptr, size_t hbm_bytes = 0,
                    const uint8_t * __restrict__ exp_qtype = nullptr) {
    const int z = blockIdx.z * gridDim.y + blockIdx.y;
    const int eid = ids[z];
    if constexpr (ALLOW_SKIP) {
        if (eid < 0) return;
    }
    if constexpr (HAS_HQ) {
        if (exp_qtype && nemo_exp_qtag_up(exp_qtype[eid]) != NEMO_EXP_QT_MXFP4) return;
    }
    const uint8_t * exp_p = exps[eid];
    if constexpr (ALLOW_SKIP) {
        if (!exp_p) return;
    }
    if constexpr (HBM_ONLY) {
        if ((size_t) ((uintptr_t) exp_p - (uintptr_t) hbm_lo) >= hbm_bytes) return;
    }
    __shared__ __half2 xs[768 / 2];
    __shared__ float red[4][64];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int pairs = K >> 1;
    lat += (size_t) blockIdx.z * K;
    for (int i = tid; i < pairs; i += 256) xs[i] = __halves2half2(__float2half(lat[2 * i]), __float2half(lat[2 * i + 1]));
    __syncthreads();

    const uint8_t * rg_p = exp_p + (size_t) blockIdx.x * rg_bytes;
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
// HBM_ONLY=true (G9_CPU_TIER=1): cold GTT slots write 0.0f immediately without touching PCIe.
// ALLOW_SKIP=true (HBM2 draft / tail pruning): ids[z] < 0 or null pointer writes 0.0f immediately (uniform scalar branch, 0 extra VGPRs).
// HAS_HQ=true (G9_NEMO_HQ_HBM): skip Zone-0 HQ experts (handled by dedicated zero-spill HQ kernels).
template <int WAVES, bool HBM_ONLY = false, bool ALLOW_SKIP = false, bool HAS_HQ = false>
__global__ void __launch_bounds__(WAVES * 64) __attribute__((amdgpu_num_vgpr(40)))   // 6 waves a SIMD, no spill
k_nemo_mxfp4_down_w(const uint8_t * const * __restrict__ exps, const int * __restrict__ ids,
                    const float * __restrict__ wts, const float * __restrict__ h,
                    float * __restrict__ out_part, int K, int N, int nsb, size_t rg_bytes,
                    const uint8_t * hbm_lo = nullptr, size_t hbm_bytes = 0,
                    const uint8_t * __restrict__ exp_qtype = nullptr) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int z = blockIdx.y;
    const int eid = ids[z];
    if constexpr (ALLOW_SKIP) {
        if (eid < 0) {
            if (wave == 0) out_part[(size_t) z * N + blockIdx.x * 64 + lane] = 0.0f;
            return;
        }
    }
    if constexpr (HAS_HQ) {
        if (exp_qtype && nemo_exp_qtag_dn(exp_qtype[eid]) != NEMO_EXP_QT_MXFP4) return;
    }
    const uint8_t * exp_p = exps[eid];
    if constexpr (ALLOW_SKIP) {
        if (!exp_p) {
            if (wave == 0) out_part[(size_t) z * N + blockIdx.x * 64 + lane] = 0.0f;
            return;
        }
    }
    if constexpr (HBM_ONLY) {
        if ((size_t) ((uintptr_t) exp_p - (uintptr_t) hbm_lo) >= hbm_bytes) {
            if (wave == 0) out_part[(size_t) z * N + blockIdx.x * 64 + lane] = 0.0f;
            return;
        }
    }
    __shared__ __half2 xs[4096 / 2];
    __shared__ float red[WAVES][64];
    const float * hz = h + (size_t) z * K;
    const int pairs = K >> 1;
    for (int i = tid; i < pairs; i += WAVES * 64) xs[i] = __halves2half2(__float2half(hz[2 * i]), __float2half(hz[2 * i + 1]));
    __syncthreads();

    const uint8_t * rg_p = exp_p + (size_t) blockIdx.x * rg_bytes;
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

// ---- Zero-spill gfx900 Mixed-Quant HQ Expert Helpers & Kernels (Q5_K, Q6_K, Q8_0 for G9_NEMO_HQ_HBM) ----
static __device__ __forceinline__ uint4 hq_ld_u4(const uint8_t * base, size_t off) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_NO_NT_LOAD)
    const nemo_u32x4 v = __builtin_nontemporal_load((const NEMO_GAS nemo_u32x4 *) (base + off));
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return *(const uint4 *) (base + off);
#endif
}
static __device__ __forceinline__ uint2 hq_ld_u2(const uint8_t * base, size_t off) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_NO_NT_LOAD)
    typedef uint32_t nemo_u32x2 __attribute__((ext_vector_type(2)));
    const nemo_u32x2 v = __builtin_nontemporal_load((const NEMO_GAS nemo_u32x2 *) (base + off));
    return make_uint2(v.x, v.y);
#else
    return *(const uint2 *) (base + off);
#endif
}
static __device__ __forceinline__ uint32_t hq_ld_u32(const uint8_t * base, size_t off) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_NO_NT_LOAD)
    return __builtin_nontemporal_load((const NEMO_GAS uint32_t *) (base + off));
#else
    return *(const uint32_t *) (base + off);
#endif
}
static __device__ __forceinline__ float hq_f16_lo(uint32_t w) {
    __half_raw h; h.x = (uint16_t) (w & 0xFFFFu); return __half2float(__half(h));
}
static __device__ __forceinline__ float hq_f16_hi(uint32_t w) {
    __half_raw h; h.x = (uint16_t) (w >> 16); return __half2float(__half(h));
}
static __device__ __forceinline__ uint32_t hq_byte_u4(uint4 v, int idx) {
    const uint32_t w = (idx < 4) ? v.x : (idx < 8) ? v.y : (idx < 12) ? v.z : v.w;
    return (w >> ((idx & 3) * 8)) & 0xFFu;
}
static __device__ __forceinline__ void hq_q5k_sc_mn(uint4 hdr, int is, int & sc, int & mn) {
    // hdr bytes 4..15 hold scales[0..11]
    auto S = [&](int k) -> int { return (int) hq_byte_u4(hdr, 4 + k); };
    if (is < 4) {
        sc = S(is) & 63;
        mn = S(is + 4) & 63;
    } else {
        sc = (S(is + 4) & 0x0F) | ((S(is - 4) >> 6) << 4);
        mn = (S(is + 4) >> 4)   | ((S(is)     >> 6) << 4);
    }
}

// One 32-weight Q5_K sub-block (is in 0..7) of superblock `sbp` . `xs[0..31]` (FP32)
static __device__ __forceinline__ float hq_dot_q5k_sub(const uint8_t * sbp, int is, int lane, const float * xs) {
    const uint4 hdr = hq_ld_u4(sbp, (size_t) lane * 16u);
    int sc = 0, mn = 0;
    hq_q5k_sc_mn(hdr, is, sc, mn);
    const float ds = hq_f16_lo(hdr.x) * (float) sc;
    const float dm = hq_f16_hi(hdr.x) * (float) mn;
    const int ql_q0 = 3 + (is >> 1) * 2;
    const int ql_sh = (is & 1) * 4;
    const uint32_t qh_bit = 1u << is;
    float sq = 0.0f, sx = 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint4 ql = hq_ld_u4(sbp, (size_t) (ql_q0 + half) * 1024u + (size_t) lane * 16u);
        const uint4 qh = hq_ld_u4(sbp, (size_t) (1 + half) * 1024u + (size_t) lane * 16u);
        const uint32_t qlw[4] = {ql.x, ql.y, ql.z, ql.w};
        const uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
#pragma unroll
        for (int iw = 0; iw < 4; ++iw) {
            const uint32_t wl = qlw[iw], wh = qhw[iw];
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                const uint32_t bl = (wl >> (ib * 8)) & 0xFFu;
                const uint32_t bh = (wh >> (ib * 8)) & 0xFFu;
                const int q5 = (int) ((bl >> ql_sh) & 0x0Fu) + ((bh & qh_bit) ? 16 : 0);
                const float xv = xs[half * 16 + iw * 4 + ib];
                sq = fmaf((float) q5, xv, sq);
                sx += xv;
            }
        }
    }
    return fmaf(ds, sq, -dm * sx);
}

// One 32-weight Q6_K sub-block (sub in 0..7) of superblock `sbp` . `xs[0..31]` (FP32)
static __device__ __forceinline__ float hq_dot_q6k_sub(const uint8_t * sbp, int sub, int lane, const float * xs) {
    const float d = hq_f16_lo(hq_ld_u32(sbp, 13u * 1024u + (size_t) lane * 4u));
    const uint4 scv = hq_ld_u4(sbp, 12u * 1024u + (size_t) lane * 16u);
    const int half128 = sub >> 2;
    const int qidx = sub & 3;
    const int ql_q0 = half128 * 4 + (qidx & 1) * 2;
    const int qh_q0 = 8 + half128 * 2;
    const int ql_sh = (qidx >> 1) * 4;
    const int qh_sh = qidx * 2;
    const int sc_base = half128 * 8 + qidx * 2;
    float out = 0.0f;
#pragma unroll
    for (int h16 = 0; h16 < 2; ++h16) {
        const uint4 ql = hq_ld_u4(sbp, (size_t) (ql_q0 + h16) * 1024u + (size_t) lane * 16u);
        const uint4 qh = hq_ld_u4(sbp, (size_t) (qh_q0 + h16) * 1024u + (size_t) lane * 16u);
        const uint32_t qlw[4] = {ql.x, ql.y, ql.z, ql.w};
        const uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
        float sq = 0.0f;
#pragma unroll
        for (int iw = 0; iw < 4; ++iw) {
            const uint32_t wl = qlw[iw], wh = qhw[iw];
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                const uint32_t bl = (wl >> (ib * 8)) & 0xFFu;
                const uint32_t bh = (wh >> (ib * 8)) & 0xFFu;
                const int q6 = (int) (((bl >> ql_sh) & 0x0Fu) | (((bh >> qh_sh) & 3u) << 4)) - 32;
                sq = fmaf((float) q6, xs[h16 * 16 + iw * 4 + ib], sq);
            }
        }
        const int8_t sc = (int8_t) hq_byte_u4(scv, sc_base + h16);
        out = fmaf(d * (float) sc, sq, out);
    }
    return out;
}

// One 32-weight Q8_0 block (b in 0..3) of 128-weight superblock `sbp` . `xs[0..31]` (FP32)
static __device__ __forceinline__ float hq_dot_q8_blk(const uint8_t * sbp, int b, int lane, const float * xs) {
    const uint2 d4 = hq_ld_u2(sbp, 8u * 1024u + (size_t) lane * 8u);
    const uint32_t dw = (b < 2) ? d4.x : d4.y;
    const float d = (b & 1) ? hq_f16_hi(dw) : hq_f16_lo(dw);
    float sq = 0.0f;
#pragma unroll
    for (int h16 = 0; h16 < 2; ++h16) {
        const uint4 qv = hq_ld_u4(sbp, (size_t) (2 * b + h16) * 1024u + (size_t) lane * 16u);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int iw = 0; iw < 4; ++iw) {
            const uint32_t w = qw[iw];
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                const int8_t q = (int8_t) ((w >> (ib * 8)) & 0xFFu);
                sq = fmaf((float) q, xs[h16 * 16 + iw * 4 + ib], sq);
            }
        }
    }
    return d * sq;
}

// ---- HQ MoE up + fused clamped ReLU^2 (decode / ungrouped verify / HBM draft) ----
// Grid: (N / 64, top-k, T), Block: 256 (4 waves, ~28 VGPRs, 0 spills, 3 KiB LDS).
template <int QT, bool ALLOW_SKIP = false>
__global__ void __launch_bounds__(256)
k_nemo_hq_up_act(const uint8_t * const * __restrict__ exps, const uint8_t * __restrict__ exp_qtype,
                 const int * __restrict__ ids, const float * __restrict__ lat, float * __restrict__ out_h,
                 int K, int N, size_t rg_bytes, float clamp_c, float inv_clamp) {
    const int z = blockIdx.z * gridDim.y + blockIdx.y;
    const int eid = ids[z];
    if constexpr (ALLOW_SKIP) {
        if (eid < 0) return;
    }
    if (nemo_exp_qtag_up(exp_qtype[eid]) != (NemoExpQuant) QT) return;
    const uint8_t * exp_p = exps[eid];
    if constexpr (ALLOW_SKIP) {
        if (!exp_p) return;
    }
    __shared__ float xs[768];
    __shared__ float red[4][64];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    lat += (size_t) blockIdx.z * K;
    for (int i = tid; i < K; i += 256) xs[i] = lat[i];
    __syncthreads();

    const uint8_t * rg_p = exp_p + (size_t) blockIdx.x * rg_bytes;
    float acc = 0.0f;
    if constexpr (QT == NEMO_EXP_QT_Q5_K || QT == NEMO_EXP_QT_Q6_K) {
        constexpr size_t SB = (QT == NEMO_EXP_QT_Q5_K) ? NEMO_Q5K_SB_BYTES : NEMO_Q6K_SB_BYTES;
        const int n_sub = (K >> 8) * 8;
#pragma unroll 1
        for (int s = wave; s < n_sub; s += 4) {
            const uint8_t * sbp = rg_p + (size_t) (s >> 3) * SB;
            const float * xsub = &xs[(s >> 3) * 256 + (s & 7) * 32];
            if constexpr (QT == NEMO_EXP_QT_Q5_K) acc += hq_dot_q5k_sub(sbp, s & 7, lane, xsub);
            else                                   acc += hq_dot_q6k_sub(sbp, s & 7, lane, xsub);
        }
    } else {
        const int nsb = K >> 7;
#pragma unroll 1
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t * sbp = rg_p + (size_t) sb * NEMO_Q8_0_SB_BYTES;
            acc += hq_dot_q8_blk(sbp, wave, lane, &xs[(sb * 4 + wave) * 32]);
        }
    }
    red[wave][lane] = acc;
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        const float s = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        out_h[(size_t) z * N + row] = clamp_relu_sqr(s, clamp_c, inv_clamp);
    }
}

// ---- HQ MoE down * routing weight (decode / ungrouped verify / HBM draft) ----
// Grid: (N / 64, ku * T), Block: WAVES * 64 (WAVES = 8 for K >= 1024, else 4; ~28 VGPRs, 0 spills).
template <int WAVES, int QT, bool ALLOW_SKIP = false>
__global__ void __launch_bounds__(WAVES * 64)
k_nemo_hq_down_w(const uint8_t * const * __restrict__ exps, const uint8_t * __restrict__ exp_qtype,
                 const int * __restrict__ ids, const float * __restrict__ wts, const float * __restrict__ h,
                 float * __restrict__ out_part, int K, int N, size_t rg_bytes) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int z = blockIdx.y;
    const int eid = ids[z];
    if constexpr (ALLOW_SKIP) {
        if (eid < 0) return;   // zeroed by the MXFP4 pass
    }
    if (nemo_exp_qtag_dn(exp_qtype[eid]) != (NemoExpQuant) QT) return;
    const uint8_t * exp_p = exps[eid];
    if constexpr (ALLOW_SKIP) {
        if (!exp_p) return;
    }
    __shared__ float xs[4096];
    __shared__ float red[WAVES][64];
    const float * hz = h + (size_t) z * K;
    for (int i = tid; i < K; i += WAVES * 64) xs[i] = hz[i];
    __syncthreads();

    const uint8_t * rg_p = exp_p + (size_t) blockIdx.x * rg_bytes;
    float acc = 0.0f;
    if constexpr (QT == NEMO_EXP_QT_Q5_K || QT == NEMO_EXP_QT_Q6_K) {
        constexpr size_t SB = (QT == NEMO_EXP_QT_Q5_K) ? NEMO_Q5K_SB_BYTES : NEMO_Q6K_SB_BYTES;
        const int n_sub = (K >> 8) * 8;
#pragma unroll 1
        for (int s = wave; s < n_sub; s += WAVES) {
            const uint8_t * sbp = rg_p + (size_t) (s >> 3) * SB;
            const float * xsub = &xs[(s >> 3) * 256 + (s & 7) * 32];
            if constexpr (QT == NEMO_EXP_QT_Q5_K) acc += hq_dot_q5k_sub(sbp, s & 7, lane, xsub);
            else                                   acc += hq_dot_q6k_sub(sbp, s & 7, lane, xsub);
        }
    } else {
        const int nsb = K >> 7;
#pragma unroll 1
        for (int sb = wave; sb < nsb; sb += WAVES) {
            const uint8_t * sbp = rg_p + (size_t) sb * NEMO_Q8_0_SB_BYTES;
#pragma unroll
            for (int b = 0; b < 4; ++b) acc += hq_dot_q8_blk(sbp, b, lane, &xs[(sb * 4 + b) * 32]);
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

// Graph-safe fused top-10 sum + optional CPU cold partial + optional cross-card 768-float PCIe exchange + RMSNorm + optional fused q8_1
__global__ void __launch_bounds__(256)
k_nemo_xchg_rmsnorm(const float * __restrict__ out_part, const float * __restrict__ norm_w,
                    float * __restrict__ lat_out, int D, int topk, float eps, int xchg_stride,
                    float * __restrict__ mine, const float * __restrict__ other,
                    int * __restrict__ fm, const int * __restrict__ fo,
                    int * __restrict__ d_seq, int * __restrict__ err, unsigned long long lim,
                    const float * __restrict__ cpu_add = nullptr, void * __restrict__ q8_out = nullptr) {
    __shared__ float sh_lat[768];
    __shared__ float sh4[4];
    const int tid = threadIdx.x, t = blockIdx.x;
    out_part += (size_t) t * topk * D;
    lat_out += (size_t) t * D;
    for (int i = tid; i < D; i += 256) {
        float s = 0.0f;
        for (int z = 0; z < topk; ++z) s += out_part[(size_t) z * D + i];
        if (cpu_add) s += cpu_add[(size_t) t * D + i];
        sh_lat[i] = s;
    }
    __syncthreads();

    if (mine) {
        __shared__ int sh_seq;
        const float * optr = xchg_col(sh_lat, D, t, xchg_stride, mine, other, fm, fo, d_seq, err, lim, &sh_seq);
        for (int i = tid; i < D; i += 256) sh_lat[i] += optr[i];
        __syncthreads();
    }

    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { const float v = sh_lat[i]; ss = fmaf(v, v, ss); }
    const float inv = rsqrtf(block_sum256(ss, sh4) / (float) D + eps);
    nemo_block_q8_1 * yq = q8_out ? ((nemo_block_q8_1 *) q8_out + (size_t) t * (D / QK8)) : nullptr;
    for (int i = tid; i < D; i += 256) {
        const float yi = sh_lat[i] * inv * norm_w[i];
        lat_out[i] = yi;
        if (yq) nemo_q8_store32(yi, yq, i);
    }
}

// verify_n: an expert in GTT that several columns picked is read over PCIe once, into a staging slot in HBM2, and those columns' items
// read it there. The router's ids are looked at here, on the card, so a decode graph holds the step (G9_NEMO_STAGE_GTT=0: not used).
//   ids [n]        the columns' experts, n <= 256 (a thread an item); tbl: the layer's up pointers, an expert's down part is up_bytes on
//   hot, hot_bytes the HBM2 pool: an expert whose pointer lies outside is in GTT
//   up, dn [n]     out: each item's pointers, the staged copy's or the table's. The expert kernels take them as their tables, with the
//                  items' own numbers as ids: their code and what they compute stay the same
//   cnt [4]        += experts staged, GTT reads saved, experts without a slot, oracle-prefetched hits (when oracle_lo != null)
// Grid=(blocks a slot, slots), Block=256. Every block finds the slots for itself (the same ones), block (0, 0) writes up and dn, and
// block (x, s) copies part x of slot s: one launch, so a pass with nothing to stage pays one short kernel a layer
__global__ void __launch_bounds__(256)
k_nemo_stage_cold(const uint8_t * const * __restrict__ tbl, const int * __restrict__ ids, int n, const uint8_t * hot, size_t hot_bytes,
                  uint8_t * __restrict__ stage, size_t slab_bytes, size_t up_bytes,
                  const uint8_t ** __restrict__ up, const uint8_t ** __restrict__ dn, unsigned long long * __restrict__ cnt,
                  const uint8_t * oracle_lo = nullptr, size_t oracle_bytes = 0) {
    __shared__ uint32_t sh_first[512];   // [expert] its first item
    __shared__ uint32_t sh_slot[512];    // [expert] 0: one item, 1: several, 2 + s: several, in slot s
    __shared__ uint32_t sh_sum[4];
    __shared__ size_t sh_src;            // this slot's expert, as an offset from stage (a pointer out of LDS would make the copy flat loads)
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t n_slot = gridDim.y, mine = blockIdx.y;
    const int raw_e = tid < n ? ids[tid] : -1;
    const bool on = raw_e >= 0;
    sh_first[tid] = sh_first[tid + 256] = 0xFFFFFFFFu;
    sh_slot[tid] = sh_slot[tid + 256] = 0u;
    constexpr size_t NONE = ~(size_t) 0;
    if (tid == 0) sh_src = NONE;
    const int e = on ? raw_e : 0;
    __syncthreads();
    if (on) atomicMin(&sh_first[e], (uint32_t) tid);
    const uint8_t * p = on ? tbl[e] : nullptr;
    __syncthreads();
    const bool lead = on && sh_first[e] == (uint32_t) tid;
    if (on && !lead) sh_slot[e] = 1u;
    __syncthreads();
    const bool take = lead && sh_slot[e] == 1u && (size_t) (p - hot) >= hot_bytes;
    uint32_t s = wave_scan64(take ? 1u : 0u);
    if (lane == 63) sh_sum[wave] = s;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 3; ++w) if (w < wave) s += sh_sum[w];
    if (take && s <= n_slot) {
        sh_slot[e] = 1u + s;             // slot s - 1
        if (s - 1u == mine) sh_src = (size_t) p - (size_t) stage;
    }
    __syncthreads();

    if (blockIdx.x == 0 && mine == 0u) {
        const uint32_t v = on ? sh_slot[e] : 0u;
        if (tid < n) {
            if (on) {
                const uint8_t * q = v >= 2u ? stage + (size_t) (v - 2u) * slab_bytes : p;
                up[tid] = q;
                dn[tid] = q + up_bytes;
            } else {
                up[tid] = nullptr;
                dn[tid] = nullptr;
            }
        }
        const int saved = __popcll(__ballot(v >= 2u && !lead));
        if (lane == 0 && saved) atomicAdd(&cnt[1], (unsigned long long) saved);
        if (oracle_lo) {
            const int oh = __popcll(__ballot(on && (size_t) (p - oracle_lo) < oracle_bytes));
            if (lane == 0 && oh) atomicAdd(&cnt[3], (unsigned long long) oh);
        }
        if (tid == 255) {
            const uint32_t st = min(s, n_slot);
            if (s) atomicAdd(&cnt[0], (unsigned long long) st);
            if (s > st) atomicAdd(&cnt[2], (unsigned long long) (s - st));
        }
    }

    const size_t off = sh_src;
    if (off == NONE) return;
    const uint4 * src = (const uint4 *) (stage + off);
    uint4 * dst = (uint4 *) (stage + (size_t) mine * slab_bytes);
    const int n16 = (int) (slab_bytes / 16), step = gridDim.x * 256;
    for (int i0 = blockIdx.x * 256 + tid; i0 < n16; i0 += 4 * step) {   // 4 loads in flight: PCIe takes a microsecond or two for one
        const int i1 = i0 + step, i2 = i1 + step, i3 = i2 + step;
        const uint4 a = src[i0], b = src[min(i1, n16 - 1)], c = src[min(i2, n16 - 1)], d = src[min(i3, n16 - 1)];
        dst[i0] = a;
        if (i1 < n16) dst[i1] = b;
        if (i2 < n16) dst[i2] = c;
        if (i3 < n16) dst[i3] = d;
    }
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

// The two best logits of a part of a row (a block takes every 64th run of 256): Grid=(64, T), Block=256, out[T][64]
struct NemoTop2 { float v1, v2; int32_t i1, pad; };
static __device__ __forceinline__ void top2_merge(float & v1, float & v2, int32_t & i1, float o1, float o2, int32_t oi) {
    if (o1 > v1 || (o1 == v1 && oi < i1)) { v2 = fmaxf(v1, o2); v1 = o1; i1 = oi; }
    else v2 = fmaxf(v2, o1);
}
__global__ void __launch_bounds__(256)
k_nemo_top2(const float * __restrict__ logits, int V, int id_off, NemoTop2 * __restrict__ out) {
    __shared__ NemoTop2 sh[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float * lg = logits + (size_t) blockIdx.y * V;
    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += gridDim.x * 256) {
        const float v = lg[i];
        if (v > v1) { v2 = v1; v1 = v; i1 = i; }
        else if (v > v2) v2 = v;
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float o1 = __shfl_xor(v1, o, 64), o2 = __shfl_xor(v2, o, 64);
        const int32_t oi = __shfl_xor(i1, o, 64);
        top2_merge(v1, v2, i1, o1, o2, oi);
    }
    if (lane == 0) { sh[wave].v1 = v1; sh[wave].v2 = v2; sh[wave].i1 = i1; }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int w = 1; w < 4; ++w) top2_merge(v1, v2, i1, sh[w].v1, sh[w].v2, sh[w].i1);
        NemoTop2 * o = out + (size_t) blockIdx.y * gridDim.x + blockIdx.x;
        o->v1 = v1; o->v2 = v2; o->i1 = i1 + id_off; o->pad = 0;
    }
}

static std::vector<int> choose_devs() {
    int nd = 0;
    G9_CK(hipGetDeviceCount(&nd));
    if (nd < 1) throw std::runtime_error("nemochonk: no HIP GPU found");
    if (const char * e = getenv("G9_RSPLIT"); e && *e) {
        if (strchr(e, ',')) return parse_card_list("G9_RSPLIT", e, nd);
        const std::vector<int> r = parse_int_list("G9_RSPLIT", e, e, "card number");   // one card
        check_cards("G9_RSPLIT", e, r, nd, false);
        return r;
    }
    if (nd >= 2) return {0, 1};
    return {0};
}

constexpr size_t EXP_MARGIN = (size_t) 640 << 20;        // headroom for rocBLAS Gemm + runtime
constexpr size_t EXP_MARGIN_SLIM = (size_t) 384 << 20;   // G9_NEMO_PF_SLIM=1 headroom

static bool env_on(const char * name, bool def) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) != 0 : def;
}

static size_t env_bytes_pct(size_t free_b, size_t total_exp_b, size_t margin = EXP_MARGIN) {
    if (const char * p = getenv("G9_EXP_CACHE_PCT"); p && *p) {
        const double pct = std::max(0.0, std::min(100.0, atof(p)));
        return (size_t) ((double) total_exp_b * (pct / 100.0));
    }
    if (const char * g = getenv("G9_EXP_CACHE_GB"); g && *g) {
        return (size_t) (std::max(0.0, atof(g)) * (double) (1ULL << 30));
    }
    return free_b > margin ? (free_b - margin) : 0;
}

static constexpr size_t nemo_align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

static void alloc_shared_host(void ** ptr, size_t bytes, const char * what) {
    if (bytes == 0) { *ptr = nullptr; return; }
    const hipError_t e = hipHostMalloc(ptr, bytes, hipHostMallocMapped | hipHostMallocPortable);
    if (e == hipErrorOutOfMemory) {
        (void) hipGetLastError();
        throw std::runtime_error(std::string("nemochonk: hipHostMalloc failed for ") + what + " (" +
                                 std::to_string(bytes >> 20) + " MiB pinned host RAM)");
    }
    G9_CK(e);
}

// ---- Batched Kernels (T tokens at once): the prefill, and verify_n's captured steps ----

// the first token's position: a value (prefill), or read on the device (a captured step)
struct RowPos {
    const int * p;
    int v;
    __device__ __forceinline__ int get() const { return p ? *p : v; }
};
static RowPos row_pos(int v) { return {nullptr, v}; }
static RowPos row_pos(const int * p) { return {p, 0}; }

// Init streams[T][3][D] from emb[T][D]
__global__ void k_nemo_init_streams_n(const float * __restrict__ emb, float * __restrict__ streams, int D, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D, d = idx % D;
    const float v = emb[idx];
    float * st = streams + (size_t) t * 3 * D;
    st[d] = v; st[D + d] = v; st[2 * D + d] = v;
}

// Batched hc_read: Grid=T, Block=256 (norm_w null: the weighted sum, without the norm; optional fused bit-exact q8_1)
__global__ void __launch_bounds__(256)
k_nemo_hc_read_n(const float * __restrict__ streams, const float * __restrict__ w3,
                 const float * __restrict__ norm_w, float * __restrict__ out, int D, float eps,
                 void * __restrict__ q8_out = nullptr) {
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
    if (!norm_w) return;
    const float inv = rsqrtf(block_sum256(ss, sh) / (float) D + eps);
    nemo_block_q8_1 * yq = q8_out ? ((nemo_block_q8_1 *) q8_out + (size_t) t * (D / QK8)) : nullptr;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float yi = ot[i] * inv * norm_w[i];
        ot[i] = yi;
        if (yq) nemo_q8_store32(yi, yq, i);
    }
}

// Batched hc_read -> fp16 (and optional fp32 out_f for MQA indexer): Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_hc_read_h_n(const float * __restrict__ streams, const float * __restrict__ w3,
                   const float * __restrict__ norm_w, __half * __restrict__ out_h,
                   float * __restrict__ out_f, int D, float eps) {
    __shared__ float sh[4];
    const int t = blockIdx.x;
    const float w0 = w3[0], w1 = w3[1], w2 = w3[2];
    const float * s0 = streams + (size_t) t * 3 * D;
    const float * s1 = s0 + D;
    const float * s2 = s0 + 2 * D;
    __half * oh = out_h + (size_t) t * D;
    float * of = out_f ? (out_f + (size_t) t * D) : nullptr;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = w0 * s0[i] + w1 * s1[i] + w2 * s2[i];
        if (of) of[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum256(ss, sh) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = of ? of[i] : (w0 * s0[i] + w1 * s1[i] + w2 * s2[i]);
        const float y = v * inv * norm_w[i];
        if (of) of[i] = y;
        oh[i] = __float2half(y);
    }
}

// Multi-block GPU-side lock-free prefill exchange barrier (2-card fused path, zero host sync)
constexpr int PF_XCHG_NB = 64;
static int pf_xchg_blocks(int n) { return std::max(1, std::min(n <= 16384 ? 8 : PF_XCHG_NB, (n + 1023) / 1024)); }

static __device__ __forceinline__ void pf_xchg_sync(int * fm, const int * fo, int sl, int b, uint32_t seq,
                                                    int * err, unsigned long long lim) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int idx = (sl * PF_XCHG_NB + b) * 16;
        __hip_atomic_store(fm + idx, (int) seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const unsigned long long t0 = wall_clock64();
        bool looked = false;
        while ((int32_t) ((uint32_t) __hip_atomic_load(fo + idx, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0) {
            __builtin_amdgcn_s_sleep(2);
            const unsigned long long dt = wall_clock64() - t0;
            if (dt > lim) { atomicAdd(err, 1); break; }
            if (!looked && dt > (lim >> 12)) { looked = true; if (*(const volatile int *) err) break; }
        }
    }
    __syncthreads();
    __threadfence_system();
}

static __device__ __forceinline__ void widen_u4_f4(uint4 u, float4 & lo, float4 & hi) {
    const float2 a = __half22float2(__builtin_bit_cast(__half2, u.x));
    const float2 b = __half22float2(__builtin_bit_cast(__half2, u.y));
    const float2 c = __half22float2(__builtin_bit_cast(__half2, u.z));
    const float2 d = __half22float2(__builtin_bit_cast(__half2, u.w));
    lo = make_float4(a.x, a.y, b.x, b.y);
    hi = make_float4(c.x, c.y, d.x, d.y);
}
static __device__ __forceinline__ uint4 pack_f4_u4(float4 a, float4 b) {
    return make_uint4(
        __builtin_bit_cast(uint32_t, __floats2half2_rn(a.x, a.y)),
        __builtin_bit_cast(uint32_t, __floats2half2_rn(a.z, a.w)),
        __builtin_bit_cast(uint32_t, __floats2half2_rn(b.x, b.y)),
        __builtin_bit_cast(uint32_t, __floats2half2_rn(b.z, b.w)));
}
static __device__ __forceinline__ float4 add_f4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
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

// Batched hc_write accepting fp16/fp32 upd and fp16/fp32 extra (1-card or post-CommN path)
template <bool UPD_F16, bool EXTRA_F16>
__global__ void k_nemo_hc_write_h_n(float * __restrict__ streams, const float * __restrict__ mix,
                                    const float * __restrict__ w3, const void * __restrict__ upd,
                                    const void * __restrict__ extra, int D, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    const int t = idx / D, i = idx % D;
    float * st = streams + (size_t) t * 3 * D;
    const float x0 = st[i], x1 = st[D + i], x2 = st[2 * D + i];
    float u = UPD_F16 ? __half2float(((const __half *) upd)[idx]) : ((const float *) upd)[idx];
    if (extra) u += EXTRA_F16 ? __half2float(((const __half *) extra)[idx]) : ((const float *) extra)[idx];
    st[i]         = mix[0] * x0 + mix[1] * x1 + mix[2] * x2 + w3[0] * u;
    st[D + i]     = mix[3] * x0 + mix[4] * x1 + mix[5] * x2 + w3[1] * u;
    st[2 * D + i] = mix[6] * x0 + mix[7] * x1 + mix[8] * x2 + w3[2] * u;
}

// GPU-side lock-free 2-card prefill exchange + 3-stream write (zero host sync!). D is a multiple of 8 (3072).
// Grid = pf_xchg_blocks(T * D), Block = 256. No __restrict__ on mine/other (written by peer GPU).
template <bool UPD_F16, bool EXTRA_F16, bool X16>
__global__ void __launch_bounds__(256)
k_nemo_hc_write_xchg_n(float * __restrict__ streams, const float * __restrict__ mix,
                       const float * __restrict__ w3, const void * __restrict__ upd,
                       const void * __restrict__ extra, int D, int T, size_t slot_elems,
                       void * mine, const void * other, int * fm, const int * fo,
                       uint32_t seq, int * err, unsigned long long lim) {
    const int tid = threadIdx.x, b = blockIdx.x, sl = (int) (seq & 1u);
    const int n8 = (T * D) / 8;
    const int ch = (n8 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = b * ch, hi = min(n8, lo + ch);

    if constexpr (X16) {
        uint4 * mp = (uint4 *) ((__half *) mine + (size_t) sl * slot_elems);
        for (int j = lo + tid; j < hi; j += 256) {
            if constexpr (UPD_F16) mp[j] = ((const uint4 *) upd)[j];
            else mp[j] = pack_f4_u4(((const float4 *) upd)[2 * j], ((const float4 *) upd)[2 * j + 1]);
        }
    } else {
        float4 * mp = (float4 *) ((float *) mine + (size_t) sl * slot_elems);
        for (int j = lo + tid; j < hi; j += 256) {
            if constexpr (UPD_F16) {
                float4 a, b4;
                widen_u4_f4(((const uint4 *) upd)[j], a, b4);
                mp[2 * j] = a; mp[2 * j + 1] = b4;
            } else {
                mp[2 * j]     = ((const float4 *) upd)[2 * j];
                mp[2 * j + 1] = ((const float4 *) upd)[2 * j + 1];
            }
        }
    }

    pf_xchg_sync(fm, fo, sl, b, seq, err, lim);

    const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
    const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
    const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
    const float w0 = w3[0], w1 = w3[1], w2 = w3[2];
    const int d4 = D / 4;

    for (int j = lo + tid; j < hi; j += 256) {
        float4 u0, u1;
        if constexpr (X16) {
            const uint4 hm = UPD_F16 ? ((const uint4 *) upd)[j]
                                     : pack_f4_u4(((const float4 *) upd)[2 * j], ((const float4 *) upd)[2 * j + 1]);
            const uint4 ho = ((const uint4 *) ((const __half *) other + (size_t) sl * slot_elems))[j];
            float4 a0, a1, b0, b1;
            widen_u4_f4(hm, a0, a1);
            widen_u4_f4(ho, b0, b1);
            u0 = add_f4(a0, b0);
            u1 = add_f4(a1, b1);
        } else {
            float4 a0, a1;
            if constexpr (UPD_F16) widen_u4_f4(((const uint4 *) upd)[j], a0, a1);
            else { a0 = ((const float4 *) upd)[2 * j]; a1 = ((const float4 *) upd)[2 * j + 1]; }
            const float4 * op = (const float4 *) ((const float *) other + (size_t) sl * slot_elems);
            u0 = add_f4(a0, op[2 * j]);
            u1 = add_f4(a1, op[2 * j + 1]);
        }
        if (extra) {
            float4 e0, e1;
            if constexpr (EXTRA_F16) widen_u4_f4(((const uint4 *) extra)[j], e0, e1);
            else { e0 = ((const float4 *) extra)[2 * j]; e1 = ((const float4 *) extra)[2 * j + 1]; }
            u0 = add_f4(u0, e0);
            u1 = add_f4(u1, e1);
        }
        const int idx8 = 8 * j;
        const int t = idx8 / D, i4 = (idx8 % D) / 4;
        float4 * s0 = (float4 *) (streams + (size_t) t * 3 * D);
        float4 * s1 = s0 + d4;
        float4 * s2 = s1 + d4;
        auto upd4 = [&](int k, float4 u) {
            const float4 x0 = s0[k], x1 = s1[k], x2 = s2[k];
            s0[k] = make_float4(m0 * x0.x + m1 * x1.x + m2 * x2.x + w0 * u.x,
                                m0 * x0.y + m1 * x1.y + m2 * x2.y + w0 * u.y,
                                m0 * x0.z + m1 * x1.z + m2 * x2.z + w0 * u.z,
                                m0 * x0.w + m1 * x1.w + m2 * x2.w + w0 * u.w);
            s1[k] = make_float4(m3 * x0.x + m4 * x1.x + m5 * x2.x + w1 * u.x,
                                m3 * x0.y + m4 * x1.y + m5 * x2.y + w1 * u.y,
                                m3 * x0.z + m4 * x1.z + m5 * x2.z + w1 * u.z,
                                m3 * x0.w + m4 * x1.w + m5 * x2.w + w1 * u.w);
            s2[k] = make_float4(m6 * x0.x + m7 * x1.x + m8 * x2.x + w2 * u.x,
                                m6 * x0.y + m7 * x1.y + m8 * x2.y + w2 * u.y,
                                m6 * x0.z + m7 * x1.z + m8 * x2.z + w2 * u.z,
                                m6 * x0.w + m7 * x1.w + m8 * x2.w + w2 * u.w);
        };
        upd4(i4, u0);
        upd4(i4 + 1, u1);
    }
}

// Clamped ReLU^2 on fp16 activations (in-place): max output is 16^2 = 256 << fp16 max
__global__ void k_nemo_relu_sqr_clamp_h(__half * __restrict__ x, int N, float c, float inv_c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n2 = N >> 1;
    if (i < n2) {
        const float2 v = __half22float2(((const __half2 *) x)[i]);
        ((__half2 *) x)[i] = __floats2half2_rn(clamp_relu_sqr(v.x, c, inv_c), clamp_relu_sqr(v.y, c, inv_c));
    } else if (i == n2 && (N & 1)) {
        x[N - 1] = __float2half(clamp_relu_sqr(__half2float(x[N - 1]), c, inv_c));
    }
}

__global__ void k_nemo_f2h_n(const float * __restrict__ src, __half * __restrict__ dst, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = N >> 2;
    if (i < n4) {
        const float4 v = ((const float4 *) src)[i];
        ((uint2 *) dst)[i] = make_uint2(
            __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x, v.y)),
            __builtin_bit_cast(uint32_t, __floats2half2_rn(v.z, v.w)));
    } else if (i == n4) {
        for (int k = n4 * 4; k < N; ++k) dst[k] = __float2half(src[k]);
    }
}

__global__ void k_nemo_h2f_n(const __half * __restrict__ src, float * __restrict__ dst, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = N >> 2;
    if (i < n4) {
        const uint2 u = ((const uint2 *) src)[i];
        const float2 a = __half22float2(__builtin_bit_cast(__half2, u.x));
        const float2 b = __half22float2(__builtin_bit_cast(__half2, u.y));
        ((float4 *) dst)[i] = make_float4(a.x, a.y, b.x, b.y);
    } else if (i == n4) {
        for (int k = n4 * 4; k < N; ++k) dst[k] = __half2float(src[k]);
    }
}

// Batched causal depthwise conv1d + SiLU reading packed fp16 qkvg[T][in_stride] directly (zero k_h2f4!)
__global__ void k_nemo_conv_silu_h_n(const __half * __restrict__ qkvg, int in_stride,
                                     float * __restrict__ state, const float * __restrict__ w,
                                     float * __restrict__ mixed, int C, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float * st = state + c * 3;
    const float * wc = w + c * 4;
    float x0 = st[0], x1 = st[1], x2 = st[2];
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int t = 0; t < T; ++t) {
        const float x3 = __half2float(qkvg[(size_t) t * in_stride + c]);
        const float s = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        mixed[(size_t) t * C + c] = s / (1.0f + expf(-s));
        x0 = x1; x1 = x2; x2 = x3;
    }
    st[0] = x0; st[1] = x1; st[2] = x2;
}

// Batched causal depthwise conv1d + SiLU reading directly from separate q[T][dq], k[T][dk], v[T][dv]. bak: the state before it goes there
__global__ void k_nemo_conv_silu_n(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                                   float * __restrict__ state, const float * __restrict__ w, float * __restrict__ mixed,
                                   int dq, int dk, int dv, int C, int T, float * __restrict__ bak) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float * st = state + c * 3;
    const float * wc = w + c * 4;
    float x0 = st[0], x1 = st[1], x2 = st[2];
    if (bak) { bak[c * 3] = x0; bak[c * 3 + 1] = x1; bak[c * 3 + 2] = x2; }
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

// Batched GDP recurrence over T tokens keeping S[h][j][0..127] in registers across the entire chunk! bak: the state before it goes there
__global__ void __launch_bounds__(256)
k_nemo_gdp_step_n(const float * __restrict__ mixed, const float * __restrict__ gate,
                  const float * __restrict__ alpha, const float * __restrict__ beta_raw,
                  const float * __restrict__ ssm_a, const float * __restrict__ ssm_dt_b,
                  const float * __restrict__ ssm_norm, float * __restrict__ state,
                  float * __restrict__ out, int H, int conv_dim, int T, float decay_min, float eps_rms, float * __restrict__ bak) {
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
    if (bak) {
        float * B_row = bak + ((size_t) h * V + j) * D;
#pragma unroll
        for (int r = 0; r < 32; ++r) B_row[r * 4 + lan] = s[r];
    }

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

// ---- Tile-parallel GDP prefill (G9_NEMO_GDP_PF=1): saturates all 64 CUs with 0 register spills ----
// Step 1: parallel L2-norm of Q & K[0..2] in-place in mixed, plus pre-computed g0 -> alpha_out and betas -> beta_out.
// Grid = dim3(H, T), Block = 256 (4 waves: wave 0 = Q, waves 1..3 = K[0..2])
template <bool AB_F16>
__global__ void __launch_bounds__(256)
k_nemo_gdp_prep_pf(float * __restrict__ mixed, const void * __restrict__ ab_src,
                   float * __restrict__ alpha_io, float * __restrict__ beta_io,
                   const float * __restrict__ ssm_a, const float * __restrict__ ssm_dt_b,
                   int H, int conv_dim, float decay_min) {
    constexpr int D = 128;
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    float * mt = mixed + (size_t) t * conv_dim;
    float * vec = (wave == 0) ? (mt + h * D) : (mt + (H + (wave - 1) * H + h) * D);
    const float v0 = vec[lane], v1 = vec[lane + 64];
    const float inv = rsqrtf(wave_sum64(v0 * v0 + v1 * v1) + 1e-6f);
    vec[lane]      = v0 * inv;
    vec[lane + 64] = v1 * inv;

    if (tid == 0) {
        float al_v, b0_v, b1_v, b2_v;
        if constexpr (AB_F16) {
            const __half * ab = (const __half *) ab_src + (size_t) t * 4 * H;
            al_v = __half2float(ab[h]);
            b0_v = __half2float(ab[H + 0 * H + h]);
            b1_v = __half2float(ab[H + 1 * H + h]);
            b2_v = __half2float(ab[H + 2 * H + h]);
        } else {
            al_v = alpha_io[(size_t) t * H + h];
            const float * bt = beta_io + (size_t) t * 3 * H;
            b0_v = bt[0 * H + h];
            b1_v = bt[1 * H + h];
            b2_v = bt[2 * H + h];
        }
        const float x_dt = al_v + ssm_dt_b[h];
        const float sp = x_dt > 20.0f ? x_dt : log1pf(expf(x_dt));
        float g_h = sp * ssm_a[h];
        if (decay_min < 0.0f) g_h = fminf(0.0f, fmaxf(decay_min, g_h));
        alpha_io[(size_t) t * H + h] = expf(g_h);
        float * bo = beta_io + (size_t) t * 3 * H;
        bo[0 * H + h] = 1.0f / (1.0f + expf(-b0_v));
        bo[1 * H + h] = 1.0f / (1.0f + expf(-b1_v));
        bo[2 * H + h] = 1.0f / (1.0f + expf(-b2_v));
    }
}

// Step 2: V-tiled GDP recurrence across 16 tiles of 4 V-rows per head (192 blocks on 2 cards = 3 blocks/CU, ~24 VGPRs, 0 spills!)
// Loads 4 tokens at a time into LDS (8.4 KB) so all 16 tiles of head h share L2-hot Q/K and sync once per 4 tokens.
// Grid = dim3(16, H), Block = 128 (4 V-rows x 32 lanes/row, 4 floats of S per thread).
__global__ void __launch_bounds__(128)
k_nemo_gdp_pf_chunk(const float * __restrict__ mixed, const float * __restrict__ g0_all,
                    const float * __restrict__ betas_all, float * __restrict__ state,
                    float * __restrict__ raw_out, int H, int conv_dim, int T) {
    constexpr int D = 128, V = 64, P = 3, B = 4;
    __shared__ float sh_qk[B][4][D];   // 8192 B: [bt][0=q, 1..3=k0..k2][0..127]
    __shared__ float sh_v[B][P][4];    //  192 B: [bt][p][0..3]
    __shared__ float sh_gb[B][4];      //   64 B: [bt][0=g0, 1..3=b0..b2]

    const int v_tile = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x;
    const int rj = tid >> 5, lan = tid & 31;
    const int j = v_tile * 4 + rj;

    float * S_row = state + ((size_t) h * V + j) * D;
    float s0 = S_row[lan + 0];
    float s1 = S_row[lan + 32];
    float s2 = S_row[lan + 64];
    float s3 = S_row[lan + 96];

    for (int t0 = 0; t0 < T; t0 += B) {
        const int nb = min(B, T - t0);
        for (int bt = 0; bt < nb; ++bt) {
            const int t = t0 + bt;
            const float * mt = mixed + (size_t) t * conv_dim;
            sh_qk[bt][0][tid] = mt[h * D + tid];
            sh_qk[bt][1][tid] = mt[(H + 0 * H + h) * D + tid];
            sh_qk[bt][2][tid] = mt[(H + 1 * H + h) * D + tid];
            sh_qk[bt][3][tid] = mt[(H + 2 * H + h) * D + tid];
            if (tid < 12) {
                const int p = tid >> 2, rv = tid & 3;
                sh_v[bt][p][rv] = mt[4 * H * D + (p * H + h) * V + v_tile * 4 + rv];
            }
            if (tid < 4) {
                sh_gb[bt][tid] = (tid == 0)
                    ? g0_all[(size_t) t * H + h]
                    : betas_all[(size_t) t * P * H + (tid - 1) * H + h];
            }
        }
        __syncthreads();

        for (int bt = 0; bt < nb; ++bt) {
            const float g0 = sh_gb[bt][0];
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const float gv = (p == 0) ? g0 : 1.0f;
                const float bv = sh_gb[bt][p + 1];
                const float k0 = sh_qk[bt][p + 1][lan + 0];
                const float k1 = sh_qk[bt][p + 1][lan + 32];
                const float k2 = sh_qk[bt][p + 1][lan + 64];
                const float k3 = sh_qk[bt][p + 1][lan + 96];
                float kv = fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3)));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
                const float delta = (sh_v[bt][p][rj] - gv * kv) * bv;
                s0 = fmaf(k0, delta, gv * s0);
                s1 = fmaf(k1, delta, gv * s1);
                s2 = fmaf(k2, delta, gv * s2);
                s3 = fmaf(k3, delta, gv * s3);
            }
            float o = fmaf(s0, sh_qk[bt][0][lan + 0],
                      fmaf(s1, sh_qk[bt][0][lan + 32],
                      fmaf(s2, sh_qk[bt][0][lan + 64], s3 * sh_qk[bt][0][lan + 96])));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o += __shfl_xor(o, off, 64);
            if (lan == 0) raw_out[(size_t) (t0 + bt) * H * V + h * V + j] = o;
        }
        __syncthreads();
    }

    S_row[lan + 0]  = s0;
    S_row[lan + 32] = s1;
    S_row[lan + 64] = s2;
    S_row[lan + 96] = s3;
}

// Step 3: fused 1/sqrt(128) * silu(gate) + per-head RMSNorm (64 threads = 1 wave per (head, token)), writing fp16 or fp32!
// Grid = dim3(H, T), Block = 64
template <bool GATE_F16, bool OUT_F16>
__global__ void __launch_bounds__(64)
k_nemo_gdp_norm_pf(const float * __restrict__ raw_out, const void * __restrict__ gate, int gate_stride, int gate_off,
                   const float * __restrict__ ssm_norm, void * __restrict__ out, int H, float eps_rms) {
    constexpr int V = 64;
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const size_t idx = (size_t) t * H * V + h * V + j;
    const float o = raw_out[idx];
    const size_t g_idx = (size_t) t * gate_stride + gate_off + h * V + j;
    const float gv = GATE_F16 ? __half2float(((const __half *) gate)[g_idx]) : ((const float *) gate)[g_idx];
    const float v = o * 0.08838834764831844f * (gv / (1.0f + expf(-gv)));
    const float inv = rsqrtf(wave_sum64(v * v) * (1.0f / (float) V) + eps_rms);
    const float y = v * inv * ssm_norm[h * V + j];
    if constexpr (OUT_F16) ((__half *) out)[idx] = __float2half(y);
    else                   ((float *) out)[idx]  = y;
}

// ---- Rewind of the GDP states to token a of a verify pass of up to TM columns (commit_verify), every layer in one launch.
// The pass saved the states before it (bak_*) and, in its own order, the matvec outputs that go into them: q, k, v of every column
// (hist: a layer's [TM][dq], [TM][dk], [TM][dv] one after the other), alpha and beta. No weights but the convolution's are read.
struct NemoGdpRef { const float * conv_w, * a, * dt_b; };
struct NemoRewind {
    const NemoGdpRef * ref;                           // [n_gdp]
    const float * hist, * alpha, * beta;              // [n_gdp][TM][conv_dim], [..][H], [..][3 H]
    const float * bak_c, * bak_s;
    float * conv, * ssm;                              // the live states
    int H, conv_dim, TM, a;
    float decay_min;
};

// conv state after a tokens: the last 3 rows of (the 3 saved, the pass's first a). Grid=(ceil(conv_dim / 256), n_gdp), Block=256
__global__ void k_nemo_conv_rewind(NemoRewind R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, C = R.conv_dim;
    if (c >= C) return;
    const size_t g = blockIdx.y;
    const int dq = R.H * 128, dk = 3 * dq, dv = C - dq - dk;
    const float * bc = R.bak_c + (g * C + c) * 3;
    const float * hs = R.hist + g * R.TM * C;
    int d = dq, o = c;
    if (c >= dq + dk) { hs += (size_t) R.TM * (dq + dk); d = dv; o = c - dq - dk; }
    else if (c >= dq) { hs += (size_t) R.TM * dq; d = dk; o = c - dq; }
    float * st = R.conv + (g * C + c) * 3;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int j = R.a - 3 + i;
        st[i] = j < 0 ? bc[3 + j] : hs[(size_t) j * d + o];
    }
}

// k_nemo_gdp_step_n's state after a tokens: its recurrence with k_nemo_conv_silu_n's sums made on the way, each operation the same in
// the same order (built with -ffp-contract=off), so the bits are the same. Grid=(H, n_gdp), Block=256
__global__ void __launch_bounds__(256) k_nemo_gdp_rewind(NemoRewind R) {
    constexpr int D = 128, V = 64, P = 3;
    __shared__ float sh_k[P][D];
    const int h = blockIdx.x, H = R.H, C = R.conv_dim, tid = threadIdx.x;
    const size_t g = blockIdx.y;
    const int j = tid >> 2, lan = tid & 3, wave = tid >> 6, lane = tid & 63;
    const int dq = H * D, dk = P * dq, dv = P * H * V;
    const NemoGdpRef ref = R.ref[g];
    const float * hk = R.hist + g * R.TM * C + (size_t) R.TM * dq, * hv = hk + (size_t) R.TM * dk;
    const float * al = R.alpha + g * R.TM * H, * be = R.beta + g * R.TM * P * H;
    const float * bc = R.bak_c + g * 3 * C;

    // the convolution's output at token t: channel c, whose inputs are x[.][d] at offset o
    auto mixed = [&](const float * x, int d, int o, int c, int t) {
        const float * b = bc + (size_t) c * 3, * wc = ref.conv_w + (size_t) c * 4;
        const float x0 = t < 3 ? b[t] : x[(size_t) (t - 3) * d + o];
        const float x1 = t < 2 ? b[t + 1] : x[(size_t) (t - 2) * d + o];
        const float x2 = t < 1 ? b[t + 2] : x[(size_t) (t - 1) * d + o];
        const float x3 = x[(size_t) t * d + o];
        const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        const float s = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        return s / (1.0f + expf(-s));
    };

    const size_t row = (g * H + h) * V + j;
    const float * B_row = R.bak_s + row * D;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = B_row[r * 4 + lan];
    const float a_h = ref.a[h], dt_b_h = ref.dt_b[h];

    for (int t = 0; t < R.a; ++t) {
        if (wave > 0) {
            const int o = ((wave - 1) * H + h) * D + lane;
            const float v0 = mixed(hk, dk, o, dq + o, t), v1 = mixed(hk, dk, o + 64, dq + o + 64, t);
            const float inv = rsqrtf(wave_sum64(v0 * v0 + v1 * v1) + 1e-6f);
            sh_k[wave - 1][lane] = v0 * inv; sh_k[wave - 1][lane + 64] = v1 * inv;
        }
        __syncthreads();

        const float x_dt = al[(size_t) t * H + h] + dt_b_h;
        const float sp = x_dt > 20.0f ? x_dt : log1pf(expf(x_dt));
        float g_h = sp * a_h;
        if (R.decay_min < 0.0f) g_h = fminf(0.0f, fmaxf(R.decay_min, g_h));
        const float g0 = expf(g_h);
        const float * bt = be + (size_t) t * P * H;
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const float gv = (p == 0) ? g0 : 1.0f;
            const float bv = 1.0f / (1.0f + expf(-bt[p * H + h]));
            const int o = (p * H + h) * V + j;
            const float vj = mixed(hv, dv, o, dq + dk + o, t);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(s[r], sh_k[p][r * 4 + lan], kv);
            kv += __shfl_xor(kv, 1, 64);
            kv += __shfl_xor(kv, 2, 64);
            const float delta = (vj - gv * kv) * bv;
#pragma unroll
            for (int r = 0; r < 32; ++r) s[r] = fmaf(sh_k[p][r * 4 + lan], delta, gv * s[r]);
        }
        __syncthreads();
    }
    float * S_row = R.ssm + row * D;
#pragma unroll
    for (int r = 0; r < 32; ++r) S_row[r * 4 + lan] = s[r];
}

// Batched store K/V fp16 for T tokens starting at pos
__global__ void k_nemo_store_kv_n(const float * __restrict__ k, const float * __restrict__ v,
                                  __half * __restrict__ kc, __half * __restrict__ vc, RowPos pos, int D) {
    const int t = blockIdx.x, i = threadIdx.x;
    if (i < D) {
        const size_t dst = (size_t) (pos.get() + t) * D + i;
        const size_t src = (size_t) t * D + i;
        kc[dst] = __float2half(k[src]);
        vc[dst] = __float2half(v[src]);
    }
}

// Batched store K/V fp16 directly from packed fp16 run_multi_h output [T][in_stride]: Grid=T, Block=256
__global__ void k_nemo_store_kv_h_n(const __half * __restrict__ qkv_ik, int in_stride, int k_off, int v_off,
                                    __half * __restrict__ kc, __half * __restrict__ vc, RowPos pos, int D) {
    const int t = blockIdx.x, i = threadIdx.x;
    if (i < D) {
        const size_t dst = (size_t) (pos.get() + t) * D + i;
        const __half * row = qkv_ik + (size_t) t * in_stride;
        kc[dst] = row[k_off + i];
        vc[dst] = row[v_off + i];
    }
}

// Unpack packed fp16 MQA projections [T][hq + 256 + 256 + 128] -> fp32 q, k, v (for q8_0 / rotor4 low-bit KV in PF_F16 mode)
__global__ void k_nemo_unpack_mqa_h_n(const __half * __restrict__ src, int in_stride, int hq, int hd,
                                      float * __restrict__ q_out, float * __restrict__ k_out, float * __restrict__ v_out, int T) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = hq + 2 * hd;
    if (i >= tot) return;
    const float val = __half2float(src[(size_t) t * in_stride + i]);
    if (i < hq)           q_out[(size_t) t * hq + i] = val;
    else if (i < hq + hd) k_out[(size_t) t * hd + (i - hq)] = val;
    else                  v_out[(size_t) t * hd + (i - hq - hd)] = val;
}

// Batched LayerNorm reading fp16 slice src[t][in_stride] + in_off -> ikc[pos + t]: Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_layernorm_h_n(const __half * __restrict__ x, int in_stride, int in_off,
                     const float * __restrict__ w, const float * __restrict__ b,
                     __half * __restrict__ out_h_base, RowPos pos, int N, float eps) {
    __shared__ float sh[4];
    const int t = blockIdx.x;
    const __half * xt = x + (size_t) t * in_stride + in_off;
    float s = 0.0f;
    for (int i = threadIdx.x; i < N; i += 256) s += __half2float(xt[i]);
    const float mean = block_sum256(s, sh) / (float) N;
    float vv = 0.0f;
    for (int i = threadIdx.x; i < N; i += 256) { const float d = __half2float(xt[i]) - mean; vv = fmaf(d, d, vv); }
    const float inv = rsqrtf(block_sum256(vv, sh) / (float) N + eps);
    __half * oh = out_h_base + (size_t) (pos.get() + t) * N;
    for (int i = threadIdx.x; i < N; i += 256) {
        oh[i] = __float2half((__half2float(xt[i]) - mean) * inv * w[i] + b[i]);
    }
}

// Batched LayerNorm: Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_layernorm_n(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b,
                   float * __restrict__ out_f, __half * __restrict__ out_h_base, RowPos pos, int N, float eps) {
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
    __half * oh = out_h_base ? (out_h_base + (size_t) (pos.get() + t) * N) : nullptr;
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

// Batched LayerNorm + symmetric int8 quantization reading fp16 slice src[t][in_stride] + in_off -> ikc[pos + t]: Grid=T, Block=128
__global__ void __launch_bounds__(128)
k_nemo_layernorm_ik_q8_h_n(const __half * __restrict__ x, int in_stride, int in_off,
                           const float * __restrict__ w, const float * __restrict__ b,
                           NemoIkQ8Row * __restrict__ out_q8_base, RowPos pos, float eps) {
    const int t = blockIdx.x;
    const float xi = __half2float(x[(size_t) t * in_stride + in_off + threadIdx.x]);
    nemo_ln_ik_q8_body(xi, w, b, eps, out_q8_base + (size_t) (pos.get() + t));
}

// Batched LayerNorm + symmetric int8 quantization: Grid=T, Block=128
__global__ void __launch_bounds__(128)
k_nemo_layernorm_ik_q8_n(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b,
                         NemoIkQ8Row * __restrict__ out_q8_base, RowPos pos, float eps) {
    const int t = blockIdx.x;
    nemo_ln_ik_q8_body(x[(size_t) t * 128 + threadIdx.x], w, b, eps, out_q8_base + (size_t) (pos.get() + t));
}

// Batched Indexer scores (int8 keys): Grid=(up to 256, rows), Block=256. Bit-identical to k_nemo_idx_score_q8.
__global__ void __launch_bounds__(256)
k_nemo_idx_score_n_q8(const float * __restrict__ iq_all, const float * __restrict__ iw_all,
                      const NemoIkQ8Row * __restrict__ ik_cache, float * __restrict__ scores_all,
                      RowPos pos, int t0, int row_stride) {
    const int row = blockIdx.y, tq = t0 + row, n_kv = pos.get() + tq + 1;
    const float * iq = iq_all + (size_t) tq * 512;
    const float * iw = iw_all + (size_t) tq * 4;
    float * scores = scores_all + (size_t) row * row_stride;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    float q0[4], q1[4], w[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        q0[h] = iq[h * 128 + 2 * lane];
        q1[h] = iq[h * 128 + 2 * lane + 1];
        w[h]  = iw[h];
    }
    const int stride = gridDim.x * 4;
    for (int t = blockIdx.x * 4 + wave; t < n_kv; t += stride) {
        const NemoIkQ8Row * ik = ik_cache + (size_t) t;
        const uint16_t packed = ((const uint16_t *) ik->q)[lane];
        const float sc = __half2float(ik->scale[lane >> 4]);
        const float k0 = (float) (int8_t) (packed & 0xFFu) * sc;
        const float k1 = (float) (int8_t) (packed >> 8) * sc;
        float tot = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float d = wave_sum64(fmaf(q0[h], k0, q1[h] * k1));
            if (d > 0.0f) tot = fmaf(w[h], d, tot);
        }
        if (lane == 0) scores[t] = tot;
    }
}

// Batched Indexer scores: Grid=(up to 256, rows), Block=256. Row r is token t0 + r of the chunk: its keys 0 .. pos + t0 + r,
// scores[r][stride]
__global__ void __launch_bounds__(256)
k_nemo_idx_score_n(const float * __restrict__ iq_all, const float * __restrict__ iw_all,
                   const __half * __restrict__ ik_cache, float * __restrict__ scores_all, RowPos pos, int t0, int row_stride) {
    __shared__ float sh_q[4][128];
    __shared__ float sh_w[4];
    const int row = blockIdx.y, tq = t0 + row, n_kv = pos.get() + tq + 1;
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
template <bool RADIX>
__global__ void __launch_bounds__(256)
k_nemo_idx_topk_n(const float * __restrict__ scores_all, RowPos pos, int t0, int row_stride, int topk, int * __restrict__ out_all) {
    __shared__ uint32_t sh_h[RADIX ? RADIX_BINS : 1];
    __shared__ uint32_t sh_a[4];
    __shared__ uint32_t sh_b[4];
    const int row = blockIdx.x, tq = t0 + row;
    idx_topk_pick<RADIX>(scores_all + (size_t) row * row_stride, pos.get() + tq + 1, topk, out_all + (size_t) tq * topk, sh_a, sh_b, sh_h);
}
static void launch_idx_topk(hipStream_t st, bool radix, const float * scores, const int * d_pos, int topk, int * out) {
    if (radix) k_nemo_idx_topk<true><<<1, 256, 0, st>>>(scores, d_pos, topk, out);
    else       k_nemo_idx_topk<false><<<1, 256, 0, st>>>(scores, d_pos, topk, out);
}
static void launch_idx_topk_n(hipStream_t st, bool radix, int rows, const float * scores, RowPos pos, int t0, int stride, int topk, int * out) {
    if (radix) k_nemo_idx_topk_n<true><<<rows, 256, 0, st>>>(scores, pos, t0, stride, topk, out);
    else       k_nemo_idx_topk_n<false><<<rows, 256, 0, st>>>(scores, pos, t0, stride, topk, out);
}

// Batched causal NoPE MQA: Grid=(n_head_loc, T), Block=256
__global__ void __launch_bounds__(256)
k_nemo_mqa_n(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
             const int * __restrict__ idx_all, RowPos pos, int topk, float scale, float * __restrict__ out) {
    constexpr int D = 256;
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][D];

    const int h = blockIdx.x, t_q = blockIdx.y;
    const int n_head = gridDim.x;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n_kv = pos.get() + t_q + 1;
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

// ---- Tiled v_pk_fma_f16 FlashAttention-2 MQA Prefill & Multi-Head Verify MQA (G9_NEMO_MQA_V2=1) ----
// 1. Dense causal FA2 (HD=256, BR=32, BC=64, 24 KB LDS, 2 blocks/CU, 0 spills): loads each K/V tile ONCE and scores
//    32 query rows (= all 8 local Q heads x 4 tokens on 2 cards) via v_pk_fma_f16 + exp2f online softmax.
#ifdef G9_GFX900
static __device__ __forceinline__ void nemo_fa_fma(uint32_t & c, uint32_t a0, uint32_t a1, uint32_t b) {
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_fma_f16 %0, %1, %3, %0 op_sel:[0,0,0] op_sel_hi:[1,0,1]\n\t"
        "v_pk_fma_f16 %0, %2, %3, %0 op_sel:[0,1,0] op_sel_hi:[1,1,1]" : "+&v"(c) : "v"(a0), "v"(a1), "v"(b));
#else
    (void) c; (void) a0; (void) a1; (void) b;
#endif
}

template <bool Q_F16, bool O_F16>
__global__ void __launch_bounds__(256)
k_nemo_mqa_fa2_dense(const void * __restrict__ q_v, int q_tok_stride, const __half * __restrict__ kc,
                     const __half * __restrict__ vc, void * __restrict__ out_v,
                     int nt, int pos0, int H, float scale) {
    constexpr int HD = 256, BR = 32, BC = 64;
    __shared__ uint2 qs[HD / 2][16];   // 16 KB: [dim pair][wb] = 2 rows (m=0, m=1)
    __shared__ uint2 ps[BC / 2][16];   //  4 KB: [key pair][wb] = 2 rows
    __shared__ uint4 kvs[256];         //  4 KB: K [32 dims][64 keys] then V [8 keys][256 dims]

    const int tid = threadIdx.x, wv = tid >> 6, lane = tid & 63;
    const int a = lane & 15, b = lane >> 4, wb = wv * 4 + b;
    const int r0 = ((int) gridDim.x - 1 - (int) blockIdx.x) * BR;
    const int rows = H * nt;
    auto qoff = [&](int gr) -> size_t { return (size_t) (gr / H) * q_tok_stride + (size_t) (gr % H) * HD; };

    {
        const int rl = tid >> 4, c4 = tid & 15;
        const __half2 sc2 = __float2half2_rn(scale);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int r = u * 16 + rl;
            const int gr = min(r0 + r, rows - 1);
            const int w = (r >> 3) * 4 + (r & 3);
            const int m = (r >> 2) & 1;
            const size_t qo = qoff(gr);
            if constexpr (Q_F16) {
                const uint4 * qp = (const uint4 *) ((const __half *) q_v + qo);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i8 = e * 16 + c4;
                    const uint4 v = qp[i8];
                    const int d2 = i8 * 4;
                    ((uint32_t *) &qs[d2 + 0][w])[m] = __builtin_bit_cast(uint32_t, __hmul2(__builtin_bit_cast(__half2, v.x), sc2));
                    ((uint32_t *) &qs[d2 + 1][w])[m] = __builtin_bit_cast(uint32_t, __hmul2(__builtin_bit_cast(__half2, v.y), sc2));
                    ((uint32_t *) &qs[d2 + 2][w])[m] = __builtin_bit_cast(uint32_t, __hmul2(__builtin_bit_cast(__half2, v.z), sc2));
                    ((uint32_t *) &qs[d2 + 3][w])[m] = __builtin_bit_cast(uint32_t, __hmul2(__builtin_bit_cast(__half2, v.w), sc2));
                }
            } else {
                const float4 * qp = (const float4 *) ((const float *) q_v + qo);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i4 = e * 16 + c4;
                    const float4 v = qp[i4];
                    const int d2 = i4 * 2;
                    ((uint32_t *) &qs[d2 + 0][w])[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x * scale, v.y * scale));
                    ((uint32_t *) &qs[d2 + 1][w])[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.z * scale, v.w * scale));
                }
            }
        }
    }

    const int k_end = pos0 + min(nt - 1, (r0 + BR - 1) / H) + 1;
    int hi[2];
    float O[2][16], mr[2], lr[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        hi[m] = pos0 + min(rows - 1, r0 + wv * 8 + b + 4 * m) / H;
        mr[m] = -3e30f; lr[m] = 0.0f;
#pragma unroll
        for (int d = 0; d < 16; ++d) O[m][d] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    const int kk = tid >> 2, kc_c = tid & 3, vk = tid >> 5, vc_c = tid & 31;
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    auto fk = [&](int k0, int d0) -> uint4 {
        return (k0 + kk < k_end) ? *(const uint4 *) (kc + (size_t) (k0 + kk) * HD + d0 + kc_c * 8) : z4;
    };
    auto fv = [&](int k) -> uint4 {
        return (k + vk < k_end) ? ((const uint4 *) (vc + (size_t) (k + vk) * HD))[vc_c] : z4;
    };
    uint4 kn = fk(0, 0);

#pragma clang loop unroll(disable)
    for (int k0 = 0; k0 < k_end; k0 += BC) {
        float s[2][4] = {};
        uint32_t as[2][2] = {};
        uint4 vn;
#pragma clang loop unroll(disable)
        for (int d0 = 0; d0 < HD; d0 += 32) {
            __syncthreads();
            uint16_t * const kh = (uint16_t *) kvs + kc_c * 512 + kk;
            kh[0]   = (uint16_t) kn.x; kh[64]  = (uint16_t) (kn.x >> 16);
            kh[128] = (uint16_t) kn.y; kh[192] = (uint16_t) (kn.y >> 16);
            kh[256] = (uint16_t) kn.z; kh[320] = (uint16_t) (kn.z >> 16);
            kh[384] = (uint16_t) kn.w; kh[448] = (uint16_t) (kn.w >> 16);
            __syncthreads();
            if (d0 + 32 < HD) kn = fk(k0, d0 + 32); else vn = fv(k0);
            const uint2 * const k2 = (const uint2 *) kvs + a;
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                const uint2 x0 = k2[2 * h * 16], x1 = k2[(2 * h + 1) * 16];
                const uint2 q = qs[(d0 >> 1) + h][wb];
                nemo_fa_fma(as[0][0], x0.x, x1.x, q.x); nemo_fa_fma(as[1][0], x0.y, x1.y, q.x);
                nemo_fa_fma(as[0][1], x0.x, x1.x, q.y); nemo_fa_fma(as[1][1], x0.y, x1.y, q.y);
            }
            if ((d0 & 127) == 96) {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const float2 u = __half22float2(__builtin_bit_cast(__half2, as[0][m]));
                    const float2 v = __half22float2(__builtin_bit_cast(__half2, as[1][m]));
                    s[m][0] += u.x; s[m][1] += u.y; s[m][2] += v.x; s[m][3] += v.y;
                    as[0][m] = as[1][m] = 0u;
                }
            }
        }
        const int c0 = k0 + 4 * a;
        uint32_t pl[2], ph[2];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            float mt = -3e30f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { if (c0 + j > hi[m]) s[m][j] = -3e30f; mt = fmaxf(mt, s[m][j]); }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 16));
            const float mo = mr[m], mn = fmaxf(mo, mt);
            const float corr = (mo < -1e29f || mn < -1e29f) ? 0.0f : exp2f((mo - mn) * LOG2E);
            float e[4], ls = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { e[j] = s[m][j] > -1e29f ? exp2f((s[m][j] - mn) * LOG2E) : 0.0f; ls += e[j]; }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 16);
            lr[m] = lr[m] * corr + ls; mr[m] = mn;
#pragma unroll
            for (int d = 0; d < 16; ++d) O[m][d] *= corr;
            pl[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e[0], e[1]));
            ph[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e[2], e[3]));
        }
        ps[2 * a][wb]     = make_uint2(pl[0], pl[1]);
        ps[2 * a + 1][wb] = make_uint2(ph[0], ph[1]);

        uint32_t ov[8][2] = {};
#pragma clang loop unroll(disable)
        for (int k = 0; k < BC; k += 8) {
            __syncthreads();
            kvs[tid] = vn;
            __syncthreads();
            if (k + 8 < BC) vn = fv(k0 + k + 8); else kn = fk(k0 + BC, 0);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint2 p = ps[(k >> 1) + h][wb];
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint4 x0 = kvs[2 * h * 32 + 2 * a + c], x1 = kvs[(2 * h + 1) * 32 + 2 * a + c];
                    nemo_fa_fma(ov[4 * c + 0][0], x0.x, x1.x, p.x); nemo_fa_fma(ov[4 * c + 1][0], x0.y, x1.y, p.x);
                    nemo_fa_fma(ov[4 * c + 2][0], x0.z, x1.z, p.x); nemo_fa_fma(ov[4 * c + 3][0], x0.w, x1.w, p.x);
                    nemo_fa_fma(ov[4 * c + 0][1], x0.x, x1.x, p.y); nemo_fa_fma(ov[4 * c + 1][1], x0.y, x1.y, p.y);
                    nemo_fa_fma(ov[4 * c + 2][1], x0.z, x1.z, p.y); nemo_fa_fma(ov[4 * c + 3][1], x0.w, x1.w, p.y);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float2 f = __half22float2(__builtin_bit_cast(__half2, ov[n][m]));
                O[m][2 * n]     += f.x;
                O[m][2 * n + 1] += f.y;
            }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int gr = r0 + wv * 8 + b + 4 * m;
        if (gr >= rows) continue;
        const size_t o = (size_t) gr * HD + 16 * a;
        const float inv = lr[m] > 0.0f ? (1.0f / lr[m]) : 0.0f;
        if constexpr (O_F16) {
            uint4 * dst = (uint4 *) ((__half *) out_v + o);
            dst[0] = pack_f4_u4(make_float4(O[m][0] * inv, O[m][1] * inv, O[m][2] * inv, O[m][3] * inv),
                                make_float4(O[m][4] * inv, O[m][5] * inv, O[m][6] * inv, O[m][7] * inv));
            dst[1] = pack_f4_u4(make_float4(O[m][8] * inv, O[m][9] * inv, O[m][10] * inv, O[m][11] * inv),
                                make_float4(O[m][12] * inv, O[m][13] * inv, O[m][14] * inv, O[m][15] * inv));
        } else {
            float4 * dst = (float4 *) ((float *) out_v + o);
#pragma unroll
            for (int c = 0; c < 4; ++c)
                dst[c] = make_float4(O[m][4 * c] * inv, O[m][4 * c + 1] * inv, O[m][4 * c + 2] * inv, O[m][4 * c + 3] * inv);
        }
    }
}
#endif

// 2. Sparse top-K MQA prefill (tokens past idx_topk): shares every K/V load across HT local Q heads (HT=8 on 1/2 cards, 4 on 4, 2 on 8),
//    v_pk_fma_f16 for Q.K + exp2f online softmax, 0 barriers in the 2048-key loop. Grid = dim3(H / HT, n_sparse), Block = 256.
template <int HT, bool Q_F16, bool O_F16>
__global__ void __launch_bounds__(256)
k_nemo_mqa_sparse_v2(const void * __restrict__ q_v, int q_tok_stride, const __half * __restrict__ kc,
                     const __half * __restrict__ vc, const int * __restrict__ idx_all,
                     int t_off, int n_head, int topk, float scale, void * __restrict__ out_v) {
    constexpr int D = 256;
    __shared__ uint2 sh_q[HT][64];
    __shared__ float sh_m[HT][4];
    __shared__ float sh_l[HT][4];
    __shared__ float sh_o[4][D];

    const int h0 = blockIdx.x * HT, t_q = t_off + blockIdx.y;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const __half2 sc2 = __float2half2_rn(scale);

    for (int idx4 = tid; idx4 < HT * 64; idx4 += 256) {
        const int h = idx4 >> 6, i = idx4 & 63;
        const size_t qo = (size_t) t_q * q_tok_stride + (size_t) (h0 + h) * D + (size_t) i * 4;
        if constexpr (Q_F16) {
            const uint2 qv = *(const uint2 *) ((const __half *) q_v + qo);
            const __half2 a = __hmul2(__builtin_bit_cast(__half2, qv.x), sc2);
            const __half2 b = __hmul2(__builtin_bit_cast(__half2, qv.y), sc2);
            sh_q[h][i] = make_uint2(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b));
        } else {
            const float4 qv = *(const float4 *) ((const float *) q_v + qo);
            const __half2 a = __floats2half2_rn(qv.x * scale, qv.y * scale);
            const __half2 b = __floats2half2_rn(qv.z * scale, qv.w * scale);
            sh_q[h][i] = make_uint2(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b));
        }
    }
    __syncthreads();

    float m_val[HT], l_val[HT], o0[HT], o1[HT], o2[HT], o3[HT];
#pragma unroll
    for (int h = 0; h < HT; ++h) {
        m_val[h] = -1e30f; l_val[h] = 0.0f;
        o0[h] = o1[h] = o2[h] = o3[h] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    const int * idx = idx_all + (size_t) t_q * topk;
    for (int j = wave; j < topk; j += 4) {
        const int t = idx[j];
        const uint2 kv_k = ((const uint2 *) (kc + (size_t) t * D))[lane];
        const uint2 kv_v = ((const uint2 *) (vc + (size_t) t * D))[lane];
        const __half2 k_lo = __builtin_bit_cast(__half2, kv_k.x);
        const __half2 k_hi = __builtin_bit_cast(__half2, kv_k.y);
        const float2 vf0 = __half22float2(__builtin_bit_cast(__half2, kv_v.x));
        const float2 vf1 = __half22float2(__builtin_bit_cast(__half2, kv_v.y));
#pragma unroll
        for (int h = 0; h < HT; ++h) {
            const uint2 qv = sh_q[h][lane];
            const __half2 p = pk_fma_f16(__builtin_bit_cast(__half2, qv.x), k_lo,
                                         pk_fma0_f16(__builtin_bit_cast(__half2, qv.y), k_hi));
            const float sc = wave_sum64(__low2float(p) + __high2float(p));
            const float mn = fmaxf(m_val[h], sc);
            const float alpha = exp2f((m_val[h] - mn) * LOG2E);
            const float wgt = exp2f((sc - mn) * LOG2E);
            l_val[h] = fmaf(l_val[h], alpha, wgt);
            o0[h] = fmaf(o0[h], alpha, wgt * vf0.x);
            o1[h] = fmaf(o1[h], alpha, wgt * vf0.y);
            o2[h] = fmaf(o2[h], alpha, wgt * vf1.x);
            o3[h] = fmaf(o3[h], alpha, wgt * vf1.y);
            m_val[h] = mn;
        }
    }

#pragma unroll
    for (int h = 0; h < HT; ++h)
        if (lane == 0) { sh_m[h][wave] = m_val[h]; sh_l[h][wave] = l_val[h]; }
    __syncthreads();

#pragma unroll
    for (int h = 0; h < HT; ++h) {
        sh_o[wave][lane * 4 + 0] = o0[h];
        sh_o[wave][lane * 4 + 1] = o1[h];
        sh_o[wave][lane * 4 + 2] = o2[h];
        sh_o[wave][lane * 4 + 3] = o3[h];
        __syncthreads();
        const float m_all = fmaxf(fmaxf(sh_m[h][0], sh_m[h][1]), fmaxf(sh_m[h][2], sh_m[h][3]));
        float l_all = 0.0f, acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sh_l[h][w] > 0.0f) {
                const float f = exp2f((sh_m[h][w] - m_all) * LOG2E);
                l_all += sh_l[h][w] * f;
                acc += sh_o[w][tid] * f;
            }
        }
        const float res = l_all > 0.0f ? (acc / l_all) : 0.0f;
        const size_t oi = ((size_t) t_q * n_head + (h0 + h)) * D + tid;
        if constexpr (O_F16) ((__half *) out_v)[oi] = __float2half(res);
        else                 ((float *) out_v)[oi]  = res;
        if (h + 1 < HT) __syncthreads();
    }
}

// 3. Bit-identical multi-head verify_n MQA: shares K/V loads across HT local Q heads with k_nemo_mqa's exact FP32 arithmetic
//    and summation order (built with -ffp-contract=off -> 0/127 diffs vs decode()). Grid = dim3(n_head / HT, K), Block = 256.
template <int HT>
__global__ void __launch_bounds__(256)
k_nemo_mqa_verify_v2(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
                     const int * __restrict__ idx_all, RowPos pos, int n_head, int topk, float scale, float * __restrict__ out) {
    constexpr int D = 256;
    __shared__ float sh_m[HT][4];
    __shared__ float sh_l[HT][4];
    __shared__ float sh_o[4][D];

    const int h0 = blockIdx.x * HT, t_q = blockIdx.y;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n_kv = pos.get() + t_q + 1;
    const int * idx = (idx_all && n_kv > topk) ? (idx_all + (size_t) t_q * topk) : nullptr;
    const int len = idx ? topk : n_kv;

    float q0[HT], q1[HT], q2[HT], q3[HT];
    float m_val[HT], l_val[HT], o0[HT], o1[HT], o2[HT], o3[HT];
#pragma unroll
    for (int h = 0; h < HT; ++h) {
        const float * qh = q + ((size_t) t_q * n_head + (h0 + h)) * D;
        q0[h] = qh[lane + 0]; q1[h] = qh[lane + 64]; q2[h] = qh[lane + 128]; q3[h] = qh[lane + 192];
        m_val[h] = -1e30f; l_val[h] = 0.0f;
        o0[h] = o1[h] = o2[h] = o3[h] = 0.0f;
    }

    for (int j = wave; j < len; j += 4) {
        const int t = idx ? idx[j] : j;
        const __half * kt = kc + (size_t) t * D;
        const __half * vt = vc + (size_t) t * D;
        const float k0 = __half2float(kt[lane + 0]), k1 = __half2float(kt[lane + 64]);
        const float k2 = __half2float(kt[lane + 128]), k3 = __half2float(kt[lane + 192]);
        const float v0 = __half2float(vt[lane + 0]), v1 = __half2float(vt[lane + 64]);
        const float v2 = __half2float(vt[lane + 128]), v3 = __half2float(vt[lane + 192]);
#pragma unroll
        for (int h = 0; h < HT; ++h) {
            const float dot = q0[h] * k0 + q1[h] * k1 + q2[h] * k2 + q3[h] * k3;
            const float sc = wave_sum64(dot) * scale;
            const float m_new = fmaxf(m_val[h], sc);
            const float alpha = expf(m_val[h] - m_new);
            const float w = expf(sc - m_new);
            l_val[h] = l_val[h] * alpha + w;
            o0[h] = o0[h] * alpha + w * v0;
            o1[h] = o1[h] * alpha + w * v1;
            o2[h] = o2[h] * alpha + w * v2;
            o3[h] = o3[h] * alpha + w * v3;
            m_val[h] = m_new;
        }
    }

#pragma unroll
    for (int h = 0; h < HT; ++h)
        if (lane == 0) { sh_m[h][wave] = m_val[h]; sh_l[h][wave] = l_val[h]; }
    __syncthreads();

#pragma unroll
    for (int h = 0; h < HT; ++h) {
        sh_o[wave][lane + 0] = o0[h]; sh_o[wave][lane + 64] = o1[h];
        sh_o[wave][lane + 128] = o2[h]; sh_o[wave][lane + 192] = o3[h];
        __syncthreads();
        const float m_all = fmaxf(fmaxf(sh_m[h][0], sh_m[h][1]), fmaxf(sh_m[h][2], sh_m[h][3]));
        float l_all = 0.0f, acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sh_l[h][w] > 0.0f) {
                const float f = expf(sh_m[h][w] - m_all);
                l_all += sh_l[h][w] * f; acc += sh_o[w][tid] * f;
            }
        }
        out[((size_t) t_q * n_head + (h0 + h)) * D + tid] = l_all > 0.0f ? (acc / l_all) : 0.0f;
        if (h + 1 < HT) __syncthreads();
    }
}

// Batched router top-10 of 512 experts reading fp16 logits: Grid=T, Block=512
__global__ void __launch_bounds__(512)
k_nemo_router512_h_n(const __half * __restrict__ logits, const float * __restrict__ bias,
                     int * __restrict__ ids, float * __restrict__ wts, uint32_t * __restrict__ hits,
                     int n_exp, int topk, bool bias_on_logits, bool norm_w, float scale) {
    __shared__ float sh_sel[512];
    __shared__ float sh_prob[512];
    __shared__ float sh_best_v[8];
    __shared__ int sh_best_i[8];
    __shared__ float sh_wsum;

    const int t = blockIdx.x, tid = threadIdx.x;
    const __half * lgt = logits + (size_t) t * n_exp;
    int * idt = ids + (size_t) t * topk;
    float * wtt = wts + (size_t) t * topk;

    if (tid < n_exp) {
        const float lg = __half2float(lgt[tid]);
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

// Batched router top-10 of 512 experts: Grid=T, Block=512
__global__ void __launch_bounds__(512)
k_nemo_router512_n(const float * __restrict__ logits, const float * __restrict__ bias,
                   int * __restrict__ ids, float * __restrict__ wts, uint32_t * __restrict__ hits,
                   int n_exp, int topk, bool bias_on_logits, bool norm_w, float scale,
                   int * __restrict__ last_ids = nullptr, float prune_thresh = 0.0f) {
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
            if (last_ids && t == 0) last_ids[k] = bi;
            const float pk = sh_prob[bi];
            wtt[k] = pk;
            sh_wsum += pk;
            sh_sel[bi] = -1e30f;
            if (hits) atomicAdd(&hits[bi], 1u);
        }
        __syncthreads();
    }
    if (prune_thresh > 0.0f) {
        if (tid == 0 && topk > 1 && sh_wsum > 0.0f) {
            const float cut = prune_thresh * sh_wsum;
            float kept_sum = wtt[0];
            for (int k = 1; k < topk; ++k) {
                if (wtt[k] < cut) {
                    idt[k] = -1;
                    wtt[k] = 0.0f;
                } else {
                    kept_sum += wtt[k];
                }
            }
            sh_wsum = kept_sum;
        }
        __syncthreads();
    }
    if (tid < topk) {
        const float inv = (norm_w && sh_wsum > 0.0f) ? (scale / sh_wsum) : scale;
        wtt[tid] = (idt[tid] >= 0) ? (wtt[tid] * inv) : 0.0f;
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

// Device-side MoE grouping (G9_NEMO_MOE_DEV=1): 1 block of 512 threads builds NemoExpGrp[] + *d_ngrp + exp_cnt[] directly
// in device memory (zero host sync, bit-identical outputs to CPU grouping).
__global__ void __launch_bounds__(512)
k_nemo_moe_group(const int * __restrict__ ids, int nz, int topk, int n_exp,
                 NemoExpGrp * __restrict__ grps, int * __restrict__ d_ngrp, int * __restrict__ exp_cnt) {
    static_assert(NEMO_GRP == 8, "k_nemo_moe_group expects NEMO_GRP == 8");
    __shared__ int sh_cnt[512];
    __shared__ int sh_grp_off[512];
    __shared__ int sh_pos[512];
    __shared__ uint32_t sh_wsum[8];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    if (tid < n_exp) { sh_cnt[tid] = 0; sh_pos[tid] = 0; }
    __syncthreads();

    for (int i = tid; i < nz; i += 512) atomicAdd(&sh_cnt[ids[i]], 1);
    __syncthreads();

    const int c = (tid < n_exp) ? sh_cnt[tid] : 0;
    if (exp_cnt && tid < n_exp) exp_cnt[tid] = c;
    const uint32_t ng = (uint32_t) ((c + NEMO_GRP - 1) / NEMO_GRP);
    uint32_t s = wave_scan64(ng);
    if (lane == 63) sh_wsum[wave] = s;
    __syncthreads();

    uint32_t w_off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < wave) w_off += sh_wsum[w];
    const uint32_t goff = w_off + s - ng;
    if (tid < n_exp) sh_grp_off[tid] = (int) goff;
    if (tid == 511) *d_ngrp = (int) (w_off + s);
    __syncthreads();

    if (tid < n_exp && c > 0) {
        for (int k = 0; k < (int) ng; ++k) {
            NemoExpGrp & g = grps[goff + k];
            g.eid = tid;
            g.cnt = min(NEMO_GRP, c - k * NEMO_GRP);
        }
    }

    for (int item = tid; item < nz; item += 512) {
        const int e = ids[item];
        const int p = atomicAdd(&sh_pos[e], 1);
        NemoExpGrp & g = grps[sh_grp_off[e] + (p >> 3)];
        const int slot = p & 7;
        g.tok[slot] = item / topk;
        g.item[slot] = item;
    }
}

// Device-side MoE grouping for bit-exact grouped verify_n (G9_NEMO_VER_GRP=1) and batched HBM2 drafting:
// Safely skips pruned/masked slots (ids[i] < 0), builds NemoExpGrp[] + *d_ngrp + optional exp_cnt[] directly in device memory
// (1 block of 512 threads, zero host sync, HIP-graph safe). Optionally counts oracle hits into stage_cnt[3] and
// (active_items, total_groups) into ver_grp_cnt[2] on rank 0.
__global__ void __launch_bounds__(512)
k_nemo_moe_group_ver(const int * __restrict__ ids, int nz, int topk, int n_exp,
                     NemoExpGrp * __restrict__ grps, int * __restrict__ d_ngrp, int * __restrict__ exp_cnt,
                     const uint8_t * const * __restrict__ up_tbl = nullptr,
                     const uint8_t * oracle_lo = nullptr, size_t oracle_bytes = 0,
                     unsigned long long * __restrict__ stage_cnt = nullptr,
                     unsigned long long * __restrict__ ver_grp_cnt = nullptr) {
    static_assert(NEMO_GRP == 8, "k_nemo_moe_group_ver expects NEMO_GRP == 8");
    __shared__ int sh_cnt[512];
    __shared__ int sh_grp_off[512];
    __shared__ int sh_pos[512];
    __shared__ uint32_t sh_wsum[8];
    __shared__ uint32_t sh_isum[8];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    if (tid < n_exp) { sh_cnt[tid] = 0; sh_pos[tid] = 0; }
    __syncthreads();

    for (int i = tid; i < nz; i += 512) {
        const int e = ids[i];
        if (e >= 0 && e < n_exp) atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();

    const int c = (tid < n_exp) ? sh_cnt[tid] : 0;
    if (exp_cnt && tid < n_exp) exp_cnt[tid] = c;
    const uint32_t ng = (uint32_t) ((c + NEMO_GRP - 1) / NEMO_GRP);
    uint32_t s = wave_scan64(ng);
    uint32_t ic = wave_scan64((uint32_t) c);
    if (lane == 63) { sh_wsum[wave] = s; sh_isum[wave] = ic; }
    __syncthreads();

    uint32_t w_off = 0, i_off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wave) { w_off += sh_wsum[w]; i_off += sh_isum[w]; }
    }
    const uint32_t goff = w_off + s - ng;
    if (tid < n_exp) sh_grp_off[tid] = (int) goff;
    if (tid == 511) {
        const uint32_t total_g = w_off + s;
        const uint32_t total_i = i_off + ic;
        *d_ngrp = (int) total_g;
        if (ver_grp_cnt) {
            atomicAdd(&ver_grp_cnt[0], (unsigned long long) total_i);
            atomicAdd(&ver_grp_cnt[1], (unsigned long long) total_g);
        }
    }
    if (oracle_lo && up_tbl && stage_cnt) {
        const bool hit = (tid < n_exp && c > 0) &&
                         ((size_t) ((uintptr_t) up_tbl[tid] - (uintptr_t) oracle_lo) < oracle_bytes);
        const uint32_t oh = wave_scan64(hit ? (uint32_t) c : 0u);
        if (lane == 63 && oh) atomicAdd(&stage_cnt[3], (unsigned long long) oh);
    }
    __syncthreads();

    if (tid < n_exp && c > 0) {
        for (int k = 0; k < (int) ng; ++k) {
            NemoExpGrp & g = grps[goff + k];
            g.eid = tid;
            g.cnt = min(NEMO_GRP, c - k * NEMO_GRP);
        }
    }

    for (int item = tid; item < nz; item += 512) {
        const int e = ids[item];
        if (e < 0 || e >= n_exp) continue;
        const int p = atomicAdd(&sh_pos[e], 1);
        NemoExpGrp & g = grps[sh_grp_off[e] + (p >> 3)];
        const int slot = p & 7;
        g.tok[slot] = item / topk;
        g.item[slot] = item;
    }
}

// Zeroes out_part[item * N .. (item + 1) * N - 1] ONLY for pruned/masked slots (ids[item] < 0).
// Grid = nz (= T * topk), Block = 256. Active slots exit in 1 scalar instruction.
__global__ void __launch_bounds__(256)
k_nemo_zero_pruned_part(const int * __restrict__ ids, float * __restrict__ out_part, int N) {
    const int item = blockIdx.x;
    if (ids[item] >= 0) return;
    float * dst = out_part + (size_t) item * N;
    for (int i = threadIdx.x; i < N; i += 256) dst[i] = 0.0f;
}

// Device-side cold GTT staging for prefill (G9_NEMO_PF_STAGE_GTT=1): picks up to gridDim.y hottest GTT experts with > NEMO_GRP
// items (multi-group reuse), copies each ONCE from GTT into HBM2 stage_pool, and writes up_out/dn_out[n_exp].
// Grid = dim3(STAGE_PARTS, stage_slots), Block = 256. Zero host sync!
__global__ void __launch_bounds__(256)
k_nemo_pf_stage_cold(const uint8_t * const * __restrict__ tbl, const int * __restrict__ exp_cnt, int n_exp,
                     const uint8_t * hot, size_t hot_bytes, uint8_t * __restrict__ stage, size_t slab_bytes, size_t up_bytes,
                     const uint8_t ** __restrict__ up_out, const uint8_t ** __restrict__ dn_out,
                     const uint8_t * const * __restrict__ dn_tbl = nullptr,
                     unsigned long long * __restrict__ stage_cnt = nullptr) {
    __shared__ int sh_cnt[512];
    __shared__ int sh_slot[512];
    __shared__ int sh_bv[4];
    __shared__ int sh_bi[4];
    __shared__ size_t sh_src;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n_slot = gridDim.y, mine = blockIdx.y;
    constexpr size_t NONE = ~(size_t) 0;
    if (tid == 0) sh_src = NONE;
    for (int e = tid; e < n_exp; e += 256) {
        const int c = exp_cnt[e];
        const uint8_t * p = tbl[e];
        const bool cold = (c > NEMO_GRP) && ((size_t) (p - hot) >= hot_bytes);
        sh_cnt[e] = cold ? c : 0;
        sh_slot[e] = -1;
    }
    __syncthreads();

    for (int s = 0; s < n_slot; ++s) {
        int bv = 0, bi = n_exp;
        for (int e = tid; e < n_exp; e += 256) {
            const int c = sh_cnt[e];
            if (c > bv || (c == bv && c > 0 && e < bi)) { bv = c; bi = e; }
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const int ov = __shfl_xor(bv, o, 64);
            const int oi = __shfl_xor(bi, o, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sh_bv[wave] = bv; sh_bi[wave] = bi; }
        __syncthreads();
        if (tid == 0) {
            int v = sh_bv[0], idx = sh_bi[0];
            for (int w = 1; w < 4; ++w)
                if (sh_bv[w] > v || (sh_bv[w] == v && sh_bi[w] < idx)) { v = sh_bv[w]; idx = sh_bi[w]; }
            if (v > 0) {
                sh_cnt[idx] = 0;
                sh_slot[idx] = s;
                if (s == mine) sh_src = (size_t) tbl[idx] - (size_t) stage;
            }
        }
        __syncthreads();
        if (sh_bv[0] == 0 && sh_bv[1] == 0 && sh_bv[2] == 0 && sh_bv[3] == 0) break;
    }

    if (blockIdx.x == 0 && mine == 0) {
        uint32_t loc_st = 0, loc_saved = 0, loc_ovf = 0;
        for (int e = tid; e < n_exp; e += 256) {
            const int s = sh_slot[e];
            if (s >= 0) {
                const uint8_t * q = stage + (size_t) s * slab_bytes;
                up_out[e] = q;
                dn_out[e] = q + up_bytes;
                if (stage_cnt) {
                    const int c = exp_cnt[e];
                    ++loc_st;
                    loc_saved += (uint32_t) ((c - 1) / NEMO_GRP);
                }
            } else {
                up_out[e] = tbl[e];
                dn_out[e] = dn_tbl ? dn_tbl[e] : (tbl[e] + up_bytes);
                if (stage_cnt && sh_cnt[e] > 0) ++loc_ovf;
            }
        }
        if (stage_cnt) {
            const uint32_t ws_st = wave_scan64(loc_st);
            const uint32_t ws_sv = wave_scan64(loc_saved);
            const uint32_t ws_ov = wave_scan64(loc_ovf);
            if (lane == 63) {
                if (ws_st) atomicAdd(&stage_cnt[0], (unsigned long long) ws_st);
                if (ws_sv) atomicAdd(&stage_cnt[1], (unsigned long long) ws_sv);
                if (ws_ov) atomicAdd(&stage_cnt[2], (unsigned long long) ws_ov);
            }
        }
    }

    const size_t off = sh_src;
    if (off == NONE) return;
    const uint4 * src = (const uint4 *) (stage + off);
    uint4 * dst = (uint4 *) (stage + (size_t) mine * slab_bytes);
    const int n16 = (int) (slab_bytes / 16), step = gridDim.x * 256;
    for (int i0 = blockIdx.x * 256 + tid; i0 < n16; i0 += 4 * step) {
        const int i1 = i0 + step, i2 = i1 + step, i3 = i2 + step;
        const uint4 a = src[i0], b = src[min(i1, n16 - 1)], c = src[min(i2, n16 - 1)], d = src[min(i3, n16 - 1)];
        dst[i0] = a;
        if (i1 < n16) dst[i1] = b;
        if (i2 < n16) dst[i2] = c;
        if (i3 < n16) dst[i3] = d;
    }
}

// Grid: (N / 64, n_grp or max_grps), Block: 256. Reads expert MX4 weights ONCE for up to 8 tokens! The blocks are dealt to the waves as in
// k_nemo_mxfp4_up_act (and summed in its order). The waves' sums reuse the activations' LDS: 12 KiB in all, 5 blocks a CU.
template <bool F16_IO, bool HAS_HQ = false>
__global__ void __launch_bounds__(256)
k_nemo_mxfp4_up_grp(const uint8_t * const * __restrict__ exps, const NemoExpGrp * __restrict__ grps,
                    const int * __restrict__ d_ngrp, const void * __restrict__ lat_v, void * __restrict__ out_h_v,
                    int K, int N, int nsb, size_t rg_bytes, float clamp_c, float inv_clamp,
                    const uint8_t * __restrict__ exp_qtype = nullptr) {
    if (d_ngrp && (int) blockIdx.y >= *d_ngrp) return;
    const NemoExpGrp * g = grps + blockIdx.y;
    if constexpr (HAS_HQ) {
        if (exp_qtype && nemo_exp_qtag_up(exp_qtype[g->eid]) != NEMO_EXP_QT_MXFP4) return;
    }
    __shared__ __half2 xs[NEMO_GRP][768 / 2];
    float (* const red)[4][64] = (float (*)[4][64]) xs;   // [c][wave][lane]
    static_assert(sizeof(float[NEMO_GRP][4][64]) <= sizeof(__half2[NEMO_GRP][768 / 2]), "red does not fit in xs");
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int cnt = g->cnt;
    const uint8_t * rg_p = exps[g->eid] + (size_t) blockIdx.x * rg_bytes;
    const int pairs = K >> 1;
    for (int c = 0; c < cnt; ++c) {
        if constexpr (F16_IO) {
            const __half2 * lt = (const __half2 *) lat_v + (size_t) g->tok[c] * pairs;
            for (int i = tid; i < pairs; i += 256) xs[c][i] = lt[i];
        } else {
            const float * lt = (const float *) lat_v + (size_t) g->tok[c] * K;
            for (int i = tid; i < pairs; i += 256) xs[c][i] = __halves2half2(__float2half(lt[2 * i]), __float2half(lt[2 * i + 1]));
        }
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
            const float y = clamp_relu_sqr(s, clamp_c, inv_clamp);
            if constexpr (F16_IO) ((__half *) out_h_v)[(size_t) g->item[c] * N + row] = __float2half(y);
            else                  ((float *) out_h_v)[(size_t) g->item[c] * N + row]  = y;
        }
    }
}

// Grid: (768 / 64 = 12, n_grp or max_grps), Block: 256. Uses per-wave superblock LDS -> supports 8 columns for any K! A wave's sums go into its
// own part of xs once it is done with it: 8 KiB in all, 8 blocks a CU.
template <bool F16_IN, bool HAS_HQ = false>
__global__ void __launch_bounds__(256)
k_nemo_mxfp4_down_grp(const uint8_t * const * __restrict__ exps, const NemoExpGrp * __restrict__ grps,
                      const int * __restrict__ d_ngrp, const float * __restrict__ wts, const void * __restrict__ h_v,
                      float * __restrict__ out_part, int K, int N, int nsb, size_t rg_bytes,
                      const uint8_t * __restrict__ exp_qtype = nullptr) {
    if (d_ngrp && (int) blockIdx.y >= *d_ngrp) return;
    const NemoExpGrp * g = grps + blockIdx.y;
    if constexpr (HAS_HQ) {
        if (exp_qtype && nemo_exp_qtag_dn(exp_qtype[g->eid]) != NEMO_EXP_QT_MXFP4) return;
    }
    __shared__ __half2 xs[4][NEMO_GRP][64];   // [wave][c][pair] (per-wave 128-elem superblock)
    float (* const red)[NEMO_GRP][64] = (float (*)[NEMO_GRP][64]) xs;   // [wave][c][lane]
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int cnt = g->cnt;
    const uint8_t * rg_p = exps[g->eid] + (size_t) blockIdx.x * rg_bytes;
    float acc[NEMO_GRP] = {};

    uint4 q;
    uint32_t e4;
    if (wave < nsb) { q = mx4_q(rg_p, wave, 0, lane); e4 = mx4_e4(rg_p, wave, lane); }
#pragma unroll 1
    for (int sb = wave; sb < nsb; sb += 4) {
        // Cooperatively load 128 activations (64 half2) per column for this wave's superblock (no __syncthreads needed!)
        if constexpr (F16_IN) {
            const uint32_t kbase = (uint32_t) (sb * 128 + 2 * lane) * 2u;   // bytes
            for (int c = 0; c < cnt; ++c)
                xs[wave][c][lane] = *(const __half2 *) ((const uint8_t *) ((const __half *) h_v + (size_t) g->item[c] * K) + (size_t) kbase);
        } else {
            const uint32_t kbase = (uint32_t) (sb * 128 + 2 * lane) * 4u;   // bytes
            for (int c = 0; c < cnt; ++c) {
                const float2 v = *(const float2 *) ((const uint8_t *) ((const float *) h_v + (size_t) g->item[c] * K) + (size_t) kbase);
                xs[wave][c][lane] = __halves2half2(__float2half(v.x), __float2half(v.y));
            }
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

// Bit-exact grouped MXFP4 MoE up + fused clamped ReLU^2 for verify_n (G9_NEMO_VER_GRP=1) and batched HBM2 draft:
// Grid: (N / 64, max_grps), Block: 256 (4 waves, identical wave/sb schedule and reduction tree to k_nemo_mxfp4_up_act).
// Loads expert MXFP4 weights ONCE per unique expert group (up to NEMO_GRP=8 items) and writes out_h[item * N + row]
// bit-for-bit identical to decode(). 12 KiB LDS (5 blocks/CU on gfx900), 0 VGPR spills, HIP-graph safe.
template <bool ALLOW_SKIP = false, bool HAS_HQ = false>
__global__ void __launch_bounds__(256)
k_nemo_mxfp4_up_ver_grp(const uint8_t * const * __restrict__ exps, const NemoExpGrp * __restrict__ grps,
                        const int * __restrict__ d_ngrp, const float * __restrict__ lat, float * __restrict__ out_h,
                        int K, int N, int nsb, size_t rg_bytes, float clamp_c, float inv_clamp,
                        const uint8_t * __restrict__ exp_qtype = nullptr) {
    if ((int) blockIdx.y >= *d_ngrp) return;
    const NemoExpGrp * g = grps + blockIdx.y;
    const int eid = g->eid;
    if constexpr (ALLOW_SKIP) {
        if (eid < 0) return;
    }
    if constexpr (HAS_HQ) {
        if (exp_qtype && nemo_exp_qtag_up(exp_qtype[eid]) != NEMO_EXP_QT_MXFP4) return;
    }
    const uint8_t * exp_p = exps[eid];
    if constexpr (ALLOW_SKIP) {
        if (!exp_p) return;
    }
    __shared__ __half2 xs[NEMO_GRP][768 / 2];
    float (* const red)[4][64] = (float (*)[4][64]) xs;   // [c][wave][lane]
    static_assert(sizeof(float[NEMO_GRP][4][64]) <= sizeof(__half2[NEMO_GRP][768 / 2]), "red does not fit in xs");
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int cnt = g->cnt;
    const int pairs = K >> 1;
    for (int c = 0; c < cnt; ++c) {
        const float * lt = lat + (size_t) g->tok[c] * K;
        for (int i = tid; i < pairs; i += 256)
            xs[c][i] = __halves2half2(__float2half(lt[2 * i]), __float2half(lt[2 * i + 1]));
    }
    __syncthreads();

    const uint8_t * rg_p = exp_p + (size_t) blockIdx.x * rg_bytes;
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

    __syncthreads();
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

// Bit-exact grouped MXFP4 MoE down * routing weight for verify_n (G9_NEMO_VER_GRP=1) and batched HBM2 draft:
// Grid: (N / 64, max_grps), Block: WAVES * 64 (WAVES=8 when dn_nsb >= 8 [16 KiB LDS], WAVES=4 when dn_nsb < 8 [8 KiB LDS]).
// Matches k_nemo_mxfp4_down_w<WAVES>'s exact superblock stride (`sb = wave; sb < nsb; sb += WAVES`) and reduction tree,
// writing weighted outputs directly to out_part[item * N + row] so k_nemo_sum_top10_n / k_nemo_xchg_rmsnorm sum slots
// 0..ku-1 in deterministic order -> 100% bit-exact identical (0/N logit diffs) to decode()! 0 VGPR spills, HIP-graph safe.
template <int WAVES, bool ALLOW_SKIP = false, bool HAS_HQ = false>
__global__ void __launch_bounds__(WAVES * 64)
k_nemo_mxfp4_down_ver_grp(const uint8_t * const * __restrict__ exps, const NemoExpGrp * __restrict__ grps,
                          const int * __restrict__ d_ngrp, const float * __restrict__ wts, const float * __restrict__ h,
                          float * __restrict__ out_part, int K, int N, int nsb, size_t rg_bytes,
                          const uint8_t * __restrict__ exp_qtype = nullptr) {
    if ((int) blockIdx.y >= *d_ngrp) return;
    const NemoExpGrp * g = grps + blockIdx.y;
    const int eid = g->eid;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int cnt = g->cnt;
    if constexpr (ALLOW_SKIP) {
        if (eid < 0) {
            if (wave == 0) {
                const int row = blockIdx.x * 64 + lane;
                for (int c = 0; c < cnt; ++c) out_part[(size_t) g->item[c] * N + row] = 0.0f;
            }
            return;
        }
    }
    if constexpr (HAS_HQ) {
        if (exp_qtype && nemo_exp_qtag_dn(exp_qtype[eid]) != NEMO_EXP_QT_MXFP4) return;
    }
    const uint8_t * exp_p = exps[eid];
    if constexpr (ALLOW_SKIP) {
        if (!exp_p) {
            if (wave == 0) {
                const int row = blockIdx.x * 64 + lane;
                for (int c = 0; c < cnt; ++c) out_part[(size_t) g->item[c] * N + row] = 0.0f;
            }
            return;
        }
    }
    __shared__ __half2 xs[WAVES][NEMO_GRP][64];   // [wave][c][pair] (per-wave 128-elem superblock: 16 KiB for WAVES=8, 8 KiB for WAVES=4)
    float (* const red)[NEMO_GRP][64] = (float (*)[NEMO_GRP][64]) xs;   // [wave][c][lane]
    static_assert(sizeof(float[WAVES][NEMO_GRP][64]) == sizeof(__half2[WAVES][NEMO_GRP][64]), "red size mismatch");

    const uint8_t * rg_p = exp_p + (size_t) blockIdx.x * rg_bytes;
    float acc[NEMO_GRP] = {};

    uint4 q;
    uint32_t e4;
    if (wave < nsb) { q = mx4_q(rg_p, wave, 0, lane); e4 = mx4_e4(rg_p, wave, lane); }
#pragma unroll 1
    for (int sb = wave; sb < nsb; sb += WAVES) {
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
            else if (sb + WAVES < nsb) { qn = mx4_q(rg_p, sb + WAVES, 0, lane); en = mx4_e4(rg_p, sb + WAVES, lane); }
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
            float s = (red[0][c][lane] + red[1][c][lane]) + (red[2][c][lane] + red[3][c][lane]);
            if constexpr (WAVES == 8) s += (red[4][c][lane] + red[5][c][lane]) + (red[6][c][lane] + red[7][c][lane]);
            out_part[(size_t) item * N + row] = s * wts[item];
        }
    }
}

// ---- Grouped HQ MoE kernels (prefill + bit-exact grouped verify_n / batched HBM2 draft) ----
// Matches k_nemo_hq_up_act / k_nemo_hq_down_w wave schedules and reduction trees exactly -> 0/N verify vs decode diffs!
template <int QT, bool F16_IO, bool ALLOW_SKIP = false>
__global__ void __launch_bounds__(256)
k_nemo_hq_up_grp(const uint8_t * const * __restrict__ exps, const uint8_t * __restrict__ exp_qtype,
                 const NemoExpGrp * __restrict__ grps, const int * __restrict__ d_ngrp,
                 const void * __restrict__ lat_v, void * __restrict__ out_h_v,
                 int K, int N, size_t rg_bytes, float clamp_c, float inv_clamp) {
    if (d_ngrp && (int) blockIdx.y >= *d_ngrp) return;
    const NemoExpGrp * g = grps + blockIdx.y;
    const int eid = g->eid;
    if constexpr (ALLOW_SKIP) {
        if (eid < 0) return;
    }
    if (nemo_exp_qtag_up(exp_qtype[eid]) != (NemoExpQuant) QT) return;
    const uint8_t * exp_p = exps[eid];
    if constexpr (ALLOW_SKIP) {
        if (!exp_p) return;
    }
    __shared__ float xs[NEMO_GRP][768];
    float (* const red)[4][64] = (float (*)[4][64]) xs;
    static_assert(sizeof(float[NEMO_GRP][4][64]) <= sizeof(float[NEMO_GRP][768]), "red fits in xs");
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int cnt = g->cnt;
    for (int c = 0; c < cnt; ++c) {
        if constexpr (F16_IO) {
            const __half * lt = (const __half *) lat_v + (size_t) g->tok[c] * K;
            for (int i = tid; i < K; i += 256) xs[c][i] = __half2float(lt[i]);
        } else {
            const float * lt = (const float *) lat_v + (size_t) g->tok[c] * K;
            for (int i = tid; i < K; i += 256) xs[c][i] = lt[i];
        }
    }
    __syncthreads();

    const uint8_t * rg_p = exp_p + (size_t) blockIdx.x * rg_bytes;
    float acc[NEMO_GRP] = {};
    if constexpr (QT == NEMO_EXP_QT_Q5_K || QT == NEMO_EXP_QT_Q6_K) {
        constexpr size_t SB = (QT == NEMO_EXP_QT_Q5_K) ? NEMO_Q5K_SB_BYTES : NEMO_Q6K_SB_BYTES;
        const int n_sub = (K >> 8) * 8;
#pragma unroll 1
        for (int s = wave; s < n_sub; s += 4) {
            const uint8_t * sbp = rg_p + (size_t) (s >> 3) * SB;
            const int xoff = (s >> 3) * 256 + (s & 7) * 32;
            for (int c = 0; c < cnt; ++c) {
                if constexpr (QT == NEMO_EXP_QT_Q5_K) acc[c] += hq_dot_q5k_sub(sbp, s & 7, lane, &xs[c][xoff]);
                else                                   acc[c] += hq_dot_q6k_sub(sbp, s & 7, lane, &xs[c][xoff]);
            }
        }
    } else {
        const int nsb = K >> 7;
#pragma unroll 1
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t * sbp = rg_p + (size_t) sb * NEMO_Q8_0_SB_BYTES;
            const int xoff = (sb * 4 + wave) * 32;
            for (int c = 0; c < cnt; ++c) acc[c] += hq_dot_q8_blk(sbp, wave, lane, &xs[c][xoff]);
        }
    }
    __syncthreads();
    for (int c = 0; c < cnt; ++c) red[c][wave][lane] = acc[c];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        for (int c = 0; c < cnt; ++c) {
            const float s = (red[c][0][lane] + red[c][1][lane]) + (red[c][2][lane] + red[c][3][lane]);
            const float y = clamp_relu_sqr(s, clamp_c, inv_clamp);
            if constexpr (F16_IO) ((__half *) out_h_v)[(size_t) g->item[c] * N + row] = __float2half(y);
            else                  ((float *) out_h_v)[(size_t) g->item[c] * N + row]  = y;
        }
    }
}

template <int WAVES, int QT, bool F16_IN, bool ALLOW_SKIP = false>
__global__ void __launch_bounds__(WAVES * 64)
k_nemo_hq_down_grp(const uint8_t * const * __restrict__ exps, const uint8_t * __restrict__ exp_qtype,
                   const NemoExpGrp * __restrict__ grps, const int * __restrict__ d_ngrp,
                   const float * __restrict__ wts, const void * __restrict__ h_v,
                   float * __restrict__ out_part, int K, int N, size_t rg_bytes) {
    if (d_ngrp && (int) blockIdx.y >= *d_ngrp) return;
    const NemoExpGrp * g = grps + blockIdx.y;
    const int eid = g->eid;
    if constexpr (ALLOW_SKIP) {
        if (eid < 0) return;
    }
    if (nemo_exp_qtag_dn(exp_qtype[eid]) != (NemoExpQuant) QT) return;
    const uint8_t * exp_p = exps[eid];
    if constexpr (ALLOW_SKIP) {
        if (!exp_p) return;
    }
    // Per-wave 32-float sub-block LDS (32 * 8 * WAVES floats = 8 KiB for WAVES=8, 4 KiB for WAVES=4)
    // and separate reduction buffer (WAVES * 8 * 64 floats = 16 KiB for WAVES=8, 8 KiB for WAVES=4).
    __shared__ float red[WAVES][NEMO_GRP][64];
    float (* const xs)[NEMO_GRP][32] = (float (*)[NEMO_GRP][32]) red;   // alias: wave loads 32 floats per col, then writes red
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int cnt = g->cnt;
    const uint8_t * rg_p = exp_p + (size_t) blockIdx.x * rg_bytes;
    float acc[NEMO_GRP] = {};

    auto load32 = [&](int k0) {
        if (lane < 32) {
            for (int c = 0; c < cnt; ++c) {
                if constexpr (F16_IN) xs[wave][c][lane] = __half2float(((const __half *) h_v)[(size_t) g->item[c] * K + k0 + lane]);
                else                  xs[wave][c][lane] = ((const float *) h_v)[(size_t) g->item[c] * K + k0 + lane];
            }
        }
    };

    if constexpr (QT == NEMO_EXP_QT_Q5_K || QT == NEMO_EXP_QT_Q6_K) {
        constexpr size_t SB = (QT == NEMO_EXP_QT_Q5_K) ? NEMO_Q5K_SB_BYTES : NEMO_Q6K_SB_BYTES;
        const int n_sub = (K >> 8) * 8;
#pragma unroll 1
        for (int s = wave; s < n_sub; s += WAVES) {
            const uint8_t * sbp = rg_p + (size_t) (s >> 3) * SB;
            load32((s >> 3) * 256 + (s & 7) * 32);
            __syncthreads();
            for (int c = 0; c < cnt; ++c) {
                if constexpr (QT == NEMO_EXP_QT_Q5_K) acc[c] += hq_dot_q5k_sub(sbp, s & 7, lane, xs[wave][c]);
                else                                   acc[c] += hq_dot_q6k_sub(sbp, s & 7, lane, xs[wave][c]);
            }
            __syncthreads();
        }
    } else {
        const int nsb = K >> 7;
#pragma unroll 1
        for (int sb = wave; sb < nsb; sb += WAVES) {
            const uint8_t * sbp = rg_p + (size_t) sb * NEMO_Q8_0_SB_BYTES;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                load32((sb * 4 + b) * 32);
                __syncthreads();
                for (int c = 0; c < cnt; ++c) acc[c] += hq_dot_q8_blk(sbp, b, lane, xs[wave][c]);
                __syncthreads();
            }
        }
    }
    for (int c = 0; c < cnt; ++c) red[wave][c][lane] = acc[c];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        for (int c = 0; c < cnt; ++c) {
            const int item = g->item[c];
            float s = (red[0][c][lane] + red[1][c][lane]) + (red[2][c][lane] + red[3][c][lane]);
            if constexpr (WAVES == 8) s += (red[4][c][lane] + red[5][c][lane]) + (red[6][c][lane] + red[7][c][lane]);
            out_part[(size_t) item * N + row] = s * wts[item];
        }
    }
}

// GPU-side lock-free 2-card prefill all-gather for dim-1 sharded ffn_latent_down (G9_NEMO_SHARD_LAT=1):
// local[T][lat_loc] -> full_out[T][L] (0 FP ops -> bit-exact!). Grid = min(T, PF_XCHG_NB), Block = 256.
template <bool F16_IO>
__global__ void __launch_bounds__(256)
k_nemo_lat_down_allgather_xchg_n(const void * __restrict__ local_v, void * __restrict__ full_v,
                                 int lat_loc, int L, int T, int rank, size_t slot_elems,
                                 void * mine, const void * other, int * fm, const int * fo,
                                 uint32_t seq, int * err, unsigned long long lim) {
    const int tid = threadIdx.x, b = blockIdx.x, nb = gridDim.x, sl = (int) (seq & 1u);
    if constexpr (F16_IO) {
        __half * mp_base = (__half *) mine + (size_t) sl * slot_elems;
        for (int t = b; t < T; t += nb) {
            const __half * src = (const __half *) local_v + (size_t) t * lat_loc;
            __half * mp = mp_base + (size_t) t * lat_loc;
            for (int i = tid; i < lat_loc; i += 256) mp[i] = src[i];
        }
    } else {
        float * mp_base = (float *) mine + (size_t) sl * slot_elems;
        for (int t = b; t < T; t += nb) {
            const float * src = (const float *) local_v + (size_t) t * lat_loc;
            float * mp = mp_base + (size_t) t * lat_loc;
            for (int i = tid; i < lat_loc; i += 256) mp[i] = src[i];
        }
    }
    pf_xchg_sync(fm, fo, sl, b, seq, err, lim);
    const int off_me = rank * lat_loc, off_peer = (1 - rank) * lat_loc;
    for (int t = b; t < T; t += nb) {
        if constexpr (F16_IO) {
            const __half * loc = (const __half *) local_v + (size_t) t * lat_loc;
            const __half * op  = (const __half *) other + (size_t) sl * slot_elems + (size_t) t * lat_loc;
            __half * dst = (__half *) full_v + (size_t) t * L;
            for (int i = tid; i < lat_loc; i += 256) {
                dst[off_me + i]   = loc[i];
                dst[off_peer + i] = op[i];
            }
        } else {
            const float * loc = (const float *) local_v + (size_t) t * lat_loc;
            const float * op  = (const float *) other + (size_t) sl * slot_elems + (size_t) t * lat_loc;
            float * dst = (float *) full_v + (size_t) t * L;
            for (int i = tid; i < lat_loc; i += 256) {
                dst[off_me + i]   = loc[i];
                dst[off_peer + i] = op[i];
            }
        }
    }
}

// Legacy host-sync 2-card prefill merge for dim-1 sharded ffn_latent_down (G9_NEMO_PF_DEV_XCHG=0).
template <bool F16_IO>
__global__ void __launch_bounds__(256)
k_nemo_lat_down_merge_2(const void * __restrict__ local_v, const float * __restrict__ peer_f,
                        void * __restrict__ full_v, int lat_loc, int L, int T, int rank) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * lat_loc) return;
    const int t = idx / lat_loc;
    const int i = idx - t * lat_loc;
    const int off_me = rank * lat_loc, off_peer = (1 - rank) * lat_loc;
    if constexpr (F16_IO) {
        __half * dst = (__half *) full_v + (size_t) t * L;
        dst[off_me + i]   = ((const __half *) local_v)[idx];
        dst[off_peer + i] = __float2half(peer_f[idx]);
    } else {
        float * dst = (float *) full_v + (size_t) t * L;
        dst[off_me + i]   = ((const float *) local_v)[idx];
        dst[off_peer + i] = peer_f[idx];
    }
}

// Sum top-10 weighted outputs per token -> fp16 (for CommN allreduce_f16): Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_sum_top10_h_n(const float * __restrict__ part, __half * __restrict__ out_h, int D, int topk) {
    const int t = blockIdx.x;
    const float * pt = part + (size_t) t * topk * D;
    __half * ot = out_h + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += 256) {
        float s = 0.0f;
        for (int k = 0; k < topk; ++k) s += pt[(size_t) k * D + i];
        ot[i] = __float2half(s);
    }
}

// Sum top-10 weighted outputs per token (+ optional CPU cold partial): Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_sum_top10_n(const float * __restrict__ part, float * __restrict__ out, int D, int topk,
                   const float * __restrict__ cpu_add = nullptr) {
    const int t = blockIdx.x;
    const float * pt = part + (size_t) t * topk * D;
    float * ot = out + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += 256) {
        float s = 0.0f;
        for (int k = 0; k < topk; ++k) s += pt[(size_t) k * D + i];
        if (cpu_add) s += cpu_add[(size_t) t * D + i];
        ot[i] = s;
    }
}

// Batched RMSNorm of x[T][D] -> fp16 out_h[T][D]: Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_rmsnorm_h_n(const float * __restrict__ x, const float * __restrict__ other, const float * __restrict__ w,
                   __half * __restrict__ out_h, int D, float eps) {
    __shared__ float sh_lat[768];
    __shared__ float sh[4];
    const int t = blockIdx.x;
    const float * xt = x + (size_t) t * D;
    const float * yt = other ? other + (size_t) t * D : nullptr;
    __half * ot = out_h + (size_t) t * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = yt ? xt[i] + yt[i] : xt[i];
        sh_lat[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum256(ss, sh) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += 256) ot[i] = __float2half(sh_lat[i] * inv * w[i]);
}

// GPU-side lock-free 2-card prefill exchange + RMSNorm for MoE latent (D = moe_latent <= 768, multiple of 128).
// Grid = min(T, PF_XCHG_NB), Block = 256. Zero host sync!
template <bool OUT_F16, bool X16>
__global__ void __launch_bounds__(256)
k_nemo_rmsnorm_xchg_n(const float * __restrict__ x, const float * __restrict__ w, void * __restrict__ out_v,
                      int D, int T, float eps, size_t slot_elems,
                      void * mine, const void * other, int * fm, const int * fo,
                      uint32_t seq, int * err, unsigned long long lim) {
    __shared__ float sh_lat[768];
    __shared__ float sh4[4];
    const int tid = threadIdx.x, b = blockIdx.x, nb = gridDim.x, sl = (int) (seq & 1u);

    // 1. Write all tokens owned by this block to mine[sl] (16-byte vectorized PCIe writes)
    if constexpr (X16) {
        const int d8 = D / 8;
        __half * mp_base = (__half *) mine + (size_t) sl * slot_elems;
        for (int t = b; t < T; t += nb) {
            const float4 * xt = (const float4 *) (x + (size_t) t * D);
            uint4 * mp = (uint4 *) (mp_base + (size_t) t * D);
            for (int j = tid; j < d8; j += 256) mp[j] = pack_f4_u4(xt[2 * j], xt[2 * j + 1]);
        }
    } else {
        const int d4 = D / 4;
        float * mp_base = (float *) mine + (size_t) sl * slot_elems;
        for (int t = b; t < T; t += nb) {
            const float4 * xt = (const float4 *) (x + (size_t) t * D);
            float4 * mp = (float4 *) (mp_base + (size_t) t * D);
            for (int j = tid; j < d4; j += 256) mp[j] = xt[j];
        }
    }

    // 2. Per-block release/acquire sync with peer GPU
    pf_xchg_sync(fm, fo, sl, b, seq, err, lim);

    // 3. Sum local + peer in fp32 (identical bits on both cards) and RMSNorm
    for (int t = b; t < T; t += nb) {
        const float * xt = x + (size_t) t * D;
        float ss = 0.0f;
        for (int i = tid; i < D; i += 256) {
            float v;
            if constexpr (X16) {
                const __half hm = __float2half(xt[i]);
                const __half ho = ((const __half *) other + (size_t) sl * slot_elems)[(size_t) t * D + i];
                v = __half2float(hm) + __half2float(ho);
            } else {
                v = xt[i] + ((const float *) other + (size_t) sl * slot_elems)[(size_t) t * D + i];
            }
            sh_lat[i] = v;
            ss = fmaf(v, v, ss);
        }
        const float inv = rsqrtf(block_sum256(ss, sh4) / (float) D + eps);
        for (int i = tid; i < D; i += 256) {
            const float y = sh_lat[i] * inv * w[i];
            if constexpr (OUT_F16) ((__half *) out_v)[(size_t) t * D + i] = __float2half(y);
            else                   ((float *) out_v)[(size_t) t * D + i]  = y;
        }
        __syncthreads();
    }
}

// Batched RMSNorm of x[T][D] (+ optional other[T][D], the other card's half, mapped host memory: read once) + optional fused q8_1: Grid=T, Block=256
__global__ void __launch_bounds__(256)
k_nemo_rmsnorm_n(const float * __restrict__ x, const float * __restrict__ other, const float * __restrict__ w,
                 float * __restrict__ out, int D, float eps, void * __restrict__ q8_out = nullptr) {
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
    nemo_block_q8_1 * yq = q8_out ? ((nemo_block_q8_1 *) q8_out + (size_t) t * (D / QK8)) : nullptr;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float yi = ot[i] * inv * w[i];
        ot[i] = yi;
        if (yq) nemo_q8_store32(yi, yq, i);
    }
}

// ---- The MTP block (one stream): its input and its residual adds ----

// out[t][2 D] = (enorm(emb[t]), hnorm(h[t])), swap: the other way round. Grid=(2, T), Block=256
__global__ void __launch_bounds__(256)
k_nemo_mtp_in(const float * __restrict__ emb, const float * __restrict__ h, const float * __restrict__ enorm, const float * __restrict__ hnorm,
              float * __restrict__ out, int D, float eps, bool swap) {
    __shared__ float sh[4];
    const bool is_h = blockIdx.x == 1;
    const float * x = (is_h ? h : emb) + (size_t) blockIdx.y * D;
    const float * w = is_h ? hnorm : enorm;
    float * o = out + ((size_t) 2 * blockIdx.y + (is_h != swap ? 1 : 0)) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) { const float v = x[i]; o[i] = v; ss = fmaf(v, v, ss); }
    const float inv = rsqrtf(block_sum256(ss, sh) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += 256) o[i] = o[i] * inv * w[i];
}

// out = x + (upd summed over the cards) + extra, one column, k_nemo_hc_write's exchange. Grid=1, Block=256
__global__ void __launch_bounds__(256)
k_nemo_res_add(const float * x, const float * __restrict__ upd, const float * __restrict__ extra, float * out, int D, int xchg_stride,
               float * __restrict__ mine, const float * __restrict__ other, int * __restrict__ fm, const int * __restrict__ fo,
               int * __restrict__ d_seq, int * __restrict__ err, unsigned long long lim) {
    __shared__ int sh_seq;
    const float * optr = mine ? xchg_col(upd, D, 0, xchg_stride, mine, other, fm, fo, d_seq, err, lim, &sh_seq) : nullptr;
    for (int i = threadIdx.x; i < D; i += 256) {
        float u = upd[i];
        if (optr) u += optr[i];
        if (extra) u += extra[i];
        out[i] = x[i] + u;
    }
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
constexpr int TOP2_PARTS = 64;    // k_nemo_top2's blocks a row
constexpr int MTP_COLS = 16;      // rows of the MTP block's KV cache a launch (mtp_ingest)
// verify_n's staging slots: at most so many, so many bytes, and a part of the room for experts (an expert is 1.6 MiB a card on two cards)
constexpr int STAGE_SLOTS = 16, STAGE_PARTS = 16;   // PARTS: k_nemo_stage_cold's blocks a slot
constexpr size_t STAGE_BYTES = (size_t) 32 << 20;
constexpr size_t STAGE_ROOM_DIV = 8;

// The low-bit KV cache's fp16 window: the first tokens and the latest ones. The query at position p reads the ring's rows of p - 63 .. p,
// and a store at position s replaces the row of s - 96: rows up to p + 32 may be there already (a chunk's later tokens, rejected
// drafts). So a prefill chunk is stored and attended to NEMO_KV_AHEAD tokens at a time, and no pass or draft runs further ahead.
constexpr int NEMO_KV_SINK = 8, NEMO_KV_RECENT = 64, NEMO_KV_RING = 96;
constexpr int NEMO_KV_AHEAD = NEMO_KV_RING - NEMO_KV_RECENT;
static_assert(NEMO_KV_AHEAD >= NEMO_SPEC_COLS && NEMO_KV_AHEAD >= MTP_COLS, "the fp16 ring is too short for a rollback");

static const char * kv_name(KvQuantType t) { return t == KvQuantType::F16 ? "f16" : t == KvQuantType::Q8_0 ? "q8_0" : "rotor4"; }

// G9_KV, else the option
static KvQuantType kv_type_env(KvQuantType opt) {
    const char * e = getenv("G9_KV");
    if (!e || !*e) return opt;
    for (KvQuantType t : {KvQuantType::F16, KvQuantType::Q8_0, KvQuantType::ROTOR4}) if (!strcmp(e, kv_name(t))) return t;
    throw std::runtime_error(std::string("nemochonk: G9_KV=") + e + ": want f16, q8_0 or rotor4");
}

// Drop-in DevBuf wrapper supporting either an owned hipMalloc allocation or a non-owning alias into pf_phase_arena (G9_NEMO_PF_SLIM=1).
struct NemoScratchBuf {
    void * p = nullptr;
    size_t n = 0;
    bool owned = true;
    NemoScratchBuf() = default;
    ~NemoScratchBuf() { release(); }
    NemoScratchBuf(const NemoScratchBuf &) = delete;
    NemoScratchBuf & operator=(const NemoScratchBuf &) = delete;
    void alloc(size_t bytes) {
        release();
        owned = true;
        if (bytes) { hipError_t e = hipMalloc(&p, bytes); if (e == hipErrorOutOfMemory) out_of_vram(bytes); G9_CK(e); }
        n = bytes;
    }
    void alias(uint8_t * base, size_t off, size_t bytes) {
        release();
        owned = false;
        p = bytes ? (void *) (base + off) : nullptr;
        n = bytes;
    }
    void release() { if (p && owned) (void) hipFree(p); p = nullptr; n = 0; owned = true; }
    template <class T> T * as() const { return (T *) p; }
};

// ---- Per-card state ----
struct NemoCard {
    int dev = 0;
    int rank = 0;
    int n_cards = 1;
    int v_loc = 0, v_off = 0;
    // this card's part; on 1 / 2 / 4 / 8 cards:
    int ff_loc = 0;          // routed & shared expert local hidden dim: 4096 / 2048 / 1024 / 512
    int gdp_h_loc = 0;       // 24 / 12 / 6 / 3
    int gdp_h_off = 0;       // rank * gdp_h_loc
    int gdp_inner_loc = 0;   // 1536 / 768 / 384 / 192
    int conv_dim_loc = 0;    // 16896 / 8448 / 4224 / 2112
    int attn_h_loc = 0;      // 16 / 8 / 4 / 2
    hipStream_t st = nullptr;
    Weights W;
    std::unique_ptr<Gemm> gemm;

    // HIP Decode Graphs & gfx900 fast Q8_0 matvec scratch
    DGraphs graphs;
    DevBuf d_pos;
    DevBuf d_xchg_seq;
    int * m9_step = nullptr;
    std::map<uint64_t, int> mv9_launches;   // of a captured step, by its key

    // The all-reduces (null: none, the kernels' fused exchange or one card). Every rank makes the same ones in the same order, so they
    // count alike: comm_seq is the last one's number. A captured step's are numbered from 1, and *d_comm_seq is the count before it
    CommN * comm = nullptr;
    uint32_t comm_seq = 0;
    bool comm_rel = false;                  // a step is being captured
    DevBuf d_comm_seq;
    std::map<uint64_t, uint32_t> comm_calls;   // of a captured step, by its key

    // x[0, n) += the other cards' x. Without comm nothing: the kernel that reads x does it
    void sum(float * x, int n) {
        if (!comm) return;
        ++comm_seq;
        comm->allreduce_f32(rank, st, x, n, comm_seq, comm_rel ? d_comm_seq.as<int>() : nullptr);
    }
    void sum_h(const __half * x_in, float * x_out, int n) {
        if (!comm) return;
        ++comm_seq;
        comm->allreduce_f16(rank, st, x_in, x_out, n, comm_seq, comm_rel ? d_comm_seq.as<int>() : nullptr);
    }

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
        const uint16_t * ffn_gate_inp_bf16 = nullptr;   // compact BF16 router (G9_NEMO_ROUTER_BF16=1)
        const DevMat * ffn_up_sh = nullptr, * ffn_down_sh = nullptr;
        const float * exp_probs_b = nullptr;
    };
    std::vector<LayerRef> L;
    const float * hc_head_read = nullptr, * output_norm = nullptr;
    const DevMat * output_w = nullptr;
    DevBuf conv_w_sliced;    // [n_gdp][conv_dim_loc * 4] contiguous sliced conv1d weights (when n_cards > 1)
    DevBuf router_bf16_buf;  // contiguous compact BF16 routers (trunk + MTP, G9_NEMO_ROUTER_BF16=1)
    bool shard_lat_down = false, shard_lat_up = false;
    int lat_loc = 0, d_loc = 0;   // moe_latent / n_cards, n_embd / n_cards when sharded

    // Recurrent & KV/Indexer state
    DevBuf conv_state;
    DevBuf ssm_state;
    DevBuf k_cache;
    DevBuf v_cache;
    DevBuf ik_cache;
    // Device-accessible base pointers for KV and indexer caches (either HBM2 DevBuf above or shared mapped pinned host RAM)
    uint8_t * k_cache_d = nullptr;
    uint8_t * v_cache_d = nullptr;
    uint8_t * ik_cache_d = nullptr;
    uint8_t * mt_kc_d = nullptr;
    uint8_t * mt_vc_d = nullptr;
    uint8_t * mt_ikc_d = nullptr;
    size_t kv_layer_bytes = 0;                   // n_ctx * kv_rotor_row_bytes(kv_type, head_dim)
    size_t ik_row_bytes = 0;                     // 256 (f16) or 136 (G9_NEMO_IK_Q8=1)
    size_t ik_layer_bytes = 0;                   // n_ctx * ik_row_bytes
    bool ik_q8 = false;                          // G9_NEMO_IK_Q8=1
    __half * k_layer_f16(size_t a) const { return (__half *) (k_cache_d + a * kv_layer_bytes); }
    __half * v_layer_f16(size_t a) const { return (__half *) (v_cache_d + a * kv_layer_bytes); }
    void * ik_layer_ptr(size_t a) const { return (void *) (ik_cache_d + a * ik_layer_bytes); }
    __half * mt_k_f16() const { return (__half *) mt_kc_d; }
    __half * mt_v_f16() const { return (__half *) mt_vc_d; }
    void * mt_ik_ptr() const { return (void *) mt_ikc_d; }
    // Low-bit KV: k_cache, v_cache (mt_kc, mt_vc) hold its rows; the fp16 windows of all layers, and each layer's view: the trunk's by
    // LayerRef::sub_idx, then the MTP block's. Empty: fp16 rows
    DevBuf k_win, v_win, kv_part;
    std::vector<KvRotorCache> kvr;
    int kv_nch = 0;                              // chunks a scan is split into: one number for every path, the sums' order depends on it

    // Scratch buffers
    DevBuf streams;
    DevBuf cur, shortcut, tmp_embd;
    DevBuf q8_buf;
    DevBuf q8_sc;                                // [VX * q8_bytes(D)] pre-quantized shortcut q8_1 (eliminates MoE quantize_q8_1)
    DevBuf qkv, mixed, gdp_gate, gdp_alpha, gdp_beta, gdp_out;
    DevBuf attn_q, attn_k, attn_v, attn_out;
    DevBuf idx_ik, idx_qn, idx_iq, idx_iw, idx_scores, idx_topk;
    DevBuf dense_h;
    DevBuf router_logits, exp_ids, exp_wts;
    DevBuf lat_in, moe_h, moe_part, lat_norm, sh_h, sh_out, lat_up_out;
    DevBuf logits;
    DevBuf argmax_v, argmax_i;

    // Batched prefill scratch (sized for o_.n_ubatch tokens; phase-exclusive buffers alias pf_phase_arena when G9_NEMO_PF_SLIM=1)
    DevBuf pf_phase_arena;
    size_t pf_phase_unaliased_bytes = 0;
    NemoScratchBuf pf_emb, pf_streams, pf_cur, pf_shortcut, pf_tmp;
    NemoScratchBuf pf_q, pf_k, pf_v, pf_mixed, pf_gate, pf_alpha, pf_beta, pf_gdp_out;
    NemoScratchBuf pf_aq, pf_ak, pf_av, pf_aout;
    NemoScratchBuf pf_ik, pf_qn, pf_iq, pf_iw, pf_topk_all;
    NemoScratchBuf pf_dense_h, pf_rlogits, pf_ids, pf_wts, pf_grps, pf_ngrp, pf_exp_cnt;
    NemoScratchBuf pf_lat_in, pf_moe_h, pf_moe_part, pf_lat_sum, pf_lat_norm, pf_sh_h, pf_sh_out, pf_lat_up;
    // End-to-end FP16 prefill scratch (G9_NEMO_PF_F16 / G9_NEMO_PF_X16)
    NemoScratchBuf pf_cur_h, pf_sc_h, pf_out_h, pf_ab_h, pf_gdp_out_h, pf_aout_h, pf_tmp_h;
    NemoScratchBuf pf_rlogits_h, pf_lat_in_h, pf_lat_sum_h, pf_lat_norm_h, pf_sh_out_h, pf_lat_up_h;
    void * d_pf_mine = nullptr;                  // [PF_SLOTS][n_ubatch * n_embd], this card's mapped mailbox
    const float * d_pf_other = nullptr;          // [PF_SLOTS][n_ubatch * n_embd], the other card's halves
    int * d_pf_fm = nullptr, * d_pf_fo = nullptr;// [2][PF_XCHG_NB * 16], mapped flags for GPU-side lock-free prefill exchange
    DevBuf pf_scores;                            // [pf_score_rows][n_ctx] indexer scores
    int pf_score_rows = 0;
    std::vector<DevMat> head_part;               // output_w in pieces of HEAD_ROWS rows (all_logits)
    DevBuf pf_logits;                            // [n_ubatch][HEAD_ROWS], allocated by the first all_logits call
    hipEvent_t ev_ids = nullptr;                 // card 0: the routed expert ids of a prefill layer are on the host

    // verify_n: activations as q8_1 (mtp_ingest's too), logits [vmax][v_loc], and what commit_verify needs (NemoRewind)
    DevBuf v_q8, v_logits, v_hist, v_alpha, v_beta, v_bak_conv, v_bak_ssm, v_ref;
    NemoTop2 * d_top = nullptr;                  // mapped: [vmax + 1][TOP2_PARTS], the last row an MTP draft's

    // The MTP block (blk.<n_layer>, one stream)
    Weights MW;
    LayerRef M;
    const DevMat * eh_proj = nullptr;
    const float * enorm = nullptr, * hnorm = nullptr, * head_norm = nullptr;
    DevBuf mt_kc, mt_vc, mt_ikc;                 // its KV and indexer cache
    DevBuf mt_h;                                 // [cap][n_embd] trunk states of the rows that are not in the cache yet
    DevBuf mt_hin, mt_eh, mt_x, mt_logits;       // a draft's state in (and out: the next one's), the projection's input, x, logits
    const float * d_mt_emb = nullptr;            // mapped: [cap + 1][n_embd], the last row a draft's

    // MXFP4 Bundled HBM2 + Mapped Non-Coherent GTT ExpCache (+ optional Zone-0 Pinned HQ Hot-Expert Tier)
    size_t up_bytes = 0, dn_bytes = 0, slab_bytes = 0;
    size_t up_rg_bytes = 0, dn_rg_bytes = 0;
    int up_nsb = 0, dn_nsb = 0;
    std::vector<size_t> hbm_off, gtt_off;        // [n_moe] slots of the layers before (a layer's numbers: ExpState)
    std::vector<size_t> hq_off_bytes, mx4_off_bytes;   // [n_moe] contiguous hbm_pool byte offsets (Zone 0 HQ, Zone 1 MXFP4)
    bool hq_tier_on = false;
    DevBuf d_exp_qtype;                          // [n_moe * n_expert] uint8_t tag: (dn_qt << 4) | up_qt (only allocated when hq_tier_on)
    std::vector<NemoExpQuant> hq_up_qt, hq_dn_qt;      // [n_moe] overlay quant types per layer
    std::vector<size_t> hq_up_bytes, hq_dn_bytes, hq_slab_bytes, hq_up_rg_bytes, hq_dn_rg_bytes;
    uint8_t * hbm_pool = nullptr;
    uint8_t * gtt_host = nullptr;
    uint8_t * gtt_dev = nullptr;
    // Optional cold store in ordinary RAM. Each rank reuses one layer of
    // device slots. The static pointer tables never contain host addresses.
    std::unique_ptr<uint8_t[]> cold_store;
    DevBuf cold_device;
    std::vector<int> cold_slot;
    int cold_width = 0;
    static constexpr int batch = 16;
    uint8_t * transfer = nullptr;
    int * routed = nullptr;

    void stage_selected(int m, const int * ids, int count) {
        if (!cold_store || !has_cold[m]) return;
        // Validate the entire route before queuing any copies.
        for (int i = 0; i < count; ++i) {
            if (ids[i] < 0) continue;
            if (ids[i] >= cold_width) throw std::runtime_error("Nemo: invalid expert id");
        }
        uint8_t seen[512] = {};   // checked by the constructor
        int pending = 0;
        for (int i = 0; i < count; ++i) {
            const int e = ids[i];
            if (e < 0 || seen[e]) continue;
            seen[e] = 1;
            const int slot = cold_slot[(size_t) m * cold_width + e];
            if (slot < 0) continue;
            if (pending == batch) {
                G9_CK(hipStreamSynchronize(st));
                pending = 0;
            }
            uint8_t * src = transfer + (size_t) pending++ * slab_bytes;
            std::memcpy(src, gtt_slot_host(m, slot), slab_bytes);
            G9_CK(hipMemcpyAsync(gtt_slot_dev(m, slot), src, slab_bytes, hipMemcpyHostToDevice, st));
        }
        // Keep the transfer buffer valid until DMA has consumed it.
        if (pending) G9_CK(hipStreamSynchronize(st));
    }

    DevBuf d_up_ptrs;
    DevBuf d_dn_ptrs;
    DevBuf d_hits;
    DevBuf d_last_ids;                           // rank 0 (G9_EXP_LOOKAHEAD=1): [n_moe][ku] latest routed expert ids
    bool topk_radix = true;                      // G9_NEMO_TOPK_RADIX

    // verify_n's staging slots for GTT experts that several columns picked (k_nemo_stage_cold); none: 0 slots
    int stage_slots = 0;
    size_t hbm_bytes = 0;                        // of hbm_pool (permanent resident + oracle prefetch slots)
    size_t hbm_res_bytes = 0;                    // permanent resident HBM2 expert bytes (X.n_hot * slab_bytes)
    int oracle_cap = 0;                          // dedicated HBM2 oracle prefetch slots at tail of hbm_pool
    size_t oracle_bytes = 0;                     // oracle_cap * slab_bytes
    std::vector<hipEvent_t> oracle_ev;           // [oracle_cap] per-slot DMA completion events on copy_st
    hipEvent_t oracle_done_ev = nullptr;         // recorded on st after unbinding oracle pointers
    int * d_oracle_ids = nullptr;                // rank 0: mapped device alias of h_oracle_ids_ ([n_trunk][ku])
    std::vector<uint8_t> has_cold;               // [n_moe] the layer has experts in GTT (swaps keep their number)
    DevBuf stage_pool;                           // [stage_slots][slab_bytes]
    DevBuf stage_up, stage_dn, stage_ids;        // [vmax * n_expert_used]: an item's pointers, and its own number
    DevBuf pf_stage_up, pf_stage_dn;             // [n_expert]: prefill / grouped-verify device-staged expert pointer tables
    DevBuf stage_cnt;                            // [4] k_nemo_stage_cold's cnt (staged, saved, overflow, oracle_hits)
    DevBuf ver_grp_cnt;                          // rank 0: [2] grouped verify_n counters (active_items, total_groups)

    // Async DMA swap stream (G9_EXP_ASYNC=1): overlaps PCIe D2H/H2D expert swaps with decode/verify
    hipStream_t copy_st = nullptr;
    hipEvent_t copy_ev = nullptr, comp_ev = nullptr;
    DevBuf swap_stage;                           // [swap_stage_cap][slab_bytes] HBM2 staging for H2D swaps
    int swap_stage_cap = 0;

    // Mapped cross-card (null without the fused exchange) & pinned embedding device aliases
    float * d_xchg_mine = nullptr, * d_xchg_other = nullptr;
    int * d_flag_mine = nullptr, * d_flag_other = nullptr, * d_xchg_err = nullptr;
    const float * d_emb_pin = nullptr;
    unsigned long long wait_lim = 0;

    ~NemoCard() {
        ScopedDev sd(dev);
        graphs.invalidate();
        gemm.reset();
        if (copy_st) (void) hipStreamSynchronize(copy_st);
        for (hipEvent_t ev : oracle_ev) if (ev) (void) hipEventDestroy(ev);
        oracle_ev.clear();
        if (oracle_done_ev) (void) hipEventDestroy(oracle_done_ev);
        if (copy_ev) (void) hipEventDestroy(copy_ev);
        if (comp_ev) (void) hipEventDestroy(comp_ev);
        if (copy_st) (void) hipStreamDestroy(copy_st);
        if (ev_ids) (void) hipEventDestroy(ev_ids);
        if (st) (void) hipStreamDestroy(st);
        if (hbm_pool) (void) hipFree(hbm_pool);
        // Separate the large expert pool unmap from the scratch and
        // weight arenas. Keep the staged path on its owning device.
        if (cold_store && hbm_pool) std::this_thread::sleep_for(std::chrono::milliseconds(250));
        if (transfer) (void) hipHostFree(transfer);
        if (gtt_host && !cold_store) (void) hipHostFree(gtt_host);
    }

    uint8_t * hbm_slot_ptr(int m, int slot) const {
        return hbm_pool + mx4_off_bytes[m] + (size_t) slot * slab_bytes;
    }
    uint8_t * hq_slot_ptr(int m, int slot) const {
        return hbm_pool + hq_off_bytes[m] + (size_t) slot * hq_slab_bytes[m];
    }
    uint8_t * oracle_slot_ptr(int slot) const {
        return hbm_pool + hbm_res_bytes + (size_t) slot * slab_bytes;
    }
    uint8_t * gtt_slot_host(int m, int slot) const {
        return gtt_host + (gtt_off[m] + slot) * slab_bytes;
    }
    uint8_t * gtt_slot_dev(int m, int slot) const {
        return gtt_dev + ((cold_store ? 0 : gtt_off[m]) + slot) * slab_bytes;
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

// Low-bit KV: stores the rows k, v [T][256] and runs the attention of the queries q [T][heads][256] (rotated in place) over them.
// Token t is at position d_pos[t], or pos0 + t without d_pos. The first n_plain tokens read all their keys, a later one the
// idx_topk keys idx[t]. Whatever T is, a token gets one scan split into kv_nch chunks, so its bits are decode()'s.
static void rec_kv_rotor(NemoCard & C, const NemoChonkConfig & c, const KvRotorCache & kr, const float * k, const float * v, float * q,
                         const int * idx, int n_plain, int T, int pos0, const int * d_pos, float * out) {
    const int H = C.attn_h_loc, hd = c.head_dim;
    const size_t hq = (size_t) H * hd;
    const float scale = 1.0f / sqrtf((float) hd);
    kv_rotor_rotate_q(C.st, kr, q, q, T * H);
    for (int t0 = 0; t0 < T; t0 += NEMO_KV_AHEAD) {
        const int n = std::min(NEMO_KV_AHEAD, T - t0);
        kv_rotor_store_f32(C.st, kr, k + (size_t) t0 * hd, v + (size_t) t0 * hd, n, pos0 + t0, d_pos ? d_pos + t0 : nullptr);
        for (int t = t0; t < t0 + n; ++t)
            kv_rotor_attn_decode(C.st, kr, q + t * hq, H, scale, pos0 + t, d_pos ? d_pos + t : nullptr,
                                 t < n_plain ? nullptr : idx + (size_t) t * c.idx_topk, c.idx_topk, C.kv_nch, C.kv_part.as<float>(), out + t * hq);
    }
}

// Sparse-MQA of one column, C.cur -> this card's part of C.tmp_embd. variant 1: more than top-K keys, so the indexer picks them.
// kr: the layer's low-bit cache, or null: fp16 rows kc, vc. ikc: __half* (f16) or NemoIkQ8Row* (C.ik_q8). cur_q8_ready: C.q8_buf holds q8_1(cur).
static void rec_mqa(NemoCard & C, const NemoChonkConfig & c, const NemoCard::LayerRef & lr, __half * kc, __half * vc, void * ikc,
                    const KvRotorCache * kr, int variant, bool cur_q8_ready = false) {
    hipStream_t st = C.st;
    const int D = c.n_embd;
    const int * d_pos = C.d_pos.as<int>();
    const float mqa_scale = 1.0f / sqrtf((float) c.head_dim);
    const float idx_scale = 1.0f / sqrtf((float) (c.idx_heads * c.idx_dim));

    // 4-matrix fused mv9 on `cur`!
    if (!cur_q8_ready) quantize_q8_1(C.cur.as<float>(), C.q8_buf.p, D, 1, st);
    const DevMat * am[4] = {lr.wq, lr.wk, lr.wv, lr.idx_k};
    float * ao[4] = {C.attn_q.as<float>(), C.attn_k.as<float>(), C.attn_v.as<float>(), C.idx_ik.as<float>()};
    const int64_t as[4] = {C.attn_h_loc * c.head_dim, c.head_dim, c.head_dim, c.idx_dim};
    nemo_mv_q8_multi(C, am, ao, as, 4, C.q8_buf.p, D / QK8, 1, false);

    if (!kr) k_nemo_store_kv_f16<<<1, 256, 0, st>>>(C.attn_k.as<float>(), C.attn_v.as<float>(), kc, vc, d_pos, c.head_dim);
    if (C.ik_q8) {
        k_nemo_layernorm_ik_q8<<<1, 128, 0, st>>>(C.idx_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b,
                                                  (NemoIkQ8Row *) ikc, d_pos, c.eps_ln);
    } else {
        k_nemo_layernorm<<<1, 256, 0, st>>>(C.idx_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b,
                                             nullptr, (__half *) ikc, d_pos, c.idx_dim, c.eps_ln);
    }

    if (variant == 0) {
        if (!kr) k_nemo_mqa<<<C.attn_h_loc, 256, 0, st>>>(C.attn_q.as<float>(), kc, vc, nullptr, d_pos, 0, mqa_scale, C.attn_out.as<float>());
    } else {
        k_nemo_layernorm<<<1, 256, 0, st>>>(C.cur.as<float>(), lr.idx_q_norm, lr.idx_q_norm_b,
                                             C.idx_qn.as<float>(), nullptr, nullptr, D, c.eps_ln);
        quantize_q8_1(C.idx_qn.as<float>(), C.q8_buf.p, D, 1, st);
        nemo_mv_q8_one(C, *lr.idx_q_b, C.q8_buf.p, D / QK8, C.idx_iq.as<float>(), c.idx_heads * c.idx_dim, 1);
        k_nemo_idx_proj<<<c.idx_heads, 256, 0, st>>>(lr.idx_proj, C.cur.as<float>(), C.idx_iw.as<float>(), D, idx_scale);
        if (C.ik_q8) {
            k_nemo_idx_score_q8<<<256, 256, 0, st>>>(C.idx_iq.as<float>(), C.idx_iw.as<float>(), (const NemoIkQ8Row *) ikc, C.idx_scores.as<float>(), d_pos);
        } else {
            k_nemo_idx_score<<<256, 256, 0, st>>>(C.idx_iq.as<float>(), C.idx_iw.as<float>(), (const __half *) ikc, C.idx_scores.as<float>(), d_pos);
        }
        launch_idx_topk(st, C.topk_radix, C.idx_scores.as<float>(), d_pos, c.idx_topk, C.idx_topk.as<int>());
        if (!kr) k_nemo_mqa<<<C.attn_h_loc, 256, 0, st>>>(C.attn_q.as<float>(), kc, vc, C.idx_topk.as<int>(), d_pos, c.idx_topk, mqa_scale, C.attn_out.as<float>());
    }
    if (kr)
        rec_kv_rotor(C, c, *kr, C.attn_k.as<float>(), C.attn_v.as<float>(), C.attn_q.as<float>(), C.idx_topk.as<int>(), variant == 0 ? 1 : 0,
                     1, 0, d_pos, C.attn_out.as<float>());
    const int ao_k = C.attn_h_loc * c.head_dim;
    quantize_q8_1(C.attn_out.as<float>(), C.q8_buf.p, ao_k, 1, st);
    nemo_mv_q8_one(C, *lr.wo, C.q8_buf.p, ao_k / QK8, C.tmp_embd.as<float>(), D, 1);
}

// Latent-shortcut MoE of T columns at in / out [T][..]: router and routed experts on sc, shared expert on cur (both n_embd wide). The
// routed part (summed over the cards) goes to lat_up, this card's part of the shared one to sh_out. Decode's sums whatever T is: the
// experts are read once a (token, slot), not once a group of tokens (k_nemo_mxfp4_down_grp adds up in another order)
struct MoeBufs {
    void * q8;
    void * q8_sc;       // pre-quantized q8_1 of `sc` (optional; skips quantize_q8_1(sc))
    bool cur_q8_ready;  // true if `q8` already holds q8_1 of `cur`
    float * sc, * cur, * rlogits;
    int * ids;
    float * wts, * lat_in, * h, * part, * lat_norm, * lat_up, * sh_h, * sh_out;
};
// Router dispatch: compact BF16 zero-spill kernel when G9_NEMO_ROUTER_BF16 packed this layer, else FP32 mv_f32.
static void nemo_launch_router(NemoCard & C, const NemoCard::LayerRef & lr, const float * sc, float * rlogits, int D, int n_expert, int T) {
    if (lr.ffn_gate_inp_bf16) {
        k_nemo_router_bf16<<<dim3((n_expert + 3) / 4, T), 256, 0, C.st>>>(lr.ffn_gate_inp_bf16, sc, rlogits, D, n_expert);
    } else {
        mv_f32(*lr.ffn_gate_inp, 0, sc, D, rlogits, n_expert, T, C.st);
    }
}

// Latent Down dispatch: replicated or dim-1 sharded (bit-exact all-gather into lat_in using dead lat_tmp).
static void nemo_launch_lat_down(NemoCard & C, const NemoChonkConfig & c, const NemoCard::LayerRef & lr,
                                 const void * q8_sc_p, float * lat_tmp, float * lat_in, int T) {
    const int D = c.n_embd, L = c.moe_latent;
    if (!C.shard_lat_down) {
        nemo_mv_q8_one(C, *lr.ffn_lat_down, q8_sc_p, D / QK8, lat_in, L, T);
        return;
    }
    hipStream_t st = C.st;
    nemo_mv_q8_one(C, *lr.ffn_lat_down, q8_sc_p, D / QK8, lat_tmp, C.lat_loc, T);
    if (C.comm) {
        k_nemo_lat_down_scatter_zero<false><<<T, 256, 0, st>>>(lat_tmp, lat_in, C.lat_loc, L, C.rank);
        C.sum(lat_in, T * L);
    } else {
        k_nemo_lat_down_allgather<<<T, 256, 0, st>>>(
            lat_tmp, lat_in, C.lat_loc, L, C.rank, D,
            C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other,
            C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim);
    }
}

// Latent Up dispatch: replicated (writes full lat_up[T][D]) or dim-1 sharded (folds rank's slice directly into sh_out -> 0 extra exchanges!).
static void nemo_launch_lat_up(NemoCard & C, const NemoChonkConfig & c, const NemoCard::LayerRef & lr,
                               const void * q8, float * lat_up, float * sh_out, int T) {
    const int D = c.n_embd, L = c.moe_latent;
    if (!C.shard_lat_up) {
        nemo_mv_q8_one(C, *lr.ffn_lat_up, q8, L / QK8, lat_up, D, T);
        return;
    }
    nemo_mv_q8_one(C, *lr.ffn_lat_up, q8, L / QK8, lat_up, C.d_loc, T);
    k_nemo_add_lat_up_slice<false><<<(T * C.d_loc + 255) / 256, 256, 0, C.st>>>(sh_out, lat_up, D, C.d_loc, C.rank, T);
}

// HQ expert kernel dispatchers (no-op when layer has no HQ overlay)
template <bool ALLOW_SKIP>
static void nemo_launch_hq_up_act(const NemoCard & C, int m, const uint8_t * const * up_tbl, const int * ids,
                                  const float * lat_in, float * out_h, int K, int N, int ku, int T,
                                  float clamp_c, float inv_clamp, hipStream_t st) {
    if (!C.hq_tier_on || C.hq_up_qt[m] == NEMO_EXP_QT_MXFP4) return;
    const uint8_t * qt_m = C.d_exp_qtype.as<const uint8_t>() + (size_t) m * (C.d_exp_qtype.n / C.hq_up_qt.size());
    const dim3 gr(N / 64, ku, T);
    switch (C.hq_up_qt[m]) {
        case NEMO_EXP_QT_Q5_K: k_nemo_hq_up_act<NEMO_EXP_QT_Q5_K, ALLOW_SKIP><<<gr, 256, 0, st>>>(up_tbl, qt_m, ids, lat_in, out_h, K, N, C.hq_up_rg_bytes[m], clamp_c, inv_clamp); break;
        case NEMO_EXP_QT_Q6_K: k_nemo_hq_up_act<NEMO_EXP_QT_Q6_K, ALLOW_SKIP><<<gr, 256, 0, st>>>(up_tbl, qt_m, ids, lat_in, out_h, K, N, C.hq_up_rg_bytes[m], clamp_c, inv_clamp); break;
        case NEMO_EXP_QT_Q8_0: k_nemo_hq_up_act<NEMO_EXP_QT_Q8_0, ALLOW_SKIP><<<gr, 256, 0, st>>>(up_tbl, qt_m, ids, lat_in, out_h, K, N, C.hq_up_rg_bytes[m], clamp_c, inv_clamp); break;
        default: break;
    }
}

template <bool ALLOW_SKIP>
static void nemo_launch_hq_down_w(const NemoCard & C, int m, const uint8_t * const * dn_tbl, const int * ids,
                                  const float * wts, const float * h, float * out_part, int K, int N, int nz, hipStream_t st) {
    if (!C.hq_tier_on || C.hq_dn_qt[m] == NEMO_EXP_QT_MXFP4) return;
    const uint8_t * qt_m = C.d_exp_qtype.as<const uint8_t>() + (size_t) m * (C.d_exp_qtype.n / C.hq_dn_qt.size());
    const dim3 gr(N / 64, nz);
    const bool w8 = (K >= 1024);
    switch (C.hq_dn_qt[m]) {
        case NEMO_EXP_QT_Q5_K:
            if (w8) k_nemo_hq_down_w<8, NEMO_EXP_QT_Q5_K, ALLOW_SKIP><<<gr, 512, 0, st>>>(dn_tbl, qt_m, ids, wts, h, out_part, K, N, C.hq_dn_rg_bytes[m]);
            else    k_nemo_hq_down_w<4, NEMO_EXP_QT_Q5_K, ALLOW_SKIP><<<gr, 256, 0, st>>>(dn_tbl, qt_m, ids, wts, h, out_part, K, N, C.hq_dn_rg_bytes[m]);
            break;
        case NEMO_EXP_QT_Q6_K:
            if (w8) k_nemo_hq_down_w<8, NEMO_EXP_QT_Q6_K, ALLOW_SKIP><<<gr, 512, 0, st>>>(dn_tbl, qt_m, ids, wts, h, out_part, K, N, C.hq_dn_rg_bytes[m]);
            else    k_nemo_hq_down_w<4, NEMO_EXP_QT_Q6_K, ALLOW_SKIP><<<gr, 256, 0, st>>>(dn_tbl, qt_m, ids, wts, h, out_part, K, N, C.hq_dn_rg_bytes[m]);
            break;
        case NEMO_EXP_QT_Q8_0:
            if (w8) k_nemo_hq_down_w<8, NEMO_EXP_QT_Q8_0, ALLOW_SKIP><<<gr, 512, 0, st>>>(dn_tbl, qt_m, ids, wts, h, out_part, K, N, C.hq_dn_rg_bytes[m]);
            else    k_nemo_hq_down_w<4, NEMO_EXP_QT_Q8_0, ALLOW_SKIP><<<gr, 256, 0, st>>>(dn_tbl, qt_m, ids, wts, h, out_part, K, N, C.hq_dn_rg_bytes[m]);
            break;
        default: break;
    }
}

template <bool F16_IO, bool ALLOW_SKIP>
static void nemo_launch_hq_up_grp(const NemoCard & C, int m, const uint8_t * const * up_tbl, const NemoExpGrp * grps,
                                  const int * d_ngrp, int max_grps, const void * lat_v, void * out_h_v,
                                  int K, int N, float clamp_c, float inv_clamp, hipStream_t st) {
    if (!C.hq_tier_on || C.hq_up_qt[m] == NEMO_EXP_QT_MXFP4) return;
    const uint8_t * qt_m = C.d_exp_qtype.as<const uint8_t>() + (size_t) m * (C.d_exp_qtype.n / C.hq_up_qt.size());
    const dim3 gr(N / 64, max_grps);
    switch (C.hq_up_qt[m]) {
        case NEMO_EXP_QT_Q5_K: k_nemo_hq_up_grp<NEMO_EXP_QT_Q5_K, F16_IO, ALLOW_SKIP><<<gr, 256, 0, st>>>(up_tbl, qt_m, grps, d_ngrp, lat_v, out_h_v, K, N, C.hq_up_rg_bytes[m], clamp_c, inv_clamp); break;
        case NEMO_EXP_QT_Q6_K: k_nemo_hq_up_grp<NEMO_EXP_QT_Q6_K, F16_IO, ALLOW_SKIP><<<gr, 256, 0, st>>>(up_tbl, qt_m, grps, d_ngrp, lat_v, out_h_v, K, N, C.hq_up_rg_bytes[m], clamp_c, inv_clamp); break;
        case NEMO_EXP_QT_Q8_0: k_nemo_hq_up_grp<NEMO_EXP_QT_Q8_0, F16_IO, ALLOW_SKIP><<<gr, 256, 0, st>>>(up_tbl, qt_m, grps, d_ngrp, lat_v, out_h_v, K, N, C.hq_up_rg_bytes[m], clamp_c, inv_clamp); break;
        default: break;
    }
}

template <bool F16_IN, bool ALLOW_SKIP>
static void nemo_launch_hq_down_grp(const NemoCard & C, int m, const uint8_t * const * dn_tbl, const NemoExpGrp * grps,
                                    const int * d_ngrp, int max_grps, const float * wts, const void * h_v,
                                    float * out_part, int K, int N, hipStream_t st) {
    if (!C.hq_tier_on || C.hq_dn_qt[m] == NEMO_EXP_QT_MXFP4) return;
    const uint8_t * qt_m = C.d_exp_qtype.as<const uint8_t>() + (size_t) m * (C.d_exp_qtype.n / C.hq_dn_qt.size());
    const dim3 gr(N / 64, max_grps);
    const bool w8 = (K >= 1024);
    switch (C.hq_dn_qt[m]) {
        case NEMO_EXP_QT_Q5_K:
            if (w8) k_nemo_hq_down_grp<8, NEMO_EXP_QT_Q5_K, F16_IN, ALLOW_SKIP><<<gr, 512, 0, st>>>(dn_tbl, qt_m, grps, d_ngrp, wts, h_v, out_part, K, N, C.hq_dn_rg_bytes[m]);
            else    k_nemo_hq_down_grp<4, NEMO_EXP_QT_Q5_K, F16_IN, ALLOW_SKIP><<<gr, 256, 0, st>>>(dn_tbl, qt_m, grps, d_ngrp, wts, h_v, out_part, K, N, C.hq_dn_rg_bytes[m]);
            break;
        case NEMO_EXP_QT_Q6_K:
            if (w8) k_nemo_hq_down_grp<8, NEMO_EXP_QT_Q6_K, F16_IN, ALLOW_SKIP><<<gr, 512, 0, st>>>(dn_tbl, qt_m, grps, d_ngrp, wts, h_v, out_part, K, N, C.hq_dn_rg_bytes[m]);
            else    k_nemo_hq_down_grp<4, NEMO_EXP_QT_Q6_K, F16_IN, ALLOW_SKIP><<<gr, 256, 0, st>>>(dn_tbl, qt_m, grps, d_ngrp, wts, h_v, out_part, K, N, C.hq_dn_rg_bytes[m]);
            break;
        case NEMO_EXP_QT_Q8_0:
            if (w8) k_nemo_hq_down_grp<8, NEMO_EXP_QT_Q8_0, F16_IN, ALLOW_SKIP><<<gr, 512, 0, st>>>(dn_tbl, qt_m, grps, d_ngrp, wts, h_v, out_part, K, N, C.hq_dn_rg_bytes[m]);
            else    k_nemo_hq_down_grp<4, NEMO_EXP_QT_Q8_0, F16_IN, ALLOW_SKIP><<<gr, 256, 0, st>>>(dn_tbl, qt_m, grps, d_ngrp, wts, h_v, out_part, K, N, C.hq_dn_rg_bytes[m]);
            break;
        default: break;
    }
}

static void rec_moe(NemoCard & C, const NemoChonkConfig & c, const NemoCard::LayerRef & lr, const MoeBufs & B, int T,
                    float prune_thresh = 0.0f, bool ver_grp = false) {
    hipStream_t st = C.st;
    const int D = c.n_embd, m = lr.m_idx, ku = c.n_expert_used, ff = C.ff_loc;
    const float clamp_c = c.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;

    // Shared Expert first so it consumes pre-quantized q8(cur) from hc_read before B.q8 is reused!
    if (!B.cur_q8_ready) quantize_q8_1(B.cur, B.q8, D, T, st);
    nemo_mv_q8_one(C, *lr.ffn_up_sh, B.q8, D / QK8, B.sh_h, ff, T);
    k_nemo_relu_sqr_clamp<<<(T * ff + 255) / 256, 256, 0, st>>>(B.sh_h, T * ff, clamp_c, inv_clamp, B.q8);
    nemo_mv_q8_one(C, *lr.ffn_down_sh, B.q8, ff / QK8, B.sh_out, D, T);

    // Router + Latent Down (both read pre-mixer `shortcut`!)
    nemo_launch_router(C, lr, B.sc, B.rlogits, D, c.n_expert, T);
    uint32_t * hits_m = C.rank == 0 ? (C.d_hits.as<uint32_t>() + (size_t) m * c.n_expert) : nullptr;
    int * last_ids_m = (C.rank == 0 && C.d_last_ids.p) ? (C.d_last_ids.as<int>() + (size_t) m * ku) : nullptr;
    if (T == 1) {
        k_nemo_router512<<<1, 512, 0, st>>>(
            B.rlogits, lr.exp_probs_b, B.ids, B.wts, hits_m,
            c.n_expert, ku, c.router_bias_on_logits, c.expert_weights_norm, c.expert_weights_scale, last_ids_m, prune_thresh);
    } else {
        k_nemo_router512_n<<<T, 512, 0, st>>>(
            B.rlogits, lr.exp_probs_b, B.ids, B.wts, hits_m,
            c.n_expert, ku, c.router_bias_on_logits, c.expert_weights_norm, c.expert_weights_scale, last_ids_m, prune_thresh);
    }

    const void * q8_sc_p = B.q8_sc;
    if (!q8_sc_p) {
        quantize_q8_1(B.sc, B.q8, D, T, st);
        q8_sc_p = B.q8;
    }
    nemo_launch_lat_down(C, c, lr, q8_sc_p, B.lat_norm, B.lat_in, T);

    // Routed MXFP4 (+ optional Zone-0 HQ) experts: up + clamped ReLU^2, then weighted down
    const uint8_t * const * up_tbl = C.d_up_ptrs.as<const uint8_t *>() + (size_t) m * c.n_expert;
    const uint8_t * const * dn_tbl = C.d_dn_ptrs.as<const uint8_t *>() + (size_t) m * c.n_expert;
    const bool has_hq = C.hq_tier_on && (C.hq_up_qt[m] != NEMO_EXP_QT_MXFP4 || C.hq_dn_qt[m] != NEMO_EXP_QT_MXFP4);
    const uint8_t * qt_m = has_hq ? (C.d_exp_qtype.as<const uint8_t>() + (size_t) m * c.n_expert) : nullptr;
    const int * ids = B.ids;
    if (C.cold_store && C.has_cold[m]) {
        if ((size_t) T * ku > (size_t) NEMO_SPEC_COLS * c.n_expert_used)
            throw std::runtime_error("Nemo: too many routed ids");
        G9_CK(hipMemcpyAsync(C.routed, ids, (size_t) T * ku * sizeof(int), hipMemcpyDeviceToHost, st));
        G9_CK(hipStreamSynchronize(st));
        C.stage_selected(m, C.routed, T * ku);
    }
    if (ver_grp && T > 1) {
        // Bit-exact expert-grouped verify_n (G9_NEMO_VER_GRP=1): groups (tok, slot) items by expert on-device
        // (zero host sync, HIP-graph safe), reads each unique expert's weights ONCE per group of up to 8 items,
        // and writes B.part[item * moe_latent + row] with wave-matched reduction -> 0/N logit diffs vs decode()!
        const int nz = T * ku;
        const int max_grps = nemo_ver_grp_max_groups(T, ku, c.n_expert);
        const bool need_pf_stage = (T > NEMO_GRP) && C.stage_slots > 0 && C.pf_stage_up.n > 0 && C.has_cold[m];
        const uint8_t * oracle_lo = (C.rank == 0 && C.oracle_cap > 0) ? C.oracle_slot_ptr(0) : nullptr;
        unsigned long long * stage_cnt = (C.rank == 0 && C.stage_cnt.n >= 4 * sizeof(unsigned long long))
            ? C.stage_cnt.as<unsigned long long>() : nullptr;
        unsigned long long * vg_cnt = (C.rank == 0 && C.ver_grp_cnt.n >= 2 * sizeof(unsigned long long))
            ? C.ver_grp_cnt.as<unsigned long long>() : nullptr;

        k_nemo_moe_group_ver<<<1, 512, 0, st>>>(
            ids, nz, ku, c.n_expert, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(),
            need_pf_stage ? C.pf_exp_cnt.as<int>() : nullptr,
            up_tbl, oracle_lo, C.oracle_bytes, stage_cnt, vg_cnt);

        if (need_pf_stage) {
            k_nemo_pf_stage_cold<<<dim3(STAGE_PARTS, C.stage_slots), 256, 0, st>>>(
                up_tbl, C.pf_exp_cnt.as<int>(), c.n_expert, C.hbm_pool, C.hbm_bytes,
                C.stage_pool.as<uint8_t>(), C.slab_bytes, C.up_bytes,
                C.pf_stage_up.as<const uint8_t *>(), C.pf_stage_dn.as<const uint8_t *>(), dn_tbl, stage_cnt);
            up_tbl = C.pf_stage_up.as<const uint8_t *>();
            dn_tbl = C.pf_stage_dn.as<const uint8_t *>();
        }
        auto launch_ver_grp = [&](auto skip_tag, auto hq_tag) {
            constexpr bool SKIP = decltype(skip_tag)::value;
            constexpr bool HQ = decltype(hq_tag)::value;
            if constexpr (SKIP) k_nemo_zero_pruned_part<<<nz, 256, 0, st>>>(ids, B.part, c.moe_latent);
            k_nemo_mxfp4_up_ver_grp<SKIP, HQ><<<dim3(ff / 64, max_grps), 256, 0, st>>>(
                up_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), B.lat_in, B.h,
                c.moe_latent, ff, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp, qt_m);
            if constexpr (HQ) {
                nemo_launch_hq_up_grp<false, SKIP>(C, m, up_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), max_grps,
                                                   B.lat_in, B.h, c.moe_latent, ff, clamp_c, inv_clamp, st);
            }
            if (C.dn_nsb >= 8) {
                k_nemo_mxfp4_down_ver_grp<8, SKIP, HQ><<<dim3(c.moe_latent / 64, max_grps), 512, 0, st>>>(
                    dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), B.wts, B.h, B.part,
                    ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes, qt_m);
            } else {
                k_nemo_mxfp4_down_ver_grp<4, SKIP, HQ><<<dim3(c.moe_latent / 64, max_grps), 256, 0, st>>>(
                    dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), B.wts, B.h, B.part,
                    ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes, qt_m);
            }
            if constexpr (HQ) {
                nemo_launch_hq_down_grp<false, SKIP>(C, m, dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), max_grps,
                                                     B.wts, B.h, B.part, ff, c.moe_latent, st);
            }
        };
        if (prune_thresh > 0.0f) {
            if (has_hq) launch_ver_grp(std::true_type{}, std::true_type{});
            else        launch_ver_grp(std::true_type{}, std::false_type{});
        } else {
            if (has_hq) launch_ver_grp(std::false_type{}, std::true_type{});
            else        launch_ver_grp(std::false_type{}, std::false_type{});
        }
    } else {
        const uint8_t * const * orig_up_tbl = up_tbl;
        const uint8_t * const * orig_dn_tbl = dn_tbl;
        if (!has_hq && T > 1 && C.stage_slots > 0 && C.stage_up.n > 0 && C.has_cold[m]) {   // a column's experts all differ: at most T * ku / 2 have several items
            const uint8_t * oracle_lo = (C.oracle_cap > 0) ? C.oracle_slot_ptr(0) : nullptr;
            k_nemo_stage_cold<<<dim3(STAGE_PARTS, std::min(C.stage_slots, T * ku / 2)), 256, 0, st>>>(
                up_tbl, ids, T * ku, C.hbm_pool, C.hbm_bytes, C.stage_pool.as<uint8_t>(), C.slab_bytes, C.up_bytes,
                C.stage_up.as<const uint8_t *>(), C.stage_dn.as<const uint8_t *>(), C.stage_cnt.as<unsigned long long>(),
                oracle_lo, C.oracle_bytes);
            up_tbl = C.stage_up.as<const uint8_t *>();
            dn_tbl = C.stage_dn.as<const uint8_t *>();
            ids = C.stage_ids.as<int>();
        }
        const dim3 dn_grid(c.moe_latent / 64, ku * T);
        auto launch_plain = [&](auto skip_tag, auto hq_tag) {
            constexpr bool SKIP = decltype(skip_tag)::value;
            constexpr bool HQ = decltype(hq_tag)::value;
            k_nemo_mxfp4_up_act<false, SKIP, HQ><<<dim3(ff / 64, ku, T), 256, 0, st>>>(
                up_tbl, ids, B.lat_in, B.h, c.moe_latent, ff, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp, nullptr, 0, qt_m);
            if constexpr (HQ) {
                nemo_launch_hq_up_act<SKIP>(C, m, orig_up_tbl, B.ids, B.lat_in, B.h, c.moe_latent, ff, ku, T, clamp_c, inv_clamp, st);
            }
            if (C.dn_nsb >= 8) {
                k_nemo_mxfp4_down_w<8, false, SKIP, HQ><<<dn_grid, 512, 0, st>>>(
                    dn_tbl, ids, B.wts, B.h, B.part, ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes, nullptr, 0, qt_m);
            } else {
                k_nemo_mxfp4_down_w<4, false, SKIP, HQ><<<dn_grid, 256, 0, st>>>(
                    dn_tbl, ids, B.wts, B.h, B.part, ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes, nullptr, 0, qt_m);
            }
            if constexpr (HQ) {
                nemo_launch_hq_down_w<SKIP>(C, m, orig_dn_tbl, B.ids, B.wts, B.h, B.part, ff, c.moe_latent, ku * T, st);
            }
        };
        if (prune_thresh > 0.0f) {
            if (has_hq) launch_plain(std::true_type{}, std::true_type{});
            else        launch_plain(std::true_type{}, std::false_type{});
        } else {
            if (has_hq) launch_plain(std::false_type{}, std::true_type{});
            else        launch_plain(std::false_type{}, std::false_type{});
        }
    }

    // Sum top-10 + Cross-card 768-float exchange + RMSNorm (ffn_routed_norm) + fused q8_1
    if (C.comm) {   // k_nemo_xchg_rmsnorm's operations in its order, the sum between them
        float * const sum = C.pf_lat_sum.as<float>();
        k_nemo_sum_top10_n<<<T, 256, 0, st>>>(B.part, sum, c.moe_latent, ku, nullptr);
        C.sum(sum, T * c.moe_latent);
        k_nemo_rmsnorm_n<<<T, 256, 0, st>>>(sum, nullptr, lr.ffn_routed_norm, B.lat_norm, c.moe_latent, c.eps_rms, B.q8);
    } else
        k_nemo_xchg_rmsnorm<<<T, 256, 0, st>>>(
            B.part, lr.ffn_routed_norm, B.lat_norm, c.moe_latent, ku, c.eps_rms, D,
            C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim,
            nullptr, B.q8);

    // Latent Up (768 -> 3072, replicated or dim-1 sharded into sh_out)
    nemo_launch_lat_up(C, c, lr, B.q8, B.lat_up, B.sh_out, T);
}

// HBM2-only self-speculation MoE (1 column, ZERO GTT/PCIe reads, HIP-graph safe):
// Runs shared expert + HBM2-masked router (up to `draft_k` resident experts, recording true unmasked IDs into `oracle_ids_m`)
// + ALLOW_SKIP MXFP4 (+ optional HQ) experts + cross-card exchange + RMSNorm + latent up.
static void rec_moe_hbm_draft(NemoCard & C, const NemoChonkConfig & c, const NemoCard::LayerRef & lr,
                              const MoeBufs & B, int draft_k, float prune_thresh, int * oracle_ids_m) {
    hipStream_t st = C.st;
    const int D = c.n_embd, m = lr.m_idx, ku = c.n_expert_used, ff = C.ff_loc;
    const float clamp_c = c.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;

    // 1. Shared Expert (100% HBM2)
    if (!B.cur_q8_ready) quantize_q8_1(B.cur, B.q8, D, 1, st);
    nemo_mv_q8_one(C, *lr.ffn_up_sh, B.q8, D / QK8, B.sh_h, ff, 1);
    k_nemo_relu_sqr_clamp<<<(ff + 255) / 256, 256, 0, st>>>(B.sh_h, ff, clamp_c, inv_clamp, B.q8);
    nemo_mv_q8_one(C, *lr.ffn_down_sh, B.q8, ff / QK8, B.sh_out, D, 1);

    // 2. Router (HBM2-only masked + true unmasked oracle recording; does not inflate d_hits)
    nemo_launch_router(C, lr, B.sc, B.rlogits, D, c.n_expert, 1);
    const uint8_t * const * up_tbl = C.d_up_ptrs.as<const uint8_t *>() + (size_t) m * c.n_expert;
    const uint8_t * const * dn_tbl = C.d_dn_ptrs.as<const uint8_t *>() + (size_t) m * c.n_expert;
    k_nemo_router512_hbm_draft<<<1, 512, 0, st>>>(
        B.rlogits, lr.exp_probs_b, up_tbl, C.hbm_pool, C.hbm_res_bytes,
        B.ids, B.wts, c.n_expert, ku, draft_k,
        c.router_bias_on_logits, c.expert_weights_norm, c.expert_weights_scale, prune_thresh,
        oracle_ids_m);

    // 3. Latent Down
    const void * q8_sc_p = B.q8_sc;
    if (!q8_sc_p) {
        quantize_q8_1(B.sc, B.q8, D, 1, st);
        q8_sc_p = B.q8;
    }
    nemo_launch_lat_down(C, c, lr, q8_sc_p, B.lat_norm, B.lat_in, 1);

    // 4. Routed MXFP4 (+ optional HQ) experts (HBM2-only; ids[k] < 0 exits immediately -> ZERO GTT reads!)
    const bool has_hq = C.hq_tier_on && (C.hq_up_qt[m] != NEMO_EXP_QT_MXFP4 || C.hq_dn_qt[m] != NEMO_EXP_QT_MXFP4);
    const uint8_t * qt_m = has_hq ? (C.d_exp_qtype.as<const uint8_t>() + (size_t) m * c.n_expert) : nullptr;
    const dim3 dn_grid(c.moe_latent / 64, draft_k);
    if (has_hq) {
        k_nemo_mxfp4_up_act<false, true, true><<<dim3(ff / 64, draft_k, 1), 256, 0, st>>>(
            up_tbl, B.ids, B.lat_in, B.h, c.moe_latent, ff, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp, nullptr, 0, qt_m);
        nemo_launch_hq_up_act<true>(C, m, up_tbl, B.ids, B.lat_in, B.h, c.moe_latent, ff, draft_k, 1, clamp_c, inv_clamp, st);
        if (C.dn_nsb >= 8) {
            k_nemo_mxfp4_down_w<8, false, true, true><<<dn_grid, 512, 0, st>>>(
                dn_tbl, B.ids, B.wts, B.h, B.part, ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes, nullptr, 0, qt_m);
        } else {
            k_nemo_mxfp4_down_w<4, false, true, true><<<dn_grid, 256, 0, st>>>(
                dn_tbl, B.ids, B.wts, B.h, B.part, ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes, nullptr, 0, qt_m);
        }
        nemo_launch_hq_down_w<true>(C, m, dn_tbl, B.ids, B.wts, B.h, B.part, ff, c.moe_latent, draft_k, st);
    } else {
        k_nemo_mxfp4_up_act<false, true, false><<<dim3(ff / 64, draft_k, 1), 256, 0, st>>>(
            up_tbl, B.ids, B.lat_in, B.h, c.moe_latent, ff, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp);
        if (C.dn_nsb >= 8) {
            k_nemo_mxfp4_down_w<8, false, true, false><<<dn_grid, 512, 0, st>>>(
                dn_tbl, B.ids, B.wts, B.h, B.part, ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes);
        } else {
            k_nemo_mxfp4_down_w<4, false, true, false><<<dn_grid, 256, 0, st>>>(
                dn_tbl, B.ids, B.wts, B.h, B.part, ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes);
        }
    }

    // 5. Sum top-`draft_k` + Cross-card exchange + RMSNorm + fused q8_1
    if (C.comm) {
        float * const sum = C.pf_lat_sum.as<float>();
        k_nemo_sum_top10_n<<<1, 256, 0, st>>>(B.part, sum, c.moe_latent, draft_k, nullptr);
        C.sum(sum, c.moe_latent);
        k_nemo_rmsnorm_n<<<1, 256, 0, st>>>(sum, nullptr, lr.ffn_routed_norm, B.lat_norm, c.moe_latent, c.eps_rms, B.q8);
    } else {
        k_nemo_xchg_rmsnorm<<<1, 256, 0, st>>>(
            B.part, lr.ffn_routed_norm, B.lat_norm, c.moe_latent, draft_k, c.eps_rms, D,
            C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim,
            nullptr, B.q8);
    }

    // 6. Latent Up (768 -> 3072, replicated or dim-1 sharded into sh_out)
    nemo_launch_lat_up(C, c, lr, B.q8, B.lat_up, B.sh_out, 1);
}

// Batched HBM2-only self-speculation MoE (T columns, ZERO GTT/PCIe reads, HIP-graph safe):
// Uses grouped MXFP4 (+ optional HQ) kernels so each active resident expert is read ONCE across all T tokens in the batch!
static void rec_moe_hbm_draft_n(NemoCard & C, const NemoChonkConfig & c, const NemoCard::LayerRef & lr,
                                const MoeBufs & B, int T, int draft_k, float prune_thresh,
                                int * oracle_ids_m, int oracle_stride) {
    hipStream_t st = C.st;
    const int D = c.n_embd, m = lr.m_idx, ku = c.n_expert_used, ff = C.ff_loc;
    const float clamp_c = c.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;

    // 1. Shared Expert (100% HBM2)
    if (!B.cur_q8_ready) quantize_q8_1(B.cur, B.q8, D, T, st);
    nemo_mv_q8_one(C, *lr.ffn_up_sh, B.q8, D / QK8, B.sh_h, ff, T);
    k_nemo_relu_sqr_clamp<<<(T * ff + 255) / 256, 256, 0, st>>>(B.sh_h, T * ff, clamp_c, inv_clamp, B.q8);
    nemo_mv_q8_one(C, *lr.ffn_down_sh, B.q8, ff / QK8, B.sh_out, D, T);

    // 2. Router (batched HBM2-only masked + true unmasked oracle recording per column)
    nemo_launch_router(C, lr, B.sc, B.rlogits, D, c.n_expert, T);
    const uint8_t * const * up_tbl = C.d_up_ptrs.as<const uint8_t *>() + (size_t) m * c.n_expert;
    const uint8_t * const * dn_tbl = C.d_dn_ptrs.as<const uint8_t *>() + (size_t) m * c.n_expert;
    k_nemo_router512_hbm_draft_n<<<T, 512, 0, st>>>(
        B.rlogits, lr.exp_probs_b, up_tbl, C.hbm_pool, C.hbm_res_bytes,
        B.ids, B.wts, c.n_expert, ku, draft_k,
        c.router_bias_on_logits, c.expert_weights_norm, c.expert_weights_scale, prune_thresh,
        oracle_ids_m, oracle_stride);

    // 3. Latent Down
    const void * q8_sc_p = B.q8_sc;
    if (!q8_sc_p) {
        quantize_q8_1(B.sc, B.q8, D, T, st);
        q8_sc_p = B.q8;
    }
    nemo_launch_lat_down(C, c, lr, q8_sc_p, B.lat_norm, B.lat_in, T);

    // 4. Grouped HBM2-only routed MXFP4 (+ optional HQ) experts (zeroes skipped/cold -1 slots in B.part -> ZERO GTT reads!)
    const int nz = T * draft_k;
    const int max_grps = nemo_ver_grp_max_groups(T, draft_k, c.n_expert);
    const bool has_hq = C.hq_tier_on && (C.hq_up_qt[m] != NEMO_EXP_QT_MXFP4 || C.hq_dn_qt[m] != NEMO_EXP_QT_MXFP4);
    const uint8_t * qt_m = has_hq ? (C.d_exp_qtype.as<const uint8_t>() + (size_t) m * c.n_expert) : nullptr;
    k_nemo_moe_group_ver<<<1, 512, 0, st>>>(
        B.ids, nz, draft_k, c.n_expert, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), nullptr);
    k_nemo_zero_pruned_part<<<nz, 256, 0, st>>>(B.ids, B.part, c.moe_latent);
    if (has_hq) {
        k_nemo_mxfp4_up_ver_grp<true, true><<<dim3(ff / 64, max_grps), 256, 0, st>>>(
            up_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), B.lat_in, B.h,
            c.moe_latent, ff, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp, qt_m);
        nemo_launch_hq_up_grp<false, true>(C, m, up_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), max_grps,
                                           B.lat_in, B.h, c.moe_latent, ff, clamp_c, inv_clamp, st);
        if (C.dn_nsb >= 8) {
            k_nemo_mxfp4_down_ver_grp<8, true, true><<<dim3(c.moe_latent / 64, max_grps), 512, 0, st>>>(
                dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), B.wts, B.h, B.part,
                ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes, qt_m);
        } else {
            k_nemo_mxfp4_down_ver_grp<4, true, true><<<dim3(c.moe_latent / 64, max_grps), 256, 0, st>>>(
                dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), B.wts, B.h, B.part,
                ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes, qt_m);
        }
        nemo_launch_hq_down_grp<false, true>(C, m, dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), max_grps,
                                             B.wts, B.h, B.part, ff, c.moe_latent, st);
    } else {
        k_nemo_mxfp4_up_ver_grp<true, false><<<dim3(ff / 64, max_grps), 256, 0, st>>>(
            up_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), B.lat_in, B.h,
            c.moe_latent, ff, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp);
        if (C.dn_nsb >= 8) {
            k_nemo_mxfp4_down_ver_grp<8, true, false><<<dim3(c.moe_latent / 64, max_grps), 512, 0, st>>>(
                dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), B.wts, B.h, B.part,
                ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes);
        } else {
            k_nemo_mxfp4_down_ver_grp<4, true, false><<<dim3(c.moe_latent / 64, max_grps), 256, 0, st>>>(
                dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), B.wts, B.h, B.part,
                ff, c.moe_latent, C.dn_nsb, C.dn_rg_bytes);
        }
    }

    // 5. Sum top-`draft_k` + Cross-card exchange + RMSNorm + fused q8_1
    if (C.comm) {
        float * const sum = C.pf_lat_sum.as<float>();
        k_nemo_sum_top10_n<<<T, 256, 0, st>>>(B.part, sum, c.moe_latent, draft_k, nullptr);
        C.sum(sum, T * c.moe_latent);
        k_nemo_rmsnorm_n<<<T, 256, 0, st>>>(sum, nullptr, lr.ffn_routed_norm, B.lat_norm, c.moe_latent, c.eps_rms, B.q8);
    } else {
        k_nemo_xchg_rmsnorm<<<T, 256, 0, st>>>(
            B.part, lr.ffn_routed_norm, B.lat_norm, c.moe_latent, draft_k, c.eps_rms, D,
            C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim,
            nullptr, B.q8);
    }

    // 6. Latent Up (768 -> 3072, replicated or dim-1 sharded into sh_out)
    nemo_launch_lat_up(C, c, lr, B.q8, B.lat_up, B.sh_out, T);
}
static MoeBufs moe_bufs_1(const NemoCard & C, bool cur_q8_ready = true) {   // decode's and the MTP block's
    return {C.q8_buf.p, C.q8_sc.p, cur_q8_ready, C.shortcut.as<float>(), C.cur.as<float>(), C.router_logits.as<float>(),
            C.exp_ids.as<int>(), C.exp_wts.as<float>(), C.lat_in.as<float>(), C.moe_h.as<float>(), C.moe_part.as<float>(),
            C.lat_norm.as<float>(), C.lat_up_out.as<float>(), C.sh_h.as<float>(), C.sh_out.as<float>()};
}
static MoeBufs moe_bufs_n(const NemoCard & C, bool cur_q8_ready = true) {   // verify_n's
    return {C.v_q8.p, C.q8_sc.p, cur_q8_ready, C.pf_shortcut.as<float>(), C.pf_cur.as<float>(), C.pf_rlogits.as<float>(),
            C.pf_ids.as<int>(), C.pf_wts.as<float>(), C.pf_lat_in.as<float>(), C.pf_moe_h.as<float>(), C.pf_moe_part.as<float>(),
            C.pf_lat_norm.as<float>(), C.pf_lat_up.as<float>(), C.pf_sh_h.as<float>(), C.pf_sh_out.as<float>()};
}

// Host scratch of the batched prefill, reused by every chunk and layer
struct NemoChonk::PfScratch {
    int * ids = nullptr;                             // pinned [n_ubatch * n_expert_used]
    std::vector<float> emb;                          // [T * n_embd]
    std::vector<NemoExpGrp> grps;
    std::vector<std::vector<int>> b_tok, b_item;     // per expert
    std::vector<float> logits[G9_MAX_CARDS];         // all_logits: [T][HEAD_ROWS] blocks per card
    int slot = 0;                                    // next exchange slot
    ~PfScratch() { if (ids) (void) hipHostFree(ids); }
};

// Rows 0 .. past - 1 of the MTP block's KV cache are made; the trunk states of positions past .. past + pend - 1 (= n_past - 1) wait
// in NemoCard::mt_h, and next[i] is the token after the i-th of them (known for all but the last)
struct NemoChonk::Mtp {
    int cap = 0;                 // rows of mt_h
    bool gtt = false;            // G9_NEMO_MTP_GTT: its experts stay in host memory
    bool swap = false;           // G9_NEMO_MTP_SWAP_EH: the projection reads (h, embedding) instead of (embedding, h)
    bool pre = false;            // G9_NEMO_MTP_PRENORM: its h is the state before the output norm (its own: the head norm)
    int past = 0, pend = 0;
    int32_t drafted = -1;        // mtp_draft made row past + pend - 1 with this token
    std::vector<int32_t> next;
    float * h_emb = nullptr;     // pinned [cap + 1][n_embd]
    bool emb_busy = false;       // rows 0 .. cap - 1 may still be read
    ~Mtp() { if (h_emb) (void) hipHostFree(h_emb); }
};

// Shared dynamic LFU ExpCache bookkeeping
struct NemoChonk::ExpState {
    int n_moe = 0, n_exp = 0;
    ExpCacheCfg cfg;                         // G9_EXP_PROMOTE, _MAX_SWAPS, _STATS, _PROFILE*
    std::vector<int> layer_idx, n_hbm;       // [n_moe] the model's layer number, total experts in HBM2 (Zone 0 + Zone 1)
    std::vector<int> n_hq;                   // [n_moe] Zone-0 pinned HQ experts in HBM2 (never evicted)
    size_t n_hot = 0, n_cold = 0;            // Zone-1 MXFP4 HBM2 / GTT experts, all layers
    size_t n_hq_tot = 0;                     // Zone-0 pinned HQ experts, all layers
    std::vector<uint64_t> lookups, hits, swaps;   // [n_moe]
    int tokens = 0;                          // committed since the last look at the counters
    uint64_t total_hits = 0, total_misses = 0, total_swaps = 0;
    double swap_ms = 0.0;
    std::vector<int8_t> in_hbm;
    std::vector<uint8_t> is_hq;              // [n_moe * n_exp] 1 for Zone-0 pinned HQ experts (excluded from MXFP4 swaps)
    std::vector<int32_t> slot_of;
    std::vector<int32_t> spare_slot;
    std::vector<float> score;
    std::vector<uint32_t> seen;
    std::vector<uint32_t> h_hits;
    struct PendingSwap { int m, cold_e, hot_e, h_slot, c_slot, sp_slot, stage_idx; };
    std::vector<PendingSwap> pending_swaps;
    bool swap_in_flight = false;
    // Online cross-layer Markov lookahead predictor (G9_EXP_LOOKAHEAD=1, 0 VRAM)
    ExpTransitionPredictor predictor;
    std::vector<int> h_last_ids;
    uint64_t la_boosts = 0, la_swaps = 0;
    // Persistent zero-copy oracle async prefetch pool (populated during HBM2-only self-speculation bursts, bound for verify_n)
    NemoOraclePool oracle_pool;

    bool saves() const { return !cfg.profile.empty() && cfg.profile_save; }
    void save() const {
        ExpProfile p;
        p.layer_idx = layer_idx;
        for (int m = 0; m < n_moe; ++m) p.score.emplace_back(score.begin() + (size_t) m * n_exp, score.begin() + (size_t) (m + 1) * n_exp);
        std::string why;
        if (exp_profile_write(cfg.profile, p, &why)) fprintf(stderr, "nemochonk: expert profile saved to %s\n", cfg.profile.c_str());
        else fprintf(stderr, "nemochonk: expert profile %s not saved: %s\n", cfg.profile.c_str(), why.c_str());
    }
};

// A host thread for each card but the first, with that card as its current device. run(f): f(r) for every rank r at the same time,
// rank 0's on the caller; returns once all are done (an exception of one is thrown here). A step is a few phases microseconds apart,
// so an idle thread looks for the next one for a while before it sleeps
struct NemoChonk::Pool {
    Pool(const int * devs, int n) {
        for (int r = 1; r < n; ++r) th_.emplace_back([this, r, dev = devs[r]] { work(r, dev); });
    }
    ~Pool() {
        stop_ = true;
        wake();
        for (auto & t : th_) t.join();
    }
    void run(const std::function<void(int)> & f) {
        fn_ = &f;
        left_.store((int) th_.size(), std::memory_order_relaxed);
        wake();
        call(0);
        while (left_.load(std::memory_order_acquire) > 0) std::this_thread::yield();
        std::exception_ptr first;
        for (auto & e : err_) { if (e && !first) first = e; e = nullptr; }
        if (first) std::rethrow_exception(first);
    }

private:
    void wake() {
        { std::lock_guard<std::mutex> l(m_); gen_.fetch_add(1, std::memory_order_release); }
        cv_.notify_all();
    }
    void call(int r) {
        try { (*fn_)(r); } catch (...) { err_[r] = std::current_exception(); }
    }
    void work(int r, int dev) {
        G9_CK(hipSetDevice(dev));
        for (uint32_t seen = 0;; ++seen) {
            const auto t0 = std::chrono::steady_clock::now();
            while (gen_.load(std::memory_order_acquire) == seen && std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(200))
                std::this_thread::yield();
            if (gen_.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return gen_.load(std::memory_order_acquire) != seen; });
            }
            if (stop_) return;
            call(r);
            left_.fetch_sub(1, std::memory_order_release);
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<uint32_t> gen_{0};   // runs so far
    std::atomic<int> left_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int)> * fn_ = nullptr;
    std::exception_ptr err_[G9_MAX_CARDS];
};

void NemoChonk::each_card(const std::function<void(NemoCard &)> & f) {
    auto one = [&](int r) {
        ScopedDev sd(devs_[r]);
        f(*card_[r]);
    };
    if (pool_) { pool_->run(one); return; }
    for (int r = 0; r < n_cards_; ++r) one(r);
}

bool NemoChonk::self_test_hq_tier(double * max_err) { return nemo_hq_tier_self_test(max_err); }

bool NemoChonk::graphs_on() const { return !cpu_tier_ && DGraphs::enabled() && (!comm_ || comm_->graph_safe()); }

bool NemoChonk::ver_graph_enabled() const { return ver_graph_ && graphs_on() && (!card_[0] || !card_[0]->cold_store); }

const char * NemoChonk::exchange() const {
    if (comm_) return comm_->host_sync() ? "CommN, host-sync (test mode)" : comm_->all_p2p() ? "CommN, P2P" : "CommN, host memory";
    return fused_ ? "fused" : "none";
}

NemoChonk::NemoChonk(const GGUFFile & f, const NemoChonkConfig & c, const NemoOptions & o)
    : f_(f), c_(c), o_(o) {
    o_.kv_type = kv_type_env(o_.kv_type);
#ifdef G9_GFX900
    constexpr bool gfx900_def = true;
#else
    constexpr bool gfx900_def = false;
#endif
    const NemoReclaimCfg rcfg = nemo_reclaim_cfg_from(getenv, gfx900_def);
    const NemoHqTierCfg  hq_cfg = nemo_hq_tier_cfg_from(getenv);
    router_bf16_mode_ = rcfg.router_bf16_mode;
    pf_slim_level_    = rcfg.pf_slim_level;
    pf_slim_          = rcfg.pf_slim();
    pf_slim_tight_    = rcfg.pf_slim_tight();
    if (!getenv("G9_NEMO_UB")) {
        if (const char * pc = getenv("G9_PCHUNK"); pc && *pc) o_.n_ubatch = std::max(1, atoi(pc));
        else if (pf_slim_tight_) o_.n_ubatch = std::min(o_.n_ubatch, NEMO_TIGHT_DEFAULT_UB);
    }
    o_.n_ubatch = std::max(1, std::min(o_.n_ubatch, std::max(1, o_.n_ctx)));
    pf_x16_       = env_on("G9_NEMO_PF_X16", true);
    pf_dev_xchg_  = env_on("G9_NEMO_PF_DEV_XCHG", true);
    pf_moe_dev_   = env_on("G9_NEMO_MOE_DEV", true);
    pf_stage_gtt_ = env_on("G9_NEMO_PF_STAGE_GTT", true);
    pf_gdp_       = env_on("G9_NEMO_GDP_PF", true);
    mqa_v2_       = env_on("G9_NEMO_MQA_V2", gfx900_def);
    kv_host_      = env_on("G9_NEMO_KV_HOST", false);
    ik_q8_        = env_on("G9_NEMO_IK_Q8", false);
    ik_host_      = env_on("G9_NEMO_IK_HOST", false);
    ver_grp_      = env_on("G9_NEMO_VER_GRP", gfx900_def);
    ver_graph_    = env_on("G9_NEMO_VER_GRAPH", true);
    hbm_mtp_      = env_on("G9_NEMO_HBM_MTP", false);
    if (const char * e = getenv("G9_NEMO_HBM_MTP_STRIDE"); e && *e) {
        hbm_mtp_stride_ = std::max(1, std::min(3, atoi(e)));
    }
    hbm_draft_cfg_ = nemo_hbm_draft_cfg_from(getenv);
    if (hbm_mtp_ && !getenv("G9_NEMO_ORACLE_PREFETCH")) hbm_draft_cfg_.oracle_prefetch = true;
    const NemoHbmAdaptCfg adapt_cfg = nemo_hbm_adapt_cfg_from(getenv, hbm_draft_cfg_.draft_k);
    hbm_adapt_.init(adapt_cfg, hbm_mtp_);
    if (hbm_adapt_.cfg.enabled && !getenv("G9_NEMO_ORACLE_PREFETCH")) hbm_draft_cfg_.oracle_prefetch = true;
    const bool kv_low = o_.kv_type != KvQuantType::F16;
    emb_ = &f_.at("token_embd.weight");
    h_emb_.resize(c_.n_embd);

    const auto devs = choose_devs();
    n_cards_ = (int) devs.size();
    if (n_cards_ != 1 && n_cards_ != 2 && n_cards_ != 4 && n_cards_ != 8)
        throw std::runtime_error("nemochonk: runs on 1, 2, 4 or 8 cards, not " + std::to_string(n_cards_));
    for (int r = 0; r < n_cards_; ++r) devs_[r] = devs[r];
    shard_lat_down_ = (n_cards_ > 1) && rcfg.shard_lat_down() && (c_.moe_latent % n_cards_ == 0);
    shard_lat_up_   = (n_cards_ > 1) && rcfg.shard_lat_up()   && (c_.n_embd % n_cards_ == 0);
    const int ff_full = [&]() {
        for (int i = 0; i < c_.n_layer; ++i) if (c_.ffn_exp[i] > 0) return c_.ffn_exp[i];
        return 4096;
    }();
    if (ff_full % (n_cards_ * 128) != 0) throw std::runtime_error("nemochonk: expert ff not divisible by 128 * n_cards");
    auto divides = [&](int v, int unit, const char * what) {   // unit: a card's part is whole ggml blocks where it cuts rows
        if (v % (n_cards_ * unit)) throw std::runtime_error(std::string("nemochonk: ") + what + " (" + std::to_string(v) + ") does not divide over " + std::to_string(n_cards_) + " cards");
    };
    divides(c_.n_head, 1, "attention head count");
    divides(c_.ssm_groups, 1, "GDP head count");
    divides(c_.n_vocab, 1, "vocabulary");
    for (int ffd : c_.ffn_dense) if (ffd > 0) divides(ffd, 32, "dense ff");
    // The kernels' LDS arrays have fixed sizes: a model past them would overwrite LDS silently
    auto fits = [](bool ok, const char * what) { if (!ok) throw std::runtime_error(std::string("nemochonk: unsupported shape: ") + what); };
    fits(c_.moe_latent > 0 && c_.moe_latent <= 768 && c_.moe_latent % 128 == 0, "moe_latent must be a multiple of 128, at most 768");
    fits(c_.n_expert > 0 && c_.n_expert <= 512, "more than 512 experts");
    fits(c_.n_expert_used > 0 && c_.n_expert_used <= c_.n_expert && c_.n_expert_used <= 32, "expert_used_count");
    fits(ff_full / n_cards_ <= 4096, "expert ff per card over 4096");
    for (int i = 0; i < c_.n_layer; ++i) fits(c_.ffn_exp[i] <= 0 || c_.ffn_exp[i] == ff_full, "expert ff differs between layers");
    fits(c_.head_dim == 256 && c_.idx_heads == 4 && c_.idx_dim == 128, "attention head 256, indexer 4 x 128 expected");

    fprintf(stderr, "nemochonk: %d card%s (", n_cards_, n_cards_ > 1 ? "s" : "");
    for (int r = 0; r < n_cards_; ++r) fprintf(stderr, "%sdev %d", r ? ", " : "", devs_[r]);
    fprintf(stderr, "), ctx %d, trunk %s, expert ff %d (%d/card)\n",
            o_.n_ctx, n_cards_ > 1 ? "tensor-split" : "single", ff_full, ff_full / n_cards_);

    // The MTP block's file, checked before anything is loaded
    GGUFFile mf;
    const int mil = c_.n_layer;   // its layer index
    const std::string mp = "blk." + std::to_string(mil) + ".";
    if (!o_.mtp_path.empty()) {
        mf.open(o_.mtp_path);
        if (mf.arch() != f_.arch()) throw std::runtime_error("nemochonk: " + o_.mtp_path + " is of architecture " + mf.arch() + ", not an MTP block for " + f_.arch());
        const int64_t D = c_.n_embd, hq = (int64_t) c_.n_head * c_.head_dim, iq = (int64_t) c_.idx_heads * c_.idx_dim, E = c_.n_expert, Lt = c_.moe_latent;
        auto want = [&](const char * n, int64_t a, int64_t b = 1, int64_t m = 1) {
            const TensorInfo * t = mf.find(mp + n);
            if (!t) throw std::runtime_error("nemochonk: " + o_.mtp_path + " has no " + mp + n + ": not an MTP block for this model");
            const bool q8 = nemochonk_is_mat(*t) && t->name.find("ffn_gate_inp") == std::string::npos;
            if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != m || (q8 && !ggml_is_quantized(t->type)) || (m > 1 && t->type != GGML_TYPE_MXFP4))
                throw std::runtime_error("nemochonk: " + t->name + " in " + o_.mtp_path + " has a shape or type that does not match the model");
        };
        want("nextn.enorm.weight", D); want("nextn.hnorm.weight", D); want("nextn.shared_head_norm.weight", D); want("nextn.eh_proj.weight", 2 * D, D);
        want("attn_norm.weight", D); want("attn_q.weight", D, hq); want("attn_k.weight", D, c_.head_dim); want("attn_v.weight", D, c_.head_dim);
        want("attn_output.weight", hq, D);
        want("indexer.attn_q_b.weight", D, iq); want("indexer.attn_k.weight", D, c_.idx_dim); want("indexer.proj.weight", D, c_.idx_heads);
        want("indexer.q_norm.weight", D); want("indexer.q_norm.bias", D); want("indexer.k_norm.weight", c_.idx_dim); want("indexer.k_norm.bias", c_.idx_dim);
        want("ffn_norm.weight", D); want("ffn_pre_exp_norm.weight", D); want("ffn_routed_norm.weight", Lt);
        want("ffn_gate_inp.weight", D, E); want("exp_probs_b.bias", E); want("ffn_latent_down.weight", D, Lt); want("ffn_latent_up.weight", Lt, D);
        want("ffn_up_shexp.weight", D, ff_full); want("ffn_down_shexp.weight", ff_full, D);
        want("ffn_up_exps.weight", Lt, ff_full, E); want("ffn_down_exps.weight", ff_full, Lt, E);
        auto on = [](const char * n) { const char * e = getenv(n); return e && atoi(e) != 0; };
        mtp_ = std::make_unique<Mtp>();
        mtp_->gtt = on("G9_NEMO_MTP_GTT");
        mtp_->swap = on("G9_NEMO_MTP_SWAP_EH");
        mtp_->pre = on("G9_NEMO_MTP_PRENORM");
    }
    const int def_vmax = pf_slim_tight_ ? NEMO_TIGHT_VMAX_DEF : NEMO_SPEC_COLS;
    vmax_ = o_.spec_max < 0 ? ((mtp_ || hbm_draft_cfg_.enabled || hbm_mtp_ || hbm_adapt_.cfg.enabled) ? def_vmax : 0) : std::min(o_.spec_max, NEMO_SPEC_COLS);
    const int VX = std::max(1, vmax_);                 // columns of the captured steps
    const int U = std::max(o_.n_ubatch, vmax_);        // columns of the batched buffers
    if (mtp_) mtp_->cap = U;

    if (n_cards_ > 1) {
        auto on = [](const char * n) { const char * e = getenv(n); return e && atoi(e) != 0; };
        const bool dup = std::set<int>(devs.begin(), devs.end()).size() < devs.size();
        const char * ce = getenv("G9_NEMO_COMM");
        const int want = !ce || !*ce || !strcmp(ce, "auto") ? -1 : atoi(ce);   // -1: CommN if the cards write each other's VRAM, 0: fused, 1: CommN
        const bool may_fuse = n_cards_ == 2 && !dup && !on("G9_COMM_HOST_SYNC");
        fused_ = may_fuse && want == 0;
        if (!fused_) {
            comm_floats_ = (size_t) U * c_.n_embd;
            comm_ = std::make_unique<CommN>(devs, comm_floats_);
            if (may_fuse && want < 0 && !comm_->all_p2p()) {   // through host memory the fused exchange does the same in fewer kernels
                fprintf(stderr, "nemochonk: no peer access between the two cards both ways: the fused exchange through host memory (G9_NEMO_COMM=1: CommN)\n");
                comm_.reset();
                fused_ = true;
            }
        }
        if (comm_) {
            pool_ = std::make_unique<Pool>(devs_, n_cards_);
            if (!comm_->graph_safe())
                fprintf(stderr, "nemochonk: %d ranks add up on the host (a card listed twice, or G9_COMM_HOST_SYNC): a test mode, slow, no HIP graphs\n", n_cards_);
        }
    }

    // Allocate mapped coherent pinned host buffers (embedding + cross-card 3072-float exchange + prefill exchange)
    {
        ScopedDev sd(devs_[0]);
        G9_CK(hipHostMalloc(&h_emb_pin_, (size_t) VX * c_.n_embd * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
        if (mtp_) G9_CK(hipHostMalloc(&mtp_->h_emb, (size_t) (mtp_->cap + 1) * c_.n_embd * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
        if (vmax_ || mtp_)
            for (int r = 0; r < n_cards_; ++r)
                G9_CK(hipHostMalloc(&h_top_[r], (size_t) (vmax_ + 1) * TOP2_PARTS * sizeof(NemoTop2), hipHostMallocMapped | hipHostMallocPortable));
        if (fused_) {
            for (int r = 0; r < 2; ++r) {
                G9_CK(hipHostMalloc(&h_xchg_[r], (size_t) VX * 2 * c_.n_embd * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
                G9_CK(hipHostMalloc(&h_flag_[r], (size_t) VX * 2 * 16 * sizeof(int), hipHostMallocMapped | hipHostMallocPortable));
                G9_CK(hipHostMalloc(&h_pf_xchg_[r], (size_t) PF_SLOTS * o_.n_ubatch * c_.n_embd * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
                G9_CK(hipHostMalloc(&h_pf_flag_[r], (size_t) 2 * PF_XCHG_NB * 16 * sizeof(int), hipHostMallocMapped | hipHostMallocPortable));
                memset(h_xchg_[r], 0, (size_t) VX * 2 * c_.n_embd * sizeof(float));
                memset(h_flag_[r], 0, (size_t) VX * 2 * 16 * sizeof(int));
                memset(h_pf_flag_[r], 0, (size_t) 2 * PF_XCHG_NB * 16 * sizeof(int));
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

    // Pre-compute KV / indexer layer sizes and allocate shared host-RAM caches once on rank 0 when enabled.
    const int n_attn_all = c_.n_attn_layers();
    const size_t kv_layer = (size_t) o_.n_ctx * kv_rotor_row_bytes(o_.kv_type, c_.head_dim);   // K or V of a layer
    // kv_rotor_attn_decode indexes selected rows with a 32-bit byte offset (per layer < 4 GiB).
    // For rotor4 (144 B/row), 1M ctx is 144 MiB/layer (safe up to 29.8M ctx); for f16, k_nemo_mqa* uses 64-bit size_t offsets.
    if (kv_low && kv_layer >= (1ULL << 32)) {
        throw std::runtime_error("nemochonk: per-layer low-bit KV cache (" +
                                 std::to_string(kv_layer >> 20) + " MiB) exceeds kv_rotor_attn_decode 4 GiB 32-bit offset limit");
    }
    const size_t ik_row_b = ik_q8_ ? sizeof(NemoIkQ8Row) : ((size_t) c_.idx_dim * sizeof(__half));
    const size_t ik_layer = (size_t) o_.n_ctx * ik_row_b;
    if (kv_host_ || ik_host_) {
        ScopedDev sd(devs_[0]);
        if (kv_host_) {
            alloc_shared_host((void **) &h_k_cache_, (size_t) n_attn_all * kv_layer, "G9_NEMO_KV_HOST k_cache");
            alloc_shared_host((void **) &h_v_cache_, (size_t) n_attn_all * kv_layer, "G9_NEMO_KV_HOST v_cache");
            if (mtp_) {
                alloc_shared_host((void **) &h_mt_kc_, kv_layer, "G9_NEMO_KV_HOST mt_kc");
                alloc_shared_host((void **) &h_mt_vc_, kv_layer, "G9_NEMO_KV_HOST mt_vc");
            }
        }
        if (ik_host_) {
            alloc_shared_host((void **) &h_ik_cache_, (size_t) n_attn_all * ik_layer, "G9_NEMO_IK_HOST ik_cache");
            if (mtp_) {
                alloc_shared_host((void **) &h_mt_ikc_, ik_layer, "G9_NEMO_IK_HOST mt_ikc");
            }
        }
    }

    // Pre-scan MoE routers for compact BF16 storage (G9_NEMO_ROUTER_BF16: 1=exact lossless check, 2=RNE round, 0=FP32).
    // Saves 3.0 MiB/layer (~84-87 MiB/card) across all 28 trunk + 1 MTP MoE layers!
    std::set<int> router_bf16_blks;
    std::vector<std::pair<int, std::vector<uint16_t>>> router_bf16_host;
    if (router_bf16_mode_ >= 1) {
        const size_t n_elem = (size_t) c_.n_embd * (size_t) c_.n_expert;
        auto try_pack_router = [&](const GGUFFile & gf, int blk_id) {
            const std::string tname = "blk." + std::to_string(blk_id) + ".ffn_gate_inp.weight";
            const TensorInfo * ti = gf.find(tname);
            if (!ti || ti->ne[0] != c_.n_embd || ti->ne[1] != c_.n_expert) return;
            std::vector<uint16_t> packed(n_elem);
            if (ti->type == GGML_TYPE_BF16) {
                memcpy(packed.data(), gf.data(*ti), n_elem * sizeof(uint16_t));
                router_bf16_blks.insert(blk_id);
                router_bf16_host.push_back({blk_id, std::move(packed)});
            } else if (ti->type == GGML_TYPE_F32) {
                if (nemo_pack_router_bf16((const float *) gf.data(*ti), packed.data(), n_elem, router_bf16_mode_ >= 2)) {
                    router_bf16_blks.insert(blk_id);
                    router_bf16_host.push_back({blk_id, std::move(packed)});
                }
            }
        };
        for (int il = 0; il < c_.n_layer; ++il) {
            if (c_.ffn_exp[il] > 0) try_pack_router(f_, il);
        }
        if (mtp_) try_pack_router(mf, mil);
        router_bf16_layers_ = (int) router_bf16_host.size();
    }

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
        C.lat_loc = c_.moe_latent / n_cards_;
        C.d_loc = c_.n_embd / n_cards_;
        C.shard_lat_down = shard_lat_down_;
        C.shard_lat_up = shard_lat_up_;
        C.gdp_h_loc = c_.ssm_groups / n_cards_;
        C.gdp_h_off = r * C.gdp_h_loc;
        C.gdp_inner_loc = c_.ssm_inner / n_cards_;
        C.conv_dim_loc = c_.gdp_conv_dim() / n_cards_;
        C.attn_h_loc = c_.n_head / n_cards_;
        C.use_mv9 = use_mv9_env;
        C.topk_radix = env_on("G9_NEMO_TOPK_RADIX", true);
        G9_CK(hipStreamCreate(&C.st));
        C.gemm = std::make_unique<Gemm>(C.st);
        C.d_pos.alloc((size_t) VX * sizeof(int));   // [0]: the step's position; the others: k_nemo_pos_cols
        C.d_xchg_seq.alloc((size_t) VX * sizeof(int));
        G9_CK(hipMemset(C.d_pos.p, 0, C.d_pos.n));
        G9_CK(hipMemset(C.d_xchg_seq.p, 0, C.d_xchg_seq.n));
        C.comm = comm_.get();
        if (C.comm) {
            C.d_comm_seq.alloc(sizeof(int));
            G9_CK(hipMemset(C.d_comm_seq.p, 0, C.d_comm_seq.n));
        }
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
            if (n_cards_ > 1 && t.name.find("ssm_conv1d") != std::string::npos) return true;   // uploaded sliced below
            if (b >= 0 && t.name.find("ffn_gate_inp.weight") != std::string::npos && router_bf16_blks.count(b)) return true;
            return false;
        };
        auto slice = [&](const TensorInfo & t) -> TensorSlice {
            if (n_cards_ == 1) return TensorSlice{};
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
                if (shard_lat_down_ && t.name.find("ffn_latent_down.weight") != std::string::npos) return TensorSlice{1, c_.moe_latent, false, false};
                if (shard_lat_up_   && t.name.find("ffn_latent_up.weight") != std::string::npos)   return TensorSlice{1, c_.n_embd, false, false};
            }
            return TensorSlice{};
        };
        auto layout_fn = [](const TensorInfo & t) -> V4Layout {
            return v4_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]);
        };
        C.W.load(f_, nemochonk_is_mat, skip, r == 0, slice, r, {}, layout_fn, n_cards_);
        if (mtp_) {   // split as a trunk layer's; k, v, the indexer, and unsharded projections are whole on every card
            auto mskip = [&](const TensorInfo & t) {
                if (blk_index(t.name) != mil || t.name.find("_exps.") != std::string::npos) return true;
                if (t.name == mp + "ffn_gate_inp.weight" && router_bf16_blks.count(mil)) return true;
                return false;
            };
            auto mslice = [&](const TensorInfo & t) -> TensorSlice {
                if (n_cards_ == 1) return TensorSlice{};
                const int hq = c_.n_head * c_.head_dim;
                if (t.name == mp + "attn_q.weight")         return TensorSlice{1, hq, false, false};
                if (t.name == mp + "attn_output.weight")    return TensorSlice{0, hq, false, false};
                if (t.name == mp + "ffn_up_shexp.weight")   return TensorSlice{1, ff_full, false, false};
                if (t.name == mp + "ffn_down_shexp.weight") return TensorSlice{0, ff_full, false, false};
                if (shard_lat_down_ && t.name == mp + "ffn_latent_down.weight") return TensorSlice{1, c_.moe_latent, false, false};
                if (shard_lat_up_   && t.name == mp + "ffn_latent_up.weight")   return TensorSlice{1, c_.n_embd, false, false};
                return TensorSlice{};
            };
            C.MW.load(mf, nemochonk_is_mat, mskip, false, mslice, r, {}, layout_fn, n_cards_);
        }

        // Upload compact BF16 routers into one contiguous device buffer and register row-major BF16 DevMats for prefill Gemm!
        if (!router_bf16_host.empty()) {
            const size_t r_bytes = (size_t) c_.n_embd * (size_t) c_.n_expert * sizeof(uint16_t);
            const size_t r_stride = nemo_align256(r_bytes);
            C.router_bf16_buf.alloc(router_bf16_host.size() * r_stride);
            for (size_t idx = 0; idx < router_bf16_host.size(); ++idx) {
                const int blk_id = router_bf16_host[idx].first;
                uint8_t * dst = C.router_bf16_buf.as<uint8_t>() + idx * r_stride;
                G9_CK(hipMemcpy(dst, router_bf16_host[idx].second.data(), r_bytes, hipMemcpyHostToDevice));
                const std::string name = "blk." + std::to_string(blk_id) + ".ffn_gate_inp.weight";
                const DevMat dm{row_layout(GGML_TYPE_BF16, c_.n_embd, c_.n_expert, 1), dst};
                if (mtp_ && blk_id == mil) C.MW.add_mat(name, dm);
                else                       C.W.add_mat(name, dm);
            }
        }

        // Upload contiguous sliced ssm_conv1d weights when n_cards > 1
        if (n_cards_ > 1) {
            C.conv_w_sliced.alloc((size_t) C.n_gdp * C.conv_dim_loc * 4 * sizeof(float));
            std::vector<float> tmp((size_t) C.conv_dim_loc * 4);
            const int dq_full = c_.ssm_groups * c_.ssm_state;      // 3072
            const int dq_loc  = C.gdp_h_loc * c_.ssm_state;        // 1536 on two cards
            const int dv_full = c_.ssm_inner;                      // 1536
            const int dv_loc  = C.gdp_inner_loc;                   // 768 on two cards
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
        auto bind_mqa = [](NemoCard::LayerRef & lr, const Weights & W, const std::string & p) {
            lr.idx_q_b      = &W.mat(p + "indexer.attn_q_b.weight");
            lr.idx_k        = &W.mat(p + "indexer.attn_k.weight");
            lr.idx_proj     = W.vec(p + "indexer.proj.weight");
            lr.idx_q_norm   = W.vec(p + "indexer.q_norm.weight");
            lr.idx_q_norm_b = W.vec(p + "indexer.q_norm.bias");
            lr.idx_k_norm   = W.vec(p + "indexer.k_norm.weight");
            lr.idx_k_norm_b = W.vec(p + "indexer.k_norm.bias");
        };
        auto bind_moe = [](NemoCard::LayerRef & lr, const Weights & W, const std::string & p) {
            lr.ffn_pre_exp_norm = W.vec(p + "ffn_pre_exp_norm.weight");
            lr.ffn_routed_norm  = W.vec(p + "ffn_routed_norm.weight");
            lr.ffn_gate_inp     = &W.mat(p + "ffn_gate_inp.weight");
            lr.ffn_gate_inp_bf16 = (lr.ffn_gate_inp && lr.ffn_gate_inp->L.type == GGML_TYPE_BF16)
                ? (const uint16_t *) lr.ffn_gate_inp->d : nullptr;
            lr.ffn_lat_down     = &W.mat(p + "ffn_latent_down.weight");
            lr.ffn_lat_up       = &W.mat(p + "ffn_latent_up.weight");
            lr.ffn_up_sh        = &W.mat(p + "ffn_up_shexp.weight");
            lr.ffn_down_sh      = &W.mat(p + "ffn_down_shexp.weight");
            lr.exp_probs_b      = W.vec(p + "exp_probs_b.bias");
        };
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
                lr.ssm_conv1d = (n_cards_ > 1)
                    ? (C.conv_w_sliced.as<float>() + (size_t) lr.sub_idx * C.conv_dim_loc * 4)
                    : C.W.vec(p + "ssm_conv1d.weight");
                lr.ssm_a      = C.W.vec(p + "ssm_a.weight") + C.gdp_h_off;
                lr.ssm_dt_b   = C.W.vec(p + "ssm_dt.bias") + C.gdp_h_off;
                lr.ssm_norm   = C.W.vec(p + "ssm_norm.weight") + C.gdp_h_off * c_.ssm_v_dim();
            } else {
                bind_mqa(lr, C.W, p);
            }
            if (lr.has_ffn) {
                lr.ffn_norm     = C.W.vec(p + "ffn_norm.weight");
                lr.hc_ffn_read  = C.W.vec(p + "hc_ffn_read.weight");
                lr.hc_ffn_write = C.W.vec(p + "hc_ffn_write.weight");
                lr.hc_ffn_mix   = C.W.vec(p + "hc_ffn_mix.weight");
                if (lr.is_moe) {
                    lr.hc_moe_read = C.W.vec(p + "hc_moe_read.weight");
                    bind_moe(lr, C.W, p);
                } else {
                    lr.ffn_up   = &C.W.mat(p + "ffn_up.weight");
                    lr.ffn_down = &C.W.mat(p + "ffn_down.weight");
                }
            }
        }
        if (mtp_) {
            auto & lr = C.M;
            lr.has_ffn = lr.is_moe = true;
            lr.m_idx = C.n_moe;   // the expert cache's last layer
            lr.attn_norm = C.MW.vec(mp + "attn_norm.weight");
            lr.ffn_norm  = C.MW.vec(mp + "ffn_norm.weight");
            lr.wq = &C.MW.mat(mp + "attn_q.weight");
            lr.wk = &C.MW.mat(mp + "attn_k.weight");
            lr.wv = &C.MW.mat(mp + "attn_v.weight");
            lr.wo = &C.MW.mat(mp + "attn_output.weight");
            bind_mqa(lr, C.MW, mp);
            bind_moe(lr, C.MW, mp);
            C.eh_proj   = &C.MW.mat(mp + "nextn.eh_proj.weight");
            C.enorm     = C.MW.vec(mp + "nextn.enorm.weight");
            C.hnorm     = C.MW.vec(mp + "nextn.hnorm.weight");
            C.head_norm = C.MW.vec(mp + "nextn.shared_head_norm.weight");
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
        C.kv_layer_bytes = kv_layer;
        C.ik_row_bytes = ik_row_b;
        C.ik_layer_bytes = ik_layer;
        C.ik_q8 = ik_q8_;
        if (kv_host_) {
            if (h_k_cache_) G9_CK(hipHostGetDevicePointer((void **) &C.k_cache_d, h_k_cache_, 0));
            if (h_v_cache_) G9_CK(hipHostGetDevicePointer((void **) &C.v_cache_d, h_v_cache_, 0));
        } else {
            C.k_cache.alloc((size_t) C.n_attn * kv_layer);
            C.v_cache.alloc((size_t) C.n_attn * kv_layer);
            C.k_cache_d = C.k_cache.as<uint8_t>();
            C.v_cache_d = C.v_cache.as<uint8_t>();
        }
        if (ik_host_) {
            if (h_ik_cache_) G9_CK(hipHostGetDevicePointer((void **) &C.ik_cache_d, h_ik_cache_, 0));
        } else {
            C.ik_cache.alloc((size_t) C.n_attn * ik_layer);
            C.ik_cache_d = C.ik_cache.as<uint8_t>();
        }

        C.streams.alloc((size_t) 3 * c_.n_embd * sizeof(float));
        C.cur.alloc((size_t) c_.n_embd * sizeof(float));
        C.shortcut.alloc((size_t) c_.n_embd * sizeof(float));
        C.tmp_embd.alloc((size_t) c_.n_embd * sizeof(float));
        int max_k = std::max(c_.n_embd, C.ff_loc);
        for (int ffd : c_.ffn_dense) max_k = std::max(max_k, ffd / n_cards_);
        C.q8_buf.alloc(q8_bytes(max_k));
        C.q8_sc.alloc(q8_bytes(c_.n_embd) * VX);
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
        if (r == 0) {
            const bool f16_def = (!C.L.empty() && C.L[0].wq) ? !Gemm::int8_path(*C.L[0].wq) : gfx900_def;
            pf_f16_ = env_on("G9_NEMO_PF_F16", f16_def);
        }
        const int U_f32 = pf_f16_ ? VX : U;
        const int U_gdp = (pf_f16_ && pf_gdp_) ? VX : U;
#ifdef G9_GFX900
        const int U_mqa = (pf_f16_ && mqa_v2_ && !kv_low) ? std::max(VX, mtp_ ? MTP_COLS : 1) : U;
#else
        const int U_mqa = U;
#endif
        const int dq_l = C.gdp_h_loc * c_.ssm_state;
        const int dk_l = dq_l * c_.ssm_householder;
        const int dv_l = C.gdp_inner_loc * c_.ssm_householder;
        // Persistent cross-phase buffers (in tight slim f16 mode, pf_emb aliases pf_phase_arena and pf_shortcut/pf_tmp shrink):
        const size_t sz_pf_emb = (size_t) U * c_.n_embd * sizeof(float);
        const bool alias_pf_emb = pf_slim_ && pf_slim_tight_ && pf_f16_;
        const bool shrink_pf_tmp = pf_slim_tight_ && pf_f16_ && (n_cards_ == 1 || (fused_ && pf_dev_xchg_));
        const int U_tmp = shrink_pf_tmp ? std::max({U_f32, U_gdp, mtp_ ? MTP_COLS : 1}) : U;
        const int U_sc  = (pf_slim_tight_ && pf_f16_) ? U_f32 : U;
        if (!alias_pf_emb) C.pf_emb.alloc(sz_pf_emb);
        C.pf_streams.alloc((size_t) U * 3 * c_.n_embd * sizeof(float));
        C.pf_cur.alloc((size_t) U * c_.n_embd * sizeof(float));
        C.pf_shortcut.alloc((size_t) U_sc * c_.n_embd * sizeof(float));
        C.pf_tmp.alloc((size_t) U_tmp * c_.n_embd * sizeof(float));
        if (o_.n_ctx > c_.idx_topk) {   // up to 16 tokens' scores at once, within 4 MiB (always one row)
            C.pf_score_rows = std::max(1, (int) std::min<size_t>(std::min(16, U), ((size_t) 4 << 20) / ((size_t) o_.n_ctx * sizeof(float))));
            C.pf_scores.alloc((size_t) C.pf_score_rows * o_.n_ctx * sizeof(float));
        }
        C.pf_ids.alloc((size_t) U * c_.n_expert_used * sizeof(int));
        C.pf_wts.alloc((size_t) U * c_.n_expert_used * sizeof(float));
        C.pf_grps.alloc((size_t) (U * c_.n_expert_used + c_.n_expert) * sizeof(NemoExpGrp));
        C.pf_ngrp.alloc(16);
        C.pf_exp_cnt.alloc((size_t) c_.n_expert * sizeof(int));
        const bool need_pf_h = pf_f16_ || pf_x16_;
        const int pf_out_w = std::max({
            C.conv_dim_loc + C.gdp_inner_loc,
            C.attn_h_loc * c_.head_dim + 2 * c_.head_dim + c_.idx_dim,
            max_k, c_.n_embd
        });
        if (need_pf_h) {
            C.pf_cur_h.alloc((size_t) U * c_.n_embd * sizeof(__half));
            C.pf_sc_h.alloc((size_t) U * c_.n_embd * sizeof(__half));
            C.pf_tmp_h.alloc((size_t) U * c_.n_embd * sizeof(__half));
        }

        // Phase-exclusive buffer sizes (GDP mixer vs Sparse-MQA mixer vs MoE FFN vs Dense FFN):
        const size_t sz_pf_q          = (size_t) U_gdp * dq_l * sizeof(float);
        const size_t sz_pf_k          = (size_t) U_gdp * dk_l * sizeof(float);
        const size_t sz_pf_v          = (size_t) U_gdp * dv_l * sizeof(float);
        const size_t sz_pf_mixed      = (size_t) U * C.conv_dim_loc * sizeof(float);
        const size_t sz_pf_gate       = (size_t) U_gdp * C.gdp_inner_loc * sizeof(float);
        const size_t sz_pf_alpha      = (size_t) U * C.gdp_h_loc * sizeof(float);
        const size_t sz_pf_beta       = (size_t) U * C.gdp_h_loc * c_.ssm_householder * sizeof(float);
        const size_t sz_pf_gdp_out    = (size_t) U * C.gdp_inner_loc * sizeof(float);
        const size_t sz_pf_ab_h       = need_pf_h ? (size_t) U * 4 * C.gdp_h_loc * sizeof(__half) : 0;
        const size_t sz_pf_gdp_out_h  = need_pf_h ? (size_t) U * C.gdp_inner_loc * sizeof(__half) : 0;
        const size_t sz_pf_out_h_gdp  = need_pf_h ? (size_t) U * (C.conv_dim_loc + C.gdp_inner_loc) * sizeof(__half) : 0;

        const size_t sz_pf_aq         = (size_t) U_mqa * C.attn_h_loc * c_.head_dim * sizeof(float);
        const size_t sz_pf_ak         = (size_t) U_mqa * c_.head_dim * sizeof(float);
        const size_t sz_pf_av         = (size_t) U_mqa * c_.head_dim * sizeof(float);
        const size_t sz_pf_aout       = (size_t) U_mqa * C.attn_h_loc * c_.head_dim * sizeof(float);
        const size_t sz_pf_ik         = (size_t) U * c_.idx_dim * sizeof(float);
        const size_t sz_pf_qn         = (size_t) U * c_.n_embd * sizeof(float);
        const size_t sz_pf_iq         = (size_t) U * c_.idx_heads * c_.idx_dim * sizeof(float);
        const size_t sz_pf_iw         = (size_t) U * c_.idx_heads * sizeof(float);
        const size_t sz_pf_topk_all   = (size_t) U * c_.idx_topk * sizeof(int);
        const size_t sz_pf_aout_h     = need_pf_h ? (size_t) U * C.attn_h_loc * c_.head_dim * sizeof(__half) : 0;
        const size_t sz_pf_out_h_mqa  = need_pf_h ? (size_t) U * (C.attn_h_loc * c_.head_dim + 2 * c_.head_dim + c_.idx_dim) * sizeof(__half) : 0;

        const size_t sz_pf_rlogits    = (size_t) U_f32 * c_.n_expert * sizeof(float);
        const int U_lat_in_f32        = (shard_lat_down_ && comm_) ? U : U_f32;
        const int U_lat_norm_f32      = (shard_lat_down_ && !comm_ && !(fused_ && pf_dev_xchg_)) ? U : U_f32;
        const size_t sz_pf_lat_in     = (size_t) U_lat_in_f32 * c_.moe_latent * sizeof(float);
        const size_t sz_pf_moe_h      = pf_f16_
            ? std::max((size_t) U * c_.n_expert_used * C.ff_loc * sizeof(__half),
                       (size_t) VX * c_.n_expert_used * C.ff_loc * sizeof(float))
            : (size_t) U * c_.n_expert_used * C.ff_loc * sizeof(float);
        const size_t sz_pf_moe_part   = (size_t) U * c_.n_expert_used * c_.moe_latent * sizeof(float);
        const size_t sz_pf_lat_sum    = (size_t) U * c_.moe_latent * sizeof(float);
        const size_t sz_pf_lat_norm   = (size_t) U_lat_norm_f32 * c_.moe_latent * sizeof(float);
        const size_t sz_pf_sh_h       = (size_t) U_f32 * C.ff_loc * sizeof(float);
        const size_t sz_pf_sh_out     = (size_t) U_f32 * c_.n_embd * sizeof(float);
        const size_t sz_pf_lat_up     = (size_t) U_f32 * c_.n_embd * sizeof(float);
        const size_t sz_pf_rlogits_h  = need_pf_h ? (size_t) U * c_.n_expert * sizeof(__half) : 0;
        const size_t sz_pf_lat_in_h   = need_pf_h ? (size_t) U * c_.moe_latent * sizeof(__half) : 0;
        const size_t sz_pf_lat_sum_h  = need_pf_h ? (size_t) U * c_.moe_latent * sizeof(__half) : 0;
        const size_t sz_pf_lat_norm_h = need_pf_h ? (size_t) U * c_.moe_latent * sizeof(__half) : 0;
        const size_t sz_pf_sh_out_h   = need_pf_h ? (size_t) U * c_.n_embd * sizeof(__half) : 0;
        const size_t sz_pf_lat_up_h   = need_pf_h ? (size_t) U * c_.n_embd * sizeof(__half) : 0;
        const size_t sz_pf_out_h_moe  = need_pf_h ? (size_t) U * C.ff_loc * sizeof(__half) : 0;

        const size_t sz_pf_dense_h    = (size_t) U_f32 * max_k * sizeof(float);
        const size_t sz_pf_out_h_dns  = need_pf_h ? (size_t) U * max_k * sizeof(__half) : 0;
        const size_t sz_pf_out_h_max  = need_pf_h ? (size_t) U * pf_out_w * sizeof(__half) : 0;

        if (!pf_slim_) {
            // Default (G9_NEMO_PF_SLIM=0): 100% untouched individual allocations.
            C.pf_q.alloc(sz_pf_q);
            C.pf_k.alloc(sz_pf_k);
            C.pf_v.alloc(sz_pf_v);
            C.pf_mixed.alloc(sz_pf_mixed);
            C.pf_gate.alloc(sz_pf_gate);
            C.pf_alpha.alloc(sz_pf_alpha);
            C.pf_beta.alloc(sz_pf_beta);
            C.pf_gdp_out.alloc(sz_pf_gdp_out);
            C.pf_aq.alloc(sz_pf_aq);
            C.pf_ak.alloc(sz_pf_ak);
            C.pf_av.alloc(sz_pf_av);
            C.pf_aout.alloc(sz_pf_aout);
            C.pf_ik.alloc(sz_pf_ik);
            C.pf_qn.alloc(sz_pf_qn);
            C.pf_iq.alloc(sz_pf_iq);
            C.pf_iw.alloc(sz_pf_iw);
            C.pf_topk_all.alloc(sz_pf_topk_all);
            C.pf_dense_h.alloc(sz_pf_dense_h);
            C.pf_rlogits.alloc(sz_pf_rlogits);
            C.pf_lat_in.alloc(sz_pf_lat_in);
            C.pf_moe_h.alloc(sz_pf_moe_h);
            C.pf_moe_part.alloc(sz_pf_moe_part);
            C.pf_lat_sum.alloc(sz_pf_lat_sum);
            C.pf_lat_norm.alloc(sz_pf_lat_norm);
            C.pf_sh_h.alloc(sz_pf_sh_h);
            C.pf_sh_out.alloc(sz_pf_sh_out);
            C.pf_lat_up.alloc(sz_pf_lat_up);
            if (need_pf_h) {
                C.pf_out_h.alloc(sz_pf_out_h_max);
                C.pf_ab_h.alloc(sz_pf_ab_h);
                C.pf_gdp_out_h.alloc(sz_pf_gdp_out_h);
                C.pf_aout_h.alloc(sz_pf_aout_h);
                C.pf_rlogits_h.alloc(sz_pf_rlogits_h);
                C.pf_lat_in_h.alloc(sz_pf_lat_in_h);
                C.pf_lat_sum_h.alloc(sz_pf_lat_sum_h);
                C.pf_lat_norm_h.alloc(sz_pf_lat_norm_h);
                C.pf_sh_out_h.alloc(sz_pf_sh_out_h);
                C.pf_lat_up_h.alloc(sz_pf_lat_up_h);
            }
        } else {
            // G9_NEMO_PF_SLIM=1: single 256-byte-aligned phase arena sized to max(gdp, mqa, moe, dense).
            // Each phase starts pf_out_h at offset 0 (bounded by that phase's width) followed by its exclusive scratch.
            auto phase_sum = [](std::initializer_list<size_t> xs) {
                size_t tot = 0;
                for (size_t x : xs) tot += nemo_align256(x);
                return tot;
            };
            const size_t gdp_bytes = phase_sum({sz_pf_out_h_gdp, sz_pf_q, sz_pf_k, sz_pf_v, sz_pf_mixed, sz_pf_gate,
                                                sz_pf_alpha, sz_pf_beta, sz_pf_gdp_out, sz_pf_ab_h, sz_pf_gdp_out_h});
            const size_t mqa_bytes = phase_sum({sz_pf_out_h_mqa, sz_pf_aq, sz_pf_ak, sz_pf_av, sz_pf_aout, sz_pf_ik,
                                                sz_pf_qn, sz_pf_iq, sz_pf_iw, sz_pf_topk_all, sz_pf_aout_h});
            const size_t moe_bytes = phase_sum({sz_pf_out_h_moe, sz_pf_rlogits, sz_pf_lat_in, sz_pf_moe_h, sz_pf_moe_part,
                                                sz_pf_lat_sum, sz_pf_lat_norm, sz_pf_sh_h, sz_pf_sh_out, sz_pf_lat_up,
                                                sz_pf_rlogits_h, sz_pf_lat_in_h, sz_pf_lat_sum_h, sz_pf_lat_norm_h,
                                                sz_pf_sh_out_h, sz_pf_lat_up_h});
            const size_t dns_bytes = phase_sum({sz_pf_out_h_dns, sz_pf_dense_h});
            const size_t emb_alias_bytes = alias_pf_emb ? nemo_align256(sz_pf_emb) : 0;
            const size_t arena_bytes = std::max({gdp_bytes, mqa_bytes, moe_bytes, dns_bytes, nemo_align256(sz_pf_out_h_max), emb_alias_bytes});
            C.pf_phase_unaliased_bytes = (alias_pf_emb ? sz_pf_emb : 0) + sz_pf_out_h_max +
                sz_pf_q + sz_pf_k + sz_pf_v + sz_pf_mixed + sz_pf_gate + sz_pf_alpha + sz_pf_beta + sz_pf_gdp_out + sz_pf_ab_h + sz_pf_gdp_out_h +
                sz_pf_aq + sz_pf_ak + sz_pf_av + sz_pf_aout + sz_pf_ik + sz_pf_qn + sz_pf_iq + sz_pf_iw + sz_pf_topk_all + sz_pf_aout_h +
                sz_pf_rlogits + sz_pf_lat_in + sz_pf_moe_h + sz_pf_moe_part + sz_pf_lat_sum + sz_pf_lat_norm + sz_pf_sh_h + sz_pf_sh_out + sz_pf_lat_up +
                sz_pf_rlogits_h + sz_pf_lat_in_h + sz_pf_lat_sum_h + sz_pf_lat_norm_h + sz_pf_sh_out_h + sz_pf_lat_up_h +
                sz_pf_dense_h;
            C.pf_phase_arena.alloc(arena_bytes);
            uint8_t * const base = C.pf_phase_arena.as<uint8_t>();
            auto place = [&](size_t & off, NemoScratchBuf & b, size_t sz) {
                if (sz) b.alias(base, off, sz);
                off += nemo_align256(sz);
            };
            if (alias_pf_emb) C.pf_emb.alias(base, 0, sz_pf_emb);
            if (need_pf_h) C.pf_out_h.alias(base, 0, sz_pf_out_h_max);
            // GDP phase layout
            {
                size_t off = nemo_align256(sz_pf_out_h_gdp);
                place(off, C.pf_q, sz_pf_q);
                place(off, C.pf_k, sz_pf_k);
                place(off, C.pf_v, sz_pf_v);
                place(off, C.pf_mixed, sz_pf_mixed);
                place(off, C.pf_gate, sz_pf_gate);
                place(off, C.pf_alpha, sz_pf_alpha);
                place(off, C.pf_beta, sz_pf_beta);
                place(off, C.pf_gdp_out, sz_pf_gdp_out);
                place(off, C.pf_ab_h, sz_pf_ab_h);
                place(off, C.pf_gdp_out_h, sz_pf_gdp_out_h);
            }
            // Sparse-MQA phase layout
            {
                size_t off = nemo_align256(sz_pf_out_h_mqa);
                place(off, C.pf_aq, sz_pf_aq);
                place(off, C.pf_ak, sz_pf_ak);
                place(off, C.pf_av, sz_pf_av);
                place(off, C.pf_aout, sz_pf_aout);
                place(off, C.pf_ik, sz_pf_ik);
                place(off, C.pf_qn, sz_pf_qn);
                place(off, C.pf_iq, sz_pf_iq);
                place(off, C.pf_iw, sz_pf_iw);
                place(off, C.pf_topk_all, sz_pf_topk_all);
                place(off, C.pf_aout_h, sz_pf_aout_h);
            }
            // MoE FFN phase layout
            {
                size_t off = nemo_align256(sz_pf_out_h_moe);
                place(off, C.pf_rlogits, sz_pf_rlogits);
                place(off, C.pf_lat_in, sz_pf_lat_in);
                place(off, C.pf_moe_h, sz_pf_moe_h);
                place(off, C.pf_moe_part, sz_pf_moe_part);
                place(off, C.pf_lat_sum, sz_pf_lat_sum);
                place(off, C.pf_lat_norm, sz_pf_lat_norm);
                place(off, C.pf_sh_h, sz_pf_sh_h);
                place(off, C.pf_sh_out, sz_pf_sh_out);
                place(off, C.pf_lat_up, sz_pf_lat_up);
                place(off, C.pf_rlogits_h, sz_pf_rlogits_h);
                place(off, C.pf_lat_in_h, sz_pf_lat_in_h);
                place(off, C.pf_lat_sum_h, sz_pf_lat_sum_h);
                place(off, C.pf_lat_norm_h, sz_pf_lat_norm_h);
                place(off, C.pf_sh_out_h, sz_pf_sh_out_h);
                place(off, C.pf_lat_up_h, sz_pf_lat_up_h);
            }
            // Dense FFN phase layout
            {
                size_t off = nemo_align256(sz_pf_out_h_dns);
                place(off, C.pf_dense_h, sz_pf_dense_h);
            }
        }

        if (vmax_) {
            const size_t G = C.n_gdp;
            C.v_logits.alloc((size_t) vmax_ * C.v_loc * sizeof(float));
            C.v_hist.alloc(G * vmax_ * C.conv_dim_loc * sizeof(float));
            C.v_alpha.alloc(G * vmax_ * C.gdp_h_loc * sizeof(float));
            C.v_beta.alloc(G * vmax_ * C.gdp_h_loc * c_.ssm_householder * sizeof(float));
            C.v_bak_conv.alloc(C.conv_state.n);
            C.v_bak_ssm.alloc(C.ssm_state.n);
            std::vector<NemoGdpRef> ref;
            for (const auto & lr : C.L) if (lr.is_recr) ref.push_back({lr.ssm_conv1d, lr.ssm_a, lr.ssm_dt_b});
            C.v_ref.alloc(ref.size() * sizeof(NemoGdpRef));
            if (!ref.empty()) G9_CK(hipMemcpy(C.v_ref.p, ref.data(), C.v_ref.n, hipMemcpyHostToDevice));
        }
        if (vmax_ || mtp_) {
            C.v_q8.alloc(q8_bytes(mtp_ ? std::max(max_k, 2 * c_.n_embd) : max_k) * std::max(vmax_, mtp_ ? MTP_COLS : 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_top, h_top_[r], 0));
        }
        if (mtp_) {
            if (kv_host_) {
                if (h_mt_kc_) G9_CK(hipHostGetDevicePointer((void **) &C.mt_kc_d, h_mt_kc_, 0));
                if (h_mt_vc_) G9_CK(hipHostGetDevicePointer((void **) &C.mt_vc_d, h_mt_vc_, 0));
            } else {
                C.mt_kc.alloc(kv_layer);
                C.mt_vc.alloc(kv_layer);
                C.mt_kc_d = C.mt_kc.as<uint8_t>();
                C.mt_vc_d = C.mt_vc.as<uint8_t>();
            }
            if (ik_host_) {
                if (h_mt_ikc_) G9_CK(hipHostGetDevicePointer((void **) &C.mt_ikc_d, h_mt_ikc_, 0));
            } else {
                C.mt_ikc.alloc(ik_layer);
                C.mt_ikc_d = C.mt_ikc.as<uint8_t>();
            }
            C.mt_h.alloc((size_t) mtp_->cap * c_.n_embd * sizeof(float));
            C.mt_hin.alloc((size_t) c_.n_embd * sizeof(float));
            C.mt_eh.alloc((size_t) MTP_COLS * 2 * c_.n_embd * sizeof(float));
            C.mt_x.alloc((size_t) MTP_COLS * c_.n_embd * sizeof(float));
            C.mt_logits.alloc((size_t) C.v_loc * sizeof(float));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_mt_emb, mtp_->h_emb, 0));
        }

        if (kv_low) {
            KvRotorCache k;
            k.type = o_.kv_type; k.D = c_.head_dim; k.n_kvh = 1;
            k.p.n_sink = NEMO_KV_SINK; k.p.n_recent = NEMO_KV_RECENT; k.p.n_ring = NEMO_KV_RING;
            const size_t win = kv_rotor_window_bytes(k);   // K or V of a layer
            const int n_kv = C.n_attn + (mtp_ ? 1 : 0);
            C.k_win.alloc(n_kv * win);
            C.v_win.alloc(n_kv * win);
            for (int a = 0; a < n_kv; ++a) {
                const bool mt = a == C.n_attn;
                k.p.seed = a;
                k.k = mt ? C.mt_kc_d : C.k_cache_d + a * kv_layer;
                k.v = mt ? C.mt_vc_d : C.v_cache_d + a * kv_layer;
                k.kf = (uint16_t *) (C.k_win.as<uint8_t>() + a * win);
                k.vf = (uint16_t *) (C.v_win.as<uint8_t>() + a * win);
                C.kvr.push_back(k);
            }
            C.kv_nch = kv_rotor_chunks(k, C.attn_h_loc, std::min(o_.n_ctx, c_.idx_topk));
            C.kv_part.alloc(kv_rotor_part_bytes(k, C.attn_h_loc, C.kv_nch));
        }

        const size_t n_moe_all = C.n_moe + (mtp_ ? 1 : 0);
        C.d_up_ptrs.alloc(n_moe_all * c_.n_expert * sizeof(uint8_t *));
        C.d_dn_ptrs.alloc(n_moe_all * c_.n_expert * sizeof(uint8_t *));
        if (r == 0) {
            G9_CK(hipEventCreateWithFlags(&C.ev_ids, hipEventDisableTiming));
            C.d_hits.alloc(n_moe_all * c_.n_expert * sizeof(uint32_t));
            G9_CK(hipMemset(C.d_hits.p, 0, C.d_hits.n));
        }

        G9_CK(hipHostGetDevicePointer((void **) &C.d_emb_pin, h_emb_pin_, 0));
        if (fused_) {
            G9_CK(hipHostGetDevicePointer((void **) &C.d_xchg_mine, h_xchg_[r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_xchg_other, h_xchg_[1 - r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_flag_mine, h_flag_[r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_flag_other, h_flag_[1 - r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_xchg_err, h_xchg_err_, 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_pf_mine, h_pf_xchg_[r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_pf_other, h_pf_xchg_[1 - r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_pf_fm, h_pf_flag_[r], 0));
            G9_CK(hipHostGetDevicePointer((void **) &C.d_pf_fo, h_pf_flag_[1 - r], 0));
            int wall_khz = 25000;
            (void) hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, C.dev);
            C.wait_lim = (unsigned long long) std::max(1000, wall_khz) * 10000ULL;
        }
    }

    // The room for experts is that of the card with the least left, so that every card holds the same ones (one ExpState, one set of
    // swaps). Ranks on one card (G9_ALLOW_DUP_DEVS) share what it has
    size_t min_free = SIZE_MAX;
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        size_t fr = 0, tot = 0;
        G9_CK(hipMemGetInfo(&fr, &tot));
        min_free = std::min(min_free, fr / (size_t) std::count(devs.begin(), devs.end(), devs_[r]));
    }

    // ---- Build Bundled MXFP4 (+ optional Zone-0 HQ) HBM2 + Zero-Copy GTT ExpCache ----
    // The MTP block's experts are one more layer of it, the last: they get uniform HBM2 slots, fractional HBM2 slots
    // (G9_NEMO_MTP_HBM_FRAC / G9_NEMO_MTP_HBM_EXPS, auto-64 in tight mode), or none (G9_NEMO_MTP_GTT=1).
    const int n_trunk = card_[0]->n_moe, n_moe = n_trunk + (mtp_ ? 1 : 0);
    const int mtp_hbm_cap = mtp_ ? rcfg.resolve_mtp_hbm_cap(c_.n_expert, c_.n_expert_used) : -1;
    const int n_pool = (mtp_ && mtp_hbm_cap == 0) ? n_trunk : n_moe;   // layers with HBM2 slots
    const int ff_loc = card_[0]->ff_loc;
    const size_t up_b = mx4_mat_bytes(c_.moe_latent, ff_loc);
    const size_t dn_b = mx4_mat_bytes(ff_loc, c_.moe_latent);
    const size_t slab_b = up_b + dn_b;
    const size_t total_exp_b = (size_t) n_pool * c_.n_expert * slab_b;
    const bool staged = env_on("G9_NEMO_HOST_STAGE", false);
    if (staged && (!comm_ || !comm_->host_sync()))
        throw std::runtime_error("Nemo host staging requires a host-synchronized split, e.g. G9_RSPLIT=0,1 G9_COMM_HOST_SYNC=1");
    const size_t exp_margin = rcfg.exp_margin_bytes();
    size_t hbm_budget = env_bytes_pct(min_free, total_exp_b, exp_margin);
    const size_t room = min_free > exp_margin ? min_free - exp_margin : 0;
    if (comm_ && !(n_cards_ == 2 && comm_->graph_safe())) {   // G9_EXP_CACHE_PCT / _GB may ask for more than the cards have (two cards or one: as asked)
        if (std::min(hbm_budget, total_exp_b) > room)
            fprintf(stderr, "nemochonk: G9_EXP_CACHE_PCT / _GB asks for %.2f GiB of experts a rank, the card with the least memory has room for %.2f\n",
                    (double) std::min(hbm_budget, total_exp_b) / (double) (1ULL << 30), (double) room / (double) (1ULL << 30));
        hbm_budget = std::min(hbm_budget, room);
    }
    // verify_n's staging slots come out of the experts' room, so the margin stays whole. With G9_EXP_CACHE_PCT / _GB the experts get what
    // was asked, and the slots what is left of the room. None when every trunk expert is in HBM2
    if (staged) {
        hbm_budget = nemo_stage_budget(min_free, hbm_budget, total_exp_b,
                                       (size_t) c_.n_expert * slab_b, n_pool < n_moe);
    }
    int stage_slots = 0;
    const bool want_verify_stage = vmax_ > 1 && vmax_ * c_.n_expert_used <= 256;
    const bool want_pf_stage = pf_stage_gtt_ && pf_moe_dev_;
    auto given = [](const char * n) { const char * e = getenv(n); return e && *e; };
    const bool explicit_exp_cap = given("G9_EXP_CACHE_PCT") || given("G9_EXP_CACHE_GB");
    size_t extra_room = room > hbm_budget ? (room - hbm_budget) : 0;
    if (!staged && (want_verify_stage || want_pf_stage) && env_on("G9_NEMO_STAGE_GTT", true) && std::min(hbm_budget, total_exp_b) < total_exp_b) {
        const size_t max_stage_cap = pf_slim_tight_ ? (size_t) NEMO_TIGHT_STAGE_CAP : (size_t) STAGE_SLOTS;
        const size_t max_need = want_pf_stage
            ? max_stage_cap
            : (size_t) (vmax_ * c_.n_expert_used / 2);
        const size_t want = std::min<size_t>({max_stage_cap, max_need, STAGE_BYTES / slab_b});
        if (explicit_exp_cap) {
            stage_slots = (int) std::min(want, extra_room / slab_b);
            extra_room -= (size_t) stage_slots * slab_b;
        } else if (want * slab_b <= hbm_budget / STAGE_ROOM_DIV) {
            stage_slots = (int) want;
            hbm_budget -= want * slab_b;
        }
        fprintf(stderr, "nemochonk: GTT staging: %d slots, %.1f MiB HBM2 a card, for multi-use cold experts%s\n", stage_slots,
                (double) ((size_t) stage_slots * slab_b) / (double) (1 << 20), stage_slots ? "" : " (no room)");
    }
    exp_ = std::make_unique<ExpState>();
    ExpState & X = *exp_;
    X.cfg = exp_cache_cfg_from(getenv);
    if (!getenv("G9_EXP_LOOKAHEAD")) X.cfg.lookahead = true;  // default on for NemoChonk (+14.5% cold decode, 0 VRAM, graph-safe)
    if (staged) X.cfg.promote_every = 0;  // immutable slot assignment
    // Reserve HBM2 staging slabs for async DMA swap overlap (G9_EXP_ASYNC=1) + Markov lookahead (G9_EXP_LOOKAHEAD=1)
    int swap_stage_cap = 0;
    if (!staged && X.cfg.async_swap && X.cfg.promote_every > 0 && std::min(hbm_budget, total_exp_b) < total_exp_b) {
        const int want_base = X.cfg.lookahead ? std::max(X.cfg.max_swaps, X.cfg.lookahead_slots) : X.cfg.max_swaps;
        const int max_sw_cap = pf_slim_tight_ ? NEMO_TIGHT_SWAP_CAP : (X.cfg.lookahead ? 16 : 8);
        const size_t want_sw = (size_t) std::max(1, std::min(want_base, max_sw_cap));
        const size_t frac_div = X.cfg.lookahead ? 32 : 64;
        if (want_sw * slab_b <= hbm_budget / frac_div) {
            swap_stage_cap = (int) want_sw;
            hbm_budget -= want_sw * slab_b;
        }
    }
    // Reserve dedicated HBM2 oracle prefetch slots (contiguous at tail of hbm_pool) when HBM2 self-speculation + oracle prefetch are on
    int oracle_cap = 0;
    if ((hbm_draft_cfg_.enabled || hbm_mtp_ || hbm_adapt_.cfg.enabled) && hbm_draft_cfg_.oracle_prefetch && hbm_draft_cfg_.oracle_slots > 0 &&
        !staged && !X.cfg.cpu_tier && std::min(hbm_budget, total_exp_b) < total_exp_b) {
        const size_t want_or = (size_t) hbm_draft_cfg_.oracle_slots;
        if (explicit_exp_cap) {
            oracle_cap = (int) std::min(want_or, extra_room / slab_b);
            extra_room -= (size_t) oracle_cap * slab_b;
        } else {
            const size_t max_or = (hbm_budget / 16) / slab_b;
            oracle_cap = (int) std::min(want_or, max_or);
            hbm_budget -= (size_t) oracle_cap * slab_b;
        }
    }
    X.n_moe = n_moe;
    X.n_exp = c_.n_expert;
    X.layer_idx = card_[0]->moe_layer;
    if (mtp_) X.layer_idx.push_back(mil);

    // The experts' use in earlier runs (G9_EXP_PROFILE): the initial scores, and which experts start in HBM2
    ExpProfile prof;
    bool have_prof = false;
    if (!X.cfg.profile.empty()) {
        const char * path = X.cfg.profile.c_str();
        std::string why;
        const ExpProfileRead rd = exp_profile_read(X.cfg.profile, prof, &why);
        if (rd == ExpProfileRead::ok) why = exp_profile_mismatch(prof, X.layer_idx, std::vector<int>((size_t) n_moe, c_.n_expert));
        have_prof = rd == ExpProfileRead::ok && why.empty();
        if (rd == ExpProfileRead::missing) fprintf(stderr, "nemochonk: no expert profile at %s yet: starting cold\n", path);
        else if (!have_prof)
            fprintf(stderr, "nemochonk: warning: expert profile %s ignored: %s%s\n", path, why.c_str(),
                    rd == ExpProfileRead::ok && X.cfg.profile_save ? " (replaced by this model's on exit; G9_EXP_PROFILE_SAVE=0 keeps it)" : "");
    }
    if (!have_prof) prof.score.assign((size_t) n_moe, std::vector<float>((size_t) c_.n_expert, 0.0f));

    // Optional Mixed-Quant HBM2 Hot-Expert Tier overlay GGUF (G9_NEMO_HQ_HBM=<overlay.gguf>)
    GGUFFile hqf;
    std::vector<NemoExpQuant> hq_up_qts((size_t) n_moe, NEMO_EXP_QT_MXFP4);
    std::vector<NemoExpQuant> hq_dn_qts((size_t) n_moe, NEMO_EXP_QT_MXFP4);
    std::vector<const TensorInfo *> hq_up_ti((size_t) n_moe, nullptr);
    std::vector<const TensorInfo *> hq_dn_ti((size_t) n_moe, nullptr);
    bool any_hq_overlay = false;
    if (hq_cfg.enabled()) {
        if (staged) {
            fprintf(stderr, "nemochonk: warning: G9_NEMO_HQ_HBM ignored under G9_NEMO_HOST_STAGE=1\n");
        } else {
            hqf.open(hq_cfg.overlay_path);
            auto map_hq_type = [](ggml_type t) -> NemoExpQuant {
                switch (t) {
                    case GGML_TYPE_Q5_K: return NEMO_EXP_QT_Q5_K;
                    case GGML_TYPE_Q6_K: return NEMO_EXP_QT_Q6_K;
                    case GGML_TYPE_Q8_0: return NEMO_EXP_QT_Q8_0;
                    default:             return NEMO_EXP_QT_MXFP4;
                }
            };
            for (int m = 0; m < n_moe; ++m) {
                const std::string p = "blk." + std::to_string(X.layer_idx[m]) + ".";
                const TensorInfo * tu = hqf.find(p + "ffn_up_exps.weight");
                const TensorInfo * td = hqf.find(p + "ffn_down_exps.weight");
                if (tu && tu->ne[0] == c_.moe_latent && tu->ne[1] == ff_full && tu->ne[2] == c_.n_expert) {
                    const NemoExpQuant qt = map_hq_type(tu->type);
                    if (qt != NEMO_EXP_QT_MXFP4) { hq_up_qts[(size_t) m] = qt; hq_up_ti[(size_t) m] = tu; any_hq_overlay = true; }
                }
                if (td && td->ne[0] == ff_full && td->ne[1] == c_.moe_latent && td->ne[2] == c_.n_expert) {
                    const NemoExpQuant qt = map_hq_type(td->type);
                    if (qt != NEMO_EXP_QT_MXFP4) { hq_dn_qts[(size_t) m] = qt; hq_dn_ti[(size_t) m] = td; any_hq_overlay = true; }
                }
            }
            if (!any_hq_overlay) {
                fprintf(stderr, "nemochonk: warning: G9_NEMO_HQ_HBM=%s has no matching Q5_K/Q6_K/Q8_0 MoE expert tensors; using 100%% MXFP4\n",
                        hq_cfg.overlay_path.c_str());
            }
        }
    }

    // Plan expert residency: Two-Zone HQ Tier (Zone 0 HQ + Zone 1 MXFP4 + Zone 2 GTT) OR Default 100%-MXFP4 path!
    const bool weighted = have_prof && X.cfg.profile_weight;
    NemoHqPoolPlan hq_plan;
    if (any_hq_overlay) {
        hq_plan = nemo_plan_hq_two_zone(n_moe, c_.n_expert, c_.moe_latent, ff_loc,
                                        hq_up_qts, hq_dn_qts, hbm_budget, hq_cfg,
                                        mtp_ ? n_trunk : -1, mtp_hbm_cap);
        hq_tier_on_ = hq_plan.active();
    }

    std::vector<std::vector<int>> order;
    std::vector<size_t> hbm_off, gtt_off;
    size_t gtt_slabs = 0;
    X.n_hq.assign((size_t) n_moe, 0);
    X.n_hbm.assign((size_t) n_moe, 0);
    X.is_hq.assign((size_t) n_moe * c_.n_expert, 0u);
    X.in_hbm.assign((size_t) n_moe * c_.n_expert, 0);
    X.slot_of.assign((size_t) n_moe * c_.n_expert, 0);
    X.score.reserve((size_t) n_moe * c_.n_expert);
    X.seen.assign((size_t) n_moe * c_.n_expert, 0u);
    X.h_hits.assign((size_t) n_moe * c_.n_expert, 0u);
    X.lookups.assign(n_moe, 0); X.hits.assign(n_moe, 0); X.swaps.assign(n_moe, 0);

    if (hq_tier_on_) {
        for (int m = 0; m < n_moe; ++m) {
            const NemoHqLayerPlan & lp = hq_plan.layers[(size_t) m];
            X.n_hq[(size_t) m] = lp.n_hq;
            X.n_hbm[(size_t) m] = lp.n_hq + lp.n_mx4_hbm;
            const int nhq = lp.n_hq, nhbm = X.n_hbm[(size_t) m], nc = lp.n_gtt;
            order.push_back(exp_hot_order(prof.score[m]));
            X.score.insert(X.score.end(), prof.score[m].begin(), prof.score[m].end());
            for (int i = 0; i < c_.n_expert; ++i) {
                const size_t id = (size_t) m * c_.n_expert + order[m][i];
                if (i < nhq) {
                    X.in_hbm[id] = 1; X.is_hq[id] = 1; X.slot_of[id] = i;
                } else if (i < nhbm) {
                    X.in_hbm[id] = 1; X.is_hq[id] = 0; X.slot_of[id] = i - nhq;
                } else {
                    X.in_hbm[id] = 0; X.is_hq[id] = 0; X.slot_of[id] = i - nhbm;
                }
            }
            X.spare_slot.push_back(nc);
            hbm_off.push_back(0);
            gtt_off.push_back(lp.gtt_slot_off);
            X.n_hq_tot += (size_t) nhq;
            X.n_hot += (size_t) nhbm;
            X.n_cold += (size_t) nc;
        }
        gtt_slabs = hq_plan.total_gtt_slabs;
    } else {
        // Default 100%-MXFP4 path: uniform or profile-weighted, respecting optional fractional MTP HBM2 cap!
        if (mtp_ && mtp_hbm_cap > 0) {
            const int mtp_nh = (int) std::min<size_t>((size_t) std::min(c_.n_expert, mtp_hbm_cap), hbm_budget / slab_b);
            const size_t mtp_b = (size_t) mtp_nh * slab_b;
            const size_t trunk_budget = hbm_budget > mtp_b ? (hbm_budget - mtp_b) : 0;
            const size_t trunk_max_b = (size_t) n_trunk * c_.n_expert * slab_b;
            if (weighted)
                X.n_hbm = exp_weighted_counts(std::vector<int>((size_t) n_trunk, c_.n_expert), std::vector<size_t>((size_t) n_trunk, slab_b),
                                              {prof.score.begin(), prof.score.begin() + n_trunk}, std::min(trunk_budget, trunk_max_b));
            else
                X.n_hbm.assign((size_t) n_trunk, (int) std::min<size_t>(c_.n_expert, trunk_budget / ((size_t) n_trunk * slab_b)));
            X.n_hbm.resize((size_t) n_moe, 0);
            X.n_hbm[(size_t) n_trunk] = mtp_nh;
        } else {
            if (weighted)
                X.n_hbm = exp_weighted_counts(std::vector<int>((size_t) n_pool, c_.n_expert), std::vector<size_t>((size_t) n_pool, slab_b),
                                              {prof.score.begin(), prof.score.begin() + n_pool}, std::min(hbm_budget, total_exp_b));
            else
                X.n_hbm.assign((size_t) n_pool, (int) std::min<size_t>(c_.n_expert, hbm_budget / ((size_t) n_pool * slab_b)));
            X.n_hbm.resize((size_t) n_moe, 0);
        }
        for (int m = 0; m < n_moe; ++m) {
            const int nh = X.n_hbm[m], nc = c_.n_expert - nh;
            order.push_back(exp_hot_order(prof.score[m]));
            X.score.insert(X.score.end(), prof.score[m].begin(), prof.score[m].end());
            for (int i = 0; i < c_.n_expert; ++i) {
                const size_t id = (size_t) m * c_.n_expert + order[m][i];
                X.in_hbm[id] = i < nh;
                X.slot_of[id] = i < nh ? i : i - nh;
            }
            X.spare_slot.push_back(nc);
            hbm_off.push_back(X.n_hot);
            gtt_off.push_back(gtt_slabs);
            X.n_hot += nh;
            X.n_cold += nc;
            gtt_slabs += nc + (nh > 0 && nc > 0 ? 1 : 0);
        }
    }
    mtp_hbm_experts_ = mtp_ ? X.n_hbm[(size_t) n_trunk] : 0;
    hq_experts_total_ = (int) X.n_hq_tot;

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
        C.hbm_off = hbm_off;
        C.gtt_off = gtt_off;
        C.hq_tier_on = hq_tier_on_;
        C.mx4_off_bytes.resize((size_t) n_moe, 0);
        if (hq_tier_on_) {
            C.hq_up_qt.resize((size_t) n_moe, NEMO_EXP_QT_MXFP4);
            C.hq_dn_qt.resize((size_t) n_moe, NEMO_EXP_QT_MXFP4);
            C.hq_up_bytes.resize((size_t) n_moe, 0);
            C.hq_dn_bytes.resize((size_t) n_moe, 0);
            C.hq_slab_bytes.resize((size_t) n_moe, 0);
            C.hq_up_rg_bytes.resize((size_t) n_moe, 0);
            C.hq_dn_rg_bytes.resize((size_t) n_moe, 0);
            C.hq_off_bytes.resize((size_t) n_moe, 0);
            for (int m = 0; m < n_moe; ++m) {
                const NemoHqLayerPlan & lp = hq_plan.layers[(size_t) m];
                C.hq_up_qt[(size_t) m] = lp.n_hq > 0 ? lp.up_qt : NEMO_EXP_QT_MXFP4;
                C.hq_dn_qt[(size_t) m] = lp.n_hq > 0 ? lp.dn_qt : NEMO_EXP_QT_MXFP4;
                C.hq_up_bytes[(size_t) m] = lp.hq_up_bytes;
                C.hq_dn_bytes[(size_t) m] = lp.hq_dn_bytes;
                C.hq_slab_bytes[(size_t) m] = lp.hq_slab_bytes;
                C.hq_up_rg_bytes[(size_t) m] = lp.hq_slab_bytes ? nemo_exp_rg_bytes(lp.up_qt, c_.moe_latent) : 0;
                C.hq_dn_rg_bytes[(size_t) m] = lp.hq_slab_bytes ? nemo_exp_rg_bytes(lp.dn_qt, ff_loc) : 0;
                C.hq_off_bytes[(size_t) m] = lp.hq_offset_bytes;
                C.mx4_off_bytes[(size_t) m] = lp.mx4_offset_bytes;
            }
            C.d_exp_qtype.alloc((size_t) n_moe * c_.n_expert);
        } else {
            for (int m = 0; m < n_moe; ++m) C.mx4_off_bytes[(size_t) m] = hbm_off[(size_t) m] * slab_b;
        }
        for (int nh : X.n_hbm) C.has_cold.push_back(nh < c_.n_expert);
        const int card_oracle_cap = (X.n_cold > 0) ? oracle_cap : 0;
        C.hbm_res_bytes = hq_tier_on_ ? hq_plan.total_hbm_bytes : (X.n_hot * slab_b);
        C.oracle_cap = card_oracle_cap;
        C.oracle_bytes = (size_t) card_oracle_cap * slab_b;
        C.hbm_bytes = C.hbm_res_bytes + C.oracle_bytes;
        if (stage_slots > 0) {
            C.stage_slots = stage_slots;
            C.stage_pool.alloc((size_t) stage_slots * slab_b);
            C.pf_stage_up.alloc((size_t) c_.n_expert * sizeof(uint8_t *));
            C.pf_stage_dn.alloc((size_t) c_.n_expert * sizeof(uint8_t *));
            if (want_verify_stage) {
                const int items = vmax_ * c_.n_expert_used;
                C.stage_up.alloc((size_t) items * sizeof(uint8_t *));
                C.stage_dn.alloc((size_t) items * sizeof(uint8_t *));
                C.stage_ids.alloc((size_t) items * sizeof(int));
                std::vector<int> own(items);
                for (int i = 0; i < items; ++i) own[i] = i;
                G9_CK(hipMemcpy(C.stage_ids.p, own.data(), C.stage_ids.n, hipMemcpyHostToDevice));
            }
        }
        if ((stage_slots > 0 && want_verify_stage) || (r == 0 && card_oracle_cap > 0)) {
            C.stage_cnt.alloc(4 * sizeof(unsigned long long));
            G9_CK(hipMemset(C.stage_cnt.p, 0, C.stage_cnt.n));
        }
        if (r == 0 && vmax_ > 1) {
            C.ver_grp_cnt.alloc(2 * sizeof(unsigned long long));
            G9_CK(hipMemset(C.ver_grp_cnt.p, 0, C.ver_grp_cnt.n));
        }
        if (C.hbm_bytes > 0) G9_CK(hipMalloc(&C.hbm_pool, C.hbm_bytes));
        if (swap_stage_cap > 0 && X.n_hot > X.n_hq_tot && X.n_cold > 0) {
            C.swap_stage_cap = swap_stage_cap;
            C.swap_stage.alloc((size_t) swap_stage_cap * slab_b);
            G9_CK(hipStreamCreateWithFlags(&C.copy_st, hipStreamNonBlocking));
            G9_CK(hipEventCreateWithFlags(&C.copy_ev, hipEventDisableTiming));
            G9_CK(hipEventCreateWithFlags(&C.comp_ev, hipEventDisableTiming));
        }
        if (C.oracle_cap > 0) {
            if (!C.copy_st) G9_CK(hipStreamCreateWithFlags(&C.copy_st, hipStreamNonBlocking));
            C.oracle_ev.resize((size_t) C.oracle_cap, nullptr);
            for (int i = 0; i < C.oracle_cap; ++i) G9_CK(hipEventCreateWithFlags(&C.oracle_ev[(size_t) i], hipEventDisableTiming));
            G9_CK(hipEventCreateWithFlags(&C.oracle_done_ev, hipEventDisableTiming));
        }
        if (staged && gtt_slabs > 0) {
            C.cold_width = c_.n_expert;
            C.cold_slot = X.slot_of;
            for (size_t i = 0; i < X.in_hbm.size(); ++i)
                if (X.in_hbm[i]) C.cold_slot[i] = -1;
            C.cold_store.reset(new uint8_t[gtt_slabs * slab_b]);
            C.gtt_host = C.cold_store.get();
            C.cold_device.alloc((size_t) c_.n_expert * slab_b);
            C.gtt_dev = C.cold_device.as<uint8_t>();
            G9_CK(hipMemsetAsync(C.gtt_dev, 0, C.cold_device.n, C.st));
            G9_CK(hipStreamSynchronize(C.st));
            const size_t bytes = C.batch * slab_b;
            G9_CK(hipHostMalloc(&C.transfer, bytes + (size_t) NEMO_SPEC_COLS * c_.n_expert_used * sizeof(int),
                                hipHostMallocDefault));
            C.routed = reinterpret_cast<int *>(C.transfer + bytes);
        } else if (gtt_slabs > 0) {
            G9_CK(hipHostMalloc(&C.gtt_host, gtt_slabs * slab_b, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocNonCoherent));
            G9_CK(hipHostGetDevicePointer((void **) &C.gtt_dev, C.gtt_host, 0));
        }
    }

    const int n_stat_pool = (mtp_ && mtp_hbm_cap >= 0) ? n_trunk : n_pool;
    const auto h_mm = std::minmax_element(X.n_hbm.begin(), X.n_hbm.begin() + n_stat_pool);
    const int h_min = *h_mm.first, h_max = *h_mm.second;
    size_t stage_bytes = (size_t) std::max(1, h_max) * slab_b;
    if (hq_tier_on_) {
        for (int m = 0; m < n_moe; ++m) {
            const NemoHqLayerPlan & lp = hq_plan.layers[(size_t) m];
            stage_bytes = std::max(stage_bytes, (size_t) lp.n_hq * lp.hq_slab_bytes);
            stage_bytes = std::max(stage_bytes, (size_t) lp.n_mx4_hbm * slab_b);
        }
    }
    std::vector<uint8_t> stage(staged && gtt_slabs ? 0 : stage_bytes);
    std::vector<uint8_t *> up_ptrs[G9_MAX_CARDS], dn_ptrs[G9_MAX_CARDS];
    std::vector<uint8_t> h_exp_qtype;
    if (hq_tier_on_) h_exp_qtype.assign((size_t) n_moe * c_.n_expert, 0u);
    for (int r = 0; r < n_cards_; ++r) {
        up_ptrs[r].resize((size_t) n_moe * c_.n_expert);
        dn_ptrs[r].resize((size_t) n_moe * c_.n_expert);
    }
    auto hq_raw_mat_bytes = [](NemoExpQuant qt, int64_t K, int64_t N) -> size_t {
        switch (qt) {
            case NEMO_EXP_QT_Q5_K: return (size_t) N * (size_t) (K / NEMO_RAW_Q5K_BLCK) * NEMO_RAW_Q5K_BYTES;
            case NEMO_EXP_QT_Q6_K: return (size_t) N * (size_t) (K / NEMO_RAW_Q6K_BLCK) * NEMO_RAW_Q6K_BYTES;
            case NEMO_EXP_QT_Q8_0: return (size_t) N * (size_t) (K / NEMO_RAW_Q8_0_BLCK) * NEMO_RAW_Q8_0_BYTES;
            default:               return (size_t) N * (size_t) (K / NEMO_RAW_MXFP4_BLCK) * NEMO_RAW_MXFP4_BYTES;
        }
    };
    for (int m = 0; m < n_moe; ++m) {
        const GGUFFile & mof = m < n_trunk ? f_ : mf;
        const std::string p = m < n_trunk ? "blk." + std::to_string(card_[0]->moe_layer[m]) + "." : mp;
        const int hq_m = X.n_hq[(size_t) m];
        const int h_m  = X.n_hbm[(size_t) m];
        const int mx4_m = h_m - hq_m;
        const std::vector<int> & ord = order[m];
        const TensorInfo & tu = mof.at(p + "ffn_up_exps.weight");
        const TensorInfo & td = mof.at(p + "ffn_down_exps.weight");
        if (tu.type != GGML_TYPE_MXFP4 || td.type != GGML_TYPE_MXFP4)
            throw std::runtime_error("nemochonk: expected MXFP4 experts in " + p);
        const uint8_t * raw_u = mof.data(tu);
        const uint8_t * raw_d = mof.data(td);
        const size_t raw_u_mat = (size_t) tu.ne[1] * (size_t) (tu.ne[0] / 32) * 17;
        const size_t raw_d_mat = (size_t) td.ne[1] * (size_t) (td.ne[0] / 32) * 17;

        const NemoExpQuant up_qt = hq_m > 0 ? hq_plan.layers[(size_t) m].up_qt : NEMO_EXP_QT_MXFP4;
        const NemoExpQuant dn_qt = hq_m > 0 ? hq_plan.layers[(size_t) m].dn_qt : NEMO_EXP_QT_MXFP4;
        const uint8_t * raw_hq_u = (hq_m > 0 && hq_up_ti[(size_t) m]) ? hqf.data(*hq_up_ti[(size_t) m]) : raw_u;
        const uint8_t * raw_hq_d = (hq_m > 0 && hq_dn_ti[(size_t) m]) ? hqf.data(*hq_dn_ti[(size_t) m]) : raw_d;
        const size_t raw_hq_u_mat = hq_m > 0 ? hq_raw_mat_bytes(up_qt, c_.moe_latent, ff_full) : 0;
        const size_t raw_hq_d_mat = hq_m > 0 ? hq_raw_mat_bytes(dn_qt, ff_full, c_.moe_latent) : 0;
        const size_t hq_up_b   = hq_m > 0 ? hq_plan.layers[(size_t) m].hq_up_bytes : 0;
        const size_t hq_slab_b = hq_m > 0 ? hq_plan.layers[(size_t) m].hq_slab_bytes : 0;
        const uint8_t hq_tag   = hq_m > 0 ? nemo_pack_exp_qtag(up_qt, dn_qt) : 0u;

        if (hq_tier_on_) {
            for (int i = 0; i < hq_m; ++i) {
                h_exp_qtype[(size_t) m * c_.n_expert + ord[i]] = hq_tag;
            }
        }

        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            const int row0 = r * ff_loc;
            const int k0 = r * ff_loc;
            // Zone 0: Pinned HQ Hot Experts (Q5_K / Q6_K / Q8_0)
            if (hq_m > 0) {
                uint8_t * buf = stage.data();
#pragma omp parallel for schedule(static)
                for (int i = 0; i < hq_m; ++i) {
                    const int e = ord[i];
                    uint8_t * dst = buf + (size_t) i * hq_slab_b;
                    if (up_qt == NEMO_EXP_QT_MXFP4)
                        repack_mxfp4_slice(raw_u + (size_t) e * raw_u_mat, c_.moe_latent, row0, 0, c_.moe_latent, ff_loc, dst);
                    else
                        nemo_repack_hq_slice(up_qt, raw_hq_u + (size_t) e * raw_hq_u_mat, c_.moe_latent, row0, 0, c_.moe_latent, ff_loc, dst);
                    if (dn_qt == NEMO_EXP_QT_MXFP4)
                        repack_mxfp4_slice(raw_d + (size_t) e * raw_d_mat, ff_full, 0, k0, ff_loc, c_.moe_latent, dst + hq_up_b);
                    else
                        nemo_repack_hq_slice(dn_qt, raw_hq_d + (size_t) e * raw_hq_d_mat, ff_full, 0, k0, ff_loc, c_.moe_latent, dst + hq_up_b);
                }
                G9_CK(hipMemcpy(C.hq_slot_ptr(m, 0), buf, (size_t) hq_m * hq_slab_b, hipMemcpyHostToDevice));
            }
            // Zone 1: Dynamic MXFP4 Warm Experts in HBM2
            for (int first = 0; first < mx4_m; ) {
                const int count = C.transfer ? std::min(C.batch, mx4_m - first) : mx4_m;
                uint8_t * buf = C.transfer ? C.transfer : stage.data();
#pragma omp parallel for schedule(static)
                for (int i = 0; i < count; ++i) {
                    const int e = ord[hq_m + first + i];
                    uint8_t * dst = buf + (size_t) i * slab_b;
                    repack_mxfp4_slice(raw_u + (size_t) e * raw_u_mat, c_.moe_latent, row0, 0, c_.moe_latent, ff_loc, dst);
                    repack_mxfp4_slice(raw_d + (size_t) e * raw_d_mat, ff_full, 0, k0, ff_loc, c_.moe_latent, dst + up_b);
                }
                if (C.transfer) {
                    G9_CK(hipMemcpyAsync(C.hbm_slot_ptr(m, first), buf, (size_t) count * slab_b,
                                         hipMemcpyHostToDevice, C.st));
                    G9_CK(hipStreamSynchronize(C.st));
                } else {
                    G9_CK(hipMemcpy(C.hbm_slot_ptr(m, first), buf, (size_t) count * slab_b, hipMemcpyHostToDevice));
                }
                first += count;
            }
            // Zone 2: Cold MXFP4 Experts in pinned GTT
            if (h_m < c_.n_expert) {
#pragma omp parallel for schedule(static)
                for (int i = h_m; i < c_.n_expert; ++i) {
                    const int e = ord[i];
                    uint8_t * dst = C.gtt_slot_host(m, i - h_m);
                    repack_mxfp4_slice(raw_u + (size_t) e * raw_u_mat, c_.moe_latent, row0, 0, c_.moe_latent, ff_loc, dst);
                    repack_mxfp4_slice(raw_d + (size_t) e * raw_d_mat, ff_full, 0, k0, ff_loc, c_.moe_latent, dst + up_b);
                }
            }
            for (int i = 0; i < c_.n_expert; ++i) {
                const size_t id = (size_t) m * c_.n_expert + ord[i];
                if (i < hq_m) {
                    uint8_t * base = C.hq_slot_ptr(m, i);
                    up_ptrs[r][id] = base;
                    dn_ptrs[r][id] = base + hq_up_b;
                } else if (i < h_m) {
                    uint8_t * base = C.hbm_slot_ptr(m, i - hq_m);
                    up_ptrs[r][id] = base;
                    dn_ptrs[r][id] = base + up_b;
                } else {
                    uint8_t * base = C.gtt_slot_dev(m, i - h_m);
                    up_ptrs[r][id] = base;
                    dn_ptrs[r][id] = base + up_b;
                }
            }
        }
    }
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        if (C.transfer) {
            G9_CK(hipMemcpyAsync(C.d_up_ptrs.p, up_ptrs[r].data(), up_ptrs[r].size() * sizeof(uint8_t *), hipMemcpyHostToDevice, C.st));
            G9_CK(hipMemcpyAsync(C.d_dn_ptrs.p, dn_ptrs[r].data(), dn_ptrs[r].size() * sizeof(uint8_t *), hipMemcpyHostToDevice, C.st));
            G9_CK(hipStreamSynchronize(C.st));
        } else {
            G9_CK(hipMemcpy(C.d_up_ptrs.p, up_ptrs[r].data(), up_ptrs[r].size() * sizeof(uint8_t *), hipMemcpyHostToDevice));
            G9_CK(hipMemcpy(C.d_dn_ptrs.p, dn_ptrs[r].data(), dn_ptrs[r].size() * sizeof(uint8_t *), hipMemcpyHostToDevice));
        }
        if (hq_tier_on_) {
            G9_CK(hipMemcpy(C.d_exp_qtype.p, h_exp_qtype.data(), h_exp_qtype.size(), hipMemcpyHostToDevice));
        }
    }
    const double t_exp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count();
    const std::string h_str = (h_min < h_max ? std::to_string(h_min) + ".." : std::string()) + std::to_string(h_max);
    size_t trunk_hot = 0;
    for (int m = 0; m < n_stat_pool; ++m) trunk_hot += (size_t) X.n_hbm[(size_t) m];
    const double hot_pct = 100.0 * (double) trunk_hot / ((double) n_stat_pool * c_.n_expert);
    const double hot_gib = (double) card_[0]->hbm_res_bytes / (double) (1ULL << 30);
    if (hq_tier_on_) {
        const NemoExpQuant sample_u = hq_plan.layers[0].up_qt;
        const NemoExpQuant sample_d = hq_plan.layers[0].dn_qt;
        fprintf(stderr, "nemochonk: Mixed-Quant HBM2 ExpCache (%s/%s Zone-0 HQ: %d/layer = %.2f GiB + Zone-1 MXFP4: %d total = %.2f GiB, %s/%d trunk in HBM2 = %.1f%%, %.2f GiB GTT/card, repacked in %.1f s, mv9=%d, graph=%d)\n",
                nemo_exp_quant_name(sample_u), nemo_exp_quant_name(sample_d),
                hq_plan.layers[0].n_hq, (double) hq_plan.total_hq_bytes / (double) (1ULL << 30),
                hq_plan.total_mx4_hbm_experts, (double) hq_plan.total_mx4_bytes / (double) (1ULL << 30),
                h_str.c_str(), c_.n_expert, hot_pct,
                (double) (gtt_slabs * slab_b) / (double) (1ULL << 30), t_exp, use_mv9_env ? 1 : 0, graphs_on() ? 1 : 0);
    } else if (gtt_slabs == 0)   // every expert fits: no pinned memory for them, and maybe_promote has nothing to swap
        fprintf(stderr, "nemochonk: MXFP4 ExpCache %s/%d experts/layer in HBM2 (%.1f%%), 0.00 GiB GTT, %.2f GiB HBM2/card, repacked in %.1f s (no swaps, mv9=%d, graph=%d)\n",
                h_str.c_str(), c_.n_expert, hot_pct, hot_gib, t_exp, use_mv9_env ? 1 : 0, graphs_on() ? 1 : 0);
    else
        fprintf(stderr, "nemochonk: MXFP4 ExpCache %s/%d experts/layer in HBM2 (%.1f%%), %.2f GiB HBM2 + %.2f GiB %s/card, repacked in %.1f s (promote=%d, max_swaps=%d, mv9=%d, graph=%d)\n",
                h_str.c_str(), c_.n_expert, hot_pct, hot_gib,
                (double) (gtt_slabs * slab_b) / (double) (1ULL << 30),
                staged ? "host staged" : "GTT", t_exp, X.cfg.promote_every, X.cfg.max_swaps, use_mv9_env ? 1 : 0, graphs_on() ? 1 : 0);
    if (router_bf16_layers_ > 0) {
        const double saved_mb = (double) ((size_t) router_bf16_layers_ * c_.n_embd * c_.n_expert * 2u) / (double) (1 << 20);
        fprintf(stderr, "nemochonk: G9_NEMO_ROUTER_BF16=%d: %d/%d MoE routers packed in BF16 (reclaimed %.1f MiB HBM2/card)\n",
                router_bf16_mode_, router_bf16_layers_, n_moe, saved_mb);
    }
    if (shard_lat_down_ || shard_lat_up_) {
        fprintf(stderr, "nemochonk: G9_NEMO_SHARD_LAT: sharded across %d cards (lat_down=%d, lat_up=%d)\n",
                n_cards_, shard_lat_down_ ? 1 : 0, shard_lat_up_ ? 1 : 0);
    }
    if (have_prof)
        fprintf(stderr, "nemochonk: warm start: the hottest experts of %s are in HBM2 (%s)\n", X.cfg.profile.c_str(),
                weighted ? "slots a layer by its need" : "the same number a layer");
    {
        const NemoCard & C = *card_[0];
        const double M = 1.0 / (1 << 20);
        {
            const size_t n_kv_l = (size_t) C.n_attn + (mtp_ ? 1 : 0);
            const size_t kv_rows_tot = n_kv_l * 2 * C.kv_layer_bytes;
            const size_t kv_hbm_rows = kv_host_ ? 0 : kv_rows_tot;
            const size_t win = C.k_win.n + C.v_win.n;
            const size_t f16 = n_kv_l * 2 * (size_t) o_.n_ctx * c_.head_dim * sizeof(__half);
            const size_t ik_f16 = n_kv_l * (size_t) o_.n_ctx * c_.idx_dim * sizeof(__half);
            const size_t ik_tot = n_kv_l * C.ik_layer_bytes;
            const size_t ik_hbm = ik_host_ ? 0 : ik_tot;
            const size_t ik_saved_hbm = ik_f16 - ik_hbm;
            fprintf(stderr, "nemochonk: KV cache %s [%s], %d layers%s x %d tokens, %zu B a row: %.1f MiB HBM2/card",
                    kv_name(o_.kv_type), kv_host_ ? "host" : "HBM2", C.n_attn, mtp_ ? " + MTP" : "", o_.n_ctx,
                    kv_rotor_row_bytes(o_.kv_type, c_.head_dim), (double) (kv_hbm_rows + win) * M);
            if (kv_host_)
                fprintf(stderr, " + %.1f MiB shared host (saved %.1f MiB HBM2/card)",
                        (double) kv_rows_tot * M, (double) kv_rows_tot * M);
            if (kv_low)
                fprintf(stderr, " (%.1f MiB fp16 window in HBM2: first %d + last %d tokens; fp16 rows would take %.1f MiB)",
                        (double) win * M, NEMO_KV_SINK, NEMO_KV_RECENT, (double) f16 * M);
            fprintf(stderr, "; indexer keys %s [%s] (%zu B/row): %.1f MiB HBM2/card",
                    ik_q8_ ? "q8_0" : "f16", ik_host_ ? "host" : "HBM2", C.ik_row_bytes, (double) ik_hbm * M);
            if (ik_host_)
                fprintf(stderr, " + %.1f MiB shared host", (double) ik_tot * M);
            if (ik_saved_hbm > 0)
                fprintf(stderr, " (saved %.1f MiB HBM2/card vs f16 HBM2)", (double) ik_saved_hbm * M);
            fprintf(stderr, "\n");
        }
        if (vmax_)
            fprintf(stderr, "nemochonk: verify up to %d columns: GDP states %.1f MiB + a pass's inputs %.1f MiB + logits %.1f MiB a card (%d GDP layers)\n", vmax_,
                    (double) (C.v_bak_conv.n + C.v_bak_ssm.n) * M, (double) (C.v_hist.n + C.v_alpha.n + C.v_beta.n) * M, (double) C.v_logits.n * M, C.n_gdp);
        if (mtp_) {
            const size_t mt_hbm_kv = (kv_host_ ? 0 : 2 * C.kv_layer_bytes) + (ik_host_ ? 0 : C.ik_layer_bytes);
            fprintf(stderr, "nemochonk: MTP block %s: %.1f MiB dense + %.1f MiB KV / indexer in HBM2 a card, experts %.1f MiB a card (%d of %d in HBM2 at the start)\n",
                    mp.c_str(), (double) C.MW.bytes() * M, (double) mt_hbm_kv * M, (double) ((size_t) c_.n_expert * slab_b) * M,
                    X.n_hbm[n_trunk], c_.n_expert);
        }
        fprintf(stderr, "nemochonk: prefill chunk %d (f16=%d, x16=%d, dev_xchg=%d, moe_dev=%d, pf_stage=%d, gdp_pf=%d, mqa_v2=%d, pf_slim=%d)\n",
                o_.n_ubatch, pf_f16_ ? 1 : 0, pf_x16_ ? 1 : 0, pf_dev_xchg_ ? 1 : 0, pf_moe_dev_ ? 1 : 0,
                (pf_stage_gtt_ && C.stage_slots > 0) ? 1 : 0, pf_gdp_ ? 1 : 0, mqa_v2_ ? 1 : 0, pf_slim_level_);
        if (pf_slim_) {
            const size_t scr_saved = C.pf_phase_unaliased_bytes > C.pf_phase_arena.n
                ? (C.pf_phase_unaliased_bytes - C.pf_phase_arena.n) : 0;
            const size_t mgn_saved = EXP_MARGIN > exp_margin ? (EXP_MARGIN - exp_margin) : 0;
            fprintf(stderr, "nemochonk: G9_NEMO_PF_SLIM=%d: phase arena %.1f MiB (saved %.1f MiB scratch vs %.1f MiB unaliased) + %.1f MiB margin (%zu vs 640 MiB) = %.1f MiB HBM2/card reclaimed\n",
                    pf_slim_level_, (double) C.pf_phase_arena.n * M, (double) scr_saved * M, (double) C.pf_phase_unaliased_bytes * M,
                    (double) mgn_saved * M, exp_margin >> 20, (double) (scr_saved + mgn_saved) * M);
        }
    }

    // HBM2-only self-speculation oracle recording buffer (mapped pinned on dev 0: up to 4 cols * 39 * 10 * 4 = ~6.2 KiB)
    constexpr int HBM_MTP_MAX_BATCH = 4;
    if (card_[0]->oracle_cap > 0 && n_trunk > 0) {
        X.oracle_pool.init(card_[0]->oracle_cap, n_trunk, c_.n_expert);
    }
    if ((hbm_draft_cfg_.enabled || hbm_mtp_ || hbm_adapt_.cfg.enabled) && n_trunk > 0) {
        if (hbm_draft_cfg_.oracle_prefetch || X.n_cold > 0) {
            ScopedDev sd(devs_[0]);
            const size_t n_oids = (size_t) HBM_MTP_MAX_BATCH * n_trunk * c_.n_expert_used;
            G9_CK(hipHostMalloc(&h_oracle_ids_, n_oids * sizeof(int), hipHostMallocMapped | hipHostMallocPortable));
            memset(h_oracle_ids_, 0xFF, n_oids * sizeof(int));
            G9_CK(hipHostGetDevicePointer((void **) &card_[0]->d_oracle_ids, h_oracle_ids_, 0));
        }
        const int eff_dk = (hbm_draft_cfg_.hbm_topk > 0) ? std::min(hbm_draft_cfg_.hbm_topk, c_.n_expert_used) : c_.n_expert_used;
        fprintf(stderr, "nemochonk: HBM2-only self-speculation enabled (G9_NEMO_HBM_DRAFT=%d, G9_NEMO_HBM_MTP=%d [stride=%d, mtp=%d], G9_NEMO_HBM_ADAPT=%d [%d..%d], K=%d, draft_topk=%d/%d, oracle=%d [%d slots, %.1f MiB/card], prune=%.4f)\n",
                hbm_draft_cfg_.enabled ? 1 : 0, hbm_mtp_ ? 1 : 0, hbm_mtp_stride_, mtp_ ? 1 : 0,
                hbm_adapt_.cfg.enabled ? 1 : 0, hbm_adapt_.cfg.min_k, hbm_adapt_.cfg.max_k,
                hbm_draft_cfg_.draft_k, eff_dk, c_.n_expert_used,
                hbm_draft_cfg_.oracle_prefetch ? 1 : 0, card_[0]->oracle_cap,
                (double) card_[0]->oracle_bytes / (double) (1 << 20), hbm_draft_cfg_.prune_thresh);
    } else if (hbm_draft_cfg_.prune_thresh > 0.0f) {
        fprintf(stderr, "nemochonk: standalone MoE tail pruning enabled (G9_NEMO_PRUNE_THRESH=%.4f)\n", hbm_draft_cfg_.prune_thresh);
    }
    if (ver_grp_ || vmax_ > 1) {
        fprintf(stderr, "nemochonk: verify_n: G9_NEMO_VER_GRP=%d, G9_NEMO_VER_GRAPH=%d (%s)\n",
                ver_grp_ ? 1 : 0, ver_graph_ ? 1 : 0, ver_graph_enabled() ? "active" : "fallback");
    }

    // Online cross-layer Markov lookahead predictor (G9_EXP_LOOKAHEAD=1, opt-in default 0, 100% graph-safe)
    if (X.cfg.lookahead && !staged && X.n_cold > 0) {
        X.predictor.init(n_moe, c_.n_expert, 0.96f);
        X.h_last_ids.assign((size_t) n_moe * c_.n_expert_used, -1);
        ScopedDev sd(devs_[0]);
        card_[0]->d_last_ids.alloc((size_t) n_moe * c_.n_expert_used * sizeof(int));
        G9_CK(hipMemset(card_[0]->d_last_ids.p, 0xFF, card_[0]->d_last_ids.n));
        fprintf(stderr, "nemochonk: online Markov lookahead enabled (G9_EXP_LOOKAHEAD=1, slots=%d, predictor=%.1f KiB)\n",
                X.cfg.lookahead_slots, (double) X.predictor.memory_bytes() / 1024.0);
    }

    // Concurrent GPU-HBM2 + Host CPU-DDR4 cold expert tier (G9_CPU_TIER=1, opt-in default 0)
    if (X.cfg.cpu_tier && !staged && X.n_cold > 0) {
        {
            ScopedDev sd(devs_[0]);
            G9_CK(hipHostMalloc(&h_cpu_ids_, (size_t) VX * c_.n_expert_used * sizeof(int), hipHostMallocMapped | hipHostMallocPortable));
        }
        CpuExpTier::Config ccfg;
        ccfg.max_cols = VX;
        ccfg.max_k_in = c_.moe_latent;
        ccfg.max_k_out = c_.moe_latent;
        ccfg.max_top_k = c_.n_expert_used;
        ccfg.round_x_f16 = env_on("G9_CPU_TIER_F16", false);
        const int dev0 = devs_[0];
        ccfg.alloc_fn = [dev0](size_t bytes) -> void * {
            ScopedDev sd(dev0);
            void * p = nullptr;
            G9_CK(hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocPortable));
            return p;
        };
        ccfg.free_fn = [dev0](void * p) {
            ScopedDev sd(dev0);
            (void) hipHostFree(p);
        };
        cpu_tier_ = std::make_unique<CpuExpTier>();
        cpu_tier_->init(ccfg);
        {
            ScopedDev sd(devs_[0]);
            G9_CK(hipHostGetDevicePointer((void **) &d_cpu_lat_out_, cpu_tier_->mailbox().outputs, 0));
        }
        for (int m = 0; m < n_moe; ++m) {
            CpuExpLayerView lv;
            lv.kind = CpuExpKind::MXFP4_RELU2;
            lv.layer_idx = m;
            lv.n_experts = c_.n_expert;
            lv.n_slices = n_cards_;
            lv.k_in = c_.moe_latent;
            lv.n_ff = ff_loc;
            lv.k_out = c_.moe_latent;
            lv.clamp_c = c_.relu_clamp;
            lv.weight_ptr = [this, m](int e, int mat_idx) -> const uint8_t * {
                const size_t id = (size_t) m * c_.n_expert + e;
                if (exp_->in_hbm[id]) return nullptr;
                const int r = mat_idx >> 1;
                const int which = mat_idx & 1;
                const NemoCard & C = *card_[r];
                const uint8_t * base = C.gtt_slot_host(m, exp_->slot_of[id]);
                return which == 0 ? base : (base + C.up_bytes);
            };
            cpu_tier_->register_layer(std::move(lv));
        }
        fprintf(stderr, "nemochonk: CPU cold expert tier enabled (G9_CPU_TIER=1): %d slices, simd=%s, threads=%d, graphs=0\n",
                n_cards_, cpu_tier_simd_name(), cpu_tier_env_threads() > 0 ? cpu_tier_env_threads() : omp_get_max_threads());
    }

    reset();
}

NemoChonk::~NemoChonk() {
    try { unbind_oracle_slots(); }
    catch (const std::exception & e) { fprintf(stderr, "nemochonk: oracle unbind failed: %s\n", e.what()); }
    try { finish_async_swaps(true); }
    catch (const std::exception & e) { fprintf(stderr, "nemochonk: async swap drain failed: %s\n", e.what()); }
    if (exp_ && (exp_->cfg.stats || exp_->saves())) {
        try {   // the last counts are still on the card, and reading them waits for the streams: that throws after an exchange timeout
            if (exp_->cfg.stats) print_stats();
            else maybe_promote(0, true);
        } catch (const std::exception & e) { fprintf(stderr, "nemochonk: the last expert counts are lost: %s\n", e.what()); }
        if (exp_->saves() && exp_->total_hits + exp_->total_misses > 0) exp_->save();
    }
    // Shut down CPU worker thread before freeing card GTT host slabs and pinned mailboxes.
    cpu_tier_.reset();
    if (h_cpu_ids_) { (void) hipHostFree(h_cpu_ids_); h_cpu_ids_ = nullptr; }
    if (h_oracle_ids_) { (void) hipHostFree(h_oracle_ids_); h_oracle_ids_ = nullptr; }
    d_cpu_lat_out_ = nullptr;
    if (card_[0] && card_[0]->cold_store) {
        try { sync_all(); }
        catch (const std::exception & e) { fprintf(stderr, "nemochonk: drain failed: %s\n", e.what()); }
    }
    pool_.reset();
    for (int r = 0; r < n_cards_; ++r) {
        if (!card_[r] || !card_[r]->cold_store) {
            card_[r].reset();
            continue;
        }
        // Keep the owning device current through member destruction too.
        int prev = 0;
        const bool restore = hipGetDevice(&prev) == hipSuccess && prev != card_[r]->dev;
        if (restore) (void) hipSetDevice(card_[r]->dev);
        card_[r].reset();
        // Let deferred driver work from one rank settle before the next.
        if (restore) (void) hipSetDevice(prev);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    comm_.reset();   // after the streams its kernels ran on
    if (h_emb_pin_) (void) hipHostFree(h_emb_pin_);
    for (int r = 0; r < 2; ++r) {
        if (h_xchg_[r]) (void) hipHostFree(h_xchg_[r]);
        if (h_flag_[r]) (void) hipHostFree(h_flag_[r]);
        if (h_pf_xchg_[r]) (void) hipHostFree(h_pf_xchg_[r]);
        if (h_pf_flag_[r]) (void) hipHostFree(h_pf_flag_[r]);
    }
    for (void * p : h_top_) if (p) (void) hipHostFree(p);
    if (h_xchg_err_) (void) hipHostFree(h_xchg_err_);
    if (h_k_cache_)  { (void) hipHostFree(h_k_cache_);  h_k_cache_  = nullptr; }
    if (h_v_cache_)  { (void) hipHostFree(h_v_cache_);  h_v_cache_  = nullptr; }
    if (h_mt_kc_)    { (void) hipHostFree(h_mt_kc_);    h_mt_kc_    = nullptr; }
    if (h_mt_vc_)    { (void) hipHostFree(h_mt_vc_);    h_mt_vc_    = nullptr; }
    if (h_ik_cache_) { (void) hipHostFree(h_ik_cache_); h_ik_cache_ = nullptr; }
    if (h_mt_ikc_)   { (void) hipHostFree(h_mt_ikc_);   h_mt_ikc_   = nullptr; }
}

void NemoChonk::sync_all() const {
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        G9_CK(hipStreamSynchronize(card_[r]->st));
    }
    emb_busy_ = false;
    if (mtp_) mtp_->emb_busy = false;
    if (h_xchg_err_ && *h_xchg_err_) throw std::runtime_error("nemochonk: cross-card exchange timeout");
    if (const int e = comm_ ? comm_->check_err() : 0) throw std::runtime_error("nemochonk: cross-card exchange timeout (all-reduce " + std::to_string(e) + ")");
}

void NemoChonk::no_verify(const char * what) const {
    if (!vf_tok_.empty()) throw std::runtime_error(std::string("nemochonk: ") + what + " before the last verify_n was committed");
}

void NemoChonk::reset() {
    unbind_oracle_slots();
    finish_async_swaps(true);
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        G9_CK(hipStreamSynchronize(card_[r]->st));
    }
    emb_busy_ = false;
    if (h_xchg_err_ && *h_xchg_err_) {
        *h_xchg_err_ = 0;
        pf_xchg_seq_ = 0;
        for (int r = 0; r < n_cards_; ++r) {
            memset(h_flag_[r], 0, (size_t) std::max(1, vmax_) * 2 * 16 * sizeof(int));
            if (h_pf_flag_[r]) memset(h_pf_flag_[r], 0, (size_t) 2 * PF_XCHG_NB * 16 * sizeof(int));
            ScopedDev sd(devs_[r]);
            G9_CK(hipMemset(card_[r]->d_xchg_seq.p, 0, card_[r]->d_xchg_seq.n));
        }
    }
    if (comm_ && comm_->check_err()) {   // the ranks may be at different numbers: a new one, and new graphs (the old ones hold its mailboxes)
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            card_[r]->graphs.invalidate();
            card_[r]->comm_seq = 0;
        }
        comm_.reset();
        comm_ = std::make_unique<CommN>(std::vector<int>(devs_, devs_ + n_cards_), comm_floats_);
        for (int r = 0; r < n_cards_; ++r) card_[r]->comm = comm_.get();
    }
    n_past_ = 0;
    vf_tok_.clear();
    logits_row_ = -1;
    hbm_adapt_.reset();
    last_burst_cold_miss_rate_ = -1.0f;
    if (exp_ && exp_->predictor.active()) exp_->predictor.reset_stream();
    if (mtp_) {
        mtp_->past = mtp_->pend = 0;
        mtp_->drafted = -1;
        mtp_->next.clear();
        mtp_->emb_busy = false;
    }
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        G9_CK(hipMemset(card_[r]->conv_state.p, 0, card_[r]->conv_state.n));
        G9_CK(hipMemset(card_[r]->ssm_state.p, 0, card_[r]->ssm_state.n));
    }
}

void NemoChonk::finish_async_swaps(bool wait) {
    if (!exp_ || !exp_->swap_in_flight) return;
    if (!wait) {
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            const hipError_t st = hipEventQuery(card_[r]->copy_ev);
            if (st == hipErrorNotReady) return;
            G9_CK(st);
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int n_exp = exp_->n_exp;
    PatchBatch pb[G9_MAX_CARDS];
    auto flush = [&](int r) {
        if (pb[r].n == 0) return;
        ScopedDev sd(devs_[r]);
        k_nemo_patch_ptrs<<<1, 64, 0, card_[r]->st>>>(pb[r]);
        pb[r].n = 0;
    };
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        // When wait=true (or CPU tier reads evicted D2H slabs in host RAM), guarantee D2H completion on host.
        if (wait) G9_CK(hipEventSynchronize(C.copy_ev));
        G9_CK(hipStreamWaitEvent(C.st, C.copy_ev, 0));
    }
    for (const auto & ps : exp_->pending_swaps) {
        const size_t ic = (size_t) ps.m * n_exp + ps.cold_e;
        const size_t ih = (size_t) ps.m * n_exp + ps.hot_e;
        for (int r = 0; r < n_cards_; ++r) {
            if (pb[r].n + 4 > 64) flush(r);
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            uint8_t * hbm_p = C.hbm_slot_ptr(ps.m, ps.h_slot);
            const uint8_t * stg_p = C.swap_stage.as<const uint8_t>() + (size_t) ps.stage_idx * C.slab_bytes;
            uint8_t * sp_d = C.gtt_slot_dev(ps.m, ps.sp_slot);
            G9_CK(hipMemcpyAsync(hbm_p, stg_p, C.slab_bytes, hipMemcpyDeviceToDevice, C.st));
            uint8_t ** up_tbl = C.d_up_ptrs.as<uint8_t *>() + (size_t) ps.m * n_exp;
            uint8_t ** dn_tbl = C.d_dn_ptrs.as<uint8_t *>() + (size_t) ps.m * n_exp;
            pb[r].items[pb[r].n++] = {up_tbl, ps.cold_e, hbm_p};
            pb[r].items[pb[r].n++] = {dn_tbl, ps.cold_e, hbm_p + C.up_bytes};
            pb[r].items[pb[r].n++] = {up_tbl, ps.hot_e, sp_d};
            pb[r].items[pb[r].n++] = {dn_tbl, ps.hot_e, sp_d + C.up_bytes};
        }
        exp_->in_hbm[ic] = 1; exp_->slot_of[ic] = ps.h_slot;
        exp_->in_hbm[ih] = 0; exp_->slot_of[ih] = ps.sp_slot;
        exp_->spare_slot[ps.m] = ps.c_slot;
        ++exp_->total_swaps;
        ++exp_->swaps[ps.m];
    }
    for (int r = 0; r < n_cards_; ++r) flush(r);
    exp_->pending_swaps.clear();
    exp_->swap_in_flight = false;
    exp_->swap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// n_tok: tokens about to be committed (a decode step's one; commit_verify and short prefills count theirs in ExpState::tokens). A look at
// the counters every promote_every tokens, however many a verify pass kept. force_stats: read them now, no swaps; force_promo: with swaps
void NemoChonk::maybe_promote(int n_tok, bool force_stats, bool force_promo) {
    if (!exp_ || (exp_->n_cold == 0 && !exp_->cfg.stats && !exp_->saves())) return;   // nothing to swap, and nobody asks for the counts
    finish_async_swaps(force_stats || force_promo);
    if (force_promo) exp_->tokens = 0;
    if (!force_stats && !force_promo) {
        exp_->tokens += n_tok;
        const int iv = exp_->cfg.promote_every > 0 ? exp_->cfg.promote_every : 16;
        if (exp_->tokens < iv) return;
        exp_->tokens %= iv;
    }
    unbind_oracle_slots();
    finish_async_swaps(true);

    const int n_moe = exp_->n_moe, n_exp = exp_->n_exp;
    sync_all();
    {
        ScopedDev sd(devs_[0]);
        G9_CK(hipMemcpy(exp_->h_hits.data(), card_[0]->d_hits.p, (size_t) n_moe * n_exp * sizeof(uint32_t), hipMemcpyDeviceToHost));
        G9_CK(hipMemset(card_[0]->d_hits.p, 0, (size_t) n_moe * n_exp * sizeof(uint32_t)));
        if (exp_->cfg.lookahead && card_[0]->d_last_ids.p) {
            G9_CK(hipMemcpy(exp_->h_last_ids.data(), card_[0]->d_last_ids.p,
                            (size_t) n_moe * c_.n_expert_used * sizeof(int), hipMemcpyDeviceToHost));
        }
    }

    for (int m = 0; m < n_moe; ++m) {
        for (int e = 0; e < n_exp; ++e) {
            const size_t id = (size_t) m * n_exp + e;
            const uint32_t d = exp_->h_hits[id];
            exp_->lookups[m] += d;
            if (exp_->in_hbm[id]) { exp_->total_hits += d; exp_->hits[m] += d; }
            else                  exp_->total_misses += d;
            exp_->score[id] = exp_->score[id] * 0.90f + (float) d;
            exp_->seen[id] += d;
        }
    }
    if (force_stats || exp_->cfg.promote_every == 0 || exp_->n_hot <= exp_->n_hq_tot || exp_->n_cold == 0) return;

    // Online cross-layer Markov lookahead (G9_EXP_LOOKAHEAD=1): update transition predictor and boost predicted cold successors.
    std::vector<float> la_bonus;
    if (exp_->cfg.lookahead && exp_->predictor.active()) {
        const int ku = c_.n_expert_used;
        // 1. Train from latest token's exact per-layer routed ids (when available & non-empty).
        if ((int) exp_->h_last_ids.size() == n_moe * ku) {
            for (int m = 0; m + 1 < n_moe; ++m) {
                const int * src = exp_->h_last_ids.data() + (size_t) m * ku;
                const int * dst = exp_->h_last_ids.data() + (size_t) (m + 1) * ku;
                if (src[0] >= 0 && dst[0] >= 0) exp_->predictor.observe(m, src, ku, dst, ku);
            }
        }
        // 2. Also train from window-active top-ku co-occurring experts across adjacent layers.
        std::vector<std::vector<int>> win_top((size_t) n_moe);
        for (int m = 0; m < n_moe; ++m) {
            const uint32_t * hm = exp_->h_hits.data() + (size_t) m * n_exp;
            std::vector<int> act;
            act.reserve(32);
            for (int e = 0; e < n_exp; ++e) if (hm[e] > 0u) act.push_back(e);
            const int take = std::min((int) act.size(), ku);
            if (take > 0) {
                std::partial_sort(act.begin(), act.begin() + take, act.end(),
                                  [&](int a, int b) { return hm[a] != hm[b] ? hm[a] > hm[b] : a < b; });
                act.resize((size_t) take);
                win_top[(size_t) m] = std::move(act);
            }
        }
        for (int m = 0; m + 1 < n_moe; ++m) {
            if (!win_top[(size_t) m].empty() && !win_top[(size_t) (m + 1)].empty()) {
                exp_->predictor.observe(m, win_top[(size_t) m].data(), (int) win_top[(size_t) m].size(),
                                        win_top[(size_t) (m + 1)].data(), (int) win_top[(size_t) (m + 1)].size());
            }
        }
        // 3. Predict next-layer cold experts and compute promotion score bonuses.
        la_bonus.assign((size_t) n_moe * n_exp, 0.0f);
        const int max_pred = std::max(1, std::min(exp_->cfg.lookahead_slots, 32));
        int pred_ids[32];
        float pred_sc[32];
        for (int m = 0; m + 1 < n_moe; ++m) {
            const int * src = nullptr;
            int n_src = 0;
            if ((int) exp_->h_last_ids.size() == n_moe * ku && exp_->h_last_ids[(size_t) m * ku] >= 0) {
                src = exp_->h_last_ids.data() + (size_t) m * ku;
                n_src = ku;
            } else if (!win_top[(size_t) m].empty()) {
                src = win_top[(size_t) m].data();
                n_src = (int) win_top[(size_t) m].size();
            }
            if (!src || n_src <= 0) continue;
            const int8_t * hot_next = exp_->in_hbm.data() + (size_t) (m + 1) * n_exp;
            const uint8_t * hq_next = exp_->is_hq.empty() ? nullptr : (exp_->is_hq.data() + (size_t) (m + 1) * n_exp);
            const float * sc_next = exp_->score.data() + (size_t) (m + 1) * n_exp;
            float lo_next = 1e30f;
            for (int e = 0; e < n_exp; ++e) if (hot_next[e] && (!hq_next || !hq_next[e])) lo_next = std::min(lo_next, sc_next[e]);
            if (lo_next > 1e20f) lo_next = 0.0f;
            const int np = exp_->predictor.predict(
                m, src, n_src, pred_ids, max_pred,
                [&](int e) { return e >= 0 && e < n_exp && !hot_next[e]; },
                0.05f, pred_sc);
            for (int i = 0; i < np; ++i) {
                const float bonus = pred_sc[i] * (lo_next * 0.5f + 2.0f);
                la_bonus[(size_t) (m + 1) * n_exp + pred_ids[i]] += bonus;
                ++exp_->la_boosts;
            }
        }
    }

    // Per layer: the coldest residents against the hottest GTT experts, pair by pair while the gain passes the hysteresis. An expert
    // is in one pair at most, so every pointer is patched at most once a cycle.
    struct Cand { float gain; int m, cold_e, hot_e; bool from_la; };
    std::vector<Cand> cands;
    std::vector<int> hots, colds;
    auto worth = [](float sc_c, float sc_h) { return sc_c > sc_h * 1.15f + 0.5f; };
    for (int m = 0; m < n_moe; ++m) {
        const float * sc = exp_->score.data() + (size_t) m * n_exp;
        const float * lb = la_bonus.empty() ? nullptr : (la_bonus.data() + (size_t) m * n_exp);
        const int8_t * hot = exp_->in_hbm.data() + (size_t) m * n_exp;
        const uint8_t * hq_m = exp_->is_hq.empty() ? nullptr : (exp_->is_hq.data() + (size_t) m * n_exp);
        const uint32_t * seen = exp_->seen.data() + (size_t) m * n_exp;
        auto eff_sc = [&](int e) { return lb ? (sc[e] + lb[e]) : sc[e]; };
        hots.clear(); colds.clear();
        float lo = 1e30f;
        for (int e = 0; e < n_exp; ++e) if (hot[e] && (!hq_m || !hq_m[e])) { hots.push_back(e); lo = std::min(lo, sc[e]); }
        for (int e = 0; e < n_exp; ++e) {
            if (hot[e]) continue;
            const bool boosted = lb && lb[e] > 0.0f;
            if ((seen[e] >= 2u || (boosted && seen[e] >= 1u)) && worth(eff_sc(e), lo)) colds.push_back(e);
        }
        const int lim = std::min({(int) hots.size(), (int) colds.size(), exp_->cfg.max_swaps});
        if (lim == 0) continue;
        std::partial_sort(hots.begin(), hots.begin() + lim, hots.end(), [&](int a, int b) { return sc[a] != sc[b] ? sc[a] < sc[b] : a < b; });
        std::partial_sort(colds.begin(), colds.begin() + lim, colds.end(), [&](int a, int b) {
            const float ea = eff_sc(a), eb = eff_sc(b);
            return ea != eb ? ea > eb : a < b;
        });
        for (int i = 0; i < lim && worth(eff_sc(colds[i]), sc[hots[i]]); ++i) {
            const bool from_la = lb && lb[colds[i]] > 0.0f;
            cands.push_back({eff_sc(colds[i]) - sc[hots[i]], m, colds[i], hots[i], from_la});
        }
    }
    if (cands.empty()) return;
    std::stable_sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.gain > b.gain; });

    // Async two-phase DMA swap (G9_EXP_ASYNC=1): enqueue PCIe D2H/H2D on copy_st and return immediately.
    // Restrict to <= 1 swap per layer per wave so spare_slot[m] is 100% disjoint from compute stream C.st.
    if (!force_promo && exp_->cfg.async_swap && card_[0]->swap_stage_cap > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> layer_used((size_t) n_moe, 0);
        const int cap = std::min(exp_->cfg.max_swaps, card_[0]->swap_stage_cap);
        exp_->pending_swaps.clear();
        for (const auto & ca : cands) {
            if ((int) exp_->pending_swaps.size() >= cap) break;
            if (layer_used[ca.m]) continue;
            layer_used[ca.m] = 1;
            const size_t ic = (size_t) ca.m * n_exp + ca.cold_e;
            const size_t ih = (size_t) ca.m * n_exp + ca.hot_e;
            const int idx = (int) exp_->pending_swaps.size();
            exp_->pending_swaps.push_back({ca.m, ca.cold_e, ca.hot_e, exp_->slot_of[ih], exp_->slot_of[ic], exp_->spare_slot[ca.m], idx});
            if (ca.from_la) ++exp_->la_swaps;
        }
        if (exp_->pending_swaps.empty()) return;
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            G9_CK(hipEventRecord(C.comp_ev, C.st));
            G9_CK(hipStreamWaitEvent(C.copy_st, C.comp_ev, 0));
            for (const auto & ps : exp_->pending_swaps) {
                uint8_t * hbm_p = C.hbm_slot_ptr(ps.m, ps.h_slot);
                uint8_t * sp_h  = C.gtt_slot_host(ps.m, ps.sp_slot);
                uint8_t * c_h   = C.gtt_slot_host(ps.m, ps.c_slot);
                uint8_t * stg_p = C.swap_stage.as<uint8_t>() + (size_t) ps.stage_idx * C.slab_bytes;
                G9_CK(hipMemcpyAsync(sp_h, hbm_p, C.slab_bytes, hipMemcpyDeviceToHost, C.copy_st));
                G9_CK(hipMemcpyAsync(stg_p, c_h, C.slab_bytes, hipMemcpyHostToDevice, C.copy_st));
            }
            G9_CK(hipEventRecord(C.copy_ev, C.copy_st));
        }
        exp_->swap_in_flight = true;
        exp_->swap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    const int n_sw = std::min((int) cands.size(), exp_->cfg.max_swaps);

    auto t0 = std::chrono::steady_clock::now();
    PatchBatch pb[G9_MAX_CARDS];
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
        ++exp_->swaps[ca.m];
        if (ca.from_la) ++exp_->la_swaps;
    }
    for (int r = 0; r < n_cards_; ++r) flush(r);
    sync_all();
    exp_->swap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ---- Checkpoints (nemochonk.h)

hipStream_t NemoChonk::stream(int rank) const { return card_[rank]->st; }

std::vector<StateRegion> NemoChonk::state_regions(int rank) const {
    const NemoCard & C = *card_[rank];
    const hipStream_t s = rank ? C.st : nullptr;
    std::vector<StateRegion> r;
    // k_win, v_win: the fp16 window of the low-bit KV, the MTP block's too. Its ring rows are of the latest positions, so they are gone
    // once the sequence has moved on; the rows of k_cache / v_cache / ik_cache stay where they are
    for (const DevBuf * b : {&C.conv_state, &C.ssm_state, &C.k_win, &C.v_win}) if (b->n) r.push_back({b->p, b->n, s});
    if (mtp_) r.push_back({C.mt_h.p, (size_t) c_.n_embd * sizeof(float), s});   // the last position's trunk state (prepare_checkpoint)
    return r;
}

std::vector<StateRegion> NemoChonk::state_regions() const {
    std::vector<StateRegion> r;
    for (int k = 0; k < n_cards_; ++k) for (const StateRegion & x : state_regions(k)) r.push_back(x);
    return r;
}

std::vector<StateRegion> NemoChonk::seq_regions(int rank, int n) const {
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("nemochonk: seq_regions out of range");
    const NemoCard & C = *card_[rank];
    const hipStream_t s = rank ? C.st : nullptr;
    const size_t row = kv_rotor_row_bytes(o_.kv_type, c_.head_dim), irow = C.ik_row_bytes;
    std::vector<StateRegion> r;
    if (n == 0) return r;
    for (size_t a = 0; a < (size_t) C.n_attn; ++a) {
        r.push_back({C.k_cache_d + a * C.kv_layer_bytes, n * row, s});
        r.push_back({C.v_cache_d + a * C.kv_layer_bytes, n * row, s});
        r.push_back({C.ik_cache_d + a * C.ik_layer_bytes, n * irow, s});
    }
    if (mtp_ && n > 1) {   // row n - 1 needs token n: it is made from the state's mt_h
        r.push_back({C.mt_kc_d, (n - 1) * row, s});
        r.push_back({C.mt_vc_d, (n - 1) * row, s});
        r.push_back({C.mt_ikc_d, (n - 1) * irow, s});
    }
    return r;
}

void NemoChonk::prepare_checkpoint() {
    no_verify("prepare_checkpoint");
    if (mtp_ && mtp_->pend > 0) mtp_settle();
}

void NemoChonk::set_restored(int n) {
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("nemochonk: set_restored out of range");
    unbind_oracle_slots();
    vf_tok_.clear();   // a pass that was not committed: the states before it are back
    n_past_ = n;
    logits_row_ = -1;
    if (!mtp_) return;
    mtp_->past = std::max(0, n - 1);   // as mtp_settle left it
    mtp_->pend = n > 0 ? 1 : 0;
    mtp_->next.clear();
    mtp_->drafted = -1;
}

void NemoChonk::set_topk_radix(bool on) {
    sync_all();
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        card_[r]->graphs.invalidate();   // they hold the other kernel
        card_[r]->topk_radix = on;
    }
}

void NemoChonk::set_ver_grp(bool on) {
    if (ver_grp_ == on) return;
    sync_all();
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        card_[r]->graphs.invalidate();   // verify_n graphs hold grouped vs ungrouped MoE kernels
    }
    ver_grp_ = on;
}

void NemoChonk::set_ver_graph(bool on) {
    if (ver_graph_ == on) return;
    sync_all();
    ver_graph_ = on;
}

void NemoChonk::set_hbm_mtp(bool on) {
    if (hbm_mtp_ == on) return;
    sync_all();
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        card_[r]->graphs.invalidate();
    }
    hbm_mtp_ = on;
    hbm_adapt_.compound = on;
}

void NemoChonk::set_hbm_adapt(bool on) {
    hbm_adapt_.cfg.enabled = on;
    hbm_adapt_.compound = hbm_mtp_;
    hbm_adapt_.reset();
}

void NemoChonk::reset_hbm_adapt() {
    hbm_adapt_.reset();
    last_burst_cold_miss_rate_ = -1.0f;
}

int NemoChonk::hbm_draft_k_eff(int room) const {
    const int lim = std::min(room, std::max(0, vmax_ - 1));
    if (lim <= 0) return 0;
    if (hbm_adapt_.cfg.enabled) return hbm_adapt_.next_k(lim);
    return std::max(1, std::min(hbm_draft_cfg_.draft_k, lim));
}

void NemoChonk::observe_hbm_accept(int drafted, int accepted) {
    hbm_adapt_.observe(drafted, accepted, last_burst_cold_miss_rate_);
}

void NemoChonk::reset_ver_graph_stats() {
    ver_graph_captures_ = 0;
    ver_graph_replays_ = 0;
    ver_ungraphed_calls_ = 0;
}

void nemo_topk_rows(const float * scores, int rows, int stride, int n_kv0, int topk, bool radix, int32_t * out) {
    if (rows < 1 || n_kv0 < 1 || topk < 1 || n_kv0 + rows - 1 > stride) throw std::runtime_error("nemo_topk_rows: bad shape");
    DevBuf d_sc((size_t) rows * stride * sizeof(float)), d_pos(sizeof(int)), d_out((size_t) rows * topk * sizeof(int));
    const int pos = n_kv0 - 1;
    G9_CK(hipMemcpy(d_sc.p, scores, d_sc.n, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(d_pos.p, &pos, sizeof pos, hipMemcpyHostToDevice));
    G9_CK(hipMemset(d_out.p, 0xFF, d_out.n));   // -1: a place that is not written shows
    if (rows == 1) launch_idx_topk(nullptr, radix, d_sc.as<float>(), d_pos.as<int>(), topk, d_out.as<int>());
    else launch_idx_topk_n(nullptr, radix, rows, d_sc.as<float>(), row_pos(d_pos.as<int>()), 0, stride, topk, d_out.as<int>());
    G9_CK(hipMemcpy(out, d_out.p, d_out.n, hipMemcpyDeviceToHost));
}

void NemoChonk::print_stats() const {
    if (!exp_) return;
    const_cast<NemoChonk *>(this)->maybe_promote(0, true);
    const uint64_t tot = exp_->total_hits + exp_->total_misses;
    fprintf(stderr, "exp_cache: %llu / %llu hits (%.2f%%), %llu swaps (%.2f ms total), graphs %d cap / %lld rep\n",
            (unsigned long long) exp_->total_hits, (unsigned long long) tot,
            tot ? 100.0 * (double) exp_->total_hits / (double) tot : 100.0,
            (unsigned long long) exp_->total_swaps, exp_->swap_ms,
            card_[0]->graphs.captures(), (long long) card_[0]->graphs.replays());
    if (const NemoCard & C = *card_[0]; C.stage_cnt.n >= 4 * sizeof(unsigned long long)) {   // maybe_promote(true) has waited for the streams, or nothing has run
        ScopedDev sd(devs_[0]);
        unsigned long long n[4] = {};
        G9_CK(hipMemcpy(n, C.stage_cnt.p, std::min(sizeof n, C.stage_cnt.n), hipMemcpyDeviceToHost));
        if (C.stage_slots > 0)
            fprintf(stderr, "exp_cache: verify staging: %llu GTT experts staged, %llu expert reads over PCIe saved a card, %llu experts without a slot\n", n[0], n[1], n[2]);
        if (hbm_stats_.bursts > 0 || n[3] > 0) {
            fprintf(stderr, "exp_cache: hbm_draft: %llu bursts, %llu trunk steps (%llu batches), %llu mtp steps (%.1f ms), %llu cold GTT reads saved, oracle %llu enq / %llu reused / %llu bound / %llu hits\n",
                    (unsigned long long) hbm_stats_.bursts, (unsigned long long) hbm_stats_.draft_steps,
                    (unsigned long long) hbm_stats_.trunk_batches, (unsigned long long) hbm_stats_.mtp_draft_steps,
                    hbm_stats_.draft_ms, (unsigned long long) hbm_stats_.draft_cold_saved,
                    (unsigned long long) hbm_stats_.oracle_enqueued, (unsigned long long) hbm_stats_.oracle_reused,
                    (unsigned long long) hbm_stats_.oracle_bound, n[3]);
        }
    } else if (hbm_stats_.bursts > 0) {
        fprintf(stderr, "exp_cache: hbm_draft: %llu bursts, %llu trunk steps (%llu batches), %llu mtp steps (%.1f ms), %llu cold GTT reads saved, oracle %llu enq / %llu reused / %llu bound\n",
                (unsigned long long) hbm_stats_.bursts, (unsigned long long) hbm_stats_.draft_steps,
                (unsigned long long) hbm_stats_.trunk_batches, (unsigned long long) hbm_stats_.mtp_draft_steps,
                hbm_stats_.draft_ms, (unsigned long long) hbm_stats_.draft_cold_saved,
                (unsigned long long) hbm_stats_.oracle_enqueued, (unsigned long long) hbm_stats_.oracle_reused,
                (unsigned long long) hbm_stats_.oracle_bound);
    }
    if (ver_graph_replays_ > 0 || ver_ungraphed_calls_ > 0) {
        fprintf(stderr, "exp_cache: ver_graph: %llu cap / %llu rep (%llu ungraphed)\n",
                (unsigned long long) ver_graph_captures_, (unsigned long long) ver_graph_replays_,
                (unsigned long long) ver_ungraphed_calls_);
    }
    if (hbm_adapt_.cfg.enabled && hbm_adapt_.updates > 0) {
        fprintf(stderr, "exp_cache: hbm_adapt: avg_k=%.2f (cur=%d, range=[%d..%d]), acc_ema=%.2f, cold_ema=%.2f, grows=%llu, shrinks=%llu\n",
                hbm_adapt_.avg_k(), hbm_adapt_.k_eff, hbm_adapt_.cfg.min_k, hbm_adapt_.cfg.max_k,
                hbm_adapt_.acc_ema, hbm_adapt_.cold_miss_ema,
                (unsigned long long) hbm_adapt_.grows, (unsigned long long) hbm_adapt_.shrinks);
    }
    if (const NemoCard & C = *card_[0]; C.ver_grp_cnt.n >= 2 * sizeof(unsigned long long)) {
        ScopedDev sd(devs_[0]);
        unsigned long long vg[2] = {};
        G9_CK(hipMemcpy(vg, C.ver_grp_cnt.p, sizeof vg, hipMemcpyDeviceToHost));
        if (vg[1] > 0) {
            fprintf(stderr, "exp_cache: ver_grp: %llu active items -> %llu groups (%.2fx MXFP4 read compression)\n",
                    vg[0], vg[1], (double) vg[0] / (double) vg[1]);
        }
    }
    if (exp_->cfg.lookahead && exp_->predictor.active()) {
        fprintf(stderr, "exp_cache: lookahead: %llu Markov obs, %llu candidate boosts, %llu boosted swaps\n",
                (unsigned long long) exp_->predictor.observations(),
                (unsigned long long) exp_->la_boosts, (unsigned long long) exp_->la_swaps);
    }
    if (cpu_tier_) {
        const CpuExpTierStats cs = cpu_tier_->stats();
        fprintf(stderr, "exp_cache: cpu_tier (%s): %llu reqs, %llu all-hit skipped, %llu unique exps (%llu saved by union), %.2f GB in %.2f ms (%.2f GB/s)\n",
                cpu_tier_simd_name(),
                (unsigned long long) cs.requests, (unsigned long long) cs.all_hit_skipped,
                (unsigned long long) cs.unique_experts_eval, (unsigned long long) cs.slots_saved_by_union,
                (double) cs.weight_bytes_read / 1e9, cs.compute_ms, cs.effective_gbps());
    }
    if (hq_tier_on_) {
        fprintf(stderr, "exp_cache: hq_tier: %llu pinned Zone-0 HQ experts across %d MoE layers (%.2f GiB HBM2/card total resident)\n",
                (unsigned long long) exp_->n_hq_tot, exp_->n_moe,
                (double) card_[0]->hbm_res_bytes / (double) (1ULL << 30));
    }
    if (exp_->cfg.stats < 2) return;
    fprintf(stderr, "  layer   hbm/ne     hit%%    lookups   swaps\n");
    for (int m = 0; m < exp_->n_moe; ++m) {
        char hit[16] = "-";
        if (exp_->lookups[m]) snprintf(hit, sizeof hit, "%.2f", 100.0 * (double) exp_->hits[m] / (double) exp_->lookups[m]);
        fprintf(stderr, "  %5d %4d/%-4d %7s %10llu %7llu\n", exp_->layer_idx[m], exp_->n_hbm[m], exp_->n_exp, hit,
                (unsigned long long) exp_->lookups[m], (unsigned long long) exp_->swaps[m]);
    }
}

void NemoChonk::launch_step(uint64_t gkey, int pos, const std::function<void(NemoCard &)> & rec, bool use_graph) {
    if (!use_graph || !graphs_on()) {
        each_card([&](NemoCard & C) {
            k_nemo_step_prep<<<1, 1, 0, C.st>>>(C.d_pos.as<int>(), pos, C.m9_step, 0);
            rec(C);
        });
        return;
    }
    // Capture all cards BEFORE launching any (avoids any cross-card capture skew!)
    for (int r = 0; r < n_cards_; ++r) {
        if (!card_[r]->graphs.has(gkey)) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
#ifdef G9_GFX900
            const uint32_t s0 = C.mv9b.seq;
            C.mv9b.rel = true; C.mv9b.seq0 = s0;
#endif
            const uint32_t c0 = C.comm_seq;
            C.comm_rel = true; C.comm_seq = 0;
            C.graphs.capture(gkey, C.st, [&]() { rec(C); });
            C.comm_calls[gkey] = C.comm_seq;
            C.comm_seq = c0; C.comm_rel = false;
#ifdef G9_GFX900
            C.mv9_launches[gkey] = (int) (C.mv9b.seq - s0);
            C.mv9b.seq = s0;
            C.mv9b.rel = false;
#endif
        }
    }
    // Launch the cards back-to-back (~5 us skew!), or each from its own thread
    each_card([&](NemoCard & C) {
        int m9_base = 0;
#ifdef G9_GFX900
        m9_base = (int) C.mv9b.seq;
#endif
        k_nemo_step_prep<<<1, 1, 0, C.st>>>(C.d_pos.as<int>(), pos, C.m9_step, m9_base);
        if (C.comm) {
            CommN::set_seq(C.st, C.d_comm_seq.as<int>(), C.comm_seq);
            C.comm_seq += C.comm_calls.at(gkey);
        }
        C.graphs.launch(gkey, C.st, [&]() {});
#ifdef G9_GFX900
        C.mv9b.seq += (uint32_t) C.mv9_launches[gkey];
#endif
    });
}

void NemoChonk::run_moe_cpu_tier(int il, int T, const std::function<MoeBufs(const NemoCard &)> & get_bufs) {
    const int D = c_.n_embd, ku = c_.n_expert_used;
    const int m = card_[0]->L[il].m_idx;
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;

    // Fast path: if this layer has no cold experts in GTT, stay 100% GPU with zero host sync.
    if (!card_[0]->has_cold[m]) {
        each_card([&](NemoCard & C) {
            rec_moe(C, c_, C.L[il], get_bufs(C), T, 0.0f, ver_grp_);
        });
        return;
    }

    CpuExpMailbox & mb = cpu_tier_->mailbox();
    const int nz = T * ku;

    // Phase A: Router + Latent Down + Rank-0 async ~3 KB D2H + CONCURRENT GPU HBM-only experts + Shared Expert!
    each_card([&](NemoCard & C) {
        hipStream_t st = C.st;
        const auto & lr = C.L[il];
        const MoeBufs B = get_bufs(C);
        const int ff = C.ff_loc;

        // 1. Router + Latent Down (both read pre-mixer `shortcut` / `q8_sc`)
        nemo_launch_router(C, lr, B.sc, B.rlogits, D, c_.n_expert, T);
        uint32_t * hits_m = C.rank == 0 ? (C.d_hits.as<uint32_t>() + (size_t) m * c_.n_expert) : nullptr;
        int * last_ids_m = (C.rank == 0 && C.d_last_ids.p) ? (C.d_last_ids.as<int>() + (size_t) m * ku) : nullptr;
        if (T == 1) {
            k_nemo_router512<<<1, 512, 0, st>>>(
                B.rlogits, lr.exp_probs_b, B.ids, B.wts, hits_m,
                c_.n_expert, ku, c_.router_bias_on_logits, c_.expert_weights_norm, c_.expert_weights_scale, last_ids_m);
        } else {
            k_nemo_router512_n<<<T, 512, 0, st>>>(
                B.rlogits, lr.exp_probs_b, B.ids, B.wts, hits_m,
                c_.n_expert, ku, c_.router_bias_on_logits, c_.expert_weights_norm, c_.expert_weights_scale, last_ids_m);
        }

        const void * q8_sc_p = B.q8_sc;
        if (!q8_sc_p) {
            quantize_q8_1(B.sc, B.q8, D, T, st);
            q8_sc_p = B.q8;
        }
        nemo_launch_lat_down(C, c_, lr, q8_sc_p, B.lat_norm, B.lat_in, T);

        // 2. Rank 0: async D2H of tiny router+latent mailbox (~3.1 KB for T=1) + record event BEFORE GPU experts!
        if (C.rank == 0) {
            G9_CK(hipMemcpyAsync(h_cpu_ids_, B.ids, (size_t) nz * sizeof(int), hipMemcpyDeviceToHost, st));
            G9_CK(hipMemcpyAsync(mb.weights, B.wts, (size_t) nz * sizeof(float), hipMemcpyDeviceToHost, st));
            G9_CK(hipMemcpyAsync(mb.inputs, B.lat_in, (size_t) T * c_.moe_latent * sizeof(float), hipMemcpyDeviceToHost, st));
            G9_CK(hipEventRecord(C.ev_ids, st));
        }

        // 3. GPU executes ONLY HBM2-resident experts (Zone-0 HQ + Zone-1 MXFP4; skips cold GTT experts immediately!)
        const uint8_t * const * up_tbl = C.d_up_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
        const uint8_t * const * dn_tbl = C.d_dn_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
        const bool has_hq = C.hq_tier_on && (C.hq_up_qt[m] != NEMO_EXP_QT_MXFP4 || C.hq_dn_qt[m] != NEMO_EXP_QT_MXFP4);
        const uint8_t * qt_m = has_hq ? (C.d_exp_qtype.as<const uint8_t>() + (size_t) m * c_.n_expert) : nullptr;
        const dim3 dn_grid(c_.moe_latent / 64, ku * T);
        if (has_hq) {
            k_nemo_mxfp4_up_act<true, false, true><<<dim3(ff / 64, ku, T), 256, 0, st>>>(
                up_tbl, B.ids, B.lat_in, B.h, c_.moe_latent, ff, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp,
                C.hbm_pool, C.hbm_bytes, qt_m);
            nemo_launch_hq_up_act<false>(C, m, up_tbl, B.ids, B.lat_in, B.h, c_.moe_latent, ff, ku, T, clamp_c, inv_clamp, st);
            if (C.dn_nsb >= 8) {
                k_nemo_mxfp4_down_w<8, true, false, true><<<dn_grid, 512, 0, st>>>(
                    dn_tbl, B.ids, B.wts, B.h, B.part, ff, c_.moe_latent, C.dn_nsb, C.dn_rg_bytes,
                    C.hbm_pool, C.hbm_bytes, qt_m);
            } else {
                k_nemo_mxfp4_down_w<4, true, false, true><<<dn_grid, 256, 0, st>>>(
                    dn_tbl, B.ids, B.wts, B.h, B.part, ff, c_.moe_latent, C.dn_nsb, C.dn_rg_bytes,
                    C.hbm_pool, C.hbm_bytes, qt_m);
            }
            nemo_launch_hq_down_w<false>(C, m, dn_tbl, B.ids, B.wts, B.h, B.part, ff, c_.moe_latent, ku * T, st);
        } else {
            k_nemo_mxfp4_up_act<true><<<dim3(ff / 64, ku, T), 256, 0, st>>>(
                up_tbl, B.ids, B.lat_in, B.h, c_.moe_latent, ff, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp,
                C.hbm_pool, C.hbm_bytes);
            if (C.dn_nsb >= 8) {
                k_nemo_mxfp4_down_w<8, true><<<dn_grid, 512, 0, st>>>(
                    dn_tbl, B.ids, B.wts, B.h, B.part, ff, c_.moe_latent, C.dn_nsb, C.dn_rg_bytes,
                    C.hbm_pool, C.hbm_bytes);
            } else {
                k_nemo_mxfp4_down_w<4, true><<<dn_grid, 256, 0, st>>>(
                    dn_tbl, B.ids, B.wts, B.h, B.part, ff, c_.moe_latent, C.dn_nsb, C.dn_rg_bytes,
                    C.hbm_pool, C.hbm_bytes);
            }
        }

        // 4. Shared Expert runs on GPU IN PARALLEL with host CPU cold-expert evaluation!
        if (!B.cur_q8_ready) quantize_q8_1(B.cur, B.q8, D, T, st);
        nemo_mv_q8_one(C, *lr.ffn_up_sh, B.q8, D / QK8, B.sh_h, ff, T);
        k_nemo_relu_sqr_clamp<<<(T * ff + 255) / 256, 256, 0, st>>>(B.sh_h, T * ff, clamp_c, inv_clamp, B.q8);
        nemo_mv_q8_one(C, *lr.ffn_down_sh, B.q8, ff / QK8, B.sh_out, D, T);
    });

    // Phase B: Host CPU evaluates all cold experts across all n_cards_ slices in DDR4 concurrently with GPUs!
    {
        ScopedDev sd(devs_[0]);
        G9_CK(hipEventSynchronize(card_[0]->ev_ids));
    }
    if (exp_->cfg.lookahead && exp_->predictor.active()) {
        exp_->predictor.observe_layer(m, h_cpu_ids_, ku);
    }
    int n_missed = 0;
    const int8_t * hot_m = exp_->in_hbm.data() + (size_t) m * c_.n_expert;
    for (int i = 0; i < nz; ++i) {
        const int e = h_cpu_ids_[i];
        if (e >= 0 && e < c_.n_expert && !hot_m[e]) {
            mb.expert_ids[i] = e;
            ++n_missed;
        } else {
            mb.expert_ids[i] = -1;
        }
    }
    if (n_missed > 0) {
        const uint64_t seq = cpu_tier_->notify_mailbox(m, T, ku, n_missed);
        cpu_tier_->wait_seq(seq);
    } else {
        (void) cpu_tier_->notify_mailbox(m, T, ku, 0);
    }

    // Phase C: Sum GPU hot partials + CPU cold partial (on rank 0 BEFORE cross-card sum so all ranks match bit-for-bit!) + RMSNorm + Latent Up
    const float * cpu_add_r0 = (n_missed > 0) ? d_cpu_lat_out_ : nullptr;
    each_card([&](NemoCard & C) {
        hipStream_t st = C.st;
        const auto & lr = C.L[il];
        const MoeBufs B = get_bufs(C);
        const float * cpu_add = (C.rank == 0) ? cpu_add_r0 : nullptr;

        if (C.comm) {
            float * const sum = C.pf_lat_sum.as<float>();
            k_nemo_sum_top10_n<<<T, 256, 0, st>>>(B.part, sum, c_.moe_latent, ku, cpu_add);
            C.sum(sum, T * c_.moe_latent);
            k_nemo_rmsnorm_n<<<T, 256, 0, st>>>(sum, nullptr, lr.ffn_routed_norm, B.lat_norm, c_.moe_latent, c_.eps_rms, B.q8);
        } else {
            k_nemo_xchg_rmsnorm<<<T, 256, 0, st>>>(
                B.part, lr.ffn_routed_norm, B.lat_norm, c_.moe_latent, ku, c_.eps_rms, D,
                C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other,
                C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim, cpu_add, B.q8);
        }
        nemo_launch_lat_up(C, c_, lr, B.q8, B.lat_up, B.sh_out, T);
    });
}

void NemoChonk::decode_cpu_tier(int pos, int var) {
    const int D = c_.n_embd;
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;

    if (exp_ && exp_->predictor.active()) exp_->predictor.reset_stream();

    each_card([&](NemoCard & C) {
        k_nemo_step_prep<<<1, 1, 0, C.st>>>(C.d_pos.as<int>(), pos, C.m9_step, 0);
        k_nemo_init_streams<<<(D + 255) / 256, 256, 0, C.st>>>(C.d_emb_pin, C.streams.as<float>(), D);
    });

    for (int il = 0; il < c_.n_layer; ++il) {
        each_card([&](NemoCard & C) {
            hipStream_t st = C.st;
            int * d_seq = C.d_xchg_seq.as<int>();
            const auto & lr = C.L[il];

            k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_attn_read, lr.attn_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
            if (lr.is_moe) {
                k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_moe_read, lr.ffn_pre_exp_norm, C.shortcut.as<float>(), D, c_.eps_rms, C.q8_sc.p);
            }

            if (lr.is_recr) {
                const int g = lr.sub_idx;
                float * qkv = C.qkv.as<float>();
                const int dq = C.gdp_h_loc * c_.ssm_state;
                const int dk = dq * c_.ssm_householder;
                const int dv = C.gdp_inner_loc * c_.ssm_householder;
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
                const size_t a = lr.sub_idx;
                const KvRotorCache * kr = C.kvr.empty() ? nullptr : &C.kvr[a];
                rec_mqa(C, c_, lr, kr ? nullptr : C.k_layer_f16(a),
                        kr ? nullptr : C.v_layer_f16(a),
                        C.ik_layer_ptr(a), kr, var, true);
            }

            C.sum(C.tmp_embd.as<float>(), D);
            k_nemo_hc_write<<<1, 256, 0, st>>>(
                C.streams.as<float>(), lr.hc_attn_mix, lr.hc_attn_write, C.tmp_embd.as<float>(), nullptr, D, D,
                C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);

            if (lr.has_ffn) {
                k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
                if (!lr.is_moe) {
                    const int ff_loc = c_.ffn_dense[il] / C.n_cards;
                    nemo_mv_q8_one(C, *lr.ffn_up, C.q8_buf.p, D / QK8, C.dense_h.as<float>(), ff_loc, 1);
                    k_nemo_relu_sqr_clamp<<<(ff_loc + 255) / 256, 256, 0, st>>>(C.dense_h.as<float>(), ff_loc, clamp_c, inv_clamp, C.q8_buf.p);
                    nemo_mv_q8_one(C, *lr.ffn_down, C.q8_buf.p, ff_loc / QK8, C.tmp_embd.as<float>(), D, 1);
                    C.sum(C.tmp_embd.as<float>(), D);
                    k_nemo_hc_write<<<1, 256, 0, st>>>(
                        C.streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.tmp_embd.as<float>(), nullptr, D, D,
                        C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);
                }
            }
        });

        if (card_[0]->L[il].is_moe) {
            run_moe_cpu_tier(il, 1, [](const NemoCard & C) { return moe_bufs_1(C, true); });
            each_card([&](NemoCard & C) {
                hipStream_t st = C.st;
                const auto & lr = C.L[il];
                C.sum(C.sh_out.as<float>(), D);
                k_nemo_hc_write<<<1, 256, 0, st>>>(
                    C.streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.sh_out.as<float>(), C.shard_lat_up ? nullptr : C.lat_up_out.as<float>(), D, D,
                    C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim);
            });
        }
    }

    each_card([&](NemoCard & C) {
        hipStream_t st = C.st;
        k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), C.hc_head_read, C.output_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
        nemo_mv_q8_one(C, *C.output_w, C.q8_buf.p, D / QK8, C.logits.as<float>(), C.v_loc, 1);
    });
}

void NemoChonk::verify_cpu_tier(int K, int pos0, int var, int n_plain) {
    const int D = c_.n_embd;
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    const float mqa_scale = 1.0f / sqrtf((float) c_.head_dim);
    const float idx_scale = 1.0f / sqrtf((float) (c_.idx_heads * c_.idx_dim));

    if (exp_ && exp_->predictor.active()) exp_->predictor.reset_stream();

    each_card([&](NemoCard & C) {
        k_nemo_step_prep<<<1, 1, 0, C.st>>>(C.d_pos.as<int>(), pos0, C.m9_step, 0);
        k_nemo_init_streams_n<<<(K * D + 255) / 256, 256, 0, C.st>>>(C.d_emb_pin, C.pf_streams.as<float>(), D, K);
        if (!C.kvr.empty()) k_nemo_pos_cols<<<1, 64, 0, C.st>>>(C.d_pos.as<int>(), K);
    });

    for (int il = 0; il < c_.n_layer; ++il) {
        each_card([&](NemoCard & C) {
            hipStream_t st = C.st;
            const RowPos pos = row_pos(C.d_pos.as<int>());
            float * const cur = C.pf_cur.as<float>(), * const upd = C.pf_tmp.as<float>(), * const streams = C.pf_streams.as<float>();
            void * const q8 = C.v_q8.p;
            auto write = [&](const float * mix, const float * w3, float * u, const float * extra) {
                C.sum(u, K * D);
                k_nemo_hc_write<<<K, 256, 0, st>>>(
                    streams, mix, w3, u, extra, D, D, C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other,
                    C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim);
            };
            const auto & lr = C.L[il];
            k_nemo_hc_read_n<<<K, 256, 0, st>>>(streams, lr.hc_attn_read, lr.attn_norm, cur, D, c_.eps_rms, q8);
            if (lr.is_moe) k_nemo_hc_read_n<<<K, 256, 0, st>>>(streams, lr.hc_moe_read, lr.ffn_pre_exp_norm, C.pf_shortcut.as<float>(), D, c_.eps_rms, C.q8_sc.p);

            if (lr.is_recr) {
                const size_t g = lr.sub_idx;
                const int H = C.gdp_h_loc, P = c_.ssm_householder;
                const int dq = H * c_.ssm_state, dk = dq * P, dv = C.gdp_inner_loc * P;
                float * const hq = C.v_hist.as<float>() + g * vmax_ * C.conv_dim_loc, * const hk = hq + (size_t) vmax_ * dq, * const hv = hk + (size_t) vmax_ * dk;
                float * const al = C.v_alpha.as<float>() + g * vmax_ * H, * const be = C.v_beta.as<float>() + g * vmax_ * P * H;
                const DevMat * gm[5] = {lr.wq, lr.wk, lr.wv, lr.wg, lr.ssm_beta};
                float * go[5] = {hq, hk, hv, C.pf_gate.as<float>(), be};
                const int64_t gs[5] = {dq, dk, dv, C.gdp_inner_loc, H * P};
                nemo_mv_q8_multi(C, gm, go, gs, 5, q8, D / QK8, K, false);
                nemo_mv_q8_one(C, *lr.ssm_alpha, q8, D / QK8, al, H, K, true);

                const size_t c_off = g * 3 * C.conv_dim_loc, s_off = g * H * c_.ssm_v_dim() * c_.ssm_state;
                k_nemo_conv_silu_n<<<(C.conv_dim_loc + 255) / 256, 256, 0, st>>>(
                    hq, hk, hv, C.conv_state.as<float>() + c_off, lr.ssm_conv1d, C.pf_mixed.as<float>(), dq, dk, dv, C.conv_dim_loc, K,
                    C.v_bak_conv.as<float>() + c_off);
                k_nemo_gdp_step_n<<<H, 256, 0, st>>>(
                    C.pf_mixed.as<float>(), C.pf_gate.as<float>(), al, be, lr.ssm_a, lr.ssm_dt_b, lr.ssm_norm,
                    C.ssm_state.as<float>() + s_off, C.pf_gdp_out.as<float>(), H, C.conv_dim_loc, K, c_.ssm_decay_min, c_.eps_rms,
                    C.v_bak_ssm.as<float>() + s_off);

                quantize_q8_1(C.pf_gdp_out.as<float>(), q8, C.gdp_inner_loc, K, st);
                nemo_mv_q8_one(C, *lr.wo, q8, C.gdp_inner_loc / QK8, upd, D, K);
            } else {
                const size_t a = lr.sub_idx;
                const int hq = C.attn_h_loc * c_.head_dim;
                const DevMat * am[4] = {lr.wq, lr.wk, lr.wv, lr.idx_k};
                float * ao[4] = {C.pf_aq.as<float>(), C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_ik.as<float>()};
                const int64_t as[4] = {hq, c_.head_dim, c_.head_dim, c_.idx_dim};
                nemo_mv_q8_multi(C, am, ao, as, 4, q8, D / QK8, K, false);

                const KvRotorCache * kr = C.kvr.empty() ? nullptr : &C.kvr[a];
                __half * kc = kr ? nullptr : C.k_layer_f16(a);
                __half * vc = kr ? nullptr : C.v_layer_f16(a);
                void * ikc = C.ik_layer_ptr(a);
                if (!kr) k_nemo_store_kv_n<<<K, 256, 0, st>>>(C.pf_ak.as<float>(), C.pf_av.as<float>(), kc, vc, pos, c_.head_dim);
                if (C.ik_q8) k_nemo_layernorm_ik_q8_n<<<K, 128, 0, st>>>(C.pf_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b, (NemoIkQ8Row *) ikc, pos, c_.eps_ln);
                else         k_nemo_layernorm_n<<<K, 256, 0, st>>>(C.pf_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b, nullptr, (__half *) ikc, pos, c_.idx_dim, c_.eps_ln);
                if (var) {
                    k_nemo_layernorm_n<<<K, 256, 0, st>>>(cur, lr.idx_q_norm, lr.idx_q_norm_b, C.pf_qn.as<float>(), nullptr, pos, D, c_.eps_ln);
                    quantize_q8_1(C.pf_qn.as<float>(), q8, D, K, st);
                    nemo_mv_q8_one(C, *lr.idx_q_b, q8, D / QK8, C.pf_iq.as<float>(), c_.idx_heads * c_.idx_dim, K);
                    k_nemo_idx_proj_n<<<dim3(c_.idx_heads, K), 256, 0, st>>>(lr.idx_proj, cur, C.pf_iw.as<float>(), D, idx_scale);
                    for (int t0 = 0; t0 < K; t0 += C.pf_score_rows) {
                        const int rows = std::min(C.pf_score_rows, K - t0);
                        if (C.ik_q8)
                            k_nemo_idx_score_n_q8<<<dim3(256, rows), 256, 0, st>>>(
                                C.pf_iq.as<float>(), C.pf_iw.as<float>(), (const NemoIkQ8Row *) ikc, C.pf_scores.as<float>(), pos, t0, o_.n_ctx);
                        else
                            k_nemo_idx_score_n<<<dim3(256, rows), 256, 0, st>>>(
                                C.pf_iq.as<float>(), C.pf_iw.as<float>(), (const __half *) ikc, C.pf_scores.as<float>(), pos, t0, o_.n_ctx);
                        launch_idx_topk_n(st, C.topk_radix, rows, C.pf_scores.as<float>(), pos, t0, o_.n_ctx, c_.idx_topk, C.pf_topk_all.as<int>());
                    }
                }
                if (kr)
                    rec_kv_rotor(C, c_, *kr, C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_aq.as<float>(), C.pf_topk_all.as<int>(), n_plain, K,
                                 0, C.d_pos.as<int>(), C.pf_aout.as<float>());
                else if (mqa_v2_ && K >= 8 && C.attn_h_loc % 4 == 0)
                    k_nemo_mqa_verify_v2<4><<<dim3(C.attn_h_loc / 4, K), 256, 0, st>>>(
                        C.pf_aq.as<float>(), kc, vc, var ? C.pf_topk_all.as<int>() : nullptr, pos, C.attn_h_loc, c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                else if (mqa_v2_ && C.attn_h_loc % 2 == 0)
                    k_nemo_mqa_verify_v2<2><<<dim3(C.attn_h_loc / 2, K), 256, 0, st>>>(
                        C.pf_aq.as<float>(), kc, vc, var ? C.pf_topk_all.as<int>() : nullptr, pos, C.attn_h_loc, c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                else
                    k_nemo_mqa_n<<<dim3(C.attn_h_loc, K), 256, 0, st>>>(
                        C.pf_aq.as<float>(), kc, vc, var ? C.pf_topk_all.as<int>() : nullptr, pos, c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                quantize_q8_1(C.pf_aout.as<float>(), q8, hq, K, st);
                nemo_mv_q8_one(C, *lr.wo, q8, hq / QK8, upd, D, K);
            }
            write(lr.hc_attn_mix, lr.hc_attn_write, upd, nullptr);

            if (!lr.has_ffn) return;
            k_nemo_hc_read_n<<<K, 256, 0, st>>>(streams, lr.hc_ffn_read, lr.ffn_norm, cur, D, c_.eps_rms, q8);
            if (!lr.is_moe) {
                const int ff = c_.ffn_dense[il] / C.n_cards;
                float * const h = C.pf_dense_h.as<float>();
                nemo_mv_q8_one(C, *lr.ffn_up, q8, D / QK8, h, ff, K);
                k_nemo_relu_sqr_clamp<<<(K * ff + 255) / 256, 256, 0, st>>>(h, K * ff, clamp_c, inv_clamp, q8);
                nemo_mv_q8_one(C, *lr.ffn_down, q8, ff / QK8, upd, D, K);
                write(lr.hc_ffn_mix, lr.hc_ffn_write, upd, nullptr);
            }
        });

        if (card_[0]->L[il].is_moe) {
            run_moe_cpu_tier(il, K, [](const NemoCard & C) { return moe_bufs_n(C, true); });
            each_card([&](NemoCard & C) {
                hipStream_t st = C.st;
                const auto & lr = C.L[il];
                C.sum(C.pf_sh_out.as<float>(), K * D);
                k_nemo_hc_write<<<K, 256, 0, st>>>(
                    C.pf_streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.pf_sh_out.as<float>(), C.shard_lat_up ? nullptr : C.pf_lat_up.as<float>(), D, D,
                    C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim);
            });
        }
    }

    each_card([&](NemoCard & C) {
        hipStream_t st = C.st;
        k_nemo_hc_read_n<<<K, 256, 0, st>>>(C.pf_streams.as<float>(), C.hc_head_read, C.output_norm, C.pf_cur.as<float>(), D, c_.eps_rms, C.v_q8.p);
        nemo_mv_q8_one(C, *C.output_w, C.v_q8.p, D / QK8, C.v_logits.as<float>(), C.v_loc, K);
        k_nemo_top2<<<dim3(TOP2_PARTS, K), 256, 0, st>>>(C.v_logits.as<float>(), C.v_loc, C.v_off, C.d_top);
    });
}

const float * NemoChonk::decode(int token) {
    no_verify("decode");
    if (n_past_ >= o_.n_ctx) throw std::runtime_error("nemochonk: context length exceeded");
    unbind_oracle_slots();
    maybe_promote(1);
    if (emb_busy_) sync_all();

    embed_row(f_, *emb_, token, h_emb_pin_);
    const int pos = n_past_;
    const int var = (pos + 1 > c_.idx_topk) ? 1 : 0;
    const int D = c_.n_embd;
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    const float standalone_prune = (hbm_draft_cfg_.enabled || hbm_mtp_) ? 0.0f : hbm_draft_cfg_.prune_thresh;

    if (cpu_tier_) {
        decode_cpu_tier(pos, var);
        emb_busy_ = true;
        logits_row_ = -1;
        ++n_past_;
        if (mtp_) mtp_feed(&token, 1, false);
        return card_[0]->logits.as<float>();
    }

    auto record_step = [&](NemoCard & C, int variant) {
        hipStream_t st = C.st;
        int * d_seq = C.d_xchg_seq.as<int>();

        k_nemo_init_streams<<<(D + 255) / 256, 256, 0, st>>>(C.d_emb_pin, C.streams.as<float>(), D);

        for (int il = 0; il < c_.n_layer; ++il) {
            const auto & lr = C.L[il];

            // 1. Wide-residual read: attn input AND (if MoE) shortcut input BEFORE mixer! (fused bit-exact q8_1)
            k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_attn_read, lr.attn_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
            if (lr.is_moe) {
                k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_moe_read, lr.ffn_pre_exp_norm, C.shortcut.as<float>(), D, c_.eps_rms, C.q8_sc.p);
            }

            // 2. Mixer: GDP or Sparse-MQA (tensor-split across heads!)
            if (lr.is_recr) {
                const int g = lr.sub_idx;
                float * qkv = C.qkv.as<float>();
                const int dq = C.gdp_h_loc * c_.ssm_state;                     // 1536 on two cards
                const int dk = dq * c_.ssm_householder;                        // 4608
                const int dv = C.gdp_inner_loc * c_.ssm_householder;           // 2304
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
                const size_t a = lr.sub_idx;
                const KvRotorCache * kr = C.kvr.empty() ? nullptr : &C.kvr[a];
                rec_mqa(C, c_, lr, kr ? nullptr : C.k_layer_f16(a),
                        kr ? nullptr : C.v_layer_f16(a),
                        C.ik_layer_ptr(a), kr, variant, true);
            }

            // 3. Fused 3-stream write + cross-card sum of mixer output (3072 floats = 12 KiB)
            C.sum(C.tmp_embd.as<float>(), D);
            k_nemo_hc_write<<<1, 256, 0, st>>>(
                C.streams.as<float>(), lr.hc_attn_mix, lr.hc_attn_write, C.tmp_embd.as<float>(), nullptr, D, D,
                C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);

            // 4. FFN (Dense or Latent Shortcut MoE)
            if (lr.has_ffn) {
                k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
                if (!lr.is_moe) {
                    const int ff_loc = c_.ffn_dense[il] / C.n_cards;
                    nemo_mv_q8_one(C, *lr.ffn_up, C.q8_buf.p, D / QK8, C.dense_h.as<float>(), ff_loc, 1);
                    k_nemo_relu_sqr_clamp<<<(ff_loc + 255) / 256, 256, 0, st>>>(C.dense_h.as<float>(), ff_loc, clamp_c, inv_clamp, C.q8_buf.p);
                    nemo_mv_q8_one(C, *lr.ffn_down, C.q8_buf.p, ff_loc / QK8, C.tmp_embd.as<float>(), D, 1);
                    C.sum(C.tmp_embd.as<float>(), D);
                    k_nemo_hc_write<<<1, 256, 0, st>>>(
                        C.streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.tmp_embd.as<float>(), nullptr, D, D,
                        C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);
                } else {
                    rec_moe(C, c_, lr, moe_bufs_1(C, true), 1, standalone_prune);

                    // Fused cross-card sum of sh_out + add lat_up_out (already folded into sh_out when shard_lat_up) + 3-stream write!
                    C.sum(C.sh_out.as<float>(), D);
                    k_nemo_hc_write<<<1, 256, 0, st>>>(
                        C.streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.sh_out.as<float>(), C.shard_lat_up ? nullptr : C.lat_up_out.as<float>(), D, D,
                        C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);
                }
            }
        }

        // Final head: read(hc_head_read, output_norm) -> fused q8_1 -> row-split output.weight
        k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), C.hc_head_read, C.output_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
        nemo_mv_q8_one(C, *C.output_w, C.q8_buf.p, D / QK8, C.logits.as<float>(), C.v_loc, 1);
    };

    launch_step(DGraphs::key(1, var), pos, [&](NemoCard & C) { record_step(C, var); });

    emb_busy_ = true;
    logits_row_ = -1;
    ++n_past_;
    if (mtp_) mtp_feed(&token, 1, false);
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
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        if (pf_slim_tight_) card_[r]->gemm->release_scratch();
        else                card_[r]->gemm->end_prefill();
    }
}

void NemoChonk::forward_chunk(const int32_t * tokens, int T, bool need_logits, float * all_logits) {
    no_verify("forward");
    unbind_oracle_slots();
    sync_all();
    const int pos0 = n_past_;
    const int D = c_.n_embd;
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    const float mqa_scale = 1.0f / sqrtf((float) c_.head_dim);
    const float idx_scale = 1.0f / sqrtf((float) (c_.idx_heads * c_.idx_dim));

    // 1. CPU embedding lookup for T tokens -> upload to every card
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

    const bool f16 = pf_f16_;
    const bool x16 = pf_x16_;
    const bool dev_xchg = fused_ && pf_dev_xchg_;
    const bool moe_dev = pf_moe_dev_ && !card_[0]->cold_store;
    const bool use_pf_stage = moe_dev && pf_stage_gtt_ && card_[0]->stage_slots > 0;
    const bool gdp_pf = pf_gdp_;
    const bool mqa_v2 = mqa_v2_;
    const size_t slot_elems = (size_t) o_.n_ubatch * D;

    // Legacy host-sync exchange helpers (used only when G9_NEMO_PF_DEV_XCHG=0 on fused 2-card path)
    auto xchg_start_legacy = [&](NemoScratchBuf NemoCard::* buf, int n_floats) {
        const int slot = pf_->slot;
        pf_->slot = (slot + 1) % PF_SLOTS;
        for (int r = 0; r < 2; ++r) {
            ScopedDev sd(devs_[r]);
            G9_CK(hipMemcpyAsync(h_pf_xchg_[r] + (size_t) slot * o_.n_ubatch * D, (card_[r].get()->*buf).p, (size_t) n_floats * sizeof(float), hipMemcpyDeviceToHost, card_[r]->st));
        }
        return slot;
    };
    auto xchg_other_legacy = [&](const NemoCard & C, int slot) -> const float * {
        return C.d_pf_other ? C.d_pf_other + (size_t) slot * o_.n_ubatch * D : nullptr;
    };

    // Cross-card sum (T * D) + 3-stream write: zero host sync on both fused (GPU spin-wait) and CommN paths!
    auto do_hc_write = [&](int il, bool is_ffn, NemoScratchBuf NemoCard::* buf_f, NemoScratchBuf NemoCard::* buf_h,
                           NemoScratchBuf NemoCard::* extra_f, NemoScratchBuf NemoCard::* extra_h) {
        if (n_cards_ == 1) {
            ScopedDev sd(devs_[0]);
            NemoCard & C = *card_[0];
            const auto & lr = C.L[il];
            const float * mix = is_ffn ? lr.hc_ffn_mix : lr.hc_attn_mix;
            const float * w3  = is_ffn ? lr.hc_ffn_write : lr.hc_attn_write;
            const int n_blk = (T * D + 255) / 256;
            if (f16)
                k_nemo_hc_write_h_n<true, true><<<n_blk, 256, 0, C.st>>>(
                    C.pf_streams.as<float>(), mix, w3, (C.*buf_h).p, extra_h ? (C.*extra_h).p : nullptr, D, T);
            else
                k_nemo_hc_write_n<<<n_blk, 256, 0, C.st>>>(
                    C.pf_streams.as<float>(), mix, w3, (C.*buf_f).as<float>(), nullptr, extra_f ? (C.*extra_f).as<float>() : nullptr, D, T);
            return;
        }
        if (dev_xchg) {
            const uint32_t seq = ++pf_xchg_seq_;
            const int nb = pf_xchg_blocks(T * D);
            each_card([&](NemoCard & C) {
                const auto & lr = C.L[il];
                const float * mix = is_ffn ? lr.hc_ffn_mix : lr.hc_attn_mix;
                const float * w3  = is_ffn ? lr.hc_ffn_write : lr.hc_attn_write;
                const void * u = f16 ? (C.*buf_h).p : (C.*buf_f).p;
                const void * e = extra_f ? (f16 ? (C.*extra_h).p : (C.*extra_f).p) : nullptr;
                if (f16 && x16)
                    k_nemo_hc_write_xchg_n<true, true, true><<<nb, 256, 0, C.st>>>(
                        C.pf_streams.as<float>(), mix, w3, u, e, D, T, slot_elems, C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
                else if (f16 && !x16)
                    k_nemo_hc_write_xchg_n<true, true, false><<<nb, 256, 0, C.st>>>(
                        C.pf_streams.as<float>(), mix, w3, u, e, D, T, slot_elems, C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
                else if (!f16 && x16)
                    k_nemo_hc_write_xchg_n<false, false, true><<<nb, 256, 0, C.st>>>(
                        C.pf_streams.as<float>(), mix, w3, u, e, D, T, slot_elems, C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
                else
                    k_nemo_hc_write_xchg_n<false, false, false><<<nb, 256, 0, C.st>>>(
                        C.pf_streams.as<float>(), mix, w3, u, e, D, T, slot_elems, C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
            });
            return;
        }
        if (comm_) {
            each_card([&](NemoCard & C) {
                const auto & lr = C.L[il];
                const float * mix = is_ffn ? lr.hc_ffn_mix : lr.hc_attn_mix;
                const float * w3  = is_ffn ? lr.hc_ffn_write : lr.hc_attn_write;
                if (x16) {
                    if (!f16) k_nemo_f2h_n<<<((T * D + 3) / 4 + 255) / 256, 256, 0, C.st>>>((C.*buf_f).as<float>(), (C.*buf_h).as<__half>(), T * D);
                    C.sum_h((C.*buf_h).as<__half>(), (C.*buf_f).as<float>(), T * D);
                } else {
                    if (f16) k_nemo_h2f_n<<<((T * D + 3) / 4 + 255) / 256, 256, 0, C.st>>>((C.*buf_h).as<__half>(), (C.*buf_f).as<float>(), T * D);
                    C.sum((C.*buf_f).as<float>(), T * D);
                }
                if (f16)
                    k_nemo_hc_write_h_n<false, true><<<(T * D + 255) / 256, 256, 0, C.st>>>(
                        C.pf_streams.as<float>(), mix, w3, (C.*buf_f).p, extra_h ? (C.*extra_h).p : nullptr, D, T);
                else
                    k_nemo_hc_write_n<<<(T * D + 255) / 256, 256, 0, C.st>>>(
                        C.pf_streams.as<float>(), mix, w3, (C.*buf_f).as<float>(), nullptr, extra_f ? (C.*extra_f).as<float>() : nullptr, D, T);
            });
            return;
        }
        // Legacy fused host-sync fallback (G9_NEMO_PF_DEV_XCHG=0)
        if (f16) {
            each_card([&](NemoCard & C) {
                k_nemo_h2f_n<<<((T * D + 3) / 4 + 255) / 256, 256, 0, C.st>>>((C.*buf_h).as<__half>(), (C.*buf_f).as<float>(), T * D);
                if (extra_h) k_nemo_h2f_n<<<((T * D + 3) / 4 + 255) / 256, 256, 0, C.st>>>((C.*extra_h).as<__half>(), (C.*extra_f).as<float>(), T * D);
            });
        }
        const int sl = xchg_start_legacy(buf_f, T * D);
        sync_all();
        each_card([&](NemoCard & C) {
            const auto & lr = C.L[il];
            const float * mix = is_ffn ? lr.hc_ffn_mix : lr.hc_attn_mix;
            const float * w3  = is_ffn ? lr.hc_ffn_write : lr.hc_attn_write;
            k_nemo_hc_write_n<<<(T * D + 255) / 256, 256, 0, C.st>>>(
                C.pf_streams.as<float>(), mix, w3, (C.*buf_f).as<float>(), xchg_other_legacy(C, sl), extra_f ? (C.*extra_f).as<float>() : nullptr, D, T);
        });
    };

    // Cross-card sum of MoE latent (T * moe_latent) + RMSNorm (ffn_routed_norm) -> pf_lat_norm(_h)
    auto do_lat_rmsnorm = [&](int il) {
        const int L = c_.moe_latent;
        if (n_cards_ == 1) {
            ScopedDev sd(devs_[0]);
            NemoCard & C = *card_[0];
            const auto & lr = C.L[il];
            if (f16) k_nemo_rmsnorm_h_n<<<T, 256, 0, C.st>>>(C.pf_lat_sum.as<float>(), nullptr, lr.ffn_routed_norm, C.pf_lat_norm_h.as<__half>(), L, c_.eps_rms);
            else     k_nemo_rmsnorm_n<<<T, 256, 0, C.st>>>(C.pf_lat_sum.as<float>(), nullptr, lr.ffn_routed_norm, C.pf_lat_norm.as<float>(), L, c_.eps_rms);
            return;
        }
        if (dev_xchg) {
            const uint32_t seq = ++pf_xchg_seq_;
            const int nb = std::min(T, PF_XCHG_NB);
            each_card([&](NemoCard & C) {
                const auto & lr = C.L[il];
                void * dst = f16 ? C.pf_lat_norm_h.p : C.pf_lat_norm.p;
                if (f16 && x16)
                    k_nemo_rmsnorm_xchg_n<true, true><<<nb, 256, 0, C.st>>>(
                        C.pf_lat_sum.as<float>(), lr.ffn_routed_norm, dst, L, T, c_.eps_rms, slot_elems, C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
                else if (f16 && !x16)
                    k_nemo_rmsnorm_xchg_n<true, false><<<nb, 256, 0, C.st>>>(
                        C.pf_lat_sum.as<float>(), lr.ffn_routed_norm, dst, L, T, c_.eps_rms, slot_elems, C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
                else if (!f16 && x16)
                    k_nemo_rmsnorm_xchg_n<false, true><<<nb, 256, 0, C.st>>>(
                        C.pf_lat_sum.as<float>(), lr.ffn_routed_norm, dst, L, T, c_.eps_rms, slot_elems, C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
                else
                    k_nemo_rmsnorm_xchg_n<false, false><<<nb, 256, 0, C.st>>>(
                        C.pf_lat_sum.as<float>(), lr.ffn_routed_norm, dst, L, T, c_.eps_rms, slot_elems, C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
            });
            return;
        }
        if (comm_) {
            each_card([&](NemoCard & C) {
                const auto & lr = C.L[il];
                if (x16) C.sum_h(C.pf_lat_sum_h.as<__half>(), C.pf_lat_sum.as<float>(), T * L);
                else     C.sum(C.pf_lat_sum.as<float>(), T * L);
                if (f16) k_nemo_rmsnorm_h_n<<<T, 256, 0, C.st>>>(C.pf_lat_sum.as<float>(), nullptr, lr.ffn_routed_norm, C.pf_lat_norm_h.as<__half>(), L, c_.eps_rms);
                else     k_nemo_rmsnorm_n<<<T, 256, 0, C.st>>>(C.pf_lat_sum.as<float>(), nullptr, lr.ffn_routed_norm, C.pf_lat_norm.as<float>(), L, c_.eps_rms);
            });
            return;
        }
        const int sl_lat = xchg_start_legacy(&NemoCard::pf_lat_sum, T * L);
        sync_all();
        each_card([&](NemoCard & C) {
            const auto & lr = C.L[il];
            if (f16) k_nemo_rmsnorm_h_n<<<T, 256, 0, C.st>>>(C.pf_lat_sum.as<float>(), xchg_other_legacy(C, sl_lat), lr.ffn_routed_norm, C.pf_lat_norm_h.as<__half>(), L, c_.eps_rms);
            else     k_nemo_rmsnorm_n<<<T, 256, 0, C.st>>>(C.pf_lat_sum.as<float>(), xchg_other_legacy(C, sl_lat), lr.ffn_routed_norm, C.pf_lat_norm.as<float>(), L, c_.eps_rms);
        });
    };

    // All-gather dim-1 sharded ffn_latent_down output: pf_lat_norm(_h)[T][lat_loc] -> pf_lat_in(_h)[T][L] (bit-exact!).
    auto do_lat_down_allgather = [&]() {
        const int L = c_.moe_latent;
        if (dev_xchg) {
            const uint32_t seq = ++pf_xchg_seq_;
            const int nb = std::min(T, PF_XCHG_NB);
            each_card([&](NemoCard & C) {
                if (f16)
                    k_nemo_lat_down_allgather_xchg_n<true><<<nb, 256, 0, C.st>>>(
                        C.pf_lat_norm_h.p, C.pf_lat_in_h.p, C.lat_loc, L, T, C.rank, slot_elems,
                        C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
                else
                    k_nemo_lat_down_allgather_xchg_n<false><<<nb, 256, 0, C.st>>>(
                        C.pf_lat_norm.p, C.pf_lat_in.p, C.lat_loc, L, T, C.rank, slot_elems,
                        C.d_pf_mine, C.d_pf_other, C.d_pf_fm, C.d_pf_fo, seq, C.d_xchg_err, C.wait_lim);
            });
            return;
        }
        if (comm_) {
            each_card([&](NemoCard & C) {
                if (f16) k_nemo_lat_down_scatter_zero<true><<<T, 256, 0, C.st>>>(C.pf_lat_norm_h.p, C.pf_lat_in.as<float>(), C.lat_loc, L, C.rank);
                else     k_nemo_lat_down_scatter_zero<false><<<T, 256, 0, C.st>>>(C.pf_lat_norm.p, C.pf_lat_in.as<float>(), C.lat_loc, L, C.rank);
                C.sum(C.pf_lat_in.as<float>(), T * L);
                if (f16) k_nemo_f2h_n<<<((T * L + 3) / 4 + 255) / 256, 256, 0, C.st>>>(C.pf_lat_in.as<float>(), C.pf_lat_in_h.as<__half>(), T * L);
            });
            return;
        }
        // Legacy fused host-sync fallback (G9_NEMO_PF_DEV_XCHG=0)
        const int lat_loc = card_[0]->lat_loc;
        if (f16) {
            each_card([&](NemoCard & C) {
                k_nemo_h2f_n<<<((T * C.lat_loc + 3) / 4 + 255) / 256, 256, 0, C.st>>>(C.pf_lat_norm_h.as<__half>(), C.pf_lat_norm.as<float>(), T * C.lat_loc);
            });
        }
        const int sl_ld = xchg_start_legacy(&NemoCard::pf_lat_norm, T * lat_loc);
        sync_all();
        each_card([&](NemoCard & C) {
            const int nb = (T * C.lat_loc + 255) / 256;
            if (f16) k_nemo_lat_down_merge_2<true><<<nb, 256, 0, C.st>>>(C.pf_lat_norm_h.p, xchg_other_legacy(C, sl_ld), C.pf_lat_in_h.p, C.lat_loc, L, T, C.rank);
            else     k_nemo_lat_down_merge_2<false><<<nb, 256, 0, C.st>>>(C.pf_lat_norm.p, xchg_other_legacy(C, sl_ld), C.pf_lat_in.p, C.lat_loc, L, T, C.rank);
        });
    };

    // Launch MQA prefill (FA2 v_pk_fma_f16 dense + multi-head v_pk_fma_f16 sparse when mqa_v2)
    auto launch_mqa_v2_pf = [&](NemoCard & C, const void * q_ptr, int q_stride, const __half * kc, const __half * vc,
                                const int * idx_all, void * out_ptr) {
        hipStream_t st = C.st;
        const int n_dense = std::max(0, std::min(T, c_.idx_topk - pos0));
        if (n_dense > 0) {
#ifdef G9_GFX900
            const int n_blk = (C.attn_h_loc * n_dense + 31) / 32;
            if (f16)
                k_nemo_mqa_fa2_dense<true, true><<<n_blk, 256, 0, st>>>(q_ptr, q_stride, kc, vc, out_ptr, n_dense, pos0, C.attn_h_loc, mqa_scale);
            else
                k_nemo_mqa_fa2_dense<false, false><<<n_blk, 256, 0, st>>>(q_ptr, q_stride, kc, vc, out_ptr, n_dense, pos0, C.attn_h_loc, mqa_scale);
#else
            k_nemo_mqa_n<<<dim3(C.attn_h_loc, n_dense), 256, 0, st>>>(
                C.pf_aq.as<float>(), kc, vc, nullptr, row_pos(pos0), c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
            if (f16) k_nemo_f2h_n<<<((n_dense * C.attn_h_loc * c_.head_dim + 3) / 4 + 255) / 256, 256, 0, st>>>(
                C.pf_aout.as<float>(), (__half *) out_ptr, n_dense * C.attn_h_loc * c_.head_dim);
#endif
        }
        if (n_dense < T) {
            const int n_sp = T - n_dense;
            auto go_sp = [&](auto ht_tag) {
                constexpr int HT = decltype(ht_tag)::value;
                const dim3 g(C.attn_h_loc / HT, n_sp);
                if (f16)
                    k_nemo_mqa_sparse_v2<HT, true, true><<<g, 256, 0, st>>>(q_ptr, q_stride, kc, vc, idx_all, n_dense, C.attn_h_loc, c_.idx_topk, mqa_scale, out_ptr);
                else
                    k_nemo_mqa_sparse_v2<HT, false, false><<<g, 256, 0, st>>>(q_ptr, q_stride, kc, vc, idx_all, n_dense, C.attn_h_loc, c_.idx_topk, mqa_scale, out_ptr);
            };
            if (C.attn_h_loc % 8 == 0)      go_sp(std::integral_constant<int, 8>{});
            else if (C.attn_h_loc % 4 == 0) go_sp(std::integral_constant<int, 4>{});
            else if (C.attn_h_loc % 2 == 0) go_sp(std::integral_constant<int, 2>{});
            else                            go_sp(std::integral_constant<int, 1>{});
        }
    };

    int * const h_ids = pf_->ids;
    std::vector<NemoExpGrp> & h_grps = pf_->grps;
    auto & b_tok = pf_->b_tok;
    auto & b_item = pf_->b_item;

    for (int il = 0; il < c_.n_layer; ++il) {
        // ---- Mixer on every card ----
        each_card([&](NemoCard & C) {
            const auto & lr = C.L[il];
            hipStream_t st = C.st;

            if (f16) {
                const bool need_cur_f = (!lr.is_recr && pos0 + T > c_.idx_topk) || (lr.is_recr && !gdp_pf);
                k_nemo_hc_read_h_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_attn_read, lr.attn_norm,
                                                      C.pf_cur_h.as<__half>(), need_cur_f ? C.pf_cur.as<float>() : nullptr, D, c_.eps_rms);
                if (lr.is_moe) {
                    k_nemo_hc_read_h_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_moe_read, lr.ffn_pre_exp_norm,
                                                          C.pf_sc_h.as<__half>(), nullptr, D, c_.eps_rms);
                }
            } else {
                k_nemo_hc_read_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_attn_read, lr.attn_norm, C.pf_cur.as<float>(), D, c_.eps_rms);
                if (lr.is_moe) {
                    k_nemo_hc_read_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_moe_read, lr.ffn_pre_exp_norm, C.pf_shortcut.as<float>(), D, c_.eps_rms);
                }
            }

            if (lr.is_recr) {
                const int g = lr.sub_idx;
                const DevMat * gm4[4] = {lr.wq, lr.wk, lr.wv, lr.wg};
                const DevMat * gm2[2] = {lr.ssm_alpha, lr.ssm_beta};
                float * c_st = C.conv_state.as<float>() + (size_t) g * 3 * C.conv_dim_loc;
                float * s_st = C.ssm_state.as<float>() + (size_t) g * C.gdp_h_loc * c_.ssm_v_dim() * c_.ssm_state;

                if (f16 && gdp_pf) {
                    const int qkvg_stride = C.conv_dim_loc + C.gdp_inner_loc;
                    C.gemm->run_multi_h(gm4, 4, C.pf_cur_h.p, C.pf_out_h.p, T);
                    C.gemm->run_multi_h(gm2, 2, C.pf_cur_h.p, C.pf_ab_h.p, T);
                    k_nemo_conv_silu_h_n<<<(C.conv_dim_loc + 255) / 256, 256, 0, st>>>(
                        C.pf_out_h.as<__half>(), qkvg_stride, c_st, lr.ssm_conv1d, C.pf_mixed.as<float>(), C.conv_dim_loc, T);
                    k_nemo_gdp_prep_pf<true><<<dim3(C.gdp_h_loc, T), 256, 0, st>>>(
                        C.pf_mixed.as<float>(), C.pf_ab_h.p, C.pf_alpha.as<float>(), C.pf_beta.as<float>(),
                        lr.ssm_a, lr.ssm_dt_b, C.gdp_h_loc, C.conv_dim_loc, c_.ssm_decay_min);
                    k_nemo_gdp_pf_chunk<<<dim3(16, C.gdp_h_loc), 128, 0, st>>>(
                        C.pf_mixed.as<float>(), C.pf_alpha.as<float>(), C.pf_beta.as<float>(),
                        s_st, C.pf_gdp_out.as<float>(), C.gdp_h_loc, C.conv_dim_loc, T);
                    k_nemo_gdp_norm_pf<true, true><<<dim3(C.gdp_h_loc, T), 64, 0, st>>>(
                        C.pf_gdp_out.as<float>(), C.pf_out_h.p, qkvg_stride, C.conv_dim_loc,
                        lr.ssm_norm, C.pf_gdp_out_h.p, C.gdp_h_loc, c_.eps_rms);
                    C.gemm->run_h(*lr.wo, C.pf_gdp_out_h.p, C.pf_tmp_h.p, T);
                } else {
                    float * go4[4] = {C.pf_q.as<float>(), C.pf_k.as<float>(), C.pf_v.as<float>(), C.pf_gate.as<float>()};
                    C.gemm->run_multi(gm4, 4, C.pf_cur.as<float>(), D, go4, T);
                    float * go2[2] = {C.pf_alpha.as<float>(), C.pf_beta.as<float>()};
                    C.gemm->run_multi(gm2, 2, C.pf_cur.as<float>(), D, go2, T);

                    const int dq = C.gdp_h_loc * c_.ssm_state;
                    const int dk = dq * c_.ssm_householder;
                    const int dv = C.gdp_inner_loc * c_.ssm_householder;
                    k_nemo_conv_silu_n<<<(C.conv_dim_loc + 255) / 256, 256, 0, st>>>(
                        C.pf_q.as<float>(), C.pf_k.as<float>(), C.pf_v.as<float>(),
                        c_st, lr.ssm_conv1d, C.pf_mixed.as<float>(), dq, dk, dv, C.conv_dim_loc, T, nullptr);

                    if (gdp_pf) {
                        k_nemo_gdp_prep_pf<false><<<dim3(C.gdp_h_loc, T), 256, 0, st>>>(
                            C.pf_mixed.as<float>(), nullptr, C.pf_alpha.as<float>(), C.pf_beta.as<float>(),
                            lr.ssm_a, lr.ssm_dt_b, C.gdp_h_loc, C.conv_dim_loc, c_.ssm_decay_min);
                        k_nemo_gdp_pf_chunk<<<dim3(16, C.gdp_h_loc), 128, 0, st>>>(
                            C.pf_mixed.as<float>(), C.pf_alpha.as<float>(), C.pf_beta.as<float>(),
                            s_st, C.pf_gdp_out.as<float>(), C.gdp_h_loc, C.conv_dim_loc, T);
                        k_nemo_gdp_norm_pf<false, false><<<dim3(C.gdp_h_loc, T), 64, 0, st>>>(
                            C.pf_gdp_out.as<float>(), C.pf_gate.p, C.gdp_inner_loc, 0,
                            lr.ssm_norm, C.pf_gdp_out.p, C.gdp_h_loc, c_.eps_rms);
                    } else {
                        k_nemo_gdp_step_n<<<C.gdp_h_loc, 256, 0, st>>>(
                            C.pf_mixed.as<float>(), C.pf_gate.as<float>(), C.pf_alpha.as<float>(), C.pf_beta.as<float>(),
                            lr.ssm_a, lr.ssm_dt_b, lr.ssm_norm, s_st, C.pf_gdp_out.as<float>(),
                            C.gdp_h_loc, C.conv_dim_loc, T, c_.ssm_decay_min, c_.eps_rms, nullptr);
                    }
                    C.gemm->run(*lr.wo, C.pf_gdp_out.as<float>(), C.gdp_inner_loc, C.pf_tmp.as<float>(), D, T);
                    if (f16) k_nemo_f2h_n<<<((T * D + 3) / 4 + 255) / 256, 256, 0, st>>>(C.pf_tmp.as<float>(), C.pf_tmp_h.as<__half>(), T * D);
                }
            } else {
                const int a = lr.sub_idx;
                const int hq = C.attn_h_loc * c_.head_dim;
                const DevMat * am4[4] = {lr.wq, lr.wk, lr.wv, lr.idx_k};
                const KvRotorCache * kr = C.kvr.empty() ? nullptr : &C.kvr[a];
                __half * kc = kr ? nullptr : C.k_layer_f16((size_t) a);
                __half * vc = kr ? nullptr : C.v_layer_f16((size_t) a);
                void * ikc = C.ik_layer_ptr((size_t) a);
                const int mqa_stride = hq + 2 * c_.head_dim + c_.idx_dim;

                if (f16) {
                    C.gemm->run_multi_h(am4, 4, C.pf_cur_h.p, C.pf_out_h.p, T);
                    if (!kr) k_nemo_store_kv_h_n<<<T, 256, 0, st>>>(C.pf_out_h.as<__half>(), mqa_stride, hq, hq + c_.head_dim, kc, vc, row_pos(pos0), c_.head_dim);
                    if (C.ik_q8)
                        k_nemo_layernorm_ik_q8_h_n<<<T, 128, 0, st>>>(C.pf_out_h.as<__half>(), mqa_stride, hq + 2 * c_.head_dim,
                                                                      lr.idx_k_norm, lr.idx_k_norm_b, (NemoIkQ8Row *) ikc, row_pos(pos0), c_.eps_ln);
                    else
                        k_nemo_layernorm_h_n<<<T, 256, 0, st>>>(C.pf_out_h.as<__half>(), mqa_stride, hq + 2 * c_.head_dim,
                                                                lr.idx_k_norm, lr.idx_k_norm_b, (__half *) ikc, row_pos(pos0), c_.idx_dim, c_.eps_ln);
                } else {
                    float * ao4[4] = {C.pf_aq.as<float>(), C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_ik.as<float>()};
                    C.gemm->run_multi(am4, 4, C.pf_cur.as<float>(), D, ao4, T);
                    if (!kr) k_nemo_store_kv_n<<<T, 256, 0, st>>>(C.pf_ak.as<float>(), C.pf_av.as<float>(), kc, vc, row_pos(pos0), c_.head_dim);
                    if (C.ik_q8)
                        k_nemo_layernorm_ik_q8_n<<<T, 128, 0, st>>>(C.pf_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b,
                                                                    (NemoIkQ8Row *) ikc, row_pos(pos0), c_.eps_ln);
                    else
                        k_nemo_layernorm_n<<<T, 256, 0, st>>>(C.pf_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b,
                                                              nullptr, (__half *) ikc, row_pos(pos0), c_.idx_dim, c_.eps_ln);
                }

                const int * idx_all = nullptr;
                if (pos0 + T > c_.idx_topk) {
                    k_nemo_layernorm_n<<<T, 256, 0, st>>>(C.pf_cur.as<float>(), lr.idx_q_norm, lr.idx_q_norm_b,
                                                          C.pf_qn.as<float>(), nullptr, row_pos(0), D, c_.eps_ln);
                    C.gemm->run(*lr.idx_q_b, C.pf_qn.as<float>(), D, C.pf_iq.as<float>(), c_.idx_heads * c_.idx_dim, T);
                    k_nemo_idx_proj_n<<<dim3(c_.idx_heads, T), 256, 0, st>>>(lr.idx_proj, C.pf_cur.as<float>(), C.pf_iw.as<float>(), D, idx_scale);
                    for (int t0 = std::max(0, c_.idx_topk - pos0); t0 < T; t0 += C.pf_score_rows) {
                        const int rows = std::min(C.pf_score_rows, T - t0);
                        const int n_kv = pos0 + t0 + rows;
                        if (C.ik_q8)
                            k_nemo_idx_score_n_q8<<<dim3(std::min(256, (n_kv + 3) / 4), rows), 256, 0, st>>>(
                                C.pf_iq.as<float>(), C.pf_iw.as<float>(), (const NemoIkQ8Row *) ikc, C.pf_scores.as<float>(), row_pos(pos0), t0, o_.n_ctx);
                        else
                            k_nemo_idx_score_n<<<dim3(std::min(256, (n_kv + 3) / 4), rows), 256, 0, st>>>(
                                C.pf_iq.as<float>(), C.pf_iw.as<float>(), (const __half *) ikc, C.pf_scores.as<float>(), row_pos(pos0), t0, o_.n_ctx);
                        launch_idx_topk_n(st, C.topk_radix, rows, C.pf_scores.as<float>(), row_pos(pos0), t0, o_.n_ctx, c_.idx_topk, C.pf_topk_all.as<int>());
                    }
                    idx_all = C.pf_topk_all.as<int>();
                }

                if (kr) {
                    if (f16) {
                        k_nemo_unpack_mqa_h_n<<<dim3((hq + 2 * c_.head_dim + 255) / 256, T), 256, 0, st>>>(
                            C.pf_out_h.as<__half>(), mqa_stride, hq, c_.head_dim, C.pf_aq.as<float>(), C.pf_ak.as<float>(), C.pf_av.as<float>(), T);
                    }
                    rec_kv_rotor(C, c_, *kr, C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_aq.as<float>(), idx_all, c_.idx_topk - pos0, T,
                                 pos0, nullptr, C.pf_aout.as<float>());
                    if (f16) {
                        k_nemo_f2h_n<<<((T * hq + 3) / 4 + 255) / 256, 256, 0, st>>>(C.pf_aout.as<float>(), C.pf_aout_h.as<__half>(), T * hq);
                        C.gemm->run_h(*lr.wo, C.pf_aout_h.p, C.pf_tmp_h.p, T);
                    } else {
                        C.gemm->run(*lr.wo, C.pf_aout.as<float>(), hq, C.pf_tmp.as<float>(), D, T);
                    }
                } else if (mqa_v2) {
                    if (f16) {
#ifndef G9_GFX900
                        k_nemo_unpack_mqa_h_n<<<dim3((hq + 2 * c_.head_dim + 255) / 256, T), 256, 0, st>>>(
                            C.pf_out_h.as<__half>(), mqa_stride, hq, c_.head_dim, C.pf_aq.as<float>(), C.pf_ak.as<float>(), C.pf_av.as<float>(), T);
#endif
                        launch_mqa_v2_pf(C, C.pf_out_h.p, mqa_stride, kc, vc, idx_all, C.pf_aout_h.p);
                        C.gemm->run_h(*lr.wo, C.pf_aout_h.p, C.pf_tmp_h.p, T);
                    } else {
                        launch_mqa_v2_pf(C, C.pf_aq.p, hq, kc, vc, idx_all, C.pf_aout.p);
                        C.gemm->run(*lr.wo, C.pf_aout.as<float>(), hq, C.pf_tmp.as<float>(), D, T);
                    }
                } else {
                    if (f16) {
                        k_nemo_unpack_mqa_h_n<<<dim3((hq + 2 * c_.head_dim + 255) / 256, T), 256, 0, st>>>(
                            C.pf_out_h.as<__half>(), mqa_stride, hq, c_.head_dim, C.pf_aq.as<float>(), C.pf_ak.as<float>(), C.pf_av.as<float>(), T);
                    }
                    k_nemo_mqa_n<<<dim3(C.attn_h_loc, T), 256, 0, st>>>(
                        C.pf_aq.as<float>(), kc, vc, idx_all, row_pos(pos0), c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                    if (f16) {
                        k_nemo_f2h_n<<<((T * hq + 3) / 4 + 255) / 256, 256, 0, st>>>(C.pf_aout.as<float>(), C.pf_aout_h.as<__half>(), T * hq);
                        C.gemm->run_h(*lr.wo, C.pf_aout_h.p, C.pf_tmp_h.p, T);
                    } else {
                        C.gemm->run(*lr.wo, C.pf_aout.as<float>(), hq, C.pf_tmp.as<float>(), D, T);
                    }
                }
            }
        });

        // Cross-card sum mixer output & update streams (zero host sync!)
        do_hc_write(il, false, &NemoCard::pf_tmp, &NemoCard::pf_tmp_h, nullptr, nullptr);

        // ---- FFN (Dense or Latent Shortcut MoE) ----
        if (!card_[0]->L[il].has_ffn) continue;

        if (!card_[0]->L[il].is_moe) {
            each_card([&](NemoCard & C) {
                const auto & lr = C.L[il];
                const int ff_loc = c_.ffn_dense[il] / C.n_cards;
                if (f16) {
                    k_nemo_hc_read_h_n<<<T, 256, 0, C.st>>>(C.pf_streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.pf_cur_h.as<__half>(), nullptr, D, c_.eps_rms);
                    C.gemm->run_h(*lr.ffn_up, C.pf_cur_h.p, C.pf_out_h.p, T);
                    k_nemo_relu_sqr_clamp_h<<<((T * ff_loc + 1) / 2 + 255) / 256, 256, 0, C.st>>>(C.pf_out_h.as<__half>(), T * ff_loc, clamp_c, inv_clamp);
                    C.gemm->run_h(*lr.ffn_down, C.pf_out_h.p, C.pf_tmp_h.p, T);
                } else {
                    k_nemo_hc_read_n<<<T, 256, 0, C.st>>>(C.pf_streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.pf_cur.as<float>(), D, c_.eps_rms);
                    C.gemm->run(*lr.ffn_up, C.pf_cur.as<float>(), D, C.pf_dense_h.as<float>(), ff_loc, T);
                    k_nemo_relu_sqr_clamp<<<(T * ff_loc + 255) / 256, 256, 0, C.st>>>(C.pf_dense_h.as<float>(), T * ff_loc, clamp_c, inv_clamp);
                    C.gemm->run(*lr.ffn_down, C.pf_dense_h.as<float>(), ff_loc, C.pf_tmp.as<float>(), D, T);
                }
            });
            do_hc_write(il, true, &NemoCard::pf_tmp, &NemoCard::pf_tmp_h, nullptr, nullptr);
        } else {
            const int m = card_[0]->L[il].m_idx;
            const int nz = T * c_.n_expert_used;
            const int max_grps = (nz <= c_.n_expert) ? nz : (c_.n_expert + (nz - c_.n_expert) / NEMO_GRP);

            if (moe_dev) {
                // Zero-sync device-side MoE grouping + optional device-side cold GTT staging + routed & shared experts
                each_card([&](NemoCard & C) {
                    const auto & lr = C.L[il];
                    hipStream_t st = C.st;
                    uint32_t * hits_m = (C.rank == 0) ? (C.d_hits.as<uint32_t>() + (size_t) m * c_.n_expert) : nullptr;

                    if (f16) {
                        k_nemo_hc_read_h_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.pf_cur_h.as<__half>(), nullptr, D, c_.eps_rms);
                        C.gemm->run_h(*lr.ffn_gate_inp, C.pf_sc_h.p, C.pf_rlogits_h.p, T);
                        k_nemo_router512_h_n<<<T, 512, 0, st>>>(
                            C.pf_rlogits_h.as<__half>(), lr.exp_probs_b, C.pf_ids.as<int>(), C.pf_wts.as<float>(), hits_m,
                            c_.n_expert, c_.n_expert_used, c_.router_bias_on_logits, c_.expert_weights_norm, c_.expert_weights_scale);
                    } else {
                        k_nemo_hc_read_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.pf_cur.as<float>(), D, c_.eps_rms);
                        C.gemm->run(*lr.ffn_gate_inp, C.pf_shortcut.as<float>(), D, C.pf_rlogits.as<float>(), c_.n_expert, T);
                        k_nemo_router512_n<<<T, 512, 0, st>>>(
                            C.pf_rlogits.as<float>(), lr.exp_probs_b, C.pf_ids.as<int>(), C.pf_wts.as<float>(), hits_m,
                            c_.n_expert, c_.n_expert_used, c_.router_bias_on_logits, c_.expert_weights_norm, c_.expert_weights_scale);
                    }

                    k_nemo_moe_group<<<1, 512, 0, st>>>(
                        C.pf_ids.as<int>(), nz, c_.n_expert_used, c_.n_expert,
                        C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(),
                        (use_pf_stage && C.has_cold[m]) ? C.pf_exp_cnt.as<int>() : nullptr);

                    if (f16) {
                        C.gemm->run_h(*lr.ffn_lat_down, C.pf_sc_h.p, C.shard_lat_down ? C.pf_lat_norm_h.p : C.pf_lat_in_h.p, T);
                        C.gemm->run_h(*lr.ffn_up_sh, C.pf_cur_h.p, C.pf_out_h.p, T);
                        k_nemo_relu_sqr_clamp_h<<<((T * C.ff_loc + 1) / 2 + 255) / 256, 256, 0, st>>>(C.pf_out_h.as<__half>(), T * C.ff_loc, clamp_c, inv_clamp);
                        C.gemm->run_h(*lr.ffn_down_sh, C.pf_out_h.p, C.pf_sh_out_h.p, T);
                    } else {
                        C.gemm->run(*lr.ffn_lat_down, C.pf_shortcut.as<float>(), D,
                                    C.shard_lat_down ? C.pf_lat_norm.as<float>() : C.pf_lat_in.as<float>(),
                                    C.shard_lat_down ? C.lat_loc : c_.moe_latent, T);
                        C.gemm->run(*lr.ffn_up_sh, C.pf_cur.as<float>(), D, C.pf_sh_h.as<float>(), C.ff_loc, T);
                        k_nemo_relu_sqr_clamp<<<(T * C.ff_loc + 255) / 256, 256, 0, st>>>(C.pf_sh_h.as<float>(), T * C.ff_loc, clamp_c, inv_clamp);
                        C.gemm->run(*lr.ffn_down_sh, C.pf_sh_h.as<float>(), C.ff_loc, C.pf_sh_out.as<float>(), D, T);
                    }
                });
                if (shard_lat_down_) do_lat_down_allgather();
                each_card([&](NemoCard & C) {
                    hipStream_t st = C.st;
                    const uint8_t * const * up_tbl = C.d_up_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
                    const uint8_t * const * dn_tbl = C.d_dn_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
                    const bool has_hq = C.hq_tier_on && (C.hq_up_qt[m] != NEMO_EXP_QT_MXFP4 || C.hq_dn_qt[m] != NEMO_EXP_QT_MXFP4);
                    const uint8_t * qt_m = has_hq ? (C.d_exp_qtype.as<const uint8_t>() + (size_t) m * c_.n_expert) : nullptr;
                    if (use_pf_stage && C.has_cold[m]) {
                        k_nemo_pf_stage_cold<<<dim3(STAGE_PARTS, C.stage_slots), 256, 0, st>>>(
                            up_tbl, C.pf_exp_cnt.as<int>(), c_.n_expert, C.hbm_pool, C.hbm_bytes,
                            C.stage_pool.as<uint8_t>(), C.slab_bytes, C.up_bytes,
                            C.pf_stage_up.as<const uint8_t *>(), C.pf_stage_dn.as<const uint8_t *>(), dn_tbl);
                        up_tbl = C.pf_stage_up.as<const uint8_t *>();
                        dn_tbl = C.pf_stage_dn.as<const uint8_t *>();
                    }
                    auto run_exps = [&](auto f16_tag, auto hq_tag) {
                        constexpr bool F16 = decltype(f16_tag)::value;
                        constexpr bool HQ  = decltype(hq_tag)::value;
                        const void * lat_p = F16 ? C.pf_lat_in_h.p : C.pf_lat_in.p;
                        k_nemo_mxfp4_up_grp<F16, HQ><<<dim3(C.ff_loc / 64, max_grps), 256, 0, st>>>(
                            up_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), lat_p, C.pf_moe_h.p,
                            c_.moe_latent, C.ff_loc, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp, qt_m);
                        if constexpr (HQ) {
                            nemo_launch_hq_up_grp<F16, false>(C, m, up_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), max_grps,
                                                              lat_p, C.pf_moe_h.p, c_.moe_latent, C.ff_loc, clamp_c, inv_clamp, st);
                        }
                        k_nemo_mxfp4_down_grp<F16, HQ><<<dim3(c_.moe_latent / 64, max_grps), 256, 0, st>>>(
                            dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), C.pf_wts.as<float>(), C.pf_moe_h.p, C.pf_moe_part.as<float>(),
                            C.ff_loc, c_.moe_latent, C.dn_nsb, C.dn_rg_bytes, qt_m);
                        if constexpr (HQ) {
                            nemo_launch_hq_down_grp<F16, false>(C, m, dn_tbl, C.pf_grps.as<NemoExpGrp>(), C.pf_ngrp.as<int>(), max_grps,
                                                                C.pf_wts.as<float>(), C.pf_moe_h.p, C.pf_moe_part.as<float>(), C.ff_loc, c_.moe_latent, st);
                        }
                    };
                    if (f16) {
                        if (has_hq) run_exps(std::true_type{}, std::true_type{});
                        else        run_exps(std::true_type{}, std::false_type{});
                    } else {
                        if (has_hq) run_exps(std::false_type{}, std::true_type{});
                        else        run_exps(std::false_type{}, std::false_type{});
                    }
                    if (comm_ && x16)
                        k_nemo_sum_top10_h_n<<<T, 256, 0, st>>>(C.pf_moe_part.as<float>(), C.pf_lat_sum_h.as<__half>(), c_.moe_latent, c_.n_expert_used);
                    else
                        k_nemo_sum_top10_n<<<T, 256, 0, st>>>(C.pf_moe_part.as<float>(), C.pf_lat_sum.as<float>(), c_.moe_latent, c_.n_expert_used);
                });
            } else {
                // Host-grouped fallback (G9_NEMO_MOE_DEV=0 or G9_NEMO_HOST_STAGE=1)
                each_card([&](NemoCard & C) {
                    const auto & lr = C.L[il];
                    hipStream_t st = C.st;
                    uint32_t * hits_m = (C.rank == 0) ? (C.d_hits.as<uint32_t>() + (size_t) m * c_.n_expert) : nullptr;
                    if (f16) {
                        k_nemo_hc_read_h_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.pf_cur_h.as<__half>(), nullptr, D, c_.eps_rms);
                        C.gemm->run_h(*lr.ffn_gate_inp, C.pf_sc_h.p, C.pf_rlogits_h.p, T);
                        k_nemo_router512_h_n<<<T, 512, 0, st>>>(
                            C.pf_rlogits_h.as<__half>(), lr.exp_probs_b, C.pf_ids.as<int>(), C.pf_wts.as<float>(), hits_m,
                            c_.n_expert, c_.n_expert_used, c_.router_bias_on_logits, c_.expert_weights_norm, c_.expert_weights_scale);
                    } else {
                        k_nemo_hc_read_n<<<T, 256, 0, st>>>(C.pf_streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.pf_cur.as<float>(), D, c_.eps_rms);
                        C.gemm->run(*lr.ffn_gate_inp, C.pf_shortcut.as<float>(), D, C.pf_rlogits.as<float>(), c_.n_expert, T);
                        k_nemo_router512_n<<<T, 512, 0, st>>>(
                            C.pf_rlogits.as<float>(), lr.exp_probs_b, C.pf_ids.as<int>(), C.pf_wts.as<float>(), hits_m,
                            c_.n_expert, c_.n_expert_used, c_.router_bias_on_logits, c_.expert_weights_norm, c_.expert_weights_scale);
                    }
                    if (C.rank == 0) {
                        G9_CK(hipMemcpyAsync(h_ids, C.pf_ids.p, (size_t) nz * sizeof(int), hipMemcpyDeviceToHost, st));
                        G9_CK(hipEventRecord(C.ev_ids, st));
                    }
                    if (f16) {
                        C.gemm->run_h(*lr.ffn_lat_down, C.pf_sc_h.p, C.shard_lat_down ? C.pf_lat_norm_h.p : C.pf_lat_in_h.p, T);
                        C.gemm->run_h(*lr.ffn_up_sh, C.pf_cur_h.p, C.pf_out_h.p, T);
                        k_nemo_relu_sqr_clamp_h<<<((T * C.ff_loc + 1) / 2 + 255) / 256, 256, 0, st>>>(C.pf_out_h.as<__half>(), T * C.ff_loc, clamp_c, inv_clamp);
                        C.gemm->run_h(*lr.ffn_down_sh, C.pf_out_h.p, C.pf_sh_out_h.p, T);
                    } else {
                        C.gemm->run(*lr.ffn_lat_down, C.pf_shortcut.as<float>(), D,
                                    C.shard_lat_down ? C.pf_lat_norm.as<float>() : C.pf_lat_in.as<float>(),
                                    C.shard_lat_down ? C.lat_loc : c_.moe_latent, T);
                        C.gemm->run(*lr.ffn_up_sh, C.pf_cur.as<float>(), D, C.pf_sh_h.as<float>(), C.ff_loc, T);
                        k_nemo_relu_sqr_clamp<<<(T * C.ff_loc + 255) / 256, 256, 0, st>>>(C.pf_sh_h.as<float>(), T * C.ff_loc, clamp_c, inv_clamp);
                        C.gemm->run(*lr.ffn_down_sh, C.pf_sh_h.as<float>(), C.ff_loc, C.pf_sh_out.as<float>(), D, T);
                    }
                });
                {
                    ScopedDev sd(devs_[0]);
                    G9_CK(hipEventSynchronize(card_[0]->ev_ids));
                }
                if (shard_lat_down_) do_lat_down_allgather();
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
                each_card([&](NemoCard & C) {
                    hipStream_t st = C.st;
                    C.stage_selected(m, h_ids, nz);
                    G9_CK(hipMemcpyAsync(C.pf_grps.p, h_grps.data(), (size_t) n_grp * sizeof(NemoExpGrp), hipMemcpyHostToDevice, st));
                    const uint8_t * const * up_tbl = C.d_up_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
                    const uint8_t * const * dn_tbl = C.d_dn_ptrs.as<const uint8_t *>() + (size_t) m * c_.n_expert;
                    const bool has_hq = C.hq_tier_on && (C.hq_up_qt[m] != NEMO_EXP_QT_MXFP4 || C.hq_dn_qt[m] != NEMO_EXP_QT_MXFP4);
                    const uint8_t * qt_m = has_hq ? (C.d_exp_qtype.as<const uint8_t>() + (size_t) m * c_.n_expert) : nullptr;
                    auto run_exps = [&](auto f16_tag, auto hq_tag) {
                        constexpr bool F16 = decltype(f16_tag)::value;
                        constexpr bool HQ  = decltype(hq_tag)::value;
                        const void * lat_p = F16 ? C.pf_lat_in_h.p : C.pf_lat_in.p;
                        k_nemo_mxfp4_up_grp<F16, HQ><<<dim3(C.ff_loc / 64, n_grp), 256, 0, st>>>(
                            up_tbl, C.pf_grps.as<NemoExpGrp>(), nullptr, lat_p, C.pf_moe_h.p,
                            c_.moe_latent, C.ff_loc, C.up_nsb, C.up_rg_bytes, clamp_c, inv_clamp, qt_m);
                        if constexpr (HQ) {
                            nemo_launch_hq_up_grp<F16, false>(C, m, up_tbl, C.pf_grps.as<NemoExpGrp>(), nullptr, n_grp,
                                                              lat_p, C.pf_moe_h.p, c_.moe_latent, C.ff_loc, clamp_c, inv_clamp, st);
                        }
                        k_nemo_mxfp4_down_grp<F16, HQ><<<dim3(c_.moe_latent / 64, n_grp), 256, 0, st>>>(
                            dn_tbl, C.pf_grps.as<NemoExpGrp>(), nullptr, C.pf_wts.as<float>(), C.pf_moe_h.p, C.pf_moe_part.as<float>(),
                            C.ff_loc, c_.moe_latent, C.dn_nsb, C.dn_rg_bytes, qt_m);
                        if constexpr (HQ) {
                            nemo_launch_hq_down_grp<F16, false>(C, m, dn_tbl, C.pf_grps.as<NemoExpGrp>(), nullptr, n_grp,
                                                                C.pf_wts.as<float>(), C.pf_moe_h.p, C.pf_moe_part.as<float>(), C.ff_loc, c_.moe_latent, st);
                        }
                    };
                    if (f16) {
                        if (has_hq) run_exps(std::true_type{}, std::true_type{});
                        else        run_exps(std::true_type{}, std::false_type{});
                    } else {
                        if (has_hq) run_exps(std::false_type{}, std::true_type{});
                        else        run_exps(std::false_type{}, std::false_type{});
                    }
                    if (comm_ && x16)
                        k_nemo_sum_top10_h_n<<<T, 256, 0, st>>>(C.pf_moe_part.as<float>(), C.pf_lat_sum_h.as<__half>(), c_.moe_latent, c_.n_expert_used);
                    else
                        k_nemo_sum_top10_n<<<T, 256, 0, st>>>(C.pf_moe_part.as<float>(), C.pf_lat_sum.as<float>(), c_.moe_latent, c_.n_expert_used);
                });
            }

            // Cross-card sum latent (T * 768) + RMSNorm + Latent Up (zero host sync!)
            do_lat_rmsnorm(il);
            each_card([&](NemoCard & C) {
                const auto & lr = C.L[il];
                if (C.shard_lat_up) {
                    if (f16) {
                        C.gemm->run_h(*lr.ffn_lat_up, C.pf_lat_norm_h.p, C.pf_lat_up_h.p, T);
                        k_nemo_add_lat_up_slice<true><<<(T * C.d_loc + 255) / 256, 256, 0, C.st>>>(C.pf_sh_out_h.p, C.pf_lat_up_h.p, D, C.d_loc, C.rank, T);
                    } else {
                        C.gemm->run(*lr.ffn_lat_up, C.pf_lat_norm.as<float>(), c_.moe_latent, C.pf_lat_up.as<float>(), C.d_loc, T);
                        k_nemo_add_lat_up_slice<false><<<(T * C.d_loc + 255) / 256, 256, 0, C.st>>>(C.pf_sh_out.p, C.pf_lat_up.p, D, C.d_loc, C.rank, T);
                    }
                } else {
                    if (f16) C.gemm->run_h(*lr.ffn_lat_up, C.pf_lat_norm_h.p, C.pf_lat_up_h.p, T);
                    else     C.gemm->run(*lr.ffn_lat_up, C.pf_lat_norm.as<float>(), c_.moe_latent, C.pf_lat_up.as<float>(), D, T);
                }
            });

            // Cross-card sum shared expert (T * 3072) + add lat_up (already folded into sh_out when shard_lat_up) + update streams!
            if (shard_lat_up_)
                do_hc_write(il, true, &NemoCard::pf_sh_out, &NemoCard::pf_sh_out_h, nullptr, nullptr);
            else
                do_hc_write(il, true, &NemoCard::pf_sh_out, &NemoCard::pf_sh_out_h, &NemoCard::pf_lat_up, &NemoCard::pf_lat_up_h);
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
            for (int r = 0; r < n_cards_; ++r) {   // all cards' GEMMs are queued before a copy that may block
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
            k_nemo_hc_read<<<1, 256, 0, C.st>>>(C.pf_streams.as<float>() + (size_t) (T - 1) * 3 * D, C.hc_head_read, C.output_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
            nemo_mv_q8_one(C, *C.output_w, C.q8_buf.p, D / QK8, C.logits.as<float>(), C.v_loc, 1);
        }
    }

    n_past_ += T;
    logits_row_ = -1;
    if (mtp_) mtp_feed(tokens, T, true);
    // Warm ExpCache on the prompt's active experts right after prefill!
    if (exp_ && exp_->cfg.promote_every > 0 && T >= exp_->cfg.promote_every) maybe_promote(0, false, true);
    else if (exp_) exp_->tokens += T;
}

// ---- Speculative decoding ----
//
// verify_n runs decode()'s arithmetic on K columns, not forward()'s: the prefill's GEMM multiplies fp16 activations where decode has
// q8_1 ones, so its logits (and the states it leaves) differ in the last bits and a greedy text drifts from decode()'s. Every
// kernel here gives a column decode()'s bits whatever the width: mv9 / mv_q8 / mv_f32 (mv.h), the pk_vperm experts a (token, slot),
// and the batched kernels, which do the one-column kernels' operations in the same order.

void NemoChonk::verify_n(const int32_t * tokens, int K) {
    no_verify("verify_n");
    if (K < 1 || K > vmax_) throw std::runtime_error("nemochonk: verify_n of " + std::to_string(K) + " columns (NemoOptions::spec_max " + std::to_string(vmax_) + ")");
    if (n_past_ + K > o_.n_ctx) throw std::runtime_error("nemochonk: context length exceeded");
    maybe_promote(0);
    bind_oracle_slots();
    if (emb_busy_) sync_all();

    const int D = c_.n_embd;
    for (int t = 0; t < K; ++t) embed_row(f_, *emb_, tokens[t], h_emb_pin_ + (size_t) t * D);
    const int pos0 = n_past_;
    const int var = pos0 + K > c_.idx_topk ? 1 : 0;   // some column has more than top-K keys (k_nemo_mqa_n decides a column)
    const int n_plain = std::max(0, std::min(K, c_.idx_topk - pos0));   // the columns before that one. The low-bit KV's launches differ
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    const float mqa_scale = 1.0f / sqrtf((float) c_.head_dim);
    const float idx_scale = 1.0f / sqrtf((float) (c_.idx_heads * c_.idx_dim));
    const float standalone_prune = (hbm_draft_cfg_.enabled || hbm_mtp_) ? 0.0f : hbm_draft_cfg_.prune_thresh;

    if (cpu_tier_) {
        verify_cpu_tier(K, pos0, var, n_plain);
        emb_busy_ = true;
        vf_tok_.assign(tokens, tokens + K);
        return;
    }

    auto record = [&](NemoCard & C) {
        hipStream_t st = C.st;
        const RowPos pos = row_pos(C.d_pos.as<int>());
        float * const cur = C.pf_cur.as<float>(), * const upd = C.pf_tmp.as<float>(), * const streams = C.pf_streams.as<float>();
        void * const q8 = C.v_q8.p;
        auto write = [&](const float * mix, const float * w3, float * u, const float * extra) {
            C.sum(u, K * D);
            k_nemo_hc_write<<<K, 256, 0, st>>>(
                streams, mix, w3, u, extra, D, D, C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other,
                C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim);
        };
        k_nemo_init_streams_n<<<(K * D + 255) / 256, 256, 0, st>>>(C.d_emb_pin, streams, D, K);
        if (!C.kvr.empty()) k_nemo_pos_cols<<<1, 64, 0, st>>>(C.d_pos.as<int>(), K);

        for (int il = 0; il < c_.n_layer; ++il) {
            const auto & lr = C.L[il];
            k_nemo_hc_read_n<<<K, 256, 0, st>>>(streams, lr.hc_attn_read, lr.attn_norm, cur, D, c_.eps_rms, q8);
            if (lr.is_moe) k_nemo_hc_read_n<<<K, 256, 0, st>>>(streams, lr.hc_moe_read, lr.ffn_pre_exp_norm, C.pf_shortcut.as<float>(), D, c_.eps_rms, C.q8_sc.p);

            if (lr.is_recr) {
                const size_t g = lr.sub_idx;
                const int H = C.gdp_h_loc, P = c_.ssm_householder;
                const int dq = H * c_.ssm_state, dk = dq * P, dv = C.gdp_inner_loc * P;
                // the outputs that go into the states stay for commit_verify
                float * const hq = C.v_hist.as<float>() + g * vmax_ * C.conv_dim_loc, * const hk = hq + (size_t) vmax_ * dq, * const hv = hk + (size_t) vmax_ * dk;
                float * const al = C.v_alpha.as<float>() + g * vmax_ * H, * const be = C.v_beta.as<float>() + g * vmax_ * P * H;
                const DevMat * gm[5] = {lr.wq, lr.wk, lr.wv, lr.wg, lr.ssm_beta};
                float * go[5] = {hq, hk, hv, C.pf_gate.as<float>(), be};
                const int64_t gs[5] = {dq, dk, dv, C.gdp_inner_loc, H * P};
                nemo_mv_q8_multi(C, gm, go, gs, 5, q8, D / QK8, K, false);
                nemo_mv_q8_one(C, *lr.ssm_alpha, q8, D / QK8, al, H, K, true);

                const size_t c_off = g * 3 * C.conv_dim_loc, s_off = g * H * c_.ssm_v_dim() * c_.ssm_state;
                k_nemo_conv_silu_n<<<(C.conv_dim_loc + 255) / 256, 256, 0, st>>>(
                    hq, hk, hv, C.conv_state.as<float>() + c_off, lr.ssm_conv1d, C.pf_mixed.as<float>(), dq, dk, dv, C.conv_dim_loc, K,
                    C.v_bak_conv.as<float>() + c_off);
                k_nemo_gdp_step_n<<<H, 256, 0, st>>>(
                    C.pf_mixed.as<float>(), C.pf_gate.as<float>(), al, be, lr.ssm_a, lr.ssm_dt_b, lr.ssm_norm,
                    C.ssm_state.as<float>() + s_off, C.pf_gdp_out.as<float>(), H, C.conv_dim_loc, K, c_.ssm_decay_min, c_.eps_rms,
                    C.v_bak_ssm.as<float>() + s_off);

                quantize_q8_1(C.pf_gdp_out.as<float>(), q8, C.gdp_inner_loc, K, st);
                nemo_mv_q8_one(C, *lr.wo, q8, C.gdp_inner_loc / QK8, upd, D, K);
            } else {
                const size_t a = lr.sub_idx;
                const int hq = C.attn_h_loc * c_.head_dim;
                const DevMat * am[4] = {lr.wq, lr.wk, lr.wv, lr.idx_k};
                float * ao[4] = {C.pf_aq.as<float>(), C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_ik.as<float>()};
                const int64_t as[4] = {hq, c_.head_dim, c_.head_dim, c_.idx_dim};
                nemo_mv_q8_multi(C, am, ao, as, 4, q8, D / QK8, K, false);

                const KvRotorCache * kr = C.kvr.empty() ? nullptr : &C.kvr[a];
                __half * kc = kr ? nullptr : C.k_layer_f16(a);
                __half * vc = kr ? nullptr : C.v_layer_f16(a);
                void * ikc = C.ik_layer_ptr(a);
                if (!kr) k_nemo_store_kv_n<<<K, 256, 0, st>>>(C.pf_ak.as<float>(), C.pf_av.as<float>(), kc, vc, pos, c_.head_dim);
                if (C.ik_q8) k_nemo_layernorm_ik_q8_n<<<K, 128, 0, st>>>(C.pf_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b, (NemoIkQ8Row *) ikc, pos, c_.eps_ln);
                else         k_nemo_layernorm_n<<<K, 256, 0, st>>>(C.pf_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b, nullptr, (__half *) ikc, pos, c_.idx_dim, c_.eps_ln);
                if (var) {
                    k_nemo_layernorm_n<<<K, 256, 0, st>>>(cur, lr.idx_q_norm, lr.idx_q_norm_b, C.pf_qn.as<float>(), nullptr, pos, D, c_.eps_ln);
                    quantize_q8_1(C.pf_qn.as<float>(), q8, D, K, st);
                    nemo_mv_q8_one(C, *lr.idx_q_b, q8, D / QK8, C.pf_iq.as<float>(), c_.idx_heads * c_.idx_dim, K);
                    k_nemo_idx_proj_n<<<dim3(c_.idx_heads, K), 256, 0, st>>>(lr.idx_proj, cur, C.pf_iw.as<float>(), D, idx_scale);
                    for (int t0 = 0; t0 < K; t0 += C.pf_score_rows) {
                        const int rows = std::min(C.pf_score_rows, K - t0);
                        if (C.ik_q8)
                            k_nemo_idx_score_n_q8<<<dim3(256, rows), 256, 0, st>>>(
                                C.pf_iq.as<float>(), C.pf_iw.as<float>(), (const NemoIkQ8Row *) ikc, C.pf_scores.as<float>(), pos, t0, o_.n_ctx);
                        else
                            k_nemo_idx_score_n<<<dim3(256, rows), 256, 0, st>>>(
                                C.pf_iq.as<float>(), C.pf_iw.as<float>(), (const __half *) ikc, C.pf_scores.as<float>(), pos, t0, o_.n_ctx);
                        launch_idx_topk_n(st, C.topk_radix, rows, C.pf_scores.as<float>(), pos, t0, o_.n_ctx, c_.idx_topk, C.pf_topk_all.as<int>());
                    }
                }
                if (kr)
                    rec_kv_rotor(C, c_, *kr, C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_aq.as<float>(), C.pf_topk_all.as<int>(), n_plain, K,
                                 0, C.d_pos.as<int>(), C.pf_aout.as<float>());
                else if (mqa_v2_ && K >= 8 && C.attn_h_loc % 4 == 0)
                    k_nemo_mqa_verify_v2<4><<<dim3(C.attn_h_loc / 4, K), 256, 0, st>>>(
                        C.pf_aq.as<float>(), kc, vc, var ? C.pf_topk_all.as<int>() : nullptr, pos, C.attn_h_loc, c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                else if (mqa_v2_ && C.attn_h_loc % 2 == 0)
                    k_nemo_mqa_verify_v2<2><<<dim3(C.attn_h_loc / 2, K), 256, 0, st>>>(
                        C.pf_aq.as<float>(), kc, vc, var ? C.pf_topk_all.as<int>() : nullptr, pos, C.attn_h_loc, c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                else
                    k_nemo_mqa_n<<<dim3(C.attn_h_loc, K), 256, 0, st>>>(
                        C.pf_aq.as<float>(), kc, vc, var ? C.pf_topk_all.as<int>() : nullptr, pos, c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                quantize_q8_1(C.pf_aout.as<float>(), q8, hq, K, st);
                nemo_mv_q8_one(C, *lr.wo, q8, hq / QK8, upd, D, K);
            }
            write(lr.hc_attn_mix, lr.hc_attn_write, upd, nullptr);

            if (!lr.has_ffn) continue;
            k_nemo_hc_read_n<<<K, 256, 0, st>>>(streams, lr.hc_ffn_read, lr.ffn_norm, cur, D, c_.eps_rms, q8);
            if (lr.is_moe) {
                rec_moe(C, c_, lr, moe_bufs_n(C, true), K, standalone_prune, ver_grp_);
                write(lr.hc_ffn_mix, lr.hc_ffn_write, C.pf_sh_out.as<float>(), C.shard_lat_up ? nullptr : C.pf_lat_up.as<float>());
            } else {
                const int ff = c_.ffn_dense[il] / C.n_cards;
                float * const h = C.pf_dense_h.as<float>();
                nemo_mv_q8_one(C, *lr.ffn_up, q8, D / QK8, h, ff, K);
                k_nemo_relu_sqr_clamp<<<(K * ff + 255) / 256, 256, 0, st>>>(h, K * ff, clamp_c, inv_clamp, q8);
                nemo_mv_q8_one(C, *lr.ffn_down, q8, ff / QK8, upd, D, K);
                write(lr.hc_ffn_mix, lr.hc_ffn_write, upd, nullptr);
            }
        }

        k_nemo_hc_read_n<<<K, 256, 0, st>>>(streams, C.hc_head_read, C.output_norm, cur, D, c_.eps_rms, q8);
        nemo_mv_q8_one(C, *C.output_w, q8, D / QK8, C.v_logits.as<float>(), C.v_loc, K);
        k_nemo_top2<<<dim3(TOP2_PARTS, K), 256, 0, st>>>(C.v_logits.as<float>(), C.v_loc, C.v_off, C.d_top);
    };
    const bool mixed = !card_[0]->kvr.empty() && n_plain > 0 && n_plain < K;   // a graph of its own for each such split
    const uint64_t gkey = DGraphs::key(K, mixed ? 16 + n_plain : 2 + var);
    const bool use_vg = ver_graph_enabled();
    const bool had_graph = use_vg && card_[0]->graphs.has(gkey);
    launch_step(gkey, pos0, record, use_vg);
    if (use_vg) {
        if (!had_graph) ++ver_graph_captures_;
        ++ver_graph_replays_;
    } else {
        ++ver_ungraphed_calls_;
    }

    emb_busy_ = true;
    vf_tok_.assign(tokens, tokens + K);
}

void NemoChonk::commit_verify(int n) {
    const int K = (int) vf_tok_.size();
    if (n < 1 || n > K) throw std::runtime_error("nemochonk: commit_verify(" + std::to_string(n) + ") after a verify_n of " + std::to_string(K) + " columns");
    if (n < K) {   // KV and indexer rows past the kept ones are simply written again; the GDP states have run past them
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            if (C.n_gdp == 0) continue;
            NemoRewind R{};
            R.ref = C.v_ref.as<NemoGdpRef>();
            R.hist = C.v_hist.as<float>(); R.alpha = C.v_alpha.as<float>(); R.beta = C.v_beta.as<float>();
            R.bak_c = C.v_bak_conv.as<float>(); R.bak_s = C.v_bak_ssm.as<float>();
            R.conv = C.conv_state.as<float>(); R.ssm = C.ssm_state.as<float>();
            R.H = C.gdp_h_loc; R.conv_dim = C.conv_dim_loc; R.TM = vmax_; R.a = n;
            R.decay_min = c_.ssm_decay_min;
            k_nemo_gdp_rewind<<<dim3(R.H, C.n_gdp), 256, 0, C.st>>>(R);
            k_nemo_conv_rewind<<<dim3((R.conv_dim + 255) / 256, C.n_gdp), 256, 0, C.st>>>(R);
        }
    }
    n_past_ += n;
    if (exp_) exp_->tokens += n;   // the next pass's maybe_promote looks at them
    logits_row_ = n - 1;
    const std::vector<int32_t> tok(std::move(vf_tok_));
    vf_tok_.clear();
    unbind_oracle_slots();
    if (mtp_) mtp_feed(tok.data(), n, true);
}

// ---- HBM2-only self-speculation ("Resident-Expert Drafting") + Persistent Zero-Copy Oracle Prefetch ----

void NemoChonk::oracle_prefetch_begin() {
    if (!exp_) return;
    exp_->oracle_pool.begin_burst();
}

void NemoChonk::oracle_execute_actions(const std::vector<NemoOraclePool::Action> & actions) {
    if (!exp_ || actions.empty()) return;
    const int n_exp = exp_->n_exp;
    for (const auto & act : actions) {
        if (!act.needs_dma) {
            ++hbm_stats_.oracle_reused;
            continue;
        }
        const size_t id = (size_t) act.m * n_exp + act.e;
        const int g_slot = exp_->slot_of[id];
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            G9_CK(hipMemcpyAsync(C.oracle_slot_ptr(act.slot), C.gtt_slot_host(act.m, g_slot), C.slab_bytes, hipMemcpyHostToDevice, C.copy_st));
            G9_CK(hipEventRecord(C.oracle_ev[(size_t) act.slot], C.copy_st));
        }
        ++hbm_stats_.oracle_enqueued;
    }
}

void NemoChonk::oracle_prefetch_step(int step_idx, int max_new_dma, bool repeat_only) {
    oracle_prefetch_steps(1, 1, step_idx, max_new_dma, repeat_only);
}

void NemoChonk::oracle_prefetch_steps(int n_steps, int n_keep, int step_base, int max_new_dma, bool repeat_only) {
    if (!exp_ || !h_oracle_ids_ || n_steps <= 0) return;
    if (n_keep < 0) n_keep = n_steps;
    n_keep = std::min(n_keep, n_steps);
    const int n_trunk = card_[0]->n_moe;
    const int ku = c_.n_expert_used;
    const int n_exp = exp_->n_exp;
    const size_t step_stride = (size_t) n_trunk * (size_t) ku;

    // 1. Count all cold GTT reads avoided by HBM2-only drafting across all executed columns and trunk MoE layers.
    for (int s = 0; s < n_steps; ++s) {
        const int * s_base = h_oracle_ids_ + (size_t) s * step_stride;
        for (int m = 0; m < n_trunk; ++m) {
            const int * row = s_base + (size_t) m * ku;
            const int8_t * hot_m = exp_->in_hbm.data() + (size_t) m * n_exp;
            for (int k = 0; k < ku; ++k) {
                const int e = row[k];
                if (e >= 0 && e < n_exp && !hot_m[e]) ++hbm_stats_.draft_cold_saved;
            }
        }
    }

    if (!hbm_draft_cfg_.oracle_prefetch || exp_->oracle_pool.cap <= 0 || n_keep <= 0) return;

    // 2. Track per-burst cold-expert counts, reuse persistent oracle_pool hits with zero DMA,
    //    and enqueue async H2D copies onto copy_st (prioritizing experts appearing >= 2 times across the burst!).
    const auto actions = exp_->oracle_pool.observe_steps(
        h_oracle_ids_, n_keep, ku, step_base, exp_->in_hbm.data(), max_new_dma, repeat_only);
    oracle_execute_actions(actions);
}

void NemoChonk::oracle_prefetch_backfill() {
    if (!exp_ || !hbm_draft_cfg_.oracle_prefetch || exp_->oracle_pool.cap <= 0) return;
    const auto actions = exp_->oracle_pool.backfill(exp_->in_hbm.data());
    oracle_execute_actions(actions);
}

void NemoChonk::bind_oracle_slots() {
    if (!exp_ || exp_->oracle_pool.active_count == 0 || oracle_bound_ || cpu_tier_) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int n_exp = exp_->n_exp;
    PatchBatch pb[G9_MAX_CARDS];
    auto flush = [&](int r) {
        if (pb[r].n == 0) return;
        ScopedDev sd(devs_[r]);
        k_nemo_patch_ptrs<<<1, 64, 0, card_[r]->st>>>(pb[r]);
        pb[r].n = 0;
    };

    int bound_n = 0;
    for (int s = 0; s < exp_->oracle_pool.cap; ++s) {
        auto & os = exp_->oracle_pool.slots[(size_t) s];
        if (!os.active || os.bound || os.m < 0 || os.e < 0) continue;
        const size_t id = (size_t) os.m * n_exp + os.e;
        if (exp_->in_hbm[id]) continue;   // already promoted permanently
        bool ready = true;
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            const hipError_t st = hipEventQuery(card_[r]->oracle_ev[(size_t) s]);
            if (st == hipErrorNotReady) { ready = false; break; }
            G9_CK(st);
        }
        if (!ready) continue;
        for (int r = 0; r < n_cards_; ++r) {
            if (pb[r].n + 2 > 64) flush(r);
            NemoCard & C = *card_[r];
            uint8_t * ptr = C.oracle_slot_ptr(s);
            uint8_t ** up_tbl = C.d_up_ptrs.as<uint8_t *>() + (size_t) os.m * n_exp;
            uint8_t ** dn_tbl = C.d_dn_ptrs.as<uint8_t *>() + (size_t) os.m * n_exp;
            pb[r].items[pb[r].n++] = {up_tbl, os.e, ptr};
            pb[r].items[pb[r].n++] = {dn_tbl, os.e, ptr + C.up_bytes};
        }
        os.bound = true;
        ++bound_n;
    }
    for (int r = 0; r < n_cards_; ++r) flush(r);
    if (bound_n > 0) {
        oracle_bound_ = true;
        hbm_stats_.oracle_bound += (uint64_t) bound_n;
    }
    hbm_stats_.oracle_bind_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void NemoChonk::unbind_oracle_slots() {
    if (!exp_ || exp_->oracle_pool.cap <= 0) {
        oracle_bound_ = false;
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int n_exp = exp_->n_exp;
    if (oracle_bound_) {
        PatchBatch pb[G9_MAX_CARDS];
        auto flush = [&](int r) {
            if (pb[r].n == 0) return;
            ScopedDev sd(devs_[r]);
            k_nemo_patch_ptrs<<<1, 64, 0, card_[r]->st>>>(pb[r]);
            pb[r].n = 0;
        };
        for (int s = 0; s < exp_->oracle_pool.cap; ++s) {
            auto & os = exp_->oracle_pool.slots[(size_t) s];
            if (!os.bound || os.m < 0 || os.e < 0) continue;
            const size_t id = (size_t) os.m * n_exp + os.e;
            const bool is_hot = exp_->in_hbm[id] != 0;
            const int cur_slot = exp_->slot_of[id];
            for (int r = 0; r < n_cards_; ++r) {
                if (pb[r].n + 2 > 64) flush(r);
                NemoCard & C = *card_[r];
                uint8_t * home = is_hot ? C.hbm_slot_ptr(os.m, cur_slot) : C.gtt_slot_dev(os.m, cur_slot);
                uint8_t ** up_tbl = C.d_up_ptrs.as<uint8_t *>() + (size_t) os.m * n_exp;
                uint8_t ** dn_tbl = C.d_dn_ptrs.as<uint8_t *>() + (size_t) os.m * n_exp;
                pb[r].items[pb[r].n++] = {up_tbl, os.e, home};
                pb[r].items[pb[r].n++] = {dn_tbl, os.e, home + C.up_bytes};
            }
            os.bound = false;
        }
        for (int r = 0; r < n_cards_; ++r) {
            flush(r);
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            if (C.oracle_done_ev) G9_CK(hipEventRecord(C.oracle_done_ev, C.st));
        }
        oracle_has_done_ev_ = true;
        oracle_bound_ = false;
        hbm_stats_.oracle_bind_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // Keep cached (m, e) tags resident in HBM2 oracle_pool across bursts to avoid redundant PCIe re-copies;
    // only clear active flags so a plain verify_n without drafting does not re-bind stale burst slots.
    exp_->oracle_pool.clear_active();
}

int32_t NemoChonk::decode_hbm_draft_step(int32_t token, int pos, bool record_oracle, float * lead) {
    embed_row(f_, *emb_, token, h_emb_pin_);
    const int var = (pos + 1 > c_.idx_topk) ? 1 : 0;
    const int D = c_.n_embd;
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    const int draft_k = (hbm_draft_cfg_.hbm_topk > 0)
        ? std::min(hbm_draft_cfg_.hbm_topk, c_.n_expert_used)
        : c_.n_expert_used;
    const float prune_thresh = hbm_draft_cfg_.prune_thresh;

    auto record_step = [&](NemoCard & C, int variant) {
        hipStream_t st = C.st;
        int * d_seq = C.d_xchg_seq.as<int>();

        k_nemo_init_streams<<<(D + 255) / 256, 256, 0, st>>>(C.d_emb_pin, C.streams.as<float>(), D);

        for (int il = 0; il < c_.n_layer; ++il) {
            const auto & lr = C.L[il];

            k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_attn_read, lr.attn_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
            if (lr.is_moe) {
                k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_moe_read, lr.ffn_pre_exp_norm, C.shortcut.as<float>(), D, c_.eps_rms, C.q8_sc.p);
            }

            if (lr.is_recr) {
                const int g = lr.sub_idx;
                float * qkv = C.qkv.as<float>();
                const int dq = C.gdp_h_loc * c_.ssm_state;
                const int dk = dq * c_.ssm_householder;
                const int dv = C.gdp_inner_loc * c_.ssm_householder;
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
                const size_t a = lr.sub_idx;
                const KvRotorCache * kr = C.kvr.empty() ? nullptr : &C.kvr[a];
                rec_mqa(C, c_, lr, kr ? nullptr : C.k_layer_f16(a),
                        kr ? nullptr : C.v_layer_f16(a),
                        C.ik_layer_ptr(a), kr, variant, true);
            }

            C.sum(C.tmp_embd.as<float>(), D);
            k_nemo_hc_write<<<1, 256, 0, st>>>(
                C.streams.as<float>(), lr.hc_attn_mix, lr.hc_attn_write, C.tmp_embd.as<float>(), nullptr, D, D,
                C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);

            if (lr.has_ffn) {
                k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), lr.hc_ffn_read, lr.ffn_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
                if (!lr.is_moe) {
                    const int ff_loc = c_.ffn_dense[il] / C.n_cards;
                    nemo_mv_q8_one(C, *lr.ffn_up, C.q8_buf.p, D / QK8, C.dense_h.as<float>(), ff_loc, 1);
                    k_nemo_relu_sqr_clamp<<<(ff_loc + 255) / 256, 256, 0, st>>>(C.dense_h.as<float>(), ff_loc, clamp_c, inv_clamp, C.q8_buf.p);
                    nemo_mv_q8_one(C, *lr.ffn_down, C.q8_buf.p, ff_loc / QK8, C.tmp_embd.as<float>(), D, 1);
                    C.sum(C.tmp_embd.as<float>(), D);
                    k_nemo_hc_write<<<1, 256, 0, st>>>(
                        C.streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.tmp_embd.as<float>(), nullptr, D, D,
                        C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);
                } else {
                    int * oracle_m = (record_oracle && C.rank == 0 && C.d_oracle_ids)
                        ? (C.d_oracle_ids + (size_t) lr.m_idx * c_.n_expert_used)
                        : nullptr;
                    rec_moe_hbm_draft(C, c_, lr, moe_bufs_1(C, true), draft_k, prune_thresh, oracle_m);
                    C.sum(C.sh_out.as<float>(), D);
                    k_nemo_hc_write<<<1, 256, 0, st>>>(
                        C.streams.as<float>(), lr.hc_ffn_mix, lr.hc_ffn_write, C.sh_out.as<float>(), C.shard_lat_up ? nullptr : C.lat_up_out.as<float>(), D, D,
                        C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other, d_seq, C.d_xchg_err, C.wait_lim);
                }
            }
        }

        k_nemo_hc_read<<<1, 256, 0, st>>>(C.streams.as<float>(), C.hc_head_read, C.output_norm, C.cur.as<float>(), D, c_.eps_rms, C.q8_buf.p);
        nemo_mv_q8_one(C, *C.output_w, C.q8_buf.p, D / QK8, C.logits.as<float>(), C.v_loc, 1);
        if (C.d_top) {
            k_nemo_top2<<<TOP2_PARTS, 256, 0, st>>>(C.logits.as<float>(), C.v_loc, C.v_off, C.d_top + (size_t) vmax_ * TOP2_PARTS);
        }
    };

    // Graph keys 6..9: disjoint from decode (0..1), verify_n (2..3, 17..31), mtp_draft (4..5)
    launch_step(DGraphs::key(1, 6 + var + (record_oracle ? 2 : 0)), pos, [&](NemoCard & C) { record_step(C, var); });
    sync_all();

    int32_t next_tok = 0;
    if (card_[0]->d_top) {
        top2_rows(vmax_, 1, &next_tok, lead);
    } else {
        float v = 0.0f;
        topk_row(-1, 1, &next_tok, &v);
        if (lead) *lead = 0.0f;
    }
    return next_tok;
}

// Batched HBM2-only trunk pass over B columns (B in 1..4) at positions pos0 .. pos0 + B - 1.
// Zero GTT/PCIe reads; leaves v_bak_conv / v_bak_ssm untouched; writes post-output_norm trunk hidden states into C.pf_cur[0..B-1]
// and top-1 predictions (+ optional leads) into out_ids[0..B-1] / out_leads[0..B-1].
void NemoChonk::verify_hbm_draft_batch(const int32_t * tokens, int B, int pos0, bool record_oracle,
                                       int32_t * out_ids, float * out_leads) {
    const int D = c_.n_embd;
    for (int t = 0; t < B; ++t) embed_row(f_, *emb_, tokens[t], h_emb_pin_ + (size_t) t * D);
    const int var = (pos0 + B > c_.idx_topk) ? 1 : 0;
    const int n_plain = std::max(0, std::min(B, c_.idx_topk - pos0));
    const float clamp_c = c_.relu_clamp;
    const float inv_clamp = clamp_c > 0.0f ? (1.0f / clamp_c) : 0.0f;
    const float mqa_scale = 1.0f / sqrtf((float) c_.head_dim);
    const float idx_scale = 1.0f / sqrtf((float) (c_.idx_heads * c_.idx_dim));
    const int draft_k = (hbm_draft_cfg_.hbm_topk > 0)
        ? std::min(hbm_draft_cfg_.hbm_topk, c_.n_expert_used)
        : c_.n_expert_used;
    const float prune_thresh = hbm_draft_cfg_.prune_thresh;

    auto record = [&](NemoCard & C) {
        hipStream_t st = C.st;
        const RowPos pos = row_pos(C.d_pos.as<int>());
        float * const cur = C.pf_cur.as<float>(), * const upd = C.pf_tmp.as<float>(), * const streams = C.pf_streams.as<float>();
        void * const q8 = C.v_q8.p;
        auto write = [&](const float * mix, const float * w3, float * u, const float * extra) {
            C.sum(u, B * D);
            k_nemo_hc_write<<<B, 256, 0, st>>>(
                streams, mix, w3, u, extra, D, D, C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other,
                C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim);
        };
        k_nemo_init_streams_n<<<(B * D + 255) / 256, 256, 0, st>>>(C.d_emb_pin, streams, D, B);
        if (!C.kvr.empty()) k_nemo_pos_cols<<<1, 64, 0, st>>>(C.d_pos.as<int>(), B);

        for (int il = 0; il < c_.n_layer; ++il) {
            const auto & lr = C.L[il];
            k_nemo_hc_read_n<<<B, 256, 0, st>>>(streams, lr.hc_attn_read, lr.attn_norm, cur, D, c_.eps_rms, q8);
            if (lr.is_moe) k_nemo_hc_read_n<<<B, 256, 0, st>>>(streams, lr.hc_moe_read, lr.ffn_pre_exp_norm, C.pf_shortcut.as<float>(), D, c_.eps_rms, C.q8_sc.p);

            if (lr.is_recr) {
                const size_t g = lr.sub_idx;
                const int H = C.gdp_h_loc, P = c_.ssm_householder;
                const int dq = H * c_.ssm_state, dk = dq * P, dv = C.gdp_inner_loc * P;
                float * const hq = C.pf_q.as<float>(), * const hk = C.pf_k.as<float>(), * const hv = C.pf_v.as<float>();
                float * const al = C.pf_alpha.as<float>(), * const be = C.pf_beta.as<float>();
                const DevMat * gm[5] = {lr.wq, lr.wk, lr.wv, lr.wg, lr.ssm_beta};
                float * go[5] = {hq, hk, hv, C.pf_gate.as<float>(), be};
                const int64_t gs[5] = {dq, dk, dv, C.gdp_inner_loc, H * P};
                nemo_mv_q8_multi(C, gm, go, gs, 5, q8, D / QK8, B, false);
                nemo_mv_q8_one(C, *lr.ssm_alpha, q8, D / QK8, al, H, B, true);

                const size_t c_off = g * 3 * C.conv_dim_loc, s_off = g * H * c_.ssm_v_dim() * c_.ssm_state;
                // Pass nullptr for bak so pre-burst v_bak_conv / v_bak_ssm stay intact for final rollback!
                k_nemo_conv_silu_n<<<(C.conv_dim_loc + 255) / 256, 256, 0, st>>>(
                    hq, hk, hv, C.conv_state.as<float>() + c_off, lr.ssm_conv1d, C.pf_mixed.as<float>(), dq, dk, dv, C.conv_dim_loc, B, nullptr);
                k_nemo_gdp_step_n<<<H, 256, 0, st>>>(
                    C.pf_mixed.as<float>(), C.pf_gate.as<float>(), al, be, lr.ssm_a, lr.ssm_dt_b, lr.ssm_norm,
                    C.ssm_state.as<float>() + s_off, C.pf_gdp_out.as<float>(), H, C.conv_dim_loc, B, c_.ssm_decay_min, c_.eps_rms, nullptr);

                quantize_q8_1(C.pf_gdp_out.as<float>(), q8, C.gdp_inner_loc, B, st);
                nemo_mv_q8_one(C, *lr.wo, q8, C.gdp_inner_loc / QK8, upd, D, B);
            } else {
                const size_t a = lr.sub_idx;
                const int hq = C.attn_h_loc * c_.head_dim;
                const DevMat * am[4] = {lr.wq, lr.wk, lr.wv, lr.idx_k};
                float * ao[4] = {C.pf_aq.as<float>(), C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_ik.as<float>()};
                const int64_t as[4] = {hq, c_.head_dim, c_.head_dim, c_.idx_dim};
                nemo_mv_q8_multi(C, am, ao, as, 4, q8, D / QK8, B, false);

                const KvRotorCache * kr = C.kvr.empty() ? nullptr : &C.kvr[a];
                __half * kc = kr ? nullptr : C.k_layer_f16(a);
                __half * vc = kr ? nullptr : C.v_layer_f16(a);
                void * ikc = C.ik_layer_ptr(a);
                if (!kr) k_nemo_store_kv_n<<<B, 256, 0, st>>>(C.pf_ak.as<float>(), C.pf_av.as<float>(), kc, vc, pos, c_.head_dim);
                if (C.ik_q8) k_nemo_layernorm_ik_q8_n<<<B, 128, 0, st>>>(C.pf_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b, (NemoIkQ8Row *) ikc, pos, c_.eps_ln);
                else         k_nemo_layernorm_n<<<B, 256, 0, st>>>(C.pf_ik.as<float>(), lr.idx_k_norm, lr.idx_k_norm_b, nullptr, (__half *) ikc, pos, c_.idx_dim, c_.eps_ln);
                if (var) {
                    k_nemo_layernorm_n<<<B, 256, 0, st>>>(cur, lr.idx_q_norm, lr.idx_q_norm_b, C.pf_qn.as<float>(), nullptr, pos, D, c_.eps_ln);
                    quantize_q8_1(C.pf_qn.as<float>(), q8, D, B, st);
                    nemo_mv_q8_one(C, *lr.idx_q_b, q8, D / QK8, C.pf_iq.as<float>(), c_.idx_heads * c_.idx_dim, B);
                    k_nemo_idx_proj_n<<<dim3(c_.idx_heads, B), 256, 0, st>>>(lr.idx_proj, cur, C.pf_iw.as<float>(), D, idx_scale);
                    for (int t0 = 0; t0 < B; t0 += C.pf_score_rows) {
                        const int rows = std::min(C.pf_score_rows, B - t0);
                        if (C.ik_q8)
                            k_nemo_idx_score_n_q8<<<dim3(256, rows), 256, 0, st>>>(
                                C.pf_iq.as<float>(), C.pf_iw.as<float>(), (const NemoIkQ8Row *) ikc, C.pf_scores.as<float>(), pos, t0, o_.n_ctx);
                        else
                            k_nemo_idx_score_n<<<dim3(256, rows), 256, 0, st>>>(
                                C.pf_iq.as<float>(), C.pf_iw.as<float>(), (const __half *) ikc, C.pf_scores.as<float>(), pos, t0, o_.n_ctx);
                        launch_idx_topk_n(st, C.topk_radix, rows, C.pf_scores.as<float>(), pos, t0, o_.n_ctx, c_.idx_topk, C.pf_topk_all.as<int>());
                    }
                }
                if (kr)
                    rec_kv_rotor(C, c_, *kr, C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_aq.as<float>(), C.pf_topk_all.as<int>(), n_plain, B,
                                 0, C.d_pos.as<int>(), C.pf_aout.as<float>());
                else if (mqa_v2_ && C.attn_h_loc % 2 == 0)
                    k_nemo_mqa_verify_v2<2><<<dim3(C.attn_h_loc / 2, B), 256, 0, st>>>(
                        C.pf_aq.as<float>(), kc, vc, var ? C.pf_topk_all.as<int>() : nullptr, pos, C.attn_h_loc, c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                else
                    k_nemo_mqa_n<<<dim3(C.attn_h_loc, B), 256, 0, st>>>(
                        C.pf_aq.as<float>(), kc, vc, var ? C.pf_topk_all.as<int>() : nullptr, pos, c_.idx_topk, mqa_scale, C.pf_aout.as<float>());
                quantize_q8_1(C.pf_aout.as<float>(), q8, hq, B, st);
                nemo_mv_q8_one(C, *lr.wo, q8, hq / QK8, upd, D, B);
            }
            write(lr.hc_attn_mix, lr.hc_attn_write, upd, nullptr);

            if (!lr.has_ffn) continue;
            k_nemo_hc_read_n<<<B, 256, 0, st>>>(streams, lr.hc_ffn_read, lr.ffn_norm, cur, D, c_.eps_rms, q8);
            if (lr.is_moe) {
                int * oracle_m = (record_oracle && C.rank == 0 && C.d_oracle_ids)
                    ? (C.d_oracle_ids + (size_t) lr.m_idx * c_.n_expert_used)
                    : nullptr;
                const int oracle_stride = C.n_moe * c_.n_expert_used;
                rec_moe_hbm_draft_n(C, c_, lr, moe_bufs_n(C, true), B, draft_k, prune_thresh, oracle_m, oracle_stride);
                write(lr.hc_ffn_mix, lr.hc_ffn_write, C.pf_sh_out.as<float>(), C.shard_lat_up ? nullptr : C.pf_lat_up.as<float>());
            } else {
                const int ff = c_.ffn_dense[il] / C.n_cards;
                float * const h = C.pf_dense_h.as<float>();
                nemo_mv_q8_one(C, *lr.ffn_up, q8, D / QK8, h, ff, B);
                k_nemo_relu_sqr_clamp<<<(B * ff + 255) / 256, 256, 0, st>>>(h, B * ff, clamp_c, inv_clamp, q8);
                nemo_mv_q8_one(C, *lr.ffn_down, q8, ff / QK8, upd, D, B);
                write(lr.hc_ffn_mix, lr.hc_ffn_write, upd, nullptr);
            }
        }

        k_nemo_hc_read_n<<<B, 256, 0, st>>>(streams, C.hc_head_read, C.output_norm, cur, D, c_.eps_rms, q8);
        nemo_mv_q8_one(C, *C.output_w, q8, D / QK8, C.v_logits.as<float>(), C.v_loc, B);
        k_nemo_top2<<<dim3(TOP2_PARTS, B), 256, 0, st>>>(C.v_logits.as<float>(), C.v_loc, C.v_off, C.d_top);
    };

    const bool mixed = !card_[0]->kvr.empty() && n_plain > 0 && n_plain < B;
    // Graph keys 32..35 (unmixed) and 41..47 (mixed, B <= 4): disjoint from decode/verify/mtp/single-hbm-draft
    const int gvar = mixed ? (40 + n_plain + (record_oracle ? 4 : 0)) : (32 + var + (record_oracle ? 2 : 0));
    launch_step(DGraphs::key(B, gvar), pos0, record);
    sync_all();
    top2_rows(0, B, out_ids, out_leads);
}

int32_t NemoChonk::decode_hbm_draft(int32_t token, float * lead) {
    no_verify("decode_hbm_draft");
    if (n_past_ >= o_.n_ctx) throw std::runtime_error("nemochonk: context length exceeded");
    unbind_oracle_slots();
    if (emb_busy_) sync_all();
    const int32_t nxt = decode_hbm_draft_step(token, n_past_, false, lead);
    ++n_past_;
    logits_row_ = -1;
    return nxt;
}

int NemoChonk::draft_hbm_burst(int32_t tok0, int k_max, std::vector<int32_t> & drafts, std::vector<float> * leads) {
    drafts.clear();
    if (leads) leads->clear();
    no_verify("draft_hbm_burst");
    if (vmax_ < 2) throw std::runtime_error("nemochonk: draft_hbm_burst requires NemoOptions::spec_max >= 2");
    if (k_max <= 0) k_max = hbm_draft_k_eff(vmax_ - 1);
    k_max = std::min({k_max, vmax_ - 1, o_.n_ctx - 1 - n_past_});
    if (o_.kv_type != KvQuantType::F16) k_max = std::min(k_max, NEMO_KV_AHEAD - 1);
    if (k_max <= 0) return 0;

    const auto t0 = std::chrono::steady_clock::now();
    maybe_promote(0);
    unbind_oracle_slots();
    finish_async_swaps(true);
    if (emb_busy_) sync_all();

    // Snapshot GDP conv/ssm states into v_bak_* (reused before verify_n; ~25 us HBM2 D2D, 0 extra VRAM!)
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        if (C.n_gdp > 0) {
            G9_CK(hipMemcpyAsync(C.v_bak_conv.p, C.conv_state.p, C.conv_state.n, hipMemcpyDeviceToDevice, C.st));
            G9_CK(hipMemcpyAsync(C.v_bak_ssm.p, C.ssm_state.p, C.ssm_state.n, hipMemcpyDeviceToDevice, C.st));
        }
        if (C.oracle_cap > 0 && oracle_has_done_ev_) {
            G9_CK(hipStreamWaitEvent(C.copy_st, C.oracle_done_ev, 0));
        }
    }
    oracle_has_done_ev_ = false;

    const int pos0 = n_past_;
    const bool rec_oracle = (h_oracle_ids_ != nullptr && card_[0]->d_oracle_ids != nullptr && exp_ && exp_->n_cold > 0);
    const int oracle_cap = card_[0]->oracle_cap;
    const int step0_budget = (k_max > 1 && oracle_cap > 1) ? std::max(1, oracle_cap / 2) : oracle_cap;
    const uint64_t cold_before = hbm_stats_.draft_cold_saved;
    const uint64_t steps_before = hbm_stats_.draft_steps;
    if (rec_oracle) oracle_prefetch_begin();

    int32_t cur_tok = tok0;
    drafts.reserve((size_t) k_max);
    if (leads) leads->reserve((size_t) k_max);

    for (int s = 0; s < k_max; ++s) {
        float ld = 0.0f;
        const int32_t nxt = decode_hbm_draft_step(cur_tok, pos0 + s, rec_oracle, leads ? &ld : nullptr);
        drafts.push_back(nxt);
        if (leads) leads->push_back(ld);
        ++hbm_stats_.draft_steps;
        if (rec_oracle) {
            // Step 0 overlaps immediately on copy_st up to half capacity; steps 1..k_max-1 promote >=2x repeated cold experts first!
            if (s == 0) oracle_prefetch_step(0, step0_budget, /*repeat_only=*/false);
            else        oracle_prefetch_step(s, oracle_cap, /*repeat_only=*/true);
        }
        cur_tok = nxt;
    }
    if (rec_oracle) oracle_prefetch_backfill();

    // Update live burst cold-miss pressure for NemoHbmAdapt (zero extra syncs!)
    const uint64_t d_steps = hbm_stats_.draft_steps - steps_before;
    const uint64_t d_tot_lookups = d_steps * (uint64_t) std::max(1, card_[0]->n_moe) * (uint64_t) std::max(1, c_.n_expert_used);
    if (rec_oracle && d_tot_lookups > 0) {
        last_burst_cold_miss_rate_ = (float) (hbm_stats_.draft_cold_saved - cold_before) / (float) d_tot_lookups;
    } else if (exp_ && exp_->n_cold == 0) {
        last_burst_cold_miss_rate_ = 0.0f;
    }

    // Restore GDP conv/ssm states back to pre-draft snapshot (stream-ordered before verify_n!)
    // KV / indexer rows at pos0..pos0+k_max-1 will be overwritten by verify_n (and low-bit ring keeps NEMO_KV_RECENT intact).
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        if (C.n_gdp > 0) {
            G9_CK(hipMemcpyAsync(C.conv_state.p, C.v_bak_conv.p, C.conv_state.n, hipMemcpyDeviceToDevice, C.st));
            G9_CK(hipMemcpyAsync(C.ssm_state.p, C.v_bak_ssm.p, C.ssm_state.n, hipMemcpyDeviceToDevice, C.st));
        }
    }

    ++hbm_stats_.bursts;
    hbm_stats_.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return (int) drafts.size();
}

int NemoChonk::draft_hbm_mtp_burst(int32_t tok0, int k_max, std::vector<int32_t> & drafts, std::vector<float> * leads) {
    return draft_hbm_mtp_burst_impl(tok0, k_max, nullptr, 0, drafts, leads);
}

int NemoChonk::draft_hbm_mtp_burst_impl(int32_t tok0, int k_max, const int32_t * prefix_lookup, int n_prefix,
                                        std::vector<int32_t> & drafts, std::vector<float> * leads) {
    drafts.clear();
    if (leads) leads->clear();
    no_verify("draft_hbm_mtp_burst");
    if (vmax_ < 2) throw std::runtime_error("nemochonk: draft_hbm_mtp_burst requires NemoOptions::spec_max >= 2");
    if (k_max <= 0) k_max = hbm_draft_k_eff(vmax_ - 1);
    k_max = std::min({k_max, vmax_ - 1, o_.n_ctx - 1 - n_past_});
    if (o_.kv_type != KvQuantType::F16) k_max = std::min(k_max, NEMO_KV_AHEAD - 1);
    if (k_max <= 0) return 0;

    n_prefix = (prefix_lookup && n_prefix > 0) ? std::min({n_prefix, 3, k_max}) : 0;

    // Fallback to pure HBM2 trunk drafting when MTP block is unavailable, context is empty, or only 1 draft is requested.
    if (!mtp_ || n_past_ < 1 || (n_prefix == 0 && k_max <= 1)) {
        if (n_prefix > 0) {
            drafts.assign(prefix_lookup, prefix_lookup + n_prefix);
            if (leads) leads->assign((size_t) n_prefix, 0.0f);
            return n_prefix;
        }
        return draft_hbm_burst(tok0, k_max, drafts, leads);
    }

    Mtp & M = *mtp_;
    if (M.past + M.pend != n_past_ || M.pend < 1)
        throw std::runtime_error("nemochonk: the MTP block's rows are out of step with the trunk's");

    const auto t0 = std::chrono::steady_clock::now();
    maybe_promote(0);
    unbind_oracle_slots();
    finish_async_swaps(true);
    if (emb_busy_) sync_all();

    // 1. Settle committed MTP rows 0..n_past_-2 so C.mt_h[0] holds exact h_{n_past_-1} (never overwritten during burst!).
    //    M.past == n_past_ - 1, M.pend == 1, M.next empty, M.drafted = -1 remain invariant across the entire burst.
    mtp_settle();
    M.drafted = -1;

    // 2. Snapshot GDP conv/ssm states into v_bak_* (reused before verify_n; 0 extra VRAM) and fence oracle copy_st.
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        if (C.n_gdp > 0) {
            G9_CK(hipMemcpyAsync(C.v_bak_conv.p, C.conv_state.p, C.conv_state.n, hipMemcpyDeviceToDevice, C.st));
            G9_CK(hipMemcpyAsync(C.v_bak_ssm.p, C.ssm_state.p, C.ssm_state.n, hipMemcpyDeviceToDevice, C.st));
        }
        if (C.oracle_cap > 0 && oracle_has_done_ev_) {
            G9_CK(hipStreamWaitEvent(C.copy_st, C.oracle_done_ev, 0));
        }
    }
    oracle_has_done_ev_ = false;

    const int D = c_.n_embd;
    const int pos0 = n_past_;
    const bool rec_oracle = (h_oracle_ids_ != nullptr && card_[0]->d_oracle_ids != nullptr && exp_ && exp_->n_cold > 0);
    const int oracle_cap = card_[0]->oracle_cap;
    const int step0_budget = (k_max > 1 && oracle_cap > 1) ? std::max(1, oracle_cap / 2) : oracle_cap;
    const uint64_t cold_before = hbm_stats_.draft_cold_saved;
    const uint64_t steps_before = hbm_stats_.draft_steps;
    if (rec_oracle) oracle_prefetch_begin();

    drafts.reserve((size_t) k_max);
    if (leads) leads->reserve((size_t) k_max);

    // 3. Populate MTP KV row pos0 - 1 from exact committed (tok0, h_{pos0 - 1}) so blk.40 attends to row pos0 - 1.
    //    Because M.drafted stays -1 and C.mt_h[0] is untouched, commit_verify + mtp_feed will still produce 0-diff MTP state.
    {
        const float * h0_ptrs[G9_MAX_CARDS] = {};
        for (int r = 0; r < n_cards_; ++r) h0_ptrs[r] = card_[r]->mt_h.as<float>();
        mtp_ingest(pos0 - 1, &tok0, h0_ptrs, 1);
    }

    int trunk_pos = pos0;
    int32_t anchor_tok = tok0;
    int oracle_step_base = 0;

    if (n_prefix > 0) {
        // 4a. Zero-waste short lookup extension: 1 batched HBM2-only trunk pass over [tok0, prefix_lookup[0..n_prefix-1]]
        //     conditions trunk + MTP states on the lookup tokens, fires Oracle Prefetch for all B columns, and emits the next token!
        const int B = 1 + n_prefix;
        int32_t batch[4] = {};
        batch[0] = tok0;
        for (int k = 0; k < n_prefix; ++k) batch[1 + k] = prefix_lookup[k];
        int32_t t_ids[4] = {};
        float t_leads[4] = {};
        verify_hbm_draft_batch(batch, B, pos0, rec_oracle, t_ids, leads ? t_leads : nullptr);
        hbm_stats_.draft_steps += (uint64_t) B;
        ++hbm_stats_.trunk_batches;
        if (rec_oracle) oracle_prefetch_steps(B, B, 0, step0_budget, /*repeat_only=*/false);
        oracle_step_base = B;

        for (int k = 0; k < n_prefix; ++k) {
            drafts.push_back(prefix_lookup[k]);
            if (leads) leads->push_back(0.0f);
        }
        if ((int) drafts.size() < k_max) {
            drafts.push_back(t_ids[n_prefix]);
            if (leads) leads->push_back(t_leads[n_prefix]);
        }
        if ((int) drafts.size() < k_max) {
            if (M.pre) {
                for (int r = 0; r < n_cards_; ++r) {
                    ScopedDev sd(devs_[r]);
                    NemoCard & C = *card_[r];
                    k_nemo_hc_read_n<<<B, 256, 0, C.st>>>(C.pf_streams.as<float>(), C.hc_head_read, nullptr, C.pf_cur.as<float>(), D, c_.eps_rms);
                }
            }
            const float * hb_ptrs[G9_MAX_CARDS] = {};
            for (int r = 0; r < n_cards_; ++r) hb_ptrs[r] = card_[r]->pf_cur.as<float>();
            mtp_ingest(pos0, prefix_lookup, hb_ptrs, n_prefix);
            for (int r = 0; r < n_cards_; ++r) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                G9_CK(hipMemcpyAsync(C.mt_hin.p, C.pf_cur.as<float>() + (size_t) n_prefix * D,
                                     (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, C.st));
            }
        }
        trunk_pos = pos0 + n_prefix;
        anchor_tok = t_ids[n_prefix];
    } else {
        // 4b. Round 0 trunk step: 1 HBM2-only trunk pass on tok0 at pos0 -> d_0 + trunk hidden state h_{pos0} + Oracle Prefetch!
        float ld0 = 0.0f;
        const int32_t d0 = decode_hbm_draft_step(tok0, pos0, rec_oracle, leads ? &ld0 : nullptr);
        drafts.push_back(d0);
        if (leads) leads->push_back(ld0);
        ++hbm_stats_.draft_steps;
        if (rec_oracle) oracle_prefetch_steps(1, 1, 0, step0_budget, /*repeat_only=*/false);
        oracle_step_base = 1;

        // Copy h_{pos0} into C.mt_hin for blk.40 MTP-3.
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            if (M.pre) {
                k_nemo_hc_read<<<1, 256, 0, C.st>>>(C.streams.as<float>(), C.hc_head_read, nullptr, C.mt_hin.as<float>(), D, c_.eps_rms);
            } else {
                G9_CK(hipMemcpyAsync(C.mt_hin.p, C.cur.p, (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, C.st));
            }
        }
        trunk_pos = pos0;
        anchor_tok = d0;
    }

    bool trunk_alive = true;

    // 5. Compound loop: HBM2-only blk.40 MTP-3 (~2.5 ms for 3 tokens) interleaved with batched HBM2-only trunk pass
    //    (verifies/corrects MTP tokens, advances trunk hidden state, emits bonus token, and fires batch Oracle Prefetch!).
    while ((int) drafts.size() < k_max) {
        const int rem = k_max - (int) drafts.size();
        const int m_steps = std::min(hbm_mtp_stride_, rem);
        int32_t m_out[3] = {};
        float m_lead[3] = {};
        mtp_run_steps(trunk_pos, anchor_tok, m_steps, m_out, leads ? m_lead : nullptr, true);
        for (int k = 0; k < m_steps; ++k) {
            drafts.push_back(m_out[k]);
            if (leads) leads->push_back(m_lead[k]);
        }
        hbm_stats_.mtp_draft_steps += (uint64_t) m_steps;

        if ((int) drafts.size() >= k_max || !trunk_alive) break;

        // Batched HBM2-only trunk pass over [anchor_tok, m_out[0 .. m_steps - 1]] at positions trunk_pos + 1 .. trunk_pos + B.
        const int B = 1 + m_steps;
        int32_t batch[4] = {};
        batch[0] = anchor_tok;
        for (int k = 0; k < m_steps; ++k) batch[1 + k] = m_out[k];
        int32_t t_ids[4] = {};
        float t_leads[4] = {};
        verify_hbm_draft_batch(batch, B, trunk_pos + 1, rec_oracle, t_ids, leads ? t_leads : nullptr);
        hbm_stats_.draft_steps += (uint64_t) B;
        ++hbm_stats_.trunk_batches;

        int acc = 0;
        while (acc < m_steps && t_ids[acc] == m_out[acc]) ++acc;
        if (rec_oracle) {
            oracle_prefetch_steps(B, acc + 1, oracle_step_base, oracle_cap, /*repeat_only=*/true);
            oracle_step_base += acc + 1;
        }

        // Trim any MTP tokens that disagreed with the 40-layer HBM2 trunk, then append trunk's bonus/correction token.
        const size_t keep_base = drafts.size() - (size_t) m_steps;
        drafts.resize(keep_base + (size_t) acc);
        drafts.push_back(t_ids[acc]);
        if (leads) {
            leads->resize(keep_base + (size_t) acc);
            for (int k = 0; k < acc; ++k) (*leads)[keep_base + (size_t) k] = t_leads[k];
            leads->push_back(t_leads[acc]);
        }

        if ((int) drafts.size() >= k_max) break;

        // Refresh MTP KV rows trunk_pos + 1 .. trunk_pos + acc with exact 40-layer HBM2 trunk hidden states,
        // and seed C.mt_hin with h_{trunk_pos + 1 + acc} for the next MTP-3 burst.
        if (M.pre) {
            for (int r = 0; r < n_cards_; ++r) {
                ScopedDev sd(devs_[r]);
                NemoCard & C = *card_[r];
                k_nemo_hc_read_n<<<acc + 1, 256, 0, C.st>>>(C.pf_streams.as<float>(), C.hc_head_read, nullptr, C.pf_cur.as<float>(), D, c_.eps_rms);
            }
        }
        if (acc > 0) {
            const float * hb_ptrs[G9_MAX_CARDS] = {};
            for (int r = 0; r < n_cards_; ++r) hb_ptrs[r] = card_[r]->pf_cur.as<float>();
            mtp_ingest(trunk_pos + 1, batch + 1, hb_ptrs, acc);
        }
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            G9_CK(hipMemcpyAsync(C.mt_hin.p, C.pf_cur.as<float>() + (size_t) acc * D,
                                 (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, C.st));
        }

        trunk_pos = trunk_pos + 1 + acc;
        anchor_tok = t_ids[acc];
        // If acc < m_steps, trunk GDP state advanced past trunk_pos; allow one final MTP-3 burst (no GDP!) then stop cleanly.
        trunk_alive = (acc == m_steps);
    }

    if (rec_oracle) oracle_prefetch_backfill();

    // Update live burst cold-miss pressure for NemoHbmAdapt (zero extra syncs!)
    const uint64_t d_steps = hbm_stats_.draft_steps - steps_before;
    const uint64_t d_tot_lookups = d_steps * (uint64_t) std::max(1, card_[0]->n_moe) * (uint64_t) std::max(1, c_.n_expert_used);
    if (rec_oracle && d_tot_lookups > 0) {
        last_burst_cold_miss_rate_ = (float) (hbm_stats_.draft_cold_saved - cold_before) / (float) d_tot_lookups;
    } else if (exp_ && exp_->n_cold == 0) {
        last_burst_cold_miss_rate_ = 0.0f;
    }

    // 6. Restore pre-burst GDP snapshot (stream-ordered before verify_n). Committed MTP state (M.past, M.pend, C.mt_h[0])
    //    was never mutated, and M.drafted stays -1 so commit_verify + mtp_feed writes exact verified rows over draft rows.
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        if (C.n_gdp > 0) {
            G9_CK(hipMemcpyAsync(C.conv_state.p, C.v_bak_conv.p, C.conv_state.n, hipMemcpyDeviceToDevice, C.st));
            G9_CK(hipMemcpyAsync(C.ssm_state.p, C.v_bak_ssm.p, C.ssm_state.n, hipMemcpyDeviceToDevice, C.st));
        }
    }

    ++hbm_stats_.bursts;
    hbm_stats_.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return (int) drafts.size();
}

int NemoChonk::draft_hybrid_burst(int32_t tok0, int room, const int32_t * lookup_drafts, int n_lookup,
                                  NemoHybridBurst & out, bool allow_compound_mtp, bool want_leads, int k_override) {
    out = NemoHybridBurst{};
    no_verify("draft_hybrid_burst");
    const int cap = std::min({room, std::max(0, vmax_ - 1), o_.n_ctx - 1 - n_past_});
    if (cap <= 0) return 0;

    const int n_lk = (lookup_drafts && n_lookup > 0) ? std::min(n_lookup, cap) : 0;
    const int k_target = (k_override > 0) ? std::min(k_override, cap) : hbm_draft_k_eff(cap);
    const bool use_compound = allow_compound_mtp && mtp_ != nullptr && n_past_ >= 1;

    // Case 1: Strong lookup hit (>= 4 tokens, or already covers k_target, or compound MTP unavailable) -> zero draft overhead!
    if (n_lk >= 4 || (n_lk > 0 && (n_lk >= k_target || !use_compound))) {
        out.drafts.assign(lookup_drafts, lookup_drafts + n_lk);
        if (want_leads) out.leads.assign((size_t) n_lk, 0.0f);
        out.n_lookup = n_lk;
        out.n_hbm = 0;
        return n_lk;
    }

    // Case 2: Short lookup hit (1..3 tokens) with room to extend -> 1 batched HBM2 trunk pass + compound MTP-3 up to k_target!
    if (n_lk > 0 && use_compound && k_target > n_lk) {
        const int nd = draft_hbm_mtp_burst_impl(tok0, k_target, lookup_drafts, n_lk, out.drafts, want_leads ? &out.leads : nullptr);
        out.n_lookup = std::min(n_lk, nd);
        out.n_hbm = std::max(0, nd - out.n_lookup);
        out.used_compound_mtp = true;
        out.extended_lookup = out.n_hbm > 0;
        return nd;
    }

    // Case 3: No lookup hit -> full adaptive-K compound HBM_MTP or plain HBM2 self-draft burst up to k_target <= 15.
    if (k_target <= 0) return 0;
    const int nd = use_compound
        ? draft_hbm_mtp_burst_impl(tok0, k_target, nullptr, 0, out.drafts, want_leads ? &out.leads : nullptr)
        : draft_hbm_burst(tok0, k_target, out.drafts, want_leads ? &out.leads : nullptr);
    out.n_lookup = 0;
    out.n_hbm = nd;
    out.used_compound_mtp = use_compound && nd > 1;
    return nd;
}

NemoVerGrpStats NemoChonk::ver_grp_stats() const {
    NemoVerGrpStats s{};
    s.ver_graph_captures = ver_graph_captures_;
    s.ver_graph_replays = ver_graph_replays_;
    s.ver_ungraphed_calls = ver_ungraphed_calls_;
    const NemoCard & C = *card_[0];
    if (C.ver_grp_cnt.n >= 2 * sizeof(unsigned long long)) {
        sync_all();
        ScopedDev sd(devs_[0]);
        unsigned long long vg[2] = {};
        G9_CK(hipMemcpy(vg, C.ver_grp_cnt.p, sizeof vg, hipMemcpyDeviceToHost));
        s.total_items = vg[0] >= ver_grp_items_base_ ? (vg[0] - ver_grp_items_base_) : vg[0];
        s.total_groups = vg[1] >= ver_grp_groups_base_ ? (vg[1] - ver_grp_groups_base_) : vg[1];
    }
    return s;
}

void NemoChonk::reset_ver_grp_stats() {
    reset_ver_graph_stats();
    const NemoCard & C = *card_[0];
    if (C.ver_grp_cnt.n >= 2 * sizeof(unsigned long long)) {
        sync_all();
        ScopedDev sd(devs_[0]);
        unsigned long long vg[2] = {};
        G9_CK(hipMemcpy(vg, C.ver_grp_cnt.p, sizeof vg, hipMemcpyDeviceToHost));
        ver_grp_items_base_ = vg[0];
        ver_grp_groups_base_ = vg[1];
    } else {
        ver_grp_items_base_ = 0;
        ver_grp_groups_base_ = 0;
    }
}

NemoHbmDraftStats NemoChonk::hbm_draft_stats() const {
    NemoHbmDraftStats s = hbm_stats_;
    const NemoCard & C = *card_[0];
    if (C.stage_cnt.n >= 4 * sizeof(unsigned long long)) {
        sync_all();
        ScopedDev sd(devs_[0]);
        unsigned long long cnt4[4] = {};
        G9_CK(hipMemcpy(cnt4, C.stage_cnt.p, sizeof cnt4, hipMemcpyDeviceToHost));
        s.oracle_hits = cnt4[3] >= oracle_hits_base_ ? (cnt4[3] - oracle_hits_base_) : cnt4[3];
    }
    return s;
}

void NemoChonk::reset_hbm_draft_stats() {
    hbm_stats_ = NemoHbmDraftStats{};
    const NemoCard & C = *card_[0];
    if (C.stage_cnt.n >= 4 * sizeof(unsigned long long)) {
        sync_all();
        ScopedDev sd(devs_[0]);
        unsigned long long cnt4[4] = {};
        G9_CK(hipMemcpy(cnt4, C.stage_cnt.p, sizeof cnt4, hipMemcpyDeviceToHost));
        oracle_hits_base_ = cnt4[3];
    } else {
        oracle_hits_base_ = 0;
    }
}

// The best token of n rows of the cards' h_top_, and how far it leads. The streams must be idle
void NemoChonk::top2_rows(int row0, int n, int32_t * ids, float * lead) const {
    for (int t = 0; t < n; ++t) {
        float v1 = -1e30f, v2 = -1e30f;
        int32_t id = 0;
        for (int r = 0; r < n_cards_; ++r) {
            const NemoTop2 * p = (const NemoTop2 *) h_top_[r] + (size_t) (row0 + t) * TOP2_PARTS;
            for (int i = 0; i < TOP2_PARTS; ++i) {
                if (p[i].v1 > v1 || (p[i].v1 == v1 && p[i].i1 < id)) { v2 = std::max(v1, p[i].v2); v1 = p[i].v1; id = p[i].i1; }
                else v2 = std::max(v2, p[i].v1);
            }
        }
        ids[t] = id;
        if (lead) lead[t] = v1 - v2;
    }
}

void NemoChonk::verify_argmax(int32_t * ids, float * lead) const {
    if (vf_tok_.empty()) throw std::runtime_error("nemochonk: no verify_n to read");
    sync_all();
    top2_rows(0, (int) vf_tok_.size(), ids, lead);
}

void NemoChonk::verify_logits_to_host(int row, float * out) const {
    if (row < 0 || row >= (int) vf_tok_.size()) throw std::runtime_error("nemochonk: no such row in the last verify_n");
    row_to_host(row, out);
}

void NemoChonk::verify_topk_to_host(int row, int k, int32_t * ids, float * vals) const {
    if (row < 0 || row >= (int) vf_tok_.size()) throw std::runtime_error("nemochonk: no such row in the last verify_n");
    topk_row(row, k, ids, vals);
}

// ---- The MTP block (blk.<n_layer>): llama.cpp's build_mtp ----
//   x = eh_proj (enorm(embedding of token p + 1), hnorm(h_p));  y = x + attention(attn_norm(x));
//   out = shared_head_norm(y + shared expert(ffn_norm(y)) + routed experts(ffn_pre_exp_norm(x)));  logits = output.weight out
// h_p is the trunk's state after its output norm; for a draft on top of a draft, the block's own out of the row before.

void NemoChonk::mtp_ingest(int pos0, const int32_t * next, const float * const * h, int n) {
    if (!mtp_) throw std::runtime_error("nemochonk: no MTP block is loaded");
    if (n < 1) return;
    if (pos0 < 0 || n > mtp_->cap || pos0 + n > o_.n_ctx) throw std::runtime_error("nemochonk: mtp_ingest past its buffers");
    if (mtp_->emb_busy) sync_all();
    const int D = c_.n_embd;
#pragma omp parallel for schedule(static) if (n > 16)
    for (int t = 0; t < n; ++t) embed_row(f_, *emb_, next[t], mtp_->h_emb + (size_t) t * D);
    mtp_->emb_busy = true;
    // The block is one layer: a row's keys and values need its input alone, not the attention or the experts
    for (int t0 = 0; t0 < n; t0 += MTP_COLS) {
        const int T = std::min(MTP_COLS, n - t0);
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            NemoCard & C = *card_[r];
            hipStream_t st = C.st;
            const RowPos pos = row_pos(pos0 + t0);
            void * const q8 = C.v_q8.p;
            float * const cur = C.mt_x.as<float>();
            k_nemo_mtp_in<<<dim3(2, T), 256, 0, st>>>(C.d_mt_emb + (size_t) t0 * D, h[r] + (size_t) t0 * D, C.enorm, C.hnorm, C.mt_eh.as<float>(), D, c_.eps_rms, mtp_->swap);
            quantize_q8_1(C.mt_eh.as<float>(), q8, 2 * D, T, st);
            nemo_mv_q8_one(C, *C.eh_proj, q8, 2 * D / QK8, C.pf_tmp.as<float>(), D, T);
            k_nemo_rmsnorm_n<<<T, 256, 0, st>>>(C.pf_tmp.as<float>(), nullptr, C.M.attn_norm, cur, D, c_.eps_rms, q8);
            const DevMat * am[3] = {C.M.wk, C.M.wv, C.M.idx_k};
            float * ao[3] = {C.pf_ak.as<float>(), C.pf_av.as<float>(), C.pf_ik.as<float>()};
            const int64_t as[3] = {c_.head_dim, c_.head_dim, c_.idx_dim};
            nemo_mv_q8_multi(C, am, ao, as, 3, q8, D / QK8, T, false);
            if (!C.kvr.empty()) kv_rotor_store_f32(st, C.kvr.back(), C.pf_ak.as<float>(), C.pf_av.as<float>(), T, pos0 + t0);
            else k_nemo_store_kv_n<<<T, 256, 0, st>>>(C.pf_ak.as<float>(), C.pf_av.as<float>(), C.mt_k_f16(), C.mt_v_f16(), pos, c_.head_dim);
            if (C.ik_q8) k_nemo_layernorm_ik_q8_n<<<T, 128, 0, st>>>(C.pf_ik.as<float>(), C.M.idx_k_norm, C.M.idx_k_norm_b, (NemoIkQ8Row *) C.mt_ik_ptr(), pos, c_.eps_ln);
            else         k_nemo_layernorm_n<<<T, 256, 0, st>>>(C.pf_ik.as<float>(), C.M.idx_k_norm, C.M.idx_k_norm_b, nullptr, (__half *) C.mt_ik_ptr(), pos, c_.idx_dim, c_.eps_ln);
        }
    }
}

void NemoChonk::mtp_feed(const int32_t * tokens, int n, bool batched) {
    Mtp & M = *mtp_;
    const int D = c_.n_embd;
    if (M.pend > 0) {   // tokens[0] follows the last waiting row
        if (M.pend == 1 && M.drafted == tokens[0]) { ++M.past; M.pend = 0; }   // mtp_draft made just this row
        else M.next.push_back(tokens[0]);
    }
    M.drafted = -1;
    if (M.pend + n > M.cap) {
        const float * h[G9_MAX_CARDS] = {};
        for (int r = 0; r < n_cards_; ++r) h[r] = card_[r]->mt_h.as<float>();
        mtp_ingest(M.past, M.next.data(), h, M.pend);
        M.past += M.pend; M.pend = 0;
        M.next.clear();
    }
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        const float * streams = batched ? C.pf_streams.as<float>() : C.streams.as<float>();
        k_nemo_hc_read_n<<<n, 256, 0, C.st>>>(streams, C.hc_head_read, M.pre ? nullptr : C.output_norm, C.mt_h.as<float>() + (size_t) M.pend * D, D, c_.eps_rms);
    }
    M.next.insert(M.next.end(), tokens + 1, tokens + n);
    M.pend += n;
}

// The waiting rows but the last go into the cache, and the last one's trunk state moves to row 0 of mt_h: past = n_past - 1, pend = 1
void NemoChonk::mtp_settle() {
    Mtp & M = *mtp_;
    const int m = M.pend - 1;
    if (m < 1) return;
    const size_t D = c_.n_embd;
    const float * h[G9_MAX_CARDS] = {};
    for (int r = 0; r < n_cards_; ++r) h[r] = card_[r]->mt_h.as<float>();
    mtp_ingest(M.past, M.next.data(), h, m);
    M.past += m; M.pend = 1;
    M.next.clear();
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        float * const p = card_[r]->mt_h.as<float>();
        G9_CK(hipMemcpyAsync(p, p + (size_t) m * D, D * sizeof(float), hipMemcpyDeviceToDevice, card_[r]->st));
    }
}

int NemoChonk::mtp_run_steps(int pos0, int32_t tok0, int depth, int32_t * out, float * lead, bool force_hbm) {
    Mtp & M = *mtp_;
    const int D = c_.n_embd;
    static const bool mtp_hbm_default = [] {
        const char * e = getenv("G9_NEMO_MTP_HBM");
#ifdef G9_GFX900
        return !e || atoi(e) != 0;
#else
        return e && atoi(e) != 0;
#endif
    }();
    const bool default_uses_hbm = hbm_draft_cfg_.enabled || hbm_mtp_ || mtp_hbm_default;
    const bool want_hbm = force_hbm || default_uses_hbm;
    const int gvar_base = (want_hbm && !default_uses_hbm) ? 10 : 4;

    auto record = [&](NemoCard & C, int var) {
        hipStream_t st = C.st;
        const auto & lr = C.M;
        float * const x = C.mt_x.as<float>(), * const cur = C.cur.as<float>(), * const hin = C.mt_hin.as<float>();
        auto add = [&](float * upd, const float * extra, float * o) {
            C.sum(upd, D);
            k_nemo_res_add<<<1, 256, 0, st>>>(x, upd, extra, o, D, D, C.d_xchg_mine, C.d_xchg_other, C.d_flag_mine, C.d_flag_other,
                                              C.d_xchg_seq.as<int>(), C.d_xchg_err, C.wait_lim);
        };
        auto norm = [&](const float * v, const float * w, float * o, void * q8o = nullptr) {
            k_nemo_rmsnorm_n<<<1, 256, 0, st>>>(v, nullptr, w, o, D, c_.eps_rms, q8o);
        };
        k_nemo_mtp_in<<<dim3(2, 1), 256, 0, st>>>(C.d_mt_emb + (size_t) M.cap * D, hin, C.enorm, C.hnorm, C.mt_eh.as<float>(), D, c_.eps_rms, M.swap);
        quantize_q8_1(C.mt_eh.as<float>(), C.v_q8.p, 2 * D, 1, st);
        nemo_mv_q8_one(C, *C.eh_proj, C.v_q8.p, 2 * D / QK8, x, D, 1);
        norm(x, lr.ffn_pre_exp_norm, C.shortcut.as<float>(), C.q8_sc.p);
        norm(x, lr.attn_norm, cur, C.q8_buf.p);
        const KvRotorCache * kr = C.kvr.empty() ? nullptr : &C.kvr.back();
        rec_mqa(C, c_, lr, kr ? nullptr : C.mt_k_f16(), kr ? nullptr : C.mt_v_f16(), C.mt_ik_ptr(), kr, var, true);
        add(C.tmp_embd.as<float>(), nullptr, x);
        norm(x, lr.ffn_norm, cur, C.q8_buf.p);
        if (want_hbm && !M.gtt && exp_ && exp_->n_hbm[lr.m_idx] > 0 && exp_->n_hbm[lr.m_idx] < c_.n_expert) {
            const bool hbm_cfg_active = hbm_draft_cfg_.enabled || hbm_mtp_;
            const int mtp_dk = (hbm_cfg_active && hbm_draft_cfg_.hbm_topk > 0) ? std::min(hbm_draft_cfg_.hbm_topk, c_.n_expert_used) : c_.n_expert_used;
            rec_moe_hbm_draft(C, c_, lr, moe_bufs_1(C, true), mtp_dk, hbm_cfg_active ? hbm_draft_cfg_.prune_thresh : 0.0f, nullptr);
        } else {
            rec_moe(C, c_, lr, moe_bufs_1(C, true), 1);
        }
        // the state the next draft starts from: after the head norm, or (pre) before it
        add(C.sh_out.as<float>(), C.shard_lat_up ? nullptr : C.lat_up_out.as<float>(), M.pre ? hin : x);
        float * const o = M.pre ? cur : hin;
        norm(M.pre ? hin : x, C.head_norm, o, C.q8_buf.p);
        nemo_mv_q8_one(C, *C.output_w, C.q8_buf.p, D / QK8, C.mt_logits.as<float>(), C.v_loc, 1);
        k_nemo_top2<<<TOP2_PARTS, 256, 0, st>>>(C.mt_logits.as<float>(), C.v_loc, C.v_off, C.d_top + (size_t) vmax_ * TOP2_PARTS);
    };
    for (int k = 0; k < depth; ++k) {
        embed_row(f_, *emb_, k ? out[k - 1] : tok0, M.h_emb + (size_t) M.cap * D);   // the streams are done with it: each draft waits for its token
        const int var = pos0 + k + 1 > c_.idx_topk ? 1 : 0;
        launch_step(DGraphs::key(1, gvar_base + var), pos0 + k, [&](NemoCard & C) { record(C, var); });
        sync_all();
        top2_rows(vmax_, 1, out + k, lead ? lead + k : nullptr);
    }
    return depth;
}

int NemoChonk::mtp_draft(int32_t tok, int depth, int32_t * out, float * lead) {
    if (!mtp_) throw std::runtime_error("nemochonk: no MTP block is loaded");
    no_verify("mtp_draft");
    Mtp & M = *mtp_;
    const int D = c_.n_embd, p = n_past_ - 1;
    depth = std::min(depth, o_.n_ctx - std::max(p, 0));
    if (o_.kv_type != KvQuantType::F16) depth = std::min(depth, NEMO_KV_AHEAD);   // rows further on would replace committed ones in the fp16 ring
    if (p < 0 || depth < 1) return 0;
    if (M.past + M.pend != n_past_ || M.pend < 1) throw std::runtime_error("nemochonk: the MTP block's rows are out of step with the trunk's");

    mtp_settle();   // the last committed row's next token is tok
    M.drafted = -1;
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        NemoCard & C = *card_[r];
        G9_CK(hipMemcpyAsync(C.mt_hin.p, C.mt_h.p, (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, C.st));
    }

    // Rows p + 1 .. of the cache are the drafts' own: the committed tokens' rows are written over them
    mtp_run_steps(p, tok, depth, out, lead, false);
    M.drafted = tok;
    return depth;
}

// ---- Logits ----

// row of the last verify_n, or -1: the last decode() / forward()
void NemoChonk::row_to_host(int row, float * out) const {
    for (int r = 0; r < n_cards_; ++r) {
        ScopedDev sd(devs_[r]);
        const NemoCard & C = *card_[r];
        const float * src = row < 0 ? C.logits.as<float>() : C.v_logits.as<float>() + (size_t) row * C.v_loc;
        G9_CK(hipMemcpyAsync(out + C.v_off, src, (size_t) C.v_loc * sizeof(float), hipMemcpyDeviceToHost, C.st));
    }
    sync_all();
}

void NemoChonk::logits_to_host(float * out) const { row_to_host(logits_row_, out); }
void NemoChonk::topk_to_host(int K, int32_t * ids, float * vals) const { topk_row(logits_row_, K, ids, vals); }

void NemoChonk::topk_row(int row, int K, int32_t * ids, float * vals) const {
    if (K == 1) {
        float hv[G9_MAX_CARDS][64];
        int32_t hi[G9_MAX_CARDS][64];
        for (int r = 0; r < n_cards_; ++r) {
            ScopedDev sd(devs_[r]);
            const NemoCard & C = *card_[r];
            const float * src = row < 0 ? C.logits.as<float>() : C.v_logits.as<float>() + (size_t) row * C.v_loc;
            k_nemo_argmax_part<<<64, 256, 0, C.st>>>(src, C.v_loc, C.v_off, C.argmax_v.as<float>(), C.argmax_i.as<int32_t>());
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
    row_to_host(row, all.data());
    std::vector<int32_t> ord(c_.n_vocab);
    for (int i = 0; i < c_.n_vocab; ++i) ord[i] = i;
    std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int32_t a, int32_t b) { return all[a] > all[b]; });
    for (int i = 0; i < K; ++i) { ids[i] = ord[i]; vals[i] = all[ord[i]]; }
}

} // namespace g9
