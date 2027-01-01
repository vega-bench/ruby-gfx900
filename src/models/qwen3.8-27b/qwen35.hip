#include <climits>
// Qwen3.8 plain decode graph. Small ops follow ggml-cuda's formulas (rms_norm rsqrtf, softplus log1pf with the
// 20 threshold, silu x / (1 + exp(-x)), rope powf(theta_scale, i)) so the KLD gate measures our kernels, not formula
// drift. Order of a layer, from llama.cpp src/models/qwen35.cpp:
//   x += mixer(rms(x) * attn_norm); x += mlp(rms(x) * post_attention_norm); logits = output(rms(x) * output_norm)
#include "qwen35.h"
#include "../clef/clef.h"
#include "gemm.h"
#include "../qwen4-35b-a3b/dflash2.h"
#include <cstdio>
#include <cstdlib>
#include "device.h"
#include "fit.h"
#include "g9_dot.h"
#include "upload.h"
#include "wait_limit.h"
#include "coop_grid.h"
#include "tsplit_cut.h"
#include "comm_n.h"
#include <hip/hip_fp16.h>
#include <array>
#include <cmath>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <algorithm>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <linux/io_uring.h>
#include <cerrno>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace g9 {

// the card's values of the pass that a decode graph runs (qwen4_graph.inc), and a kernel's argument that counts from one of them
__device__ Q4Step g_q4_step;
__device__ Q4BStep g_q4_bstep;
template <int Q4Step::*N> struct QInt : DInt {
    __host__ __device__ QInt(int v_ = 0) : DInt(v_) {}
    QInt(const DInt & d) : DInt(d) {}
    __device__ __forceinline__ int get() const { return DInt::get(dint_base(g_q4_step.*N)); }
};

// A kernel's own code read into L2 as data at its start. Vega 10 has no instruction prefetch: a layer's weights push the kernel's
// code out of L2 before the next layer runs it, and each 64-byte line then comes from HBM when the wave gets there, one after
// the other. LN: lines from the kernel's start (not past its end). The values go unused; the destructor only ties the load's
// wait to the end of the scope. G9_CODE_PF=0 (compile time): off.
#ifndef G9_CODE_PF
#define G9_CODE_PF 1
#endif
template <int LN> struct CodePf {
    uint32_t v = 0;
    __device__ __forceinline__ CodePf(unsigned lane, bool on) {
#if G9_CODE_PF && defined(__HIP_DEVICE_COMPILE__)
        if (on) {
            uint64_t pc;
            asm volatile("s_getpc_b64 %0" : "=s"(pc));
            v = ((const __attribute__((address_space(1))) uint32_t *) (pc & ~63ull))[(size_t) (lane % LN) * 16];
        }
#endif
    }
    __device__ __forceinline__ ~CodePf() {
#if G9_CODE_PF && defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : : "v"(v));
#endif
    }
};

static void kvh_report();   // qwen4_qsa.inc

struct block_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml q8_1 (36 bytes)
static_assert(sizeof(block_q8_1) == 36, "q8_1");

// ---------------------------------------------------------------- kernels

template <int BS>
static __device__ __forceinline__ float block_sum(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = 0.0f;
        for (int i = 0; i < BS / 64; ++i) v += sh[i];
    }
    return v;
}

// GDN output gate of the gated norm: silu(z) (qwen35 / qwen35moe) or sigmoid(z) (qwen4exp, build_norm_gated). Set once
// by the constructor (hipMemcpyToSymbol); k_gated_norm, k_gdn_head, k_gdn_head_n, k_gdn_pf_post read it.
__constant__ int g9_gdn_sig;
static __device__ __forceinline__ float gdn_gate(float z) { return g9_gdn_sig ? 1.0f / (1.0f + expf(-z)) : z / (1.0f + expf(-z)); }

// g9_nt_load comes from mv.h.
// Unaligned (2-byte) 16-byte nontemporal load (e.g. Q8_0 34-byte row blocks at offset +2 / +18)
typedef uint32_t g9_u4_a2 __attribute__((ext_vector_type(4), aligned(2)));
static __device__ __forceinline__ g9_u4_a2 g9_nt_load_u4_a2(const uint8_t * p) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(G9_NO_NT_LOAD)
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) g9_u4_a2 *) p);
#else
    return *(const g9_u4_a2 *) p;
#endif
}

// G9_Q4_FUSE_Q8 (default 1 on G9_GFX900): fuse q8_1 emission directly into mixer / GDN / attention combine / rmsnorm kernels
// so the subsequent matvec skips unfused quantize_q8_1 launches + HBM2 R/W round-trips (0: A/B fallback).
static bool q4_fuse_q8_on() {
    static const bool on = [] {
        if (const char * e = getenv("G9_Q4_FUSE_Q8")) return atoi(e) != 0;
#ifdef G9_GFX900
        return true;
#else
        return false;
#endif
    }();
    return on;
}

// y = x * rsqrt(mean(x^2) + eps) * w (+ optional fused q8_1 emission when n % 32 == 0); one block per row
template <int BS>
__global__ void k_rmsnorm(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y, int n, float eps,
                          int64_t xs, int64_t ys, block_q8_1 * __restrict__ yq = nullptr, int64_t yqs = 0) {
    __shared__ float sh[BS / 64];
    const float * xr = x + blockIdx.x * xs;
    float * yr = y + blockIdx.x * ys;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += BS) s += xr[i] * xr[i];
    s = block_sum<BS>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += BS) {
        const float yi = w ? scale * xr[i] * w[i] : scale * xr[i];
        yr[i] = yi;
        if (yq) {
            const float amax = g9_max32(fabsf(yi));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
            const int sum = g9_sum32(q);
            block_q8_1 * bq = yq + blockIdx.x * yqs + i / 32;
            bq->qs[i % 32] = q;
            if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
        }
    }
}

// xo = t + xi (t may be null: xo unused); y = xo * rsqrt(mean(xo^2) + eps) * w, written fp32 and as q8_1 (ggml-cuda
// quantize_q8_1 math). Every block computes the full sum of squares in the same order (so all agree) and writes its
// own BS elements; xi and xo are different buffers, so no block reads what another wrote.
template <int BS, bool PF = true>
__global__ void __launch_bounds__(BS) k_add_norm_q8(const float * __restrict__ xi, const float * __restrict__ t, float * __restrict__ xo,
                                                    const float * __restrict__ w, float * __restrict__ y, block_q8_1 * __restrict__ yq, int n, float eps) {
    __shared__ float sh[BS / 64];
    {   // row blockIdx.y (forward_n: a token a row)
        const int64_t ro = (int64_t) blockIdx.y * n;
        xi += ro; if (t) t += ro; xo += ro; y += ro; yq += ro / 32;
    }
    float s = 0.0f;
    if (PF) {   // the loads of U strides issued before the adds: the same sums in the same order (kernel lab 5)
        constexpr int U = (8192 + BS - 1) / BS;
        float a[U], b[U];
#pragma unroll
        for (int u = 0; u < U; ++u) { const int i = threadIdx.x + u * BS; a[u] = i < n ? xi[i] : 0.0f; b[u] = i < n && t ? t[i] : 0.0f; }
#pragma unroll
        for (int u = 0; u < U; ++u) if (threadIdx.x + u * BS < n) { const float v = t ? b[u] + a[u] : a[u]; s += v * v; }
        for (int i = threadIdx.x + U * BS; i < n; i += BS) { const float v = t ? t[i] + xi[i] : xi[i]; s += v * v; }
    } else
        for (int i = threadIdx.x; i < n; i += BS) { const float v = t ? t[i] + xi[i] : xi[i]; s += v * v; }
    s = block_sum<BS>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    const int i = blockIdx.x * BS + threadIdx.x;   // n % 32 == 0: whole 32-groups are in or out
    if (i >= n) return;
    const float v = t ? t[i] + xi[i] : xi[i];
    if (t) xo[i] = v;
    const float yi = scale * v * w[i];
    y[i] = yi;
    const float amax = g9_max32(fabsf(yi));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
    const int sum = g9_sum32(q);
    block_q8_1 * bq = yq + i / 32;
    bq->qs[i % 32] = q;
    if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
}

// ggml_ssm_conv + silu for one token: window = [state (kernel-1, oldest first), x]; state shifts by one
__global__ void k_conv_step(const float * __restrict__ x, float * __restrict__ state, const float * __restrict__ cw,
                            float * __restrict__ out, int C, int KC) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float win[8];
    for (int i = 0; i < KC - 1; ++i) win[i] = state[c * (KC - 1) + i];
    win[KC - 1] = x[c];
    float s = 0.0f;
    for (int i = 0; i < KC; ++i) s += win[i] * cw[c * KC + i];
    out[c] = s / (1.0f + expf(-s));
    for (int i = 0; i < KC - 1; ++i) state[c * (KC - 1) + i] = win[i + 1];
}

// build_gdn_l2_norm: ggml_scale(ggml_rms_norm(x, eps / n), 1 / sqrt(n)); one block (n threads) per head
__global__ void k_l2norm(float * __restrict__ x, int n, float eps) {
    __shared__ float sh[4];
    float * xr = x + (int64_t) blockIdx.x * n;
    const float v = threadIdx.x < n ? xr[threadIdx.x] : 0.0f;
    float s = v * v;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (threadIdx.x % 64 == 0) sh[threadIdx.x / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < (int) (blockDim.x + 63) / 64; ++i) s += sh[i];
    const float scale = rsqrtf(s / n + eps / n);
    if (threadIdx.x < n) xr[threadIdx.x] = (v * scale) * (1.0f / sqrtf((float) n));
}

// gate g = softplus(alpha + dt_bias) * ssm_a ; beta = sigmoid(beta). alpha/beta come as ka/kb split-K partials (H apart).
__global__ void k_gdn_gates(const float * __restrict__ alpha, const float * __restrict__ beta, const float * __restrict__ dt,
                            const float * __restrict__ a, float * __restrict__ g, float * __restrict__ b, int H, int ka, int kb) {
    const int h = threadIdx.x;
    if (h >= H) return;
    float al = 0.0f, be = 0.0f;
    for (int i = 0; i < ka; ++i) al += alpha[i * H + h];
    for (int i = 0; i < kb; ++i) be += beta[i * H + h];
    const float x = al + dt[h];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    g[h] = sp * a[h];
    b[h] = 1.0f / (1.0f + expf(-be));
}

// ggml_gated_delta_net, one token, ggml-cuda's decode layout and formula (gated_delta_net_cuda, !KDA):
// state M[h][col][i] (= S[i][col]); 16 lanes own one column, 8 values each; 4 columns per wave, 4 waves per block.
//   kv = M[col]·k; delta = (v[col] - exp(g) kv) beta; M[col] = exp(g) M[col] + k delta; out[col] = (M[col]·q) scale
template <int SV>
__global__ void __launch_bounds__(256) k_gdn_step(float * __restrict__ S, const float * __restrict__ qc, const float * __restrict__ kc,
                                                  const float * __restrict__ vc, const float * __restrict__ g, const float * __restrict__ beta,
                                                  float * __restrict__ out, int Hk, float scale) {
    constexpr int LPC = 16, RPL = SV / LPC;
    const int h = blockIdx.x, hk = h % Hk;
    const int lane = threadIdx.x % 64, cw = lane / LPC, lc = lane % LPC;
    const int col = (blockIdx.y * 4 + threadIdx.x / 64) * 4 + cw;
    float * row = S + ((int64_t) h * SV + col) * SV;
    const float * q = qc + hk * SV, * k = kc + hk * SV;
    float m[RPL], kr[RPL], qr[RPL];
#pragma unroll
    for (int r = 0; r < RPL; ++r) { const int i = r * LPC + lc; m[r] = row[i]; kr[r] = k[i]; qr[r] = q[i]; }
    const float eg = expf(g[h]);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPL; ++r) kv += m[r] * kr[r];
#pragma unroll
    for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
    const float delta = (vc[h * SV + col] - eg * kv) * beta[h];
    float at = 0.0f;
#pragma unroll
    for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + kr[r] * delta; at += m[r] * qr[r]; }
#pragma unroll
    for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
    if (lc == 0) out[h * SV + col] = at * scale;
#pragma unroll
    for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
}

// o = rms_norm(x_head) * w * silu(z); one block of n threads per head
__global__ void k_gated_norm(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ z,
                             float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    const int64_t o = (int64_t) blockIdx.x * n + threadIdx.x;
    const float v = x[o];
    float s = v * v;
#pragma unroll
    for (int k = 32; k > 0; k >>= 1) s += __shfl_xor(s, k, 64);
    if (threadIdx.x % 64 == 0) sh[threadIdx.x / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < (int) (blockDim.x + 63) / 64; ++i) s += sh[i];
    const float scale = rsqrtf(s / n + eps);
    const float zz = z[o];
    y[o] = (scale * v * w[threadIdx.x]) * gdn_gate(zz);
}


// The whole GDN mixer after the qkv / z matvecs, one block (512 threads) per v head h (replaces the alpha / beta
// matvecs, conv, l2norm, gates, step, gated norm and the q8 of ssm_out's input: 8 launches -> 1):
//  1. alpha_h, beta_h: q8_0 rows (ROW layout, 34-byte blocks) . q8_1 xn, vec_dot_q8_0_q8_1 math, fixed-order sums;
//     BF 1: bf16 rows (the GSQ files) . fp32 xn, as the f32 matvec of the unfused path; BF 2: fp32 rows (any other
//     type, dequantised at load: gdn_ab_raw), the same loop;
//     g = softplus(alpha + dt) * a, b = sigmoid(beta) (k_gdn_gates formulas)
//  2. conv + silu of the head's q / k (k head hk = h % Hk) and v channels; state ping-pong (read sin, write sout) so
//     blocks sharing hk never race; q / k state is written by the block with h < Hk
//  3. l2norm q, k (k_l2norm formula); 4. the step (k_gdn_step math and lane order); 5. rms norm * w * silu(z)
//     (k_gated_norm), written fp32 and q8_1 (ggml quantize math)
// (the body of k_gdn_head's block h, also k_gdn_head_b's)
template <int SV, int BF, bool PF>
static __device__ __forceinline__ void gdn_head_body(int h, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, const float * __restrict__ sin, float * __restrict__ sout, const float * __restrict__ cw,
        int KC, int key_dim, float * __restrict__ S, const float * __restrict__ z, const float * __restrict__ nw,
        float * __restrict__ y, block_q8_1 * __restrict__ yq, int Hk, float eps, float scale) {
    __shared__ float sq[SV], sk[SV], sv[SV], so[SV], red[16], gb[2];
    const int t = threadIdx.x, hk = h % Hk, wv = t / 64;
    // PF: the head's state rows that step 4 reads, loaded first (in flight during steps 1-3; nothing writes them
    // before step 4, which reads the same values)
    constexpr int PLPC = 16, PRPL = SV / PLPC, PNP = SV / (512 / PLPC);
    float mm[PF ? PNP : 1][PRPL];
    if constexpr (PF) {
#pragma unroll
        for (int pp = 0; pp < PNP; ++pp) {
            const float * row = S + ((int64_t) h * SV + pp * (512 / PLPC) + t / PLPC) * SV;
#pragma unroll
            for (int r = 0; r < PRPL; ++r) mm[pp][r] = row[r * PLPC + t % PLPC];
        }
    }
    // 1. alpha (threads 0..255), beta (threads 256..511)
    {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {   // fp32 rows (any other type, dequantised at load) . fp32 xn, the bf16 order
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            for (int j = 2 * i; j < 32 * nbE; j += 512) { const float2 u = *(const float2 *) (w + j); p += u.x * xf[j] + u.y * xf[j + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            for (int j = 2 * i; j < 32 * nbE; j += 512) {
                const uint32_t u = *(const uint32_t *) (w + 2 * j);
                p += __uint_as_float(u << 16) * xf[j] + __uint_as_float(u & 0xFFFF0000u) * xf[j + 1];
            }
        } else if (i < nbE) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = g9_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xq[i].qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xq[i].ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if ((t & 63) == 0) red[wv] = p;
        __syncthreads();
        if (t == 0 || t == 256) {
            float s = 0.0f;
            for (int w = t / 64; w < t / 64 + 4; ++w) s += red[w];
            if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[0] = sp * sa[h]; }
            else gb[1] = 1.0f / (1.0f + expf(-s));
        }
    }
    // 2. conv + silu
    if (t < 3 * SV) {
        const int part = t / SV, j = t % SV;
        const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
        float win[8];
        for (int i = 0; i < KC - 1; ++i) win[i] = sin[ch * (KC - 1) + i];
        win[KC - 1] = qkv[ch];
        float s = 0.0f;
        for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
        const float o = s / (1.0f + expf(-s));
        if (part == 0) sq[j] = o; else if (part == 1) sk[j] = o; else sv[j] = o;
        if (part == 2 || h < Hk)
            for (int i = 0; i < KC - 1; ++i) sout[ch * (KC - 1) + i] = win[i + 1];
    }
    __syncthreads();
    // 3. l2norm q (waves 0-1), k (waves 2-3)
    {
        float v = 0.0f;
        if (t < 2 * SV) v = t < SV ? sq[t] : sk[t - SV];
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[wv] = s;
        __syncthreads();
        float r = 0.0f;
        if (t < 2 * SV) {
            const int b0 = t < SV ? 0 : SV / 64;
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[b0 + i];
            const float sc = rsqrtf(ss / SV + eps / SV);
            r = (v * sc) * (1.0f / sqrtf((float) SV));
        }
        __syncthreads();
        if (t < SV) sq[t] = r; else if (t < 2 * SV) sk[t - SV] = r;
    }
    __syncthreads();
    // 4. the step: 16 lanes a column, 32 columns a pass
    {
        constexpr int LPC = 16, RPL = SV / LPC;
        const float eg = expf(gb[0]), be = gb[1];
        const int lc = t % LPC;
#pragma unroll
        for (int c0 = 0; c0 < SV; c0 += 512 / LPC) {
            const int col = c0 + t / LPC;
            float * row = S + ((int64_t) h * SV + col) * SV;
            float m[RPL];
            float kv = 0.0f;
            if constexpr (PF) {
#pragma unroll
                for (int r = 0; r < RPL; ++r) m[r] = mm[c0 / (512 / LPC)][r];
            } else {
#pragma unroll
                for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
            }
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * sk[r * LPC + lc];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (sv[col] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + sk[r * LPC + lc] * delta; at += m[r] * sq[r * LPC + lc]; }
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) so[col] = at * scale;
#pragma unroll
            for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
        }
    }
    __syncthreads();
    // 5. gated rms norm + q8_1
    {
        const float v = t < SV ? so[t] : 0.0f;
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[wv] = s;
        __syncthreads();
        if (t < SV) {
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[i];
            const float sc = rsqrtf(ss / SV + eps);
            const float zz = z[h * SV + t];
            const float yi = (sc * v * nw[t]) * gdn_gate(zz);
            const int i = h * SV + t;
            y[i] = yi;
            const float amax = g9_max32(fabsf(yi));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
            const int sum = g9_sum32(q);
            block_q8_1 * bq = yq + i / 32;
            bq->qs[i % 32] = q;
            if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
        }
    }
}

template <int SV, int BF, bool PF = true>
__global__ void __launch_bounds__(512) k_gdn_head(const block_q8_1 * __restrict__ xq, const float * __restrict__ xf, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, const float * __restrict__ sin, float * __restrict__ sout, const float * __restrict__ cw,
        int KC, int key_dim, float * __restrict__ S, const float * __restrict__ z, const float * __restrict__ nw,
        float * __restrict__ y, block_q8_1 * __restrict__ yq, int Hk, float eps, float scale, QInt<&Q4Step::conv> par = 0, int64_t half = 0) {
    // half > 0 (a decode graph): sin and sout are the conv state's first half, par (0 / 1) the half that holds the window
    { const int p = par.get(); sin += p * half; sout += (p ^ 1) * half; }
    gdn_head_body<SV, BF, PF>(blockIdx.x, xq, xf, wa, wb, nbE, rowb, dt, sa, qkv, sin, sout, cw, KC, key_dim, S, z, nw, y, yq, Hk, eps, scale);
}

// k_gdn_head for B sequences at once (qwen4 decode_batch, ruby): grid (H, B); block (h, b) is k_gdn_head's block h on
// column b: its rows of xq / xf / qkv / z / y / yq, and its sequence's conv window (sin -> sout) and state S from the table
struct GdnBCol { const float * sin; float * sout; float * S; };
struct GdnBTab { GdnBCol c[8]; };
template <int SV, int BF, bool PF = true>
__global__ void __launch_bounds__(512) k_gdn_head_b(GdnBTab tab, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf,
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt,
        const float * __restrict__ sa, const float * __restrict__ qkv, int64_t qs, const float * __restrict__ cw, int KC, int key_dim,
        const float * __restrict__ z, int64_t zs, const float * __restrict__ nw, float * __restrict__ y, int64_t ys, block_q8_1 * __restrict__ yq,
        int Hk, float eps, float scale, int64_t half = 0) {
    const int b = blockIdx.y;
    const float * sin = tab.c[b].sin;
    float * sout = tab.c[b].sout;
    if (half > 0) {
        const int p = dint_base(g_q4_bstep.conv[b]);
        sin += p * half;
        sout += (p ^ 1) * half;
    }
    gdn_head_body<SV, BF, PF>(blockIdx.x, xq + (int64_t) b * nbE, xf + (int64_t) b * 32 * nbE, wa, wb, nbE, rowb, dt, sa, qkv + b * qs,
        sin, sout, cw, KC, key_dim, tab.c[b].S, z + b * zs, nw, y + b * ys, yq + b * (ys / 32), Hk, eps, scale);
}

// k_gdn_head over nt (1..NMAX) tokens for forward_n (ruby): per token the same math in the same order; the state is
// held in registers across the tokens and NOT written (k_gdn_commit advances it by the accepted count), the conv
// window likewise. Saves each token's normalised k (blocks h < Hk), v and (g, beta) for the commit.
//   qkv [nt][conv_dim], z / y / yq [nt][H SV], ks [nt][Hk][SV], vs [nt][H][SV], gs [nt][H][2]
// PF (prefill, ruby): nothing is saved; at the end the state is written back to S and the conv window to sout.
template <int SV, int BF, bool PF = false>
__global__ void __launch_bounds__(512) k_gdn_head_n(int nt, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf,
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt,
        const float * __restrict__ sa, const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin,
        const float * __restrict__ cw, int KC, int key_dim, float * __restrict__ S, const float * __restrict__ z,
        const float * __restrict__ nw, float * __restrict__ y, block_q8_1 * __restrict__ yq, float * __restrict__ ks,
        float * __restrict__ vs, float * __restrict__ gs, int Hk, int H, float eps, float scale, float * __restrict__ sout = nullptr,
        int64_t qst = 0, int64_t zst = 0, QInt<&Q4Step::conv> par = 0, int64_t half = 0) {   // half > 0: k_gdn_head's
    __shared__ float sq[SV], sk[SV], sv[SV], so[SV], red[16], gb[2];
    sin += par.get() * half;
    if (qst == 0) qst = conv_dim;   // floats between the tokens' qkv rows (forward_n's merged qkv + z rows: C + inner)
    if (zst == 0) zst = (int64_t) H * SV;
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, wv = t / 64, lc = t % LPC;
    float m[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[pp][r] = row[r * LPC + lc];
    }
    const int part = t / SV, j = t % SV;
    const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
    float st[8];
    if (t < 3 * SV) for (int i = 0; i < KC - 1; ++i) st[i] = sin[ch * (KC - 1) + i];
    const int HS = H * SV;
    for (int tk = 0; tk < nt; ++tk) {
        // 1. alpha / beta
        {
            const int i = t & 255;
            float p = 0.0f;
            if constexpr (BF == 2) {
                const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
                const float * x = xf + (int64_t) tk * 32 * nbE;
                for (int jj = 2 * i; jj < 32 * nbE; jj += 512) { const float2 u = *(const float2 *) (w + jj); p += u.x * x[jj] + u.y * x[jj + 1]; }
            } else if constexpr (BF) {
                const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
                const float * x = xf + (int64_t) tk * 32 * nbE;
                for (int jj = 2 * i; jj < 32 * nbE; jj += 512) {
                    const uint32_t u = *(const uint32_t *) (w + 2 * jj);
                    p += __uint_as_float(u << 16) * x[jj] + __uint_as_float(u & 0xFFFF0000u) * x[jj + 1];
                }
            } else if (i < nbE) {
                const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
                const block_q8_1 & xb = xq[(int64_t) tk * nbE + i];
                __half_raw hr; hr.x = *(const uint16_t *) w;
                const float d8_0 = __half2float(__half(hr));
                int sumi = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sumi = g9_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
                p = d8_0 * __low2float(xb.ds) * (float) sumi;
            }
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
            if ((t & 63) == 0) red[wv] = p;
            __syncthreads();
            if (t == 0 || t == 256) {
                float s = 0.0f;
                for (int w = t / 64; w < t / 64 + 4; ++w) s += red[w];
                if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[0] = sp * sa[h]; }
                else gb[1] = 1.0f / (1.0f + expf(-s));
            }
        }
        // 2. conv + silu (window in registers)
        if (t < 3 * SV) {
            float win[8];
            for (int i = 0; i < KC - 1; ++i) win[i] = st[i];
            win[KC - 1] = qkv[(int64_t) tk * qst + ch];
            float s = 0.0f;
            for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
            const float o = s / (1.0f + expf(-s));
            if (part == 0) sq[j] = o; else if (part == 1) sk[j] = o; else sv[j] = o;
            for (int i = 0; i < KC - 1; ++i) st[i] = win[i + 1];
        }
        __syncthreads();
        // 3. l2norm q, k
        {
            float v = 0.0f;
            if (t < 2 * SV) v = t < SV ? sq[t] : sk[t - SV];
            float s = v * v;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
            if ((t & 63) == 0) red[wv] = s;
            __syncthreads();
            float r = 0.0f;
            if (t < 2 * SV) {
                const int b0 = t < SV ? 0 : SV / 64;
                float ss = 0.0f;
                for (int i = 0; i < SV / 64; ++i) ss += red[b0 + i];
                const float sc = rsqrtf(ss / SV + eps / SV);
                r = (v * sc) * (1.0f / sqrtf((float) SV));
            }
            __syncthreads();
            if (t < SV) sq[t] = r; else if (t < 2 * SV) sk[t - SV] = r;
        }
        __syncthreads();
        if (!PF) {
            if (t < SV) {
                if (h < Hk) ks[((int64_t) tk * Hk + hk) * SV + t] = sk[t];
                vs[(int64_t) tk * HS + h * SV + t] = sv[t];
            }
            if (t == 0) { gs[((int64_t) tk * H + h) * 2] = gb[0]; gs[((int64_t) tk * H + h) * 2 + 1] = gb[1]; }
        }
        // 4. the step on the registers
        {
            const float eg = expf(gb[0]), be = gb[1];
#pragma unroll
            for (int pp = 0; pp < NP; ++pp) {
                const int col = pp * CPP + t / LPC;
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) kv += m[pp][r] * sk[r * LPC + lc];
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
                const float delta = (sv[col] - eg * kv) * be;
                float at = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) { m[pp][r] = eg * m[pp][r] + sk[r * LPC + lc] * delta; at += m[pp][r] * sq[r * LPC + lc]; }
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
                if (lc == 0) so[col] = at * scale;
            }
        }
        __syncthreads();
        // 5. gated rms norm + q8_1
        {
            const float v = t < SV ? so[t] : 0.0f;
            float s = v * v;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
            if ((t & 63) == 0) red[wv] = s;
            __syncthreads();
            if (t < SV) {
                float ss = 0.0f;
                for (int i = 0; i < SV / 64; ++i) ss += red[i];
                const float sc = rsqrtf(ss / SV + eps);
                const int i = tk * HS + h * SV + t;
                const float zz = z[(int64_t) tk * zst + h * SV + t];
                const float yi = (sc * v * nw[t]) * gdn_gate(zz);
                y[i] = yi;
                float amax = fabsf(yi);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
                const float d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
                int sum = q;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
                block_q8_1 * bq = yq + i / 32;
                bq->qs[i % 32] = q;
                if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
            }
        }
        __syncthreads();
    }
    if (PF) {
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
            for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[pp][r];
        }
        if (t < 3 * SV && (part == 2 || h < Hk)) for (int i = 0; i < KC - 1; ++i) sout[ch * (KC - 1) + i] = st[i];
    }
}

// k_gdn_head_n with the token-independent steps batched (ruby): steps 1-3 (alpha / beta, conv + silu, l2 norm) for
// all nt tokens at once, then step 4 (the recurrence on the registers) token after token with no barrier between
// tokens, then step 5 (gated rms norm + q8_1) for all tokens. Per token every value is computed by the same lanes in
// the same order as k_gdn_head_n (and so k_gdn_head): only the barriers between tokens are gone (about 7 a launch
// instead of 8 a token). Saves ks / vs / gs for k_gdn_commit like k_gdn_head_n; never writes S.
template <int SV, int BF, int NT>
__global__ void __launch_bounds__(512) k_gdn_head_nb(int nt, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf,
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt,
        const float * __restrict__ sa, const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin,
        const float * __restrict__ cw, int KC, int key_dim, const float * __restrict__ S, const float * __restrict__ z,
        const float * __restrict__ nw, float * __restrict__ y, block_q8_1 * __restrict__ yq, float * __restrict__ ks,
        float * __restrict__ vs, float * __restrict__ gs, int Hk, int H, float eps, float scale, int64_t qst, int64_t zst) {
    __shared__ float sq[NT][SV], sk[NT][SV], sv[NT][SV], so[NT][SV], red[NT][16], gb[NT][2];
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, wv = t / 64, lc = t % LPC;
    float m[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[pp][r] = row[r * LPC + lc];
    }
    const int part = t / SV, j = t % SV;
    const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
    const int HS = H * SV;
    // 1. alpha / beta, every token
    for (int tk = 0; tk < nt; ++tk) {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            const float * x = xf + (int64_t) tk * 32 * nbE;
            for (int jj = 2 * i; jj < 32 * nbE; jj += 512) { const float2 u = *(const float2 *) (w + jj); p += u.x * x[jj] + u.y * x[jj + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            const float * x = xf + (int64_t) tk * 32 * nbE;
            for (int jj = 2 * i; jj < 32 * nbE; jj += 512) {
                const uint32_t u = *(const uint32_t *) (w + 2 * jj);
                p += __uint_as_float(u << 16) * x[jj] + __uint_as_float(u & 0xFFFF0000u) * x[jj + 1];
            }
        } else if (i < nbE) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            const block_q8_1 & xb = xq[(int64_t) tk * nbE + i];
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = g9_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xb.ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if ((t & 63) == 0) red[tk][wv] = p;
    }
    // 2. conv + silu, every token (the window in registers, token after token)
    if (t < 3 * SV) {
        float st[8];
        for (int i = 0; i < KC - 1; ++i) st[i] = sin[ch * (KC - 1) + i];
        for (int tk = 0; tk < nt; ++tk) {
            float win[8];
            for (int i = 0; i < KC - 1; ++i) win[i] = st[i];
            win[KC - 1] = qkv[(int64_t) tk * qst + ch];
            float s = 0.0f;
            for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
            const float o = s / (1.0f + expf(-s));
            if (part == 0) sq[tk][j] = o; else if (part == 1) sk[tk][j] = o; else sv[tk][j] = o;
            for (int i = 0; i < KC - 1; ++i) st[i] = win[i + 1];
        }
    }
    __syncthreads();
    if (t == 0 || t == 256)
        for (int tk = 0; tk < nt; ++tk) {
            float s = 0.0f;
            for (int w = t / 64; w < t / 64 + 4; ++w) s += red[tk][w];
            if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[tk][0] = sp * sa[h]; }
            else gb[tk][1] = 1.0f / (1.0f + expf(-s));
        }
    __syncthreads();
    // 3. l2norm q, k, every token
    float vv[NT];
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        if (tk >= nt) break;
        float v = 0.0f;
        if (t < 2 * SV) v = t < SV ? sq[tk][t] : sk[tk][t - SV];
        vv[tk] = v;
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[tk][wv] = s;
    }
    __syncthreads();
    if (t < 2 * SV) {
        const int b0 = t < SV ? 0 : SV / 64;
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            if (tk >= nt) break;
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[tk][b0 + i];
            const float sc = rsqrtf(ss / SV + eps / SV);
            const float r = (vv[tk] * sc) * (1.0f / sqrtf((float) SV));
            if (t < SV) sq[tk][t] = r; else sk[tk][t - SV] = r;
        }
    }
    __syncthreads();
    if (t < SV)
        for (int tk = 0; tk < nt; ++tk) {
            if (h < Hk) ks[((int64_t) tk * Hk + hk) * SV + t] = sk[tk][t];
            vs[(int64_t) tk * HS + h * SV + t] = sv[tk][t];
        }
    if (t == 0) for (int tk = 0; tk < nt; ++tk) { gs[((int64_t) tk * H + h) * 2] = gb[tk][0]; gs[((int64_t) tk * H + h) * 2 + 1] = gb[tk][1]; }
    // 4. the steps on the registers, token after token
    for (int tk = 0; tk < nt; ++tk) {
        const float eg = expf(gb[tk][0]), be = gb[tk][1];
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int col = pp * CPP + t / LPC;
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[pp][r] * sk[tk][r * LPC + lc];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (sv[tk][col] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[pp][r] = eg * m[pp][r] + sk[tk][r * LPC + lc] * delta; at += m[pp][r] * sq[tk][r * LPC + lc]; }
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) so[tk][col] = at * scale;
        }
    }
    __syncthreads();
    // 5. gated rms norm + q8_1, every token
    float v5[NT];
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        if (tk >= nt) break;
        const float v = t < SV ? so[tk][t] : 0.0f;
        v5[tk] = v;
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[tk][wv] = s;
    }
    __syncthreads();
    if (t < SV) {
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            if (tk >= nt) break;
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[tk][i];
            const float sc = rsqrtf(ss / SV + eps);
            const int i = tk * HS + h * SV + t;
            const float zz = z[(int64_t) tk * zst + h * SV + t];
            const float yi = (sc * v5[tk] * nw[t]) * gdn_gate(zz);
            y[i] = yi;
            float amax = fabsf(yi);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
            int sum = q;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            block_q8_1 * bq = yq + i / 32;
            bq->qs[i % 32] = q;
            if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
        }
    }
}

// ---- GDN prefill, split (ruby) ----
//   qs / ks [nt][Hk][SV] (normalised q, k), vs [nt][H][SV], gs [nt][H][2] (g, beta), so [nt][H][SV] (scaled output)
// pre: block (h, tk) runs steps 1-3 of k_gdn_head_n for token tk (the conv window comes from qkv rows tk - KC + 1 ..
// tk, or the stored window before row 0); block (h, nt - 1) also writes the new window to sout.
template <int SV, int BF>
__global__ void __launch_bounds__(512) k_gdn_pf_pre(int nt, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf,
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt,
        const float * __restrict__ sa, const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin,
        const float * __restrict__ cw, int KC, int key_dim, float * __restrict__ qs, float * __restrict__ ks, float * __restrict__ vs,
        float * __restrict__ gs, int Hk, int H, float eps, float * __restrict__ sout, int64_t qst = 0, QInt<&Q4Step::conv> par = 0, int64_t half = 0) {
    // qst: floats between qkv rows (0: conv_dim); sout null: the window is not saved; half > 0: k_gdn_head's
    if (qst == 0) qst = conv_dim;
    sin += par.get() * half;
    __shared__ float sq[SV], sk[SV], red[16];
    const int t = threadIdx.x, h = blockIdx.x, tk = blockIdx.y, hk = h % Hk, wv = t / 64;
    const int part = t / SV, j = t % SV;
    const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
    // 1. alpha / beta
    {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            const float * x = xf + (int64_t) tk * 32 * nbE;
            for (int jj = 2 * i; jj < 32 * nbE; jj += 512) { const float2 u = *(const float2 *) (w + jj); p += u.x * x[jj] + u.y * x[jj + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            const float * x = xf + (int64_t) tk * 32 * nbE;
            for (int jj = 2 * i; jj < 32 * nbE; jj += 512) {
                const uint32_t u = *(const uint32_t *) (w + 2 * jj);
                p += __uint_as_float(u << 16) * x[jj] + __uint_as_float(u & 0xFFFF0000u) * x[jj + 1];
            }
        } else if (i < nbE) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            const block_q8_1 & xb = xq[(int64_t) tk * nbE + i];
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = g9_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xb.ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if ((t & 63) == 0) red[wv] = p;
        __syncthreads();
        if (t == 0 || t == 256) {
            float s = 0.0f;
            for (int w = t / 64; w < t / 64 + 4; ++w) s += red[w];
            float * g = gs + ((int64_t) tk * H + h) * 2;
            if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); g[0] = sp * sa[h]; }
            else g[1] = 1.0f / (1.0f + expf(-s));
        }
        __syncthreads();
    }
    // 2. conv + silu
    const bool mine = t < 3 * SV && (part == 2 || h < Hk);   // q, k channels: the first Hk blocks
    if (t < 3 * SV) {
        float win[8];
        for (int i = 0; i < KC; ++i) {
            const int r = tk - (KC - 1) + i;
            win[i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * qst + ch];
        }
        float s = 0.0f;
        for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
        const float o = s / (1.0f + expf(-s));
        if (part == 0) sq[j] = o; else if (part == 1) sk[j] = o; else vs[((int64_t) tk * H + h) * SV + j] = o;
        if (sout && tk == nt - 1 && mine)
            for (int i = 0; i < KC - 1; ++i) {
                const int r = nt - (KC - 1) + i;
                sout[ch * (KC - 1) + i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * qst + ch];
            }
    }
    __syncthreads();
    // 3. l2norm q, k
    {
        float v = 0.0f;
        if (t < 2 * SV) v = t < SV ? sq[t] : sk[t - SV];
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[wv] = s;
        __syncthreads();
        if (t < 2 * SV && h < Hk) {
            const int b0 = t < SV ? 0 : SV / 64;
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[b0 + i];
            const float sc = rsqrtf(ss / SV + eps / SV);
            const float r = (v * sc) * (1.0f / sqrtf((float) SV));
            (t < SV ? qs : ks)[((int64_t) tk * Hk + hk) * SV + (t % SV)] = r;
        }
    }
}

// pre, a block a token (ruby): k_gdn_pf_pre's steps for every head of token blockIdx.x, Q8_0 alpha / beta (nbE <= 64)
// and SV 128 only. The same sums: one wave a dot (the 64-lane butterfly; the other waves' zero partials dropped) and a
// wave a q / k vector (its two 64-element halves summed as k_gdn_pf_pre's two waves). 32 x nt blocks of 512 threads,
// most of them idle in each step, were ~0.55 ms a layer at nt 512. Dynamic LDS: 2 key_dim floats.
template <int SV>
__global__ void __launch_bounds__(256) k_gdn_pf_pre2(int nt, const block_q8_1 * __restrict__ xq, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin, const float * __restrict__ cw, int KC, int key_dim,
        float * __restrict__ qs, float * __restrict__ ks, float * __restrict__ vs, float * __restrict__ gs, int Hk, int H, float eps,
        float * __restrict__ sout) {
    static_assert(SV == 128, "pre2: two 64-element halves a vector");
    extern __shared__ float sqk[];   // conv + silu of the q and k channels [2 key_dim]
    const int t = threadIdx.x, tk = blockIdx.x, wv = t / 64, ln = t % 64;
    // 1. alpha (d even) / beta (d odd) of head d / 2
    for (int d = wv; d < 2 * H; d += 4) {
        const int h = d / 2;
        float p = 0.0f;
        if (ln < nbE) {
            const uint8_t * w = (d & 1 ? wb : wa) + (int64_t) h * rowb + (int64_t) ln * 34;
            const block_q8_1 & xb = xq[(int64_t) tk * nbE + ln];
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = g9_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xb.ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if (ln == 0) {
            float * g = gs + ((int64_t) tk * H + h) * 2;
            if (!(d & 1)) { const float x = p + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); g[0] = sp * sa[h]; }
            else g[1] = 1.0f / (1.0f + expf(-p));
        }
    }
    // 2. conv + silu, every channel of the token (q, k to LDS, v out); the last token writes the new window
    for (int ch = t; ch < conv_dim; ch += 256) {
        float win[8];
        for (int i = 0; i < KC; ++i) {
            const int r = tk - (KC - 1) + i;
            win[i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * conv_dim + ch];
        }
        float s = 0.0f;
        for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
        const float o = s / (1.0f + expf(-s));
        if (ch < 2 * key_dim) sqk[ch] = o;
        else vs[(int64_t) tk * H * SV + (ch - 2 * key_dim)] = o;
        if (tk == nt - 1)
            for (int i = 0; i < KC - 1; ++i) {
                const int r = nt - (KC - 1) + i;
                sout[ch * (KC - 1) + i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * conv_dim + ch];
            }
    }
    __syncthreads();
    // 3. l2norm: vector u (u < Hk: q of head u, else k of head u - Hk)
    for (int u = wv; u < 2 * Hk; u += 4) {
        const int hk = u < Hk ? u : u - Hk;
        const float * src = sqk + (u < Hk ? 0 : key_dim) + hk * SV;
        const float a = src[ln], c = src[ln + 64];
        float s0 = a * a, s1 = c * c;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) { s0 += __shfl_xor(s0, o, 64); s1 += __shfl_xor(s1, o, 64); }
        float ss = 0.0f;
        ss += s0; ss += s1;
        const float sc = rsqrtf(ss / SV + eps / SV);
        float * dst = (u < Hk ? qs : ks) + ((int64_t) tk * Hk + hk) * SV;
        dst[ln] = (a * sc) * (1.0f / sqrtf((float) SV));
        dst[ln + 64] = (c * sc) * (1.0f / sqrtf((float) SV));
    }
}

// pre3 (ruby): k_gdn_pf_pre2 for TQ consecutive tokens a block (grid (ceil(nt / TQ), 4)), the conv window sliding in
// registers: a channel's KC - 1 + TQ rows are read once (pre2 read KC rows a token for every channel: 71 % memory-unit
// busy). blockIdx.y: 0 alpha / beta, 1 the q / k vectors (a wave a vector: lane ln has channels ln and ln + 64, so the
// l2norm sums are pre2's step 3 as they were), 2 / 3 the two halves of the v channels. Every output is pre2's sum in
// pre2's order (bit-identical). The block holding token nt - 1 writes the new window of its channels.
// AB (G9_GDN_PRE3_AB, opt-in on gfx900 until measured): part 0 stages the block's q8_1 rows in LDS and reads each
// alpha / beta weight row once for TQ tokens, using g9_sdot4 so it compiles on both gfx900 and gfx906.
template <int SV, int TQ, bool AB = false>
__global__ void __launch_bounds__(256) k_gdn_pf_pre3(int nt, const block_q8_1 * __restrict__ xq, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin, const float * __restrict__ cw, int KC, int key_dim,
        float * __restrict__ qs, float * __restrict__ ks, float * __restrict__ vs, float * __restrict__ gs, int Hk, int H, float eps,
        float * __restrict__ sout) {
    const CodePf<344> cpf_(threadIdx.x, blockIdx.x == 0);
    const CodePf<344> cpf1_(threadIdx.x + 256, blockIdx.x == 0);
    static_assert(SV == 128, "pre3: two 64-element halves a vector");
    const int t = threadIdx.x, wv = t / 64, ln = t % 64, tk0 = blockIdx.x * TQ, part = blockIdx.y;
    const int ntq = min(TQ, nt - tk0);
    const bool last = tk0 + ntq == nt;
    // conv + silu of channel ch for the block's tokens: o[j] (token tk0 + j), pre2's sum order (win[i] * cw[i], i < KC)
    auto conv = [&](int ch, float (&o)[TQ]) {
        float win[TQ + 7];
#pragma unroll
        for (int i = 0; i < TQ + 7; ++i) {
            if (i >= KC - 1 + ntq) break;
            const int r = tk0 - (KC - 1) + i;
            win[i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * conv_dim + ch];
        }
        float w8[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) if (i < KC) w8[i] = cw[ch * KC + i];
#pragma unroll
        for (int j = 0; j < TQ; ++j) {
            if (j >= ntq) break;
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i < KC) s += win[j + i] * w8[i];
            o[j] = s / (1.0f + expf(-s));
        }
        if (last)
            for (int i = 0; i < KC - 1; ++i) {
                const int r = nt - (KC - 1) + i;
                sout[ch * (KC - 1) + i] = r < 0 ? sin[ch * (KC - 1) + KC - 1 + r] : qkv[(int64_t) r * conv_dim + ch];
            }
    };
    if (part == 0) {   // 1. alpha (d even) / beta (d odd) of head d / 2, every token of the block
        if constexpr (AB) {
            __shared__ int xl[AB ? TQ * 64 * 9 : 1];   // the block's q8_1 rows (nbE <= 64 blocks of 9 ints)
            const int * src = (const int *) (xq + (int64_t) tk0 * nbE);
            for (int i = t; i < ntq * nbE * 9; i += 256) xl[i] = src[i];
            __syncthreads();
            for (int d = wv; d < 2 * H; d += 4) {
                const int h = d / 2;
                float p[TQ];
#pragma unroll
                for (int j = 0; j < TQ; ++j) p[j] = 0.0f;
                if (ln < nbE) {
                    const uint8_t * w = (d & 1 ? wb : wa) + (int64_t) h * rowb + (int64_t) ln * 34;
                    __half_raw hr; hr.x = *(const uint16_t *) w;
                    const float d8_0 = __half2float(__half(hr));
                    int wq[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) wq[k] = *(const int *) (w + 2 + 4 * k);
#pragma unroll
                    for (int j = 0; j < TQ; ++j)
                        if (j < ntq) {
                            const block_q8_1 & xb = *(const block_q8_1 *) (xl + (j * nbE + ln) * 9);
                            int sumi = 0;
#pragma unroll
                            for (int k = 0; k < 8; ++k) sumi = g9_sdot4(wq[k], *(const int *) (xb.qs + 4 * k), sumi, false);
                            p[j] = d8_0 * __low2float(xb.ds) * (float) sumi;
                        }
                }
#pragma unroll
                for (int o = 32; o > 0; o >>= 1)
#pragma unroll
                    for (int j = 0; j < TQ; ++j) p[j] += __shfl_xor(p[j], o, 64);
                if (ln < TQ && ln < ntq) {   // lane j writes token j's value
                    float pj = p[0];
#pragma unroll
                    for (int j = 1; j < TQ; ++j) if (ln == j) pj = p[j];
                    float * g = gs + ((int64_t) (tk0 + ln) * H + h) * 2;
                    if (!(d & 1)) { const float x = pj + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); g[0] = sp * sa[h]; }
                    else g[1] = 1.0f / (1.0f + expf(-pj));
                }
            }
        } else for (int j = 0; j < ntq; ++j) {
            const int tk = tk0 + j;
            for (int d = wv; d < 2 * H; d += 4) {
                const int h = d / 2;
                float p = 0.0f;
                if (ln < nbE) {
                    const uint8_t * w = (d & 1 ? wb : wa) + (int64_t) h * rowb + (int64_t) ln * 34;
                    const block_q8_1 & xb = xq[(int64_t) tk * nbE + ln];
                    __half_raw hr; hr.x = *(const uint16_t *) w;
                    const float d8_0 = __half2float(__half(hr));
                    int sumi = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) sumi = g9_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
                    p = d8_0 * __low2float(xb.ds) * (float) sumi;
                }
#pragma unroll
                for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
                if (ln == 0) {
                    float * g = gs + ((int64_t) tk * H + h) * 2;
                    if (!(d & 1)) { const float x = p + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); g[0] = sp * sa[h]; }
                    else g[1] = 1.0f / (1.0f + expf(-p));
                }
            }
        }
    } else if (part == 1) {   // 2 + 3. q / k: conv + silu, then the l2norm (vector u < Hk: q of head u, else k of head u - Hk)
        for (int u = wv; u < 2 * Hk; u += 4) {
            const int hk = u < Hk ? u : u - Hk, c0 = (u < Hk ? 0 : key_dim) + hk * SV + ln;
            float oa[TQ], oc[TQ];
            conv(c0, oa);
            conv(c0 + 64, oc);
#pragma unroll
            for (int j = 0; j < TQ; ++j) {
                if (j >= ntq) break;
                const float a = oa[j], c = oc[j];
                float s0 = a * a, s1 = c * c;
#pragma unroll
                for (int o = 32; o > 0; o >>= 1) { s0 += __shfl_xor(s0, o, 64); s1 += __shfl_xor(s1, o, 64); }
                float ss = 0.0f;
                ss += s0; ss += s1;
                const float sc = rsqrtf(ss / SV + eps / SV);
                float * dst = (u < Hk ? qs : ks) + ((int64_t) (tk0 + j) * Hk + hk) * SV;
                dst[ln] = (a * sc) * (1.0f / sqrtf((float) SV));
                dst[ln + 64] = (c * sc) * (1.0f / sqrtf((float) SV));
            }
        }
    } else {   // 2. v channels, half part - 2 of them
        const int nv = conv_dim - 2 * key_dim, v0 = (part - 2) * (nv / 2), v1 = part == 2 ? nv / 2 : nv;
        for (int cv = v0 + t; cv < v1; cv += 256) {
            float o[TQ];
            conv(2 * key_dim + cv, o);
#pragma unroll
            for (int j = 0; j < TQ; ++j) if (j < ntq) vs[(int64_t) (tk0 + j) * H * SV + cv] = o[j];
        }
    }
}

// scan: the recurrence of k_gdn_head_n step 4 (same lanes, same order), the state in registers; reads S, writes it back
template <int SV>
__global__ void __launch_bounds__(512) k_gdn_pf_scan(int nt, float * __restrict__ S, const float * __restrict__ qs,
        const float * __restrict__ ks, const float * __restrict__ vs, const float * __restrict__ gs, float * __restrict__ so,
        int Hk, int H, float scale) {
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC;
    float m[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[pp][r] = row[r * LPC + lc];
    }
    float k[RPL], q[RPL], v[NP], g0, g1;
    auto load = [&](int tk, float * kk, float * qq, float * vv, float & a0, float & a1) {
        const float * kr = ks + ((int64_t) tk * Hk + hk) * SV, * qr = qs + ((int64_t) tk * Hk + hk) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) { kk[r] = kr[r * LPC + lc]; qq[r] = qr[r * LPC + lc]; }
        const float * vr = vs + ((int64_t) tk * H + h) * SV;
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) vv[pp] = vr[pp * CPP + t / LPC];
        a0 = gs[((int64_t) tk * H + h) * 2]; a1 = gs[((int64_t) tk * H + h) * 2 + 1];
    };
    load(0, k, q, v, g0, g1);
    for (int tk = 0; tk < nt; ++tk) {
        float k2[RPL], q2[RPL], v2[NP], n0 = 0.0f, n1 = 0.0f;
        if (tk + 1 < nt) load(tk + 1, k2, q2, v2, n0, n1);
        const float eg = expf(g0), be = g1;
        float * orow = so + ((int64_t) tk * H + h) * SV;
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int col = pp * CPP + t / LPC;
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[pp][r] * k[r];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (v[pp] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[pp][r] = eg * m[pp][r] + k[r] * delta; at += m[pp][r] * q[r]; }
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) orow[col] = at * scale;
        }
        if (tk + 1 < nt) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) { k[r] = k2[r]; q[r] = q2[r]; }
#pragma unroll
            for (int pp = 0; pp < NP; ++pp) v[pp] = v2[pp];
            g0 = n0; g1 = n1;
        }
    }
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[pp][r];
    }
}

// sum over a 16-lane DPP row with the xor 8, 4, 2, 1 butterfly's pairs and order (bit-identical to __shfl_xor, which
// is a ds_bpermute through LDS a step): row_ror 8 is xor 8; on 8-periodic values row_ror 4 is xor 4, and so on
static __device__ __forceinline__ float row16_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x122, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x121, 0xF, 0xF, false));
    return v;
}

// scan, split by value columns (ruby): a value column's recurrence only reads its own state row, so block (h, y) runs
// columns y * TB / 16 .. + TB / 16 of head h with k_gdn_pf_scan's lanes and sum order. k, q, v, g come in chunks of TC
// tokens through LDS, the next chunk loaded into registers while this one runs (the one-step register prefetch left
// a global load's latency in every step of the serial loop)
// Verify (G9_R13_GDN, upstream e62ad1c): nt <= TC, so one chunk and no loop over chunks, 32-bit indices, no state write; the same sums
template <int SV, int TB, int TC, bool DPP, bool Verify = false>   // DPP: row16_sum for the two 16-lane sums
__global__ void __launch_bounds__(TB) k_gdn_pf_scan_c(int nt, float * __restrict__ S, const float * __restrict__ qs,
        const float * __restrict__ ks, const float * __restrict__ vs, const float * __restrict__ gs, float * __restrict__ so,
        int Hk, int H, float scale, bool save = true) {   // save false: S stays (a draft check; k_gdn_commit advances it)
    const CodePf<Verify ? 28 : 40> cpf_(threadIdx.x, blockIdx.y < 2);   // Verify is 1.9 KB of code: no line past its end
    using Idx = std::conditional_t<Verify, int, int64_t>;
    constexpr int LPC = 16, RPL = SV / LPC, CPP = TB / LPC, NKQ = TC * SV / TB;
    static_assert(TC * SV % TB == 0 && TC * CPP <= TB && 2 * TC <= TB && LPC == 16, "scan_c staging");
    __shared__ float lk[TC][SV], lq[TC][SV], lv[TC][CPP], lg[TC][2];
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC, cb = blockIdx.y * CPP, col = cb + t / LPC;
    float m[RPL];
    {
        const float * row = S + ((Idx) h * SV + col) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
    }
    float rk[NKQ], rq[NKQ], rv = 0.0f, rg = 0.0f;
    auto fetch = [&](int c0) {
#pragma unroll
        for (int u = 0; u < NKQ; ++u) {
            const int i = t + TB * u, tk = c0 + i / SV;
            const Idx o = ((Idx) tk * Hk + hk) * SV + i % SV;
            rk[u] = tk < nt ? ks[o] : 0.0f;
            rq[u] = tk < nt ? qs[o] : 0.0f;
        }
        if (t < TC * CPP) { const int tk = c0 + t / CPP; rv = tk < nt ? vs[((Idx) tk * H + h) * SV + cb + t % CPP] : 0.0f; }
        if (t < 2 * TC) { const int tk = c0 + t / 2; rg = tk < nt ? gs[((Idx) tk * H + h) * 2 + t % 2] : 0.0f; }
    };
    fetch(0);
    for (int c0 = 0; c0 < (Verify ? TC : nt); c0 += TC) {
        if constexpr (!Verify) __syncthreads();   // the previous chunk's LDS reads are done
#pragma unroll
        for (int u = 0; u < NKQ; ++u) { const int i = t + TB * u; lk[i / SV][i % SV] = rk[u]; lq[i / SV][i % SV] = rq[u]; }
        if (t < TC * CPP) lv[t / CPP][t % CPP] = rv;
        if (t < 2 * TC) lg[t / 2][t % 2] = rg;
        __syncthreads();
        if (!Verify && c0 + TC < nt) fetch(c0 + TC);
        const int n = Verify ? nt : min(TC, nt - c0);
        for (int tt = 0; tt < n; ++tt) {
            float k[RPL], q[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) { k[r] = lk[tt][r * LPC + lc]; q[r] = lq[tt][r * LPC + lc]; }
            const float v = lv[tt][t / LPC], eg = expf(lg[tt][0]), be = lg[tt][1];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * k[r];
            kv = DPP ? row16_sum(kv) : kv;
            if (!DPP)
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (v - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + k[r] * delta; at += m[r] * q[r]; }
            at = DPP ? row16_sum(at) : at;
            if (!DPP)
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) so[((Idx) (c0 + tt) * H + h) * SV + col] = at * scale;
        }
    }
    if (Verify || !save) return;
    float * row = S + ((int64_t) h * SV + col) * SV;
#pragma unroll
    for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
}

// G9_GDN_SCAN2 (opt-in on gfx900 until measured): k_gdn_pf_scan_c<128, 256, 8, true> in fewer instructions (same bits).
static __device__ __forceinline__ float row16_sum_f(float v) {
    v = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x128, 0xF, 0xF, true));
    v = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x124, 0xF, 0xF, true));
    v = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x122, 0xF, 0xF, true));
    v = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x121, 0xF, 0xF, true));
    return v;
}
template <int SV, int TB, int TC>
__global__ void __launch_bounds__(TB) k_gdn_pf_scan_c2(int nt, float * __restrict__ S, const float * __restrict__ qs,
        const float * __restrict__ ks, const float * __restrict__ vs, const float * __restrict__ gs, float * __restrict__ so,
        int Hk, int H, float scale) {
    constexpr int LPC = 16, RPL = SV / LPC, CPP = TB / LPC, NKQ = TC * SV / TB;
    static_assert(TC * SV % TB == 0 && TC * CPP <= TB && 2 * TC <= TB && RPL == 8, "scan_c2 staging");
    __shared__ __attribute__((aligned(16))) float lk[TC][SV], lq[TC][SV];
    __shared__ float lv[TC][CPP], lg[TC][2];
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC, cb = blockIdx.y * CPP, col = cb + t / LPC;
    float m[RPL];
    {
        const float * row = S + ((int64_t) h * SV + col) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
    }
    float rk[NKQ], rq[NKQ], rv = 0.0f, rg = 0.0f;
    auto fetch = [&](int c0) {
#pragma unroll
        for (int u = 0; u < NKQ; ++u) {
            const int i = t + TB * u, tk = c0 + i / SV;
            const int64_t o = ((int64_t) tk * Hk + hk) * SV + i % SV;
            rk[u] = tk < nt ? ks[o] : 0.0f;
            rq[u] = tk < nt ? qs[o] : 0.0f;
        }
        if (t < TC * CPP) { const int tk = c0 + t / CPP; rv = tk < nt ? vs[((int64_t) tk * H + h) * SV + cb + t % CPP] : 0.0f; }
        if (t < 2 * TC) { const int tk = c0 + t / 2; rg = tk < nt ? gs[((int64_t) tk * H + h) * 2 + t % 2] : 0.0f; }
    };
    fetch(0);
    float * sop = so + (int64_t) h * SV + col;
    const int64_t sostep = (int64_t) H * SV;
    for (int c0 = 0; c0 < nt; c0 += TC) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NKQ; ++u) {
            const int i = t + TB * u, e = i % SV, p = (e % LPC) * RPL + e / LPC;
            lk[i / SV][p] = rk[u]; lq[i / SV][p] = rq[u];
        }
        if (t < TC * CPP) lv[t / CPP][t % CPP] = rv;
        if (t < 2 * TC) lg[t / 2][t % 2] = t % 2 ? rg : expf(rg);
        __syncthreads();
        if (c0 + TC < nt) fetch(c0 + TC);
        auto step = [&](const int tt) {
            float k[RPL], q[RPL];
            const float4 k0 = *(const float4 *) &lk[tt][lc * RPL], k1 = *(const float4 *) &lk[tt][lc * RPL + 4];
            const float4 q0 = *(const float4 *) &lq[tt][lc * RPL], q1 = *(const float4 *) &lq[tt][lc * RPL + 4];
            k[0] = k0.x; k[1] = k0.y; k[2] = k0.z; k[3] = k0.w; k[4] = k1.x; k[5] = k1.y; k[6] = k1.z; k[7] = k1.w;
            q[0] = q0.x; q[1] = q0.y; q[2] = q0.z; q[3] = q0.w; q[4] = q1.x; q[5] = q1.y; q[6] = q1.z; q[7] = q1.w;
            const float v = lv[tt][t / LPC], eg = lg[tt][0], be = lg[tt][1];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * k[r];
            kv = row16_sum_f(kv);
            const float delta = (v - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + k[r] * delta; at += m[r] * q[r]; }
            at = row16_sum_f(at);
            if (lc == 0) sop[(int64_t) (c0 + tt) * sostep] = at * scale;
        };
        const int n = min(TC, nt - c0);
        if (n == TC) {
#pragma unroll
            for (int tt = 0; tt < TC; ++tt) step(tt);
        } else
            for (int tt = 0; tt < n; ++tt) step(tt);
    }
    float * row = S + ((int64_t) h * SV + col) * SV;
#pragma unroll
    for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
}

// post: step 5 of k_gdn_head_n (gated rms norm + q8_1) for block (h, tk); SV threads
template <int SV>
__global__ void __launch_bounds__(SV) k_gdn_pf_post(const float * __restrict__ so, const float * __restrict__ z,
        const float * __restrict__ nw, float * __restrict__ y, block_q8_1 * __restrict__ yq, int H, float eps, int64_t zst = 0,   // zst: floats between z rows (0: H SV)
        float * __restrict__ yf = nullptr, int lpb = 0) {   // yf: the q8_1 values unpacked too, for ssm_out's mv9 launch (Mv9Buf::yf, lpb lines a block; null: not wanted)
    const CodePf<18> cpf_(threadIdx.x, blockIdx.y == 0);
    __shared__ float red[SV / 64];
    const int t = threadIdx.x, h = blockIdx.x, tk = blockIdx.y, HS = H * SV;
    const int i = tk * HS + h * SV + t;
    const float v = so[i];
    float s = v * v;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if ((t & 63) == 0) red[t / 64] = s;
    __syncthreads();
    float ss = 0.0f;
    for (int k = 0; k < SV / 64; ++k) ss += red[k];
    const float sc = rsqrtf(ss / SV + eps);
    const float zz = z[zst ? tk * zst + h * SV + t : i];
    const float yi = (sc * v * nw[t]) * gdn_gate(zz);
    y[i] = yi;
    float amax = fabsf(yi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * bq = yq + i / 32;
    bq->qs[i % 32] = q;
    const __half2 ds = make_half2(d, d * sum);
    if (i % 32 == 0) bq->ds = ds;
    if (yf) {
        float * o = yf + (size_t) ((h * SV + t) / 32) * lpb * 16;
        o[(lpb & 1 ? 16 : 32) + 32 * tk + t % 32] = (float) (int) q;   // mv9_v0(lpb)
        if (t % 32 == 0) o[tk] = __half2float(ds.x);
    }
}

// commit (ruby): advance every recurrent layer's state by the first a tokens of the last forward_n, recomputing the
// step from the saved k / v / gates with k_gdn_head's math and lane order (so the state equals what a tokens of
// decode() leave); conv state: shift in the saved qkv rows (read half pin, write half pout; one thread a channel).
struct GdnCommitL { float * S; float * conv; const float * qkv; const float * ks; const float * vs; const float * gs; };
template <int SV>
__global__ void __launch_bounds__(512) k_gdn_commit(const GdnCommitL * __restrict__ Ls, int a, int conv_dim, int KC, int key_dim,
                                                    int64_t half, int pin, int pout, int Hk, int H, int64_t qst) {
    const CodePf<70> cpf_(threadIdx.x, blockIdx.y == 0);
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const GdnCommitL Lr = Ls[blockIdx.y];
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC;
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const int col = pp * CPP + t / LPC;
        float * row = Lr.S + ((int64_t) h * SV + col) * SV;
        float m[RPL];
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
        for (int tk = 0; tk < a; ++tk) {
            const float * k = Lr.ks + ((int64_t) tk * Hk + hk) * SV;
            const float eg = expf(Lr.gs[((int64_t) tk * H + h) * 2]), be = Lr.gs[((int64_t) tk * H + h) * 2 + 1];
            float kr[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) kr[r] = k[r * LPC + lc];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * kr[r];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (Lr.vs[(int64_t) tk * H * SV + h * SV + col] - eg * kv) * be;
#pragma unroll
            for (int r = 0; r < RPL; ++r) m[r] = eg * m[r] + kr[r] * delta;
        }
#pragma unroll
        for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
    }
    if (t < 3 * SV) {
        const int part = t / SV, j = t % SV;
        if (part == 2 || h < Hk) {
            const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
            float st[8];
            for (int i = 0; i < KC - 1; ++i) st[i] = Lr.conv[pin * half + ch * (KC - 1) + i];
            for (int tk = 0; tk < a; ++tk) {
                for (int i = 0; i + 1 < KC - 1; ++i) st[i] = st[i + 1];
                st[KC - 2] = Lr.qkv[(int64_t) tk * qst + ch];
            }
            for (int i = 0; i < KC - 1; ++i) Lr.conv[pout * half + ch * (KC - 1) + i] = st[i];
        }
    }
}

// Qwen4 token-tree GDN recurrence (Wave 24 Track A): walks DFS-preorder tree nodes tk = 0..tr.n-1 in registers
// without mutating permanent S or conv_state. On branch switches (reload_slot[tk] >= 0), reloads S + conv_win from
// the transient per-layer fork stack; at fork points (fork_slot[tk] >= 0), snapshots S + conv_win after updating tk.
// Saves per-node (ks, vs, gs) indexed by node tk for k_gdn_commit_tree. Every step's arithmetic matches k_gdn_head bit-for-bit.
template <int SV, int BF, bool DEV_META = false>
__global__ void __launch_bounds__(512) k_gdn_tree(Q4TreeDev tr, const block_q8_1 * __restrict__ xq, const float * __restrict__ xf,
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt,
        const float * __restrict__ sa, const float * __restrict__ qkv, int conv_dim, const float * __restrict__ sin,
        const float * __restrict__ cw, int KC, int key_dim, const float * __restrict__ S, const float * __restrict__ z,
        const float * __restrict__ nw, float * __restrict__ y, block_q8_1 * __restrict__ yq, float * __restrict__ ks,
        float * __restrict__ vs, float * __restrict__ gs, float * __restrict__ fork_s, float * __restrict__ fork_c,
        int Hk, int H, float eps, float scale, int64_t qst = 0, int64_t zst = 0,
        const Q4TreeMetaDev * __restrict__ tm = nullptr, int64_t conv_half_stride = 0) {
    __shared__ float sq[SV], sk[SV], sv[SV], so[SV], red[16], gb[2];
    if (qst == 0) qst = conv_dim;
    if (zst == 0) zst = (int64_t) H * SV;
    if constexpr (DEV_META) sin += (int64_t) tm->conv_half * conv_half_stride;
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, wv = t / 64, lc = t % LPC;
    float m[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[pp][r] = row[r * LPC + lc];
    }
    const int part = t / SV, j = t % SV;
    const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
    float st[8];
    if (t < 3 * SV) for (int i = 0; i < KC - 1; ++i) st[i] = sin[ch * (KC - 1) + i];
    const int HS = H * SV;
    const int nt_n = DEV_META ? tm->tr.n : tr.n;
    for (int tk = 0; tk < nt_n; ++tk) {
        // Branch switch: reload parent's saved S and private conv window (block-uniform, outside hot loops)
        const int rslot = (int) (DEV_META ? tm->tr.reload_slot[tk] : tr.reload_slot[tk]);
        if (rslot >= 0) {
            const float * fs_base = fork_s + ((int64_t) rslot * H + h) * SV * SV;
#pragma unroll
            for (int pp = 0; pp < NP; ++pp) {
                const float * row = fs_base + (int64_t) (pp * CPP + t / LPC) * SV;
#pragma unroll
                for (int r = 0; r < RPL; ++r) m[pp][r] = row[r * LPC + lc];
            }
            if (t < 3 * SV) {
                const float * fc = fork_c + (((int64_t) rslot * H + h) * 3 * SV + t) * (KC - 1);
                for (int i = 0; i < KC - 1; ++i) st[i] = fc[i];
            }
        }
        // 1. alpha / beta
        {
            const int i = t & 255;
            float p = 0.0f;
            if constexpr (BF == 2) {
                const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
                const float * x = xf + (int64_t) tk * 32 * nbE;
                for (int jj = 2 * i; jj < 32 * nbE; jj += 512) { const float2 u = *(const float2 *) (w + jj); p += u.x * x[jj] + u.y * x[jj + 1]; }
            } else if constexpr (BF) {
                const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
                const float * x = xf + (int64_t) tk * 32 * nbE;
                for (int jj = 2 * i; jj < 32 * nbE; jj += 512) {
                    const uint32_t u = *(const uint32_t *) (w + 2 * jj);
                    p += __uint_as_float(u << 16) * x[jj] + __uint_as_float(u & 0xFFFF0000u) * x[jj + 1];
                }
            } else if (i < nbE) {
                const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
                const block_q8_1 & xb = xq[(int64_t) tk * nbE + i];
                __half_raw hr; hr.x = *(const uint16_t *) w;
                const float d8_0 = __half2float(__half(hr));
                int sumi = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sumi = g9_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xb.qs + 4 * k), sumi, false);
                p = d8_0 * __low2float(xb.ds) * (float) sumi;
            }
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
            if ((t & 63) == 0) red[wv] = p;
            __syncthreads();
            if (t == 0 || t == 256) {
                float s = 0.0f;
                for (int w = t / 64; w < t / 64 + 4; ++w) s += red[w];
                if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[0] = sp * sa[h]; }
                else gb[1] = 1.0f / (1.0f + expf(-s));
            }
        }
        // 2. conv + silu (window in registers)
        if (t < 3 * SV) {
            float win[8];
            for (int i = 0; i < KC - 1; ++i) win[i] = st[i];
            win[KC - 1] = qkv[(int64_t) tk * qst + ch];
            float s = 0.0f;
            for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
            const float o = s / (1.0f + expf(-s));
            if (part == 0) sq[j] = o; else if (part == 1) sk[j] = o; else sv[j] = o;
            for (int i = 0; i < KC - 1; ++i) st[i] = win[i + 1];
        }
        __syncthreads();
        // 3. l2norm q, k
        {
            float v = 0.0f;
            if (t < 2 * SV) v = t < SV ? sq[t] : sk[t - SV];
            float s = v * v;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
            if ((t & 63) == 0) red[wv] = s;
            __syncthreads();
            float r = 0.0f;
            if (t < 2 * SV) {
                const int b0 = t < SV ? 0 : SV / 64;
                float ss = 0.0f;
                for (int i = 0; i < SV / 64; ++i) ss += red[b0 + i];
                const float sc = rsqrtf(ss / SV + eps / SV);
                r = (v * sc) * (1.0f / sqrtf((float) SV));
            }
            __syncthreads();
            if (t < SV) sq[t] = r; else if (t < 2 * SV) sk[t - SV] = r;
        }
        __syncthreads();
        if (t < SV) {
            if (h < Hk) ks[((int64_t) tk * Hk + hk) * SV + t] = sk[t];
            vs[(int64_t) tk * HS + h * SV + t] = sv[t];
        }
        if (t == 0) { gs[((int64_t) tk * H + h) * 2] = gb[0]; gs[((int64_t) tk * H + h) * 2 + 1] = gb[1]; }
        // 4. the step on the registers
        {
            const float eg = expf(gb[0]), be = gb[1];
#pragma unroll
            for (int pp = 0; pp < NP; ++pp) {
                const int col = pp * CPP + t / LPC;
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) kv += m[pp][r] * sk[r * LPC + lc];
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
                const float delta = (sv[col] - eg * kv) * be;
                float at = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) { m[pp][r] = eg * m[pp][r] + sk[r * LPC + lc] * delta; at += m[pp][r] * sq[r * LPC + lc]; }
#pragma unroll
                for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
                if (lc == 0) so[col] = at * scale;
            }
        }
        __syncthreads();
        // 5. gated rms norm + q8_1
        {
            const float v = t < SV ? so[t] : 0.0f;
            float s = v * v;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
            if ((t & 63) == 0) red[wv] = s;
            __syncthreads();
            if (t < SV) {
                float ss = 0.0f;
                for (int i = 0; i < SV / 64; ++i) ss += red[i];
                const float sc = rsqrtf(ss / SV + eps);
                const int i = tk * HS + h * SV + t;
                const float zz = z[(int64_t) tk * zst + h * SV + t];
                const float yi = (sc * v * nw[t]) * gdn_gate(zz);
                y[i] = yi;
                float amax = fabsf(yi);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
                const float d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
                int sum = q;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
                block_q8_1 * bq = yq + i / 32;
                bq->qs[i % 32] = q;
                if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
            }
        }
        __syncthreads();
        // Fork point: snapshot post-tk S and private conv window (block-uniform, outside hot loops)
        const int fslot = (int) (DEV_META ? tm->tr.fork_slot[tk] : tr.fork_slot[tk]);
        if (fslot >= 0) {
            float * fs_base = fork_s + ((int64_t) fslot * H + h) * SV * SV;
#pragma unroll
            for (int pp = 0; pp < NP; ++pp) {
                float * row = fs_base + (int64_t) (pp * CPP + t / LPC) * SV;
#pragma unroll
                for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[pp][r];
            }
            if (t < 3 * SV) {
                float * fc = fork_c + (((int64_t) fslot * H + h) * 3 * SV + t) * (KC - 1);
                for (int i = 0; i < KC - 1; ++i) fc[i] = st[i];
            }
        }
    }
}

// Qwen4 token-tree GDN commit: replays saved (qkv, ks, vs, gs) along winning root-to-leaf path path.idx[0..path.n-1]
// to advance permanent S and conv_state bit-identically to sequential decode().
template <int SV>
__global__ void __launch_bounds__(512) k_gdn_commit_tree(const GdnCommitL * __restrict__ Ls, Q4PathDev path, int conv_dim, int KC,
                                                         int key_dim, int64_t half, int pin, int pout, int Hk, int H, int64_t qst) {
    (void) conv_dim;
    constexpr int LPC = 16, RPL = SV / LPC, CPP = 512 / LPC, NP = SV / CPP;
    const GdnCommitL Lr = Ls[blockIdx.y];
    const int t = threadIdx.x, h = blockIdx.x, hk = h % Hk, lc = t % LPC;
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const int col = pp * CPP + t / LPC;
        float * row = Lr.S + ((int64_t) h * SV + col) * SV;
        float m[RPL];
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
        for (int step = 0; step < path.n; ++step) {
            const int tk = (int) path.idx[step];
            const float * k = Lr.ks + ((int64_t) tk * Hk + hk) * SV;
            const float eg = expf(Lr.gs[((int64_t) tk * H + h) * 2]), be = Lr.gs[((int64_t) tk * H + h) * 2 + 1];
            float kr[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) kr[r] = k[r * LPC + lc];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * kr[r];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (Lr.vs[(int64_t) tk * H * SV + h * SV + col] - eg * kv) * be;
#pragma unroll
            for (int r = 0; r < RPL; ++r) m[r] = eg * m[r] + kr[r] * delta;
        }
#pragma unroll
        for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
    }
    if (t < 3 * SV) {
        const int part = t / SV, j = t % SV;
        if (part == 2 || h < Hk) {
            const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
            float st[8];
            for (int i = 0; i < KC - 1; ++i) st[i] = Lr.conv[pin * half + ch * (KC - 1) + i];
            for (int step = 0; step < path.n; ++step) {
                const int tk = (int) path.idx[step];
                for (int i = 0; i + 1 < KC - 1; ++i) st[i] = st[i + 1];
                st[KC - 2] = Lr.qkv[(int64_t) tk * qst + ch];
            }
            for (int i = 0; i < KC - 1; ++i) Lr.conv[pout * half + ch * (KC - 1) + i] = st[i];
        }
    }
}

struct RopeP { float theta_scale; int n_dims; int sec[4]; };

// q: per-head rms norm, imrope; k: per-head rms norm, imrope, -> f16 cache; v -> f16 cache. One block (head_dim) per head.
static __device__ __forceinline__ void attn_prep_body(const float * __restrict__ qg, const float * __restrict__ kin, const float * __restrict__ vin,
                            const float * __restrict__ qn, const float * __restrict__ kn, float * __restrict__ qout, float * __restrict__ gate,
                            uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, int n_head, int n_head_kv, int hd, float eps,
                            RopeP rp, int p0, int p1, int p2, int p3, int q8, const int * __restrict__ pp = nullptr) {
    const int64_t rb = q8 == 2 ? 4 * hd : q8 ? 16 + hd : 2 * hd;   // bytes a (position, kv head) cache row
    extern __shared__ float sh[];   // hd + 8
    const int b = blockIdx.x, t = threadIdx.x;
    {   // token blockIdx.y (forward_n): its rows, cache rows and positions
        const int tk = blockIdx.y;
        qg += (int64_t) tk * 2 * n_head * hd; kin += (int64_t) tk * n_head_kv * hd; vin += (int64_t) tk * n_head_kv * hd;
        qout += (int64_t) tk * n_head * hd; gate += (int64_t) tk * n_head * hd;
        kc += (int64_t) tk * n_head_kv * rb; vc += (int64_t) tk * n_head_kv * rb;
        if (pp) { p0 = pp[4 * tk]; p1 = pp[4 * tk + 1]; p2 = pp[4 * tk + 2]; p3 = pp[4 * tk + 3]; }   // image rows
        else { p0 += tk; p1 += tk; p2 += tk; p3 += tk; }
    }
    const bool isq = b < n_head;
    const int h = isq ? b : b - n_head;
    const float x = isq ? qg[(int64_t) h * 2 * hd + t] : kin[h * hd + t];
    float s = x * x;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (t % 64 == 0) sh[hd + t / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < hd / 64; ++i) s += sh[hd + i];
    const float xn = rsqrtf(s / hd + eps) * x * (isq ? qn[t] : kn[t]);
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;             // pair index; iw / 2
        const int sect = rp.sec[0] + rp.sec[1] + rp.sec[2] + rp.sec[3];
        const int sector = i % sect;
        int p;
        if (sector % 3 == 1 && sector < 3 * rp.sec[1]) p = p1;
        else if (sector % 3 == 2 && sector < 3 * rp.sec[2]) p = p2;
        else if (sector % 3 == 0 && sector < 3 * rp.sec[0]) p = p0;
        else p = p3;
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    if (isq) {
        qout[h * hd + t] = r;
        gate[h * hd + t] = qg[(int64_t) h * 2 * hd + hd + t];
    } else if (q8 == 2) {
        ((float *) (kc + h * rb))[t] = r;
    } else if (!q8) {
        ((__half *) (kc + h * rb))[t] = __float2half(r);
        ((__half *) (vc + h * rb))[t] = __float2half(vin[h * hd + t]);
    } else {   // ggml q8_0 math per 32-dim block (lanes t .. t + 31 of a wave half)
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const float x = w ? vin[h * hd + t] : r;
            uint8_t * row = (w ? vc : kc) + h * rb;
            float amax = fabsf(x);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float d = amax / 127.0f;
            row[16 + t] = (uint8_t) (int8_t) (amax == 0.0f ? 0 : roundf(x / d));
            if ((t & 31) == 0) ((__half *) row)[t >> 5] = __float2half(d);
        }
    }
}

__global__ void k_attn_prep(const float * __restrict__ qg, const float * __restrict__ kin, const float * __restrict__ vin,
                            const float * __restrict__ qn, const float * __restrict__ kn, float * __restrict__ qout, float * __restrict__ gate,
                            uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, int n_head, int n_head_kv, int hd, float eps,
                            RopeP rp, int p0, int p1, int p2, int p3, int q8, const int * __restrict__ pp = nullptr,
                            QInt<&Q4Step::row> row = 0, QInt<&Q4Step::pos> pos = 0) {   // a decode graph: the cache row and the position to add to kc / vc and p0 .. p3
    const CodePf<80> cpf_(threadIdx.x, blockIdx.y == 0);
    {
        const int64_t o = (int64_t) row.get() * n_head_kv * (q8 == 2 ? 4 * hd : q8 ? 16 + hd : 2 * hd);
        const int p = pos.get();
        kc += o; vc += o; p0 += p; p1 += p; p2 += p; p3 += p;
    }
    attn_prep_body(qg, kin, vin, qn, kn, qout, gate, kc, vc, n_head, n_head_kv, hd, eps, rp, p0, p1, p2, p3, q8, pp);
}

// plain decode attention: one block (hd threads) per q head; scores in global scratch [n_head][n_ctx]
__global__ void k_attn_decode(const float * __restrict__ q, const __half * __restrict__ K, const __half * __restrict__ V,
                              const float * __restrict__ gate, float * __restrict__ out, float * __restrict__ scores,
                              int n_kv, int n_head_kv, int hd, int gqa, float scale, int n_ctx) {
    __shared__ float qs[512];
    __shared__ float red[8];
    const int h = blockIdx.x, t = threadIdx.x, kvh = h / gqa, nw = blockDim.x / 64;
    qs[t] = q[h * hd + t];
    __syncthreads();
    float * sc = scores + (int64_t) h * n_ctx;
    float mx = -INFINITY;
    for (int p = t; p < n_kv; p += blockDim.x) {
        const __half * kr = K + ((int64_t) p * n_head_kv + kvh) * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; ++i) s += qs[i] * __half2float(kr[i]);
        s *= scale;
        sc[p] = s;
        mx = fmaxf(mx, s);
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
    if (t % 64 == 0) red[t / 64] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < nw; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.0f;
    for (int p = t; p < n_kv; p += blockDim.x) { const float e = expf(sc[p] - mx); sc[p] = e; sum += e; }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
    if (t % 64 == 0) red[t / 64] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int i = 0; i < nw; ++i) sum += red[i];
    __threadfence_block();
    __syncthreads();
    float acc = 0.0f;
    for (int p = 0; p < n_kv; ++p) acc += sc[p] * __half2float(V[((int64_t) p * n_head_kv + kvh) * hd + t]);
    const float gg = gate[h * hd + t];
    out[h * hd + t] = (acc / sum) * (1.0f / (1.0f + expf(-gg)));
}

// split-K attention decode (ruby): block (kv head, chunk of CH keys), 256 threads; the gqa (<= 8) q heads of the kv
// head share every K / V load. Steps of 32 keys: scores by 8 lanes a key (32 dims each, xor-shuffle sum), an online
// softmax per head (running max m, sum l), then thread d accumulates V[key][d] for every head. Writes acc / m / l per
// (chunk, q head); k_attn_combine merges the chunks and applies the sigmoid gate. hd == 256.
template <int G>   // G = gqa (q heads a kv head), a template parameter: runtime guards made the code a maze of branches
static __device__ __forceinline__ void attn_split_body(const float * __restrict__ q, const __half * __restrict__ K,
        const __half * __restrict__ V, float * __restrict__ part, int n_kv, int n_head_kv, int CH, float scale, int n_head, int kvh, int ch, int nch) {
    constexpr int HD = 256;
    __shared__ float qs[G][HD], sc[G][32], cr[G], ml[G][2];
    const int t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = q[kvh * G * HD + i];
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * HD;   // halves a cache row
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        // scores: 8 lanes a key; lane part8 takes the 16-byte chunks part8 + 8u (u = 0..3): a key's 8 lanes read 128
        // contiguous bytes a step, and their q reads fall 8 floats apart (2-way bank conflicts, not 8)
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        const uint4 * kr = (const uint4 *) (K + min(p, p1 - 1) * rs + kvh * HD);   // past the end: a valid row, masked
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = kr[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = p < p1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        if (t < 32 * G) {   // online softmax: half a wave a head (lane k = key k), shuffles inside the half
            const int h = t >> 5, k = t & 31;
            const float x = sc[h][k];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = ml[h][0], mn = fmaxf(mo, mx);
            const float e = x == -INFINITY ? 0.0f : expf(x - mn);
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            sc[h][k] = e;
            if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= cr[h];
        __half vh[32];   // all 32 loads in flight before the math
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = V[min(pb + k, p1 - 1) * rs + kvh * HD + t];   // weight 0 past the end
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
        __syncthreads();
    }
    float * pa = part + (int64_t) ch * n_head * HD;                                  // acc [chunk][q head][d]
    float * pm = part + (int64_t) nch * n_head * HD + (int64_t) ch * n_head * 2;     // m, l [chunk][q head]
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[h];
    if (t < G) { pm[(kvh * G + t) * 2] = ml[t][0]; pm[(kvh * G + t) * 2 + 1] = ml[t][1]; }
}

template <int G>
__global__ void __launch_bounds__(256) k_attn_split(const float * __restrict__ q, const __half * __restrict__ K,
        const __half * __restrict__ V, float * __restrict__ part, QInt<&Q4Step::past> n_kv, int n_head_kv, int CH, float scale, int n_head) {
    attn_split_body<G>(q, K, V, part, n_kv.get(), n_head_kv, CH, scale, n_head, blockIdx.x, blockIdx.y, gridDim.y);
}

// k_attn_split on the q8_0 KV cache (ruby): rows of 8 fp16 scales + 256 int8. Lane part8 of a key takes the 16-dim
// chunks part8 and part8 + 8 (one 16-byte load each); V: thread d reads its int8 and its block's scale.
template <int G>
__global__ void __launch_bounds__(256) k_attn_split_q8(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, float * __restrict__ part, int n_kv, int n_head_kv, int CH, float scale, int n_head) {
    constexpr int HD = 256, RB = 16 + HD;
    __shared__ float qs[G][HD], sc[G][32], cr[G], ml[G][2];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = q[kvh * G * HD + i];
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;   // bytes a cache position
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        const uint8_t * kr = K + (int64_t) min(p, p1 - 1) * rs + kvh * RB;   // past the end: a valid row, masked
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[G];
#pragma unroll
            for (int h = 0; h < G; ++h) ps[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int h = 0; h < G; ++h) ps[h] += qs[h][i] * f;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] += ps[h] * dd[u];
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = p < p1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        if (t < 32 * G) {
            const int h = t >> 5, k = t & 31;
            const float x = sc[h][k];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = ml[h][0], mn = fmaxf(mo, mx);
            const float e = x == -INFINITY ? 0.0f : expf(x - mn);
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            sc[h][k] = e;
            if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= cr[h];
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) min(pb + k, p1 - 1) * rs + kvh * RB;   // weight 0 past the end
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
        __syncthreads();
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * n_head * HD;
    float * pm = part + (int64_t) nch * n_head * HD + (int64_t) ch * n_head * 2;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[h];
    if (t < G) { pm[(kvh * G + t) * 2] = ml[t][0]; pm[(kvh * G + t) * 2 + 1] = ml[t][1]; }
}

// k_attn_split / k_attn_split_q8 reworked for long contexts (ruby; the default, G9_ATTN2=0: the old kernels; gqa 6).
// The old kernels read V one dim a thread for all 32 keys of a step (32 2-byte loads a step for f16, 64 1- / 2-byte
// loads for q8_0): here lane dg of a wave takes dims 4 dg .. 4 dg + 3 (one 8-byte f16 load, or a 4-byte int8 load +
// its scale) and the 4 waves split a step's 32 keys (wave w: keys w, w + 4, ...); the V loads are issued before the
// scores, and the waves' partial sums meet once a chunk in LDS. KD = 1 also moves K . q off the LDS-read-per-FMA path:
// f16 KV with q in fp16 (v_dot2_f32_f16, f32 sums), q8_0 KV with q quantized to int8 a 32-dim block (v_dot4_i32_i8,
// llama.cpp's q8_0 attention does the same). NQ query tokens at once (forward_n: MTP verify, check-n, prefill groups):
// rows r = j G + h share every K / V load, token j sees keys < n_kv0 + j; per row the math is the NQ = 1 (decode)
// launch's and masked keys add exact zeros (an empty chunk: m = -inf, skipped by the combine), so each token's result
// equals its own decode launch bit for bit when the chunk size CH is the same (the caller checks). The output layout
// (part, m / l; [token][head] rows) is k_attn_split's / k_attn_splitq's: k_attn_combine is unchanged.
// G9_ATTN_NCH: the most key chunks a split-attention launch uses (default 256; the partials buffer is sized by it)
static int attn_nch() {
    static const int n = getenv("G9_ATTN_NCH") ? std::min(1024, std::max(1, atoi(getenv("G9_ATTN_NCH")))) : 256;   // <= ATTN_NCH_MAX
    return n;
}

typedef _Float16 g9h2 __attribute__((ext_vector_type(2)));
template <int G, bool Q8, int KD, int NQ>
__global__ void __launch_bounds__(256) k_attn_split2(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, float * __restrict__ part, QInt<&Q4Step::past> n_kvq, int n_head_kv, int CH, float scale, int n_head) {
    const int n_kv0 = n_kvq.get();   // a Qwen3.8-27B decode graph (graph27.inc): the pass's row + 1 from the device; else the value
    constexpr int HD = 256, RB = Q8 ? 16 + HD : 2 * HD, GR = G * NQ;   // bytes a head's row; query rows
    __shared__ float qs[KD ? 1 : GR][HD];
    __shared__ g9h2 qh[(KD && !Q8) ? GR : 1][HD / 2];
    __shared__ int qi[(KD && Q8) ? GR : 1][HD / 4];
    __shared__ float qd[(KD && Q8) ? GR : 1][HD / 32];
    __shared__ float sc[GR][32], cr[GR], ml[GR][2], red[GR][HD];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7, dg = t & 63, wv = t >> 6;
    auto qrow = [&](int r) { return q + ((int64_t) (r / G) * n_head + kvh * G + r % G) * HD; };
    if constexpr (!KD) {
        for (int i = t; i < GR * HD; i += 256) qs[i / HD][i % HD] = qrow(i / HD)[i % HD];
    } else if constexpr (!Q8) {
        for (int i = t; i < GR * HD / 2; i += 256) {
            const float * x = qrow(i / (HD / 2)) + 2 * (i % (HD / 2));
            g9h2 v; v.x = (_Float16) x[0]; v.y = (_Float16) x[1]; qh[i / (HD / 2)][i % (HD / 2)] = v;
        }
    } else {
        for (int b = t; b < GR * HD / 32; b += 256) {   // q8_0 a 32-dim block of a q row (round to nearest, as quantize_q8_1)
            const float * x = qrow(b / 8) + (b % 8) * 32;
            float am = 0.0f;
            for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(x[i]));
            const float d = am / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
            for (int j = 0; j < 8; ++j) {
                int v = 0;
                for (int e = 0; e < 4; ++e) v |= ((int) roundf(x[4 * j + e] * id) & 0xFF) << (8 * e);
                qi[b / 8][(b % 8) * 8 + j] = v;
            }
            qd[b / 8][b % 8] = d;
        }
    }
    if (t < GR) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[GR][4];
#pragma unroll
    for (int r = 0; r < GR; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[r][e] = 0.0f;
    const int n_kv = n_kv0 + NQ - 1;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;   // bytes a cache position
    const uint8_t * Kh = K + (int64_t) kvh * RB, * Vh = V + (int64_t) kvh * RB;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        // V first (it does not depend on the scores): wave wv, keys wv + 4 k; past the end a valid row, weight 0
        uint2 vf[Q8 ? 1 : 8];
        uint32_t vq[Q8 ? 8 : 1];
        __half vs[Q8 ? 8 : 1];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t * vr = Vh + (int64_t) min(pb + wv + 4 * k, p1 - 1) * rs;
            if constexpr (Q8) { vq[k] = *(const uint32_t *) (vr + 16 + 4 * dg); vs[k] = ((const __half *) vr)[dg >> 3]; }
            else vf[k] = *(const uint2 *) (vr + 8 * dg);
        }
        // scores: 8 lanes a key, as k_attn_split / _q8
        const int p = pb + key;
        const uint8_t * kr = Kh + (int64_t) min(p, p1 - 1) * rs;
        float s[GR];
#pragma unroll
        for (int r = 0; r < GR; ++r) s[r] = 0.0f;
        if constexpr (!Q8) {
            const uint4 * k4 = (const uint4 *) kr;
            uint4 kw[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int c = part8 + 8 * u;   // dims 8 c .. 8 c + 7
                if constexpr (KD) {
                    const g9h2 * h2 = (const g9h2 *) &kw[u];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
#pragma unroll
                        for (int r = 0; r < GR; ++r) s[r] = g9_fdot2(qh[r][4 * c + e], h2[e], s[r], false);
                } else {
                    const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = __half22float2(h2[e]);
                        const int i = 8 * c + 2 * e;
#pragma unroll
                        for (int r = 0; r < GR; ++r) s[r] += qs[r][i] * f.x + qs[r][i + 1] * f.y;
                    }
                }
            }
        } else {
            const uint4 * kq = (const uint4 *) (kr + 16);
            uint4 kw[2];
            kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
            const __half * ks = (const __half *) kr;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = part8 + 8 * u;   // dims 16 c .. 16 c + 15, scale block c / 2
                const float dk = __half2float(ks[c >> 1]);
                if constexpr (KD) {
                    const int * kv = (const int *) &kw[u];
#pragma unroll
                    for (int r = 0; r < GR; ++r) {
                        int si = 0;
#pragma unroll
                        for (int e = 0; e < 4; ++e) si = g9_sdot4(qi[r][4 * c + e], kv[e], si, false);
                        s[r] += (float) si * (dk * qd[r][c >> 1]);
                    }
                } else {
                    const int8_t * qv = (const int8_t *) &kw[u];
                    float ps[GR];
#pragma unroll
                    for (int r = 0; r < GR; ++r) ps[r] = 0.0f;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const float f = (float) qv[e];
                        const int i = 16 * c + e;
#pragma unroll
                        for (int r = 0; r < GR; ++r) ps[r] += qs[r][i] * f;
                    }
#pragma unroll
                    for (int r = 0; r < GR; ++r) s[r] += ps[r] * dk;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            s[r] += __shfl_xor(s[r], 1, 64); s[r] += __shfl_xor(s[r], 2, 64); s[r] += __shfl_xor(s[r], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int r = 0; r < GR; ++r) sc[r][key] = p < p1 && p < n_kv0 + r / G ? s[r] * scale : -INFINITY;
        __syncthreads();
        for (int r0 = 0; r0 < GR; r0 += 8) {   // online softmax, as k_attn_split: half a wave a row, 8 rows a pass
            const int r = r0 + (t >> 5), k = t & 31;
            if (r < GR) {
                const float x = sc[r][k];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[r][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[r][k] = e;
                if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[r] = c; ml[r][0] = mn; ml[r][1] = ml[r][1] * c + sum; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < GR; ++r)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[r][e] *= cr[r];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v[4];
            if constexpr (Q8) {
                const float d = __half2float(vs[k]);
#pragma unroll
                for (int e = 0; e < 4; ++e) v[e] = d * (float) (int8_t) (vq[k] >> (8 * e));
            } else {
                const __half2 * h2 = (const __half2 *) &vf[k];
                const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
                v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
            }
#pragma unroll
            for (int r = 0; r < GR; ++r) {
                const float pr = sc[r][wv + 4 * k];
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[r][e] += pr * v[e];
            }
        }
        __syncthreads();
    }
    // the 4 waves' partial sums meet in red (wave order), then thread t writes dim t
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (wv == w)
#pragma unroll
            for (int r = 0; r < GR; ++r)
#pragma unroll
                for (int e = 0; e < 4; ++e) red[r][4 * dg + e] = (w ? red[r][4 * dg + e] : 0.0f) + acc[r][e];
        __syncthreads();
    }
    const int nch = gridDim.y, NH = NQ * n_head;
    float * pa = part + (int64_t) ch * NH * HD;
    float * pm = part + (int64_t) nch * NH * HD + (int64_t) ch * NH * 2;
#pragma unroll
    for (int r = 0; r < GR; ++r) pa[((r / G) * n_head + kvh * G + r % G) * HD + t] = red[r][t];
    if (t < GR) { const int gh = (t / G) * n_head + kvh * G + t % G; pm[gh * 2] = ml[t][0]; pm[gh * 2 + 1] = ml[t][1]; }
}

// k_attn_split for NQ query tokens at once (forward_n): the NQ tokens' G q heads of a kv head (rows r = j G + h)
// share every K / V load; token j sees keys < n_kv0 + j. Per row the math is k_attn_split's and masked keys add
// exact zeros (empty chunks: m = -inf, skipped by the combine), so each token's result equals its own k_attn_split
// launch bit for bit when the chunk size CH is the same (the caller checks).
template <int G, int NQ>
__global__ void __launch_bounds__(256) k_attn_splitq(const float * __restrict__ q, const __half * __restrict__ K,
        const __half * __restrict__ V, float * __restrict__ part, int n_kv0, int n_head_kv, int CH, float scale, int n_head) {
    constexpr int HD = 256, GR = G * NQ;
    __shared__ float qs[GR][HD], sc[GR][32], cr[GR], ml[GR][2];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < GR * HD; i += 256) {
        const int r = i / HD, j = r / G, h = r % G;
        qs[r][i % HD] = q[((int64_t) j * n_head + kvh * G + h) * HD + i % HD];
    }
    if (t < GR) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[GR];
#pragma unroll
    for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
    const int n_kv = n_kv0 + NQ - 1;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * HD;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        float s[GR];
#pragma unroll
        for (int r = 0; r < GR; ++r) s[r] = 0.0f;
        const uint4 * kr = (const uint4 *) (K + min(p, p1 - 1) * rs + kvh * HD);
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = kr[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int r = 0; r < GR; ++r) s[r] += qs[r][i] * f.x + qs[r][i + 1] * f.y;
            }
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            s[r] += __shfl_xor(s[r], 1, 64); s[r] += __shfl_xor(s[r], 2, 64); s[r] += __shfl_xor(s[r], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int r = 0; r < GR; ++r) sc[r][key] = p < p1 && p < n_kv0 + r / G ? s[r] * scale : -INFINITY;
        __syncthreads();
        for (int r0 = 0; r0 < GR; r0 += 8) {   // online softmax: half a wave a row, 8 rows a pass
            const int r = r0 + (t >> 5), k = t & 31;
            if (r < GR) {
                const float x = sc[r][k];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[r][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[r][k] = e;
                if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[r] = c; ml[r][0] = mn; ml[r][1] = ml[r][1] * c + sum; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < GR; ++r) acc[r] *= cr[r];
        __half vh[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = V[min(pb + k, p1 - 1) * rs + kvh * HD + t];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int r = 0; r < GR; ++r) acc[r] += sc[r][k] * v;
        }
        __syncthreads();
    }
    const int nch = gridDim.y, NH = NQ * n_head;
    float * pa = part + (int64_t) ch * NH * HD;
    float * pm = part + (int64_t) nch * NH * HD + (int64_t) ch * NH * 2;
#pragma unroll
    for (int r = 0; r < GR; ++r) pa[((r / G) * n_head + kvh * G + r % G) * HD + t] = acc[r];
    if (t < GR) { const int gh = (t / G) * n_head + kvh * G + t % G; pm[gh * 2] = ml[t][0]; pm[gh * 2 + 1] = ml[t][1]; }
}

// k_attn_split_q8 for NQ query tokens at once (forward_n, q8_0 KV): rows r = j G + h share every K / V load; token j
// sees keys < n_kv0 + j. Per row the math is k_attn_split_q8's, so results equal per-token launches bit for bit when
// the chunk size CH is the same (the caller checks).
template <int G, int NQ>
__global__ void __launch_bounds__(256) k_attn_splitq_q8(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, float * __restrict__ part, int n_kv0, int n_head_kv, int CH, float scale, int n_head) {
    constexpr int HD = 256, RB = 16 + HD, GR = G * NQ;
    __shared__ float qs[GR][HD], sc[GR][32], cr[GR], ml[GR][2];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < GR * HD; i += 256) {
        const int r = i / HD, j = r / G, h = r % G;
        qs[r][i % HD] = q[((int64_t) j * n_head + kvh * G + h) * HD + i % HD];
    }
    if (t < GR) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[GR];
#pragma unroll
    for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
    const int n_kv = n_kv0 + NQ - 1;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        float s[GR];
#pragma unroll
        for (int r = 0; r < GR; ++r) s[r] = 0.0f;
        const uint8_t * kr = K + (int64_t) min(p, p1 - 1) * rs + kvh * RB;
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[GR];
#pragma unroll
            for (int r = 0; r < GR; ++r) ps[r] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int r = 0; r < GR; ++r) ps[r] += qs[r][i] * f;
            }
#pragma unroll
            for (int r = 0; r < GR; ++r) s[r] += ps[r] * dd[u];
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            s[r] += __shfl_xor(s[r], 1, 64); s[r] += __shfl_xor(s[r], 2, 64); s[r] += __shfl_xor(s[r], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int r = 0; r < GR; ++r) sc[r][key] = p < p1 && p < n_kv0 + r / G ? s[r] * scale : -INFINITY;
        __syncthreads();
        for (int r0 = 0; r0 < GR; r0 += 8) {
            const int r = r0 + (t >> 5), k = t & 31;
            if (r < GR) {
                const float x = sc[r][k];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[r][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[r][k] = e;
                if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[r] = c; ml[r][0] = mn; ml[r][1] = ml[r][1] * c + sum; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < GR; ++r) acc[r] *= cr[r];
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) min(pb + k, p1 - 1) * rs + kvh * RB;
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int r = 0; r < GR; ++r) acc[r] += sc[r][k] * v;
        }
        __syncthreads();
    }
    const int nch = gridDim.y, NH = NQ * n_head;
    float * pa = part + (int64_t) ch * NH * HD;
    float * pm = part + (int64_t) nch * NH * HD + (int64_t) ch * NH * 2;
#pragma unroll
    for (int r = 0; r < GR; ++r) pa[((r / G) * n_head + kvh * G + r % G) * HD + t] = acc[r];
    if (t < GR) { const int gh = (t / G) * n_head + kvh * G + t % G; pm[gh * 2] = ml[t][0]; pm[gh * 2 + 1] = ml[t][1]; }
}

// The chunks' partials merged: block (row, 64-dim quarter). The chunks fall in ATTN_CG groups (g = c mod ATTN_CG),
// each group summed in chunk order for the block's 64 dims, then the groups in order; the max and the denominator by
// a pairwise tree over the next power of two >= nch (padding is -inf / +0: exact). The block shape (QB dim quarters x
// GW waves a quarter) only changes who does which group, not the arithmetic, so every launch shape gives the same bits. The old one-block-a-head
// serial loop ran ~27 GB/s at 256 chunks (3.66 ms a token at 258K f16). nch <= ATTN_NCH_MAX.
#define ATTN_NCH_MAX 1024
#define ATTN_CG 16
template <int QB, int GW, bool HAS_GATE = true>
static __device__ __forceinline__ float attn_combine_body(const float * __restrict__ part, const float * __restrict__ gate,
                               float * __restrict__ out, int nch, int n_head, int h, int by) {
    constexpr int HD = 256, BT = QB * GW * 64;
    __shared__ float wsh[ATTN_NCH_MAX], red[ATTN_NCH_MAX], accn[QB][ATTN_CG][64];
    __shared__ int skip[ATTN_NCH_MAX];
    const int t = threadIdx.x, lane = t & 63, wv = t >> 6, qb = wv / GW, gs = wv % GW;
    const int d = (by * QB + qb) * 64 + lane;
    const float * pm = part + (int64_t) nch * n_head * HD;
    int P = 1;
    while (P < nch) P <<= 1;
    for (int c = t; c < P; c += BT) red[c] = c < nch ? pm[(c * n_head + h) * 2] : -INFINITY;
    __syncthreads();
    for (int o = P >> 1; o > 0; o >>= 1) { for (int k = t; k < o; k += BT) red[k] = fmaxf(red[k], red[k + o]); __syncthreads(); }
    const float M = red[0];
    __syncthreads();
    for (int c = t; c < P; c += BT) {
        float v = 0.0f;
        if (c < nch) {
            const float mc = pm[(c * n_head + h) * 2];
            const bool sk = mc == -INFINITY;
            const float w = sk ? 0.0f : expf(mc - M);
            skip[c] = sk;
            wsh[c] = w;
            if (!sk) v = w * pm[(c * n_head + h) * 2 + 1];
        }
        red[c] = v;
    }
    __syncthreads();
    for (int o = P >> 1; o > 0; o >>= 1) { for (int k = t; k < o; k += BT) red[k] += red[k + o]; __syncthreads(); }
    const float den = red[0];
    const float * pp = part + (int64_t) h * HD + d;
    const int64_t cs = (int64_t) n_head * HD;
    float n = 0.0f;
    if constexpr (GW == 1) {   // one wave all the groups: 16 accumulators side by side, each still in chunk order
        float acc[ATTN_CG];
#pragma unroll
        for (int k = 0; k < ATTN_CG; ++k) acc[k] = 0.0f;
        for (int c0 = 0; c0 < nch; c0 += ATTN_CG) {
#pragma unroll
            for (int k = 0; k < ATTN_CG; ++k) {
                const int c = c0 + k;
                if (c < nch && !skip[c]) acc[k] += wsh[c] * pp[c * cs];
            }
        }
#pragma unroll
        for (int k = 0; k < ATTN_CG; ++k) n += acc[k];
    } else {
        for (int g = gs; g < ATTN_CG; g += GW) {
            float num = 0.0f;
#pragma unroll 8
            for (int c = g; c < nch; c += ATTN_CG) {
                const float x = pp[c * cs];
                if (skip[c]) continue;
                num += wsh[c] * x;
            }
            accn[qb][g][lane] = num;
        }
        __syncthreads();
        if (gs == 0) {
#pragma unroll
            for (int k = 0; k < ATTN_CG; ++k) n += accn[qb][k][lane];
        }
    }
    if (gs == 0) {
        float v;
        if constexpr (HAS_GATE) {
            const float gg = gate[h * HD + d];
            v = (n / den) * (1.0f / (1.0f + expf(-gg)));
        } else {
            v = n / den;
        }
        out[h * HD + d] = v;
        return v;   // R8 also packs this same lane's value into q8_1
    }
    return 0.0f;    // non-writers, unused
}

template <int QB, int GW, bool HAS_GATE = true>
__global__ void __launch_bounds__(QB * GW * 64) k_attn_combine(const float * __restrict__ part, const float * __restrict__ gate,
                               float * __restrict__ out, int nch, int n_head, block_q8_1 * __restrict__ qo = nullptr) {
    const CodePf<44> cpf_(threadIdx.x, blockIdx.y == 0);
    const float v = attn_combine_body<QB, GW, HAS_GATE>(part, gate, out, nch, n_head, blockIdx.x, blockIdx.y);
    if (qo) {
        const int t = threadIdx.x, w = t / 64, qb = w / GW, gs = w % GW, lane = t % 64;
        if (gs == 0) {
            const int d = (QB == 1 ? blockIdx.y : qb) * 64 + lane;
            const int i = blockIdx.x * 256 + d;
            const float amax = g9_max32(fabsf(v));
            const float sc = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(v / sc);
            const int sum = g9_sum32(q);
            block_q8_1 * bq = qo + i / 32;
            bq->qs[i % 32] = q;
            if (i % 32 == 0) bq->ds = make_half2(sc, sc * sum);
        }
    }
}

// Qwen3.8 attention output gate + optional fused q8_1 emission for G9_KV=rotor4 (n % 32 == 0)
__global__ void __launch_bounds__(256) k_attn_gate_q8(float * __restrict__ ao, const float * __restrict__ gate,
                                                      block_q8_1 * __restrict__ qo, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = ao[i] * (1.0f / (1.0f + expf(-gate[i])));
    ao[i] = v;
    if (qo) {
        const float amax = g9_max32(fabsf(v));
        const float sc = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(v / sc);
        const int sum = g9_sum32(q);
        block_q8_1 * bq = qo + i / 32;
        bq->qs[i % 32] = q;
        if (i % 32 == 0) bq->ds = make_half2(sc, sc * sum);
    }
}

// rows = query tokens x heads. Few rows (decode, MTP 1 verify, a slot): a block a 64-dim quarter, 16 waves over the
// chunk groups. Many rows (prefill groups, longer verify): quarter blocks of 4 waves. q8_0 prefill of 6288 tokens,
// combine kernel time (rocprofv3): 4 waves 923 ms, a block a row 1045, 16 waves 1579; the old serial loop 967.
// G9_ATTN_CW (tuning): the many-row shape, 16 / 4 / 1 waves a quarter block, 0 a block a row.
static int g_ac_mul = 1;   // row split: 2 (half the rows a launch; the kernel choice, and so the order of the sums, is the one-card one)
static void attn_combine(hipStream_t st, const float * part, const float * gate, float * out, int nch, int rows, block_q8_1 * qo = nullptr) {
    static const int cw = getenv("G9_ATTN_CW") ? atoi(getenv("G9_ATTN_CW")) : 4;
    const int w = rows * g_ac_mul <= 48 ? 16 : cw;
    if (w >= 16) k_attn_combine<1, 16><<<dim3(rows, 4), 1024, 0, st>>>(part, gate, out, nch, rows, qo);
    else if (w >= 4) k_attn_combine<1, 4><<<dim3(rows, 4), 256, 0, st>>>(part, gate, out, nch, rows, qo);
    else if (w >= 1) k_attn_combine<1, 1><<<dim3(rows, 4), 64, 0, st>>>(part, gate, out, nch, rows, qo);
    else k_attn_combine<4, 1><<<dim3(rows, 1), 256, 0, st>>>(part, gate, out, nch, rows, qo);
}

static void attn_combine_nogate(hipStream_t st, const float * part, float * out, int nch, int rows) {
    static const int cw = getenv("G9_ATTN_CW") ? atoi(getenv("G9_ATTN_CW")) : 4;
    const int w = rows * g_ac_mul <= 48 ? 16 : cw;
    if (w >= 16) k_attn_combine<1, 16, false><<<dim3(rows, 4), 1024, 0, st>>>(part, nullptr, out, nch, rows, nullptr);
    else if (w >= 4) k_attn_combine<1, 4, false><<<dim3(rows, 4), 256, 0, st>>>(part, nullptr, out, nch, rows, nullptr);
    else if (w >= 1) k_attn_combine<1, 1, false><<<dim3(rows, 4), 64, 0, st>>>(part, nullptr, out, nch, rows, nullptr);
    else k_attn_combine<4, 1, false><<<dim3(rows, 1), 256, 0, st>>>(part, nullptr, out, nch, rows, nullptr);
}

// ---- Qwen4 G9_KV=rotor4 (D = 256, 144 B/head: 128 B u4 codes + 16 B hdr[4], SO(4) + 4-stage butterfly) ----
// Matches kv_rotor.h / kv_rotor.hip bit-for-bit; supports in-VRAM, G9_KV_HOST=1 ring wrap, G9_RSPLIT, and HIP graphs.
__constant__ KvRotorTab g_q4_kvr_tab = kv_rotor_make_tab();

static __device__ __forceinline__ void q4_kvr_butterfly(float * x, int j, int s) {
    const bool up = (j >> s) & 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float o = __shfl_xor(x[i], 1 << s, 64);
        x[i] = up ? o - x[i] : x[i] + o;
    }
}
static __device__ __forceinline__ void q4_kvr_rotate(float * x, int j, int rot, int n_stage) {
    if (n_stage < 0) return;
    const float in[4] = {x[0], x[1], x[2], x[3]};
    kvr_so4(g_q4_kvr_tab.m[rot], in, x);
#pragma unroll
    for (int s = 0; s < 6; ++s)
        if (s < n_stage) q4_kvr_butterfly(x, j, s);
    const float sc = kvr_stage_scale(n_stage);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= sc;
}
static __device__ __forceinline__ void q4_kvr_inv_rotate(float * x, int j, int rot, int n_stage) {
    if (n_stage < 0) return;
#pragma unroll
    for (int s = 5; s >= 0; --s)
        if (s < n_stage) q4_kvr_butterfly(x, j, s);
    const float sc = kvr_stage_scale(n_stage);
    const float in[4] = {x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc};
    kvr_so4_t(g_q4_kvr_tab.m[rot], in, x);
}

// Rotate and pack K and V rows [nt][n_kvh][256] into 144-byte ROTOR4 rows at ring rows (past + t) % R,
// with optional write-through of rotated fp16 sink rows (logical pos < n_sink) into kf / vf.
__global__ void __launch_bounds__(256)
k_q4_rotor4_store(const float * __restrict__ k, const float * __restrict__ v,
                  uint8_t * __restrict__ kc, uint8_t * __restrict__ vc,
                  uint16_t * __restrict__ kf, uint16_t * __restrict__ vf, int n_sink, int n_ring,
                  int nt, int n_kvh, int seed, int n_stage, QInt<&Q4Step::past> past_base, int R) {
    constexpr int D = 256, RB = 144;
    const int64_t gl = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int row = (int) (gl >> 6), j = (int) (gl & 63);
    const int kv = row >> 1, t = kv / n_kvh, kvh = kv % n_kvh;
    const bool is_v = (row & 1) != 0;
    if (t >= nt) return;
    const int lpos = past_base.get() + t;
    const int pos = lpos % R;
    const float4 in = ((const float4 *) ((is_v ? v : k) + (size_t) kv * D))[j];
    float x[4] = {in.x, in.y, in.z, in.w};
    q4_kvr_rotate(x, j, kvr_rotor_of(j, kvh, seed), n_stage);
    if (kf && (lpos < n_sink || n_ring > 0)) {
        const uint32_t h01 = (uint32_t) kvr_f2h(x[0]) | ((uint32_t) kvr_f2h(x[1]) << 16);
        const uint32_t h23 = (uint32_t) kvr_f2h(x[2]) | ((uint32_t) kvr_f2h(x[3]) << 16);
        uint16_t * wf = is_v ? vf : kf;
        if (lpos < n_sink) ((uint2 *) (wf + ((size_t) lpos * n_kvh + kvh) * D))[j] = make_uint2(h01, h23);
        if (n_ring > 0) ((uint2 *) (wf + ((size_t) (n_sink + (lpos % n_ring)) * n_kvh + kvh) * D))[j] = make_uint2(h01, h23);
    }
    float lo = x[0], hi = x[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) { lo = x[i] < lo ? x[i] : lo; hi = x[i] > hi ? x[i] : hi; }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        const float l = __shfl_xor(lo, o, 64), h = __shfl_xor(hi, o, 64);
        lo = l < lo ? l : lo; hi = h > hi ? h : hi;
    }
    const KvrQ q = kvr_fit(KvQuantType::ROTOR4, lo, hi);
    uint32_t * w = (uint32_t *) ((is_v ? vc : kc) + ((size_t) pos * n_kvh + kvh) * RB);
    const uint32_t c = kvr_code4(x[0], q) | (kvr_code4(x[1], q) << 4) | (kvr_code4(x[2], q) << 8) | (kvr_code4(x[3], q) << 12);
    const uint32_t c1 = __shfl_xor(c, 1, 64);
    if (!(j & 1)) w[j >> 1] = c | (c1 << 16);
    if (!(j & 15)) w[32 + (j >> 4)] = q.hdr;
}

// Rotate rows [rows][256] of query heads in place (1 wave64 per head).
__global__ void __launch_bounds__(256)
k_q4_rotor4_rot_q(float * __restrict__ q, int rows, int G, int n_kvh, int seed, int n_stage) {
    constexpr int D = 256;
    const int64_t gl = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int row = (int) (gl >> 6), j = (int) (gl & 63);
    if (row >= rows) return;
    float4 * p = (float4 *) (q + (size_t) row * D) + j;
    const float4 in = *p;
    float x[4] = {in.x, in.y, in.z, in.w};
    q4_kvr_rotate(x, j, kvr_rotor_of(j, (row / G) % n_kvh, seed), n_stage);
    *p = make_float4(x[0], x[1], x[2], x[3]);
}

// Inverse-rotate attention output [rows][256] in place, apply sigmoid(gate), and optionally emit q8_1 rows.
__global__ void __launch_bounds__(256)
k_q4_rotor4_unrot_gate(float * __restrict__ ao, const float * __restrict__ gate, block_q8_1 * __restrict__ qo,
                       int rows, int G, int n_kvh, int seed, int n_stage) {
    constexpr int D = 256;
    const int64_t gl = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int row = (int) (gl >> 6), j = (int) (gl & 63);
    if (row >= rows) return;
    float4 * ap = (float4 *) (ao + (size_t) row * D) + j;
    const float4 in = *ap;
    const float4 gv = ((const float4 *) (gate + (size_t) row * D))[j];
    float x[4] = {in.x, in.y, in.z, in.w};
    q4_kvr_inv_rotate(x, j, kvr_rotor_of(j, (row / G) % n_kvh, seed), n_stage);
    x[0] *= 1.0f / (1.0f + expf(-gv.x));
    x[1] *= 1.0f / (1.0f + expf(-gv.y));
    x[2] *= 1.0f / (1.0f + expf(-gv.z));
    x[3] *= 1.0f / (1.0f + expf(-gv.w));
    *ap = make_float4(x[0], x[1], x[2], x[3]);
    if (qo) {
        float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 64));
        const float sc = amax / 127.0f;
        int8_t qv[4];
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = amax == 0.0f ? 0 : (int8_t) roundf(x[i] / sc);
            sum += (int) qv[i];
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        block_q8_1 * bq = qo + (size_t) row * 8 + (j >> 3);
        const int off = (j & 7) * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) bq->qs[off + i] = qv[i];
        if ((j & 7) == 0) bq->ds = make_half2(sc, sc * sum);
    }
}

// Split-K dense attention over ROTOR4 K/V rows (D = 256, 144 B/head) with optional fp16 sink rows, graph-safe via QInt<&Q4Step::past>.
template <int G>
__global__ void __launch_bounds__(256) k_attn_split_rotor4(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, const uint16_t * __restrict__ kf_sink, const uint16_t * __restrict__ vf_sink,
        int n_sink, int n_recent, int n_ring, float * __restrict__ part, QInt<&Q4Step::past> n_kv_arg, int n_head_kv,
        int CH, float scale, int n_head) {
    constexpr int HD = 256, RB = 144;
    const int n_kv = n_kv_arg.get();
    __shared__ float qs[G][HD], sc[G][32], cr[G], ml[G][2];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = q[kvh * G * HD + i];
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;
    const int vbyte = t >> 1, vsh = 4 * (t & 1), vgrp = t >> 6;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        const int pm_k = min(p, p1 - 1);
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        const int rcut = (n_ring > 0 && n_recent > 0) ? (n_kv - n_recent) : n_kv;
        const int kwrow = !kf_sink ? -1 : (pm_k < n_sink ? pm_k : (pm_k >= rcut ? n_sink + (pm_k % n_ring) : -1));
        if (kwrow >= 0) {
            const uint4 * k4 = (const uint4 *) (kf_sink + ((int64_t) kwrow * n_head_kv + kvh) * HD);
            uint4 kw[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(h2[e]);
                    const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                    for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
                }
            }
        } else {
            const uint8_t * kr = K + (int64_t) pm_k * rs + kvh * RB;
            const uint4 kw = ((const uint4 *) kr)[part8];
            const uint32_t khdr = ((const uint32_t *) (kr + 128))[part8 >> 1];
            const float ks = kvr_h2f((uint16_t) khdr), kz = kvr_h2f((uint16_t) (khdr >> 16));
            const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w = words[u];
                const int d0 = 32 * part8 + 8 * u;
                float kf[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) kf[e] = fmaf(ks, (float) ((w >> (4 * e)) & 15u), kz);
#pragma unroll
                for (int h = 0; h < G; ++h) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) s[h] += qs[h][d0 + e] * kf[e];
                }
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = p < p1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        if (t < 32 * G) {
            const int h = t >> 5, k = t & 31;
            const float x = sc[h][k];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = ml[h][0], mn = fmaxf(mo, mx);
            const float e = x == -INFINITY ? 0.0f : expf(x - mn);
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            sc[h][k] = e;
            if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= cr[h];
        if (vf_sink && (pb < n_sink || (n_ring > 0 && n_recent > 0 && pb + 31 >= rcut))) {
            for (int k = 0; k < 32; ++k) {
                const int pk = min(pb + k, p1 - 1);
                const int vwrow = pk < n_sink ? pk : (pk >= rcut ? n_sink + (pk % n_ring) : -1);
                float v;
                if (vwrow >= 0) {
                    v = kvr_h2f(vf_sink[((int64_t) vwrow * n_head_kv + kvh) * HD + t]);
                } else {
                    const uint8_t * vr = V + (int64_t) pk * rs + kvh * RB;
                    const uint32_t vh = ((const uint32_t *) (vr + 128))[vgrp];
                    v = fmaf(kvr_h2f((uint16_t) vh), (float) ((vr[vbyte] >> vsh) & 15u), kvr_h2f((uint16_t) (vh >> 16)));
                }
#pragma unroll
                for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
            }
        } else {
            for (int k0 = 0; k0 < 32; k0 += 8) {
                uint8_t vc[8]; uint32_t vhdr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t * vr = V + (int64_t) min(pb + k0 + j, p1 - 1) * rs + kvh * RB;
                    vc[j] = vr[vbyte];
                    vhdr[j] = ((const uint32_t *) (vr + 128))[vgrp];
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = fmaf(kvr_h2f((uint16_t) vhdr[j]), (float) ((vc[j] >> vsh) & 15u), kvr_h2f((uint16_t) (vhdr[j] >> 16)));
#pragma unroll
                    for (int h = 0; h < G; ++h) acc[h] += sc[h][k0 + j] * v;
                }
            }
        }
        __syncthreads();
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * n_head * HD;
    float * pm = part + (int64_t) nch * n_head * HD + (int64_t) ch * n_head * 2;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[h];
    if (t < G) { pm[(kvh * G + t) * 2] = ml[t][0]; pm[(kvh * G + t) * 2 + 1] = ml[t][1]; }
}

// Token-tree attention prep: applies RoPE at pos0 + tr.depth[tk] while storing K/V at ring slot (pbase + tk) % R
// (or linear fp32 kk_ when q8 == 2 for ROTOR4). Exact same RMS norm, M-RoPE, and q8_0/f16 store math as attn_prep_body.
__global__ void k_attn_prep_tree(const float * __restrict__ qg, const float * __restrict__ kin, const float * __restrict__ vin,
                                 const float * __restrict__ qn, const float * __restrict__ kn, float * __restrict__ qout,
                                 float * __restrict__ gate, uint8_t * __restrict__ kc, uint8_t * __restrict__ vc,
                                 int n_head, int n_head_kv, int hd, float eps, RopeP rp, int pos0, int q8,
                                 Q4TreeDev tr, int pbase, int R, const Q4TreeMetaDev * __restrict__ tm = nullptr) {
    const int64_t rb = q8 == 2 ? 4 * hd : q8 ? 16 + hd : 2 * hd;
    extern __shared__ float sh[];   // hd + 8
    const int b = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    const int pb = tm ? tm->pbase : pbase;
    const int p = tm ? (tm->pos0 + (int) tm->tr.depth[tk]) : (pos0 + (int) tr.depth[tk]);
    const int64_t kv_slot = q8 == 2 ? (int64_t) tk : (int64_t) ((pb + tk) % R);
    qg += (int64_t) tk * 2 * n_head * hd;
    kin += (int64_t) tk * n_head_kv * hd;
    vin += (int64_t) tk * n_head_kv * hd;
    qout += (int64_t) tk * n_head * hd;
    gate += (int64_t) tk * n_head * hd;
    kc += kv_slot * n_head_kv * rb;
    if (vc) vc += kv_slot * n_head_kv * rb;
    const bool isq = b < n_head;
    const int h = isq ? b : b - n_head;
    const float x = isq ? qg[(int64_t) h * 2 * hd + t] : kin[h * hd + t];
    float s = x * x;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (t % 64 == 0) sh[hd + t / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < hd / 64; ++i) s += sh[hd + i];
    const float xn = rsqrtf(s / hd + eps) * x * (isq ? qn[t] : kn[t]);
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    if (isq) {
        qout[h * hd + t] = r;
        gate[h * hd + t] = qg[(int64_t) h * 2 * hd + hd + t];
    } else if (q8 == 2) {
        ((float *) (kc + h * rb))[t] = r;
    } else if (!q8) {
        ((__half *) (kc + h * rb))[t] = __float2half(r);
        ((__half *) (vc + h * rb))[t] = __float2half(vin[h * hd + t]);
    } else {
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const float xv = w ? vin[h * hd + t] : r;
            uint8_t * row = (w ? vc : kc) + h * rb;
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float d = amax / 127.0f;
            row[16 + t] = (uint8_t) (int8_t) (amax == 0.0f ? 0 : roundf(xv / d));
            if ((t & 31) == 0) ((__half *) row)[t >> 5] = __float2half(d);
        }
    }
}

// Token-tree dense split-K attention (f16 KV): visits exact logical keys 0 .. pbase + depth[q_col] where
// prefix keys < pbase map to j % R and tree keys >= pbase map to (pbase + spath[j - pbase]) % R via anc_mask.
// Matches sequential decode() k_attn_split bit-for-bit across all tile/chunk boundaries.
template <int G>
__global__ void __launch_bounds__(256) k_attn_split_tree(const float * __restrict__ q, const __half * __restrict__ K,
        const __half * __restrict__ V, float * __restrict__ part, int n_kv, int pbase, uint16_t anc_mask, int R,
        int n_head_kv, int CH, float scale, int n_head, const Q4TreeMetaDev * __restrict__ tm = nullptr, int q_col = 0) {
    constexpr int HD = 256;
    __shared__ float qs[G][HD], sc[G][32], cr[G], ml[G][2];
    __shared__ int8_t spath[16];
    if (tm) { pbase = tm->pbase; n_kv = pbase + (int) tm->tr.depth[q_col] + 1; anc_mask = tm->tr.anc_mask[q_col]; }
    const int kvh = blockIdx.x, ch = blockIdx.y, nch = gridDim.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = q[kvh * G * HD + i];
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    if (t == 0) {
        int k = 0;
        for (int c = 0; c < 16; ++c) if ((anc_mask >> c) & 1u) spath[k++] = (int8_t) c;
    }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * HD;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        const int lp = min(p, p1 - 1);
        const int pk = (lp < pbase ? lp : (pbase + (int) spath[lp - pbase])) % R;
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        const uint4 * kr = (const uint4 *) (K + (int64_t) pk * rs + kvh * HD);
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = kr[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = p < p1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        if (t < 32 * G) {
            const int h = t >> 5, k = t & 31;
            const float x = sc[h][k];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = ml[h][0], mn = fmaxf(mo, mx);
            const float e = x == -INFINITY ? 0.0f : expf(x - mn);
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            sc[h][k] = e;
            if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= cr[h];
        __half vh[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const int lv = min(pb + k, p1 - 1);
            const int pv = (lv < pbase ? lv : (pbase + (int) spath[lv - pbase])) % R;
            vh[k] = V[(int64_t) pv * rs + kvh * HD + t];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
        __syncthreads();
    }
    float * pa = part + (int64_t) ch * n_head * HD;
    float * pm = part + (int64_t) nch * n_head * HD + (int64_t) ch * n_head * 2;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[h];
    if (t < G) { pm[(kvh * G + t) * 2] = ml[t][0]; pm[(kvh * G + t) * 2 + 1] = ml[t][1]; }
}

// Token-tree dense split-K attention (q8_0 KV).
template <int G>
__global__ void __launch_bounds__(256) k_attn_split_q8_tree(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, float * __restrict__ part, int n_kv, int pbase, uint16_t anc_mask, int R,
        int n_head_kv, int CH, float scale, int n_head, const Q4TreeMetaDev * __restrict__ tm = nullptr, int q_col = 0) {
    constexpr int HD = 256, RB = 16 + HD;
    __shared__ float qs[G][HD], sc[G][32], cr[G], ml[G][2];
    __shared__ int8_t spath[16];
    if (tm) { pbase = tm->pbase; n_kv = pbase + (int) tm->tr.depth[q_col] + 1; anc_mask = tm->tr.anc_mask[q_col]; }
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = q[kvh * G * HD + i];
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    if (t == 0) {
        int k = 0;
        for (int c = 0; c < 16; ++c) if ((anc_mask >> c) & 1u) spath[k++] = (int8_t) c;
    }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        const int lp = min(p, p1 - 1);
        const int pk = (lp < pbase ? lp : (pbase + (int) spath[lp - pbase])) % R;
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        const uint8_t * kr = K + (int64_t) pk * rs + kvh * RB;
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[G];
#pragma unroll
            for (int h = 0; h < G; ++h) ps[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int h = 0; h < G; ++h) ps[h] += qs[h][i] * f;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] += ps[h] * dd[u];
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = p < p1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        if (t < 32 * G) {
            const int h = t >> 5, k = t & 31;
            const float x = sc[h][k];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = ml[h][0], mn = fmaxf(mo, mx);
            const float e = x == -INFINITY ? 0.0f : expf(x - mn);
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            sc[h][k] = e;
            if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= cr[h];
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const int lv = min(pb + k, p1 - 1);
            const int pv = (lv < pbase ? lv : (pbase + (int) spath[lv - pbase])) % R;
            const uint8_t * vr = V + (int64_t) pv * rs + kvh * RB;
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
        __syncthreads();
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * n_head * HD;
    float * pm = part + (int64_t) nch * n_head * HD + (int64_t) ch * n_head * 2;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[h];
    if (t < G) { pm[(kvh * G + t) * 2] = ml[t][0]; pm[(kvh * G + t) * 2 + 1] = ml[t][1]; }
}

// Token-tree dense split-K attention (ROTOR4 KV + fp16 sink/recent ring).
template <int G>
__global__ void __launch_bounds__(256) k_attn_split_rotor4_tree(const float * __restrict__ q, const uint8_t * __restrict__ K,
        const uint8_t * __restrict__ V, const uint16_t * __restrict__ kf_sink, const uint16_t * __restrict__ vf_sink,
        int n_sink, int n_recent, int n_ring, float * __restrict__ part, int n_kv, int pbase, uint16_t anc_mask, int R,
        int n_head_kv, int CH, float scale, int n_head, const Q4TreeMetaDev * __restrict__ tm = nullptr, int q_col = 0) {
    constexpr int HD = 256, RB = 144;
    __shared__ float qs[G][HD], sc[G][32], cr[G], ml[G][2];
    __shared__ int8_t spath[16];
    if (tm) { pbase = tm->pbase; n_kv = pbase + (int) tm->tr.depth[q_col] + 1; anc_mask = tm->tr.anc_mask[q_col]; }
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = q[kvh * G * HD + i];
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    if (t == 0) {
        int k = 0;
        for (int c = 0; c < 16; ++c) if ((anc_mask >> c) & 1u) spath[k++] = (int8_t) c;
    }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;
    const int vbyte = t >> 1, vsh = 4 * (t & 1), vgrp = t >> 6;
    const int rcut = (n_ring > 0 && n_recent > 0) ? (n_kv - n_recent) : n_kv;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        const int lp = min(p, p1 - 1);
        const int phys_k = lp < pbase ? lp : (pbase + (int) spath[lp - pbase]);
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        int kwrow = -1;
        if (kf_sink) {
            if (lp < pbase) kwrow = lp < n_sink ? lp : (lp >= rcut ? n_sink + (lp % n_ring) : -1);
            else if (lp < n_sink || lp >= rcut) kwrow = n_ring > 0 ? n_sink + (phys_k % n_ring) : (phys_k < n_sink ? phys_k : -1);
        }
        if (kwrow >= 0) {
            const uint4 * k4 = (const uint4 *) (kf_sink + ((int64_t) kwrow * n_head_kv + kvh) * HD);
            uint4 kw[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(h2[e]);
                    const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                    for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
                }
            }
        } else {
            const uint8_t * kr = K + (int64_t) (phys_k % R) * rs + kvh * RB;
            const uint4 kw = ((const uint4 *) kr)[part8];
            const uint32_t khdr = ((const uint32_t *) (kr + 128))[part8 >> 1];
            const float ks = kvr_h2f((uint16_t) khdr), kz = kvr_h2f((uint16_t) (khdr >> 16));
            const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w = words[u];
                const int d0 = 32 * part8 + 8 * u;
                float kf[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) kf[e] = fmaf(ks, (float) ((w >> (4 * e)) & 15u), kz);
#pragma unroll
                for (int h = 0; h < G; ++h) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) s[h] += qs[h][d0 + e] * kf[e];
                }
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = p < p1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        if (t < 32 * G) {
            const int h = t >> 5, k = t & 31;
            const float x = sc[h][k];
            float mx = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
            const float mo = ml[h][0], mn = fmaxf(mo, mx);
            const float e = x == -INFINITY ? 0.0f : expf(x - mn);
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
            sc[h][k] = e;
            if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= cr[h];
        if (vf_sink && (pb < n_sink || (n_ring > 0 && n_recent > 0 && pb + 31 >= rcut))) {
            for (int k = 0; k < 32; ++k) {
                const int lv = min(pb + k, p1 - 1);
                const int phys_v = lv < pbase ? lv : (pbase + (int) spath[lv - pbase]);
                int vwrow = -1;
                if (lv < pbase) vwrow = lv < n_sink ? lv : (lv >= rcut ? n_sink + (lv % n_ring) : -1);
                else if (lv < n_sink || lv >= rcut) vwrow = n_ring > 0 ? n_sink + (phys_v % n_ring) : (phys_v < n_sink ? phys_v : -1);
                float v;
                if (vwrow >= 0) {
                    v = kvr_h2f(vf_sink[((int64_t) vwrow * n_head_kv + kvh) * HD + t]);
                } else {
                    const uint8_t * vr = V + (int64_t) (phys_v % R) * rs + kvh * RB;
                    const uint32_t vh = ((const uint32_t *) (vr + 128))[vgrp];
                    v = fmaf(kvr_h2f((uint16_t) vh), (float) ((vr[vbyte] >> vsh) & 15u), kvr_h2f((uint16_t) (vh >> 16)));
                }
#pragma unroll
                for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
            }
        } else {
            for (int k0 = 0; k0 < 32; k0 += 8) {
                uint8_t vc[8]; uint32_t vhdr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int lv = min(pb + k0 + j, p1 - 1);
                    const int phys_v = lv < pbase ? lv : (pbase + (int) spath[lv - pbase]);
                    const uint8_t * vr = V + (int64_t) (phys_v % R) * rs + kvh * RB;
                    vc[j] = vr[vbyte];
                    vhdr[j] = ((const uint32_t *) (vr + 128))[vgrp];
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = fmaf(kvr_h2f((uint16_t) vhdr[j]), (float) ((vc[j] >> vsh) & 15u), kvr_h2f((uint16_t) (vhdr[j] >> 16)));
#pragma unroll
                    for (int h = 0; h < G; ++h) acc[h] += sc[h][k0 + j] * v;
                }
            }
        }
        __syncthreads();
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * n_head * HD;
    float * pm = part + (int64_t) nch * n_head * HD + (int64_t) ch * n_head * 2;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[h];
    if (t < G) { pm[(kvh * G + t) * 2] = ml[t][0]; pm[(kvh * G + t) * 2 + 1] = ml[t][1]; }
}

// Compact KV rows (f16/q8_0/rotor4, in-VRAM or host-KV ring), indexer raw keys ik, and rotor4 fp16 sink/recent ring
// from pos0 + path.idx[k] -> pos0 + k in ascending order k = 0..path.n-1 (safe: path.idx[k] >= k always).
// Launch: 1 block of 256 threads per attention layer.
__global__ void __launch_bounds__(256) k_q4_kv_compact(
        uint8_t * __restrict__ K, uint8_t * __restrict__ V, __half * __restrict__ ik,
        uint16_t * __restrict__ kf, uint16_t * __restrict__ vf,
        Q4PathDev path, int pos0, int R, int64_t rowb, int DI, int n_head_kv, int n_sink, int n_ring) {
    const int t = threadIdx.x;
    const int64_t n16 = rowb >> 4;
    const int frow = n_head_kv * 256;
    for (int k = 0; k < path.n; ++k) {
        const int src_node = (int) path.idx[k];
        if (src_node != k) {
            const int src_l = pos0 + src_node, dst_l = pos0 + k;
            const int src_r = src_l % R, dst_r = dst_l % R;
            if ((rowb & 15) == 0) {
                uint4 * kd = (uint4 *) (K + (int64_t) dst_r * rowb);
                const uint4 * ks = (const uint4 *) (K + (int64_t) src_r * rowb);
                uint4 * vd = (uint4 *) (V + (int64_t) dst_r * rowb);
                const uint4 * vs = (const uint4 *) (V + (int64_t) src_r * rowb);
                for (int64_t i = t; i < n16; i += 256) { kd[i] = ks[i]; vd[i] = vs[i]; }
            } else {
                uint8_t * kd = K + (int64_t) dst_r * rowb;
                const uint8_t * ks = K + (int64_t) src_r * rowb;
                uint8_t * vd = V + (int64_t) dst_r * rowb;
                const uint8_t * vs = V + (int64_t) src_r * rowb;
                for (int64_t i = t; i < rowb; i += 256) { kd[i] = ks[i]; vd[i] = vs[i]; }
            }
            if (ik) {
                const int64_t ik_s = (int64_t) src_r * DI, ik_d = (int64_t) dst_r * DI;
                for (int i = t; i < DI; i += 256) ik[ik_d + i] = ik[ik_s + i];
            }
            if (kf && vf) {
                const int src_f = n_ring > 0 ? (n_sink + (src_l % n_ring)) : (src_l < n_sink ? src_l : -1);
                if (src_f >= 0) {
                    if (dst_l < n_sink) {
                        for (int i = t; i < frow; i += 256) {
                            kf[(int64_t) dst_l * frow + i] = kf[(int64_t) src_f * frow + i];
                            vf[(int64_t) dst_l * frow + i] = vf[(int64_t) src_f * frow + i];
                        }
                    }
                    if (n_ring > 0) {
                        const int dst_f = n_sink + (dst_l % n_ring);
                        for (int i = t; i < frow; i += 256) {
                            kf[(int64_t) dst_f * frow + i] = kf[(int64_t) src_f * frow + i];
                            vf[(int64_t) dst_f * frow + i] = vf[(int64_t) src_f * frow + i];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

static void q4_rotor4_store(hipStream_t st, const float * k, const float * v, uint8_t * kc, uint8_t * vc,
                            uint16_t * kf, uint16_t * vf, int n_sink, int n_ring,
                            int nt, int n_kvh, int seed, int n_stage, QInt<&Q4Step::past> past_base, int R) {
    const int grid = (int) (((int64_t) nt * n_kvh * 2 * 64 + 255) / 256);
    k_q4_rotor4_store<<<grid, 256, 0, st>>>(k, v, kc, vc, kf, vf, n_sink, n_ring, nt, n_kvh, seed, n_stage, past_base, R);
}
static void q4_rotor4_rot_q(hipStream_t st, float * q, int rows, int G, int n_kvh, int seed, int n_stage) {
    const int grid = (int) (((int64_t) rows * 64 + 255) / 256);
    k_q4_rotor4_rot_q<<<grid, 256, 0, st>>>(q, rows, G, n_kvh, seed, n_stage);
}
static void q4_rotor4_unrot_gate(hipStream_t st, float * ao, const float * gate, block_q8_1 * qo,
                                 int rows, int G, int n_kvh, int seed, int n_stage) {
    const int grid = (int) (((int64_t) rows * 64 + 255) / 256);
    k_q4_rotor4_unrot_gate<<<grid, 256, 0, st>>>(ao, gate, qo, rows, G, n_kvh, seed, n_stage);
}

__global__ void k_silu_mul(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}

// the fused GLU's epilogue (mv_row.inc GATE: a *= g / (1 + __expf(-g))), for forward_n's separate gate / up
__global__ void k_silu_mul_glu(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); y[i] = a; }
}

__global__ void k_add(float * __restrict__ x, const float * __restrict__ a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = a[i] + x[i];
}

// ---------------------------------------------------------------- qwen35moe FFN

template <int BS>
static __device__ __forceinline__ float block_max(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = sh[0];
        for (int i = 1; i < BS / 64; ++i) v = fmaxf(v, sh[i]);
    }
    return v;
}

// one element of a q8_1 row, called by 32 consecutive lanes holding one 32-block (k_add_norm_q8's math)
static __device__ __forceinline__ void q8_1_store(float v, block_q8_1 * __restrict__ row, int k) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * b = row + k / 32;
    b->qs[k % 32] = q;
    if (k % 32 == 0) b->ds = make_half2(d, d * sum);
}

// router, token blockIdx.x (llama.cpp build_moe_ffn with SOFTMAX gating, norm_w, w_scale): p = softmax(l) over the n
// experts (ggml soft_max: max, exp(l - max), x 1 / sum); the K largest p (ties: lower id), in that order; weights
// p / max(sum of the K, 6.103515625e-5) * scale. ws (the shared expert's gate row, null: none): sg[t] = sigmoid(ws . x[t]).
// A block of 256 (n <= 256, K <= 32).
__global__ void __launch_bounds__(256) k_moe_route(const float * __restrict__ lg, int n, int K, float scale, const float * __restrict__ ws,
        const float * __restrict__ x, int E, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg) {
    __shared__ float ks[256], pw[32], sh[4];
    __shared__ int pid[32];
    const int e = threadIdx.x, t = blockIdx.x;
    lg += (int64_t) t * n; ids += t * K; wts += t * K;
    const float l = e < n ? lg[e] : -INFINITY;
    const float mx = block_max<256>(l, sh);
    const float ex = e < n ? expf(l - mx) : 0.0f;
    const float p = ex * (1.0f / block_sum<256>(ex, sh));
    const float key = e < n ? p : -INFINITY;
    ks[e] = key;
    __syncthreads();
    if (e < n) {   // each expert counts the keys ranked above it (Inkling's k_route)
        int rank = 0;
        for (int j = 0; j < n; ++j) { const float kj = ks[j]; rank += kj > key || (kj == key && j < e); }
        if (rank < K) { pid[rank] = e; pw[rank] = p; }
    }
    __syncthreads();
    if (e < K) {   // slot e: each sums the weights in slot order (the same sum)
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += pw[k];
        ids[e] = pid[e]; wts[e] = pw[e] / fmaxf(s, 6.103515625e-5f) * scale;
    }
    if (ws) {
        x += (int64_t) t * E;
        float d = 0.0f;
        for (int i = e; i < E; i += 256) d += ws[i] * x[i];
        d = block_sum<256>(d, sh);
        if (e == 0) sg[t] = 1.0f / (1.0f + expf(-d));
    }
}

// expert input rows: dst row r = src row tok[r] (tok null: r / K, the (token, slot) pairs of decode), q8_1 rows of nw words
__global__ void k_moe_rows(const uint32_t * __restrict__ src, const int * __restrict__ tok, int K, int nw, uint32_t * __restrict__ dst,
                           const int * __restrict__ cn = nullptr) {
    const int r = blockIdx.x;
    if (cn && r >= cn[0]) return;   // launched for the most rows a chunk can have (k_moe_group's count)
    const uint32_t * s = src + (int64_t) (tok ? tok[r] : r / K) * nw;
    uint32_t * d = dst + (int64_t) r * nw;
    for (int i = threadIdx.x; i < nw; i += 256) d[i] = s[i];
}

// expert row z = blockIdx.y: h = silu(g) * u (k_silu_mul's formula), written as q8_1 rows of F (the down projection's input).
// g / u rows are ls floats apart: F (separate gate / up buffers) or 2 F (merged gate_up rows: u = g + F)
__global__ void k_swiglu_q8(const float * __restrict__ g, const float * __restrict__ u, int F, int64_t ls, block_q8_1 * __restrict__ hq,
                            const int * __restrict__ cn = nullptr) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int64_t z = blockIdx.y;
    if (i >= F || (cn && z >= cn[0])) return;   // F % 32 == 0: whole 32-groups exit together
    const float gg = g[z * ls + i];
    q8_1_store((gg / (1.0f + expf(-gg))) * u[z * ls + i], hq + z * (F / 32), i);
}

// prefill MoE rows and items on the device (Inkling's k_moe_group, three matrices): the nz (token, slot) pairs (ids, K a
// token) grouped by expert into rows, each expert's rows padded to 8 (pad rows: token 0, outputs unused); for matrix j MMQ
// items of up to m[j] rows (e | rows << 16, r0) in expert order, then (0, 0) items (0 rows: the kernel returns) up to
// imax[j]. cnt = rows, items of each matrix. An expert's rows are in atomic order: a row's values do not depend on its place
// (the MMQ kernels compute each row on its own), so the results are the host build's.
struct MoeItems { int * it[3]; int m[3], imax[3]; };
__global__ void __launch_bounds__(1024) k_moe_group(const int * __restrict__ ids, int nz, int K, int ne, MoeItems mi,
        int * __restrict__ rtok, int * __restrict__ srow, int * __restrict__ cnt) {
    __shared__ int c[512], off[513], oi[3][513];
    const int tid = threadIdx.x;
    for (int e = tid; e < ne; e += 1024) c[e] = 0;
    __syncthreads();
    for (int i = tid; i < nz; i += 1024) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int r = 0, g[3] = {0, 0, 0};
        for (int e = 0; e < ne; ++e) {
            off[e] = r;
            const int p = (c[e] + 7) & ~7;
            r += p;
            for (int j = 0; j < 3; ++j) { oi[j][e] = g[j]; if (mi.m[j]) g[j] += (p + mi.m[j] - 1) / mi.m[j]; }
        }
        off[ne] = r; cnt[0] = r;
        for (int j = 0; j < 3; ++j) { oi[j][ne] = g[j]; cnt[1 + j] = g[j]; }
    }
    __syncthreads();
    const int nr = off[ne];
    for (int r = tid; r < nr; r += 1024) rtok[r] = 0;
    for (int j = 0; j < 3; ++j) {
        if (!mi.m[j]) continue;
        int2 * it = (int2 *) mi.it[j];
        const int m = mi.m[j];
        for (int e = tid; e < ne; e += 1024)
            for (int r = off[e], k = oi[j][e]; r < off[e + 1]; r += m, ++k) it[k] = make_int2(e | min(m, off[e + 1] - r) << 16, r);
        for (int k = oi[j][ne] + tid; k < mi.imax[j]; k += 1024) it[k] = make_int2(0, 0);
    }
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) c[e] = off[e];   // c: the next free row of each expert
    __syncthreads();
    for (int i = tid; i < nz; i += 1024) { const int r = atomicAdd(&c[ids[i]], 1); rtok[r] = i / K; srow[i] = r; }
}

// token t = blockIdx.y: out[t] = sum over its K slots, in slot order, of w[t][k] * dn[row] (row = srow[t K + k], null:
// t K + k), then + sh[t] * sg[t] (llama.cpp: moe_out = the experts' sum; ffn_out = moe_out + shexp * sigmoid gate)
__global__ void k_moe_out(const float * __restrict__ dn, int K, int n, const float * __restrict__ w, const int * __restrict__ srow,
                          const float * __restrict__ sh, const float * __restrict__ sg, float * __restrict__ out, int64_t os) {   // os: between rows of sh and of out
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float a = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int64_t row = srow ? srow[t * K + k] : (int64_t) t * K + k;
        a += w[t * K + k] * dn[row * n + i];
    }
    out[t * os + i] = sh ? a + sh[t * os + i] * sg[t] : a;   // sh null: no shared expert here (G9_RS_FFN_COL, rank 1)
}

// G9_MOE_GLUE (default 1; ABBA-verified on dual MI25 gfx900 +1.99% pp512 / +1.01% pp2048 bit-id): prefill router + MoE glue without serial scans.
static bool moe_glue() {
    static const bool on = !getenv("G9_MOE_GLUE") || atoi(getenv("G9_MOE_GLUE")) != 0;
    return on;
}
__global__ void __launch_bounds__(1024) k_moe_group_s7(const int * __restrict__ ids, int nz, int K, int ne, MoeItems mi,
        int * __restrict__ rtok, int * __restrict__ srow, int * __restrict__ cnt) {
    __shared__ int c[512], off[513], oi[3][513], ws[4][8];
    const int tid = threadIdx.x, ln = tid & 63, wv = tid >> 6;
    for (int e = tid; e < ne; e += 1024) c[e] = 0;
    __syncthreads();
    constexpr int NI = 16;
    int idr[NI];
#pragma unroll
    for (int u = 0; u < NI; ++u) { const int i = tid + 1024 * u; idr[u] = i < nz ? ids[i] : 0; }
#pragma unroll
    for (int u = 0; u < NI; ++u) if (tid + 1024 * u < nz) atomicAdd(&c[idr[u]], 1);
    for (int i = tid + 1024 * NI; i < nz; i += 1024) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    int v[4] = {0, 0, 0, 0}, s[4];
    if (tid < 512) {
        if (tid < ne) {
            const int p = (c[tid] + 7) & ~7;
            v[0] = p;
#pragma unroll
            for (int j = 0; j < 3; ++j) v[1 + j] = mi.m[j] ? (p + mi.m[j] - 1) / mi.m[j] : 0;
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            int x = v[a];
#pragma unroll
            for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (ln >= o) x += y; }
            s[a] = x;
            if (ln == 63) ws[a][wv] = x;
        }
    }
    __syncthreads();
    if (tid < 512) {
#pragma unroll
        for (int a = 0; a < 4; ++a) { int pre = 0; for (int w = 0; w < wv; ++w) pre += ws[a][w]; s[a] += pre; }
        if (tid < ne) {
            off[tid] = s[0] - v[0];
#pragma unroll
            for (int j = 0; j < 3; ++j) oi[j][tid] = s[1 + j] - v[1 + j];
        }
        if (tid == ne - 1) {
            off[ne] = s[0]; cnt[0] = s[0];
#pragma unroll
            for (int j = 0; j < 3; ++j) { oi[j][ne] = s[1 + j]; cnt[1 + j] = s[1 + j]; }
        }
    }
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) for (int r = off[e] + c[e]; r < off[e + 1]; ++r) rtok[r] = 0;
    for (int j = 0; j < 3; ++j) {
        if (!mi.m[j]) continue;
        int2 * it = (int2 *) mi.it[j];
        const int m = mi.m[j];
        for (int x = tid; x < 4 * ne; x += 1024) {
            const int e = x >> 2, q = x & 3;
            for (int r = off[e] + q * m, k = oi[j][e] + q; r < off[e + 1]; r += 4 * m, k += 4) it[k] = make_int2(e | min(m, off[e + 1] - r) << 16, r);
        }
        for (int k = oi[j][ne] + tid; k < mi.imax[j]; k += 1024) it[k] = make_int2(0, 0);
    }
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) c[e] = off[e];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NI; ++u) { const int i = tid + 1024 * u; if (i < nz) { const int r = atomicAdd(&c[idr[u]], 1); rtok[r] = i / K; srow[i] = r; } }
    for (int i = tid + 1024 * NI; i < nz; i += 1024) { const int r = atomicAdd(&c[ids[i]], 1); rtok[r] = i / K; srow[i] = r; }
}

__global__ void __launch_bounds__(256) k_moe_route_s7(const float * __restrict__ lg, int n, int K, float scale, const float * __restrict__ ws,
        const float * __restrict__ x, int E, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg, int nt) {
    const int l = threadIdx.x & 63, t = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (t >= nt) return;
    lg += (int64_t) t * n; ids += t * K; wts += t * K;
    float lv[4], p[4], key[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int e = l + 64 * j; lv[j] = e < n ? lg[e] : -INFINITY; }
    float mx = fmaxf(fmaxf(lv[0], lv[1]), fmaxf(lv[2], lv[3]));
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
    float ex[4], ws4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int e = l + 64 * j; ex[j] = e < n ? expf(lv[j] - mx) : 0.0f; ws4[j] = ex[j]; }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) ws4[j] += __shfl_xor(ws4[j], o, 64);
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) sum += ws4[j];
    const float rs = 1.0f / sum;
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int e = l + 64 * j; p[j] = ex[j] * rs; key[j] = e < n ? p[j] : -INFINITY; }
    float pw = 0.0f; int pid = 0;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = key[0]; int bi = l < n ? l : 0x7fffffff;
#pragma unroll
        for (int j = 1; j < 4; ++j) { const int e = l + 64 * j; const int ei = e < n ? e : 0x7fffffff; if (key[j] > bv || (key[j] == bv && ei < bi)) { bv = key[j]; bi = ei; } }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        if (l == k) { pid = bi; pw = bv; }
        acc += bv;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (l + 64 * j == bi) key[j] = -INFINITY;
    }
    if (l < K) { ids[l] = pid; wts[l] = pw / fmaxf(acc, 6.103515625e-5f) * scale; }
    if (ws) {
        x += (int64_t) t * E;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (E == 2048) {
            float xv[4][8], wv[4][8];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int m = 0; m < 8; ++m) { xv[j][m] = x[l + 64 * j + 256 * m]; wv[j][m] = ws[l + 64 * j + 256 * m]; }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int m = 0; m < 8; ++m) d[j] += wv[j][m] * xv[j][m];
        } else
#pragma unroll
        for (int j = 0; j < 4; ++j)
            for (int i = l + 64 * j; i < E; i += 256) d[j] += ws[i] * x[i];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) d[j] += __shfl_xor(d[j], o, 64);
        }
        float dd = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dd += d[j];
        if (l == 0) sg[t] = 1.0f / (1.0f + expf(-dd));
    }
}

__global__ void __launch_bounds__(256) k_moe_out_s7(const float * __restrict__ dn, int K, int n, const float * __restrict__ w, const int * __restrict__ srow,
                          const float * __restrict__ sh, const float * __restrict__ sg, float * __restrict__ out, int64_t os) {
    const int i = 4 * (blockIdx.x * 256 + threadIdx.x), t = blockIdx.y;
    if (i >= n) return;
    float4 d[8]; float wk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) if (k < K) {
        const int64_t row = srow ? srow[t * K + k] : (int64_t) t * K + k;
        d[k] = *(const float4 *) (dn + row * n + i); wk[k] = w[t * K + k];
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) if (k < K) { a0 += wk[k] * d[k].x; a1 += wk[k] * d[k].y; a2 += wk[k] * d[k].z; a3 += wk[k] * d[k].w; }
    if (sh) {
        const float4 s = *(const float4 *) (sh + t * os + i); const float g = sg[t];
        *(float4 *) (out + t * os + i) = make_float4(a0 + s.x * g, a1 + s.y * g, a2 + s.z * g, a3 + s.w * g);
    } else {
        *(float4 *) (out + t * os + i) = make_float4(a0, a1, a2, a3);
    }
}

__global__ void __launch_bounds__(256) k_router_gemm_s7(const float * __restrict__ W, const float * __restrict__ x, int E, int N, int nt,
        float * __restrict__ out) {
    constexpr int BN = 64, BT = 64, NTH = 256, TX = BN / 4, LW = BN * 32 / NTH / 4, LX = BT * 32 / NTH / 4, PN = BN + 4, PT = BT + 4;
    __shared__ __attribute__((aligned(16))) float ws[2][32][PN], xs[2][32][PT];
    const int n0 = blockIdx.x * BN, t0 = blockIdx.y * BT, tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
    float acc[4][4] = {};
    float4 rw[LW], rx[LX];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int u = 0; u < LW; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            rw[u] = n0 + r < N ? *(const float4 *) &W[(int64_t) (n0 + r) * E + k0 + k] : make_float4(0, 0, 0, 0); }
#pragma unroll
        for (int u = 0; u < LX; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            rx[u] = t0 + r < nt ? *(const float4 *) &x[(int64_t) (t0 + r) * E + k0 + k] : make_float4(0, 0, 0, 0); }
    };
    auto stash = [&](int b) {
#pragma unroll
        for (int u = 0; u < LW; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            ws[b][k][r] = rw[u].x; ws[b][k + 1][r] = rw[u].y; ws[b][k + 2][r] = rw[u].z; ws[b][k + 3][r] = rw[u].w; }
#pragma unroll
        for (int u = 0; u < LX; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            xs[b][k][r] = rx[u].x; xs[b][k + 1][r] = rx[u].y; xs[b][k + 2][r] = rx[u].z; xs[b][k + 3][r] = rx[u].w; }
    };
    fetch(0);
    stash(0);
    __syncthreads();
    int b = 0;
    for (int k0 = 0; k0 < E; k0 += 32) {
        const bool more = k0 + 32 < E;
        if (more) fetch(k0 + 32);
        float tp[4][4] = {};
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            const float4 a = *(const float4 *) &ws[b][k][4 * tx], c = *(const float4 *) &xs[b][k][4 * ty];
            const float av[4] = {a.x, a.y, a.z, a.w}, cv[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) tp[i][j] = fmaf(av[i], cv[j], tp[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] += tp[i][j];
        if (more) stash(b ^ 1);
        __syncthreads();
        b ^= 1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = t0 + 4 * ty + j;
        if (t >= nt) continue;
        const int n = n0 + 4 * tx;
        if (n + 3 < N) *(float4 *) &out[(int64_t) t * N + n] = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
        else for (int i = 0; i < 4; ++i) if (n + i < N) out[(int64_t) t * N + n + i] = acc[i][j];
    }
}

// Direct BF16 router logits from packed lane-interleaved uint4 buffer (G9_Q4_ROUTER_BF16=1):
// out[t][n] = Wb[n] . x[t], 0.0 ULP bit-identical to rs::ffn_router_<true>. Grid ((N + 3) / 4, nt), block 256.
__global__ void __launch_bounds__(256) k_router_bf16(const uint4 * __restrict__ Wb, const float * __restrict__ x,
                                                     int E, int N, float * __restrict__ out) {
    const int n = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64, t = blockIdx.y;
    if (n >= N) return;
    const uint4 * wp = Wb + (int64_t) n * (E / 8);
    const float4 * x4 = (const float4 *) (x + (int64_t) t * E);
    float a = 0.0f;
    for (int k = 0; k < E / 512; ++k) {
        const uint4 u = wp[k * 64 + lane];
        const float4 x0 = x4[(2 * k) * 64 + lane], x1 = x4[(2 * k + 1) * 64 + lane];
        const float4 w0 = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                                      __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
        const float4 w1 = make_float4(__uint_as_float(u.z << 16), __uint_as_float(u.z & 0xFFFF0000u),
                                      __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xFFFF0000u));
        a += w0.x * x0.x; a += w0.y * x0.y; a += w0.z * x0.z; a += w0.w * x0.w;
        a += w1.x * x1.x; a += w1.y * x1.y; a += w1.z * x1.z; a += w1.w * x1.w;
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
    if (lane == 0) out[(int64_t) t * N + n] = a;
}

// Prefill tiled FP32 GEMM router reading packed BF16 uint4 weights (half HBM2 traffic, bit-identical to k_router_gemm_s7).
__global__ void __launch_bounds__(256) k_router_gemm_bf16(const uint4 * __restrict__ Wb, const float * __restrict__ x,
                                                          int E, int N, int nt, float * __restrict__ out) {
    constexpr int BN = 64, BT = 64, NTH = 256, TX = BN / 4, LW = BN * 32 / NTH / 4, LX = BT * 32 / NTH / 4, PN = BN + 4, PT = BT + 4;
    __shared__ __attribute__((aligned(16))) float ws[2][32][PN], xs[2][32][PT];
    const int n0 = blockIdx.x * BN, t0 = blockIdx.y * BT, tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
    float acc[4][4] = {};
    float4 rw[LW], rx[LX];
    const uint32_t * W32 = (const uint32_t *) Wb;
    const int64_t row_u32 = E / 2;
    auto fetch = [&](int k0) {
#pragma unroll
        for (int u = 0; u < LW; ++u) {
            const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8), col = k0 + k;
            if (n0 + r < N) {
                const int kb = col >> 9, sub = (col >> 8) & 1, ln = (col & 255) >> 2;
                const uint2 p = *(const uint2 *) &W32[(int64_t) (n0 + r) * row_u32 + ((int64_t) kb * 64 + ln) * 4 + sub * 2];
                rw[u] = make_float4(__uint_as_float(p.x << 16), __uint_as_float(p.x & 0xFFFF0000u),
                                    __uint_as_float(p.y << 16), __uint_as_float(p.y & 0xFFFF0000u));
            } else rw[u] = make_float4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < LX; ++u) {
            const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            rx[u] = t0 + r < nt ? *(const float4 *) &x[(int64_t) (t0 + r) * E + k0 + k] : make_float4(0, 0, 0, 0);
        }
    };
    auto stash = [&](int b) {
#pragma unroll
        for (int u = 0; u < LW; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            ws[b][k][r] = rw[u].x; ws[b][k + 1][r] = rw[u].y; ws[b][k + 2][r] = rw[u].z; ws[b][k + 3][r] = rw[u].w; }
#pragma unroll
        for (int u = 0; u < LX; ++u) { const int l = tid + NTH * u, r = l / 8, k = 4 * (l % 8);
            xs[b][k][r] = rx[u].x; xs[b][k + 1][r] = rx[u].y; xs[b][k + 2][r] = rx[u].z; xs[b][k + 3][r] = rx[u].w; }
    };
    fetch(0);
    stash(0);
    __syncthreads();
    int b = 0;
    for (int k0 = 0; k0 < E; k0 += 32) {
        const bool more = k0 + 32 < E;
        if (more) fetch(k0 + 32);
        float tp[4][4] = {};
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            const float4 a = *(const float4 *) &ws[b][k][4 * tx], c = *(const float4 *) &xs[b][k][4 * ty];
            const float av[4] = {a.x, a.y, a.z, a.w}, cv[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) tp[i][j] = fmaf(av[i], cv[j], tp[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] += tp[i][j];
        if (more) stash(b ^ 1);
        __syncthreads();
        b ^= 1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = t0 + 4 * ty + j;
        if (t >= nt) continue;
        const int n = n0 + 4 * tx;
        if (n + 3 < N) *(float4 *) &out[(int64_t) t * N + n] = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
        else for (int i = 0; i < 4; ++i) if (n + i < N) out[(int64_t) t * N + n + i] = acc[i][j];
    }
}

// Per-card fast-fail flag for two-card split waits (qwen4_mixn.inc, tsplit.inc, qwen4_rsplit.inc): once any wait hits
// G9_WAIT_LIMIT, subsequent waits on that card bail out in L2 without spinning another 30 s per piece or layer.
__device__ unsigned g9_ts_fail = 0;
__device__ unsigned g9_ts_cnt = 0;
static __device__ __forceinline__ bool ts_failed() {
    return __hip_atomic_load(&g9_ts_fail, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u;
}
static __device__ __forceinline__ void ts_trip_seq(int * err, int seq) {
    if (!__hip_atomic_exchange(&g9_ts_fail, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT))
        __hip_atomic_store(err, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
static __device__ __forceinline__ void ts_trip_cnt(int * err) {
    // Agent-scope counter in VRAM + plain release store to host err: no PCIe host atomics required.
    const unsigned n = __hip_atomic_fetch_add(&g9_ts_cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    __hip_atomic_store(err, (int) n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&g9_ts_fail, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

#include "qwen4_vision_rope.inc"
#include "qwen4.inc"

// ---- G9_QSA_IP_Q8=1: symmetric int8 QSA pooled indexer keys (136 B/block = 128 B int8 + 4x fp16 scales per 32 dims) ----
// Stored piece-major in 64-block groups (64 * 136 = 8704 B = 544 uint4s: 8 pieces of 16 dims x 64 blocks = 8192 B,
// followed by 64 x 8 B scale slots [4 x __half] = 512 B) so scoring waves issue coalesced 16-byte aligned uint4 loads.
static constexpr size_t Q4_IP_Q8_BYTES = 136;
static __host__ __device__ __forceinline__ int64_t q4_ipq8_byte(int64_t j, int t) {
    return (j >> 6) * (int64_t) (64 * Q4_IP_Q8_BYTES) + ((((t >> 4) + (int) (j >> 6)) & 7) << 10) + ((j & 63) << 4) + (t & 15);
}
static __host__ __device__ __forceinline__ int64_t q4_ipq8_u16_off(int64_t j, int u) {
    return (j >> 6) * 544 + ((((u + (int) (j >> 6)) & 7) << 6) + (j & 63));
}
static __host__ __device__ __forceinline__ int64_t q4_ipq8_scale_off(int64_t j) {
    return (j >> 6) * (int64_t) (64 * Q4_IP_Q8_BYTES) + 8192 + ((j & 63) << 3);
}

// Symmetric int8 pooled indexer keys: mirrors k_idx_pool (mean, RMS norm, M-RoPE), then quantizes per 128-dim block.
__global__ void __launch_bounds__(128) k_qsa_pool_ip_q8(const __half * __restrict__ ik, const float * __restrict__ kn, uint8_t * __restrict__ ip,
                                                        int j0, int P, int DI, float eps, RopeP rp, QInt<&Q4Step::poff> poff, int R, const int * pool_pos,
                                                        QInt<&Q4Step::past> pb = 0, int nt = 0) {
    if (nt) { const int p = pb.get(); j0 = p / P; if (j0 + (int) blockIdx.x >= (p + nt) / P) return; }
    const int pos_off = poff.get();
    __shared__ float sh[128 + 8];
    const int j = j0 + blockIdx.x, t = threadIdx.x;
    float m = 0.0f;
    for (int r = 0; r < P; ++r) m += __half2float(ik[(((int64_t) j * P + r) % R) * DI + t]);
    m *= 1.0f / (float) P;
    float s = m * m;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (t % 64 == 0) sh[DI + t / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < DI / 64; ++i) s += sh[DI + i];
    const float xn = rsqrtf(s / DI + eps) * m * kn[t];
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2, p0 = j * P + pos_off;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;
        const int p = q4_index_position(pool_pos ? pool_pos + 4 * j : nullptr, p0, i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    float amax = fabsf(r);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 64));
    const __half hscale = __float2half(amax / 127.0f);
    const float fscale = __half2float(hscale);
    const float inv = fscale > 0.0f ? 1.0f / fscale : 0.0f;
    const int8_t qv = (int8_t) fminf(fmaxf(rintf(r * inv), -127.0f), 127.0f);
    ip[q4_ipq8_byte(j, t)] = (uint8_t) qv;
    if ((t & 31) == 0) ((__half *) (ip + q4_ipq8_scale_off(j)))[t >> 5] = hscale;
}

// ---------------------------------------------------------------- host

// The tensors uploaded as matrices. qwen4exp: ple_conv1d (F16 taps), the [n_embd, hc] norm gammas and the router (raw
// fp32 rows for k_router_f32) are arrays too.
bool qwen35_is_mat(const TensorInfo & t, bool qwen4) {
    if (qwen4 && t.name.find("ffn_gate_inp.weight") != std::string::npos) return false;
    return t.n_dims >= 2 && t.name.find("ssm_conv1d") == std::string::npos && t.name.find("ple_conv1d") == std::string::npos &&
           t.name.find("norm") == std::string::npos;
}

// G9_LAYERS (test; scripts/kcheck.sh): the model runs a slice of its trunk, renumbered. s_lmap[i] is the GGUF block of
// trunk block i, and blocks past the slice (the MTP block) map to s_lorig + (i - slice size). Empty: every block as is.
// One sliced model a process (the constructor sets the map). Qwen3.8 on one card only: not with Qwen4, G9_SPLIT or
// G9_TSPLIT.
static std::vector<int> s_lmap;
static int s_lorig = 0;
static std::string L(int il, const char * n) {
    const int b = s_lmap.empty() ? il : il < (int) s_lmap.size() ? s_lmap[il] : il - (int) s_lmap.size() + s_lorig;
    return "blk." + std::to_string(b) + "." + n;
}
// A GGUF block's index in the slice (-1: not loaded); without G9_LAYERS the block itself.
static int slice_index(int b) {
    if (s_lmap.empty()) return b;
    if (b >= s_lorig) return b - s_lorig + (int) s_lmap.size();
    const auto it = std::find(s_lmap.begin(), s_lmap.end(), b);
    return it == s_lmap.end() ? -1 : (int) (it - s_lmap.begin());
}

// G9_LAYERS=auto: the fewest trunk layers that together hold every (tensor, type, shape) kind of the file (greedy
// cover), so every weight kind the model has runs through every path; or a list "0,5,9". Unset or empty: the whole model.
static QwenConfig qwen_slice(const GGUFFile & f, const QwenConfig & c) {
    s_lmap.clear(); s_lorig = 0;
    const char * e = getenv("G9_LAYERS");
    if (!e || !*e) return c;
    if (c.qwen4) throw std::runtime_error("G9_LAYERS: Qwen3.8 only (Qwen4 loads whole)");
    for (const char * v : {"G9_SPLIT", "G9_TSPLIT"})
        if (const char * x = getenv(v); x && *x) throw std::runtime_error(std::string("G9_LAYERS and ") + v + " exclude each other");
    std::vector<int> pick;
    if (!strcmp(e, "auto")) {
        std::vector<std::set<std::string>> kinds(c.n_layer);
        for (auto & t : f.tensors()) {
            if (t.name.rfind("blk.", 0) != 0 || t.n_dims < 2) continue;
            const size_t d = t.name.find('.', 4);
            const int b = std::stoi(t.name.substr(4, d - 4));
            if (b >= c.n_layer) continue;
            kinds[b].insert(t.name.substr(d + 1) + " " + ggml_type_name(t.type) + " " + std::to_string(t.ne[0]) + "x" +
                            std::to_string(t.ne[1]) + "x" + std::to_string(t.ne[2]));
        }
        std::set<std::string> got;
        for (;;) {
            int best = -1; size_t bn = 0;
            for (int b = 0; b < c.n_layer; ++b) {
                size_t n = 0;
                for (auto & k : kinds[b]) n += got.count(k) == 0;
                if (n > bn) { bn = n; best = b; }
            }
            if (best < 0) break;
            pick.push_back(best);
            got.insert(kinds[best].begin(), kinds[best].end());
        }
    } else {
        for (const char * p = e; *p;) {
            pick.push_back(atoi(p));
            while (*p && *p != ',') ++p;
            if (*p) ++p;
        }
    }
    std::sort(pick.begin(), pick.end());
    pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
    if (pick.empty() || pick.front() < 0 || pick.back() >= c.n_layer) throw std::runtime_error(std::string("qwen35: bad G9_LAYERS ") + e);
    QwenConfig s = c;
    s.n_layer = (int) pick.size();
    s.n_layer_all = s.n_layer + (c.n_layer_all - c.n_layer);
    s.is_recr.clear();
    for (int b : pick) s.is_recr.push_back(c.is_recr[b]);
    for (int i = c.n_layer; i < c.n_layer_all; ++i) s.is_recr.push_back(c.is_recr[i]);
    s_lmap = pick; s_lorig = c.n_layer;
    fprintf(stderr, "G9_LAYERS: %d of %d trunk layers (", s.n_layer, c.n_layer);
    for (size_t i = 0; i < pick.size(); ++i) fprintf(stderr, "%s%d%s", i ? " " : "", pick[i], c.is_recr[pick[i]] ? "" : "a");
    fprintf(stderr, "; a = attention)\n");
    return s;
}

namespace {
struct DevScope {   // run allocations on card d (-1: the current card), then switch back
    int prev = -1;
    explicit DevScope(int d) { if (d >= 0) { G9_CK(hipGetDevice(&prev)); G9_CK(hipSetDevice(d)); } }
    ~DevScope() { if (prev >= 0) (void) hipSetDevice(prev); }
};
}

#include "ts_wait.h"
#include "tsplit.inc"
#include "../qwen4-35b-a3b/qwen4_graph.inc"
#include "graph27.inc"   // G9_27B_GRAPH: Qwen3.8-27B's decode graphs on qwen4_graph.inc's machinery
#include "../qwen4-35b-a3b/qwen4_rsplit.inc"
#include "../qwen4-35b-a3b/qwen4_rsmtph.inc"

bool Qwen35::ts_fan() const { return ts_ && !ts_->inside; }

void Qwen35::drop_n() {   // no launch: ts_run has waited for the peer threads before an error comes out of it
    last_n_ = 0;
    last_tree_valid_ = false;
    tree_active_ = nullptr;
    if (ts_fan()) for (auto & r : ts_->ranks) if (r) r->drop_n();
}

template <class F> auto Qwen35::ts_run(F f) {
    TsGroup & g = *ts_;
    G9_CK(hipSetDevice(ts_dev_));   // the caller may be a new thread
    struct Join {
        TsGroup & g;
        const std::array<uint64_t, G9_MAX_CARDS> prev = g.job;   // a call fanned out inside another one's pf_yield: that one's tickets, back after
        int uncaught = std::uncaught_exceptions();
        ~Join() {
            std::exception_ptr e[G9_MAX_CARDS];
            for (size_t k = 0; k < g.workers.size(); ++k) e[k] = g.workers[k]->wait(g.job[k]);
            g.job = prev;
            g.inside = false;
            if (std::uncaught_exceptions() == uncaught) {   // rank 0 went through
                bool bad = false;
                for (size_t k = 0; k < g.workers.size(); ++k) {
                    if (!e[k]) continue;
                    bad = true;
                    try { std::rethrow_exception(e[k]); } catch (const std::exception & x) { fprintf(stderr, "g9: tensor split: card %zu: %s\n", k + 2, x.what()); }
                }
                if (bad) abort();   // only other ranks failed: the ranks differ now
            }
            g.comm.check();
        }
    } join{g};
    g.inside = true;
    // G9_SPLIT_CANCEL (tensor split; row split uses TsWorker::serve in pf_yield): a rank that leaves by a throw closes the
    // prefill handshake, so the other never waits for it there (rank 0's Close runs before Join waits for the other ranks)
    struct Close {
        std::atomic<int> & a;
        bool on;
        int uncaught = std::uncaught_exceptions();
        ~Close() { if (on && std::uncaught_exceptions() > uncaught) a.store(TsComm::PF_CLOSED, std::memory_order_release); }
    };
    const bool tcancel = !rs_;
    if (tcancel) g.comm.pf_reset();   // the other ranks are idle: the last call's Join waited for them
    TsComm * c = &g.comm;
    for (size_t k = 0; k < g.workers.size(); ++k) {
        Qwen35 * p = g.ranks[k].get();
        g.job[k] = g.workers[k]->post([f, p, c, k, tcancel] { Close cl{c->pf_arr[k + 1], tcancel}; f(*p); });
    }
    Close c0{g.comm.pf_dec, tcancel};
    return f(*this);
}

void Qwen35::ts_sum(float * x, size_t n) {
    if (!comm_ || rs_) return;   // row split: x is whole already
    comm_->sum(ts_rank_, x, n, st_);
    q8_src_ = nullptr;
}

const float * Qwen35::ts_h(const float * h, size_t n) {
    if (!comm_) return h;
    float * d = ts_hin_.as<float>();
    if (ts_rank_ == 0) G9_CK(hipMemcpyAsync(d, h, n * 4, hipMemcpyDeviceToDevice, st_));
    else G9_CK(hipMemsetAsync(d, 0, n * 4, st_));   // never reads the caller's pointer (rank 0's card)
    comm_->sum(ts_rank_, d, n, st_);
    return d;
}

void Qwen35::set_pos_off(int o) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.set_pos_off(o); }); return; }
    pos_off_ = o;
}

void Qwen35::set_n_past(int n) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.set_n_past(n); }); return; }
    n_past_ = n; last_n_ = 0;
    if (kvh_) kvh_rewind(n);
}

// Only the standard MMQ items prefill has an R11 reader. Match launch_mmqk's tune precedence.
static bool q4_r11_mmq_ok(const V4Layout & v) {
    static const int kq = getenv("G9_MMQ_KQ") ? atoi(getenv("G9_MMQ_KQ")) : 0;
    const int tk = tune_get(TUNE_MMQ_K, v.type, v.N, v.K);
    return (tk >= 0 ? tk : kq) != 1;
}

// Opt in a whole layer at a time, before the one and only upload. Never repack shared or draft weights.
static std::set<std::string> q4_r11_names(const GGUFFile & f, const QwenConfig & c) {
    std::set<std::string> names;
    const char * flag = getenv("G9_R11_PACK");
    const int E = c.n_embd, F = c.expert_ff, ne = c.n_expert;
    if (!flag || strcmp(flag, "1") || !c.qwen4 || !c.moe || c.gate_up_merged || c.n_expert_used != 8 ||
        E != Q4_E || F != 512 || c.shexp_ff != F || ne < 8 || getenv("G9_MOE_LOOP") ||
        (getenv("G9_MOE_FUSE") && !atoi(getenv("G9_MOE_FUSE"))) || (getenv("G9_MOE_MMQ") && !atoi(getenv("G9_MOE_MMQ")))) return names;
    auto fits = [](const TensorInfo & t, int k, int n, int m) {
        if (t.ne[0] != k || t.ne[1] != n || t.ne[2] != m || t.ne[3] != 1) return false;
        const V4Layout v = weight_layout(t);
        if (v.row || v.rem || v.n_rg != n / 64) return false;
        if (m == 1) return t.type == GGML_TYPE_Q8_0;
        return mv_mmq_cols(DevMat{v, nullptr}) > 0 && q4_r11_mmq_ok(v);
    };
    for (int i = 0; i < c.n_layer; ++i) {
        const auto & g = f.at(L(i, "ffn_gate_exps.weight")), & u = f.at(L(i, "ffn_up_exps.weight")), & d = f.at(L(i, "ffn_down_exps.weight"));
        if (g.type != u.type || !(g.type == GGML_TYPE_Q4_K || g.type == GGML_TYPE_Q5_K) ||
            !(d.type == GGML_TYPE_Q5_K || d.type == GGML_TYPE_Q6_K)) continue;
        if (!fits(g, E, F, ne) || !fits(u, E, F, ne) || !fits(d, F, E, ne) ||
            !fits(f.at(L(i, "ffn_gate_shexp.weight")), E, F, 1) || !fits(f.at(L(i, "ffn_up_shexp.weight")), E, F, 1) ||
            !fits(f.at(L(i, "ffn_down_shexp.weight")), F, E, 1)) continue;
        names.insert({g.name, u.name, d.name});
    }
    return names;
}

// packed fp16 matvecs (mv_gfx900.h, G9_MV_PK16) for the blocks' K-quant matrices of a dense model: ROW rows go to the v4 layout after
// the load. The matrices' own layout then says which path serves them, at every width (decode, forward_n, decode_batch, drafts)
#ifdef G9_GFX900
static void pk16_load(const GGUFFile & f, const Weights & w, const QwenOptions & o) {
    if (!pk16_on(o.load_mtp)) return;
    hipStream_t s;
    G9_CK(hipStreamCreate(&s));
    DevBuf tmp;
    for (auto & t : f.tensors()) {
        if (t.name.rfind("blk.", 0) != 0) continue;
        if (const DevMat * W = w.find_mat(t.name)) pk16_relayout(const_cast<DevMat &>(*W), tmp, s);
    }
    G9_CK(hipStreamDestroy(s));
}
static bool pk16_use(const QwenConfig & c, const QwenOptions & o, bool rs, const DevMat & W) { return !rs && !c.moe && !c.qwen4 && pk16_on(o.load_mtp) && pk16_ok(W); }
static void q35_pk16_mv(const Pk16Job * j, int n, const float * x, int64_t xs, int nt, hipStream_t s) { pk16_mv(j, n, x, xs, nt, s); }
static void q35_pk16_drop(hipStream_t s) { pk16_drop(s); }
#else
static void pk16_load(const GGUFFile &, const Weights &, const QwenOptions &) {}
static bool pk16_use(const QwenConfig &, const QwenOptions &, bool, const DevMat &) { return false; }
static void q35_pk16_mv(const Pk16Job *, int, const float *, int64_t, int, hipStream_t) {}
static void q35_pk16_drop(hipStream_t) {}
#endif

void Qwen35::q4_load_router_bf16(const GGUFFile & f, int nl_total, int lo, int hi, bool include_mtp, int fixed_dev) {
    const Q4VramTightCfg vcfg = Q4VramTightCfg::from_env();
    if (!vcfg.router_bf16 || !c_.qwen4 || !c_.moe || c_.n_embd != Q4_E || c_.n_expert != 256) return;
    const int E = c_.n_embd, NE = c_.n_expert;
    if ((int) q4_rb16_.size() < nl_total) q4_rb16_.resize((size_t) nl_total, nullptr);
    const size_t layer_b = q4_router_bf16_layer_bytes(NE, E);
    std::map<int, std::vector<std::pair<int, std::vector<uint8_t>>>> by_dev;
    std::vector<float> wf((size_t) NE * E), wsf((size_t) E);
    auto read_f32 = [&](const TensorInfo & t, float * dst, size_t n) -> bool {
        if ((size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]) != n) return false;
        const uint8_t * src = f.data(t);
        if (t.type == GGML_TYPE_F32) { std::memcpy(dst, src, n * 4); return true; }
        const auto * tr = ggml_get_type_traits(t.type);
        if (!tr || !tr->to_float) return false;
        tr->to_float(src, dst, (int64_t) n);
        return true;
    };
    int packed_n = 0;
    for (int il = 0; il < nl_total; ++il) {
        const bool in_trunk = il >= lo && il < hi;
        const bool in_mtp = include_mtp && il >= c_.n_layer;
        if (!in_trunk && !in_mtp) continue;
        const std::string wn = L(il, "ffn_gate_inp.weight");
        const std::string wsn = L(il, "ffn_gate_inp_shexp.weight");
        const TensorInfo * tw = f.find(wn), * tws = f.find(wsn);
        if (!tw || !tws) continue;
        if (tw->ne[0] != E || tw->ne[1] != NE || tws->ne[0] != E) continue;
        if (!read_f32(*tw, wf.data(), (size_t) NE * E) || !read_f32(*tws, wsf.data(), (size_t) E)) continue;
        std::vector<uint8_t> packed(layer_b, 0u);
        if (!q4_pack_router_bf16_host(wf.data(), wsf.data(), NE, E, (uint32_t *) packed.data())) continue;
        q4_rb16_skip_.insert(wn);
        const int dev = fixed_dev >= 0 ? fixed_dev : (split_ ? owner(il) : -1);
        by_dev[dev].push_back({il, std::move(packed)});
        ++packed_n;
    }
    for (auto & kv : by_dev) {
        DevScope ds(kv.first);
        const size_t total = kv.second.size() * layer_b;
        DevBuf arena;
        arena.alloc(total);
        uint8_t * base = arena.as<uint8_t>();
        for (size_t i = 0; i < kv.second.size(); ++i) {
            const int il = kv.second[i].first;
            uint8_t * dst = base + i * layer_b;
            G9_CK(hipMemcpy(dst, kv.second[i].second.data(), layer_b, hipMemcpyHostToDevice));
            q4_rb16_[il] = (const uint4 *) dst;
        }
        q4_rb16_arenas_.push_back(std::move(arena));
    }
    if (packed_n > 0 && !ts_rank_) {
        const double fp32_mb = (double) ((size_t) packed_n * NE * E * 4) / (1024.0 * 1024.0);
        const double bf16_mb = (double) ((size_t) packed_n * layer_b) / (1024.0 * 1024.0);
        fprintf(stderr, "qwen4: G9_Q4_ROUTER_BF16=1: %d layers loaded directly as packed BF16 (%.1f MiB vs %.1f MiB FP32 + lazy copy; 0.0 ULP exact)\n",
                packed_n, bf16_mb, fp32_mb);
    }
}

Qwen35::Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o) : Qwen35(f, c, o, nullptr) {}

Qwen35::Qwen35(const GGUFFile & f, const QwenConfig & c0, const QwenOptions & o, const TsRankArg * peer_of) : f_(f), c_(qwen_slice(f, c0)), o_(o) {
    const bool kv_rotor_req = !o.kv_q8 && getenv("G9_KV") && !strcmp(getenv("G9_KV"), "rotor4");
    if (kv_rotor_req) {
        if (c0.head_dim != 128 && c0.head_dim != 256)
            throw std::runtime_error("qwen35: G9_KV=rotor4 requires head_dim 128 or 256");
        if (c0.qwen4 && (c0.head_dim != 256 || !c0.n_head_kv || c0.n_head / c0.n_head_kv != 8))
            throw std::runtime_error("qwen4: G9_KV=rotor4 requires head_dim 256 and GQA ratio 8");
        if (!c0.qwen4 && (o.kv_host || qsa_kv_host_env()))
            throw std::runtime_error("qwen35: G9_KV=rotor4 with host KV is only supported on Qwen4");
        if (!c0.qwen4) {
            if (const char * rse_ = getenv("G9_RSPLIT"); rse_ && *rse_)
                throw std::runtime_error("qwen35: G9_KV=rotor4 is not supported with G9_RSPLIT on non-Qwen4; use 1-card or G9_TSPLIT");
        }
    }
    const char * tse = getenv("G9_TSPLIT"), * rse = getenv("G9_RSPLIT");
    if (rse && *rse) {
        if (tse && *tse) throw std::runtime_error("G9_RSPLIT and G9_TSPLIT exclude each other");
        if (!c0.qwen4 && (c0.moe || !getenv("G9_RSPLIT_DENSE"))) throw std::runtime_error("row split (G9_RSPLIT): Qwen4 only");   // G9_RSPLIT_DENSE: Qwen3.8-27B, unfinished (long prompts and speed untested)
        rs_ = true; tse = rse;
    }
    if (peer_of) {
        comm_ = peer_of->comm; ts_rank_ = peer_of->rank; ts_dev_ = peer_of->dev; rs_ = peer_of->rs;
        G9_CK(hipSetDevice(ts_dev_));
    } else if (tse && *tse) {
        int nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        // the tensor split also takes a,a (both halves on one card, for testing) without G9_ALLOW_DUP_DEVS, as the fit check does
        const std::vector<int> devs = parse_card_list(rs_ ? "G9_RSPLIT" : "G9_TSPLIT", tse, nd, !rs_ && std::count(tse, tse + strlen(tse), ',') == 1);
        const int a = devs[0], b = devs[1], n = (int) devs.size();
        // its kernels exchange two halves inside a launch: another number of cards, or one card twice, would wait for ever
        if (rs_ && (n != 2 || a == b)) throw std::runtime_error("row split (G9_RSPLIT=" + std::string(tse) + "): two different cards in this version; for more cards use "
                                                                "the layer split G9_SPLIT=0,1,2[,..]");
        if (const char * sp = getenv("G9_SPLIT"); sp && *sp) throw std::runtime_error("G9_TSPLIT and G9_SPLIT exclude each other");
        if (!rs_ && !o.mtp_path.empty()) throw std::runtime_error("tensor split: a separate drafter file is not supported yet");
        if (!rs_ && o.n_slots > 4)   // 2.0: tested to 4 slots (8 did not start)
            throw std::runtime_error("tensor split (G9_TSPLIT): at most 4 slots (SLOTS / --slots); for more, use the layer split G9_SPLIT=1,0");
        if (c0.qwen4 && !rs_)   // 2.0: with 2+ slots the batched path gives replies that differ from solo ones (8 slots: errors); with one
                        // slot it is slower than one card. Fix planned for 2.0.1 (plans/tsplit-2.0.1.md).
            throw std::runtime_error("tensor split (G9_TSPLIT) is not supported on Qwen4 in this version; for two cards, "
                                     "including two 16 GB cards, use the layer split: G9_SPLIT=1,0 (docs/multi-gpu.md)");
        (void) (rs_ ? rs_config(c0) : ts_config(c0, n));   // refuses what does not divide before the exchange buffers are made
        ts_ = std::make_unique<TsGroup>(devs);
        comm_ = &ts_->comm; ts_rank_ = 0; ts_dev_ = a;
        if (rs_) fprintf(stderr, "g9: row split: half of the heads and of every %s rows on card %d, half on card %d, the rest on both\n", c0.moe ? "expert's" : "feed-forward matrix's", a, b);
        else if (n == 2) fprintf(stderr, "g9: tensor split: half of every layer on card %d and half on card %d\n", a, b);
        else {
            std::string l;
            for (int d : devs) l += (l.empty() ? "" : ", ") + std::to_string(d);
            fprintf(stderr, "g9: tensor split: 1/%d of every layer on each of cards %s, the head on card %d%s\n", n, l.c_str(), a,
                    ts_->comm.many->host_sync() ? " (the sums on the CPU: for testing, slow)" : "");
        }
    }
    if (comm_) c_ = rs_ ? rs_config(c0) : ts_config(c0, comm_->n);
    g_ac_mul = rs_ ? 2 : 1;
    const QwenConfig & c = c_;
    if (const char * sp = getenv("G9_SPLIT"); sp && *sp && !comm_) {
        int nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        const SplitSpec s = parse_pipeline_spec(sp, nd);
        const int S = (int) s.devs.size(), n = c.n_layer, lo = c.qwen4 ? std::max(1, c.ple_layer + 1) : 1;
        cuts_ = s.cuts;
        for (int i = 0; s.cuts.empty() && i < S - 1; ++i) cuts_.push_back(std::max((i + 1) * n / S, lo + i));   // even parts (the fit check writes better ones)
        const std::string what = "G9_SPLIT=" + std::string(sp) + ": ";
        if (cuts_.back() >= n) throw std::runtime_error(what + (s.cuts.empty() ? "the model's " + std::to_string(n) + " layers are too few for " + std::to_string(S) + " cards"
                                                                               : "the last card's first layer must be under " + std::to_string(n)));
        // the first stage has the PLE layer: its n-gram rows, its conv history and the matrices on them
        if (cuts_[0] < lo) throw std::runtime_error("split: K must be past the PLE layer " + std::to_string(c.ple_layer));
        std::string l;
        for (int i = 0; i < S; ++i) {
            stages_.push_back(std::make_unique<Stage>());
            Stage & T = *stages_.back();
            T.dev = s.devs[i]; T.lo = i ? cuts_[i - 1] : 0; T.hi = i < S - 1 ? cuts_[i] : n;
            for (int j = 0; j < i; ++j) if (s.devs[j] == T.dev) card_shared = true;   // two stages' streams on one card (testing): they may run at once
            l += (i ? ", " : "") + std::to_string(T.lo) + "-" + std::to_string(T.hi - 1) + (i < S - 1 ? "" : " and the head") + " on card " + std::to_string(T.dev);
        }
        stage_ = home_ = S - 1; split_ = cuts_.back(); dev_home_ = stages_.back()->dev;
        G9_CK(hipSetDevice(dev_home_));
        fprintf(stderr, "g9: layer split: layers %s\n", l.c_str());
    }
    if (o.reader) st_ = stream_own_queue(0);
    else G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    wait_arm();   // a deadline for the kernels whose blocks wait for each other (wait_limit.h)
    for (auto & sg : stages_) { if (sg) { DevScope ds(sg->dev); wait_arm(); } }
    G9_CK(hipGetDevice(&coop_dev_));
    q4_coop_warmup();
    fuse_ = getenv("G9_NO_FUSE") == nullptr;
    emb_ = &f.at("token_embd.weight");
    const TensorInfo * out_t = f.find("output.weight");
    const bool tied = out_t == nullptr;
    ts_lm_ = comm_ && !rs_ && !tied && ts_lm_on() && ts_lm_div(c0.n_vocab, comm_->n) && out_t->ne[1] == c0.n_vocab;
    v_loc_ = ts_lm_ ? c0.n_vocab / comm_->n : c0.n_vocab;
    v_off_ = ts_lm_ ? (int64_t) ts_rank_ * v_loc_ : 0;
    if (ts_lm_ && ts_rank_ == 0) {
        if (comm_->many) for (int r = 1; r < comm_->n; ++r) comm_->many->open_channel(r, 0);
        fprintf(stderr, "g9: tensor split: output.weight sharded across %d cards (%lld rows/card, G9_TS_LM=1)\n", comm_->n, (long long) v_loc_);
    }
    const int n_trunk = c.n_layer;
    // --mtp-file: the MTP block from another GGUF; it replaces a built-in one (the trunk's blk.<n_layer> is then not loaded)
    const bool ext_head = o.load_mtp && c.has_mtp && !o.mtp_path.empty();
    const bool drafter = o.load_mtp && !o.mtp_path.empty();
    // MTP verify runs on the default layout (multi-column v4 kernels, ROW with auto rows a block): faster than the
    // all-ROW layout the fork used for MTP (UD d1 49.0 vs 45.2 tok/s), and plain decode keeps its best layout.
    // G9_MULTI=1 restores the all-ROW layout.
    mv_set_multi(((o.load_mtp && c.has_mtp) || drafter) && getenv("G9_MULTI") && atoi(getenv("G9_MULTI")));
    mv_set_mmq_k(c.moe);   // K-quant experts: MMQ items in prefill (G9_MMQ_K=0: the items matvec)
    {   // per-model kernel choices (g9-lab sweep): G9_TUNE=file, else <exe dir>/../tune or ../../tune /<model stem>.tune; G9_TUNE= skips
        std::string tp;
        const char * e = getenv("G9_TUNE");
        if (e) tp = e;
        else {
            std::string stem = f.path().substr(f.path().rfind('/') + 1);
            const size_t of = stem.rfind("-of-");
            if (of != std::string::npos && of >= 6) stem.erase(of - 6);
            else if (stem.size() > 5 && stem.compare(stem.size() - 5, 5, ".gguf") == 0) stem.erase(stem.size() - 5);
            char exe[4096];
            const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
            if (n > 0) {
                std::string d(exe, (size_t) n);
                d.erase(d.rfind('/'));
                for (const char * up : {"/../tune/", "/../../tune/"}) {   // build/bin -> <repo>/tune
                    tp = d + up + stem + ".tune";
                    if (access(tp.c_str(), R_OK) == 0) break;
                }
            }
        }
        if (!tp.empty()) {
            const int n = tune_load(tp);
            if (n >= 0) fprintf(stderr, "g9: tune %s: %d entries\n", tp.c_str(), n);
            else fprintf(stderr, "g9: no tune table loaded (built-in kernel choices)\n");
        }
    }
    auto is_mat = [&](const TensorInfo & t) { return qwen35_is_mat(t, c.qwen4); };
    // the stage before home that holds t, -1: none (home's, or no layer split)
    auto far_stage = [&](const TensorInfo & t) {
        if (!split_ || t.name.rfind("blk.", 0) != 0) return -1;
        const int b = slice_index(std::stoi(t.name.substr(4)));
        return b >= 0 && b < split_ ? stage_of(b) : -1;
    };
    std::function<TensorSlice(const TensorInfo &)> cut;
    if (comm_) cut = [&](const TensorInfo & t) { return rs_ ? rs_slice(c0, t) : ts_slice(c0, t, comm_->n); };
    // G9_LOAD_CHECK: a matrix of a type with no decode or prefill kernel is an error now, not at the first prompt
    auto kernel_check = [&](const GGUFFile & g, const std::function<bool(const TensorInfo &)> & used) {
        if (!load_checks() || o.share) return;
        for (auto & t : g.tensors()) {
            if (!is_mat(t) || !used(t)) continue;
            const std::string why = matrix_kernel_gap(t);
            if (!why.empty()) throw std::runtime_error("qwen35: " + t.name + " (" + ggml_type_name(t.type) + ", " + g.path() + "): " + why +
                                                       " in this version (G9_LOAD_CHECK=0 loads it anyway)");
        }
    };
    // The dedicated decision head owns these tensors, never the Qwen trunk.
    auto clef_head = [&](const TensorInfo & t) {
        return f.arch() == "clef2" && (t.name.rfind("decision.",0)==0 ||
            t.name.rfind("dec.blk.",0)==0 || t.name=="token_types.weight");
    };
    kernel_check(f, [&](const TensorInfo & t) {
        if (clef_head(t)) return false;
        if (t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight") return false;
        const int b = t.name.rfind("blk.", 0) == 0 ? slice_index(blk_index(t.name)) : -1;
        return !(t.name.rfind("blk.", 0) == 0 && (b < 0 || ((!o.load_mtp || ext_head) && b >= n_trunk)));
    });
    const bool ec_asked = c.qwen4 && c.moe && !o.share && !split_ && (!comm_ || rs_) && exp_cache_cfg().enabled();
    // merged gate / up experts run on layer_moe, whose kernels count no hits: such a file loads whole
    const bool use_exp_cache = ec_asked && !c.gate_up_merged;
    if (ec_asked && !use_exp_cache && !ts_rank_)
        fprintf(stderr, "exp_cache: off: this file has merged gate / up experts (ffn_gate_up_exps), which the cache does not support; every expert goes to VRAM\n");
    auto is_ec_tensor = [&](const TensorInfo & t) {
        if (!use_exp_cache || t.name.rfind("blk.", 0) != 0) return false;
        const int b = slice_index(blk_index(t.name));
        if (b < 0 || b >= n_trunk) return false;
        return t.name.find(".ffn_gate_exps.weight") != std::string::npos ||
               t.name.find(".ffn_up_exps.weight") != std::string::npos ||
               t.name.find(".ffn_down_exps.weight") != std::string::npos;
    };
    const Q4VramTightCfg vtight = Q4VramTightCfg::from_env();
    std::function<V4Layout(const TensorInfo &)> hc_layout_fn;
    if (c.qwen4 && vtight.hc_compact) {
        hc_layout_fn = [](const TensorInfo & t) -> V4Layout {
            if (t.name.find("hc_attn_down_inject.weight") != std::string::npos ||
                t.name.find("hc_ffn_down_inject.weight") != std::string::npos)
                return row_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]);
            return weight_layout(t);
        };
        if (!ts_rank_) fprintf(stderr, "qwen4: G9_Q4_HC_COMPACT=1: storing hc_*_down_inject in compact ROW layout (-40.8 MiB/card vs 64-row padded v4)\n");
    }
    if (o.share) {
        w_.share(o.share->w_);
        q4_rb16_ = o.share->q4_rb16_;
        q4_rb16_skip_ = o.share->q4_rb16_skip_;
    } else {
        q4_load_router_bf16(f, std::max(c.n_layer_all, c.n_layer + (drafter ? 1 : 0)), 0, c.n_layer, o.load_mtp && !ext_head, -1);
        w_.load(f, is_mat,
            [&](const TensorInfo & t) {
                if (ts_rank_ > 0 && !rs_ && (t.name == "token_embd.weight" || (t.name == "output.weight" && !ts_lm_))) return true;   // the head: rank 0 unless sharded (G9_TS_LM)
                if (t.name == "token_embd.weight") return !tied;
                if (clef_head(t)) return true;
                if (t.name == "per_layer_token_embd.weight") return true;   // qwen4exp n-gram table: host mmap (a split model's file 2)
                if (is_ec_tensor(t)) return true;   // loaded into ExpCache after KV / scratch sizing
                if (!q4_rb16_skip_.empty() && q4_rb16_skip_.count(t.name)) return true;   // loaded directly as packed BF16 (G9_Q4_ROUTER_BF16=1)
                if (t.name.rfind("blk.", 0) == 0) {   // G9_LAYERS: a block outside the slice is not loaded
                    const int b = slice_index(std::stoi(t.name.substr(4)));
                    if (b < 0 || ((!o.load_mtp || ext_head) && b >= n_trunk)) return true;   // ext_head: --mtp-file replaces the built-in head
                }
                return far_stage(t) >= 0;
            }, true, cut, ts_rank_, (split_ || comm_ || use_exp_cache) ? std::set<std::string>{} : q4_r11_names(f, c), hc_layout_fn, comm_ ? comm_->n : 2);
    }
    for (int s = 0; s < home_; ++s) {
        DevScope d(stages_[s]->dev);
        stages_[s]->w.load(f, is_mat, [&](const TensorInfo & t) {
            if (!q4_rb16_skip_.empty() && q4_rb16_skip_.count(t.name)) return true;
            return far_stage(t) != s;
        }, true, nullptr, 0, {}, hc_layout_fn);
    }
    lm9_load(o.share);
    if (!o.share && !c.moe && !c.qwen4 && !rs_) {   // G9_MV_PK16 (a shared instance copies the layouts, the matrices are the same)
        pk16_load(f, w_, o);
        for (int s = 0; s < home_; ++s) { DevScope d(stages_[s]->dev); pk16_load(f, stages_[s]->w, o); }
    }
    for (int s = 0; s <= home_; ++s) {   // home_ 0: one card, the current one
        DevScope ds(split_ ? stages_[s]->dev : -1);
        const int sig = c.qwen4 ? 1 : 0;
        G9_CK(hipMemcpyToSymbol(HIP_SYMBOL(g9_gdn_sig), &sig, sizeof(int)));
    }
    if (c.qwen4) {
        for (int il = 0; il < c.n_layer; ++il) {   // merged GDN tensors -> the names layer_gdn* read (row views, no copy)
            if (!c.is_recr[il]) continue;
            Weights & W = split_ && il < split_ ? stages_[stage_of(il)]->w : w_;
            W.add_row_view(L(il, "attn_qkv_gate.weight"), L(il, "attn_qkv.weight"), 0, c.conv_dim());
            W.add_row_view(L(il, "attn_qkv_gate.weight"), L(il, "attn_gate.weight"), c.conv_dim(), c.ssm_inner);
            W.add_row_view(L(il, "ssm_beta_alpha.weight"), L(il, "ssm_beta.weight"), 0, c.ssm_v_heads);
            W.add_row_view(L(il, "ssm_beta_alpha.weight"), L(il, "ssm_alpha.weight"), c.ssm_v_heads, c.ssm_v_heads);
        }
        if (c.ple_layer >= 0 && !(pemb_t_ = f.find("per_layer_token_embd.weight"))) {   // the n-gram table: its own file
            std::vector<std::string> cand;
            if (!o.ple_path.empty()) cand.push_back(o.ple_path);
            else if (getenv("G9_PLE")) cand.push_back(getenv("G9_PLE"));
            else {   // split siblings <stem>-0000k-of-0000n.gguf
                const std::string & p = f.path();
                const size_t at = p.rfind("-of-");
                if (at != std::string::npos && at >= 5)
                    for (int k = 1; k <= 9; ++k) {
                        std::string q = p;
                        q.replace(at - 5, 5, std::to_string(100000 + k).substr(1));
                        if (q != p) cand.push_back(q);
                    }
            }
            for (auto & q : cand) {
                FILE * fp = fopen(q.c_str(), "rb");
                if (!fp) continue;
                fclose(fp);
                pf_ = std::make_unique<GGUFFile>();
                pf_->open_part(q);
                if ((pemb_t_ = pf_->find("per_layer_token_embd.weight"))) break;
                pf_.reset();
            }
            if (!pemb_t_) {
                std::string tried;
                for (auto & q : cand) tried += (tried.empty() ? "" : ", ") + q;
                throw std::runtime_error("qwen4: no per_layer_token_embd (QwenOptions::ple_path, G9_PLE): the model's n-gram table "
                                         "was not found (looked in: " + (tried.empty() ? std::string("nothing") : tried) +
                                         "). Put it next to the model as its <stem>-0000k-of-0000N.gguf file, or pass "
                                         "G9_PLE=/path/to/table.gguf");
            }
        }
        if (pemb_t_ && (pemb_t_->ne[0] != c.ple_dim || !ggml_get_type_traits(pemb_t_->type)->to_float))
            throw std::runtime_error("qwen4: per_layer_token_embd row width / type");
        if (pemb_t_) check_ple_table(c, *pemb_t_, pf_ ? pf_->path() : f.path());   // every row the heads read is in it
        if (pemb_t_) fprintf(stderr, "qwen4: n-gram table %s, %.2f GB (host mmap)\n", pf_ ? pf_->path().c_str() : f.path().c_str(), pemb_t_->nbytes / 1e9);
        if (pemb_t_ && getenv("G9_PLE_LOCK") && atoi(getenv("G9_PLE_LOCK")) != 0) {   // keep it in RAM: no prompt waits for the disk again
            const auto t0 = std::chrono::steady_clock::now();
            const uintptr_t a = (uintptr_t) (pf_ ? *pf_ : f).data(*pemb_t_), a0 = a & ~(uintptr_t) 4095;
            const bool ok = mlock((const void *) a0, a + pemb_t_->nbytes - a0) == 0;
            fprintf(stderr, ok ? "qwen4: n-gram table locked in RAM (%.1f s)\n" : "qwen4: the n-gram table could not be locked in RAM (G9_PLE_LOCK): start the container with --ulimit memlock=-1, and leave it %.0f GB of RAM\n",
                    ok ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() : pemb_t_->nbytes / 1e9);
        }
    }
    const int hd = c.head_dim;
    kvq8_ = o.kv_q8 || (getenv("G9_KV") && !strcmp(getenv("G9_KV"), "q8_0"));
    kv_rotor_ = kv_rotor_req;
    if (kvq8_ && (c.head_dim != 256 || c.n_head / c.n_head_kv > 8)) throw std::runtime_error("qwen35: q8_0 KV needs head_dim 256, gqa <= 8");
    if (kv_rotor_ && (!c.n_head_kv || c.n_head % c.n_head_kv != 0)) throw std::runtime_error("qwen35: G9_KV=rotor4 requires n_head divisible by n_head_kv");
    kv_rb_ = kv_rotor_ ? (int64_t) kv_rotor_row_bytes(KvQuantType::ROTOR4, c.head_dim) : kvq8_ ? 16 + c.head_dim : 2 * c.head_dim;
    const size_t kvr_win = kv_rotor_ ? (size_t) (kvr_p_.n_sink + kvr_p_.n_ring) * c.n_head_kv * hd * 2 : 0;
    if (kv_rotor_ && !peer_of) {
        if (c.qwen4)
            fprintf(stderr, "qwen4: G9_KV=rotor4 active (%lld B/row, %.2fx vs f16; %s%s, fp16 window %d sink + %d recent / %d ring)\n",
                    (long long) kv_rb_, (2.0 * c.head_dim) / (double) kv_rb_,
                    (o.kv_host || qsa_kv_host_env()) ? "host-KV + VRAM cache" : "in-VRAM", rs_ ? ", rsplit" : "", kvr_p_.n_sink, kvr_p_.n_recent, kvr_p_.n_ring);
        else
            fprintf(stderr, "qwen35: G9_KV=rotor4 active (%lld B/row, %.2fx vs f16; fp16 window %d sink + %d recent / %d ring)\n",
                    (long long) kv_rb_, (2.0 * c.head_dim) / (double) kv_rb_, kvr_p_.n_sink, kvr_p_.n_recent, kvr_p_.n_ring);
    }
    const int nl = std::max(c.n_layer_all, c.n_layer + (drafter ? 1 : 0));
    if (o.reader && (!o.share || split_ || comm_)) throw std::runtime_error("qwen35: a reader shares another instance's weights on one card");
    const size_t kvr = o.reader ? 1 : qsa_kv_rows(c, o);   // a reader works on lent slots
    kv_k_.resize(nl); kv_v_.resize(nl); kv_kf_.resize(nl); kv_vf_.resize(nl); ssm_.resize(nl); conv_.resize(nl);
    if (drafter) {   // only blk.<n_layer> (the nextn block); embedding and LM head come from the trunk
        mf_ = std::make_unique<GGUFFile>();
        mf_->open(o.mtp_path);
        const std::string pre = L(c.n_layer, "");
        if (!mf_->find(pre + "nextn.eh_proj.weight")) throw std::runtime_error("qwen35: " + o.mtp_path + " has no " + pre + "nextn block");
        kernel_check(*mf_, [&](const TensorInfo & t) { return t.name.rfind(pre, 0) == 0; });
        if (o.share) mw_.share(o.share->mw_);
        else {
            q4_load_router_bf16(*mf_, nl, c.n_layer, c.n_layer, true, -1);
            mw_.load(*mf_, is_mat,   // the trunk rule (qwen4: the router and the hc norm gammas are arrays)
                 [&](const TensorInfo & t) {
                     if (t.name.rfind(pre, 0) != 0) return true;
                     if (!q4_rb16_skip_.empty() && q4_rb16_skip_.count(t.name)) return true;
                     return false;
                 }, true,
                 rs_ ? cut : std::function<TensorSlice(const TensorInfo &)>(), ts_rank_, {}, hc_layout_fn);
        }
        kv_k_[c.n_layer].alloc(kvr * c.n_head_kv * kv_rb_);
        kv_v_[c.n_layer].alloc(kvr * c.n_head_kv * kv_rb_);
        if (kvr_win) { kv_kf_[c.n_layer].alloc(kvr_win); kv_vf_[c.n_layer].alloc(kvr_win); }
    }
    for (int il = 0; il < c.n_layer_all; ++il) {
        DevScope ds(owner(il));
        if (!c.is_recr[il]) {
            if (il >= c.n_layer && (!o.load_mtp || drafter)) continue;   // drafter: its KV is allocated with mw_
            kv_k_[il].alloc(kvr * c.n_head_kv * kv_rb_);
            kv_v_[il].alloc(kvr * c.n_head_kv * kv_rb_);
            if (kvr_win) { kv_kf_[il].alloc(kvr_win); kv_vf_[il].alloc(kvr_win); }
        } else {
            ssm_[il].alloc((size_t) c.ssm_v_heads * c.ssm_state * c.ssm_state * 4);
            conv_[il].alloc((size_t) c.conv_dim() * (c.ssm_conv - 1) * 4 * 2);   // ping-pong halves (k_gdn_head; the old path uses half 0)
        }
    }
    const size_t E = c.n_embd, F = c.n_ff, NM = std::max((int) NMAX, (int) VMAX);
    for (int il = 0; il < c.n_layer; ++il) n_recr_ += c.is_recr[il] ? 1 : 0;
    mtp_on_ = (o.load_mtp && c.has_mtp) || drafter;
    attn_old_ = !kvq8_ && !kv_rotor_ && (getenv("G9_ATTN_OLD") != nullptr || c.head_dim != 256 || c.n_head / c.n_head_kv > 8);
    const size_t ap_nch = kv_rotor_ ? std::max<size_t>((size_t) attn_nch(), (size_t) KV_ROTOR_MAX_CHUNKS) : (size_t) attn_nch();
    qsa_dense_ = c.qwen4 && getenv("G9_QSA_DENSE") && atoi(getenv("G9_QSA_DENSE"));
    const bool qsa_will_on = c.qwen4 && c.idx_pool > 0 && o.n_ctx > (c.idx_topk + c.idx_pool - 1) && !qsa_dense_ && !(getenv("G9_QSA") && atoi(getenv("G9_QSA")) == 0);
    const bool idx_will_on = c.qwen4 && c.idx_pool > 0 && (qsa_will_on || (getenv("G9_QSA_IDX") && atoi(getenv("G9_QSA_IDX"))));
    const bool kvh_will_on = qsa_will_on && (o.kv_host || qsa_kv_host_env());
    const size_t qsa_qg_v = (size_t) qsa_group();
    const int rd_env = getenv("G9_QSA_RD") ? std::max(0, atoi(getenv("G9_QSA_RD"))) : 512;
    const size_t qsa_ag_v = (kvq8_ || kv_rotor_ || rd_env == 0) ? 0u : (kvh_will_on ? qsa_qg_v : (size_t) std::max(rd_env, (int) qsa_qg_v));
    auto make_q4_spec = [&](size_t nb_v, size_t pm_v) {
        Q4ScratchSpec sp{};
        sp.NB = nb_v; sp.pm = pm_v; sp.NM = NM; sp.BMAX = BMAX;
        sp.E = E; sp.HW = c.hcw(); sp.hc = (size_t) c.hc; sp.hc_rank = (size_t) c.hc_rank;
        sp.F = F; sp.FX = (size_t) c.expert_ff; sp.K_exp = (size_t) c.n_expert_used; sp.n_expert = (size_t) c.n_expert;
        sp.conv_dim = (size_t) c.conv_dim(); sp.ssm_inner = (size_t) c.ssm_inner; sp.key_dim = (size_t) c.key_dim();
        sp.ssm_v_heads = (size_t) c.ssm_v_heads; sp.ssm_state = (size_t) c.ssm_state;
        sp.n_head = (size_t) c.n_head; sp.n_head_kv = (size_t) c.n_head_kv; sp.head_dim = (size_t) hd;
        sp.idx_heads = (size_t) c.idx_heads; sp.idx_dim = (size_t) c.idx_dim; sp.idx_pool = (size_t) c.idx_pool; sp.idx_topk = (size_t) c.idx_topk;
        sp.n_ctx = (size_t) o.n_ctx; sp.ap_nch = ap_nch; sp.qsa_qg = qsa_qg_v; sp.qsa_ag = qsa_ag_v;
        sp.rs = rs_; sp.moe = c.moe; sp.gate_up_merged = c.gate_up_merged;
        sp.has_ple = c.ple_layer >= 0; sp.idx_on = idx_will_on; sp.qsa_on = qsa_will_on;
        return sp;
    };
    size_t free0 = 0, tot0 = 0;
    G9_CK(hipMemGetInfo(&free0, &tot0));
    pm_ = getenv("G9_PCHUNK") ? atoi(getenv("G9_PCHUNK")) : o.prefill_chunk;
    if (getenv("G9_PF_MIN")) pf_min_ = atoi(getenv("G9_PF_MIN"));
    if (pm_ > 0 && pm_ <= (int) NMAX) pm_ = 0;
    if (pm_ > 0 && !o.reader && !getenv("G9_PCHUNK")) {   // (a reader keeps the main instance's chunk: the server checked the room) shrink the chunk until its buffers fit
        size_t fr = 0, tot = 0;
        G9_CK(hipMemGetInfo(&fr, &tot));
        if (stages_.size() > 2 || (split_ && stages_[0]->dev == dev_home_))   // every stage makes these buffers: its card's room, shared by the stages on it
            for (auto & T : stages_) {                                        // (two cards: home's alone decides, as it always has)
                DevScope ds(T->dev);
                size_t f1 = 0, t1 = 0;
                G9_CK(hipMemGetInfo(&f1, &t1));
                fr = std::min(fr, f1 / (size_t) std::count_if(stages_.begin(), stages_.end(), [&](const std::unique_ptr<Stage> & x) { return x->dev == T->dev; }));
            }
        if (c.qwen4) {
            const char * fit_chunk = getenv("G9_Q4_FIT_CHUNK");
            const bool single = !split_ && !comm_ && !rs_ && !kvh_will_on &&
                                o.n_slots == 1 && o.dflash_path.empty() && !o.load_mtp;
            const size_t reserve_mb = vtight.vram_tight ? 512 : (single && (!fit_chunk || atoi(fit_chunk)) ? 1024 : 1536);
            int n_attn_cnt = 0;
            for (int il = 0; il < nl; ++il) if (kv_k_[il].n) ++n_attn_cnt;
            const size_t ip_tot = idx_will_on ? q4_ip_total_bytes(n_attn_cnt, o.n_ctx, c.idx_pool, c.idx_dim, qsa_ip_q8_env()) : 0u;
            const bool ip_host_est = q4_should_use_ip_host(vtight.ip_host, kvh_will_on, fr, ip_tot);
            const size_t extra_fix = (idx_will_on && !ip_host_est ? ip_tot : 0u) +
                                     (idx_will_on ? (size_t) n_attn_cnt * (size_t) (kvh_will_on ? 2 * qsa_half(o) : o.n_ctx) * c.idx_dim * 2u : 0u);
            Q4VramTightCfg pcfg = vtight;
            if (split_) pcfg.scratch_alias = false;
            const Q4ChunkBudget cb = q4_choose_prefill_chunk(make_q4_spec((size_t) pm_, (size_t) pm_), pcfg, pm_, fr,
                                                             reserve_mb << 20, mtp_on_, (size_t) c.n_vocab, (size_t) n_recr_, extra_fix);
            pm_ = cb.chosen_pm;
            if (pm_ != o.prefill_chunk || single || vtight.vram_tight)
                fprintf(stderr, "prefill: chunk %d -> %d tokens (free %zu MiB, scratch %zu MiB [%s], dedicated %zu MiB, gemm %zu MiB, reserve %zu MiB)\n",
                        o.prefill_chunk, pm_, fr >> 20, cb.scratch_bytes >> 20, pcfg.scratch_alias ? "aliased" : "unaliased",
                        cb.dedicated_bytes >> 20, cb.gemm_fixed_bytes >> 20, reserve_mb);
        } else {
            const size_t hdz = c.head_dim, row = 4 * (6 * E + c.conv_dim() + 2 * c.ssm_inner + 5 * c.n_head * hdz + 2 * c.n_head_kv * hdz + 3 * F +
                               2 * c.key_dim() + 2 * c.ssm_v_heads * c.ssm_state) + 2 * q8_bytes(std::max<int64_t>(F, 2 * E)) + 2 * (F + 2 * F);
            const size_t mrow = (size_t) c.n_expert_used * c.moe_row_bytes() + c.moe_token_bytes();
            const size_t FW = c.moe ? std::max<size_t>({F, (size_t) c.conv_dim(), (size_t) 2 * c.n_head * hdz}) : F;
            const size_t gslots = vtight.gemm_1slot ? 1u : 2u;
            const size_t fixed = gslots * (2 * FW * E * 2) + (512u << 20) + (size_t) 7 * c.n_expert * c.moe_row_bytes();
            const size_t reserve_mb = vtight.vram_tight ? 512 : 1536;
            while (pm_ > 2 * (int) NMAX && (size_t) pm_ * (row + mrow) + fixed + (reserve_mb << 20) > fr) pm_ /= 2;
            if (pm_ != o.prefill_chunk)
                fprintf(stderr, "prefill: chunk %d -> %d tokens (free %zu MiB, fixed %zu MiB, %zu bytes/token, reserve %zu MiB)\n",
                        o.prefill_chunk, pm_, fr >> 20, fixed >> 20, row + mrow, reserve_mb);
        }
    }
    if (pm_ > 0) gemm_ = std::make_unique<Gemm>(st_, o.reader);
    const size_t NB = std::max<size_t>(std::max<size_t>(NM, BMAX), pm_);   // rows of the token-row buffers
    if (!c.qwen4) { xres_[0].alloc(NB * E * 4); xres_[1].alloc(NB * E * 4); }
    xn_.alloc(NB * E * 4); t_.alloc(NB * E * 4);
    const int64_t QK = std::max<int64_t>({(int64_t) F, 2 * (int64_t) E, (int64_t) c.n_head * hd, c.qwen4 ? (int64_t) c.hcw() : 0});   // qwen4: the mixers' K = hc E
    q8_.alloc(NB * q8_bytes(QK) + 64);
    q8b_.alloc(NB * q8_bytes(QK) + 64);
    co_.alloc(c.conv_dim() * 4);
    go_.alloc(c.ssm_inner * 4);
    rsg_alloc();   // qwen4_rsgdn.inc (G9_RS_GDN_P4)
    beta_.alloc(16 * c.ssm_v_heads * 4); alpha_.alloc(16 * c.ssm_v_heads * 4);   // up to 16 split-K partials
    g_.alloc(c.ssm_v_heads * 4); b_.alloc(c.ssm_v_heads * 4);
    q4_scratch_alias_ = c.qwen4 && !split_ && vtight.scratch_alias;
    if (q4_scratch_alias_) {
        // G9_Q4_SCRATCH_ALIAS=1: 256-byte-aligned phase-aliased scratch arena (fixed device addresses -> 100% HIP-graph safe).
        // Phases 0 (HC mixer), 1 (PLE, excl. pn_), 2a (GDN), 2b (Attn+QSA, sub-aliasing attn_part/qpart), 3 (MoE FFN).
        q4_scratch_plan_ = q4_plan_scratch_arena(make_q4_spec(NB, (size_t) pm_));
        const Q4ScratchPlan & P = q4_scratch_plan_;
        q4_pf_arena_.alloc(P.arena_bytes);
        uint8_t * const ab = q4_pf_arena_.as<uint8_t>();
        auto bind = [&](Q4Buf & b, const Q4Slice & sl) { if (sl.bytes) b.alias(ab, sl.off, sl.bytes); };
        bind(hxn_, P.hxn); bind(hli_, P.hli); bind(hlo2_, P.hlo2); bind(hgate_, P.hgate);
        bind(pemb_, P.pemb); bind(pkey_, P.pkey); bind(pval_, P.pval); bind(pg_, P.pg);
        bind(rsj_, P.rsj);
        bind(qkv_, P.qkv); bind(z_, P.z); bind(gn_, P.gn); bind(gpf_, P.gpf);
        bind(qg_, P.qg); bind(kk_, P.kk); bind(vv_, P.vv); bind(q_, P.q); bind(gate_, P.gate); bind(ao_, P.ao);
        bind(kidx_, P.kidx); bind(qir_, P.qir); bind(qiq_, P.qiq); bind(qsc_, P.qsc); bind(qsel_, P.qsel);
        bind(attn_part_, P.attn_part); bind(qpart_, P.qpart);
        bind(fg_, P.fg); bind(fu_, P.fu); bind(fh_, P.fh);
        if (c.moe) {
            mnb_ = (int) NB;
            mrows_max_ = (int) (NB * c.n_expert_used + (size_t) 7 * c.n_expert);
            bind(mlog_, P.mlog); bind(msel_, P.msel); bind(myq_, P.myq); bind(mg_, P.mg); bind(mu_, P.mu);
            bind(mhq_, P.mhq); bind(mdn_, P.mdn); bind(msh_, P.msh); bind(mrow_, P.mrow);
            moe_check_ = getenv("G9_MOE_CHECK") != nullptr;
        }
        if (!ts_rank_ && !o.reader) {
            constexpr double M = 1024.0 * 1024.0;
            fprintf(stderr, "qwen4: G9_Q4_SCRATCH_ALIAS=1: phase arena %.1f MiB (saved %.1f MiB/card vs %.1f MiB unaliased; P0=%.1f P1=%.1f P2a=%.1f P2b=%.1f P3=%.1f MiB)\n",
                    P.arena_bytes / M, P.saved_bytes / M, P.unaliased_bytes / M,
                    P.phase0_bytes / M, P.phase1_bytes / M, P.phase2a_bytes / M, P.phase2b_bytes / M, P.phase3_bytes / M);
        }
    } else {
        qkv_.alloc(NB * c.conv_dim() * 4);
        z_.alloc(NB * c.ssm_inner * 4); gn_.alloc(NB * std::max(c.ssm_inner, c.n_head * hd) * 4);
        if (rs_) rsj_.alloc(NB * 2 * std::max(c.ssm_inner, c.n_head * hd) * 4);
        qg_.alloc(NB * 2 * c.n_head * hd * 4); kk_.alloc(NB * c.n_head_kv * hd * 4); vv_.alloc(NB * c.n_head_kv * hd * 4);
        q_.alloc(NB * c.n_head * hd * 4); gate_.alloc(NB * c.n_head * hd * 4); ao_.alloc(NB * c.n_head * hd * 4);
        fg_.alloc(NB * F * 4); fu_.alloc(NB * F * 4); fh_.alloc(NB * F * 4);
        if (c.moe) {
            const size_t K = c.n_expert_used, FX = c.expert_ff;
            mnb_ = (int) NB;
            mrows_max_ = (int) (NB * K + (size_t) 7 * c.n_expert);   // a prefill chunk: each expert's rows padded to 8
            mlog_.alloc(NB * c.n_expert * 4);
            msel_.alloc((2 * NB * K + NB) * 4 + 64);
            myq_.alloc(q8_bytes((int64_t) mrows_max_ * E) + 64);
            if (c.gate_up_merged) mg_.alloc((size_t) mrows_max_ * 2 * FX * 4);   // gate_up rows of 2 F
            else { mg_.alloc((size_t) mrows_max_ * FX * 4); mu_.alloc((size_t) mrows_max_ * FX * 4); }
            mhq_.alloc(q8_bytes((int64_t) mrows_max_ * FX) + 64);
            mdn_.alloc((size_t) mrows_max_ * E * 4);
            msh_.alloc(NB * E * 4);
            mrow_.alloc(((size_t) 7 * mrows_max_ + NB * K + 4) * 4);   // + 4 counts (k_moe_group)   // row -> token, slot -> row, 3 item lists (<= 2 mrows_max_ ints each)
            moe_check_ = getenv("G9_MOE_CHECK") != nullptr;
        }
        if (pm_ > 0) gpf_.alloc((size_t) pm_ * (2 * c.key_dim() + 2 * c.ssm_v_heads * c.ssm_state + 2 * c.ssm_v_heads) * 4);   // GDN prefill q k v g out
        attn_part_.alloc(ap_nch * std::max<size_t>(NM, BMAX) * c.n_head * (c.head_dim + 2) * 4);   // k_attn_split(q) / kv_rotor: <= ap_nch chunks
    }
    const size_t log_cols = (ts_lm_ && ts_rank_ > 0) ? (size_t) v_loc_ : (size_t) c.n_vocab;
    logits_.alloc(std::max<size_t>(NM, BMAX) * log_cols * 4);
    const size_t HW = c.qwen4 ? c.hcw() : E;   // an MTP h row
    hbuf_.alloc(NB * HW * 4);
    {   // forward_n / commit scratch: per recurrent layer k / v / gates and the qkv rows of NMAX tokens
        const size_t SV = c.ssm_state, H = c.ssm_v_heads, Hk = c.ssm_k_heads;
        gsv_per_ = NM * (Hk * SV + H * SV + 2 * H); qkvs_per_ = NM * (c.conv_dim() + (c.qwen4 ? c.ssm_inner : 0));
        gsv_.alloc(gsv_per_ * n_recr_ * 4); qkvs_.alloc(qkvs_per_ * n_recr_ * 4);
        nr_home_ = build_commit_table(ssm_, conv_, cl_, split_, c.n_layer);
    }
    if (mtp_on_) fprintf(stderr, "qwen35: MTP head: %s%s\n", drafter ? o.mtp_path.c_str() : "built-in",
                         ext_head ? " (a separate file; the built-in head is not loaded)" : "");
    // mtpe_ and cat_ only need max(NM, BMAX) = 24 tokens (-70.3 MiB/card at NB=1024); prefill MTP chunks eh_proj in mtp_cap slices.
    const size_t mtp_cap = std::max<size_t>(NM, BMAX);
    if (mtp_on_) { mtpe_.alloc(mtp_cap * E * 4); cat_.alloc(mtp_cap * (c.qwen4 ? c.hc : 1) * 2 * E * 4); mtph_.alloc(HW * 4); mtplog_.alloc(log_cols * 4); }
#ifdef G9_GFX900
    m9_.pk16_auto = !c.moe && !c.qwen4 && mtp_on_;
    for (auto & sg : stages_) if (sg) sg->m9.pk16_auto = m9_.pk16_auto;
#endif
    hpend_.alloc(HW * 4); hcat_.alloc(NB * HW * 4);
    tkv_.alloc(((size_t) ((c.n_vocab + 4095) / 4096) + 1) * 512 * 4); tki_.alloc(((size_t) ((c.n_vocab + 4095) / 4096) + 1) * 512 * 4);
    const bool direct_tk = !getenv("G9_DIRECT_COMBO") || atoi(getenv("G9_DIRECT_COMBO"));
    G9_CK(hipHostMalloc((void **) &tk_host_, 1024 * 4, direct_tk ? (hipHostMallocMapped | hipHostMallocCoherent) : hipHostMallocDefault));
    if (direct_tk) G9_CK(hipHostGetDevicePointer((void **) &tk_mapped_, tk_host_, 0));
    if (attn_old_) scores_.alloc((size_t) c.n_head * o.n_ctx * 4);   // only read when attn_old_ is true (-32 MiB/card at 1M ctx)
    hrow_.resize(NB * E);
    if (c.qwen4) {
        const size_t HC = c.hc, NL = (size_t) (c.hc_rank + c.hc + 63) / 64 * 64;   // down_inject rows (v4: padded to 64)
        hres_.alloc(NB * HW * 4); hinj_.alloc(2 * NB * HC * 4);   // 2 halves (q4_inj)
        if (!q4_scratch_alias_) {
            hxn_.alloc(NB * HW * 4); hli_.alloc(std::max<size_t>(NB, 16 * std::max<size_t>(NM, BMAX)) * NL * 4);
            hlo2_.alloc(NB * c.hc_rank * 4); hgate_.alloc(NB * HW * 4);
        }
        if (c.ple_layer >= 0) {
            DevScope ds(owner(c.ple_layer));   // PLE buffers and its conv history: the PLE layer's card (not swapped)
            const size_t HN = (size_t) (c.ple_conv - 1) * c.ple_ngram;
            if (!q4_scratch_alias_) {
                pemb_.alloc(NB * E * 4); pkey_.alloc(NB * HW * 4); pval_.alloc(NB * E * 4); pg_.alloc(NB * HW * 4);
            }
            pn_.alloc(NB * HW * 4);
            pconv_.alloc(2 * HN * HW * 4);
            prow_.resize(NB * E);
        }
        if (c.idx_pool > 0) {
            idx_on_ = getenv("G9_QSA_IDX") && atoi(getenv("G9_QSA_IDX"));
            ik_.resize(nl); ip_.resize(nl);
            if (!q4_scratch_alias_) kidx_.alloc(NB * c.idx_dim * 4);
            qsa_init(o, NB);   // qwen4_qsa.inc: indexer cache, selection buffers, host KV
        }
    }
    if (split_) {
        reg_ = {&xres_[0], &xres_[1], &xn_, &q8_, &t_, &qkv_, &z_, &beta_, &alpha_, &co_, &g_, &b_, &go_, &gn_, &qg_, &kk_, &vv_, &q_,
                &gate_, &ao_, &rsj_, &fg_, &fu_, &fh_, &scores_, &q8b_, &attn_part_, &gpf_, &gsv_, &qkvs_, &posb_,
                &mlog_, &msel_, &myq_, &mg_, &mu_, &mhq_, &mdn_, &msh_, &mrow_,
                &hres_, &hxn_, &hli_, &hlo2_, &hgate_, &hinj_, &kidx_, &qir_, &qiq_, &qsc_, &qsel_, &qpart_, &kneed_, &kst_, &kmiss_,
                &gdn_tree_fork_s_, &gdn_tree_fork_c_, &d_tree_meta_};
        for (int s = 0; s <= home_; ++s) {
            Stage & T = *stages_[s];
            DevScope ds(T.dev);
            T.reg.resize(reg_.size());
            if (s < home_) {   // home's are the members
                for (size_t i = 0; i < reg_.size(); ++i) if (reg_[i]->n) T.reg[i].alloc(reg_[i]->n);
                G9_CK(hipStreamCreateWithFlags(&T.st, hipStreamNonBlocking));
                if (pm_ > 0) T.gemm = std::make_unique<Gemm>(T.st);
                G9_CK(hipEventCreateWithFlags(&T.ev_out, hipEventDisableTiming));
            }
            if (s) G9_CK(hipEventCreateWithFlags(&stages_[s - 1]->ev_in, hipEventDisableTiming));
        }
        for (int s = 0; s < home_; ++s) G9_CK(hipHostMalloc((void **) &stages_[s]->xfer, NB * HW * 4, hipHostMallocDefault));
        stage_cl_.resize(home_);
        for (int s = 0; s < home_; ++s) {   // with the stage's gsv_ / qkvs_ in the members
            go_to(s);
            stages_[s]->nr = build_commit_table(ssm_, conv_, stage_cl_[s], stages_[s]->lo, stages_[s]->hi);
        }
        go_home();
        std::string wl, fl;
        for (int s = 0; s <= home_; ++s) {
            DevScope ds(stages_[s]->dev);
            size_t fb = 0, t = 0;
            G9_CK(hipMemGetInfo(&fb, &t));
            char b[64];
            snprintf(b, sizeof b, "%s%.2f GB on card %d", s ? ", " : "", (s < home_ ? stages_[s]->w : w_).bytes() / 1e9, stages_[s]->dev); wl += b;
            snprintf(b, sizeof b, "%s%.2f", s ? " / " : "", fb / 1e9); fl += b;
        }
        fprintf(stderr, "g9: split: weights %s; free %s GB\n", wl.c_str(), fl.c_str());
    }
    { size_t fr = 0; G9_CK(hipMemGetInfo(&fr, &tot0)); scratch_b_ = free0 > fr ? free0 - fr : 0; }
    park_.resize(std::max(1, o.n_slots));
    for (size_t s = 1; s < park_.size(); ++s) {   // the other slots: the same state buffers, zeroed
        SlotState & S = park_[s];
        auto same = [&](const std::vector<DevBuf> & a, std::vector<DevBuf> & b) {   // per layer: on the layer's card
            b.resize(a.size());
            for (size_t i = 0; i < a.size(); ++i)
                if (a[i].n) { DevScope ds(split_ ? owner((int) i) : -1); b[i].alloc(a[i].n); G9_CK(hipMemset(b[i].p, 0, b[i].n)); }
        };
        same(kv_k_, S.kv_k); same(kv_v_, S.kv_v); same(kv_kf_, S.kv_kf); same(kv_vf_, S.kv_vf); same(ssm_, S.ssm); same(conv_, S.conv);
        S.hpend.alloc(hpend_.n); G9_CK(hipMemset(S.hpend.p, 0, S.hpend.n));
        if (c.qwen4) {   // per-sequence PLE history and indexer cache (images: pool_pos is allocated on the slot's first image)
            if (pconv_.n) { DevScope ds(split_ ? owner(c.ple_layer) : -1); S.pconv.alloc(pconv_.n); G9_CK(hipMemset(S.pconv.p, 0, S.pconv.n)); }
            S.pcp = 0;
            S.ptok.assign(std::max(0, c.ple_ngram - 1), -1);
            same(ik_, S.ik);
            if (qsa_ip_host_) {
                (void) qsa_ip_alloc_host(o.n_ctx, S.hip, S.ip);
            } else {
                S.ip.resize(ip_.size());
                for (size_t i = 0; i < ip_.size(); ++i)
                    if (ip_[i].n) { DevScope ds(split_ ? owner((int) i) : -1); S.ip[i].alloc(ip_[i].n); G9_CK(hipMemset(S.ip[i].p, 0, S.ip[i].n)); }
            }
        }
        if (kvh_) { kvh_swap(S); (void) kvh_alloc(o.n_ctx); kvh_swap(S); }   // host KV: each slot its own rows and cache tables
        if (split_) {   // each card's layers in its own table, with that card's scratch
            build_commit_table(S.ssm, S.conv, S.cl, split_, c.n_layer);
            S.stage_cl.resize(home_);
            for (int k = 0; k < home_; ++k) { go_to(k); build_commit_table(S.ssm, S.conv, S.stage_cl[k], stages_[k]->lo, stages_[k]->hi); }
            go_home();
        } else build_commit_table(S.ssm, S.conv, S.cl);
    }
    if (kvh_ && !o.reader) kvh_report();
    if (!o.dflash_path.empty()) dfl_init(o.share ? o.share->dfl_.get() : nullptr);
    if (comm_) ts_hin_.alloc((size_t) std::max<int>(NMAX, pm_) * h_width() * 4);
    if (ts_) {
        for (int r = 1; r < comm_->n; ++r) {
            const TsRankArg arg{comm_, r, comm_->dev[r], rs_};
            ts_->ranks.emplace_back(new Qwen35(f, c0, o, &arg));
            pm_ = std::min(pm_, ts_->ranks.back()->pm_);
        }
        ts_->peer = ts_->ranks[0].get();
        for (auto & p : ts_->ranks) { p->pm_ = pm_; p->ts_home_ = ts_.get(); p->ts_root_ = this; }   // all ranks must cut a prompt into the same chunks
        // the merged GDN matvec decides once and writes a tune entry: do it before several threads read the table
        for (int il = 0; il < c.n_layer; ++il)
            if (c.is_recr[il]) {
                G9_CK(hipSetDevice(ts_dev_)); (void) q4_qkvz_mat(il);
                for (auto & p : ts_->ranks) { G9_CK(hipSetDevice(p->ts_dev_)); (void) p->q4_qkvz_mat(il); }
                break;
            }
        G9_CK(hipSetDevice(ts_dev_));
        static const bool bal = rs_ && (getenv("G9_RS_BAL") && atoi(getenv("G9_RS_BAL")) != 0);   // tsplit.inc: TsWorker
        for (auto & p : ts_->ranks) ts_->workers.push_back(std::make_unique<TsWorker>(p->ts_dev_, bal));
        ts_->worker = ts_->workers[0].get();
    }
    if (use_exp_cache && !peer_of) {   // last: all cards' other buffers exist, so their free memory is what the experts can have
        std::vector<ExpLayerSpec> specs;
        specs.reserve((size_t) c.n_layer);
        for (int il = 0; il < c.n_layer; ++il)
            specs.push_back(ExpLayerSpec{il, {L(il, "ffn_gate_exps.weight"), L(il, "ffn_up_exps.weight"), L(il, "ffn_down_exps.weight")}});
        size_t reserve = 768ULL << 20, ckpt = 0;   // prefill's GEMM slots and other buffers made on first use, and a margin
        if (const int nv = fit_ckpt_vram(n_slots()); nv > 0) {   // g9-server's VRAM checkpoints, made as it runs (none under a split)
            size_t state = 0;
            for (const StateRegion & r : state_regions()) state += r.bytes;
            ckpt = state * (size_t) nv * (size_t) n_slots();
            reserve += ckpt;
        }
        std::vector<int> others;   // the row split's other cards
        if (ts_) for (auto & p : ts_->ranks) others.push_back(p->ts_dev_);
        const int n_parts = comm_ ? comm_->n : 2;
        exp_cache_.load_n(f, w_, specs, cut, 0, reserve, true, nullptr, others, n_parts);
        if (ts_) {
            const std::vector<int> counts = exp_cache_.hbm_counts();
            for (auto & p : ts_->ranks) {
                G9_CK(hipSetDevice(p->ts_dev_));
                p->exp_cache_.load_n(f, p->w_, specs, cut, p->ts_rank_, reserve, true, &counts, {}, n_parts);
            }
            G9_CK(hipSetDevice(ts_dev_));
        }
        // elastic: an explicit G9_EXP_CACHE_PCT / _GB may have left less than the checkpoints and the first prefill will ask for
        exp_elastic_fit(exp_elastic_keep() + ckpt, false);
    }
    reset();   // tensor split: after the peer and its worker exist (reset fans out to every rank)
}

int Qwen35::build_commit_table(const std::vector<DevBuf> & ssm, const std::vector<DevBuf> & conv, DevBuf & cl, int lo, int hi) {
    const QwenConfig & c = c_;
    const size_t SV = c.ssm_state, H = c.ssm_v_heads, Hk = c.ssm_k_heads, NM = std::max((int) NMAX, (int) VMAX);
    std::vector<GdnCommitL> tab;
    int r = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        if (!c.is_recr[il]) continue;
        float * g = gsv_.as<float>() + gsv_per_ * r;   // forward_n scratch: shared by the slots
        if (il >= lo && il < hi)
            tab.push_back({ssm[il].as<float>(), conv[il].as<float>(), qkvs_.as<float>() + qkvs_per_ * r, g, g + NM * Hk * SV, g + NM * (Hk * SV + H * SV)});
        ++r;
    }
    if (const size_t n = tab.size() * sizeof(GdnCommitL) + 16; cl.n != n) cl.alloc(n);
    if (!tab.empty()) G9_CK(hipMemcpy(cl.p, tab.data(), tab.size() * sizeof(GdnCommitL), hipMemcpyHostToDevice));
    return (int) tab.size();
}

void Qwen35::go_to(int s) {
    if (s == stage_) return;
    auto swap_set = [&](Stage & T) {
        std::swap(st_, T.st);
        std::swap(gemm_, T.gemm);
        std::swap(q4_pool_pos_, T.pool_pos);
        std::swap(m9_, T.m9);
        std::swap(wf_, T.w);
        for (size_t i = 0; i < reg_.size(); ++i) std::swap(*reg_[i], T.reg[i]);
    };
    swap_set(*stages_[stage_]);   // the active set to its place
    swap_set(*stages_[s]);
    stage_ = s; far_ = s != home_; split_ = cuts_[std::min(s, home_ - 1)];
    G9_CK(hipSetDevice(stages_[s]->dev));
    q8_src_ = nullptr;
    if (img_pos_) img_pos_ = (const int *) posb_.p;   // an image chunk: this stage's copy of its positions
}

// an image chunk's per-row positions (4 ints a row) into posb_; on a layer split into every stage's posb_ (go_to
// re-points img_pos_ at the active stage's copy)
void Qwen35::set_img_pos(const void * host, size_t bytes) {
    each_stage([&] {
        if (!posb_.p) posb_.alloc((size_t) 16 * std::max(NMAX, pm_));
        G9_CK(hipMemcpyAsync(posb_.p, host, bytes, hipMemcpyHostToDevice, st_));
    });
    img_pos_ = (const int *) posb_.p;
}

void Qwen35::hop(DevBuf & b, size_t bytes) {
    Stage & T = *stages_[stage_];
    G9_CK(hipStreamWaitEvent(st_, T.ev_in, 0));   // the last hop's upload has read xfer
    G9_CK(hipMemcpyAsync(T.xfer, b.p, bytes, hipMemcpyDeviceToHost, st_));
    G9_CK(hipEventRecord(T.ev_out, st_));
    go_to(stage_ + 1);
    G9_CK(hipStreamWaitEvent(st_, T.ev_out, 0));
    G9_CK(hipMemcpyAsync(b.p, T.xfer, bytes, hipMemcpyHostToDevice, st_));
    G9_CK(hipEventRecord(T.ev_in, st_));
    if (far_ && c_.qwen4) mid_pool_positions((int) (bytes / 4 / h_width()));
}

void Qwen35::hop_x(const float * pend, int nt) {
    if (pend) norm_q8(pend, Vv(L(split_ - 1, "post_attention_norm.weight")), nt);   // only its add is kept (x += pend)
    hop(xres_[cur_], (size_t) nt * c_.n_embd * 4);
}

void Qwen35::zero_state(std::vector<DevBuf> & v) {
    if (!split_) { for (auto & b : v) if (b.p) G9_CK(hipMemsetAsync(b.p, 0, b.n, st_)); return; }
    // G9_SPLIT_ZSYNC (audit2-split finding 5, default 1): hipMemset runs on the null stream, which does not wait for the
    // non-blocking streams: drain all cards first (reset() already did; bench_depth did not)
    static const bool zsync = !getenv("G9_SPLIT_ZSYNC") || atoi(getenv("G9_SPLIT_ZSYNC")) != 0;
    if (zsync) sync_both();
    for (size_t il = 0; il < v.size(); ++il)
        if (v[il].p) { DevScope ds(owner((int) il)); G9_CK(hipMemset(v[il].p, 0, v[il].n)); }
}

void Qwen35::use_slot(int s) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.use_slot(s); }); return; }
    if (s < 0 || s >= (int) park_.size()) throw std::runtime_error("qwen35: no slot " + std::to_string(s));
    if (s == slot_) return;
    if (last_n_) throw std::runtime_error("qwen35: use_slot between forward_n and commit");
    swap_state(park_[slot_]);   // park the current slot
    swap_state(park_[s]);       // bring s in
    slot_ = s;
}

KvRotorCache Qwen35::kvr_cache(int il, int s) const {
    KvRotorCache k;
    k.type = KvQuantType::ROTOR4;
    k.D = c_.head_dim;
    k.n_kvh = c_.n_head_kv;
    const bool cur = s < 0 || s == slot_;
    k.k = (uint8_t *) (cur ? kv_k_[il].p : park_[s].kv_k[il].p);
    k.v = (uint8_t *) (cur ? kv_v_[il].p : park_[s].kv_v[il].p);
    k.kf = (uint16_t *) (cur ? kv_kf_[il].p : park_[s].kv_kf[il].p);
    k.vf = (uint16_t *) (cur ? kv_vf_[il].p : park_[s].kv_vf[il].p);
    k.p = kvr_p_;
    k.p.seed = kvr_seed(il);
    return k;
}

void Qwen35::swap_state(SlotState & S) {
        std::swap(kv_k_, S.kv_k); std::swap(kv_v_, S.kv_v); std::swap(kv_kf_, S.kv_kf); std::swap(kv_vf_, S.kv_vf); std::swap(ssm_, S.ssm); std::swap(conv_, S.conv);
        std::swap(hpend_, S.hpend); std::swap(cl_, S.cl); std::swap(n_past_, S.n_past); std::swap(pos_off_, S.pos_off);
        std::swap(stage_cl_, S.stage_cl);
        std::swap(pconv_, S.pconv); std::swap(pcp_, S.pcp); std::swap(ptok_, S.ptok); std::swap(ik_, S.ik); std::swap(ip_, S.ip);
        if (stages_.empty()) std::swap(q4_pool_pos_, S.pool_pos);
        else {   // each stage's, whichever is active
            S.stage_pool.resize(stages_.size());
            for (int s = 0; s <= home_; ++s) std::swap(s == stage_ ? q4_pool_pos_ : stages_[s]->pool_pos, S.stage_pool[s]);
        }
        if (kvh_) kvh_swap(S);
        std::swap(dst_, S.dst);
}

void Qwen35::lend(int s, Qwen35 & r) {
    if (s == slot_ || s < 0 || s >= (int) park_.size() || last_n_ || split_ || ts_ || comm_ || !r.o_.reader) throw std::runtime_error("qwen35: lend");
    SlotState & S = park_[s];
    std::swap(S.cl, r.cl_);     // the commit table names an instance's forward_n buffers: r keeps its own
    r.swap_state(S);
    r.build_commit_table(r.ssm_, r.conv_, r.cl_);
    r.kstep_ = kstep_; r.last_n_ = 0; r.q8_src_ = nullptr;
}

void Qwen35::take_back(int s, Qwen35 & r) {
    SlotState & S = park_[s];
    std::swap(S.cl, r.cl_);
    r.swap_state(S);
    kstep_ = std::max(kstep_, r.kstep_);   // the lent slot's block stamps stay in the past
}

void Qwen35::set_cus(int n) {
    if (n == cus_) return;
    if (cu_st_.empty()) cu_st_.push_back({0, st_});
    hipStream_t s = nullptr;
    for (auto & c : cu_st_) if (c.first == n) s = c.second;
    if (!s) {
        s = stream_own_queue(n);
        cu_st_.push_back({n, s});
    }
    G9_CK(hipStreamSynchronize(st_));
    st_ = s; cus_ = n;
    if (dfl_) dfl_->set_stream(s);
    if (gemm_) gemm_->set_stream(s);
}

const DevMat & Qwen35::M(const std::string & n) const {
    if (const DevMat * p = w_.find_mat(n)) return *p;
    if (split_) {   // the active stage's, then any other's
        if (const DevMat * p = wf_.find_mat(n)) return *p;
        for (auto & s : stages_) if (const DevMat * p = s->w.find_mat(n)) return *p;
    }
    if (mf_) if (const DevMat * p = mw_.find_mat(n)) return *p;
    return w_.mat(n);
}
const float * Qwen35::Vv(const std::string & n) const {
    if (const float * p = w_.find_vec(n)) return p;
    if (split_) {
        if (const float * p = wf_.find_vec(n)) return p;
        for (auto & s : stages_) if (const float * p = s->w.find_vec(n)) return p;
    }
    if (mf_) if (const float * p = mw_.find_vec(n)) return p;
    return w_.vec(n);
}

Qwen35::~Qwen35() {
    if (q4g_ && st_) { (void) hipStreamSynchronize(st_); q4g_.reset(); }   // its graphs before their stream and buffers
    if (ts_) {
        ts_->close();   // the current card is rank 0's after it
        if (st_) (void) hipStreamSynchronize(st_);
    } else if (comm_) G9_CK(hipSetDevice(ts_dev_));
    if (split_) {
        go_home();
        for (int s = 0; s < home_; ++s) if (stages_[s]->st) (void) hipStreamSynchronize(stages_[s]->st);
        for (int s = 0; s < home_; ++s) {
            Stage & T = *stages_[s];
            {
                DevScope ds(T.dev);
                T.gemm.reset();
                if (T.st) { q35_pk16_drop(T.st); (void) hipStreamDestroy(T.st); }
                if (T.ev_out) (void) hipEventDestroy(T.ev_out);
            }
            if (T.ev_in) (void) hipEventDestroy(T.ev_in);
            if (T.xfer) (void) hipHostFree(T.xfer);
        }
    }
    if (tk_host_) (void) hipHostFree(tk_host_);
    if (ga_host_) (void) hipHostFree(ga_host_);
    for (int g = 0; g < 2; ++g) {
        if (mpin_[g]) (void) hipHostFree(mpin_[g]);
        if (mpev_[g]) (void) hipEventDestroy(mpev_[g]);
        if (gtk_[g]) (void) hipHostFree(gtk_[g]);
        if (gin_[g]) (void) hipHostFree(gin_[g]);
        if (gev_[g]) (void) hipEventDestroy(gev_[g]);
    }
    if (tree_meta_h_) (void) hipHostFree(tree_meta_h_);
    if (pin_) (void) hipHostFree(pin_);
    if (pin_ev_) (void) hipEventDestroy(pin_ev_);
    qsa_free();
    for (auto & c : cu_st_) if (c.second != st_) (void) hipStreamDestroy(c.second);
    if (st_) { q35_pk16_drop(st_); (void) hipStreamDestroy(st_); }
}

void Qwen35::reset() {
    if (ts_fan()) { ts_run([](Qwen35 & r) { r.reset(); }); exp_elastic_fit(exp_elastic_keep(), true); return; }
    if (split_) { go_home(); sync_both(); }   // go_home: a pass that threw may have left another stage active
    zero_state(ssm_);
    zero_state(conv_);
    if (hpend_.p) G9_CK(hipMemsetAsync(hpend_.p, 0, hpend_.n, st_));
    if (pconv_.p) {   // qwen4 PLE conv history: zeros (upstream's empty recurrent row)
        if (split_) { DevScope ds(owner(c_.ple_layer)); G9_CK(hipMemset(pconv_.p, 0, pconv_.n)); }
        else G9_CK(hipMemsetAsync(pconv_.p, 0, pconv_.n, st_));
    }
    pcp_ = 0;
    ptok_.assign(std::max(0, c_.ple_ngram - 1), -1);
    n_past_ = 0; pos_off_ = 0;
    if (dst_) dst_->clear();
    kvh_reset();
    mid_kvh_reset();
    G9_CK(hipStreamSynchronize(st_));
    if (!comm_) exp_elastic_fit(exp_elastic_keep(), true);
}

void Qwen35::norm_q8(const float * add, const float * w, int nt) {
    const int E = c_.n_embd;
    float * xi = xres_[cur_].as<float>(), * xo = xres_[cur_ ^ 1].as<float>();
    static const int nbs = getenv("G9_NORM_BS") ? atoi(getenv("G9_NORM_BS")) : 1024;
    static const bool npf = !getenv("G9_NORM_PF") || atoi(getenv("G9_NORM_PF")) != 0;   // 0: the plain sum loop (A/B)
    if (nbs == 256) k_add_norm_q8<256><<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(xi, add, xo, w, xn_.as<float>(), (block_q8_1 *) q8_.p, E, c_.eps);
    else if (nbs == 512) k_add_norm_q8<512><<<dim3((E + 511) / 512, nt), 512, 0, st_>>>(xi, add, xo, w, xn_.as<float>(), (block_q8_1 *) q8_.p, E, c_.eps);
    else if (npf) k_add_norm_q8<1024><<<dim3((E + 1023) / 1024, nt), 1024, 0, st_>>>(xi, add, xo, w, xn_.as<float>(), (block_q8_1 *) q8_.p, E, c_.eps);
    else k_add_norm_q8<1024, false><<<dim3((E + 1023) / 1024, nt), 1024, 0, st_>>>(xi, add, xo, w, xn_.as<float>(), (block_q8_1 *) q8_.p, E, c_.eps);
    if (add) cur_ ^= 1;
    q8_src_ = xn_.as<float>();
}

// gfx900: mv_gfx900.hip's launches, each bit-identical to the ones it stands for. G9_MV9, a mask (A/B), default all: 1 Q8_0 matvecs,
// 2 an attention layer's matrices in one launch, 4 the row split's lm head, 8 BF16 matvecs
#ifdef G9_GFX900
static int mv9_mask() { static const int m = getenv("G9_MV9") ? atoi(getenv("G9_MV9")) : 15; return m; }
// one matrix a launch: from 3 columns (fewer row groups than compute units) or 5 on; below, mv_q8 is as fast (the activations unpacked: 3 us)
// G9_OUT_YF (default 1; 0: off): the kernels that make the rows ssm_out and attn_output read also write them unpacked (Mv9Buf::yf), so
// mv9 skips its k_mv9_y launch
static bool out_yf_on() { static const bool on = !getenv("G9_OUT_YF") || atoi(getenv("G9_OUT_YF")) != 0; return on; }
// k_quantize_q8_1 (mv.hip) of nt rows of K, and the same values unpacked
__global__ void __launch_bounds__(256) k_quant_yf(const float * __restrict__ x, block_q8_1 * __restrict__ y, float * __restrict__ yf, int K, int nt) {
    const int lpb = mv9_lpb(nt), n = K * nt;
    const int i = blockIdx.x * 256 + threadIdx.x, t = i / K, b = i % K / 32, k = i % 32;
    if (i >= n) return;
    const float xi = x[i];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    const __half2 ds = make_half2(d, d * sum);
    block_q8_1 * r = y + (size_t) t * (K / 32) + b;
    float * l = yf + (size_t) b * lpb * 16;
    r->qs[k] = q; l[mv9_v0(lpb) + 32 * t + k] = (float) (int) q;
    if (k == 0) { r->ds = ds; l[t] = __half2float(ds.x); }
}
static bool mv9_q8_on(const DevMat & W, int nt) { return (mv9_mask() & 1) && nt >= (W.L.n_rg < 64 ? 3 : 5) && nt <= MV9_COLS && mv9_ok_q8(W); }

// the lm head's ROW rows -> lm9_pack's layout, in place (the same size)
void Qwen35::lm9_load(const Qwen35 * share) {
    if (!rs_ || !(mv9_mask() & 4)) return;
    if (share) { lm9_ = share->lm9_; return; }
    const DevMat & W = M(f_.find("output.weight") ? "output.weight" : "token_embd.weight");
    if (!lm9_ok(W)) return;
    std::vector<uint8_t> a(W.L.bytes), b(W.L.bytes);
    G9_CK(hipMemcpy(a.data(), W.d, a.size(), hipMemcpyDeviceToHost));
    lm9_pack(a.data(), b.data(), W.L.N / 64);
    G9_CK(hipMemcpy((void *) W.d, b.data(), b.size(), hipMemcpyHostToDevice));
    lm9_ = true;
}

// attn_q / k / v and the indexer's k_proj (and q_proj, for the tokens past the dense-exact range: q4_attn's nq columns) read the same
// rows xn_. qsa_index, layer_attn and q4_attn skip the matvecs done here (m9_att_).
void Qwen35::attn_mv9(int il, int nt, int pbase) {
    m9_att_ = 0;
    const QwenConfig & c = c_;
    if (!(mv9_mask() & 2) || nt > std::min(mv_cols_, MV9_COLS) || !idx_on_) return;
    const DevMat & Q = M(L(il, "attn_q.weight")), & K = M(L(il, "attn_k.weight")), & V = M(L(il, "attn_v.weight")), & A = M(L(il, "indexer.k_proj.weight")),
                 & B = M(L(il, "indexer.q_proj.weight"));
    for (const DevMat * W : {&Q, &K, &V}) if (!mv9_ok_q8(*W) || W->L.K != c.n_embd) return;
    for (const DevMat * W : {&A, &B}) if (!mv9_ok_bf(*W) || W->L.K != c.n_embd) return;
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, c.n_embd, nt, st_); q8_src_ = x; }
    const int lim = c.idx_topk + c.idx_pool - 1;
    const bool sel = qsa_on_ && (tree_active_ ? (pbase + tree_active_->max_depth() >= lim) : (pbase + nt > lim));   // q4_attn's condition and its s0
    const int qir_c0 = tree_active_ ? 0 : std::max(0, lim - pbase);
    const Mv9Job q[3] = {{&Q, qg_.as<float>(), Q.L.N, 0}, {&K, kk_.as<float>(), K.L.N, 0}, {&V, vv_.as<float>(), V.L.N, 0}},
                 f[2] = {{&A, kidx_.as<float>(), A.L.N, 0}, {&B, qir_.as<float>(), B.L.N, qir_c0}};
    mv9(m9_, q, 3, q8_.p, c.n_embd / QK8, f, sel ? 2 : 1, x, c.n_embd, nt, st_);
    m9_att_ = sel ? 3 : 1;
}

bool Qwen35::ple_mv9(const DevMat & key, const DevMat & val, int nt) {
    if (!(mv9_mask() & 8) || nt < 3 || nt > std::min(mv_cols_, MV9_COLS) || !mv9_ok_bf(key) || !mv9_ok_bf(val)) return false;
    const Mv9Job j[2] = {{&key, pkey_.as<float>(), key.L.N, 0}, {&val, pval_.as<float>(), val.L.N, 0}};
    mv9(m9_, nullptr, 0, nullptr, 0, j, 2, pemb_.as<float>(), c_.n_embd, nt, st_);
    return true;
}
#else
static bool mv9_q8_on(const DevMat &, int) { return false; }
void Qwen35::lm9_load(const Qwen35 *) {}
void Qwen35::attn_mv9(int, int, int) { m9_att_ = 0; }
bool Qwen35::ple_mv9(const DevMat &, const DevMat &, int) { return false; }
#endif

void Qwen35::mvq(const DevMat & W, float * out) {
#ifdef G9_GFX900
    if (mv9_q8_on(W, 1)) { const Mv9Job j{&W, out, W.L.N, 0}; mv9(m9_, &j, 1, q8_.p, W.L.K / QK8, nullptr, 0, nullptr, 0, 1, st_); return; }
#endif
    mv_q8(W, 0, q8_.p, W.L.K / QK8, out, W.L.N, 1, st_);
}

void Qwen35::mvm(std::initializer_list<std::pair<std::string, float *>> mo, const float * x, int64_t K, int nt) {
    static const bool nofuse = getenv("G9_GEMM_NOFUSE") != nullptr;
    const DevMat * W[4]; float * out[4]; int n = 0;
    bool ok = !nofuse && nt > mv_cols_ && gemm_ && mo.size() <= 4 && !getenv("G9_GEMM_OUT");
    for (auto & p : mo) {
        if (n == 4) break;
        W[n] = &M(p.first); out[n] = p.second;
        if (W[n]->L.K != K) throw std::runtime_error("qwen35: " + p.first + " K mismatch");
        ok = ok && dq_supported(W[n]->L.type) && K % 32 == 0;
        ++n;
    }
    if (!ok) {
        Pk16Job pj[4]; int np = 0; bool done[4] = {};
        if (nt <= mv_cols_)
            for (int i = 0; i < n; ++i) if (pk16_use(c_, o_, rs_, *W[i])) { pj[np++] = Pk16Job{W[i], out[i], W[i]->L.N}; done[i] = true; }
        if (np) q35_pk16_mv(pj, np, x, K, nt, st_);
#ifdef G9_GFX900
        if (nt <= mv_cols_) {
            Mv9Job qj[4]; int nq = 0, qidx[4] = {}; int64_t rg_tot = 0;
            for (int i = 0; i < n; ++i)
                if (!done[i] && mv9_q8_on(*W[i], nt) && rg_tot + W[i]->L.n_rg <= 4096) {
                    qj[nq] = Mv9Job{W[i], out[i], W[i]->L.N, 0}; qidx[nq++] = i; rg_tot += W[i]->L.n_rg;
                }
            if (nq >= 2) {
                if (q8_src_ != x) { quantize_q8_1(x, q8_.p, K, nt, st_); q8_src_ = x; }
                mv9(m9_, qj, nq, q8_.p, K / QK8, nullptr, 0, nullptr, 0, nt, st_);
                for (int i = 0; i < nq; ++i) done[qidx[i]] = true;
            }
        }
#endif
        int i = 0;
        for (auto & p : mo) { if (i >= 4 || !done[i]) mv(p.first, x, K, p.second, nt); ++i; }
        return;
    }
    gemm_->run_multi(W, n, x, K, out, nt);
}

void Qwen35::mv(const std::string & name, const float * x, int64_t K, float * out, int nt) {
    if (rs_ && (name == "output.weight" || name == "token_embd.weight")) { rs_lm(x, out, nt); return; }
    if (ts_lm_ && name == "output.weight") { ts_lm_head(x, out, nt); return; }
    if (ts_rank_ > 0 && (name == "output.weight" || name == "token_embd.weight")) return;
    const DevMat & W = M(name);
    if (W.L.K != K) throw std::runtime_error("qwen35: " + name + " K mismatch");
    if (nt > mv_cols_ && (!gemm_ || !dq_supported(W.L.type) || W.L.K % 32)) {   // no dequant for this type: matvecs, NMAX columns a launch
        for (int r = 0; r < nt; r += NMAX) mv(name, x + (size_t) r * K, K, out + (size_t) r * W.L.N, std::min(NMAX, nt - r));
        return;
    }
    if (nt > mv_cols_) {   // prefill chunk: fp16 dequant + rocBLAS
        gemm_->run(W, x, K, out, W.L.N, nt);
        return;
    }
    if (pk16_use(c_, o_, rs_, W)) { const Pk16Job j{&W, out, W.L.N}; q35_pk16_mv(&j, 1, x, K, nt, st_); return; }
#ifdef G9_GFX900
    if ((mv9_mask() & 8) && nt >= 3 && nt != 4 && nt <= MV9_COLS && mv9_ok_bf(W)) { const Mv9Job j{&W, out, W.L.N, 0}; mv9(m9_, nullptr, 0, nullptr, 0, &j, 1, x, K, nt, st_); return; }
#endif
    if (!W.quant()) { mv_f32(W, 0, x, K, out, W.L.N, nt, st_); return; }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, K, nt, st_); q8_src_ = x; }
    if (nt == 1) mvq(W, out);
    else mvq8n(W, q8_.p, K / QK8, out, W.L.N, nt);
}

void Qwen35::mvq8n(const DevMat & W, const void * y, int64_t ys, float * out, int64_t os, int nt, int ks, int64_t ps) {
#ifdef G9_GFX900
    if (ks == 1 && mv9_q8_on(W, nt)) { const Mv9Job j{&W, out, os, 0}; mv9(m9_, &j, 1, y, ys, nullptr, 0, nullptr, 0, nt, st_); return; }
#endif
    if (nt <= CMAX) { mv_q8(W, 0, y, ys, out, os, nt, st_, ks, ps); return; }
    // past CMAX: ceil(nt / CMAX) launches of nearly equal width (mv_q8's kernels take <= 8 columns; its own split of a wider
    // call is 8 + the rest through the generic kernels, without the 2..8-column Q4_K / wide ones)
    const int nl = (nt + CMAX - 1) / CMAX;
    for (int l = 0, r = 0; l < nl; ++l) {
        const int c = (nt - r) / (nl - l);
        mv_q8(W, 0, (const block_q8_1 *) y + (size_t) r * ys, ys, out + (size_t) r * os, os, c, st_, ks, ps);
        r += c;
    }
}

int Qwen35::mv_split(const std::string & name, const float * x, int64_t K, float * out) {
    const DevMat & W = M(name);
    if (W.L.K != K) throw std::runtime_error("qwen35: " + name + " K mismatch");
    if (!W.quant()) { mv_f32(W, 0, x, K, out, W.L.N, 1, st_); return 1; }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, K, 1, st_); q8_src_ = x; }
    const int ks = mv_splits(W);
    mv_q8(W, 0, q8_.p, K / QK8, out, W.L.N, 1, st_, ks, W.L.N);
    return ks;
}

// G9_PARTS=1: an event after each part of q4_body; the time since the event before goes to that part. Printed at exit, by card and
// columns, the cost of an event itself taken off (PNIL: two in a row)
enum { PMIX, PGDN, PATT, PFFN, PJOIN, POTHER, PNIL, PN };
struct PartProf {
    std::vector<hipEvent_t> ev; std::vector<int> kind; size_t n = 0; int rank, nt = 0;
    struct Sum { double us[PN] = {}; long cnt[PN] = {}, passes = 0; };
    std::map<int, Sum> by;
    explicit PartProf(int r) : rank(r) {}
    ~PartProf() {
        static const char * nm[] = {"mixers", "gdn", "attention", "ffn", "exchange", "other"};
        for (auto & b : by) {
            const Sum & s = b.second; const double nil = s.cnt[PNIL] ? s.us[PNIL] / s.cnt[PNIL] : 0; double all = 0;
            std::string l;
            for (int k = 0; k < PNIL; ++k) { const double ms = (s.us[k] - nil * s.cnt[k]) / 1e3 / s.passes; all += ms; char c[96]; snprintf(c, 96, "  %s %.3f (%.0f)", nm[k], ms, (double) s.cnt[k] / s.passes); l += c; }
            fprintf(stderr, "parts: card %d, %d columns, %ld passes, ms a pass %.3f:%s  [event %.1f us]\n", rank, b.first, s.passes, all, l.c_str(), nil);
        }
    }
};
void Qwen35::part(int kind, bool end) {
    static const bool on = getenv("G9_PARTS") && atoi(getenv("G9_PARTS")) != 0;
    if (!on) return;
    if (!parts_) parts_ = std::make_shared<PartProf>(ts_rank_);
    PartProf & P = *parts_;
    auto rec = [&](int k) {
        if (P.n == P.ev.size()) { hipEvent_t e; G9_CK(hipEventCreate(&e)); P.ev.push_back(e); P.kind.push_back(0); }
        P.kind[P.n] = k; G9_CK(hipEventRecord(P.ev[P.n++], st_));
    };
    if (kind < 0) { P.n = 0; P.nt = -kind; rec(PNIL); rec(PNIL); return; }   // a pass of -kind columns starts
    if (!P.n) return;
    rec(kind);
    if (!end) return;
    G9_CK(hipStreamSynchronize(st_));
    auto & s = P.by[P.nt]; ++s.passes;
    for (size_t i = 1; i < P.n; ++i) { float ms = 0; G9_CK(hipEventElapsedTime(&ms, P.ev[i - 1], P.ev[i])); s.us[P.kind[i]] += ms * 1e3; ++s.cnt[P.kind[i]]; }
    P.n = 0;
}

// the heads' outputs are cut by heads, kd / 2 (GDN: in each of the kd-wide chunks) or half the attention heads at a time;
// the output matrices are whole, so their inputs are joined first
// G9_RS_KO: a matrix of the heads' outputs cut by columns (its K = this card's half): each card multiplies its own heads'
// half, the two partial outputs are summed (the same two fp32 numbers on both cards: bit-identical mirrored state)
// t_ is a prefill GEMM's output of W: fp16 widened, so it crosses as fp16 without loss (G9_TS_F16)
static bool rs_h16(const DevMat & W, bool gemm) {
    return gemm && TsComm::f16() >= 1 && dq_supported(W.L.type) && W.L.K % 32 == 0 && W.L.K <= 4096 && !Gemm::int8_path(W) && !getenv("G9_GEMM_OUT");
}
bool Qwen35::rs_kcut(const DevMat & W, int64_t k_mine) const { return rs_ && W.L.K == k_mine; }
void Qwen35::rs_ksum(int nt) {
    part(POTHER);
    if (hc_own_) comm_->sum_own(ts_rank_, t_.as<float>(), nt, c_.n_embd, st_);
    else comm_->sum(ts_rank_, t_.as<float>(), (size_t) nt * c_.n_embd, st_);
    part(PJOIN);
    q8_src_ = nullptr;
}

void Qwen35::out_gdn(int il, int nt) {
    const DevMat & Wo = M(L(il, "ssm_out.weight"));
    if (pk16_use(c_, o_, rs_, Wo)) { mv(L(il, "ssm_out.weight"), gn_.as<float>(), Wo.L.K, t_.as<float>(), nt); return; }   // the GDN kernels write gn_ too
    const void * y = q8b_.p;
    if (rs_kcut(Wo, c_.ssm_inner)) {
        mvq8n(Wo, y, Wo.L.K / QK8, t_.as<float>(), Wo.L.N, nt);
        rs_ksum(nt);
        return;
    }
    if (rs_) {
        const int KD = c_.key_dim(), w = KD / 32 * 9;
        part(PGDN);
        comm_->join(ts_rank_, y, w, rsj_.p, 2 * w, w, nt * (c_.ssm_inner / KD), st_);
        part(PJOIN);
        y = rsj_.p;
    }
    mvq8n(Wo, y, Wo.L.K / QK8, t_.as<float>(), Wo.L.N, nt);
}

void Qwen35::out_gdn_f(int il, int nt) {
    if (!rs_) { mv(L(il, "ssm_out.weight"), gn_.as<float>(), c_.ssm_inner, t_.as<float>(), nt); return; }
    if (rs_kcut(M(L(il, "ssm_out.weight")), c_.ssm_inner)) {
        mv(L(il, "ssm_out.weight"), gn_.as<float>(), c_.ssm_inner, t_.as<float>(), nt);
        if (!rs_h16(M(L(il, "ssm_out.weight")), gemm_ && nt > mv_cols_)) { rs_ksum(nt); return; }
        part(POTHER);
        comm_->sum(ts_rank_, t_.as<float>(), (size_t) nt * c_.n_embd, st_, true);
        part(PJOIN);
        q8_src_ = nullptr;
        return;
    }
    const int KD = c_.key_dim();
    if (rs_out_i8(L(il, "ssm_out.weight"), gn_.as<float>(), KD, nt)) return;
    comm_->join(ts_rank_, gn_.p, KD, rsj_.p, 2 * KD, KD, nt * (c_.ssm_inner / KD), st_);
    q8_src_ = nullptr;
    mv(L(il, "ssm_out.weight"), rsj_.as<float>(), 2 * (int64_t) c_.ssm_inner, t_.as<float>(), nt);
    q8_src_ = nullptr;
}

// a prompt chunk: each card quantises its half of the inputs, and the int8 halves are exchanged (0.28 of the floats)
bool Qwen35::rs_out_i8(const std::string & name, const float * x, int kd, int nt, float * out) {
    static const bool on = !getenv("G9_RS_I8") || atoi(getenv("G9_RS_I8")) != 0;
    const DevMat & W = M(name);
    if (!on || nt <= mv_cols_ || !gemm_ || kd % 64 || !Gemm::int8_path(W)) return false;
    gemm_->xj_kd = kd;
    gemm_->xjoin = [this](const void * s, void * d, int w, int n) { part(POTHER); comm_->join(ts_rank_, s, w, d, 2 * w, w, n, st_); part(PJOIN); };
    gemm_->run(W, x, W.L.K / 2, out ? out : t_.as<float>(), W.L.N, nt);
    gemm_->xjoin = nullptr;
    return true;
}

void Qwen35::out_attn(int il, int nt) {
    const int K = c_.n_head * c_.head_dim;
    if (!rs_) { mv(L(il, "attn_output.weight"), ao_.as<float>(), K, t_.as<float>(), nt); return; }
    if (rs_kcut(M(L(il, "attn_output.weight")), K)) {
#ifdef G9_GFX900
        if (const DevMat & Wo = M(L(il, "attn_output.weight")); out_yf_on() && nt <= mv_cols_ && mv9_q8_on(Wo, nt)) {
            m9_.alloc();
            k_quant_yf<<<(unsigned) (K * nt + 255) / 256, 256, 0, st_>>>(ao_.as<float>(), (block_q8_1 *) q8_.p, m9_.yf.as<float>(), K, nt);
            m9_.pre = Mv9Buf::tag(q8_.p, K, nt);
            q8_src_ = ao_.as<float>();
        }
#endif
        mv(L(il, "attn_output.weight"), ao_.as<float>(), K, t_.as<float>(), nt);
        if (!rs_h16(M(L(il, "attn_output.weight")), gemm_ && nt > mv_cols_)) { rs_ksum(nt); return; }
        part(POTHER);
        comm_->sum(ts_rank_, t_.as<float>(), (size_t) nt * c_.n_embd, st_, true);
        part(PJOIN);
        q8_src_ = nullptr;
        return;
    }
    if (rs_out_i8(L(il, "attn_output.weight"), ao_.as<float>(), K, nt)) return;
    part(PATT);
    comm_->join(ts_rank_, ao_.p, K, rsj_.p, 2 * K, K, nt, st_);
    part(PJOIN);
    q8_src_ = nullptr;
    mv(L(il, "attn_output.weight"), rsj_.as<float>(), 2 * (int64_t) K, t_.as<float>(), nt);
    q8_src_ = nullptr;
}

#include "../qwen4-35b-a3b/qwen4_rsgdn.inc"

void Qwen35::layer_gdn(int il) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    float * zp = q4_qkvz(il);   // qwen4: one launch for both views
    if (!zp) {
        mvm({{L(il, "attn_qkv.weight"), qkv_.as<float>()}, {L(il, "attn_gate.weight"), z_.as<float>()}}, xn_.as<float>(), E, 1);
        if (q8_src_ != xn_.as<float>()) { quantize_q8_1(xn_.as<float>(), q8_.p, E, 1, st_); q8_src_ = xn_.as<float>(); }   // for alpha and beta: pk16 leaves no q8_1 rows
        zp = z_.as<float>();
    }
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8) {
        const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
        float * cs = conv_[il].as<float>();
        const int p = n_past_ & 1;
        static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;   // 0: state loaded in step 4 (A/B)
        auto * kern = gpf ? ((ff32 ? k_gdn_head<128, 2, true> : fbf ? k_gdn_head<128, 1, true> : k_gdn_head<128, 0, true>))
                          : ((ff32 ? k_gdn_head<128, 2, false> : fbf ? k_gdn_head<128, 1, false> : k_gdn_head<128, 0, false>));
        const bool rsg_used = rsg_head(il, zp);   // qwen4_rsgdn.inc (G9_RS_GDN_P4): the same head over 64 blocks, the same bits
        if (!rsg_used)
        kern<<<H, 512, 0, st_>>>((const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), q4g_on() ? cs : cs + p * half, q4g_on() ? cs : cs + (p ^ 1) * half,
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), ssm_[il].as<float>(), zp,
            Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, Hk, c.eps, 1.0f / sqrtf((float) SV),
            q4g_v<&Q4Step::conv>(), q4g_on() ? (int64_t) half : 0);
        if (rsg_used && !q4_fuse_q8_on()) out_gdn_f(il, 1);
        else out_gdn(il, 1);
        return;
    }
    const int kb = mv_split(L(il, "ssm_beta.weight"), xn_.as<float>(), E, beta_.as<float>());     // tiny N: split K over blocks
    const int ka = mv_split(L(il, "ssm_alpha.weight"), xn_.as<float>(), E, alpha_.as<float>());
    const int C = c.conv_dim();
    k_conv_step<<<(C + 255) / 256, 256, 0, st_>>>(qkv_.as<float>(), conv_[il].as<float>(), Vv(L(il, "ssm_conv1d.weight")), co_.as<float>(), C, c.ssm_conv);
    k_l2norm<<<2 * Hk, SV, 0, st_>>>(co_.as<float>(), SV, c.eps);   // q heads then k heads, contiguous
    k_gdn_gates<<<1, 64 * ((H + 63) / 64), 0, st_>>>(alpha_.as<float>(), beta_.as<float>(), Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")),
                                                    g_.as<float>(), b_.as<float>(), H, ka, kb);
    if (SV != 128) throw std::runtime_error("qwen35: gdn kernel built for state 128");
    const float* cq = co_.as<float>();
    k_gdn_step<128><<<dim3(H, 128 / 16), 256, 0, st_>>>(ssm_[il].as<float>(), cq, cq + c.key_dim(), cq + 2 * c.key_dim(), g_.as<float>(), b_.as<float>(),
                                        go_.as<float>(), Hk, 1.0f / sqrtf((float) SV));
    k_gated_norm<<<H, c.head_v_dim(), 0, st_>>>(go_.as<float>(), Vv(L(il, "ssm_norm.weight")), z_.as<float>(), gn_.as<float>(), c.head_v_dim(), c.eps);
    out_gdn_f(il, 1);
}

// G9_ATTN2: k_attn_split2 for gqa-6 attention (default 2; 0: the old k_attn_split / splitq kernels, an escape hatch)
static bool attn2_on() {
    static const bool on = !getenv("G9_ATTN2") || atoi(getenv("G9_ATTN2")) != 0;
    return on;
}

void Qwen35::layer_attn(int il, const int pos4[4], int nt, int pbase) {
    if (tree_active_) { layer_attn_tree(il, pos4, pbase, *tree_active_); return; }
    const QwenConfig & c = c_;
    const int E = c.n_embd, hd = c.head_dim;
    const bool dg = q4g_on();   // a decode graph's pass: rows and positions from the device
    const bool r8 = c.qwen4 && q4_r8_on() && !dg && !kv_rotor_ && !qsa_ip_q8_ && nt >= 1 && nt <= 5 && nt <= mv_cols_ && !attn_old_ &&
        !o_.reader && !split_ && !comm_ && !rs_ && !g_q4_slots && !kvh_ && E == Q4_E && hd == 256 &&
        c.n_head == 16 && c.n_head_kv == 2 && (!idx_on_ || (c.idx_dim == 128 && c.idx_pool == 4)) &&
        M(L(il, "attn_output.weight")).quant();
    if (r8) {
        static const int logged = fprintf(stderr, "qwen4: G9_R8_FUSE=1 active (attention, 1..5 columns)\n");
        (void) logged;
    }
    // Both trunk and draft used to call qsa_index immediately before layer_attn.
    if (c.qwen4 && idx_on_) qsa_index(il, nt, pbase, r8);
    if (!(m9_att_ & 1)) {
        if (r8 && nt == 1 && q8_src_ == xn_.as<float>() &&
            q4_r8_kv(M(L(il, "attn_k.weight")), M(L(il, "attn_v.weight")), q8_.p, kk_.as<float>(), vv_.as<float>(), st_))
            mv(L(il, "attn_q.weight"), xn_.as<float>(), E, qg_.as<float>(), nt);
        else
            mvm({{L(il, "attn_q.weight"), qg_.as<float>()}, {L(il, "attn_k.weight"), kk_.as<float>()}, {L(il, "attn_v.weight"), vv_.as<float>()}},
                xn_.as<float>(), E, nt);
    }
    if (pbase + nt > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    if (c.qwen4 && !r8 && q4_attn(il, pos4, nt, pbase, false)) return;   // QSA past the dense-exact range (qwen4_qsa.inc)
    const bool can_q8 = [&]() -> bool {
        if (!q4_fuse_q8_on() || nt > mv_cols_) return false;
        const DevMat & Wo = M(L(il, "attn_output.weight"));
        if (!Wo.quant() || pk16_use(c_, o_, rs_, Wo)) return false;
        const int64_t K = (int64_t) c.n_head * hd;
        if (rs_ && !rs_kcut(Wo, K)) return false;
#ifdef G9_GFX900
        if (rs_ && out_yf_on() && mv9_q8_on(Wo, nt)) return false;
#endif
        return true;
    }();
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    if (kv_rotor_) {
        if (c.qwen4) {
            const int nh = c.n_head, nkv = c.n_head_kv, G = nh / nkv;
            const int R = qsa_W_ > 0 ? qsa_W_ : o_.n_ctx;
            k_attn_prep<<<dim3(nh + nkv, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
                Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(),
                (uint8_t *) kk_.as<float>(), nullptr, nh, nkv, hd, c.eps, rp,
                dg ? 0 : pos4[0], dg ? 0 : pos4[1], dg ? 0 : pos4[2], dg ? 0 : pos4[3], 2, img_pos_,
                QInt<&Q4Step::row>(0), q4g_v<&Q4Step::pos>());
            uint16_t * kf = kv_kf_[il].as<uint16_t>(), * vf = kv_vf_[il].as<uint16_t>();
            q4_rotor4_rot_q(st_, q_.as<float>(), nt * nh, G, nkv, kvr_seed(il), kvr_p_.n_stage);
            const int step = std::max(1, kvr_p_.n_ring - kvr_p_.n_recent);
            for (int t0 = 0; t0 < nt; t0 += step) {
                const int nc = std::min(step, nt - t0);
                q4_rotor4_store(st_, kk_.as<float>() + (size_t) t0 * nkv * hd, vv_.as<float>() + (size_t) t0 * nkv * hd,
                                (uint8_t *) kv_k_[il].p, (uint8_t *) kv_v_[il].p, kf, vf, kvr_p_.n_sink, kvr_p_.n_ring,
                                nc, nkv, kvr_seed(il), kvr_p_.n_stage, q4g_v<&Q4Step::past>(t0, pbase + t0), R);
                for (int tk = t0; tk < t0 + nc; ++tk) {
                    const size_t qo = (size_t) tk * nh * hd;
                    const int n_kv_h = pbase + tk + 1;
                    const int CH = dg ? 32 : 32 * (((n_kv_h + 31) / 32 + attn_nch() - 1) / attn_nch());
                    const int nch = dg ? q4g_nch() : (n_kv_h + CH - 1) / CH;
                    const auto n_kv_arg = q4g_v<&Q4Step::past>(tk + 1, n_kv_h);
                    k_attn_split_rotor4<8><<<dim3(nkv, nch), 256, 0, st_>>>(q_.as<float>() + qo, (const uint8_t *) kv_k_[il].p,
                        (const uint8_t *) kv_v_[il].p, kf, vf, kvr_p_.n_sink, kvr_p_.n_recent, kvr_p_.n_ring,
                        attn_part_.as<float>(), n_kv_arg, nkv, CH, c.attn_scale, nh);
                    attn_combine_nogate(st_, attn_part_.as<float>(), ao_.as<float>() + qo, nch, nh);
                }
            }
            q4_rotor4_unrot_gate(st_, ao_.as<float>(), gate_.as<float>(), can_q8 ? (block_q8_1 *) q8_.p : nullptr,
                                 nt * nh, G, nkv, kvr_seed(il), kvr_p_.n_stage);
            if (can_q8) q8_src_ = ao_.as<float>();
            out_attn(il, nt);
            return;
        }
        k_attn_prep<<<dim3(c.n_head + c.n_head_kv, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
            Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(),
            (uint8_t *) kk_.as<float>(), nullptr, c.n_head, c.n_head_kv, hd, c.eps, rp,
            pos4[0], pos4[1], pos4[2], pos4[3], 2, img_pos_);
        const KvRotorCache kvr = kvr_cache(il);
        const int G = c.n_head / c.n_head_kv;
        const int step = std::max(1, kvr_p_.n_ring - kvr_p_.n_recent);
        for (int t0 = 0; t0 < nt; t0 += step) {
            const int n = std::min(step, nt - t0);
            kv_rotor_store_f32(st_, kvr, kk_.as<float>() + (size_t) t0 * c.n_head_kv * hd,
                               vv_.as<float>() + (size_t) t0 * c.n_head_kv * hd, n, pbase + t0);
            for (int tk = t0; tk < t0 + n; ++tk) {
                const size_t qo = (size_t) tk * c.n_head * hd;
                kv_rotor_rotate_q(st_, kvr, q_.as<float>() + qo, q_.as<float>() + qo, G);
                const int nch = kv_rotor_chunks(kvr, G, pbase + tk + 1);
                kv_rotor_attn_decode(st_, kvr, q_.as<float>() + qo, G, c.attn_scale, pbase + tk, nullptr,
                                     nullptr, 0, nch, attn_part_.as<float>(), ao_.as<float>() + qo);
            }
        }
        const int n_ao = nt * c.n_head * hd;
        k_attn_gate_q8<<<(n_ao + 255) / 256, 256, 0, st_>>>(ao_.as<float>(), gate_.as<float>(),
                                                             can_q8 ? (block_q8_1 *) q8_.p : nullptr, n_ao);
        if (can_q8) q8_src_ = ao_.as<float>();
        out_attn(il, nt);
        return;
    }
    uint8_t * kc = (uint8_t *) kv_k_[il].p + (dg ? 0 : (size_t) pbase * c.n_head_kv * kv_rb_);
    uint8_t * vc = (uint8_t *) kv_v_[il].p + (dg ? 0 : (size_t) pbase * c.n_head_kv * kv_rb_);
    if (r8 && idx_on_) {
        const Q4R8Index ix{kidx_.as<float>(), ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")),
                           ip_[il].as<__half>(), q4_pool_pos_.as<int>(), pbase, pos_off_};
        k_q4_r8_prep<<<dim3(c.n_head + c.n_head_kv + 1, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
            Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(), kc, vc,
            c.n_head, c.n_head_kv, hd, c.eps, rp, pos4[0], pos4[1], pos4[2], pos4[3], kvq8_ ? 1 : 0, img_pos_, ix);
        if (q4_attn(il, pos4, nt, pbase, true)) return;   // selected attention sees the new pools and KV rows
    } else {
        k_attn_prep<<<dim3(c.n_head + c.n_head_kv, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
            Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(), kc, vc,
            c.n_head, c.n_head_kv, hd, c.eps, rp, dg ? 0 : pos4[0], dg ? 0 : pos4[1], dg ? 0 : pos4[2], dg ? 0 : pos4[3], kvq8_ ? 1 : 0, img_pos_,
            q4g_v<&Q4Step::row>(), q4g_v<&Q4Step::pos>());
    }
    if (dg && nt == 1 && c.qwen4) {   // decode()'s launch below with a fixed grid: chunks past the last key are empty (m = -inf: the combine skips them)
        k_attn_split<8><<<dim3(c.n_head_kv, q4g_nch()), 256, 0, st_>>>(q_.as<float>(), kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(),
            q4g_v<&Q4Step::past>(1), c.n_head_kv, 32, c.attn_scale, c.n_head);
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), q4g_nch(), c.n_head, can_q8 ? (block_q8_1 *) q8_.p : nullptr);
        if (can_q8) q8_src_ = ao_.as<float>();
        out_attn(il, nt);
        return;
    }
    auto chf = [](int n) { return 32 * (((n + 31) / 32 + attn_nch() - 1) / attn_nch()); };   // decode()'s chunk size for n keys
    const bool a2 = attn2_on() && c.n_head / c.n_head_kv == 6;   // k_attn_split2 (decode, multi-query, prefill groups)
    const uint8_t * Kp = (const uint8_t *) kv_k_[il].p, * Vp = (const uint8_t *) kv_v_[il].p;
    if (dg && nt == 1) {   // Qwen3.8-27B (graph27.inc): the per-token launch below with the key's chunk size and attn_nch() chunks, n_kv from the device
        const dim3 gr(c.n_head_kv, q4g_nch());
        const int CH = q4g_ch();
        const QInt<&Q4Step::past> nk = q4g_v<&Q4Step::past>(1);
#define G9_AG(G) k_attn_split<G><<<gr, 256, 0, st_>>>(q_.as<float>(), kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), nk, c.n_head_kv, CH, c.attn_scale, c.n_head)
        if (a2) k_attn_split2<6, false, 1, 1><<<gr, 256, 0, st_>>>(q_.as<float>(), Kp, Vp, attn_part_.as<float>(), nk, c.n_head_kv, CH, c.attn_scale, c.n_head);
        else switch (c.n_head / c.n_head_kv) {
            case 1: G9_AG(1); break; case 2: G9_AG(2); break; case 3: G9_AG(3); break; case 4: G9_AG(4); break;
            case 5: G9_AG(5); break; case 6: G9_AG(6); break; case 7: G9_AG(7); break; default: G9_AG(8); break;
        }
#undef G9_AG
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), q4g_nch(), c.n_head, can_q8 ? (block_q8_1 *) q8_.p : nullptr);
        if (can_q8) q8_src_ = ao_.as<float>();
        out_attn(il, nt);
        return;
    }
    if (dg && !c.qwen4) {   // a check of 2 to NMAX columns (graph27.inc): the groups of at most 5 below, the key's chunk size and grid
        const int nch = q4g_nch(), CH = q4g_ch(), st = nt <= 5 ? nt : nt <= 10 ? (nt + 1) / 2 : 5;
        const dim3 gr(c.n_head_kv, nch);
        for (int g0 = 0; g0 < nt; g0 += st) {
            const int nq = std::min(st, nt - g0);
            const size_t qo = (size_t) g0 * c.n_head * hd;
            auto * kern = nq == 1 ? k_attn_split2<6, false, 1, 1> : nq == 2 ? k_attn_split2<6, false, 1, 2> : nq == 3 ? k_attn_split2<6, false, 1, 3>
                        : nq == 4 ? k_attn_split2<6, false, 1, 4> : k_attn_split2<6, false, 1, 5>;
            kern<<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, attn_part_.as<float>(), q4g_v<&Q4Step::past>(g0 + 1), c.n_head_kv, CH, c.attn_scale, c.n_head);
            attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nq * c.n_head,
                         can_q8 ? (block_q8_1 *) q8_.p + qo / 32 : nullptr);
        }
        if (can_q8) q8_src_ = ao_.as<float>();
        out_attn(il, nt);
        return;
    }
    static const bool pertok = getenv("G9_ATTN_PERTOK") != nullptr;
    constexpr int AQN = 5;   // query tokens a launch of the kernels below (their local memory: 8 do not fit)
    static const bool aq8 = getenv("G9_ATTNQ_Q8") != nullptr;   // q8_0 multi-query: compute-bound, +3 % at 32K, -4 % at 258K: opt-in
    if (nt > 1 && nt <= AQN && !attn_old_ && !pertok && (!kvq8_ || aq8) && c.n_head / c.n_head_kv == 6 && chf(pbase + 1) == chf(pbase + nt)) {
        const int n0 = pbase + 1, CH = chf(pbase + nt), nch = (pbase + nt + CH - 1) / CH;
        const dim3 gr(c.n_head_kv, nch);
#define G9_AQ(NQ) if (a2) { if (kvq8_) k_attn_split2<6, true, 1, NQ><<<gr, 256, 0, st_>>>(q_.as<float>(), Kp, Vp, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                          else k_attn_split2<6, false, 1, NQ><<<gr, 256, 0, st_>>>(q_.as<float>(), Kp, Vp, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); } \
                  else if (kvq8_) k_attn_splitq_q8<6, NQ><<<gr, 256, 0, st_>>>(q_.as<float>(), (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                  else k_attn_splitq<6, NQ><<<gr, 256, 0, st_>>>(q_.as<float>(), kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head)
        switch (nt) { case 2: G9_AQ(2); break; case 3: G9_AQ(3); break; case 4: G9_AQ(4); break; default: G9_AQ(5); break; }
#undef G9_AQ
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), nch, nt * c.n_head, can_q8 ? (block_q8_1 *) q8_.p : nullptr);
        if (can_q8) q8_src_ = ao_.as<float>();
        out_attn(il, nt);
        return;
    }
    static const bool apf_old = getenv("G9_ATTN_PF_OLD") != nullptr;
    if (nt > NMAX && gemm_ && !kvq8_ && !attn_old_ && !apf_old) {   // prefill chunk: attention as GEMMs over the f16 cache
        gemm_->attn(q_.as<float>(), kv_k_[il].p, kv_v_[il].p, gate_.as<float>(), ao_.as<float>(), nt, pbase, c.n_head, c.n_head_kv, hd,
                    c.attn_scale);
        out_attn(il, nt);
        return;
    }
    const bool wide = nt > AQN && nt <= NMAX && !pertok && (!kvq8_ || aq8) && chf(pbase + 1) == chf(pbase + nt);   // a check of 6 to 8 tokens: two groups
    if ((nt > NMAX || wide) && !attn_old_ && c.n_head / c.n_head_kv == 6) {   // prefill chunk: groups of AQN query tokens
        // (a check of 11 to NMAX tokens: groups of AQN as a prefill chunk's; the kernels take at most AQN query tokens)
        for (int g0 = 0, st = wide && nt <= 2 * AQN ? (nt + 1) / 2 : AQN; g0 < nt; g0 += st) {
            const int nq = std::min(st, nt - g0), nk = pbase + g0 + nq;
            const int n0 = pbase + g0 + 1, CH = chf(nk), nch = (nk + CH - 1) / CH;
            const dim3 gr(c.n_head_kv, nch);
            const float * qp = q_.as<float>() + (size_t) g0 * c.n_head * hd;
#define G9_AP(NQ) if (a2) { if (kvq8_) k_attn_split2<6, true, 1, NQ><<<gr, 256, 0, st_>>>(qp, Kp, Vp, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                          else k_attn_split2<6, false, 1, NQ><<<gr, 256, 0, st_>>>(qp, Kp, Vp, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); } \
                  else if (kvq8_) k_attn_splitq_q8<6, NQ><<<gr, 256, 0, st_>>>(qp, (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p, attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                  else k_attn_splitq<6, NQ><<<gr, 256, 0, st_>>>(qp, kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), n0, c.n_head_kv, CH, c.attn_scale, c.n_head)
            switch (nq) { case 1: G9_AP(1); break; case 2: G9_AP(2); break; case 3: G9_AP(3); break; case 4: G9_AP(4); break; default: G9_AP(5); break; }
#undef G9_AP
            const size_t qo = (size_t) g0 * c.n_head * hd;
            attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nq * c.n_head,
                         can_q8 ? (block_q8_1 *) q8_.p + qo / 32 : nullptr);
        }
        if (can_q8) q8_src_ = ao_.as<float>();
        out_attn(il, nt);
        return;
    }
    if (c.qwen4 && q4_attn_cols(il, nt, pbase, r8)) { out_attn(il, nt); return; }
    if (dg) throw std::runtime_error("qwen4: this attention path has no graph form");   // q4g_begin keeps it out
    for (int tk = 0; tk < nt; ++tk) {   // token tk sees keys 0 .. pbase + tk (its own launch: decode()'s chunking)
    const int n_kv = pbase + tk + 1;
    const size_t qo = (size_t) tk * c.n_head * hd;
    if (attn_old_) {
        k_attn_decode<<<c.n_head, hd, 0, st_>>>(q_.as<float>() + qo, kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), gate_.as<float>() + qo,
            ao_.as<float>() + qo, scores_.as<float>(), n_kv, c.n_head_kv, hd, c.n_head / c.n_head_kv, c.attn_scale, o_.n_ctx);
    } else {   // chunks of a multiple of 32 keys, at most 256 of them
        const int CH = 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch()), nch = (n_kv + CH - 1) / CH;
        const dim3 gr(c.n_head_kv, nch);
#define G9_AS(G) if (kvq8_) k_attn_split_q8<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p, attn_part_.as<float>(), n_kv, c.n_head_kv, CH, c.attn_scale, c.n_head); \
                 else k_attn_split<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), n_kv, c.n_head_kv, CH, c.attn_scale, c.n_head)
        if (a2) {
            if (kvq8_) k_attn_split2<6, true, 1, 1><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, attn_part_.as<float>(), n_kv, c.n_head_kv, CH, c.attn_scale, c.n_head);
            else k_attn_split2<6, false, 1, 1><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, attn_part_.as<float>(), n_kv, c.n_head_kv, CH, c.attn_scale, c.n_head);
        } else
        switch (c.n_head / c.n_head_kv) {
            case 1: G9_AS(1); break; case 2: G9_AS(2); break; case 3: G9_AS(3); break; case 4: G9_AS(4); break;
            case 5: G9_AS(5); break; case 6: G9_AS(6); break; case 7: G9_AS(7); break; default: G9_AS(8); break;
        }
#undef G9_AS
        if (r8 && nt == 1) {
            q4_r8_combine(st_, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), q8_.p, c.n_head, Q4R8Chunks{{nch}});
            q8_src_ = ao_.as<float>();
        } else attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, c.n_head,
                            can_q8 ? (block_q8_1 *) q8_.p + qo / 32 : nullptr);
    }
    }
    if (!attn_old_ && can_q8 && !(r8 && nt == 1)) q8_src_ = ao_.as<float>();
    out_attn(il, nt);
}

void Qwen35::layer_ffn(int il, int nt) {
    if (c_.moe) { layer_moe(il, nt); return; }
    ffn_dense(il, nt, "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", t_.as<float>());
}

// Forward verification: keep activations in registers through the
// SwiGLU and Q8 conversion. Each group of four lanes owns one Q8 block.
template<bool Glu>
__global__ void k_ffn_pack8(const float4 *g, const float4 *u, block_q8_1 *dst, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const float4 ga = g[2*i], gb = g[2*i+1], ua = u[2*i], ub = u[2*i+1];
    float v[8] = {ga.x,ga.y,ga.z,ga.w,gb.x,gb.y,gb.z,gb.w};
    const float a[8] = {ua.x,ua.y,ua.z,ua.w,ub.x,ub.y,ub.z,ub.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = v[j];
        if constexpr (Glu) v[j] = a[j] * (x / (1.0f + __expf(-x)));
        else v[j] = (x / (1.0f + expf(-x))) * a[j];
    }
    q8_1_store8(v, dst, i);
}

void Qwen35::ffn_dense(int il, int nt, const char * gate, const char * up, const char * down, float * out) {
    if (rs_ && !c_.moe) { ffn_dense_rs(il, nt, gate, up, down, out); return; }
    const int E = c_.n_embd;
    const std::string gn = L(il, gate), un = L(il, up), dn = L(il, down);
    const DevMat & Wg = M(gn), & Wu = M(un);
    const int F = (int) Wu.L.N;
    if (nt == 1 && q8_src_ == xn_.as<float>() && mv_q8_glu(Wu, Wg, q8_.p, fh_.as<float>(), st_)) {   // gate + up + SWIGLU in one kernel
        mv(dn, fh_.as<float>(), F, out);
        return;
    }
    mvm({{gn, fg_.as<float>()}, {un, fu_.as<float>()}}, xn_.as<float>(), E, nt);
    const int n = nt * F;
    static const bool pack = !getenv("G9_DENSE_PACK") || atoi(getenv("G9_DENSE_PACK"));
    if (pack && !c_.moe && nt >= 1 && nt <= mv_cols_ && F % 32 == 0) {
        const DevMat & Wd = M(dn);
        if (Wd.quant() && Wd.L.K == F && !pk16_use(c_, o_, rs_, Wd)) {
            const float4 *g = fg_.as<float4>(), *u = fu_.as<float4>();
            const int groups = n / 8, blocks = (groups + 127) / 128;
            if (nt > 1 && mv_q8_glu_ok(Wu, Wg))
                k_ffn_pack8<true><<<blocks,128,0,st_>>>(g,u,(block_q8_1 *)q8_.p,groups);
            else k_ffn_pack8<false><<<blocks,128,0,st_>>>(g,u,(block_q8_1 *)q8_.p,groups);
            q8_src_ = nullptr;
            if (nt == 1) mvq(Wd, out);
            else mvq8n(Wd, q8_.p, F / QK8, out, Wd.L.N, nt);
            return;
        }
    }
    if (nt > 1 && mv_q8_glu_ok(Wu, Wg))   // decode() fuses this pair: its epilogue formula
        k_silu_mul_glu<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fh_.as<float>(), n);
    else k_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fh_.as<float>(), n);
    mv(dn, fh_.as<float>(), F, out, nt);
}

// qwen35moe FFN (llama.cpp src/models/qwen35moe.cpp build_layer_ffn) on xn_ (and its q8_1 in q8_), nt rows, into t_:
//   router: softmax(ffn_gate_inp . x), top K, weights renormalised (k_moe_route, fp32 throughout)
//   experts: down_e(silu(gate_e . x) * up_e . x) for the K chosen e; shared expert: the same with *_shexp, scaled by
//   sigmoid(ffn_gate_inp_shexp . x); t_ = the weighted expert sum + the scaled shared expert
// nt <= mv_cols_ (decode, forward_n, decode_batch, short MTP runs): the (token, slot) pairs as nt K rows, ids read on
// the device (mv_q8_ids, no host sync). A prefill chunk: the ids to the host, rows grouped by expert (Inkling::moe).
void Qwen35::layer_moe(int il, int nt) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used, NE = c.n_expert, nz = nt * K;
    // row split: this card's half of the routed experts' rows (the trunk's; the MTP block's when G9_RS_MTP cut them)
    const bool rs = rs_ && (il < c.n_layer || (!c.gate_up_merged && M(L(il, "ffn_gate_exps.weight")).L.N == F / 2));
    if (rs && nt <= mv_cols_) {
        if (q4_moe_rs(il, nt)) return;
        if (il < c.n_layer) {
            auto ty = [&](const char * n) { return std::string(ggml_type_name(M(L(il, n)).L.type)); };
            throw std::runtime_error("row split: these expert types are not supported: " + L(il, "") + " gate " + ty("ffn_gate_exps.weight") + ", up " +
                                     ty("ffn_up_exps.weight") + ", down " + ty("ffn_down_exps.weight"));
        }
        // il >= c.n_layer (MTP block, e.g. non-Q8_0 shared expert): fall through to sharded rs+fcol layer_moe path below.
    }
    if (!rs && c.qwen4 && q4_moe(il, nt)) return;
    // G9_RS_FFN_COL (tsplit.inc rs_fcol): the down holds this card's half of the columns for every row; its partial
    // outputs are summed (rs_ksum) instead of the SwiGLU halves joined before it and the output halves after it
    const bool fcol = rs && M(L(il, "ffn_down_exps.weight")).L.K == F / 2;
    const int Fr = rs ? F / 2 : F, Er = rs && !fcol ? E / 2 : E;   // rows of gate / up and of down held here
    // row split: SwiGLU writes this card's half rows to myq_ (free by then), both halves meet in mhq_
    block_q8_1 * hql = (block_q8_1 *) (rs ? myq_.p : mhq_.p);
    auto hjoin = [&](int n) { if (rs && !fcol) { part(PFFN); comm_->join(ts_rank_, myq_.p, Fr / 32 * 9, mhq_.p, F / 32 * 9, Fr / 32 * 9, n, st_); part(PJOIN); } };
    const uint4 * Wrb = c.qwen4 ? q4_rb16(il) : nullptr;   // direct packed BF16 router (G9_Q4_ROUTER_BF16=1)
    const float * Wr32 = (c.qwen4 && !Wrb) ? Vv(L(il, "ffn_gate_inp.weight")) : nullptr;   // qwen4: raw fp32 rows (k_router_f32)
    const DevMat * Wrp = (Wr32 || Wrb) ? nullptr : &M(L(il, "ffn_gate_inp.weight"));
    if (Wrp && Wrp->quant()) throw std::runtime_error("qwen35: a quantized router (ffn_gate_inp) is not supported");
    // gate / up: separate (Wg, Wu) or merged (Wg = ffn_gate_up_exps, 2 F rows an expert, gate first; Wu unused): one
    // launch writes both, g / u rows 2 F apart in mg_
    const bool mrg = c.gate_up_merged;
    const DevMat & Wg = M(L(il, mrg ? "ffn_gate_up_exps.weight" : "ffn_gate_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Wu = mrg ? Wg : M(L(il, "ffn_up_exps.weight"));
    const bool packed = Wg.L.r11 || Wu.L.r11 || Wd.L.r11;
    const bool cached = Wg.exps || Wu.exps || Wd.exps;   // ExpCache: per-expert pointers, W.d is null
    if (cached) {
        static const bool dbg = getenv("G9_MOE_LOOP") || getenv("G9_MOE_CHECK");
        static const int said = dbg ? fprintf(stderr, "qwen4: G9_MOE_LOOP and G9_MOE_CHECK are ignored with the expert cache (G9_EXP_CACHE=0 turns it off)\n") : 0;
        (void) said;
    }
    if (packed && (nt <= mv_cols_ || !Wg.L.r11 || !Wu.L.r11 || !Wd.L.r11))
        throw std::runtime_error("qwen4: R11 weights reached an incompatible MoE path");
    if (!Wg.quant() || !Wu.quant() || !Wd.quant()) throw std::runtime_error("qwen35: float expert matrices are not supported");
    const int64_t GS = mrg ? 2 * (int64_t) F : F;   // floats between rows of mg_ (and mu_)
    float * gp = mg_.as<float>(), * up = mrg ? gp + F : mu_.as<float>();
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    // 1. router logits in fp32 (the file's fp32 / bf16 weights; an fp16 GEMM could reorder near ties), softmax top K
    static const bool rgemm = !getenv("G9_ROUTER_GEMM") || atoi(getenv("G9_ROUTER_GEMM")) != 0;   // prefill: tiled GEMM router (0: the matvec, A/B)
    if (Wrb && rgemm && nt > mv_cols_ && E % 512 == 0 && NE % 4 == 0 && !(((uintptr_t) x | (uintptr_t) mlog_.p) & 15)) {
        const dim3 g64((NE + 63) / 64, (nt + 63) / 64);
        k_router_gemm_bf16<<<g64, 256, 0, st_>>>(Wrb, x, E, NE, nt, mlog_.as<float>());
    } else if (Wrb) {
        k_router_bf16<<<dim3((NE + 3) / 4, nt), 256, 0, st_>>>(Wrb, x, E, NE, mlog_.as<float>());
    } else if (Wr32 && rgemm && nt > mv_cols_ && E % 32 == 0)
    {   // G9_ROUTER_T=64: 64 x 64 tiles; default 32 x 32 (same sums, 4x the blocks: 256 experts x 512 tokens was 32 blocks)
        static const int rt = getenv("G9_ROUTER_T") ? atoi(getenv("G9_ROUTER_T")) : 32;   // G9_ROUTER_PF=0: no tile prefetch
        static const bool rpf = !getenv("G9_ROUTER_PF") || atoi(getenv("G9_ROUTER_PF")) != 0;
        const dim3 g64((NE + 63) / 64, (nt + 63) / 64), g32((NE + 31) / 32, (nt + 31) / 32);
        float * lg = mlog_.as<float>();
        if (moe_glue() && NE % 4 == 0 && !(((uintptr_t) Wr32 | (uintptr_t) x | (uintptr_t) lg) & 15))
            k_router_gemm_s7<<<g64, 256, 0, st_>>>(Wr32, x, E, NE, nt, lg);
        else if (rt == 64) { if (rpf) k_router_gemm<64, 64, true><<<g64, 256, 0, st_>>>(Wr32, x, E, NE, nt, lg); else k_router_gemm<64, 64, false><<<g64, 256, 0, st_>>>(Wr32, x, E, NE, nt, lg); }
        else if (rpf) k_router_gemm<32, 32, true><<<g32, 256, 0, st_>>>(Wr32, x, E, NE, nt, lg);
        else k_router_gemm<32, 32, false><<<g32, 256, 0, st_>>>(Wr32, x, E, NE, nt, lg);
    }
    else if (Wr32) k_router_f32<<<dim3((NE + 3) / 4, nt), 256, 0, st_>>>(Wr32, x, E, NE, mlog_.as<float>());
    else mv_f32(*Wrp, 0, x, E, mlog_.as<float>(), NE, nt, st_);
    int * ids = msel_.as<int>();
    float * wts = (float *) (ids + (size_t) mnb_ * K), * sg = wts + (size_t) mnb_ * K;
    if (c.qwen4 && moe_glue() && NE <= 256 && K <= 64)
        k_moe_route_s7<<<(nt + 3) / 4, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg, nt);
    else if (c.qwen4) k_moe_route2<<<nt, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg);
    else k_moe_route<<<nt, 256, 0, st_>>>(mlog_.as<float>(), NE, K, c.expert_weights_scale, Vv(L(il, "ffn_gate_inp_shexp.weight")), x, E, ids, wts, sg);
    const int nwe = (int) (q8_bytes(E) / 4);
    const int * srow = nullptr;
    auto nogk = [&](const DevMat & W) {
        return std::runtime_error(std::string("qwen35: no grouped matvec for the ") + ggml_type_name(W.L.type) + (W.L.row ? " ROW" : "") + " experts");
    };
    if (nt <= mv_cols_) {
        // 2a. row z = t K + k: x's q8_1 row of token t (one token: q8_ itself), expert ids[z]
        const void * y = q8_.p;
        int64_t yz = 0;
        if (nt > 1) { k_moe_rows<<<nz, 256, 0, st_>>>((const uint32_t *) q8_.p, nullptr, K, nwe, (uint32_t *) myq_.p); y = myq_.p; yz = E / QK8; }
        if (mrg || !mv_q8_ids2(Wg, Wu, ids, nz, y, yz, gp, up, GS, st_)) {   // gate + up: one launch when they match
            if (!mv_q8_ids(Wg, ids, nz, y, yz, gp, GS, st_)) throw nogk(Wg);
            if (!mrg && !mv_q8_ids(Wu, ids, nz, y, yz, up, GS, st_)) throw nogk(Wu);
        }
        block_q8_1 * const hq_out = (rs && !fcol) ? hql : (block_q8_1 *) mhq_.p;
        k_swiglu_q8<<<dim3((Fr + 255) / 256, nz), 256, 0, st_>>>(gp, up, Fr, GS, hq_out);
        if (rs && !fcol) hjoin(nz);
        const int64_t dk = fcol ? Fr : F;
        if (!mv_q8_ids(Wd, ids, nz, mhq_.p, dk / QK8, mdn_.as<float>(), Er, st_)) throw nogk(Wd);
        // debug: each slot against one mv_q8 of its expert, same inputs; the first one-token step of each layer (a prompt
        // runs through prefill / forward_n, so n_past_ is never 0 here in practice)
        // (not with ExpCache: mv_q8 reads W.d, which cached experts do not have)
        if (moe_check_ && !cached && nt == 1 && moe_checked_.insert(il).second) {
            std::vector<int> hid(K);
            G9_CK(hipMemcpyAsync(hid.data(), ids, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            auto chk = [&](const DevMat & W, const char * name, const void * y0, int64_t ys, const float * got, int64_t os) {
                const int64_t N = W.L.N;
                DevBuf ref((size_t) N * 4);
                std::vector<float> a((size_t) N), b((size_t) N);
                for (int z = 0; z < K; ++z) {
                    mv_q8(W, hid[z], (const block_q8_1 *) y0 + z * ys, W.L.K / QK8, ref.as<float>(), N, 1, st_);
                    G9_CK(hipMemcpyAsync(b.data(), ref.p, (size_t) N * 4, hipMemcpyDeviceToHost, st_));
                    G9_CK(hipMemcpyAsync(a.data(), got + (size_t) z * os, (size_t) N * 4, hipMemcpyDeviceToHost, st_));
                    G9_CK(hipStreamSynchronize(st_));
                    float md = 0, mr = 0;
                    for (int64_t i = 0; i < N; ++i) { md = fmaxf(md, fabsf(a[i] - b[i])); mr = fmaxf(mr, fabsf(b[i])); }
                    fprintf(stderr, "moe check blk %d %s slot %d expert %d (%s): max diff %g (max %g)\n", il, name, z, hid[z], ggml_type_name(W.L.type), md, mr);
                }
            };
            chk(Wg, mrg ? "gate_up" : "gate", q8_.p, 0, gp, GS);
            if (!mrg) chk(Wu, "up", q8_.p, 0, up, GS);
            chk(Wd, "down", mhq_.p, F / QK8, mdn_.as<float>(), E);
        }
    } else {
        // 2b. prefill chunk: rows grouped by expert, each expert's rows padded to 8 (pad rows: token 0, outputs unused), one
        // launch a matrix over (expert, row tile) items; MMQ items (NVFP4 / Q8_0 experts) as Inkling; per-expert mv_q8
        // launches when a type has no item kernel (or G9_MOE_LOOP=1)
        const DevMat * Wm[3] = {&Wg, &Wu, &Wd};
        static const bool loop = getenv("G9_MOE_LOOP") != nullptr;
        static const bool mmq = !getenv("G9_MOE_MMQ") || atoi(getenv("G9_MOE_MMQ")) != 0;
        int step[3];
        bool items = !loop || cached, mm[3], pk[3];   // pk: gfx900's packed K-quant kernels (mmqk_pk.inc); they read v4, not R11's layout
        for (int j = 0; j < 3; ++j) {
            const int ng = mmq ? mv_mmq_cols(*Wm[j]) : 0, np = ng > 0 && !packed ? mmqk_pk_cols(*Wm[j]) : 0, nc = np > 0 ? np : ng;
            pk[j] = np > 0;
            mm[j] = nc > 0;
            step[j] = nc > 0 ? nc : mv_q8_items_nt(*Wm[j]);
            items = items && step[j] > 0;
        }
        if (cached && !items) throw std::runtime_error("qwen4: the expert cache needs a grouped prefill kernel for these expert types (G9_EXP_CACHE=0 turns it off)");
        // A live tune change must never send packed bytes to a v4-only reader.
        if (packed && (!items || !mm[0] || !mm[1] || !mm[2] ||
                       !q4_r11_mmq_ok(Wg.L) || !q4_r11_mmq_ok(Wu.L) || !q4_r11_mmq_ok(Wd.L)))
            throw std::runtime_error("qwen4: R11 prefill requires standard MMQ items");
        // G9_MOE_DEV (default: on with the layer split, off on one card): with MMQ for every expert matrix the rows and items
        // are built on the device (k_moe_group) and the kernels launched for the most rows / items a chunk can have: no ids
        // readback and stream sync a layer, so the host keeps queueing (a layer split's two cards run different chunks at once)
        static const int mdev_env = getenv("G9_MOE_DEV") ? (atoi(getenv("G9_MOE_DEV")) != 0) : -1;
        // row split: the cards' rows meet only when the SwiGLU halves or the output halves are joined; with the down cut by columns
        // (fcol) each card sums its own rows into whole outputs, so k_moe_group's own (atomic) row order is fine
        const bool mdev = (!rs || fcol) && (mdev_env >= 0 ? mdev_env != 0 : split_ != 0 || fcol);
        auto mmq_it = [&](int j, const int * it, int n, const void * y, int64_t ys, float * out, int64_t os) {
            if (pk[j]) mmqk_pk_items(*Wm[j], it, n, y, ys, out, os, st_);
            else mv_mmq_items(*Wm[j], it, n, y, ys, out, os, st_);
        };
        auto rows = [&](const int * tok, int n, const int * cnt) {
            k_moe_rows<<<n, 256, 0, st_>>>((const uint32_t *) q8_.p, tok, K, nwe, (uint32_t *) myq_.p, cnt);
        };
        if (mdev && items && mm[0] && (mrg || mm[1]) && mm[2] && NE <= 512) {
            const int ne = std::min(NE, nz), nrmax = std::min(mrows_max_, nz + 7 * ne);
            int * d = mrow_.as<int>();
            int * rtok = d, * srw = d + mrows_max_, * it0 = srw + nz, * cn = d + 7 * (size_t) mrows_max_ + (size_t) mnb_ * K;
            MoeItems mi{};
            for (int j = 0; j < 3; ++j) {
                mi.it[j] = it0 + (size_t) j * 2 * mrows_max_;
                mi.m[j] = (j == 1 && mrg) ? 0 : step[j];
                mi.imax[j] = mi.m[j] ? std::min(nrmax / 8, (nrmax + step[j] - 1) / step[j] + ne) : 0;
            }
            if (moe_glue() && NE <= 512) k_moe_group_s7<<<1, 1024, 0, st_>>>(ids, nz, K, NE, mi, rtok, srw, cn);
            else k_moe_group<<<1, 1024, 0, st_>>>(ids, nz, K, NE, mi, rtok, srw, cn);
            rows(rtok, nrmax, cn);
            mmq_it(0, mi.it[0], mi.imax[0], myq_.p, E / QK8, gp, GS);
            if (!mrg) mmq_it(1, mi.it[1], mi.imax[1], myq_.p, E / QK8, up, GS);
            k_swiglu_q8<<<dim3((Fr + 255) / 256, nrmax), 256, 0, st_>>>(gp, up, Fr, GS, hql, cn);
            hjoin(nrmax);
            if (fcol) mmq_it(2, mi.it[2], mi.imax[2], hql, Fr / QK8, mdn_.as<float>(), Er);
            else mmq_it(2, mi.it[2], mi.imax[2], mhq_.p, F / QK8, mdn_.as<float>(), Er);
            srow = srw;
        } else {
        mids_h_.resize(nz);
        G9_CK(hipMemcpyAsync(mids_h_.data(), ids, (size_t) nz * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        const int PAD = items ? 8 : 1;
        std::vector<int> cnt(NE, 0), off(NE + 1, 0);
        for (int i = 0; i < nz; ++i) {
            if (mids_h_[i] < 0 || mids_h_[i] >= NE) throw std::runtime_error("qwen35: moe: expert id out of range");
            ++cnt[mids_h_[i]];
        }
        for (int e = 0; e < NE; ++e) off[e + 1] = off[e] + (cnt[e] + PAD - 1) / PAD * PAD;
        const int nr = off[NE];
        if (nr > mrows_max_) throw std::runtime_error("qwen35: moe rows");
        // host layout: [row -> token (mrows_max_)][slot -> row (nz)][gate, up, down items (2 mrows_max_ ints each)]
        mrow_h_.assign((size_t) mrows_max_ + nz + 6 * (size_t) mrows_max_, 0);
        int * h_tok = mrow_h_.data(), * h_srow = h_tok + mrows_max_, * h_it = h_srow + nz;
        std::vector<int> fill(off.begin(), off.end() - 1);
        for (int i = 0; i < nz; ++i) { const int r = fill[mids_h_[i]]++; h_tok[r] = i / K; h_srow[i] = r; }
        int n_it[3] = {0, 0, 0};
        if (items)
            for (int j = 0; j < 3; ++j) {
                int * hl = h_it + (size_t) j * 2 * mrows_max_;
                for (int e = 0; e < NE; ++e)
                    for (int r = off[e]; r < off[e + 1]; r += step[j]) {   // MMQ items carry their row count (e | rows << 16)
                        hl[2 * n_it[j]] = mm[j] ? e | std::min(step[j], off[e + 1] - r) << 16 : e;
                        hl[2 * n_it[j] + 1] = r;
                        ++n_it[j];
                    }
            }
        int * d = mrow_.as<int>();
        G9_CK(hipMemcpyAsync(d, mrow_h_.data(), mrow_h_.size() * 4, hipMemcpyHostToDevice, st_));
        const int * rtok = d, * srw = d + mrows_max_, * dit = srw + nz;
        rows(rtok, nr, nullptr);
        auto run = [&](int j, const void * y, int64_t ys, float * out, int64_t os) {
            const DevMat & W = *Wm[j];
            const int * it = dit + (size_t) j * 2 * mrows_max_;
            if (items && mm[j]) mmq_it(j, it, n_it[j], y, ys, out, os);
            else if (items) mv_q8_items(W, it, n_it[j], y, ys, out, os, st_);
            else
                for (int e = 0; e < NE; ++e)
                    if (cnt[e]) mv_q8(W, e, (const char *) y + (size_t) off[e] * ys * Q8_BYTES, ys, out + (size_t) off[e] * os, os, cnt[e], st_);
        };
        run(0, myq_.p, E / QK8, gp, GS);
        if (!mrg) run(1, myq_.p, E / QK8, up, GS);
        k_swiglu_q8<<<dim3((Fr + 255) / 256, nr), 256, 0, st_>>>(gp, up, Fr, GS, hql);
        hjoin(nr);
        if (fcol) run(2, hql, Fr / QK8, mdn_.as<float>(), Er);
        else run(2, mhq_.p, F / QK8, mdn_.as<float>(), Er);
        srow = srw;
        }
    }
    // 3. the shared expert (q8_ still holds x: the routed part wrote only its own buffers), then the sum into t_
    bool shx = false;
    static const bool shslow = getenv("G9_SHEXP_SLOW") != nullptr;   // A/B: ffn_dense
    if (c.qwen4 && !shslow && nt <= mv_cols_ && q8_src_ == x) {
        // qwen4 decode / forward_n: gate + up (one launch for one token), SwiGLU straight to q8_1, down; the same
        // per-column arithmetic for any nt (check-n)
        const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
        const int FS = (int) Su.L.N;
        if (Sg.quant() && Su.quant() && Sd.quant() && FS <= c.n_ff && FS % 256 == 0 && Sg.L.N == FS && Sd.L.K == FS) {
            if (nt > 1 || !mv_q8_pair(Sg, q8_.p, fg_.as<float>(), Su, q8_.p, fu_.as<float>(), st_)) {
                mvq8n(Sg, q8_.p, E / QK8, fg_.as<float>(), FS, nt);
                mvq8n(Su, q8_.p, E / QK8, fu_.as<float>(), FS, nt);
            }
            k_swiglu_q8<<<dim3(FS / 256, nt), 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), FS, FS, (block_q8_1 *) q8b_.p);
            mvq8n(Sd, q8b_.p, FS / QK8, msh_.as<float>(), E, nt);
            shx = true;
        }
    }
    // G9_RS_SHEXP=1: each card holds half of the shared expert's hidden channels (512->256), so both cards compute
    // their partial msh_ over all nt tokens and add it before the existing rs_ksum all-reduce (zero extra PCIe sync).
    const int sh_full_f = c.shexp_ff > 0 ? c.shexp_ff : F;
    const bool shcol = fcol && M(L(il, "ffn_up_shexp.weight")).L.N == sh_full_f / 2 && M(L(il, "ffn_down_shexp.weight")).L.K == sh_full_f / 2;
    // a prefill chunk whose two partial outputs are summed below: the shared expert of half of the tokens a card (G9_RS_SHX=0: all of them
    // on both, rank 0's used; skipped when shcol already splits shared expert 50/50 by hidden channels across both cards)
    static const bool shh = !getenv("G9_RS_SHX") || atoi(getenv("G9_RS_SHX")) != 0;
    if (!shx && !shcol && fcol && shh && nt / 2 > mv_cols_) {
        const int th = nt / 2, t0 = ts_rank_ ? th : 0, nh = ts_rank_ ? nt - th : th;
        const std::string sgn = L(il, "ffn_gate_shexp.weight"), sun = L(il, "ffn_up_shexp.weight"), sdn = L(il, "ffn_down_shexp.weight");
        const int FS = (int) M(sun).L.N, nf = nh * FS;
        mvm({{sgn, fg_.as<float>()}, {sun, fu_.as<float>()}}, x + (size_t) t0 * E, E, nh);
        if (mv_q8_glu_ok(M(sun), M(sgn))) k_silu_mul_glu<<<(nf + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fh_.as<float>(), nf);   // as ffn_dense
        else k_silu_mul<<<(nf + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fh_.as<float>(), nf);
        mv(sdn, fh_.as<float>(), FS, msh_.as<float>(), nh);
        for (int h = 0; h < 2; ++h) {   // the half with the shared expert, then the other card's half
            const int a = h ? (ts_rank_ ? 0 : th) : t0, m = h ? nt - nh : nh;
            k_moe_out<<<dim3((Er + 255) / 256, m), 256, 0, st_>>>(mdn_.as<float>(), K, Er, wts + (size_t) a * K, srow + (size_t) a * K, h ? nullptr : msh_.as<float>(), sg + a,
                                                                 t_.as<float>() + (size_t) a * E, E);
        }
        part(POTHER);
        comm_->sum(ts_rank_, t_.as<float>(), (size_t) nt * E, st_, TsComm::f16() >= 2);
        part(PJOIN);
        q8_src_ = nullptr;
        return;
    }
    if (!shx) ffn_dense(il, nt, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", msh_.as<float>());
    const int eo = rs && !fcol ? ts_rank_ * Er : 0;
    const float * const sh_ptr = (fcol && !shcol && ts_rank_) ? nullptr : msh_.as<float>() + eo;
    if (moe_glue() && Er % 4 == 0 && E % 4 == 0 && K <= 8)
        k_moe_out_s7<<<dim3((Er + 1023) / 1024, nt), 256, 0, st_>>>(mdn_.as<float>(), K, Er, wts, srow, sh_ptr, sg,
                                                                    t_.as<float>() + eo, E);
    else k_moe_out<<<dim3((Er + 255) / 256, nt), 256, 0, st_>>>(mdn_.as<float>(), K, Er, wts, srow, sh_ptr, sg,
                                                                t_.as<float>() + eo, E);
    if (fcol) { rs_ksum(nt); return; }
    if (rs) { part(PFFN); comm_->join(ts_rank_, t_.as<float>() + eo, E, t_.p, E, Er, nt, st_); part(PJOIN); }
}

void Qwen35::layer_gdn_n(int il, int nt, const int * seg_slots, const int * seg_lens, int nseg) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    int r = 0;
    for (int i = 0; i < il; ++i) r += c.is_recr[i] ? 1 : 0;
    float * qkvs = qkvs_.as<float>() + qkvs_per_ * r, * g = gsv_.as<float>() + gsv_per_ * r;
    // G9_GDN_NB=1: k_gdn_head_nb (the token-independent steps batched): measured slower than k_gdn_head_n on qwen4, opt-in
    static const bool nb = getenv("G9_GDN_NB") && atoi(getenv("G9_GDN_NB")) != 0;
    // qwen4: qkv and z as one matvec over the merged attn_qkv_gate rows (decode's q4_qkvz shape and S), saved rows
    // C + inner apart, z after each row's qkv. G9_QKVZ_N=0: two matvecs into qkvs (conv_dim apart) and z_
    static const bool qzn = !getenv("G9_QKVZ_N") || atoi(getenv("G9_QKVZ_N")) != 0;
    const DevMat * Wm = c.qwen4 && qzn ? q4_qkvz_mat(il) : nullptr;
    if (Wm && qkvs_per_ < (size_t) std::max((int) NMAX, (int) VMAX) * Wm->L.N) Wm = nullptr;
    int64_t qst = c.conv_dim(), zst = (int64_t) H * SV;
    float * zp = z_.as<float>();
    if (Wm) {
        const float * x = xn_.as<float>();
        if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
        mvq8n(*Wm, q8_.p, E / QK8, qkvs, Wm->L.N, nt);
        qst = zst = Wm->L.N; zp = qkvs + c.conv_dim();
    } else {
        mvm({{L(il, "attn_qkv.weight"), qkvs}, {L(il, "attn_gate.weight"), z_.as<float>()}}, xn_.as<float>(), E, nt);
        if (q8_src_ != xn_.as<float>()) { quantize_q8_1(xn_.as<float>(), q8_.p, E, nt, st_); q8_src_ = xn_.as<float>(); }
    }
    // k_gdn_commit reads every layer's saved rows at one stride (qst_): the merged path must hold for all GDN layers or none
    if (r > 0 && qst != qst_) throw std::runtime_error("qwen35: forward_n qkv row stride differs between GDN layers (G9_QKVZ_N=0)");
    qst_ = qst;
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (!(fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8))
        throw std::runtime_error("qwen35: forward_n needs the fused GDN head (ROW alpha, beta)");
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
    const int NM = std::max((int) NMAX, (int) VMAX);
    if (nb && !seg_slots) {
        auto * kb = (ff32 ? k_gdn_head_nb<128, 2, NMAX> : fbf ? k_gdn_head_nb<128, 1, NMAX> : k_gdn_head_nb<128, 0, NMAX>);
        kb<<<H, 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs, c.conv_dim(), conv_[il].as<float>() + (n_past_ & 1) * half,
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), ssm_[il].as<float>(), zp,
            Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, g, g + NM * Hk * SV, g + NM * (Hk * SV + H * SV),
            Hk, H, c.eps, 1.0f / sqrtf((float) SV), qst, zst);
    } else if (static const int gc = getenv("G9_GDN_COLS") ? atoi(getenv("G9_GDN_COLS")) : 2; !seg_slots && (c.qwen4 || !c.moe) && gc > 0 && nt >= gc && pm_ > 0) {
        // k_gdn_head_n's steps spread over more blocks, as a prompt chunk's: 1-3 a block a (head, token), the recurrence 8 blocks a
        // head, the norm a block a (head, token). Same sums; the state and the conv window stay for k_gdn_commit
        float * ks = g, * vs = g + NM * Hk * SV, * gs = g + NM * (Hk * SV + H * SV), * qs = gpf_.as<float>(), * so = qs + (size_t) nt * c.key_dim();
        auto * pre = (ff32 ? k_gdn_pf_pre<128, 2> : fbf ? k_gdn_pf_pre<128, 1> : k_gdn_pf_pre<128, 0>);
        pre<<<dim3(H, nt), 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs, c.conv_dim(), conv_[il].as<float>() + (q4g_on() ? 0 : (n_past_ & 1) * half),
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), qs, ks, vs, gs, Hk, H, c.eps, nullptr, qst,
            q4g_v<&Q4Step::conv>(), q4g_on() ? (int64_t) half : 0);
        // G9_R13_GDN=1 (default 0): the scan in its one-chunk form. H bound: every index into S ([H][128][128]) and the staged rows fits 32 bits
        static const bool r13 = getenv("G9_R13_GDN") && atoi(getenv("G9_R13_GDN")) == 1;
        const bool one = r13 && nt >= 1 && nt <= 8 && Hk > 0 && Hk <= H && H <= INT_MAX / (128 * 128);
        auto * scan = one ? k_gdn_pf_scan_c<128, 256, 8, true, true> : k_gdn_pf_scan_c<128, 256, 8, true>;
        scan<<<dim3(H, 8), 256, 0, st_>>>(nt, ssm_[il].as<float>(), qs, ks, vs, gs, so, Hk, H, 1.0f / sqrtf((float) SV), false);
        float * yf = nullptr;
        int lpb = 0;
#ifdef G9_GFX900
        const DevMat & Wo = M(L(il, "ssm_out.weight"));
        if (out_yf_on() && Wo.L.K == H * SV && mv9_q8_on(Wo, nt)) { m9_.alloc(); yf = m9_.yf.as<float>(); lpb = mv9_lpb(nt); m9_.pre = Mv9Buf::tag(q8b_.p, H * SV, nt); }
#endif
        k_gdn_pf_post<128><<<dim3(H, nt), 128, 0, st_>>>(so, zp, Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, H, c.eps, zst,
                                                         yf, lpb);
    } else {
    auto * kern = (ff32 ? k_gdn_head_n<128, 2> : fbf ? k_gdn_head_n<128, 1> : k_gdn_head_n<128, 0>);
    const int nloop = seg_slots ? nseg : 1;
    for (int g0 = 0, o = 0; g0 < nloop; ++g0) {   // verify_batch: a launch a slot on its own state and columns
        const int s = seg_slots ? seg_slots[g0] : slot_;
        const int cnt = seg_slots ? seg_lens[g0] : nt;
        const size_t SI = (size_t) H * SV;
        kern<<<H, 512, 0, st_>>>(cnt, (const block_q8_1 *) q8_.p + (size_t) o * (E / 32), xn_.as<float>() + (size_t) o * E, Wa.mat(0), Wb.mat(0),
            E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs + o * qst, c.conv_dim(),
            st_conv(s)[il].as<float>() + (q4g_on() ? 0 : (st_np(s) & 1) * half), Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), st_ssm(s)[il].as<float>(),
            zp + o * zst, Vv(L(il, "ssm_norm.weight")), gn_.as<float>() + o * SI, (block_q8_1 *) q8b_.p + o * (SI / 32),
            g + (size_t) o * Hk * SV, g + NM * Hk * SV + o * SI, g + NM * (Hk * SV + H * SV) + (size_t) o * 2 * H,
            Hk, H, c.eps, 1.0f / sqrtf((float) SV), nullptr, qst, zst, q4g_v<&Q4Step::conv>(), q4g_on() ? (int64_t) half : 0);
        o += cnt;
    }
    }
    out_gdn(il, nt);
}

void Qwen35::layer_gdn_tree(int il, const Q4TreeSpec & tree) {
    const QwenConfig & c = c_;
    const int nt = tree.n;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    int r = 0;
    for (int i = 0; i < il; ++i) r += c.is_recr[i] ? 1 : 0;
    float * qkvs = qkvs_.as<float>() + qkvs_per_ * r, * g = gsv_.as<float>() + gsv_per_ * r;
    static const bool qzn = !getenv("G9_QKVZ_N") || atoi(getenv("G9_QKVZ_N")) != 0;
    const DevMat * Wm = c.qwen4 && qzn ? q4_qkvz_mat(il) : nullptr;
    if (Wm && qkvs_per_ < (size_t) std::max((int) NMAX, (int) VMAX) * Wm->L.N) Wm = nullptr;
    int64_t qst = c.conv_dim(), zst = (int64_t) H * SV;
    float * zp = z_.as<float>();
    if (Wm) {
        const float * x = xn_.as<float>();
        if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
        mvq8n(*Wm, q8_.p, E / QK8, qkvs, Wm->L.N, nt);
        qst = zst = Wm->L.N; zp = qkvs + c.conv_dim();
    } else {
        mvm({{L(il, "attn_qkv.weight"), qkvs}, {L(il, "attn_gate.weight"), z_.as<float>()}}, xn_.as<float>(), E, nt);
        if (q8_src_ != xn_.as<float>()) { quantize_q8_1(xn_.as<float>(), q8_.p, E, nt, st_); q8_src_ = xn_.as<float>(); }
    }
    if (r > 0 && qst != qst_) throw std::runtime_error("qwen35: verify_tree qkv row stride differs between GDN layers (G9_QKVZ_N=0)");
    qst_ = qst;
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (!(fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8))
        throw std::runtime_error("qwen35: verify_tree needs the fused GDN head (ROW alpha, beta)");
    const bool dg = q4g_on();
    if (!dg && tree.n_forks > 0) {
        const size_t need_s = (size_t) tree.n_forks * H * SV * SV * sizeof(float);
        const size_t need_c = (size_t) tree.n_forks * H * 3 * SV * (c.ssm_conv - 1) * sizeof(float);
        if (gdn_tree_fork_s_.n < need_s) gdn_tree_fork_s_.alloc(need_s);
        if (gdn_tree_fork_c_.n < need_c) gdn_tree_fork_c_.alloc(need_c);
    }
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
    const int NM = std::max((int) NMAX, (int) VMAX);
    if (dg) {
        auto * kern = (ff32 ? k_gdn_tree<128, 2, true> : fbf ? k_gdn_tree<128, 1, true> : k_gdn_tree<128, 0, true>);
        kern<<<H, 512, 0, st_>>>(Q4TreeDev{}, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs, c.conv_dim(), conv_[il].as<float>(),
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), ssm_[il].as<float>(), zp,
            Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p,
            g, g + NM * Hk * SV, g + NM * (Hk * SV + H * SV),
            gdn_tree_fork_s_.as<float>(), gdn_tree_fork_c_.as<float>(),
            Hk, H, c.eps, 1.0f / sqrtf((float) SV), qst, zst, d_tree_meta_.as<Q4TreeMetaDev>(), (int64_t) half);
    } else {
        const Q4TreeDev tr = tree.to_dev();
        auto * kern = (ff32 ? k_gdn_tree<128, 2, false> : fbf ? k_gdn_tree<128, 1, false> : k_gdn_tree<128, 0, false>);
        kern<<<H, 512, 0, st_>>>(tr, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkvs, c.conv_dim(), conv_[il].as<float>() + (n_past_ & 1) * half,
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), ssm_[il].as<float>(), zp,
            Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p,
            g, g + NM * Hk * SV, g + NM * (Hk * SV + H * SV),
            tree.n_forks > 0 ? gdn_tree_fork_s_.as<float>() : nullptr,
            tree.n_forks > 0 ? gdn_tree_fork_c_.as<float>() : nullptr,
            Hk, H, c.eps, 1.0f / sqrtf((float) SV), qst, zst, (const Q4TreeMetaDev *) nullptr, (int64_t) 0);
    }
    out_gdn(il, nt);
}

void Qwen35::layer_attn_tree(int il, const int pos4[4], int pbase, const Q4TreeSpec & tree) {
    const QwenConfig & c = c_;
    const bool dg = q4g_on();
    const int nt = tree.n, E = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv;
    if (c.qwen4 && idx_on_) {
        const int DI = c.idx_dim;
        if (!(m9_att_ & 1)) mv(L(il, "indexer.k_proj.weight"), xn_.as<float>(), E, kidx_.as<float>(), nt);
        k_idx_raw<<<nt, DI, 0, st_>>>(kidx_.as<float>(), ik_[il].as<__half>(), q4g_v<&Q4Step::past>(0, pbase), DI, qsa_W_);
    }
    if (!(m9_att_ & 1)) {
        mvm({{L(il, "attn_q.weight"), qg_.as<float>()}, {L(il, "attn_k.weight"), kk_.as<float>()}, {L(il, "attn_v.weight"), vv_.as<float>()}},
            xn_.as<float>(), E, nt);
    }
    if (pbase + nt > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    if (c.qwen4 && q4_attn_tree_qsa(il, pos4, pbase, tree)) return;
    const bool can_q8 = [&]() -> bool {
        if (!q4_fuse_q8_on() || nt > mv_cols_) return false;
        const DevMat & Wo = M(L(il, "attn_output.weight"));
        if (!Wo.quant() || pk16_use(c_, o_, rs_, Wo)) return false;
        const int64_t K = (int64_t) nh * hd;
        if (rs_ && !rs_kcut(Wo, K)) return false;
#ifdef G9_GFX900
        if (rs_ && out_yf_on() && mv9_q8_on(Wo, nt)) return false;
#endif
        return true;
    }();
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    const int R = qsa_W_ > 0 ? qsa_W_ : o_.n_ctx;
    const Q4TreeMetaDev * tm = dg ? d_tree_meta_.as<Q4TreeMetaDev>() : nullptr;
    const Q4TreeDev tr = dg ? Q4TreeDev{} : tree.to_dev();
    const int pos0_arg = dg ? 0 : pos4[0];
    const int pbase_arg = dg ? 0 : pbase;
    if (kv_rotor_) {
        const int G = nh / nkv;
        k_attn_prep_tree<<<dim3(nh + nkv, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
            Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(),
            (uint8_t *) kk_.as<float>(), nullptr, nh, nkv, hd, c.eps, rp, pos0_arg, 2, tr, pbase_arg, R, tm);
        uint16_t * kf = kv_kf_[il].as<uint16_t>(), * vf = kv_vf_[il].as<uint16_t>();
        q4_rotor4_rot_q(st_, q_.as<float>(), nt * nh, G, nkv, kvr_seed(il), kvr_p_.n_stage);
        q4_rotor4_store(st_, kk_.as<float>(), vv_.as<float>(), (uint8_t *) kv_k_[il].p, (uint8_t *) kv_v_[il].p,
                        kf, vf, kvr_p_.n_sink, kvr_p_.n_ring, nt, nkv, kvr_seed(il), kvr_p_.n_stage, q4g_v<&Q4Step::past>(0, pbase), R);
        for (int tk = 0; tk < nt; ++tk) {
            const size_t qo = (size_t) tk * nh * hd;
            const int n_kv = pbase + tree.depth[tk] + 1;
            const int CH = dg ? 32 : 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch());
            const int nch = dg ? q4g_nch() : (n_kv + CH - 1) / CH;
            k_attn_split_rotor4_tree<8><<<dim3(nkv, nch), 256, 0, st_>>>(q_.as<float>() + qo, (const uint8_t *) kv_k_[il].p,
                (const uint8_t *) kv_v_[il].p, kf, vf, kvr_p_.n_sink, kvr_p_.n_recent, kvr_p_.n_ring,
                attn_part_.as<float>(), dg ? 0 : n_kv, pbase_arg, dg ? (uint16_t) 0 : tree.anc_mask[tk], R, nkv, CH, c.attn_scale, nh, tm, tk);
            attn_combine_nogate(st_, attn_part_.as<float>(), ao_.as<float>() + qo, nch, nh);
        }
        q4_rotor4_unrot_gate(st_, ao_.as<float>(), gate_.as<float>(), can_q8 ? (block_q8_1 *) q8_.p : nullptr,
                             nt * nh, G, nkv, kvr_seed(il), kvr_p_.n_stage);
        if (can_q8) q8_src_ = ao_.as<float>();
        out_attn(il, nt);
        return;
    }
    k_attn_prep_tree<<<dim3(nh + nkv, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
        Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(),
        (uint8_t *) kv_k_[il].p, (uint8_t *) kv_v_[il].p, nh, nkv, hd, c.eps, rp, pos0_arg, kvq8_ ? 1 : 0, tr, pbase_arg, R, tm);
    for (int tk = 0; tk < nt; ++tk) {
        const size_t qo = (size_t) tk * nh * hd;
        const int n_kv = pbase + tree.depth[tk] + 1;
        const int CH = dg ? 32 : 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch());
        const int nch = dg ? q4g_nch() : (n_kv + CH - 1) / CH;
        const dim3 gr(nkv, nch);
#define G9_AST(G) if (kvq8_) k_attn_split_q8_tree<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p, attn_part_.as<float>(), dg ? 0 : n_kv, pbase_arg, dg ? (uint16_t) 0 : tree.anc_mask[tk], R, nkv, CH, c.attn_scale, nh, tm, tk); else k_attn_split_tree<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(), dg ? 0 : n_kv, pbase_arg, dg ? (uint16_t) 0 : tree.anc_mask[tk], R, nkv, CH, c.attn_scale, nh, tm, tk)
        switch (nh / nkv) {
            case 1: G9_AST(1); break; case 2: G9_AST(2); break; case 3: G9_AST(3); break; case 4: G9_AST(4); break;
            case 5: G9_AST(5); break; case 6: G9_AST(6); break; case 7: G9_AST(7); break; default: G9_AST(8); break;
        }
#undef G9_AST
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nh,
                     can_q8 ? (block_q8_1 *) q8_.p + qo / 32 : nullptr);
    }
    if (can_q8) q8_src_ = ao_.as<float>();
    out_attn(il, nt);
}

void Qwen35::layer_gdn_pf(int il, int nt) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    mvm({{L(il, "attn_qkv.weight"), qkv_.as<float>()}, {L(il, "attn_gate.weight"), z_.as<float>()}}, xn_.as<float>(), E, nt);
    if (q8_src_ != xn_.as<float>()) { quantize_q8_1(xn_.as<float>(), q8_.p, E, nt, st_); q8_src_ = xn_.as<float>(); }   // q4_body_pf's xn_ comes without it
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (!(fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8))
        throw std::runtime_error("qwen35: prefill needs the fused GDN head (ROW alpha, beta)");
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
    const int pin = n_past_ & 1, pout = (n_past_ + nt) & 1;
    float * cs = conv_[il].as<float>();
    // the window is read from half pin and written to the other half (blocks sharing a k head never race)
    static const bool old = getenv("G9_GDN_PF_OLD") != nullptr;
    if (!old) {
        const int HS = H * SV, KD = c.key_dim();
        float * qs = gpf_.as<float>(), * ks = qs + (size_t) nt * KD, * vs = ks + (size_t) nt * KD, * gs = vs + (size_t) nt * HS,
              * so = gs + (size_t) nt * H * 2;
        static const bool pre2 = !getenv("G9_GDN_PRE") || atoi(getenv("G9_GDN_PRE")) != 0;   // 0: a block a (head, token)
        // G9_GDN_PRE3=0: pre2 (pre3: the conv window slides over 8 tokens a block; same sums)
        static const bool pre3 = !getenv("G9_GDN_PRE3") || atoi(getenv("G9_GDN_PRE3")) != 0;
        if (pre2 && pre3 && fq8 && E / 32 <= 64 && c.ssm_conv <= 8) {
#ifdef G9_GFX900
            static const bool pre3ab = getenv("G9_GDN_PRE3_AB") && atoi(getenv("G9_GDN_PRE3_AB")) != 0;
#else
            static const bool pre3ab = !getenv("G9_GDN_PRE3_AB") || atoi(getenv("G9_GDN_PRE3_AB")) != 0;
#endif
            auto * k3 = pre3ab ? k_gdn_pf_pre3<128, 8, true> : k_gdn_pf_pre3<128, 8, false>;
            k3<<<dim3((nt + 7) / 8, 4), 256, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, Wa.mat(0), Wb.mat(0),
                E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), c.conv_dim(),
                cs + pin * half, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, KD, qs, ks, vs, gs, Hk, H, c.eps, cs + (pin ^ 1) * half);
        } else if (pre2 && fq8 && E / 32 <= 64)
            k_gdn_pf_pre2<128><<<nt, 256, (size_t) 2 * KD * sizeof(float), st_>>>(nt, (const block_q8_1 *) q8_.p, Wa.mat(0), Wb.mat(0),
                E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), c.conv_dim(),
                cs + pin * half, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, KD, qs, ks, vs, gs, Hk, H, c.eps, cs + (pin ^ 1) * half);
        else {
        auto * pre = (ff32 ? k_gdn_pf_pre<128, 2> : fbf ? k_gdn_pf_pre<128, 1> : k_gdn_pf_pre<128, 0>);
        pre<<<dim3(H, nt), 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32,
            (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), c.conv_dim(), cs + pin * half,
            Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, KD, qs, ks, vs, gs, Hk, H, c.eps, cs + (pin ^ 1) * half, (int64_t) 0, 0, (int64_t) 0);
        }
        static const int stb = getenv("G9_GDN_SCAN") ? atoi(getenv("G9_GDN_SCAN")) : 256;   // 0: one block a head
        const float isq = 1.0f / sqrtf((float) SV);
        static const bool dpp = !getenv("G9_GDN_DPP") || atoi(getenv("G9_GDN_DPP")) != 0;   // 0: __shfl_xor sums
        float * S0 = ssm_[il].as<float>();
#ifdef G9_GFX900
        static const bool scan2 = getenv("G9_GDN_SCAN2") && atoi(getenv("G9_GDN_SCAN2")) != 0;
#else
        static const bool scan2 = !getenv("G9_GDN_SCAN2") || atoi(getenv("G9_GDN_SCAN2")) != 0;
#endif
        if (stb == 512) k_gdn_pf_scan_c<128, 512, 16, true><<<dim3(H, 4), 512, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else if (stb == 256 && dpp && scan2) k_gdn_pf_scan_c2<128, 256, 8><<<dim3(H, 8), 256, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else if (stb == 256 && dpp) k_gdn_pf_scan_c<128, 256, 8, true><<<dim3(H, 8), 256, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else if (stb == 256) k_gdn_pf_scan_c<128, 256, 8, false><<<dim3(H, 8), 256, 0, st_>>>(nt, S0, qs, ks, vs, gs, so, Hk, H, isq);
        else k_gdn_pf_scan<128><<<H, 512, 0, st_>>>(nt, ssm_[il].as<float>(), qs, ks, vs, gs, so, Hk, H, isq);
        k_gdn_pf_post<128><<<dim3(H, nt), 128, 0, st_>>>(so, z_.as<float>(), Vv(L(il, "ssm_norm.weight")), gn_.as<float>(),
            (block_q8_1 *) q8b_.p, H, c.eps);
    } else {
    auto * kern = (ff32 ? k_gdn_head_n<128, 2, true> : fbf ? k_gdn_head_n<128, 1, true> : k_gdn_head_n<128, 0, true>);
    kern<<<H, 512, 0, st_>>>(nt, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
        Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), c.conv_dim(), cs + pin * half,
        Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), ssm_[il].as<float>(), z_.as<float>(),
        Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, nullptr, nullptr, nullptr,
        Hk, H, c.eps, 1.0f / sqrtf((float) SV), cs + (pin ^ 1) * half, 0, 0, 0, (int64_t) 0);
    }
    if (pout == pin) G9_CK(hipMemcpyAsync(cs + pin * half, cs + (pin ^ 1) * half, half * 4, hipMemcpyDeviceToDevice, st_));
    out_gdn_f(il, nt);
}

// prefill(): let g9-server run other slots' steps here. Between layers the chunk's live values are the residual, the FFN
// output not yet added (t_) and, qwen4, the latest inject half, the PLE conv input (ple_commit reads it after the chunk)
// and the n-gram window still to be gathered; every other scratch buffer is written before it is read in each layer. The
// live buffers are exchanged for small ones (rows of a decode step), so nothing is copied.
// Row split (rs_, both ranks): between chunks only, when the fanned prefill() set pf_hand_ (rank 0 has a yield_fn). Rank 1
// waits at the boundary (TsWorker::serve) and runs the calls rank 0's yield_fn fans out; rank 0 runs it once rank 1 is
// there, as a top-level caller (inside off). Between chunks nothing of the chunk is live on either card: the next chunk
// starts from the residual it embeds, the committed KV / GDN / conv state of the slot (use_slot swaps it on both ranks),
// n_past and the MTP hpend_ (both a slot's); pla_need_ is 0. Both ranks run the same calls in the same order, so their
// exchanges (TsComm seq, the grid barriers' rounds) stay paired. Within a chunk (in_chunk) it does not yield: both ranks'
// live rows would have to be set aside at a per-layer meeting of the two host threads.
// Row / tensor split (comm_, all ranks): when the fanned prefill() set pf_hand_ (rank 0 has a yield_fn), peers wait at
// chunk boundaries in TsWorker::serve and execute any calls rank 0's yield_fn fans out (decode rounds, checkpoint saves,
// shorter prompt reads) while rank 0 runs yield_fn with `inside` off, so TsComm sequence numbers stay paired across all
// ranks and a throw (client disconnect) aborts all ranks cleanly without hanging on the next collective.
// Mid-chunk (in_chunk, between two layers; G9_SPLIT_MID_YIELD default 1): rank 0 publishes a lock-free decision per layer
// (0 continue with zero wait, 1 set aside live buffers and meet in TsWorker::serve, 2 abort).
static bool split_mid_yield() {
    static const bool v = !getenv("G9_SPLIT_MID_YIELD") || atoi(getenv("G9_SPLIT_MID_YIELD")) != 0;
    return v;
}
void Qwen35::pf_yield(bool in_chunk) {
    auto run_aside = [&](auto && body) {
        const size_t R = std::max<int>(NMAX, BMAX), E = c_.n_embd, HW = h_width();
        DevBuf * live[5] = {&t_, c_.qwen4 ? &hres_ : &xres_[0], c_.qwen4 ? &hinj_ : &xres_[1], c_.qwen4 && pn_.n ? &pn_ : nullptr, dfl_ ? &dtap_ : nullptr};
        const size_t need[5] = {R * E * 4, R * HW * 4, c_.qwen4 ? 2 * R * c_.hc * 4 : R * E * 4, R * HW * 4, dfl_ ? R * DFlash2::TW * 4 : 0};
        for (int i = 0; i < 5; ++i) if (live[i] && !yb_[i].n) yb_[i].alloc(need[i]);
        std::vector<int64_t> ple = ple_all_;
        struct Aside {
            Qwen35 & m; DevBuf ** live; std::vector<int64_t> & ple;
            const int cur = m.cur_, inj = m.hinj_p_, pn = m.ple_n_, pb = m.ple_B_, pw = m.pla_need_;
            void swap() { for (int i = 0; i < 5; ++i) if (live[i]) std::swap(*live[i], m.yb_[i]); }
            Aside(Qwen35 & m_, DevBuf ** l, std::vector<int64_t> & p) : m(m_), live(l), ple(p) { swap(); m.cur_ = 0; m.hinj_p_ = 0; m.ple_n_ = m.ple_B_ = m.pla_need_ = 0; m.q8_src_ = nullptr; }
            ~Aside() { swap(); m.cur_ = cur; m.hinj_p_ = inj; m.ple_n_ = pn; m.ple_B_ = pb; m.pla_need_ = pw; m.ple_all_ = ple; m.q8_src_ = nullptr; }
        } aside(*this, live, ple);
        body();
    };
    if (comm_) {
        if (!pf_hand_) {
            if (!in_chunk) pf_split_edge();
            return;
        }
        auto meet_rank0 = [&](bool mid) {
            TsGroup & g = *ts_;
            size_t arrived = 0;
            for (; arrived < g.workers.size(); ++arrived)
                if (!g.workers[arrived]->arrive(g.job[arrived])) break;
            if (arrived < g.workers.size()) {
                for (size_t k = 0; k < arrived; ++k) g.workers[k]->release(true);
                throw std::runtime_error("split: card " + std::to_string(arrived + 2) + " stopped during prefill");
            }
            struct Back {
                TsGroup & g; bool ok = false;
                ~Back() {
                    g.inside = true;
                    for (auto & w : g.workers) w->release(!ok);
                }
            } back{g};
            g.inside = false;
            if (yield_fn) yield_fn(mid);
            back.ok = true;
        };
        if (!in_chunk) {
            if (ts_rank_) {
                if (!ts_home_->workers[ts_rank_ - 1]->serve())
                    throw std::runtime_error("split: the prompt's read stopped on card " + std::to_string(ts_rank_ + 1));
                return;
            }
            meet_rank0(false);
            return;
        }
        if (!split_mid_yield() || img_pos_) return;
        const int t = ++pf_mid_t_;
        if (ts_rank_) {
            int d;
            for (;;) {
                d = ts_root_->pf_mid_dec_.load(std::memory_order_acquire);
                if (d == INT_MAX) throw std::runtime_error("split: the prompt's read stopped mid-chunk on card " + std::to_string(ts_rank_ + 1));
                if ((d >> 2) >= t) break;
                std::this_thread::yield();
            }
            if ((d >> 2) > t) return;   // rank 0 only advanced past t when decision(t) was 0 (continue)
            const int act = d & 3;
            if (act == 0) return;
            if (act == 2) throw std::runtime_error("split: the prompt's read stopped mid-chunk on card " + std::to_string(ts_rank_ + 1));
            bool ok = false;
            run_aside([&] { ok = ts_home_->workers[ts_rank_ - 1]->serve(); });
            if (!ok) throw std::runtime_error("split: the prompt's read stopped mid-chunk on card " + std::to_string(ts_rank_ + 1));
            return;
        }
        bool want = false;
        try {
            want = yield_want && yield_want();
        } catch (...) {
            pf_mid_dec_.store((t << 2) | 2, std::memory_order_release);
            throw;
        }
        if (!want) {
            pf_mid_dec_.store(t << 2, std::memory_order_release);
            return;
        }
        pf_mid_dec_.store((t << 2) | 1, std::memory_order_release);
        run_aside([&] { meet_rank0(true); });
        return;
    }
    if (!yield_fn || ts_) return;
    if (!in_chunk) { yield_fn(false); return; }
    if (split_ || img_pos_ || !yield_want || !yield_want()) return;
    run_aside([&] { yield_fn(true); });
}

// G9_SPLIT_CANCEL (default 1): on the row / tensor split, a prefill whose client left stops at the start of its next chunk,
// on both ranks. Both ranks' host threads reach every chunk start (pf_yield(false)) after queueing the previous chunk and
// before the next chunk's first cross-card exchange. Rank 0 asks split_stop() there and posts one word, go or stop; rank 1 (each other rank)
// waits for it before it queues anything of the chunk. Go costs rank 0 an atomic store and rank 1 a wait for rank 0's host
// thread to queue the same chunk (the cards meet at the chunk's first exchange anyway): no GPU sync, no kernel. Stop: rank 0
// first waits for rank 1 to reach the chunk start (all of its earlier chunks queued, its thread idle), so split_edge() may
// save a checkpoint of both cards' state (G9_READ_KEEP); then both throw, n_past() the same on both. Before, a split never
// stopped (pf_yield returned at once since 7b6db39): had card 0 stopped alone, card 1 would have gone on into the next
// chunk's exchange and waited 30 s for card 0. 0: no handshake, a read whose client left runs to its end.
static bool split_cancel() {
    static const bool v = !getenv("G9_SPLIT_CANCEL") || atoi(getenv("G9_SPLIT_CANCEL")) != 0;
    return v;
}

void Qwen35::pf_split_edge() {
    if (!split_cancel()) return;
    TsComm & k = *comm_;
    const int t = ++k.pf_t[ts_rank_];
    if (ts_rank_) {
        k.pf_arr[ts_rank_].store(t, std::memory_order_release);
        int d;
        while (((d = k.pf_dec.load(std::memory_order_acquire)) >> 1) < t) std::this_thread::yield();
        if (d & 1) throw std::runtime_error("split: the prefill stopped at a chunk's start");
        return;
    }
    if (!split_stop || !split_stop()) { k.pf_dec.store(t << 1, std::memory_order_release); return; }
    for (int r = 1; r < k.n; ++r)   // the other ranks: every earlier chunk queued, idle
        while (k.pf_arr[r].load(std::memory_order_acquire) < t) std::this_thread::yield();
    struct Met { bool & m; explicit Met(bool & m_) : m(m_) { m = true; } ~Met() { m = false; } } met(ts_->met);
    try {
        if (split_edge) split_edge();
    } catch (...) {
        k.pf_dec.store(t << 1 | 1, std::memory_order_release);
        throw;
    }
    k.pf_dec.store(t << 1, std::memory_order_release);   // split_edge let it go on
}

const float * Qwen35::prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits) {
    exp_elastic_fit(exp_elastic_keep(), false);   // before its buffers are made; does nothing on rank 1 or inside the fanned call
    struct Made { bool & v; const bool on; ~Made() { if (on && !std::uncaught_exceptions()) v = true; } } made{exp_pf_, pm_ > 0 && n >= pf_min_};
    if (ts_fan()) {   // row / tensor split: all ranks meet for rank 0's yield_fn (pf_yield)
        const bool hand = yield_fn != nullptr;
        const int prev_mt = pf_mid_t_;
        const int prev_md = pf_mid_dec_.load(std::memory_order_relaxed);
        if (hand) pf_mid_dec_.store(0, std::memory_order_relaxed);
        struct RestoreMid {
            Qwen35 & m; int pt, pd; bool on;
            ~RestoreMid() { if (on) { m.pf_mid_t_ = pt; m.pf_mid_dec_.store(pd, std::memory_order_relaxed); } }
        } rmid{*this, prev_mt, prev_md, hand};
        return ts_run([=](Qwen35 & r) {
            struct Hand {
                bool & v; const bool old;
                int & mt; const int omt;
                std::atomic<int> * dec;
                int unc = std::uncaught_exceptions();
                Hand(bool & v_, bool h, int & mt_, std::atomic<int> * d) : v(v_), old(v_), mt(mt_), omt(mt_), dec(d) { v = h; mt = 0; }
                ~Hand() {
                    if (dec && std::uncaught_exceptions() > unc) dec->store(INT_MAX, std::memory_order_release);
                    v = old; mt = omt;
                }
            } hs(r.pf_hand_, hand, r.pf_mid_t_, (hand && !r.ts_rank_) ? &r.pf_mid_dec_ : nullptr);
            return r.prefill(toks, n, mtp_pairs, all_logits);
        });
    }
    const QwenConfig & c = c_;
    const int E = c.n_embd, V = c.n_vocab;
    if (c.qwen4) return q4_prefill(toks, n, mtp_pairs, all_logits);
    if (pm_ <= 0) throw std::runtime_error("qwen35: prefill chunk 0 (GEMM prefill off)");
    if (n < 1) throw std::runtime_error("qwen35: prefill of no tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    const bool tied = f_.find("output.weight") == nullptr;
    if (!all_logits && n < pf_min_) {   // short prompt: forward_n chunks (no weight conversion; bit-identical to decode)
        for (int s = 0; s < n;) {
            const int k = std::min(NMAX, n - s), p0 = n_past_;
            forward_n(toks + s, k);
            commit(k);
            if (mtp_on_ && mtp_pairs) {   // pairs (h_{j-1}, x_j), as the GEMM path below
                G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
                if (k > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + E, h_n(0), (size_t) (k - 1) * E * 4, hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(hpend_.p, h_n(k - 1), (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
                mtp(hcat_.as<float>(), toks + s, k, p0, false);
            }
            if (s + k == n && k > 1 && (!ts_lm_ || ts_rank_ == 0)) G9_CK(hipMemcpyAsync(logits_.p, logits_n(k - 1), (size_t) V * 4, hipMemcpyDeviceToDevice, st_));
            s += k;
        }
        last_n_ = 0;
        return logits_.as<float>();
    }
    const std::string lm = tied ? "token_embd.weight" : "output.weight";
    int P = 0;
    const auto tp0 = std::chrono::steady_clock::now();
    const int nch = (n + pm_ - 1) / pm_;   // equal chunks (each pays a dequant of every matrix)
    for (int s = 0, ci = 0; s < n; s += P, ++ci) {
        if (ci) pf_yield(false);
        P = (n - s + nch - ci - 1) / (nch - ci);
        go_far();
        gemm_->begin();   // weights of the next matmul dequantise while this one runs
        for (int i = 0; i < P; ++i) embed_row(f_, *emb_, toks[s + i], hrow_.data() + (size_t) i * E);
        G9_CK(hipMemcpyAsync(xres_[cur_].p, hrow_.data(), (size_t) P * E * 4, hipMemcpyHostToDevice, st_));
        const int pp0 = n_past_ + pos_off_;
        int pos4[4] = {pp0, pp0, pp0, pp0};
        const float * pend = nullptr;
        for (int il = 0; il < c.n_layer; ++il) {
            if (il) pf_yield(true);
            if (split_ && il == split_) { hop_x(pend, P); pend = nullptr; gemm_->begin(); }
            norm_q8(pend, Vv(L(il, "attn_norm.weight")), P);
            if (c.is_recr[il]) layer_gdn_pf(il, P); else layer_attn(il, pos4, P, n_past_);
            ts_sum(t_.as<float>(), (size_t) P * E);
            norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), P);
            layer_ffn(il, P);
            ts_sum(t_.as<float>(), (size_t) P * E);
            pend = t_.as<float>();
        }
        norm_q8(pend, Vv("output_norm.weight"), P);
        G9_CK(hipMemcpyAsync(hbuf_.p, xn_.p, (size_t) P * E * 4, hipMemcpyDeviceToDevice, st_));
        if (all_logits)
            for (int r = 0; r < P; r += NMAX) {
                const int k = std::min(NMAX, P - r);
                mv(lm, hbuf_.as<float>() + (size_t) r * E, E, logits_.as<float>(), k);
                if (rs_) for (int i = 0; i < k; ++i) rs_row(false, (int64_t) i * V, all_logits + (size_t) (s + r + i) * V);
                else if (!ts_rank_) G9_CK(hipMemcpyAsync(all_logits + (size_t) (s + r) * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
        if (mtp_on_ && mtp_pairs) {   // pairs (h_{j-1}, x_j) at MTP positions n_past .. n_past + P - 1
            G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
            if (P > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + E, hbuf_.p, (size_t) (P - 1) * E * 4, hipMemcpyDeviceToDevice, st_));
            G9_CK(hipMemcpyAsync(hpend_.p, hbuf_.as<float>() + (size_t) (P - 1) * E, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
            mtp(hcat_.as<float>(), toks + s, P, n_past_, false);
        }
        n_past_ += P;
        if (chunk_done) chunk_done();
    }
    mv(lm, hbuf_.as<float>() + (size_t) (P - 1) * E, E, logits_.as<float>(), 1);
    last_n_ = 0;
    if (getenv("G9_GEMM_PROF")) {
        G9_CK(hipStreamSynchronize(st_));
        fprintf(stderr, "prefill: %d tokens, %.1f ms total, gemm dequant %.1f ms, gemm %.1f ms\n", n,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count(), gemm_->dq_ms, gemm_->mm_ms);
        gemm_->dq_ms = gemm_->mm_ms = 0;
    }
    if (gemm_) gemm_->end_prefill();
    return logits_.as<float>();
}

const float * Qwen35::prefill_embd(const float * embd, int nx, int ny, bool mtp_pairs) {
    exp_elastic_fit(exp_elastic_keep(), false);
    if (ts_fan()) return ts_run([=](Qwen35 & r) { return r.prefill_embd(embd, nx, ny, mtp_pairs); });
    const QwenConfig & c = c_;
    const int E = c.n_embd, n = nx * ny;
    if (c.qwen4) return q4_prefill_image(embd, nx, ny, mtp_pairs);
    if (n < 1) throw std::runtime_error("qwen35: image of no rows");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    const int p = n_past_ + pos_off_;
    std::vector<int> pos((size_t) 4 * n);
    for (int i = 0; i < n; ++i) { pos[4 * i] = p; pos[4 * i + 1] = p + i / nx; pos[4 * i + 2] = p + i % nx; pos[4 * i + 3] = 0; }
    // tensor split: prefill()'s chunk-start handshake (G9_SPLIT_CANCEL), so an image whose client left stops at the same chunk on
    // every rank. Not on one card or a layer split: pf_yield would also run other slots' steps between an image's chunks there
    const bool tsc = comm_ && !rs_;
    if (pm_ <= 0) {   // no GEMM prefill: one row at a time (decode()'s path with the row's positions)
        for (int i = 0; i < n; ++i) {
            if (i && tsc) pf_split_edge();
            decode(-1, embd + (size_t) i * E, &pos[4 * i]);
            if (mtp_on_ && mtp_pairs) {
                G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
                G9_CK(hipMemcpyAsync(hpend_.p, xn_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
                const int po = pos_off_; pos_off_ = 0;   // the MTP row's positions are the image row's (img_pos_)
                try {
                    set_img_pos(&pos[4 * i], 16);
                    mtp(hcat_.as<float>(), nullptr, 1, n_past_ - 1, false, embd + (size_t) i * E);
                } catch (...) {
                    img_pos_ = nullptr;
                    pos_off_ = po;
                    (void) hipStreamSynchronize(st_);
                    for (auto & s : stages_) if (s->st) (void) hipStreamSynchronize(s->st);
                    go_home();
                    throw;
                }
                img_pos_ = nullptr; pos_off_ = po;
                G9_CK(hipStreamSynchronize(st_));   // pos[] / embd rows are read by async copies
            }
        }
        pos_off_ += std::max(nx, ny) - n;
        return logits_.as<float>();
    }
    const bool tied = f_.find("output.weight") == nullptr;
    const std::string lm = tied ? "token_embd.weight" : "output.weight";
    int P = 0;
    const int nch = (n + pm_ - 1) / pm_;
    // G9_IMG_POS_CLEAR (default 1): a throw inside an image chunk clears img_pos_ (as Qwen4's q4_prefill_image), else every
    // later attention call took the dead chunk's M-RoPE positions until the next image. 0: 2.1.2.
    static const bool ipc = !getenv("G9_IMG_POS_CLEAR") || atoi(getenv("G9_IMG_POS_CLEAR")) != 0;
    try {
    for (int s = 0, ci = 0; s < n; s += P, ++ci) {
        if (ci && tsc) pf_split_edge();
        P = (n - s + nch - ci - 1) / (nch - ci);
        go_far();   // layer split: the first layers' card (no-op on one card)
        gemm_->begin();
        G9_CK(hipMemcpyAsync(xres_[cur_].p, embd + (size_t) s * E, (size_t) P * E * 4, hipMemcpyHostToDevice, st_));
        set_img_pos(&pos[(size_t) 4 * s], (size_t) P * 16);
        int pos4[4] = {0, 0, 0, 0};   // unused: img_pos_ gives every row's positions
        const float * pend = nullptr;
        for (int il = 0; il < c.n_layer; ++il) {
            if (split_ && il == split_) { hop_x(pend, P); pend = nullptr; gemm_->begin(); }
            norm_q8(pend, Vv(L(il, "attn_norm.weight")), P);
            if (c.is_recr[il]) layer_gdn_pf(il, P); else layer_attn(il, pos4, P, n_past_);
            ts_sum(t_.as<float>(), (size_t) P * E);
            norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), P);
            layer_ffn(il, P);
            ts_sum(t_.as<float>(), (size_t) P * E);
            pend = t_.as<float>();
        }
        norm_q8(pend, Vv("output_norm.weight"), P);
        G9_CK(hipMemcpyAsync(hbuf_.p, xn_.p, (size_t) P * E * 4, hipMemcpyDeviceToDevice, st_));
        if (mtp_on_ && mtp_pairs) {   // pairs (h_{j-1}, image row j) at the image rows' positions
            G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
            if (P > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + E, hbuf_.p, (size_t) (P - 1) * E * 4, hipMemcpyDeviceToDevice, st_));
            G9_CK(hipMemcpyAsync(hpend_.p, hbuf_.as<float>() + (size_t) (P - 1) * E, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
            const int po = pos_off_; pos_off_ = 0;
            mtp(hcat_.as<float>(), nullptr, P, n_past_, false, embd + (size_t) s * E);
            pos_off_ = po;
        }
        img_pos_ = nullptr;
        n_past_ += P;
        if (chunk_done) chunk_done();
        G9_CK(hipStreamSynchronize(st_));   // pos[] is a local the async copy reads
    }
    } catch (...) {
        if (ipc) { img_pos_ = nullptr; (void) hipStreamSynchronize(st_); }
        throw;
    }
    mv(lm, hbuf_.as<float>() + (size_t) (P - 1) * E, E, logits_.as<float>(), 1);
    last_n_ = 0;
    pos_off_ += std::max(nx, ny) - n;
    return logits_.as<float>();
}

Qwen35::ExpPeers Qwen35::exp_peers() const {
    ExpPeers r;
    if (ts_) for (auto & p : ts_->ranks) { r.ec.push_back(&p->exp_cache_); r.st.push_back(p->st_); }
    return r;
}

void Qwen35::exp_cache_step(int n_tokens) {
    // The reader prefills on its own stream with the same pointer tables: no swap while it may run. The counters go on
    // counting, the first step after it reads them.
    if (card_shared || !exp_cache_.active()) return;
    const ExpPeers p = exp_peers();
    exp_cache_.step_n(n_tokens, st_, p.ec, p.st);
    // elastic: other programs, the vision encoder and buffers made on first use take memory between two resets too
    if (exp_cache_.elastic() && (exp_tick_ += n_tokens) >= 64) { exp_tick_ = 0; exp_elastic_fit(exp_elastic_keep(), false); }
}

// ---- elastic expert cache (G9_EXP_ELASTIC=1). The pointer tables stay where they are, so decode graphs stay valid, and every
// kernel that reads an expert runs on st_ (the GEMM's dequant queue never does), which shrink / reclaim wait for. What they do
// not see is the reader's stream (card_shared). Row split: rank 0 moves the experts of all cards while rank 1's thread is
// idle or waits in TsWorker::serve (inside off), as exp_cache_step.
bool Qwen35::exp_elastic_ok() const { return exp_cache_.elastic() && !card_shared && !ts_rank_ && !(ts_ && ts_->inside); }

size_t Qwen35::exp_cache_shrink(size_t bytes_needed) {
    if (!exp_elastic_ok()) return 0;
    const ExpPeers p = exp_peers();
    const size_t n = exp_cache_.shrink_hbm_by_n(bytes_needed, st_, p.ec, p.st);
    exp_shed_ += n;
    return n;
}

size_t Qwen35::exp_cache_reclaim(size_t bytes_available) {
    if (!exp_elastic_ok()) return 0;
    const ExpPeers p = exp_peers();
    const size_t n = exp_cache_.reclaim_hbm_n(bytes_available, st_, p.ec, p.st);
    exp_shed_ -= std::min(exp_shed_, n);
    return n;
}

// G9_EXP_ELASTIC_MIN_FREE_MB (default 256; 0: only explicit exp_cache_shrink / _reclaim calls move experts)
static size_t exp_min_free() {
    static const size_t v = [] {
        const char * e = getenv("G9_EXP_ELASTIC_MIN_FREE_MB");
        return (size_t) (e && *e ? std::max(0, atoi(e)) : 256) << 20;
    }();
    return v;
}

// until a first GEMM prefill has made its buffers, room for them as well (with the default margin: load()'s 768 MiB)
size_t Qwen35::exp_elastic_keep() const { return exp_min_free() + (pm_ > 0 && !exp_pf_ ? (size_t) 512 << 20 : 0); }

void Qwen35::exp_elastic_fit(size_t keep, bool grow) {
    if (!exp_elastic_ok() || !exp_min_free()) return;
    auto free_on = [](int dev) {
        DevScope ds(dev);
        size_t fr = 0, tot = 0;
        G9_CK(hipMemGetInfo(&fr, &tot));
        return fr;
    };
    size_t fr = free_on(exp_cache_.device());
    if (ts_) for (auto & p : ts_->ranks) fr = std::min(fr, free_on(p->exp_cache_.device()));   // all cards move the same: the fullest one decides
    if (fr < keep) {
        const size_t n = exp_cache_shrink(keep - fr);
        if (!exp_said_) {
            exp_said_ = true;
            fprintf(stderr, "exp_cache: %zu MiB of VRAM free, %zu MiB wanted: %zu MiB of experts%s moved to host memory (shown once; G9_EXP_STATS=1: totals on exit)\n",
                    fr >> 20, keep >> 20, n >> 20, ts_ ? " a card" : "");
        }
        return;
    }
    // Only what shrinks took comes back: the rest of the free memory is what load() left for buffers still to be made. Not for
    // less than 64 MiB (two chunks), so that a card at the limit does not move the same experts out and in.
    if (grow && exp_shed_ && (pm_ <= 0 || exp_pf_) && fr - keep >= ((size_t) 64 << 20)) (void) exp_cache_reclaim(std::min(exp_shed_, fr - keep));
}

const float * Qwen35::decode(int token, const float * embd, const int * pos4in) {
    if (ts_fan()) {
        const float * r = ts_run([=](Qwen35 & q) { return q.decode(token, embd, pos4in); });
        exp_cache_step(1);
        return r;
    }
    if (c_.qwen4) {
        const float * r = q4_decode(token, embd, pos4in);
        if (!comm_) exp_cache_step(1);
        return r;
    }
    // Refuse before GDN layers advance recurrent state.
    if (n_past_ >= o_.n_ctx) throw std::runtime_error("qwen35: context full");
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (token >= 0) { embed_row(f_, *emb_, token, hrow_.data()); embd = hrow_.data(); }
    go_far();
    // G9_27B_GRAPH (graph27.inc): the layers as a decode graph; its input row from pinned memory (a pageable copy is not ordered before a replay)
    struct End { Qwen35 & m; ~End() { m.q4g_end(); } } end{*this};
    const bool g27 = !pos4in && !kv_rotor_ && g27_begin(0, 1, n_past_);
    const int cur0 = cur_;
    if (float * pin = g27 ? q4_stage(0, 1) : nullptr) {
        memcpy(pin, embd, (size_t) E * 4);
        G9_CK(hipMemcpyAsync(xres_[cur_].p, pin, E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else G9_CK(hipMemcpyAsync(xres_[cur_].p, up_rows(embd, 1), E * 4, hipMemcpyHostToDevice, st_));
    int pos4[4] = {n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_};
    if (pos4in) for (int i = 0; i < 4; ++i) pos4[i] = pos4in[i];
    auto body = [&]() {
    const float * pend = nullptr;   // residual not yet added (the last FFN output): fused into the next norm
    for (int il = 0; il < c.n_layer; ++il) {
        if (split_ && il == split_) { hop_x(pend, 1); pend = nullptr; }
        norm_q8(pend, Vv(L(il, "attn_norm.weight")));
        if (c.is_recr[il]) layer_gdn(il); else layer_attn(il, pos4, 1, n_past_);
        ts_sum(t_.as<float>(), E);
        norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")));
        layer_ffn(il);
        ts_sum(t_.as<float>(), E);
        pend = t_.as<float>();
    }
    norm_q8(pend, Vv("output_norm.weight"));
    const bool tied = f_.find("output.weight") == nullptr;
    mv(tied ? "token_embd.weight" : "output.weight", xn_.as<float>(), E, logits_.as<float>());
    };
    q4g_run(body);   // not a graph's pass (G9_27B_GRAPH unset, or no graph form): body() as it is
    q4g_end();
    if (g27 && cur_ != cur0) throw std::runtime_error("qwen35: a decode graph's pass must leave xres_ as it found it");
    ++n_past_;
    return logits_.as<float>();
}

const float * Qwen35::decode_batch(const int * slots, const int32_t * toks, int B) {
    if (ts_fan()) {
        const float * r = ts_run([=](Qwen35 & q) { return q.decode_batch(slots, toks, B); });
        exp_cache_step(B);
        return r;
    }
    if (c_.qwen4) {
        if (kv_rotor_ || qsa_ip_q8_) {
            if (B < 1 || B > BMAX) throw std::runtime_error("qwen4: decode_batch 1..BMAX slots");
            if (last_n_) throw std::runtime_error("qwen4: decode_batch between forward_n and commit");
            for (int b = 0; b < B; ++b) {
                if (slots[b] < 0 || slots[b] >= (int) park_.size()) throw std::runtime_error("qwen4: decode_batch: no such slot");
                for (int j = 0; j < b; ++j) if (slots[j] == slots[b]) throw std::runtime_error("qwen4: decode_batch: a slot twice");
            }
            const int keep = slot_, V = c_.n_vocab, HW = c_.hcw();
            for (int b = B - 1; b >= 0; --b) {
                use_slot(slots[b]);
                q4_decode(toks[b], nullptr, nullptr);
                if (b > 0) {
                    G9_CK(hipMemcpyAsync(logits_.as<float>() + (size_t) b * V, logits_.as<float>(), (size_t) V * 4, hipMemcpyDeviceToDevice, st_));
                    G9_CK(hipMemcpyAsync(hbuf_.as<float>() + (size_t) b * HW, hbuf_.as<float>(), (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
                }
            }
            use_slot(keep);
            if (!comm_) exp_cache_step(B);
            return logits_.as<float>();
        }
        const float * r = q4_decode_batch(slots, toks, B);
        if (!comm_) exp_cache_step(B);
        return r;
    }
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (B < 1 || B > BMAX) throw std::runtime_error("qwen35: decode_batch 1..BMAX slots");
    if (last_n_) throw std::runtime_error("qwen35: decode_batch between forward_n and commit");
    for (int b = 0; b < B; ++b) {
        if (slots[b] < 0 || slots[b] >= (int) park_.size()) throw std::runtime_error("qwen35: decode_batch: no such slot");
        for (int j = 0; j < b; ++j) if (slots[j] == slots[b]) throw std::runtime_error("qwen35: decode_batch: a slot twice");
        if (st_np(slots[b]) + 1 > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    }
    for (int b = 0; b < B; ++b) embed_row(f_, *emb_, toks[b], hrow_.data() + (size_t) b * E);
    go_far();   // layer split: the first layers' card (no-op on one card)
    G9_CK(hipMemcpyAsync(xres_[cur_].p, up_rows(hrow_.data(), B), (size_t) B * E * 4, hipMemcpyHostToDevice, st_));
    struct Cols { int & m; int v; Cols(int & m_, int nv) : m(m_), v(m_) { m = nv; } ~Cols() { m = v; } } cols(mv_cols_, BMAX);
    const float * pend = nullptr;
    for (int il = 0; il < c.n_layer; ++il) {
        if (split_ && il == split_) { hop_x(pend, B); pend = nullptr; }
        norm_q8(pend, Vv(L(il, "attn_norm.weight")), B);
        if (c.is_recr[il]) layer_gdn_b(il, slots, B); else layer_attn_b(il, slots, B);
        ts_sum(t_.as<float>(), (size_t) B * E);
        norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), B);
        layer_ffn(il, B);
        ts_sum(t_.as<float>(), (size_t) B * E);
        pend = t_.as<float>();
    }
    norm_q8(pend, Vv("output_norm.weight"), B);
    const bool tied = f_.find("output.weight") == nullptr;
    mv(tied ? "token_embd.weight" : "output.weight", xn_.as<float>(), E, logits_.as<float>(), B);
    for (int b = 0; b < B; ++b) ++st_np(slots[b]);
    return logits_.as<float>();
}

void Qwen35::layer_gdn_b(int il, const int * slots, int B) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state, CD = c.conv_dim(), SI = c.ssm_inner;
    mvm({{L(il, "attn_qkv.weight"), qkv_.as<float>()}, {L(il, "attn_gate.weight"), z_.as<float>()}}, xn_.as<float>(), E, B);
    if (q8_src_ != xn_.as<float>()) { quantize_q8_1(xn_.as<float>(), q8_.p, E, B, st_); q8_src_ = xn_.as<float>(); }
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (!(fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8))
        throw std::runtime_error("qwen35: decode_batch needs the fused GDN head (ROW alpha, beta)");
    const size_t half = (size_t) CD * (c.ssm_conv - 1);
    static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;   // 0: state loaded in step 4 (A/B)
    auto * kern = gpf ? ((ff32 ? k_gdn_head<128, 2, true> : fbf ? k_gdn_head<128, 1, true> : k_gdn_head<128, 0, true>))
                      : ((ff32 ? k_gdn_head<128, 2, false> : fbf ? k_gdn_head<128, 1, false> : k_gdn_head<128, 0, false>));
    for (int b = 0; b < B; ++b) {   // each column on its slot's state (decode()'s kernel and arithmetic)
        const int s = slots[b], p = st_np(s) & 1;
        float * cs = st_conv(s)[il].as<float>();
        kern<<<H, 512, 0, st_>>>((const block_q8_1 *) q8_.p + (size_t) b * (E / 32), xn_.as<float>() + (size_t) b * E, Wa.mat(0), Wb.mat(0),
            E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>() + (size_t) b * CD,
            cs + p * half, cs + (p ^ 1) * half, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), st_ssm(s)[il].as<float>(),
            z_.as<float>() + (size_t) b * SI, Vv(L(il, "ssm_norm.weight")), gn_.as<float>() + (size_t) b * SI,
            (block_q8_1 *) q8b_.p + (size_t) b * (SI / 32), Hk, c.eps, 1.0f / sqrtf((float) SV), 0, (int64_t) 0);
    }
    out_gdn(il, B);
}

void Qwen35::layer_attn_b(int il, const int * slots, int B) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv;
    mvm({{L(il, "attn_q.weight"), qg_.as<float>()}, {L(il, "attn_k.weight"), kk_.as<float>()}, {L(il, "attn_v.weight"), vv_.as<float>()}},
        xn_.as<float>(), E, B);
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    const bool can_q8 = q4_fuse_q8_on() && B <= mv_cols_ && M(L(il, "attn_output.weight")).quant() &&
                        !pk16_use(c_, o_, rs_, M(L(il, "attn_output.weight"))) && !rs_;
    if (kv_rotor_) {
        const int G = nh / nkv;
        for (int b = 0; b < B; ++b) {
            const int s = slots[b], pb = st_np(s), n_kv = pb + 1;
            const size_t qo = (size_t) b * nh * hd, ko = (size_t) b * nkv * hd;
            k_attn_prep<<<dim3(nh + nkv, 1), hd, (hd + 8) * 4, st_>>>(qg_.as<float>() + (size_t) b * 2 * nh * hd, kk_.as<float>() + ko,
                vv_.as<float>() + ko, Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>() + qo,
                gate_.as<float>() + qo, (uint8_t *) (kk_.as<float>() + ko), nullptr, nh, nkv, hd, c.eps, rp,
                pb + st_po(s), pb + st_po(s), pb + st_po(s), pb + st_po(s), 2);
            const KvRotorCache kvr = kvr_cache(il, s);
            kv_rotor_store_f32(st_, kvr, kk_.as<float>() + ko, vv_.as<float>() + ko, 1, pb);
            kv_rotor_rotate_q(st_, kvr, q_.as<float>() + qo, q_.as<float>() + qo, G);
            const int nch = kv_rotor_chunks(kvr, G, n_kv);
            kv_rotor_attn_decode(st_, kvr, q_.as<float>() + qo, G, c.attn_scale, pb, nullptr, nullptr, 0, nch,
                                 attn_part_.as<float>(), ao_.as<float>() + qo);
        }
        const int n_ao = B * nh * hd;
        k_attn_gate_q8<<<(n_ao + 255) / 256, 256, 0, st_>>>(ao_.as<float>(), gate_.as<float>(),
                                                             can_q8 ? (block_q8_1 *) q8_.p : nullptr, n_ao);
        if (can_q8) q8_src_ = ao_.as<float>();
        out_attn(il, B);
        return;
    }
    if (attn_old_ || nh / nkv > 8) throw std::runtime_error("qwen35: decode_batch needs the split attention kernels");
    for (int b = 0; b < B; ++b) {   // decode()'s attention for column b on its slot's cache
        const int s = slots[b], pb = st_np(s), n_kv = pb + 1;
        uint8_t * K = (uint8_t *) st_kv(s, false)[il].p, * V = (uint8_t *) st_kv(s, true)[il].p;
        const size_t qo = (size_t) b * nh * hd;
        k_attn_prep<<<dim3(nh + nkv, 1), hd, (hd + 8) * 4, st_>>>(qg_.as<float>() + (size_t) b * 2 * nh * hd, kk_.as<float>() + (size_t) b * nkv * hd,
            vv_.as<float>() + (size_t) b * nkv * hd, Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>() + qo,
            gate_.as<float>() + qo, K + (size_t) pb * nkv * kv_rb_, V + (size_t) pb * nkv * kv_rb_, nh, nkv, hd, c.eps, rp, pb + st_po(s), pb + st_po(s), pb + st_po(s), pb + st_po(s),
            kvq8_ ? 1 : 0);
        const int CH = 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch()), nch = (n_kv + CH - 1) / CH;
        const dim3 gr(nkv, nch);
#define G9_AS(G) if (kvq8_) k_attn_split_q8<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, K, V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh); \
                 else k_attn_split<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const __half *) K, (const __half *) V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh)
        if (attn2_on() && nh / nkv == 6) {
            if (kvq8_) k_attn_split2<6, true, 1, 1><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, K, V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh);
            else k_attn_split2<6, false, 1, 1><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, K, V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh);
        } else
        switch (nh / nkv) {
            case 1: G9_AS(1); break; case 2: G9_AS(2); break; case 3: G9_AS(3); break; case 4: G9_AS(4); break;
            case 5: G9_AS(5); break; case 6: G9_AS(6); break; case 7: G9_AS(7); break; default: G9_AS(8); break;
        }
#undef G9_AS
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nh,
                     can_q8 ? (block_q8_1 *) q8_.p + qo / 32 : nullptr);
    }
    if (can_q8) q8_src_ = ao_.as<float>();
    out_attn(il, B);
}

void Qwen35::forward_n(const int32_t * toks, int n) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.forward_n(toks, n); }); return; }
    if (c_.qwen4) { q4_forward_n(toks, n); return; }
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n < 1 || n > NMAX) throw std::runtime_error("qwen35: forward_n 1..NMAX tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen35: context full");
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E);
    go_far();
    struct End { Qwen35 & m; ~End() { m.q4g_end(); } } end{*this};   // G9_27B_GRAPH: as decode()'s
    const bool g27 = !kv_rotor_ && g27_begin(1, n, n_past_);
    const int cur0 = cur_;
    if (float * pin = g27 ? q4_stage(0, n) : nullptr) {
        memcpy(pin, hrow_.data(), (size_t) n * E * 4);
        G9_CK(hipMemcpyAsync(xres_[cur_].p, pin, (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else G9_CK(hipMemcpyAsync(xres_[cur_].p, hrow_.data(), (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
    const int pp0 = n_past_ + pos_off_;
    int pos4[4] = {pp0, pp0, pp0, pp0};
    auto body = [&]() {
    const float * pend = nullptr;
    for (int il = 0; il < c.n_layer; ++il) {
        if (split_ && il == split_) { hop_x(pend, n); pend = nullptr; }
        norm_q8(pend, Vv(L(il, "attn_norm.weight")), n);
        if (c.is_recr[il]) layer_gdn_n(il, n); else layer_attn(il, pos4, n, n_past_);
        ts_sum(t_.as<float>(), (size_t) n * E);
        norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), n);
        layer_ffn(il, n);
        ts_sum(t_.as<float>(), (size_t) n * E);
        pend = t_.as<float>();
    }
    norm_q8(pend, Vv("output_norm.weight"), n);
    if (q4g_on()) k_q4g_copy<<<(unsigned) std::min(240, (n * E + 1023) / 1024), 256, 0, st_>>>(xn_.as<float4>(), hbuf_.as<float4>(), n * E / 4);   // no copy command inside a graph
    else G9_CK(hipMemcpyAsync(hbuf_.p, xn_.p, (size_t) n * E * 4, hipMemcpyDeviceToDevice, st_));
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    const bool tied = f_.find("output.weight") == nullptr;
    mv(tied ? "token_embd.weight" : "output.weight", xn_.as<float>(), E, logits_.as<float>(), n);
    };
    q4g_run(body);
    q4g_end();
    if (g27 && cur_ != cur0) throw std::runtime_error("qwen35: a decode graph's pass must leave xres_ as it found it");
    last_n_ = n;
}

void Qwen35::bench_depth(int n) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.bench_depth(n); }); return; }
    if (n >= o_.n_ctx) throw std::runtime_error("qwen35: depth >= ctx");
    zero_state(kv_k_);
    zero_state(kv_v_);
    if (kv_rotor_) { zero_state(kv_kf_); zero_state(kv_vf_); }
    if (idx_on_) { qsa_bench_depth(n); mid_kvh_reset(); }
    G9_CK(hipStreamSynchronize(st_));
    n_past_ = n;
}

std::vector<StateRegion> Qwen35::state_regions() {
    std::vector<StateRegion> r;
    for (int il = 0; il < c_.n_layer; ++il)
        if (c_.is_recr[il]) {   // layer split: another stage's layers are copied on its stream (host checkpoints, no peer copy)
            hipStream_t s = split_ && stage_of(il) != home_ ? lst(il) : nullptr;
            r.push_back({ssm_[il].p, ssm_[il].n, s}); r.push_back({conv_[il].p, conv_[il].n, s});
        }
    r.push_back({hpend_.p, hpend_.n});
    if (pconv_.p) r.push_back({pconv_.p, pconv_.n, split_ ? lst(c_.ple_layer) : nullptr});   // prepare_checkpoint() canonicalizes the active half
    if (ts_)
        for (auto & p : ts_->ranks)
            for (StateRegion x : p->state_regions()) { x.s = p->st_; r.push_back(x); }
    return r;
}

std::vector<StateRegion> Qwen35::seq_regions(int n) {
    std::vector<StateRegion> r;
    if (kvh_ || kv_rotor_ || split_ || ts_ || n < 0 || n > o_.n_ctx) return r;
    const size_t kb = (size_t) n * c_.n_head_kv * kv_rb_;
    for (size_t il = 0; il < kv_k_.size(); ++il)
        if (kv_k_[il].p) { r.push_back({kv_k_[il].p, kb}); r.push_back({kv_v_[il].p, kb}); }
    if (idx_on_) {
        const size_t DI = c_.idx_dim, P = c_.idx_pool;
        for (size_t il = 0; il < ik_.size(); ++il) if (ik_[il].p) r.push_back({ik_[il].p, (size_t) n * DI * 2});
        // piece-major pooled keys (q4_ipo / q4_ipq8): whole groups of 64 blocks; the rows past n / P in the last one are rewritten before they are read
        const size_t ip_rb = qsa_ip_q8_ ? Q4_IP_Q8_BYTES : DI * 2;
        for (size_t il = 0; il < ip_.size(); ++il) if (ip_[il].p) r.push_back({ip_[il].p, std::min(q4_ip_rows((size_t) n / P) * ip_rb, ip_[il].n)});
    }
    return r;
}

// Only the pool that n cuts is read again (when its last row arrives; the complete ones came back pooled, and a later
// pool's position is recorded with its first row), but the whole prefix is cheap and leaves no stale position behind.
void Qwen35::seq_restored(int n) {
    pos_off_ = 0;
    q4_record_pool_positions(0, n);   // no table (a slot that has read no image, Qwen3.8): nothing to do
}

void Qwen35::commit_col(int s, int col, int a) {
    if (ts_fan()) {
        ts_run([=](Qwen35 & r) { r.commit_col(s, col, a); });
        exp_cache_step(a);
        return;
    }
    const QwenConfig & c = c_;
    if (a < 1 || col < 0 || col + a > (int) vtoks_.size()) throw std::runtime_error("qwen35: commit_col");
    use_slot(s);
    DevBuf & cl = vcl_[{s, col}];
    if (!cl.p) {
        const size_t SV = c.ssm_state, Hv = c.ssm_v_heads, Hk = c.ssm_k_heads, NM = std::max((int) NMAX, (int) VMAX);
        std::vector<GdnCommitL> tab;
        for (int il = 0, r = 0; il < c.n_layer; ++il) {
            if (!c.is_recr[il]) continue;
            float * g = gsv_.as<float>() + gsv_per_ * r;
            tab.push_back({ssm_[il].as<float>(), conv_[il].as<float>(), qkvs_.as<float>() + qkvs_per_ * r + col * qst_, g + col * Hk * SV,
                           g + NM * Hk * SV + col * Hv * SV, g + NM * (Hk * SV + Hv * SV) + (size_t) col * 2 * Hv});
            ++r;
        }
        cl.alloc(tab.size() * sizeof(GdnCommitL));
        G9_CK(hipMemcpy(cl.p, tab.data(), cl.n, hipMemcpyHostToDevice));
    }
    k_gdn_commit<128><<<dim3(c.ssm_v_heads, nr_home_), 512, 0, st_>>>((const GdnCommitL *) cl.p, a, c.conv_dim(), c.ssm_conv, c.key_dim(),
        (int64_t) c.conv_dim() * (c.ssm_conv - 1), n_past_ & 1, (n_past_ + a) & 1, c.ssm_k_heads, c.ssm_v_heads, qst_);
    if (c.ple_layer >= 0) ple_commit(vtoks_.data() + col, a, col);
    dfl_feed(col, a, n_past_);
    n_past_ += a;
    kvh_flush();
    if (!comm_) exp_cache_step(a);
}

void Qwen35::commit(int a) {
    if (ts_fan()) {
        ts_run([=](Qwen35 & r) { r.commit(a); });
        exp_cache_step(a);
        return;
    }
    const QwenConfig & c = c_;
    if (a < 1 || a > last_n_) throw std::runtime_error("qwen35: commit count");
    const int64_t half = (int64_t) c.conv_dim() * (c.ssm_conv - 1);
    auto run = [&](const DevBuf & cl, int nr) {
        if (nr > 0)
            k_gdn_commit<128><<<dim3(c.ssm_v_heads, nr), 512, 0, st_>>>((const GdnCommitL *) cl.p, a, c.conv_dim(), c.ssm_conv, c.key_dim(),
                half, n_past_ & 1, (n_past_ + a) & 1, c.ssm_k_heads, c.ssm_v_heads, qst_ > 0 ? qst_ : (int64_t) c.conv_dim());
    };
    for (int s = 0; s < home_; ++s) { go_to(s); run(stage_cl_[s], stages_[s]->nr); }   // layer split
    go_home();
    run(cl_, nr_home_);
    if (c.qwen4 && c.ple_layer >= 0) ple_commit(fwd_toks_.data(), a);
    dfl_feed(0, a, n_past_);
    n_past_ += a;
    last_n_ = 0;
    kvh_flush();
    if (!comm_) exp_cache_step(a);
}

void Qwen35::verify_tree(const Q4TreeSpec & tree) {
    if (ts_fan()) { ts_run([=](Qwen35 & r) { r.verify_tree(tree); }); return; }
    if (!c_.qwen4) throw std::runtime_error("qwen35: verify_tree is supported for Qwen4-35B-A3B only");
    q4_verify_tree_g(tree);
}

void Qwen35::q4_compact_kv_tree(int pos0, const int * accepted_nodes, int n_acc) {
    const QwenConfig & c = c_;
    const int R = qsa_W_ > 0 ? qsa_W_ : o_.n_ctx;
    const int64_t rowb = (int64_t) c.n_head_kv * kv_rb_;
    const int DI = c.idx_dim, P = c.idx_pool;
    bool need_compact = false;
    for (int k = 0; k < n_acc; ++k) if (accepted_nodes[k] != k) { need_compact = true; break; }
    const Q4PathDev path = Q4TreeSpec::path_to_dev(accepted_nodes, n_acc);
    const int j0 = P > 0 ? pos0 / P : 0, j1 = P > 0 ? (pos0 + n_acc) / P : 0;
    const bool rebuild_pool = idx_on_ && j1 > j0;
    if (rebuild_pool) q4_record_pool_positions(pos0, n_acc);
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    const int at_stage = stage_;
    for (int il = 0; il < c.n_layer; ++il) {
        if (!kv_k_[il].p) continue;
        if (split_) go_to(stage_of(il));
        hipStream_t s = st_;
        if (need_compact) {
            k_q4_kv_compact<<<1, 256, 0, s>>>((uint8_t *) kv_k_[il].p, (uint8_t *) kv_v_[il].p,
                idx_on_ && ik_[il].p ? ik_[il].as<__half>() : nullptr,
                kv_rotor_ && kv_kf_[il].p ? kv_kf_[il].as<uint16_t>() : nullptr,
                kv_rotor_ && kv_vf_[il].p ? kv_vf_[il].as<uint16_t>() : nullptr,
                path, pos0, R, rowb, DI, c.n_head_kv, kvr_p_.n_sink, kvr_p_.n_ring);
        }
        if (rebuild_pool && ik_[il].p && ip_[il].p) {
            if (qsa_ip_q8_) {
                k_qsa_pool_ip_q8<<<j1 - j0, 128, 0, s>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")),
                    (uint8_t *) ip_[il].p, j0, P, DI, c.eps, rp, pos_off_, qsa_W_, q4_pool_pos_.as<int>());
            } else {
                k_idx_pool<<<j1 - j0, 128, 0, s>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")),
                    ip_[il].as<__half>(), j0, P, DI, c.eps, rp, pos_off_, qsa_W_, q4_pool_pos_.as<int>());
            }
        }
    }
    if (split_) go_to(at_stage);
}

void Qwen35::commit_tree(const Q4TreeSpec & tree, const int * accepted_nodes, int n_acc) {
    if (ts_fan()) {
        ts_run([=](Qwen35 & r) { r.commit_tree(tree, accepted_nodes, n_acc); });
        exp_cache_step(n_acc);
        return;
    }
    const QwenConfig & c = c_;
    if (!c.qwen4) throw std::runtime_error("qwen35: commit_tree is supported for Qwen4-35B-A3B only");
    if (!last_tree_valid_ || tree.n != last_tree_.n || !tree.valid_path(accepted_nodes, n_acc))
        throw std::runtime_error("qwen35: commit_tree invalid tree or accepted path");
    const Q4PathDev path = Q4TreeSpec::path_to_dev(accepted_nodes, n_acc);
    q4_compact_kv_tree(n_past_, accepted_nodes, n_acc);
    const int64_t half = (int64_t) c.conv_dim() * (c.ssm_conv - 1);
    auto run_gdn = [&](const DevBuf & cl, int nr) {
        if (nr > 0)
            k_gdn_commit_tree<128><<<dim3(c.ssm_v_heads, nr), 512, 0, st_>>>((const GdnCommitL *) cl.p, path, c.conv_dim(), c.ssm_conv, c.key_dim(),
                half, n_past_ & 1, (n_past_ + n_acc) & 1, c.ssm_k_heads, c.ssm_v_heads, qst_ > 0 ? qst_ : (int64_t) c.conv_dim());
    };
    for (int s = 0; s < home_; ++s) { go_to(s); run_gdn(stage_cl_[s], stages_[s]->nr); }
    go_home();
    run_gdn(cl_, nr_home_);
    if (c.ple_layer >= 0) ple_commit_tree(tree, accepted_nodes, n_acc);
    dfl_feed_tree(accepted_nodes, n_acc, n_past_);
    n_past_ += n_acc;
    last_n_ = 0;
    last_tree_valid_ = false;
    kvh_flush();
    if (!comm_) exp_cache_step(n_acc);
}

const float * Qwen35::mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd) {
    if (ts_fan()) {
        rs_mtp_tag(h); const rsmh::Scope rs_mtp_h_clear;   // qwen4_rsmtph.inc (G9_RS_MTP_H)
        return ts_run([=, v = mtp_vocab](Qwen35 & r) { r.mtp_vocab = v; return r.mtp(h, toks, n, pos0, want_logits, embd); });
    }
    const QwenConfig & c = c_;
    const int E = c.n_embd, il = c.n_layer;
    if (c.qwen4) return q4_mtp(h, toks, n, pos0, want_logits, embd);
    if (!mtp_on_) throw std::runtime_error("qwen35: no MTP head loaded");
    if (n < 1 || n > std::max(NMAX, pm_)) throw std::runtime_error("qwen35: mtp 1..NMAX (prefill: chunk) pairs");
    if (!embd) { for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E); embd = hrow_.data(); }
    const std::string nx = L(il, "nextn.");
    // concat [rms(e) * enorm, rms(h) * hnorm] (llama.cpp graph_mtp order), fusing q8_1 emission for eh_proj when quantized;
    // mtpe_ and cat_ are sized for max(NMAX, BMAX) tokens so prefill MTP chunks eh_proj in mtp_cap slices.
    const int mtp_cap = std::max<int>(NMAX, BMAX);
    const bool fq_mtp = q4_fuse_q8_on() && n <= mv_cols_ && E % 32 == 0 && M(nx + "eh_proj.weight").quant() &&
                        !pk16_use(c_, o_, rs_, M(nx + "eh_proj.weight"));
    block_q8_1 * q8_cat = fq_mtp ? (block_q8_1 *) q8_.p : nullptr;
    h = ts_h(h, (size_t) n * E);
    for (int t0 = 0; t0 < n; t0 += mtp_cap) {
        const int m = std::min(mtp_cap, n - t0);
        mtp_upload(embd + (size_t) t0 * E, m);
        k_rmsnorm<256><<<m, 256, 0, st_>>>(mtpe_.as<float>(), Vv(nx + "enorm.weight"), cat_.as<float>(), E, c.eps, E, 2 * E, q8_cat, 2 * E / 32);
        k_rmsnorm<256><<<m, 256, 0, st_>>>(h + (size_t) t0 * E, Vv(nx + "hnorm.weight"), cat_.as<float>() + E, E, c.eps, E, 2 * E, q8_cat ? q8_cat + E / 32 : nullptr, 2 * E / 32);
        if (fq_mtp) q8_src_ = cat_.as<float>();
        mv(nx + "eh_proj.weight", cat_.as<float>(), 2 * E, xres_[cur_].as<float>() + (size_t) t0 * E, m);
    }
    int pos4[4] = {pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_};
    norm_q8(nullptr, Vv(L(il, "attn_norm.weight")), n);
    layer_attn(il, pos4, n, pos0);
    ts_sum(t_.as<float>(), (size_t) n * E);
    norm_q8(t_.as<float>(), Vv(L(il, "post_attention_norm.weight")), n);
    layer_ffn(il, n);
    ts_sum(t_.as<float>(), (size_t) n * E);
    norm_q8(t_.as<float>(), Vv(nx + "shared_head_norm.weight"), n);
    const float * hl = xn_.as<float>() + (size_t) (n - 1) * E;
    G9_CK(hipMemcpyAsync(mtph_.p, hl, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
    if (!want_logits) return nullptr;
    if (rs_) return rs_draft_head(hl);
    if (ts_lm_) return ts_draft_head(hl);
    if (ts_rank_) return nullptr;
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    const bool tied = f_.find("output.weight") == nullptr;
    return draft_head(M(tied ? "token_embd.weight" : "output.weight"), hl);
}

// the draft lm_head on one row x (any model's MTP): mtp_vocab > 0 scores only the first rows of the same matrix
// (ids 0 .. mtp_vocab - 1, BPE merge order: the frequent tokens) - quantized (ROW: exact count, v4: whole 64-row
// groups) or float (v4). mtp_nlog() = the logits written, for the draft top-k.
const float * Qwen35::draft_head(const DevMat & Wo, const float * x) {
    const int64_t E = Wo.L.K;
    DevMat Wr = Wo;
    if (mtp_vocab > 0 && Wo.L.n_mat == 1 && mtp_vocab < Wo.L.N) {
        if (Wr.L.row) Wr.L.N = mtp_vocab;
        else { Wr.L.N = std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
    }
    mtp_nlog_ = (int) Wr.L.N;
    if (!Wr.quant()) { mv_f32(Wr, 0, x, E, mtplog_.as<float>(), Wr.L.N, 1, st_); return mtplog_.as<float>(); }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, 1, st_); q8_src_ = x; }
    mvq(Wr, mtplog_.as<float>());
    return mtplog_.as<float>();
}

void Qwen35::ts_lm_head(const float * x, float * out, int nt) {
    const DevMat & W = M("output.weight");
    const int64_t K = W.L.K, V = c_.n_vocab;
    if (W.L.N != v_loc_) throw std::runtime_error("tensor split: output.weight shape mismatch");
    const int64_t os = ts_rank_ == 0 ? V : v_loc_;
    if (nt > mv_cols_) {
        for (int r = 0; r < nt; r += NMAX)
            ts_lm_head(x + (size_t) r * K, out + (size_t) r * os, std::min(NMAX, nt - r));
        return;
    }
    if (pk16_use(c_, o_, rs_, W)) {
        const Pk16Job j{&W, out, os};
        q35_pk16_mv(&j, 1, x, K, nt, st_);
    } else
#ifdef G9_GFX900
    if ((mv9_mask() & 8) && nt >= 3 && nt != 4 && nt <= MV9_COLS && mv9_ok_bf(W)) {
        const Mv9Job j{&W, out, os, 0};
        mv9(m9_, nullptr, 0, nullptr, 0, &j, 1, x, K, nt, st_);
    } else
#endif
    if (!W.quant()) {
        mv_f32(W, 0, x, K, out, os, nt, st_);
    } else {
        if (q8_src_ != x) { quantize_q8_1(x, q8_.p, K, nt, st_); q8_src_ = x; }
        if (nt == 1) mvq(W, out);
        else mvq8n(W, q8_.p, K / QK8, out, os, nt);
    }
    comm_->gather_lm(ts_rank_, out, V, out, v_loc_, nt, st_);
}

const float * Qwen35::ts_draft_head(const float * x) {
    if (prof_lm && ts_rank_ == 0) G9_CK(hipEventRecord(prof_lm, st_));
    const DevMat & Wo = M("output.weight");
    if (mtp_vocab > 0 && mtp_vocab <= v_loc_) {
        if (ts_rank_ > 0) return nullptr;
        return draft_head(Wo, x);
    }
    if (mtp_vocab > v_loc_ && mtp_vocab < c_.n_vocab && comm_->n == 2) {
        const int64_t rem = mtp_vocab - v_loc_;
        const int64_t n1 = Wo.L.row ? rem : std::min<int64_t>((rem + 63) / 64 * 64, v_loc_);
        DevMat Wr = Wo;
        if (ts_rank_ == 1) {
            Wr.L.N = n1;
            if (!Wr.L.row) Wr.L.n_rg = (Wr.L.N + 63) / 64;
        }
        const int64_t E = Wr.L.K;
        if (!Wr.quant()) mv_f32(Wr, 0, x, E, mtplog_.as<float>(), Wr.L.N, 1, st_);
        else {
            if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, 1, st_); q8_src_ = x; }
            mvq(Wr, mtplog_.as<float>());
        }
        comm_->gather_lm(ts_rank_, mtplog_.as<float>(), c_.n_vocab, mtplog_.as<float>(), n1, 1, st_, v_loc_);
        mtp_nlog_ = (int) (v_loc_ + n1);
        return ts_rank_ == 0 ? mtplog_.as<float>() : nullptr;
    }
    ts_lm_head(x, mtplog_.as<float>(), 1);
    mtp_nlog_ = c_.n_vocab;
    return ts_rank_ == 0 ? mtplog_.as<float>() : nullptr;
}

// top-K, two passes of the same kernel: blocks of 1024 threads x P values held in registers, K rounds of a block
// argmax (ties: the lower id), the winner knocked out each round. Pass 1: 4096 logits a block -> K candidates a block;
// pass 2: one block over those (<= 61 x 64 for 248320 logits).
template <int P>
__global__ void __launch_bounds__(1024) k_topk(const float * __restrict__ x, int64_t xs, const int * __restrict__ xi, int n, int K,
                                               float * __restrict__ ov, int * __restrict__ oi, int os) {
    x += blockIdx.y * xs; if (xi) xi += blockIdx.y * xs;   // blockIdx.y: the row
    ov += (size_t) blockIdx.y * os; oi += (size_t) blockIdx.y * os;
    __shared__ float rv[16]; __shared__ int ri[16]; __shared__ int win;
    const int t = threadIdx.x, base = blockIdx.x * 1024 * P;
    float v[P]; int id[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = base + p * 1024 + t;
        v[p] = i < n ? x[i] : -INFINITY; id[p] = i < n ? (xi ? xi[i] : i) : 0x7fffffff;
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
            if (t == 0) { ov[blockIdx.x * K + k] = bv; oi[blockIdx.x * K + k] = bi; win = bi; }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < P; ++p) if (id[p] == win) v[p] = -INFINITY;
        __syncthreads();
    }
}

void Qwen35::topk_to_host(int K, int32_t * ids, float * vals) { topk_rows(logits_.as<float>(), 0, 1, K, ids, vals); }

// row split: two halves' top-K tables (topk_enqueue's layout, rows' own indices) -> the whole rows' (the larger value first, the lower id on ties)
void Qwen35::rs_merge(const float * va, const float * vb, int nrows, int K, int32_t * ids, float * vals) {
    const int32_t * ia = (const int32_t *) (va + 512), * ib = (const int32_t *) (vb + 512);
    for (int q = 0; q < nrows; ++q)
        for (int k = 0, a = q * K, b = q * K; k < K; ++k) {
            const int da = rs_id(0, ia[a]), db = rs_id(1, ib[b]);
            const bool first = va[a] > vb[b] || (va[a] == vb[b] && da < db);
            vals[q * K + k] = first ? va[a] : vb[b];
            ids[q * K + k] = first ? da : db;
            if (first) ++a; else ++b;
        }
}

void Qwen35::topk_rows(const float * src, int64_t stride, int nrows, int K, int32_t * ids, float * vals, int nv) {
    if (K >= 1 && K <= 64 && nrows * K > 512) {   // rows x K <= 512 a pass (a NMAX-wide verify with a sampler's top K): rows in turn
        const int step = 512 / K;
        for (int r = 0; r < nrows; r += step)
            topk_rows(src + (size_t) r * stride, stride, std::min(step, nrows - r), K, ids + (size_t) r * K, vals + (size_t) r * K, nv);
        return;
    }
    if (ts_fan() && rs_) {   // each card's top K of its half rows, merged (the larger value first, the lower id on ties)
        const bool mtp = src >= mtplog_.as<float>() && src < mtplog_.as<float>() + mtplog_.n / 4;
        const int64_t off = src - (mtp ? mtplog_ : logits_).as<float>(), h = c_.n_vocab / 2;
        const int hn = nv > 0 && nv < c_.n_vocab ? nv / 2 : (int) h;   // nv: q4_mtp's reduced count
        ts_run([=](Qwen35 & r) {
            r.topk_enqueue((mtp ? r.mtplog_ : r.logits_).as<float>() + off + r.ts_rank_ * h, stride, nrows, K, r.tk_host_, hn);
            G9_CK(hipStreamSynchronize(r.st_));
        });
        rs_merge(tk_host_, ts_->peer->tk_host_, nrows, K, ids, vals);
        return;
    }
    topk_enqueue(src, stride, nrows, K, tk_host_, nv);
    G9_CK(hipStreamSynchronize(st_));
    wait_check();
    memcpy(vals, tk_host_, (size_t) nrows * K * 4); memcpy(ids, tk_host_ + 512, (size_t) nrows * K * 4);
}

// the K largest of each row into host (pinned: values at 0, ids at 512, [row][K]), queued on the stream
void Qwen35::topk_enqueue(const float * src, int64_t stride, int nrows, int K, float * host, int nv) {
    if (K < 1 || K > 64 || nrows < 1 || nrows * K > 512) throw std::runtime_error("qwen35: top-k 1..64, rows x K <= 512");
    const int n = nv > 0 && nv < c_.n_vocab ? nv : c_.n_vocab, nb = (n + 4095) / 4096, m = nb * K;
    if (m > 4096 * 4) throw std::runtime_error("qwen35: top-k pass 2 too large");
    float * cv = tkv_.as<float>(); int * ci = (int *) tki_.p;
    // all rows in one launch a pass; pass 2 writes after the rows' candidates (rows x K <= 512: the buffers hold 512 a block + 512)
    k_topk<4><<<dim3(nb, nrows), 1024, 0, st_>>>(src, stride, nullptr, n, K, cv, ci, m);
    float * fv = cv + (size_t) nrows * m; int * fi = ci + (size_t) nrows * m;
    // Each final winner is stored once. For greedy/verify and draft
    // top-2, let pass two publish into coherent host memory directly.
    // topk_rows synchronizes this stream before the CPU reads the result.
    // Graph and batched queues use different buffers and keep their copies.
    const bool direct = tk_mapped_ && host == tk_host_ && K <= 2;
    if (direct) { fv = tk_mapped_; fi = (int *) (tk_mapped_ + 512); }
    if (m <= 4096) k_topk<4><<<dim3(1, nrows), 1024, 0, st_>>>(cv, m, ci, m, K, fv, fi, K);
    else k_topk<16><<<dim3(1, nrows), 1024, 0, st_>>>(cv, m, ci, m, K, fv, fi, K);
    if (direct) return;
    G9_CK(hipMemcpyAsync(host, fv, (size_t) nrows * K * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(host + 512, fi, (size_t) nrows * K * 4, hipMemcpyDeviceToHost, st_));
}

// out[row][i] = the logit ids[i] of row blockIdx.y, straight to mapped host memory. rank >= 0 (row split): h logits a half row, of
// which this card has its own (Qwen35::rs_id's places); it writes the ids it holds, the other card the rest
__global__ void __launch_bounds__(256) k_gather(const float * __restrict__ x, int64_t xs, const int * __restrict__ ids, int n, float * __restrict__ out, int rank, int h) {
    constexpr int R = Qwen35::RS_RUN;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    int id = ids[i];
    if (rank >= 0) {
        if (id / R % 2 != rank) return;
        id = rank * h + id / (2 * R) * R + id % R;
    }
    out[(size_t) blockIdx.y * n + i] = x[blockIdx.y * xs + id];
}

const float * Qwen35::gather_rows(const float * src, int64_t stride, int nrows, const int32_t * ids, int n) {
    if (n < 1 || n > GATHER || nrows < 1 || nrows > NMAX || (rs_ && !ts_fan())) return nullptr;
    for (int i = 0; i < n; ++i) if (ids[i] < 0 || ids[i] >= c_.n_vocab) return nullptr;
    if (!ga_host_ && hipHostMalloc((void **) &ga_host_, (size_t) (NMAX + 1) * GATHER * 4, hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) {
        ga_host_ = nullptr;
        return nullptr;
    }
    memcpy(ga_host_, ids, (size_t) n * 4);
    float * host = ga_host_;
    auto run = [=](Qwen35 & r, const float * x, int rank) {
        float * d = nullptr;   // the buffer as this card sees it
        G9_CK(hipHostGetDevicePointer((void **) &d, host, 0));
        k_gather<<<dim3((n + 255) / 256, nrows), 256, 0, r.st_>>>(x, stride, (const int *) d, n, d + GATHER, rank, r.c_.n_vocab / 2);
    };
    if (rs_) {   // as topk_rows: src is rank 0's address of the row, the other card's rows are in its own buffer
        const bool mtp = src >= mtplog_.as<float>() && src < mtplog_.as<float>() + mtplog_.n / 4;
        const int64_t off = src - (mtp ? mtplog_ : logits_).as<float>();
        ts_run([=](Qwen35 & r) { run(r, (mtp ? r.mtplog_ : r.logits_).as<float>() + off, r.ts_rank_); });
    } else run(*this, src, -1);
    return host + GATHER;
}

void Qwen35::mtp_upload(const float * rows, int n) {
    const size_t bytes = (size_t) n * c_.n_embd * 4;
    // Large Qwen4 prefill uploads from a pageable vector can leave USERPTR ranges
    // that stall unrelated decode work during compaction. Reuse the split prefill ring.
    if (n <= NMAX || (!split_ && !c_.qwen4)) {
        G9_CK(hipMemcpyAsync(mtpe_.p, up_rows(rows, n), bytes, hipMemcpyHostToDevice, st_));
        return;
    }
    if (!mpin_[0] && mpi_ >= 0) {
        if (pin_upload_pair(mpin_, (size_t) std::max<int>(NMAX, BMAX) * c_.n_embd * 4)) {
            for (auto & ev : mpev_) {
                G9_CK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
                G9_CK(hipEventRecord(ev, st_));
            }
        } else {
            fprintf(stderr, "MTP upload: pinned staging unavailable, using small pageable copies\n");
            mpi_ = -1;  // avoid retrying on every chunk
        }
    }
    if (mpi_ < 0) return upload_pageable(mtpe_.p, rows, bytes, st_);
    mpi_ ^= 1;
    G9_CK(hipEventSynchronize(mpev_[mpi_]));   // its upload two prefill chunks ago
    memcpy(mpin_[mpi_], rows, bytes);
    G9_CK(hipMemcpyAsync(mtpe_.p, mpin_[mpi_], bytes, hipMemcpyHostToDevice, st_));
    G9_CK(hipEventRecord(mpev_[mpi_], st_));
}

const float * Qwen35::up_rows(const float * rows, int n) {
    if (gq_ < 0) return rows;
    memcpy(gin_[gq_], rows, (size_t) n * c_.n_embd * 4);   // the group's last upload from it finished (its end waited)
    return gin_[gq_];
}

void Qwen35::decode_batch_begin(int g, const int * slots, const int32_t * toks, int B, int K) {
    if (ts_) throw std::runtime_error("qwen35: decode_batch_begin with tensor split");
    if (g < 0 || g > 1 || B < 1 || B > BMAX || K < 1 || K > 64 || B * K > 512) throw std::runtime_error("qwen35: decode_batch_begin arguments");
    if (!gev_[g]) {   // on the home card (current between calls)
        glog_[g].alloc((size_t) BMAX * c_.n_vocab * 4);
        G9_CK(hipHostMalloc((void **) &gtk_[g], 1024 * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &gin_[g], (size_t) BMAX * c_.n_embd * 4, hipHostMallocDefault));
        G9_CK(hipEventCreateWithFlags(&gev_[g], hipEventDisableTiming));
    }
    std::swap(logits_, glog_[g]);   // decode / decode_batch write logits_: this group's buffer
    gq_ = g;
    try {
        const float * rows;
        if (B == 1) { use_slot(slots[0]); rows = decode(toks[0]); }
        else rows = decode_batch(slots, toks, B);
        if (mtp_on_) {   // the other group's step reuses the model's h rows
            if (!gh_[g].n) gh_[g].alloc((size_t) BMAX * h_width() * 4);
            G9_CK(hipMemcpyAsync(gh_[g].p, h_dec(0), (size_t) B * h_width() * 4, hipMemcpyDeviceToDevice, st_));
        }
        topk_enqueue(rows, c_.n_vocab, B, K, gtk_[g]);
    } catch (...) { gq_ = -1; std::swap(logits_, glog_[g]); throw; }
    gq_ = -1;
    G9_CK(hipEventRecord(gev_[g], st_));
    std::swap(logits_, glog_[g]);
    gB_[g] = B; gK_[g] = K;
}

const float * Qwen35::decode_batch_end(int g, int32_t * ids, float * vals) {
    if (g < 0 || g > 1 || !gB_[g]) throw std::runtime_error("qwen35: decode_batch_end without a begin");
    G9_CK(hipEventSynchronize(gev_[g]));
    wait_check();
    memcpy(vals, gtk_[g], (size_t) gB_[g] * gK_[g] * 4); memcpy(ids, gtk_[g] + 512, (size_t) gB_[g] * gK_[g] * 4);
    gB_[g] = 0;
    return glog_[g].as<float>();
}

void Qwen35::rs_lm(const float * x, float * out, int nt, int64_t ids) {
    DevMat W = M(f_.find("output.weight") ? "output.weight" : "token_embd.weight");
    const int64_t V = c_.n_vocab;
    if (nt > mv_cols_ || 2 * W.L.N != V || !W.quant()) throw std::runtime_error("row split: lm head");
    if (ids > 0 && ids < V && ids % (2 * RS_RUN) == 0) { W.L.N = ids / 2; if (!W.L.row) W.L.n_rg = W.L.N / 64; }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, W.L.K, nt, st_); q8_src_ = x; }
#ifdef G9_GFX900
    if (lm9_) { lm9(m9_, W.d, W.L.N / 64, q8_.p, W.L.K / QK8, out + ts_rank_ * (V / 2), V, nt, st_); return; }
#endif
    mvq8n(W, q8_.p, W.L.K / QK8, out + ts_rank_ * (V / 2), V, nt);
}

void Qwen35::rs_row(bool mtp, int64_t off, float * out) const {
    const int64_t h = c_.n_vocab / 2, o = ts_rank_ * h;
    std::vector<float> v((size_t) h);
    G9_CK(hipMemcpyAsync(v.data(), (mtp ? mtplog_ : logits_).as<float>() + off + o, (size_t) h * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    for (int64_t j = 0; j < h; j += RS_RUN) memcpy(out + rs_id(ts_rank_, (int) j), v.data() + j, RS_RUN * 4);
}

void Qwen35::row_to_host(const float * row, float * out) const {
    if (ts_fan() && rs_) {
        const bool mtp = row >= mtplog_.as<float>() && row < mtplog_.as<float>() + mtplog_.n / 4;
        const int64_t off = row - (mtp ? mtplog_ : logits_).as<float>();
        const_cast<Qwen35 *>(this)->ts_run([=](Qwen35 & r) { r.rs_row(mtp, off, out); });
        return;
    }
    G9_CK(hipMemcpyAsync(out, row, (size_t) c_.n_vocab * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    wait_check();
}

void Qwen35::logits_to_host(float * out) const {
    if (rs_) { row_to_host(logits_.as<float>(), out); return; }
    G9_CK(hipMemcpyAsync(out, logits_.p, (size_t) c_.n_vocab * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    wait_check();
}

#include "qwen4_host.inc"
#include "qwen4_qsa.inc"
#include "qwen4_batch.inc"
#include "qwen4_vision.inc"
#include "qwen4_ple_checkpoint.inc"
#include "qwen4_dflash.inc"
#include "rsplit27.inc"

// q4_record_pool_positions() writes the tables of the first stage and of home. A stage between them gets the same entries as the pass
// reaches it: this pass's rows (decode_batch: a row of each slot), and the slot's earlier ones when its table is new. No table on the
// first stage: the slot has read no image.
void Qwen35::mid_pool_positions(int nt) {
    const int P = c_.idx_pool;
    if (P <= 0) return;
    for (int s = 0; s < (int) park_.size(); ++s) {
        if (!g_q4_slots && s != slot_) continue;
        SlotState & S = park_[s];
        if (s != slot_ && S.stage_pool.empty()) continue;   // never used
        const DevBuf & first = s == slot_ ? stages_[0]->pool_pos : S.stage_pool[0];
        if (!first.p) continue;
        DevBuf & T = s == slot_ ? q4_pool_pos_ : S.stage_pool[stage_];
        const int np = st_np(s), po = st_po(s);
        auto rows = [&](int a, int n, const int * img) {
            const int j0 = (a + P - 1) / P, count = (a + n + P - 1) / P - j0;
            if (count > 0) k_q4_pool_positions<<<(count + 63) / 64, 64, 0, st_>>>(T.as<int4>(), j0, count, P, a, po, reinterpret_cast<const int4 *>(img));
        };
        if (!T.p) { T.alloc(first.n); rows(0, np, nullptr); }
        if (!g_q4_slots) rows(np, nt, img_pos_);
        else if (np < o_.n_ctx) rows(np, 1, nullptr);   // also for a slot that is not in this batch: its next row writes the same entry again
    }
}

void Qwen35::mid_kvh_reset() {
    if (!kvh_ || home_ < 2) return;
    const int at = stage_;
    for (int s = 1; s < home_; ++s) {
        go_to(s);
        G9_CK(hipMemsetAsync(kneed_.p, 0xff, kneed_.n, st_));
        G9_CK(hipMemsetAsync(kst_.p, 0, kst_.n, st_));
    }
    go_to(at);
}

// HIP-graphed Qwen4 verify_tree entry point (Wave 26 Track C).
// Falls back cleanly to plain q4_verify_tree() when G9_Q4_TREE_GRAPH=0 or when a pass is ineligible (e.g. dense->QSA
// transition window, layer split, or debug env vars). Otherwise uploads Q4TreeMetaDev into fixed-address d_tree_meta_
// via pinned H2D hipMemcpyAsync, runs layers [0, ple_layer) + ple_in plainly, and captures/replays layers [ple_layer, n_layer)
// + final mixer + lm_head via q4g_run keyed by (nt, mode_tag) so any tree topology of width nt replays with zero re-capture.
void Qwen35::q4_verify_tree_g(const Q4TreeSpec & tree) {
    const QwenConfig & c = c_;
    if (!tree.valid()) throw std::runtime_error("qwen4: verify_tree invalid Q4TreeSpec");
    const int nt = tree.n, E = c.n_embd, HW = c.hcw();
    if (n_past_ + nt > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;
    if (n_past_ + nt > lim && !qsa_dense_ && !qsa_on_)
        throw std::runtime_error("qwen4: past " + std::to_string(lim) + " tokens QSA selects blocks (phase 2, not drafted; G9_QSA_DENSE=1 runs dense)");
    struct End { Qwen35 & m; ~End() { m.q4g_end(); } } end{*this};
    if (!q4g_begin_tree(tree, n_past_)) {
        q4_verify_tree(tree);
        return;
    }
    for (int i = 0; i < nt; ++i) embed_row(f_, *emb_, tree.tokens[i], hrow_.data() + (size_t) i * E);
    go_far();
    // Upload per-call tree metadata into fixed-address d_tree_meta_ BEFORE k_q4g_bcast & graph replay.
    q4_tree_meta_upload(tree, n_past_);
    q4_embed(hrow_.data(), nt);
    if (c.ple_layer >= 0) ple_prep_tree(tree);
    const int pp0 = n_past_ + pos_off_;
    int pos4[4] = {pp0, pp0, pp0, pp0};
    struct TreeGuard { const Q4TreeSpec *& p; ~TreeGuard() { p = nullptr; } } tg{tree_active_};
    tree_active_ = &tree;
    HcCols hc(hcc_, q4_hc_cv());
    static const bool own_on = !getenv("G9_HC_OWN") || atoi(getenv("G9_HC_OWN")) != 0;
    const int cdev_body = comm_ ? ts_dev_ : coop_dev_;
    const CoopHcPlan hp_body = nt > 1 ? q4_hc_plan(nt, rs_, comm_, cdev_body) : CoopHcPlan{};
    const bool own = own_on && rs_ && comm_ && comm_->lbuf[0] && !dfl_ && !split_ && !card_shared && q4_hc_cs() >= 4 && nt >= q4_hc_cs() &&
                     nt <= std::min(q4_hc_fn(), hp_body.use_x ? (int) NMAX : 16) && hp_body.ok && q4_cols() && q4_hc_b() && q4_hc_fuse() && q4_hc_dm() == 3 && !getenv("G9_HC_SLOW") &&
                     !M(L(0, "hc_attn_down_inject.weight")).L.row && rs_ko(c) && c.ple_layer >= 0;
    struct Own { bool & f; ~Own() { f = false; } } own_end{hc_own_};
    const float * pend = nullptr;
    auto ple_apply_tree_g = [&]() {
        const std::string p = L(c.ple_layer, "ple_");
        k_ple_gate<256><<<dim3(c.hc, nt), 256, 0, st_>>>(pkey_.as<float>(), pval_.as<float>(), hres_.as<float>(),
            Vv(p + "norm_key.weight"), Vv(p + "norm_query.weight"), Vv(p + "norm_conv.weight"),
            pg_.as<float>(), pn_.as<float>(), E, c.eps);
        k_ple_conv_tree_g<<<(HW + 255) / 256, 256, 0, st_>>>(pn_.as<float>(), pg_.as<float>(),
            pconv_.as<float>(), Vv(p + "conv1d.weight"), hres_.as<float>(),
            d_tree_meta_.as<Q4TreeMetaDev>(), HW, c.ple_conv, c.ple_ngram);
    };
    auto run = [&](int l0, int l1) {
        for (int il = l0; il < l1; ++il) {
            if (il == c.ple_layer) { if (pend) hc_post(nt); pend = nullptr; ple_apply_tree_g(); }
            if (own && il >= c.ple_layer) hc_own_ = true;
            g_q4_yf = q4_yf_on() && nt <= NMAX && (c.is_recr[il] ? nt >= 5 : idx_on_);
            hc_pre(L(il, "hc_attn_"), hres_.as<float>(), nt, true, pend);
            g_q4_yf = false;
            dfl_tap(il, nt);
            if (c.is_recr[il]) {
                layer_gdn_tree(il, tree);
            } else {
                attn_mv9(il, nt, n_past_);
                layer_attn_tree(il, pos4, n_past_, tree);
                m9_att_ = 0;
            }
            ts_sum(t_.as<float>(), (size_t) nt * c.n_embd);
            hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), nt, true, t_.as<float>());
            if (il == c.n_layer - 1 && hc_own_) hc_own_ = false;
            layer_moe(il, nt);
            ts_sum(t_.as<float>(), (size_t) nt * c.n_embd);
            pend = t_.as<float>();
        }
        if (l1 < c.n_layer) { if (pend) hc_post(nt); pend = nullptr; return; }
        if (own) {
            const int n0 = (nt + 1) / 2, r = ts_rank_;
            const size_t a = (size_t) n0 * HW, b = (size_t) (nt - n0) * HW;
            float * R = hres_.as<float>();
            comm_->xch(r, R + (r ? a : 0), r ? b : a, R + (r ? 0 : a), r ? a : b, st_, false, false);
        }
        hc_pre("output_hc_", hres_.as<float>(), nt, false, pend);
        k_q4g_copy<<<std::min(240, nt * HW / 1024), 256, 0, st_>>>(hres_.as<float4>(), hbuf_.as<float4>(), nt * HW / 4);
        mv(q4_lm(f_), xn_.as<float>(), c.n_embd, logits_.as<float>(), nt);
    };
    const int cut = c.ple_layer;
    if (cut < 0) {
        q4g_run([&] { pend = nullptr; run(0, c.n_layer); });
    } else {
        run(0, cut);
        pend = nullptr;
        ple_in(nt);
        q4g_run([&] { pend = nullptr; run(cut, c.n_layer); });
    }
    last_tree_ = tree;
    last_tree_valid_ = true;
    last_n_ = nt;
}

} // namespace g9
