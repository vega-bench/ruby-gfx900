// Inkling 2 Mini forward (see inkling.h), checked against the llama.cpp KLD reference. One code path for decode (T = 1)
// and chunked prefill (T tokens): every kernel takes the token as a grid dimension, except the short convs, which run
// the tokens in order inside a thread (the same arithmetic as T decode steps). Decode runs the selected experts in
// grouped launches (ids on the device, no host sync); prefill reads the ids back once a layer, groups the tokens by
// expert and runs each expert's matrices once for all its tokens. The stream and block states are pool rows.
#include "inkling.h"
#include "device.h"
#include "g9_dot.h"
#include "upload.h"
#include "mv.h"
#include "gemm.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace g9 {

namespace {

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

template <int BS>
__device__ float block_sum(float v, float * sh);

// sum over k = threadIdx.x, + 256, .. < n of a[k] * b[k], in that order and as a += a[k] * b[k] (a 256-thread block's
// per-thread part of a row's dot product, the arithmetic of the plain loop); the loads of 9 strides are issued first
__device__ __forceinline__ float strided_dot(int n, const float * __restrict__ a, const float * __restrict__ b) {
    float s = 0.0f;
    for (int k0 = threadIdx.x; k0 < n; k0 += 9 * 256) {
        float va[9], vb[9];
#pragma unroll
        for (int u = 0; u < 9; ++u) { const int k = k0 + u * 256; va[u] = k < n ? a[k] : 0.0f; vb[u] = k < n ? b[k] : 0.0f; }
#pragma unroll
        for (int u = 0; u < 9; ++u) if (k0 + u * 256 < n) s += va[u] * vb[u];
    }
    return s;
}

template <int BS>
__device__ float block_sum(float v, float * sh) {
    v = wave_sum(v);
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < BS / 64; ++i) s += sh[i];
    return s;
}

// y[row] = x[row] * rsqrt(mean(x[row]^2) + eps) (* w); a block a row, rows n apart
__global__ void k_rms(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    x += (int64_t) blockIdx.x * n; y += (int64_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += x[i] * x[i];
    s = block_sum<256>(s, sh);
    const float sc = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) y[i] = w ? x[i] * sc * w[i] : x[i] * sc;
}

// q8_1 (the layout of ggml's block_q8_1: half2 (d, d * sum q) + 32 int8), the math of mv.hip's k_quantize_q8_1:
// called by 32 consecutive lanes holding one 32-block, k the element index within the row
struct Q8B { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q8B) == 36, "q8_1 block");
__device__ __forceinline__ void q8_store(float xi, Q8B * __restrict__ row, int k) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    Q8B * b = row + k / 32;
    b->qs[k % 32] = q;
    if (k % 32 == 0) b->ds = make_half2(d, d * sum);   // as mv.hip (round to nearest)
}

// k_rms for up to 3 inputs (blockIdx.y) of [T][n] (token blockIdx.z), blocks over n: each block redoes the row's sum of
// squares (k_rms's order, so the same scale), then writes its slice of y and of y's q8_1 (n % 32 == 0). x and y must
// not overlap.
struct RmsRows { const float * x[3]; const float * w[3]; float * y[3]; Q8B * q[3]; };
__global__ void k_rms_q8(RmsRows r, int n, float eps) {
    __shared__ float sh[4];
    const int j = blockIdx.y, t = blockIdx.z;
    const float * x = r.x[j] + (int64_t) t * n;
    float s = strided_dot(n, x, x);
    s = block_sum<256>(s, sh);
    const float sc = rsqrtf(s / n + eps);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;   // whole 32-groups exit together
    const float * w = r.w[j];
    const float yi = w ? x[i] * sc * w[i] : x[i] * sc;
    r.y[j][(int64_t) t * n + i] = yi;
    q8_store(yi, r.q[j] + (int64_t) t * (n / 32), i);
}

constexpr int MAXS = 16;
struct Ptrs { const float * p[MAXS]; };

// attention residual over the depth: states s (S of them, [T][n]) each RMS-normed (no weight), for each of nq
// queries q_j: softmax_s(q_j . norm(s) / sqrt(n)), out_j = sum_s p * norm(s).
// Pass 1, blocks (state s, chunk ch of 256, token t): part[t][s][ch][0] = the chunk's sum of squares, [1 + j] = q_j . s.
__device__ __forceinline__ float conv1(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ st, int C, int c,
                                       const float * __restrict__ d, float scale);
// a post conv folded into the depth mix (decode): the last state is out = res + conv(x) (k_conv's arithmetic, state
// shifted), computed by the blocks of that state and written before its dot products. x null: none.
// dn set: x is first written as the expert sum of k_moe_sum (one token: x[i] = sum over slots z, in order, of
// (mw[z] * sc[ids[z]]) * dn[z][i]) by the same thread, then the conv reads it.
struct ConvP { const float * x; const float * w; float * st; const float * res; float scale;
               const float * dn; const int * ids; const float * mw; const float * sc; int K; };
template<int Q = 0>
__global__ void k_ares_dot(Ptrs st, const float * __restrict__ q, int nquery, int n, float * __restrict__ part, ConvP cv) {
    const int nq = Q ? Q : nquery;
    constexpr int parts = Q ? Q + 1 : 5;
    __shared__ float sh[parts][4];
    const int s = blockIdx.x, ch = blockIdx.y, CH = gridDim.y, t = blockIdx.z, i = ch * 256 + threadIdx.x;
    float a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (i < n) {
        float v;
        if (cv.x && s == (int) gridDim.x - 1) {
            if (cv.dn) {
                float m = 0.0f;
                for (int z = 0; z < cv.K; ++z) m += (cv.mw[z] * (cv.sc ? cv.sc[cv.ids[z]] : 1.0f)) * cv.dn[(int64_t) z * n + i];
                const_cast<float *>(cv.x)[i] = m;
                __threadfence_block();
            }
            const float y = conv1(cv.x, cv.w, cv.st, n, i, nullptr, cv.scale);
            v = cv.res ? cv.res[i] + y : y;
            const_cast<float *>(st.p[s])[i] = v;
        } else
            v = st.p[s][(int64_t) t * n + i];
        a[0] = v * v;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (j < nq) a[1 + j] = q[(int64_t) j * n + i] * v;
    }
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63;
#pragma unroll
    for (int j = 0; j < parts; ++j) { a[j] = wave_sum(a[j]); if (l == 0) sh[j][w] = a[j]; }
    __syncthreads();
    if (threadIdx.x <= nq) {
        const int j = threadIdx.x;
        part[(((int64_t) t * gridDim.x + s) * CH + ch) * 5 + j] = sh[j][0] + sh[j][1] + sh[j][2] + sh[j][3];
    }
}

// One wave writes 64 columns of a single-query decode. All S x 9 chunk pairs fit
// in one wave. Lanes 0..S-1 reduce their state's chunks in the reference order,
// then broadcast the normalized weights to the lanes holding the state values.
template<int S>
__global__ void k_mix_wave(Ptrs st, const float * __restrict__ part, float * __restrict__ out) {
    static_assert(S * 9 <= 64, "one lane per chunk");
    const int t = blockIdx.y, l = threadIdx.x, i = t * 2304 + blockIdx.x * 64 + l;
    float state[S];
#pragma unroll
    for (int j = 0; j < S; ++j) state[j] = st.p[j][i];
    const int a = (t * S * 9 + (l < S * 9 ? l : 0)) * 5;
    const float v = part[a], d = part[a + 1];
    const int first = (l < S ? l : 0) * 9;
    float ss = 0.0f, dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        ss += __shfl(v, first + j, 64);
        dot += __shfl(d, first + j, 64);
    }
    const float sc = rsqrtf(ss / 2304 + 1e-6f);
    float p = dot * sc * rsqrtf(2304.f);
    // Match the rounding at k_ares_out's LDS store. Otherwise HIP can contract
    // the last multiply with the max subtraction below, changing decode logits.
    asm("" : "+v"(p));
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < S; ++j) m = fmaxf(m, __shfl(p, j, 64));
    const float ex = expf(p - m);
    float z = 0.0f;
#pragma unroll
    for (int j = 0; j < S; ++j) z += __shfl(ex, j, 64);
    const float wt = ex / z * sc;
    float r = 0.0f;
#pragma unroll
    for (int j = 0; j < S; ++j) r += __shfl(wt, j, 64) * state[j];
    out[i] = r;
}

// pass 2, blocks over (n, token): each block sums the chunks (rms scale, logits q_j . norm(s) / sqrt(n)), redoes the
// softmax over the states (S <= 16), then the weighted sums; out [nq][T][n]
// (the chunk partials go through LDS, loaded by all threads at once, and each thread's state values are loaded before
// the barrier; the same sums in the same order)
// A 2304-wide decode uses nine chunks. Specialize the small reductions
// without changing the order of the softmax or weighted sum.
template<int Fixed = 0>
__global__ void k_ares_out(Ptrs st, int states, int chunks, const float * __restrict__ part, int nq, int n, float eps, float * __restrict__ out) {
    const int S = Fixed ? Fixed : states, CH = Fixed ? 9 : chunks;
    constexpr int limit = Fixed ? Fixed : MAXS;
    __shared__ float wt[4][limit], lg[4][limit], scs[limit], pv[Fixed ? Fixed * 9 * 5 : MAXS * 16 * 5];
    const int t = threadIdx.x, tok = blockIdx.y, T = gridDim.y, i = blockIdx.x * 256 + t;
    part += (int64_t) tok * S * CH * 5;
    for (int k = t; k < S * CH * 5; k += 256) pv[k] = part[k];
    float v[limit];
#pragma unroll
    for (int s = 0; s < limit; ++s) v[s] = s < S && i < n ? st.p[s][(int64_t) tok * n + i] : 0.0f;
    __syncthreads();
    if (t < S) {
        float a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = 0; ch < CH; ++ch)
#pragma unroll
            for (int j = 0; j < 5; ++j) if (j <= nq) a[j] += pv[(t * CH + ch) * 5 + j];
        const float sc = rsqrtf(a[0] / n + eps);
        scs[t] = sc;
        for (int j = 0; j < nq; ++j) lg[j][t] = a[1 + j] * sc * rsqrtf((float) n);
    }
    __syncthreads();
    if (t < nq) {
        const int j = t;
        float m = -INFINITY;
        for (int s = 0; s < S; ++s) m = fmaxf(m, lg[j][s]);
        float z = 0.0f;
        for (int s = 0; s < S; ++s) { const float e = expf(lg[j][s] - m); wt[j][s] = e; z += e; }
        for (int s = 0; s < S; ++s) wt[j][s] = wt[j][s] / z * scs[s];
    }
    __syncthreads();
    if (i >= n) return;
    const int64_t o = (int64_t) tok * n + i;
    for (int j = 0; j < nq; ++j) {
        float a = 0.0f;
#pragma unroll
        for (int s = 0; s < limit; ++s) if (s < S) a += wt[j][s] * v[s];
        out[(int64_t) j * T * n + o] = a;
    }
}

// the loop controls (up to 4 at once, c = blockIdx.y; token blockIdx.z, inputs [T][n]): g = down . [rms(x); rms(m)]
// (weightless, eps), then out = (1 - tanh(forget . g)) x + tanh(gain . g) m
struct Ctl { const float * x[4]; const float * m[4]; const float * down[4]; const float * gain[4]; const float * fgt[4]; float * out[4]; };

// pass 1, a block a (rank row, control, token): each block redoes the two norms (n floats each, from cache)
__global__ void k_ctl_down(Ctl t, int n, int R, float eps, float * __restrict__ cg) {
    __shared__ float sh[4][4];
    const int r = blockIdx.x, c = blockIdx.y, tok = blockIdx.z;
    const float * x = t.x[c] + (int64_t) tok * n, * m = t.m[c] + (int64_t) tok * n, * w = t.down[c] + (int64_t) r * 2 * n;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i0 = threadIdx.x; i0 < n; i0 += 9 * 256) {   // the loads of 9 strides first, the adds in order
        float xv[9], mv[9], w0[9], w1[9];
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            const int i = i0 + u * 256;
            if (i < n) { xv[u] = x[i]; mv[u] = m[i]; w0[u] = w[i]; w1[u] = w[n + i]; }
        }
#pragma unroll
        for (int u = 0; u < 9; ++u)
            if (i0 + u * 256 < n) { a[0] += xv[u] * xv[u]; a[1] += mv[u] * mv[u]; a[2] += w0[u] * xv[u]; a[3] += w1[u] * mv[u]; }
    }
    const int wv = threadIdx.x >> 6, l = threadIdx.x & 63;
#pragma unroll
    for (int j = 0; j < 4; ++j) { a[j] = wave_sum(a[j]); if (l == 0) sh[j][wv] = a[j]; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float s[4];
        for (int j = 0; j < 4; ++j) s[j] = sh[j][0] + sh[j][1] + sh[j][2] + sh[j][3];
        cg[((int64_t) tok * 4 + c) * R + r] = s[2] * rsqrtf(s[0] / n + eps) + s[3] * rsqrtf(s[1] / n + eps);
    }
}

// prefill k_ctl_down for R == 64, a block a (control blockIdx.x, 16 tokens from blockIdx.y 16): the 16 tokens' x / m and
// the 64 rank rows' down weights (both halves) through LDS 32 columns at a time; a thread a token and 4 rank rows (j, j +
// 16, ..), its token's norms summed by the 16 lanes of the token (column j, j + 16 of each step) and combined by shuffles.
// k_ctl_down4 re-read every token's x and m once a rank row and redid both norms 64 times.
__global__ void __launch_bounds__(256) k_ctl_down_g(Ctl t, int n, float eps, float * __restrict__ cg, int T) {
    constexpr int R = 64, NC = 32;
    __shared__ float xs[16][NC + 1], ms[16][NC + 1], w0[R][NC + 1], w1[R][NC + 1];
    const int c = blockIdx.x, t0 = blockIdx.y * 16, tid = threadIdx.x, tk = tid >> 4, j = tid & 15;
    const float * W = t.down[c];
    float a0[4] = {}, a1[4] = {}, nx = 0.0f, nm = 0.0f;
    for (int i0 = 0; i0 < n; i0 += NC) {
        for (int e = tid; e < 16 * NC; e += 256) {
            const int r = e / NC, i = e % NC, tt = t0 + r;
            const bool ok = tt < T && i0 + i < n;
            xs[r][i] = ok ? t.x[c][(int64_t) tt * n + i0 + i] : 0.0f;
            ms[r][i] = ok ? t.m[c][(int64_t) tt * n + i0 + i] : 0.0f;
        }
        for (int e = tid; e < R * NC; e += 256) {
            const int r = e / NC, i = e % NC;
            const bool ok = i0 + i < n;
            w0[r][i] = ok ? W[(int64_t) r * 2 * n + i0 + i] : 0.0f;
            w1[r][i] = ok ? W[(int64_t) r * 2 * n + n + i0 + i] : 0.0f;
        }
        __syncthreads();
        nx += xs[tk][j] * xs[tk][j] + xs[tk][j + 16] * xs[tk][j + 16];
        nm += ms[tk][j] * ms[tk][j] + ms[tk][j + 16] * ms[tk][j + 16];
#pragma unroll 8
        for (int i = 0; i < NC; ++i) {
            const float xv = xs[tk][i], mv = ms[tk][i];
#pragma unroll
            for (int u = 0; u < 4; ++u) { a0[u] = fmaf(w0[j + 16 * u][i], xv, a0[u]); a1[u] = fmaf(w1[j + 16 * u][i], mv, a1[u]); }
        }
        __syncthreads();
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) { nx += __shfl_xor(nx, o, 64); nm += __shfl_xor(nm, o, 64); }
    const int tt = t0 + tk;
    if (tt >= T) return;
    const float sx = rsqrtf(nx / n + eps), sm = rsqrtf(nm / n + eps);
#pragma unroll
    for (int u = 0; u < 4; ++u) cg[((int64_t) tt * 4 + c) * R + j + 16 * u] = a0[u] * sx + a1[u] * sm;
}

// k_ctl_down_g in smaller blocks for short chunks (the same sums: a token's norm by its 16 lanes, each rank row's FMA
// chain in column order): a block a (control, 16 tokens, 16 rank rows j + 16 blockIdx.z). A 32-token chunk is 8 blocks
// of k_ctl_down_g and 32 here, each loading a quarter of the down rows. Checked bit for bit against k_ctl_down_g.
__global__ void __launch_bounds__(256) k_ctl_down_gs(Ctl t, int n, float eps, float * __restrict__ cg, int T) {
    constexpr int R = 64, NC = 32, RQ = 16, TK = 16;
    __shared__ float xs[TK][NC + 1], ms[TK][NC + 1], w0[RQ][NC + 1], w1[RQ][NC + 1];
    const int c = blockIdx.x, t0 = blockIdx.y * TK, u = blockIdx.z, tid = threadIdx.x, tk = tid >> 4, j = tid & 15;
    const float * W = t.down[c];
    float a0 = 0.0f, a1 = 0.0f, nx = 0.0f, nm = 0.0f;
    for (int i0 = 0; i0 < n; i0 += NC) {
        for (int e = tid; e < TK * NC; e += 16 * TK) {
            const int r = e / NC, i = e % NC, tt = t0 + r;
            const bool ok = tt < T && i0 + i < n;
            xs[r][i] = ok ? t.x[c][(int64_t) tt * n + i0 + i] : 0.0f;
            ms[r][i] = ok ? t.m[c][(int64_t) tt * n + i0 + i] : 0.0f;
        }
        for (int e = tid; e < RQ * NC; e += 16 * TK) {
            const int r = e / NC, i = e % NC;
            const bool ok = i0 + i < n;
            w0[r][i] = ok ? W[(int64_t) (r + 16 * u) * 2 * n + i0 + i] : 0.0f;
            w1[r][i] = ok ? W[(int64_t) (r + 16 * u) * 2 * n + n + i0 + i] : 0.0f;
        }
        __syncthreads();
        nx += xs[tk][j] * xs[tk][j] + xs[tk][j + 16] * xs[tk][j + 16];
        nm += ms[tk][j] * ms[tk][j] + ms[tk][j + 16] * ms[tk][j + 16];
#pragma unroll 8
        for (int i = 0; i < NC; ++i) { a0 = fmaf(w0[j][i], xs[tk][i], a0); a1 = fmaf(w1[j][i], ms[tk][i], a1); }
        __syncthreads();
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) { nx += __shfl_xor(nx, o, 64); nm += __shfl_xor(nm, o, 64); }
    const int tt = t0 + tk;
    if (tt >= T) return;
    const float sx = rsqrtf(nx / n + eps), sm = rsqrtf(nm / n + eps);
    cg[((int64_t) tt * 4 + c) * R + j + 16 * u] = fmaf(a0, sx, a1 * sm);   // k_ctl_down_g's a0 * sx + a1 * sm as the compiler contracts it (checked bit for bit)
}

// prefill: k_ctl_down for up to 4 tokens a block (blockIdx.z = token group), the weight row read once for them
__global__ void k_ctl_down4(Ctl t, int n, int R, float eps, float * __restrict__ cg, int T) {
    __shared__ float sh[4][4][4];
    const int r = blockIdx.x, c = blockIdx.y, t0 = blockIdx.z * 4, nt = min(4, T - t0);
    const float * w = t.down[c] + (int64_t) r * 2 * n;
    float a[4][4] = {};
    for (int i = threadIdx.x; i < n; i += 256) {
        const float w0 = w[i], w1 = w[n + i];
#pragma unroll
        for (int k = 0; k < 4; ++k) if (k < nt) {
            const int64_t o = (int64_t) (t0 + k) * n + i;
            const float xv = t.x[c][o], mv = t.m[c][o];
            a[k][0] += xv * xv; a[k][1] += mv * mv; a[k][2] += w0 * xv; a[k][3] += w1 * mv;
        }
    }
    const int wv = threadIdx.x >> 6, l = threadIdx.x & 63;
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 4; ++j) { a[k][j] = wave_sum(a[k][j]); if (l == 0) sh[k][j][wv] = a[k][j]; }
    __syncthreads();
    if (threadIdx.x < nt) {
        const int k = threadIdx.x;
        float s[4];
        for (int j = 0; j < 4; ++j) s[j] = sh[k][j][0] + sh[k][j][1] + sh[k][j][2] + sh[k][j][3];
        cg[((int64_t) (t0 + k) * 4 + c) * R + r] = s[2] * rsqrtf(s[0] / n + eps) + s[3] * rsqrtf(s[1] / n + eps);
    }
}

// prefill: k_ctl_out<true> for up to 8 tokens a thread (blockIdx.z = token group), the gain / forget rows read once
__global__ void k_ctl_out8(Ctl t, int n, int R, const float * __restrict__ cg, int T) {
    __shared__ float g[8][128];
    const int c = blockIdx.y, t0 = blockIdx.z * 8, nt = min(8, T - t0);
    for (int j = threadIdx.x; j < 8 * R; j += 256) { const int k = j / R, r = j % R; g[k][r] = k < nt ? cg[((int64_t) (t0 + k) * 4 + c) * R + r] : 0.0f; }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float4 * g4 = (const float4 *) (t.gain[c] + (int64_t) i * R), * f4 = (const float4 *) (t.fgt[c] + (int64_t) i * R);
    float a[8] = {}, f[8] = {};
    for (int r = 0; r < R / 4; ++r) {
        const float4 u = g4[r], v = f4[r];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            a[k] += u.x * g[k][4 * r]; a[k] += u.y * g[k][4 * r + 1]; a[k] += u.z * g[k][4 * r + 2]; a[k] += u.w * g[k][4 * r + 3];
            f[k] += v.x * g[k][4 * r]; f[k] += v.y * g[k][4 * r + 1]; f[k] += v.z * g[k][4 * r + 2]; f[k] += v.w * g[k][4 * r + 3];
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) if (k < nt) {
        const int64_t o = (int64_t) (t0 + k) * n + i;
        const float x = t.x[c][o];
        t.out[c][o] = x - tanhf(f[k]) * x + tanhf(a[k]) * t.m[c][o];
    }
}

// decode pass 2 for R == 64: 16 outputs a 64-thread block (4x the blocks of k_ctl_out), their gain / forget rows (16 x 64
// floats each, contiguous) staged through LDS with float4 loads, then each row summed by one thread in r order as
// k_ctl_out does (bit-identical)
__global__ void __launch_bounds__(64) k_ctl_out16(Ctl t, int n, const float * __restrict__ cg) {
    constexpr int R = 64;
    __shared__ float g[R], gs[16][R + 1], fs[16][R + 1];
    const int c = blockIdx.y, tok = blockIdx.z, i0 = blockIdx.x * 16, tid = threadIdx.x;
    g[tid] = cg[((int64_t) tok * 4 + c) * R + tid];
    const float4 * gw = (const float4 *) (t.gain[c] + (int64_t) i0 * R), * fw = (const float4 *) (t.fgt[c] + (int64_t) i0 * R);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int k = tid + u * 64, row = k >> 4, r4 = k & 15;
        const float4 a = gw[k], b = fw[k];
        gs[row][4 * r4] = a.x; gs[row][4 * r4 + 1] = a.y; gs[row][4 * r4 + 2] = a.z; gs[row][4 * r4 + 3] = a.w;
        fs[row][4 * r4] = b.x; fs[row][4 * r4 + 1] = b.y; fs[row][4 * r4 + 2] = b.z; fs[row][4 * r4 + 3] = b.w;
    }
    __syncthreads();
    if (tid < 16) {
        float a = 0.0f, f = 0.0f;
#pragma unroll 16
        for (int r = 0; r < R; ++r) { a += gs[tid][r] * g[r]; f += fs[tid][r] * g[r]; }
        const int64_t o = (int64_t) tok * n + i0 + tid;
        const float x = t.x[c][o];
        t.out[c][o] = x - tanhf(f) * x + tanhf(a) * t.m[c][o];
    }
}

// pass 2, threads over n: gain / forget rows [n][R] (R <= 128)
template <bool V4>
__global__ void k_ctl_out(Ctl t, int n, int R, const float * __restrict__ cg) {
    __shared__ float g[128];
    const int c = blockIdx.y, tok = blockIdx.z;
    for (int r = threadIdx.x; r < R; r += 256) g[r] = cg[((int64_t) tok * 4 + c) * R + r];
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float * gw = t.gain[c] + (int64_t) i * R, * fw = t.fgt[c] + (int64_t) i * R;
    float a = 0.0f, f = 0.0f;
    if (V4) {   // R % 4 == 0 and 16-byte aligned rows: the same order, a quarter of the loads
        const float4 * g4 = (const float4 *) gw, * f4 = (const float4 *) fw;
        for (int r = 0; r < R / 4; ++r) {
            const float4 u = g4[r], v = f4[r];
            a += u.x * g[4 * r]; a += u.y * g[4 * r + 1]; a += u.z * g[4 * r + 2]; a += u.w * g[4 * r + 3];
            f += v.x * g[4 * r]; f += v.y * g[4 * r + 1]; f += v.z * g[4 * r + 2]; f += v.w * g[4 * r + 3];
        }
    } else {
        for (int r = 0; r < R; ++r) { a += gw[r] * g[r]; f += fw[r] * g[r]; }
    }
    const int64_t o = (int64_t) tok * n + i;
    const float x = t.x[c][o];
    t.out[c][o] = x - tanhf(f) * x + tanhf(a) * t.m[c][o];
}

// y[t][r] = sum_k W[r][k] x[t][k], fp32, a wave a row (token blockIdx.y)
__global__ void k_mv_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 6), l = threadIdx.x & 63;
    if (r >= N) return;
    x += (int64_t) blockIdx.y * K; y += (int64_t) blockIdx.y * N;
    const float * w = W + (int64_t) r * K;
    float a = 0.0f;
    for (int k = l; k < K; k += 64) a += w[k] * x[k];
    a = wave_sum(a);
    if (l == 0) y[r] = a;
}

// the same, a block a row (long rows: the router, the control down projections)
// One weight row for all active router columns. Keep strided_dot's nine products
// and the four wave sums in their single-column order.
template<int B>
__global__ void k_router_cols(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int N) {
    __shared__ float sh[B][4];
    constexpr int E = 2304;
    const int t = threadIdx.x;
    const float * w = W + blockIdx.x * E;
    float a[B] = {};
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int k = j * 256 + t;
#pragma unroll
        for (int b = 0; b < B; ++b) a[b] += w[k] * x[b * E + k];
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float v = wave_sum(a[b]);
        if ((t & 63) == 0) sh[b][t >> 6] = v;
    }
    __syncthreads();
    if (t < B) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) s += sh[t][j];
        y[t * N + blockIdx.x] = s;
    }
}

__global__ void k_mv_f32_blk(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    __shared__ float sh[4];
    x += (int64_t) blockIdx.y * K; y += (int64_t) blockIdx.y * N;
    const float * w = W + (int64_t) blockIdx.x * K;
    float a = strided_dot(K, w, x);
    a = block_sum<256>(a, sh);
    if (threadIdx.x == 0) y[blockIdx.x] = a;
}

// decode: up to 4 fp32 matvecs (same K, own weights / input / output) in one launch, a block a row as in
// k_mv_f32_blk (the same per-row sum: bit-identical); job i owns rows [n0[i], n0[i + 1])
struct MvJobs { const float * W[4]; const float * x[4]; float * y[4]; int n0[5]; int nj; };
__global__ void k_mv_f32_multi(MvJobs J, int K) {
    __shared__ float sh[4];
    int i = 0;
    while (i + 1 < J.nj && (int) blockIdx.x >= J.n0[i + 1]) ++i;
    const int r = blockIdx.x - J.n0[i];
    const float * w = J.W[i] + (int64_t) r * K, * x = J.x[i];
    float a = strided_dot(K, w, x);
    a = block_sum<256>(a, sh);
    if (threadIdx.x == 0) J.y[i][r] = a;
}

// prefill fp32 projections as a GEMM: y[t][n] = sum_k W[n][k] x[t][k] (W [N][K], x [T][K], y [T][N]); a block a tile of
// 64 tokens x 64 rows, K in steps of 32 through LDS (both operands k-major), a thread 4 tokens x 4 rows; each sum in k
// order (one FMA chain). k_mv_f32_blk8 read each weight row once a group of 8 tokens: here once a group of 64.
__global__ void __launch_bounds__(256) k_gemm_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                  int K, int N, int T) {
    __shared__ float4 xs[32][16 + 1], ws[32][16 + 1];   // [k][4 tokens / 4 rows]
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 64, tid = threadIdx.x, tr = tid >> 4, tc = tid & 15;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    float * xsf = (float *) xs, * wsf = (float *) ws;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int i = tid; i < 64 * 32; i += 256) {   // row r (token / weight row), column k: 32 consecutive k a row
            const int r = i >> 5, k = i & 31, kk = k0 + k;
            const int o = k * 68 + (r >> 2) * 4 + (r & 3);   // [k][r / 4] float4 (17 a k row), lane r & 3
            xsf[o] = t0 + r < T && kk < K ? x[(int64_t) (t0 + r) * K + kk] : 0.0f;
            wsf[o] = n0 + r < N && kk < K ? W[(int64_t) (n0 + r) * K + kk] : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            const float4 a = xs[k][tr], b = ws[k][tc];
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tt = t0 + tr * 4 + i;
        if (tt >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (n0 + tc * 4 + j < N) y[(int64_t) tt * N + n0 + tc * 4 + j] = acc[i][j];
    }
}

// k_gemm_f32 with a tile of 16 S tokens x 16 S rows, a thread S tokens x S rows (S 1 or 2; 4 is k_gemm_f32): the same
// FMA chain in k order for each sum, so the same bits. A short chunk fills too few 64 x 64 tiles to use the card
// (32 tokens x 384 rows: 6 blocks); smaller tiles give 4 or 16 times the blocks, each shorter.
template <int S>
__global__ void __launch_bounds__(256) k_gemm_f32s(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                   int K, int N, int T) {
    constexpr int D = 16 * S, P = D + 1;
    __shared__ float xs[32 * P], ws[32 * P];   // [k][token / row]
    const int n0 = blockIdx.x * D, t0 = blockIdx.y * D, tid = threadIdx.x, tr = tid >> 4, tc = tid & 15;
    float acc[S][S];
#pragma unroll
    for (int i = 0; i < S; ++i)
#pragma unroll
        for (int j = 0; j < S; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int i = tid; i < D * 32; i += 256) {
            const int r = i >> 5, k = i & 31, kk = k0 + k;
            xs[k * P + r] = t0 + r < T && kk < K ? x[(int64_t) (t0 + r) * K + kk] : 0.0f;
            ws[k * P + r] = n0 + r < N && kk < K ? W[(int64_t) (n0 + r) * K + kk] : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
#pragma unroll
            for (int i = 0; i < S; ++i)
#pragma unroll
                for (int j = 0; j < S; ++j) acc[i][j] = fmaf(xs[k * P + tr * S + i], ws[k * P + tc * S + j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < S; ++i) {
        const int tt = t0 + tr * S + i;
        if (tt >= T) continue;
#pragma unroll
        for (int j = 0; j < S; ++j) if (n0 + tc * S + j < N) y[(int64_t) tt * N + n0 + tc * S + j] = acc[i][j];
    }
}

// prefill: k_mv_f32_blk for up to 8 tokens a block (blockIdx.y = token group) and RB rows (blockIdx.x * RB ..): the
// weight rows read once for the 8 tokens, the tokens' activations once for the RB rows; each (row, token) sum in
// k_mv_f32_blk's order (the same thread strides, wave sums, then the 4 waves): bit-identical for every RB
template <int RB>
__global__ void k_mv_f32_blk8(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N, int T) {
    __shared__ float sh[RB][8][4];
    const int t0 = blockIdx.y * 8, nt = min(8, T - t0), r0 = blockIdx.x * RB;
    x += (int64_t) t0 * K; y += (int64_t) t0 * N;
    const float * w = W + (int64_t) r0 * K;
    float a[RB][8];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) a[r][t] = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        float wk[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) wk[r] = r0 + r < N ? w[(int64_t) r * K + k] : 0.0f;
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < nt) {
                const float xv = x[(int64_t) t * K + k];
#pragma unroll
                for (int r = 0; r < RB; ++r) a[r][t] += wk[r] * xv;
            }
    }
    const int wv = threadIdx.x >> 6, l = threadIdx.x & 63;
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) { a[r][t] = wave_sum(a[r][t]); if (l == 0) sh[r][t][wv] = a[r][t]; }
    __syncthreads();
    if (threadIdx.x < RB * 8) {
        const int r = threadIdx.x / 8, t = threadIdx.x % 8;
        if (t < nt && r0 + r < N) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) s += sh[r][t][i];
            y[(int64_t) t * N + r0 + r] = s;
        }
    }
}

// the short conv, one token: taps [C][4] (tap 3 the current token), state [3][C] the last 3 inputs (oldest first);
// dyn [heads][4] by lag (lag 0 current) shared by a head's channels; state shifts.
__device__ __forceinline__ float conv1(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ st, int C, int c,
                                       const float * __restrict__ d, float scale) {
    const float x0 = st[c], x1 = st[C + c], x2 = st[2 * C + c], x3 = x[c];
    float y = w[c * 4 + 0] * x0 + w[c * 4 + 1] * x1 + w[c * 4 + 2] * x2 + w[c * 4 + 3] * x3;
    if (d) y += d[0] * x3 + d[1] * x2 + d[2] * x1 + d[3] * x0;
    st[c] = x1; st[C + c] = x2; st[2 * C + c] = x3;
    return scale * (x3 + y);
}

// out = res + scale (x + conv + dyn) (res optional: the residual add fused); x / out / res [T][C], the T tokens in
// order (each step is the one-token conv); dyn [T][heads][4]
// bs (decode_batch): column t = blockIdx.y alone, on its slot's state (st + kv cst)
__global__ void k_conv(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ st, int C,
                       const float * __restrict__ dyn, int heads, float scale, float * __restrict__ out, const float * __restrict__ res, int T,
                       const DStepSlot * __restrict__ bs = nullptr, int64_t cst = 0) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    int t0 = 0;
    if (bs) { t0 = blockIdx.y; T = t0 + 1; st += bs[t0].kv * cst; }
    for (int t = t0; t < T; ++t) {
        const int64_t o = (int64_t) t * C;
        const float y = conv1(x + o, w, st, C, c, dyn ? dyn + (int64_t) t * heads * 4 + (c / (C / heads)) * 4 : nullptr, scale);
        out[o + c] = res ? res[o + c] + y : y;
    }
}

// prefill: the conv of token t read-only (the inputs before the chunk from the state, oldest first), the one-token
// arithmetic of conv1; the states shift afterwards (k_conv_shift)
__device__ __forceinline__ float conv1r(const float * __restrict__ x, int t, const float * __restrict__ w, const float * __restrict__ st, int C, int c,
                                        const float * __restrict__ d, float scale) {
    const float x0 = t >= 3 ? x[(int64_t) (t - 3) * C + c] : st[t * C + c];
    const float x1 = t >= 2 ? x[(int64_t) (t - 2) * C + c] : st[(t + 1) * C + c];
    const float x2 = t >= 1 ? x[(int64_t) (t - 1) * C + c] : st[(t + 2) * C + c];
    const float x3 = x[(int64_t) t * C + c];
    float y = w[c * 4 + 0] * x0 + w[c * 4 + 1] * x1 + w[c * 4 + 2] * x2 + w[c * 4 + 3] * x3;
    if (d) y += d[0] * x3 + d[1] * x2 + d[2] * x1 + d[3] * x0;
    return scale * (x3 + y);
}

// prefill: out[t] = res[t] + conv (token t = blockIdx.y), all tokens at once
__global__ void k_conv_n(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ st, int C,
                         float scale, float * __restrict__ out, const float * __restrict__ res) {
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    const float y = conv1r(x, t, w, st, C, c, nullptr, scale);
    const int64_t o = (int64_t) t * C + c;
    out[o] = res ? res[o] + y : y;
}

// the state after T inputs: the last 3 of [state, x]
__global__ void k_conv_shift(const float * __restrict__ x, int T, float * __restrict__ st, int C) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    for (int j = 0; j < 3; ++j) {   // ascending: st[T + j] (T + j < 3) is read before it is overwritten
        const int k = T + j;
        st[j * C + c] = k < 3 ? st[k * C + c] : x[(int64_t) (k - 3) * C + c];
    }
}

// 128 floats a block (2 waves): the sum of squares
__device__ __forceinline__ float sum128(float v, float * sh) {
    v = wave_sum(v);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = v;
    __syncthreads();
    return sh[0] + sh[1];
}

// q8_0 KV cache (G9_INK_KV=q8_0 / InkOptions::kv_q8): a K or V buffer holds int8 [n_head_kv][kv_rows][128] (element i
// where the f16 cache has its half i), then f16 scales [n_head_kv][kv_rows][4], one a 32-dim block (scale i >> 5):
// d = amax / 127, q = round(x / d) (ggml's q8_0 math, as Qwen's --kv q8_0). n: the int8 count, n_head_kv kv_rows 128.
// Called by the 32 lanes of the block together (the D = 128 threads of a writer: a wave half a block).
__device__ __forceinline__ void kv_put_q8(__half * c, int64_t i, float x, int64_t n) {
    float am = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
    const float d = am / 127.0f;
    int8_t * qc = (int8_t *) c;
    qc[i] = (int8_t) (am == 0.0f ? 0 : (int) roundf(x / d));
    if ((i & 31) == 0) ((__half *) (qc + n))[i >> 5] = __float2half(d);
}

// K and V of T tokens, a block a (kv head, K or V), D = 128 threads, the tokens in order: conv (+ dynamic taps), then
// K clip x thr / max(|x|, thr) or V rms norm, stored f16 into the cache row of position pos0 + t (ring: mod ring)
// (Q8: quantized q8_0, kv_put_q8; kc / vc are then the int8 + scale buffers)
template <bool Q8>
__global__ void __launch_bounds__(128) k_kv(const float * __restrict__ kp, const float * __restrict__ vp, const float * __restrict__ wk,
        const float * __restrict__ wv, float * __restrict__ sk, float * __restrict__ sv, int HK, const float * __restrict__ dk,
        const float * __restrict__ dv, float scale, float thr, float eps, __half * __restrict__ kc, __half * __restrict__ vc, int pos0, int ring, int R, int T,
        const int * __restrict__ dpos, const DStepSlot * __restrict__ bs = nullptr, int64_t cst = 0, int64_t kvs = 0) {
    __shared__ float sh[2];
    if (dpos) pos0 = *dpos;
    int t0 = 0;
    if (bs) {   // decode_batch: column blockIdx.y alone, its slot's conv state and cache, its position
        t0 = blockIdx.y; T = t0 + 1;
        const int sl = bs[t0].kv;
        sk += sl * cst; sv += sl * cst; kc += sl * kvs; vc += sl * kvs; pos0 = bs[t0].pos - t0;
    }
    const bool isv = blockIdx.x >= HK;
    const int hk = isv ? blockIdx.x - HK : blockIdx.x, C = HK * 128, c = hk * 128 + threadIdx.x;
    const float * dyn = isv ? dv : dk;
    for (int t = t0; t < T; ++t) {
        const float y = conv1((isv ? vp : kp) + (int64_t) t * C, isv ? wv : wk, isv ? sv : sk, C, c,
                              dyn ? dyn + (int64_t) t * HK * 4 + hk * 4 : nullptr, scale);
        const float ss = sum128(y * y, sh);
        const int p = pos0 + t;
        const int64_t row = ((int64_t) (c / 128) * R + (ring ? p % ring : p)) * 128 + c % 128;   // head-major
        if constexpr (Q8) kv_put_q8(isv ? vc : kc, row, isv ? y * rsqrtf(ss / 128 + eps) : y * (thr / fmaxf(sqrtf(ss), thr)), (int64_t) R * C);
        else if (isv) vc[row] = __float2half(y * rsqrtf(ss / 128 + eps));
        else kc[row] = __float2half(y * (thr / fmaxf(sqrtf(ss), thr)));
        __syncthreads();   // sh is reused by the next token
    }
}

// prefill: k_kv with the tokens in parallel (blockIdx.y), the convs read-only (k_conv_shift afterwards)
template <bool Q8>
__global__ void __launch_bounds__(128) k_kv_n(const float * __restrict__ kp, const float * __restrict__ vp, const float * __restrict__ wk,
        const float * __restrict__ wv, const float * __restrict__ sk, const float * __restrict__ sv, int HK, const float * __restrict__ dk,
        const float * __restrict__ dv, float scale, float thr, float eps, __half * __restrict__ kc, __half * __restrict__ vc, int pos0, int ring, int R) {
    __shared__ float sh[2];
    const bool isv = blockIdx.x >= HK;
    const int hk = isv ? blockIdx.x - HK : blockIdx.x, C = HK * 128, c = hk * 128 + threadIdx.x, t = blockIdx.y;
    const float * dyn = isv ? dv : dk;
    const float y = conv1r(isv ? vp : kp, t, isv ? wv : wk, isv ? sv : sk, C, c, dyn ? dyn + (int64_t) t * HK * 4 + hk * 4 : nullptr, scale);
    const float ss = sum128(y * y, sh);
    const int p = pos0 + t;
    const int64_t row = ((int64_t) (c / 128) * R + (ring ? p % ring : p)) * 128 + c % 128;   // head-major
    if constexpr (Q8) kv_put_q8(isv ? vc : kc, row, isv ? y * rsqrtf(ss / 128 + eps) : y * (thr / fmaxf(sqrtf(ss), thr)), (int64_t) R * C);
    else if (isv) vc[row] = __float2half(y * rsqrtf(ss / 128 + eps));
    else kc[row] = __float2half(y * (thr / fmaxf(sqrtf(ss), thr)));
}

// token blockIdx.y at position pos0 + t. blocks < H: q head h (D = 128 threads): x q_clip -> x thr / max(|x|, thr) x tau,
// in place. blocks >= H: r of head h (nr <= 64 values) x rel_clip -> clip (rthr) x tau, then tbl[t][h][d] =
// sum_r bias[d][r] r_r, d < min(ext, pos + 1). tau = taus[pos] (taus null: 1).
__global__ void __launch_bounds__(128) k_qr(float * __restrict__ q, const float * __restrict__ qs, float thr, const float * __restrict__ rr,
        const float * __restrict__ rs, int nr, float rthr, const float * __restrict__ taus, const float * __restrict__ bias, int ext, int pos0,
        float * __restrict__ tbl, int H, const int * __restrict__ dpos, float * __restrict__ rvo = nullptr,
        const DStepSlot * __restrict__ bs = nullptr) {
    __shared__ float sh[2], rv[64];
    if (dpos) pos0 = *dpos;
    const int t = threadIdx.x, tok = blockIdx.y, pos = bs ? bs[tok].pos : pos0 + tok;
    const float tau = taus ? taus[pos] : 1.0f;
    if (blockIdx.x < H) {
        const int64_t i = (int64_t) tok * H * 128 + blockIdx.x * 128 + t;
        const float v = q[i] * qs[blockIdx.x * 128 + t];
        const float ss = sum128(v * v, sh);
        q[i] = v * (thr / fmaxf(sqrtf(ss), thr) * tau);
        return;
    }
    const int h = blockIdx.x - H;
    const float v = t < nr ? rr[(int64_t) tok * H * nr + h * nr + t] * rs[h * nr + t] : 0.0f;
    const float ss = sum128(v * v, sh);
    if (t < nr) rv[t] = v * (rthr / fmaxf(sqrtf(ss), rthr) * tau);
    if (rvo) {   // prefill: the table by k_rtbl
        if (t < nr) rvo[((int64_t) tok * H + h) * nr + t] = rv[t];
        return;
    }
    __syncthreads();
    const int nd = min(ext, pos + 1);
    float * tb = tbl + ((int64_t) tok * H + h) * ext;
    for (int d = t; d < nd; d += 128) {
        float a = 0.0f;
        for (int r = 0; r < nr; ++r) a += bias[(int64_t) d * nr + r] * rv[r];
        tb[d] = a;
    }
}

// prefill: k_qr's table, tbl[t][h][d] = sum_r bias[d][r] rv[t][h][r] for d < min(ext, pos + 1), a block a (head, 8
// tokens), a thread a distance d: its bias row (float4 loads) read once for the 8 tokens; each sum in r order (k_qr's)
__global__ void __launch_bounds__(256) k_rtbl(const float * __restrict__ rv, const float * __restrict__ bias, int nr, int ext, int pos0, int T,
                                              int H, float * __restrict__ tbl) {
    __shared__ float r8[8][64];
    const int h = blockIdx.x, t0 = blockIdx.y * 8, nt = min(8, T - t0);
    for (int i = threadIdx.x; i < 8 * nr; i += 256) {
        const int k = i / nr, r = i % nr;
        r8[k][r] = k < nt ? rv[((int64_t) (t0 + k) * H + h) * nr + r] : 0.0f;
    }
    __syncthreads();
    const int ndm = min(ext, pos0 + t0 + nt);
    for (int d = threadIdx.x; d < ndm; d += 256) {
        float a[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = 0.0f;
        const float4 * b4 = (const float4 *) (bias + (int64_t) d * nr);
        for (int r4 = 0; r4 < nr / 4; ++r4) {
            const float4 b = b4[r4];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                a[k] += b.x * r8[k][4 * r4]; a[k] += b.y * r8[k][4 * r4 + 1]; a[k] += b.z * r8[k][4 * r4 + 2]; a[k] += b.w * r8[k][4 * r4 + 3];
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k)
            if (k < nt && d < min(ext, pos0 + t0 + k + 1)) tbl[((int64_t) (t0 + k) * H + h) * ext + d] = a[k];
    }
}

// decode: k_kv (blocks < 2 HK) and k_qr (the 2 H blocks after them) in one launch; the bodies are theirs (bit-identical)
template <bool Q8>
__global__ void __launch_bounds__(128) k_kvqr(const float * __restrict__ kp, const float * __restrict__ vp, const float * __restrict__ wk,
        const float * __restrict__ wv, float * __restrict__ sk, float * __restrict__ sv, int HK, const float * __restrict__ dk,
        const float * __restrict__ dv, float scale, float thr, float eps, __half * __restrict__ kc, __half * __restrict__ vc, int pos0, int ring, int R, int T,
        const int * __restrict__ dpos, float * __restrict__ q, const float * __restrict__ qs, const float * __restrict__ rr,
        const float * __restrict__ rs, int nr, float rthr, const float * __restrict__ taus, const float * __restrict__ bias, int ext,
        float * __restrict__ tbl, int H, const DStepSlot * __restrict__ bs = nullptr, int64_t cst = 0, int64_t kvs = 0) {
    if (dpos) pos0 = *dpos;
    if ((int) blockIdx.x < 2 * HK) {
        const int bx = blockIdx.x;
        __shared__ float sh[2];
        int t0 = 0;
        if (bs) {   // decode_batch: column blockIdx.y alone (k_kv's)
            t0 = blockIdx.y; T = t0 + 1;
            const int sl = bs[t0].kv;
            sk += sl * cst; sv += sl * cst; kc += sl * kvs; vc += sl * kvs; pos0 = bs[t0].pos - t0;
        }
        const bool isv = bx >= HK;
        const int hk = isv ? bx - HK : bx, C = HK * 128, c = hk * 128 + threadIdx.x;
        const float * dyn = isv ? dv : dk;
        for (int t = t0; t < T; ++t) {
            const float y = conv1((isv ? vp : kp) + (int64_t) t * C, isv ? wv : wk, isv ? sv : sk, C, c,
                                  dyn ? dyn + (int64_t) t * HK * 4 + hk * 4 : nullptr, scale);
            const float ss = sum128(y * y, sh);
            const int p = pos0 + t;
            const int64_t row = ((int64_t) (c / 128) * R + (ring ? p % ring : p)) * 128 + c % 128;   // head-major
            if constexpr (Q8) kv_put_q8(isv ? vc : kc, row, isv ? y * rsqrtf(ss / 128 + eps) : y * (thr / fmaxf(sqrtf(ss), thr)), (int64_t) R * C);
            else if (isv) vc[row] = __float2half(y * rsqrtf(ss / 128 + eps));
            else kc[row] = __float2half(y * (thr / fmaxf(sqrtf(ss), thr)));
            __syncthreads();   // sh is reused by the next token
        }
    } else {
        const int bx = blockIdx.x - 2 * HK;
        __shared__ float sh[2], rv[64];
        const int t = threadIdx.x, tok = blockIdx.y, pos = bs ? bs[tok].pos : pos0 + tok;
        const float tau = taus ? taus[pos] : 1.0f;
        if (bx < H) {
            const int64_t i = (int64_t) tok * H * 128 + bx * 128 + t;
            const float v = q[i] * qs[bx * 128 + t];
            const float ss = sum128(v * v, sh);
            q[i] = v * (thr / fmaxf(sqrtf(ss), thr) * tau);
            return;
        }
        const int h = bx - H;
        const float v = t < nr ? rr[(int64_t) tok * H * nr + h * nr + t] * rs[h * nr + t] : 0.0f;
        const float ss = sum128(v * v, sh);
        if (t < nr) rv[t] = v * (rthr / fmaxf(sqrtf(ss), rthr) * tau);
        __syncthreads();
        const int nd = min(ext, pos + 1);
        float * tb = tbl + ((int64_t) tok * H + h) * ext;
        for (int d = t; d < nd; d += 128) {
            float a = 0.0f;
            for (int r = 0; r < nr; ++r) a += bias[(int64_t) d * nr + r] * rv[r];
            tb[d] = a;
        }
    }
}

// attention, a block a (q head, token at pos0 + blockIdx.y), D = 128: 4 waves, a wave 16 keys at a time, 4 lanes a key
// (32 dims each); logits q.k scale + tbl[t][h][dist] (dist < ext), keys kp0 .. pos (kp0 = pos - nswa + 1 for SWA, row
// kp % ring, ring 0: kp), a sink logit sink[t][h] (value zero). Each 4-lane group keeps its own online softmax;
// groups, then waves, merge at the end. o = attention * sigmoid(gate).
// Split (decode, gridDim.z = nsp > 1, more than smin keys): block z takes a 64-aligned chunk of the keys, writes its
// (max, sum, acc) to pbuf, and the last block of the head (counter cnt[h], reset by it) merges them with the sink.
// SP false: the unsplit kernel only (SWA layers, prefill), the code of the kernel before the split.
// KQ: the cache. 0 f16 (the code before the q8_0 option). 1, 2: q8_0 (kv_put_q8): a lane's 32 dims are one block, its
// K and V int8 (2 16-byte loads each) and both scales loaded at the top of the step; V dequantized (e x d_v x int8).
// q.k: 1 the int8 K in f32 (x d_k after the 32 FMAs); 2 q quantized q8_0 too (a lane's 32 dims, once a block) and
// q.k = d_q d_k sum sdot4 (llama.cpp's q8_0 attention, and Qwen's KD path, do the same).
template <bool SP, int KQ, bool DecodeQ8 = false>
__global__ void __launch_bounds__(256) k_attn(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int HK, int gqa, int pos0, int nswa, int ring, int R, const float * __restrict__ tbl, int ext, const float * __restrict__ sink,
        float scale, const float * __restrict__ gate, float * __restrict__ o, const int * __restrict__ dpos, Q8B * __restrict__ oq,
        int smin, float * __restrict__ pbuf, unsigned * __restrict__ cnt, const DStepSlot * __restrict__ bs, int64_t kvs, int dlo, int slo) {
    constexpr int D = 128, DL = 32;
    __shared__ float sm[4], sl[4], sa[4][D];
    __shared__ int slast;
    if (dpos) pos0 = *dpos;
    const int h = blockIdx.x, H = gridDim.x, tok = blockIdx.y, hk = h / gqa, w = threadIdx.x >> 6, l = threadIdx.x & 63, g = l >> 2, part = l & 3;
    if (bs) {   // decode_batch: the column's slot; the kernel decode would run at its position (else return)
        const int p1 = bs[tok].pos + 1;
        if (p1 > dlo || (SP ? p1 <= slo : p1 > slo)) return;
        kc += bs[tok].kv * kvs; vc += bs[tok].kv * kvs; pos0 = bs[tok].pos - tok;
        pbuf += (int64_t) tok * H * gridDim.z * (D + 2); cnt += tok * H;
    }
    const int pos = pos0 + tok, kp0 = nswa ? max(0, pos - nswa + 1) : 0;
    q += (int64_t) tok * H * D; gate += (int64_t) tok * H * D; o += (int64_t) tok * H * D;
    tbl += (int64_t) tok * H * ext; sink += (int64_t) tok * H;
    const int nsp = SP ? gridDim.z : 1, zs = SP ? blockIdx.z : 0, nk = pos - kp0 + 1;
    const bool split = SP && nsp > 1 && nk > smin;
    if (!split && zs > 0) return;
    int ks = kp0, ke = pos;
    if (split) { const int ch = ((nk + nsp - 1) / nsp + 63) & ~63; ks = kp0 + zs * ch; ke = min(pos, ks + ch - 1); }
    float qr[DL], acc[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) { qr[i] = q[h * D + part * DL + i]; acc[i] = 0.0f; }
    int qi[KQ == 2 ? DL / 4 : 1];   // KQ 2: this lane's q, q8_0 (amax / 127, round(x / d), as kv_put_q8)
    float qd = 0.0f;
    if constexpr (KQ == 2) {
        float am = 0.0f;
#pragma unroll
        for (int i = 0; i < DL; ++i) am = fmaxf(am, fabsf(qr[i]));
        qd = am / 127.0f;
#pragma unroll
        for (int j = 0; j < DL / 4; ++j) {
            int v = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) v |= ((am == 0.0f ? 0 : (int) roundf(qr[4 * j + e] / qd)) & 0xFF) << (8 * e);
            qi[j] = v;
        }
    }
    // KQ > 0: the int8 rows (element index = the f16 one), the scales after the n = HK R D int8 (scale index row >> 5)
    const int8_t * kq8 = (const int8_t *) kc, * vq8 = (const int8_t *) vc;
    const __half * ksc = (const __half *) (kq8 + (int64_t) HK * R * D), * vsc = (const __half *) (vq8 + (int64_t) HK * R * D);
    float m = -INFINITY, z = 0.0f;
    for (int kp = ks + w * 16 + g; kp <= ke; kp += 64) {
        // Start the short relative-bias read alongside K/V, before the dot product.
        const int dist = pos - kp;
        float bias = 0.0f;
        if constexpr (DecodeQ8) if (dist < ext) bias = tbl[(int64_t) h * ext + dist];
        const int64_t row = ((int64_t) hk * R + (ring ? kp % ring : kp)) * D + part * DL;
        float s = 0.0f;
        uint4 vw[KQ ? 2 : 1];
        float dv = 0.0f;
        if constexpr (KQ == 0) {
            const uint4 * kr = (const uint4 *) (kc + row);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 u = kr[c];
                const __half2 * hh = (const __half2 *) &u;
#pragma unroll
                for (int t = 0; t < 4; ++t) { const float2 f = __half22float2(hh[t]); s += qr[c * 8 + 2 * t] * f.x + qr[c * 8 + 2 * t + 1] * f.y; }
            }
        } else {
            // the step's loads first (K, V, both scales: 68 bytes a lane in flight; f16 issues 64 of K, then V later)
            const uint4 * kr = (const uint4 *) (kq8 + row), * vr = (const uint4 *) (vq8 + row);
            uint4 kw[2];
            kw[0] = kr[0]; kw[1] = kr[1]; vw[0] = vr[0]; vw[1] = vr[1];
            const float dk = __half2float(ksc[row >> 5]);
            dv = __half2float(vsc[row >> 5]);
            if constexpr (KQ == 2) {
                const int * k4 = (const int *) kw;
                int si = 0;
#pragma unroll
                for (int j = 0; j < DL / 4; ++j) si = g9_sdot4(qi[j], k4[j], si, false);
                s = (float) si * (dk * qd);
            } else {
                const int8_t * k8 = (const int8_t *) kw;
#pragma unroll
                for (int i = 0; i < DL; ++i) s += qr[i] * (float) k8[i];
                s *= dk;
            }
        }
        if constexpr (DecodeQ8) {
            // The four lanes of a key always participate together. DPP xor 1 then 2
            // preserves the reduction order without two dependent LDS permutes.
            s += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(s), 0xB1, 15, 15, false));
            s += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(s), 0x4E, 15, 15, false));
            s *= scale;
            asm("" : "+v"(s));   // round before adding bias, as in the reference
            if (dist < ext) s += bias;
        } else {
            s += __shfl_xor(s, 1, 64);
            s += __shfl_xor(s, 2, 64);
            s *= scale;
            if (dist < ext) s += tbl[(int64_t) h * ext + dist];
        }
        const float mn = fmaxf(m, s), cf = expf(m - mn), e = expf(s - mn);
        z = z * cf + e; m = mn;
        if constexpr (KQ == 0) {
            const uint4 * vr = (const uint4 *) (vc + row);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 u = vr[c];
                const __half2 * hh = (const __half2 *) &u;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const float2 f = __half22float2(hh[t]);
                    acc[c * 8 + 2 * t] = acc[c * 8 + 2 * t] * cf + e * f.x;
                    acc[c * 8 + 2 * t + 1] = acc[c * 8 + 2 * t + 1] * cf + e * f.y;
                }
            }
        } else {
            const int8_t * v8 = (const int8_t *) vw;
            const float ev = e * dv;
#pragma unroll
            for (int i = 0; i < DL; ++i) acc[i] = acc[i] * cf + ev * (float) v8[i];
        }
    }
    // merge the 16 groups of the wave (lanes with the same part)
    float M = m;
#pragma unroll
    for (int o2 = 4; o2 < 64; o2 <<= 1) M = fmaxf(M, __shfl_xor(M, o2, 64));
    const float cf = m == -INFINITY ? 0.0f : expf(m - M);
    z *= cf;
#pragma unroll
    for (int i = 0; i < DL; ++i) acc[i] *= cf;
#pragma unroll
    for (int o2 = 4; o2 < 64; o2 <<= 1) {
        z += __shfl_xor(z, o2, 64);
#pragma unroll
        for (int i = 0; i < DL; ++i) acc[i] += __shfl_xor(acc[i], o2, 64);
    }
    if (l < 4) {
        if (l == 0) { sm[w] = M; sl[w] = z; }
#pragma unroll
        for (int i = 0; i < DL; ++i) sa[w][part * DL + i] = acc[i];
    }
    __syncthreads();
    if (split) {
        if (threadIdx.x < D) {
            const int d = threadIdx.x;
            float Mb = -INFINITY, Zb = 0.0f, bb = 0.0f;
            for (int i = 0; i < 4; ++i) Mb = fmaxf(Mb, sm[i]);
            for (int i = 0; i < 4; ++i) {
                if (sm[i] == -INFINITY) continue;
                const float c = expf(sm[i] - Mb);
                Zb += sl[i] * c; bb += sa[i][d] * c;
            }
            float * pp = pbuf + ((int64_t) h * nsp + zs) * (D + 2);
            pp[2 + d] = bb;
            if (d == 0) { pp[0] = Mb; pp[1] = Zb; }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) slast = atomicAdd(cnt + h, 1u) == (unsigned) (nsp - 1);
        __syncthreads();
        if (!slast) return;
        __threadfence();
        if (threadIdx.x < D) {
            const int d = threadIdx.x;
            const volatile float * vp = pbuf + (int64_t) h * nsp * (D + 2);
            float Mx = sink[h];
            for (int i = 0; i < nsp; ++i) Mx = fmaxf(Mx, vp[i * (D + 2)]);
            float Z = expf(sink[h] - Mx), b = 0.0f;
            for (int i = 0; i < nsp; ++i) {
                const float Mi = vp[i * (D + 2)];
                if (Mi == -INFINITY) continue;
                const float c = expf(Mi - Mx);
                Z += vp[i * (D + 2) + 1] * c; b += vp[i * (D + 2) + 2 + d] * c;
            }
            const float val = b / Z * (1.0f / (1.0f + expf(-gate[h * D + d])));
            o[h * D + d] = val;
            if (oq) q8_store(val, oq + (int64_t) tok * (H * D / 32), h * D + d);
        }
        if (threadIdx.x == 0) cnt[h] = 0;
        return;
    }
    if (threadIdx.x < D) {
        const int d = threadIdx.x;
        float Mx = sink[h];
        for (int i = 0; i < 4; ++i) Mx = fmaxf(Mx, sm[i]);
        float Z = expf(sink[h] - Mx), b = 0.0f;
        for (int i = 0; i < 4; ++i) {
            if (sm[i] == -INFINITY) continue;
            const float c = expf(sm[i] - Mx);
            Z += sl[i] * c; b += sa[i][d] * c;
        }
        const float val = b / Z * (1.0f / (1.0f + expf(-gate[h * D + d])));   // the output gate, sigmoid
        o[h * D + d] = val;
        if (oq) q8_store(val, oq + (int64_t) tok * (H * D / 32), h * D + d);
    }
}

// prefill attention, a block a (kv head blockIdx.x, TQ tokens from blockIdx.y TQ): its G q heads share the key tiles
// (KT keys of K and V, f16, through LDS); q.k by fdot2 (q rounded to f16), each (token, head) an online softmax over the
// tiles; LPT = 256 / TQ lanes a token (KT / LPT keys a lane for the scores, D / LPT dims a lane for the values). Logits
// q.k scale + tbl[t][h][dist] (dist < ext), keys kp0 .. pos as k_attn, the sink logit, o = attention * sigmoid(gate).
typedef _Float16 h2t __attribute__((ext_vector_type(2)));
template <int TQ, int KT>
__global__ void __launch_bounds__(256) k_attn_pf(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int H, int T, int pos0, int nswa, int ring, int R, const float * __restrict__ tbl, int ext, const float * __restrict__ sink,
        float scale, const float * __restrict__ gate, float * __restrict__ o) {
    constexpr int G = 3, D = 128, LPT = 256 / TQ, KPL = KT / LPT, DPL = D / LPT, QS = D / 2 + 1, PS = KT + 1;
    static_assert(KPL >= 1 && KT % LPT == 0 && DPL % 2 == 0 && LPT <= 64, "k_attn_pf shape");
    __shared__ h2t Qs[TQ * G][QS];
    __shared__ h2t Ks[KT][QS];
    __shared__ h2t Vs[KT][D / 2];
    __shared__ float Ps[TQ * G][PS];
    const int hk = blockIdx.x, t0 = blockIdx.y * TQ, tid = threadIdx.x, tq = tid / LPT, ln = tid % LPT;
    for (int i = tid; i < TQ * G * D / 2; i += 256) {
        const int r = i / (D / 2), d2 = i % (D / 2), tt = t0 + r / G, h = hk * G + r % G;
        float2 v = make_float2(0.0f, 0.0f);
        if (tt < T) v = *(const float2 *) (q + ((int64_t) tt * H + h) * D + 2 * d2);
        Qs[r][d2] = h2t{(_Float16) v.x, (_Float16) v.y};
    }
    const int t = t0 + tq;
    const bool act = t < T;
    const int pos = pos0 + t, kp0 = nswa ? max(0, pos - nswa + 1) : 0;
    const int kend = pos0 + min(T, t0 + TQ) - 1, kb0 = nswa ? max(0, pos0 + t0 - nswa + 1) : 0;
    float m[G], l[G], acc[G][DPL];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY; l[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[g][i] = 0.0f;
    }
    for (int kb = kb0; kb <= kend; kb += KT) {
        __syncthreads();
        for (int i = tid; i < KT * 16; i += 256) {   // a row: 16 uint4 (128 f16)
            const int r = i >> 4, c = i & 15, kp = kb + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp <= kend) {
                const int64_t row = ((int64_t) hk * R + (ring ? kp % ring : kp)) * D;
                kv = ((const uint4 *) (kc + row))[c]; vv = ((const uint4 *) (vc + row))[c];
            }
            const h2t * kh = (const h2t *) &kv;
#pragma unroll
            for (int e = 0; e < 4; ++e) Ks[r][c * 4 + e] = kh[e];
            *(uint4 *) &Vs[r][c * 4] = vv;
        }
        __syncthreads();
        float s[G][KPL];
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int j = 0; j < KPL; ++j) s[g][j] = 0.0f;
#pragma unroll 8
        for (int d2 = 0; d2 < D / 2; ++d2) {
            h2t qv[G];
#pragma unroll
            for (int g = 0; g < G; ++g) qv[g] = Qs[tq * G + g][d2];
#pragma unroll
            for (int j = 0; j < KPL; ++j) {
                const h2t kv = Ks[ln + j * LPT][d2];
#pragma unroll
                for (int g = 0; g < G; ++g) s[g][j] = g9_fdot2(qv[g], kv, s[g][j], false);
            }
        }
        float mt[G];
#pragma unroll
        for (int g = 0; g < G; ++g) mt[g] = -INFINITY;
#pragma unroll
        for (int j = 0; j < KPL; ++j) {
            const int kp = kb + ln + j * LPT, dist = pos - kp;
            const bool ok = act && kp >= kp0 && kp <= pos;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float v = s[g][j] * scale;
                if (ok && dist < ext) v += tbl[((int64_t) t * H + hk * G + g) * ext + dist];
                s[g][j] = ok ? v : -INFINITY;
                mt[g] = fmaxf(mt[g], s[g][j]);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int o2 = 1; o2 < LPT; o2 <<= 1) mt[g] = fmaxf(mt[g], __shfl_xor(mt[g], o2, 64));
            const float mn = fmaxf(m[g], mt[g]);
            const float cf = mn == -INFINITY ? 1.0f : expf(m[g] - mn);
            l[g] *= cf;
#pragma unroll
            for (int i = 0; i < DPL; ++i) acc[g][i] *= cf;
            m[g] = mn;
#pragma unroll
            for (int j = 0; j < KPL; ++j) {
                const float p = s[g][j] == -INFINITY ? 0.0f : expf(s[g][j] - mn);
                l[g] += p;
                Ps[tq * G + g][ln + j * LPT] = p;
            }
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < KT; ++k) {
            float vf[DPL];
#pragma unroll
            for (int i = 0; i < DPL / 2; ++i) { const h2t v2 = Vs[k][ln * (DPL / 2) + i]; vf[2 * i] = (float) v2.x; vf[2 * i + 1] = (float) v2.y; }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float p = Ps[tq * G + g][k];
#pragma unroll
                for (int i = 0; i < DPL; ++i) acc[g][i] = fmaf(p, vf[i], acc[g][i]);
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int o2 = 1; o2 < LPT; o2 <<= 1) l[g] += __shfl_xor(l[g], o2, 64);
        const int h = hk * G + g;
        const float sk = sink[(int64_t) t * H + h], M = fmaxf(m[g], sk), cm = expf(m[g] - M);
        const float c = cm / (l[g] * cm + expf(sk - M));
        const int64_t b = ((int64_t) t * H + h) * D + ln * DPL;
#pragma unroll
        for (int i = 0; i < DPL; ++i) o[b + i] = acc[g][i] * c * (1.0f / (1.0f + expf(-gate[b + i])));
    }
}

// k_attn_dec's split count of a key count: 1, 2, 4, 8, 15 (8 kv heads x 15 = 120 blocks = 2 a CU, one round).
// attnlab, Inkling UD shapes (us, k_attn in brackets): 40 keys NS 1 8.8 (9.8); window 1024 NS 8 19.7 (37.9); full
// 6225 NS 15 54.9 (84.0 split 8); full 12449 NS 15 89.8 (144.3 split 8).
__host__ __device__ inline int dec_ns(int nk) { return nk <= 128 ? 1 : nk <= 256 ? 2 : nk <= 512 ? 4 : nk <= 1536 ? 8 : 15; }

// decode attention (one token, f16 cache, 3 q heads a kv head, D 128), latency-bound: a block a (kv head blockIdx.x,
// key split blockIdx.y of NS); the split in chunks of CK = 64 keys, each thread (key slot g = tid / 16, 8 dims part =
// tid % 16) issuing all its K and V rows of the chunk (keys g + 16 i: 8 loads) and its rel-table entries at once, so a
// chunk costs one memory round trip (k_attn: one a 64-key step of each wave, ~2 us each on the MI50). Scores (q.k by
// fdot2, q rounded to f16) to LDS, waves 0..2 a head's max / exp / sum, p . V from the registers, the key slots summed
// (shuffles, LDS). NS 1: the sink and the gate in the block. Else the split's (max, sum, acc) to pb, and the last block
// of the kv head (counter cnt[hk], reset by it) merges the NS splits with the sink (plain loads after the fence: volatile
// ones wait one by one), o = attention * sigmoid(gate) (+ q8_1). Keys kp0 .. pos as k_attn; any NS is correct for any
// pos (empty splits: max -inf), NS only sets the speed. NS = dec_ns(keys) <= gridDim.y, on the device (the decode
// graph keeps one grid): the blocks past it return at once.
template <int CK>
__global__ void __launch_bounds__(256) k_attn_dec(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int pos, int nswa, int ring, int R, const float * __restrict__ tbl, int ext, float scale, const float * __restrict__ sink,
        const float * __restrict__ gate, float * __restrict__ o, Q8B * __restrict__ oq, float * __restrict__ pb,
        unsigned * __restrict__ cnt, const int * __restrict__ dpos, const DStepSlot * __restrict__ bs = nullptr, int64_t kvs = 0,
        int dlo = 0) {
    constexpr int G = 3, D = 128, NI = CK / 16;
    __shared__ float sc[G][CK];
    __shared__ float rm[G], rz[G], rc[G];
    __shared__ float sa[4][G][D];
    __shared__ float sw[G][64];
    __shared__ int slast;
    if (dpos) pos = *dpos;
    if (bs) {   // decode_batch: column blockIdx.z, only if decode would run this kernel at its position
        const int tk = blockIdx.z, HH = gridDim.x * G;
        pos = bs[tk].pos;
        if (pos + 1 <= dlo) return;
        kc += bs[tk].kv * kvs; vc += bs[tk].kv * kvs;
        q += (int64_t) tk * HH * D; gate += (int64_t) tk * HH * D; o += (int64_t) tk * HH * D; tbl += (int64_t) tk * HH * ext;
        sink += (int64_t) tk * HH; pb += (int64_t) tk * HH * gridDim.y * (D + 2); cnt += tk * gridDim.x;
    }
    const int hk = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x, w = tid >> 6, l = tid & 63;
    const int kp0 = nswa ? max(0, pos - nswa + 1) : 0, nk = pos - kp0 + 1;
    const int NS = min((int) gridDim.y, dec_ns(nk)), ch = (nk + NS - 1) / NS;
    if (sp >= NS) return;
    const int ks = kp0 + sp * ch, ke = min(pos, ks + ch - 1);
    const int g = tid >> 4, part = tid & 15;
    float gt[2], sk[2];   // the gate and sink of this thread's outputs j = tid, tid + 256 (j < G D), loaded up front
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int j = min(tid + 256 * r, G * D - 1), h = hk * G + j / D;
        gt[r] = gate[h * D + j % D]; sk[r] = sink[h];
    }
    h2t qh[G][4];
#pragma unroll
    for (int gg = 0; gg < G; ++gg) {
        const float4 * qp = (const float4 *) (q + (hk * G + gg) * D + part * 8);
        const float4 a = qp[0], b = qp[1];
        qh[gg][0] = h2t{(_Float16) a.x, (_Float16) a.y}; qh[gg][1] = h2t{(_Float16) a.z, (_Float16) a.w};
        qh[gg][2] = h2t{(_Float16) b.x, (_Float16) b.y}; qh[gg][3] = h2t{(_Float16) b.z, (_Float16) b.w};
    }
    float M = -INFINITY, Z = 0.0f;   // wave gg < G: head gg's running max / sum (all lanes)
    float ac[G][8];
#pragma unroll
    for (int gg = 0; gg < G; ++gg)
#pragma unroll
        for (int j = 0; j < 8; ++j) ac[gg][j] = 0.0f;
    const __half * kb = kc + (int64_t) hk * R * D + part * 8, * vb = vc + (int64_t) hk * R * D + part * 8;
    const float * tb = tbl + (int64_t) (hk * G + min(part, G - 1)) * ext;
    for (int c0 = ks; c0 <= ke; c0 += CK) {
        const int cn = min(CK, ke - c0 + 1);
        uint4 kr[NI], vr[NI];
        float tv[NI];
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int k = g + 16 * i, kp = c0 + min(k, cn - 1), row = ring ? kp % ring : kp, dist = pos - kp;
            kr[i] = *(const uint4 *) (kb + (int64_t) row * D);
            vr[i] = *(const uint4 *) (vb + (int64_t) row * D);
            tv[i] = dist < ext ? tb[dist] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const h2t * hh = (const h2t *) &kr[i];
            float s[G];
#pragma unroll
            for (int gg = 0; gg < G; ++gg) {
                float t = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) t = g9_fdot2(qh[gg][j], hh[j], t, false);
#pragma unroll
                for (int o2 = 1; o2 < 16; o2 <<= 1) t += __shfl_xor(t, o2, 64);
                s[gg] = t;
            }
            const int k = g + 16 * i;
            if (part < G && k < cn) sc[part][k] = (part == 0 ? s[0] : part == 1 ? s[1] : s[2]) * scale + tv[i];
        }
        __syncthreads();
        if (w < G) {
            const float a = l < cn ? sc[w][l] : -INFINITY, b = CK > 64 && l + 64 < cn ? sc[w][l + 64 & (CK - 1)] : -INFINITY;
            float mx = fmaxf(a, b);
#pragma unroll
            for (int o2 = 1; o2 < 64; o2 <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o2, 64));
            const float mn = fmaxf(M, mx), cf = M == -INFINITY ? 0.0f : expf(M - mn);
            const float pa = l < cn ? expf(a - mn) : 0.0f, pq = CK > 64 && l + 64 < cn ? expf(b - mn) : 0.0f;
            if (l < cn) sc[w][l] = pa;
            if (CK > 64 && l + 64 < cn) sc[w][l + 64 & (CK - 1)] = pq;
            float zs = pa + pq;
#pragma unroll
            for (int o2 = 1; o2 < 64; o2 <<= 1) zs += __shfl_xor(zs, o2, 64);
            Z = Z * cf + zs; M = mn;
            if (l == 0) { rc[w] = cf; rm[w] = M; rz[w] = Z; }
        }
        __syncthreads();
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const float cf = rc[gg];
#pragma unroll
            for (int j = 0; j < 8; ++j) ac[gg][j] *= cf;
        }
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int k = g + 16 * i;
            if (k >= cn) continue;
            const __half2 * hh = (const __half2 *) &vr[i];
            float2 f[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) f[j] = __half22float2(hh[j]);
#pragma unroll
            for (int gg = 0; gg < G; ++gg) {
                const float p = sc[gg][k];
#pragma unroll
                for (int j = 0; j < 4; ++j) { ac[gg][2 * j] += p * f[j].x; ac[gg][2 * j + 1] += p * f[j].y; }
            }
        }
        __syncthreads();
    }
    // the 16 key slots: 4 in the wave (lanes part, part + 16, + 32, + 48), then the 4 waves
#pragma unroll
    for (int gg = 0; gg < G; ++gg)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = ac[gg][j];
            v += __shfl_xor(v, 16, 64);
            v += __shfl_xor(v, 32, 64);
            ac[gg][j] = v;
        }
    if (l < 16) {
#pragma unroll
        for (int gg = 0; gg < G; ++gg)
#pragma unroll
            for (int j = 0; j < 8; ++j) sa[w][gg][part * 8 + j] = ac[gg][j];
    }
    __syncthreads();
    if (NS == 1) {   // no split: the sink and the gate here
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int j = tid + 256 * r;
            if (j >= G * D) break;
            const int gg = j / D, d = j % D, h = hk * G + gg;
            const float Mx = fmaxf(rm[gg], sk[r]), c = expf(rm[gg] - Mx), zz = rz[gg] * c + expf(sk[r] - Mx);
            const float b = ((sa[0][gg][d] + sa[1][gg][d]) + (sa[2][gg][d] + sa[3][gg][d])) * (c / zz);
            const float val = b * (1.0f / (1.0f + expf(-gt[r])));
            o[h * D + d] = val;
            if (oq) q8_store(val, oq, h * D + d);
        }
        return;
    }
    for (int j = tid; j < G * D; j += 256) {
        const int gg = j / D, d = j % D;
        float * pp = pb + ((int64_t) (hk * G + gg) * NS + sp) * (D + 2);
        pp[2 + d] = (sa[0][gg][d] + sa[1][gg][d]) + (sa[2][gg][d] + sa[3][gg][d]);
        if (d == 0) { pp[0] = ks <= ke ? rm[gg] : -INFINITY; pp[1] = ks <= ke ? rz[gg] : 0.0f; }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) slast = atomicAdd(cnt + hk, 1u) == (unsigned) (NS - 1);
    __syncthreads();
    if (!slast) return;
    __threadfence();
    if (w < G) {
        const int i = l, h = hk * G + w;
        const float * vp = pb + (int64_t) h * NS * (D + 2);
        const float Mi = i < NS ? vp[i * (D + 2)] : -INFINITY, Zi = i < NS ? vp[i * (D + 2) + 1] : 0.0f, skh = sink[h];
        float Mx = fmaxf(Mi, skh);
#pragma unroll
        for (int o2 = 1; o2 < 64; o2 <<= 1) Mx = fmaxf(Mx, __shfl_xor(Mx, o2, 64));
        const float c = Mi == -INFINITY ? 0.0f : expf(Mi - Mx);
        float zz = Zi * c;
#pragma unroll
        for (int o2 = 1; o2 < 64; o2 <<= 1) zz += __shfl_xor(zz, o2, 64);
        zz += expf(skh - Mx);
        sw[w][i] = c / zz;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int j = tid + 256 * r;
        if (j >= G * D) break;
        const int gg = j / D, d = j % D, h = hk * G + gg;
        const float * vp = pb + (int64_t) h * NS * (D + 2) + 2 + d;
        float b = 0.0f;
#pragma unroll 8
        for (int i = 0; i < NS; ++i) b += vp[i * (D + 2)] * sw[gg][i];
        const float val = b * (1.0f / (1.0f + expf(-gt[r])));
        o[h * D + d] = val;
        if (oq) q8_store(val, oq, h * D + d);
    }
    if (tid == 0) cnt[hk] = 0;
}

// k_attn for the cache type (kvq_: 0 f16, 1 / 2 q8_0)
template <bool SP>
static decltype(&k_attn<SP, 0>) attn_kernel(int kq, bool decode) {
    if (decode && kq == 1) return k_attn<SP, 1, true>;
    return kq == 2 ? k_attn<SP, 2> : kq == 1 ? k_attn<SP, 1> : k_attn<SP, 0>;
}

// router, token blockIdx.x: s = sigmoid(l); the K largest s + b (ties: lower id), in that order; weights
// s / (sum + 1e-20) * scale. A block of 256 (n <= 256): each expert counts the keys ranked above it.
// Rank an expert against eight disjoint sets of 16 keys. Each lane counts
// greater keys and equal keys with a smaller expert id.
__global__ void __launch_bounds__(1024) k_rank128(const float * __restrict__ lg, const float * __restrict__ b, float scale,
                                                int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ float keys[128], pw[8];
    __shared__ int pi[8];
    const int t = threadIdx.x, e = t / 8, seg = t % 8;
    const float sv = 1.0f / (1.0f + expf(-lg[blockIdx.x * 128 + e]));
    const float key = sv + (b ? b[e] : 0.0f);
    if (seg == 0) keys[e] = key;
    __syncthreads();
    int rank = 0;
#pragma unroll
    for (int j = seg; j < 128; j += 8) {
        const float v = keys[j];
        rank += v > key || (v == key && j < e);
    }
#pragma unroll
    for (int i = 1; i < 8; i *= 2) rank += __shfl_xor(rank, i, 8);
    if (seg == 0 && rank < 8) { pi[rank] = e; pw[rank] = sv; }
    __syncthreads();
    if (t < 8) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += pw[k];
        ids[blockIdx.x * 8 + t] = pi[t];
        wts[blockIdx.x * 8 + t] = pw[t] / (sum + 1e-20f) * scale;
    }
}

__global__ void __launch_bounds__(256) k_route(const float * __restrict__ lg, const float * __restrict__ b, int n, int K, float scale,
                                               int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ __attribute__((aligned(16))) float ks[256];
    __shared__ float pw[32];
    __shared__ int pid[32];
    const int e = threadIdx.x;
    lg += (int64_t) blockIdx.x * n; ids += blockIdx.x * K; wts += blockIdx.x * K;
    const float sv = e < n ? 1.0f / (1.0f + expf(-lg[e])) : 0.0f;
    const float key = e < n ? sv + (b ? b[e] : 0.0f) : -INFINITY;
    ks[e] = key;
    __syncthreads();
    if (e < n) {   // keys read 4 at a time (kernel lab 6: 8.2 -> 6.9 us with the slot writes below; the same ranks)
        int rank = 0, j = 0;
        const float4 * k4 = (const float4 *) ks;
#pragma unroll 8
        for (; j + 4 <= n; j += 4) {
            const float4 q = k4[j / 4];
            rank += q.x > key || (q.x == key && j + 0 < e);
            rank += q.y > key || (q.y == key && j + 1 < e);
            rank += q.z > key || (q.z == key && j + 2 < e);
            rank += q.w > key || (q.w == key && j + 3 < e);
        }
        for (; j < n; ++j) { const float kj = ks[j]; rank += kj > key || (kj == key && j < e); }
        if (rank < K) { pid[rank] = e; pw[rank] = sv; }
    }
    __syncthreads();
    if (e < K) {   // slot e: each sums the weights in slot order (the same sum)
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += pw[k];
        ids[e] = pid[e]; wts[e] = pw[e] / (sum + 1e-20f) * scale;
    }
}

// SiTU for row z = blockIdx.y: h = cg tanh(g / cg) sigmoid(g) * cu tanh(u / cu), g and u (rows [0, F) and [F, 2F)
// of the row's gate_up output) times its expert's scale (sc[ex[z]], none: 1), written as q8_1 rows of F (h: fp32 too)
__global__ void k_situ(const float * __restrict__ gu, int F, const int * __restrict__ ex, const float * __restrict__ sc, float cg, float cu,
                       float * __restrict__ h, Q8B * __restrict__ hq, const int * __restrict__ nrp = nullptr) {
    const int i = blockIdx.x * 256 + threadIdx.x, z = blockIdx.y;
    if (i >= F || (nrp && z >= *nrp)) return;   // F % 32 == 0; nrp: rows past the device-built row count
    const float s = sc ? sc[ex[z]] : 1.0f;
    const float g = gu[(int64_t) z * 2 * F + i] * s, u = gu[(int64_t) z * 2 * F + F + i] * s;
    const float v = cg * tanhf(g / cg) / (1.0f + expf(-g)) * cu * tanhf(u / cu);
    if (h) h[(int64_t) z * F + i] = v;
    q8_store(v, hq + (int64_t) z * (F / 32), i);
}

// token t = blockIdx.y: out[t] = sum over its slots k, in slot order, of (w[t][k] * sc[ids[t][k]]) * dn[row], row =
// srow[t][k] (null: t K + k). (Fusing the ffn post conv in here changed the results in the last bits, cause not
// found; kept separate so the arithmetic stays that of k_conv.)
__global__ void k_moe_sum(const float * __restrict__ dn, int K, int n, const int * __restrict__ ids, const float * __restrict__ w,
                          const float * __restrict__ sc, const int * __restrict__ srow, float * __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    ids += t * K; w += t * K;
    float a = 0.0f;
    for (int z = 0; z < K; ++z) {
        const int64_t row = srow ? srow[t * K + z] : (int64_t) t * K + z;
        a += (w[z] * (sc ? sc[ids[z]] : 1.0f)) * dn[row * n + i];
    }
    out[(int64_t) t * n + i] = a;
}

// prefill MoE: dst row r = src row tok[r] (q8_1 rows of nw 4-byte words)
__global__ void k_gather(const uint32_t * __restrict__ src, const int * __restrict__ tok, int nw, uint32_t * __restrict__ dst,
                         const int * __restrict__ nrp = nullptr) {
    if (nrp && (int) blockIdx.x >= *nrp) return;
    const uint32_t * s = src + (int64_t) tok[blockIdx.x] * nw;
    uint32_t * d = dst + (int64_t) blockIdx.x * nw;
    for (int i = threadIdx.x; i < nw; i += 256) d[i] = s[i];
}

// prefill MoE on the device: the ns (token, slot) pairs (ids, K a token) grouped by expert into rows, each expert's rows
// padded to 8 (pad rows: token 0, outputs unused); MMQ items of up to mg / md rows (e | rows << 16, r0) in expert
// order, then (0, 0) items (rows 0: the kernel returns) up to gmax / dmax; cnt = rows, gate_up items, down items. The
// rows of an expert are in atomic order (a row's values do not depend on its place: the same results as the host build).
// xg / xd: that matrix runs on the items kernel (mv_q8_items), whose items are (e, r0), always mg / md rows (a divisor of 8), and
// which has no empty item: the ones past the built count repeat the first item (row 0's expert). They write the same bits.
__global__ void __launch_bounds__(1024) k_moe_group(const int * __restrict__ ids, int ns, int K, int ne, int mg, int md, int gmax, int dmax,
        int * __restrict__ rtok, int * __restrict__ rexp, int * __restrict__ srow, int2 * __restrict__ igu, int2 * __restrict__ idn,
        int * __restrict__ cnt, bool xg, bool xd) {
    __shared__ int c[256], off[257], og[257], od[257], e0;
    const int tid = threadIdx.x;
    for (int e = tid; e < ne; e += 1024) c[e] = 0;
    __syncthreads();
    for (int i = tid; i < ns; i += 1024) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int r = 0, g = 0, d = 0;
        e0 = 0;
        for (int e = 0; e < ne; ++e) {
            off[e] = r; og[e] = g; od[e] = d;
            const int p = (c[e] + 7) & ~7;
            if (r == 0 && p) e0 = e;
            r += p; g += (p + mg - 1) / mg; d += (p + md - 1) / md;
        }
        off[ne] = r; og[ne] = g; od[ne] = d;
        cnt[0] = r; cnt[1] = g; cnt[2] = d;
    }
    __syncthreads();
    const int nr = off[ne];
    for (int r = tid; r < nr; r += 1024) {   // every row: its expert (the last e with off[e] <= r), token 0 until filled
        int lo = 0, hi = ne;
        while (hi - lo > 1) { const int m = (lo + hi) >> 1; if (off[m] <= r) lo = m; else hi = m; }
        rtok[r] = 0; rexp[r] = lo;
    }
    for (int e = tid; e < ne; e += 1024) {
        for (int r = off[e], k = og[e]; r < off[e + 1]; r += mg, ++k) igu[k] = make_int2(xg ? e : e | min(mg, off[e + 1] - r) << 16, r);
        for (int r = off[e], k = od[e]; r < off[e + 1]; r += md, ++k) idn[k] = make_int2(xd ? e : e | min(md, off[e + 1] - r) << 16, r);
    }
    for (int k = og[ne] + tid; k < gmax; k += 1024) igu[k] = make_int2(xg ? e0 : 0, 0);
    for (int k = od[ne] + tid; k < dmax; k += 1024) idn[k] = make_int2(xd ? e0 : 0, 0);
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) c[e] = off[e];   // c: the next free row of each expert
    __syncthreads();
    for (int i = tid; i < ns; i += 1024) { const int r = atomicAdd(&c[ids[i]], 1); rtok[r] = i / K; srow[i] = r; }
}

__global__ void k_softcap(float * __restrict__ x, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

inline unsigned nb(int64_t n) { return (unsigned) ((n + 255) / 256); }

// top-K, two passes (Qwen35's k_topk): blocks of 1024 threads x P values in registers, K rounds of a block argmax
// (ties: the lower id), the winner knocked out each round
template <int P>
__global__ void __launch_bounds__(1024) k_topk(const float * __restrict__ x, const int * __restrict__ xi, int n, int K,
                                               float * __restrict__ ov, int * __restrict__ oi, int xs = 0, int os = 0) {
    x += blockIdx.y * xs;
    if (xi) xi += blockIdx.y * xs;
    ov += blockIdx.y * os; oi += blockIdx.y * os;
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

// Merge up to 64 lists produced in pass one. Equal logits still use the smaller token id.
__global__ void k_merge64(const float * __restrict__ cv, const int * __restrict__ ci, int nb, int K,
                          float * __restrict__ fv, int * __restrict__ fi) {
    __shared__ float vs[4096];
    __shared__ int is[4096];
    const int t = threadIdx.x, offset = blockIdx.x * nb * K;
    for (int p = t; p < nb * K; p += 256) { vs[p] = cv[offset + p]; is[p] = ci[offset + p]; }
    __syncthreads();
    if (t >= 64) return;
    int pos = t * K;
    for (int k = 0; k < K; ++k) {
        const int id = t < nb ? is[pos] : 0x7fffffff;
        int bi = id;
        float bv = t < nb ? vs[pos] : -INFINITY;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64);
            const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        if (t == 0) { fv[blockIdx.x * K + k] = bv; fi[blockIdx.x * K + k] = bi; }
        pos += id == bi;
    }
}

// greedy chain: the larger (value, index), the lower index among equal values (llama.cpp's greedy: first maximum)
__device__ __forceinline__ void am_take(float & v, int & id, float v2, int id2) {
    if (v2 > v || (v2 == v && id2 < id)) { v = v2; id = id2; }
}
// a 256-thread block's (value, index) maximum, to thread 0
__device__ __forceinline__ void am_block(float & v, int & id, float * sv, int * si) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) am_take(v, id, __shfl_xor(v, o, 64), __shfl_xor(id, o, 64));
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63;
    __syncthreads();
    if (l == 0) { sv[w] = v; si[w] = id; }
    __syncthreads();
    if (threadIdx.x == 0) for (int k = 1; k < 4; ++k) am_take(v, id, sv[k], si[k]);
}
// k_softcap of one logits row, and its argmax over the first nv values: the last block to finish writes dst[0] = the
// token, dst[1] = the position after this forward (*dpos + 1 inside the decode graph, else pos_lit)
__global__ void __launch_bounds__(256) k_softcap_am(float * __restrict__ x, int n, int nv, float cap, float * __restrict__ pv,
                                                    int * __restrict__ pi, unsigned * __restrict__ cnt, int * dst,
                                                    const int * dpos, int pos_lit) {
    __shared__ float sv[4];
    __shared__ int si[4];
    __shared__ bool slast;
    const int i = blockIdx.x * 256 + threadIdx.x;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (i < n) { const float y = tanhf(x[i] / cap) * cap; x[i] = y; if (i < nv) { v = y; id = i; } }
    am_block(v, id, sv, si);
    if (threadIdx.x == 0) { pv[blockIdx.x] = v; pi[blockIdx.x] = id; }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) slast = atomicAdd(cnt, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!slast) return;
    __threadfence();
    v = -INFINITY; id = 0x7fffffff;
    for (int b = threadIdx.x; b < (int) gridDim.x; b += 256) am_take(v, id, pv[b], pi[b]);
    am_block(v, id, sv, si);
    if (threadIdx.x == 0) { const int np = dpos ? *dpos + 1 : pos_lit; dst[0] = id; dst[1] = np; dst[2] = np + 1; *cnt = 0u; }
}
// the decode graph's input from the device: out[0 .. E) = the q8_0 embedding row of st[0] (d * q, ggml's to_float),
// out[E] = st[1] (the position, int bits)
__global__ void k_embed_q8(const uint8_t * __restrict__ emb, int64_t rb, const int * __restrict__ st, float * __restrict__ out, int E) {
    const uint8_t * row = emb + (int64_t) st[0] * rb;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const uint8_t * b = row + (int64_t) (i / 32) * 34;
        out[i] = (float) (int8_t) b[2 + i % 32] * __half2float(*(const __half *) b);
    }
    if (threadIdx.x == 0) ((int *) out)[E] = st[1];
}

} // namespace

// decode steps as graphs (dgraph.h): G9_GRAPH (all engines) and G9_INK_GRAPH (this one), default on; G9_INK_CHECK off
static bool ink_graphs() {
    static const bool on = DGraphs::enabled() && (!getenv("G9_INK_GRAPH") || atoi(getenv("G9_INK_GRAPH")) != 0) && !getenv("G9_INK_CHECK");
    return on;
}

bool inkling_is_mat(const TensorInfo & t) {
    const std::string & n = t.name;
    if (n == "output.weight") return true;
    for (const char * s : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".attn_gate.weight",
                           // attn_rel / attn_sink_proj / attn_{k,v}_conv_proj (BF16, 24-384 rows): fp32 arrays,
                           // the block-per-row kernel (the v4 kernel had too few row groups for them)
                           "_exps.weight"})
        if (n.find(s) != std::string::npos) return true;
    return false;
}

Inkling::Inkling(const GGUFFile & f, const InklingConfig & c, const InkOptions & o) : f_(f), c_(c), o_(o) {
    if (c.head_dim != 128) throw std::runtime_error("inkling: head_dim 128 only");
    if (c.l_cache != 4) throw std::runtime_error("inkling: short conv of 4 taps only");
    T_ = std::max(1, std::min(o.n_ubatch, o.n_ctx));
    G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    w_.load(f, inkling_is_mat,
        [&](const TensorInfo & t) { return t.name == "token_embd.weight"; });
    emb_ = &f.at("token_embd.weight");
    // the visits: blocks before the core once, the core loop_count times, the rest once
    std::vector<int> order;
    for (int b = 0; b < c.loop_start; ++b) order.push_back(b);
    for (int p = 0; p < c.loop_count; ++p) for (int b = c.loop_start; b < c.loop_end; ++b) order.push_back(b);
    for (int b = c.loop_end; b < c.n_block; ++b) order.push_back(b);
    if ((int) order.size() != c.n_eval) throw std::runtime_error("inkling: visit count");
    const int HK = c.n_head_kv[0], D = c.head_dim;
    for (int b = 0; b < c.n_block; ++b)
        if (c.n_head_kv[b] != HK || c.n_head[b] != c.n_head[0]) throw std::runtime_error("inkling: per-block head counts differ");
    const int CK = HK * D, E = c.n_embd;
    if (o.kv_q8 || ink_kv_q8_env()) {
        if (D != 128) throw std::runtime_error("inkling: q8_0 KV needs head_dim 128");
        const char * kd = getenv("G9_INK_KV_DOT");
        // measured (UD, same session 3 rounds): f32 q.k short 83.3 83.9 / 12K 69.4 70.0 69.2, sdot4 81.8 81.7 / 68.9 68.6 68.3
        // (f16 83.3 / 67.4 avg); KLD 4ch 0.006276 vs 0.005826, 16K 0.003967 vs 0.004110: f32 the default
        kvq_ = kd && !strcmp(kd, "int8") ? 2 : 1;
        fprintf(stderr, "inkling: KV cache q8_0 (q.k %s)\n", kvq_ == 2 ? "int8 sdot4, q quantized" : "f32");
    }
    S_ = std::max(1, std::min(8, o.n_slots));
    C_ = std::max(S_, std::min(8, o.n_verify));
    npast_.assign(S_, 0);
    vis_.resize(order.size());
    for (size_t i = 0; i < order.size(); ++i) {
        Visit & v = vis_[i];
        v.block = order[i]; v.swa = c.is_swa[v.block];
        v.kv_rows = v.swa ? std::min(o.n_ctx, c.n_swa + T_) : o.n_ctx;   // a chunk's keys must not overwrite ones it reads
        // head-major [n_head_kv][kv_rows][head_dim]: a head's keys contiguous (decode attention streams them)
        if (kvq_) {   // q8_0: the int8 rows, then a f16 scale a 32 values (136 bytes a head's row, f16 256)
            v.kvb = (size_t) v.kv_rows * CK + (size_t) v.kv_rows * HK * (D / 32) * 2;
        } else v.kvb = (size_t) v.kv_rows * CK * 2;
        v.kvb = (v.kvb + 255) & ~(size_t) 255;   // each slot's cache 256-byte aligned
        v.k.alloc(v.kvb * S_); v.v.alloc(v.kvb * S_);
        convn_ = (size_t) 3 * (2 * CK + 2 * E);
        v.conv.alloc(convn_ * 4 * S_);
        G9_CK(hipMemset(v.conv.p, 0, v.conv.n));
    }
    const int H = c.n_head[0], CQ = H * D, F = c.expert_ff, KU = c.n_expert_used, T = T_;
    const size_t mx = (size_t) std::max({CQ, 2 * E, 2 * F, E});
    for (DevBuf * b : {&inp_, &xm_, &moe_, &att_, &ao_, &gate_, &q_, &ctl_})
        b->alloc((size_t) T * mx * 4);
    if (F % QK8 || E % QK8) throw std::runtime_error("inkling: expert_ff / n_embd % 32");
    hh_.alloc((size_t) KU * F * 4);   // G9_INK_CHECK only
    rows_max_ = T * KU + 7 * c.n_expert;   // prefill MoE rows: the (token, slot) pairs, each expert padded to 8
    dn_.alloc((size_t) rows_max_ * E * 4); q8h_.alloc(q8_bytes((int64_t) rows_max_ * F) + 64);
    in3_.alloc((size_t) 3 * T * E * 4); xn3_.alloc((size_t) 3 * T * E * 4); ctl3_.alloc((size_t) 3 * T * E * 4);
    msg_.alloc((size_t) 4 * T * E * 4);
    kc_.alloc((size_t) T * CK * 4); vc_.alloc((size_t) T * CK * 4);
    rr_.alloc((size_t) T * H * c.rel_length * 4); sink_.alloc((size_t) T * H * 4); rvb_.alloc((size_t) T * H * c.rel_length * 4);
    dk_.alloc((size_t) T * 4 * HK * 4); dv_.alloc((size_t) T * 4 * HK * 4);
    tbl_.alloc((size_t) T * H * std::max(c.rel_extent, c.n_swa) * 4);
    cg_.alloc((size_t) T * 4 * std::max(c.gate_rank, 1) * 4);   // up to 4 controls at once
    gu_.alloc((size_t) rows_max_ * 2 * F * 4);
    route_.alloc((size_t) T * c.n_expert * 4); sel_.alloc((size_t) T * 64 * 4);
    logit_.alloc((size_t) std::max(o.all_logits ? T : 1, C_) * c.n_vocab * 4);   // decode_batch: a row a column   // forward(all) needs a row a token; else the last token's
    pool_rows_ = 2 * c.n_eval + 8;   // per visit: its input and its post-attention stream; prelude h, bank outputs, output
    pool_.alloc((size_t) pool_rows_ * T * E * 4);
    ares_.alloc((size_t) T * MAXS * nb(E) * 5 * 4);
    q8_.alloc(q8_bytes((int64_t) T * mx) + 64);
    q8n_.alloc(3 * q8_bytes((int64_t) T * E) + 64);
    yg_.alloc(q8_bytes((int64_t) rows_max_ * E) + 64);
    rows_.alloc((size_t) (6 * rows_max_ + T * KU + 16) * 4);   // + the device-built counts (moe, G9_INK_MOE_DEV)
    // tau of each position (full layers): 1 + alpha log(max(1, (pos + 1) / floor)), the host float math decode used
    std::vector<float> tau(o.n_ctx);
    for (int p = 0; p < o.n_ctx; ++p) tau[p] = 1.0f + c.log_scale_alpha * logf(fmaxf(1.0f, (float) (p + 1) / (float) c.log_scale_floor));
    taus_.alloc((size_t) o.n_ctx * 4);
    G9_CK(hipMemcpy(taus_.p, tau.data(), (size_t) o.n_ctx * 4, hipMemcpyHostToDevice));
    hrow_.resize((size_t) T * E + 16);
    stg_.alloc((size_t) (C_ * E + 16) * 4);   // decode_batch: S_ embedded rows
    // last, so the buffers above keep the addresses they had before the split (UD decode -0.8 % otherwise)
    if (att_sp_ < 1) att_sp_ = 1;
    apart_.alloc((size_t) C_ * H * std::max(att_sp_, 16) * (c.head_dim + 2) * 4); acnt_.alloc((size_t) C_ * H * 4);   // a column each
    G9_CK(hipMemsetAsync(acnt_.p, 0, (size_t) S_ * H * 4, st_));   // on st_: ordered before the first attention launch
    // greedy chain: the q8_0 embedding on the device (after the buffers above, which keep their addresses)
    chain_ = emb_->type == GGML_TYPE_Q8_0 && emb_->ne[0] == E && (!getenv("G9_INK_CHAIN") || atoi(getenv("G9_INK_CHAIN")) != 0);
    if (chain_) {
        const size_t eb = ggml_row_size(emb_->type, emb_->ne[0]) * emb_->ne[1];
        emb_dev_.alloc(eb);
        // Avoid registering the entire file-backed embedding with KFD at startup.
        upload_pageable(emb_dev_.p, f.data(*emb_), eb, st_);
        step_.alloc();
        amp_.alloc((size_t) nb(c.n_vocab) * 8 + 64);
        G9_CK(hipMemset(amp_.p, 0, amp_.n));
        G9_CK(hipHostMalloc((void **) &hst_, (4 + 32) * sizeof(int), hipHostMallocDefault));
        for (auto & e : ev_) G9_CK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    }
    if (!step_.ok()) step_.alloc();   // decode_batch's columns (the chain allocated it above)
    reset();
}

Inkling::~Inkling() {
    for (auto & e : ev_) if (e) (void) hipEventDestroy(e);
    if (hst_) (void) hipHostFree(hst_);
    if (tkh_) (void) hipHostFree(tkh_);
    gemm_.reset();   // before its stream
    if (st_) (void) hipStreamDestroy(st_);
}

void Inkling::reset() {
    for (Visit & v : vis_) G9_CK(hipMemsetAsync(v.conv.as<float>() + (size_t) slot_ * convn_, 0, convn_ * 4, st_));
    pend_ = PendConv{};   // a deferred post conv / expert sum of the old sequence must not run in the new one
    pmoe_ = PendMoe{};
    n_past_ = 0;
}

std::vector<StateRegion> Inkling::state_regions() {
    std::vector<StateRegion> r;
    for (Visit & v : vis_) {
        r.push_back({v.conv.as<float>() + (size_t) slot_ * convn_, convn_ * 4});
        if (v.swa) { r.push_back({(char *) v.k.p + slot_ * v.kvb, v.kvb}); r.push_back({(char *) v.v.p + slot_ * v.kvb, v.kvb}); }
    }
    return r;
}

void Inkling::use_slot(int s) {
    if (s < 0 || s >= S_) throw std::runtime_error("inkling: slot out of range");
    if (s == slot_) return;
    npast_[slot_] = n_past_;
    slot_ = s;
    n_past_ = npast_[s];
}

float * Inkling::pool_new() {
    if (pool_n_ >= pool_rows_) throw std::runtime_error("inkling: block state pool full");
    return pool_.as<float>() + (size_t) pool_n_++ * T_ * c_.n_embd;
}

void Inkling::attn_res(const std::vector<const float *> & states, const float * q, int nq, float * out) {
    if (states.size() > MAXS || nq > 4 || c_.n_embd > 16 * 256) throw std::runtime_error("inkling: attn_res sizes");
    Ptrs ps{};
    for (size_t i = 0; i < states.size(); ++i) ps.p[i] = states[i];
    const int S = (int) states.size(), n = c_.n_embd, CH = (int) nb(n);
    ConvP cv{};
    if (pend_.out) {
        if (nt_ == 1 && states.back() == pend_.out) {
            const PendMoe & m = pend_.m;
            cv = ConvP{pend_.x, pend_.w, pend_.st, pend_.res, pend_.scale, m.dn, m.ids, m.w, m.sc, m.K};
            pend_ = PendConv{};
        }
        else flush();
    }
    if ((nt_ == 1 || bat_) && nq == 1)
        k_ares_dot<1><<<dim3(S, CH, nt_), 256, 0, st_>>>(ps, q, nq, n, ares_.as<float>(), cv);
    else k_ares_dot<0><<<dim3(S, CH, nt_), 256, 0, st_>>>(ps, q, nq, n, ares_.as<float>(), cv);
    if (n == 2304 && (nt_ == 1 || bat_)) {
        if (nq == 1) {
            switch (S) {
                case 2: k_mix_wave<2><<<dim3(36, nt_), 64, 0, st_>>>(ps, ares_.as<float>(), out); return;
                case 3: k_mix_wave<3><<<dim3(36, nt_), 64, 0, st_>>>(ps, ares_.as<float>(), out); return;
                case 4: k_mix_wave<4><<<dim3(36, nt_), 64, 0, st_>>>(ps, ares_.as<float>(), out); return;
                case 5: k_mix_wave<5><<<dim3(36, nt_), 64, 0, st_>>>(ps, ares_.as<float>(), out); return;
            }
        }
        switch (S) {
            case 2: k_ares_out<2><<<dim3(CH, nt_), 256, 0, st_>>>(ps, S, CH, ares_.as<float>(), nq, n, 1e-6f, out); return;
            case 3: k_ares_out<3><<<dim3(CH, nt_), 256, 0, st_>>>(ps, S, CH, ares_.as<float>(), nq, n, 1e-6f, out); return;
            case 4: k_ares_out<4><<<dim3(CH, nt_), 256, 0, st_>>>(ps, S, CH, ares_.as<float>(), nq, n, 1e-6f, out); return;
            case 5: k_ares_out<5><<<dim3(CH, nt_), 256, 0, st_>>>(ps, S, CH, ares_.as<float>(), nq, n, 1e-6f, out); return;
        }
    }
    k_ares_out<0><<<dim3(CH, nt_), 256, 0, st_>>>(ps, S, CH, ares_.as<float>(), nq, n, 1e-6f, out);
}

void Inkling::mvd(const float * W, int K, int N, const float * x, float * out) {
    static const int rb = getenv("G9_INK_F32R") ? atoi(getenv("G9_INK_F32R")) : 4;   // rows a block (1: the old launch)
    // G9_INK_F32G (default 1): 32+ tokens through k_gemm_f32 (changes the sums: KLD-gated); 0: k_mv_f32_blk8
    static const bool gm = !getenv("G9_INK_F32G") || atoi(getenv("G9_INK_F32G")) != 0;
    if (bat_) {   // decode_batch: decode's kernels, a column each (blockIdx.y)
        if (K == 2304 && nt_ >= 2 && nt_ <= 4) {
            if (nt_ == 2) k_router_cols<2><<<N, 256, 0, st_>>>(W, x, out, N);
            if (nt_ == 3) k_router_cols<3><<<N, 256, 0, st_>>>(W, x, out, N);
            if (nt_ == 4) k_router_cols<4><<<N, 256, 0, st_>>>(W, x, out, N);
            return;
        }
        if (K >= 1024) k_mv_f32_blk<<<dim3(N, nt_), 256, 0, st_>>>(W, x, out, K, N);
        else k_mv_f32<<<dim3((N + 3) / 4, nt_), 256, 0, st_>>>(W, x, out, K, N);
        return;
    }
    static const int gmin = getenv("G9_INK_F32G_MIN") ? atoi(getenv("G9_INK_F32G_MIN")) : 32;
    // short chunks: smaller tiles (the same sums). G9_INK_F32G_S1 / _S2: the longest chunk on 16 x 16 / 32 x 32 tiles
    static const int gs1 = getenv("G9_INK_F32G_S1") ? atoi(getenv("G9_INK_F32G_S1")) : 384;   // MI50, 384 rows: 32 tokens 31.4 -> 11.9 ms, 256 39.1 -> 16.6
    static const int gs2 = getenv("G9_INK_F32G_S2") ? atoi(getenv("G9_INK_F32G_S2")) : 1 << 30;   // 512 tokens 41.8 -> 25.8 ms, 1024 44.7 -> 37.4 (the stage, 48 visits)
    if (gm && nt_ >= gmin && K >= 256 && N >= 256 && nt_ <= gs1) {
        k_gemm_f32s<1><<<dim3((N + 15) / 16, (nt_ + 15) / 16), 256, 0, st_>>>(W, x, out, K, N, nt_);
        return;
    }
    if (gm && nt_ >= gmin && K >= 256 && N >= 256 && nt_ <= gs2) {
        k_gemm_f32s<2><<<dim3((N + 31) / 32, (nt_ + 31) / 32), 256, 0, st_>>>(W, x, out, K, N, nt_);
        return;
    }
    if (gm && nt_ >= gmin && K >= 256 && N >= 256) {   // narrow N: too few blocks (router 128, sink 24 slower than blk8)
        k_gemm_f32<<<dim3((N + 63) / 64, (nt_ + 63) / 64), 256, 0, st_>>>(W, x, out, K, N, nt_);
        return;
    }
    if (K >= 1024 && nt_ > 1) {
        if (rb == 8) k_mv_f32_blk8<8><<<dim3((N + 7) / 8, (nt_ + 7) / 8), 256, 0, st_>>>(W, x, out, K, N, nt_);
        else if (rb == 4) k_mv_f32_blk8<4><<<dim3((N + 3) / 4, (nt_ + 7) / 8), 256, 0, st_>>>(W, x, out, K, N, nt_);
        else if (rb == 2) k_mv_f32_blk8<2><<<dim3((N + 1) / 2, (nt_ + 7) / 8), 256, 0, st_>>>(W, x, out, K, N, nt_);
        else k_mv_f32_blk8<1><<<dim3(N, (nt_ + 7) / 8), 256, 0, st_>>>(W, x, out, K, N, nt_);
    }
    else if (K >= 1024) k_mv_f32_blk<<<dim3(N, nt_), 256, 0, st_>>>(W, x, out, K, N);
    else k_mv_f32<<<dim3((N + 3) / 4, nt_), 256, 0, st_>>>(W, x, out, K, N);
}

void Inkling::control(int nc, const float * const * x, const float * const * msg, const std::string * pre, float * const * out) {
    const int E = c_.n_embd, R = c_.gate_rank;
    if (nc > 4 || R > 128) throw std::runtime_error("inkling: control sizes");
    Ctl t{};
    for (int c = 0; c < nc; ++c) {
        t.x[c] = x[c]; t.m[c] = msg[c]; t.out[c] = out[c];
        t.down[c] = V(pre[c] + "down.weight"); t.gain[c] = V(pre[c] + "gain.weight"); t.fgt[c] = V(pre[c] + "forget.weight");
    }
    bool v4 = R % 4 == 0;
    for (int c = 0; c < nc; ++c) v4 = v4 && (uintptr_t) t.gain[c] % 16 == 0 && (uintptr_t) t.fgt[c] % 16 == 0;
    if (nt_ > 1 && v4 && !bat_) {   // (decode_batch: the decode kernels below, a column each)
        // G9_INK_CTLG (default 1): R == 64 through k_ctl_down_g (changes the sums: KLD-gated); 0: k_ctl_down4
        static const bool cgm = !getenv("G9_INK_CTLG") || atoi(getenv("G9_INK_CTLG")) != 0;
        // G9_INK_CTLG_S (default 1): k_ctl_down_gs, the same sums in blocks of 16 rank rows; 0: k_ctl_down_g
        static const bool cgs = !getenv("G9_INK_CTLG_S") || atoi(getenv("G9_INK_CTLG_S")) != 0;   // MI50, both control stages, 48 visits: 32 tokens 34.6 -> 17.6 ms, 1024 134.9 -> 122.8
        if (cgm && cgs && R == 64) k_ctl_down_gs<<<dim3(nc, (nt_ + 15) / 16, 4), 256, 0, st_>>>(t, E, 1e-6f, cg_.as<float>(), nt_);
        else if (cgm && R == 64) k_ctl_down_g<<<dim3(nc, (nt_ + 15) / 16), 256, 0, st_>>>(t, E, 1e-6f, cg_.as<float>(), nt_);
        else k_ctl_down4<<<dim3(R, nc, (nt_ + 3) / 4), 256, 0, st_>>>(t, E, R, 1e-6f, cg_.as<float>(), nt_);
        k_ctl_out8<<<dim3(nb(E), nc, (nt_ + 7) / 8), 256, 0, st_>>>(t, E, R, cg_.as<float>(), nt_);
        return;
    }
    k_ctl_down<<<dim3(R, nc, nt_), 256, 0, st_>>>(t, E, R, 1e-6f, cg_.as<float>());
    if (small_ && R == 64 && v4 && E % 16 == 0) k_ctl_out16<<<dim3(E / 16, nc, nt_), 64, 0, st_>>>(t, E, cg_.as<float>());
    else if (v4) k_ctl_out<true><<<dim3(nb(E), nc, nt_), 256, 0, st_>>>(t, E, R, cg_.as<float>());
    else k_ctl_out<false><<<dim3(nb(E), nc, nt_), 256, 0, st_>>>(t, E, R, cg_.as<float>());
}

bool Inkling::mmq_dense(const DevMat & W, const void * xq, float * out) {
    // G9_MMQ_K selects expert MMQ. Keep the dense projection arithmetic
    // independent of that switch.
    if (W.L.type != GGML_TYPE_NVFP4 && W.L.type != GGML_TYPE_Q8_0) return false;
    static const bool on = !getenv("G9_INK_DMMQ") || atoi(getenv("G9_INK_DMMQ")) != 0;
    const int t8 = (nt_ + 7) & ~7;
    if (!on || bat_ || nt_ < 8 || t8 > T_) return false;   // decode_batch: the matvec kernels (solo-identical)
    const int nc = mv_mmq_cols(W);
    if (!nc) return false;
    // a short chunk: items of 8 rows, so twice the waves, each half as long (G9_INK_DMMQ_R8: the longest such chunk)
    static const int r8 = getenv("G9_INK_DMMQ_R8") ? atoi(getenv("G9_INK_DMMQ_R8")) : 384;
    if (nc != dit_nc_) {   // items (matrix 0 | rows << 16, first row) for each chunk size t, rows padded to 8
        dit_sl_ = (T_ + 7) / 8;
        dit_h_.assign((size_t) T_ * dit_sl_ * 2, 0);
        for (int tt = 1; tt <= T_; ++tt) {
            const int p8 = (tt + 7) & ~7;
            int * it = dit_h_.data() + (size_t) (tt - 1) * dit_sl_ * 2;
            const int w = tt <= r8 ? 8 : nc;
            for (int r0 = 0, i = 0; r0 < p8; r0 += w, ++i) { it[2 * i] = std::min(w, p8 - r0) << 16; it[2 * i + 1] = r0; }
        }
        dit_.alloc(dit_h_.size() * 4);
        G9_CK(hipMemcpyAsync(dit_.p, dit_h_.data(), dit_h_.size() * 4, hipMemcpyHostToDevice, st_));
        dit_nc_ = nc;
    }
    const int w = nt_ <= r8 ? 8 : nc;
    return mv_mmq_items(W, dit_.as<int>() + (size_t) (nt_ - 1) * dit_sl_ * 2, (t8 + w - 1) / w, xq, W.L.K / QK8, out, W.L.N, st_);
}

size_t Inkling::gemm_need() const {
    size_t g = 0; int64_t N = 0, K = 0;   // the largest group: q, gate, k and v of a window layer
    for (int b = 0; b < c_.n_block; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        int64_t n = 0;
        for (const char * s : {"attn_q.weight", "attn_gate.weight", "attn_k.weight", "attn_v.weight"}) n += M(p + s).L.N;
        const V4Layout & q = M(p + "attn_q.weight").L, & o = M(p + "attn_output.weight").L;
        g = std::max({g, (size_t) n * q.K * 2, (size_t) o.N * o.K * 2});
        N = std::max({N, n, o.N}); K = std::max({K, q.K, o.K});
    }
    return 2 * g + (size_t) T_ * (N + K) * 2;
}

bool Inkling::gemm_chunk(int nt) {
#ifdef G9_GFX900
    static const bool on = !getenv("G9_INK_GEMM_PF") || atoi(getenv("G9_INK_GEMM_PF")) != 0;
#else
    static const bool on = getenv("G9_INK_GEMM_PF") && atoi(getenv("G9_INK_GEMM_PF")) != 0;   // not measured there
#endif
    static const int mn = getenv("G9_INK_GEMM_MIN") ? std::max(2, atoi(getenv("G9_INK_GEMM_MIN"))) : 32;
    if (!on || bat_ || nt < mn) return false;
    if (!gemm_tried_) {   // at the first chunk, not in the constructor: the free memory then counts what the caller made since
        gemm_tried_ = true;
        for (int b = 0; b < c_.n_block; ++b)
            for (const char * s : {"attn_q.weight", "attn_gate.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"}) {
                const V4Layout & L = M("blk." + std::to_string(b) + "." + s).L;
                if (!dq_supported(L.type) || L.K % 32) {
                    fprintf(stderr, "inkling: prefill GEMMs off (blk.%d.%s: %s)\n", b, s, ggml_type_name(L.type));
                    return false;
                }
            }
        // DevBuf ends the process when the card is full: leave room for rocBLAS's kernels and workspace
        constexpr size_t MB = 1u << 20, ROOM = 256 * MB;
        const size_t need = gemm_need(), fr = device_free_bytes();
        if (fr < need + ROOM) {
            fprintf(stderr, "inkling: prefill GEMMs off (%zu MB + %zu MB of room, %zu MB free)\n", need / MB, ROOM / MB, fr / MB);
            return false;
        }
        gemm_ = std::make_unique<Gemm>(st_);
        fprintf(stderr, "inkling: prefill GEMMs on (chunks of %d+ tokens, %zu MB)\n", mn, need / MB);
    }
    return gemm_ != nullptr;
}

void Inkling::mvq(const DevMat & W, const float * x, const void * xq, float * out) {
    if (!W.quant()) { mv_f32(W, 0, x, W.L.K, out, W.L.N, nt_, st_); return; }
    if (mmq_dense(W, xq, out)) return;
    mv_q8(W, 0, xq, W.L.K / QK8, out, W.L.N, nt_, st_);
}

void Inkling::rms_q8(int nr, const float * const * x, const float * const * w, float * y, void * yq) {
    const int E = c_.n_embd;
    RmsRows r{};
    for (int j = 0; j < nr; ++j) {
        r.x[j] = x[j]; r.w[j] = w[j]; r.y[j] = y + (size_t) j * nt_ * E; r.q[j] = (Q8B *) yq + (size_t) j * nt_ * (E / QK8);
    }
    k_rms_q8<<<dim3(nb(E), nr, nt_), 256, 0, st_>>>(r, E, c_.eps);
}

void Inkling::mvx(const DevMat & W, const float * x, float * out) {
    const int64_t K = W.L.K;
    if (!W.quant()) { mv_f32(W, 0, x, K, out, W.L.N, nt_, st_); return; }
    quantize_q8_1(x, q8_.p, K, nt_, st_);
    if (mmq_dense(W, q8_.p, out)) return;
    mv_q8(W, 0, q8_.p, K / QK8, out, W.L.N, nt_, st_);
}

void Inkling::moe_sum(const PendMoe & m) {
    k_moe_sum<<<dim3(nb(c_.n_embd), 1), 256, 0, st_>>>(m.dn, m.K, c_.n_embd, m.ids, m.w, m.sc, nullptr, m.out);
}

void Inkling::flush() {
    if (pmoe_.out) { moe_sum(pmoe_); pmoe_ = PendMoe{}; }
    if (!pend_.out) return;
    const PendConv p = pend_;
    pend_ = PendConv{};
    if (p.m.out) moe_sum(p.m);
    k_conv<<<nb(c_.n_embd), 256, 0, st_>>>(p.x, p.w, p.st, c_.n_embd, nullptr, 1, p.scale, p.out, p.res, 1);
}

void Inkling::conv(const float * x, const float * w, float * st, int C, const float * dyn, int heads, float * out, const float * res) {
    const float scale = 1.0f / sqrtf((dyn ? 2.0f : 1.0f) * c_.l_cache + 1.0f);
    const PendMoe pm = pmoe_;   // a pending expert sum: taken by this conv when it is its input, else launched
    pmoe_ = PendMoe{};
    flush();
    if (convf_ && nt_ == 1 && !dyn && C == c_.n_embd) {   // decode: left for the next depth mix to compute (see flush)
        pend_ = PendConv{x, w, st, res, out, scale};
        if (pm.out == x) pend_.m = pm;
        else if (pm.out) moe_sum(pm);
        return;
    }
    if (pm.out) moe_sum(pm);
    if (bat_ && !seq_) {   // decode_batch: a column a sequence, each on its slot's state
        k_conv<<<dim3(nb(C), nt_), 256, 0, st_>>>(x, w, st, C, dyn, heads, scale, out, res, nt_, step_.dev()->s, (int64_t) convn_);
        return;
    }
    if (nt_ > 1 && !dyn) {   // prefill: the tokens in parallel, then the state shift
        if (seq_) seq_note(x, st, C);
        k_conv_n<<<dim3(nb(C), nt_), 256, 0, st_>>>(x, w, st, C, scale, out, res);
        k_conv_shift<<<nb(C), 256, 0, st_>>>(x, nt_, st, C);
        return;
    }
    if (seq_) throw std::runtime_error("inkling: verify_seq has no dynamic conv outside K / V");   // verify_keep could not take it back
    k_conv<<<nb(C), 256, 0, st_>>>(x, w, st, C, dyn, heads, scale, out, res, nt_);
}

// x [T][E] (fp32) and xq (its q8_1); out [T][E] = the weighted sum of the selected experts
void Inkling::moe(int blk, const float * x, const void * xq, float * out) {
    const InklingConfig & c = c_;
    const std::string p = "blk." + std::to_string(blk) + ".";
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used, T = nt_;
    mvd(V(p + "ffn_gate_inp.weight"), E, c.n_expert, x, route_.as<float>());
    int * ids = sel_.as<int>();
    float * wts = (float *) (sel_.as<int>() + (size_t) T_ * 32);
    if (c.n_expert > 256 || K > 32) throw std::runtime_error("inkling: router sizes");
    if (c.n_expert == 128 && K == 8 && (T == 1 || bat_))
        k_rank128<<<T, 1024, 0, st_>>>(route_.as<float>(), Vf(p + "exp_probs_b.bias"), c.expert_weights_scale, ids, wts);
    else k_route<<<T, 256, 0, st_>>>(route_.as<float>(), Vf(p + "exp_probs_b.bias"), c.n_expert, K, c.expert_weights_scale, ids, wts);
    const DevMat & Wgu = M(p + "ffn_gate_up_exps.weight");
    const DevMat & Wdn = M(p + "ffn_down_exps.weight");
    if (!Wgu.quant() || !Wdn.quant()) throw std::runtime_error("inkling: float expert matrices not supported");
    const float * sgu = Vf(p + "ffn_gate_up_exps.scale"), * sdn = Vf(p + "ffn_down_exps.scale");
    if (bat_ && T > 1) {   // decode_batch: each column's K experts as decode runs them (no host sync); down: all T K at once
        const size_t xr = (size_t) (E / QK8) * Q8_BYTES;
        // The eight selected experts for a token share its activation row.
        if (K != 8 || !mv_q8_gate8(Wgu, ids, T, xq, gu_.as<float>(), st_)) {
            for (int t = 0; t < T; ++t)
                if (!mv_q8_ids(Wgu, ids + t * K, K, (const char *) xq + t * xr, 0, gu_.as<float>() + (size_t) t * K * 2 * F, 2 * F, st_))
                    throw std::runtime_error("inkling: no grouped kernel for gate_up");
        }
        k_situ<<<dim3(nb(F), T * K), 256, 0, st_>>>(gu_.as<float>(), F, ids, sgu, c.situ_beta, c.situ_linear_beta, nullptr, (Q8B *) q8h_.p);
        if (!mv_q8_ids(Wdn, ids, T * K, q8h_.p, F / QK8, dn_.as<float>(), E, st_)) throw std::runtime_error("inkling: no grouped kernel for down");
        k_moe_sum<<<dim3(nb(E), T), 256, 0, st_>>>(dn_.as<float>(), K, E, ids, wts, sdn, nullptr, out);
        return;
    }
    if (T > 1) {
        // prefill: the ids to the host, the T K (token, slot) pairs grouped by expert into rows; each expert's
        // matrices run once on all its rows
        const int ns = T * K;
        // rows grouped by expert, each expert's rows padded to a multiple of 8 (pad rows: token 0, outputs unused) so
        // one launch a matrix runs every (expert, 8-row tile) item; per-expert launches if a type has no item kernel
        const int ng = mv_q8_items_nt(Wgu), nd = mv_q8_items_nt(Wdn);
        const bool items = ng > 0 && nd > 0 && !getenv("G9_INK_MOE_LOOP");
        const int PAD = items ? 8 : 1;
        // NVFP4 / Q8_0 expert matrices through the MMQ kernel (mv_mmq_items), an item up to mg / md rows of one expert,
        // its weights loaded and decoded once an item (the items kernel: once 8 rows). Measured (UD, 3 rotated rounds):
        // prefill 1.5K 369 -> 387 tok/s, 6.2K 372 -> 391 (16 rows an item; 32 even, 64 -11 %). G9_INK_MMQ=0: the items kernel.
        static const bool mmq = !getenv("G9_INK_MMQ") || atoi(getenv("G9_INK_MMQ")) != 0;
        // gfx900: the packed 16-bit kernels (gemm.h mmqk_pk_items) where they take the matrix, also for the types mv_mmq_cols does not
        // give Inkling (IQ3_S / IQ3_XXS with the half superblock of K 2304, IQ4_XS, IQ4_NL, K-quants). G9_MMQK_PK_IQ=0: none of them
        static const bool pkq = !getenv("G9_MMQK_PK_IQ") || atoi(getenv("G9_MMQK_PK_IQ")) != 0;
        const int pg = mmq && items && pkq ? mmqk_pk_cols(Wgu) : 0, pd = mmq && items && pkq ? mmqk_pk_cols(Wdn) : 0;
        const int mg = pg ? pg : mmq && items ? mv_mmq_cols(Wgu) : 0, md = pd ? pd : mmq && items ? mv_mmq_cols(Wdn) : 0;
        auto run_mmq = [&](const DevMat & W, bool pk, const int * it, int n, const void * y, int64_t ys, float * o, int64_t os) {
            if (pk) mmqk_pk_items(W, it, n, y, ys, o, os, st_);
            else mv_mmq_items(W, it, n, y, ys, o, os, st_);
        };
        static bool mmq_said = false;
        if ((mg || md) && !mmq_said) {
            mmq_said = true;
            fprintf(stderr, "inkling: MoE MMQ on (gate_up %s %d%s, down %s %d%s columns an item)\n", ggml_type_name(Wgu.L.type), mg, pg ? " packed" : "",
                    ggml_type_name(Wdn.L.type), md, pd ? " packed" : "");
        }
        // G9_INK_MOE_DEV: the rows and items are built on the device (k_moe_group) and the kernels launched for the most rows /
        // items the chunk can have, the ones past the built counts returning: no ids readback and stream sync a layer (the GPU
        // sat idle ~26 % of a 1.5K prefill). Same rows a token, same items. 2 (default): every layer; a matrix on the items
        // kernel (the IQ1 / IQ2 / Q2_0 experts of the GSQ files) repeats its first item instead (~5 % more items at 1024
        // tokens). 1: only layers with MMQ for both matrices. 0: the host build
        static const int mdev = getenv("G9_INK_MMQ_CHECK") ? 0 : getenv("G9_INK_MOE_DEV") ? atoi(getenv("G9_INK_MOE_DEV")) : 2;
        const int sg = mg ? mg : ng, sd = md ? md : nd;   // rows an item
        if (items && (mdev >= 2 ? sg % 8 == 0 || 8 % sg == 0 : mdev == 1 && mg && md) && (sd % 8 == 0 || 8 % sd == 0)) {
            const int nz = std::min(c.n_expert, ns), nrmax = std::min(rows_max_, ns + 7 * nz);
            auto imax = [&](int s) { return std::min(nrmax / std::min(s, 8), (nrmax + s - 1) / s + nz); };
            const int gmax = imax(sg), dmax = imax(sd);
            int * d = rows_.as<int>();
            int * rtok = d, * rexp = d + rows_max_, * srow = rexp + rows_max_, * igu = srow + ns, * idn = igu + 2 * rows_max_;
            int * cn = d + 6 * rows_max_ + T_ * K;
            k_moe_group<<<1, 1024, 0, st_>>>(ids, ns, K, c.n_expert, sg, sd, gmax, dmax, rtok, rexp, srow, (int2 *) igu, (int2 *) idn, cn, !mg, !md);
            k_gather<<<nrmax, 256, 0, st_>>>((const uint32_t *) xq, rtok, (int) (q8_bytes(E) / 4), (uint32_t *) yg_.p, cn);
            if (mg) run_mmq(Wgu, pg > 0, igu, gmax, yg_.p, E / QK8, gu_.as<float>(), 2 * F);
            else mv_q8_items(Wgu, igu, gmax, yg_.p, E / QK8, gu_.as<float>(), 2 * F, st_);
            k_situ<<<dim3(nb(F), nrmax), 256, 0, st_>>>(gu_.as<float>(), F, rexp, sgu, c.situ_beta, c.situ_linear_beta, nullptr, (Q8B *) q8h_.p, cn);
            if (md) run_mmq(Wdn, pd > 0, idn, dmax, q8h_.p, F / QK8, dn_.as<float>(), E);
            else mv_q8_items(Wdn, idn, dmax, q8h_.p, F / QK8, dn_.as<float>(), E, st_);
            k_moe_sum<<<dim3(nb(E), T), 256, 0, st_>>>(dn_.as<float>(), K, E, ids, wts, sdn, srow, out);
            return;
        }
        hids_.resize(ns);
        G9_CK(hipMemcpyAsync(hids_.data(), ids, (size_t) ns * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        std::vector<int> cnt(c.n_expert, 0), off(c.n_expert + 1, 0);
        for (int i = 0; i < ns; ++i) ++cnt[hids_[i]];
        for (int e = 0; e < c.n_expert; ++e) off[e + 1] = off[e] + (cnt[e] + PAD - 1) / PAD * PAD;
        const int nr = off[c.n_expert];
        if (nr > rows_max_) throw std::runtime_error("inkling: moe rows");
        // host layout: [row -> token][row -> expert][slot -> row][gate_up items][down items] (items: int pairs)
        hrow_tok_.assign((size_t) 2 * rows_max_ + ns + 4 * rows_max_, 0);
        int * h_tok = hrow_tok_.data(), * h_exp = h_tok + rows_max_, * h_srow = h_exp + rows_max_, * h_igu = h_srow + ns, * h_idn = h_igu + 2 * rows_max_;
        std::vector<int> fill(off.begin(), off.end() - 1);
        for (int e = 0; e < c.n_expert; ++e) for (int r = off[e]; r < off[e + 1]; ++r) h_exp[r] = e;
        for (int i = 0; i < ns; ++i) { const int r = fill[hids_[i]]++; h_tok[r] = i / K; h_srow[i] = r; }
        int n_gu = 0, n_dn = 0;
        if (items)
            for (int e = 0; e < c.n_expert; ++e) {
                // MMQ items carry their row count (e | rows << 16); the items kernel's are ng / nd rows each
                for (int r = off[e], s = mg ? mg : ng; r < off[e + 1]; r += s) {
                    h_igu[2 * n_gu] = mg ? e | std::min(s, off[e + 1] - r) << 16 : e; h_igu[2 * n_gu + 1] = r; ++n_gu;
                }
                for (int r = off[e], s = md ? md : nd; r < off[e + 1]; r += s) {
                    h_idn[2 * n_dn] = md ? e | std::min(s, off[e + 1] - r) << 16 : e; h_idn[2 * n_dn + 1] = r; ++n_dn;
                }
            }
        int * d = rows_.as<int>();
        int * rtok = d, * rexp = d + rows_max_, * srow = rexp + rows_max_, * igu = srow + ns, * idn = igu + 2 * rows_max_;
        G9_CK(hipMemcpyAsync(d, h_tok, (size_t) (2 * rows_max_ + ns + 2 * rows_max_ + 2 * n_dn) * 4, hipMemcpyHostToDevice, st_));
        const int nwe = (int) (q8_bytes(E) / 4), nwf = (int) (q8_bytes(F) / 4);
        k_gather<<<nr, 256, 0, st_>>>((const uint32_t *) xq, rtok, nwe, (uint32_t *) yg_.p);
        // G9_INK_MMQ_CHECK=1 (debug): each MMQ result against the items kernel on the same inputs, all nr rows
        static const bool mmq_chk = getenv("G9_INK_MMQ_CHECK") != nullptr;
        auto mmq_check = [&](const DevMat & W, const char * name, const void * y, int64_t ys, const float * o, int64_t os, int n_it) {
            const int nt = mv_q8_items_nt(W);
            std::vector<int> it;
            for (int e = 0; e < c.n_expert; ++e) for (int r = off[e]; r < off[e + 1]; r += nt) { it.push_back(e); it.push_back(r); }
            const size_t nf = (size_t) nr * os;
            DevBuf di(it.size() * 4), ref(nf * 4);
            G9_CK(hipMemcpyAsync(di.p, it.data(), it.size() * 4, hipMemcpyHostToDevice, st_));
            mv_q8_items(W, di.as<int>(), (int) it.size() / 2, y, ys, ref.as<float>(), os, st_);
            std::vector<float> a(nf), bref(nf);
            G9_CK(hipMemcpyAsync(a.data(), o, nf * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipMemcpyAsync(bref.data(), ref.p, nf * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            float mdf = 0, mr = 0;
            size_t different = 0;
            for (int r = 0; r < nr; ++r)
                for (int64_t i = 0; i < W.L.N; ++i) {
                    const size_t k = (size_t) r * os + i;
                    different += !std::isfinite(a[k]) || !std::isfinite(bref[k]) ||
                                 std::memcmp(&a[k], &bref[k], sizeof(float)) != 0;
                    mdf = fmaxf(mdf, fabsf(a[k] - bref[k]));
                    mr = fmaxf(mr, fabsf(bref[k]));
                }
            fprintf(stderr, "mmq check blk %d %s (%s, T %d, %d rows, %d items): max diff %g (max %g), %zu differing floats\n",
                    blk, name, ggml_type_name(W.L.type), T, nr, n_it, mdf, mr, different);
        };
        if (mg) {
            run_mmq(Wgu, pg > 0, igu, n_gu, yg_.p, E / QK8, gu_.as<float>(), 2 * F);
            if (mmq_chk) mmq_check(Wgu, "gate_up", yg_.p, E / QK8, gu_.as<float>(), 2 * F, n_gu);
        }
        else if (items) mv_q8_items(Wgu, igu, n_gu, yg_.p, E / QK8, gu_.as<float>(), 2 * F, st_);
        else
            for (int e = 0; e < c.n_expert; ++e)
                if (cnt[e]) mv_q8(Wgu, e, (const char *) yg_.p + (size_t) off[e] * nwe * 4, E / QK8, gu_.as<float>() + (size_t) off[e] * 2 * F, 2 * F, cnt[e], st_);
        k_situ<<<dim3(nb(F), nr), 256, 0, st_>>>(gu_.as<float>(), F, rexp, sgu, c.situ_beta, c.situ_linear_beta, nullptr, (Q8B *) q8h_.p);
        if (md) {
            run_mmq(Wdn, pd > 0, idn, n_dn, q8h_.p, F / QK8, dn_.as<float>(), E);
            if (mmq_chk) mmq_check(Wdn, "down", q8h_.p, F / QK8, dn_.as<float>(), E, n_dn);
        }
        else if (items) mv_q8_items(Wdn, idn, n_dn, q8h_.p, F / QK8, dn_.as<float>(), E, st_);
        else
            for (int e = 0; e < c.n_expert; ++e)
                if (cnt[e]) mv_q8(Wdn, e, (const char *) q8h_.p + (size_t) off[e] * nwf * 4, F / QK8, dn_.as<float>() + (size_t) off[e] * E, E, cnt[e], st_);
        k_moe_sum<<<dim3(nb(E), T), 256, 0, st_>>>(dn_.as<float>(), K, E, ids, wts, sdn, srow, out);
        return;
    }
    // decode: the K experts at once, their ids read on the device (no host sync)
    if (!mv_q8_ids(Wgu, ids, K, xq, 0, gu_.as<float>(), 2 * F, st_)) throw std::runtime_error("inkling: no grouped kernel for gate_up");
    static const bool check = getenv("G9_INK_CHECK") != nullptr;   // debug: grouped vs one expert a launch
    if (check && n_past_ == 0) {
        int hid[32];
        std::vector<float> a((size_t) 2 * F), bref((size_t) 2 * F);
        DevBuf t((size_t) 2 * F * 4);
        G9_CK(hipMemcpyAsync(hid, ids, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        for (int z = 0; z < K; ++z) {
            mv_q8(Wgu, hid[z], xq, E / QK8, t.as<float>(), 2 * F, 1, st_);
            G9_CK(hipMemcpyAsync(bref.data(), t.p, (size_t) 2 * F * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipMemcpyAsync(a.data(), gu_.as<float>() + (size_t) z * 2 * F, (size_t) 2 * F * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            float md = 0, mr = 0;
            for (int i = 0; i < 2 * F; ++i) { md = fmaxf(md, fabsf(a[i] - bref[i])); mr = fmaxf(mr, fabsf(bref[i])); }
            fprintf(stderr, "check blk %d slot %d expert %d (%s %s): gate_up max diff %g (max %g)\n", blk, z, hid[z], ggml_type_name(Wgu.L.type),
                    Wgu.L.row ? "row" : "v4", md, mr);
        }
    }
    k_situ<<<dim3(nb(F), K), 256, 0, st_>>>(gu_.as<float>(), F, ids, sgu, c.situ_beta, c.situ_linear_beta, check ? hh_.as<float>() : nullptr,
                                           (Q8B *) q8h_.p);
    if (!mv_q8_ids(Wdn, ids, K, q8h_.p, F / QK8, dn_.as<float>(), E, st_)) throw std::runtime_error("inkling: no grouped kernel for down");
    if (check && n_past_ == 0) {
        int hid[32];
        std::vector<float> a(E), bref(E);
        DevBuf t((size_t) E * 4), tq(q8_bytes(F) + 64);
        G9_CK(hipMemcpyAsync(hid, ids, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        for (int z = 0; z < K; ++z) {
            quantize_q8_1(hh_.as<float>() + (size_t) z * F, tq.p, F, 1, st_);
            mv_q8(Wdn, hid[z], tq.p, F / QK8, t.as<float>(), E, 1, st_);
            G9_CK(hipMemcpyAsync(bref.data(), t.p, (size_t) E * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipMemcpyAsync(a.data(), dn_.as<float>() + (size_t) z * E, (size_t) E * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            float md = 0, mr = 0;
            for (int i = 0; i < E; ++i) { md = fmaxf(md, fabsf(a[i] - bref[i])); mr = fmaxf(mr, fabsf(bref[i])); }
            fprintf(stderr, "check blk %d slot %d expert %d (%s): down max diff %g (max %g)\n", blk, z, hid[z], ggml_type_name(Wdn.L.type), md, mr);
        }
    }
    const PendMoe m{dn_.as<float>(), ids, wts, sdn, K, out};
    if (moesf_ && convf_ && nt_ == 1 && !check) pmoe_ = m;   // decode: left for the post conv (see conv)
    else moe_sum(m);
}

// one visit: the stream curp_ in and out (pool rows). blocks_ / the pool are managed by forward().
void Inkling::layer(int vi, const float * const * msgs) {
    const InklingConfig & c = c_;
    Visit & vs = vis_[vi];
    const int b = vs.block, E = c.n_embd, H = c.n_head[b], HK = c.n_head_kv[b], D = c.head_dim, CK = HK * D, T = nt_;
    const size_t TE = (size_t) T * E;
    const std::string p = "blk." + std::to_string(b) + ".";
    std::vector<const float *> & blocks = blocks_;
    const float * inp = curp_;   // inpSA: pool rows, never rewritten this chunk (they may become a block state)
    // attention inputs
    const float * in[3] = {inp, inp, inp};
    float * in3 = in3_.as<float>();
    if (b == 0) flush();
    if (b > 0) {
        const int nq = vs.swa ? 1 : 3;
        std::vector<const float *> st = blocks; st.push_back(inp);
        attn_res(st, V(p + "attn_res_query.weight"), nq, in3);
        for (int j = 0; j < 3; ++j) in[j] = in3 + (vs.swa ? 0 : j) * TE;
    }
    float * xn = xn3_.as<float>();
    if (msgs) {
        // q, k, v controls in one launch pair
        const std::string pre[3] = {p + "loop_q_ctrl_", p + "loop_k_ctrl_", p + "loop_v_ctrl_"};
        float * cx = ctl3_.as<float>();   // not xn: the multi-block norms below must not run in place
        float * outs[3] = {cx, cx + TE, cx + 2 * TE};
        control(3, in, msgs, pre, outs);
        for (int j = 0; j < 3; ++j) in[j] = outs[j];
    }
    // the norms, fp32 (for the fp32 projections) and q8_1 (for the quantized ones), one launch
    const int nr = vs.swa && !msgs ? 1 : 3;
    const float * nw[3];
    if (vs.swa) nw[0] = nw[1] = nw[2] = V(p + "attn_norm.weight");
    else { nw[0] = V(p + "attn_q_inp_norm.weight"); nw[1] = V(p + "attn_k_inp_norm.weight"); nw[2] = V(p + "attn_v_inp_norm.weight"); }
    rms_q8(nr, in, nw, xn, q8n_.p);
    const size_t qr = (size_t) T * (E / QK8) * Q8_BYTES;   // q8_1 bytes of one norm output
    const float * xq = xn, * xk = nr == 3 ? xn + TE : xn, * xv = nr == 3 ? xn + 2 * TE : xn;
    const char * qb = (const char *) q8n_.p;
    const void * qq = qb, * qk = nr == 3 ? qb + qr : qb, * qv = nr == 3 ? qb + 2 * qr : qb;
    // projections ([T] rows)
    float * q = q_.as<float>(), * rr = rr_.as<float>();
    if (c.rel_length > 64 || D != 128) throw std::runtime_error("inkling: k_qr / k_kv sizes");
    const bool fz = fuse_ && T == 1;
    // G9_INK_QUAD (default 1): the q, gate, k and v matvecs in one launch; 0: the two pair launches
    static const bool quad = !getenv("G9_INK_QUAD") || atoi(getenv("G9_INK_QUAD")) != 0;
    const DevMat * qW[4] = {&M(p + "attn_q.weight"), &M(p + "attn_gate.weight"), &M(p + "attn_k.weight"), &M(p + "attn_v.weight")};
    const void * qY[4] = {qq, qq, qk, qv};
    float * qO[4] = {q, gate_.as<float>(), kc_.as<float>(), vc_.as<float>()};
    const float * dk = vs.swa ? nullptr : dk_.as<float>(), * dv = vs.swa ? nullptr : dv_.as<float>();
    static const bool fp32_multi = !getenv("G9_INK_MVMULTI") || atoi(getenv("G9_INK_MVMULTI")) != 0;   // 0: a launch each (A/B)
    // G9_INK_QUADF (default 1): the fp32 jobs in the quad launch
    static const bool quadf = !getenv("G9_INK_QUADF") || atoi(getenv("G9_INK_QUADF")) != 0;
    F32Jobs J{};
    J.K = E;
    {
        auto add = [&](const float * W, int N, const float * x, float * y) {
            J.W[J.nj] = W; J.x[J.nj] = x; J.y[J.nj] = y; J.n0[J.nj + 1] = J.n0[J.nj] + N; ++J.nj;
        };
        add(V(p + "attn_rel.weight"), H * c.rel_length, xq, rr);
        add(V(p + "attn_sink_proj.weight"), H, xq, sink_.as<float>());
        if (!vs.swa) {
            add(V(p + "attn_k_conv_proj.weight"), c.l_cache * HK, xk, dk_.as<float>());
            add(V(p + "attn_v_conv_proj.weight"), c.l_cache * HK, xv, dv_.as<float>());
        }
    }
    // decode_batch (G9_INK_BQUAD = most columns, default 4; 0 off): the quad launch over the T columns (each column's sums
    // the single path's), k_kvqr over the columns. Measured (inkbatch-test): B 2 136.6 -> 143.8, 4 170.3 -> 176.5,
    // 8 213.5 -> 202.2 tok/s (the NT 8 quad slower than fastn), hence 4
    static const int bqmax = getenv("G9_INK_BQUAD") ? atoi(getenv("G9_INK_BQUAD")) : 4;
    const bool bquad = bqmax > 0 && T <= bqmax;
    const bool fq = fz || (bat_ && bquad);
    const bool qf = fq && quad && quadf && fp32_multi && E >= 1024;
    bool fdone = false;
    if (gpf_) {   // prefill: matrices of one input in one fp16 GEMM
        if (nr == 1) gemm_->run_multi(qW, 4, xq, E, qO, T);
        else {
            gemm_->run_multi(qW, 2, xq, E, qO, T);
            gemm_->run(*qW[2], xk, E, qO[2], CK, T);
            gemm_->run(*qW[3], xv, E, qO[3], CK, T);
        }
    }
    else if (fq && quad && mv_q8_quad(qW, qY, qO, st_, qf ? &J : nullptr, T)) fdone = qf;
    else {
        if (!(fz && mv_q8_pair(M(p + "attn_q.weight"), qq, q, M(p + "attn_gate.weight"), qq, gate_.as<float>(), st_))) {
            mvq(M(p + "attn_q.weight"), xq, qq, q);
            mvq(M(p + "attn_gate.weight"), xq, qq, gate_.as<float>());
        }
        if (!(fz && mv_q8_pair(M(p + "attn_k.weight"), qk, kc_.as<float>(), M(p + "attn_v.weight"), qv, vc_.as<float>(), st_))) {
            mvq(M(p + "attn_k.weight"), xk, qk, kc_.as<float>());
            mvq(M(p + "attn_v.weight"), xv, qv, vc_.as<float>());
        }
    }
    if (fdone) {
    } else if (T == 1 && E >= 1024 && fp32_multi) {   // the small fp32 projections in one launch
        MvJobs Mj{};
        for (int i = 0; i < J.nj; ++i) { Mj.W[i] = J.W[i]; Mj.x[i] = J.x[i]; Mj.y[i] = J.y[i]; Mj.n0[i + 1] = J.n0[i + 1]; }
        Mj.nj = J.nj;
        k_mv_f32_multi<<<Mj.n0[Mj.nj], 256, 0, st_>>>(Mj, E);
    } else {
        mvd(V(p + "attn_rel.weight"), E, H * c.rel_length, xq, rr);
        mvd(V(p + "attn_sink_proj.weight"), E, H, xq, sink_.as<float>());
        if (!vs.swa) {
            mvd(V(p + "attn_k_conv_proj.weight"), E, c.l_cache * HK, xk, dk_.as<float>());
            mvd(V(p + "attn_v_conv_proj.weight"), E, c.l_cache * HK, xv, dv_.as<float>());
        }
    }
    // the conv states live in separate [3][C] slabs: k | v | attn out | ffn out
    // slots: the current slot's state; decode_batch: slot 0's, each kernel adds its column's slot (bs)
    float * cs = vs.conv.as<float>() + (bat_ && !seq_ ? 0 : (size_t) slot_ * convn_);
    __half * kcache = (__half *) ((char *) vs.k.p + (bat_ ? 0 : slot_ * vs.kvb)), * vcache = (__half *) ((char *) vs.v.p + (bat_ ? 0 : slot_ * vs.kvb));
    const DStepSlot * bs = bat_ ? step_.dev()->s : nullptr;
    const int64_t kvs = (int64_t) (vs.kvb / 2);
    float * sk = cs, * sv = cs + 3 * CK, * sa = cs + 6 * CK, * sf = cs + 6 * CK + 3 * E;
    const int pos0 = n_past_;
    const int ext = vs.swa ? c.n_swa : c.rel_extent;
    if (!bat_ && !vs.swa && pos0 + T > vs.kv_rows) throw std::runtime_error("inkling: context full");
    // K / V: conv (+ dynamic taps), K clip / V rms norm, into the f16 (or q8_0) cache; q clip (x tau); r clip (x tau) + the table
    const float cscale = 1.0f / sqrtf((dk ? 2.0f : 1.0f) * c.l_cache + 1.0f);
    const int ring = vs.swa ? vs.kv_rows : 0;
    if (seq_) {   // verify_seq: the columns are one sequence, K / V as prefill writes them (k_qr below takes the positions from the step)
        __half * kcs = (__half *) ((char *) vs.k.p + slot_ * vs.kvb), * vcs = (__half *) ((char *) vs.v.p + slot_ * vs.kvb);
        if (!vs.swa && pos0 + T > vs.kv_rows) throw std::runtime_error("inkling: context full");
        auto * kkv = kvq_ ? k_kv_n<true> : k_kv_n<false>;
        kkv<<<dim3(2 * HK, T), 128, 0, st_>>>(kc_.as<float>(), vc_.as<float>(), V(p + "attn_k_conv.weight"), V(p + "attn_v_conv.weight"), sk, sv, HK,
                                              dk, dv, cscale, c.qk_clip, c.eps, kcs, vcs, pos0, ring, vs.kv_rows);
        seq_note(kc_.as<float>(), sk, CK); seq_note(vc_.as<float>(), sv, CK);
        k_conv_shift<<<nb(CK), 256, 0, st_>>>(kc_.as<float>(), T, sk, CK);
        k_conv_shift<<<nb(CK), 256, 0, st_>>>(vc_.as<float>(), T, sv, CK);
    } else if (bat_ && bquad) {   // decode_batch: k_kvqr over the columns (k_kv's and k_qr's bodies, a column each)
        auto * kkv = kvq_ ? k_kvqr<true> : k_kvqr<false>;
        kkv<<<dim3(2 * HK + 2 * H, T), 128, 0, st_>>>(kc_.as<float>(), vc_.as<float>(), V(p + "attn_k_conv.weight"), V(p + "attn_v_conv.weight"), sk, sv, HK,
            dk, dv, cscale, c.qk_clip, c.eps, kcache, vcache, pos0, ring, vs.kv_rows, T, nullptr, q, V(p + "attn_q_clip.weight"), rr,
            V(p + "attn_rel_clip.weight"), c.rel_length, c.rel_clip, vs.swa ? nullptr : taus_.as<float>(), V(p + "attn_rel_bias.weight"), ext,
            tbl_.as<float>(), H, bs, (int64_t) convn_, kvs);
    } else if (bat_) {   // decode_batch: a block a (kv head, K or V) and column
        auto * kkv = kvq_ ? k_kv<true> : k_kv<false>;
        kkv<<<dim3(2 * HK, T), 128, 0, st_>>>(kc_.as<float>(), vc_.as<float>(), V(p + "attn_k_conv.weight"), V(p + "attn_v_conv.weight"), sk, sv, HK,
                                              dk, dv, cscale, c.qk_clip, c.eps, kcache, vcache, pos0, ring, vs.kv_rows, T, nullptr, bs,
                                              (int64_t) convn_, kvs);
    } else if (T > 1) {   // prefill: the tokens in parallel, then the state shifts
        auto * kkv = kvq_ ? k_kv_n<true> : k_kv_n<false>;
        kkv<<<dim3(2 * HK, T), 128, 0, st_>>>(kc_.as<float>(), vc_.as<float>(), V(p + "attn_k_conv.weight"), V(p + "attn_v_conv.weight"), sk, sv, HK,
                                              dk, dv, cscale, c.qk_clip, c.eps, kcache, vcache, pos0, ring, vs.kv_rows);
        k_conv_shift<<<nb(CK), 256, 0, st_>>>(kc_.as<float>(), T, sk, CK);
        k_conv_shift<<<nb(CK), 256, 0, st_>>>(vc_.as<float>(), T, sv, CK);
    } else if (fz) {
        auto * kkv = kvq_ ? k_kvqr<true> : k_kvqr<false>;
        kkv<<<2 * HK + 2 * H, 128, 0, st_>>>(kc_.as<float>(), vc_.as<float>(), V(p + "attn_k_conv.weight"), V(p + "attn_v_conv.weight"), sk, sv, HK,
            dk, dv, cscale, c.qk_clip, c.eps, kcache, vcache, pos0, ring, vs.kv_rows, T, dpos_, q, V(p + "attn_q_clip.weight"), rr,
            V(p + "attn_rel_clip.weight"), c.rel_length, c.rel_clip, vs.swa ? nullptr : taus_.as<float>(), V(p + "attn_rel_bias.weight"), ext,
            tbl_.as<float>(), H, nullptr, 0, 0);
    } else {
        auto * kkv = kvq_ ? k_kv<true> : k_kv<false>;
        kkv<<<2 * HK, 128, 0, st_>>>(kc_.as<float>(), vc_.as<float>(), V(p + "attn_k_conv.weight"), V(p + "attn_v_conv.weight"), sk, sv, HK, dk, dv,
                                     cscale, c.qk_clip, c.eps, kcache, vcache, pos0, ring, vs.kv_rows, T, dpos_, nullptr, 0, 0);
    }
    // G9_INK_RTBL (default 1): prefill, the table by k_rtbl (k_qr's sums, 8 tokens a block); 0: k_qr's table
    static const bool rtb = !getenv("G9_INK_RTBL") || atoi(getenv("G9_INK_RTBL")) != 0;
    const bool rt = T > 1 && !bat_ && !fz && rtb && c.rel_length % 4 == 0 && c.rel_length <= 64 && (uintptr_t) V(p + "attn_rel_bias.weight") % 16 == 0;
    if (!fz && !(bat_ && bquad && !seq_)) k_qr<<<dim3(2 * H, T), 128, 0, st_>>>(q, V(p + "attn_q_clip.weight"), c.qk_clip, rr, V(p + "attn_rel_clip.weight"), c.rel_length, c.rel_clip,
                                          vs.swa ? nullptr : taus_.as<float>(), V(p + "attn_rel_bias.weight"), ext, pos0, tbl_.as<float>(), H, dpos_,
                                          rt ? rvb_.as<float>() : nullptr, bs);
    if (rt) k_rtbl<<<dim3(H, (T + 7) / 8), 256, 0, st_>>>(rvb_.as<float>(), V(p + "attn_rel_bias.weight"), c.rel_length, ext, pos0, T, H,
                                                     tbl_.as<float>());
    const DevMat & Wo = M(p + "attn_output.weight");
    const bool aq = fz && Wo.quant();   // k_attn writes the q8_1 input of attn_output too
    // SWA layers keep at most n_swa keys: split only when that is above the threshold
    const int nsp = T == 1 && asplit_ && (!vs.swa || c.n_swa > att_smin_) ? att_sp_ : 1;
    // prefill, f16 cache, 3 q heads a kv head: k_attn_pf (a block 8 tokens of a kv head, 32-key tiles through LDS; q.k in
    // f16 dot2). Measured (attnlab, 128 / 512 tokens): 2.3x / 3.5x the k_attn grid (H, T) on SWA layers, 2.4x / 3.9x on
    // full ones at 6K. Changes the sums (q rounded to f16): KLD-gated. G9_INK_PFA=0: k_attn.
    static const bool pfa = !getenv("G9_INK_PFA") || atoi(getenv("G9_INK_PFA")) != 0;
    if (T > 1 && !bat_ && pfa && kvq_ == 0 && !aq && H == 3 * HK) {
        k_attn_pf<8, 32><<<dim3(HK, (T + 7) / 8), 256, 0, st_>>>(q, kcache, vcache, H, T, pos0, vs.swa ? c.n_swa : 0, ring,
                                                         vs.kv_rows, tbl_.as<float>(), ext, sink_.as<float>(), 1.0f / sqrtf((float) D),
                                                         gate_.as<float>(), att_.as<float>());
    } else if (T == 1 && dsl_ && kvq_ == 0 && H == 3 * HK && D == 128) {
        // decode: k_attn_dec, a grid of the most splits the layer can use (the window layers keep at most n_swa keys)
        const int ns = dec_ns(vs.swa ? c.n_swa : 1 << 30);
        k_attn_dec<64><<<dim3(HK, ns), 256, 0, st_>>>(q, kcache, vcache, pos0, vs.swa ? c.n_swa : 0, ring, vs.kv_rows,
                                                    tbl_.as<float>(), ext, 1.0f / sqrtf((float) D), sink_.as<float>(), gate_.as<float>(),
                                                    att_.as<float>(), aq ? (Q8B *) q8_.p : nullptr, apart_.as<float>(), (unsigned *) acnt_.p, dpos_);
    } else if (bat_) {
        // decode_batch: each column through the kernel decode would run at its position (forward / launch_decode):
        // past damin keys k_attn_dec (f16 cache, 3 q heads a kv head), else past smin the split k_attn, else k_attn
        static const bool da = !getenv("G9_INK_DA") || atoi(getenv("G9_INK_DA")) != 0;
        static const int damin = getenv("G9_INK_DA_MIN") ? atoi(getenv("G9_INK_DA_MIN")) : 384;
        const bool dec_ok = da && kvq_ == 0 && c.head_dim == 128 && H == 3 * HK && D == 128;
        const int dlo = dec_ok ? damin : INT_MAX;
        const bool sp_ok = att_sp_ > 1 && (!vs.swa || c.n_swa > att_smin_);
        const int slo = sp_ok ? att_smin_ : INT_MAX;
        const float sc = 1.0f / sqrtf((float) D);
        if (dec_ok)
            k_attn_dec<64><<<dim3(HK, dec_ns(vs.swa ? c.n_swa : 1 << 30), T), 256, 0, st_>>>(q, kcache, vcache, pos0, vs.swa ? c.n_swa : 0, ring,
                vs.kv_rows, tbl_.as<float>(), ext, sc, sink_.as<float>(), gate_.as<float>(), att_.as<float>(), nullptr, apart_.as<float>(),
                (unsigned *) acnt_.p, nullptr, bs, kvs, dlo);
        if (sp_ok)
            attn_kernel<true>(kvq_, true)<<<dim3(H, T, att_sp_), 256, 0, st_>>>(q, kcache, vcache, HK, H / HK, pos0, vs.swa ? c.n_swa : 0, ring,
                vs.kv_rows, tbl_.as<float>(), ext, sink_.as<float>(), sc, gate_.as<float>(), att_.as<float>(), nullptr, nullptr, att_smin_,
                apart_.as<float>(), (unsigned *) acnt_.p, bs, kvs, dlo, slo);
        attn_kernel<false>(kvq_, true)<<<dim3(H, T, 1), 256, 0, st_>>>(q, kcache, vcache, HK, H / HK, pos0, vs.swa ? c.n_swa : 0, ring,
            vs.kv_rows, tbl_.as<float>(), ext, sink_.as<float>(), sc, gate_.as<float>(), att_.as<float>(), nullptr, nullptr, att_smin_,
            apart_.as<float>(), (unsigned *) acnt_.p, bs, kvs, dlo, slo);
    } else {
    auto * katt = nsp > 1 ? attn_kernel<true>(kvq_, true) : attn_kernel<false>(kvq_, T == 1);
    katt<<<dim3(H, T, nsp), 256, 0, st_>>>(q, kcache, vcache, HK, H / HK, pos0, vs.swa ? c.n_swa : 0, ring, vs.kv_rows,
                                        tbl_.as<float>(), ext, sink_.as<float>(), 1.0f / sqrtf((float) D), gate_.as<float>(), att_.as<float>(), dpos_,
                                        aq ? (Q8B *) q8_.p : nullptr, att_smin_, apart_.as<float>(), (unsigned *) acnt_.p, nullptr, 0, 0, 0);
    }
    if (aq) mv_q8(Wo, 0, q8_.p, Wo.L.K / QK8, ao_.as<float>(), Wo.L.N, 1, st_);
    else if (gpf_) gemm_->run(Wo, att_.as<float>(), Wo.L.K, ao_.as<float>(), Wo.L.N, T);
    else mvx(Wo, att_.as<float>(), ao_.as<float>());
    // post conv + residual: a block's first layer restarts the stream (its input joins the blocks)
    const bool restart = b % c.attn_res_block == 0;
    if (restart) blocks.push_back(inp);
    float * rk = pool_new();
    conv(ao_.as<float>(), V(p + "attn_post_conv.weight"), sa, E, nullptr, 1, rk, restart ? nullptr : inp);
    // MoE
    std::vector<const float *> st = blocks; st.push_back(rk);
    float * mi = xm_.as<float>();
    attn_res(st, V(p + "ffn_res_query.weight"), 1, mi);
    if (msgs) {
        const std::string pre = p + "loop_ffn_ctrl_";
        const float * xs[1] = {mi}, * ms[1] = {msgs[3]};
        float * os[1] = {ctl_.as<float>()};
        control(1, xs, ms, &pre, os);
        mi = ctl_.as<float>();
    }
    float * xf = inp_.as<float>();
    const float * mis[1] = {mi}, * fw[1] = {V(p + "ffn_norm.weight")};
    rms_q8(1, mis, fw, xf, q8n_.p);
    moe(b, xf, q8n_.p, moe_.as<float>());
    float * out = pool_new();
    conv(moe_.as<float>(), V(p + "ffn_post_conv.weight"), sf, E, nullptr, 1, out, rk);
    curp_ = out;
}

const float * Inkling::forward(const int * toks, int nt, bool all) {
    if (all && nt > 1 && !o_.all_logits) throw std::runtime_error("inkling: forward(all) of several tokens needs InkOptions.all_logits");
    const InklingConfig & c = c_;
    const int E = c.n_embd;
    if (nt < 1 || nt > T_) throw std::runtime_error("inkling: forward of 1 .. n_ubatch tokens");
    if (n_past_ + nt > o_.n_ctx) throw std::runtime_error("inkling: context full");
    // decode: one graph launch (dgraph.h, captured on the first decode of each variant). G9_GRAPH=0 (all engines) or
    // G9_INK_GRAPH=0: the kernels one by one (A/B)
    const bool use_graph = ink_graphs();
    if (nt == 1 && !all && chain_ && !img_rows_) {   // the step embeds on the device: only {token, position} goes up (DStepBuf::set:
        // a kernel; an 8-byte host-to-device copy is not ordered before the replay's first kernel on ROCm)
        step_.set(st_, 0, toks[0], n_past_);
        launch_decode();
        n_past_ += 1;
        nt_ = 1;
        return logit_.as<float>();
    }
    for (int t = 0; t < nt; ++t) {
        if (img_rows_ && img_rows_[t]) std::memcpy(hrow_.data() + (size_t) t * E, img_rows_[t], (size_t) E * 4);
        else embed_row(f_, *emb_, toks[t], hrow_.data() + (size_t) t * E);
    }
    asplit_ = nt == 1 && !all && att_sp_ > 1 && n_past_ + 1 > att_smin_;
    // k_attn_dec (G9_INK_DA, default 1; graph 2) past G9_INK_DA_MIN keys (default 384): below it k_attn is as fast or
    // faster in the engine (UD tg128: short prompt 84.4 vs 83.3, 319-token 81.1 vs 81.0, 786-token 75.8 vs 78.9 tok/s)
    static const bool da = !getenv("G9_INK_DA") || atoi(getenv("G9_INK_DA")) != 0;
    static const int damin = getenv("G9_INK_DA_MIN") ? atoi(getenv("G9_INK_DA_MIN")) : 384;
    dsl_ = nt == 1 && !all && da && kvq_ == 0 && c.head_dim == 128 && n_past_ + 1 > damin;
    if (nt == 1 && !all && use_graph && !img_rows_) {
        std::memcpy(hrow_.data() + E, &n_past_, sizeof(int));
        G9_CK(hipMemcpyAsync(stg_.p, hrow_.data(), (size_t) (E + 1) * 4, hipMemcpyHostToDevice, st_));
        const int gi = dsl_ ? 2 : asplit_ ? 1 : 0;
        dpos_ = (const int *) (stg_.as<float>() + E);
        dg_.launch(DGraphs::key(1, gi + 16 * slot_), st_, [&] { run(stg_.as<float>(), 1, false); });
        dpos_ = nullptr;
    } else {
        // An unaligned 1024 x 2304 prefill can register 2305 host pages, independently
        // of the embedding table. Keep the small decode path as a single async copy.
        const size_t bytes = (size_t) nt * E * 4;
        if (bytes > 64 * 1024) upload_pageable(inp_.p, hrow_.data(), bytes, st_);
        else G9_CK(hipMemcpyAsync(inp_.p, hrow_.data(), bytes, hipMemcpyHostToDevice, st_));
        run(inp_.as<float>(), nt, all);
    }
    n_past_ += nt;
    nt_ = all ? nt : 1;
    return logit_.as<float>();
}

const float * Inkling::forward_rows(const int * toks, const float * const * rows, int nt) {
    img_rows_ = rows;
    try { forward(toks, nt, false); } catch (...) { img_rows_ = nullptr; throw; }
    img_rows_ = nullptr;
    return logit_.as<float>();
}

void Inkling::launch_decode() {
    const InklingConfig & c = c_;
    static const bool da = !getenv("G9_INK_DA") || atoi(getenv("G9_INK_DA")) != 0;
    static const int damin = getenv("G9_INK_DA_MIN") ? atoi(getenv("G9_INK_DA_MIN")) : 384;
    asplit_ = att_sp_ > 1 && n_past_ + 1 > att_smin_;
    dsl_ = da && kvq_ == 0 && c.head_dim == 128 && n_past_ + 1 > damin;
    const int gi = dsl_ ? 2 : asplit_ ? 1 : 0;
    auto step = [&] {   // the whole step: embed step_'s token, the layers, the argmax into step_ (next token, position)
        k_embed_q8<<<1, 256, 0, st_>>>((const uint8_t *) emb_dev_.p, (int64_t) ggml_row_size(emb_->type, emb_->ne[0]),
                                       step_.tok(), stg_.as<float>(), c.n_embd);
        run(stg_.as<float>(), 1, false);
    };
    dpos_ = step_.pos();   // the position from the step struct
    if (ink_graphs()) dg_.launch(DGraphs::key(1, 8 + gi + 16 * slot_), st_, step);
    else step();
    dpos_ = nullptr;
}

const float * Inkling::decode_batch(const int * slots, const int * toks, int B) {
    if (B < 1 || B > 8 || B > S_ || B > T_) throw std::runtime_error("inkling: decode_batch of 1 .. min(8, n_slots) columns");
    if (B == 1) {   // the single-sequence decode of that slot
        const int old = slot_;
        use_slot(slots[0]);
        const float * r = forward(toks, 1, false);
        use_slot(old);
        return r;
    }
    const InklingConfig & c = c_;
    const int E = c.n_embd;
    npast_[slot_] = n_past_;
    int pos[8];
    for (int b = 0; b < B; ++b) {
        if (slots[b] < 0 || slots[b] >= S_) throw std::runtime_error("inkling: slot out of range");
        for (int a = 0; a < b; ++a) if (slots[a] == slots[b]) throw std::runtime_error("inkling: decode_batch slots must differ");
        pos[b] = npast_[slots[b]];
        if (pos[b] + 1 > o_.n_ctx) throw std::runtime_error("inkling: context full");
    }
    step_.set_n(st_, B, toks, pos, slots);
    flush();
    bat_ = true; asplit_ = false; dsl_ = false;
    try {
        if (chain_) {   // the rows embedded on the device from the step struct: one graph a B
            auto step = [&] {
                for (int b = 0; b < B; ++b)
                    k_embed_q8<<<1, 256, 0, st_>>>((const uint8_t *) emb_dev_.p, (int64_t) ggml_row_size(emb_->type, emb_->ne[0]), step_.tok(b),
                                                   stg_.as<float>() + (size_t) b * E, E);
                run(stg_.as<float>(), B, false);
            };
            if (ink_graphs()) dg_.launch(DGraphs::key(B, 0), st_, step);
            else step();
        } else {
            for (int b = 0; b < B; ++b) embed_row(f_, *emb_, toks[b], hrow_.data() + (size_t) b * E);
            G9_CK(hipMemcpyAsync(inp_.p, hrow_.data(), (size_t) B * E * 4, hipMemcpyHostToDevice, st_));
            run(inp_.as<float>(), B, false);
        }
    } catch (...) { bat_ = false; throw; }
    bat_ = false;
    for (int b = 0; b < B; ++b) npast_[slots[b]] += 1;
    n_past_ = npast_[slot_];
    nt_ = B; all_ = true;
    return logit_.as<float>();
}

const float * Inkling::verify_seq(const int * toks, int T) {
    if (T < 2 || T > 8 || T > C_ || T > T_ || o_.n_verify < T) throw std::runtime_error("inkling: verify_seq of 2 .. n_verify tokens");
    if (n_past_ + T > o_.n_ctx) throw std::runtime_error("inkling: context full");
    if (!chain_) throw std::runtime_error("inkling: verify_seq needs the device embedding");
    const InklingConfig & c = c_;
    const int E = c.n_embd;
    flush();
    const size_t cb = convn_ * 4;
    if (!cbak_.p) { cbak_.alloc(vis_.size() * cb); chist_.alloc(vis_.size() * cb / 3 * 8); }
    sconv_.clear(); chist_n_ = 0;
    for (size_t v = 0; v < vis_.size(); ++v)
        G9_CK(hipMemcpyAsync((char *) cbak_.p + v * cb, (char *) vis_[v].conv.p + slot_ * cb, cb, hipMemcpyDeviceToDevice, st_));
    int pos[8], kv[8];
    for (int t = 0; t < T; ++t) { pos[t] = n_past_ + t; kv[t] = slot_; }
    step_.set_n(st_, T, toks, pos, kv);
    bat_ = true; seq_ = true; asplit_ = false; dsl_ = false;
    try {
        for (int t = 0; t < T; ++t)
            k_embed_q8<<<1, 256, 0, st_>>>((const uint8_t *) emb_dev_.p, (int64_t) ggml_row_size(emb_->type, emb_->ne[0]), step_.tok(t),
                                           stg_.as<float>() + (size_t) t * E, E);
        run(stg_.as<float>(), T, false);
    } catch (...) { bat_ = false; seq_ = false; throw; }
    bat_ = false; seq_ = false;
    n_past_ += T; npast_[slot_] = n_past_;
    vt_ = T;
    nt_ = T; all_ = true;
    return logit_.as<float>();
}

void Inkling::seq_note(const float * x, float * st, int C) {
    const size_t n = (size_t) nt_ * C;
    if (chist_n_ + n > chist_.n / 4) throw std::runtime_error("inkling: verify_seq history full");
    G9_CK(hipMemcpyAsync(chist_.as<float>() + chist_n_, x, n * 4, hipMemcpyDeviceToDevice, st_));
    sconv_.push_back({chist_n_, st, C});
    chist_n_ += n;
}

void Inkling::verify_keep(int n) {
    if (!vt_ || n < 1 || n > vt_) throw std::runtime_error("inkling: verify_keep of 1 .. T tokens after a verify_seq");
    if (n < vt_) {
        const size_t cb = convn_ * 4;
        for (size_t v = 0; v < vis_.size(); ++v)
            G9_CK(hipMemcpyAsync((char *) vis_[v].conv.p + slot_ * cb, (char *) cbak_.p + v * cb, cb, hipMemcpyDeviceToDevice, st_));
        for (const SeqConv & c : sconv_) k_conv_shift<<<nb(c.C), 256, 0, st_>>>(chist_.as<float>() + c.off, n, c.st, c.C);
        n_past_ -= vt_ - n; npast_[slot_] = n_past_;
    }
    vt_ = 0;
}

void Inkling::topk_rows(int B, int K, int32_t * ids, float * vals) {
    if (K < 1 || K > 64 || B < 1 || B > C_) throw std::runtime_error("inkling: topk_rows sizes");
    const int n = c_.n_vocab_unpadded, nb = (n + 4095) / 4096, m = nb * K;
    if (!tkh_) {
        tkv_.alloc((size_t) 8 * 2 * nb * 64 * 4 + 1024); tki_.alloc((size_t) 8 * 2 * nb * 64 * 4 + 1024);
        G9_CK(hipHostMalloc((void **) &tkh_, 8 * 128 * 4, hipHostMallocDefault));
    }
    // Keep the B candidate rows contiguous. The final B x K winners
    // fit in each half of the existing 8 x 128 host buffer.
    float * cv = tkv_.as<float>(), * fv = cv + B * m;
    int * ci = tki_.as<int>(), * fi = ci + B * m;
    k_topk<4><<<dim3(nb, B), 1024, 0, st_>>>(logit_.as<float>(), nullptr, n, K, cv, ci, c_.n_vocab, m);
    if (nb <= 64 && K >= 16) k_merge64<<<B, 256, 0, st_>>>(cv, ci, nb, K, fv, fi);
    else if (m <= 4096) k_topk<4><<<dim3(1, B), 1024, 0, st_>>>(cv, ci, m, K, fv, fi, m, K);
    else k_topk<16><<<dim3(1, B), 1024, 0, st_>>>(cv, ci, m, K, fv, fi, m, K);
    G9_CK(hipMemcpyAsync(tkh_, fv, B * K * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(tkh_ + 512, fi, B * K * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    memcpy(vals, tkh_, B * K * 4); memcpy(ids, tkh_ + 512, B * K * 4);
}

void Inkling::decode_next() {
    if (!chain_) throw std::runtime_error("inkling: decode_next needs the greedy chain");
    if (n_past_ + 1 > o_.n_ctx) throw std::runtime_error("inkling: context full");
    launch_decode();
    n_past_ += 1;
    nt_ = 1;
    all_ = false;
}

void Inkling::argmax_async(int slot) {
    G9_CK(hipMemcpyAsync(hst_ + (slot & 3), step_.tok(), 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipEventRecord(ev_[slot & 3], st_));
}

void Inkling::topk_to_host(int K, int32_t * ids, float * vals) {
    if (K < 1 || K > 64) throw std::runtime_error("inkling: top-k 1 .. 64");
    const int n = c_.n_vocab_unpadded, nb = (n + 4095) / 4096, m = nb * K;
    if (!tkh_) {
        tkv_.alloc((size_t) 8 * 2 * nb * 64 * 4 + 1024); tki_.alloc((size_t) 8 * 2 * nb * 64 * 4 + 1024);
        G9_CK(hipHostMalloc((void **) &tkh_, 8 * 128 * 4, hipHostMallocDefault));
    }
    const float * src = logit_.as<float>() + (size_t) (all_ ? nt_ - 1 : 0) * c_.n_vocab;
    float * cv = tkv_.as<float>(); int * ci = (int *) tki_.p;
    k_topk<4><<<nb, 1024, 0, st_>>>(src, nullptr, n, K, cv, ci);
    float * fv = cv + m; int * fi = ci + m;
    if (m <= 4096) k_topk<4><<<1, 1024, 0, st_>>>(cv, ci, m, K, fv, fi);
    else k_topk<16><<<1, 1024, 0, st_>>>(cv, ci, m, K, fv, fi);
    G9_CK(hipMemcpyAsync(tkh_, fv, K * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(tkh_ + 64, fi, K * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    memcpy(vals, tkh_, (size_t) K * 4); memcpy(ids, tkh_ + 64, (size_t) K * 4);
}

int Inkling::argmax_wait(int slot) {
    G9_CK(hipEventSynchronize(ev_[slot & 3]));
    return hst_[slot & 3];
}

void Inkling::run(const float * in, int nt, bool all) {
    const InklingConfig & c = c_;
    const int E = c.n_embd;
    nt_ = nt; all_ = all;
    gpf_ = gemm_chunk(nt);
    if (gpf_) gemm_->begin();
    pool_n_ = 0;
    float * h0 = pool_new();
    k_rms<<<nt, 256, 0, st_>>>(in, V("token_embd_norm.weight"), h0, E, c.eps);
    // forward_rows: image rows bypass the input norm (llama.cpp inkling2: build_norm only when ubatch.token)
    for (int t = 0; img_rows_ && t < nt;) {
        if (!img_rows_[t]) { ++t; continue; }
        int e = t;
        while (e < nt && img_rows_[e]) ++e;
        G9_CK(hipMemcpyAsync(h0 + (size_t) t * E, in + (size_t) t * E, (size_t) (e - t) * E * 4, hipMemcpyDeviceToDevice, st_));
        t = e;
    }
    curp_ = h0;
    std::vector<const float *> & blocks = blocks_;
    blocks.clear();
    const size_t TE = (size_t) nt * E;
    int vi = 0;
    for (int b = 0; b < c.loop_start; ++b) layer(vi++, nullptr);
    if (c.loop_count > 1 || c.loop_start < c.loop_end) {
        const float * pre_h = curp_;   // pool rows are written once a chunk: pointers, no copies
        const std::vector<const float *> pre_blocks = blocks;
        std::vector<const float *> bank; const float * last = nullptr;
        for (int pass = 0; pass < c.loop_count; ++pass) {
            if (pass > 0) {
                bank.assign(blocks.begin() + pre_blocks.size() + 1, blocks.end());
                last = curp_;
                curp_ = pre_h;
                blocks = pre_blocks;
            }
            for (int b = c.loop_start; b < c.loop_end; ++b) {
                if (pass == 0) { layer(vi++, nullptr); continue; }
                std::vector<const float *> st = bank; st.push_back(last);
                float * m = msg_.as<float>();   // 4 messages: q, k, v, ffn
                attn_res(st, V("blk." + std::to_string(b) + ".loop_msg_query.weight"), 4, m);
                const float * msgs[4] = {m, m + TE, m + 2 * TE, m + 3 * TE};
                layer(vi++, msgs);
            }
        }
    }
    for (int b = c.loop_end; b < c.n_block; ++b) layer(vi++, nullptr);
    // output: the depth mix for every token, the head for every token (all) or the last
    std::vector<const float *> st = blocks; st.push_back(curp_);
    attn_res(st, V("output_res_query.weight"), 1, xm_.as<float>());
    const bool allr = all || bat_;   // decode_batch: a logits row a column
    const float * xs[1] = {allr ? xm_.as<float>() : xm_.as<float>() + (size_t) (nt - 1) * E}, * ow[1] = {V("output_norm.weight")};
    if (!allr) nt_ = 1;
    rms_q8(1, xs, ow, inp_.as<float>(), q8n_.p);
    mvq(M("output.weight"), inp_.as<float>(), q8n_.p, logit_.as<float>());
    if (chain_ && nt_ == 1) {
        float * pv = amp_.as<float>();
        int * pi = (int *) (pv + nb(c.n_vocab));
        k_softcap_am<<<nb(c.n_vocab), 256, 0, st_>>>(logit_.as<float>(), c.n_vocab, c.n_vocab_unpadded, c.softcap, pv, pi,
                                                    (unsigned *) (pi + nb(c.n_vocab)), step_.tok(), dpos_, n_past_ + nt);
    } else
        k_softcap<<<nb((int64_t) nt_ * c.n_vocab), 256, 0, st_>>>(logit_.as<float>(), (int64_t) nt_ * c.n_vocab, c.softcap);
    flush();
}

void Inkling::logits_to_host(float * out) const {
    const size_t row = (size_t) (all_ ? nt_ - 1 : 0) * c_.n_vocab;
    G9_CK(hipMemcpyAsync(out, logit_.as<float>() + row, (size_t) c_.n_vocab_unpadded * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

void Inkling::logits_to_host(float * out, int t) const {
    G9_CK(hipMemcpyAsync(out, logit_.as<float>() + (size_t) t * c_.n_vocab, (size_t) c_.n_vocab_unpadded * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

} // namespace g9
