#include "gemma4.h"
#include "dgraph.h"
#include "g9_dot.h"
#include "gemm.h"
#include "model.h"
#include "mv.h"
#include <algorithm>
#include <chrono>
#include <map>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace g9 {
namespace {

constexpr int EXPERTS = 128, TOP = 8, PAD = 8;   // PAD: an expert's rows of a prompt pass are filled up to a multiple of it
// pieces a kv head's keys are cut in: a sliding layer's window, a global layer's whole context
constexpr int PARTS_SWA = 16, PARTS_FULL = 256;
constexpr int TILE = 2048;                        // keys a matmul of the prompt attention takes (attention_wide)

#define G4_CAS __attribute__((address_space(4)))   // constant memory: uniform reads become scalar loads

// Without a bound the compiler plans for four waves a SIMD, 64 registers each, and spills the larger kernels to memory. G4_BLOCK(threads,
// waves): two waves leave 128 registers, one 256
#define G4_BLOCK(n, w) __launch_bounds__(n) __attribute__((amdgpu_waves_per_eu(w)))

// Lanes trading values. Within 16 lanes DPP does it in the register read (no LDS): swap with lane ^ 1 and ^ 2, mirror 8 lanes (as good
// as ^ 4 once each four agree), turn 16 by 8
template <int C> __device__ __forceinline__ int dpp(int v) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_mov_dpp(v, C, 0xF, 0xF, false);
#else
    return v;
#endif
}
template <int C> __device__ __forceinline__ float dpp(float v) { return __int_as_float(dpp<C>(__float_as_int(v))); }
template <class T, class F> __device__ __forceinline__ T fold16(T a, F f) {
    a = f(a, dpp<0xB1>(a));
    a = f(a, dpp<0x4E>(a));
    a = f(a, dpp<0x141>(a));
    return f(a, dpp<0x128>(a));
}
// From one row of 16 to the next there is no DPP on this card, and __shfl_xor waits for the block's one LDS unit: 45 ns each on an MI50,
// and a block's waves queue for it. v_readlane takes a lane's value into a scalar register instead (a fold of 64: 75 ns against 270)
__device__ __forceinline__ int lane_at(int v, int lane) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_readlane(v, lane);
#else
    return v;
#endif
}
__device__ __forceinline__ float lane_at(float v, int lane) { return __int_as_float(lane_at(__float_as_int(v), lane)); }
template <class T, class F> __device__ __forceinline__ T fold64(T a, F f) {
    a = fold16(a, f);
    return f(f(lane_at(a, 0), lane_at(a, 16)), f(lane_at(a, 32), lane_at(a, 48)));
}
// over each half of the wave: lanes 0 .. 31, and 32 .. 63
template <class T, class F> __device__ __forceinline__ T fold32(T a, F f) {
    a = fold16(a, f);
    const T lo = f(lane_at(a, 0), lane_at(a, 16)), hi = f(lane_at(a, 32), lane_at(a, 48));
    return threadIdx.x & 32 ? hi : lo;
}
// the wave's largest v and its i (of equals the lowest i), in every lane
__device__ __forceinline__ void best64(float & v, int & i) {
#define G4_STEP(C) { const float o = dpp<C>(v); const int oi = dpp<C>(i); if (o > v || (o == v && oi < i)) { v = o; i = oi; } }
    G4_STEP(0xB1) G4_STEP(0x4E) G4_STEP(0x141) G4_STEP(0x128)
#undef G4_STEP
    float bv = lane_at(v, 0);
    int bi = lane_at(i, 0);
#pragma unroll
    for (int r = 16; r < 64; r += 16) {
        const float o = lane_at(v, r);
        const int oi = lane_at(i, r);
        if (o > bv || (o == bv && oi < bi)) { bv = o; bi = oi; }
    }
    v = bv;
    i = bi;
}
struct Add { template <class T> __device__ __forceinline__ T operator()(T a, T b) const { return a + b; } };
struct Max { __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); } };
__device__ __forceinline__ float sum64(float a) { return fold64(a, Add()); }
// ggml's gelu (the tanh form)
__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

// y = x / rms(x) * w, rows of n (a multiple of 64)
__global__ void k_g4_norm(float * y, const float * x, const float * w, int n, float eps) {
    const size_t off = (size_t) blockIdx.x * n;
    float a = 0;
    for (int j = threadIdx.x; j < n; j += 64) a += x[off + j] * x[off + j];
    const float s = rsqrtf(sum64(a) / n + eps);
    for (int j = threadIdx.x; j < n; j += 64) y[off + j] = x[off + j] * s * w[j];
}

// A q8_1 block as quantize_q8_1 writes it (d = amax / 127, d * sum q, q = round(v / d)): 32 neighbouring lanes hold its values
struct Q8 { __half2 ds; int8_t q[32]; };
static_assert(sizeof(Q8) == Q8_BYTES || Q8_BYTES != 36);
__device__ __forceinline__ void pack_q8(void * out, size_t i, float v) {
    const float m = fold32(fabsf(v), Max());
    const float d = m / 127.0f;
    const int8_t q = m == 0.0f ? 0 : (int8_t) roundf(v / d);
    const int sum = fold32((int) q, Add());
    Q8 * b = (Q8 *) out + i / 32;
    b->q[i % 32] = q;
    if (i % 32 == 0) b->ds = make_half2(__float2half(d), __float2half(d * sum));
}
// 1 / rms over a block's four waves; s: this wave's lane part of the sum of squares, l: four floats of LDS of its own
__device__ __forceinline__ float inv_rms(float s, float * l, int n, float eps) {
    s = sum64(s);
    if (threadIdx.x % 64 == 0) l[threadIdx.x / 64] = s;
    __syncthreads();
    return rsqrtf((l[0] + l[1] + l[2] + l[3]) / n + eps);
}

// The kernels of whole rows: 256 threads for a row of 256 I values, each thread's I values in registers from the first load to the last
// store, so that a row costs one round trip to memory however many norms it goes through
#define G4_I _Pragma("unroll") for (int i = 0; i < I; ++i)

// q8_1 of x / rms(x) * w; hidden: the same as floats, or null
template <int I>
__global__ void G4_BLOCK(256, 2) k_g4_norm_q8(const float * __restrict__ x, const float * __restrict__ w, void * __restrict__ out, float * __restrict__ hidden, float eps) {
    __shared__ float l[4];
    const int t = threadIdx.x;
    const size_t off = (size_t) blockIdx.x * 256 * I + t;
    float v[I], c[I], s = 0;
    G4_I { v[i] = x[off + 256 * i]; c[i] = w[t + 256 * i]; }
    G4_I s += v[i] * v[i];
    s = inv_rms(s, l, 256 * I, eps);
    G4_I v[i] *= s * c[i];
    if (hidden) G4_I hidden[off + 256 * i] = v[i];
    G4_I pack_q8(out, off + 256 * i, v[i]);
}

// What follows the q, k and v matrices, one block a head and row: rms norm (v without a weight), RoPE on q and k (ggml's NEOX
// form: value i turns with value i + HD / 2, inv[i] the angle a position), k and v into their cache rows, `wide` values
// apart. q comes in pieces of `cut`
// heads (mv_q8_quad: each piece's rows together; cut = heads: one piece) and goes to qo [rows][heads][HD]
template <int HD>
__global__ void G4_BLOCK(64, 2) k_g4_heads(float * __restrict__ qo, const float * __restrict__ q, int cut, int rows, const float * __restrict__ k, const float * __restrict__ v, const float * qw, const float * kw,
                           const float * inv, __half * __restrict__ K, __half * __restrict__ V, const int * base, int heads, int kv_heads, int ring, int wide, float eps) {
    constexpr int R = HD / 64;
    const int b = blockIdx.x, row = blockIdx.y, lane = threadIdx.x, pos = *base + row;
    const int kind = b < heads ? 0 : b < heads + kv_heads ? 1 : 2, h = kind == 0 ? b : kind == 1 ? b - heads : b - heads - kv_heads;
    const int c0 = h / cut * cut, cw = min(cut, heads - c0);   // h's piece: its first head and its heads a row
    const float * in = (kind == 0 ? q + ((size_t) c0 * rows + (size_t) row * cw + h - c0) * HD : (kind == 1 ? k : v) + ((size_t) row * kv_heads + h) * HD) + lane;
    const float * w = kind == 0 ? qw : kw;
    float x[R], s = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) { x[r] = in[64 * r]; s += x[r] * x[r]; }
    s = rsqrtf(sum64(s) / HD + eps);
#pragma unroll
    for (int r = 0; r < R; ++r) x[r] *= kind == 2 ? s : s * w[64 * r + lane];
    if (kind != 2)
#pragma unroll
        for (int r = 0; r < R / 2; ++r) {
            float sn, cs;
            sincosf((float) pos * inv[64 * r + lane], &sn, &cs);
            const float a = x[r], c = x[r + R / 2];
            x[r] = a * cs - c * sn;
            x[r + R / 2] = a * sn + c * cs;
        }
    if (kind == 0) {
        float * o = qo + ((size_t) row * heads + h) * HD + lane;
#pragma unroll
        for (int r = 0; r < R; ++r) o[64 * r] = x[r];
        return;
    }
    __half * o = (kind == 1 ? K : V) + (size_t) (pos % ring) * wide + h * HD + lane;
#pragma unroll
    for (int r = 0; r < R; ++r) o[64 * r] = __float2half(x[r]);
}

// The two kernels below are latency-bound: a wave runs an instruction in about 6 ns whatever the rest of the card does, and packing a
// value into q8_1 is some 70 of them. One block for a row of 2,816 took 15 us. So for a few rows a block takes a slice of 256 values (grid.x
// = I, grid.y the rows): every block works out the row's sums, which is cheap, and packs and stores its own slice only. The sums add in
// the same order in every block, so the slices agree, and with grid.x = 1, where a block does its whole row. A prompt pass takes that
// one: its rows fill the card anyway, and slices would read each row I times (6 % of the reading speed).
#define G4_MINE(i) (gridDim.x == 1 || (i) == (int) blockIdx.x)
// After the attention: r = x + rms(a) * post, and what the feed-forwards read of r, all from its one rms: the dense one's and the
// experts' q8_1 input, the router's fp32 one
template <int I>
__global__ void G4_BLOCK(256, 2) k_g4_mid(const float * __restrict__ x, const float * __restrict__ a, float * __restrict__ r, void * __restrict__ dense, void * __restrict__ moe,
                         float * __restrict__ route, const float * __restrict__ post, const float * __restrict__ w_dense, const float * __restrict__ w_moe,
                         const float * __restrict__ w_route, float eps, float gain) {
    __shared__ float l0[4], l1[4];
    const int t = threadIdx.x;
    const size_t off = (size_t) blockIdx.y * 256 * I + t;
    float v[I], y[I], p[I], s = 0;
    G4_I { v[i] = x[off + 256 * i]; y[i] = a[off + 256 * i]; p[i] = post[t + 256 * i]; }
    G4_I s += y[i] * y[i];
    s = inv_rms(s, l0, 256 * I, eps);
    float z = 0;
    G4_I { v[i] += y[i] * s * p[i]; z += v[i] * v[i]; }
    z = inv_rms(z, l1, 256 * I, eps);
    G4_I if (G4_MINE(i)) {
        const size_t o = off + 256 * i;
        float mine = v[i];
        r[o] = mine;
        mine *= z;
        pack_q8(dense, o, mine * w_dense[t + 256 * i]);
        if (moe) {   // the drafter's layers have no experts
            route[o] = mine * gain * w_route[t + 256 * i];
            pack_q8(moe, o, mine * w_moe[t + 256 * i]);
        }
    }
}

// The end of a layer: the chosen experts summed, both feed-forwards' own norms, the norm of their sum, the residual and the layer's
// scale. next: q8_1 of the new x under the following layer's (or the output's) norm, hidden: the same as floats; null: not wanted.
// experts null (the drafter): the dense feed-forward alone, without a norm of its own
template <int I>
__global__ void G4_BLOCK(256, 1) k_g4_last(float * __restrict__ x, const float * __restrict__ r, const float * __restrict__ dense, const float * __restrict__ experts,
                          const float * __restrict__ weights, const int * __restrict__ perm, const float * __restrict__ w_dense, const float * __restrict__ w_moe,
                          const float * __restrict__ w_post, float scale, void * __restrict__ next, float * __restrict__ hidden, const float * __restrict__ w_next, float eps) {
    __shared__ float l0[4], l1[4], l2[4], l3[4];
    const int row = blockIdx.y, t = threadIdx.x;
    const size_t off = (size_t) row * 256 * I + t;
    float d[I], v[I], p[I], u = 0;
    G4_I { d[i] = dense[off + 256 * i]; v[i] = r[off + 256 * i]; p[i] = w_post[t + 256 * i]; }
    if (experts) {
        float m[I], cd[I], cm[I], s = 0, z = 0;
        G4_I { m[i] = 0; cd[i] = w_dense[t + 256 * i]; cm[i] = w_moe[t + 256 * i]; }
#pragma unroll 2
        for (int e = 0; e < TOP; ++e) {
            const int j = row * TOP + e;
            const float * o = experts + (size_t) (perm ? perm[j] : j) * 256 * I + t;
            const float w = weights[j];
            float y[I];
            G4_I y[i] = o[256 * i];
            G4_I m[i] += y[i] * w;
        }
        G4_I { s += m[i] * m[i]; z += d[i] * d[i]; }
        s = inv_rms(s, l0, 256 * I, eps);
        z = inv_rms(z, l1, 256 * I, eps);
        G4_I d[i] = d[i] * z * cd[i] + m[i] * s * cm[i];
    }
    G4_I u += d[i] * d[i];
    u = inv_rms(u, l2, 256 * I, eps);
    float z = 0;
    G4_I { v[i] = (v[i] + d[i] * u * p[i]) * scale; z += v[i] * v[i]; }
    if (next) z = inv_rms(z, l3, 256 * I, eps);
    G4_I if (G4_MINE(i)) {
        const size_t o = off + 256 * i;
        float mine = v[i];
        x[o] = mine;
        if (next) {
            mine *= z * w_next[t + 256 * i];
            if (hidden) hidden[o] = mine;
            pack_q8(next, o, mine);
        }
    }
}
// f<I> for rows of n = 256 I values: the widths there are (the model's 2816, its drafter's 1024; 256 for tests)
#define G4_ROWS(n, f, ...) do { switch ((n) / 256) { \
        case 1: f<1> __VA_ARGS__; break; \
        case 4: f<4> __VA_ARGS__; break; \
        case 11: f<11> __VA_ARGS__; break; \
        default: throw std::runtime_error("gemma4: no kernels for rows of " + std::to_string(n)); } } while (0)

__global__ void k_g4_copy(float * y, const float * x, int n) {
    for (int i = threadIdx.x; i < n; i += 256) y[i] = x[i];
}

// Decode attention, softmax(q . k) v over the keys a layer sees, in two launches. A block is one wave with one piece of a kv
// head's keys, for the G q heads that share them, so each key is read once. It works 64 keys at a time: first a lane takes a key
// (the scores: no exchange between lanes), then a lane takes hd / 64 values (the weighted sum). The pieces are cut by the row's
// position alone: a prompt pass of a few tokens and a decode step add the keys in the same order. part [row][piece][q head]: the
// unnormalised value sum (hd), its maximum and its weight sum (online softmax).
template <int HD, int G, int PARTS>
__global__ void G4_BLOCK(64, 2) k_g4_attn(float * __restrict__ part, const float * __restrict__ q, const __half * __restrict__ K, const __half * __restrict__ V,
                          const int * base, int kv_heads, int window, int ring, int w) {   // w: values between cache rows
    constexpr int R = HD / 64;
    __shared__ float weight[64][G];
    const int kh = blockIdx.x, row = blockIdx.y, piece = blockIdx.z, lane = threadIdx.x;
    const int pos = *base + row, heads = kv_heads * G;
    const int lo = window ? max(0, pos - window + 1) : 0, n = pos + 1 - lo;
    const int len = ((n + PARTS - 1) / PARTS + 63) / 64 * 64, j0 = min(n, piece * len), j1 = min(n, j0 + len);
    float * p = part + (((size_t) row * PARTS + piece) * heads + kh * G) * (HD + 64);
    if (j0 >= j1) {
        if (lane < G) { p[lane * (HD + 64) + HD] = -INFINITY; p[lane * (HD + 64) + HD + 1] = 0; }
        return;
    }
    const G4_CAS float * qs = (const G4_CAS float *) (q + ((size_t) row * heads + kh * G) * HD);
    float a[G][R], m[G], d[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        d[g] = 0;
#pragma unroll
        for (int r = 0; r < R; ++r) a[g][r] = 0;
    }
    for (int t = j0; t < j1; t += 64) {
        const int cnt = min(64, j1 - t);
        const bool mine = lane < cnt;
        const __half * k = K + (size_t) ((lo + t + (mine ? lane : 0)) % ring) * w + kh * HD;
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] = 0;
        for (int i = 0; i < HD; i += 32) {   // four loads in flight
            uint4 b[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) b[c] = *(const uint4 *) (k + i + 8 * c);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t h[4] = {b[c].x, b[c].y, b[c].z, b[c].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(__builtin_bit_cast(__half2, h[j]));
#pragma unroll
                    for (int g = 0; g < G; ++g) s[g] = fmaf(f.y, qs[g * HD + i + 8 * c + 2 * j + 1], fmaf(f.x, qs[g * HD + i + 8 * c + 2 * j], s[g]));
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float mx = fmaxf(fold64(mine ? s[g] : -INFINITY, Max()), m[g]);
            const float u = expf(m[g] - mx), e = mine ? expf(s[g] - mx) : 0.0f;
            weight[lane][g] = e;
            d[g] = d[g] * u + sum64(e);
            m[g] = mx;
#pragma unroll
            for (int r = 0; r < R; ++r) a[g][r] *= u;
        }
        __syncthreads();
        constexpr int FL = G > 2 ? 2 : 4;   // keys' loads in flight: with 8 q heads four no longer fit in the registers
        for (int j = 0; j < 64; j += FL) {   // a lane holds values 2 lane, 2 lane + 1 of every 128
            if (j >= cnt) break;
            uint32_t b[FL][R / 2];
#pragma unroll
            for (int c = 0; c < FL; ++c) {
                const uint32_t * v = (const uint32_t *) (V + (size_t) ((lo + t + min(j + c, cnt - 1)) % ring) * w + kh * HD) + lane;
#pragma unroll
                for (int r = 0; r < R / 2; ++r) b[c][r] = v[64 * r];
            }
#pragma unroll
            for (int c = 0; c < FL; ++c)
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float e = weight[j + c][g];   // 0 past the last key
#pragma unroll
                    for (int r = 0; r < R / 2; ++r) {
                        const float2 f = __half22float2(__builtin_bit_cast(__half2, b[c][r]));
                        a[g][2 * r] = fmaf(f.x, e, a[g][2 * r]);
                        a[g][2 * r + 1] = fmaf(f.y, e, a[g][2 * r + 1]);
                    }
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int r = 0; r < R; ++r) p[g * (HD + 64) + 128 * (r / 2) + 2 * lane + r % 2] = a[g][r];
        if (lane < 2) p[g * (HD + 64) + HD + lane] = lane ? d[g] : m[g];
    }
}
// the pieces of a head and row added in order (four waves, a quarter of them each) and q8_1 of the result. Pieces past the last
// key were not written
template <int HD, int PARTS>
__global__ void G4_BLOCK(256, 2) k_g4_attn_sum(void * out, const float * __restrict__ part, const int * base, int heads, int window) {
    constexpr int R = HD / 64;
    __shared__ float l[4], sum[4][HD];
    const int head = blockIdx.x, row = blockIdx.y, wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int pos = *base + row, n = window ? min(window, pos + 1) : pos + 1, len = ((n + PARTS - 1) / PARTS + 63) / 64 * 64;
    const int used = (n + len - 1) / len, each = (used + 3) / 4, j0 = min(used, wave * each), j1 = min(used, j0 + each);
    const float * p = part + ((size_t) row * PARTS * heads + head) * (HD + 64);
    const size_t step = (size_t) heads * (HD + 64);
    float mx = -INFINITY;
    for (int j = j0 + lane; j < j1; j += 64) mx = fmaxf(mx, p[j * step + HD]);
    mx = fold64(mx, Max());
    if (!lane) l[wave] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(l[0], l[1]), fmaxf(l[2], l[3]));
    __syncthreads();
    float a[R], d = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) a[r] = 0;
    for (int j = j0; j < j1; j += 4) {
        float m[4], t[4], v[4][R];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float * o = p + min(j + c, j1 - 1) * step;
            m[c] = o[HD];
            t[c] = o[HD + 1];
#pragma unroll
            for (int r = 0; r < R; ++r) v[c][r] = o[64 * r + lane];
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (j + c >= j1) break;
            const float u = expf(m[c] - mx);
            d += t[c] * u;
#pragma unroll
            for (int r = 0; r < R; ++r) a[r] = fmaf(v[c][r], u, a[r]);
        }
    }
    if (!lane) l[wave] = d;
#pragma unroll
    for (int r = 0; r < R; ++r) sum[wave][64 * r + lane] = a[r];
    __syncthreads();
    d = l[0] + l[1] + l[2] + l[3];
    const size_t off = ((size_t) row * heads + head) * HD;
    for (int i = threadIdx.x; i < HD; i += 256) pack_q8(out, off + i, (sum[0][i] + sum[1][i] + sum[2][i] + sum[3][i]) / d);
}

// Prompt attention goes through two batched GEMMs (attention_wide), a kv head a batch. The rows of its G q heads:
// x [nt][heads][hd] -> y [kv head][nt G][hd]
__global__ void k_g4_take_q(__half * __restrict__ y, const float * __restrict__ x, int G, int heads, int hd) {
    const int t = blockIdx.y, head = blockIdx.z, i = blockIdx.x * 64 + threadIdx.x, nt = gridDim.y;
    y[((size_t) (head / G) * nt * G + t * G + head % G) * hd + i] = __float2half(x[((size_t) t * heads + head) * hd + i]);
}
// a tile's sums into the result: y = y a + x b, a and b from the row's TileState
struct TileState { float m, d, a, b; };   // of the keys so far: the largest score, the sum of exp(score - m); then this tile's weights
__global__ void k_g4_put_o(float * __restrict__ y, const __half * __restrict__ x, const TileState * __restrict__ state, int G, int heads, int hd) {
    const int t = blockIdx.y, head = blockIdx.z, i = blockIdx.x * 64 + threadIdx.x;
    const size_t r = (size_t) (head / G) * gridDim.y * G + t * G + head % G, o = ((size_t) t * heads + head) * hd + i;
    const float a = state[r].a, b = state[r].b;
    if (b == 0 && a != 0) return;   // no keys of this row in the tile
    const float v = __half2float(x[r * hd + i]) * b;
    y[o] = a == 0 ? v : fmaf(y[o], a, v);   // the first tile finds an old pass's numbers in y
}
// A tile's scores -> probabilities among its own keys, in place, S [kv head][keys][lt]: a key's rows side by side. A block is 64 rows, a
// lane each, and its eight waves share out the keys. Row r is token r / G: its keys end at last + r / G (counted from the tile's first)
// and, with a window, start window - 1 before. top >= 0 (a picture's pass): they end at `top` for every row
__global__ void G4_BLOCK(512, 2) k_g4_softmax(__half * __restrict__ S, TileState * __restrict__ state, bool start, int rows, int keys, int lt, int G, int last, int window, int top) {
    constexpr int W = 8, U = 8;   // U: keys' loads in flight
    __shared__ float part[W][64];
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64, r = min((int) blockIdx.x * 64 + lane, rows - 1);
    const bool mine = (int) blockIdx.x * 64 + lane < rows;
    const int own = last + r / G, end = top >= 0 ? top : own, lo = window ? max(0, own - window + 1) : 0;
    const int each = ((keys + W - 1) / W + U - 1) / U * U, j0 = min(keys, wave * each), j1 = min(keys, j0 + each);
    __half * p = S + (size_t) blockIdx.y * keys * lt + r;
    float m = -INFINITY, d = 0;
    for (int j = j0; j < j1; j += U) {
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = __half2float(p[(size_t) min(j + u, j1 - 1) * lt]);
#pragma unroll
        for (int u = 0; u < U; ++u) if (j + u >= lo && j + u <= end && j + u < j1) m = fmaxf(m, v[u]);
    }
    part[wave][lane] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < W; ++w) m = fmaxf(m, part[w][lane]);
    __syncthreads();
    for (int j = j0; j < j1; j += U) {
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = __half2float(p[(size_t) min(j + u, j1 - 1) * lt]);
#pragma unroll
        for (int u = 0; u < U; ++u) if (j + u >= lo && j + u <= end && j + u < j1) d += expf(v[u] - m);
    }
    part[wave][lane] = d;
    __syncthreads();
    d = 0;
#pragma unroll
    for (int w = 0; w < W; ++w) d += part[w][lane];
    if (!wave && mine) {
        TileState * q = state + (size_t) blockIdx.y * rows + r;
        const float m0 = start ? -INFINITY : q->m, d0 = start ? 0.0f : q->d, mx = fmaxf(m0, m);
        const float before = d0 > 0 ? d0 * expf(m0 - mx) : 0.0f, now = d > 0 ? d * expf(m - mx) : 0.0f, all = before + now;
        *q = {mx, all, all > 0 ? before / all : 0.0f, all > 0 ? now / all : 0.0f};
    }
    d = d > 0 ? 1.0f / d : 0.0f;
    for (int j = j0; j < j1; j += U) {
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = __half2float(p[(size_t) min(j + u, j1 - 1) * lt]);
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = j + u >= lo && j + u <= end ? expf(v[u] - m) * d : 0.0f;
#pragma unroll
        for (int u = 0; u < U; ++u) if (mine && j + u < j1) p[(size_t) (j + u) * lt] = __float2half(v[u]);
    }
}
// rows between a ring and a buffer in order: to: row r of y = the ring's row of position first + r; else the other way
__global__ void k_g4_unroll(__half * __restrict__ y, __half * __restrict__ ring, int first, int rows, int wy, int wr, bool to) {
    const int i = blockIdx.x * 64 + threadIdx.x, r = blockIdx.y;
    __half * a = y + (size_t) r * wy + i, * b = ring + (size_t) ((first + r) % rows) * wr + i;
    if (to) *a = *b;
    else *b = *a;
}

// h = gelu(gate) * up, rows of w; is / os: floats between the input / output rows
__global__ void k_g4_geglu(float * h, const float * gate, const float * up, int is, int os) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    const size_t a = (size_t) blockIdx.y * is + i;
    h[(size_t) blockIdx.y * os + i] = gelu(gate[a]) * up[a];
}

// its q8_1. gate and up may come in two pieces (mv_q8_quad: each piece's rows together), the first `cut` values wide
__global__ void k_g4_geglu_q8(void * h, const float * gate, const float * up, int is, int os, int cut, int rows) {
    const int i = blockIdx.x * 64 + threadIdx.x, row = blockIdx.y;
    const size_t a = !cut ? (size_t) row * is + i : i < cut ? (size_t) row * cut + i : (size_t) rows * cut + (size_t) row * (is - cut) + i - cut;
    pack_q8(h, (size_t) row * os + i, gelu(gate[a]) * up[a]);
}

// fp32 router: logits [rows][EXPERTS]. The sums of mv_q8_quad's fp32 jobs, bit for bit: a decode step runs it there
__global__ void k_g4_router(float * out, const float * x, const float * w, int n) {
    __shared__ float l[4];
    const int e = blockIdx.x, row = blockIdx.y;
    float s = 0;
    for (int i = threadIdx.x; i < n; i += 256) s = fmaf(w[(size_t) e * n + i], x[(size_t) row * n + i], s);
#pragma unroll
    for (int j = 32; j; j >>= 1) s += __shfl_xor(s, j, 64);
    if (threadIdx.x % 64 == 0) l[threadIdx.x / 64] = s;
    __syncthreads();
    if (!threadIdx.x) out[row * EXPERTS + e] = l[0] + l[1] + l[2] + l[3];
}

// softmax over the experts, the TOP largest (ties: the lower id), renormalised over those and times each expert's own scale
__global__ void k_g4_route(const float * logits, const float * scale, int * ids, float * weights) {
    const int row = blockIdx.x, l = threadIdx.x;
    float p[2] = {logits[row * EXPERTS + l], logits[row * EXPERTS + l + 64]};
    float mx = fmaxf(p[0], p[1]);
    mx = fold64(mx, Max());
    p[0] = expf(p[0] - mx);
    p[1] = expf(p[1] - mx);
    const float all = sum64(p[0] + p[1]);
    p[0] /= all;
    p[1] /= all;
    float sum = 0, val[TOP];
    int id[TOP];
#pragma unroll
    for (int e = 0; e < TOP; ++e) {
        float v = p[0];
        int i = l;
        if (p[1] > v) { v = p[1]; i += 64; }
        best64(v, i);
        if (l == i % 64) p[i / 64] = -1.0f;
        val[e] = v;
        id[e] = i;
        sum += v;
    }
    // lane e writes choice e, so the scales come in one load: eight loads in a row wait about a microsecond each
    float mv = val[0];
    int mi = id[0];
#pragma unroll
    for (int e = 1; e < TOP; ++e) if (l == e) { mv = val[e]; mi = id[e]; }
    if (l >= TOP) return;
    sum = fmaxf(sum, 6.103515625e-5f);
    ids[row * TOP + l] = mi;
    weights[row * TOP + l] = mv / sum * (scale ? scale[mi] : 1.0f);
}

// Prompt passes: the (row, choice) pairs sorted by expert. Each expert's rows start at a multiple of PAD and are filled up to one
// with copies of row 0; perm: where pair j went, src: which input row a sorted row reads. Two item lists (gate / up, down) of
// at most step rows an item; mmq: the item also carries its row count (mv_mmq_items). total: rows, items of each list
__global__ void k_g4_group(const int * ids, int count, int2 step, int2 mmq, int * perm, int * src, int2 * i0, int2 * i1, int * total) {
    __shared__ int cnt[EXPERTS], off[EXPERTS], begin[EXPERTS];
    const int e = threadIdx.x;
    cnt[e] = 0;
    off[e] = 0;
    __syncthreads();
    for (int j = e; j < count; j += EXPERTS) atomicAdd(cnt + ids[j], 1);
    __syncthreads();
    int start = 0, n0 = 0, n1 = 0;
    for (int j = 0; j < e; ++j) {
        const int c = (cnt[j] + PAD - 1) / PAD * PAD;
        start += c;
        n0 += (c + step.x - 1) / step.x;
        n1 += (c + step.y - 1) / step.y;
    }
    const int end = start + (cnt[e] + PAD - 1) / PAD * PAD;
    begin[e] = start;
    for (int i = start; i < end; i += step.x) i0[n0++] = make_int2(mmq.x ? e | min(step.x, end - i) << 16 : e, i);
    for (int i = start; i < end; i += step.y) i1[n1++] = make_int2(mmq.y ? e | min(step.y, end - i) << 16 : e, i);
    for (int i = start + cnt[e]; i < end; ++i) src[i] = 0;
    if (e == EXPERTS - 1) { total[0] = end; total[1] = n0; total[2] = n1; }
    __syncthreads();
    for (int j = e; j < count; j += EXPERTS) {
        const int h = ids[j], r = begin[h] + atomicAdd(off + h, 1);
        perm[j] = r;
        src[r] = j / TOP;
    }
}
// rows of w ints: out[t] = x[src[t]]
__global__ void k_g4_gather(const int * src, const int * x, int * out, int w) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < w; i += 256) out[(size_t) t * w + i] = x[(size_t) src[t] * w + i];
}
// Q5_1 expert matrices (unsloth's ffn_down_exps) for a prompt pass, as k_mmq_items does for Q8_0, which has no form for this type: an item
// (expert | rows << 16, first row) a block, a lane a weight row, each 32-weight block loaded and decoded once for up to 16 columns. The
// columns come through scalar loads. A v4 block is six words: d and m (fp16), the fifth bits, 16 bytes of nibbles.
//   acc += d_w d_y sum(q x) + m_w (d_y sum x)
__global__ void G4_BLOCK(64, 2) k_g4_q51_items(const uint8_t * __restrict__ W, size_t mat_bytes, size_t rg_bytes, const int2 * __restrict__ items, const void * __restrict__ y,
                                               int ys, float * __restrict__ out, int os, int N, int blocks) {
    constexpr int NC = 16;
    typedef uint32_t quad __attribute__((ext_vector_type(4)));
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16, lane = threadIdx.x, yc = ys * 9;
    const uint8_t * base = W + e * mat_bytes + blockIdx.x * rg_bytes;
    const G4_CAS uint32_t * y0 = (const G4_CAS uint32_t *) y + (size_t) it.y * yc;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0;
    auto load = [&](int j, quad & a, uint32_t & b, uint32_t & c) {
        const uint8_t * p = base + (size_t) j * 1536;
        a = ((const quad *) p)[lane];
        b = ((const uint32_t *) (p + 1024))[lane];
        c = ((const uint32_t *) (p + 1280))[lane];
    };
    quad a, a1 = {};
    uint32_t b, c, b1 = 0, c1 = 0;
    load(0, a, b, c);
    for (int j = 0; j < blocks; ++j) {
        if (j + 1 < blocks) load(j + 1, a1, b1, c1);   // in flight while this block is worked on
        const uint32_t n[4] = {a.z, a.w, b, c};
        int q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            q[i] = (int) (((i < 4 ? n[i] : n[i - 4] >> 4) & 0x0F0F0F0Fu) | ((((a.y >> (4 * i)) & 15u) * 0x00204081u) & 0x01010101u) << 4);
        const float2 dm = __half22float2(__builtin_bit_cast(__half2, a.x));
        const G4_CAS uint32_t * yj = y0 + j * 9;
#pragma unroll
        for (int h = 0; h < NC / 8; ++h)
            if (h * 8 < nr)
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const G4_CAS uint32_t * x = yj + (h * 8 + t) * yc;
                    const float2 ds = __half22float2(__builtin_bit_cast(__half2, x[0]));
                    int sum = 0;
#ifdef __HIP_DEVICE_COMPILE__
#pragma unroll
                    for (int i = 0; i < 8; ++i) sum = g9_sdot4(q[i], (int) x[1 + i], sum, false);
#endif
                    acc[h * 8 + t] = fmaf(dm.y, ds.y, fmaf(dm.x * ds.x, (float) sum, acc[h * 8 + t]));
                }
        a = a1;
        b = b1;
        c = c1;
    }
    const int row = blockIdx.x * 64 + lane;
    if (row >= N) return;
    float * o = out + (size_t) it.y * os + row;
#pragma unroll
    for (int h = 0; h < NC / 8; ++h)
        if (h * 8 < nr)
#pragma unroll
            for (int t = 0; t < 8; ++t) o[(size_t) (h * 8 + t) * os] = acc[h * 8 + t];
}
bool q51_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t st) {
    const V4Layout & L = W.L;
    for (int i = 0; i < n; i += 65535)   // the grid's limit
        k_g4_q51_items<<<dim3((unsigned) L.n_rg, (unsigned) std::min(65535, n - i)), 64, 0, st>>>(W.d, L.mat_bytes, L.rg_bytes, (const int2 *) items + i, y, (int) ys, out, (int) os,
                                                                                                    (int) L.N, (int) L.nsb_full);
    return true;
}
bool q51_fits(const DevMat & W) { return W.L.type == GGML_TYPE_Q5_1 && !W.L.row && !W.L.rem && W.L.W == 6; }

// every row of w ints TOP times: the inputs of a few tokens' experts, one a (token, choice)
__global__ void k_g4_spread(const int * x, int * out, int w) {
    const int z = blockIdx.x;
    for (int i = threadIdx.x; i < w; i += 256) out[(size_t) z * w + i] = x[(size_t) (z / TOP) * w + i];
}
// top-K of rows xs apart (K <= 64, ties: the lower id, NaN ignored), as k_gl_topk: 1024 threads x 4 values a block, K rounds of a
// block argmax. Twice: over blocks of the logits, then over their winners (xi: those ids)
__global__ void k_g4_topk(const float * __restrict__ x, const int * __restrict__ xi, int xs, int n, int K, float * __restrict__ ov, int * __restrict__ oi, int os) {
    constexpr int P = 4;
    __shared__ float rv[16];
    __shared__ int ri[16];
    __shared__ int win;
    const int t = threadIdx.x, base = blockIdx.x * 1024 * P;
    x += (size_t) blockIdx.y * xs;
    if (xi) xi += (size_t) blockIdx.y * xs;
    ov += (size_t) blockIdx.y * os + blockIdx.x * K;
    oi += (size_t) blockIdx.y * os + blockIdx.x * K;
    float v[P];
    int id[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = base + p * 1024 + t;
        const float a = i < n ? x[i] : -INFINITY;
        v[p] = a == a ? a : -INFINITY;
        id[p] = i < n ? (xi ? xi[i] : i) : 0x7fffffff;
    }
    for (int k = 0; k < K; ++k) {
        float bv = v[0];
        int bi = id[0];
#pragma unroll
        for (int p = 1; p < P; ++p) if (v[p] > bv || (v[p] == bv && id[p] < bi)) { bv = v[p]; bi = id[p]; }
        best64(bv, bi);
        if (t % 64 == 0) { rv[t / 64] = bv; ri[t / 64] = bi; }
        __syncthreads();
        if (!t) {
            for (int w = 1; w < 16; ++w) if (rv[w] > bv || (rv[w] == bv && ri[w] < bi)) { bv = rv[w]; bi = ri[w]; }
            ov[k] = bv;
            oi[k] = bi;
            win = bi;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < P; ++p) if (id[p] == win) v[p] = -INFINITY;
        __syncthreads();
    }
}
// The usual way to a top-K of more than a few: the SHORT best of each of nb blocks, which take every nb-th id (common tokens sit side by
// side, a block of neighbours would hold too many of them), then the winners sorted by counting. Complete unless a block may have had
// more to give: then the count written after the K ids is 0, and k_g4_topk does it in K rounds
constexpr int SHORT = 8;
__global__ void k_g4_top_short(const float * __restrict__ x, int n, float * __restrict__ ov, int * __restrict__ oi, int os) {
    __shared__ float rv[16];
    __shared__ int ri[16];
    __shared__ int win;
    const int t = threadIdx.x, nb = gridDim.x;
    x += (size_t) blockIdx.y * n;
    ov += (size_t) blockIdx.y * os + blockIdx.x * SHORT;
    oi += (size_t) blockIdx.y * os + blockIdx.x * SHORT;
    float v[4];
    int id[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        id[p] = (p * 1024 + t) * nb + blockIdx.x;
        const float a = id[p] < n ? x[id[p]] : -INFINITY;
        v[p] = a == a ? a : -INFINITY;
    }
    for (int k = 0; k < SHORT; ++k) {
        float bv = v[0];
        int bi = id[0];
#pragma unroll
        for (int p = 1; p < 4; ++p) if (v[p] > bv || (v[p] == bv && id[p] < bi)) { bv = v[p]; bi = id[p]; }
        best64(bv, bi);
        if (t % 64 == 0) { rv[t / 64] = bv; ri[t / 64] = bi; }
        __syncthreads();
        if (!t) {
            for (int w = 1; w < 16; ++w) if (rv[w] > bv || (rv[w] == bv && ri[w] < bi)) { bv = rv[w]; bi = ri[w]; }
            ov[k] = bv;
            oi[k] = bi;
            win = bi;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) if (id[p] == win) v[p] = -INFINITY;
        __syncthreads();
    }
}
__global__ void k_g4_top_sort(const float * __restrict__ x, const int * __restrict__ xi, int xs, int n, int K, float * __restrict__ ov, int * __restrict__ oi, int os) {
    __shared__ float v[512];
    __shared__ int id[512];
    __shared__ int all;
    const int t = threadIdx.x;   // n <= 512 candidates, a thread each
    x += (size_t) blockIdx.x * xs;
    xi += (size_t) blockIdx.x * xs;
    ov += (size_t) blockIdx.x * os;
    oi += (size_t) blockIdx.x * os;
    v[t] = t < n ? x[t] : -INFINITY;
    id[t] = t < n ? xi[t] : 0x7fffffff;
    if (!t) all = 1;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < n; ++j) rank += v[j] > v[t] || (v[j] == v[t] && id[j] < id[t]);
    if (t < n && rank < K) { ov[rank] = v[t]; oi[rank] = id[t]; }
    if (t < n && t % SHORT == SHORT - 1 && rank < K && v[t] > -INFINITY) all = 0;   // a block's last winner is in: its next one might be too
    __syncthreads();
    if (!t) oi[K] = all;
}
__global__ void k_g4_softcap(float * x, float cap, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

// The scratch buffer, cut once: every place is a multiple of 256 bytes.
struct Scratch {
    size_t n = 0;
    size_t logits, hidden, topv, topi, x, r, t, route, dense, next, moe, q, qn, k, v, ao, part, gate, up, h, qx, gu, qh, eo, gx, probs, ids, weights, perm, src, i0, i1, total;
    static constexpr int C = Gemma4::chunk, P = C * TOP + EXPERTS * (PAD - 1);   // P: expert rows of a pass, padding included
    static int top_blocks(int n) { return (n + 4095) / 4096; }
    explicit Scratch(const Gemma4Config & c) {
        const size_t E = c.n_embd, F = c.n_ff, X = c.expert_ff, Q = c.max_q(), K = c.max_kv();
        auto take = [&](size_t bytes) { const size_t at = n; n += (bytes + 255) & ~size_t(255); return at; };
        logits = take((size_t) Gemma4::few * c.n_vocab * 4);
        hidden = take((size_t) Gemma4::narrow * E * 4);
        topv = take((size_t) Gemma4::few * (top_blocks(c.n_vocab) + 2) * 64 * 4);
        topi = take((size_t) Gemma4::few * (top_blocks(c.n_vocab) + 2) * 64 * 4);
        x = take(C * E * 4); r = take(C * E * 4); t = take(C * E * 4); route = take(C * E * 4); dense = take(C * E * 4);
        next = take(C * q8_bytes(E)); moe = take(C * q8_bytes(E));
        q = take(C * Q * 4); qn = take(C * Q * 4); k = take(C * K * 4); v = take(C * K * 4); ao = take(C * Q * 4);
        part = take((size_t) Gemma4::narrow * c.n_head * std::max((size_t) PARTS_SWA * (256 + 64), (size_t) PARTS_FULL * (512 + 64)) * 4);
        gate = take(C * F * 4); up = take(C * F * 4); h = take(C * F * 4);
        qx = take(C * q8_bytes(std::max({E, Q, F})));
        gu = take(P * 2 * X * 4); qh = take(P * q8_bytes(X)); eo = take(P * E * 4); gx = take(P * q8_bytes(E));
        probs = take(C * EXPERTS * 4); ids = take(C * TOP * 4); weights = take(C * TOP * 4); perm = take(C * TOP * 4);
        src = take(P * 4); i0 = take(P * 8); i1 = take(P * 8); total = take(12);
    }
};

bool is_router(const std::string & n) { return n.find(".ffn_gate_inp.") != std::string::npos; }
bool is_matrix(const TensorInfo & t) { return t.n_dims >= 2 && !is_router(t.name); }
// the embedding rows are read on the host; the same matrix is also the output head unless the file has one
bool skipped(const TensorInfo & t, bool tied) { return t.name == "rope_freqs.weight" || (t.name == "token_embd.weight" && !tied); }

} // namespace

size_t Gemma4::global_bytes(const Gemma4Config & c) {
    size_t n = 0;
    for (int i = 0; i < c.n_layer; ++i) if (!c.is_swa[i]) n += (size_t) cache_width(c, i) * 2 * 2;
    return n;
}

size_t Gemma4::validate(const GGUFFile & f, const Gemma4Config & c) {
    const bool tied = f.find("output.weight") == nullptr;
    std::set<std::string> seen;
    size_t bytes = 0;
    auto fail = [](const std::string & n, const std::string & why) { throw std::runtime_error("gemma4: " + n + ": " + why); };
    auto count = [&](const TensorInfo & t) {
        seen.insert(t.name);
        if (skipped(t, tied)) return;
        const size_t b = is_matrix(t) ? weight_layout(t).bytes : (size_t) (t.ne[0] * t.nrows()) * 4;
        bytes += ((b + 255) & ~size_t(255)) + 256;
    };
    auto vec = [&](const std::string & n, int64_t a, bool must = true) {
        const TensorInfo * t = f.find(n);
        if (!t) { if (must) fail(n, "missing"); return; }
        if (t->ne[0] != a || t->nrows() != 1) fail(n, "unexpected shape");
        count(*t);
    };
    auto mat = [&](const std::string & n, int64_t K, int64_t N, int64_t M = 1) {
        const TensorInfo * t = f.find(n);
        if (!t) fail(n, "missing");
        if (t->ne[0] != K || t->ne[1] != N || t->ne[2] != M || t->ne[3] != 1) fail(n, "unexpected shape");
        if (is_matrix(*t)) {
            const std::string why = matrix_kernel_gap(*t);
            if (!why.empty()) fail(n, why);
            if (M == 1 && ggml_blck_size(t->type) == 1) fail(n, "only quantised matrices are supported");
        }
        count(*t);
    };
    mat("token_embd.weight", c.n_embd, c.n_vocab);
    if (!tied) mat("output.weight", c.n_embd, c.n_vocab);
    vec("output_norm.weight", c.n_embd);
    vec("rope_freqs.weight", c.head_dim / 2);
    for (int i = 0; i < c.n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const int hd = c.hd(i), q = c.n_head * hd, kvw = c.kv_width(i);
        for (const char * n : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight", "post_ffw_norm_1.weight",
                               "post_ffw_norm_2.weight", "pre_ffw_norm_2.weight", "ffn_gate_inp.scale"})
            vec(p + n, c.n_embd);
        vec(p + "attn_q_norm.weight", hd);
        vec(p + "attn_k_norm.weight", hd);
        vec(p + "layer_output_scale.weight", 1, false);
        vec(p + "ffn_down_exps.scale", c.n_expert, false);
        mat(p + "attn_q.weight", c.n_embd, q);
        mat(p + "attn_k.weight", c.n_embd, kvw);
        if (f.find(p + "attn_v.weight")) mat(p + "attn_v.weight", c.n_embd, kvw);   // a file without it: v is k
        mat(p + "attn_output.weight", q, c.n_embd);
        mat(p + "ffn_gate.weight", c.n_embd, c.n_ff);
        mat(p + "ffn_up.weight", c.n_embd, c.n_ff);
        mat(p + "ffn_down.weight", c.n_ff, c.n_embd);
        mat(p + "ffn_gate_inp.weight", c.n_embd, c.n_expert);
        if (f.find(p + "ffn_gate_up_exps.weight")) mat(p + "ffn_gate_up_exps.weight", c.n_embd, 2 * c.expert_ff, c.n_expert);
        else {
            mat(p + "ffn_gate_exps.weight", c.n_embd, c.expert_ff, c.n_expert);
            mat(p + "ffn_up_exps.weight", c.n_embd, c.expert_ff, c.n_expert);
        }
        mat(p + "ffn_down_exps.weight", c.expert_ff, c.n_embd, c.n_expert);
    }
    for (auto & t : f.tensors()) if (!seen.count(t.name)) fail(t.name, "a tensor this engine does not know");
    return bytes;
}

// the drafter's shape: what the model's own config fixes, and its width and feed-forward
struct DraftShape { int layers, embd, ff; };
static DraftShape draft_shape(const GGUFFile & d, const Gemma4Config & c) {
    auto need = [](bool ok, const char * what) { if (!ok) throw std::runtime_error(std::string("gemma4 drafter: ") + what); };
    need(d.arch() == "gemma4-assistant", "not a gemma4-assistant file");
    DraftShape s{(int) d.get_int(".block_count"), (int) d.get_int(".embedding_length"), (int) d.get_int(".feed_forward_length")};
    need(d.get_int(".embedding_length_out") == c.n_embd, "made for another model width");
    need(s.layers > 0 && s.layers <= 16 && (s.embd == 1024 || s.embd == 256) && s.ff % 64 == 0, "a width without kernels");   // G4_ROWS
    for (auto & t : d.tensors())
        if (is_matrix(t) && (ggml_blck_size(t.type) == 1 || !matrix_kernel_gap(t).empty())) throw std::runtime_error("gemma4 drafter: " + t.name + ": no kernel for " + ggml_type_name(t.type));
    need(d.get_int(".attention.head_count") == c.n_head && d.get_int(".attention.key_length") == c.head_dim && d.get_int(".attention.key_length_swa") == c.head_dim_swa &&
         d.get_int(".attention.sliding_window") == c.n_swa, "its attention does not fit the model's cache");
    need(c.n_layer >= 2 && !c.is_swa[c.n_layer - 1] && c.is_swa[c.n_layer - 2], "the model's last two layers are not a sliding and a global one");
    const TensorInfo & e = d.at("token_embd.weight");
    need(e.ne[0] == s.embd && e.ne[1] == c.n_vocab, "vocabulary");
    return s;
}
struct Drafter {
    struct Layer {
        const float * attn_norm, * post_attn, * ffn_norm, * post_ffn, * q_norm;
        const DevMat * q, * o, * gate, * up, * down;
        float scale = 1;
        bool swa;
    };
    DraftShape s;
    Weights w;
    std::vector<Layer> layers;
    const DevMat * pre, * post, * head;
    const float * out_norm;
    DevBuf buf;
    float * in, * x, * r, * a, * q, * qn, * gate, * up, * down, * logits;   // in: the token's embedding row, then the hidden state
    void * qin, * next, * qx;
    static bool skip(const TensorInfo & t) { return t.name == "rope_freqs.weight"; }   // the model's own
    static size_t scratch(const DraftShape & s, const Gemma4Config & c, Drafter * d) {
        size_t n = 0;
        auto take = [&](auto *& p, size_t bytes) {
            if (d) p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(d->buf.as<char>() + n);
            n += (bytes + 255) & ~size_t(255);
        };
        Drafter * o = d;
        float * f = nullptr;
        void * v = nullptr;
        const size_t E = s.embd, Q = c.max_q();
        take(o ? o->in : f, 2 * (size_t) c.n_embd * 4); take(o ? o->x : f, E * 4); take(o ? o->r : f, E * 4); take(o ? o->a : f, E * 4);
        take(o ? o->q : f, Q * 4); take(o ? o->qn : f, Q * 4); take(o ? o->gate : f, (size_t) s.ff * 4); take(o ? o->up : f, (size_t) s.ff * 4);
        take(o ? o->down : f, E * 4); take(o ? o->logits : f, (size_t) c.n_vocab * 4);
        take(o ? o->qin : v, q8_bytes(2 * c.n_embd)); take(o ? o->next : v, q8_bytes(E)); take(o ? o->qx : v, q8_bytes(std::max<size_t>(Q, s.ff)));
        return n;
    }
    Drafter(const GGUFFile & f, const Gemma4Config & c) : s(draft_shape(f, c)) {
        w.load(f, is_matrix, skip);
        pre = &w.mat("nextn.pre_projection.weight"); post = &w.mat("nextn.post_projection.weight"); head = &w.mat("token_embd.weight");
        out_norm = w.vec("output_norm.weight");
        if (pre->L.K != 2 * c.n_embd || pre->L.N != s.embd || post->L.K != s.embd || post->L.N != c.n_embd) throw std::runtime_error("gemma4 drafter: projections");
        const auto swa = f.get_int_arr(".attention.sliding_window_pattern", s.layers);
        for (int i = 0; i < s.layers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            auto M = [&](const char * n, int64_t K, int64_t N) {
                const DevMat & m = w.mat(p + n + ".weight");
                if (m.L.K != K || m.L.N != N) throw std::runtime_error("gemma4 drafter: " + p + n + " shape");
                return &m;
            };
            Layer l;
            l.swa = swa.at(i) != 0;
            const int64_t q = (int64_t) c.n_head * (l.swa ? c.head_dim_swa : c.head_dim);
            l.attn_norm = w.vec(p + "attn_norm.weight"); l.post_attn = w.vec(p + "post_attention_norm.weight");
            l.ffn_norm = w.vec(p + "ffn_norm.weight"); l.post_ffn = w.vec(p + "post_ffw_norm.weight"); l.q_norm = w.vec(p + "attn_q_norm.weight");
            l.q = M("attn_q", s.embd, q); l.o = M("attn_output", q, s.embd);
            l.gate = M("ffn_gate", s.embd, s.ff); l.up = M("ffn_up", s.embd, s.ff); l.down = M("ffn_down", s.ff, s.embd);
            const TensorInfo & sc = f.at(p + "layer_output_scale.weight");
            if (sc.type != GGML_TYPE_F32) throw std::runtime_error("gemma4 drafter: " + sc.name);
            memcpy(&l.scale, f.data(sc), 4);
            layers.push_back(l);
        }
        buf.alloc(scratch(s, c, nullptr));
        scratch(s, c, this);
    }
};

struct Gemma4::Engine {
    struct Layer {
        const float * attn_norm, * post_attn, * ffn_norm, * post_ffn, * post_dense, * post_moe, * pre_moe;
        const float * q_norm, * k_norm, * router, * router_scale, * expert_scale;
        const DevMat * qkv[4] = {}, * gu[4] = {};   // q, k, v and gate, up in four pieces of about one size (mv_q8_quad)
        const DevMat * q, * k, * v, * o, * gate, * up, * down, * e_gate, * e_up, * e_gu, * e_down;
        float out_scale = 1;
        int2 step, mmq;        // an item's rows and kind: gate / up, down
    };
    const GGUFFile & f;
    const TensorInfo & emb;
    Weights w;
    std::vector<Layer> layers;
    const float * out_norm;
    const DevMat * head;
    DevBuf inv_swa, inv_full;      // RoPE: the angle a position, per pair of values
    hipStream_t stream = nullptr;
    float * rows = nullptr;        // pinned: a pass's embedding rows
    hipEvent_t copied = nullptr;   // the last pass's rows are on the card
    bool pending = false;
    Scratch at;
    DGraphs graphs;
    DStepBuf step;
    const bool prof = getenv("G9_GEMMA_PROF") && atoi(getenv("G9_GEMMA_PROF"));
    std::map<std::string, std::pair<double, long>> laps;   // ms, tokens
    std::chrono::steady_clock::time_point lap_t;
    const char * lap_kind = "";
    void lap(const std::string & what, int n) {
        G9_CK(hipStreamSynchronize(stream));
        const auto now = std::chrono::steady_clock::now();
        auto & p = laps[lap_kind + what];
        p.first += std::chrono::duration<double, std::milli>(now - lap_t).count();
        p.second += n;
        lap_t = now;
    }
    std::unique_ptr<Drafter> drafter;
    float * draft_row = nullptr;   // pinned: the embedding row of a draft step's token
    float * top_v = nullptr;       // pinned: topk's results, values then ids
    bool wide;                     // G9_GEMMA_GEMM (default 1): prompts in batched matmuls; 0: the decode kernels, the same bits as decode
    std::unique_ptr<Gemm> gemm;
    rocblas_handle blas = nullptr;
    int band = getenv("G9_GEMMA_BAND") ? std::max(16, atoi(getenv("G9_GEMMA_BAND"))) : 256;   // tokens a step of a sliding layer's prompt attention
    DevBuf qh, sc, oh, tiles, kl, vl;   // attention_wide: q rows, scores, sums, TileState a row; a ring's keys and values in order

    Engine(const GGUFFile & file, const Gemma4Config & c, const GGUFFile * draft) : f(file), emb(file.at("token_embd.weight")), at(c) {
        const bool tied = !f.find("output.weight");
        wide = !getenv("G9_GEMMA_GEMM") || atoi(getenv("G9_GEMMA_GEMM")) != 0;
        if (wide) mv_set_mmq_k(true);
        w.load(f, is_matrix, [tied](const TensorInfo & t) { return skipped(t, tied); });
        out_norm = w.vec("output_norm.weight");
        head = &w.mat(tied ? "token_embd.weight" : "output.weight");
        for (int i = 0; i < c.n_layer; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            auto V = [&](const char * n) { return w.vec(p + n); };
            auto M = [&](const char * n) { return w.find_mat(p + n + ".weight"); };
            Layer l;
            l.attn_norm = V("attn_norm.weight"); l.post_attn = V("post_attention_norm.weight");
            l.ffn_norm = V("ffn_norm.weight"); l.post_ffn = V("post_ffw_norm.weight");
            l.post_dense = V("post_ffw_norm_1.weight"); l.post_moe = V("post_ffw_norm_2.weight"); l.pre_moe = V("pre_ffw_norm_2.weight");
            l.q_norm = V("attn_q_norm.weight"); l.k_norm = V("attn_k_norm.weight");
            l.router = V("ffn_gate_inp.weight"); l.router_scale = V("ffn_gate_inp.scale");
            l.expert_scale = w.find_vec(p + "ffn_down_exps.scale");
            l.q = M("attn_q"); l.k = M("attn_k"); l.v = M("attn_v"); l.o = M("attn_output");
            l.gate = M("ffn_gate"); l.up = M("ffn_up"); l.down = M("ffn_down");
            auto cut = [&](const char * n, int pieces, int unit, const DevMat ** out) {   // whole heads, or 64-row groups
                const std::string full = p + n + ".weight";
                const int64_t N = w.mat(full).L.N, step = (N + unit * pieces - 1) / (unit * pieces) * unit;
                for (int j = 0; j < pieces; ++j) {
                    const std::string name = full + "#" + std::to_string(j);
                    w.add_row_view(full, name, j * step, std::min(step, N - j * step));
                    out[j] = &w.mat(name);
                }
            };
            cut("attn_q", l.v ? 2 : 3, c.hd(i), l.qkv);
            l.qkv[l.v ? 2 : 3] = l.k;
            if (l.v) l.qkv[3] = l.v;
            cut("ffn_gate", 2, 64, l.gu);
            cut("ffn_up", 2, 64, l.gu + 2);
            l.e_gate = M("ffn_gate_exps"); l.e_up = M("ffn_up_exps"); l.e_gu = M("ffn_gate_up_exps"); l.e_down = M("ffn_down_exps");
            auto item = [&](const DevMat & a, const DevMat * b, int & step, int & mmq) {
                step = wide ? mv_mmq_cols(a) : 0;
                if (b && mv_mmq_cols(*b) != step) step = 0;
                mmq = step != 0;   // 2: this file's own kernel
                if (wide && !step && q51_fits(a) && (!b || q51_fits(*b))) { step = 16; mmq = 2; }
                if (!step) step = std::min(mv_q8_items_nt(a), b ? mv_q8_items_nt(*b) : PAD);
                if (b && !mmq && mv_q8_items_nt(a) != mv_q8_items_nt(*b)) step = 0;
                if (step < 1 || (!mmq && PAD % step)) throw std::runtime_error("gemma4: no grouped kernel for the experts of layer " + std::to_string(i));
            };
            item(l.e_gu ? *l.e_gu : *l.e_gate, l.e_gu ? nullptr : l.e_up, l.step.x, l.mmq.x);
            item(*l.e_down, nullptr, l.step.y, l.mmq.y);
            if (const TensorInfo * s = f.find(p + "layer_output_scale.weight")) {
                if (s->type == GGML_TYPE_F32) memcpy(&l.out_scale, f.data(*s), 4);
                else ggml_get_type_traits(s->type)->to_float(f.data(*s), &l.out_scale, 1);
            }
            layers.push_back(l);
        }
        // ggml's angles: base^(-2 i / dims), on the global layers divided by rope_freqs (1e30: a pair that does not turn)
        const TensorInfo & rf = f.at("rope_freqs.weight");
        std::vector<float> div(rf.ne[0]), inv;
        if (rf.type == GGML_TYPE_F32) memcpy(div.data(), f.data(rf), div.size() * 4);
        else ggml_get_type_traits(rf.type)->to_float(f.data(rf), div.data(), (int64_t) div.size());
        auto angles = [&](DevBuf & b, int hd, double base, const float * d) {
            inv.resize(hd / 2);
            for (int i = 0; i < hd / 2; ++i) inv[i] = (float) (std::pow(base, -2.0 * i / hd) / (d ? (double) d[i] : 1.0));
            b.alloc(inv.size() * 4);
            G9_CK(hipMemcpy(b.p, inv.data(), b.n, hipMemcpyHostToDevice));
        };
        angles(inv_swa, c.head_dim_swa, c.rope_base_swa, nullptr);
        angles(inv_full, c.head_dim, c.rope_base, div.data());
        step.alloc();
        G9_CK(hipHostMalloc((void **) &rows, (size_t) chunk * c.n_embd * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &draft_row, (size_t) c.n_embd * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &top_v, (size_t) few * 65 * 8, hipHostMallocDefault));
        if (draft) drafter = std::make_unique<Drafter>(*draft, c);
        G9_CK(hipEventCreateWithFlags(&copied, hipEventDisableTiming));
        G9_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        if (!wide) return;
        gemm = std::make_unique<Gemm>(stream);
        if (rocblas_create_handle(&blas) != rocblas_status_success || rocblas_set_stream(blas, stream) != rocblas_status_success)
            throw std::runtime_error("gemma4: rocBLAS");
    }
    ~Engine() {
        for (auto & [k, v] : laps) fprintf(stderr, "gemma4: %-24s %8.1f ms, %.3f ms a token\n", k.c_str(), v.first, v.first / v.second);
        if (stream) (void) hipStreamSynchronize(stream);
        graphs.invalidate();
        gemm.reset();
        if (blas) (void) rocblas_destroy_handle(blas);
        if (copied) (void) hipEventDestroy(copied);
        for (float * p : {rows, draft_row, top_v}) if (p) (void) hipHostFree(p);
        if (stream) (void) hipStreamDestroy(stream);
    }
};

Gemma4::Gemma4(const GGUFFile & f, const Gemma4Config & cfg, int ctx, const GGUFFile * draft) : c(cfg), capacity(ctx) {
    if (ctx < 1 || ctx > c.n_ctx_train) throw std::invalid_argument("gemma4: context");
    validate(f, c);
    engine = std::make_unique<Engine>(f, c, draft);
    work.alloc(engine->at.n);
    rings.alloc(c.sliding_row_bytes() * ring_rows(c));
    kv.alloc(global_bytes(c) * (size_t) ctx);
    if (engine->wide) reserve_wide();
    G9_CK(hipMemset(rings.p, 0, rings.n));   // a checkpoint copies the whole ring
}
Gemma4::~Gemma4() { if (engine) (void) hipStreamSynchronize(engine->stream); }
hipStream_t Gemma4::stream() const { return engine->stream; }

FitPlan Gemma4::fit(const GGUFFile & f, const Gemma4Config & c, bool card, const GGUFFile * draft) {
    FitPlan p;
    p.weights = validate(f, c);
    p.per_token = global_bytes(c);
    p.per_slot = c.sliding_row_bytes() * ring_rows(c);
    p.fixed = Scratch(c).n + ((size_t) 1024 << 20);   // the batched matmuls' own buffers and room for the runtime
    if (draft) {
        for (auto & t : draft->tensors())
            if (!Drafter::skip(t)) p.weights += (((is_matrix(t) ? weight_layout(t).bytes : (size_t) (t.ne[0] * t.nrows()) * 4) + 255) & ~size_t(255)) + 256;
        p.fixed += Drafter::scratch(draft_shape(*draft, c), c, nullptr);
    }
    if (card) { p.free = device_free_bytes(); p.total = device_total_bytes(); }
    return p;
}

void Gemma4::read(const int32_t * tokens, int n, bool logits) {
    if (n < 1 || n > chunk || n > capacity - past) throw std::invalid_argument("gemma4: read past the context");
    for (int i = 0; i < n; ++i) if (tokens[i] < 0 || tokens[i] >= c.n_vocab) throw std::out_of_range("gemma4: token id");
    const int step = engine->wide ? chunk : narrow;
    for (int i = 0; i < n; i += step) forward(tokens + i, std::min(step, n - i), logits && i + step >= n ? LAST : NONE);
}
bool Gemma4::takes_rows() const { return engine->wide; }
void Gemma4::read_rows(const float * rows, int n, bool logits) {
    if (!engine->wide) throw std::runtime_error("gemma4: pictures need the batched prompt path (G9_GEMMA_GEMM=0 is set)");
    if (n < 1 || n > chunk || n > capacity - past) throw std::invalid_argument("gemma4: a picture past the context, or of more than a pass");
    for (size_t i = 0; i < (size_t) n * c.n_embd; ++i) if (!std::isfinite(rows[i])) throw std::invalid_argument("gemma4: a picture's rows are not finite");
    forward(nullptr, n, logits ? LAST : NONE, rows);
}
void Gemma4::prefill(const std::vector<int32_t> & t) {
    for (size_t i = 0; i < t.size(); i += chunk) {
        const int n = (int) std::min<size_t>(chunk, t.size() - i);
        read(t.data() + i, n, i + n == t.size());
    }
}
void Gemma4::logits_to_host(float * out, int row) {
    G9_CK(hipMemcpyAsync(out, work.as<char>() + engine->at.logits + (size_t) row * c.n_vocab * 4, (size_t) c.n_vocab * 4, hipMemcpyDeviceToHost, engine->stream));
    G9_CK(hipStreamSynchronize(engine->stream));
    for (int i = 0; i < c.n_vocab; ++i) if (!std::isfinite(out[i])) throw std::runtime_error("gemma4: non-finite logits");
}

static int up64(int n) { return (n + 63) / 64 * 64 + 64; }
// The buffers of attention_wide: of one tile of scores, whatever the context
void Gemma4::reserve_wide() {
    Engine & e = *engine;
    size_t scores = 0, sums = 0, rows = 0;
    for (int i = 0; i < c.n_layer; ++i) {
        const int kh = c.n_head_kv[i], step = c.is_swa[i] ? e.band : chunk, keys = std::min(TILE, c.is_swa[i] ? c.n_swa + chunk : capacity);   // a picture's pass: its window and all of itself
        scores = std::max(scores, (size_t) up64(step * c.n_head / kh) * keys * kh * 2);
        sums = std::max(sums, (size_t) c.n_head * step * c.hd(i) * 2);
        if (c.is_swa[i]) rows = std::max(rows, (size_t) (c.n_swa + chunk) * (c.kv_width(i) + 64) * 2);
    }
    e.sc.alloc(scores);
    e.qh.alloc(sums);
    e.oh.alloc(sums);
    e.kl.alloc(rows);
    e.vl.alloc(rows);
    e.tiles.alloc((size_t) c.n_head * chunk * sizeof(TileState));
}

// softmax(q . k) v of a prompt pass over keys [keys][ldk] in order; row 0 of the pass is key `first`. Per kv head: scores = q . K,
// probabilities, then V . probabilities. rocBLAS multiplies fp16 by a transposed second matrix several times faster than by a plain one here
// (as Glimmer::attn_pf_h found), so the scores are made in that order from the start. Their rows are 64 values longer than needed: at a
// power of two of bytes a whole column would sit on one memory channel. These matmuls also ADD in fp16: 8,192 equal terms give a quarter
// of their sum. So the keys go in tiles of TILE, each normalised on its own, and the tiles come together in fp32 (an online softmax). A
// sliding layer goes in steps of tokens, each with the keys it can see
void Gemma4::attention_wide(const float * q, const void * k, const void * v, float * out, int nt, int hd, int kv_heads, int ldk, int first, int keys, int window, bool whole) {
    Engine & e = *engine;
    hipStream_t st = e.stream;
    const int G = c.n_head / kv_heads, step = window ? std::min(nt, e.band) : nt;
    const uint16_t one = 0x3C00, zero = 0;
    auto lap = [&, n0 = nt](const char * what) { if (e.prof) e.lap(std::string(window ? "  sliding " : "  global ") + what, n0); };
    lap("before");
    auto ok = [](rocblas_status s) { if (s != rocblas_status_success) throw std::runtime_error("gemma4: rocBLAS gemm"); };
    const auto f16 = rocblas_datatype_f16_r;
    for (int t = 0; t < nt; t += step) {
        const int n = std::min(step, nt - t), rows = n * G, lo = window ? std::max(0, first + t - window + 1) : 0, hi = whole ? keys : std::min(keys, first + t + n), lt = up64(rows);
        const size_t at = (size_t) t * c.n_head * hd;
        const rocblas_stride sq = (rocblas_stride) rows * hd;
        const dim3 grid(hd / 64, n, c.n_head);
        k_g4_take_q<<<grid, 64, 0, st>>>(e.qh.as<__half>(), q + at, G, c.n_head, hd);
        lap("q");
        for (int k0 = lo; k0 < hi; k0 += TILE) {
            const int nk = std::min(TILE, hi - k0);
            const __half * kt = (const __half *) k + (size_t) k0 * ldk, * vt = (const __half *) v + (size_t) k0 * ldk;
            ok(rocblas_gemm_strided_batched_ex(e.blas, rocblas_operation_transpose, rocblas_operation_none, rows, nk, hd, &one, e.qh.p, f16, hd, sq, kt, f16, ldk, hd,
                                               &zero, e.sc.p, f16, lt, (rocblas_stride) nk * lt, e.sc.p, f16, lt, (rocblas_stride) nk * lt, kv_heads, f16,
                                               rocblas_gemm_algo_standard, 0, 0));
            lap("scores");
            k_g4_softmax<<<dim3((rows + 63) / 64, kv_heads), 512, 0, st>>>(e.sc.as<__half>(), e.tiles.as<TileState>(), k0 == lo, rows, nk, lt, G, first + t - k0, window, whole ? keys - 1 - k0 : -1);
            lap("softmax");
            ok(rocblas_gemm_strided_batched_ex(e.blas, rocblas_operation_none, rocblas_operation_transpose, hd, rows, nk, &one, vt, f16, ldk, hd, e.sc.p, f16, lt,
                                               (rocblas_stride) nk * lt, &zero, e.oh.p, f16, hd, sq, e.oh.p, f16, hd, sq, kv_heads, f16, rocblas_gemm_algo_standard, 0, 0));
            lap("values");
            k_g4_put_o<<<grid, 64, 0, st>>>(out + at, e.oh.as<__half>(), e.tiles.as<TileState>(), G, c.n_head, hd);
            lap("sums");
        }
    }
}

void Gemma4::forward(const int32_t * tokens, int nt, int want, const float * rows_in) {
    Engine & e = *engine;
    hipStream_t st = e.stream;
    const int E = c.n_embd, F = c.n_ff, X = c.expert_ff;
    const Scratch & a = e.at;
    char * base = work.as<char>();
    auto fp = [&](size_t o) { return (float *) (base + o); };
    auto ip = [&](size_t o) { return (int *) (base + o); };
    float * x = fp(a.x);

    // the rows go up from pinned memory, ordered on the stream before the pass (or its replayed graph)
    if (e.pending) G9_CK(hipEventSynchronize(e.copied));
    const float es = sqrtf((float) E);
    if (rows_in) memcpy(e.rows, rows_in, (size_t) nt * E * 4);   // a picture's rows go in as they are, without the scale of a token's
    else for (int t = 0; t < nt; ++t) {
        float * r = e.rows + (size_t) t * E;
        embed_row(e.f, e.emb, tokens[t], r);
        for (int i = 0; i < E; ++i) r[i] *= es;
    }
    G9_CK(hipMemcpyAsync(x, e.rows, (size_t) nt * E * 4, hipMemcpyHostToDevice, st));
    G9_CK(hipEventRecord(e.copied, st));
    e.pending = true;
    e.step.set(st, 0, rows_in ? 0 : tokens[0], past);

    // G9_GEMMA_PROF=1: every section of a pass timed on its own (synchronising, no graph)
    const bool prof = e.prof;
    e.lap_kind = nt == 1 ? "decode " : nt <= few ? "check " : "prompt ";
    e.lap_t = std::chrono::steady_clock::now();
    auto lap = [&](const std::string & what) { if (prof) e.lap(what, nt); };
    lap("rows");
    const bool big = nt > narrow || rows_in;   // batched matmuls (e.wide: read() cuts a pass otherwise)
    if (big) e.gemm->begin();
    auto pass = [&] {
        const int * pos = e.step.pos();
        float * r = fp(a.r), * t = fp(a.t), * dense = fp(a.dense);
        void * qx = base + a.qx, * next = base + a.next, * qm = base + a.moe;
        auto norm = [&](float * y, const float * in, const float * w, int n, int rows) { k_g4_norm<<<rows, 64, 0, st>>>(y, in, w, n, c.eps); };
        auto mul = [&](const DevMat * m, const void * q8, float * out) { mv_q8(*m, 0, q8, m->L.K / QK8, out, m->L.N, nt, st); };
        __half * ring = rings.as<__half>(), * glob = kv.as<__half>();
        if (!big) G4_ROWS(E, k_g4_norm_q8, <<<nt, 256, 0, st>>>(x, e.layers[0].attn_norm, next, nullptr, c.eps));
        for (int il = 0; il < c.n_layer; ++il) {
            const Engine::Layer & l = e.layers[il];
            // ---- attention. A narrow pass finds the layer's q8_1 input in `next`
            const int hd = c.hd(il), kh = c.n_head_kv[il], kw = c.kv_width(il);
            const bool swa = c.is_swa[il];
            float * q = fp(a.q), * qn = fp(a.qn), * k = fp(a.k), * v = fp(a.v), * ao = fp(a.ao);
            int heads_cut = c.n_head;   // q in one piece
            if (big) {
                const DevMat * m[] = {l.q, l.k, l.v};
                float * o[] = {q, k, v};
                norm(t, x, l.attn_norm, E, nt);
                e.gemm->run_multi(m, l.v ? 3 : 2, t, E, o, nt);
            } else {
                const int64_t s0 = l.qkv[0]->L.N;
                const void * y[] = {next, next, next, next};
                float * o[] = {q, q + nt * s0, l.v ? k : q + 2 * nt * s0, l.v ? v : k};
                if (nt <= few && mv_q8_quad(l.qkv, y, o, st, nullptr, nt)) heads_cut = (int) (s0 / hd);
                else {
                    mul(l.q, next, q);
                    mul(l.k, next, k);
                    if (l.v) mul(l.v, next, v);
                }
            }
            lap("qkv");
            const int rows = swa ? ring_rows(c) : capacity, window = swa ? c.n_swa : 0;
            __half *& place = swa ? ring : glob;   // K [rows][kw], then V
            const int cw = cache_width(c, il), kd = big && swa ? kw + 64 : cw;   // values between cache rows, and between kl's
            __half * K = place, * V = K + (size_t) rows * cw;
            place = V + (size_t) rows * cw;
            const dim3 blocks(c.n_head + 2 * kh, nt);
            // A wide pass has the window's keys in order in kl / vl: the ring's rows, then its own. Its last rows go to the ring after
            const int from = std::max(0, past - c.n_swa + 1), old = past - from;
            __half * Kd = K, * Vd = V;
            int wrap = rows;
            if (big && swa) {
                if (old) {
                    k_g4_unroll<<<dim3(kw / 64, old), 64, 0, st>>>(e.kl.as<__half>(), K, from, rows, kd, cw, true);
                    k_g4_unroll<<<dim3(kw / 64, old), 64, 0, st>>>(e.vl.as<__half>(), V, from, rows, kd, cw, true);
                }
                Kd = e.kl.as<__half>() - (size_t) from * kd;   // row = position
                Vd = e.vl.as<__half>() - (size_t) from * kd;
                wrap = 1 << 30;
            }
            const float * inv = (swa ? e.inv_swa : e.inv_full).as<float>(), * vin = l.v ? v : k;   // a file without attn_v takes k's own values
            if (hd == 256) k_g4_heads<256><<<blocks, 64, 0, st>>>(qn, q, heads_cut, nt, k, vin, l.q_norm, l.k_norm, inv, Kd, Vd, pos, c.n_head, kh, wrap, kd, c.eps);
            else k_g4_heads<512><<<blocks, 64, 0, st>>>(qn, q, heads_cut, nt, k, vin, l.q_norm, l.k_norm, inv, Kd, Vd, pos, c.n_head, kh, wrap, kd, c.eps);
            lap("heads");
            if (big && swa) {
                attention_wide(qn, e.kl.p, e.vl.p, ao, nt, hd, kh, kd, old, old + nt, window, rows_in != nullptr);
                const int n = std::min(nt, rows), skip = old + nt - n;
                k_g4_unroll<<<dim3(kw / 64, n), 64, 0, st>>>(e.kl.as<__half>() + (size_t) skip * kd, K, from + skip, rows, kd, cw, false);
                k_g4_unroll<<<dim3(kw / 64, n), 64, 0, st>>>(e.vl.as<__half>() + (size_t) skip * kd, V, from + skip, rows, kd, cw, false);
            } else if (big) attention_wide(qn, K, V, ao, nt, hd, kh, cw, past, past + nt, 0);
            else {
                float * part = fp(a.part);
                const dim3 sums(c.n_head, nt);
                if (swa && hd == 256 && c.n_head == 2 * kh) {
                    k_g4_attn<256, 2, PARTS_SWA><<<dim3(kh, nt, PARTS_SWA), 64, 0, st>>>(part, qn, K, V, pos, kh, window, rows, cw);
                    k_g4_attn_sum<256, PARTS_SWA><<<sums, 256, 0, st>>>(qx, part, pos, c.n_head, window);
                } else if (!swa && hd == 512 && c.n_head == 8 * kh) {
                    k_g4_attn<512, 8, PARTS_FULL><<<dim3(kh, nt, PARTS_FULL), 64, 0, st>>>(part, qn, K, V, pos, kh, window, rows, cw);
                    k_g4_attn_sum<512, PARTS_FULL><<<sums, 256, 0, st>>>(qx, part, pos, c.n_head, window);
                } else throw std::runtime_error("gemma4: no attention kernel for these heads");
            }
            lap(swa ? "attention sliding" : "attention global");
            if (big) e.gemm->run(*l.o, ao, l.o->L.K, t, E, nt);
            else mul(l.o, qx, t);
            lap("output");
            // ---- the feed-forwards' inputs, the dense one and (in the same launch when it can be) the router
            float * gate = fp(a.gate), * up = fp(a.up), * h = fp(a.h), * route = fp(a.route), * probs = fp(a.probs);
            G4_ROWS(E, k_g4_mid, <<<dim3(big ? 1 : E / 256, nt), 256, 0, st>>>(x, t, r, qx, qm, route, l.post_attn, l.ffn_norm, l.pre_moe, l.router_scale, c.eps, 1.0f / sqrtf((float) E)));
            lap("mid");
            bool routed = false;
            if (big) {
                const DevMat * m[] = {l.gate, l.up};
                float * o[] = {gate, up};
                norm(t, r, l.ffn_norm, E, nt);
                e.gemm->run_multi(m, 2, t, E, o, nt);
                k_g4_geglu<<<dim3(F / 64, nt), 64, 0, st>>>(h, gate, up, F, F);
                e.gemm->run(*l.down, h, F, dense, E, nt);
            } else {
                const int64_t s0 = l.gu[0]->L.N;
                const void * y[] = {qx, qx, qx, qx};
                float * o[] = {gate, gate + nt * s0, up, up + nt * s0};
                F32Jobs job{};
                job.W[0] = l.router; job.x[0] = route; job.y[0] = probs; job.n0[1] = EXPERTS; job.nj = 1; job.K = E;
                routed = nt <= few && mv_q8_quad(l.gu, y, o, st, &job, nt);
                if (!routed) { mul(l.gate, qx, gate); mul(l.up, qx, up); }
                k_g4_geglu_q8<<<dim3(F / 64, nt), 64, 0, st>>>(qx, gate, up, F, F, routed ? (int) s0 : 0, nt);
                mul(l.down, qx, dense);
            }
            lap("dense ffn");
            // ---- the experts
            int * ids = ip(a.ids), * perm = nullptr;
            float * weights = fp(a.weights), * gu = fp(a.gu), * eo = fp(a.eo);
            void * qh = base + a.qh;
            if (big) {
                const float one = 1, zero = 0;
                if (rocblas_sgemm(e.blas, rocblas_operation_transpose, rocblas_operation_none, EXPERTS, nt, E, &one, l.router, E, route, E, &zero, probs, EXPERTS) != rocblas_status_success)
                    throw std::runtime_error("gemma4: rocBLAS router");
            } else if (!routed) k_g4_router<<<dim3(EXPERTS, nt), 256, 0, st>>>(probs, route, l.router, E);
            k_g4_route<<<nt, 64, 0, st>>>(probs, l.expert_scale, ids, weights);
            lap("router");
            if (nt <= few) {   // no host round trip: a graph can hold it
                const int nz = nt * TOP;
                const void * y = qm;
                if (nt > 1) { k_g4_spread<<<nz, 256, 0, st>>>((const int *) qm, (int *) (base + a.gx), (int) (q8_bytes(E) / 4)); y = base + a.gx; }
                const int64_t ys = nt > 1 ? E / QK8 : 0;
                bool ok = true;
                if (l.e_gu) ok = mv_q8_ids(*l.e_gu, ids, nz, y, ys, gu, 2 * X, st);
                else if (!mv_q8_ids2(*l.e_gate, *l.e_up, ids, nz, y, ys, gu, gu + X, 2 * X, st))
                    ok = mv_q8_ids(*l.e_gate, ids, nz, y, ys, gu, 2 * X, st) && mv_q8_ids(*l.e_up, ids, nz, y, ys, gu + X, 2 * X, st);
                k_g4_geglu_q8<<<dim3(X / 64, nz), 64, 0, st>>>(qh, gu, gu + X, 2 * X, X, 0, 0);
                ok = ok && mv_q8_ids(*l.e_down, ids, nz, qh, X / QK8, eo, E, st);
                if (!ok) throw std::runtime_error("gemma4: no kernel for the experts of layer " + std::to_string(il));
            } else {
                perm = ip(a.perm);
                int * src = ip(a.src), * i0 = ip(a.i0), * i1 = ip(a.i1);
                k_g4_group<<<1, EXPERTS, 0, st>>>(ids, nt * TOP, l.step, l.mmq, perm, src, (int2 *) i0, (int2 *) i1, ip(a.total));
                int tot[3] = {};
                G9_CK(hipMemcpyAsync(tot, ip(a.total), 12, hipMemcpyDeviceToHost, st));
                G9_CK(hipStreamSynchronize(st));
                const int n = tot[0];
                if (n < nt * TOP || n > Scratch::P || n % PAD) throw std::runtime_error("gemma4: bad expert groups");
                void * gx = base + a.gx;
                k_g4_gather<<<n, 256, 0, st>>>(src, (const int *) qm, (int *) gx, (int) (q8_bytes(E) / 4));
                auto items = [&](const DevMat & m, int mmq, const int * it, int ni, const void * y, int64_t ys, float * out, int64_t os) {
                    return mmq == 2 ? q51_items(m, it, ni, y, ys, out, os, st) : mmq ? mv_mmq_items(m, it, ni, y, ys, out, os, st) : mv_q8_items(m, it, ni, y, ys, out, os, st);
                };
                lap("experts sort");
                bool ok = items(l.e_gu ? *l.e_gu : *l.e_gate, l.mmq.x, i0, tot[1], gx, E / QK8, gu, 2 * X);
                if (!l.e_gu) ok = ok && items(*l.e_up, l.mmq.x, i0, tot[1], gx, E / QK8, gu + X, 2 * X);
                lap("experts gate, up");
                k_g4_geglu_q8<<<dim3(X / 64, n), 64, 0, st>>>(qh, gu, gu + X, 2 * X, X, 0, 0);
                ok = ok && items(*l.e_down, l.mmq.y, i1, tot[2], qh, X / QK8, eo, E);
                if (!ok) throw std::runtime_error("gemma4: no grouped kernel for the experts of layer " + std::to_string(il));
            }
            lap("experts");
            const bool end = il + 1 == c.n_layer;
            void * after = big || (end && !want) ? nullptr : next;
            G4_ROWS(E, k_g4_last, <<<dim3(big ? 1 : E / 256, nt), 256, 0, st>>>(x, r, dense, eo, weights, perm, l.post_dense, l.post_moe, l.post_ffn, l.out_scale, after, end ? fp(a.hidden) : nullptr,
                                                end ? e.out_norm : e.layers[il + 1].attn_norm, c.eps));
            lap("last");
        }
        if (want) {
            float * lg = fp(a.logits);
            const char * in = (const char *) next;
            const int rows = want == ALL ? nt : 1;
            if (big) G4_ROWS(E, k_g4_norm_q8, <<<1, 256, 0, st>>>(x + (size_t) (nt - 1) * E, e.out_norm, next, fp(a.hidden), c.eps));
            else in += (nt - rows) * q8_bytes(E);
            mv_q8(*e.head, 0, in, E / QK8, lg, c.n_vocab, rows, st);
            if (c.softcap > 0) k_g4_softcap<<<((size_t) rows * c.n_vocab + 255) / 256, 256, 0, st>>>(lg, c.softcap, rows * c.n_vocab);
            lap("head");
        }
    };
    if (nt <= few && !prof && DGraphs::enabled()) e.graphs.launch(DGraphs::key(nt, want), st, pass);
    else pass();
    G9_CK(hipGetLastError());
    past += nt;
    hidden = big ? 0 : nt - 1;
}

// ---- picking and drafting

void Gemma4::topk(int rows, int K, int32_t * ids, float * vals) {
    if (rows < 1 || rows > few || K < 1 || K > 64) throw std::invalid_argument("gemma4: top-k");
    Engine & e = *engine;
    hipStream_t st = e.stream;
    char * base = work.as<char>();
    const int V = c.n_vocab, nb = Scratch::top_blocks(V), m = nb * K, cs = nb * 64;
    float * lg = (float *) (base + e.at.logits), * cv = (float *) (base + e.at.topv), * fv = cv + (size_t) few * cs;
    int * ci = (int *) (base + e.at.topi), * fi = ci + (size_t) few * cs;
    if (m > 4096) throw std::invalid_argument("gemma4: top-k of this vocabulary");
    if (K > 2 && nb * SHORT <= 512) {
        k_g4_top_short<<<dim3(nb, rows), 1024, 0, st>>>(lg, V, cv, ci, cs);
        k_g4_top_sort<<<rows, 512, 0, st>>>(cv, ci, cs, nb * SHORT, K, fv, fi, K + 1);
        G9_CK(hipMemcpyAsync(e.top_v, fv, (size_t) rows * (K + 1) * 4, hipMemcpyDeviceToHost, st));
        G9_CK(hipMemcpyAsync(e.top_v + few * 65, fi, (size_t) rows * (K + 1) * 4, hipMemcpyDeviceToHost, st));
        G9_CK(hipStreamSynchronize(st));
        const int32_t * hi = (const int32_t *) (e.top_v + few * 65);
        bool all = true;
        for (int r = 0; r < rows; ++r) {
            memcpy(vals + (size_t) r * K, e.top_v + (size_t) r * (K + 1), (size_t) K * 4);
            memcpy(ids + (size_t) r * K, hi + (size_t) r * (K + 1), (size_t) K * 4);
            all = all && hi[(size_t) r * (K + 1) + K];
        }
        for (int i = 0; all && i < rows * K; ++i) if (!std::isfinite(vals[i])) throw std::runtime_error("gemma4: non-finite logits");
        if (all) return;
    }
    k_g4_topk<<<dim3(nb, rows), 1024, 0, st>>>(lg, nullptr, V, V, K, cv, ci, cs);
    k_g4_topk<<<dim3(1, rows), 1024, 0, st>>>(cv, ci, cs, m, K, fv, fi, K);
    G9_CK(hipMemcpyAsync(e.top_v, fv, (size_t) rows * K * 4, hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(e.top_v + few * 64, fi, (size_t) rows * K * 4, hipMemcpyDeviceToHost, st));
    G9_CK(hipStreamSynchronize(st));
    memcpy(vals, e.top_v, (size_t) rows * K * 4);
    memcpy(ids, e.top_v + few * 64, (size_t) rows * K * 4);
    for (int i = 0; i < rows * K; ++i) if (!std::isfinite(vals[i])) throw std::runtime_error("gemma4: non-finite logits");
}

bool Gemma4::has_draft() const { return engine->drafter != nullptr; }

void Gemma4::check(const int32_t * tokens, int n) {
    if (n < 1 || n > few || n > capacity - past) throw std::invalid_argument("gemma4: check past the context");
    for (int i = 0; i < n; ++i) if (tokens[i] < 0 || tokens[i] >= c.n_vocab) throw std::out_of_range("gemma4: token id");
    forward(tokens, n, ALL);
}
// The rows of the tokens that go stay in the cache past the end; the next pass writes over them. The sliding ring has room for them
// beside a window, so none that is still seen was lost.
void Gemma4::keep(int n) {
    const int read = hidden + 1;
    if (n < 1 || n > read) throw std::invalid_argument("gemma4: keep");
    past -= read - n;
    hidden = n - 1;
}

// One token of the chain: its embedding row and the hidden state (from: a row of the last pass's, or -1: the previous step's) through
// the drafter. Every step of a chain asks from the same position, the one after the last read token, over the model's rows before it.
void Gemma4::draft_step(int32_t token, int from) {
    Engine & e = *engine;
    Drafter & d = *e.drafter;
    hipStream_t st = e.stream;
    const int E = d.s.embd;
    embed_row(e.f, e.emb, token, e.draft_row);   // the last step's copy is done: draft() waited for its result
    const float es = sqrtf((float) c.n_embd);
    for (int i = 0; i < c.n_embd; ++i) e.draft_row[i] *= es;
    G9_CK(hipMemcpyAsync(d.in, e.draft_row, (size_t) c.n_embd * 4, hipMemcpyHostToDevice, st));
    if (from >= 0) {
        k_g4_copy<<<1, 256, 0, st>>>(d.in + c.n_embd, (const float *) (work.as<char>() + e.at.hidden) + (size_t) from * c.n_embd, c.n_embd);
        e.step.set(st, 1, token, past);
        e.step.set(st, 2, token, past - 1);
    }
    auto pass = [&] {
        auto mul = [&](const DevMat * m, const void * y, float * out) { mv_q8(*m, 0, y, m->L.K / QK8, out, m->L.N, 1, st); };
        const int * pos = e.step.pos(1), * last = e.step.pos(2);
        float * part = (float *) (work.as<char>() + e.at.part);
        // the model's last sliding and last global layer
        size_t before = 0;
        for (int i = 0; i < c.n_layer - 2; ++i) if (c.is_swa[i]) before += (size_t) cache_width(c, i) * 2;
        const int ring = ring_rows(c), ws = c.kv_width(c.n_layer - 2), wg = c.kv_width(c.n_layer - 1), cs = cache_width(c, c.n_layer - 2), cg = cache_width(c, c.n_layer - 1);
        const __half * Ks = rings.as<__half>() + before * ring, * Vs = Ks + (size_t) ring * cs;
        before = 0;
        for (int i = 0; i < c.n_layer - 1; ++i) if (!c.is_swa[i]) before += (size_t) cache_width(c, i) * 2;
        const __half * Kg = kv.as<__half>() + before * capacity, * Vg = Kg + (size_t) capacity * cg;
        quantize_q8_1(d.in, d.qin, 2 * c.n_embd, 1, st);
        mul(d.pre, d.qin, d.x);
        G4_ROWS(E, k_g4_norm_q8, <<<1, 256, 0, st>>>(d.x, d.layers[0].attn_norm, d.next, nullptr, c.eps));
        for (size_t il = 0; il < d.layers.size(); ++il) {
            const Drafter::Layer & l = d.layers[il];
            mul(l.q, d.next, d.q);
            if (l.swa) {
                const int kh = ws / 256;
                k_g4_heads<256><<<c.n_head, 64, 0, st>>>(d.qn, d.q, c.n_head, 1, nullptr, nullptr, l.q_norm, nullptr, e.inv_swa.as<float>(), nullptr, nullptr, pos, c.n_head, 0, 1, 0, c.eps);
                k_g4_attn<256, 2, PARTS_SWA><<<dim3(kh, 1, PARTS_SWA), 64, 0, st>>>(part, d.qn, Ks, Vs, last, kh, c.n_swa - 1, ring, cs);
                k_g4_attn_sum<256, PARTS_SWA><<<c.n_head, 256, 0, st>>>(d.qx, part, last, c.n_head, c.n_swa - 1);
            } else {
                const int kh = wg / 512;
                k_g4_heads<512><<<c.n_head, 64, 0, st>>>(d.qn, d.q, c.n_head, 1, nullptr, nullptr, l.q_norm, nullptr, e.inv_full.as<float>(), nullptr, nullptr, pos, c.n_head, 0, 1, 0, c.eps);
                k_g4_attn<512, 8, PARTS_FULL><<<dim3(kh, 1, PARTS_FULL), 64, 0, st>>>(part, d.qn, Kg, Vg, last, kh, 0, capacity, cg);
                k_g4_attn_sum<512, PARTS_FULL><<<c.n_head, 256, 0, st>>>(d.qx, part, last, c.n_head, 0);
            }
            mul(l.o, d.qx, d.a);
            G4_ROWS(E, k_g4_mid, <<<dim3(E / 256, 1), 256, 0, st>>>(d.x, d.a, d.r, d.qx, nullptr, nullptr, l.post_attn, l.ffn_norm, nullptr, nullptr, c.eps, 1.0f));
            if (!mv_q8_pair(*l.gate, d.qx, d.gate, *l.up, d.qx, d.up, st)) { mul(l.gate, d.qx, d.gate); mul(l.up, d.qx, d.up); }
            k_g4_geglu_q8<<<dim3(d.s.ff / 64, 1), 64, 0, st>>>(d.qx, d.gate, d.up, d.s.ff, d.s.ff, 0, 0);
            mul(l.down, d.qx, d.down);
            G4_ROWS(E, k_g4_last, <<<dim3(E / 256, 1), 256, 0, st>>>(d.x, d.r, d.down, nullptr, nullptr, nullptr, nullptr, nullptr, l.post_ffn, l.scale, d.next, nullptr,
                                               il + 1 < d.layers.size() ? d.layers[il + 1].attn_norm : d.out_norm, c.eps));
        }
        mul(d.head, d.next, d.logits);
        mul(d.post, d.next, d.in + c.n_embd);
        const int nb = Scratch::top_blocks(c.n_vocab);   // the two best, behind topk's own results
        float * cv = (float *) (work.as<char>() + e.at.topv);
        int * ci = (int *) (work.as<char>() + e.at.topi);
        k_g4_topk<<<nb, 1024, 0, st>>>(d.logits, nullptr, c.n_vocab, c.n_vocab, 2, cv, ci, nb * 2);
        k_g4_topk<<<1, 1024, 0, st>>>(cv, ci, nb * 2, nb * 2, 2, cv + nb * 2, ci + nb * 2, 2);
    };
    if (DGraphs::enabled()) e.graphs.launch(DGraphs::key(0, 0), st, pass);
    else pass();
}
int Gemma4::draft(int32_t token, int n, float gap, int32_t * out) {
    Engine & e = *engine;
    if (!e.drafter || past < 1) return 0;
    n = std::min({n, few - 1, capacity - past - 1});
    const int nb = Scratch::top_blocks(c.n_vocab);
    int k = 0;
    while (k < n) {
        draft_step(k ? out[k - 1] : token, k ? -1 : hidden);
        G9_CK(hipMemcpyAsync(e.top_v, (const float *) (work.as<char>() + e.at.topv) + nb * 2, 8, hipMemcpyDeviceToHost, e.stream));
        G9_CK(hipMemcpyAsync(e.top_v + 2, (const int *) (work.as<char>() + e.at.topi) + nb * 2, 8, hipMemcpyDeviceToHost, e.stream));
        G9_CK(hipStreamSynchronize(e.stream));
        int32_t id;
        memcpy(&id, e.top_v + 2, 4);
        if (!std::isfinite(e.top_v[0]) || id < 0 || id >= c.n_vocab) throw std::runtime_error("gemma4: the drafter's logits");
        if (e.top_v[0] - e.top_v[1] < gap) break;   // likely wrong: not worth a column of the check
        out[k++] = id;
    }
    return k;
}

std::string Gemma4::find_draft(const std::string & model, const Gemma4Config & c, const std::string & asked) {
    if (asked == "none") return "";
    if (!asked.empty()) return asked;   // the constructor checks it
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::path(model).parent_path();
    if (dir.empty()) dir = ".";
    std::vector<std::string> ok;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().string();
        if (n.rfind("mtp-", 0) != 0 || e.path().extension() != ".gguf" || !e.is_regular_file(ec)) continue;
        try {
            GGUFFile f;
            f.open(e.path().string());
            if (f.arch() != "gemma4-assistant") continue;
            draft_shape(f, c);
            ok.push_back(e.path().string());
        } catch (const std::exception & x) { fprintf(stderr, "gemma4: skipped %s: %s\n", n.c_str(), x.what()); }
    }
    if (ok.size() > 1) { fprintf(stderr, "gemma4: several MTP heads fit the model: none loaded, pass --mtp-file\n"); return ""; }
    return ok.empty() ? "" : ok[0];
}

} // namespace g9
