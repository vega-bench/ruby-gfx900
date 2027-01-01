#include "cascade.h"
#include "comm_n.h"
#include "dgraph.h"
#include "g9_dot.h"
#include "gemm.h"
#include "kv_rotor.h"
#include "model.h"
#include "planner.h"
#include "upload.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_fp16.h>
#include <sstream>
#include <type_traits>

namespace g9 {

static_assert(cascade_kv_row_bytes(CascadeKvType::F16) == kv_rotor_row_bytes(KvQuantType::F16, CASCADE_HEAD_DIM));
static_assert(cascade_kv_row_bytes(CascadeKvType::Q8_0) == kv_rotor_row_bytes(KvQuantType::Q8_0, CASCADE_HEAD_DIM));
static_assert(cascade_kv_row_bytes(CascadeKvType::ROTOR4) == kv_rotor_row_bytes(KvQuantType::ROTOR4, CASCADE_HEAD_DIM));

namespace {

struct DevRestore {
    int prev = -1;
    DevRestore() { (void)hipGetDevice(&prev); }
    ~DevRestore() {
        if (prev >= 0)
            (void)hipSetDevice(prev);
    }
    DevRestore(const DevRestore &) = delete;
    DevRestore &operator=(const DevRestore &) = delete;
};

bool cascade_graph_env() {
    if (!DGraphs::enabled())
        return false;
    const char *e = getenv("G9_CASCADE_GRAPH");
    if (e && *e)
        return atoi(e) != 0;
    return true;
}

bool cascade_auto_split_env() {
    const char *e = getenv("G9_CASCADE_AUTO_SPLIT");
    if (e && *e)
        return atoi(e) != 0;
    return true;
}

const char *cascade_split_env() {
    const char *e = getenv("G9_SPLIT");
    return (e && *e) ? e : nullptr;
}

// One 64-lane wave per reduction on gfx900/gfx906.
__device__ float sum64(float a) {
    for (int j = 32; j; j >>= 1)
        a += __shfl_xor(a, j, 64);
    return a;
}
// Only embeddings stay in native GGUF layout for direct graph-safe indexing.
__device__ float half_at(const unsigned char *p) { return float(*reinterpret_cast<const __half *>(p)); }
__device__ float readw(const float *w, int t, size_t i) {
    if (!t)
        return w[i];
    auto bytes = reinterpret_cast<const unsigned char *>(w);
    int k = i % 32;
    if (t == GGML_TYPE_IQ4_NL) {
        const signed char lut[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        auto b = bytes + i / 32 * 18;
        return half_at(b) * lut[(b[2 + k % 16] >> (4 * (k / 16))) & 15];
    }
    if (t == GGML_TYPE_Q2_0) {
        auto b = bytes + i / 64 * 18;
        return half_at(b) * (int((b[2 + i % 64 / 4] >> (2 * (i % 4))) & 3) - 1);
    }
    if (t == GGML_TYPE_Q8_0) {
        auto b = bytes + i / 32 * 34;
        return half_at(b) * int((signed char)b[2 + k]);
    }
    if (t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1) {
        bool affine = t == GGML_TYPE_Q5_1;
        auto b = bytes + i / 32 * (affine ? 24 : 22);
        auto h = b + (affine ? 4 : 2);
        int q = ((h[4 + k % 16] >> (4 * (k / 16))) & 15) | (((h[k / 8] >> (k % 8)) & 1) << 4);
        return affine ? half_at(b) * q + half_at(b + 2) : half_at(b) * (q - 16);
    }
    if (t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1) {
        bool affine = t == GGML_TYPE_Q4_1;
        auto b = bytes + i / 32 * (affine ? 20 : 18);
        int q = (b[(affine ? 4 : 2) + k % 16] >> (4 * (k / 16))) & 15;
        return affine ? half_at(b) * q + half_at(b + 2) : half_at(b) * (q - 8);
    }
    if (t == GGML_TYPE_F16)
        return float(reinterpret_cast<const __half *>(w)[i]);
    if (t == GGML_TYPE_BF16)
        return __uint_as_float((unsigned)reinterpret_cast<const unsigned short *>(w)[i] << 16);
    int j = i % 256;
    if (t == GGML_TYPE_Q6_K) {
        auto b = bytes + i / 256 * 210;
        int lo = (b[j / 128 * 64 + j % 64] >> (4 * (j / 64 % 2))) & 15;
        int hi = (b[128 + j / 128 * 32 + j % 32] >> (2 * (j / 32 % 4))) & 3;
        return half_at(b + 208) * int((signed char)b[192 + j / 16]) * (lo + 16 * hi - 32);
    }
    bool five = t == GGML_TYPE_Q5_K;
    auto b = bytes + i / 256 * (five ? 176 : 144);
    auto sc = b + 4;
    int g = j / 32;
    int scale = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
    int minv = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
    int q = (b[(five ? 48 : 16) + j / 64 * 32 + k] >> (4 * (g % 2))) & 15;
    if (five)
        q += ((b[16 + k] >> g) & 1) * 16;
    return half_at(b) * scale * q - half_at(b + 2) * minv;
}

__global__ void embed(float *x, const float *w, int t, const int *tokens) {
    int id = tokens[blockIdx.y];
    x += blockIdx.y * 2688;
    int i = blockIdx.x * 64 + threadIdx.x;
    x[i] = readw(w, t, size_t(id) * 2688 + i);
}
__global__ void norm(float *y, const float *x, const float *w, int n, int groups = 1) {
    // Each token reuses the same norm weights. Only SSM has eight distinct groups.
    int off = blockIdx.x * n;
    int weightOffset = (blockIdx.x % groups) * n;
    float a = 0;
    for (int j = threadIdx.x; j < n; j += 64) {
        float v = x[off + j];
        a += v * v;
    }
    float scale = rsqrtf(sum64(a) / n + 1e-5f);
    for (int j = threadIdx.x; j < n; j += 64)
        y[off + j] = x[off + j] * scale * w[weightOffset + j];
}
__global__ void residual(float *x, const float *y, const float *experts, const float *scores, const int *perm) {
    int i = blockIdx.x * 64 + threadIdx.x;
    int row = blockIdx.y;
    x += row * 2688;
    y += row * 2688;
    scores += row * 6;

    float v = 0;
    if (experts)
        for (int e = 0; e < 6; e++)
            v += experts[(perm ? perm[row * 6 + e] : row * 6 + e) * 2688 + i] * scores[e];
    x[i] += v + y[i];
}
// F32 router weights must not be rounded to q8.
__global__ void router(float *out, const float *x, const float *w) {
    int h = blockIdx.x, t = blockIdx.y;
    float s = 0;
    for (int i = threadIdx.x; i < 2688; i += 64)
        s = fmaf(x[t * 2688 + i], w[h * 2688 + i], s);
    s = sum64(s);
    if (!threadIdx.x)
        out[t * 128 + h] = s;
}
__global__ void route(const float *logits, const float *bias, int *ids, float *scores) {
    int row = blockIdx.x, l = threadIdx.x;
    float p[2];
    for (int j = 0; j < 2; j++)
        p[j] = 1.f / (1.f + expf(-logits[128 * row + l + j * 64]));
    float sum = 0, values[6];
    for (int e = 0; e < 6; e++) {
        int id = l;
        float v = p[0] + bias[l], alt = p[1] + bias[l + 64];
        if (alt > v) {
            v = alt;
            id += 64;
        }
        for (int k = 32; k; k >>= 1) {
            float q = __shfl_xor(v, k, 64);
            int r = __shfl_xor(id, k, 64);
            if (q > v || (q == v && r < id)) {
                v = q;
                id = r;
            }
        }
        float s = __shfl(p[id / 64], id % 64, 64);
        if (l == id % 64)
            p[id / 64] = -INFINITY;
        if (!l)
            ids[row * 6 + e] = id;
        sum += s;
        values[e] = s;
    }
    if (!l)
        for (int e = 0; e < 6; e++)
            scores[row * 6 + e] = values[e] / fmaxf(sum, 6.103515625e-5f) * 2.5f;
}
// GGML's affine Q5 dot uses the unrounded scale to form the block sum.
// The shared q8_1 path rounds ties away from zero. For Q5 matrices use
// nearest-even, as in the CPU reference. ReLU squared runs before packing.
struct Activation {
    __half2 ds;
    int8_t q[32];
};
static_assert(sizeof(Activation) == Q8_BYTES);
// Q5_1 has an additive offset. Match the reference's independent offset
// accumulator and its eight lanes of four products, reading packed v4 directly.
__global__ void affine_dot(const uint8_t *weights, const Activation *x, float *out, int K, int N, const int *ids,
                           bool up) {
    int row = blockIdx.x * 8 + threadIdx.x / 8, l = threadIdx.x % 8, z = blockIdx.y;
    int blocks = K / 32;
    int expert = ids ? ids[z] : 0;
    x += blocks * (up ? z / 6 : z);
    float sum = 0, bias = 0;
    for (int i = 0; i < blocks; i++) {
        auto w = weights + ((size_t(expert) * N + row) / 64 * blocks + i) * 1536;
        auto first = w + (row % 64) * 16;
        unsigned high = first[4 + l / 2] >> (4 * (l % 2));
        const uint8_t *low = l % 4 < 2 ? first + 8 + (l % 4) * 4 : w + 1024 + (l % 4 - 2) * 256 + (row % 64) * 4;
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int u = ((low[j] >> (4 * (l / 4))) & 15) | (((high >> j) & 1) << 4);
            dot += u * x[i].q[l * 4 + j];
        }
        float2 ds = __half22float2(x[i].ds);
        sum = fmaf(float(dot), half_at(first) * ds.x, sum);
        bias += half_at(first + 2) * ds.y;
    }
    for (int j = 4; j; j >>= 1)
        sum += __shfl_xor(sum, j, 8);
    if (!l)
        out[z * N + row] = sum + bias;
}
template <bool Relu, bool Even> __global__ void pack(const float *x, Activation *out, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    float v = x[i];
    if constexpr (Relu) {
        v = fmaxf(v, 0.f);
        v *= v;
    }
    float a = fabsf(v);
    for (int j = 16; j; j >>= 1)
        a = fmaxf(a, __shfl_xor(a, j, 32));
    float d = a / 127.f;
    int q = a ? (Even ? nearbyintf(v * (127.f / a)) : roundf(v / d)) : 0;
    int total = q;
    for (int j = 16; j; j >>= 1)
        total += __shfl_xor(total, j, 32);
    out[i / 32].q[i % 32] = q;
    if (!(i % 32))
        out[i / 32].ds = make_half2(d, d * total);
}
__global__ void square(float *x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = fmaxf(x[i], 0.f);
        x[i] = v * v;
    }
}
// Scatter into contiguous, independently padded expert rows. The inverse
// permutation lets the residual sum in the original selection order.
__global__ void group(const int *ids, int count, int width, int up, int down, int *perm, int *src, int2 *iu,
                      int2 *idn, int *total) {
    __shared__ int counts[128], offset[128], begin[128];
    int e = threadIdx.x;
    counts[e] = 0;
    offset[e] = 0;
    __syncthreads();
    for (int j = e; j < count; j += 128)
        atomicAdd(counts + ids[j], 1);
    __syncthreads();
    int start = 0;
    for (int j = 0; j < e; j++)
        start += (counts[j] + width - 1) / width * width;
    int end = start + (counts[e] + width - 1) / width * width;
    begin[e] = start;
    for (int i = start; i < end; i += up)
        iu[i / up] = make_int2(e, i);
    for (int i = start; i < end; i += down)
        idn[i / down] = make_int2(e, i);
    for (int i = start + counts[e]; i < end; i++)
        src[i] = 0;
    if (e == 127)
        *total = end;
    __syncthreads();
    for (int j = e; j < count; j += 128) {
        int h = ids[j], r = begin[h] + atomicAdd(offset + h, 1);
        perm[j] = r;
        src[r] = j / 6;
    }
}
__global__ void gather(const int *src, const int *x, int *out) {
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < 756; i += 256)
        out[t * 756 + i] = x[src[t] * 756 + i];
}
__global__ void conv(float *out, float *past, const float *in, const float *w, const float *b, int batch) {
    // Serialize time within each channel; the projection batch is parallel.
    for (int row = 0; row < batch; row++, in += 10304, out += 6144) {
        int i = blockIdx.x * 64 + threadIdx.x;
        float v = b[i] + in[i] * w[4 * i + 3];
        for (int j = 0; j < 3; j++) {
            v += past[3 * i + j] * w[4 * i + j];
            past[3 * i + j] = j == 2 ? in[i] : past[3 * i + j + 1];
        }
        out[i] = v / (1 + expf(-v));
    }
}
__global__ void scan(float *out, float *st, const float *z, const float *x, const float *A, const float *D,
                     const float *bias, int batch) {
    for (int row = 0; row < batch; row++, z += 10304, x += 6144, out += 4096) {
        int i = blockIdx.x, h = i / 64, g = h / 8;
        float dt = z[10240 + h] + bias[h];
        if (dt < 20)
            dt = log1pf(expf(dt));
        float decay = expf(dt * A[h]), s = 0;
        for (int j = threadIdx.x; j < 128; j += 64) {
            int k = 128 * i + j, p = 4096 + 128 * g + j;
            float v = st[k] * decay + x[i] * dt * x[p];
            st[k] = v;
            s += v * x[p + 1024];
        }
        s = sum64(s);
        if (!threadIdx.x)
            out[i] = (s + x[i] * D[h]) * (z[i] / (1 + expf(-z[i])));
    }
}
// Online softmax, no positional rotation in Nemotron-H.
// Eight independent segments per query. Each wave carries an unnormalised
// value sum and its own softmax maximum. Merge them in a fixed order so
// prefill and graph replay use the same key order for every absolute row.
__global__ void attention(float *out, const float *q, const __half *cache, const int *base) {
    constexpr int parts = 8;
    __shared__ float partial[parts][130];
    int pos = *base + blockIdx.y;
    int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    int i = blockIdx.y * 4096 + blockIdx.x * 128 + lane;
    float qa = q[i], qb = q[i + 64], m = -INFINITY, d = 0, a = 0, b = 0;
    int n = pos + 1;
    int stride = pos < 128 ? n : (n + parts - 1) / parts;
    for (int j = wave * stride; j < min(n, (wave + 1) * stride); ++j) {
        auto k = cache + size_t(j) * 512 + (blockIdx.x / 16) * 128 + lane;
        float s = sum64(qa * float(k[0]) + qb * float(k[64])) * 0.08838834765f;
        float mx = fmaxf(m, s), u = expf(m - mx), v = expf(s - mx);
        a = a * u + v * float(k[256]);
        b = b * u + v * float(k[320]);
        d = d * u + v;
        m = mx;
    }
    if (pos < 128) {
        if (!wave) {
            out[i] = a / d;
            out[i + 64] = b / d;
        }
        return;
    }
    partial[wave][lane] = a;
    partial[wave][lane + 64] = b;
    if (!lane) {
        partial[wave][128] = m;
        partial[wave][129] = d;
    }
    __syncthreads();
    if (wave)
        return;
    float mx = partial[0][128];
    for (int j = 1; j < parts; j++)
        mx = fmaxf(mx, partial[j][128]);
    a = b = d = 0;
    for (int j = 0; j < parts; j++) {
        float w = expf(partial[j][128] - mx);
        d += partial[j][129] * w;
        a += partial[j][lane] * w;
        b += partial[j][lane + 64] * w;
    }
    out[i] = a / d;
    out[i + 64] = b / d;
}
__global__ void save(__half *dst, const float *src, int batch, const int *pos) {
    dst += size_t(512) * (*pos);
    int i = blockIdx.x * 64 + threadIdx.x;
    dst[size_t(blockIdx.y) * 512 + i] = __half(src[(i / 256 * batch + blockIdx.y) * 256 + i % 256]);
}

// ---- Low-bit rotated KV cache kernels (G9_KV=rotor4 / q8_0), reusing kv_rotor.h primitives (D=128, n_kvh=2, GQA=16).
// Zero register spill on gfx900, 100% HIP-graph-safe (reads *base on device), and bit-identical across
// decode (batch=1), verify_n (batch=1..16), and prefill (sub-batched <= 32).

__constant__ KvRotorTab g_c3_kvr_tab = kv_rotor_make_tab();

__device__ __forceinline__ float c3_kvr_exp(float x) {
    constexpr float LOG2E = 1.4426950408889634f;
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_exp2f(x * LOG2E);
#else
    return exp2f(x * LOG2E);
#endif
}

__device__ __forceinline__ void c3_kvr_keep(uint32_t &a, uint32_t &b) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    asm("" : "+v"(a), "+v"(b));
#else
    (void)a;
    (void)b;
#endif
}

// SO(4) + butterfly Walsh-Hadamard rotation for D = 128 (32 tuples of 4 dims in a 32-lane aligned half-wave).
__device__ __forceinline__ void c3_kvr_butterfly(float *x, int j, int s) {
    const bool up = (j >> s) & 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float o = __shfl_xor(x[i], 1 << s, 64);
        x[i] = up ? (o - x[i]) : (x[i] + o);
    }
}

__device__ __forceinline__ void c3_kvr_rotate(float *x, int j, int rot, int n_stage) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (n_stage < 0)
        return;
    const float in[4] = {x[0], x[1], x[2], x[3]};
    kvr_so4(g_c3_kvr_tab.m[rot], in, x);
#pragma unroll
    for (int s = 0; s < 5; ++s)
        if (s < n_stage)
            c3_kvr_butterfly(x, j, s);
    const float sc = kvr_stage_scale(n_stage);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        x[i] *= sc;
}

__device__ __forceinline__ void c3_kvr_inv_rotate(float *x, int j, int rot, int n_stage) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (n_stage < 0)
        return;
#pragma unroll
    for (int s = 4; s >= 0; --s)
        if (s < n_stage)
            c3_kvr_butterfly(x, j, s);
    const float sc = kvr_stage_scale(n_stage);
    const float in[4] = {x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc};
    kvr_so4_t(g_c3_kvr_tab.m[rot], in, x);
}

// Load and unpack 8 contiguous dims (8*l .. 8*l+7) of a D=128 K or V row for lane l in [0..15].
template <KvQuantType TY>
__device__ __forceinline__ void c3_kvr_load_open(const uint8_t *row_ptr, int l, float (&f8)[8], float &s, float &z) {
    if constexpr (TY == KvQuantType::F16) {
        const uint4 u = ((const uint4 *)row_ptr)[l];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f8[2 * i] = kvr_h2f((uint16_t)w[i]);
            f8[2 * i + 1] = kvr_h2f((uint16_t)(w[i] >> 16));
        }
        s = 1.0f;
        z = 0.0f;
    } else if constexpr (TY == KvQuantType::ROTOR4) {
        const uint32_t w0 = ((const uint32_t *)row_ptr)[l];
        const uint32_t hdr = ((const uint32_t *)(row_ptr + 64))[l >> 3];
        uint32_t a = w0 & 0x0F0F0F0Fu;
        uint32_t b = (w0 >> 4) & 0x0F0F0F0Fu;
        c3_kvr_keep(a, b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f8[2 * i] = (float)((a >> (8 * i)) & 255u);
            f8[2 * i + 1] = (float)((b >> (8 * i)) & 255u);
        }
        s = kvr_h2f((uint16_t)hdr);
        z = kvr_h2f((uint16_t)(hdr >> 16));
    } else {
        // KvQuantType::Q8_0
        const uint2 u = ((const uint2 *)row_ptr)[l];
        const uint32_t hdr = ((const uint32_t *)(row_ptr + 128))[l >> 3];
        uint32_t a = u.x ^ 0x80808080u;
        uint32_t b = u.y ^ 0x80808080u;
        c3_kvr_keep(a, b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f8[i] = (float)((a >> (8 * i)) & 255u);
            f8[i + 4] = (float)((b >> (8 * i)) & 255u);
        }
        s = kvr_h2f((uint16_t)hdr);
        z = -128.0f * s;
    }
}

// Rotate, write FP16 window row (sink + recent ring), and quantize/write-through low-bit K & V rows.
// Grid: dim3(nb), Block: 128 threads = 2 waves (4 rows of 32 tuples = K h0, K h1, V h0, V h1).
// Caller sub-batches nb <= CASCADE_KV_SUBBATCH (32) <= CASCADE_KV_RING (96) so every ring write is race-free.
template <KvQuantType TY>
__global__ void __launch_bounds__(128)
save_kv_lowbit(uint8_t *__restrict__ kq, uint8_t *__restrict__ vq, uint16_t *__restrict__ kf,
               uint16_t *__restrict__ vf, const float *__restrict__ src, int batch, int t0,
               const int *__restrict__ base, int seed, int n_stage) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr size_t RB = kv_rotor_row_bytes(TY, CASCADE_HEAD_DIM);
    const int t = t0 + int(blockIdx.x);
    const int pos = *base + t;
    const int row_in_tok = int(threadIdx.x) >> 5; // 0..3
    const int is_v = row_in_tok >> 1;             // 0 (K) or 1 (V)
    const int kvh = row_in_tok & 1;               // 0 or 1
    const int j = int(threadIdx.x) & 31;          // tuple 0..31 -> dims 4*j..4*j+3

    const float4 in =
        ((const float4 *)(src + (size_t(is_v) * size_t(batch) + size_t(t)) * 256u + size_t(kvh) * 128u))[j];
    float x[4] = {in.x, in.y, in.z, in.w};
    c3_kvr_rotate(x, j, kvr_rotor_of(j, kvh, seed), n_stage);

    const uint32_t h01 = (uint32_t)kvr_f2h(x[0]) | ((uint32_t)kvr_f2h(x[1]) << 16);
    const uint32_t h23 = (uint32_t)kvr_f2h(x[2]) | ((uint32_t)kvr_f2h(x[3]) << 16);

    const size_t wrow = size_t(kvr_win_row(pos, CASCADE_KV_SINK, CASCADE_KV_RING)) * 2u + size_t(kvh);
    ((uint2 *)((is_v ? vf : kf) + wrow * 128u))[j] = make_uint2(h01, h23);

    float lo = x[0], hi = x[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        lo = x[i] < lo ? x[i] : lo;
        hi = x[i] > hi ? x[i] : hi;
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        const float l = __shfl_xor(lo, o, 64);
        const float h = __shfl_xor(hi, o, 64);
        lo = l < lo ? l : lo;
        hi = h > hi ? h : hi;
    }
    const KvrQ q = kvr_fit(TY, lo, hi);
    uint32_t *w = (uint32_t *)((is_v ? vq : kq) + (size_t(pos) * 2u + size_t(kvh)) * RB);
    if constexpr (TY == KvQuantType::ROTOR4) {
        const uint32_t c = kvr_code4(x[0], q) | (kvr_code4(x[1], q) << 4) | (kvr_code4(x[2], q) << 8) |
                           (kvr_code4(x[3], q) << 12);
        const uint32_t c1 = __shfl_xor(c, 1, 64);
        if (!(j & 1))
            w[j >> 1] = c | (c1 << 16);
        if (!(j & 15))
            w[16 + (j >> 4)] = q.hdr;
    } else {
        w[j] = ((uint32_t)kvr_code8(x[0], q) & 255u) | (((uint32_t)kvr_code8(x[1], q) & 255u) << 8) |
               (((uint32_t)kvr_code8(x[2], q) & 255u) << 16) | (((uint32_t)kvr_code8(x[3], q) & 255u) << 24);
        if (!(j & 15))
            w[32 + (j >> 4)] = q.hdr;
    }
}

// Low-bit rotated online-softmax attention for Cascade-3 (D=128, n_q=32, n_kvh=2, GQA=16, no RoPE).
// Grid: dim3(32, nb), Block: 512 threads = 8 waves x 4 sub-waves of 16 lanes (32 parallel key streams/head).
// Key partition depends ONLY on absolute position `pos = *base + t`, guaranteeing bit-exact parity across
// decode (batch=1, HIP-graphed), verify_n (batch=1..16), and prefill (sub-batched <= 32).
template <KvQuantType TY>
__global__ void __launch_bounds__(512)
attention_lowbit(float *__restrict__ out, const float *__restrict__ q, const uint8_t *__restrict__ kq,
                 const uint8_t *__restrict__ vq, const uint16_t *__restrict__ kf, const uint16_t *__restrict__ vf,
                 int t0, const int *__restrict__ base, int seed, int n_stage) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr size_t RB = kv_rotor_row_bytes(TY, CASCADE_HEAD_DIM);
    constexpr float SCALE = 0.08838834765f; // 1 / sqrt(128), matches f16 attention
    constexpr float NONE_M = -3e30f;

    __shared__ float sq[CASCADE_HEAD_DIM];
    __shared__ float partial_o[8][CASCADE_HEAD_DIM];
    __shared__ float partial_m[8];
    __shared__ float partial_l[8];

    const int t = t0 + int(blockIdx.y);
    const int pos = *base + t;
    const int n = pos + 1;
    const int h = int(blockIdx.x);
    const int kvh = h / CASCADE_GQA;
    const int tid = int(threadIdx.x);
    const int wave = tid >> 6;           // 0..7
    const int lane = tid & 63;           // 0..63
    const int sub = lane >> 4;           // 0..3 (4 keys per wave)
    const int l = lane & 15;             // 0..15 (8 dims per lane: 8*l .. 8*l+7)
    const int sw_id = (wave << 2) + sub; // 0..31

    // 1. Rotate Q in wave 0 (all 64 lanes active for shuffles; lanes 0..31 load/store).
    if (wave == 0) {
        const int j = lane & 31;
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        if (lane < 32) {
            const float4 qv = ((const float4 *)(q + size_t(t) * 4096u + size_t(h) * 128u))[j];
            x[0] = qv.x;
            x[1] = qv.y;
            x[2] = qv.z;
            x[3] = qv.w;
        }
        c3_kvr_rotate(x, j, kvr_rotor_of(j, kvh, seed), n_stage);
        if (lane < 32) {
            ((float4 *)sq)[j] = make_float4(x[0], x[1], x[2], x[3]);
        }
    }
    __syncthreads();

    float qr[8];
    float qs = 0.f;
    {
        const float4 *qp = (const float4 *)sq + (l << 1);
        const float4 qa = qp[0], qb = qp[1];
        qr[0] = qa.x * SCALE;
        qr[1] = qa.y * SCALE;
        qr[2] = qa.z * SCALE;
        qr[3] = qa.w * SCALE;
        qr[4] = qb.x * SCALE;
        qr[5] = qb.y * SCALE;
        qr[6] = qb.z * SCALE;
        qr[7] = qb.w * SCALE;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            qs += qr[i];
    }

    float m = NONE_M;
    float l_sum = 0.f;
    float z_acc = 0.f;
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int sink = min(CASCADE_KV_SINK, n);
    const int rec = max(sink, n - CASCADE_KV_RECENT);

    auto accum_lowbit = [&](int key_pos) {
        const size_t row_off = (size_t(key_pos) * 2u + size_t(kvh)) * RB;
        float kf8[8], ks, kz;
        c3_kvr_load_open<TY>(kq + row_off, l, kf8, ks, kz);

        float dot = qr[0] * kf8[0];
#pragma unroll
        for (int i = 1; i < 8; ++i)
            dot = fmaf(qr[i], kf8[i], dot);
        dot = fmaf(ks, dot, kz * qs);
        const float sc = g9_sum16(dot);

        if (l_sum == 0.f || sc > m) {
            const float a = l_sum > 0.f ? c3_kvr_exp(m - sc) : 0.f;
            m = sc;
            l_sum *= a;
            z_acc *= a;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                o[i] *= a;
        }
        const float w = c3_kvr_exp(sc - m);
        l_sum += w;

        float vf8[8], vs, vz;
        c3_kvr_load_open<TY>(vq + row_off, l, vf8, vs, vz);
        const float ws = w * vs;
        z_acc = fmaf(w, vz, z_acc);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            o[i] = fmaf(ws, vf8[i], o[i]);
    };

    auto accum_f16 = [&](int key_pos) {
        const size_t wrow = size_t(kvr_win_row(key_pos, CASCADE_KV_SINK, CASCADE_KV_RING)) * 2u + size_t(kvh);
        float kf8[8], ks, kz;
        c3_kvr_load_open<KvQuantType::F16>((const uint8_t *)(kf + wrow * 128u), l, kf8, ks, kz);

        float dot = qr[0] * kf8[0];
#pragma unroll
        for (int i = 1; i < 8; ++i)
            dot = fmaf(qr[i], kf8[i], dot);
        const float sc = g9_sum16(dot);

        if (l_sum == 0.f || sc > m) {
            const float a = l_sum > 0.f ? c3_kvr_exp(m - sc) : 0.f;
            m = sc;
            l_sum *= a;
            z_acc *= a;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                o[i] *= a;
        }
        const float w = c3_kvr_exp(sc - m);
        l_sum += w;

        float vf8[8], vs, vz;
        c3_kvr_load_open<KvQuantType::F16>((const uint8_t *)(vf + wrow * 128u), l, vf8, vs, vz);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            o[i] = fmaf(w, vf8[i], o[i]);
    };

    // 2. Scan low-bit keys [sink, rec) across 32 parallel sub-waves.
#pragma clang loop unroll(disable)
    for (int j = sink + sw_id; j < rec; j += 32) {
        accum_lowbit(j);
    }

    // 3. Scan FP16 window keys [0, sink) U [rec, n) across 32 parallel sub-waves.
    const int nf = sink + (n - rec);
#pragma clang loop unroll(disable)
    for (int f = sw_id; f < nf; f += 32) {
        const int key_pos = (f < sink) ? f : (rec + (f - sink));
        accum_f16(key_pos);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i)
        o[i] += z_acc;

    // 4. Merge 4 sub-waves within each wave (all 64 lanes active).
#pragma unroll
    for (int off = 16; off < 64; off <<= 1) {
        const float m_o = __shfl_xor(m, off, 64);
        const float l_o = __shfl_xor(l_sum, off, 64);
        const float m_new = (l_sum > 0.f && l_o > 0.f) ? fmaxf(m, m_o) : (l_o > 0.f ? m_o : m);
        const float a = l_sum > 0.f ? c3_kvr_exp(m - m_new) : 0.f;
        const float b_w = l_o > 0.f ? c3_kvr_exp(m_o - m_new) : 0.f;
        m = m_new;
        l_sum = l_sum * a + l_o * b_w;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float oo = __shfl_xor(o[i], off, 64);
            o[i] = o[i] * a + oo * b_w;
        }
    }

    if (lane < 16) {
        float4 *po = (float4 *)partial_o[wave] + (lane << 1);
        po[0] = make_float4(o[0], o[1], o[2], o[3]);
        po[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
    if (lane == 0) {
        partial_m[wave] = m;
        partial_l[wave] = l_sum;
    }
    __syncthreads();

    // 5. Merge 8 waves & inverse-rotate R^T in wave 0 (all 64 lanes active for shuffles; lanes 0..31 write out).
    if (wave == 0) {
        float mx = NONE_M;
        for (int w = 0; w < 8; ++w) {
            if (partial_l[w] > 0.f)
                mx = fmaxf(mx, partial_m[w]);
        }
        const int j = lane & 31;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        float sum_l = 0.f;
        if (lane < 32) {
            for (int w = 0; w < 8; ++w) {
                if (partial_l[w] > 0.f) {
                    const float wt = c3_kvr_exp(partial_m[w] - mx);
                    sum_l = fmaf(partial_l[w], wt, sum_l);
                    const float4 pv = ((const float4 *)partial_o[w])[j];
                    acc[0] = fmaf(wt, pv.x, acc[0]);
                    acc[1] = fmaf(wt, pv.y, acc[1]);
                    acc[2] = fmaf(wt, pv.z, acc[2]);
                    acc[3] = fmaf(wt, pv.w, acc[3]);
                }
            }
            const float inv = sum_l > 0.f ? 1.f / sum_l : 0.f;
            acc[0] *= inv;
            acc[1] *= inv;
            acc[2] *= inv;
            acc[3] *= inv;
        }
        c3_kvr_inv_rotate(acc, j, kvr_rotor_of(j, kvh, seed), n_stage);
        if (lane < 32) {
            ((float4 *)(out + size_t(t) * 4096u + size_t(h) * 128u))[j] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
    }
}

// Bit-exact argmax over each row of verify_logits [K][vocab], matching std::max_element (lowest index wins ties).
// Writes -1 if any entry in the row is nonfinite.
__global__ void verify_argmax_kernel(const float *logits, int32_t *out_ids, int vocab) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float *r = logits + size_t(row) * size_t(vocab);
    float best_v = -INFINITY;
    int best_i = 0;
    int bad = 0;
    for (int i = tid; i < vocab; i += 256) {
        float v = r[i];
        if (!isfinite(v))
            bad = 1;
        if (i == tid || v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 64);
        int oi = __shfl_xor(best_i, off, 64);
        bad |= __shfl_xor(bad, off, 64);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[4];
    __shared__ int s_i[4];
    __shared__ int s_bad[4];
    const int wave = tid / 64, lane = tid % 64;
    if (lane == 0) {
        s_v[wave] = best_v;
        s_i[wave] = best_i;
        s_bad[wave] = bad;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = s_v[0];
        int fi = s_i[0];
        int fb = s_bad[0];
        for (int w = 1; w < 4; ++w) {
            fb |= s_bad[w];
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        out_ids[row] = fb ? -1 : fi;
    }
}

constexpr size_t recurrent = CASCADE_SSM_RECURRENT_FLOATS;

size_t validate_breakdown(const GGUFFile &f, const ModelConfig &mc, std::vector<const TensorInfo *> &tensors,
                          std::vector<CascadeLayerCost> &layer_costs, uint64_t &embed_bytes, uint64_t &head_bytes,
                          bool host_embd = cascade_host_embd_env(), CascadeKvType kv_type = cascade_kv_env()) {
    const auto &c = mc.qwen;
    tensors.clear();
    layer_costs.assign(CASCADE_N_LAYER, CascadeLayerCost{});
    embed_bytes = 0;
    head_bytes = 0;
    if (!Cascade::matches(mc) || mc.qwen.n_vocab != CASCADE_N_VOCAB || mc.qwen.eps != 1e-5f ||
        mc.qwen.n_head != 32 || f.get_int(".expert_used_count") != 6 || f.get_f(".expert_weights_scale") != 2.5 ||
        !c.exp_weights_norm || c.n_embd != CASCADE_N_EMBD || c.head_dim != 128 || c.n_expert != 128 ||
        c.n_shexp != 1 || c.expert_ff != 1856 || c.shexp_ff != 3712 || c.ssm_inner != 4096 ||
        c.ssm_state != 128 || c.ssm_conv != 4 || c.ssm_v_heads != 64 || c.ssm_k_heads != 8 ||
        c.n_ctx_train > 1048576 || f.get_int(".attention.value_length") != 128 ||
        f.get_int(".expert_group_count", 1) != 1)
        throw std::runtime_error("expected Cascade-3 30B configuration");

    // The token embedding is read by readw. The expert matrices need a packed kernel that takes item lists, the other
    // matrices any packed kernel, and those whose input is at hand as floats may be BF16 or F16 too (ssm_out is in many files).
    auto supported = [](const TensorInfo &w) {
        const bool floats = w.type == GGML_TYPE_BF16 || w.type == GGML_TYPE_F16;
        switch (w.type) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return w.name != "token_embd.weight";
        default:
            return floats && w.ne[2] == 1 && w.name.find("ffn_down_shexp") == std::string::npos;
        }
    };
    auto require_bytes = [&](const std::string &name, int a, int b, int d, ggml_type t = GGML_TYPE_COUNT) -> uint64_t {
        auto w = f.find(name);
        if (!w || w->ne[0] != a || w->ne[1] != b || w->ne[2] != d || w->ne[3] != 1 ||
            (t != GGML_TYPE_COUNT ? w->type != t : !supported(*w)))
            throw std::runtime_error("Cascade: unsupported shape or type for " + name +
                                     (w ? std::string(" (") + ggml_type_name(w->type) + ")" : " (missing)"));
        tensors.push_back(w);
        const size_t size =
            w->type == GGML_TYPE_F32 || name == "token_embd.weight" ? w->nbytes : weight_layout(*w).bytes;
        return uint64_t(((size + 255) & ~size_t(255)) + 256);
    };

    head_bytes += require_bytes("output.weight", 2688, 131072, 1);
    head_bytes += require_bytes("output_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
    const uint64_t raw_embed_bytes = require_bytes("token_embd.weight", 2688, 131072, 1);
    // When G9_CASCADE_HOST_EMBD=1 (default), token_embd.weight lives in zero-copy pinned host RAM (0 VRAM).
    embed_bytes = host_embd ? 0ull : raw_embed_bytes;

    const uint64_t attn_kv_tok = cascade_kv_per_tok(kv_type);
    uint64_t total_bytes = embed_bytes + head_bytes;
    for (int i = 0; i < CASCADE_N_LAYER; i++) {
        const char kind = CASCADE_LAYER_PATTERN[i];
        auto &lc = layer_costs[i];
        lc.kind = kind;
        lc.state_bytes = kind == 'S' ? CASCADE_SSM_LAYER_BYTES : 0;
        lc.kv_per_tok = kind == 'A' ? attn_kv_tok : 0;
        std::string p = "blk." + std::to_string(i) + ".";
        if (kind == 'S') {
            lc.weight_bytes += require_bytes(p + "attn_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "ssm_a", 1, 64, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "ssm_conv1d.bias", 6144, 1, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "ssm_conv1d.weight", 4, 6144, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "ssm_d", 1, 64, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "ssm_dt.bias", 64, 1, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "ssm_in.weight", 2688, 10304, 1);
            lc.weight_bytes += require_bytes(p + "ssm_norm.weight", 512, 8, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "ssm_out.weight", 4096, 2688, 1);
        } else if (kind == 'E') {
            lc.weight_bytes += require_bytes(p + "attn_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "exp_probs_b.bias", 128, 1, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "ffn_down_exps.weight", 1856, 2688, 128);
            lc.weight_bytes += require_bytes(p + "ffn_down_shexp.weight", 3712, 2688, 1);
            lc.weight_bytes += require_bytes(p + "ffn_gate_inp.weight", 2688, 128, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "ffn_up_exps.weight", 2688, 1856, 128);
            lc.weight_bytes += require_bytes(p + "ffn_up_shexp.weight", 2688, 3712, 1);
        } else if (kind == 'A') {
            lc.weight_bytes += require_bytes(p + "attn_k.weight", 2688, 256, 1);
            lc.weight_bytes += require_bytes(p + "attn_norm.weight", 2688, 1, 1, GGML_TYPE_F32);
            lc.weight_bytes += require_bytes(p + "attn_output.weight", 4096, 2688, 1);
            lc.weight_bytes += require_bytes(p + "attn_q.weight", 2688, 4096, 1);
            lc.weight_bytes += require_bytes(p + "attn_v.weight", 2688, 256, 1);
        }
        total_bytes += lc.weight_bytes;
    }
    if (tensors.size() != f.tensors().size())
        throw std::runtime_error("unexpected Cascade tensors");
    return size_t(total_bytes);
}

// Parse layer index from "blk.<N>.*"; returns -1 if not a layer tensor.
int parse_blk_index(const std::string &name) {
    if (name.rfind("blk.", 0) != 0)
        return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4)
        return -1;
    return std::stoi(name.substr(4, dot - 4));
}

// Query free/total VRAM for each card in `devs` (restoring current device).
void query_devs_mem(const std::vector<int> &devs, std::vector<uint64_t> &free_b, std::vector<uint64_t> &total_b) {
    DevRestore guard;
    free_b.resize(devs.size());
    total_b.resize(devs.size());
    for (size_t i = 0; i < devs.size(); ++i) {
        G9_CK(hipSetDevice(devs[i]));
        size_t fr = 0, tot = 0;
        G9_CK(hipMemGetInfo(&fr, &tot));
        free_b[i] = uint64_t(fr);
        total_b[i] = uint64_t(tot);
    }
}

CascadeSplitPlan resolve_split_plan(const GGUFFile &f, const ModelConfig &mc, int want_ctx, bool query_gpu,
                                    bool *auto_selected = nullptr) {
    CascadePlanOpts opts =
        cascade_plan_opts_from_env(want_ctx, mc.qwen.n_ctx_train > 0 ? mc.qwen.n_ctx_train : 1048576);
    std::vector<const TensorInfo *> tensors;
    std::vector<CascadeLayerCost> layer_costs;
    uint64_t embed_bytes = 0, head_bytes = 0;
    validate_breakdown(f, mc, tensors, layer_costs, embed_bytes, head_bytes, opts.host_embd, opts.kv_type);

    if (auto_selected)
        *auto_selected = false;

    const char *sp = cascade_split_env();
    int n_dev = 0;
    int cur_dev = 0;
    if (query_gpu) {
        n_dev = device_visible_count();
        if (n_dev <= 0)
            throw std::runtime_error("Cascade: no HIP devices visible");
        G9_CK(hipGetDevice(&cur_dev));
    }

    if (sp) {
        SplitSpec spec = parse_pipeline_spec(sp, query_gpu ? n_dev : 0);
        if (!spec.cuts.empty() && spec.cuts.back() >= CASCADE_N_LAYER)
            cards_fail("G9_SPLIT", sp, "layer cut " + std::to_string(spec.cuts.back()) + " >= 52");
        std::vector<uint64_t> free_b, total_b;
        if (query_gpu)
            query_devs_mem(spec.devs, free_b, total_b);
        return plan_cascade_split(spec.devs, spec.cuts, layer_costs, embed_bytes, head_bytes, free_b, total_b, opts);
    }

    // No explicit G9_SPLIT: try single card first.
    std::vector<int> one_dev = {query_gpu ? cur_dev : 0};
    std::vector<uint64_t> free_one, total_one;
    if (query_gpu)
        query_devs_mem(one_dev, free_one, total_one);
    CascadeSplitPlan single =
        plan_cascade_split(one_dev, {}, layer_costs, embed_bytes, head_bytes, free_one, total_one, opts);
    if (single.fits || !query_gpu || n_dev < 2 || !cascade_auto_split_env())
        return single;

    // Auto-split across minimum number of visible cards (starting at 2, e.g. 2x 16 GiB MI25).
    const int max_k = std::min(n_dev, G9_MAX_CARDS);
    CascadeSplitPlan best = single;
    for (int k = 2; k <= max_k; ++k) {
        std::vector<int> devs(k);
        for (int i = 0; i < k; ++i)
            devs[i] = i;
        std::vector<uint64_t> fk, tk;
        query_devs_mem(devs, fk, tk);
        CascadeSplitPlan cand = plan_cascade_split(devs, {}, layer_costs, embed_bytes, head_bytes, fk, tk, opts);
        best = std::move(cand);
        if (auto_selected)
            *auto_selected = true;
        if (best.fits)
            break;
    }
    return best;
}

std::string format_plan_summary(const CascadeSplitPlan &plan, int ctx) {
    std::ostringstream o;
    o.precision(3);
    const char *kvn = cascade_kv_name(plan.kv_type);
    if (plan.stages.size() == 1) {
        const auto &st = plan.stages[0];
        const size_t kv_bytes = size_t(ctx) * st.kv_per_tok + size_t(st.kv_window_bytes);
        const size_t tot = st.weights + st.state_bytes + st.state_bak_bytes + kv_bytes + st.scratch;
        o << "Cascade memory plan (card " << st.dev << ", kv=" << kvn
          << (plan.host_embd ? ", host_embd" : "") << (plan.host_state_bak ? ", host_bak" : "")
          << ", chunk=" << plan.eff_chunk << ", reserve=" << (st.reserve >> 20) << " MiB): weights "
          << st.weights / 1e9 << " GB, ctx " << ctx << " KV " << kv_bytes / 1e9 << " GB, state "
          << st.state_bytes / 1e6 << " MB (+snapshot " << st.state_bak_bytes / 1e6 << " MB), scratch "
          << st.scratch / 1e6 << " MB = " << tot / 1e9 << " GB";
        return o.str();
    }
    o << "Cascade pipeline split (" << plan.stages.size() << " stages, cuts";
    for (size_t i = 0; i < plan.cuts.size(); ++i)
        o << (i ? "," : " ") << plan.cuts[i];
    o << (plan.explicit_cuts ? " explicit" : " auto-balanced") << ", kv=" << kvn
      << (plan.host_embd ? ", host_embd" : "") << (plan.host_state_bak ? ", host_bak" : "")
      << ", chunk=" << plan.eff_chunk << ", reserve=" << (plan.stages[0].reserve >> 20) << " MiB):\n";
    for (const auto &st : plan.stages) {
        const size_t kv_bytes = size_t(ctx) * st.kv_per_tok + size_t(st.kv_window_bytes);
        const size_t tot = st.weights + st.state_bytes + st.state_bak_bytes + kv_bytes + st.scratch;
        o << "  stage " << st.stage << " (card " << st.dev << "): layers [" << st.lo << ", " << st.hi << ") "
          << "(" << st.n_ssm << "S/" << st.n_attn << "A/" << st.n_moe << "E"
          << (st.has_embed ? (st.host_embed ? "+host_embed" : "+embed") : "")
          << (st.has_head ? "+head" : "") << "), "
          << "weights " << st.weights / 1e9 << " GB, KV " << kv_bytes / 1e6 << " MB, state "
          << st.state_bytes / 1e6 << (st.host_state_bak ? " MB (+host_bak)" : "x2 MB") << ", total "
          << tot / 1e9 << " / " << st.free_bytes / 1e9 << " GB free";
        if (st.stage + 1 < int(plan.stages.size()))
            o << "\n";
    }
    return o.str();
}

} // namespace

size_t Cascade::validate(const GGUFFile &f, const ModelConfig &mc, std::vector<const TensorInfo *> &tensors) {
    std::vector<CascadeLayerCost> layer_costs;
    uint64_t embed_bytes = 0, head_bytes = 0;
    return validate_breakdown(f, mc, tensors, layer_costs, embed_bytes, head_bytes);
}

struct Cascade::Engine {
    struct Layer {
        const float *norm, *conv, *bias, *dt, *a, *d, *groupNorm, *router, *correction;
        const DevMat *in, *out, *q, *k, *v, *up, *down, *sharedUp, *sharedDown;
        int upWidth, downWidth;
        bool affine;
    };

    struct Stage {
        int stage_idx = 0;
        int dev = 0;
        int lo = 0, hi = 0;
        int n_ssm = 0, n_attn = 0, n_moe = 0;
        bool has_embed = false;
        bool has_head = false;

        Layer layers[CASCADE_N_LAYER]{};
        Weights weights;
        DevBuf embedding;
        void *embedding_host = nullptr;      // pinned mapped host token_embd.weight when G9_CASCADE_HOST_EMBD=1
        const float *embedding_dev = nullptr; // GPU-addressable pointer (VRAM or zero-copy mapped host)
        DevBuf input;
        DevBuf work;
        DevBuf state;
        DevBuf state_bak;
        void *state_bak_host = nullptr;      // pinned host state_bak when G9_CASCADE_HOST_BAK=1
        DevBuf kv;
        size_t kv_layer_bytes = 0;
        size_t kv_q_half_bytes = 0;
        DevBuf d_seq;
        DevBuf verify_logits;
        DevBuf verify_argmax_buf;

        const float *finalNorm = nullptr;
        const DevMat *head = nullptr;
        hipStream_t stream = nullptr;
        std::unique_ptr<Gemm> gemm;
        DGraphs graph;
        DStepBuf step;
    };

    CascadeSplitPlan plan;
    std::vector<std::unique_ptr<Stage>> stages;
    std::unique_ptr<CommN> comm;
    uint32_t comm_seq = 0;
    int type = 0;
    CascadeKvType kv_type = CascadeKvType::F16;
    bool host_embd = true;
    bool host_state_bak = false;
    int eff_chunk = CASCADE_CHUNK;
    size_t scratch_bytes_alloc = CASCADE_SCRATCH_BYTES;
    bool wide = false, even = false, mixed = false;

    Engine(const GGUFFile &f, const CascadeSplitPlan &split_plan, int ctx) : plan(split_plan) {
        DevRestore dev_guard;
        auto &emb = f.at("token_embd.weight");
        // The mixed Q5_0/Q5_1 family needs separate affine offsets. Uniform
        // Q5_1 keeps the shared packed kernels, which have lower KLD there.
        type = emb.type;
        kv_type = plan.kv_type;
        host_embd = plan.host_embd;
        host_state_bak = plan.host_state_bak;
        eff_chunk = std::max(CASCADE_SPEC_MAX, std::min(CASCADE_CHUNK, plan.eff_chunk));
        scratch_bytes_alloc = cascade_scratch_bytes(eff_chunk);
        mixed = type == GGML_TYPE_Q5_0;
        even = type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_IQ4_NL;
        // Wide GEMM is opt-in: its activation arithmetic differs from the
        // decode kernels. Default packed batches preserve byte-exact replay.
        wide = getenv("G9_CASCADE_GEMM") && atoi(getenv("G9_CASCADE_GEMM"));

        const int S = int(plan.stages.size());
        stages.reserve(S);

        try {
            for (int s = 0; s < S; ++s) {
                const auto &sp = plan.stages[s];
                auto stp = std::make_unique<Stage>();
                auto &st = *stp;
                st.stage_idx = s;
                st.dev = sp.dev;
                st.lo = sp.lo;
                st.hi = sp.hi;
                st.n_ssm = sp.n_ssm;
                st.n_attn = sp.n_attn;
                st.n_moe = sp.n_moe;
                st.has_embed = sp.has_embed;
                st.has_head = sp.has_head;

                G9_CK(hipSetDevice(st.dev));
                st.work.alloc(scratch_bytes_alloc);
                if (st.n_ssm > 0) {
                    const size_t sb = size_t(st.n_ssm) * CASCADE_SSM_LAYER_BYTES;
                    st.state.alloc(sb);
                    if (host_state_bak) {
                        G9_CK(hipHostMalloc(&st.state_bak_host, sb, hipHostMallocPortable));
                    } else {
                        st.state_bak.alloc(sb);
                    }
                }
                if (st.n_attn > 0) {
                    if (kv_type == CascadeKvType::F16) {
                        st.kv_q_half_bytes = 0;
                        st.kv_layer_bytes = size_t(ctx) * CASCADE_ATTN_KV_PER_TOK;
                    } else {
                        st.kv_q_half_bytes =
                            cascade_align256(size_t(ctx) * size_t(CASCADE_N_KV_HEAD) * cascade_kv_row_bytes(kv_type));
                        st.kv_layer_bytes = 2u * st.kv_q_half_bytes + cascade_kv_window_bytes(kv_type);
                    }
                    st.kv.alloc(size_t(st.n_attn) * st.kv_layer_bytes);
                }
                if (st.has_embed) {
                    if (host_embd) {
                        unsigned hflags = hipHostMallocMapped | hipHostMallocPortable;
#ifdef hipHostMallocNonCoherent
                        hflags |= hipHostMallocNonCoherent;
#endif
                        void *hp = nullptr;
                        hipError_t he = hipHostMalloc(&hp, emb.nbytes, hflags);
#ifdef hipHostMallocNonCoherent
                        if (he != hipSuccess)
                            he = hipHostMalloc(&hp, emb.nbytes, hipHostMallocMapped | hipHostMallocPortable);
#endif
                        G9_CK(he);
                        std::memcpy(hp, f.data(emb), emb.nbytes);
                        void *dp = nullptr;
                        G9_CK(hipHostGetDevicePointer(&dp, hp, 0));
                        st.embedding_host = hp;
                        st.embedding_dev = static_cast<const float *>(dp);
                        fprintf(stderr,
                                "Cascade: token_embd.weight zero-copy pinned host (%.1f MiB VRAM saved on card %d)\n",
                                double(emb.nbytes) / (1024.0 * 1024.0), st.dev);
                    } else {
                        st.embedding.alloc(emb.nbytes);
                        upload_pageable(st.embedding.p, f.data(emb), emb.nbytes, nullptr);
                        st.embedding_dev = st.embedding.as<const float>();
                    }
                    st.input.alloc(size_t(eff_chunk) * 4u);
                }
                if (st.has_head) {
                    st.verify_logits.alloc(CASCADE_VERIFY_LOGITS_BYTES);
                    st.verify_argmax_buf.alloc(size_t(CASCADE_SPEC_MAX) * sizeof(int32_t));
                }
                if (S > 1) {
                    st.d_seq.alloc(sizeof(int));
                    G9_CK(hipMemset(st.d_seq.p, 0, sizeof(int)));
                }

                // Load only the weights owned by stage s.
                auto skip_fn = [&](const TensorInfo &t) -> bool {
                    if (t.name == "token_embd.weight")
                        return true;
                    if (t.name == "output.weight" || t.name == "output_norm.weight")
                        return !st.has_head;
                    const int blk = parse_blk_index(t.name);
                    if (blk < 0)
                        return true;
                    return blk < st.lo || blk >= st.hi;
                };
                st.weights.load(
                    f, [](const TensorInfo &t) { return t.type != GGML_TYPE_F32; }, skip_fn, true);

                if (st.has_head) {
                    st.finalNorm = st.weights.vec("output_norm.weight");
                    st.head = &st.weights.mat("output.weight");
                }
                for (int i = st.lo; i < st.hi; i++) {
                    auto &l = st.layers[i];
                    auto p = "blk." + std::to_string(i) + ".";
                    auto mat = [&](const char *name) { return &st.weights.mat(p + name + ".weight"); };
                    auto vec = [&](const char *name) { return st.weights.vec(p + name); };
                    l.norm = vec("attn_norm.weight");
                    const char kind = CASCADE_LAYER_PATTERN[i];
                    if (kind == 'S') {
                        l.in = mat("ssm_in");
                        l.out = mat("ssm_out");
                        l.conv = vec("ssm_conv1d.weight");
                        l.bias = vec("ssm_conv1d.bias");
                        l.dt = vec("ssm_dt.bias");
                        l.a = vec("ssm_a");
                        l.d = vec("ssm_d");
                        l.groupNorm = vec("ssm_norm.weight");
                    } else if (kind == 'A') {
                        l.q = mat("attn_q");
                        l.k = mat("attn_k");
                        l.v = mat("attn_v");
                        l.out = mat("attn_output");
                    } else {
                        l.up = mat("ffn_up_exps");
                        l.down = mat("ffn_down_exps");
                        l.sharedUp = mat("ffn_up_shexp");
                        l.sharedDown = mat("ffn_down_shexp");
                        l.router = vec("ffn_gate_inp.weight");
                        l.correction = vec("exp_probs_b.bias");
                        l.affine = mixed && l.down->L.type == GGML_TYPE_Q5_1;
                        l.upWidth = mv_q8_items_nt(*l.up);
                        l.downWidth = mv_q8_items_nt(*l.down);
                        if (!l.upWidth || !l.downWidth || l.upWidth > 8 || l.downWidth > 8)
                            throw std::runtime_error("Cascade needs packed expert weights");
                    }
                }
                st.step.alloc();
                G9_CK(hipStreamCreateWithFlags(&st.stream, hipStreamNonBlocking));
                if (wide)
                    st.gemm = std::make_unique<Gemm>(st.stream);

                stages.push_back(std::move(stp));
            }

            if (S > 1) {
                comm = std::make_unique<CommN>(plan.devs, size_t(eff_chunk) * CASCADE_N_EMBD);
                for (int s = 0; s < S - 1; ++s)
                    comm->open_channel(s, s + 1);
                fprintf(stderr, "Cascade: CommN pipeline transport ready (%s, graph_safe=%d)\n",
                        comm->host_sync() ? "host-sync" : (comm->all_p2p() ? "P2P" : "mixed/host-pinned"),
                        comm->graph_safe() ? 1 : 0);
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    void sync_all() const {
        DevRestore dev_guard;
        for (const auto &stp : stages) {
            G9_CK(hipSetDevice(stp->dev));
            if (stp->stream)
                G9_CK(hipStreamSynchronize(stp->stream));
        }
        if (comm) {
            if (const int err = comm->check_err())
                throw std::runtime_error("Cascade: inter-card CommN transfer timed out (seq " + std::to_string(err) +
                                         ")");
        }
    }

    void cleanup() {
        DevRestore dev_guard;
        for (auto &stp : stages) {
            if (!stp)
                continue;
            (void)hipSetDevice(stp->dev);
            if (stp->stream)
                (void)hipStreamSynchronize(stp->stream);
        }
        comm.reset();
        for (auto &stp : stages) {
            if (!stp)
                continue;
            (void)hipSetDevice(stp->dev);
            stp->graph.invalidate();
            stp->gemm.reset();
            if (stp->stream) {
                (void)hipStreamDestroy(stp->stream);
                stp->stream = nullptr;
            }
            stp->verify_argmax_buf.release();
            stp->verify_logits.release();
            stp->d_seq.release();
            stp->kv.release();
            if (stp->state_bak_host) {
                (void)hipHostFree(stp->state_bak_host);
                stp->state_bak_host = nullptr;
            }
            stp->state_bak.release();
            stp->state.release();
            stp->work.release();
            stp->input.release();
            if (stp->embedding_host) {
                (void)hipHostFree(stp->embedding_host);
                stp->embedding_host = nullptr;
            }
            stp->embedding_dev = nullptr;
            stp->embedding.release();
        }
        stages.clear();
    }

    ~Engine() { cleanup(); }
};

Cascade::Cascade(const GGUFFile &f, int ctx) : spec_(ctx, spec_max_cols, CASCADE_N_VOCAB), capacity(ctx) {
    auto mc = load_config(f);
    if (ctx <= 0)
        throw std::invalid_argument("invalid Cascade context");

    bool auto_selected = false;
    CascadeSplitPlan plan = resolve_split_plan(f, mc, ctx, /*query_gpu=*/true, &auto_selected);
    if (auto_selected) {
        fprintf(stderr, "Cascade: single card insufficient for 22.8+ GB model; auto-selected %zu-card split\n",
                plan.stages.size());
    }
    fprintf(stderr, "%s\n", format_plan_summary(plan, ctx).c_str());

    if (!plan.fits) {
        const auto &st = plan.stages[plan.tight_stage];
        std::ostringstream msg;
        msg.precision(3);
        msg << "Cascade: insufficient VRAM on stage " << st.stage << " (card " << st.dev << "): need "
            << st.need_bytes(ctx) / 1e9 << " GB for ctx " << ctx << ", have " << st.free_bytes / 1e9
            << " GB free (max_ctx " << st.max_ctx << ")";
        throw std::runtime_error(msg.str());
    }

    engine = std::make_unique<Engine>(f, plan, ctx);
    reset();
}

Cascade::~Cascade() {
    if (engine)
        engine->cleanup();
}

void Cascade::reset() {
    DevRestore dev_guard;
    spec_.reset();
    for (auto &stp : engine->stages) {
        G9_CK(hipSetDevice(stp->dev));
        if (stp->state.n > 0)
            G9_CK(hipMemsetAsync(stp->state.p, 0, stp->state.n, stp->stream));
        if (engine->kv_type != CascadeKvType::F16 && stp->n_attn > 0) {
            const size_t win_bytes = cascade_kv_window_bytes(engine->kv_type);
            for (int i = 0; i < stp->n_attn; ++i) {
                uint8_t *win_ptr =
                    stp->kv.as<uint8_t>() + size_t(i) * stp->kv_layer_bytes + 2u * stp->kv_q_half_bytes;
                G9_CK(hipMemsetAsync(win_ptr, 0, win_bytes, stp->stream));
            }
        }
    }
}

hipStream_t Cascade::stream() const { return engine->stages[0]->stream; }

void Cascade::sync() const { engine->sync_all(); }

int Cascade::n_stages() const { return int(engine->stages.size()); }

std::vector<int> Cascade::devices() const { return engine->plan.devs; }

std::vector<int> Cascade::cuts() const { return engine->plan.cuts; }

bool Cascade::graphs_enabled() const {
    if (!cascade_graph_env())
        return false;
    if (engine->comm && !engine->comm->graph_safe())
        return false;
    return true;
}

int Cascade::graph_captures() const {
    int total = 0;
    for (const auto &stp : engine->stages)
        total += stp->graph.captures();
    return total;
}

int64_t Cascade::graph_replays() const {
    int64_t total = 0;
    for (const auto &stp : engine->stages)
        total += stp->graph.replays();
    return total;
}

CascadeKvType Cascade::kv_type() const { return engine->kv_type; }

bool Cascade::host_embed() const { return engine->host_embd; }

bool Cascade::host_state_bak() const { return engine->host_state_bak; }

int Cascade::eff_chunk() const { return engine->eff_chunk; }

std::vector<StateRegion> Cascade::state_regions() const {
    std::vector<StateRegion> out;
    for (size_t s = 0; s < engine->stages.size(); ++s) {
        const auto &st = *engine->stages[s];
        if (st.state.n == 0)
            continue;
        // Stage 0 uses the default stream passed to CheckpointStore (which is Cascade::stream() == stages[0]->stream),
        // keeping single-card VRAM checkpoints enabled. Additional stages carry their own stream so CheckpointStore
        // routes multi-card checkpoints to pinned host RAM.
        out.push_back(StateRegion{st.state.p, st.state.n, s == 0 ? nullptr : st.stream});
    }
    return out;
}

std::vector<char> Cascade::snapshot_state() const {
    spec_.ensure_idle("snapshot_state");
    DevRestore dev_guard;
    engine->sync_all();
    const size_t n_tok = spec_.history.size();
    const bool lowbit = engine->kv_type != CascadeKvType::F16;
    const size_t q_half_live = lowbit ? n_tok * size_t(CASCADE_N_KV_HEAD) * cascade_kv_row_bytes(engine->kv_type) : 0u;
    const int sink = lowbit ? std::min<int>(CASCADE_KV_SINK, int(n_tok)) : 0;
    const int rec = lowbit ? std::max<int>(sink, int(n_tok) - CASCADE_KV_RECENT) : 0;
    const int n_live_win = lowbit ? (sink + (int(n_tok) - rec)) : 0;
    constexpr size_t win_row_bytes = size_t(CASCADE_N_KV_HEAD) * size_t(CASCADE_HEAD_DIM) * 2u; // 512 B per half
    const size_t per_attn_bytes =
        lowbit ? (2u * q_half_live + 2u * size_t(n_live_win) * win_row_bytes) : (n_tok * CASCADE_ATTN_KV_PER_TOK);
    size_t total_state = 0;
    size_t total_attn = 0;
    for (const auto &stp : engine->stages) {
        total_state += stp->state.n;
        total_attn += size_t(stp->n_attn);
    }
    std::vector<char> bytes(total_state + total_attn * per_attn_bytes + size_t(CASCADE_N_VOCAB) * sizeof(float));
    char *p = bytes.data();
    for (const auto &stp : engine->stages) {
        if (stp->state.n == 0)
            continue;
        G9_CK(hipSetDevice(stp->dev));
        G9_CK(hipMemcpy(p, stp->state.p, stp->state.n, hipMemcpyDeviceToHost));
        p += stp->state.n;
    }
    std::vector<char> win_tmp;
    if (lowbit && n_live_win > 0)
        win_tmp.resize(cascade_kv_window_bytes(engine->kv_type));
    for (const auto &stp : engine->stages) {
        if (stp->n_attn == 0 || per_attn_bytes == 0)
            continue;
        G9_CK(hipSetDevice(stp->dev));
        for (int i = 0; i < stp->n_attn; ++i) {
            if (!lowbit) {
                G9_CK(hipMemcpy(p, stp->kv.as<char>() + size_t(i) * size_t(capacity) * CASCADE_ATTN_KV_PER_TOK,
                                per_attn_bytes, hipMemcpyDeviceToHost));
                p += per_attn_bytes;
            } else {
                const char *layer_base = stp->kv.as<char>() + size_t(i) * stp->kv_layer_bytes;
                if (q_half_live > 0) {
                    G9_CK(hipMemcpy(p, layer_base, q_half_live, hipMemcpyDeviceToHost));
                    p += q_half_live;
                    G9_CK(hipMemcpy(p, layer_base + stp->kv_q_half_bytes, q_half_live, hipMemcpyDeviceToHost));
                    p += q_half_live;
                }
                if (n_live_win > 0) {
                    const size_t wh = cascade_kv_win_half_bytes();
                    G9_CK(hipMemcpy(win_tmp.data(), layer_base + 2u * stp->kv_q_half_bytes, 2u * wh,
                                    hipMemcpyDeviceToHost));
                    // Copy only live sink [0..sink) and recent [rec..n_tok) rows so stale speculative ring slots are excluded.
                    for (int half = 0; half < 2; ++half) {
                        const char *src_h = win_tmp.data() + size_t(half) * wh;
                        for (int f = 0; f < n_live_win; ++f) {
                            const int key_pos = f < sink ? f : rec + (f - sink);
                            const int wrow = kvr_win_row(key_pos, CASCADE_KV_SINK, CASCADE_KV_RING);
                            std::memcpy(p, src_h + size_t(wrow) * win_row_bytes, win_row_bytes);
                            p += win_row_bytes;
                        }
                    }
                }
            }
        }
    }
    const auto &last = *engine->stages.back();
    G9_CK(hipSetDevice(last.dev));
    G9_CK(hipMemcpy(p, last.work.p, size_t(CASCADE_N_VOCAB) * sizeof(float), hipMemcpyDeviceToHost));
    return bytes;
}

FitCards Cascade::fit_cards(const GGUFFile &f, const ModelConfig &mc, bool card) {
    CascadeSplitPlan plan = resolve_split_plan(f, mc, /*want_ctx=*/0, /*query_gpu=*/card);
    FitCards fc;
    const int S = int(plan.stages.size());
    fc.kind = S > 1 ? "layer split" : "one card";
    fc.n_layer = CASCADE_N_LAYER;
    fc.devs = plan.devs;
    if (S > 1) {
        fc.split_cuts = plan.cuts;
        fc.split_k = plan.cuts[0];
        fc.k_chosen = !plan.explicit_cuts;
    }

    // Group stages by device (combining if G9_ALLOW_DUP_DEVS placed multiple stages on one card).
    for (int s = 0; s < S; ++s) {
        const auto &st = plan.stages[s];
        FitPlan p;
        p.weights = size_t(st.weights);
        p.per_token = size_t(st.kv_per_tok);
        p.per_slot = size_t(st.state_bytes);
        p.fixed = size_t(st.state_bak_bytes + st.kv_window_bytes + st.scratch + st.reserve);
        p.free = size_t(st.free_bytes);
        p.total = size_t(st.total_bytes);

        std::string role = S == 1 ? "one card"
                                  : ("stage " + std::to_string(s) +
                                     (st.has_embed ? " (embed)" : st.has_head ? " (head)" : ""));

        auto it = std::find_if(fc.c.begin(), fc.c.end(), [&](const FitCard &x) { return x.dev == st.dev; });
        if (it == fc.c.end()) {
            FitCard card_entry;
            card_entry.dev = st.dev;
            card_entry.role = role;
            card_entry.p = p;
            card_entry.ranks.push_back(s);
            fc.c.push_back(std::move(card_entry));
        } else {
            it->p.weights += p.weights;
            it->p.per_token += p.per_token;
            it->p.per_slot += p.per_slot;
            it->p.fixed += p.fixed;
            // Reconstruct the card's full free memory (plan.stages divided by duplicate count).
            it->p.free += p.free;
            it->role += " + " + role;
            it->ranks.push_back(s);
        }
    }
    return fc;
}

FitPlan Cascade::fit(const GGUFFile &f, const ModelConfig &mc, bool card) {
    FitCards fc = fit_cards(f, mc, card);
    if (fc.c.empty())
        return FitPlan{};
    if (!card) {
        // Offline estimate: return the heaviest card's plan.
        size_t best = 0;
        for (size_t i = 1; i < fc.c.size(); ++i)
            if (fc.c[i].p.need(0, 1) > fc.c[best].p.need(0, 1))
                best = i;
        return fc.c[best].p;
    }
    // Select bottleneck card safely (avoiding division by zero if an explicit cut has a 0-attention stage).
    size_t tight = 0;
    int tight_ctx = cascade_stage_max_ctx(fc.c[0].p.free, fc.c[0].p.weights + fc.c[0].p.fixed + fc.c[0].p.per_slot,
                                          fc.c[0].p.per_token, 1 << 22);
    for (size_t i = 1; i < fc.c.size(); ++i) {
        const auto &p = fc.c[i].p;
        const int c = cascade_stage_max_ctx(p.free, p.weights + p.fixed + p.per_slot, p.per_token, 1 << 22);
        if (c < tight_ctx) {
            tight_ctx = c;
            tight = i;
        }
    }
    return fc.c[tight].p;
}

void Cascade::read(const int32_t *tokens, int n, bool logits) {
    spec_.ensure_idle("read");
    if (n < 1 || n > chunk || size_t(n) > size_t(capacity) - spec_.history.size())
        throw std::invalid_argument("Cascade read length");
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= n_vocab())
            throw std::out_of_range("Cascade token");
    const int step = engine->eff_chunk;
    for (int off = 0; off < n; off += step) {
        const int take = std::min(step, n - off);
        forward(tokens + off, take, logits && (off + take == n), /*all_logits=*/false, /*allow_wide=*/engine->wide);
        spec_.push_history(tokens + off, take);
    }
}

void Cascade::rewind(size_t pos) {
    spec_.ensure_idle("rewind");
    if (pos > spec_.history.size())
        throw std::out_of_range("Cascade rewind");
    auto old = spec_.history;
    old.resize(pos);
    reset();
    if (pos)
        prefill(old);
}

bool Cascade::prefill(const std::vector<int32_t> &tokens, const std::function<bool()> &cancelled) {
    spec_.ensure_idle("prefill");
    if (tokens.empty() || tokens.size() > size_t(capacity) - spec_.history.size())
        throw std::invalid_argument("Cascade prompt length");
    for (auto t : tokens)
        if (t < 0 || t >= n_vocab())
            throw std::out_of_range("Cascade token");
    const int step = engine->eff_chunk;
    for (size_t i = 0; i < tokens.size(); i += size_t(step)) {
        if (cancelled && cancelled()) {
            reset();
            return false;
        }
        int n = int(std::min<size_t>(size_t(step), tokens.size() - i));
        forward(tokens.data() + i, n, i + size_t(n) == tokens.size(), /*all_logits=*/false,
                /*allow_wide=*/engine->wide);
        spec_.push_history(tokens.data() + i, n);
    }
    return true;
}

void Cascade::logits_to_host(float *dest) {
    spec_.ensure_idle("logits_to_host");
    if (spec_.history.empty())
        throw std::logic_error("no Cascade logits");
    DevRestore dev_guard;
    const auto &last = *engine->stages.back();
    G9_CK(hipSetDevice(last.dev));
    G9_CK(hipMemcpyAsync(dest, last.work.p, size_t(CASCADE_N_VOCAB) * sizeof(float), hipMemcpyDeviceToHost,
                         last.stream));
    G9_CK(hipStreamSynchronize(last.stream));
    if (engine->comm) {
        if (const int err = engine->comm->check_err())
            throw std::runtime_error("Cascade: inter-card CommN transfer timed out (seq " + std::to_string(err) + ")");
    }
    for (int i = 0; i < n_vocab(); i++)
        if (!std::isfinite(dest[i]))
            throw std::runtime_error("Cascade nonfinite logits");
}

void Cascade::decode(int32_t token) {
    spec_.ensure_idle("decode");
    if (token < 0 || token >= n_vocab() || spec_.history.size() >= size_t(capacity))
        throw std::out_of_range("Cascade token or position");
    forward(&token, 1, /*output=*/true, /*all_logits=*/false, /*allow_wide=*/false);
    spec_.push_history(&token, 1);
}

void Cascade::verify_n(const int32_t *tokens, int K) {
    spec_.begin_verify(tokens, K);
    try {
        DevRestore dev_guard;
        // Snapshot SSM/conv recurrent states (HBM2 D2D ~50 us, or pinned host D2H < 2 ms when G9_CASCADE_HOST_BAK=1).
        for (auto &stp : engine->stages) {
            if (stp->state.n == 0)
                continue;
            G9_CK(hipSetDevice(stp->dev));
            if (stp->state_bak_host) {
                G9_CK(hipMemcpyAsync(stp->state_bak_host, stp->state.p, stp->state.n, hipMemcpyDeviceToHost,
                                     stp->stream));
            } else {
                G9_CK(hipMemcpyAsync(stp->state_bak.p, stp->state.p, stp->state.n, hipMemcpyDeviceToDevice,
                                     stp->stream));
            }
        }
        // Always disable wide GEMM so verify_n matches sequential decode() bit-for-bit across all K = 1..16.
        forward(tokens, K, /*output=*/true, /*all_logits=*/true, /*allow_wide=*/false);
    } catch (...) {
        spec_.pending.clear();
        spec_.snapshot_valid = false;
        throw;
    }
}

void Cascade::verify_argmax(int32_t *ids) const {
    if (!spec_.has_pending())
        throw std::logic_error("Cascade: verify_argmax without active verify_n");
    const int K = spec_.pending_width();
    DevRestore dev_guard;
    const auto &last = *engine->stages.back();
    G9_CK(hipSetDevice(last.dev));
    G9_CK(hipMemcpyAsync(ids, last.verify_argmax_buf.p, size_t(K) * sizeof(int32_t), hipMemcpyDeviceToHost,
                         last.stream));
    G9_CK(hipStreamSynchronize(last.stream));
    if (engine->comm) {
        if (const int err = engine->comm->check_err())
            throw std::runtime_error("Cascade: inter-card CommN transfer timed out (seq " + std::to_string(err) + ")");
    }
    for (int r = 0; r < K; ++r) {
        if (ids[r] < 0 || ids[r] >= n_vocab())
            throw std::runtime_error("Cascade nonfinite logits in verify_argmax row " + std::to_string(r));
    }
}

void Cascade::verify_logits_to_host(int row, float *out) const {
    if (!spec_.has_pending())
        throw std::logic_error("Cascade: verify_logits_to_host without active verify_n");
    if (row < 0 || row >= spec_.pending_width())
        throw std::out_of_range("Cascade verify_logits_to_host row out of range");
    DevRestore dev_guard;
    const auto &last = *engine->stages.back();
    G9_CK(hipSetDevice(last.dev));
    const float *src = last.verify_logits.as<float>() + size_t(row) * size_t(CASCADE_N_VOCAB);
    G9_CK(hipMemcpyAsync(out, src, size_t(CASCADE_N_VOCAB) * sizeof(float), hipMemcpyDeviceToHost, last.stream));
    G9_CK(hipStreamSynchronize(last.stream));
    if (engine->comm) {
        if (const int err = engine->comm->check_err())
            throw std::runtime_error("Cascade: inter-card CommN transfer timed out (seq " + std::to_string(err) + ")");
    }
    for (int i = 0; i < n_vocab(); ++i)
        if (!std::isfinite(out[i]))
            throw std::runtime_error("Cascade nonfinite logits in verify_logits_to_host");
}

void Cascade::commit_verify(int n_accept) {
    if (!spec_.has_pending())
        throw std::logic_error("Cascade: commit_verify without active verify_n");
    const int K = spec_.pending_width();
    if (n_accept < 0 || n_accept > K)
        throw std::invalid_argument("Cascade commit_verify n_accept out of range");

    // Capture pre-commit position and accepted prefix before spec_.commit_verify updates history.
    const size_t pos0 = spec_.snapshot_pos;
    std::vector<int32_t> replay_toks;
    if (n_accept > 0 && n_accept < K)
        replay_toks.assign(spec_.pending.begin(), spec_.pending.begin() + n_accept);

    const CascadeCommitAction act = spec_.commit_verify(n_accept);
    DevRestore dev_guard;

    if (act.restore_snapshot) {
        for (auto &stp : engine->stages) {
            if (stp->state.n == 0)
                continue;
            G9_CK(hipSetDevice(stp->dev));
            if (stp->state_bak_host) {
                G9_CK(hipMemcpyAsync(stp->state.p, stp->state_bak_host, stp->state.n, hipMemcpyHostToDevice,
                                     stp->stream));
            } else {
                G9_CK(hipMemcpyAsync(stp->state.p, stp->state_bak.p, stp->state.n, hipMemcpyDeviceToDevice,
                                     stp->stream));
            }
        }
        if (act.replay_n > 0) {
            // Replay tokens[0..n_accept-1] from pos0 (without computing lm_head; exact logits are already in verify_logits).
            // Temporarily rewind history length view to pos0 for forward(), then restore.
            auto saved_history = std::move(spec_.history);
            spec_.history.assign(saved_history.begin(), saved_history.begin() + ptrdiff_t(pos0));
            try {
                forward(replay_toks.data(), act.replay_n, /*output=*/false, /*all_logits=*/false, /*allow_wide=*/false);
            } catch (...) {
                spec_.history = std::move(saved_history);
                throw;
            }
            spec_.history = std::move(saved_history);
        }
    }

    if (act.logits_row >= 0) {
        const auto &last = *engine->stages.back();
        G9_CK(hipSetDevice(last.dev));
        const float *src = last.verify_logits.as<float>() + size_t(act.logits_row) * size_t(CASCADE_N_VOCAB);
        G9_CK(hipMemcpyAsync(last.work.p, src, size_t(CASCADE_N_VOCAB) * sizeof(float), hipMemcpyDeviceToDevice,
                             last.stream));
    }
}

void Cascade::forward(const int32_t *tokens, int batch, bool output, bool all_logits, bool allow_wide) {
    DevRestore dev_guard;
    auto &e = *engine;
    const int S = int(e.stages.size());
    const int pos = int(spec_.history.size());
    const bool use_wide = allow_wide && e.wide;
    const bool use_graph = (batch == 1) && cascade_graph_env() && (!e.comm || e.comm->graph_safe());
    const uint32_t seq = S > 1 ? ++e.comm_seq : 0;

    // Graph key variant: 0 = no logits, 1 = single logit row into work, 2 = verify_n(1) into verify_logits + argmax.
    const int variant = !output ? 0 : (all_logits ? 2 : 1);

    for (int s = 0; s < S; ++s) {
        auto &st = *e.stages[s];
        auto stream = st.stream;
        G9_CK(hipSetDevice(st.dev));

        // DStepBuf is ordered by the stream. This avoids a pageable host
        // copy racing the first kernel in a replayed graph.
        st.step.set(stream, 0, tokens[0], pos);
        if (st.has_embed && batch > 1)
            G9_CK(hipMemcpyAsync(st.input.p, tokens, size_t(batch) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (S > 1 && use_graph)
            CommN::set_seq(stream, st.d_seq.as<int>(), seq);

        auto run = [&] {
            // Each expert wastes at most seven rows when both item widths are
            // powers of two <= 8. Only real rows appear in the inverse map.
            const int C = e.eff_chunk;
            const int padded = C * 6 + 128 * 7;
            auto logits = st.work.as<float>(), x = logits + 131072, y = x + C * 2688, z = y + C * 2688,
                 a = z + C * 2688, b = a + C * 10304, c = b + padded * 1856, qbuf = c + padded * 2688,
                 tmp = qbuf + C * 4096, scores = tmp + padded * 756;
            int *ids = (int *)(scores + 6 * C), *perm = ids + 6 * C, *src = perm + 6 * C, *used = src + padded;
            auto iu = reinterpret_cast<int2 *>(used + 2), idn = iu + padded;
            static_assert(cascade_scratch_min_bytes(CASCADE_CHUNK) <= scratch_bytes);
            const int *base = st.step.pos();
            auto quant = [&](float *in, float *out, int cols, int rows, bool relu = false) {
                int count = cols * rows;
                auto dst = reinterpret_cast<Activation *>(out);
                if (relu) {
                    if (e.even)
                        pack<true, true><<<(count + 255) / 256, 256, 0, stream>>>(in, dst, count);
                    else
                        pack<true, false><<<(count + 255) / 256, 256, 0, stream>>>(in, dst, count);
                } else if (e.even)
                    pack<false, true><<<(count + 255) / 256, 256, 0, stream>>>(in, dst, count);
                else
                    quantize_q8_1(in, out, cols, rows, stream);
            };
            auto dense = [&](const DevMat *m, float *dst, float *in, int nt, bool ready = false) {
                if (nt >= 16 && use_wide) {
                    st.gemm->run(*m, in, m->L.K, dst, m->L.N, nt);
                    return;
                }
                if (!m->quant()) {
                    mv_f32(*m, 0, in, m->L.K, dst, m->L.N, nt, stream);
                    return;
                }
                if (!ready)
                    quant(in, qbuf, m->L.K, nt);
                if (e.mixed && m->L.type == GGML_TYPE_Q5_1) {
                    affine_dot<<<dim3(m->L.N / 8, nt), 64, 0, stream>>>(m->d, (Activation *)qbuf, dst, m->L.K, m->L.N,
                                                                        nullptr, false);
                    return;
                }
                mv_q8(*m, 0, qbuf, m->L.K / 32, dst, m->L.N, nt, stream);
            };

            if (batch >= 16 && use_wide)
                st.gemm->begin();

            if (st.has_embed) {
                embed<<<dim3(42, batch), 64, 0, stream>>>(x, st.embedding_dev, e.type,
                                                          batch == 1 ? st.step.tok() : st.input.as<int>());
            } else {
                e.comm->recv_f32(s - 1, s, stream, x, batch * CASCADE_N_EMBD, use_graph ? 0u : seq,
                                 use_graph ? st.d_seq.as<int>() : nullptr);
            }

            auto ssm_st = st.state.as<float>();
            auto cache = st.kv.as<__half>();
            int attn_idx = 0;
            for (int li = st.lo; li < st.hi; ++li) {
                auto &l = st.layers[li];
                norm<<<batch, 64, 0, stream>>>(y, x, l.norm, 2688);
                if (l.in) {
                    dense(l.in, a, y, batch);
                    conv<<<96, 64, 0, stream>>>(b, ssm_st, a + 4096, l.conv, l.bias, batch);
                    scan<<<4096, 64, 0, stream>>>(c, ssm_st + 6144 * 3, a, b, l.a, l.d, l.dt, batch);
                    norm<<<8 * batch, 64, 0, stream>>>(b, c, l.groupNorm, 512, 8);
                    dense(l.out, z, b, batch);
                    ssm_st += recurrent;
                } else if (l.q) {
                    if (batch >= 16 && use_wide) {
                        const DevMat *m[] = {l.q, l.k, l.v};
                        float *o[] = {a, b, b + batch * 256};
                        st.gemm->run_multi(m, 3, y, 2688, o, batch);
                    } else {
                        dense(l.q, a, y, batch);
                        if (!l.q->quant())
                            quant(y, qbuf, 2688, batch); // k and v read it
                        if (batch != 1 || !l.k->quant() || !l.v->quant() ||
                            !mv_q8_pair(*l.k, qbuf, b, *l.v, qbuf, b + 256, stream)) {
                            dense(l.k, b, y, batch, true);
                            dense(l.v, b + 256 * batch, y, batch, true);
                        }
                    }
                    if (e.kv_type == CascadeKvType::F16) {
                        save<<<dim3(8, batch), 64, 0, stream>>>(cache, b, batch, base);
                        attention<<<dim3(32, batch), 512, 0, stream>>>(c, a, cache, base);
                        cache += size_t(capacity) * 512;
                    } else {
                        uint8_t *layer_base = st.kv.as<uint8_t>() + size_t(attn_idx) * st.kv_layer_bytes;
                        uint8_t *kq = layer_base;
                        uint8_t *vq = layer_base + st.kv_q_half_bytes;
                        uint16_t *kf = reinterpret_cast<uint16_t *>(vq + st.kv_q_half_bytes);
                        uint16_t *vf =
                            reinterpret_cast<uint16_t *>(reinterpret_cast<uint8_t *>(kf) + cascade_kv_win_half_bytes());
                        const int seed = li;
                        const int n_stage = CASCADE_KV_ROTOR_STAGES;
                        for (int t0 = 0; t0 < batch; t0 += CASCADE_KV_SUBBATCH) {
                            const int nb = std::min(CASCADE_KV_SUBBATCH, batch - t0);
                            if (e.kv_type == CascadeKvType::ROTOR4) {
                                save_kv_lowbit<KvQuantType::ROTOR4><<<dim3(nb), 128, 0, stream>>>(
                                    kq, vq, kf, vf, b, batch, t0, base, seed, n_stage);
                                attention_lowbit<KvQuantType::ROTOR4><<<dim3(32, nb), 512, 0, stream>>>(
                                    c, a, kq, vq, kf, vf, t0, base, seed, n_stage);
                            } else {
                                save_kv_lowbit<KvQuantType::Q8_0><<<dim3(nb), 128, 0, stream>>>(
                                    kq, vq, kf, vf, b, batch, t0, base, seed, n_stage);
                                attention_lowbit<KvQuantType::Q8_0><<<dim3(32, nb), 512, 0, stream>>>(
                                    c, a, kq, vq, kf, vf, t0, base, seed, n_stage);
                            }
                        }
                        ++attn_idx;
                    }
                    dense(l.out, z, c, batch);
                } else {
                    router<<<dim3(128, batch), 64, 0, stream>>>(a, y, l.router);
                    route<<<batch, 64, 0, stream>>>(a, l.correction, ids, scores);
                    quant(y, qbuf, 2688, batch);
                    if (l.affine) {
                        if (l.up->L.type == GGML_TYPE_Q5_1)
                            affine_dot<<<dim3(1856 / 8, 6 * batch), 64, 0, stream>>>(l.up->d, (Activation *)qbuf, b,
                                                                                     2688, 1856, ids, true);
                        else {
                            for (int j = 0; j < batch; j++)
                                mv_q8_ids(*l.up, ids + 6 * j, 6, (Activation *)qbuf + 84 * j, 0, b + 6 * j * 1856,
                                          1856, stream);
                        }
                        quant(b, tmp, 1856, batch * 6, true);
                        if (l.down->L.type == GGML_TYPE_Q5_1)
                            affine_dot<<<dim3(2688 / 8, 6 * batch), 64, 0, stream>>>(l.down->d, (Activation *)tmp, c,
                                                                                     1856, 2688, ids, false);
                        else
                            mv_q8_ids(*l.down, ids, batch * 6, tmp, 58, c, 2688, stream);
                    } else if (batch == 1) {
                        mv_q8_ids(*l.up, ids, 6, qbuf, 0, b, 1856, stream);
                        quant(b, tmp, 1856, 6, true);
                        mv_q8_ids(*l.down, ids, 6, tmp, 1856 / 32, c, 2688, stream);
                    } else {
                        int width = std::max(l.upWidth, l.downWidth), n = 0;
                        group<<<1, 128, 0, stream>>>(ids, 6 * batch, width, l.upWidth, l.downWidth, perm, src, iu, idn,
                                                     used);
                        G9_CK(hipMemcpyAsync(&n, used, 4, hipMemcpyDeviceToHost, stream));
                        G9_CK(hipStreamSynchronize(stream));
                        if (n < batch * 6 || n > padded || n % width)
                            throw std::runtime_error("Cascade invalid expert group size");
                        gather<<<n, 256, 0, stream>>>(src, (int *)qbuf, (int *)tmp);
                        mv_q8_items(*l.up, (int *)iu, n / l.upWidth, tmp, 2688 / 32, b, 1856, stream);
                        quant(b, tmp, 1856, n, true);
                        mv_q8_items(*l.down, (int *)idn, n / l.downWidth, tmp, 1856 / 32, c, 2688, stream);
                    }
                    dense(l.sharedUp, a, y, batch, true);
                    if (batch >= 16 && use_wide)
                        square<<<(batch * 3712 + 255) / 256, 256, 0, stream>>>(a, batch * 3712);
                    else
                        quant(a, qbuf, 3712, batch, true);
                    dense(l.sharedDown, z, a, batch, true);
                }
                residual<<<dim3(42, batch), 64, 0, stream>>>(x, z, l.up ? c : nullptr, scores,
                                                             batch > 1 && !l.affine ? perm : nullptr);
            }

            if (s < S - 1) {
                e.comm->send_f32(s, s + 1, stream, x, batch * CASCADE_N_EMBD, use_graph ? 0u : seq,
                                 use_graph ? st.d_seq.as<int>() : nullptr);
            }

            if (st.has_head && output) {
                if (all_logits) {
                    norm<<<batch, 64, 0, stream>>>(y, x, st.finalNorm, 2688);
                    dense(st.head, st.verify_logits.as<float>(), y, batch);
                    verify_argmax_kernel<<<batch, 256, 0, stream>>>(st.verify_logits.as<float>(),
                                                                    st.verify_argmax_buf.as<int32_t>(),
                                                                    CASCADE_N_VOCAB);
                } else {
                    norm<<<1, 64, 0, stream>>>(y, x + (batch - 1) * 2688, st.finalNorm, 2688);
                    dense(st.head, logits, y, 1);
                }
            }
        };

        const int stage_variant = st.has_head ? variant : 0;
        if (use_graph)
            st.graph.launch(DGraphs::key(1, stage_variant), stream, run);
        else
            run();
        G9_CK(hipGetLastError());
    }
}

} // namespace g9
