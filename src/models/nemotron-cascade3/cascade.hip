#include "cascade.h"
#include "comm_n.h"
#include "dgraph.h"
#include "g9_dot.h"
#include "gemm.h"
#include "kv_rotor.h"
#include "model.h"
#include "planner.h"
#include "repack.h"
#include "upload.h"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <hip/hip_fp16.h>
#include <mutex>
#include <sstream>
#include <thread>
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

const char *cascade_rsplit_env() {
    const char *e = getenv("G9_RSPLIT");
    return (e && *e) ? e : nullptr;
}

bool cascade_fuse_norm_env() {
    const char *e = getenv("G9_NO_FUSE");
    return !(e && *e && atoi(e) != 0);
}

// Persistent worker pool for ranks 1..R-1 (rank 0 runs on the caller thread).
// Used for non-graphed RSPLIT passes (prefill, verify_n K>=2, G9_CASCADE_GRAPH=0, host_sync) so all ranks
// execute every layer concurrently without deadlocking at CommN allreduces or MoE group syncs.
class RsPool {
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_go_, cv_done_;
    std::function<void(int)> fn_;
    std::vector<std::exception_ptr> errs_;
    int n_ranks_ = 1;
    uint64_t gen_ = 0;
    int pending_ = 0;
    bool stop_ = false;

  public:
    explicit RsPool(int n_ranks) : errs_(size_t(std::max(1, n_ranks))), n_ranks_(n_ranks) {
        for (int r = 1; r < n_ranks_; ++r) {
            workers_.emplace_back([this, r] {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int)> task;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_go_.wait(lk, [&] { return stop_ || gen_ != seen; });
                        if (stop_)
                            return;
                        seen = gen_;
                        task = fn_;
                    }
                    std::exception_ptr ep;
                    try {
                        task(r);
                    } catch (...) {
                        ep = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        errs_[size_t(r)] = ep;
                        if (--pending_ == 0)
                            cv_done_.notify_one();
                    }
                }
            });
        }
    }

    ~RsPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_go_.notify_all();
        for (auto &t : workers_)
            if (t.joinable())
                t.join();
    }

    RsPool(const RsPool &) = delete;
    RsPool &operator=(const RsPool &) = delete;

    void run(const std::function<void(int)> &fn) {
        if (n_ranks_ <= 1) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = fn;
            std::fill(errs_.begin(), errs_.end(), nullptr);
            pending_ = n_ranks_ - 1;
            ++gen_;
        }
        cv_go_.notify_all();
        std::exception_ptr e0;
        try {
            fn(0);
        } catch (...) {
            e0 = std::current_exception();
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&] { return pending_ == 0; });
        }
        if (e0)
            std::rethrow_exception(e0);
        for (int r = 1; r < n_ranks_; ++r)
            if (errs_[size_t(r)])
                std::rethrow_exception(errs_[size_t(r)]);
    }
};

// One 64-lane wave per reduction on gfx900/gfx906: DPP + ds_swizzle (bit-identical to __shfl_xor 32..1).
__device__ __forceinline__ float sum64(float a) { return g9_sum64(a); }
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
// Local MoE reduction before a single CommN::allreduce_f32 under G9_RSPLIT: folds local routed partials into shared z.
__global__ void moe_combine(float *z, const float *experts, const float *scores, const int *perm) {
    int i = blockIdx.x * 64 + threadIdx.x;
    int row = blockIdx.y;
    z += row * 2688;
    scores += row * 6;
    float v = 0;
    for (int e = 0; e < 6; e++)
        v += experts[(perm ? perm[row * 6 + e] : row * 6 + e) * 2688 + i] * scores[e];
    z[i] += v;
}
__global__ void residual_add(float *x, const float *z) {
    int i = blockIdx.x * 64 + threadIdx.x;
    int row = blockIdx.y;
    x[row * 2688 + i] += z[row * 2688 + i];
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
    // All Cascade dimensions are multiples of 64, so every active 64-lane wave is full -> DPP/swizzle is exact.
    float a = g9_max32(fabsf(v));
    float d = a / 127.f;
    int q = a ? (Even ? int(nearbyintf(v * (127.f / a))) : int(roundf(v / d))) : 0;
    int total = g9_sum32(q);
    out[i / 32].q[i % 32] = int8_t(q);
    if (!(i % 32))
        out[i / 32].ds = make_half2(d, d * total);
}
// Fused RMSNorm + q8_1 quantization (bit-exact with norm() + pack<false, Even>() / quantize_q8_1()).
// Eliminates 76 kernel launches & VRAM round-trips per decode token across SSM, Attention, MoE, and finalNorm.
template <bool Even>
__global__ void __launch_bounds__(64)
norm_pack(float *y_opt, Activation *q8_out, const float *x, const float *w, int n, int groups = 1) {
    const int off = blockIdx.x * n;
    const int weightOffset = (blockIdx.x % groups) * n;
    float a = 0;
    for (int j = threadIdx.x; j < n; j += 64) {
        float v = x[off + j];
        a += v * v;
    }
    const float scale = rsqrtf(sum64(a) / n + 1e-5f);
    for (int j = threadIdx.x; j < n; j += 64) {
        const float v = x[off + j] * scale * w[weightOffset + j];
        if (y_opt)
            y_opt[off + j] = v;
        if (q8_out) {
            const float amax = g9_max32(fabsf(v));
            const float d = amax / 127.f;
            const int q = amax ? (Even ? int(nearbyintf(v * (127.f / amax))) : int(roundf(v / d))) : 0;
            const int total = g9_sum32(q);
            const int bi = (off + j) / 32;
            q8_out[bi].q[j & 31] = int8_t(q);
            if (!(j & 31))
                q8_out[bi].ds = make_half2(d, d * total);
        }
    }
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
__global__ void conv(float *out, float *past, const float *in, const float *w, const float *b, int batch,
                     int in_stride = 10304, int out_stride = 6144) {
    // Serialize time within each channel; the projection batch is parallel.
    for (int row = 0; row < batch; row++, in += in_stride, out += out_stride) {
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
                     const float *bias, int batch, int inner = 4096, int bc_dim = 1024, int x_stride = 6144,
                     int z_stride = 10304) {
    const int dt_off = inner + x_stride;
    for (int row = 0; row < batch; row++, z += z_stride, x += x_stride, out += inner) {
        int i = blockIdx.x, h = i / 64, g = h / 8;
        float dt = z[dt_off + h] + bias[h];
        if (dt < 20)
            dt = log1pf(expf(dt));
        float decay = expf(dt * A[h]), s = 0;
        for (int j = threadIdx.x; j < 128; j += 64) {
            int k = 128 * i + j, p = inner + 128 * g + j;
            float v = st[k] * decay + x[i] * dt * x[p];
            st[k] = v;
            s += v * x[p + bc_dim];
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
__global__ void attention(float *out, const float *q, const __half *cache, const int *base, int q_dim = 4096,
                          int kv_dim = 256, int n_kvh = 2) {
    constexpr int parts = 8;
    __shared__ float partial[parts][130];
    int pos = *base + blockIdx.y;
    int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    int i = blockIdx.y * q_dim + blockIdx.x * 128 + lane;
    const int kvh = n_kvh == 1 ? 0 : int(blockIdx.x / 16);
    const int row_elems = 2 * kv_dim;
    float qa = q[i], qb = q[i + 64], m = -INFINITY, d = 0, a = 0, b = 0;
    int n = pos + 1;
    int stride = pos < 128 ? n : (n + parts - 1) / parts;
    for (int j = wave * stride; j < min(n, (wave + 1) * stride); ++j) {
        auto k = cache + size_t(j) * row_elems + kvh * 128 + lane;
        float s = sum64(qa * float(k[0]) + qb * float(k[64])) * 0.08838834765f;
        float mx = fmaxf(m, s), u = expf(m - mx), v = expf(s - mx);
        a = a * u + v * float(k[kv_dim]);
        b = b * u + v * float(k[kv_dim + 64]);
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
__global__ void save(__half *dst, const float *src, int batch, const int *pos, int kv_dim = 256) {
    const int row_elems = 2 * kv_dim;
    dst += size_t(row_elems) * (*pos);
    int i = blockIdx.x * 64 + threadIdx.x;
    dst[size_t(blockIdx.y) * row_elems + i] =
        __half(src[(i / kv_dim * batch + blockIdx.y) * kv_dim + i % kv_dim]);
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
// N_KVH=2: Grid dim3(nb), Block 128 threads = 2 waves (K h0, K h1, V h0, V h1).
// N_KVH=1 (G9_RSPLIT): Grid dim3(nb), Block 64 threads = 1 wave (K h0, V h0); kvh_base preserves global rotor seed.
// Caller sub-batches nb <= CASCADE_KV_SUBBATCH (32) <= CASCADE_KV_RING (96) so every ring write is race-free.
template <KvQuantType TY, int N_KVH>
__global__ void __launch_bounds__(N_KVH * 64)
save_kv_lowbit(uint8_t *__restrict__ kq, uint8_t *__restrict__ vq, uint16_t *__restrict__ kf,
               uint16_t *__restrict__ vf, const float *__restrict__ src, int batch, int t0,
               const int *__restrict__ base, int seed, int n_stage, int kvh_base = 0) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr size_t RB = kv_rotor_row_bytes(TY, CASCADE_HEAD_DIM);
    const int t = t0 + int(blockIdx.x);
    const int pos = *base + t;
    const int row_in_tok = int(threadIdx.x) >> 5;
    const int is_v = (N_KVH == 2) ? (row_in_tok >> 1) : row_in_tok; // 0 (K) or 1 (V)
    const int kvh_loc = (N_KVH == 2) ? (row_in_tok & 1) : 0;        // 0..N_KVH-1
    const int kvh_global = kvh_base + kvh_loc;
    const int j = int(threadIdx.x) & 31; // tuple 0..31 -> dims 4*j..4*j+3

    const float4 in = ((const float4 *)(src + (size_t(is_v) * size_t(batch) + size_t(t)) * size_t(N_KVH * 128) +
                                        size_t(kvh_loc) * 128u))[j];
    float x[4] = {in.x, in.y, in.z, in.w};
    c3_kvr_rotate(x, j, kvr_rotor_of(j, kvh_global, seed), n_stage);

    const uint32_t h01 = (uint32_t)kvr_f2h(x[0]) | ((uint32_t)kvr_f2h(x[1]) << 16);
    const uint32_t h23 = (uint32_t)kvr_f2h(x[2]) | ((uint32_t)kvr_f2h(x[3]) << 16);

    const size_t wrow = size_t(kvr_win_row(pos, CASCADE_KV_SINK, CASCADE_KV_RING)) * size_t(N_KVH) + size_t(kvh_loc);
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
    uint32_t *w = (uint32_t *)((is_v ? vq : kq) + (size_t(pos) * size_t(N_KVH) + size_t(kvh_loc)) * RB);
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

// Low-bit rotated online-softmax attention for Cascade-3 (D=128, n_q_loc=32/R, n_kvh=2 or 1, GQA=16, no RoPE).
// Grid: dim3(n_q_loc, nb), Block: 512 threads = 8 waves x 4 sub-waves of 16 lanes (32 parallel key streams/head).
// Key partition depends ONLY on absolute position `pos = *base + t`, guaranteeing bit-exact parity across
// decode (batch=1, HIP-graphed), verify_n (batch=1..16), and prefill (sub-batched <= 32).
template <KvQuantType TY, int N_KVH>
__global__ void __launch_bounds__(512)
attention_lowbit(float *__restrict__ out, const float *__restrict__ q, const uint8_t *__restrict__ kq,
                 const uint8_t *__restrict__ vq, const uint16_t *__restrict__ kf, const uint16_t *__restrict__ vf,
                 int t0, const int *__restrict__ base, int seed, int n_stage, int q_dim = 4096, int kvh_base = 0) {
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
    const int kvh_loc = (N_KVH == 1) ? 0 : (h / CASCADE_GQA);
    const int kvh_global = kvh_base + kvh_loc;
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
            const float4 qv = ((const float4 *)(q + size_t(t) * size_t(q_dim) + size_t(h) * 128u))[j];
            x[0] = qv.x;
            x[1] = qv.y;
            x[2] = qv.z;
            x[3] = qv.w;
        }
        c3_kvr_rotate(x, j, kvr_rotor_of(j, kvh_global, seed), n_stage);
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
        const size_t row_off = (size_t(key_pos) * size_t(N_KVH) + size_t(kvh_loc)) * RB;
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
        const size_t wrow =
            size_t(kvr_win_row(key_pos, CASCADE_KV_SINK, CASCADE_KV_RING)) * size_t(N_KVH) + size_t(kvh_loc);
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
        c3_kvr_inv_rotate(acc, j, kvr_rotor_of(j, kvh_global, seed), n_stage);
        if (lane < 32) {
            ((float4 *)(out + size_t(t) * size_t(q_dim) + size_t(h) * 128u))[j] =
                make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
    }
}

// Bit-exact argmax over each row of verify_logits [K][v_loc], matching std::max_element (lowest global index wins ties).
// Optionally stores max logit in out_vals[row] for cross-rank reduction under sharded LM-head (G9_CASCADE_RS_LM=1).
// Writes -1 to out_ids[row] if any entry in the slice is nonfinite.
__global__ void verify_argmax_partial_kernel(const float *logits, float *out_vals, int32_t *out_ids, int v_loc,
                                             int vocab_off = 0) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float *r = logits + size_t(row) * size_t(v_loc);
    float best_v = -INFINITY;
    int best_i = 0;
    int bad = 0;
    for (int i = tid; i < v_loc; i += 256) {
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
        if (out_vals)
            out_vals[row] = fv;
        out_ids[row] = fb ? -1 : (vocab_off + fi);
    }
}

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

// Compute exact per-rank repacked VRAM weight bytes for G9_RSPLIT across R in {2, 4, 8} ranks.
std::vector<uint64_t> compute_rs_exact_rank_weights(const GGUFFile &f, int R, bool host_embd, bool rs_lm) {
    auto slot_bytes = [](size_t b) -> uint64_t { return uint64_t(cascade_align256(b) + 256u); };
    std::vector<uint64_t> w(size_t(R), 0ull);
    const auto &emb = f.at("token_embd.weight");
    const auto &out_w = f.at("output.weight");
    const CascadeSsmSlice ssm0 = cascade_ssm_slice(0, R);
    const CascadeAttnSlice attn0 = cascade_attn_slice(0, R);

    // Precompute output.weight sliced layout matching Weights::load (cut.full = true).
    const V4Layout out_full_L = weight_layout(out_w);
    const int64_t v_loc = CASCADE_N_VOCAB / R;
    const V4Layout out_slice_L = out_full_L.r4    ? row4_layout(out_w.type, out_w.ne[0], v_loc, 1)
                                 : out_full_L.row ? row_layout(out_w.type, out_w.ne[0], v_loc, 1)
                                                  : v4_layout(out_w.type, out_w.ne[0], v_loc, 1);

    for (int r = 0; r < R; ++r) {
        uint64_t tot = 0;
        if (!host_embd)
            tot += uint64_t(emb.nbytes);
        if (rs_lm) {
            tot += slot_bytes(out_slice_L.bytes);
            tot += slot_bytes(size_t(CASCADE_N_EMBD) * 4u); // output_norm.weight
        } else if (r == 0) {
            tot += slot_bytes(out_full_L.bytes);
            tot += slot_bytes(size_t(CASCADE_N_EMBD) * 4u);
        }
        int moe_idx = 0;
        for (int i = 0; i < CASCADE_N_LAYER; ++i) {
            const char kind = CASCADE_LAYER_PATTERN[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            tot += slot_bytes(size_t(CASCADE_N_EMBD) * 4u); // attn_norm.weight
            if (kind == 'S') {
                tot += 3u * slot_bytes(size_t(ssm0.v_heads) * 4u); // ssm_a, ssm_d, ssm_dt.bias
                tot += slot_bytes(size_t(ssm0.conv_ch) * 4u);      // ssm_conv1d.bias
                tot += slot_bytes(4u * size_t(ssm0.conv_ch) * 4u); // ssm_conv1d.weight
                tot += slot_bytes(size_t(ssm0.inner) * 4u);        // ssm_norm.weight
                TensorInfo sh_in = f.at(p + "ssm_in.weight");
                sh_in.ne[1] = ssm0.in_rows;
                tot += slot_bytes(weight_layout(sh_in).bytes);
                TensorInfo sh_out = f.at(p + "ssm_out.weight");
                sh_out.ne[0] = ssm0.inner;
                tot += slot_bytes(weight_layout(sh_out).bytes);
            } else if (kind == 'A') {
                TensorInfo sh_q = f.at(p + "attn_q.weight");
                sh_q.ne[1] = attn0.q_dim_loc;
                tot += slot_bytes(weight_layout(sh_q).bytes);
                TensorInfo sh_k = f.at(p + "attn_k.weight");
                sh_k.ne[1] = attn0.kv_dim_loc;
                tot += slot_bytes(weight_layout(sh_k).bytes);
                TensorInfo sh_v = f.at(p + "attn_v.weight");
                sh_v.ne[1] = attn0.kv_dim_loc;
                tot += slot_bytes(weight_layout(sh_v).bytes);
                TensorInfo sh_o = f.at(p + "attn_output.weight");
                sh_o.ne[0] = attn0.q_dim_loc;
                tot += slot_bytes(weight_layout(sh_o).bytes);
            } else {
                const auto &up_t = f.at(p + "ffn_up_exps.weight");
                const auto &dn_t = f.at(p + "ffn_down_exps.weight");
                const auto &su_t = f.at(p + "ffn_up_shexp.weight");
                const auto &sd_t = f.at(p + "ffn_down_shexp.weight");
                const CascadeMoeSlice ms =
                    cascade_moe_slice(moe_idx++, r, R, ggml_blck_size(dn_t.type), ggml_blck_size(sd_t.type));
                tot += slot_bytes(size_t(CASCADE_N_EXPERT) * 4u);                        // exp_probs_b.bias
                tot += slot_bytes(size_t(CASCADE_N_EMBD) * size_t(CASCADE_N_EXPERT) * 4u); // ffn_gate_inp.weight
                TensorInfo sh_up = up_t;
                sh_up.ne[1] = ms.exp_rng.len;
                tot += slot_bytes(weight_layout(sh_up).bytes);
                TensorInfo sh_dn = dn_t;
                sh_dn.ne[0] = ms.exp_rng.len;
                tot += slot_bytes(weight_layout(sh_dn).bytes);
                TensorInfo sh_su = su_t;
                sh_su.ne[1] = ms.shexp_rng.len;
                tot += slot_bytes(weight_layout(sh_su).bytes);
                TensorInfo sh_sd = sd_t;
                sh_sd.ne[0] = ms.shexp_rng.len;
                tot += slot_bytes(weight_layout(sh_sd).bytes);
            }
        }
        w[size_t(r)] = tot;
    }
    return w;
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
    const char *rs = cascade_rsplit_env();
    if (sp && rs)
        throw std::runtime_error("Cascade: cannot set both G9_RSPLIT and G9_SPLIT");

    int n_dev = 0;
    int cur_dev = 0;
    if (query_gpu) {
        n_dev = device_visible_count();
        if (n_dev <= 0)
            throw std::runtime_error("Cascade: no HIP devices visible");
        G9_CK(hipGetDevice(&cur_dev));
    }

    if (rs) {
        std::vector<int> devs = parse_card_list("G9_RSPLIT", rs, query_gpu ? n_dev : 0);
        if (!cascade_rs_valid_ranks(int(devs.size())))
            cards_fail("G9_RSPLIT", rs,
                       "Cascade-3 tensor-split requires 2, 4, or 8 cards (got " + std::to_string(devs.size()) + ")");
        std::vector<uint64_t> free_b, total_b;
        if (query_gpu)
            query_devs_mem(devs, free_b, total_b);
        auto exact_w = compute_rs_exact_rank_weights(f, int(devs.size()), opts.host_embd, opts.rs_lm);
        return plan_cascade_rsplit(devs, layer_costs, embed_bytes, head_bytes, free_b, total_b, opts, exact_w);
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

    // No explicit G9_RSPLIT or G9_SPLIT: try single card first.
    std::vector<int> one_dev = {query_gpu ? cur_dev : 0};
    std::vector<uint64_t> free_one, total_one;
    if (query_gpu)
        query_devs_mem(one_dev, free_one, total_one);
    CascadeSplitPlan single =
        plan_cascade_split(one_dev, {}, layer_costs, embed_bytes, head_bytes, free_one, total_one, opts);
    if (single.fits || !query_gpu || n_dev < 2)
        return single;

    // Opt-in auto-RSPLIT when G9_CASCADE_AUTO_RSPLIT=1.
    if (cascade_auto_rsplit_env()) {
        CascadeSplitPlan best = single;
        for (int k : {2, 4, 8}) {
            if (k > n_dev || k > G9_MAX_CARDS)
                break;
            std::vector<int> devs(static_cast<size_t>(k));
            for (int i = 0; i < k; ++i)
                devs[size_t(i)] = i;
            std::vector<uint64_t> fk, tk;
            query_devs_mem(devs, fk, tk);
            auto exact_w = compute_rs_exact_rank_weights(f, k, opts.host_embd, opts.rs_lm);
            CascadeSplitPlan cand =
                plan_cascade_rsplit(devs, layer_costs, embed_bytes, head_bytes, fk, tk, opts, exact_w);
            best = std::move(cand);
            if (auto_selected)
                *auto_selected = true;
            if (best.fits)
                break;
        }
        return best;
    }

    if (!cascade_auto_split_env())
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
    if (plan.rsplit) {
        o << "Cascade parallel tensor-split (" << plan.stages.size() << " ranks, kv=" << kvn
          << (plan.rs_lm ? ", rs_lm=1" : ", rs_lm=0") << (plan.host_embd ? ", host_embd" : "")
          << (plan.host_state_bak ? ", host_bak" : "") << ", chunk=" << plan.eff_chunk
          << ", reserve=" << (plan.stages[0].reserve >> 20) << " MiB):\n";
        for (const auto &st : plan.stages) {
            const size_t kv_bytes = size_t(ctx) * st.kv_per_tok + size_t(st.kv_window_bytes);
            const size_t tot = st.weights + st.state_bytes + st.state_bak_bytes + kv_bytes + st.scratch;
            o << "  rank " << st.stage << " (card " << st.dev << "): all 52 layers sharded ("
              << (CASCADE_SSM_V_HEADS / int(plan.stages.size())) << "v/"
              << (CASCADE_SSM_K_HEADS / int(plan.stages.size())) << "k SSM, "
              << (CASCADE_N_Q_HEAD / int(plan.stages.size())) << "Q/" << st.n_kvh_loc << "KV Attn"
              << (st.host_embed ? "+host_embed" : "+embed")
              << (st.has_head ? (plan.rs_lm ? "+head/" + std::to_string(plan.stages.size()) : "+head") : "") << "), "
              << "weights " << st.weights / 1e9 << " GB, KV " << kv_bytes / 1e6 << " MB, state "
              << st.state_bytes / 1e6 << (st.host_state_bak ? " MB (+host_bak)" : "x2 MB") << ", total "
              << tot / 1e9 << " / " << st.free_bytes / 1e9 << " GB free";
            if (st.stage + 1 < int(plan.stages.size()))
                o << "\n";
        }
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
        int expert_ff, shexp_ff;
        bool affine;
    };

    struct Stage {
        int stage_idx = 0;
        int dev = 0;
        int lo = 0, hi = 0;
        int n_ssm = 0, n_attn = 0, n_moe = 0;
        int n_kvh_loc = CASCADE_N_KV_HEAD;
        int vocab_off = 0;
        int vocab_loc = CASCADE_N_VOCAB;
        bool has_embed = false;
        bool has_head = false;
        CascadeSsmSlice ssm;
        CascadeAttnSlice attn;

        Layer layers[CASCADE_N_LAYER]{};
        Weights weights;
        DevBuf rs_arena;
        std::unordered_map<std::string, const float *> rs_vecs;
        DevBuf embedding;
        void *embedding_host = nullptr;       // per-stage pinned mapped host token_embd.weight (1-card / pipeline)
        const float *embedding_dev = nullptr; // GPU-addressable pointer (VRAM or zero-copy mapped host)
        DevBuf input;
        DevBuf work;
        DevBuf state;
        DevBuf state_bak;
        void *state_bak_host = nullptr; // pinned host state_bak when G9_CASCADE_HOST_BAK=1
        DevBuf kv;
        size_t kv_layer_bytes = 0;
        size_t kv_q_half_bytes = 0;
        DevBuf d_seq;
        DevBuf verify_logits;
        DevBuf verify_argmax_buf;
        DevBuf verify_argmax_val; // sharded LM-head local row maxes (G9_CASCADE_RS_LM=1)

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
    std::unique_ptr<RsPool> rs_pool;
    void *shared_embedding_host = nullptr; // single pinned mapped host token_embd.weight shared across all RSPLIT ranks
    uint32_t comm_seq = 0;
    int type = 0;
    CascadeKvType kv_type = CascadeKvType::F16;
    bool rsplit = false;
    bool rs_lm = false;
    bool host_embd = true;
    bool host_state_bak = false;
    int eff_chunk = CASCADE_CHUNK;
    size_t scratch_bytes_alloc = CASCADE_SCRATCH_BYTES;
    bool wide = false, even = false, mixed = false;

    static bool is_rs_custom_tensor(const std::string &name) {
        if (name.rfind("blk.", 0) != 0)
            return false;
        const size_t dot = name.find('.', 4);
        if (dot == std::string::npos)
            return false;
        const std::string sub = name.substr(dot + 1);
        return sub == "ssm_in.weight" || sub == "ssm_conv1d.weight" || sub == "ssm_conv1d.bias" ||
               sub == "ssm_a" || sub == "ssm_d" || sub == "ssm_dt.bias" || sub == "ssm_norm.weight" ||
               sub == "ffn_up_exps.weight" || sub == "ffn_down_exps.weight" || sub == "ffn_up_shexp.weight" ||
               sub == "ffn_down_shexp.weight";
    }

    static TensorSlice rs_standard_slice(const TensorInfo &t, int R, bool rs_lm_on) {
        if (t.name == "output.weight" && rs_lm_on)
            return TensorSlice{1, CASCADE_N_VOCAB, true, true, 1};
        if (t.name.rfind("blk.", 0) != 0)
            return {};
        const size_t dot = t.name.find('.', 4);
        if (dot == std::string::npos)
            return {};
        const std::string sub = t.name.substr(dot + 1);
        if (sub == "attn_q.weight")
            return TensorSlice{1, CASCADE_N_Q_HEAD * CASCADE_HEAD_DIM, false, false, 1};
        if (sub == "attn_k.weight" || sub == "attn_v.weight")
            return TensorSlice{1, CASCADE_N_KV_HEAD * CASCADE_HEAD_DIM, false, false, R / CASCADE_N_KV_HEAD};
        if (sub == "attn_output.weight" || sub == "ssm_out.weight")
            return TensorSlice{0, CASCADE_SSM_INNER, false, false, 1};
        return {};
    }

    // Packs and uploads custom multi-section SSM tensors and 64-aligned rotated MoE tensors for rank r of R.
    static void load_rs_custom_tensors(const GGUFFile &f, Stage &st, int r, int R) {
        const size_t STAGE =
            size_t(std::max(1, getenv("G9_LOAD_STAGE_MB") ? atoi(getenv("G9_LOAD_STAGE_MB")) : 64)) << 20;
        enum class Kind { SSM_IN, SSM_CONV_W, SSM_CONV_B, SSM_HEAD, SSM_NORM, MOE_UP, MOE_DN, SH_UP, SH_DN };
        struct Item {
            const TensorInfo *t;
            Kind kind;
            int moe_idx;
            V4Layout L;
            size_t off;
            size_t bytes;
        };
        std::vector<Item> items;
        size_t total = 0, stage = 0;
        const CascadeSsmSlice &ssm = st.ssm;

        int moe_idx = 0;
        for (int i = 0; i < CASCADE_N_LAYER; ++i) {
            const char lk = CASCADE_LAYER_PATTERN[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            auto add_vec = [&](const std::string &name, Kind k, size_t nbytes) {
                items.push_back(Item{&f.at(name), k, -1, {}, total, nbytes});
                total += cascade_align256(nbytes) + 256u;
                stage = std::max(stage, nbytes);
            };
            auto add_mat = [&](const std::string &name, Kind k, int midx, int64_t new_k, int64_t new_n) {
                const TensorInfo &t = f.at(name);
                TensorInfo sh = t;
                if (new_k > 0)
                    sh.ne[0] = new_k;
                if (new_n > 0)
                    sh.ne[1] = new_n;
                V4Layout L = weight_layout(sh);
                items.push_back(Item{&t, k, midx, L, total, L.bytes});
                total += cascade_align256(L.bytes) + 256u;
                for (const PackPiece &pc : v4_pieces(L, STAGE))
                    stage = std::max(stage, pc.L.bytes);
            };
            if (lk == 'S') {
                add_vec(p + "ssm_conv1d.weight", Kind::SSM_CONV_W, 4u * size_t(ssm.conv_ch) * 4u);
                add_vec(p + "ssm_conv1d.bias", Kind::SSM_CONV_B, size_t(ssm.conv_ch) * 4u);
                add_vec(p + "ssm_a", Kind::SSM_HEAD, size_t(ssm.v_heads) * 4u);
                add_vec(p + "ssm_d", Kind::SSM_HEAD, size_t(ssm.v_heads) * 4u);
                add_vec(p + "ssm_dt.bias", Kind::SSM_HEAD, size_t(ssm.v_heads) * 4u);
                add_vec(p + "ssm_norm.weight", Kind::SSM_NORM, size_t(ssm.inner) * 4u);
                add_mat(p + "ssm_in.weight", Kind::SSM_IN, -1, -1, ssm.in_rows);
            } else if (lk == 'E') {
                const auto &dn_t = f.at(p + "ffn_down_exps.weight");
                const auto &sd_t = f.at(p + "ffn_down_shexp.weight");
                const CascadeMoeSlice ms =
                    cascade_moe_slice(moe_idx, r, R, ggml_blck_size(dn_t.type), ggml_blck_size(sd_t.type));
                add_mat(p + "ffn_up_exps.weight", Kind::MOE_UP, moe_idx, -1, ms.exp_rng.len);
                add_mat(p + "ffn_down_exps.weight", Kind::MOE_DN, moe_idx, ms.exp_rng.len, -1);
                add_mat(p + "ffn_up_shexp.weight", Kind::SH_UP, moe_idx, -1, ms.shexp_rng.len);
                add_mat(p + "ffn_down_shexp.weight", Kind::SH_DN, moe_idx, ms.shexp_rng.len, -1);
                ++moe_idx;
            }
        }

        st.rs_arena.alloc(total);
        void *host = nullptr;
        G9_CK(hipHostMalloc(&host, std::max<size_t>(stage, 4096u)));
        uint8_t *h = static_cast<uint8_t *>(host);
        std::vector<uint8_t> cutbuf;

        try {
            for (const auto &it : items) {
                const TensorInfo &t = *it.t;
                const uint8_t *src = f.data(t);
                uint8_t *d = st.rs_arena.as<uint8_t>() + it.off;

                if (it.kind == Kind::SSM_CONV_W) {
                    uint8_t *dst = h;
                    for (int k = 0; k < 3; ++k) {
                        const size_t nbytes = size_t(ssm.conv_sec[k].len) * 16u; // 4 floats per channel
                        std::memcpy(dst, src + size_t(ssm.conv_sec[k].off) * 16u, nbytes);
                        dst += nbytes;
                    }
                    G9_CK(hipMemcpy(d, h, it.bytes, hipMemcpyHostToDevice));
                    st.rs_vecs[t.name] = reinterpret_cast<const float *>(d);
                } else if (it.kind == Kind::SSM_CONV_B) {
                    uint8_t *dst = h;
                    for (int k = 0; k < 3; ++k) {
                        const size_t nbytes = size_t(ssm.conv_sec[k].len) * 4u;
                        std::memcpy(dst, src + size_t(ssm.conv_sec[k].off) * 4u, nbytes);
                        dst += nbytes;
                    }
                    G9_CK(hipMemcpy(d, h, it.bytes, hipMemcpyHostToDevice));
                    st.rs_vecs[t.name] = reinterpret_cast<const float *>(d);
                } else if (it.kind == Kind::SSM_HEAD) {
                    std::memcpy(h, src + size_t(ssm.head_rng.off) * 4u, it.bytes);
                    G9_CK(hipMemcpy(d, h, it.bytes, hipMemcpyHostToDevice));
                    st.rs_vecs[t.name] = reinterpret_cast<const float *>(d);
                } else if (it.kind == Kind::SSM_NORM) {
                    std::memcpy(h, src + size_t(ssm.norm_rng.off) * 4u, it.bytes);
                    G9_CK(hipMemcpy(d, h, it.bytes, hipMemcpyHostToDevice));
                    st.rs_vecs[t.name] = reinterpret_cast<const float *>(d);
                } else if (it.kind == Kind::SSM_IN) {
                    const size_t rb = ggml_row_size(t.type, t.ne[0]);
                    cutbuf.resize(size_t(it.L.N) * rb);
                    uint8_t *dst = cutbuf.data();
                    for (int k = 0; k < 5; ++k) {
                        const size_t nbytes = size_t(ssm.in_sec[k].len) * rb;
                        std::memcpy(dst, src + size_t(ssm.in_sec[k].off) * rb, nbytes);
                        dst += nbytes;
                    }
                    for (const PackPiece &pc : v4_pieces(it.L, STAGE)) {
                        v4_pack(pc.L, cutbuf.data() + pc.src, h);
                        G9_CK(hipMemcpy(d + pc.dst, h, pc.L.bytes, hipMemcpyHostToDevice));
                    }
                    st.weights.add_mat(t.name, DevMat{it.L, d});
                } else if (it.kind == Kind::MOE_UP) {
                    const int blk = parse_blk_index(t.name);
                    const auto &dn_t = f.at("blk." + std::to_string(blk) + ".ffn_down_exps.weight");
                    const CascadeMoeSlice ms_ex =
                        cascade_moe_slice(it.moe_idx, r, R, ggml_blck_size(dn_t.type), 32);
                    const size_t rb = ggml_row_size(t.type, t.ne[0]);
                    const int64_t chunk_m = std::max<int64_t>(1, int64_t(STAGE / it.L.mat_bytes));
                    for (int64_t m0 = 0; m0 < it.L.n_mat; m0 += chunk_m) {
                        const int64_t take = std::min(chunk_m, it.L.n_mat - m0);
                        cutbuf.resize(size_t(take) * size_t(ms_ex.exp_rng.len) * rb);
                        uint8_t *dst = cutbuf.data();
                        for (int64_t m = 0; m < take; ++m) {
                            const size_t src_off =
                                (size_t(m0 + m) * size_t(t.ne[1]) + size_t(ms_ex.exp_rng.off)) * rb;
                            const size_t nbytes = size_t(ms_ex.exp_rng.len) * rb;
                            std::memcpy(dst, src + src_off, nbytes);
                            dst += nbytes;
                        }
                        V4Layout subL = it.L;
                        subL.n_mat = take;
                        subL.bytes = size_t(take) * it.L.mat_bytes;
                        v4_pack(subL, cutbuf.data(), h);
                        G9_CK(hipMemcpy(d + size_t(m0) * it.L.mat_bytes, h, subL.bytes, hipMemcpyHostToDevice));
                    }
                    st.weights.add_mat(t.name, DevMat{it.L, d});
                } else if (it.kind == Kind::MOE_DN) {
                    const int64_t blck = ggml_blck_size(t.type);
                    const size_t bs = ggml_type_size(t.type);
                    const CascadeMoeSlice ms = cascade_moe_slice(it.moe_idx, r, R, blck, 32);
                    const size_t full_rb = size_t(t.ne[0] / blck) * bs;
                    const size_t slice_rb = size_t(ms.exp_rng.len / blck) * bs;
                    const size_t col_off = size_t(ms.exp_rng.off / blck) * bs;
                    const int64_t chunk_m = std::max<int64_t>(1, int64_t(STAGE / it.L.mat_bytes));
                    for (int64_t m0 = 0; m0 < it.L.n_mat; m0 += chunk_m) {
                        const int64_t take = std::min(chunk_m, it.L.n_mat - m0);
                        cutbuf.resize(size_t(take) * size_t(t.ne[1]) * slice_rb);
                        uint8_t *dst = cutbuf.data();
                        for (int64_t m = 0; m < take; ++m) {
                            const uint8_t *mp = src + size_t(m0 + m) * size_t(t.ne[1]) * full_rb;
                            for (int64_t row = 0; row < t.ne[1]; ++row) {
                                std::memcpy(dst, mp + size_t(row) * full_rb + col_off, slice_rb);
                                dst += slice_rb;
                            }
                        }
                        V4Layout subL = it.L;
                        subL.n_mat = take;
                        subL.bytes = size_t(take) * it.L.mat_bytes;
                        v4_pack(subL, cutbuf.data(), h);
                        G9_CK(hipMemcpy(d + size_t(m0) * it.L.mat_bytes, h, subL.bytes, hipMemcpyHostToDevice));
                    }
                    st.weights.add_mat(t.name, DevMat{it.L, d});
                } else if (it.kind == Kind::SH_UP) {
                    const int blk = parse_blk_index(t.name);
                    const auto &sd_t = f.at("blk." + std::to_string(blk) + ".ffn_down_shexp.weight");
                    const CascadeMoeSlice ms = cascade_moe_slice(it.moe_idx, r, R, 32, ggml_blck_size(sd_t.type));
                    const size_t rb = ggml_row_size(t.type, t.ne[0]);
                    cutbuf.resize(size_t(ms.shexp_rng.len) * rb);
                    std::memcpy(cutbuf.data(), src + size_t(ms.shexp_rng.off) * rb, cutbuf.size());
                    for (const PackPiece &pc : v4_pieces(it.L, STAGE)) {
                        v4_pack(pc.L, cutbuf.data() + pc.src, h);
                        G9_CK(hipMemcpy(d + pc.dst, h, pc.L.bytes, hipMemcpyHostToDevice));
                    }
                    st.weights.add_mat(t.name, DevMat{it.L, d});
                } else if (it.kind == Kind::SH_DN) {
                    const int64_t blck = ggml_blck_size(t.type);
                    const size_t bs = ggml_type_size(t.type);
                    const CascadeMoeSlice ms = cascade_moe_slice(it.moe_idx, r, R, 32, blck);
                    const size_t full_rb = size_t(t.ne[0] / blck) * bs;
                    const size_t slice_rb = size_t(ms.shexp_rng.len / blck) * bs;
                    const size_t col_off = size_t(ms.shexp_rng.off / blck) * bs;
                    cutbuf.resize(size_t(t.ne[1]) * slice_rb);
                    uint8_t *dst = cutbuf.data();
                    for (int64_t row = 0; row < t.ne[1]; ++row) {
                        std::memcpy(dst, src + size_t(row) * full_rb + col_off, slice_rb);
                        dst += slice_rb;
                    }
                    for (const PackPiece &pc : v4_pieces(it.L, STAGE)) {
                        v4_pack(pc.L, cutbuf.data() + pc.src, h);
                        G9_CK(hipMemcpy(d + pc.dst, h, pc.L.bytes, hipMemcpyHostToDevice));
                    }
                    st.weights.add_mat(t.name, DevMat{it.L, d});
                }
            }
        } catch (...) {
            (void)hipHostFree(host);
            throw;
        }
        G9_CK(hipHostFree(host));
    }

    Engine(const GGUFFile &f, const CascadeSplitPlan &split_plan, int ctx) : plan(split_plan) {
        DevRestore dev_guard;
        auto &emb = f.at("token_embd.weight");
        // The mixed Q5_0/Q5_1 family needs separate affine offsets. Uniform
        // Q5_1 keeps the shared packed kernels, which have lower KLD there.
        type = emb.type;
        kv_type = plan.kv_type;
        rsplit = plan.rsplit;
        rs_lm = plan.rsplit && plan.rs_lm;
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
            // In RSPLIT + host_embd, allocate ONE pinned mapped host buffer shared across all ranks (0 VRAM on all cards).
            if (rsplit && host_embd) {
                G9_CK(hipSetDevice(plan.stages[0].dev));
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
                shared_embedding_host = hp;
                fprintf(stderr,
                        "Cascade: token_embd.weight shared zero-copy pinned host across %d ranks (%.1f MiB VRAM saved/card)\n",
                        S, double(emb.nbytes) / (1024.0 * 1024.0));
            }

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
                st.n_kvh_loc = sp.n_kvh_loc;
                st.vocab_off = sp.vocab_off;
                st.vocab_loc = sp.vocab_loc;
                st.has_embed = sp.has_embed;
                st.has_head = sp.has_head;
                st.ssm = rsplit ? cascade_ssm_slice(s, S) : cascade_ssm_slice(0, 1);
                st.attn = rsplit ? cascade_attn_slice(s, S) : cascade_attn_slice(0, 1);

                G9_CK(hipSetDevice(st.dev));
                st.work.alloc(scratch_bytes_alloc);
                if (st.n_ssm > 0) {
                    const size_t sb = size_t(st.n_ssm) * st.ssm.state_bytes;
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
                        st.kv_layer_bytes = size_t(ctx) * cascade_kv_per_tok_n(CascadeKvType::F16, st.n_kvh_loc);
                    } else {
                        st.kv_q_half_bytes =
                            cascade_align256(size_t(ctx) * size_t(st.n_kvh_loc) * cascade_kv_row_bytes(kv_type));
                        st.kv_layer_bytes =
                            2u * st.kv_q_half_bytes + cascade_kv_window_bytes_n(kv_type, st.n_kvh_loc);
                    }
                    st.kv.alloc(size_t(st.n_attn) * st.kv_layer_bytes);
                }
                if (st.has_embed) {
                    if (host_embd) {
                        if (shared_embedding_host) {
                            void *dp = nullptr;
                            G9_CK(hipHostGetDevicePointer(&dp, shared_embedding_host, 0));
                            st.embedding_dev = static_cast<const float *>(dp);
                        } else {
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
                        }
                    } else {
                        st.embedding.alloc(emb.nbytes);
                        upload_pageable(st.embedding.p, f.data(emb), emb.nbytes, nullptr);
                        st.embedding_dev = st.embedding.as<const float>();
                    }
                    st.input.alloc(size_t(eff_chunk) * 4u);
                }
                if (st.has_head) {
                    st.verify_logits.alloc(size_t(CASCADE_SPEC_MAX) * size_t(st.vocab_loc) * sizeof(float));
                    st.verify_argmax_buf.alloc(size_t(CASCADE_SPEC_MAX) * sizeof(int32_t));
                    if (rs_lm)
                        st.verify_argmax_val.alloc(size_t(CASCADE_SPEC_MAX) * sizeof(float));
                }
                if (S > 1) {
                    st.d_seq.alloc(sizeof(int));
                    G9_CK(hipMemset(st.d_seq.p, 0, sizeof(int)));
                }

                if (rsplit) {
                    // Load replicated + uniformly-sliced tensors via Weights::load, then custom multi-section / rotated tensors.
                    auto skip_fn = [&](const TensorInfo &t) -> bool {
                        if (t.name == "token_embd.weight")
                            return true;
                        if (t.name == "output.weight" || t.name == "output_norm.weight")
                            return !st.has_head;
                        if (is_rs_custom_tensor(t.name))
                            return true;
                        return parse_blk_index(t.name) < 0;
                    };
                    auto slice_fn = [&](const TensorInfo &t) -> TensorSlice {
                        return rs_standard_slice(t, S, rs_lm);
                    };
                    st.weights.load(
                        f, [](const TensorInfo &t) { return t.type != GGML_TYPE_F32; }, skip_fn, true, slice_fn, s, {},
                        nullptr, S);
                    load_rs_custom_tensors(f, st, s, S);
                } else {
                    // Load only the weights owned by pipeline stage s.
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
                }

                if (st.has_head) {
                    st.finalNorm = st.weights.vec("output_norm.weight");
                    st.head = &st.weights.mat("output.weight");
                }
                for (int i = st.lo; i < st.hi; i++) {
                    auto &l = st.layers[i];
                    auto p = "blk." + std::to_string(i) + ".";
                    auto mat = [&](const char *name) { return &st.weights.mat(p + name + ".weight"); };
                    auto vec = [&](const char *name) -> const float * {
                        const std::string full = p + name;
                        auto it = st.rs_vecs.find(full);
                        return it != st.rs_vecs.end() ? it->second : st.weights.vec(full);
                    };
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
                        l.expert_ff = int(l.up->L.N);
                        l.shexp_ff = int(l.sharedUp->L.N);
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
                if (rsplit) {
                    rs_pool = std::make_unique<RsPool>(S);
                    fprintf(stderr, "Cascade: CommN tensor-split allreduce ready (%s, graph_safe=%d, rs_lm=%d)\n",
                            comm->host_sync() ? "host-sync" : (comm->all_p2p() ? "P2P" : "mixed/host-pinned"),
                            comm->graph_safe() ? 1 : 0, rs_lm ? 1 : 0);
                } else {
                    for (int s = 0; s < S - 1; ++s)
                        comm->open_channel(s, s + 1);
                    fprintf(stderr, "Cascade: CommN pipeline transport ready (%s, graph_safe=%d)\n",
                            comm->host_sync() ? "host-sync" : (comm->all_p2p() ? "P2P" : "mixed/host-pinned"),
                            comm->graph_safe() ? 1 : 0);
                }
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
        rs_pool.reset();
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
            stp->verify_argmax_val.release();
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
            stp->rs_arena.release();
            stp->rs_vecs.clear();
        }
        if (shared_embedding_host) {
            (void)hipHostFree(shared_embedding_host);
            shared_embedding_host = nullptr;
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
            const size_t win_bytes = cascade_kv_window_bytes_n(engine->kv_type, stp->n_kvh_loc);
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

bool Cascade::is_rsplit() const { return engine->rsplit; }

bool Cascade::rs_lm_sharded() const { return engine->rs_lm; }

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
    const int sink = lowbit ? std::min<int>(CASCADE_KV_SINK, int(n_tok)) : 0;
    const int rec = lowbit ? std::max<int>(sink, int(n_tok) - CASCADE_KV_RECENT) : 0;
    const int n_live_win = lowbit ? (sink + (int(n_tok) - rec)) : 0;

    auto stage_attn_bytes = [&](const Engine::Stage &st) -> size_t {
        if (!lowbit)
            return n_tok * cascade_kv_per_tok_n(CascadeKvType::F16, st.n_kvh_loc);
        const size_t q_half_live = n_tok * size_t(st.n_kvh_loc) * cascade_kv_row_bytes(engine->kv_type);
        const size_t win_row_bytes = size_t(st.n_kvh_loc) * size_t(CASCADE_HEAD_DIM) * 2u;
        return 2u * q_half_live + 2u * size_t(n_live_win) * win_row_bytes;
    };

    size_t total_state = 0;
    size_t total_kv = 0;
    for (const auto &stp : engine->stages) {
        total_state += stp->state.n;
        total_kv += size_t(stp->n_attn) * stage_attn_bytes(*stp);
    }
    std::vector<char> bytes(total_state + total_kv + size_t(CASCADE_N_VOCAB) * sizeof(float));
    char *p = bytes.data();
    for (const auto &stp : engine->stages) {
        if (stp->state.n == 0)
            continue;
        G9_CK(hipSetDevice(stp->dev));
        G9_CK(hipMemcpy(p, stp->state.p, stp->state.n, hipMemcpyDeviceToHost));
        p += stp->state.n;
    }
    std::vector<char> win_tmp;
    for (const auto &stp : engine->stages) {
        const size_t per_attn_bytes = stage_attn_bytes(*stp);
        if (stp->n_attn == 0 || per_attn_bytes == 0)
            continue;
        G9_CK(hipSetDevice(stp->dev));
        const size_t f16_tok_b = cascade_kv_per_tok_n(CascadeKvType::F16, stp->n_kvh_loc);
        const size_t q_half_live = lowbit ? n_tok * size_t(stp->n_kvh_loc) * cascade_kv_row_bytes(engine->kv_type) : 0u;
        const size_t win_row_bytes = size_t(stp->n_kvh_loc) * size_t(CASCADE_HEAD_DIM) * 2u;
        const size_t wh = cascade_kv_win_half_bytes_n(stp->n_kvh_loc);
        if (lowbit && n_live_win > 0 && win_tmp.size() < 2u * wh)
            win_tmp.resize(2u * wh);
        for (int i = 0; i < stp->n_attn; ++i) {
            if (!lowbit) {
                G9_CK(hipMemcpy(p, stp->kv.as<char>() + size_t(i) * size_t(capacity) * f16_tok_b, per_attn_bytes,
                                hipMemcpyDeviceToHost));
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
    if (engine->rs_lm) {
        for (const auto &stp : engine->stages) {
            G9_CK(hipSetDevice(stp->dev));
            const size_t nbytes = size_t(stp->vocab_loc) * sizeof(float);
            G9_CK(hipMemcpy(p, stp->work.p, nbytes, hipMemcpyDeviceToHost));
            p += nbytes;
        }
    } else {
        const auto &head_st = engine->rsplit ? *engine->stages.front() : *engine->stages.back();
        G9_CK(hipSetDevice(head_st.dev));
        G9_CK(hipMemcpy(p, head_st.work.p, size_t(CASCADE_N_VOCAB) * sizeof(float), hipMemcpyDeviceToHost));
    }
    return bytes;
}

FitCards Cascade::fit_cards(const GGUFFile &f, const ModelConfig &mc, bool card) {
    CascadeSplitPlan plan = resolve_split_plan(f, mc, /*want_ctx=*/0, /*query_gpu=*/card);
    FitCards fc;
    const int S = int(plan.stages.size());
    fc.kind = plan.rsplit ? "row split" : (S > 1 ? "layer split" : "one card");
    fc.n_layer = plan.rsplit ? 0 : CASCADE_N_LAYER;
    fc.devs = plan.devs;
    if (!plan.rsplit && S > 1) {
        fc.split_cuts = plan.cuts;
        fc.split_k = plan.cuts[0];
        fc.k_chosen = !plan.explicit_cuts;
    }

    // Group stages/ranks by device (combining if G9_ALLOW_DUP_DEVS placed multiple stages/ranks on one card).
    for (int s = 0; s < S; ++s) {
        const auto &st = plan.stages[s];
        FitPlan p;
        p.weights = size_t(st.weights);
        p.per_token = size_t(st.kv_per_tok);
        p.per_slot = size_t(st.state_bytes);
        p.fixed = size_t(st.state_bak_bytes + st.kv_window_bytes + st.scratch + st.reserve);
        p.free = size_t(st.free_bytes);
        p.total = size_t(st.total_bytes);

        std::string role;
        if (S == 1) {
            role = "one card";
        } else if (plan.rsplit) {
            role = "rank " + std::to_string(s) +
                   (st.has_head ? (plan.rs_lm ? " (sharded head)" : " (head)") : "");
        } else {
            role = "stage " + std::to_string(s) +
                   (st.has_embed ? " (embed)" : st.has_head ? " (head)" : "");
        }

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
    if (engine->rs_lm) {
        for (const auto &stp : engine->stages) {
            G9_CK(hipSetDevice(stp->dev));
            G9_CK(hipMemcpyAsync(dest + stp->vocab_off, stp->work.p, size_t(stp->vocab_loc) * sizeof(float),
                                 hipMemcpyDeviceToHost, stp->stream));
        }
        for (const auto &stp : engine->stages) {
            G9_CK(hipSetDevice(stp->dev));
            G9_CK(hipStreamSynchronize(stp->stream));
        }
    } else {
        const auto &head_st = engine->rsplit ? *engine->stages.front() : *engine->stages.back();
        G9_CK(hipSetDevice(head_st.dev));
        G9_CK(hipMemcpyAsync(dest, head_st.work.p, size_t(CASCADE_N_VOCAB) * sizeof(float), hipMemcpyDeviceToHost,
                             head_st.stream));
        G9_CK(hipStreamSynchronize(head_st.stream));
    }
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
    if (engine->rs_lm) {
        const int R = int(engine->stages.size());
        std::vector<float> vals(size_t(R) * size_t(K));
        std::vector<int32_t> rids(size_t(R) * size_t(K));
        for (int r = 0; r < R; ++r) {
            const auto &st = *engine->stages[size_t(r)];
            G9_CK(hipSetDevice(st.dev));
            G9_CK(hipMemcpyAsync(vals.data() + size_t(r) * size_t(K), st.verify_argmax_val.p,
                                 size_t(K) * sizeof(float), hipMemcpyDeviceToHost, st.stream));
            G9_CK(hipMemcpyAsync(rids.data() + size_t(r) * size_t(K), st.verify_argmax_buf.p,
                                 size_t(K) * sizeof(int32_t), hipMemcpyDeviceToHost, st.stream));
        }
        for (int r = 0; r < R; ++r) {
            const auto &st = *engine->stages[size_t(r)];
            G9_CK(hipSetDevice(st.dev));
            G9_CK(hipStreamSynchronize(st.stream));
        }
        if (engine->comm) {
            if (const int err = engine->comm->check_err())
                throw std::runtime_error("Cascade: inter-card CommN transfer timed out (seq " + std::to_string(err) +
                                         ")");
        }
        for (int row = 0; row < K; ++row) {
            float bv = -INFINITY;
            int32_t bi = -1;
            for (int r = 0; r < R; ++r) {
                const int32_t cid = rids[size_t(r) * size_t(K) + size_t(row)];
                const float cv = vals[size_t(r) * size_t(K) + size_t(row)];
                if (cid < 0 || cid >= n_vocab() || !std::isfinite(cv))
                    throw std::runtime_error("Cascade nonfinite logits in verify_argmax row " + std::to_string(row));
                if (bi < 0 || cv > bv || (cv == bv && cid < bi)) {
                    bv = cv;
                    bi = cid;
                }
            }
            ids[row] = bi;
        }
        return;
    }
    const auto &head_st = engine->rsplit ? *engine->stages.front() : *engine->stages.back();
    G9_CK(hipSetDevice(head_st.dev));
    G9_CK(hipMemcpyAsync(ids, head_st.verify_argmax_buf.p, size_t(K) * sizeof(int32_t), hipMemcpyDeviceToHost,
                         head_st.stream));
    G9_CK(hipStreamSynchronize(head_st.stream));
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
    if (engine->rs_lm) {
        for (const auto &stp : engine->stages) {
            G9_CK(hipSetDevice(stp->dev));
            const float *src = stp->verify_logits.as<float>() + size_t(row) * size_t(stp->vocab_loc);
            G9_CK(hipMemcpyAsync(out + stp->vocab_off, src, size_t(stp->vocab_loc) * sizeof(float),
                                 hipMemcpyDeviceToHost, stp->stream));
        }
        for (const auto &stp : engine->stages) {
            G9_CK(hipSetDevice(stp->dev));
            G9_CK(hipStreamSynchronize(stp->stream));
        }
    } else {
        const auto &head_st = engine->rsplit ? *engine->stages.front() : *engine->stages.back();
        G9_CK(hipSetDevice(head_st.dev));
        const float *src = head_st.verify_logits.as<float>() + size_t(row) * size_t(CASCADE_N_VOCAB);
        G9_CK(hipMemcpyAsync(out, src, size_t(CASCADE_N_VOCAB) * sizeof(float), hipMemcpyDeviceToHost, head_st.stream));
        G9_CK(hipStreamSynchronize(head_st.stream));
    }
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
        if (engine->rs_lm) {
            for (const auto &stp : engine->stages) {
                G9_CK(hipSetDevice(stp->dev));
                const float *src = stp->verify_logits.as<float>() + size_t(act.logits_row) * size_t(stp->vocab_loc);
                G9_CK(hipMemcpyAsync(stp->work.p, src, size_t(stp->vocab_loc) * sizeof(float), hipMemcpyDeviceToDevice,
                                     stp->stream));
            }
        } else {
            const auto &head_st = engine->rsplit ? *engine->stages.front() : *engine->stages.back();
            G9_CK(hipSetDevice(head_st.dev));
            const float *src = head_st.verify_logits.as<float>() + size_t(act.logits_row) * size_t(CASCADE_N_VOCAB);
            G9_CK(hipMemcpyAsync(head_st.work.p, src, size_t(CASCADE_N_VOCAB) * sizeof(float), hipMemcpyDeviceToDevice,
                                 head_st.stream));
        }
    }
}

void Cascade::forward(const int32_t *tokens, int batch, bool output, bool all_logits, bool allow_wide) {
    DevRestore dev_guard;
    auto &e = *engine;
    const int S = int(e.stages.size());
    const int pos = int(spec_.history.size());
    const bool use_wide = allow_wide && e.wide;
    const bool fuse_norm = cascade_fuse_norm_env();
    const bool use_graph = (batch == 1) && cascade_graph_env() && (!e.comm || e.comm->graph_safe());
    // Sequence numbers: pipeline split consumes 1 per forward; RSPLIT consumes 52 (1 allreduce per layer).
    const uint32_t base_seq = e.rsplit ? e.comm_seq : (S > 1 ? ++e.comm_seq : 0u);
    if (e.rsplit)
        e.comm_seq += uint32_t(CASCADE_N_LAYER);

    // Graph key variant: 0 = no logits, 1 = single logit row into work, 2 = verify_n(1) into verify_logits + argmax.
    const int variant = !output ? 0 : (all_logits ? 2 : 1);

    auto run_body = [&](int s) {
        auto &st = *e.stages[size_t(s)];
        auto stream = st.stream;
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
        auto norm_q = [&](float *y_opt, float *q_out, const float *in_x, const float *w, int n, int groups, int rows) {
            if (q_out && fuse_norm) {
                if (e.even)
                    norm_pack<true><<<groups * rows, 64, 0, stream>>>(y_opt, reinterpret_cast<Activation *>(q_out),
                                                                      in_x, w, n, groups);
                else
                    norm_pack<false><<<groups * rows, 64, 0, stream>>>(y_opt, reinterpret_cast<Activation *>(q_out),
                                                                       in_x, w, n, groups);
            } else {
                norm<<<groups * rows, 64, 0, stream>>>(y_opt, in_x, w, n, groups);
                if (q_out)
                    quant(y_opt, q_out, n * groups, rows);
            }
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
            e.comm->recv_f32(s - 1, s, stream, x, batch * CASCADE_N_EMBD, use_graph ? 0u : base_seq,
                             use_graph ? st.d_seq.as<int>() : nullptr);
        }

        const int ssm_inner = st.ssm.inner;
        const int ssm_bc = st.ssm.bc_dim;
        const int ssm_conv_ch = st.ssm.conv_ch;
        const int ssm_in_rows = st.ssm.in_rows;
        const int ssm_k_heads = st.ssm.k_heads;
        const size_t ssm_rec = st.ssm.recurrent_floats;

        const int n_q_loc = st.attn.n_q_loc;
        const int q_dim_loc = st.attn.q_dim_loc;
        const int n_kvh_loc = st.attn.n_kvh_loc;
        const int kv_dim_loc = st.attn.kv_dim_loc;
        const int kvh_global = st.attn.kvh_global;

        auto ssm_st = st.state.as<float>();
        auto cache = st.kv.as<__half>();
        int attn_idx = 0;
        for (int li = st.lo; li < st.hi; ++li) {
            auto &l = st.layers[li];
            if (l.in) {
                const bool q_in = !(batch >= 16 && use_wide) && l.in->quant();
                if (q_in && fuse_norm) {
                    norm_q(nullptr, qbuf, x, l.norm, 2688, 1, batch);
                    dense(l.in, a, y, batch, /*ready=*/true);
                } else {
                    norm<<<batch, 64, 0, stream>>>(y, x, l.norm, 2688);
                    dense(l.in, a, y, batch);
                }
                conv<<<ssm_conv_ch / 64, 64, 0, stream>>>(b, ssm_st, a + ssm_inner, l.conv, l.bias, batch, ssm_in_rows,
                                                          ssm_conv_ch);
                scan<<<ssm_inner, 64, 0, stream>>>(c, ssm_st + ssm_conv_ch * 3, a, b, l.a, l.d, l.dt, batch, ssm_inner,
                                                   ssm_bc, ssm_conv_ch, ssm_in_rows);
                const bool q_out = !(batch >= 16 && use_wide) && l.out->quant();
                if (q_out && fuse_norm) {
                    norm_q(nullptr, qbuf, c, l.groupNorm, 512, ssm_k_heads, batch);
                    dense(l.out, z, b, batch, /*ready=*/true);
                } else {
                    norm<<<ssm_k_heads * batch, 64, 0, stream>>>(b, c, l.groupNorm, 512, ssm_k_heads);
                    dense(l.out, z, b, batch);
                }
                ssm_st += ssm_rec;
            } else if (l.q) {
                if (batch >= 16 && use_wide) {
                    norm<<<batch, 64, 0, stream>>>(y, x, l.norm, 2688);
                    const DevMat *m[] = {l.q, l.k, l.v};
                    float *o[] = {a, b, b + batch * kv_dim_loc};
                    st.gemm->run_multi(m, 3, y, 2688, o, batch);
                } else {
                    const bool need_y = !l.q->quant() || !l.k->quant() || !l.v->quant();
                    const bool want_q8 = l.q->quant() || l.k->quant() || l.v->quant();
                    if (want_q8 && fuse_norm) {
                        norm_q(need_y ? y : nullptr, qbuf, x, l.norm, 2688, 1, batch);
                        dense(l.q, a, y, batch, /*ready=*/true);
                    } else {
                        norm<<<batch, 64, 0, stream>>>(y, x, l.norm, 2688);
                        dense(l.q, a, y, batch);
                        if (!l.q->quant() && (l.k->quant() || l.v->quant()))
                            quant(y, qbuf, 2688, batch); // k and v read it
                    }
                    if (batch != 1 || !l.k->quant() || !l.v->quant() ||
                        !mv_q8_pair(*l.k, qbuf, b, *l.v, qbuf, b + kv_dim_loc, stream)) {
                        dense(l.k, b, y, batch, true);
                        dense(l.v, b + kv_dim_loc * batch, y, batch, true);
                    }
                }
                if (e.kv_type == CascadeKvType::F16) {
                    save<<<dim3((2 * kv_dim_loc) / 64, batch), 64, 0, stream>>>(cache, b, batch, base, kv_dim_loc);
                    attention<<<dim3(n_q_loc, batch), 512, 0, stream>>>(c, a, cache, base, q_dim_loc, kv_dim_loc,
                                                                        n_kvh_loc);
                    cache += size_t(capacity) * size_t(2 * kv_dim_loc);
                } else {
                    uint8_t *layer_base = st.kv.as<uint8_t>() + size_t(attn_idx) * st.kv_layer_bytes;
                    uint8_t *kq = layer_base;
                    uint8_t *vq = layer_base + st.kv_q_half_bytes;
                    uint16_t *kf = reinterpret_cast<uint16_t *>(vq + st.kv_q_half_bytes);
                    uint16_t *vf = reinterpret_cast<uint16_t *>(reinterpret_cast<uint8_t *>(kf) +
                                                                cascade_kv_win_half_bytes_n(n_kvh_loc));
                    const int seed = li;
                    const int n_stage = CASCADE_KV_ROTOR_STAGES;
                    for (int t0 = 0; t0 < batch; t0 += CASCADE_KV_SUBBATCH) {
                        const int nb = std::min(CASCADE_KV_SUBBATCH, batch - t0);
                        if (n_kvh_loc == 1) {
                            if (e.kv_type == CascadeKvType::ROTOR4) {
                                save_kv_lowbit<KvQuantType::ROTOR4, 1><<<dim3(nb), 64, 0, stream>>>(
                                    kq, vq, kf, vf, b, batch, t0, base, seed, n_stage, kvh_global);
                                attention_lowbit<KvQuantType::ROTOR4, 1><<<dim3(n_q_loc, nb), 512, 0, stream>>>(
                                    c, a, kq, vq, kf, vf, t0, base, seed, n_stage, q_dim_loc, kvh_global);
                            } else {
                                save_kv_lowbit<KvQuantType::Q8_0, 1><<<dim3(nb), 64, 0, stream>>>(
                                    kq, vq, kf, vf, b, batch, t0, base, seed, n_stage, kvh_global);
                                attention_lowbit<KvQuantType::Q8_0, 1><<<dim3(n_q_loc, nb), 512, 0, stream>>>(
                                    c, a, kq, vq, kf, vf, t0, base, seed, n_stage, q_dim_loc, kvh_global);
                            }
                        } else {
                            if (e.kv_type == CascadeKvType::ROTOR4) {
                                save_kv_lowbit<KvQuantType::ROTOR4, 2><<<dim3(nb), 128, 0, stream>>>(
                                    kq, vq, kf, vf, b, batch, t0, base, seed, n_stage, 0);
                                attention_lowbit<KvQuantType::ROTOR4, 2><<<dim3(n_q_loc, nb), 512, 0, stream>>>(
                                    c, a, kq, vq, kf, vf, t0, base, seed, n_stage, q_dim_loc, 0);
                            } else {
                                save_kv_lowbit<KvQuantType::Q8_0, 2><<<dim3(nb), 128, 0, stream>>>(
                                    kq, vq, kf, vf, b, batch, t0, base, seed, n_stage, 0);
                                attention_lowbit<KvQuantType::Q8_0, 2><<<dim3(n_q_loc, nb), 512, 0, stream>>>(
                                    c, a, kq, vq, kf, vf, t0, base, seed, n_stage, q_dim_loc, 0);
                            }
                        }
                    }
                    ++attn_idx;
                }
                dense(l.out, z, c, batch);
            } else {
                norm_q(y, qbuf, x, l.norm, 2688, 1, batch);
                router<<<dim3(128, batch), 64, 0, stream>>>(a, y, l.router);
                route<<<batch, 64, 0, stream>>>(a, l.correction, ids, scores);
                const int eff = l.expert_ff;
                const int sff = l.shexp_ff;
                if (l.affine) {
                    if (l.up->L.type == GGML_TYPE_Q5_1)
                        affine_dot<<<dim3(eff / 8, 6 * batch), 64, 0, stream>>>(l.up->d, (Activation *)qbuf, b, 2688,
                                                                                eff, ids, true);
                    else {
                        for (int j = 0; j < batch; j++)
                            mv_q8_ids(*l.up, ids + 6 * j, 6, (Activation *)qbuf + 84 * j, 0, b + 6 * j * eff, eff,
                                      stream);
                    }
                    quant(b, tmp, eff, batch * 6, true);
                    if (l.down->L.type == GGML_TYPE_Q5_1)
                        affine_dot<<<dim3(2688 / 8, 6 * batch), 64, 0, stream>>>(l.down->d, (Activation *)tmp, c, eff,
                                                                                 2688, ids, false);
                    else
                        mv_q8_ids(*l.down, ids, batch * 6, tmp, eff / 32, c, 2688, stream);
                } else if (batch == 1) {
                    mv_q8_ids(*l.up, ids, 6, qbuf, 0, b, eff, stream);
                    quant(b, tmp, eff, 6, true);
                    mv_q8_ids(*l.down, ids, 6, tmp, eff / 32, c, 2688, stream);
                } else {
                    int width = std::max(l.upWidth, l.downWidth), n = 0;
                    group<<<1, 128, 0, stream>>>(ids, 6 * batch, width, l.upWidth, l.downWidth, perm, src, iu, idn,
                                                 used);
                    G9_CK(hipMemcpyAsync(&n, used, 4, hipMemcpyDeviceToHost, stream));
                    G9_CK(hipStreamSynchronize(stream));
                    if (n < batch * 6 || n > padded || n % width)
                        throw std::runtime_error("Cascade invalid expert group size");
                    gather<<<n, 256, 0, stream>>>(src, (int *)qbuf, (int *)tmp);
                    mv_q8_items(*l.up, (int *)iu, n / l.upWidth, tmp, 2688 / 32, b, eff, stream);
                    quant(b, tmp, eff, n, true);
                    mv_q8_items(*l.down, (int *)idn, n / l.downWidth, tmp, eff / 32, c, 2688, stream);
                }
                dense(l.sharedUp, a, y, batch, true);
                if (batch >= 16 && use_wide)
                    square<<<(batch * sff + 255) / 256, 256, 0, stream>>>(a, batch * sff);
                else
                    quant(a, qbuf, sff, batch, true);
                dense(l.sharedDown, z, a, batch, true);
            }

            if (e.rsplit) {
                if (l.up)
                    moe_combine<<<dim3(42, batch), 64, 0, stream>>>(z, c, scores,
                                                                    batch > 1 && !l.affine ? perm : nullptr);
                e.comm->allreduce_f32(s, stream, z, batch * CASCADE_N_EMBD,
                                      use_graph ? uint32_t(li + 1) : (base_seq + uint32_t(li + 1)),
                                      use_graph ? st.d_seq.as<int>() : nullptr);
                residual_add<<<dim3(42, batch), 64, 0, stream>>>(x, z);
            } else {
                residual<<<dim3(42, batch), 64, 0, stream>>>(x, z, l.up ? c : nullptr, scores,
                                                             batch > 1 && !l.affine ? perm : nullptr);
            }
        }

        if (!e.rsplit && s < S - 1) {
            e.comm->send_f32(s, s + 1, stream, x, batch * CASCADE_N_EMBD, use_graph ? 0u : base_seq,
                             use_graph ? st.d_seq.as<int>() : nullptr);
        }

        if (st.has_head && output) {
            if (all_logits) {
                const bool q_head = !(batch >= 16 && use_wide) && st.head->quant();
                if (q_head && fuse_norm) {
                    norm_q(nullptr, qbuf, x, st.finalNorm, 2688, 1, batch);
                    dense(st.head, st.verify_logits.as<float>(), y, batch, /*ready=*/true);
                } else {
                    norm<<<batch, 64, 0, stream>>>(y, x, st.finalNorm, 2688);
                    dense(st.head, st.verify_logits.as<float>(), y, batch);
                }
                verify_argmax_partial_kernel<<<batch, 256, 0, stream>>>(
                    st.verify_logits.as<float>(), e.rs_lm ? st.verify_argmax_val.as<float>() : nullptr,
                    st.verify_argmax_buf.as<int32_t>(), st.vocab_loc, st.vocab_off);
            } else {
                const bool q_head = st.head->quant();
                if (q_head && fuse_norm) {
                    norm_q(nullptr, qbuf, x + (batch - 1) * 2688, st.finalNorm, 2688, 1, 1);
                    dense(st.head, logits, y, 1, /*ready=*/true);
                } else {
                    norm<<<1, 64, 0, stream>>>(y, x + (batch - 1) * 2688, st.finalNorm, 2688);
                    dense(st.head, logits, y, 1);
                }
            }
        }
    };

    if (e.rsplit) {
        // Prepare per-rank DStepBuf / input tokens / CommN sequence base.
        for (int r = 0; r < S; ++r) {
            auto &st = *e.stages[size_t(r)];
            G9_CK(hipSetDevice(st.dev));
            st.step.set(st.stream, 0, tokens[0], pos);
            if (batch > 1)
                G9_CK(hipMemcpyAsync(st.input.p, tokens, size_t(batch) * sizeof(int32_t), hipMemcpyHostToDevice,
                                     st.stream));
            if (use_graph)
                CommN::set_seq(st.stream, st.d_seq.as<int>(), base_seq);
        }
        if (use_graph) {
            // Capture any missing graphs across all ranks first so rank 0 does not spin while rank 1 captures.
            if (!DGraphs::checking()) {
                for (int r = 0; r < S; ++r) {
                    auto &st = *e.stages[size_t(r)];
                    const uint64_t gkey = DGraphs::key(1, st.has_head ? variant : 0);
                    if (!st.graph.has(gkey)) {
                        G9_CK(hipSetDevice(st.dev));
                        st.graph.capture(gkey, st.stream, [&] { run_body(r); });
                    }
                }
            }
            for (int r = 0; r < S; ++r) {
                auto &st = *e.stages[size_t(r)];
                const uint64_t gkey = DGraphs::key(1, st.has_head ? variant : 0);
                G9_CK(hipSetDevice(st.dev));
                st.graph.launch(gkey, st.stream, [&] { run_body(r); });
                G9_CK(hipGetLastError());
            }
        } else {
            // Concurrent per-rank threads prevent deadlocks at CommN allreduces, MoE group syncs, and host_sync mode.
            e.rs_pool->run([&](int r) {
                G9_CK(hipSetDevice(e.stages[size_t(r)]->dev));
                run_body(r);
                G9_CK(hipGetLastError());
            });
        }
        return;
    }

    // Single-card or pipeline split (G9_SPLIT): original stage-by-stage execution.
    for (int s = 0; s < S; ++s) {
        auto &st = *e.stages[size_t(s)];
        auto stream = st.stream;
        G9_CK(hipSetDevice(st.dev));

        // DStepBuf is ordered by the stream. This avoids a pageable host
        // copy racing the first kernel in a replayed graph.
        st.step.set(stream, 0, tokens[0], pos);
        if (st.has_embed && batch > 1)
            G9_CK(hipMemcpyAsync(st.input.p, tokens, size_t(batch) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (S > 1 && use_graph)
            CommN::set_seq(stream, st.d_seq.as<int>(), base_seq);

        const int stage_variant = st.has_head ? variant : 0;
        if (use_graph)
            st.graph.launch(DGraphs::key(1, stage_variant), stream, [&] { run_body(s); });
        else
            run_body(s);
        G9_CK(hipGetLastError());
    }
}

} // namespace g9
