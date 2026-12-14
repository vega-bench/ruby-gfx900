// Generic v4 matvec: one lane per row, split-K over the waves of a block, LDS reduce (no float atomics: gfx906 has
// none, they become CAS loops). The per-block arithmetic is ggml-cuda's vec_dot_*_q8_1 (vecdotq.cuh, vendored,
// MIT), so the result is llama.cpp's MMVQ math up to float summation order. Fast per-type kernels (LDS grids,
// v_perm sign decode) replace these for the hot types; this one is the exact-math baseline and the fallback.
#include "common.cuh"
#include "vecdotq.cuh"
#include "mv.h"
#include "device.h"
#include "g9_dot.h"
#include <cstring>
#include <string>
#include <unordered_map>

namespace g9 {

bool DevMat::quant() const {
    return !(L.type == GGML_TYPE_F32 || L.type == GGML_TYPE_F16 || L.type == GGML_TYPE_BF16);
}

template <ggml_type T> struct QT;
#define G9_QT(T, BLK, VD, VDR) template <> struct QT<T> { \
    static constexpr int bs = sizeof(BLK); static constexpr int qk = ggml_cuda_type_traits<T>::qk; \
    static constexpr int qi = ggml_cuda_type_traits<T>::qi; static constexpr int vdr = VDR; \
    static __device__ __forceinline__ float vd(const void * x, const block_q8_1 * y, int iqs) { return VD(x, y, 0, iqs); } };
G9_QT(GGML_TYPE_Q4_0,    block_q4_0,    vec_dot_q4_0_q8_1,    VDR_Q4_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_1,    block_q4_1,    vec_dot_q4_1_q8_1,    VDR_Q4_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_0,    block_q5_0,    vec_dot_q5_0_q8_1,    VDR_Q5_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_1,    block_q5_1,    vec_dot_q5_1_q8_1,    VDR_Q5_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q8_0,    block_q8_0,    vec_dot_q8_0_q8_1,    VDR_Q8_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q1_0,    block_q1_0,    vec_dot_q1_0_q8_1,    VDR_Q1_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_0,    block_q2_0,    vec_dot_q2_0_q8_1,    VDR_Q2_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_MXFP4,   block_mxfp4,   vec_dot_mxfp4_q8_1,   VDR_MXFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_NVFP4,   block_nvfp4,   vec_dot_nvfp4_q8_1,   VDR_NVFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_K,    block_q2_K,    vec_dot_q2_K_q8_1,    VDR_Q2_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q3_K,    block_q3_K,    vec_dot_q3_K_q8_1,    VDR_Q3_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_K,    block_q4_K,    vec_dot_q4_K_q8_1,    VDR_Q4_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_K,    block_q5_K,    vec_dot_q5_K_q8_1,    VDR_Q5_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q6_K,    block_q6_K,    vec_dot_q6_K_q8_1,    VDR_Q6_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XXS, block_iq2_xxs, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XS,  block_iq2_xs,  vec_dot_iq2_xs_q8_1,  VDR_IQ2_XS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_S,   block_iq2_s,   vec_dot_iq2_s_q8_1,   VDR_IQ2_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_XXS, block_iq3_xxs, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_S,   block_iq3_s,   vec_dot_iq3_s_q8_1,   VDR_IQ3_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_S,   block_iq1_s,   vec_dot_iq1_s_q8_1,   VDR_IQ1_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_M,   block_iq1_m,   vec_dot_iq1_m_q8_1,   VDR_IQ1_M_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_NL,  block_iq4_nl,  vec_dot_iq4_nl_q8_1,  VDR_IQ4_NL_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_XS,  block_iq4_xs,  vec_dot_iq4_xs_q8_1,  VDR_IQ4_XS_Q8_1_MMVQ)

static constexpr int g_of(int bs) { return bs % 4 == 0 ? 1 : bs % 2 == 0 ? 2 : 4; }

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define GAS __attribute__((address_space(1)))

// load one superblock's W words for this lane (full superblock: quads then dwords)
template <int W>
static __device__ __forceinline__ void load_sb(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4, R = W % 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = __builtin_nontemporal_load((const GAS u32x4 *) (sb + q * 1024) + lane);
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) wv[4 * Q + r] = __builtin_nontemporal_load((const GAS uint32_t *) (sb + Q * 1024 + r * 256) + lane);
}

template <ggml_type T>
static __device__ __forceinline__ float block_dot(const void * x, const block_q8_1 * y) {
    float s = 0.0f;
#pragma unroll
    for (int kqs = 0; kqs < QT<T>::qi; kqs += QT<T>::vdr) s += QT<T>::vd(x, y, kqs);
    return s;
}

template <ggml_type T, int NT>
static __device__ __forceinline__ void mv_q8_body(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    extern __shared__ float red[];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb_full; j += SG) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int b = 0; b < G; ++b)
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
    if (rem && wg == nsb_full % SG) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int b = 0; b < G - 1; ++b)
            if (b < rem)
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
            if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
        }
    }
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_q8(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    mv_q8_body<T, NT>(Wm, y, ystride, out, ostride, N, nsb_full, rem, W_tail, rg_bytes, pstride);
}

// MoE decode: the selected experts in one launch, blockIdx.z = the slot, its matrix ids[z] (read on the device)
template <ggml_type T>
__global__ void __launch_bounds__(512) k_mv_q8_ids(const uint8_t * __restrict__ W0, size_t mat_bytes, const int * __restrict__ ids,
        const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    mv_q8_body<T, 1>(W0 + (size_t) ids[z] * mat_bytes, y + z * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T> struct FT;
template <> struct FT<GGML_TYPE_F32>  { static constexpr int E = 32; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float(w[i]); } };
template <> struct FT<GGML_TYPE_BF16> { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float((i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu) << 16); } };
template <> struct FT<GGML_TYPE_F16>  { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) {
    __half_raw h; h.x = (uint16_t) (i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu); return __half2float(__half(h)); } };

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_f(const uint8_t * __restrict__ Wm, const float * __restrict__ x, int64_t xstride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    constexpr int W = 32, E = FT<T>::E;
    extern __shared__ float red[];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb_full; j += SG) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float * xt = x + t * xstride + (int64_t) j * E;
#pragma unroll
            for (int i = 0; i < E; ++i) acc[t] = fmaf(FT<T>::get(wv, i), xt[i], acc[t]);
        }
    }
    if (rem && wg == nsb_full % SG) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
        for (int t = 0; t < NT; ++t) {
            const float * xt = x + t * xstride + (int64_t) j * E;
            for (int i = 0; i < rem; ++i) acc[t] = fmaf(FT<T>::get(wv, i), xt[i], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
            if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
        }
    }
}

// ggml-cuda quantize_q8_1 math: d = amax / 127, q = round(x / d), ds = (d, d * sum q)
__global__ void k_quantize_q8_1(const float * __restrict__ x, block_q8_1 * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n % 32 == 0, so whole 32-groups exit together
    const float xi = x[i];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    const int64_t t = i / K, k = i % K;
    block_q8_1 * b = y + t * (K / QK8_1) + k / QK8_1;
    b->qs[k % QK8_1] = q;
    if (k % QK8_1 == 0) b->ds = make_half2(d, d * sum);
}

void quantize_q8_1(const float * x, void * y, int64_t K, int nt, hipStream_t s) {
    const int64_t n = K * nt;
    k_quantize_q8_1<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, (block_q8_1 *) y, K, n);
}

#include "mv_fast.inc"
#include "mv_mmq.inc"
#include "mmq_kq.inc"
#include "mv_row.inc"

static bool g_generic = getenv("G9_GENERIC") != nullptr;
void mv_force_generic(bool on) { g_generic = on; }

// ---- tune table (tune_get / tune_set / tune_load in mv.h): -1 = unset (the built-in rule)
static int g_tune[TUNE_NKEYS][GGML_TYPE_COUNT];
static std::unordered_map<uint64_t, int> g_tune_shape;   // (key, type, N, K) entries
static bool g_tune_init = [] { for (auto & r : g_tune) for (int & v : r) v = -1; return true; }();
static const char * const g_tune_names[TUNE_NKEYS] = {"mv_s", "ids_s", "ks", "mmq_on", "mmq_nc", "mmq_k", "gks"};
static uint64_t tune_shape_key(int k, int t, int64_t N, int64_t K) {
    return (uint64_t) k << 56 | (uint64_t) t << 48 | ((uint64_t) N & 0xFFFFFF) << 24 | ((uint64_t) K & 0xFFFFFF);
}
static bool g_tune_rec = false;
static std::unordered_map<uint64_t, int64_t> g_tune_seen;   // tune_record: lookups by (key, type, N, K)
void tune_record(bool on) { g_tune_rec = on; if (on) g_tune_seen.clear(); }
std::string tune_seen() {
    std::string s;
    char b[256];
    for (auto & e : g_tune_seen) {
        const uint64_t x = e.first;
        snprintf(b, sizeof b, "%s %s/%lldx%lld %lld\n", g_tune_names[x >> 56], ggml_type_name((ggml_type) (x >> 48 & 0xFF)),
                 (long long) (x >> 24 & 0xFFFFFF), (long long) (x & 0xFFFFFF), (long long) e.second);
        s += b;
    }
    return s;
}
int tune_get(TuneKey k, ggml_type t, int64_t N, int64_t K) {
    if (g_tune_rec) ++g_tune_seen[tune_shape_key(k, t, N, K)];
    if (!g_tune_shape.empty() && N > 0) {
        auto it = g_tune_shape.find(tune_shape_key(k, t, N, K));
        if (it != g_tune_shape.end()) return it->second;
    }
    return t >= 0 && t < GGML_TYPE_COUNT ? g_tune[k][t] : -1;
}
bool tune_set(const std::string & key, const std::string & type, int v, std::string * err) {
    int k = -1;
    for (int i = 0; i < TUNE_NKEYS; ++i) if (key == g_tune_names[i]) k = i;
    if (k < 0) { if (err) *err = "unknown tune key " + key; return false; }
    std::string tn = type;
    int64_t N = 0, K = 0;
    const size_t sl = type.find('/');   // TYPE/NxK: one matrix shape
    if (sl != std::string::npos) {
        tn = type.substr(0, sl);
        if (sscanf(type.c_str() + sl + 1, "%lldx%lld", (long long *) &N, (long long *) &K) != 2) { if (err) *err = "bad shape " + type; return false; }
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * nm = ggml_type_name((ggml_type) t);
        if (tn != "*" && (!nm || tn != nm)) continue;
        if (N > 0) { if (v < 0) g_tune_shape.erase(tune_shape_key(k, t, N, K)); else g_tune_shape[tune_shape_key(k, t, N, K)] = v; }
        else g_tune[k][t] = v;
        if (tn != "*") return true;
    }
    if (tn != "*") { if (err) *err = "unknown type " + tn; return false; }
    return true;
}
int tune_load(const std::string & path) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) return -1;
    char line[512];
    int n = 0;
    while (fgets(line, sizeof line, f)) {
        char key[64], type[128];
        int v;
        if (line[0] == '#' || sscanf(line, "%63s %127s %d", key, type, &v) != 3) continue;
        std::string err;
        if (tune_set(key, type, v, &err)) ++n; else fprintf(stderr, "tune %s: %s\n", path.c_str(), err.c_str());
    }
    fclose(f);
    return n;
}
std::string tune_dump() {
    std::string s;
    char b[256];
    for (int k = 0; k < TUNE_NKEYS; ++k)
        for (int t = 0; t < GGML_TYPE_COUNT; ++t)
            if (g_tune[k][t] >= 0) { snprintf(b, sizeof b, "%s %s %d\n", g_tune_names[k], ggml_type_name((ggml_type) t), g_tune[k][t]); s += b; }
    for (auto & e : g_tune_shape) {
        const uint64_t x = e.first;
        snprintf(b, sizeof b, "%s %s/%lldx%lld %d\n", g_tune_names[x >> 56], ggml_type_name((ggml_type) (x >> 48 & 0xFF)),
                 (long long) (x >> 24 & 0xFFFFFF), (long long) (x & 0xFFFFFF), e.second);
        s += b;
    }
    return s;
}

static int waves_for(const V4Layout & L) {
    static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;   // total waves per matvec
    const int64_t want = (target + L.rgf() - 1) / L.rgf();
    int64_t S = std::min<int64_t>(8, std::max<int64_t>(1, want));
    const int tv = tune_get(TUNE_MV_S, L.type, L.Nf(), L.K);
    if (tv > 0) S = std::min(tv, 8);
    S = std::min<int64_t>(S, std::max<int64_t>(1, L.nsb()));
    return (int) S;
}

static bool row_type(ggml_type t) {
    switch (t) {
#define C(T) case T: return RowOk<T>::ok;
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_Q3_K)
        C(GGML_TYPE_IQ3_S) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS)
        C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_Q2_K) C(GGML_TYPE_IQ1_S)
#undef C
        default: return false;
    }
}

bool row_possible(ggml_type t, int64_t K, int64_t n_mat) {
    static const bool iq1 = !getenv("G9_ROW_IQ1") || atoi(getenv("G9_ROW_IQ1")) != 0;
    if (t == GGML_TYPE_IQ1_S && !iq1) return false;
    return row_type(t) && n_mat == 1 && K % 256 == 0 && K <= 32768;   // the fork's rules (no expert ids yet)
}

static bool g_multi = false;   // mv_set_multi
static bool g_mmq_k = false;   // mv_set_mmq_k
void mv_set_mmq_k(bool on) { g_mmq_k = on && !(getenv("G9_MMQ_K") && atoi(getenv("G9_MMQ_K")) == 0); }

V4Layout pick_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) {
    static const char * env0 = getenv("G9_LAYOUT");
    const char * env = env0 ? env0 : g_multi ? "row" : nullptr;   // multi-column use (MTP verify): ROW wherever it applies
    const bool can = row_possible(t, K, n_mat);
    // the fork's speed is the floor: ROW wherever it applies, except the shapes where v4 measured faster
    // (g9-mvtest side by side on the 4 Qwen3.8-27B files, 2026-11-29, baseline/20261129-2137/cmp-all.txt). ffn gate/up
    // (5120 x 17408) stay ROW for IQ4_XS / Q4_K / Q5_K (v4 0-4% ahead alone) so the fused gate+up+SWIGLU kernel runs.
    // q8_0 matrices of <= 64 rows (ssm_alpha / ssm_beta): raw rows for the fused GDN kernel (no matvec takes them)
    if (t == GGML_TYPE_Q8_0 && N <= 64 && n_mat == 1 && !getenv("G9_NO_FUSE")) return row_layout(t, K, N, n_mat);
    bool row = can;
    if (can && N > 1024) {
        const bool down = K >= 2 * N, gu = K == 5120 && N == 17408;   // down: the ffn_down shape (17408 x 5120)
        switch (t) {
            case GGML_TYPE_IQ2_S:  row = N == 12288; break;                             // else v4 x1.1-1.3
            case GGML_TYPE_IQ2_XS: row = N == 5120 || N == 12288; break;                // else v4 x1.1-1.2
            case GGML_TYPE_IQ4_NL: row = false; break;                                  // v4 x1.1-1.3
            case GGML_TYPE_IQ4_XS: row = N == 12288 || K == 6144 || N > 65536 || gu; break;
            case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: row = !(down || N == 6144); break;
            case GGML_TYPE_Q2_K:   row = N <= 65536; break;                             // the tied 248320-row head: v4
            default: break;
        }
    }
    if (env && !strcmp(env, "v4")) row = false;
    if (env && !strcmp(env, "row")) row = can;
    // (ruby, g9-mvtest on every UD-IQ3_XXS shape at 1-4 columns, 2026-12-08, scratch/q27p/mvt) the IQ2 / IQ3 / IQ4_XS
    // ffn_down (K >= 2N) is faster on v4 at every column count (IQ3_S 17408x5120: 473 / 422 / 367 GB/s at 1 / 2 / 3
    // columns vs ROW 415 / 281 / 164; IQ4_XS 586 / 555 / 437 vs 524 / 376 / 218). Multi-column use (MTP verify):
    // IQ4_XS on v4 at every N > 1024 (5120x17408 2 / 3 columns 656 / 591 vs 530 / 363), and the IQ3 / IQ2_XXS
    // 17408-row gate / up (IQ3_XXS 469 / 412 vs 388 / 403). G9_LAYOUT_V4RULE=0: off.
    static const bool v4rule = !getenv("G9_LAYOUT_V4RULE") || atoi(getenv("G9_LAYOUT_V4RULE")) != 0;
    const bool iq = t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_XXS ||
                    t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS;
    if (v4rule && can && iq && N > 1024 && n_mat == 1 && !(env0 && (!strcmp(env0, "row") || !strcmp(env0, "v4")))) {
        if (K >= 2 * N) return v4_layout(t, K, N, n_mat);
        if (g_multi && (t == GGML_TYPE_IQ4_XS || (N == 17408 && (t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ2_XXS))))
            return v4_layout(t, K, N, n_mat);
    }
    // R4 (ruby): lossless 4-bit repack (repack.h) of the IQ3 / IQ2 matrices where it measured faster than both ROW and v4
    // (g9-mvtest on the 4 Qwen files, baseline/r4-20261130-0039 and r4iq2-20261130-0112). Never ffn_down (K >= 2N:
    // x0.75-1.0). IQ3_XXS / IQ3_S: every other shape. IQ2_XXS: not 6144 / 5120 rows (tie / x0.95). IQ2_XS / IQ2_S: not
    // 10240 (tie with v4) or 17408 (v4 x1.04-1.06). G9_R4 = 1 (default) IQ3 only, 2 IQ3 + IQ2, 0 off. IQ2 is off by
    // default: in the model it saves 0.1 ms a token (GSQ IQ2_S rocprof, IQ2 matvecs 9.84 -> 9.74 ms), decode unchanged.
    static const int r4 = getenv("G9_R4") ? atoi(getenv("G9_R4")) : 1;
    if (can && r4 && r4_type(t) && K < 2 * N && !(env && !strcmp(env, "v4"))) {
        bool use = t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
        if (r4 >= 2 && t == GGML_TYPE_IQ2_XXS) use = N <= 1024 || N >= 10240;
        if (r4 >= 2 && (t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S)) use = N <= 1024 || N == 5120 || N == 6144 || N == 12288;
        if (use) return row4_layout(t, K, N, n_mat);
    }
    return row ? row_layout(t, K, N, n_mat) : v4_layout(t, K, N, n_mat);
}

void mv_set_multi(bool on) {
    if (getenv("G9_MULTI") && !atoi(getenv("G9_MULTI"))) on = false;
    g_multi = on;
}

int mv_splits(const DevMat & W) {
    const V4Layout & L = W.L;
    if (L.row) return 1;
    const int tv = tune_get(TUNE_KS, L.type, L.Nf(), L.K);   // callers size the partials from this (<= 16)
    if (tv > 0) return std::min(tv, 16);
    if (L.rgf() >= 30) return 1;                       // enough row groups to fill the card
    const int S = waves_for(L);
    return (int) std::max<int64_t>(1, std::min<int64_t>(16, L.nsb() / S));
}

template <ggml_type T, int NT>
static void launch_q8(const DevMat & Wd, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    if constexpr (Fast<T>::ok) {
        if (!g_generic) {
            static const bool nt_old = getenv("G9_FASTN_OLD") != nullptr;   // A/B: 2..8 columns in the 4-wave kernel
            if (NT == 1 || nt_old)
                k_mv_fast<T, NT><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
                    (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
            else {
                static const int fv = getenv("G9_FASTN_V") ? atoi(getenv("G9_FASTN_V")) : 2;   // mv_fast.inc variants (NT 2..4)
#define G9_FN(V) k_mv_fastn<T, NT, V><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,                     (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps)
                if (NT > 4 || fv == 0) G9_FN(0);
                else if constexpr (NT <= 4) { if (fv == 1) G9_FN(1); else if (fv == 2) G9_FN(2); else if (fv == 3) G9_FN(3); else G9_FN(4); }
#undef G9_FN
            }
            return;
        }
    }
    k_mv_q8<T, NT><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
}

template <ggml_type T, int NT>
static void launch_f(const DevMat & Wd, int64_t m, const float * x, int64_t xs, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    k_mv_f<T, NT><<<(unsigned) L.n_rg, 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), x, xs, out, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, 0);
}

static ggml_type r4_ptype(const V4Layout & L) {   // the kernel type of a ROW matrix (R4: a ruby pseudo type)
    switch (L.r4) { case 1: return G9_R4X; case 2: return G9_R4S; case 3: return G9_R42; case 4: case 5: return G9_R42H; default: return L.type; }
}

int row_kernel_type(const V4Layout & L) { return (int) (L.row ? r4_ptype(L) : L.type); }

template <int NC>
static void dispatch_row(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    bool ran = false;
    switch (r4_ptype(L)) {
#define C(T) case T: ran = row_launch<T, NC>(W.mat(m), (const block_q8_1 *) y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s); break;
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_Q3_K)
        C(GGML_TYPE_IQ3_S) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS)
        C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_Q2_K) C(G9_R4X) C(G9_R4S) C(G9_R42) C(G9_R42H) C(GGML_TYPE_IQ1_S)
#undef C
        default: break;
    }
    if (!ran) throw std::runtime_error(std::string("mv_q8: ROW layout has no kernel for ") + ggml_type_name(L.type));
}

bool mv_q8_glu_ok(const DevMat & up, const DevMat & gate) {
    static const bool off = getenv("G9_NO_GLU") != nullptr;
    const V4Layout & L = up.L;
    if (off || !L.row || !gate.L.row || gate.L.type != L.type || gate.L.r4 != L.r4 || gate.L.K != L.K || gate.L.N != L.N) return false;
    if ((L.K / 32 + 255) / 256 > 8) return false;   // row_launch1: cpt * 1 <= 8
    switch (r4_ptype(L)) {
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_NL: case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS: case GGML_TYPE_Q2_K: case G9_R4X: case G9_R4S: case G9_R42: case G9_R42H: case GGML_TYPE_IQ1_S: return true;
        default: return false;
    }
}

bool mv_q8_glu(const DevMat & up, const DevMat & gate, const void * y, float * out, hipStream_t s) {
    static const bool off = getenv("G9_NO_GLU") != nullptr;
    const V4Layout & L = up.L;
    if (off || !L.row || !gate.L.row || gate.L.type != L.type || gate.L.r4 != L.r4 || gate.L.K != L.K || gate.L.N != L.N) return false;
    switch (r4_ptype(L)) {
#define C(T) case T: return row_launch_glu<T>(up.mat(0), gate.mat(0), (const block_q8_1 *) y, out, (int) L.K, (int) L.N, L.row_bytes, s);
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_Q3_K)
        C(GGML_TYPE_IQ3_S) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS)
        C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_Q2_K) C(G9_R4X) C(G9_R4S) C(G9_R42) C(G9_R42H) C(GGML_TYPE_IQ1_S)
#undef C
        default: return false;
    }
}

template <int NT>
static void dispatch_q8(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s) {
    switch (W.L.type) {
#define C(T) case T: launch_q8<T, NT>(W, m, y, ys, out, os, ks, ps, s); break;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: throw std::runtime_error(std::string("mv_q8: no kernel for ") + ggml_type_name(W.L.type));
    }
}

// Column counts the v4 path may launch at once, as a bit mask (bit c = c columns). The per-type fast kernels take
// 1/2/3/4/8. The generic k_mv_q8 (K-quants and the other types without a fast kernel) spills at high column counts:
// Q4_K / Q5_K at 3 columns spill ~470 B a lane and run 13-14x the one-column time (2 + 1 launches: ~2.8x). A count is
// allowed when its scratch is at most G9_V4_SPILL bytes (default 256) over the one-column kernel's; the rest split.
template <ggml_type T, int NT> static int q8_scratch() {
    static const int r = [] { hipFuncAttributes a{};
        return hipFuncGetAttributes(&a, (const void *) k_mv_q8<T, NT>) == hipSuccess ? (int) a.localSizeBytes : 0; }();
    return r;
}
template <ggml_type T> static int q8_nt_mask() {
    if constexpr (Fast<T>::ok) { if (!g_generic) return 0x11E; }
    static const int m = [] {
        static const int lim = getenv("G9_V4_SPILL") ? atoi(getenv("G9_V4_SPILL")) : 256;
        const int s1 = q8_scratch<T, 1>();
        const int sc[4] = {q8_scratch<T, 2>(), q8_scratch<T, 3>(), q8_scratch<T, 4>(), q8_scratch<T, 8>()}, nc[4] = {2, 3, 4, 8};
        int r = 2;
        for (int i = 0; i < 4; ++i) if (lim < 0 || sc[i] <= s1 + lim) r |= 1 << nc[i];
        if (getenv("G9_V4_SPILL_LOG")) fprintf(stderr, "v4 columns: type %s scratch 1/2/3/4/8 = %d/%d/%d/%d/%d -> mask 0x%x\n",
            ggml_type_name(T), s1, sc[0], sc[1], sc[2], sc[3], r);
        return r;
    }();
    return m;
}
static int q8_nt_mask(ggml_type t) {
    switch (t) {
#define C(T) case T: return q8_nt_mask<T>();
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return 0x11E;
    }
}

template <int NT>
static void dispatch_f(const DevMat & W, int64_t m, const float * x, int64_t xs, float * out, int64_t os, hipStream_t s) {
    switch (W.L.type) {
        case GGML_TYPE_F32:  launch_f<GGML_TYPE_F32, NT>(W, m, x, xs, out, os, s); break;
        case GGML_TYPE_F16:  launch_f<GGML_TYPE_F16, NT>(W, m, x, xs, out, os, s); break;
        case GGML_TYPE_BF16: launch_f<GGML_TYPE_BF16, NT>(W, m, x, xs, out, os, s); break;
        default: throw std::runtime_error(std::string("mv_f32: not a float type: ") + ggml_type_name(W.L.type));
    }
}

// 5 and 6 columns in one launch (Qwen4's dense Q8_0 and its Q6_K lm head: MTP verify past depth 3, 5 / 6 batched columns);
// 4 + 1 and 4 + 2 cost a second pass over the weights. G9_MV_NC6=0: split as before.
template <int NT>
static bool mv_wide(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps) {
    static const bool on = !getenv("G9_MV_NC6") || atoi(getenv("G9_MV_NC6")) != 0;
    const V4Layout & L = W.L;
    if (!on || g_generic) return false;
    if (L.row) return L.type == GGML_TYPE_Q6_K && !L.r4 && (L.K / 32 + 255) / 256 == 1 &&
                      row_launch<GGML_TYPE_Q6_K, NT>(W.mat(m), y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s);
    if (L.type != GGML_TYPE_Q8_0) return false;
    launch_q8<GGML_TYPE_Q8_0, NT>(W, m, y, ys, out, os, ks, ps, s);
    return true;
}

#include "mv_wide.inc"

void mv_q8(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    const block_q8_1 * yb = (const block_q8_1 *) y;
    if (nt == 5 && mv_wide<5>(W, m, yb, ys, out, os, s, ks, ps)) return;
    if (nt == 6 && mv_wide<6>(W, m, yb, ys, out, os, s, ks, ps)) return;
    if (nt >= 2 && nt <= 8 && mv_q4kn(W, m, yb, ys, out, os, nt, s, ks, ps)) return;
    if (nt >= 5 && nt <= 8 && mv_wide_n(W, m, yb, ys, out, os, nt, s, ks, ps)) return;
    if (W.L.row) {   // ks is always 1 here (mv_splits)
        const int cmax = (W.L.K / 32 + 255) / 256 <= 2 ? 4 : 2;   // row_launch1: chunks a thread x columns <= 8
        while (nt > 0) {
            const int c = nt >= cmax ? cmax : nt;
            if (c == 4) dispatch_row<4>(W, m, yb, ys, out, os, s);
            else if (c == 3) dispatch_row<3>(W, m, yb, ys, out, os, s);
            else if (c == 2) dispatch_row<2>(W, m, yb, ys, out, os, s);
            else dispatch_row<1>(W, m, yb, ys, out, os, s);
            yb += c * ys; out += c * os; nt -= c;
        }
        return;
    }
    static const bool v4one = getenv("G9_V4_NT1") != nullptr;   // ruby test: v4 matrices one column a launch
    const int mask = q8_nt_mask(W.L.type);
    while (nt > 0) {
        int c = v4one ? 1 : nt >= 8 ? 8 : nt >= 4 ? 4 : nt == 3 ? 3 : nt >= 2 ? 2 : 1;
        c = mv_v4_max(W.L.type, c);
        while (c > 1 && !(mask >> c & 1)) c = c == 8 ? 4 : c - 1;
        if (c == 8) dispatch_q8<8>(W, m, yb, ys, out, os, ks, ps, s);
        else if (c == 4) dispatch_q8<4>(W, m, yb, ys, out, os, ks, ps, s);
        else if (c == 3) dispatch_q8<3>(W, m, yb, ys, out, os, ks, ps, s);
        else if (c == 2) dispatch_q8<2>(W, m, yb, ys, out, os, ks, ps, s);
        else dispatch_q8<1>(W, m, yb, ys, out, os, ks, ps, s);
        yb += c * ys; out += c * os; nt -= c;
    }
}

void mv_f32(const DevMat & W, int64_t m, const float * x, int64_t xs, float * out, int64_t os, int nt, hipStream_t s) {
    while (nt > 0) {
        const int c = nt >= 4 ? 4 : nt >= 2 ? 2 : 1;
        if (c == 4) dispatch_f<4>(W, m, x, xs, out, os, s);
        else if (c == 2) dispatch_f<2>(W, m, x, xs, out, os, s);
        else dispatch_f<1>(W, m, x, xs, out, os, s);
        x += c * xs; out += c * os; nt -= c;
    }
}

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_ids(const uint8_t * __restrict__ W0, size_t mat_bytes,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    mv_fast_body<T, 1, 0>(W0 + (size_t) ids[z] * mat_bytes, y + z * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

// two expert matrices of one type and layout (MoE gate and up) in one launch: blockIdx.z < nz the first, else the second
template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_ids2(const uint8_t * __restrict__ Wa,
        const uint8_t * __restrict__ Wb, size_t mat_bytes, const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, int64_t yz,
        float * __restrict__ oa, float * __restrict__ ob, int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    mv_fast_body<T, 1, 0>((b ? Wb : Wa) + (size_t) ids[z] * mat_bytes, y + z * yz, 0, (b ? ob : oa) + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}
template <ggml_type T>
__global__ void __launch_bounds__(512) k_mv_q8_ids2(const uint8_t * __restrict__ Wa, const uint8_t * __restrict__ Wb, size_t mat_bytes,
        const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ oa, float * __restrict__ ob,
        int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    mv_q8_body<T, 1>((b ? Wb : Wa) + (size_t) ids[z] * mat_bytes, y + z * yz, 0, (b ? ob : oa) + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_pair(const uint8_t * __restrict__ W0,
        const uint8_t * __restrict__ W1, const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1, float * __restrict__ o0,
        float * __restrict__ o1, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = blockIdx.z != 0;
    mv_fast_body<T, 1, 0>(b ? W1 : W0, b ? y1 : y0, 0, b ? o1 : o0, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

struct QuadArgs { const uint8_t * W[4]; const block_q8_1 * y[4]; float * o[4]; int N[4]; int nrg[4]; F32Jobs f; int64_t ys[4]; };
// z >= 4: the fp32 jobs, RB = blockDim / 256 rows a block; each row's 256 threads sum as k_mv_f32_multi (thread t:
// k = t, t + 256, .. in 9-stride batches, one FMA chain; then the wave sums, then the 4 waves in order)
__device__ __forceinline__ void quad_f32(const F32Jobs & f, int z) {
    __shared__ float sh[8];
    const int RB = blockDim.x >> 8, h = threadIdx.x >> 8, t = threadIdx.x & 255, nr = f.n0[f.nj], nc = f.nt > 1 ? f.nt : 1;
    const int r0 = ((z - 4) * (int) gridDim.x + (int) blockIdx.x) * RB;
    if (r0 >= nr * nc) return;   // the whole block
    const int ra = r0 + h, col = ra / nr, rg = ra - col * nr;   // nt columns: rows nr apart a column
    const bool ok = ra < nr * nc;
    int i = 0;
    float s = 0.0f;
    if (ok) {
        while (i + 1 < f.nj && rg >= f.n0[i + 1]) ++i;
        const float * __restrict__ w = f.W[i] + (int64_t) (rg - f.n0[i]) * f.K, * __restrict__ x = f.x[i] + (int64_t) col * f.K;
        const int n = f.K;
        for (int k0 = t; k0 < n; k0 += 9 * 256) {
            float va[9], vb[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) { const int k = k0 + u * 256; va[u] = k < n ? w[k] : 0.0f; vb[u] = k < n ? x[k] : 0.0f; }
#pragma unroll
            for (int u = 0; u < 9; ++u) if (k0 + u * 256 < n) s = fmaf(va[u], vb[u], s);   // mv.hip is built without contraction: the FMA of inkling.hip's strided_dot by hand
        }
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = s;
    __syncthreads();
    if (t == 0 && ok) {
        float a = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) a += sh[4 * h + j];
        f.y[i][(int64_t) col * (f.n0[i + 1] - f.n0[i]) + rg - f.n0[i]] = a;
    }
}
template <ggml_type T, int NT = 1>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_quad(QuadArgs a, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    if (z >= 4) { quad_f32(a.f, z); return; }
    if ((int) blockIdx.x >= a.nrg[z]) return;   // the whole block: past this matrix's row groups
    mv_fast_body<T, NT, 0>(a.W[z], a.y[z], NT > 1 ? a.ys[z] : 0, a.o[z], NT > 1 ? a.N[z] : 0, a.N[z], nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T>
static bool launch_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f, int nt) {
    if constexpr (Fast<T>::ok) {
        if (nt < 1 || nt > 8) return false;
        QuadArgs a{};
        int mx = 0;
        const int S = waves_for(W[0]->L);
        if (f && (64 * S) % 256 != 0) return false;
        for (int i = 0; i < 4; ++i) {
            if (waves_for(W[i]->L) != S) return false;
            a.W[i] = W[i]->mat(0); a.y[i] = (const block_q8_1 *) y[i]; a.o[i] = o[i]; a.N[i] = (int) W[i]->L.N; a.nrg[i] = (int) W[i]->L.n_rg;
            a.ys[i] = W[i]->L.K / 32;
            mx = std::max(mx, a.nrg[i]);
        }
        const V4Layout & L = W[0]->L;
        int zf = 0;
        if (f) {   // the fp32 rows in extra z slices of mx blocks, RB rows a block
            a.f = *f;
            a.f.nt = nt;
            const int RB = 64 * S / 256, nfb = (f->n0[f->nj] * nt + RB - 1) / RB;
            zf = (nfb + mx - 1) / mx;
        }
        const dim3 g((unsigned) mx, 1, 4 + zf);
        const size_t sm = (size_t) nt * S * 64 * sizeof(float);
        const int nsb = (int) L.nsb_full;
        switch (nt) {
            case 1: k_mv_fast_quad<T, 1><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 2: k_mv_fast_quad<T, 2><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 3: k_mv_fast_quad<T, 3><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 4: k_mv_fast_quad<T, 4><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 5: k_mv_fast_quad<T, 5><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 6: k_mv_fast_quad<T, 6><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 7: k_mv_fast_quad<T, 7><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            default: k_mv_fast_quad<T, 8><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        }
        return true;
    }
    return false;
}

template <ggml_type T>
static bool launch_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s) {
    if constexpr (Fast<T>::ok) {
        const V4Layout & L = A.L;
        const int S = waves_for(L);
        k_mv_fast_pair<T><<<dim3((unsigned) L.n_rg, 1, 2), 64 * S, S * 64 * sizeof(float), s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya,
            (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
        return true;
    }
    return false;
}

bool mv_q8_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s) {
    static const bool off = getenv("G9_PAIR") && atoi(getenv("G9_PAIR")) == 0;
    if (off || g_generic || !A.quant() || !B.quant() || A.L.row || B.L.row) return false;
    const V4Layout & a = A.L, & b = B.L;
    if (a.type != b.type || a.K != b.K || a.N != b.N || a.n_rg != b.n_rg || a.nsb_full != b.nsb_full || a.rem != b.rem ||
        a.W_tail != b.W_tail || a.rg_bytes != b.rg_bytes) return false;
    switch (a.type) {
#define C(T) case T: return launch_pair<T>(A, ya, oa, B, yb, ob, s);
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

bool mv_q8_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f, int nt) {
    static const bool off = getenv("G9_PAIR") && atoi(getenv("G9_PAIR")) == 0;
    if (off || g_generic) return false;
    const V4Layout & a = W[0]->L;
    for (int i = 0; i < 4; ++i) {
        if (!W[i]->quant() || W[i]->L.row) return false;
        const V4Layout & b = W[i]->L;
        if (a.type != b.type || a.K != b.K || a.nsb_full != b.nsb_full || a.rem != b.rem || a.W_tail != b.W_tail || a.rg_bytes != b.rg_bytes)
            return false;
    }
    switch (a.type) {
#define C(T) case T: return launch_quad<T>(W, y, o, s, f, nt);
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

// MoE prefill: items (expert, first row) of NT rows each, blockIdx.z = the item
template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FASTN_WPE))) k_mv_fastn_items(const uint8_t * __restrict__ W0,
        size_t mat_bytes, const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N,
        int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int2 it = items[blockIdx.z];
    mv_fast_body<T, NT, 0>(W0 + (size_t) it.x * mat_bytes, y + (int64_t) it.y * ys, ys, out + (int64_t) it.y * os, os, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_q8_items(const uint8_t * __restrict__ W0, size_t mat_bytes, const int2 * __restrict__ items,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int2 it = items[blockIdx.z];
    mv_q8_body<T, NT>(W0 + (size_t) it.x * mat_bytes, y + (int64_t) it.y * ys, ys, out + (int64_t) it.y * os, os, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T> static int items_nt() {
    if constexpr (Fast<T>::ok) { if (!g_generic) return 8; }
    const int m = q8_nt_mask<T>();
    return m >> 8 & 1 ? 8 : m >> 4 & 1 ? 4 : m >> 2 & 1 ? 2 : 1;
}

template <ggml_type T>
static void launch_items(const DevMat & W, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = waves_for(L), nt = items_nt<T>();
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) n);
#define G9_IA W.d, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes
    if constexpr (Fast<T>::ok) {
        if (!g_generic) { k_mv_fastn_items<T, 8><<<grid, 64 * S, 8 * S * 64 * sizeof(float), s>>>(G9_IA); return; }
    }
    if (nt == 8) k_mv_q8_items<T, 8><<<grid, 64 * S, 8 * S * 64 * sizeof(float), s>>>(G9_IA);
    else if (nt == 4) k_mv_q8_items<T, 4><<<grid, 64 * S, 4 * S * 64 * sizeof(float), s>>>(G9_IA);
    else if (nt == 2) k_mv_q8_items<T, 2><<<grid, 64 * S, 2 * S * 64 * sizeof(float), s>>>(G9_IA);
    else k_mv_q8_items<T, 1><<<grid, 64 * S, 1 * S * 64 * sizeof(float), s>>>(G9_IA);
#undef G9_IA
}

#define G9_ITEM_TYPES(C) C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) \
    C(GGML_TYPE_Q2_0) C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) \
    C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S) \
    C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)

int mv_q8_items_nt(const DevMat & W) {
    if (W.L.row || !W.quant()) return 0;
    switch (W.L.type) {
#define C(T) case T: return items_nt<T>();
        G9_ITEM_TYPES(C)
#undef C
        default: return 0;
    }
}

bool mv_q8_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    if (W.L.row || !W.quant() || n < 1) return false;
    const int2 * it = (const int2 *) items;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (W.L.type) {
#define C(T) case T: launch_items<T>(W, it, n, yb, ys, out, os, s); return true;
        G9_ITEM_TYPES(C)
#undef C
        default: return false;
    }
}
#undef G9_ITEM_TYPES

int mv_mmq_cols(const DevMat & W) {
    static const int env = getenv("G9_MMQ_NC") ? atoi(getenv("G9_MMQ_NC")) : 16;   // measured: 16 > 8 > 32 > 64 (Inkling UD prefill)
    const V4Layout & L = W.L;
    // a partial superblock: only k_mmqk_items' one-block tail of a two-block K-quant (Q6_K rows of 256: G9_RS_FFN_COL's expert down)
    const bool tail1 = L.rem == 1 && L.type == GGML_TYPE_Q6_K && g_mmq_k;
    if (L.row || !W.quant() || (L.rem != 0 && !tail1) || g_generic) return 0;
    static const bool iq4 = !getenv("G9_MMQ_IQ4") || atoi(getenv("G9_MMQ_IQ4")) != 0;   // 0: IQ4_XS experts on the items matvec
    static const bool iq3 = !getenv("G9_MMQ_IQ3") || atoi(getenv("G9_MMQ_IQ3")) != 0;   // 0: IQ3_XXS / IQ3_S experts on the items matvec
    const bool kq = L.type == GGML_TYPE_Q4_K || L.type == GGML_TYPE_Q5_K || L.type == GGML_TYPE_Q6_K || (iq4 && L.type == GGML_TYPE_IQ4_XS) ||
                    (iq3 && (L.type == GGML_TYPE_IQ3_XXS || L.type == GGML_TYPE_IQ3_S));
    if (L.type != GGML_TYPE_NVFP4 && L.type != GGML_TYPE_Q8_0 && !(kq && g_mmq_k)) return 0;
    if (tune_get(TUNE_MMQ_ON, L.type, L.N, L.K) == 0) return 0;
    const int tv = tune_get(TUNE_MMQ_NC, L.type, L.N, L.K);
    if (tv == 8 || tv == 16 || tv == 32 || tv == 64) return tv;
    return env == 8 || env == 32 || env == 64 ? env : 16;
}

template <ggml_type T>
static void launch_mmqk(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    static const int kq_env = getenv("G9_MMQ_KQ") ? atoi(getenv("G9_MMQ_KQ")) : 0;
    const int tk = tune_get(TUNE_MMQ_K, L.type, L.N, L.K);
    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K || T == GGML_TYPE_Q6_K)   // k_mmq_kq: K-quants only
    if ((tk >= 0 ? tk : kq_env) == 1 && L.rem == 0) {   // k_mmq_kq: 128-row tiles, 256 threads (no partial superblock)
        for (int i0 = 0; i0 < n; i0 += 65535) {
            const dim3 grid((unsigned) (L.n_rg + 1) / 2, (unsigned) std::min(65535, n - i0)), blk(64, KQ_NW);
#define G9_KA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.n_rg, (int) L.nsb_full, L.rg_bytes
            if (nc == 8) k_mmq_kq<T, 8><<<grid, blk, 0, s>>>(G9_KA);
            else if (nc == 16) k_mmq_kq<T, 16><<<grid, blk, 0, s>>>(G9_KA);
            else if (nc == 64) k_mmq_kq<T, 64><<<grid, blk, 0, s>>>(G9_KA);
            else k_mmq_kq<T, 32><<<grid, blk, 0, s>>>(G9_KA);
#undef G9_KA
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += 65535) {   // grid y <= 65535
        const dim3 grid((unsigned) L.n_rg, (unsigned) std::min(65535, n - i0));
#define G9_MA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes, L.rem
        // G9_MMQK_TB (K-quants, NC 8 / 16): the activation words of TB tokens loaded behind one wait (default 4; 1: one
        // a token). Qwen4 35B pp ABBA vs 1: 512 +4.4 %, 1024 +3.5 %, 4K +2.8 %, 16K +1.2 %, 32K +1.6 %; bit-identical
        static const int tb = getenv("G9_MMQK_TB") ? atoi(getenv("G9_MMQK_TB")) : 4;
        constexpr bool kq3 = T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K || T == GGML_TYPE_Q6_K;
        if (kq3 && tb == 2 && nc == 8) k_mmqk_items<T, 8, kq3 ? 2 : 1><<<grid, 64, 0, s>>>(G9_MA);
        else if (kq3 && tb == 4 && nc == 8) k_mmqk_items<T, 8, kq3 ? 4 : 1><<<grid, 64, 0, s>>>(G9_MA);
        else if (kq3 && tb == 2 && nc == 16) k_mmqk_items<T, 16, kq3 ? 2 : 1><<<grid, 64, 0, s>>>(G9_MA);
        else if (kq3 && tb == 4 && nc == 16) k_mmqk_items<T, 16, kq3 ? 4 : 1><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 8) k_mmqk_items<T, 8><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 16) k_mmqk_items<T, 16><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 64) k_mmqk_items<T, 64><<<grid, 64, 0, s>>>(G9_MA);
        else k_mmqk_items<T, 32><<<grid, 64, 0, s>>>(G9_MA);
#undef G9_MA
    }
}

template <ggml_type T>
static void launch_mmq(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    for (int i0 = 0; i0 < n; i0 += 65535) {   // grid y <= 65535
        const dim3 grid((unsigned) L.n_rg, (unsigned) std::min(65535, n - i0));
#define G9_MA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes
        if (nc == 8) k_mmq_items<T, 8><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 16) k_mmq_items<T, 16><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 64) k_mmq_items<T, 64><<<grid, 64, 0, s>>>(G9_MA);
        else k_mmq_items<T, 32><<<grid, 64, 0, s>>>(G9_MA);
#undef G9_MA
    }
}

bool mv_mmq_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const int nc = mv_mmq_cols(W);
    if (!nc || n < 1) return false;
    const int2 * it = (const int2 *) items;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (W.L.type) {
        case GGML_TYPE_NVFP4: launch_mmq<GGML_TYPE_NVFP4>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q8_0:  launch_mmq<GGML_TYPE_Q8_0>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q4_K:  launch_mmqk<GGML_TYPE_Q4_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q5_K:  launch_mmqk<GGML_TYPE_Q5_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q6_K:  launch_mmqk<GGML_TYPE_Q6_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ4_XS: launch_mmqk<GGML_TYPE_IQ4_XS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ3_XXS: launch_mmqk<GGML_TYPE_IQ3_XXS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ3_S: launch_mmqk<GGML_TYPE_IQ3_S>(W, nc, it, n, yb, ys, out, os, s); return true;
        default: return false;
    }
}

static int ids_waves(const V4Layout & L);

bool mv_q8_ids2(const DevMat & A, const DevMat & B, const int * ids, int nz, const void * y, int64_t yz, float * oa, float * ob, int64_t oz,
                hipStream_t s) {
    const V4Layout & L = A.L;
    static const bool off = getenv("G9_IDS2") && atoi(getenv("G9_IDS2")) == 0;
    if (off || L.row || B.L.row || !A.quant() || nz < 1 || A.L.type != B.L.type || A.L.N != B.L.N || A.L.K != B.L.K ||
        A.L.mat_bytes != B.L.mat_bytes || A.L.rg_bytes != B.L.rg_bytes || A.L.n_rg != B.L.n_rg) return false;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) (2 * nz));
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (L.type) {
#define C(T) case T:         if constexpr (Fast<T>::ok) { if (!g_generic) { k_mv_fast_ids2<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(A.d, B.d, L.mat_bytes, ids, nz,             yb, yz, oa, ob, oz, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes); return true; } }         k_mv_q8_ids2<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(A.d, B.d, L.mat_bytes, ids, nz, yb, yz, oa, ob, oz, (int) L.N, (int) L.nsb_full,             L.rem, L.W_tail, L.rg_bytes); return true;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

static int ids_waves(const V4Layout & L) {
    // exploration: waves a block (1..8) for the grouped kernels; G9_IDS_SL / G9_IDS_SS only for >= 9 / < 9 superblocks a row
    static const int ids_s = getenv("G9_IDS_S") ? atoi(getenv("G9_IDS_S")) : 0;
    static const int ids_sl = getenv("G9_IDS_SL") ? atoi(getenv("G9_IDS_SL")) : ids_s, ids_ss = getenv("G9_IDS_SS") ? atoi(getenv("G9_IDS_SS")) : ids_s;
    static const bool ids_rule = !getenv("G9_IDS_RULE") || atoi(getenv("G9_IDS_RULE")) != 0;
    int want = L.nsb() >= 9 ? ids_sl : ids_ss;
    // measured (Inkling GSQ, IQ1_S..IQ3_S gate_up, 4.5 superblocks a row): 3 waves a block 76.9 -> 78.2 tok/s against
    // the G9_WAVES rule (5); 2 and 4 slower. Changes the sums. G9_IDS_RULE=0: the G9_WAVES rule.
    if (want <= 0 && ids_rule && L.nsb() < 9) want = 3;
    const int tv = tune_get(TUNE_IDS_S, L.type, L.N, L.K);
    if (tv > 0) want = tv;
    return want > 0 ? (int) std::min<int64_t>(std::min(want, 8), std::max<int64_t>(1, L.nsb())) : waves_for(L);
}

bool mv_q8_ids(const DevMat & W, const int * ids, int nz, const void * y, int64_t yz, float * out, int64_t oz, hipStream_t s) {
    const V4Layout & L = W.L;
    if (L.row || !W.quant() || nz < 1) return false;
    const int S = ids_waves(L);
    static const bool ids_log = getenv("G9_IDS_LOG") != nullptr;
    if (ids_log) fprintf(stderr, "ids %s N %lld nsb %lld rem %d n_rg %lld S %d\n", ggml_type_name(L.type), (long long) L.N, (long long) L.nsb_full, L.rem, (long long) L.n_rg, S);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) nz);
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (L.type) {
#define C(T) case T: \
        if constexpr (Fast<T>::ok) { if (!g_generic) { k_mv_fast_ids<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(W.d, L.mat_bytes, ids, yb, yz, out, oz, \
            (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes); return true; } } \
        k_mv_q8_ids<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(W.d, L.mat_bytes, ids, yb, yz, out, oz, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, \
            L.rg_bytes); return true;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

} // namespace g9
