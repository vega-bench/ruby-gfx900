// Matvec dispatch (mv.h): layouts, the tune table, which kernel family runs a matrix, and the two small kernels that are
// not per quant type (q8_1 quantisation, fp32 / fp16 / bf16 matvecs). The quant kernels are in the mv_*.hip units
// (mv_common.cuh has the map).
#include "mv_common.cuh"
#ifdef G9_GFX900
#include "mv_iq_lds.h"
#endif
#include <mutex>
#include <stdexcept>
#include <vector>
#include <unordered_map>

namespace g9 {

bool DevMat::quant() const {
    return !(L.type == GGML_TYPE_F32 || L.type == GGML_TYPE_F16 || L.type == GGML_TYPE_BF16);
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
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? g9_nt_load((const GAS uint32_t *) (sb + w * 256) + lane) : 0u;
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

// ggml-cuda quantize_q8_1 math over a 32-lane half-wave (DPP + ds_swizzle, bit-identical to __shfl_xor):
// d = amax / 127, q = round(v / d), ds = (d, d * sum q). Caller keeps whole 64-lane waves active; `in` guards stores.
static __device__ __forceinline__ void q8_1_write32(bool in, float v, block_q8_1 * b, int k32) {
    const float amax = g9_max32(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    const int sum = g9_sum32((int) q);
    if (in) {
        b->qs[k32] = q;
        if (k32 == 0) b->ds = make_half2(d, d * sum);
    }
}

// ggml-cuda quantize_q8_1 math: d = amax / 127, q = round(x / d), ds = (d, d * sum q)
__global__ void __launch_bounds__(256) k_quantize_q8_1(const float * __restrict__ x, block_q8_1 * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const bool in = i < n;   // n % 32 == 0, so whole 32-groups are in or out together
    const float xi = in ? x[i] : 0.0f;
    const int64_t t = in ? i / K : 0, k = in ? i % K : 0;
    q8_1_write32(in, xi, y + t * (K / QK8_1) + k / QK8_1, (int) (k % QK8_1));
}

// Fused RMSNorm + q8_1 quantization (one 256-thread block per token row, g9_sum64 + g9_lsync + DPP 32-lane quant):
// y = x * rsqrt(mean(x^2) + eps) * w (w optional), optionally written to y_opt (safe in-place), quantized to q8_out.
__global__ void __launch_bounds__(256) k_rmsnorm_q8_1(const float * __restrict__ x, const float * __restrict__ w, float eps,
                                                      float * y_opt, block_q8_1 * __restrict__ q8_out, int64_t K) {
    __shared__ float sh[4];
    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x;
    const float * xr = x + row * K;
    float * yr = y_opt ? y_opt + row * K : nullptr;
    block_q8_1 * yq = q8_out + row * (K / QK8_1);
    float s = 0.0f;
    for (int64_t i = tid; i < K; i += 256) {
        const float v = xr[i];
        s += v * v;
    }
    s = g9_block_sum256(s, sh);
    const float scale = rsqrtf(s / (float) K + eps);
    for (int64_t base = 0; base < K; base += 256) {
        const int64_t i = base + tid;
        const bool in = i < K;
        const float yi = in ? (w ? scale * xr[i] * w[i] : scale * xr[i]) : 0.0f;
        if (in && yr) yr[i] = yi;
        q8_1_write32(in, yi, yq + (i >> 5), (int) (i & 31));
    }
}

// Fused SiLU(gate) * up + q8_1 quantization (DPP 32-lane quant, zero integer division):
// v = (gate / (1 + exp(-gate))) * up, quantized to q8_out.
__global__ void __launch_bounds__(256) k_silu_mul_q8_1(const float * __restrict__ gate, const float * __restrict__ up,
                                                       block_q8_1 * __restrict__ q8_out, int64_t K) {
    const int64_t row = (int64_t) blockIdx.x;
    const int64_t k = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    const bool in = k < K;
    const int64_t idx = row * K + k;
    float v = 0.0f;
    if (in) {
        const float g = gate[idx];
        v = (g / (1.0f + expf(-g))) * up[idx];
    }
    q8_1_write32(in, v, q8_out + row * (K / QK8_1) + (k >> 5), (int) (k & 31));
}

static std::vector<const void *> & mv_units() { static std::vector<const void *> v; return v; }
void mv_unit_add(const void * kernel) { mv_units().push_back(kernel); }
void mv_units_load() {   // on the current card, once. No error here (g9-info may have no card): a launch reports it
    static std::once_flag once[64];
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess) return;
    std::call_once(once[d & 63], [] {
        for (const void * k : mv_units()) { hipFuncAttributes a{}; (void) hipFuncGetAttributes(&a, k); }
    });
}

void quantize_q8_1(const float * x, void * y, int64_t K, int nt, hipStream_t s) {
    if (K <= 0 || nt <= 0) return;
    mv_units_load();
    const int64_t n = K * nt;
    k_quantize_q8_1<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, (block_q8_1 *) y, K, n);
}

void rmsnorm_q8_1(const float * x, const float * w, float eps, float * y_opt, void * q8_out, int64_t K, int nt, hipStream_t st) {
    if (K <= 0 || nt <= 0) return;
    mv_units_load();
    k_rmsnorm_q8_1<<<(unsigned) nt, 256, 0, st>>>(x, w, eps, y_opt, (block_q8_1 *) q8_out, K);
}

void silu_mul_q8_1(const float * gate, const float * up, void * q8_out, int64_t K, int nt, hipStream_t st) {
    if (K <= 0 || nt <= 0) return;
    mv_units_load();
    const unsigned gy = (unsigned) ((K + 255) / 256);
    k_silu_mul_q8_1<<<dim3((unsigned) nt, gy), 256, 0, st>>>(gate, up, (block_q8_1 *) q8_out, K);
}

bool g_generic = getenv("G9_GENERIC") != nullptr;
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

int waves_for(const V4Layout & L) {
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
    mv_units_load();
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
    if constexpr (fast_type(T)) { if (!g_generic) { mvk_fast<T, NT>(Wd, m, y, ys, out, os, ks, ps, s); return; } }
    mvk_gen<T, NT>(Wd, m, y, ys, out, os, ks, ps, s);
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
#define C(T) case T: ran = mvk_row<T, NC>(W.mat(m), (const block_q8_1 *) y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s); break;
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
    mv_units_load();
    static const bool off = getenv("G9_NO_GLU") != nullptr;
    const V4Layout & L = up.L;
    if (off || !L.row || !gate.L.row || gate.L.type != L.type || gate.L.r4 != L.r4 || gate.L.K != L.K || gate.L.N != L.N) return false;
    switch (r4_ptype(L)) {
#define C(T) case T: return mvk_row_glu<T>(up.mat(0), gate.mat(0), (const block_q8_1 *) y, out, (int) L.K, (int) L.N, L.row_bytes, s);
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
template <ggml_type T> static int q8_nt_mask() {
    if constexpr (fast_type(T)) { if (!g_generic) return 0x11E; }
    static const int m = [] {
        static const int lim = getenv("G9_V4_SPILL") ? atoi(getenv("G9_V4_SPILL")) : 256;
        const int s1 = mvk_gen_scratch<T, 1>();
        const int sc[4] = {mvk_gen_scratch<T, 2>(), mvk_gen_scratch<T, 3>(), mvk_gen_scratch<T, 4>(), mvk_gen_scratch<T, 8>()}, nc[4] = {2, 3, 4, 8};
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
                      mvk_row<GGML_TYPE_Q6_K, NT>(W.mat(m), y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s);
    if (L.type != GGML_TYPE_Q8_0) return false;
    launch_q8<GGML_TYPE_Q8_0, NT>(W, m, y, ys, out, os, ks, ps, s);
    return true;
}

#include "mv_wide.inc"

void mv_q8(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    mv_units_load();
#ifdef G9_GFX900
    if (mv_iq_lds_enabled()) {
        if (W.L.type == GGML_TYPE_IQ3_XXS && mv_iq3_xxs_lds(W, m, y, ys, out, os, nt, s, ks, ps)) return;
        if (W.L.type == GGML_TYPE_IQ2_S   && mv_iq2_s_lds(W, m, y, ys, out, os, nt, s, ks, ps))   return;
    }
#endif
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
    mv_units_load();
    while (nt > 0) {
        const int c = nt >= 4 ? 4 : nt >= 2 ? 2 : 1;
        if (c == 4) dispatch_f<4>(W, m, x, xs, out, os, s);
        else if (c == 2) dispatch_f<2>(W, m, x, xs, out, os, s);
        else dispatch_f<1>(W, m, x, xs, out, os, s);
        x += c * xs; out += c * os; nt -= c;
    }
}

bool mv_q8_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s) {
    mv_units_load();
    static const bool off = getenv("G9_PAIR") && atoi(getenv("G9_PAIR")) == 0;
    if (off || g_generic || !A.quant() || !B.quant() || A.L.row || B.L.row) return false;
    const V4Layout & a = A.L, & b = B.L;
    if (a.type != b.type || a.K != b.K || a.N != b.N || a.n_rg != b.n_rg || a.nsb_full != b.nsb_full || a.rem != b.rem ||
        a.W_tail != b.W_tail || a.rg_bytes != b.rg_bytes) return false;
    switch (a.type) {
#define C(T) case T: if constexpr (fast_type(T)) { mvk_fast_pair<T>(A, ya, oa, B, yb, ob, s); return true; } return false;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

bool mv_q8_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f, int nt) {
    mv_units_load();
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
#define C(T) case T: if constexpr (fast_type(T)) return mvk_fast_quad<T>(W, y, o, s, f, nt); return false;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

template <ggml_type T> static int items_nt() {
    if constexpr (fast_type(T)) { if (!g_generic) return 8; }
    const int m = q8_nt_mask<T>();
    return m >> 8 & 1 ? 8 : m >> 4 & 1 ? 4 : m >> 2 & 1 ? 2 : 1;
}

template <ggml_type T>
static void launch_items(const DevMat & W, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    if constexpr (fast_type(T)) { if (!g_generic) { mvk_fast_items<T>(W, it, n, y, ys, out, os, s); return; } }
    mvk_gen_items<T>(W, items_nt<T>(), it, n, y, ys, out, os, s);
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
    mv_units_load();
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
template <ggml_type T>
static bool launch_items_w(const DevMat & W, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int w) {
    if constexpr (Fast<T>::ok) {
        if (g_generic) return false;
        const V4Layout & L = W.L;
        const int S = waves_for(L);
        const dim3 grid((unsigned) L.n_rg, 1, (unsigned) n);
#define G9_IA W.d, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes
        if (w == 1) mvk_fastn_items<T, 1>(grid, 64 * S, 1 * S * 64 * sizeof(float), s, G9_IA);
        else if (w == 2) mvk_fastn_items<T, 2>(grid, 64 * S, 2 * S * 64 * sizeof(float), s, G9_IA);
        else if (w == 4) mvk_fastn_items<T, 4>(grid, 64 * S, 4 * S * 64 * sizeof(float), s, G9_IA);
        else return false;
#undef G9_IA
        return true;
    }
    {
        const V4Layout & L = W.L;
        const int S = waves_for(L);
        const dim3 grid((unsigned) L.n_rg, 1, (unsigned) n);
#define G9_IA W.d, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes
        if (w == 1) mvk_q8_items<T, 1>(grid, 64 * S, 1 * S * 64 * sizeof(float), s, G9_IA);
        else if (w == 2) mvk_q8_items<T, 2>(grid, 64 * S, 2 * S * 64 * sizeof(float), s, G9_IA);
        else if (w == 4) mvk_q8_items<T, 4>(grid, 64 * S, 4 * S * 64 * sizeof(float), s, G9_IA);
        else return false;
#undef G9_IA
        return true;
    }
}

bool mv_q8_items_w_ok(const DevMat & W) {
    if (W.L.row || !W.quant()) return false;
    switch (W.L.type) {
#define C(T) case T: return true;
        G9_ITEM_TYPES(C)
#undef C
        default: return false;
    }
}

bool mv_q8_items_w(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s, int w) {
    mv_units_load();
    if (W.L.row || !W.quant() || n < 1) return false;
    switch (W.L.type) {
#define C(T) case T: return launch_items_w<T>(W, (const int2 *) items, n, (const block_q8_1 *) y, ys, out, os, s, w);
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

bool mv_mmq_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    mv_units_load();
    const int nc = mv_mmq_cols(W);
    if (!nc || n < 1) return false;
    const int2 * it = (const int2 *) items;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    if (W.L.r11) {
        switch (W.L.type) {
            case GGML_TYPE_Q4_K: mvk_mmqk<GGML_TYPE_Q4_K, true>(W, nc, it, n, yb, ys, out, os, s); return true;
            case GGML_TYPE_Q5_K: mvk_mmqk<GGML_TYPE_Q5_K, true>(W, nc, it, n, yb, ys, out, os, s); return true;
            case GGML_TYPE_Q6_K: mvk_mmqk<GGML_TYPE_Q6_K, true>(W, nc, it, n, yb, ys, out, os, s); return true;
            default: return false;
        }
    }
    switch (W.L.type) {
        case GGML_TYPE_NVFP4: mvk_mmq<GGML_TYPE_NVFP4>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q8_0:  mvk_mmq<GGML_TYPE_Q8_0>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q4_K:  mvk_mmqk<GGML_TYPE_Q4_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q5_K:  mvk_mmqk<GGML_TYPE_Q5_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q6_K:  mvk_mmqk<GGML_TYPE_Q6_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ4_XS: mvk_mmqk<GGML_TYPE_IQ4_XS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ3_XXS: mvk_mmqk<GGML_TYPE_IQ3_XXS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ3_S: mvk_mmqk<GGML_TYPE_IQ3_S>(W, nc, it, n, yb, ys, out, os, s); return true;
        default: return false;
    }
}

int ids_waves(const V4Layout & L) {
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

bool mv_q8_ids2(const DevMat & A, const DevMat & B, const int * ids, int nz, const void * y, int64_t yz, float * oa, float * ob, int64_t oz,
                hipStream_t s) {
    mv_units_load();
    const V4Layout & L = A.L;
    static const bool off = getenv("G9_IDS2") && atoi(getenv("G9_IDS2")) == 0;
    if (off || L.row || B.L.row || !A.quant() || nz < 1 || A.L.type != B.L.type || A.L.N != B.L.N || A.L.K != B.L.K ||
        A.L.mat_bytes != B.L.mat_bytes || A.L.rg_bytes != B.L.rg_bytes || A.L.n_rg != B.L.n_rg) return false;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (L.type) {
#define C(T) case T: \
        if constexpr (fast_type(T)) { if (!g_generic) { mvk_fast_ids2<T>(A, B, ids, nz, yb, yz, oa, ob, oz, s); return true; } } \
        mvk_gen_ids2<T>(A, B, ids, nz, yb, yz, oa, ob, oz, s); return true;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

bool mv_q8_gate8(const DevMat & W, const int * ids, int rows, const void * y, float * out, hipStream_t s) {
    mv_units_load();
    const V4Layout & L = W.L;
    if (L.row || g_generic || rows < 2 || rows > 4) return false;
    if (L.type == GGML_TYPE_NVFP4) mvk_fast_gate8<GGML_TYPE_NVFP4>(W, ids, rows, (const block_q8_1 *) y, out, s);
    else if (L.type == GGML_TYPE_Q8_0) mvk_fast_gate8<GGML_TYPE_Q8_0>(W, ids, rows, (const block_q8_1 *) y, out, s);
    else return false;
    return true;
}

bool mv_q8_ids(const DevMat & W, const int * ids, int nz, const void * y, int64_t yz, float * out, int64_t oz, hipStream_t s) {
    mv_units_load();
    const V4Layout & L = W.L;
    if (L.row || !W.quant() || nz < 1) return false;
    static const bool ids_log = getenv("G9_IDS_LOG") != nullptr;
    if (ids_log) fprintf(stderr, "ids %s N %lld nsb %lld rem %d n_rg %lld S %d\n", ggml_type_name(L.type), (long long) L.N, (long long) L.nsb_full, L.rem, (long long) L.n_rg, ids_waves(L));
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (L.type) {
#define C(T) case T: \
        if constexpr (fast_type(T)) { if (!g_generic) { mvk_fast_ids<T>(W, ids, nz, yb, yz, out, oz, s); return true; } } \
        mvk_gen_ids<T>(W, ids, nz, yb, yz, out, oz, s); return true;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

} // namespace g9
