// Muse Glimmer 1.5 vision encoder on the CPU (see glimmer_vision.h for the pipeline and its reference).
// Self-contained: no ggml, no mtmd. Build: -O3 -march=native -fopenmp (AVX-512 kernels when the target has
// AVX-512F, portable loops otherwise).
#include "glimmer_vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace g9 {

namespace {

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

// ---------------------------------------------------------------- bf16

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// round to nearest even, NaN kept quiet (ggml_compute_fp32_to_bf16)
inline float round_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) {
        u = (u | 0x00400000) & 0xffff0000u;
    } else {
        u = (u + (0x7fff + ((u >> 16) & 1))) & 0xffff0000u;
    }
    std::memcpy(&f, &u, 4);
    return f;
}

// fp32 -> fp16 -> fp32, round to nearest even (ggml_compute_fp32_to_fp16, the FP16 library's bit trick;
// _cvtss_sh(x, 0) gives the same)
inline float bits_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline uint16_t fp32_to_fp16(float f) {
    float base = (std::fabs(f) * bits_f32(0x77800000u)) * bits_f32(0x08800000u);   // * 2^112 * 2^-110
    const uint32_t w = f32_bits(f), shl1_w = w + w, sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    base = bits_f32((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = f32_bits(base);
    const uint32_t nonsign = ((bits >> 13) & 0x00007C00u) + (bits & 0x00000FFFu);
    return (uint16_t) ((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}
inline float fp16_to_fp32(uint16_t h) {
    const uint32_t w = (uint32_t) h << 16, sign = w & 0x80000000u, two_w = w + w;
    const float normalized = bits_f32((two_w >> 4) + (0xE0u << 23)) * bits_f32(0x07800000u);   // * 2^-112
    const float denormalized = bits_f32((two_w >> 17) | (126u << 23)) - 0.5f;
    const uint32_t result = sign | (two_w < (1u << 27) ? f32_bits(denormalized) : f32_bits(normalized));
    return bits_f32(result);
}
inline float round_f16(float f) { return fp16_to_fp32(fp32_to_fp16(f)); }

int n_threads_for(int opt) {
#ifdef _OPENMP
    return opt > 0 ? opt : omp_get_max_threads();
#else
    (void) opt;
    return 1;
#endif
}

// ---------------------------------------------------------------- GGUF (read-only, mmap)

enum : uint32_t { GT_U8 = 0, GT_I8, GT_U16, GT_I16, GT_U32, GT_I32, GT_F32, GT_BOOL, GT_STR, GT_ARR, GT_U64, GT_I64, GT_F64 };
enum : uint32_t { TT_F32 = 0, TT_F16 = 1, TT_BF16 = 30 };

struct GTensor {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = 0;
    uint64_t offset = 0;
    const void * data = nullptr;
    size_t nbytes = 0;
};

struct GValue {
    uint32_t type = 0;
    uint64_t u = 0;          // integer / bool types
    double f = 0;            // float types
    std::string s;
    std::vector<double> arr_f;   // numeric arrays
    std::vector<std::string> arr_s;
};

class GgufFile {
public:
    explicit GgufFile(const std::string & path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("glimmer_vision: cannot open " + path);
        struct stat st {};
        if (fstat(fd_, &st) != 0) { ::close(fd_); throw std::runtime_error("glimmer_vision: cannot stat " + path); }
        size_ = (size_t) st.st_size;
        base_ = (const uint8_t *) mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (base_ == MAP_FAILED) { base_ = nullptr; ::close(fd_); throw std::runtime_error("glimmer_vision: cannot mmap " + path); }
        try { parse(); } catch (...) { unmap(); throw; }
    }
    ~GgufFile() { unmap(); }
    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    const GValue * kv(const std::string & k) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? nullptr : &it->second;
    }
    const std::vector<GTensor> & tensors() const { return tensors_; }
    size_t data_bytes() const { return size_ - data_off_; }

private:
    void unmap() {
        if (base_) munmap((void *) base_, size_);
        base_ = nullptr;
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    void need(size_t n) const {
        if (pos_ + n > size_) throw std::runtime_error("glimmer_vision: truncated GGUF " + path_);
    }
    template <typename T> T rd() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string rd_str() {
        const uint64_t n = rd<uint64_t>();
        need(n);
        std::string s((const char *) base_ + pos_, n);
        pos_ += n;
        return s;
    }
    void rd_scalar(uint32_t t, GValue & v) {
        switch (t) {
            case GT_U8:   v.u = rd<uint8_t>(); v.f = (double) v.u; break;
            case GT_I8:   v.u = (uint64_t) (int64_t) rd<int8_t>(); v.f = (double) (int64_t) v.u; break;
            case GT_U16:  v.u = rd<uint16_t>(); v.f = (double) v.u; break;
            case GT_I16:  v.u = (uint64_t) (int64_t) rd<int16_t>(); v.f = (double) (int64_t) v.u; break;
            case GT_U32:  v.u = rd<uint32_t>(); v.f = (double) v.u; break;
            case GT_I32:  v.u = (uint64_t) (int64_t) rd<int32_t>(); v.f = (double) (int64_t) v.u; break;
            case GT_F32:  v.f = rd<float>(); v.u = (uint64_t) v.f; break;
            case GT_BOOL: v.u = rd<uint8_t>() ? 1 : 0; v.f = (double) v.u; break;
            case GT_U64:  v.u = rd<uint64_t>(); v.f = (double) v.u; break;
            case GT_I64:  v.u = (uint64_t) rd<int64_t>(); v.f = (double) (int64_t) v.u; break;
            case GT_F64:  v.f = rd<double>(); v.u = (uint64_t) v.f; break;
            case GT_STR:  v.s = rd_str(); break;
            default: throw std::runtime_error("glimmer_vision: bad GGUF value type " + std::to_string(t));
        }
    }
    void parse() {
        need(4);
        if (std::memcmp(base_, "GGUF", 4) != 0) throw std::runtime_error("glimmer_vision: not a GGUF file: " + path_);
        pos_ = 4;
        const uint32_t version = rd<uint32_t>();
        if (version < 2 || version > 3) throw std::runtime_error("glimmer_vision: unsupported GGUF version " + std::to_string(version));
        const uint64_t n_tensors = rd<uint64_t>();
        const uint64_t n_kv = rd<uint64_t>();
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = rd_str();
            GValue v;
            v.type = rd<uint32_t>();
            if (v.type == GT_ARR) {
                const uint32_t at = rd<uint32_t>();
                const uint64_t n = rd<uint64_t>();
                for (uint64_t j = 0; j < n; ++j) {
                    GValue e;
                    rd_scalar(at, e);
                    if (at == GT_STR) v.arr_s.push_back(std::move(e.s)); else v.arr_f.push_back(e.f);
                }
            } else {
                rd_scalar(v.type, v);
            }
            kv_.emplace(std::move(key), std::move(v));
        }
        uint64_t alignment = 32;
        if (const GValue * a = kv("general.alignment")) alignment = a->u;
        if (alignment == 0 || (alignment & (alignment - 1))) throw std::runtime_error("glimmer_vision: bad general.alignment");
        tensors_.resize(n_tensors);
        for (auto & t : tensors_) {
            t.name = rd_str();
            const uint32_t nd = rd<uint32_t>();
            if (nd > 4) throw std::runtime_error("glimmer_vision: tensor " + t.name + " has " + std::to_string(nd) + " dims");
            for (uint32_t d = 0; d < nd; ++d) t.ne.push_back((int64_t) rd<uint64_t>());
            t.type = rd<uint32_t>();
            t.offset = rd<uint64_t>();
        }
        data_off_ = (pos_ + alignment - 1) / alignment * alignment;
        for (auto & t : tensors_) {
            int64_t n = 1;
            for (int64_t d : t.ne) n *= d;
            size_t es;
            switch (t.type) {
                case TT_F32: es = 4; break;
                case TT_F16: case TT_BF16: es = 2; break;
                default: throw std::runtime_error("glimmer_vision: tensor " + t.name + " has unsupported type " + std::to_string(t.type));
            }
            t.nbytes = (size_t) n * es;
            if (data_off_ + t.offset + t.nbytes > size_) throw std::runtime_error("glimmer_vision: tensor " + t.name + " runs past the end of the file");
            t.data = base_ + data_off_ + t.offset;
        }
    }

    std::string path_;
    int fd_ = -1;
    const uint8_t * base_ = nullptr;
    size_t size_ = 0, pos_ = 0, data_off_ = 0;
    std::unordered_map<std::string, GValue> kv_;
    std::vector<GTensor> tensors_;
};

// ---------------------------------------------------------------- weights

struct Mat {                  // a [N][K] matrix (ggml ne = {K, N}): row n holds the K weights of output n
    const void * data = nullptr;
    bool bf16 = true;         // else F32
    int K = 0, N = 0;
};

struct Layer {
    Mat q, k, v, o, up, down;
    const float * bq = nullptr, * bk = nullptr, * bv = nullptr, * bo = nullptr, * bup = nullptr, * bdown = nullptr;
    const float * ln1_w = nullptr, * ln1_b = nullptr, * ln2_w = nullptr, * ln2_b = nullptr;
};

// ---------------------------------------------------------------- GEMM: Y[T][N] = X[T][K] . W[N][K]^T (+ bias)

#if defined(__AVX512F__)
inline __m512 load16(const float * p) { return _mm512_loadu_ps(p); }
inline __m512 load16(const uint16_t * p) {
    const __m256i r = _mm256_loadu_si256((const __m256i *) p);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(r), 16));
}
#endif
inline float load1(const float * p) { return *p; }
inline float load1(const uint16_t * p) { return bf16_to_f32(*p); }

// Y[t][n] += sum_{k in [k0,k1)} X[t][k] W[n][k], for MT rows of X, MN rows of W
template <int MT, int MN, typename WT>
inline void micro(const float * X, int ldx, const WT * W, int ldw, float * Y, int ldy, int k0, int k1) {
    int k = k0;
#if defined(__AVX512F__)
    __m512 acc[MT][MN];
    for (int i = 0; i < MT; ++i)
        for (int j = 0; j < MN; ++j) acc[i][j] = _mm512_setzero_ps();
    for (; k + 16 <= k1; k += 16) {
        __m512 w[MN];
        for (int j = 0; j < MN; ++j) w[j] = load16(W + (size_t) j * ldw + k);
        for (int i = 0; i < MT; ++i) {
            const __m512 x = _mm512_loadu_ps(X + (size_t) i * ldx + k);
            for (int j = 0; j < MN; ++j) acc[i][j] = _mm512_fmadd_ps(x, w[j], acc[i][j]);
        }
    }
    float s[MT][MN];
    for (int i = 0; i < MT; ++i)
        for (int j = 0; j < MN; ++j) s[i][j] = _mm512_reduce_add_ps(acc[i][j]);
#else
    float s[MT][MN] = {};
#endif
    for (; k < k1; ++k)
        for (int i = 0; i < MT; ++i)
            for (int j = 0; j < MN; ++j) s[i][j] += X[(size_t) i * ldx + k] * load1(W + (size_t) j * ldw + k);
    for (int i = 0; i < MT; ++i)
        for (int j = 0; j < MN; ++j) Y[(size_t) i * ldy + j] += s[i][j];
}

template <int MT, typename WT>
inline void micro_n(int mn, const float * X, int ldx, const WT * W, int ldw, float * Y, int ldy, int k0, int k1) {
    switch (mn) {
        case 4: micro<MT, 4>(X, ldx, W, ldw, Y, ldy, k0, k1); break;
        case 3: micro<MT, 3>(X, ldx, W, ldw, Y, ldy, k0, k1); break;
        case 2: micro<MT, 2>(X, ldx, W, ldw, Y, ldy, k0, k1); break;
        default: micro<MT, 1>(X, ldx, W, ldw, Y, ldy, k0, k1); break;
    }
}

template <typename WT>
void gemm_t(const float * X, int T, int K, const WT * W, int N, const float * bias, float * Y, int nth) {
    (void) nth;   // OpenMP thread count; unused without -fopenmp
    constexpr int TB = 64, NB = 64, KC = 512;
    const int ntb = (T + TB - 1) / TB, nnb = (N + NB - 1) / NB;
    const int ntask = ntb * nnb;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
    for (int task = 0; task < ntask; ++task) {
        const int nb = task % nnb, tb = task / nnb;
        const int t0 = tb * TB, t1 = std::min(T, t0 + TB);
        const int n0 = nb * NB, n1 = std::min(N, n0 + NB);
        for (int t = t0; t < t1; ++t)
            for (int n = n0; n < n1; ++n) Y[(size_t) t * N + n] = bias ? bias[n] : 0.0f;
        for (int k0 = 0; k0 < K; k0 += KC) {
            const int k1 = std::min(K, k0 + KC);
            for (int n = n0; n < n1; n += 4) {
                const int mn = std::min(4, n1 - n);
                const WT * w = W + (size_t) n * K;
                int t = t0;
                for (; t + 4 <= t1; t += 4) micro_n<4>(mn, X + (size_t) t * K, K, w, K, Y + (size_t) t * N + n, N, k0, k1);
                for (; t < t1; ++t) micro_n<1>(mn, X + (size_t) t * K, K, w, K, Y + (size_t) t * N + n, N, k0, k1);
            }
        }
    }
}

// bf16 weights: the FP32 input is first rounded to bf16 (ggml-cpu converts src1 to the BF16 vec_dot_type)
void gemm(const float * X, int T, const Mat & W, const float * bias, float * Y, int nth, bool round_x, std::vector<float> & xr) {
    const float * x = X;
    if (W.bf16 && round_x) {
        xr.resize((size_t) T * W.K);
        const size_t n = (size_t) T * W.K;
#pragma omp parallel for num_threads(nth)
        for (size_t i = 0; i < n; ++i) xr[i] = round_bf16(X[i]);
        x = xr.data();
    }
    if (W.bf16) gemm_t(x, T, W.K, (const uint16_t *) W.data, W.N, bias, Y, nth);
    else        gemm_t(x, T, W.K, (const float *) W.data, W.N, bias, Y, nth);
}

// ---------------------------------------------------------------- elementwise

void layer_norm(const float * x, float * y, int T, int D, const float * w, const float * b, float eps, int nth) {
    (void) nth;   // OpenMP thread count; unused without -fopenmp
#pragma omp parallel for num_threads(nth)
    for (int t = 0; t < T; ++t) {
        const float * xi = x + (size_t) t * D;
        float * yi = y + (size_t) t * D;
        double sum = 0;
        for (int i = 0; i < D; ++i) sum += xi[i];
        const float mean = (float) (sum / D);
        double sum2 = 0;
        for (int i = 0; i < D; ++i) { const float v = xi[i] - mean; sum2 += (double) v * v; }
        const float scale = 1.0f / std::sqrt((float) (sum2 / D) + eps);
        for (int i = 0; i < D; ++i) yi[i] = (xi[i] - mean) * scale * w[i] + b[i];
    }
}

void gelu_erf(float * x, size_t n, int nth) {
    (void) nth;   // OpenMP thread count; unused without -fopenmp
    const float r = 0.70710678118654752440f;
#pragma omp parallel for num_threads(nth)
    for (size_t i = 0; i < n; ++i) x[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * r));
}

// 2D RoPE as mtmd's build_rope_2d (ggml_rope_ext mode 0, i.e. adjacent pairs): dims [0, hd/2) rotate by the
// width position, dims [hd/2, hd) by the height position, each with theta_i = pos * base^(-2i/(hd/2)).
// cos/sin per position, ggml's iterative float theta (ggml_rope_cache_init): [pmax + 1][hd / 4][2]
std::vector<float> rope_table(int hd, const std::vector<int32_t> & pos_w, const std::vector<int32_t> & pos_h, float base) {
    const int half = hd / 2, npair = half / 2;
    const float theta_scale = std::pow(base, -2.0f / (float) half);
    int pmax = 0;
    for (size_t t = 0; t < pos_w.size(); ++t) pmax = std::max({pmax, pos_w[t], pos_h[t]});
    std::vector<float> cs((size_t) (pmax + 1) * npair * 2);
    for (int p = 0; p <= pmax; ++p) {
        float theta = (float) p;
        for (int i = 0; i < npair; ++i) {
            cs[((size_t) p * npair + i) * 2 + 0] = std::cos(theta);
            cs[((size_t) p * npair + i) * 2 + 1] = std::sin(theta);
            theta *= theta_scale;
        }
    }
    return cs;
}
void rope_2d(float * x, int T, int n_head, int hd, const std::vector<int32_t> & pos_w, const std::vector<int32_t> & pos_h,
             float base, int nth) {
    (void) nth;   // OpenMP thread count; unused without -fopenmp
    const int half = hd / 2, npair = half / 2;
    const std::vector<float> cs = rope_table(hd, pos_w, pos_h, base);
    const int D = n_head * hd;
#pragma omp parallel for num_threads(nth)
    for (int t = 0; t < T; ++t) {
        const float * cw = cs.data() + (size_t) pos_w[t] * npair * 2;
        const float * ch = cs.data() + (size_t) pos_h[t] * npair * 2;
        for (int h = 0; h < n_head; ++h) {
            float * r = x + (size_t) t * D + (size_t) h * hd;
            for (int part = 0; part < 2; ++part) {
                const float * c = part ? ch : cw;
                float * v = r + part * half;
                for (int i = 0; i < npair; ++i) {
                    const float x0 = v[2 * i], x1 = v[2 * i + 1];
                    const float co = c[2 * i], si = c[2 * i + 1];
                    v[2 * i]     = x0 * co - x1 * si;
                    v[2 * i + 1] = x0 * si + x1 * co;
                }
            }
        }
    }
}

#if defined(__AVX512F__)
// exp for softmax: Cephes range reduction + degree-6 polynomial, scaled by 2^n with vscalefps (~1 ulp)
inline __m512 exp512(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.37f));
    const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.693359375f), x);
    x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(-2.12194440e-4f), x);
    __m512 y = _mm512_set1_ps(1.9875691500e-4f);
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.3981999507e-3f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(8.3334519073e-3f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(4.1665795894e-2f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.6666665459e-1f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(5.0000001201e-1f));
    y = _mm512_fmadd_ps(y, _mm512_mul_ps(x, x), _mm512_add_ps(x, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(y, fx);
}
#endif

// Softmax attention within each segment [off, off+len) of the (window-permuted) token order; FP32 throughout.
// Q, K, V, O: [T][n_head*hd]. Same result as mtmd's masked full attention (the -inf block-diagonal mask).
void attention(const float * Q, const float * K, const float * V, float * O, int n_head, int hd,
               const std::vector<std::pair<int, int>> & segs, float scale, int nth) {
    (void) nth;   // OpenMP thread count; unused without -fopenmp
    const int D = n_head * hd;
    constexpr int QB = 4;
    for (const auto & sg : segs) {
        const int off = sg.first, S = sg.second;
        const int Sp = (S + 31) / 32 * 32;
        // K transposed per head: kt[h][d][j], zero padded to Sp keys
        std::vector<float> kt((size_t) n_head * hd * Sp, 0.0f);
#pragma omp parallel for num_threads(nth)
        for (int h = 0; h < n_head; ++h)
            for (int j = 0; j < S; ++j) {
                const float * kr = K + (size_t) (off + j) * D + (size_t) h * hd;
                float * dst = kt.data() + (size_t) h * hd * Sp + j;
                for (int d = 0; d < hd; ++d) dst[(size_t) d * Sp] = kr[d];
            }
        const int nqb = (S + QB - 1) / QB;
#pragma omp parallel num_threads(nth)
        {
            std::vector<float> sc((size_t) QB * Sp);
            std::vector<float> acc((size_t) QB * hd);
#pragma omp for schedule(dynamic, 4)
            for (int task = 0; task < n_head * nqb; ++task) {
                const int h = task / nqb, qb = task % nqb;
                const int q0 = qb * QB, nq = std::min(QB, S - q0);
                const float * kth = kt.data() + (size_t) h * hd * Sp;
                float qs[QB][128];   // hd <= 128
                for (int i = 0; i < QB; ++i)
                    for (int d = 0; d < hd; ++d)
                        qs[i][d] = i < nq ? Q[(size_t) (off + q0 + i) * D + (size_t) h * hd + d] * scale : 0.0f;
                // scores
#if defined(__AVX512F__)
                for (int j = 0; j < Sp; j += 32) {
                    __m512 a[QB][2];
                    for (int i = 0; i < QB; ++i) a[i][0] = a[i][1] = _mm512_setzero_ps();
                    for (int d = 0; d < hd; ++d) {
                        const __m512 k0 = _mm512_loadu_ps(kth + (size_t) d * Sp + j);
                        const __m512 k1 = _mm512_loadu_ps(kth + (size_t) d * Sp + j + 16);
                        for (int i = 0; i < QB; ++i) {
                            const __m512 qv = _mm512_set1_ps(qs[i][d]);
                            a[i][0] = _mm512_fmadd_ps(qv, k0, a[i][0]);
                            a[i][1] = _mm512_fmadd_ps(qv, k1, a[i][1]);
                        }
                    }
                    for (int i = 0; i < QB; ++i) {
                        _mm512_storeu_ps(sc.data() + (size_t) i * Sp + j, a[i][0]);
                        _mm512_storeu_ps(sc.data() + (size_t) i * Sp + j + 16, a[i][1]);
                    }
                }
#else
                for (int i = 0; i < QB; ++i) {
                    float * s = sc.data() + (size_t) i * Sp;
                    for (int j = 0; j < Sp; ++j) s[j] = 0.0f;
                    for (int d = 0; d < hd; ++d) {
                        const float qd = qs[i][d];
                        const float * kr = kth + (size_t) d * Sp;
                        for (int j = 0; j < Sp; ++j) s[j] += qd * kr[j];
                    }
                }
#endif
                // softmax over the S real keys
                float inv[QB];
                for (int i = 0; i < nq; ++i) {
                    float * s = sc.data() + (size_t) i * Sp;
                    float m = -INFINITY;
                    for (int j = 0; j < S; ++j) m = std::max(m, s[j]);
                    double sum = 0;
                    int j = 0;
#if defined(__AVX512F__)
                    const __m512 mv = _mm512_set1_ps(m);
                    __m512 sv = _mm512_setzero_ps();
                    for (; j + 16 <= S; j += 16) {
                        const __m512 e = exp512(_mm512_sub_ps(_mm512_loadu_ps(s + j), mv));
                        _mm512_storeu_ps(s + j, e);
                        sv = _mm512_add_ps(sv, e);
                    }
                    sum += _mm512_reduce_add_ps(sv);
#endif
                    for (; j < S; ++j) { s[j] = std::exp(s[j] - m); sum += s[j]; }
                    inv[i] = (float) (1.0 / sum);
                }
                // P . V
                std::fill(acc.begin(), acc.end(), 0.0f);
#if defined(__AVX512F__)
                if (hd == 96) {
                    __m512 a[QB][6];
                    for (int i = 0; i < QB; ++i)
                        for (int c = 0; c < 6; ++c) a[i][c] = _mm512_setzero_ps();
                    for (int j = 0; j < S; ++j) {
                        const float * vr = V + (size_t) (off + j) * D + (size_t) h * hd;
                        __m512 v[6];
                        for (int c = 0; c < 6; ++c) v[c] = _mm512_loadu_ps(vr + 16 * c);
                        for (int i = 0; i < QB; ++i) {
                            const __m512 p = _mm512_set1_ps(i < nq ? sc[(size_t) i * Sp + j] : 0.0f);
                            for (int c = 0; c < 6; ++c) a[i][c] = _mm512_fmadd_ps(p, v[c], a[i][c]);
                        }
                    }
                    for (int i = 0; i < QB; ++i)
                        for (int c = 0; c < 6; ++c) _mm512_storeu_ps(acc.data() + (size_t) i * hd + 16 * c, a[i][c]);
                } else
#endif
                {
                    for (int j = 0; j < S; ++j) {
                        const float * vr = V + (size_t) (off + j) * D + (size_t) h * hd;
                        for (int i = 0; i < nq; ++i) {
                            const float p = sc[(size_t) i * Sp + j];
                            float * ai = acc.data() + (size_t) i * hd;
                            for (int d = 0; d < hd; ++d) ai[d] += p * vr[d];
                        }
                    }
                }
                for (int i = 0; i < nq; ++i) {
                    float * o = O + (size_t) (off + q0 + i) * D + (size_t) h * hd;
                    for (int d = 0; d < hd; ++d) o[d] = acc[(size_t) i * hd + d] * inv[i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------- Pillow resampling (mtmd img_tool::resize_pillow)

struct Filt {
    int ksize = 0;
    std::vector<int> bounds;       // xmin, xcnt per output pixel
    std::vector<int32_t> w;        // fixed point, 22 fractional bits
};

constexpr int PRECISION_BITS = 32 - 8 - 2;

double lanczos3(double x) {
    if (-3.0 <= x && x < 3.0) {
        auto sinc = [](double v) {
            if (v == 0.0) return 1.0;
            const double pv = v * 3.141592653589793238462643383279502884;
            return std::sin(pv) / pv;
        };
        return sinc(x) * sinc(x / 3.0);
    }
    return 0.0;
}

Filt precompute(int in, int out) {
    Filt f;
    double scale = (double) in / out, filterscale = scale;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = 3.0 * filterscale;
    f.ksize = (int) std::ceil(support) * 2 + 1;
    std::vector<double> pre((size_t) out * f.ksize, 0.0);
    f.bounds.resize((size_t) out * 2);
    for (int xx = 0; xx < out; ++xx) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = (int) (center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int) (center + support + 0.5);
        if (xmax > in) xmax = in;
        xmax -= xmin;
        for (int x = 0; x < xmax; ++x) {
            const double w = lanczos3((x + xmin - center + 0.5) * ss);
            pre[(size_t) xx * f.ksize + x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; ++x)
            if (ww != 0.0) pre[(size_t) xx * f.ksize + x] /= ww;
        f.bounds[xx * 2] = xmin;
        f.bounds[xx * 2 + 1] = xmax;
    }
    f.w.resize(pre.size());
    const double fxp = std::ldexp(1.0, PRECISION_BITS);
    for (size_t i = 0; i < pre.size(); ++i) f.w[i] = (int32_t) (pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5));
    return f;
}

inline uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t) v; }

std::vector<uint8_t> resample_h(const uint8_t * src, int in_nx, int ny, int out_nx, const Filt & f) {
    std::vector<uint8_t> out((size_t) out_nx * ny * 3);
    for (int y = 0; y < ny; ++y) {
        const uint8_t * row = src + (size_t) y * in_nx * 3;
        uint8_t * dst = out.data() + (size_t) y * out_nx * 3;
        for (int xx = 0; xx < out_nx; ++xx) {
            const int xmin = f.bounds[xx * 2], xcnt = f.bounds[xx * 2 + 1];
            const int32_t * k = &f.w[(size_t) xx * f.ksize];
            const uint8_t * p = row + (size_t) xmin * 3;
            int32_t s0 = 1 << (PRECISION_BITS - 1), s1 = s0, s2 = s0;
            for (int x = 0; x < xcnt; ++x) { s0 += p[0] * k[x]; s1 += p[1] * k[x]; s2 += p[2] * k[x]; p += 3; }
            dst[xx * 3 + 0] = clip8(s0 >> PRECISION_BITS);
            dst[xx * 3 + 1] = clip8(s1 >> PRECISION_BITS);
            dst[xx * 3 + 2] = clip8(s2 >> PRECISION_BITS);
        }
    }
    return out;
}

std::vector<uint8_t> resample_v(const uint8_t * src, int nx, int out_ny, const Filt & f) {
    const size_t re = (size_t) nx * 3;
    std::vector<uint8_t> out(re * out_ny);
    std::vector<int32_t> acc(re);
    for (int yy = 0; yy < out_ny; ++yy) {
        const int ymin = f.bounds[yy * 2], ycnt = f.bounds[yy * 2 + 1];
        const int32_t * k = &f.w[(size_t) yy * f.ksize];
        std::fill(acc.begin(), acc.end(), 1 << (PRECISION_BITS - 1));
        for (int y = 0; y < ycnt; ++y) {
            const uint8_t * r = src + (size_t) (ymin + y) * re;
            const int32_t w = k[y];
            for (size_t i = 0; i < re; ++i) acc[i] += r[i] * w;
        }
        uint8_t * d = out.data() + (size_t) yy * re;
        for (size_t i = 0; i < re; ++i) d[i] = clip8(acc[i] >> PRECISION_BITS);
    }
    return out;
}

} // namespace

// ================================================================ Impl

struct GlimmerVisionEncoder::Impl {
    Options opt;
    std::unique_ptr<GgufFile> file;
    GlimmerVisionHParams hp;
    std::vector<Layer> layers;
    Mat mm0, mm1, mm2;
    const float * pre_ln_w = nullptr, * pre_ln_b = nullptr, * post_ln_w = nullptr, * post_ln_b = nullptr;
    const float * pos_tab = nullptr;           // [pos_grid^2][n_embd]
    std::vector<float> patch_w;                // [n_embd][2 * 3 * p * p]: (frame, c, ky, kx), w0 | w1
    std::vector<float> patch_w16;              // the same rounded to F16 (Options::f16_patch_embd)
    size_t n_bound = 0, n_file = 0, bytes = 0;
    std::unique_ptr<GlimmerVisionGpu> gpu;     // enable_gpu

    bool run_gpu(const float * f0, const float * f1, const std::vector<float> & pos, int gw, int gh, int pf, const std::vector<int32_t> & perm,
                 const std::vector<std::pair<int, int>> & segs, const std::vector<int32_t> & pos_w, const std::vector<int32_t> & pos_h, GlimmerVisionOutput & out) const;
    void load(const std::string & path);
    GlimmerVisionOutput run(const float * f0, const float * f1, int w, int h, bool video) const;
};

static int kv_int(const GgufFile & f, const char * k, int def, bool required) {
    const GValue * v = f.kv(k);
    if (!v) {
        if (required) throw std::runtime_error(std::string("glimmer_vision: missing GGUF key ") + k);
        return def;
    }
    return (int) (int64_t) v->u;
}

void GlimmerVisionEncoder::Impl::load(const std::string & path) {
    file = std::make_unique<GgufFile>(path);
    const GgufFile & f = *file;
    const GValue * pt = f.kv("clip.vision.projector_type");
    if (!pt) pt = f.kv("clip.projector_type");
    hp.projector_type = pt ? pt->s : "";
    if (hp.projector_type != "muse-glimmer-1.5" && hp.projector_type != "muse-glimmer")
        throw std::runtime_error("glimmer_vision: " + path + " has projector type '" + hp.projector_type + "', not muse-glimmer(-1.5)");
    hp.n_embd     = kv_int(f, "clip.vision.embedding_length", 0, true);
    hp.n_ff       = kv_int(f, "clip.vision.feed_forward_length", 0, true);
    hp.n_head     = kv_int(f, "clip.vision.attention.head_count", 0, true);
    hp.n_layer    = kv_int(f, "clip.vision.block_count", 0, true);
    hp.patch_size = kv_int(f, "clip.vision.patch_size", 0, true);
    hp.image_size = kv_int(f, "clip.vision.image_size", hp.image_size, false);
    hp.n_merge    = kv_int(f, "clip.vision.spatial_merge_size", 2, false);
    hp.proj_dim   = kv_int(f, "clip.vision.projection_dim", 0, false);
    if (const GValue * e = f.kv("clip.vision.attention.layer_norm_epsilon")) hp.eps = (float) e->f;
    if (const GValue * m = f.kv("clip.vision.image_mean"); m && m->arr_f.size() == 3)
        for (int i = 0; i < 3; ++i) hp.mean[i] = (float) m->arr_f[i];
    if (const GValue * s = f.kv("clip.vision.image_std"); s && s->arr_f.size() == 3)
        for (int i = 0; i < 3; ++i) hp.std[i] = (float) s->arr_f[i];
    const bool is15 = hp.projector_type == "muse-glimmer-1.5";
    hp.video_pool = is15 ? 2 : 1;
    hp.video_max_frame_tokens = is15 ? 256 : 144;
    if (hp.n_head <= 0 || hp.n_embd % hp.n_head != 0 || (hp.n_embd / hp.n_head) % 4 != 0 || hp.n_embd / hp.n_head > 128)
        throw std::runtime_error("glimmer_vision: unsupported head layout");

    std::unordered_map<std::string, const GTensor *> by_name;
    for (const auto & t : f.tensors()) {
        if (!by_name.emplace(t.name, &t).second) throw std::runtime_error("glimmer_vision: duplicate tensor " + t.name);
        bytes += t.nbytes;
    }
    n_file = f.tensors().size();
    std::unordered_set<std::string> used;

    auto get = [&](const std::string & name, std::vector<int64_t> ne, bool allow_bf16) -> const GTensor & {
        auto it = by_name.find(name);
        if (it == by_name.end()) throw std::runtime_error("glimmer_vision: missing tensor " + name);
        const GTensor & t = *it->second;
        if (t.ne != ne) {
            std::string a, b;
            for (auto d : t.ne) a += std::to_string(d) + ",";
            for (auto d : ne) b += std::to_string(d) + ",";
            throw std::runtime_error("glimmer_vision: tensor " + name + " has shape [" + a + "], expected [" + b + "]");
        }
        if (!(t.type == TT_F32 || (allow_bf16 && t.type == TT_BF16)))
            throw std::runtime_error("glimmer_vision: tensor " + name + " has type " + std::to_string(t.type) +
                                     (allow_bf16 ? ", expected BF16 or F32" : ", expected F32"));
        used.insert(name);
        return t;
    };
    auto vec = [&](const std::string & name, int n) { return (const float *) get(name, {n}, false).data; };
    auto mat = [&](const std::string & name, int K, int N) {
        const GTensor & t = get(name, {K, N}, true);
        Mat m;
        m.data = t.data;
        m.bf16 = t.type == TT_BF16;
        m.K = K;
        m.N = N;
        return m;
    };

    const int D = hp.n_embd, F = hp.n_ff, P = hp.patch_size;
    // learned position table: its row count sets the window grid (mtmd: pgrid = sqrt(position_embeddings->ne[1]))
    {
        auto it = by_name.find("v.position_embd.weight");
        if (it == by_name.end() || it->second->ne.size() != 2) throw std::runtime_error("glimmer_vision: missing tensor v.position_embd.weight");
        const int rows = (int) it->second->ne[1];
        hp.pos_grid = (int) std::lround(std::sqrt((double) rows));
        if (hp.pos_grid * hp.pos_grid != rows) throw std::runtime_error("glimmer_vision: position table is not square");
        pos_tab = (const float *) get("v.position_embd.weight", {D, rows}, false).data;
    }
    const GTensor & pw0 = get("v.patch_embd.weight", {P, P, 3, D}, false);
    const GTensor & pw1 = get("v.patch_embd.weight.1", {P, P, 3, D}, false);
    const int pk = 3 * P * P;
    patch_w.resize((size_t) D * 2 * pk);
    for (int o = 0; o < D; ++o) {
        std::memcpy(&patch_w[(size_t) o * 2 * pk], (const float *) pw0.data + (size_t) o * pk, pk * sizeof(float));
        std::memcpy(&patch_w[(size_t) o * 2 * pk + pk], (const float *) pw1.data + (size_t) o * pk, pk * sizeof(float));
    }
    patch_w16.resize(patch_w.size());
    for (size_t i = 0; i < patch_w.size(); ++i) patch_w16[i] = round_f16(patch_w[i]);
    pre_ln_w = vec("v.pre_ln.weight", D);
    pre_ln_b = vec("v.pre_ln.bias", D);
    post_ln_w = vec("v.post_ln.weight", D);
    post_ln_b = vec("v.post_ln.bias", D);
    layers.resize(hp.n_layer);
    for (int il = 0; il < hp.n_layer; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        Layer & L = layers[il];
        L.q = mat(p + "attn_q.weight", D, D);      L.bq = vec(p + "attn_q.bias", D);
        L.k = mat(p + "attn_k.weight", D, D);      L.bk = vec(p + "attn_k.bias", D);
        L.v = mat(p + "attn_v.weight", D, D);      L.bv = vec(p + "attn_v.bias", D);
        L.o = mat(p + "attn_out.weight", D, D);    L.bo = vec(p + "attn_out.bias", D);
        L.up = mat(p + "ffn_up.weight", D, F);     L.bup = vec(p + "ffn_up.bias", F);
        L.down = mat(p + "ffn_down.weight", F, D); L.bdown = vec(p + "ffn_down.bias", D);
        L.ln1_w = vec(p + "ln1.weight", D);        L.ln1_b = vec(p + "ln1.bias", D);
        L.ln2_w = vec(p + "ln2.weight", D);        L.ln2_b = vec(p + "ln2.bias", D);
    }
    const int din = D * hp.n_merge * hp.n_merge;
    {
        auto it0 = by_name.find("mm.0.weight"), it2 = by_name.find("mm.2.weight");
        if (it0 == by_name.end() || it2 == by_name.end()) throw std::runtime_error("glimmer_vision: missing projector tensors mm.0/mm.2");
        const int h0 = (int) it0->second->ne.at(1);
        const int out = (int) it2->second->ne.at(1);
        if (hp.proj_dim > 0 && hp.proj_dim != out)
            throw std::runtime_error("glimmer_vision: clip.vision.projection_dim " + std::to_string(hp.proj_dim) + " != mm.2 output " + std::to_string(out));
        hp.proj_dim = out;
        mm0 = mat("mm.0.weight", din, h0);
        auto it1 = by_name.find("mm.1.weight");
        const int h1 = it1 != by_name.end() && it1->second->ne.size() == 2 ? (int) it1->second->ne[1] : 0;
        mm1 = mat("mm.1.weight", h0, h1);
        mm2 = mat("mm.2.weight", h1, out);
    }
    std::vector<std::string> extra;
    for (const auto & t : f.tensors())
        if (!used.count(t.name)) extra.push_back(t.name);
    if (!extra.empty()) {
        std::string s;
        for (size_t i = 0; i < extra.size() && i < 8; ++i) s += " " + extra[i];
        throw std::runtime_error("glimmer_vision: " + std::to_string(extra.size()) + " unused tensors in " + path + ":" + s);
    }
    n_bound = used.size();
    if (opt.verbose)
        fprintf(stderr, "glimmer_vision: %s: %s, %d layers, d=%d ff=%d heads=%d patch=%d merge=%d out=%d, %zu/%zu tensors, %.2f GiB\n",
                path.c_str(), hp.projector_type.c_str(), hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.patch_size,
                hp.n_merge, hp.proj_dim, n_bound, n_file, bytes / 1073741824.0);
}

// the whole graph on the card, from the pixels (rounded as patch_embd takes them) and the position rows in window order; false: not
// possible (said), the CPU goes on
bool GlimmerVisionEncoder::Impl::run_gpu(const float * f0, const float * f1, const std::vector<float> & pos, int gw, int gh, int pf,
        const std::vector<int32_t> & perm, const std::vector<std::pair<int, int>> & segs, const std::vector<int32_t> & pos_w, const std::vector<int32_t> & pos_h,
        GlimmerVisionOutput & out) const {
    const int T = gw * gh, ds = hp.n_merge;
    std::vector<int32_t> at(T);   // raster patch -> its row in window order
    for (int i = 0; i < T; ++i) at[perm[i]] = i;
    out.nx = gw / pf / ds;
    out.ny = gh / pf / ds;
    out.n_tokens = out.nx * out.ny;
    out.n_embd = hp.proj_dim;
    std::vector<int32_t> src((size_t) T);
    size_t k = 0;
    for (int o = 0; o < out.n_tokens; ++o)
        for (int s = 0; s < ds * ds; ++s)
            for (int j = 0; j < pf * pf; ++j)
                src[k++] = at[(size_t) (((o / out.nx) * ds + s / ds) * pf + j / pf) * gw + ((o % out.nx) * ds + s % ds) * pf + j % pf];
    const std::vector<float> cs = rope_table(hp.n_embd / hp.n_head, pos_w, pos_h, hp.rope_theta);
    out.embd.resize((size_t) out.n_tokens * out.n_embd);
    GlimmerVisionGpuJob j;
    j.T = T; j.gw = gw; j.f0 = f0; j.f1 = f1; j.perm = perm.data(); j.pos = pos.data(); j.pos_w = pos_w.data(); j.pos_h = pos_h.data();
    j.cs = cs.data(); j.n_pos = (int) (cs.size() / (hp.n_embd / hp.n_head / 2));
    j.segs = segs; j.n_out = out.n_tokens; j.n_pool = pf * pf; j.src = src.data(); j.out = out.embd.data();
    if (opt.debug) j.debug = &opt.debug;
    const auto t0 = clk::now();
    try { gpu->run(j); } catch (const std::exception & e) {
        fprintf(stderr, "glimmer_vision: the card could not encode a %dx%d-patch image (%s): on the CPU instead\n", gw, gh, e.what());
        return false;
    }
    out.gpu_ms = ms_since(t0);
    out.gpu = true;
    return true;
}

bool GlimmerVisionEncoder::enable_gpu(int dev, std::string & info) {
    int a = -1, b = -1, dev1 = -1;
    if (const char * ts = getenv("G9_TSPLIT"); ts && sscanf(ts, "%d,%d", &a, &b) == 2 && a != b) dev1 = dev == a ? b : dev == b ? a : -1;
    return enable_gpu(dev, dev1, info);
}
bool GlimmerVisionEncoder::enable_gpu(int dev0, int dev1, std::string & info) {
    if (const char * e = getenv("G9_VISION_DUAL"); e && *e && atoi(e) == 0) dev1 = -1;
    if (!glimmer_vision_gpu_make) { info = "this program has no GPU encoder"; return false; }
    const Impl & I = *impl_;
    GlimmerVisionGpuDesc d;
    auto m = [](const Mat & x) { GlimmerVisionGpuDesc::M y; y.data = x.data; y.bf16 = x.bf16; y.K = x.K; y.N = x.N; return y; };
    d.D = I.hp.n_embd; d.F = I.hp.n_ff; d.NH = I.hp.n_head; d.n_merge = I.hp.n_merge; d.sparse_factor = I.hp.sparse_factor; d.eps = I.hp.eps;
    d.bf16_act = I.opt.bf16_activations;
    d.max_patches = glimmer_vision_max_patches(I.hp, I.opt.max_tokens);
    d.patch = I.hp.patch_size;
    d.patch_w = (I.opt.f16_patch_embd ? I.patch_w16 : I.patch_w).data();
    for (const Layer & L : I.layers)
        d.layers.push_back({m(L.q), m(L.k), m(L.v), m(L.o), m(L.up), m(L.down), L.bq, L.bk, L.bv, L.bo, L.bup, L.bdown, L.ln1_w, L.ln1_b, L.ln2_w, L.ln2_b});
    d.mm0 = m(I.mm0); d.mm1 = m(I.mm1); d.mm2 = m(I.mm2);
    d.pre_w = I.pre_ln_w; d.pre_b = I.pre_ln_b; d.post_w = I.post_ln_w; d.post_b = I.post_ln_b;
    impl_->gpu = glimmer_vision_gpu_make(d, dev0, dev1, info);
    if (impl_->gpu) info = impl_->gpu->info();
    return impl_->gpu != nullptr;
}
bool GlimmerVisionEncoder::on_gpu() const { return impl_->gpu != nullptr; }

GlimmerVisionOutput GlimmerVisionEncoder::Impl::run(const float * f0, const float * f1, int w, int h, bool video) const {
    const auto t_start = clk::now();
    const int nth = n_threads_for(opt.n_threads);
    const bool rb = opt.bf16_activations;
    const int P = hp.patch_size, D = hp.n_embd, F = hp.n_ff, NH = hp.n_head, HD = D / NH;
    const int ds = hp.n_merge, pf = video ? hp.video_pool : 1;
    if (w <= 0 || h <= 0 || w % (P * ds * pf) || h % (P * ds * pf))
        throw std::runtime_error("glimmer_vision: input " + std::to_string(w) + "x" + std::to_string(h) +
                                 " is not a multiple of " + std::to_string(P * ds * pf) + " px");
    if (!f1) f1 = f0;   // a still image fills both temporal taps (mtmd build_inp_temporal_merge, n_batch == 1)
    const int gw = w / P, gh = h / P, T = gw * gh;
    std::vector<float> xr;   // bf16-rounded matmul input scratch
    auto dbg = [&](const char * name, const std::vector<float> & v, int rows, int cols) {
        if (opt.debug) opt.debug(name, v.data(), rows, cols);
    };

    // ---- window grouping (pos_grid x pos_grid patch windows, raster over windows), RoPE positions (1-based)
    const int win = hp.pos_grid;
    std::vector<int32_t> perm;
    perm.reserve(T);
    std::vector<std::pair<int, int>> segs;
    for (int wy = 0; wy < (gh + win - 1) / win; ++wy)
        for (int wx = 0; wx < (gw + win - 1) / win; ++wx) {
            const int off = (int) perm.size();
            for (int yy = 0; yy < win; ++yy)
                for (int xx = 0; xx < win; ++xx) {
                    const int gy = wy * win + yy, gx = wx * win + xx;
                    if (gy < gh && gx < gw) perm.push_back(gy * gw + gx);
                }
            if ((int) perm.size() > off) segs.push_back({off, (int) perm.size() - off});
        }
    std::vector<int32_t> pos_w(T), pos_h(T);
    for (int i = 0; i < T; ++i) {
        pos_w[i] = perm[i] % gw + 1;
        pos_h[i] = perm[i] / gw + 1;
    }
    const std::vector<std::pair<int, int>> global_seg = {{0, T}};

    // ---- the learned position table [G*G][D] (row y*G + x), bilinearly resized to the patch grid (ggml_interpolate:
    // half-pixel centers, edge clamp, no antialias): xo[D] += raster patch t's row. mtmd's swap_pos_wh resizes to
    // (n_patches_y, n_patches_x), which on a 1280x720 input is an 84x48 UPSCALE, i.e. (width, height): plain raster
    // (checked against its graph dump: a (height, width) reading is off by rel 0.96 on non-square grids).
    const auto add_pos = [&](int t, float * xo) {
        const int G = hp.pos_grid;
        const int ne0 = gw, ne1 = gh;
        const float sf0 = (float) ne0 / G, sf1 = (float) ne1 / G;
        const int i0 = t % ne0, i1 = t / ne0;
        const float yf = ((float) i1 + 0.5f) / sf1 - 0.5f;
        int64_t y0 = (int64_t) std::floor(yf), y1 = y0 + 1;
        y0 = std::max<int64_t>(0, std::min<int64_t>(y0, G - 1));
        y1 = std::max<int64_t>(0, std::min<int64_t>(y1, G - 1));
        float dy = std::max(0.0f, std::min(yf - (float) y0, 1.0f));
        const float xf = ((float) i0 + 0.5f) / sf0 - 0.5f;
        int64_t xa = (int64_t) std::floor(xf), xb = xa + 1;
        xa = std::max<int64_t>(0, std::min<int64_t>(xa, G - 1));
        xb = std::max<int64_t>(0, std::min<int64_t>(xb, G - 1));
        float dx = std::max(0.0f, std::min(xf - (float) xa, 1.0f));
        const float * a = pos_tab + (size_t) (xa + G * y0) * D;
        const float * b = pos_tab + (size_t) (xb + G * y0) * D;
        const float * c = pos_tab + (size_t) (xa + G * y1) * D;
        const float * d = pos_tab + (size_t) (xb + G * y1) * D;
        for (int e = 0; e < D; ++e)
            xo[e] += a[e] * (1 - dx) * (1 - dy) + b[e] * dx * (1 - dy) + c[e] * (1 - dx) * dy + d[e] * dx * dy;
    };

    if (gpu && T <= gpu->max_patches()) {   // from here on the card: the patch embedding below too, of the same operands
        std::vector<float> pos((size_t) T * D, 0.0f), r0, r1;
#pragma omp parallel for num_threads(nth)
        for (int i = 0; i < T; ++i) add_pos(perm[i], &pos[(size_t) i * D]);
        const float * p0 = f0, * p1 = f1;
        if (opt.f16_patch_embd) {
            const size_t n = (size_t) 3 * w * h;
            const auto round = [&](const float * f, std::vector<float> & r) {
                r.resize(n);
#pragma omp parallel for num_threads(nth)
                for (size_t i = 0; i < n; ++i) r[i] = round_f16(f[i]);
                return (const float *) r.data();
            };
            p0 = round(f0, r0);
            p1 = f1 == f0 ? p0 : round(f1, r1);
        }
        GlimmerVisionOutput out;
        if (run_gpu(p0, p1, pos, gw, gh, pf, perm, segs, pos_w, pos_h, out)) {
            out.in_w = w;
            out.in_h = h;
            out.encode_ms = ms_since(t_start);
            if (opt.verbose)
                fprintf(stderr, "glimmer_vision: %dx%d px -> %d patches (%zu windows) -> %dx%d = %d rows x %d in %.0f ms (GPU)\n",
                        w, h, T, segs.size(), out.nx, out.ny, out.n_tokens, out.n_embd, out.encode_ms);
            return out;
        }
    }

    // ---- patchify: im2col of both frames, (frame, c, ky, kx) per token, raster token order t = x + gw*y
    const int pk = 3 * P * P, K2 = 2 * pk;
    std::vector<float> cols((size_t) T * K2);
#pragma omp parallel for num_threads(nth)
    for (int t = 0; t < T; ++t) {
        const int px = t % gw, py = t / gw;
        float * c = cols.data() + (size_t) t * K2;
        for (int fr = 0; fr < 2; ++fr) {
            const float * img = fr ? f1 : f0;
            for (int ch = 0; ch < 3; ++ch)
                for (int ky = 0; ky < P; ++ky) {
                    const float * row = img + (size_t) ch * w * h + (size_t) (py * P + ky) * w + px * P;
                    float * dst = c + fr * pk + ch * P * P + ky * P;
                    if (opt.f16_patch_embd) for (int kx = 0; kx < P; ++kx) dst[kx] = round_f16(row[kx]);
                    else std::memcpy(dst, row, P * sizeof(float));
                }
        }
    }
    std::vector<float> x0((size_t) T * D);
    {
        Mat pm;
        pm.data = opt.f16_patch_embd ? patch_w16.data() : patch_w.data();
        pm.bf16 = false;
        pm.K = K2;
        pm.N = D;
        gemm(cols.data(), T, pm, nullptr, x0.data(), nth, false, xr);
    }
    cols.clear();
    cols.shrink_to_fit();
    dbg("patch_embd", x0, T, D);

#pragma omp parallel for num_threads(nth)
    for (int t = 0; t < T; ++t) add_pos(t, x0.data() + (size_t) t * D);
    dbg("after_posemb", x0, T, D);

    std::vector<float> X((size_t) T * D);
#pragma omp parallel for num_threads(nth)
    for (int i = 0; i < T; ++i) std::memcpy(&X[(size_t) i * D], &x0[(size_t) perm[i] * D], D * sizeof(float));

    layer_norm(X.data(), X.data(), T, D, pre_ln_w, pre_ln_b, hp.eps, nth);

    std::vector<float> H((size_t) T * D), Q((size_t) T * D), Kt((size_t) T * D), V((size_t) T * D), A((size_t) T * D);
    std::vector<float> U((size_t) T * F);
    const float kq_scale = 1.0f / std::sqrt((float) HD);
    for (int il = 0; il < hp.n_layer; ++il) {
        const Layer & L = layers[il];
        const bool global = il == hp.n_layer - 1 || (il + 1) % hp.sparse_factor == 0;
        layer_norm(X.data(), H.data(), T, D, L.ln1_w, L.ln1_b, hp.eps, nth);
        if (il == 0) dbg("layer_inp_normed-0", H, T, D);
        const float * hin = H.data();
        if (rb) {   // round once, shared by Q, K and V
#pragma omp parallel for num_threads(nth)
            for (size_t i = 0; i < H.size(); ++i) H[i] = round_bf16(H[i]);
        }
        gemm(hin, T, L.q, L.bq, Q.data(), nth, false, xr);
        gemm(hin, T, L.k, L.bk, Kt.data(), nth, false, xr);
        gemm(hin, T, L.v, L.bv, V.data(), nth, false, xr);
        rope_2d(Q.data(), T, NH, HD, pos_w, pos_h, hp.rope_theta, nth);
        rope_2d(Kt.data(), T, NH, HD, pos_w, pos_h, hp.rope_theta, nth);
        if (il == 0) dbg("Qcur_pos-0", Q, T, D);
        attention(Q.data(), Kt.data(), V.data(), A.data(), NH, HD, global ? global_seg : segs, kq_scale, nth);
        gemm(A.data(), T, L.o, L.bo, H.data(), nth, rb, xr);
        if (il == 0) dbg("attn_out-0", H, T, D);
#pragma omp parallel for num_threads(nth)
        for (size_t i = 0; i < X.size(); ++i) X[i] += H[i];
        layer_norm(X.data(), H.data(), T, D, L.ln2_w, L.ln2_b, hp.eps, nth);
        gemm(H.data(), T, L.up, L.bup, U.data(), nth, rb, xr);
        gelu_erf(U.data(), U.size(), nth);
        gemm(U.data(), T, L.down, L.bdown, H.data(), nth, rb, xr);
        if (il == 0) dbg("ffn_out-0", H, T, D);
#pragma omp parallel for num_threads(nth)
        for (size_t i = 0; i < X.size(); ++i) X[i] += H[i];
        if (opt.debug) {
            const std::string nm = "layer_out-" + std::to_string(il);
            opt.debug(nm.c_str(), X.data(), T, D);
        }
    }
    layer_norm(X.data(), X.data(), T, D, post_ln_w, post_ln_b, hp.eps, nth);
    U.clear(); U.shrink_to_fit();

    // ---- back to raster order
    std::vector<float> R((size_t) T * D);
#pragma omp parallel for num_threads(nth)
    for (int i = 0; i < T; ++i) std::memcpy(&R[(size_t) perm[i] * D], &X[(size_t) i * D], D * sizeof(float));

    // ---- video: pf x pf average pool of the raster grid
    int pw = gw, ph = gh;
    if (pf > 1) {
        pw = gw / pf;
        ph = gh / pf;
        std::vector<float> Rp((size_t) pw * ph * D, 0.0f);
        const float inv = 1.0f / (pf * pf);
#pragma omp parallel for num_threads(nth)
        for (int o = 0; o < pw * ph; ++o) {
            const int ox = o % pw, oy = o / pw;
            float * dst = &Rp[(size_t) o * D];
            for (int ry = 0; ry < pf; ++ry)
                for (int rx = 0; rx < pf; ++rx) {
                    const float * s = &R[(size_t) ((oy * pf + ry) * gw + ox * pf + rx) * D];
                    for (int e = 0; e < D; ++e) dst[e] += s[e];
                }
            for (int e = 0; e < D; ++e) dst[e] *= inv;
        }
        R.swap(Rp);
    }

    // ---- 2x2 pixel shuffle: out row o = (oy, ox) raster; feature c * ds^2 + (ry * ds + rx)
    const int nx = pw / ds, ny = ph / ds, n_out = nx * ny, din = D * ds * ds;
    std::vector<float> S((size_t) n_out * din);
#pragma omp parallel for num_threads(nth)
    for (int o = 0; o < n_out; ++o) {
        const int ox = o % nx, oy = o / nx;
        float * dst = &S[(size_t) o * din];
        for (int ry = 0; ry < ds; ++ry)
            for (int rx = 0; rx < ds; ++rx) {
                const int s = ry * ds + rx;
                const float * src = &R[(size_t) ((oy * ds + ry) * pw + ox * ds + rx) * D];
                for (int c = 0; c < D; ++c) dst[(size_t) c * ds * ds + s] = src[c];
            }
    }

    dbg("encoder_out", S, n_out, din);

    // ---- adapter + vision projection
    std::vector<float> P0((size_t) n_out * mm0.N), P1((size_t) n_out * mm1.N);
    GlimmerVisionOutput out;
    out.embd.resize((size_t) n_out * mm2.N);
    gemm(S.data(), n_out, mm0, nullptr, P0.data(), nth, rb, xr);
    gelu_erf(P0.data(), P0.size(), nth);
    gemm(P0.data(), n_out, mm1, nullptr, P1.data(), nth, rb, xr);
    gelu_erf(P1.data(), P1.size(), nth);
    gemm(P1.data(), n_out, mm2, nullptr, out.embd.data(), nth, rb, xr);
    dbg("projected", out.embd, n_out, mm2.N);

    out.nx = nx;
    out.ny = ny;
    out.n_tokens = n_out;
    out.n_embd = mm2.N;
    out.in_w = w;
    out.in_h = h;
    out.encode_ms = ms_since(t_start);
    if (opt.verbose)
        fprintf(stderr, "glimmer_vision: %dx%d px -> %d patches (%zu windows) -> %dx%d = %d rows x %d in %.0f ms (%d threads)\n",
                w, h, T, segs.size(), nx, ny, n_out, out.n_embd, out.encode_ms, nth);
    return out;
}

// ================================================================ public

GlimmerVisionEncoder::GlimmerVisionEncoder(const std::string & mmproj_path) : GlimmerVisionEncoder(mmproj_path, Options()) {}

GlimmerVisionEncoder::GlimmerVisionEncoder(const std::string & mmproj_path, const Options & opt) : impl_(std::make_unique<Impl>()) {
    impl_->opt = opt;
    if (impl_->opt.max_tokens <= 0) impl_->opt.max_tokens = 1024;
    impl_->opt.max_tokens = std::min(impl_->opt.max_tokens, 4096);   // mtmd: set_limit_image_tokens(1, 4096)
    impl_->load(mmproj_path);
}

GlimmerVisionEncoder::~GlimmerVisionEncoder() = default;

std::string GlimmerVisionEncoder::probe_projector_type(const std::string & mmproj_path) {
    try {
        GgufFile f(mmproj_path);
        const GValue * pt = f.kv("clip.vision.projector_type");
        if (!pt) pt = f.kv("clip.projector_type");
        return pt ? pt->s : "";
    } catch (const std::exception &) {
        return "";
    }
}

const GlimmerVisionHParams & GlimmerVisionEncoder::hparams() const { return impl_->hp; }
const GlimmerVisionEncoder::Options & GlimmerVisionEncoder::options() const { return impl_->opt; }
int GlimmerVisionEncoder::n_embd_out() const { return impl_->hp.proj_dim; }
size_t GlimmerVisionEncoder::n_tensors_file() const { return impl_->n_file; }
size_t GlimmerVisionEncoder::n_tensors_bound() const { return impl_->n_bound; }
size_t GlimmerVisionEncoder::weight_bytes() const { return impl_->bytes; }

void GlimmerVisionEncoder::grid_size(int img_w, int img_h, int patch_hw, int max_tokens, int & out_w, int & out_h) {
    double i_nph = (double) img_h / patch_hw;
    double i_npw = (double) img_w / patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > (double) max_tokens) {
        i_nph = std::sqrt((double) max_tokens / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = {(int) std::floor(i_nph), (int) std::ceil(i_nph)};
    const int ws[2] = {(int) std::floor(i_npw), (int) std::ceil(i_npw)};
    const double target_ar = (double) img_h / (double) img_w;
    int best_nph = -1, best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a], npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) continue;
            const double d = std::fabs((double) nph / (double) npw - target_ar);
            if (best_nph < 0 || d < best_d || (d == best_d && nph * npw > best_nph * best_npw)) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    if (best_nph < 0) {
        best_nph = std::max(1, (int) std::lround(i_nph));
        best_npw = std::max(1, (int) std::lround(i_npw));
    }
    out_w = best_npw * patch_hw;
    out_h = best_nph * patch_hw;
}

void GlimmerVisionEncoder::target_size(int img_w, int img_h, bool video, int & out_w, int & out_h) const {
    const auto & hp = impl_->hp;
    if (video) grid_size(img_w, img_h, hp.patch_size * hp.n_merge * hp.video_pool, hp.video_max_frame_tokens, out_w, out_h);
    else       grid_size(img_w, img_h, hp.patch_size * hp.n_merge, impl_->opt.max_tokens, out_w, out_h);
}

int GlimmerVisionEncoder::n_output_tokens(int img_w, int img_h, bool video) const {
    int w, h;
    target_size(img_w, img_h, video, w, h);
    const auto & hp = impl_->hp;
    const int step = hp.patch_size * hp.n_merge * (video ? hp.video_pool : 1);
    return (w / step) * (h / step);
}

std::vector<uint8_t> GlimmerVisionEncoder::resize_lanczos(const uint8_t * rgb, int w, int h, int out_w, int out_h) {
    if (w <= 0 || h <= 0 || out_w <= 0 || out_h <= 0 || out_w > 65536 || out_h > 65536)
        throw std::runtime_error("glimmer_vision: bad resize " + std::to_string(w) + "x" + std::to_string(h) + " -> " +
                                 std::to_string(out_w) + "x" + std::to_string(out_h));
    const bool nh = out_w != w, nv = out_h != h;
    if (nh && nv) {
        const auto tmp = resample_h(rgb, w, h, out_w, precompute(w, out_w));
        return resample_v(tmp.data(), out_w, out_h, precompute(h, out_h));
    }
    if (nh) return resample_h(rgb, w, h, out_w, precompute(w, out_w));
    if (nv) return resample_v(rgb, w, out_h, precompute(h, out_h));
    return std::vector<uint8_t>(rgb, rgb + (size_t) w * h * 3);
}

std::vector<float> GlimmerVisionEncoder::normalize_planar(const uint8_t * rgb, int w, int h) const {
    const auto & hp = impl_->hp;
    std::vector<float> out((size_t) 3 * w * h);
    const size_t n = (size_t) w * h;
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) out[c * n + i] = (rgb[i * 3 + c] / 255.0f - hp.mean[c]) / hp.std[c];
    return out;
}

// G9_VISION_PROF=1: where an image's time went, CPU against GPU (the parts on the card: glimmer_vision_gpu.inc)
static void prof_line(const GlimmerVisionOutput & o) {
    static const char * e = getenv("G9_VISION_PROF");
    if (!e || atoi(e) == 0) return;
    const double host = o.encode_ms - o.gpu_ms;
    if (o.gpu)
        fprintf(stderr, "glimmer vision: %dx%d px: CPU preprocessing %.1f ms (resize + normalize %.1f, position table + pixel rounding %.1f), GPU %.1f ms\n",
                o.in_w, o.in_h, o.preprocess_ms + host, o.preprocess_ms, host, o.gpu_ms);
    else
        fprintf(stderr, "glimmer vision: %dx%d px: CPU preprocessing %.1f ms (resize + normalize), CPU encode %.1f ms, GPU not used\n",
                o.in_w, o.in_h, o.preprocess_ms, host);
}

GlimmerVisionOutput GlimmerVisionEncoder::encode_rgb(const uint8_t * rgb, int w, int h) const {
    const auto t0 = clk::now();
    int tw, th;
    target_size(w, h, false, tw, th);
    const auto resized = resize_lanczos(rgb, w, h, tw, th);
    const auto planar = normalize_planar(resized.data(), tw, th);
    const double pre = ms_since(t0);
    GlimmerVisionOutput o = impl_->run(planar.data(), nullptr, tw, th, false);
    o.preprocess_ms = pre;
    prof_line(o);
    return o;
}

GlimmerVisionOutput GlimmerVisionEncoder::encode_video_pair(const uint8_t * rgb0, const uint8_t * rgb1, int w, int h) const {
    const auto t0 = clk::now();
    int tw, th;
    target_size(w, h, true, tw, th);
    const auto r0 = resize_lanczos(rgb0, w, h, tw, th);
    const auto r1 = resize_lanczos(rgb1 ? rgb1 : rgb0, w, h, tw, th);
    const auto p0 = normalize_planar(r0.data(), tw, th);
    const auto p1 = normalize_planar(r1.data(), tw, th);
    const double pre = ms_since(t0);
    GlimmerVisionOutput o = impl_->run(p0.data(), p1.data(), tw, th, true);
    o.preprocess_ms = pre;
    prof_line(o);
    return o;
}

GlimmerVisionOutput GlimmerVisionEncoder::encode_planar(const float * frame0, const float * frame1, int w, int h, bool video) const {
    return impl_->run(frame0, frame1, w, h, video);
}

} // namespace g9
