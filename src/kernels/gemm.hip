// Batched prefill matmuls (ruby): fp16 dequantisation of any weight layout + rocBLAS GEMM, dispatch, and prefill
// attention. The heavy kernel families live in parallel TUs (gemm_f16_fused.hip, gemm_skinny.hip, gemm_mmqk_pk.hip,
// gemm_i8.hip; shared internals in gemm_common.cuh). The per-type value formulas are ggml's dequantize_row_*
// (ggml-quants.c, MIT), one 32-weight sub-block a thread.
#include "gemm_common.cuh"
#include "exp_cache_plan.h"
#include <rocblas/rocblas.h>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

namespace g9 {

static std::vector<const void *> & gemm_units() { static std::vector<const void *> v; return v; }
void gemm_unit_add(const void * kernel) { gemm_units().push_back(kernel); }
void gemm_units_load() {   // on the current card, once. No error here (g9-info may have no card): a launch reports it
    static std::once_flag once[64];
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess) return;
    std::call_once(once[d & 63], [] {
        for (const void * k : gemm_units()) { hipFuncAttributes a{}; (void) hipFuncGetAttributes(&a, k); }
    });
}

static __device__ __forceinline__ void put32(__half * out, const DqP & p, int64_t n, int s, const float * y, bool trans) {
    if (trans) {
        __half * o = out + (int64_t) s * 32 * p.ldo + n;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.ldo] = __float2half(y[j]);
    } else {
        __half2 * o = (__half2 *) (out + n * p.K + (int64_t) s * 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = __floats2half2_rn(y[2 * j], y[2 * j + 1]);
    }
}

// one 32-weight sub-block a thread; trans: consecutive threads take consecutive rows (coalesced [K][N] stores)
template <ggml_type T>
__global__ void __launch_bounds__(256) k_dq(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out, int trans) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= p.N * ns) return;
    const int64_t n = trans ? i % p.N : i / ns;
    const int s = (int) (trans ? i / p.N : i % ns);
    float y[32];
    if (p.layout == 2) {
        const int rbs = p.r4 >= 4 ? 144 : 136;
        dq_r4(mat + n * p.row_bytes + (int64_t) (s / 8) * rbs, p.r4, s % 8, y);
    } else {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs;
        const int64_t blk = (int64_t) s * 32 / QK;
        const int sub = (s * 32 % QK) / 32;
        if (p.layout == 0) DQ<T>::run(mat + n * p.row_bytes + blk * BS, sub, y);
        else {
            uint32_t lb[(BS + 3) / 4 + 1];
            const int64_t off = blk * BS, w0 = off / 4, w1 = (off + BS - 1) / 4;
            for (int64_t w = w0; w <= w1; ++w) lb[w - w0] = v4_word(mat, p, n, 4 * w);
            DQ<T>::run((const uint8_t *) lb + (off & 3), sub, y);
        }
    }
    put32(out, p, n, s, y, trans);
}

// transposed dequant of ROW / R4 matrices, tiled: a block takes 64 rows x 256 k; the tile's raw bytes are staged in LDS
// with coalesced 16-bit loads (each row's 256 k are contiguous), then wave w decodes sub-blocks 2w, 2w + 1 of every
// row (lane = row) and stores them as [k][N] (a wave writes 128 contiguous bytes an instruction).
template <ggml_type T, bool R4>
__global__ void __launch_bounds__(256) k_dqt(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out) {
    constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs, RB = R4 ? 144 : (256 / QK) * BS;
    __shared__ uint16_t raw[64 * RB / 2];
    const int t = threadIdx.x;
    const int64_t n0 = (int64_t) blockIdx.x * 64, kt = blockIdx.y;
    const int rbt = R4 ? (p.r4 >= 4 ? 144 : 136) : RB;   // bytes of this tile in a row
    for (int i = t; i < 64 * rbt / 2; i += 256) {
        const int r = i / (rbt / 2), c = i % (rbt / 2);
        if (n0 + r < p.N) raw[r * (RB / 2) + c] = ((const uint16_t *) (mat + (n0 + r) * p.row_bytes + kt * rbt))[c];
    }
    __syncthreads();
    const int r = t & 63, w = t >> 6;
    if (n0 + r >= p.N) return;
    const uint8_t * rb = (const uint8_t *) raw + r * RB;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int sl = 2 * w + u;
        float y[32];
        if (R4) dq_r4(rb, p.r4, sl, y);
        else if (QK == 32) DQ<T>::run(rb + sl * BS, 0, y);
        else if (QK == 64) DQ<T>::run(rb + (sl >> 1) * BS, sl & 1, y);   // a 256-k tile is 4 blocks of 18 B: hand over the block, pass the sub-block
        else DQ<T>::run(rb, sl, y);                                       // QK == 256: a 256-k tile IS one block, so rb is already its first byte
        __half * o = out + (kt * 256 + sl * 32) * p.ldo + n0 + r;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.ldo] = __float2half(y[j]);
    }
}

// fp32 / fp16 / bf16 weights
template <int E>   // 0 f32, 1 f16, 2 bf16
__global__ void __launch_bounds__(256) k_dq_f(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out, int trans) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= p.N * ns) return;
    const int64_t n = trans ? i % p.N : i / ns;
    const int s = (int) (trans ? i / p.N : i % ns);
    constexpr int ES = E == 0 ? 4 : 2;
    float y[32];
    for (int j = 0; j < 32; ++j) {
        const int64_t byte = ((int64_t) s * 32 + j) * ES;
        uint32_t u;
        if (p.layout == 0) u = ES == 4 ? ld32(mat + n * p.row_bytes + byte) : ld16(mat + n * p.row_bytes + byte);
        else { u = v4_word(mat, p, n, byte); if (ES == 2) u = (byte & 2) ? u >> 16 : u & 0xFFFF; }
        if (E == 0) y[j] = __uint_as_float(u);
        else if (E == 1) { __half_raw h; h.x = (uint16_t) u; y[j] = __half2float(__half(h)); }
        else y[j] = __uint_as_float(u << 16);
    }
    put32(out, p, n, s, y, trans);
}

// k_dq<Q8_0> of a v4 matrix, transposed, in the layout's own shape: a wave takes one 64-row group and two superblocks (64 weights
// a row each), reads their 17 words a row with coalesced loads and stores each k's 64 values as one 128-byte run
__global__ void __launch_bounds__(64) k_dq_q8v4(const uint8_t * __restrict__ mat, size_t rg_bytes, int nsb, int N, int64_t ldo, __half * __restrict__ out) {
    const unsigned lane = threadIdx.x & 63u;
    const int r0 = blockIdx.x * 64;
    if (r0 + (int) lane >= N) return;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int sb = blockIdx.y * 2 + u;
        if (sb >= nsb) return;
        const uint8_t * b = mat + (size_t) blockIdx.x * rg_bytes + (size_t) sb * 17 * 256;
        uint32_t w[17];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const g9_u4 v = ((const G9_GAS g9_u4 *) (b + q * 1024))[lane];
            w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
        }
        w[16] = ((const G9_GAS uint32_t *) (b + 4096))[lane];
        __half_raw h0, h1; h0.x = (uint16_t) w[0]; h1.x = (uint16_t) (w[8] >> 16);
        const float d[2] = {__half2float(__half(h0)), __half2float(__half(h1))};
        __half * o = out + (int64_t) (sb * 64) * ldo + r0;
#pragma unroll
        for (int j = 0; j < 64; ++j) {
            const int B = j < 32 ? 2 + j : 4 + j;   // block 1 starts at byte 34
            const float y = (float) (int8_t) (w[B / 4] >> (8 * (B % 4))) * d[j / 32];
            ((G9_GAS uint16_t *) (o + (int64_t) j * ldo))[lane] = __builtin_bit_cast(uint16_t, __float2half(y));
        }
    }
}

// k_dq<Q4_K> of a v4 matrix, transposed, in the layout's own shape: 4 waves/block (256 threads), each wave takes one
// 64-row group and one 256-weight superblock, streaming 2 qs quads at a time (~24 VGPRs instead of ~52) with
// non-temporal loads and stores so concurrent rocBLAS GEMMs keep L2 cache intact.
__global__ void __launch_bounds__(256) k_dq_q4kv4(const uint8_t * __restrict__ mat, size_t rg_bytes, int N, int nsb, int64_t ldo, __half * __restrict__ out) {
    const unsigned lane = threadIdx.x & 63u;
    const int wv = threadIdx.x >> 6;
    const int r0 = blockIdx.x * 64;
    const int sb = blockIdx.y * 4 + wv;
    if (r0 + (int) lane >= N || sb >= nsb) return;
    const uint8_t * b = mat + (size_t) blockIdx.x * rg_bytes + (size_t) sb * 36 * 256;
    const g9_u4 hdr = __builtin_nontemporal_load((const G9_GAS g9_u4 *) b + lane);
    __half_raw hd, hm;
    hd.x = (uint16_t) (hdr.x & 0xFFFFu);
    hm.x = (uint16_t) (hdr.x >> 16);
    const float d = __half2float(__half(hd)), mn = __half2float(__half(hm));
    const uint32_t scw[3] = {hdr.y, hdr.z, hdr.w};
    const auto S = [&](int k) { return (int) ((scw[k >> 2] >> (8 * (k & 3))) & 255u); };
    __half * o = out + (int64_t) (sb * 256) * ldo + r0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const g9_u4 q0 = __builtin_nontemporal_load((const G9_GAS g9_u4 *) (b + (1 + 2 * p) * 1024) + lane);
        const g9_u4 q1 = __builtin_nontemporal_load((const G9_GAS g9_u4 *) (b + (2 + 2 * p) * 1024) + lane);
        const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int s = 2 * p + u;
            const int sc = s < 4 ? (S(s) & 63) : ((S(s + 4) & 0xF) | ((S(s - 4) >> 6) << 4));
            const int m  = s < 4 ? (S(s + 4) & 63) : ((S(s + 4) >> 4) | ((S(s) >> 6) << 4));
            const float d1 = d * (float) sc, nm1 = -(mn * (float) m);
            const int sh = 4 * u;
            __half * os = o + (int64_t) (s * 32) * ldo;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t v = qs[c] >> sh;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float y = fmaf(d1, (float) ((v >> (8 * e)) & 0xFu), nm1);
                    __builtin_nontemporal_store(__builtin_bit_cast(uint16_t, __float2half(y)),
                        (G9_GAS uint16_t *) (os + (int64_t) (4 * c + e) * ldo) + lane);
                }
            }
        }
    }
}

// k_dqt of a v4 matrix (Q5_K, Q6_K: what pk16_relayout leaves of ROW ones): the same tile, 64 rows x 256 k, staged in LDS in the
// layout's own runs (a wave loads one quad of all 64 rows, 1 KB), then decoded by the same DQ<T>: the same numbers as k_dq
template <ggml_type T, int W, int G>
__global__ void __launch_bounds__(256) k_dqt_v4(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out) {
    constexpr int BS = DQ<T>::bs, Q = W / 4, NW = (BS + 3) / 4;   // G ggml blocks a superblock of W dwords; NW dwords cover one of them
    __shared__ uint32_t raw[64 * NW];
    const int lane = threadIdx.x & 63, wv = threadIdx.x >> 6, kt = blockIdx.y, h = kt % G;
    const int64_t n = (int64_t) blockIdx.x * 64 + lane;
    const uint8_t * const b = mat + (size_t) blockIdx.x * p.rg_bytes + (size_t) (kt / G) * W * 256;
    const int w0 = h * BS / 4, w1 = (h * BS + BS - 1) / 4, off = (h * BS) & 3;
#pragma clang loop unroll(disable)
    for (int q = w0 / 4 + wv; q < Q && q <= w1 / 4; q += 4) {
        const g9_u4 v = ((const G9_GAS g9_u4 *) (b + (size_t) q * 1024))[lane];
#pragma unroll
        for (int c = 0; c < 4; ++c) { const int w = 4 * q + c - w0; if (w >= 0 && w < NW) raw[lane * NW + w] = v[c]; }
    }
#pragma clang loop unroll(disable)
    for (int w = 4 * Q + wv; w < W && w <= w1; w += 4) raw[lane * NW + w - w0] = ((const G9_GAS uint32_t *) (b + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256))[lane];
    __syncthreads();
    if (n >= p.N) return;
    const uint8_t * const rb = (const uint8_t *) (raw + lane * NW) + off;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int sl = 2 * wv + u;
        float y[32];
        DQ<T>::run(rb, sl, y);
        __half * const o = out + ((int64_t) kt * 256 + sl * 32) * p.ldo + n;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.ldo] = __float2half(y[j]);
    }
}

bool dq_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M:
        case GGML_TYPE_Q2_0: return true;
        default: return false;
    }
}

// G9_PF_FAST=0: the general prefill conversions (k_dq, k_f2h, k_h2f, k_h2f_split) instead of k_dq_q8v4 / k_f2h4 / k_h2f4; the same numbers
static bool pf_fast() {
    static const bool v = !getenv("G9_PF_FAST") || atoi(getenv("G9_PF_FAST")) != 0;
    return v;
}

void dq_f16(const DevMat & W, int64_t m, void * outv, bool trans, hipStream_t st, int64_t ldo) {
    gemm_units_load();
    __half * out = (__half *) outv;
    const V4Layout & L = W.L;
    if (L.K % 32) throw std::runtime_error("dq_f16: K % 32");
    DqP p{L.N, L.K, L.row_bytes, L.row ? (L.r4 ? 2 : 0) : 1, L.r4, L.W, L.nsb_full, L.rg_bytes, L.blck, L.bs, ldo > 0 ? ldo : L.N};
    const int64_t n = L.N * (L.K / 32);
    const dim3 gr((unsigned) ((n + 255) / 256));
    const uint8_t * mat = W.mat(m);
    const int tr = trans ? 1 : 0;
    if (pf_fast() && trans && L.type == GGML_TYPE_Q8_0 && !L.row && L.g == 2 && L.W == 17 && L.rem == 0 && L.n_rg <= 65535) {
        k_dq_q8v4<<<dim3((unsigned) L.n_rg, (unsigned) ((L.nsb_full + 1) / 2)), 64, 0, st>>>(mat, L.rg_bytes, (int) L.nsb_full, (int) L.N, p.ldo, out);
        return;
    }
    if (pf_fast() && trans && L.type == GGML_TYPE_Q4_K && !L.row && L.g == 1 && L.W == 36 && L.rem == 0 && L.n_rg <= 65535 && L.nsb_full <= 65535) {
        k_dq_q4kv4<<<dim3((unsigned) L.n_rg, (unsigned) ((L.nsb_full + 3) / 4)), 256, 0, st>>>(mat, L.rg_bytes, (int) L.N, (int) L.nsb_full, p.ldo, out);
        return;
    }
    static const bool tiled = getenv("G9_DQ_UNTILED") == nullptr;
    if (pf_fast() && tiled && trans && !L.row && L.rem == 0 && L.K % 256 == 0 && L.n_rg <= 65535) {
        const dim3 gt((unsigned) L.n_rg, (unsigned) (L.K / 256));
        if (L.type == GGML_TYPE_Q6_K && L.g == 2 && L.W == 105) { k_dqt_v4<GGML_TYPE_Q6_K, 105, 2><<<gt, 256, 0, st>>>(mat, p, out); return; }
        if (L.type == GGML_TYPE_Q5_K && L.g == 1 && L.W == 44) { k_dqt_v4<GGML_TYPE_Q5_K, 44, 1><<<gt, 256, 0, st>>>(mat, p, out); return; }
    }
    // Q3_K: the tiled kernel's results differ from ggml (cause not found yet; the untiled kernel is exact) -> untiled
    if (tiled && trans && L.row && L.K % 256 == 0 && L.type != GGML_TYPE_F32 && L.type != GGML_TYPE_F16 && L.type != GGML_TYPE_BF16 &&
        L.type != GGML_TYPE_Q3_K) {
        const dim3 gt((unsigned) ((L.N + 63) / 64), (unsigned) (L.K / 256));
        if (L.r4) { k_dqt<GGML_TYPE_IQ3_XXS, true><<<gt, 256, 0, st>>>(mat, p, out); return; }
        switch (L.type) {
#define G9_C(T) case T: k_dqt<T, false><<<gt, 256, 0, st>>>(mat, p, out); return;
            G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
            G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
            G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
            G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M) G9_C(GGML_TYPE_Q2_0)
#undef G9_C
            default: break;
        }
    }
    switch (L.type) {
#define G9_C(T) case T: k_dq<T><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M) G9_C(GGML_TYPE_Q2_0)
#undef G9_C
        case GGML_TYPE_F32:  k_dq_f<0><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        case GGML_TYPE_F16:  k_dq_f<1><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        case GGML_TYPE_BF16: k_dq_f<2><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        default: throw std::runtime_error(std::string("dq_f16: type ") + ggml_type_name(L.type));
    }
}

__global__ void k_f2h(const float * __restrict__ x, int64_t ldx, __half * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = __float2half(x[(i / K) * ldx + i % K]);
}
__global__ void k_h2f(const __half * __restrict__ x, int64_t N, float * __restrict__ y, int64_t ldo, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[(i / N) * ldo + i % N] = __half2float(x[i]);
}
// nt rows of n values, n % 4 == 0: 4 values a thread, a block's row is blockIdx.y (no division a value)
__global__ void __launch_bounds__(256) k_f2h4(const float * __restrict__ x, int64_t ldx, __half * __restrict__ y, int64_t ldy, int n) {
    const unsigned i = blockIdx.x * 256u + threadIdx.x;
    if ((int) i >= n / 4) return;
    const g9_f4 v = ((const G9_GAS g9_f4 *) (x + (int64_t) blockIdx.y * ldx))[i];
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    ((G9_GAS g9_u2 *) (y + (int64_t) blockIdx.y * ldy))[i] = (g9_u2) {__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b)};
}
__global__ void __launch_bounds__(256) k_h2f4(const __half * __restrict__ x, int64_t ldx, float * __restrict__ y, int64_t ldy, int n) {
    const unsigned i = blockIdx.x * 256u + threadIdx.x;
    if ((int) i >= n / 4) return;
    // (not a __builtin_bit_cast of v.y to __half2: this clang reads v.x for it)
    ((G9_GAS g9_f4 *) (y + (int64_t) blockIdx.y * ldy))[i] = __builtin_convertvector(((const G9_GAS g9_h4 *) (x + (int64_t) blockIdx.y * ldx))[i], g9_f4);
}
// vectorized 64x64 tiled fp16 transpose (uint2 = 4 halves/lane -> 128-byte coalesced lines on both read & write)
__global__ void __launch_bounds__(256) k_h_trans64(const __half * __restrict__ src, __half * __restrict__ dst, int rows, int cols) {
    __shared__ uint16_t tile[64][65];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int c0 = blockIdx.x * 64, r0 = blockIdx.y * 64;
    const int c_in = c0 + tx * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = ty + u * 16;
        const int gr = r0 + r;
        if (gr < rows && c_in < cols) {
            const uint2 v = *(const uint2 *) (src + (int64_t) gr * cols + c_in);
            tile[r][tx * 4]     = (uint16_t) (v.x & 0xFFFFu);
            tile[r][tx * 4 + 1] = (uint16_t) (v.x >> 16);
            tile[r][tx * 4 + 2] = (uint16_t) (v.y & 0xFFFFu);
            tile[r][tx * 4 + 3] = (uint16_t) (v.y >> 16);
        }
    }
    __syncthreads();
    const int r_out = r0 + tx * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = ty + u * 16;
        const int gc = c0 + c;
        if (gc < cols && r_out < rows) {
            const uint32_t w0 = (uint32_t) tile[tx * 4][c]     | ((uint32_t) tile[tx * 4 + 1][c] << 16);
            const uint32_t w1 = (uint32_t) tile[tx * 4 + 2][c] | ((uint32_t) tile[tx * 4 + 3][c] << 16);
            *(uint2 *) (dst + (int64_t) gc * rows + r_out) = make_uint2(w0, w1);
        }
    }
}
// bank-conflict-free 32x32 tiled fp16 transpose fallback (arbitrary rows/cols): src [rows][cols] -> dst [cols][rows]
__global__ void __launch_bounds__(256) k_h_trans(const __half * __restrict__ src, __half * __restrict__ dst, int rows, int cols) {
    __shared__ __half tile[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int c_in = blockIdx.x * 32 + tx, r0_in = blockIdx.y * 32 + ty;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = r0_in + u * 8;
        if (r < rows && c_in < cols) tile[ty + u * 8][tx] = src[(int64_t) r * cols + c_in];
    }
    __syncthreads();
    const int r_out = blockIdx.y * 32 + tx, c0_out = blockIdx.x * 32 + ty;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = c0_out + u * 8;
        if (c < cols && r_out < rows) dst[(int64_t) c * rows + r_out] = tile[tx][ty + u * 8];
    }
}
void h_trans(const void * src, void * dst, int rows, int cols, hipStream_t s) {
    gemm_units_load();
    if (rows <= 0 || cols <= 0) return;
    if ((rows & 3) == 0 && (cols & 3) == 0) {
        k_h_trans64<<<dim3((unsigned) ((cols + 63) / 64), (unsigned) ((rows + 63) / 64)), 256, 0, s>>>(
            (const __half *) src, (__half *) dst, rows, cols);
        return;
    }
    k_h_trans<<<dim3((unsigned) ((cols + 31) / 32), (unsigned) ((rows + 31) / 32)), dim3(32, 8), 0, s>>>(
        (const __half *) src, (__half *) dst, rows, cols);
}
// fp16 GEMM for a long K and a narrow N (the hc mixers' down: 260 x 8192) in one launch: block (n tile, t tile, chunk) sums kc k-steps for 96
// rows x 64 tokens into part[chunk][t][N] (fp16). rocBLAS: one fp32 GEMM, or a launch a chunk with fewer blocks than CUs. Products and sums
// are v_pk_fma_f16, a thread 3 row pairs x 4 tokens; every 256 steps the fp16 sums go to fp32 ones. W [K][N] (N even), x [nt][K].
typedef uint32_t hk_u2 __attribute__((ext_vector_type(2), aligned(4)));
typedef uint32_t hk_u4 __attribute__((ext_vector_type(4), aligned(4)));
static __device__ __forceinline__ uint32_t hk_fma_lo(uint32_t w, uint32_t x, uint32_t a) {   // both halves: a += w * x.lo
    asm("v_pk_fma_f16 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,1]" : "+v"(a) : "v"(w), "v"(x));
    return a;
}
static __device__ __forceinline__ uint32_t hk_fma_hi(uint32_t w, uint32_t x, uint32_t a) {
    asm("v_pk_fma_f16 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[1,1,1]" : "+v"(a) : "v"(w), "v"(x));
    return a;
}
static __device__ __forceinline__ float hk_f(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }
__global__ void __launch_bounds__(256) k_gemm_hk(const __half * __restrict__ W, const __half * __restrict__ x, int N, int K, int nt, int kc, __half * __restrict__ part) {
    constexpr int KU = 32, RN = 3, RT = 4;   // k steps a tile
    __shared__ uint32_t ws[KU][48], xs[KU / 2][64];
    const int tid = threadIdx.x, n0 = blockIdx.x * 96, t0 = blockIdx.y * 64, k0 = blockIdx.z * kc, a = tid % 16, b = tid / 16;
    float sum[2 * RN][RT] = {};
    uint32_t acc[RN][RT] = {};
    hk_u2 rw[3]; hk_u4 rx;
    auto fetch = [&](int k) {
#pragma unroll
        for (int u = 0; u < 3; ++u) {   // 32 rows of 24 pairs of words
            const int i = tid + 256 * u, kk = i / 24, q = i % 24, n = n0 + 4 * q;
            rw[u] = n + 4 <= N ? *(const hk_u2 *) (W + (int64_t) (k + kk) * N + n) : (hk_u2) {n + 2 <= N ? *(const uint32_t *) (W + (int64_t) (k + kk) * N + n) : 0u, 0u};
        }
        const int t = t0 + tid / 4;   // 64 tokens x 4 quads of words (8 k steps each)
        rx = t < nt ? *(const hk_u4 *) (x + (int64_t) t * K + k + 8 * (tid % 4)) : (hk_u4) {0, 0, 0, 0};
    };
    fetch(k0);
    for (int k = 0; k < kc; k += KU) {
#pragma unroll
        for (int u = 0; u < 3; ++u) { const int i = tid + 256 * u, kk = i / 24, q = i % 24; ws[kk][2 * q] = rw[u].x; ws[kk][2 * q + 1] = rw[u].y; }
        { const int t = tid / 4, q = 4 * (tid % 4); xs[q][t] = rx.x; xs[q + 1][t] = rx.y; xs[q + 2][t] = rx.z; xs[q + 3][t] = rx.w; }
        __syncthreads();
        if (k + KU < kc) fetch(k0 + k + KU);
#pragma unroll
        for (int h = 0; h < KU / 2; ++h) {
            uint32_t w0[RN], w1[RN], xv[RT];
#pragma unroll
            for (int i = 0; i < RN; ++i) { w0[i] = ws[2 * h][a + 16 * i]; w1[i] = ws[2 * h + 1][a + 16 * i]; }
#pragma unroll
            for (int j = 0; j < RT; ++j) xv[j] = xs[h][b + 16 * j];
#pragma unroll
            for (int i = 0; i < RN; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) acc[i][j] = hk_fma_hi(w1[i], xv[j], hk_fma_lo(w0[i], xv[j], acc[i][j]));
        }
        if (((k + KU) & 255) == 0 || k + KU >= kc) {
#pragma unroll
            for (int i = 0; i < RN; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) { sum[2 * i][j] += hk_f(acc[i][j]); sum[2 * i + 1][j] += hk_f(acc[i][j] >> 16); acc[i][j] = 0; }
        }
        __syncthreads();
    }
    __half * o = part + (int64_t) blockIdx.z * nt * N;
#pragma unroll
    for (int j = 0; j < RT; ++j) {
        const int t = t0 + b + 16 * j;
        if (t >= nt) continue;
#pragma unroll
        for (int i = 0; i < RN; ++i) {
            const int n = n0 + 2 * (a + 16 * i);
            if (n < N) *(uint32_t *) (o + (int64_t) t * N + n) = __builtin_bit_cast(uint32_t, __floats2half2_rn(sum[2 * i][j], sum[2 * i + 1][j]));
        }
    }
}
// y = the sum of nc fp16 partials ps halves apart (the fp16 GEMMs of a long K, G9_GEMM_KC), added in order in fp32
__global__ void __launch_bounds__(256) k_h2f_sum(const __half * __restrict__ x, int64_t ps, int nc, float * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float a = __half2float(x[i]);
    for (int c = 1; c < nc; ++c) a += __half2float(x[c * ps + i]);
    y[i] = a;
}
__global__ void __launch_bounds__(256) k_h2h_sum(const __half * __restrict__ x, int64_t ps, int nc, __half * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float a = __half2float(x[i]);
    for (int c = 1; c < nc; ++c) a += __half2float(x[c * ps + i]);
    y[i] = __float2half(a);
}
__global__ void k_h2f_split(const __half * __restrict__ x, int64_t N, SplitOut so, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / N, col = i % N;
    int j = 0;
    while (j + 1 < so.n && col >= so.c0[j + 1]) ++j;
    const int64_t w = so.c0[j + 1] - so.c0[j];
    so.y[j][t * w + col - so.c0[j]] = __half2float(x[i]);
}

// a group's piece c (fp16 [nt][N]) added in fp32 to each matrix's own output (add 0: the first piece, stored): k_h2f_sum's order,
// one piece of scratch instead of all of them (gate + up of Qwen3.8-27B: 71 MB instead of 356)
__global__ void __launch_bounds__(256) k_h2f_acc(const __half * __restrict__ x, int64_t N, SplitOut so, int64_t n, int add) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / N, col = i % N;
    int j = 0;
    while (j + 1 < so.n && col >= so.c0[j + 1]) ++j;
    float * const y = so.y[j] + t * (so.c0[j + 1] - so.c0[j]) + col - so.c0[j];
    const float v = __half2float(x[i]);
    *y = add ? *y + v : v;
}

void f32_to_f16(const float * x, void * y, int64_t n, hipStream_t s) {
    gemm_units_load();
    k_f2h<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, n, (__half *) y, n, n);
}

#define G9_RB(x) do { rocblas_status e_ = (x); if (e_ != rocblas_status_success) \
    throw std::runtime_error(std::string("rocblas: ") + rocblas_status_to_string(e_) + " at " #x); } while (0)

hipStream_t stream_own_queue(int n) {
    int dev = 0, cu = 60;
    G9_CK(hipGetDevice(&dev));
    G9_CK(hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev));
    if (n <= 0 || n > cu) n = cu;
    uint32_t mk[2] = {0, 0};   // bit i: CU i in the driver's order, round robin over the shader engines
    for (int i = 0; i < n && i < 64; ++i) mk[i / 32] |= 1u << (i % 32);
    hipStream_t s = nullptr;
    G9_CK(hipExtStreamCreateWithCUMask(&s, 2, mk));
    return s;
}

Gemm::Gemm(hipStream_t s, bool own_queue) : st_(s) {
    gemm_units_load();
    rocblas_handle h;
    G9_RB(rocblas_create_handle(&h));
    G9_RB(rocblas_set_stream(h, s));
    G9_RB(rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed));   // the same bits every run (and on both cards of a split)
    h_ = h;
    prof_ = getenv("G9_GEMM_PROF") != nullptr;
    const char * skinny = getenv("G9_GEMM_SKINNY");
#ifdef G9_GFX900
    skinny_ = !skinny || !*skinny || strcmp(skinny, "0") != 0;
#else
    skinny_ = skinny && !strcmp(skinny, "1");
#endif
    const char * fused = getenv("G9_GEMM_FUSED");
    fused_ = fused && *fused && strcmp(fused, "0") != 0;
    const VramCapCfg vcap = vram_cap_cfg();
    transient_ = vcap.gemm_transient;
    single_slot_ = vcap.gemm_1slot;
    pipe_ = getenv("G9_GEMM_SYNC") == nullptr && !prof_ && !single_slot_;
    if (vcap.rocblas_ws_mb > 0) {
        ws_cap_bytes_ = (size_t) vcap.rocblas_ws_mb << 20;
        ensure_workspace();
    }
    {
#ifdef G9_GFX900
        static const int dq_cus_def = 16;
#else
        static const int dq_cus_def = 0;
#endif
        static const int dq_cus = getenv("G9_GEMM_DQ_CUS") ? atoi(getenv("G9_GEMM_DQ_CUS")) : dq_cus_def;
        // G9_GEMM_DQ_CUS set: every instance, not only the ones that ask for a queue of their own
        static const bool dq_all = getenv("G9_GEMM_DQ_CUS") != nullptr;
        if (own_queue || dq_all) sdq_ = stream_own_queue(dq_cus);
        else G9_CK(hipStreamCreateWithFlags(&sdq_, hipStreamNonBlocking));
    }
    for (int i = 0; i < 2; ++i) { G9_CK(hipEventCreateWithFlags(&ev_dq_[i], hipEventDisableTiming)); G9_CK(hipEventCreateWithFlags(&ev_mm_[i], hipEventDisableTiming)); }
}
void Gemm::set_stream(hipStream_t s) {
    st_ = s;
    if (h_ && rocblas_set_stream((rocblas_handle) h_, s) != rocblas_status_success) throw std::runtime_error("gemm: rocblas_set_stream");
}

size_t Gemm::scratch_bytes() const {
    return xh_.n + oh_.n + aq_.n + as_.n + ap_.n + ao_.n + part_.n + qx_.n + qh_.n + slot_[0].n + slot_[1].n + ws_buf_.n;
}

void Gemm::note_scratch() {
    const size_t cur = scratch_bytes();
    if (cur > peak_scratch_bytes_) peak_scratch_bytes_ = cur;
}

void Gemm::ensure_workspace() {
    if (ws_cap_bytes_ == 0 || ws_buf_.p != nullptr || !h_) return;
    ws_buf_.alloc(ws_cap_bytes_);
    G9_RB(rocblas_set_workspace((rocblas_handle) h_, ws_buf_.p, ws_cap_bytes_));
    note_scratch();
}

void Gemm::grow_buf(DevBuf & b, size_t bytes, hipStream_t s) {
    if (b.n >= bytes) return;
    G9_CK(hipStreamSynchronize(s));
    b.alloc(bytes);
    note_scratch();
}

size_t Gemm::release_scratch() {
    const size_t freed = scratch_bytes();
    if (freed > 0) {
        if (st_) G9_CK(hipStreamSynchronize(st_));
        if (sdq_) G9_CK(hipStreamSynchronize(sdq_));
        if (h_ && ws_buf_.p) (void) rocblas_set_workspace((rocblas_handle) h_, nullptr, 0);
        ws_buf_.release();
        xh_.release();
        oh_.release();
        aq_.release();
        as_.release();
        ap_.release();
        ao_.release();
        part_.release();
        qx_.release();
        qh_.release();
        slot_[0].release();
        slot_[1].release();
    }
    slot_mat_[0] = slot_mat_[1] = Grp();
    slot_pos_[0] = slot_pos_[1] = -1;
    sched_.clear();
    cur_.clear();
    pos_ = 0;
    off_ = false;
    if (freed > 0 && vram_audit_enabled()) {
        vram_audit_mark("gemm.release_scratch");
    }
    return freed;
}

void Gemm::end_prefill() {
    if (transient_) (void) release_scratch();
}

Gemm::~Gemm() {
    if (getenv("G9_GEMM_SKINNY_TRACE")) {
        std::fprintf(stderr, "gemm: fused skinny launches %llu\n", skinny_dispatches_);
    }
    if (vram_audit_enabled() && peak_scratch_bytes_ > 0) {
        std::fprintf(stderr, "[vram-audit] gemm: peak_scratch=%.1f MiB (idle=%.1f MiB, ws_cap=%.1f MiB)\n",
                     peak_scratch_bytes_ / 1048576.0, scratch_bytes() / 1048576.0, ws_cap_bytes_ / 1048576.0);
    }
    if (h_ && ws_buf_.p) (void) rocblas_set_workspace((rocblas_handle) h_, nullptr, 0);
    if (h_) rocblas_destroy_handle((rocblas_handle) h_);
    for (int i = 0; i < 2; ++i) { (void) hipEventDestroy(ev_dq_[i]); (void) hipEventDestroy(ev_mm_[i]); }
    if (sdq_) (void) hipStreamDestroy(sdq_);
}

size_t Gemm::Grp::bytes() const {
    const int64_t Nt = N(), K = w[0]->L.K;
    if (!i8) return (size_t) Nt * K * 2;
    if (v3) return (size_t) Nt * K + (mn ? (size_t) Nt * (K / 16) * 4 : 0) + (size_t) Nt * (K / 16) + (size_t) Nt * (K / 256) * 4 +
                   (size_t) Nt * (K / 256 + 1) * 4;
    return (size_t) Nt * K + (size_t) Nt * (K / 32) * sp * 4 + (mn ? (size_t) Nt * (K / 16) * 4 : 0);
}

void Gemm::dq_group(const Grp & g, void * dst, bool trans, hipStream_t s) {
    const int64_t Nt = g.N(), K = g.w[0]->L.K;
    if (g.i8 && g.v3) {   // [wq Nt x K][wm Nt x K/16 f32 (affine only)][wsi Nt x K/16 i8][wsd Nt x K/256][wr Nt x (K/256 + 1)]
        int8_t * wq = (int8_t *) dst;
        float * wm = (float *) (wq + (size_t) Nt * K);
        int8_t * wsi = (int8_t *) (wm + (g.mn ? (size_t) Nt * (K / 16) : 0));
        float * wsd = (float *) (wsi + (size_t) Nt * (K / 16)), * wr = wsd + (size_t) Nt * (K / 256);
        int64_t c = 0;
        for (int j = 0; j < g.n; ++j) {
            dq8(*g.w[j], wq + (size_t) c * K, nullptr, g.mn ? wm + (size_t) c * (K / 16) : nullptr, 2, s, wsi + (size_t) c * (K / 16),
                wsd + (size_t) c * (K / 256));
            c += g.w[j]->L.N;
        }
        gemm_i8_wr(wsd, wr, (int) Nt, (int) (K / 256), s);
        return;
    }
    if (g.i8) {   // [wq Nt x K][ws Nt x K/32 sp][wm Nt x K/16]
        int8_t * wq = (int8_t *) dst;
        float * ws = (float *) (wq + (size_t) Nt * K), * wm = g.mn ? ws + (size_t) Nt * (K / 32) * g.sp : nullptr;
        int64_t c = 0;
        for (int j = 0; j < g.n; ++j) {
            dq8(*g.w[j], wq + (size_t) c * K, ws + (size_t) c * (K / 32) * g.sp, wm ? wm + (size_t) c * (K / 16) : nullptr, g.sp, s);
            c += g.w[j]->L.N;
        }
        return;
    }
    int64_t c = 0;
    for (int j = 0; j < g.n; ++j) {
        dq_f16(*g.w[j], 0, (__half *) dst + (trans ? c : c * K), trans, s, trans ? Nt : 0);
        c += g.w[j]->L.N;
    }
}

// slot i & 1 <- group i of the schedule, on the dequant stream, once GEMM i - 2 (the slot's last reader) is done
void Gemm::prefetch(int i) {
    if (!pipe_ || i >= (int) sched_.size()) return;
    const int s = i & 1;
    const Grp & g = sched_[i];
    if (g.q8v || g.fused) return;   // read in place: nothing to dequantise; caller prefetches i + 1 when it runs
    const size_t bytes = g.bytes();
    if (slot_[s].n < bytes) {   // grow: both streams idle first
        G9_CK(hipStreamSynchronize(st_)); G9_CK(hipStreamSynchronize(sdq_));
        slot_[s].alloc(bytes);
        note_scratch();
    }
    G9_CK(hipStreamWaitEvent(sdq_, ev_mm_[s], 0));
    dq_group(g, slot_[s].p, true, sdq_);
    G9_CK(hipEventRecord(ev_dq_[s], sdq_));
    slot_mat_[s] = g; slot_pos_[s] = i;
}

const void * Gemm::take(const Grp & g, bool trans, int & slot) {
    const int i = pos_++;
    cur_.push_back(g);
    slot = -1;
    if (pipe_ && trans && !off_ && slot_pos_[i & 1] == i && slot_mat_[i & 1] == g) {   // prefetched
        slot = i & 1;
        G9_CK(hipStreamWaitEvent(st_, ev_dq_[slot], 0));
        prefetch(i + 1);
        return slot_[slot].p;
    }
    // off the schedule (first chunk, or a different order): dequantise here into slot 0, no more prefetch this chunk
    if (!off_) { off_ = true; if (pipe_ && sdq_) G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
    grow_buf(slot_[0], g.bytes(), st_);
    dq_group(g, slot_[0].p, trans, st_);
    return slot_[0].p;
}

void Gemm::begin() {
    if (!cur_.empty()) sched_ = cur_;   // the order the last chunk ran its matmuls in
    cur_.clear(); pos_ = 0; off_ = false;
    slot_mat_[0] = slot_mat_[1] = Grp(); slot_pos_[0] = slot_pos_[1] = -1;
    prefetch(0);
}

static bool gemm_i8on();

void Gemm::run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt) {
#ifdef G9_GFX900
    const bool skinny_ok = skinny_force_ || !gemm_i8on() || int8_path(W);
#else
    const bool skinny_ok = skinny_force_ || int8_path(W);
#endif
    if (ldo != W.L.N && ldo >= W.L.N && skinny_ && !xjoin && skinny_ok) {
        const auto route = gemm_skinny_route(W.L, ldx, nt, skinny_force_);
        if (route != GemmSkinnyRoute::None) {
            gemm_skinny_run(W, x, ldx, out, ldo, nt, route, st_);
            ++skinny_dispatches_;
            return;
        }
    }
    if (ldo != W.L.N) throw std::runtime_error("gemm: ldo != N");
    const DevMat * w1 = &W;
    run_multi(&w1, 1, x, ldx, &out, nt);
}

// the int8 GEMM (k_mmq / k_mmq3) needs v_dot4_i32_i8 to be fast. gfx900 (MI25) has no dot instructions (g9_dot.h emulates
// them at ~3 ALU ops a byte), but it has packed fp16 FMA, so there the default is the fp16 dequant + rocBLAS path.
// G9_GEMM_I8=1 / 0 forces either. Row-split prefill without the int8 path falls back to the float join (rs_out_i8).
static bool gemm_i8_default() {
    int dev = 0;
    hipDeviceProp_t pr;
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&pr, dev) != hipSuccess) return true;
    return strncmp(pr.gcnArchName, "gfx900", 6) != 0;
}
static bool gemm_i8on() {
    static const bool v = [] {
        const char * e = getenv("G9_GEMM_I8");
        if (e && *e) return strcmp(e, "0") != 0;
        return gemm_i8_default();
    }();
    return v;
}
// G9_GEMM_F16: the matmuls' products and sums in fp16 (v_pk_fma_f16: two a lane and clock) instead of fp32 (v_mad_mix: one), for
// K <= the value. 1: every K, 0: off. On by default on gfx900 only, the one measured (the others mostly run the int8 path).
#ifdef G9_GFX900
static constexpr long GEMM_F16 = 4096, GEMM_KC = 1024;
#else
static constexpr long GEMM_F16 = 0, GEMM_KC = 0;
#endif
static bool gemm_f16(int64_t K) {
    static const long v = getenv("G9_GEMM_F16") ? atol(getenv("G9_GEMM_F16")) : GEMM_F16;
    return v == 1 || K <= v;
}
// G9_GEMM_KC: a matmul too long for that: fp16 GEMMs of this many k each, their outputs added in fp32 (0: one fp32 GEMM)
static int64_t gemm_kc() {
    static const long v = getenv("G9_GEMM_KC") ? atol(getenv("G9_GEMM_KC")) : GEMM_KC;
    return v;
}
// G9_GEMM_HK=0: those through rocBLAS, a call a chunk, not k_gemm_hk
static bool gemm_hk(int64_t N, int64_t kc) {
    static const bool v = !getenv("G9_GEMM_HK") || atoi(getenv("G9_GEMM_HK")) != 0;
    return v && N % 2 == 0 && N <= 1024 && kc % 32 == 0;
}
// G9_GEMM_KCG: those pieces for a group of matrices too (gate + up, q + k + v); 0: a group that long is one fp32 GEMM
static bool gemm_kcg() {
    static const bool v = !getenv("G9_GEMM_KCG") || atoi(getenv("G9_GEMM_KCG")) != 0;
    return v;
}
// run_multi's Tensile solution: G9_GEMM_NN_SOL only when it is set (no gain measured on Qwen4 or Qwen3.8-27B). run_multi_h (Muse Glimmer)
// has its own default, gemm_nn_sol_h
static int gemm_nn_sol_multi() {
    static const int v = getenv("G9_GEMM_NN_SOL") ? atoi(getenv("G9_GEMM_NN_SOL")) : 0;
    return v;
}
// fp16 C[nt][N] = x[nt][K] . W[K][N], ldx between x's rows, on the Tensile solution of G9_GEMM_NN_SOL if set, else on rocBLAS's own
// choice. rocBLAS checks a forced solution against the shape (canSolve) and launches nothing when it does not fit, so what is
// remembered is the shape, not a global "off": both cards of a split then take the same kernel for the same matmul.
static void gemm16_nn(rocblas_handle h, int64_t N, int nt, int64_t K, const __half * w, const __half * x, int64_t ldx, void * o) {
    const uint16_t ah = 0x3C00, bh = 0;
    auto call = [&](rocblas_gemm_algo algo, int sol) {
        return rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &ah, w,
            rocblas_datatype_f16_r, (rocblas_int) N, x, rocblas_datatype_f16_r, (rocblas_int) ldx, &bh, o, rocblas_datatype_f16_r, (rocblas_int) N,
            o, rocblas_datatype_f16_r, (rocblas_int) N, rocblas_datatype_f16_r, algo, sol, 0);
    };
    const int sol = gemm_nn_sol_multi();
    if (sol > 0 && nt >= 64 && (nt & 3) == 0 && N >= 2048) {   // N = 1024: the solution is slower than rocBLAS's choice (0.85)
        static std::mutex mu;
        static std::set<std::tuple<int64_t, int, int64_t>> bad;
        const auto key = std::make_tuple(N, nt, K);
        bool ok;
        { std::lock_guard<std::mutex> lk(mu); ok = !bad.count(key); }
        if (ok) {
            if (call(rocblas_gemm_algo_solution_index, sol) == rocblas_status_success) return;
            std::lock_guard<std::mutex> lk(mu);
            bad.insert(key);
        }
    }
    G9_RB(call(rocblas_gemm_algo_standard, 0));
}
bool Gemm::int8_path(const DevMat & W) { return gemm_i8on() && W.L.K % 128 == 0 && dq8_supported(W.L.type); }

void Gemm::run_multi(const DevMat * const * W, int nw, const float * x, int64_t ldx, float * const * out, int nt) {
    if (nw < 1 || nw > 4) throw std::runtime_error("gemm: 1 .. 4 matrices");
    Grp g; g.n = nw;
    g.i8 = gemm_i8on() && W[0]->L.K % 128 == 0;
    for (int j = 0; j < nw; ++j) {
        g.w[j] = W[j];
        if (W[j]->L.K != W[0]->L.K) throw std::runtime_error("gemm: K differs in a group");
        g.i8 = g.i8 && dq8_supported(W[j]->L.type);
    }
    // Benchmark controls can force a route. Normal dispatch admits the
    // entire group against the crossover table before any launch.
#ifdef G9_GFX900
    const bool skinny_ok = skinny_force_ || !gemm_i8on() || g.i8;
#else
    const bool skinny_ok = skinny_force_ || g.i8;
#endif
    if (skinny_ && !xjoin && skinny_ok) {
        GemmSkinnyRoute routes[4];
        bool supported = true;
        for (int j = 0; j < nw; ++j) {
            routes[j] = gemm_skinny_route(W[j]->L, ldx, nt, skinny_force_);
            supported &= routes[j] != GemmSkinnyRoute::None;
        }
        if (supported) {
            for (int j = 0; j < nw; ++j) gemm_skinny_run(*W[j], x, ldx, out[j], W[j]->L.N, nt, routes[j], st_);
            skinny_dispatches_ += nw;
            return;
        }
    }
    if (g.i8)
        for (int j = 0; j < nw; ++j) { if (dq8_s16(W[j]->L)) g.sp = 2; if (dq8_min(W[j]->L)) g.mn = true; }
    static const bool v3on = !(getenv("G9_GEMM_V3") && !strcmp(getenv("G9_GEMM_V3"), "0"));   // per-16 groups on k_mmq3
    if (g.i8 && g.sp == 2 && v3on) {
        g.v3 = true;
        for (int j = 0; j < nw; ++j) g.v3 = g.v3 && dq8_v3(W[j]->L);
    }
    static const bool q8von = !(getenv("G9_MMQ_Q8V") && !strcmp(getenv("G9_MMQ_Q8V"), "0"));   // Q8_0 v4 read in k_mmq
    if (g.i8 && !g.v3 && g.sp == 1 && !g.mn && q8von) {
        g.q8v = true;
        for (int j = 0; j < nw; ++j) {
            const V4Layout & L = W[j]->L;
            g.q8v = g.q8v && L.type == GGML_TYPE_Q8_0 && !L.row && L.g == 2 && L.W == 17 && L.rem == 0 && L.K % 128 == 0;
        }
    }
    const int64_t N = g.N(), K = W[0]->L.K;
    static const bool f32out = getenv("G9_GEMM_OUT") && !strcmp(getenv("G9_GEMM_OUT"), "f32");
    static const bool notrans = getenv("G9_GEMM_NT") != nullptr;   // weights [N][K] (T, N GEMM) instead of [K][N] (N, N)
    if (f32out && nw > 1) throw std::runtime_error("gemm: G9_GEMM_OUT=f32 with a group");
    if (g.i8) { run_i8(g, x, ldx, out, nt); return; }
    if (xjoin) throw std::runtime_error("gemm: a split input needs the int8 path");
    if (fused_) {
        bool ok = true;
        for (int j = 0; j < nw; ++j) ok = ok && gemm_f16_fused_supported(W[j]->L);
        if (ok) {
            g.fused = true;
            hipEvent_t e0 = nullptr, e2 = nullptr;
            if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
            const int i = pos_++;
            cur_.push_back(g);
            if (pipe_ && !off_ && i < (int) sched_.size() && sched_[i] == g) prefetch(i + 1);
            else if (!off_ && slot_pos_[i & 1] == i) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
            void * out_ptrs[4];
            int64_t ldos[4];
            for (int j = 0; j < nw; ++j) { out_ptrs[j] = out[j]; ldos[j] = W[j]->L.N; }
            gemm_f16_fused_run(false, W, nw, x, ldx, out_ptrs, ldos, nt, 0, st_);
            if (prof_) {
                G9_CK(hipEventRecord(e2, st_)); G9_CK(hipEventSynchronize(e2));
                float t2; G9_CK(hipEventElapsedTime(&t2, e0, e2));
                mm_ms += t2;
                (void) hipEventDestroy(e0); (void) hipEventDestroy(e2);
            }
            return;
        }
    }
    ensure_workspace();
    grow_buf(xh_, (size_t) nt * K * 2, st_);
    if (!f32out) grow_buf(oh_, (size_t) nt * N * 2, st_);
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
    const int64_t nx = (int64_t) nt * K;
    if (pf_fast() && K % 4 == 0 && nt <= 65535) k_f2h4<<<dim3((unsigned) ((K + 1023) / 1024), (unsigned) nt), 256, 0, st_>>>(x, ldx, xh_.as<__half>(), K, (int) K);
    else k_f2h<<<(unsigned) ((nx + 255) / 256), 256, 0, st_>>>(x, ldx, xh_.as<__half>(), K, nx);
    int slot = -1;
    const void * wp = take(g, !notrans, slot);
    if (prof_) G9_CK(hipEventRecord(e1, st_));
    const float a = 1.0f, b = 0.0f;
    const rocblas_operation opA = notrans ? rocblas_operation_transpose : rocblas_operation_none;
    const rocblas_int lda = notrans ? (rocblas_int) K : (rocblas_int) N;
    rocblas_handle h = (rocblas_handle) h_;
    if (f32out)
        G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &a, wp, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, &b, out[0], rocblas_datatype_f32_r, (rocblas_int) N, out[0], rocblas_datatype_f32_r,
            (rocblas_int) N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    else if (const int64_t kc = gemm_kc(); kc > 0 && !gemm_f16(K) && K > kc && K % kc == 0 && (nw == 1 || gemm_kcg()) && !notrans) {
        const int nc = (int) (K / kc);
        const int64_t ps = (int64_t) nt * N;
        if (nw == 1) grow_buf(oh_, (size_t) nc * ps * 2, st_);
        if (nw > 1) {
            SplitOut so{};
            so.n = nw; so.c0[0] = 0;
            for (int j = 0; j < nw; ++j) { so.y[j] = out[j]; so.c0[j + 1] = so.c0[j] + W[j]->L.N; }
            for (int c = 0; c < nc; ++c) {
                gemm16_nn(h, N, nt, kc, (const __half *) wp + c * kc * N, xh_.as<__half>() + c * kc, K, oh_.p);
                k_h2f_acc<<<(unsigned) ((ps + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, so, ps, c > 0);
            }
        }
        else if (gemm_hk(N, kc)) k_gemm_hk<<<dim3((unsigned) ((N + 95) / 96), (unsigned) ((nt + 63) / 64), (unsigned) nc), 256, 0, st_>>>((const __half *) wp, xh_.as<__half>(), (int) N, (int) K, nt, (int) kc, oh_.as<__half>());
        else for (int c = 0; c < nc; ++c)
            gemm16_nn(h, N, nt, kc, (const __half *) wp + c * kc * N, xh_.as<__half>() + c * kc, K, oh_.as<__half>() + c * ps);
        if (nw == 1) k_h2f_sum<<<(unsigned) ((ps + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), ps, nc, out[0], ps);
    }
    else {
        const uint16_t ah = 0x3C00, bh = 0;   // 1, 0 in fp16: rocBLAS reads alpha and beta in the compute type
        const bool f16c = gemm_f16(K);
        const void * pa = f16c ? (const void *) &ah : &a, * pb = f16c ? (const void *) &bh : &b;
        if (f16c && !notrans) gemm16_nn(h, N, nt, K, (const __half *) wp, xh_.as<__half>(), K, oh_.p);
        else G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, pa, wp, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, pb, oh_.p, rocblas_datatype_f16_r, (rocblas_int) N, oh_.p, rocblas_datatype_f16_r,
            (rocblas_int) N, f16c ? rocblas_datatype_f16_r : rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        const int64_t no = (int64_t) nt * N;
        bool f4 = pf_fast() && nt <= 65535;
        for (int j = 0; j < nw; ++j) f4 = f4 && W[j]->L.N % 4 == 0;
        if (f4) {
            int64_t c = 0;
            for (int j = 0; j < nw; ++j) {
                const int64_t Nj = W[j]->L.N;
                k_h2f4<<<dim3((unsigned) ((Nj + 1023) / 1024), (unsigned) nt), 256, 0, st_>>>(oh_.as<__half>() + c, N, out[j], Nj, (int) Nj);
                c += Nj;
            }
        } else if (nw == 1) k_h2f<<<(unsigned) ((no + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, out[0], N, no);
        else {
            SplitOut so{};
            so.n = nw; so.c0[0] = 0;
            for (int j = 0; j < nw; ++j) { so.y[j] = out[j]; so.c0[j + 1] = so.c0[j] + W[j]->L.N; }
            k_h2f_split<<<(unsigned) ((no + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, so, no);
        }
    }
    // slot 0 on the off path too: a later prefetch into it (the next chunk's begin) must wait for this read
    G9_CK(hipEventRecord(ev_mm_[slot >= 0 ? slot : 0], st_));
    if (prof_) {
        G9_CK(hipEventRecord(e2, st_)); G9_CK(hipEventSynchronize(e2));
        float t1, t2; G9_CK(hipEventElapsedTime(&t1, e0, e1)); G9_CK(hipEventElapsedTime(&t2, e1, e2));
        dq_ms += t1; mm_ms += t2;
        (void) hipEventDestroy(e0); (void) hipEventDestroy(e1); (void) hipEventDestroy(e2);
    }
}


// gfx900 (ROCm 6.3.4): Tensile NN solution 603980426 hits 18.2-20+ TF across ffngu/ffndn/qkvg/Wo with zero transpose
// (ABBA pp1024 on dual MI25s: 559.5 tok/s uncapped vs 546.5 tok/s capped at 16384). G9_GEMM_NN_MAXN caps N if set (>0; 0: any).
static int gemm_nn_sol_h() {
#ifdef G9_GFX900
    static const int v = getenv("G9_GEMM_NN_SOL") ? atoi(getenv("G9_GEMM_NN_SOL")) : 603980426;
#else
    static const int v = getenv("G9_GEMM_NN_SOL") ? atoi(getenv("G9_GEMM_NN_SOL")) : 0;
#endif
    return v;
}
static bool gemm_nn_width(int64_t N) {
    static const long mx = getenv("G9_GEMM_NN_MAXN") ? atol(getenv("G9_GEMM_NN_MAXN")) : 0;
    return mx <= 0 || N <= mx;
}
// the shapes rocBLAS refused that solution for (it launched nothing): only they fall back. The two ranks' threads share it
struct NnRefused {
    std::mutex mu;
    std::set<std::tuple<int64_t, int, int64_t>> s;
    bool has(int64_t N, int nt, int64_t K) { std::lock_guard<std::mutex> l(mu); return s.count(std::make_tuple(N, nt, K)) != 0; }
    void add(int64_t N, int nt, int64_t K) { std::lock_guard<std::mutex> l(mu); s.insert(std::make_tuple(N, nt, K)); }
};
static NnRefused g_nn_refused;

bool Gemm::wants_nt_h(int64_t N, int64_t K, int nt) {
#ifdef G9_GFX900
    static const int btrans_def = 1;
#else
    static const int btrans_def = 0;
#endif
    static const int btrans_env = getenv("G9_GEMM_BTRANS") ? atoi(getenv("G9_GEMM_BTRANS")) : btrans_def;
    const bool f16c = gemm_f16(K);
    if (!f16c || (nt & 3) != 0) return false;
    // N past G9_GEMM_NN_MAXN stays on NN too (rocBLAS's own choice); a shape the solution was refused for may go NT
    if (btrans_env != 2 && gemm_nn_sol_h() > 0 && !g_nn_refused.has(N, nt, K)) return false;
    return btrans_env == 2 || (btrans_env == 1 && nt >= 32 && N <= 20480 && (nt <= 1536 || N > 12288) && !(K <= 2048 && nt >= 1024));
}

void Gemm::run_h(const DevMat & W, const void * x, void * out, int nt, bool x_trans) {
    const DevMat * w1 = &W;
    run_multi_h(&w1, 1, x, out, nt, x_trans);
}

void Gemm::run_multi_h(const DevMat * const * W, int nw, const void * x, void * out, int nt, bool x_trans) {
    if (nw < 1 || nw > 4) throw std::runtime_error("gemm: 1 .. 4 matrices");
    Grp g; g.n = nw;
    for (int j = 0; j < nw; ++j) {
        g.w[j] = W[j];
        if (W[j]->L.K != W[0]->L.K) throw std::runtime_error("gemm: K differs in a group");
    }
    const int64_t N = g.N(), K = W[0]->L.K, ps = (int64_t) nt * N;
    if (fused_) {
        bool ok = true;
        for (int j = 0; j < nw; ++j) ok = ok && gemm_f16_fused_supported(W[j]->L);
        if (ok) {
            g.fused = true;
            const int i = pos_++;
            cur_.push_back(g);
            if (pipe_ && !off_ && i < (int) sched_.size() && sched_[i] == g) prefetch(i + 1);
            else if (!off_ && slot_pos_[i & 1] == i) { off_ = true; G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
            void * out_ptrs[4];
            int64_t ldos[4];
            int64_t col = 0;
            for (int j = 0; j < nw; ++j) {
                out_ptrs[j] = (__half *) out + col;
                ldos[j] = N;
                col += W[j]->L.N;
            }
            gemm_f16_fused_run(true, W, nw, x, x_trans ? nt : K, out_ptrs, ldos, nt, x_trans ? 1 : 0, st_);
            return;
        }
    }
    ensure_workspace();
    int slot = -1;
    const __half * wp = (const __half *) take(g, true, slot), * xh = (const __half *) x;
    const uint16_t ah = 0x3C00, bh = 0;
    const float a = 1.0f, b = 0.0f;
    const int64_t kc = gemm_kc();
    const bool f16c = gemm_f16(K), ch = !f16c && kc > 0 && K > kc && K % kc == 0 && nw == 1;
    const int nc = ch ? (int) (K / kc) : 1;
    const int64_t kk = K / nc;
    bool ran_nn_sol = false;
    const int nn_sol = gemm_nn_sol_h();
    if (!ch && f16c && !x_trans && nn_sol > 0 && gemm_nn_width(N) && nt >= 64 && (nt & 3) == 0 && !g_nn_refused.has(N, nt, K) && !wants_nt_h(N, K, nt)) {
        const rocblas_status st_sol = rocblas_gemm_ex((rocblas_handle) h_, rocblas_operation_none, rocblas_operation_none,
            (rocblas_int) N, nt, (rocblas_int) K, &ah, wp, rocblas_datatype_f16_r, (rocblas_int) N, xh, rocblas_datatype_f16_r, (rocblas_int) K,
            &bh, out, rocblas_datatype_f16_r, (rocblas_int) N, out, rocblas_datatype_f16_r, (rocblas_int) N,
            rocblas_datatype_f16_r, rocblas_gemm_algo_solution_index, nn_sol, 0);
        if (st_sol == rocblas_status_success) ran_nn_sol = true;
        else g_nn_refused.add(N, nt, K);   // not for this shape (or this ROCm / GPU): it falls back below, the others keep it
    }
    const bool use_nt = !ran_nn_sol && !ch && (x_trans || wants_nt_h(N, K, nt));
    if (ch) grow_buf(oh_, (size_t) nc * ps * 2, st_);
    if (ran_nn_sol) {
        // already executed above
    } else if (use_nt) {
        const void * xb = xh;
        if (!x_trans) {
            grow_buf(xh_, (size_t) nt * K * 2, st_);
            h_trans(xh, xh_.p, nt, (int) K, st_);
            xb = xh_.p;
        }
        G9_RB(rocblas_gemm_ex((rocblas_handle) h_, rocblas_operation_none, rocblas_operation_transpose, (rocblas_int) N, nt, (rocblas_int) K,
            &ah, wp, rocblas_datatype_f16_r, (rocblas_int) N, xb, rocblas_datatype_f16_r, nt,
            &bh, out, rocblas_datatype_f16_r, (rocblas_int) N, out, rocblas_datatype_f16_r, (rocblas_int) N,
            rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0));
    } else if (ch && gemm_hk(N, kc)) k_gemm_hk<<<dim3((unsigned) ((N + 95) / 96), (unsigned) ((nt + 63) / 64), (unsigned) nc), 256, 0, st_>>>(wp, xh, (int) N, (int) K, nt, (int) kc, oh_.as<__half>());
    else for (int c = 0; c < nc; ++c) {
        void * o = ch ? oh_.as<__half>() + c * ps : (__half *) out;
        const bool h16 = f16c || ch;
        G9_RB(rocblas_gemm_ex((rocblas_handle) h_, rocblas_operation_none, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) kk,
            h16 ? (const void *) &ah : &a, wp + c * kk * N, rocblas_datatype_f16_r, (rocblas_int) N, xh + c * kk, rocblas_datatype_f16_r, (rocblas_int) K,
            h16 ? (const void *) &bh : &b, o, rocblas_datatype_f16_r, (rocblas_int) N, o, rocblas_datatype_f16_r, (rocblas_int) N,
            h16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    }
    if (ch) k_h2h_sum<<<(unsigned) ((ps + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), ps, nc, (__half *) out, ps);
    G9_CK(hipEventRecord(ev_mm_[slot >= 0 ? slot : 0], st_));
}

void Gemm::run_i8(const Grp & g, const float * x, int64_t ldx, float * const * out, int nt) {
    const int64_t N = g.N(), K = g.w[0]->L.K;
    const size_t xqb = (size_t) nt * K, xdb = (size_t) nt * (K / 32) * 4, xsb = g.mn ? (size_t) nt * (K / 16) * 4 : 0;
    grow_buf(qx_, xqb + xdb + xsb + 64, st_);
    int8_t * xq = qx_.as<int8_t>();
    float * xd = (float *) (xq + xqb), * xs = g.mn ? (float *) ((uint8_t *) xd + xdb) : nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
    const int64_t nb = (int64_t) nt * (K / 32);
    if (xjoin) {
        grow_buf(qh_, (xqb + xdb + xsb) / 2 + 64, st_);
        int8_t * hq = qh_.as<int8_t>();
        float * hd = (float *) (hq + xqb / 2), * hs = g.mn ? (float *) ((uint8_t *) hd + xdb / 2) : nullptr;
        gemm_i8_qx(x, K / 2, K / 2, nb / 2, hq, hd, hs, st_);
        const int nr = (int) (nt * (K / 2 / xj_kd));
        xjoin(hq, xq, xj_kd / 4, nr);
        xjoin(hd, xd, xj_kd / 32, nr);
        if (g.mn) xjoin(hs, xs, xj_kd / 16, nr);
    } else
    gemm_i8_qx(x, ldx, K, nb, xq, xd, xs, st_);
    const int i = pos_++;
    cur_.push_back(g);
    const void * wp = nullptr;
    int slot = -1;
    if (g.q8v) {   // no slot: matmul i + 1's weights may go into slot (i + 1) & 1 now (its last reader, i - 1, is queued)
        if (pipe_ && !off_ && i < (int) sched_.size() && sched_[i] == g) prefetch(i + 1);
    } else if (pipe_ && !off_ && slot_pos_[i & 1] == i && slot_mat_[i & 1] == g) {   // prefetched
        slot = i & 1;
        G9_CK(hipStreamWaitEvent(st_, ev_dq_[slot], 0));
        wp = slot_[slot].p;
        prefetch(i + 1);
    } else {
        if (!off_) { off_ = true; if (pipe_ && sdq_) G9_CK(hipStreamSynchronize(sdq_)); slot_pos_[0] = slot_pos_[1] = -1; }
        grow_buf(slot_[0], g.bytes(), st_);
        dq_group(g, slot_[0].p, true, st_);
        wp = slot_[0].p;
    }
    if (prof_) G9_CK(hipEventRecord(e1, st_));
    const int8_t * wq = (const int8_t *) wp;
    const float * ws = wq ? (const float *) (wq + (size_t) N * K) : nullptr, * wm = !ws || g.v3 ? ws : ws + (size_t) N * (K / 32) * g.sp;
    Q8Src q8{};
    if (g.q8v) {
        q8.n = g.n; q8.c0[0] = 0;
        for (int j = 0; j < g.n; ++j) { q8.base[j] = g.w[j]->mat(0); q8.rg_bytes[j] = g.w[j]->L.rg_bytes; q8.c0[j + 1] = q8.c0[j] + g.w[j]->L.N; }
    }
    SplitOut so{};
    so.n = g.n; so.c0[0] = 0;
    for (int j = 0; j < g.n; ++j) { so.y[j] = out[j]; so.c0[j + 1] = so.c0[j] + g.w[j]->L.N; }
    static const bool ld = !(getenv("G9_MMQ_LD") && !strcmp(getenv("G9_MMQ_LD"), "0"));     // slice loads in flight
    static const int swz = !(getenv("G9_MMQ_SWZ") && !strcmp(getenv("G9_MMQ_SWZ"), "0"));   // token tiles fastest
    const unsigned gx = (unsigned) ((N + 127) / 128), gy = (unsigned) ((nt + 63) / 64);
    const dim3 gr = swz ? dim3(gx * gy) : dim3(gx, gy);
    // split-K (k_mmq only): tune gks (type/NxK), else G9_GEMM_KS (1 = off), else double ks while the grid is under two
    // rounds of resident blocks (2 a CU) and each split keeps >= 2 k-steps of 128
    int ks = 1, kc = (int) K;
    if (!g.v3) {
        static const int ks_env = getenv("G9_GEMM_KS") ? atoi(getenv("G9_GEMM_KS")) : -1;
        static int slots = 0;
        if (!slots) { int dev = 0, cu = 60; (void) hipGetDevice(&dev); (void) hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev); slots = 2 * cu; }
        int64_t Nf = 0;   // the whole matrices' rows (row split: a cut one sums in the same order)
        for (int j = 0; j < g.n; ++j) Nf += g.w[j]->L.Nf();
        const int64_t gf = (Nf + 127) / 128;
        const int nsl = (int) (K / 128), tk = tune_get(TUNE_GKS, g.w[0]->L.type, Nf, K);
        if (tk >= 1) ks = tk;
        else if (ks_env >= 1) ks = ks_env;
        else while (gf * gy * ks < 2 * slots && ks < 16 && nsl / (2 * ks) >= 2) ks *= 2;
        ks = std::max(1, std::min(ks, std::min(nsl, 16)));
        if (ks > 1) { const int spl = (nsl + ks - 1) / ks; kc = spl * 128; ks = (nsl + spl - 1) / spl; }
    }
    float * part = nullptr;
    if (ks > 1) { grow_buf(part_, (size_t) ks * nt * N * 4, st_); part = part_.as<float>(); }
    const dim3 grk(gr.x, gr.y, (unsigned) ks);
    if (g.v3) {
        const int8_t * wsi = (const int8_t *) (ws + (g.mn ? (size_t) N * (K / 16) : 0));
        const float * wr = (const float *) (wsi + (size_t) N * (K / 16)) + (size_t) N * (K / 256);
        gemm_i8_mmq3(ld, gr, wq, wsi, wr, xq, xd, so, (int) N, (int) K, nt, swz, st_);
    } else if (g.q8v) {
        gemm_i8_mmq(1, true, true, grk, nullptr, nullptr, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8, st_);
    } else {
        gemm_i8_mmq(g.sp, ld, false, grk, wq, ws, xq, xd, so, (int) N, (int) K, nt, swz, kc, part, q8, st_);
    }
    if (part) gemm_i8_mmq_red(part, ks, (int) N, nt, so, st_);
    if (g.mn) {   // + sum_k16 wm[n][k16] xs[t][k16], per affine member
        ensure_workspace();
        rocblas_handle h = (rocblas_handle) h_;
        const float one = 1.0f;
        for (int j = 0; j < g.n; ++j) {
            if (!dq8_min(g.w[j]->L)) continue;
            const int Nj = (int) g.w[j]->L.N, K16 = (int) (K / 16);
            G9_RB(rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, Nj, nt, K16, &one, wm + (size_t) so.c0[j] * K16, K16,
                                xs, K16, &one, out[j], Nj));
        }
    }
    // slot 0 on the off path too: a later prefetch into it (the next chunk's begin) must wait for this read
    if (!g.q8v) G9_CK(hipEventRecord(ev_mm_[slot >= 0 ? slot : 0], st_));   // q8v read no slot
    if (prof_) {
        G9_CK(hipEventRecord(e2, st_)); G9_CK(hipEventSynchronize(e2));
        float t1, t2; G9_CK(hipEventElapsedTime(&t1, e0, e1)); G9_CK(hipEventElapsedTime(&t2, e1, e2));
        dq_ms += t1; mm_ms += t2;
        (void) hipEventDestroy(e0); (void) hipEventDestroy(e1); (void) hipEventDestroy(e2);
    }
}

// ---- prefill attention (ruby) ----
// qh[r][d], r = (tk - t0) * G + j: query head g * G + j of token tk
__global__ void k_attn_q2h(const float * __restrict__ q, __half * __restrict__ qh, int t0, int rows, int G, int g, int n_head, int hd) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * hd) return;
    const int r = (int) (i / hd), d = (int) (i % hd), tk = t0 + r / G, j = r % G;
    qh[i] = __float2half(q[((int64_t) tk * n_head + g * G + j) * hd + d]);
}
// row r: keys 0 .. pbase + tk; p = exp(s - max) / sum (fp16), 0 past the causal edge (up to nk)
__global__ void __launch_bounds__(256) k_attn_softmax(const float * __restrict__ S, __half * __restrict__ P, int nk, int pbase, int t0, int G) {
    __shared__ float red[4];
    const int r = blockIdx.x, t = threadIdx.x;
    const int nv = pbase + t0 + r / G + 1;
    const float * s = S + (int64_t) r * nk;
    __half * p = P + (int64_t) r * nk;
    float m = -INFINITY;
    for (int k = t; k < nv; k += 256) m = fmaxf(m, s[k]);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    if ((t & 63) == 0) red[t / 64] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float sum = 0.0f;
    for (int k = t; k < nv; k += 256) sum += expf(s[k] - m);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
    if ((t & 63) == 0) red[t / 64] = sum;
    __syncthreads();
    const float inv = 1.0f / (red[0] + red[1] + red[2] + red[3]);
    for (int k = t; k < nk; k += 256) p[k] = __float2half(k < nv ? expf(s[k] - m) * inv : 0.0f);
}
__global__ void k_attn_gate(const float * __restrict__ O, const float * __restrict__ gate, float * __restrict__ ao, int t0, int rows,
                            int G, int g, int n_head, int hd) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * hd) return;
    const int r = (int) (i / hd), d = (int) (i % hd), tk = t0 + r / G, j = r % G;
    const int64_t o = ((int64_t) tk * n_head + g * G + j) * hd + d;
    ao[o] = gate ? O[i] * (1.0f / (1.0f + expf(-gate[o]))) : O[i];   // no gate (plain attention): the output as is
}

// ---- FlashAttention-2 prefill (G9_PF_FA2): Muse Glimmer's k_gl_flash_attn (glimmer.hip) for heads of 256 and any group size.
// A block is 64 query rows of one kv head (row r = token * G + head of the group) against its own causal keys, 64 at a time: the
// scores, a running softmax and P . V all in LDS, so neither S nor P is ever written and nothing past the diagonal is computed.
// Products are v_pk_fma_f16 (two a lane and clock); the scores go to fp32 every 128 dimensions, P . V every 64 keys. 44 KB of LDS:
// one block a CU, 4 waves, so the keys and values are asked for one stage ahead.
#ifdef G9_GFX900
static __device__ __forceinline__ void fa_fma(uint32_t & c, uint32_t a0, uint32_t a1, uint32_t b) {   // c += a0 b.lo + a1 b.hi
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_pk_fma_f16 %0, %1, %3, %0 op_sel:[0,0,0] op_sel_hi:[1,0,1]\n\tv_pk_fma_f16 %0, %2, %3, %0 op_sel:[0,1,0] op_sel_hi:[1,1,1]" : "+&v"(c) : "v"(a0), "v"(a1), "v"(b));
#endif
}
constexpr int FA_HD = 256, FA_BR = 64, FA_BC = 64;
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(1)))
k_attn_fa2(const float * __restrict__ Q, const __half * __restrict__ K, const __half * __restrict__ V, const float * __restrict__ gate,
           float * __restrict__ ao, int nt, int pbase, int n_head, int G, int64_t kvrow, float scale) {
    constexpr int HD = FA_HD, BR = FA_BR, BC = FA_BC;
    __shared__ uint4 qs[HD / 2][16];   // 32 KB: [dimension pair][wave * 4 + b] = 4 rows
    __shared__ uint4 ps[BC / 2][16];   //  8 KB: [key pair][wave * 4 + b] = 4 rows
    __shared__ uint4 kvs[256];         //  4 KB: K as halves [32 dimensions][64 keys], then V [8 keys][256]
    const int tid = threadIdx.x, wv = tid >> 6, lane = tid & 63, a = lane & 15, b = lane >> 4, wb = wv * 4 + b;
    const int r0 = ((int) gridDim.x - 1 - (int) blockIdx.x) * BR, g = blockIdx.y, rows = G * nt;   // the blocks with the most keys first
    const __half * const Kg = K + (int64_t) g * HD, * const Vg = V + (int64_t) g * HD;
    auto qrow = [&](int gr) { return ((int64_t) (gr / G) * n_head + g * G + gr % G) * HD; };
    {
        const int rl = tid >> 4, c4 = tid & 15;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int gr = r0 + u * 16 + rl;
            const float4 * const q = (const float4 *) (Q + qrow(min(gr, rows - 1)));
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float4 v = q[e * 16 + c4];
                const int d2 = (e * 16 + c4) * 2, m = rl >> 2, w = u * 4 + (rl & 3);
                ((uint32_t *) &qs[d2][w])[m]     = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.x * scale, v.y * scale));
                ((uint32_t *) &qs[d2 + 1][w])[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v.z * scale, v.w * scale));
            }
        }
    }
    const int k_end = pbase + min(nt - 1, (r0 + BR - 1) / G) + 1;
    int hi[4];   // the last key of this lane's 4 rows
    float O[4][16], mr[4], lr[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        hi[m] = pbase + min(rows - 1, r0 + wv * 16 + b + 4 * m) / G;
        mr[m] = -3e30f; lr[m] = 0.0f;
#pragma unroll
        for (int d = 0; d < 16; ++d) O[m][d] = 0.0f;
    }
    constexpr float LOG2E = 1.4426950408889634f;
    const int kk = tid >> 2, kc = tid & 3, vk = tid >> 5, vc = tid & 31;
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    auto fk = [&](int k0, int d0) { return k0 + kk < k_end ? *(const uint4 *) (Kg + (int64_t) (k0 + kk) * kvrow + d0 + kc * 8) : z4; };
    auto fv = [&](int k) { return k + vk < k_end ? ((const uint4 *) (Vg + (int64_t) (k + vk) * kvrow))[vc] : z4; };
    uint4 kn = fk(0, 0);
#pragma clang loop unroll(disable)
    for (int k0 = 0; k0 < k_end; k0 += BC) {
        float s[4][4] = {};
        uint32_t as[2][4] = {};
        uint4 vn;
#pragma clang loop unroll(disable)
        for (int d0 = 0; d0 < HD; d0 += 32) {
            g9_lsync();
            uint16_t * const kh = (uint16_t *) kvs + kc * 512 + kk;
            kh[0]   = (uint16_t) kn.x; kh[64]  = (uint16_t) (kn.x >> 16); kh[128] = (uint16_t) kn.y; kh[192] = (uint16_t) (kn.y >> 16);
            kh[256] = (uint16_t) kn.z; kh[320] = (uint16_t) (kn.z >> 16); kh[384] = (uint16_t) kn.w; kh[448] = (uint16_t) (kn.w >> 16);
            g9_lsync();
            if (d0 + 32 < HD) kn = fk(k0, d0 + 32); else vn = fv(k0);
            const uint2 * const k2 = (const uint2 *) kvs + a;
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                const uint2 x0 = k2[2 * h * 16], x1 = k2[(2 * h + 1) * 16];
                const uint4 q = qs[(d0 >> 1) + h][wb];
                fa_fma(as[0][0], x0.x, x1.x, q.x); fa_fma(as[1][0], x0.y, x1.y, q.x);
                fa_fma(as[0][1], x0.x, x1.x, q.y); fa_fma(as[1][1], x0.y, x1.y, q.y);
                fa_fma(as[0][2], x0.x, x1.x, q.z); fa_fma(as[1][2], x0.y, x1.y, q.z);
                fa_fma(as[0][3], x0.x, x1.x, q.w); fa_fma(as[1][3], x0.y, x1.y, q.w);
            }
            if ((d0 & 127) == 96) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float2 u = __half22float2(__builtin_bit_cast(__half2, as[0][m])), v = __half22float2(__builtin_bit_cast(__half2, as[1][m]));
                    s[m][0] += u.x; s[m][1] += u.y; s[m][2] += v.x; s[m][3] += v.y;
                    as[0][m] = as[1][m] = 0u;
                }
            }
        }
        const int c0 = k0 + 4 * a;
        uint32_t pl[4], ph[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float mt = -3e30f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { if (c0 + j > hi[m]) s[m][j] = -3e30f; mt = fmaxf(mt, s[m][j]); }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 16));
            const float mo = mr[m], mn = fmaxf(mo, mt), corr = mo < -1e29f ? 0.0f : exp2f((mo - mn) * LOG2E);
            float e[4], ls = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { e[j] = s[m][j] > -1e29f ? exp2f((s[m][j] - mn) * LOG2E) : 0.0f; ls += e[j]; }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 16);
            lr[m] = lr[m] * corr + ls; mr[m] = mn;
#pragma unroll
            for (int d = 0; d < 16; ++d) O[m][d] *= corr;
            pl[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e[0], e[1])); ph[m] = __builtin_bit_cast(uint32_t, __floats2half2_rn(e[2], e[3]));
        }
        ps[2 * a][wb] = make_uint4(pl[0], pl[1], pl[2], pl[3]); ps[2 * a + 1][wb] = make_uint4(ph[0], ph[1], ph[2], ph[3]);
        uint32_t ov[8][4] = {};
#pragma clang loop unroll(disable)
        for (int k = 0; k < BC; k += 8) {
            g9_lsync();
            kvs[tid] = vn;
            g9_lsync();
            if (k + 8 < BC) vn = fv(k0 + k + 8); else kn = fk(k0 + BC, 0);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint4 p = ps[(k >> 1) + h][wb];
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint4 x0 = kvs[2 * h * 32 + 2 * a + c], x1 = kvs[(2 * h + 1) * 32 + 2 * a + c];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const uint32_t pm = m == 0 ? p.x : m == 1 ? p.y : m == 2 ? p.z : p.w;
                        fa_fma(ov[4 * c][m], x0.x, x1.x, pm); fa_fma(ov[4 * c + 1][m], x0.y, x1.y, pm);
                        fa_fma(ov[4 * c + 2][m], x0.z, x1.z, pm); fa_fma(ov[4 * c + 3][m], x0.w, x1.w, pm);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int n = 0; n < 8; ++n) { const float2 f = __half22float2(__builtin_bit_cast(__half2, ov[n][m])); O[m][2 * n] += f.x; O[m][2 * n + 1] += f.y; }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int gr = r0 + wv * 16 + b + 4 * m;
        if (gr >= rows) continue;
        const int64_t o = qrow(gr) + 16 * a;
        const float inv = 1.0f / lr[m];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float4 v = make_float4(O[m][4 * c] * inv, O[m][4 * c + 1] * inv, O[m][4 * c + 2] * inv, O[m][4 * c + 3] * inv);
            if (gate) {
                const float4 y = *(const float4 *) (gate + o + 4 * c);
                v.x *= 1.0f / (1.0f + expf(-y.x)); v.y *= 1.0f / (1.0f + expf(-y.y)); v.z *= 1.0f / (1.0f + expf(-y.z)); v.w *= 1.0f / (1.0f + expf(-y.w));
            }
            *(float4 *) (ao + o + 4 * c) = v;
        }
    }
}
static bool pf_fa2() {   // G9_PF_FA2 (default 1 on gfx900; G9_PF_FA2=0: off)
    static const bool v = [] {
        const char * e = getenv("G9_PF_FA2");
        return !e || !*e || atoi(e) != 0;
    }();
    return v;
}
#endif

void Gemm::attn(const float * q, const void * kc, const void * vc, const float * gate, float * ao, int nt, int pbase,
                int n_head, int n_head_kv, int hd, float scale) {
    const int G = n_head / n_head_kv;
    const int64_t L = (int64_t) n_head_kv * hd, nkmax = pbase + nt;
#ifdef G9_GFX900
    if (pf_fa2() && hd == FA_HD) {
        k_attn_fa2<<<dim3((unsigned) ((G * nt + FA_BR - 1) / FA_BR), (unsigned) n_head_kv), 256, 0, st_>>>(q, (const __half *) kc, (const __half *) vc, gate, ao, nt, pbase,
                                                                                                         n_head, G, L, scale);
        return;
    }
#endif
    ensure_workspace();
    static const size_t budget = (getenv("G9_ATTN_PF_MB") ? atoll(getenv("G9_ATTN_PF_MB")) : 512) << 20;   // S + P bytes
    int tb = (int) std::min<int64_t>(nt, std::max<int64_t>(1, (int64_t) (budget / ((size_t) G * nkmax * 6))));
    grow_buf(aq_, (size_t) G * tb * hd * 2, st_);
    grow_buf(as_, (size_t) G * tb * nkmax * 4, st_);
    grow_buf(ap_, (size_t) G * tb * nkmax * 2, st_);
    grow_buf(ao_, (size_t) G * tb * hd * 4, st_);
    rocblas_handle h = (rocblas_handle) h_;
    const float one = 1.0f, zero = 0.0f;
    for (int g = 0; g < n_head_kv; ++g)
        for (int t0 = 0; t0 < nt; t0 += tb) {
            const int t1 = std::min(nt, t0 + tb), rows = G * (t1 - t0);
            const int nk = pbase + t1;
            const int64_t nq = (int64_t) rows * hd;
            k_attn_q2h<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(q, aq_.as<__half>(), t0, rows, G, g, n_head, hd);
            // S[r][key] (column-major C(key, r)) = K(key, :) . Q(r, :)
            G9_RB(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, nk, rows, hd, &scale,
                (const __half *) kc + (int64_t) g * hd, rocblas_datatype_f16_r, (rocblas_int) L, aq_.p, rocblas_datatype_f16_r, hd,
                &zero, as_.p, rocblas_datatype_f32_r, nk, as_.p, rocblas_datatype_f32_r, nk, rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0));
            k_attn_softmax<<<rows, 256, 0, st_>>>(as_.as<float>(), ap_.as<__half>(), nk, pbase, t0, G);
            // O[r][d] (column-major C(d, r)) = sum_key V(key, d) P(r, key)
            G9_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, hd, rows, nk, &one,
                (const __half *) vc + (int64_t) g * hd, rocblas_datatype_f16_r, (rocblas_int) L, ap_.p, rocblas_datatype_f16_r, nk,
                &zero, ao_.p, rocblas_datatype_f32_r, hd, ao_.p, rocblas_datatype_f32_r, hd, rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0));
            k_attn_gate<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(ao_.as<float>(), gate, ao, t0, rows, G, g, n_head, hd);
        }
}

} // namespace g9
