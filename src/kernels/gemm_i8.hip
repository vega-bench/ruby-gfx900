// Int8 prefill GEMM translation unit: int8 weight dequant (k_q8w, dq8), activation quantisation (k_qx),
// int8 tiled GEMM (k_mmq, k_mmq3, k_mmq_red), and V3 superblock ratio prep (k_wr).
#include "gemm_common.cuh"

namespace g9 {

// ---- int8 weights (ruby): sub-block s (32 weights) of a ggml block -> q[32] (|q| <= 127), sc[2] (scale of weights
// 0-15, 16-31), mn[2] (added constant, affine types). w = sc * q + mn is ggml's value (same scale formula).
template <ggml_type T> struct DQ8;
#define G9_DQ8(T, S16, MIN) template <> struct DQ8<T> { static constexpr bool s16 = S16, mn = MIN; \
    static __device__ __forceinline__ void run(const uint8_t * b, int s, int * q, float * sc, float * mn_); }; \
    __device__ __forceinline__ void DQ8<T>::run(const uint8_t * b, int s, int * q, float * sc, float * mn_)

G9_DQ8(GGML_TYPE_Q8_0, false, false) { sc[0] = sc[1] = ldh(b); for (int j = 0; j < 32; ++j) q[j] = (int8_t) b[2 + j]; }
G9_DQ8(GGML_TYPE_Q4_0, false, false) {
    sc[0] = sc[1] = ldh(b);
    for (int j = 0; j < 16; ++j) { q[j] = (int) (b[2 + j] & 0xF) - 8; q[j + 16] = (int) (b[2 + j] >> 4) - 8; }
}
G9_DQ8(GGML_TYPE_Q4_1, false, true) {
    sc[0] = sc[1] = ldh(b); mn_[0] = mn_[1] = ldh(b + 2);
    for (int j = 0; j < 16; ++j) { q[j] = b[4 + j] & 0xF; q[j + 16] = b[4 + j] >> 4; }
}
G9_DQ8(GGML_TYPE_Q5_0, false, false) {
    sc[0] = sc[1] = ldh(b); const uint32_t qh = ld32(b + 2);
    for (int j = 0; j < 16; ++j) {
        q[j] = ((b[6 + j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16; q[j + 16] = ((b[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
    }
}
G9_DQ8(GGML_TYPE_Q5_1, false, true) {
    sc[0] = sc[1] = ldh(b); mn_[0] = mn_[1] = ldh(b + 2); const uint32_t qh = ld32(b + 4);
    for (int j = 0; j < 16; ++j) {
        q[j] = (b[8 + j] & 0xF) | (((qh >> j) << 4) & 0x10); q[j + 16] = (b[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10);
    }
}
G9_DQ8(GGML_TYPE_IQ4_NL, false, false) {
    sc[0] = sc[1] = ldh(b);
    for (int j = 0; j < 16; ++j) { q[j] = kvalues_iq4nl[b[2 + j] & 0xF]; q[j + 16] = kvalues_iq4nl[b[2 + j] >> 4]; }
}
G9_DQ8(GGML_TYPE_IQ4_XS, false, false) {
    const float d = ldh(b);
    const int ls = ((b[4 + s / 2] >> 4 * (s % 2)) & 0xF) | (((ld16(b + 2) >> 2 * s) & 3) << 4);
    sc[0] = sc[1] = d * (ls - 32);
    const uint8_t * qq = b + 8 + 16 * s;
    for (int j = 0; j < 16; ++j) { q[j] = kvalues_iq4nl[qq[j] & 0xF]; q[j + 16] = kvalues_iq4nl[qq[j] >> 4]; }
}
G9_DQ8(GGML_TYPE_Q2_K, true, true) {
    const float d = ldh(b + 80), mn = ldh(b + 82);
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    for (int h = 0; h < 2; ++h) {
        const uint8_t scb = b[8 * n + 2 * j4 + h];
        sc[h] = d * (scb & 0xF); mn_[h] = -(mn * (scb >> 4));
        const uint8_t * qq = b + 16 + 32 * n + 16 * h;
        for (int l = 0; l < 16; ++l) q[16 * h + l] = (qq[l] >> sh) & 3;
    }
}
G9_DQ8(GGML_TYPE_Q3_K, true, false) {
    const float dall = ldh(b + 108);
    uint32_t aux[4];
    aux[0] = ld32(b + 96); aux[1] = ld32(b + 100); const uint32_t tmp = ld32(b + 104);
    const uint32_t km1 = 0x03030303, km2 = 0x0f0f0f0f;
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    const int8_t * scs = (const int8_t *) aux;
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    const uint8_t m = (uint8_t) (1u << (4 * n + j4));
    for (int h = 0; h < 2; ++h) {
        sc[h] = dall * (scs[8 * n + 2 * j4 + h] - 32);
        const uint8_t * qq = b + 32 + 32 * n + 16 * h, * hm = b + 16 * h;
        for (int l = 0; l < 16; ++l) q[16 * h + l] = (int) ((qq[l] >> sh) & 3) - ((hm[l] & m) ? 0 : 4);
    }
}
G9_DQ8(GGML_TYPE_Q4_K, false, true) {
    const float d = ldh(b), mn = ldh(b + 2);
    int scv, m; scale_min_k4(s, b + 4, scv, m);
    sc[0] = sc[1] = d * scv; mn_[0] = mn_[1] = -(mn * m);
    const uint8_t * qq = b + 16 + 32 * (s / 2);
    for (int l = 0; l < 32; ++l) q[l] = (s & 1) ? qq[l] >> 4 : qq[l] & 0xF;
}
G9_DQ8(GGML_TYPE_Q5_K, false, true) {
    const float d = ldh(b), mn = ldh(b + 2);
    int scv, m; scale_min_k4(s, b + 4, scv, m);
    sc[0] = sc[1] = d * scv; mn_[0] = mn_[1] = -(mn * m);
    const uint8_t * qq = b + 48 + 32 * (s / 2), * qh = b + 16;
    for (int l = 0; l < 32; ++l) q[l] = ((s & 1) ? qq[l] >> 4 : qq[l] & 0xF) + ((qh[l] >> s) & 1 ? 16 : 0);
}
G9_DQ8(GGML_TYPE_Q6_K, true, false) {
    const float d = ldh(b + 208);
    const int n = s / 4, k = s % 4;
    const uint8_t * ql = b + 64 * n + (k & 1) * 32, * qh = b + 128 + 32 * n;
    const int8_t * scs = (const int8_t *) (b + 192 + 8 * n);
    sc[0] = d * scs[2 * k]; sc[1] = d * scs[1 + 2 * k];
    for (int l = 0; l < 32; ++l) {
        const int nib = k >= 2 ? ql[l] >> 4 : ql[l] & 0xF;
        q[l] = (int8_t) ((nib | (((qh[l] >> (2 * k)) & 3) << 4))) - 32;
    }
}
G9_DQ8(GGML_TYPE_IQ2_XXS, false, false) {
    const float d = ldh(b);
    const uint32_t a0 = ld32(b + 2 + 8 * s), a1 = ld32(b + 6 + 8 * s);
    sc[0] = sc[1] = d * (0.5f + (a1 >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2xxs_grid + ((a0 >> 8 * l) & 255));
        const uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = signs & kmask_iq2xs[j] ? -(int) grid[j] : (int) grid[j];
    }
}
G9_DQ8(GGML_TYPE_IQ2_XS, true, false) {
    const float d = ldh(b);
    sc[0] = d * (0.5f + (b[66 + s] & 0xF)) * 0.25f; sc[1] = d * (0.5f + (b[66 + s] >> 4)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint32_t qv = ld16(b + 2 + 2 * (4 * s + l));
        const uint8_t * grid = (const uint8_t *) (iq2xs_grid + (qv & 511));
        const uint8_t signs = ksigns_iq2xs[qv >> 9];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = signs & kmask_iq2xs[j] ? -(int) grid[j] : (int) grid[j];
    }
}
G9_DQ8(GGML_TYPE_IQ2_S, true, false) {
    const float d = ldh(b);
    sc[0] = d * (0.5f + (b[74 + s] & 0xF)) * 0.25f; sc[1] = d * (0.5f + (b[74 + s] >> 4)) * 0.25f;
    const uint8_t * qs = b + 2 + 4 * s, * sg = b + 34 + 4 * s;
    const uint32_t qh = b[66 + s];
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));
        for (int j = 0; j < 8; ++j) q[8 * l + j] = sg[l] & kmask_iq2xs[j] ? -(int) grid[j] : (int) grid[j];
    }
}
G9_DQ8(GGML_TYPE_IQ3_XXS, false, false) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s;
    const uint32_t a = ld32(b + 66 + 4 * s);
    sc[0] = sc[1] = d * (0.5f + (a >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = ksigns_iq2xs[(a >> 7 * l) & 127];
        const uint8_t * g1p = (const uint8_t *) (iq3xxs_grid + qs[2 * l]), * g2p = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
        for (int j = 0; j < 4; ++j) {
            q[8 * l + j] = signs & kmask_iq2xs[j] ? -(int) g1p[j] : (int) g1p[j];
            q[8 * l + j + 4] = signs & kmask_iq2xs[j + 4] ? -(int) g2p[j] : (int) g2p[j];
        }
    }
}
G9_DQ8(GGML_TYPE_IQ3_S, false, false) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s, * sg = b + 74 + 4 * s;
    const uint32_t qh = b[66 + s];
    sc[0] = sc[1] = d * (1 + 2 * ((b[106 + s / 2] >> 4 * (s & 1)) & 0xF));
    for (int l = 0; l < 4; ++l) {
        const uint8_t * g1p = (const uint8_t *) (iq3s_grid + (qs[2 * l] | ((qh << (8 - 2 * l)) & 256)));
        const uint8_t * g2p = (const uint8_t *) (iq3s_grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
            q[8 * l + j] = sg[l] & kmask_iq2xs[j] ? -(int) g1p[j] : (int) g1p[j];
            q[8 * l + j + 4] = sg[l] & kmask_iq2xs[j + 4] ? -(int) g2p[j] : (int) g2p[j];
        }
    }
}
// IQ1: value dl (g + delta), g in {-1, 0, 1}, delta = +-1/8 -> q = 8 g +- 1, scale dl / 8 (exact: a power of two)
G9_DQ8(GGML_TYPE_IQ1_S, false, false) {
    const float d = ldh(b);
    const uint32_t qh = ld16(b + 34 + 2 * s);
    const float dl = d * (2 * ((qh >> 12) & 7) + 1);
    const int dq = qh & 0x8000 ? -1 : 1;
    sc[0] = sc[1] = dl * 0.125f;
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[b[2 + 4 * s + l] | (((qh >> 3 * l) & 7) << 8)];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = 8 * g1(g, j) + dq;
    }
}
G9_DQ8(GGML_TYPE_IQ1_M, true, false) {
    uint32_t scw[4];
    for (int k = 0; k < 4; ++k) scw[k] = ld16(b + 48 + 2 * k);
    __half_raw hr; hr.x = (uint16_t) ((scw[0] >> 12) | ((scw[1] >> 8) & 0x00f0) | ((scw[2] >> 4) & 0x0f00) | (scw[3] & 0xf000));
    const float d = __half2float(__half(hr));
    sc[0] = d * (2 * ((scw[s / 2] >> (6 * (s % 2) + 0)) & 7) + 1) * 0.125f;
    sc[1] = d * (2 * ((scw[s / 2] >> (6 * (s % 2) + 3)) & 7) + 1) * 0.125f;
    const uint8_t * qs = b + 4 * s, * qh = b + 32 + 2 * s;
    const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    const int dq[4] = {qh[0] & 0x08 ? -1 : 1, qh[0] & 0x80 ? -1 : 1, qh[1] & 0x08 ? -1 : 1, qh[1] & 0x80 ? -1 : 1};
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[idx[l]];
        for (int j = 0; j < 8; ++j) q[8 * l + j] = 8 * g1(g, j) + dq[l];
    }
}
#undef G9_DQ8

// V3 (ruby): D of the 256-weight superblock at b such that every sub-block scale is D times a small integer, exactly
// (the 0.5 / 0.25 / 0.125 factors are powers of two). The per-16 GEMM then accumulates integer sub-scale products in
// units of D and rescales once a superblock. QK-32 types (Q8_0, Q4_0, ...) have a scale a block: not V3.
template <ggml_type T> struct DQ8D { static constexpr bool ok = false; static __device__ __forceinline__ float d(const uint8_t *) { return 0.0f; } };
#define G9_DQ8D(T, EXPR) template <> struct DQ8D<T> { static constexpr bool ok = true; \
    static __device__ __forceinline__ float d(const uint8_t * b) { return EXPR; } };
G9_DQ8D(GGML_TYPE_Q2_K, ldh(b + 80))
G9_DQ8D(GGML_TYPE_Q3_K, ldh(b + 108))
G9_DQ8D(GGML_TYPE_Q4_K, ldh(b))
G9_DQ8D(GGML_TYPE_Q5_K, ldh(b))
G9_DQ8D(GGML_TYPE_Q6_K, ldh(b + 208))
G9_DQ8D(GGML_TYPE_IQ4_XS, ldh(b))
G9_DQ8D(GGML_TYPE_IQ2_XXS, ldh(b) * 0.125f)
G9_DQ8D(GGML_TYPE_IQ2_XS, ldh(b) * 0.125f)
G9_DQ8D(GGML_TYPE_IQ2_S, ldh(b) * 0.125f)
G9_DQ8D(GGML_TYPE_IQ3_XXS, ldh(b) * 0.25f)
G9_DQ8D(GGML_TYPE_IQ3_S, ldh(b))
G9_DQ8D(GGML_TYPE_IQ1_S, ldh(b) * 0.125f)
#undef G9_DQ8D
template <> struct DQ8D<GGML_TYPE_IQ1_M> { static constexpr bool ok = true;
    static __device__ __forceinline__ float d(const uint8_t * b) {
        uint32_t scw[4];
        for (int k = 0; k < 4; ++k) scw[k] = ld16(b + 48 + 2 * k);
        __half_raw hr; hr.x = (uint16_t) ((scw[0] >> 12) | ((scw[1] >> 8) & 0x00f0) | ((scw[2] >> 4) & 0x0f00) | (scw[3] & 0xf000));
        return __half2float(__half(hr)) * 0.125f;
    } };
static __device__ __forceinline__ float dq8d_r4(const uint8_t * b, int kind) {   // R4: kind 1 IQ3_XXS, 2 IQ3_S, else IQ2
    const float d = ldh(b);
    return kind == 1 ? d * 0.25f : kind == 2 ? d : d * 0.125f;
}

static __device__ __forceinline__ void dq8_r4(const uint8_t * b, int kind, int s, int * q, float * sc) {
    const float d = ldh(b);
    const bool H = kind >= 4;
    int s0, s1;
    if (H) { s0 = b[4 + s] & 15; s1 = b[4 + s] >> 4; }
    else   { s0 = s1 = (ld32(b + 4) >> 4 * s) & 15; }
    for (int h = 0; h < 2; ++h) {
        const int sh = h ? s1 : s0;
        sc[h] = kind == 1 ? d * (0.5f + (float) sh) * 0.5f : kind == 2 ? d * (float) (1 + 2 * sh) : d * (0.5f + (float) sh) * 0.25f;
    }
    const uint8_t * qq = b + (H ? 16 : 8) + 16 * s;
    for (int j = 0; j < 32; ++j) {
        const int code = (qq[j & 15] >> (j < 16 ? 0 : 4)) & 15, mi = code & 7;
        const int mag = kind == 1 ? (mi == 7 ? 62 : 4 + 8 * mi) : kind == 2 ? 1 + 2 * mi : (mi == 0 ? 8 : mi == 1 ? 25 : 43);
        q[j] = code & 8 ? -mag : mag;
    }
}

// one 32-weight sub-block a thread (consecutive threads: consecutive sub-blocks of a row). wq [N][K]; ws [N][K/32 * SP];
// wm [N][K/16] (nullptr: none)
// V3 (wsi != nullptr): wsi int8 [N][K/16] sub-scales and wsd [N][K/256] superblock D instead of ws
// STG (ruby): the block's ggml blocks (R4: superblocks) are first staged in LDS, one load a word (the 8 threads of a
// superblock each read all of it before, and v4 went through a 64-bit division a word into a scratch array), then
// decoded from LDS. Same bytes, same decode. ROW needs row_bytes % 4 == 0 (dq8 checks).
template <ggml_type T, bool STG>
__global__ void __launch_bounds__(256) k_q8w(const uint8_t * __restrict__ mat, DqP p, int8_t * __restrict__ wq, float * __restrict__ ws,
                                             float * __restrict__ wm, int sp, int8_t * __restrict__ wsi, float * __restrict__ wsd) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    int q[32];
    float sc[2], mn[2] = {0.0f, 0.0f}, D = 0.0f;
    int64_t n;
    int s;
    if (STG) {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs, SPB = QK / 32, NB = 256 / SPB;
        constexpr int WPB = QK == 256 && (BS + 3) / 4 + 1 < 36 ? 36 : (BS + 3) / 4 + 1;
        __shared__ uint32_t sw[NB][WPB];
        const int nbr = (int) (p.K / QK), NR = (int) p.N, gb0 = blockIdx.x * NB, n0 = gb0 / nbr, r0 = gb0 % nbr;
        const int rbs = p.r4 >= 4 ? 144 : 136;
        for (int u = threadIdx.x; u < NB * WPB; u += 256) {
            const int lb = u / WPB, w = u % WPB;
            int rr = r0 + lb, nn = n0;
            while (rr >= nbr) { rr -= nbr; ++nn; }
            if (nn >= NR) continue;
            uint32_t v = 0;
            if (p.layout == 2) {
                if (w < rbs / 4) v = *(const uint32_t *) (mat + (int64_t) nn * p.row_bytes + (int64_t) rr * rbs + 4 * w);
            } else {
                const int off = rr * BS, wb = off / 4 + w;
                if (wb <= (off + BS - 1) / 4) {
                    if (p.layout == 0) v = *(const uint32_t *) (mat + (int64_t) nn * p.row_bytes + 4 * (int64_t) wb);
                    else v = *(const uint32_t *) (mat + v4_off(p, nn, wb / p.W, wb % p.W));
                }
            }
            sw[lb][w] = v;
        }
        __syncthreads();
        if (i >= p.N * ns) return;
        n = (int) i / (int) ns; s = (int) i % (int) ns;
        const uint8_t * sb = (const uint8_t *) sw[threadIdx.x / SPB];
        if (p.layout == 2) {
            dq8_r4(sb, p.r4, s % 8, q, sc);
            if (wsi) D = dq8d_r4(sb, p.r4);
        } else {
            const int blk = s * 32 / QK, sub = (s * 32 % QK) / 32;
            sb += (blk * BS) & 3;
            DQ8<T>::run(sb, sub, q, sc, mn);
            if (wsi) D = DQ8D<T>::d(sb);
        }
    } else {
    if (i >= p.N * ns) return;
    n = i / ns;
    s = (int) (i % ns);
    if (p.layout == 2) {
        const int rbs = p.r4 >= 4 ? 144 : 136;
        const uint8_t * b = mat + n * p.row_bytes + (int64_t) (s / 8) * rbs;
        dq8_r4(b, p.r4, s % 8, q, sc);
        if (wsi) D = dq8d_r4(b, p.r4);
    } else {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs;
        const int64_t blk = (int64_t) s * 32 / QK;
        const int sub = (s * 32 % QK) / 32;
        if (p.layout == 0) {
            DQ8<T>::run(mat + n * p.row_bytes + blk * BS, sub, q, sc, mn);
            if (wsi) D = DQ8D<T>::d(mat + n * p.row_bytes + blk * BS);
        } else {
            uint32_t lb[(BS + 3) / 4 + 1];
            const int64_t off = blk * BS, w0 = off / 4, w1 = (off + BS - 1) / 4;
            for (int64_t w = w0; w <= w1; ++w) lb[w - w0] = v4_word(mat, p, n, 4 * w);
            DQ8<T>::run((const uint8_t *) lb + (off & 3), sub, q, sc, mn);
            if (wsi) D = DQ8D<T>::d((const uint8_t *) lb + (off & 3));
        }
    }
    }
    int pk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) pk[k] = (q[4 * k] & 0xFF) | (q[4 * k + 1] & 0xFF) << 8 | (q[4 * k + 2] & 0xFF) << 16 | (q[4 * k + 3] & 0xFF) << 24;
    int4 * o = (int4 *) (wq + n * p.K + (int64_t) s * 32);
    o[0] = make_int4(pk[0], pk[1], pk[2], pk[3]); o[1] = make_int4(pk[4], pk[5], pk[6], pk[7]);
    if (wsi) {   // sc = D * integer exactly; a zero superblock gets zero sub-scales (k_wr replaces its D)
        wsi[n * (p.K / 16) + 2 * s] = (int8_t) (D == 0.0f ? 0 : (int) rintf(sc[0] / D));
        wsi[n * (p.K / 16) + 2 * s + 1] = (int8_t) (D == 0.0f ? 0 : (int) rintf(sc[1] / D));
        if (s % 8 == 0) wsd[n * (p.K / 256) + s / 8] = D;
    } else {
        float * so = ws + n * (ns * sp) + (int64_t) s * sp;
        so[0] = sc[0];
        if (sp == 2) so[1] = sc[1];
    }
    if (wm) { wm[n * (p.K / 16) + 2 * s] = mn[0]; wm[n * (p.K / 16) + 2 * s + 1] = mn[1]; }
}

// activations: x [T][K] (ldx) -> xq int8 [T][K], xd [T][K/32] (amax / 127, q8_1's math), xs [T][K/16] = xd * sum16 q
__global__ void k_qx(const float * __restrict__ x, int64_t ldx, int64_t K, int64_t n, int8_t * __restrict__ xq, float * __restrict__ xd,
                     float * __restrict__ xs) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;   // (t, 32-block)
    if (i >= n) return;
    const int64_t ns = K / 32, t = i / ns, b = i % ns;
    const float * xr = x + t * ldx + b * 32;
    float v[32], amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) { v[j] = xr[j]; amax = fmaxf(amax, fabsf(v[j])); }
    const float d = amax / 127.0f;
    int q[32], s0 = 0, s1 = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) { q[j] = amax == 0.0f ? 0 : (int) roundf(v[j] / d); if (j < 16) s0 += q[j]; else s1 += q[j]; }
    int pk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) pk[k] = (q[4 * k] & 0xFF) | (q[4 * k + 1] & 0xFF) << 8 | (q[4 * k + 2] & 0xFF) << 16 | (q[4 * k + 3] & 0xFF) << 24;
    int4 * o = (int4 *) (xq + t * K + b * 32);
    o[0] = make_int4(pk[0], pk[1], pk[2], pk[3]); o[1] = make_int4(pk[4], pk[5], pk[6], pk[7]);
    xd[i] = d;
    if (xs) { xs[2 * i] = d * (float) s0; xs[2 * i + 1] = d * (float) s1; }
}

// out (split by rows into SplitOut) [t][n] = sum_b ws[n][b] * xd[t][b] * (int8 dot of the 32 (SP 1) or 16 (SP 2) weights)
// tile 128 rows x 64 tokens, 128 k a step; thread: rows rg + 16 i (i < 8), tokens tg + 16 j (j < 4). K % 128 == 0.
// LD (ruby): every global load of a k-slice is issued before the LDS stores (the copy loops waited on each load in
// turn: ~9 dependent round trips a step). swz: 1-D grid, token tiles fastest, so the resident blocks share weight rows.
// Both leave each output's order unchanged. Isolated kernel benchmark: -11 to -13 % on the big Qwen shapes.
// Split-K (ruby): part != nullptr: block z = blockIdx.z sums k in [z kc, z kc + kc) into part [z][T][N]; k_mmq_red adds
// the ks partials in z order (a few-block shape such as N 260 x K 8192 otherwise runs 24 blocks on 60 CUs).
// Q8V (ruby): the weights come straight from Q8_0 v4 matrices (q8: up to 4 stacked; superblock = 2 blocks, 17 words a
// lane: 4 dword-4 groups + a tail word), realigned in registers into the same LDS tiles and scales k_q8w would have
// written (block 0's qs start at byte 2): the same products and sums, without the per-chunk int8 copy.
template <int SP, bool LD, bool Q8V = false>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2), amdgpu_num_vgpr(128)))
k_mmq(const int8_t * __restrict__ wq, const float * __restrict__ ws, const int8_t * __restrict__ xq, const float * __restrict__ xd,
      SplitOut so, int N, int K, int T, int swz, int kc, float * __restrict__ part, Q8Src q8) {
    constexpr int BN = 128, BT = 64, KS = 128, KB = KS / 32;
    __shared__ int4 lw[BN][KS / 16 + 1];
    __shared__ int4 lx[BT][KS / 16 + 1];
    __shared__ float lws[KB * SP][BN], lxd[KB][BT];   // transposed: no padding needed; 32 KB in all -> 2 blocks a CU
    const int tid = threadIdx.x, gy = (T + BT - 1) / BT;
    const int n0 = (swz ? blockIdx.x / gy : blockIdx.x) * BN, t0 = (swz ? blockIdx.x % gy : blockIdx.y) * BT;
    const int rg = tid % 16, tg = tid / 16;
    float acc[8][4] = {};
    const int kb = blockIdx.z * kc, ke = min(K, kb + kc);
    for (int k0 = kb; k0 < ke; k0 += KS) {
      if constexpr (Q8V) {   // unit: row tid % BN, superblock tid / BN of this k step (2 x 64 k)
        static_assert(SP == 1 && KS == 128 && BN * 2 == 256, "Q8V tiles");
        const int r = tid % BN, s = tid / BN;
        const int64_t n = min(n0 + r, N - 1);
        int jj = 0;
        while (jj + 1 < q8.n && n >= q8.c0[jj + 1]) ++jj;
        const int64_t nr = n - q8.c0[jj];
        const int lane = (int) (nr % 64);
        const uint8_t * sb = q8.base[jj] + (size_t) (nr / 64) * q8.rg_bytes[jj] + (size_t) (k0 / 64 + s) * (17 * 256);
        uint32_t w[17];
#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int4 v = ((const int4 *) (sb + gi * 1024))[lane];
            w[4 * gi] = v.x; w[4 * gi + 1] = v.y; w[4 * gi + 2] = v.z; w[4 * gi + 3] = v.w;
        }
        w[16] = ((const uint32_t *) (sb + 4096))[lane];
        int4 rx[BT * KS / 16 / 256];
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, rr = i / (KS / 16), c = i % (KS / 16);
            rx[u] = *(const int4 *) (xq + (size_t) min(t0 + rr, T - 1) * K + k0 + c * 16);
        }
        const float rd = xd[(size_t) min(t0 + tid / KB, T - 1) * (K / 32) + k0 / 32 + tid % KB];
        int q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = (int) __builtin_amdgcn_alignbyte(w[i + 1], w[i], 2);
        __half_raw h0, h1; h0.x = (uint16_t) (w[0] & 0xFFFFu); h1.x = (uint16_t) (w[8] >> 16);
        lw[r][4 * s] = make_int4(q[0], q[1], q[2], q[3]);
        lw[r][4 * s + 1] = make_int4(q[4], q[5], q[6], q[7]);
        lw[r][4 * s + 2] = make_int4((int) w[9], (int) w[10], (int) w[11], (int) w[12]);
        lw[r][4 * s + 3] = make_int4((int) w[13], (int) w[14], (int) w[15], (int) w[16]);
        lws[2 * s][r] = __half2float(__half(h0));
        lws[2 * s + 1][r] = __half2float(__half(h1));
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lx[i / (KS / 16)][i % (KS / 16)] = rx[u]; }
        lxd[tid % KB][tid / KB] = rd;
      } else if (LD) {
        int4 rw[BN * KS / 16 / 256], rx[BT * KS / 16 / 256];
        float rs[BN * KB * SP / 256], rd;
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rw[u] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rx[u] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
#pragma unroll
        for (int u = 0; u < BN * KB * SP / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KB * SP), c = i % (KB * SP);
            rs[u] = ws[(size_t) min(n0 + r, N - 1) * (K / 32 * SP) + k0 / 32 * SP + c];
        }
        rd = xd[(size_t) min(t0 + tid / KB, T - 1) * (K / 32) + k0 / 32 + tid % KB];
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lw[i / (KS / 16)][i % (KS / 16)] = rw[u]; }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lx[i / (KS / 16)][i % (KS / 16)] = rx[u]; }
#pragma unroll
        for (int u = 0; u < BN * KB * SP / 256; ++u) { const int i = tid + 256 * u; lws[i % (KB * SP)][i / (KB * SP)] = rs[u]; }
        lxd[tid % KB][tid / KB] = rd;
      } else {
        for (int i = tid; i < BN * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lw[r][c] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
        for (int i = tid; i < BT * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lx[r][c] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
        for (int i = tid; i < BN * KB * SP; i += 256) {
            const int r = i / (KB * SP), c = i % (KB * SP);
            lws[c][r] = ws[(size_t) min(n0 + r, N - 1) * (K / 32 * SP) + k0 / 32 * SP + c];
        }
        for (int i = tid; i < BT * KB; i += 256) { const int r = i / KB, c = i % KB; lxd[c][r] = xd[(size_t) min(t0 + r, T - 1) * (K / 32) + k0 / 32 + c]; }
      }
        __syncthreads();
        if (SP == 1) {
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                int4 x[4][2];
                float d[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { x[j][0] = lx[tg + 16 * j][2 * b]; x[j][1] = lx[tg + 16 * j][2 * b + 1]; d[j] = lxd[b][tg + 16 * j]; }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int4 w0 = lw[rg + 16 * i][2 * b], w1 = lw[rg + 16 * i][2 * b + 1];
                    const float sa = lws[b][rg + 16 * i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int s0 = 0;
                        s0 = g9_sdot4(w0.x, x[j][0].x, s0, false);
                        s0 = g9_sdot4(w0.y, x[j][0].y, s0, false);
                        s0 = g9_sdot4(w0.z, x[j][0].z, s0, false);
                        s0 = g9_sdot4(w0.w, x[j][0].w, s0, false);
                        s0 = g9_sdot4(w1.x, x[j][1].x, s0, false);
                        s0 = g9_sdot4(w1.y, x[j][1].y, s0, false);
                        s0 = g9_sdot4(w1.z, x[j][1].z, s0, false);
                        s0 = g9_sdot4(w1.w, x[j][1].w, s0, false);
                        acc[i][j] = fmaf(sa * d[j], (float) s0, acc[i][j]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int hb = 0; hb < 2 * KB; ++hb) {
                int4 x[4];
                float d[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) { x[j] = lx[tg + 16 * j][hb]; d[j] = lxd[hb / 2][tg + 16 * j]; }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int4 w = lw[rg + 16 * i][hb];
                    const float sa = lws[hb][rg + 16 * i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int s0 = 0;
                        s0 = g9_sdot4(w.x, x[j].x, s0, false);
                        s0 = g9_sdot4(w.y, x[j].y, s0, false);
                        s0 = g9_sdot4(w.z, x[j].z, s0, false);
                        s0 = g9_sdot4(w.w, x[j].w, s0, false);
                        acc[i][j] = fmaf(sa * d[j], (float) s0, acc[i][j]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (part) {
        float * pz = part + (size_t) blockIdx.z * T * N;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int n = n0 + rg + 16 * i;
            if (n >= N) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = t0 + tg + 16 * j;
                if (t < T) pz[(int64_t) t * N + n] = acc[i][j];
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = n0 + rg + 16 * i;
        if (n >= N) continue;
        int jj = 0;
        while (jj + 1 < so.n && n >= so.c0[jj + 1]) ++jj;
        const int64_t w = so.c0[jj + 1] - so.c0[jj];
        float * y = so.y[jj] + (n - so.c0[jj]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + tg + 16 * j;
            if (t < T) y[(int64_t) t * w] = acc[i][j];
        }
    }
}

// split-K: out (SplitOut) [t][n] = sum over z = 0 .. ks - 1 in order of part [z][t][n]
__global__ void k_mmq_red(const float * __restrict__ part, int ks, int N, int T, SplitOut so) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, NT = (int64_t) N * T;
    if (i >= NT) return;
    const int t = (int) (i / N), n = (int) (i % N);
    float s = part[i];
    for (int z = 1; z < ks; ++z) s += part[z * NT + i];
    int jj = 0;
    while (jj + 1 < so.n && n >= so.c0[jj + 1]) ++jj;
    so.y[jj][(int64_t) t * (so.c0[jj + 1] - so.c0[jj]) + (n - so.c0[jj])] = s;
}

// V3: wr [N][nsb + 1] from wsd [N][nsb]: wr[s] = D'(s - 1) / D'(s) (wr[0] = 1), wr[nsb] = D'(nsb - 1); D' = the last
// nonzero D (zero superblocks have zero sub-scales, so any D' works for them)
__global__ void k_wr(const float * __restrict__ wsd, float * __restrict__ wr, int N, int nsb) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    float prev = 1.0f;
    for (int s = 0; s < nsb; ++s) {
        const float d = wsd[(size_t) n * nsb + s], de = d != 0.0f ? d : prev;
        wr[(size_t) n * (nsb + 1) + s] = s ? prev / de : 1.0f;
        prev = de;
    }
    wr[(size_t) n * (nsb + 1) + nsb] = prev;
}

// V3 per-16 GEMM (ruby): as k_mmq<2>, but the sub-scales are int8 in units of the superblock D: a 16-weight dot times
// its sub-scale is an integer, the two of a 32-block are summed as ints and take one fmaf with the activation scale;
// acc is rescaled by D_prev / D_cur at every superblock and multiplied by the last D at the end. 18.1 vs 15.5 TOPS in
// isolation (scratch mmq5). K % 256 == 0.
template <bool LD>   // LD and swz: as k_mmq
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2), amdgpu_num_vgpr(128)))
k_mmq3(const int8_t * __restrict__ wq, const int8_t * __restrict__ wsi, const float * __restrict__ wr, const int8_t * __restrict__ xq,
       const float * __restrict__ xd, SplitOut so, int N, int K, int T, int swz) {
    constexpr int BN = 128, BT = 64, KS = 128, KB = KS / 32;
    __shared__ int4 lw[BN][KS / 16 + 1];
    __shared__ int4 lx[BT][KS / 16 + 1];
    __shared__ short lsm[KB * 2][BN];
    __shared__ float lxd[KB][BT], lr[BN];
    const int tid = threadIdx.x, gy = (T + BT - 1) / BT;
    const int n0 = (swz ? blockIdx.x / gy : blockIdx.x) * BN, t0 = (swz ? blockIdx.x % gy : blockIdx.y) * BT;
    const int rg = tid % 16, tg = tid / 16;
    const int nsb = K / 256;
    float acc[8][4] = {};
    for (int k0 = 0; k0 < K; k0 += KS) {
      const bool sb = (k0 & 255) == 0;
      if (LD) {
        int4 rw[BN * KS / 16 / 256], rx[BT * KS / 16 / 256];
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rw[u] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) {
            const int i = tid + 256 * u, r = i / (KS / 16), c = i % (KS / 16);
            rx[u] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
        const int v = *(const int *) (wsi + (size_t) min(n0 + tid / 2, N - 1) * (K / 16) + k0 / 16 + 4 * (tid % 2));
        const float rd = xd[(size_t) min(t0 + tid / KB, T - 1) * (K / 32) + k0 / 32 + tid % KB];
        float rr = 0.0f;
        if (sb && tid < BN) rr = wr[(size_t) min(n0 + tid, N - 1) * (nsb + 1) + k0 / 256];
#pragma unroll
        for (int u = 0; u < BN * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lw[i / (KS / 16)][i % (KS / 16)] = rw[u]; }
#pragma unroll
        for (int u = 0; u < BT * KS / 16 / 256; ++u) { const int i = tid + 256 * u; lx[i / (KS / 16)][i % (KS / 16)] = rx[u]; }
#pragma unroll
        for (int e = 0; e < 4; ++e) lsm[4 * (tid % 2) + e][tid / 2] = (short) (int8_t) (v >> 8 * e);
        lxd[tid % KB][tid / KB] = rd;
        if (sb && tid < BN) lr[tid] = rr;
      } else {
        for (int i = tid; i < BN * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lw[r][c] = *(const int4 *) (wq + (size_t) min(n0 + r, N - 1) * K + k0 + c * 16);
        }
        for (int i = tid; i < BT * KS / 16; i += 256) {
            const int r = i / (KS / 16), c = i % (KS / 16);
            lx[r][c] = *(const int4 *) (xq + (size_t) min(t0 + r, T - 1) * K + k0 + c * 16);
        }
        {   // 8 sub-scales a row: two ints a row, one a thread
            const int r = tid / 2, c = tid % 2;
            const int v = *(const int *) (wsi + (size_t) min(n0 + r, N - 1) * (K / 16) + k0 / 16 + 4 * c);
#pragma unroll
            for (int e = 0; e < 4; ++e) lsm[4 * c + e][r] = (short) (int8_t) (v >> 8 * e);
        }
        for (int i = tid; i < BT * KB; i += 256) { const int r = i / KB, c = i % KB; lxd[c][r] = xd[(size_t) min(t0 + r, T - 1) * (K / 32) + k0 / 32 + c]; }
        if (sb && tid < BN) lr[tid] = wr[(size_t) min(n0 + tid, N - 1) * (nsb + 1) + k0 / 256];
      }
        __syncthreads();
        if (sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float r = lr[rg + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] *= r;
            }
        }
#pragma unroll
        for (int b = 0; b < KB; ++b) {
            int4 x[4][2];
            float d[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { x[j][0] = lx[tg + 16 * j][2 * b]; x[j][1] = lx[tg + 16 * j][2 * b + 1]; d[j] = lxd[b][tg + 16 * j]; }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int4 w0 = lw[rg + 16 * i][2 * b], w1 = lw[rg + 16 * i][2 * b + 1];
                const int m0 = lsm[2 * b][rg + 16 * i], m1 = lsm[2 * b + 1][rg + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int s0 = 0, s1 = 0;
                    s0 = g9_sdot4(w0.x, x[j][0].x, s0, false); s0 = g9_sdot4(w0.y, x[j][0].y, s0, false);
                    s0 = g9_sdot4(w0.z, x[j][0].z, s0, false); s0 = g9_sdot4(w0.w, x[j][0].w, s0, false);
                    s1 = g9_sdot4(w1.x, x[j][1].x, s1, false); s1 = g9_sdot4(w1.y, x[j][1].y, s1, false);
                    s1 = g9_sdot4(w1.z, x[j][1].z, s1, false); s1 = g9_sdot4(w1.w, x[j][1].w, s1, false);
                    const int sm = __mul24(s0, m0) + __mul24(s1, m1);   // |sm| < 2^24 for every V3 type: exact as a float
                    acc[i][j] = fmaf((float) sm, d[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = n0 + rg + 16 * i;
        if (n >= N) continue;
        const float D = wr[(size_t) n * (nsb + 1) + nsb];
        int jj = 0;
        while (jj + 1 < so.n && n >= so.c0[jj + 1]) ++jj;
        const int64_t w = so.c0[jj + 1] - so.c0[jj];
        float * y = so.y[jj] + (n - so.c0[jj]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + tg + 16 * j;
            if (t < T) y[(int64_t) t * w] = acc[i][j] * D;
        }
    }
}

bool dq8_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: return true;
        default: return false;
    }
}

bool dq8_s16(const V4Layout & L) {
    if (L.row && L.r4) return L.r4 >= 4;
    switch (L.type) {
#define G9_C(T) case T: return DQ8<T>::s16;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        default: return true;
    }
}

bool dq8_min(const V4Layout & L) {
    if (L.row && L.r4) return false;
    switch (L.type) {
        case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_1: case GGML_TYPE_Q2_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: return true;
        default: return false;
    }
}

bool dq8_v3(const V4Layout & L) {   // superblock D x integer sub-scales (k_mmq3)
    if (L.K % 256) return false;
    if (L.row && L.r4) return true;
    switch (L.type) {
#define G9_C(T) case T: return DQ8D<T>::ok;
        G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K) G9_C(GGML_TYPE_IQ4_XS)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        default: return false;
    }
}

// matrix 0 of W -> int8 weights at wq (+ scales ws, SP a 32-block; mins wm if not null). V3 (wsi): int8 sub-scales a 16
// at wsi [N][K/16] and the superblock D at wsd [N][K/256] instead of ws (sp must be 2)
void dq8(const DevMat & W, int8_t * wq, float * ws, float * wm, int sp, hipStream_t st, int8_t * wsi, float * wsd) {
    gemm_units_load();
    const V4Layout & L = W.L;
    if (L.K % 32) throw std::runtime_error("dq8: K % 32");
    if (sp == 1 && dq8_s16(L)) throw std::runtime_error("dq8: a scale a 16 weights needs SP 2");
    if (wsi && (sp != 2 || !dq8_v3(L))) throw std::runtime_error("dq8: V3 needs SP 2 and a superblock type");
    DqP p{L.N, L.K, L.row_bytes, L.row ? (L.r4 ? 2 : 0) : 1, L.r4, L.W, L.nsb_full, L.rg_bytes, L.blck, L.bs, L.N};
    const int64_t n = L.N * (L.K / 32);
    const dim3 gr((unsigned) ((n + 255) / 256));
    const uint8_t * mat = W.mat(0);
    float * m = dq8_min(L) ? wm : nullptr;
    static const bool stg_env = !(getenv("G9_Q8W_STG") && !strcmp(getenv("G9_Q8W_STG"), "0"));   // LDS-staged k_q8w
    const bool stg = stg_env && (p.layout != 0 || p.row_bytes % 4 == 0);
    switch (L.type) {
#define G9_C(T) case T: if (stg) k_q8w<T, true><<<gr, 256, 0, st>>>(mat, p, wq, ws, m, sp, wsi, wsd); \
                        else k_q8w<T, false><<<gr, 256, 0, st>>>(mat, p, wq, ws, m, sp, wsi, wsd); break;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        default: throw std::runtime_error(std::string("dq8: type ") + ggml_type_name(L.type));
    }
}

void gemm_i8_qx(const float * x, int64_t ldx, int64_t K, int64_t n, int8_t * xq, float * xd, float * xs, hipStream_t st) {
    gemm_units_load();
    k_qx<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(x, ldx, K, n, xq, xd, xs);
}

void gemm_i8_wr(const float * wsd, float * wr, int N, int nsb, hipStream_t st) {
    k_wr<<<(unsigned) ((N + 255) / 256), 256, 0, st>>>(wsd, wr, N, nsb);
}

void gemm_i8_mmq(int sp, bool ld, bool q8v, dim3 grk, const int8_t * wq, const float * ws, const int8_t * xq,
                 const float * xd, SplitOut so, int N, int K, int T, int swz, int kc, float * part, Q8Src q8, hipStream_t st) {
    if (q8v) {
        k_mmq<1, true, true><<<grk, 256, 0, st>>>(nullptr, nullptr, xq, xd, so, N, K, T, swz, kc, part, q8);
    } else if (sp == 2) {
        if (ld) k_mmq<2, true><<<grk, 256, 0, st>>>(wq, ws, xq, xd, so, N, K, T, swz, kc, part, q8);
        else    k_mmq<2, false><<<grk, 256, 0, st>>>(wq, ws, xq, xd, so, N, K, T, swz, kc, part, q8);
    } else {
        if (ld) k_mmq<1, true><<<grk, 256, 0, st>>>(wq, ws, xq, xd, so, N, K, T, swz, kc, part, q8);
        else    k_mmq<1, false><<<grk, 256, 0, st>>>(wq, ws, xq, xd, so, N, K, T, swz, kc, part, q8);
    }
}

void gemm_i8_mmq3(bool ld, dim3 gr, const int8_t * wq, const int8_t * wsi, const float * wr, const int8_t * xq,
                  const float * xd, SplitOut so, int N, int K, int T, int swz, hipStream_t st) {
    if (ld) k_mmq3<true><<<gr, 256, 0, st>>>(wq, wsi, wr, xq, xd, so, N, K, T, swz);
    else    k_mmq3<false><<<gr, 256, 0, st>>>(wq, wsi, wr, xq, xd, so, N, K, T, swz);
}

void gemm_i8_mmq_red(const float * part, int ks, int N, int T, SplitOut so, hipStream_t st) {
    k_mmq_red<<<(unsigned) (((int64_t) N * T + 255) / 256), 256, 0, st>>>(part, ks, N, T, so);
}

} // namespace g9
