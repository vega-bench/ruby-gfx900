// K-quant (Q4_K / Q5_K / Q6_K) MMQ items for the expert-grouped prefill: tiles of 128 weight rows x J columns, 256
// threads, int8 dp4a. The shared-memory tile formats, the dp4a dot products and the thread layout are ported from
// llama.cpp's ggml-cuda MMQ (mmq-load-tiles.cuh, mmq-vec-dot.cuh, vecdotq.cuh; upstream 15dd330, dp4a path):
//
//   MIT License. Copyright (c) 2023-2024 The ggml authors
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
//   copyright notice and this permission notice shall be included in all copies or substantial portions of the
//   Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
//   LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
//   SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
//   IN THE SOFTWARE.
//
// Ruby changes: the weight tiles are read from the v4 layout (a lane's row words, 16-byte loads, one wave a 64-row
// group) instead of ggml blocks; the activation tile is built from block_q8_1 rows (the grouped myq_ rows) instead of
// block_q8_1_mmq; work items are Ruby's (expert | rows << 16, first row) items; no stream-k.

#define KQ_TNE 32                       // MMQ_TILE_NE_K: ints of the weight tile a 128-value half
#define KQ_TYK (KQ_TNE + KQ_TNE / 8)    // MMQ_TILE_Y_K: 4 scale ints + 32 quant ints a column
#define KQ_I 128                        // weight rows a tile (two v4 row groups)
#define KQ_NW 4                         // waves

template <ggml_type T> struct KqTile;
template <> struct KqTile<GGML_TYPE_Q4_K> { static constexpr int qs = KQ_I * KQ_TNE + KQ_I, dm = KQ_I, sc = KQ_I * KQ_TNE / 8 + KQ_I / 8; };
template <> struct KqTile<GGML_TYPE_Q5_K> { static constexpr int qs = KQ_I * KQ_TNE * 2 + KQ_I, dm = KQ_I + KQ_I / 32, sc = KQ_I * KQ_TNE / 8 + KQ_I / 8; };
template <> struct KqTile<GGML_TYPE_Q6_K> { static constexpr int qs = KQ_I * KQ_TNE * 2 + KQ_I, dm = KQ_I + KQ_I / 32, sc = KQ_I * KQ_TNE / 8 + KQ_I / 8; };

static __device__ __forceinline__ int kq_unpack_scales_q45_K(const int * scales, const int ksc) {
    return ((scales[(ksc % 2) + (ksc != 0)] >> (4 * (ksc & (ksc / 2)))) & 0x0F0F0F0F) |
           ((scales[ksc / 2] >> (2 * (ksc % 2))) & 0x30303030);
}

// 32-bit value at byte B0 + o of the lane's register words (o a multiple of 4; B0 even: Q6_K's second block starts at
// byte 210). o is a loop index of unrolled loops, so the word indices fold to registers.
template <int B0, int NW>
static __device__ __forceinline__ int kq_r(const uint32_t (&wv)[NW], const int o) {
    const int k = (B0 + o) / 4;
    if constexpr (B0 % 4 == 0) return (int) wv[k];
    else return k + 1 < NW ? (int) ((wv[k] >> 16) | (wv[k + 1] << 16)) : (int) (wv[k] >> 16);   // the range's last 16 bits: Q6_K d
}

// the weight tile: wave w loads row group (w & 1) of the tile (rows 64 (w & 1) + lane), half (w >> 1) of the 32 txi
template <ggml_type T, int b>
static __device__ __forceinline__ void kq_load_x(const uint8_t * sb, int lane, int il, int half, int * __restrict__ x_tile) {
    constexpr int BS = QT<T>::bs, W = g_of(BS) * BS / 4;
    constexpr int A = (b * BS / 4) / 4 * 4, END = ((b + 1) * BS + 3) / 4;
    constexpr int NW = (END <= W / 4 * 4 ? (END + 3) / 4 * 4 : END) - A;
    constexpr int B0 = b * BS - 4 * A;   // the block's first byte in wv
    uint32_t wv[NW];
    mmqk_load<W, A, NW>(sb, lane, wv);
    const int i = il;
    if constexpr (T == GGML_TYPE_Q4_K) {   // dm (0), scales (4..15), qs (16..143)
        int * x_qs = x_tile;
        half2 * x_dm = (half2 *) (x_qs + KqTile<T>::qs);
        int * x_sc = (int *) (x_dm + KqTile<T>::dm);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int txi = 16 * half + t;
            int v;
            if (half == 0) v = kq_r<B0>(wv, 16 + 4 * t); else v = kq_r<B0>(wv, 16 + 4 * (16 + t));
            x_qs[i * (KQ_TNE + 1) + txi] = v;
        }
        if (half == 0) {
            const int dmw = kq_r<B0>(wv, 0);
            x_dm[i] = *(const half2 *) &dmw;
        } else {
            const int sc[3] = {kq_r<B0>(wv, 4), kq_r<B0>(wv, 8), kq_r<B0>(wv, 12)};
#pragma unroll
            for (int ksc = 0; ksc < 4; ++ksc) x_sc[i * (KQ_TNE / 8) + i / 8 + ksc] = kq_unpack_scales_q45_K(sc, ksc);
        }
    } else if constexpr (T == GGML_TYPE_Q5_K) {   // dm (0), scales (4..15), qh (16..47), qs (48..175)
        int * x_qs = x_tile;
        half2 * x_dm = (half2 *) (x_qs + KqTile<T>::qs);
        int * x_sc = (int *) (x_dm + KqTile<T>::dm);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int txi = 16 * half + t;
            int ql, qh;
            if (half == 0) { ql = kq_r<B0>(wv, 48 + 4 * t); qh = kq_r<B0>(wv, 16 + 4 * (t % 8)); }
            else { ql = kq_r<B0>(wv, 48 + 4 * (16 + t)); qh = kq_r<B0>(wv, 16 + 4 * (t % 8)); }
            const int ky = 2 * txi;
            const int ql0 = (ql >> 0) & 0x0F0F0F0F, ql1 = (ql >> 4) & 0x0F0F0F0F;
            const int qh0 = ((qh >> (2 * (txi / 8) + 0)) << 4) & 0x10101010;
            const int qh1 = ((qh >> (2 * (txi / 8) + 1)) << 4) & 0x10101010;
            const int kq0 = ky - ky % 16 + txi % 8 + 0, kq1 = ky - ky % 16 + txi % 8 + 8;
            x_qs[i * (2 * KQ_TNE + 1) + kq0] = ql0 | qh0;
            x_qs[i * (2 * KQ_TNE + 1) + kq1] = ql1 | qh1;
        }
        if (half == 0) {
            const int dmw = kq_r<B0>(wv, 0);
            x_dm[i] = *(const half2 *) &dmw;
        } else {
            const int sc[3] = {kq_r<B0>(wv, 4), kq_r<B0>(wv, 8), kq_r<B0>(wv, 12)};
#pragma unroll
            for (int ksc = 0; ksc < 4; ++ksc) x_sc[i * (KQ_TNE / 8) + i / 8 + ksc] = kq_unpack_scales_q45_K(sc, ksc);
        }
    } else {   // Q6_K: ql (0..127), qh (128..191), scales (192..207), d (208..209)
        int * x_qs = x_tile;
        float * x_df = (float *) (x_qs + KqTile<T>::qs);
        int * x_sc = (int *) (x_df + KqTile<T>::dm);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int txi = 16 * half + t;
            int ql, qh;
            if (half == 0) { ql = kq_r<B0>(wv, 4 * t); qh = kq_r<B0>(wv, 128 + 4 * (8 * (t / 16) + t % 8)); }
            else { ql = kq_r<B0>(wv, 4 * (16 + t)); qh = kq_r<B0>(wv, 128 + 4 * (8 * ((16 + t) / 16) + t % 8)); }
            const int ql0 = (ql >> 0) & 0x0F0F0F0F, ql1 = (ql >> 4) & 0x0F0F0F0F;
            const int qh0 = ((qh >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
            const int qh1 = (qh >> ((txi & 0x08) >> 2)) & 0x30303030;
            const int kq0 = 2 * txi - txi % 16 + 0, kq1 = 2 * txi - txi % 16 + 16;
            x_qs[i * (2 * KQ_TNE + 1) + kq0] = (int) ((((uint32_t) (ql0 | qh0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            x_qs[i * (2 * KQ_TNE + 1) + kq1] = (int) ((((uint32_t) (ql1 | qh1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        if (half == 0) {
            const int dw = kq_r<B0>(wv, 208);
            x_df[i * (KQ_TNE / 32) + i / 32] = __half2float(*(const __half *) &dw);
        } else {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                int v;
                if (t == 0) v = kq_r<B0>(wv, 192); else if (t == 1) v = kq_r<B0>(wv, 196); else if (t == 2) v = kq_r<B0>(wv, 200); else v = kq_r<B0>(wv, 204);
                x_sc[i * (KQ_TNE / 8) + i / 8 + t] = v;
            }
        }
    }
}

// the activation tile of one 128-value half: column j = 4 block_q8_1 (36 ints: ds, 8 qs, ds, ...) -> [4 ds][32 qs];
// Q6_K keeps the float d of each ds
template <ggml_type T, int J>
static __device__ __forceinline__ void kq_load_y(const int * __restrict__ y0, int64_t yc, int nr, int * __restrict__ tile_y) {
    const int tid = threadIdx.y * 64 + threadIdx.x;
#pragma unroll
    for (int l0 = 0; l0 < J * KQ_TYK; l0 += KQ_NW * 64) {
        const int l = l0 + tid;
        if (J * KQ_TYK % (KQ_NW * 64) != 0 && l >= J * KQ_TYK) break;
        const int j = l / KQ_TYK, w = l % KQ_TYK, bk = w / 9, q = w % 9;
        int v = y0[(int64_t) min(j, nr - 1) * yc + w];
        if (q == 0 && T == GGML_TYPE_Q6_K) { const float d = __low2float(*(const half2 *) &v); v = __float_as_int(d); }
        tile_y[j * KQ_TYK + (q == 0 ? bk : 4 + bk * 8 + q - 1)] = v;
    }
}

template <ggml_type T, int J>
static __device__ __forceinline__ void kq_vec_dot(const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    const int * x_qs = x;
    const int * y_qs = y + 4;
    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
        const half2 * x_dm = (const half2 *) x_qs + KqTile<T>::qs;
        const int * x_sc = (const int *) x_dm + KqTile<T>::dm;
        const half2 * y_ds = (const half2 *) y;
        for (int k01 = 0; k01 < KQ_TNE; k01 += 16) {
            const int k0 = k00 + k01;
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += KQ_NW) {
                const int j = j0 + threadIdx.y;
#pragma unroll
                for (int i0 = 0; i0 < KQ_I; i0 += 64) {
                    const int i = i0 + threadIdx.x;
                    const uint8_t * sc = (const uint8_t *) &x_sc[i * (KQ_TNE / 8) + i / 8 + k0 / 32] + 2 * (k01 / 16);
                    const uint8_t * m = sc + 8;
                    const int * u = &y_qs[j * KQ_TYK + k01];
                    const half2 * ds8 = &y_ds[j * KQ_TYK + k01 / 8];
                    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
                    for (int ii = 0; ii < 2; ++ii) {
                        int sumi_d = 0;
                        if constexpr (T == GGML_TYPE_Q4_K) {
                            const int * v = &x_qs[i * (KQ_TNE + 1) + k0 / 2];
#pragma unroll
                            for (int jj = 0; jj < 8; ++jj) sumi_d = g9_sdot4((v[jj] >> (4 * ii)) & 0x0F0F0F0F, u[ii * 8 + jj], sumi_d, false);
                        } else {
                            const int * v = &x_qs[i * (2 * KQ_TNE + 1) + k0];
#pragma unroll
                            for (int jj = 0; jj < 8; ++jj) sumi_d = g9_sdot4(v[ii * 8 + jj], u[ii * 8 + jj], sumi_d, false);
                        }
                        const float2 ds8f = __half22float2(ds8[ii]);
                        sumf_d += ds8f.x * (sc[ii] * sumi_d);
                        sumf_m += ds8f.y * m[ii];
                    }
                    const float2 dm4f = __half22float2(x_dm[i]);
                    sum[j0 / KQ_NW * KQ_I / 64 + i0 / 64] += dm4f.x * sumf_d - dm4f.y * sumf_m;
                }
            }
        }
    } else {
        const float * x_df = (const float *) x_qs + KqTile<T>::qs;
        const int * x_sc = (const int *) x_df + KqTile<T>::dm;
        const float * y_df = (const float *) y;
        for (int k01 = 0; k01 < KQ_TNE; k01 += 16) {
            const int k0 = k00 + k01;
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += KQ_NW) {
                const int j = j0 + threadIdx.y;
#pragma unroll
                for (int i0 = 0; i0 < KQ_I; i0 += 64) {
                    const int i = i0 + threadIdx.x;
                    const int sc_packed = x_sc[i * (KQ_TNE / 8) + i / 8 + k0 / 16];
                    const int8_t * sc = (const int8_t *) &sc_packed;
                    const int * v = &x_qs[i * (2 * KQ_TNE + 1) + k0];
                    const int * u = &y_qs[j * KQ_TYK + k01];
                    const float * d8 = &y_df[j * KQ_TYK + k01 / 8];
                    float sumf_d = 0.0f;
#pragma unroll
                    for (int ii0 = 0; ii0 < 8; ii0 += 4) {
                        int sx = 0, sy = 0;
#pragma unroll
                        for (int ii = ii0; ii < ii0 + 2; ++ii) {
                            sx = g9_sdot4(v[2 * ii + 0], u[2 * ii + 0], sx, false);
                            sx = g9_sdot4(v[2 * ii + 1], u[2 * ii + 1], sx, false);
                            sy = g9_sdot4(v[2 * ii + 4], u[2 * ii + 4], sy, false);
                            sy = g9_sdot4(v[2 * ii + 5], u[2 * ii + 5], sy, false);
                        }
                        sumf_d += d8[ii0 / 4] * (sc[ii0 / 2 + 0] * sx + sc[ii0 / 2 + 1] * sy);
                    }
                    sum[j0 / KQ_NW * KQ_I / 64 + i0 / 64] += x_df[i * (KQ_TNE / 32) + i / 32] * sumf_d;
                }
            }
        }
    }
}

// items[blockIdx.y] = (e | nr << 16, r0), nr <= J; weight rows blockIdx.x * 128 ..; out row r0 + j, os floats apart
template <ggml_type T, int J>
__global__ void __launch_bounds__(256, 2) k_mmq_kq(const uint8_t * __restrict__ W0, const uint8_t * const * __restrict__ exps, size_t mat_bytes, const int2 * __restrict__ items,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N, int n_rg, int nsb, size_t rg_bytes) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4;
    static_assert(QT<T>::qk == 256, "K-quant MMQ: 256-weight blocks");
    constexpr int XS = KqTile<T>::qs + KqTile<T>::dm + KqTile<T>::sc;
    __shared__ int tile_y[J * KQ_TYK];
    __shared__ int tile_x[XS];
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y;
    if (nr == 0) return;
    const int lane = threadIdx.x, wv = threadIdx.y;
    const int rg = min(2 * (int) blockIdx.x + (wv & 1), n_rg - 1);
    const uint8_t * base = (exps ? exps[e] : W0 + (size_t) e * mat_bytes) + (size_t) rg * rg_bytes;
    const int il = 64 * (wv & 1) + lane, half = wv >> 1;
    const int * y0 = (const int *) (y + (int64_t) r0 * ys);
    const int64_t yc = ys * 9;
    float sum[J * KQ_I / (KQ_NW * 64)] = {0.0f};
    for (int j = 0; j < nsb; ++j) {
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int b = 0; b < G; ++b) {
            if (b == 0) kq_load_x<T, 0>(sb, lane, il, half, tile_x);
            else if constexpr (G > 1) kq_load_x<T, 1>(sb, lane, il, half, tile_x);
            const int * yb = y0 + (int64_t) (j * G + b) * 8 * 9;
            kq_load_y<T, J>(yb, yc, nr, tile_y);
            __syncthreads();
            kq_vec_dot<T, J>(tile_x, tile_y, sum, 0);
            __syncthreads();
            kq_load_y<T, J>(yb + 4 * 9, yc, nr, tile_y);
            __syncthreads();
            kq_vec_dot<T, J>(tile_x, tile_y, sum, KQ_TNE);
            __syncthreads();
        }
    }
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += KQ_NW) {
        const int j = j0 + threadIdx.y;
        if (j >= nr) break;
#pragma unroll
        for (int i0 = 0; i0 < KQ_I; i0 += 64) {
            const int row = 128 * blockIdx.x + i0 + threadIdx.x;
            if (row < N) out[(int64_t) (r0 + j) * os + row] = sum[j0 / KQ_NW * KQ_I / 64 + i0 / 64];
        }
    }
}
