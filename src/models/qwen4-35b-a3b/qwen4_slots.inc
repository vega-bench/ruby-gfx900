// q4-slotsmax: kernels for decode_batch with B > 1 columns (included at the end of qwen4.inc, after qwen4_dec.inc). Each
// column's arithmetic is the one-column kernel's (the same sums in the same order), so every slot keeps the tokens and
// logits it gets alone (g9-gen --batch checks it). The B = 1 kernels are not touched.

// set while q4_decode_batch runs a step: the B > 1 kernels below apply to it only (forward_n / MTP verify keep theirs)
static thread_local bool g_q4_slots = false;

// ---------------------------------------------------------------- router + route, the weights read once for all columns
// k_q4_router runs grid (65, nt): every column's blocks read the 2.1 MB of router weights again (B = 8: 41 us a call vs
// 17.7 at B = 1). k_q4_router_b, grid nrb + nt: blocks 0 .. nrb - 1 take 4 rows each (a wave a row) for every column, the
// row's 8 float4 loads once; blocks nrb + t wait for them (all blocks are resident: 256 threads, few registers, < 80 blocks)
// and run k_q4_router's route for column t. Counters: [0] row blocks done, [1] route blocks past the wait (the last one
// resets both; the next launch is stream-ordered after this one).
__device__ unsigned int q4_rb_cnt[2];

__global__ void __launch_bounds__(256) k_q4_router_b(const float * __restrict__ W, const float * __restrict__ x, int N, float * lg, int K,
        float scale, const float * __restrict__ ws, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg, int nrb, int nt) {
    if ((int) blockIdx.x < nrb) {
        const int n = blockIdx.x * 4 + threadIdx.x / 64, l = threadIdx.x % 64;
        const float * wr = n < N ? W + (int64_t) n * Q4_E : (n == N ? ws : nullptr);
        if (wr) {
            const Q4G q4u4 * w4 = (const Q4G q4u4 *) wr;
            float4 a4[Q4_E / 256];
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) {
                const q4u4 v = __builtin_nontemporal_load(w4 + k * 64 + l);
                a4[k] = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
            }
            for (int t = 0; t < nt; ++t) {
                const float4 * x4 = (const float4 *) (x + (int64_t) t * Q4_E);
                float4 b4[Q4_E / 256];
#pragma unroll
                for (int k = 0; k < Q4_E / 256; ++k) b4[k] = x4[k * 64 + l];
                float a = 0.0f;
#pragma unroll
                for (int k = 0; k < Q4_E / 256; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
                a = g9_sum64(a);
                if (l == 0) {
                    if (n < N) lg[(int64_t) t * N + n] = a;
                    else sg[t] = 1.0f / (1.0f + expf(-a));
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(&q4_rb_cnt[0], 1u);
        return;
    }
    const int t = blockIdx.x - nrb;
    if (threadIdx.x == 0) {
        wait_ge(&q4_rb_cnt[0], (unsigned) nrb, WAIT_ROUTER_B);
        if (atomicAdd(&q4_rb_cnt[1], 1u) == (unsigned) nt - 1) { atomicExch(&q4_rb_cnt[1], 0u); atomicExch(&q4_rb_cnt[0], 0u); }
    }
    __syncthreads();
    __threadfence();
    // k_q4_router's route for column t (copied: the same operations in the same order)
    __shared__ float sh[8];
    const int e = threadIdx.x;
    const float * lgt = lg + (int64_t) t * N;
    ids += t * K; wts += t * K;
    const float l = e < N ? __hip_atomic_load(lgt + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
    const float wmx = g9_max64(l);
    if ((e & 63) == 0) sh[e >> 6] = wmx;
    g9_lsync();
    const float mx = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    const float ex = e < N ? expf(l - mx) : 0.0f;
    const float p = ex * (1.0f / g9_block_sum256(ex, sh + 4));
    __shared__ float pv[256];
    pv[e] = e < N ? p : -INFINITY;
    g9_lsync();
    if (e < 64) {
        float kv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) kv[j] = pv[e + 64 * j];
        int myid = 0; float myw = 0.0f, s = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = kv[0]; int bj = 0;
#pragma unroll
            for (int j = 1; j < 4; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
            float m = bv;
            m = fmaxf(m, __int_as_float(q4_dppi<0xB1>(__float_as_int(m))));
            m = fmaxf(m, __int_as_float(q4_dppi<0x4E>(__float_as_int(m))));
            m = fmaxf(m, __int_as_float(q4_dppi<0x141>(__float_as_int(m))));
            m = fmaxf(m, __int_as_float(q4_dppi<0x140>(__float_as_int(m))));
            const int mi = __float_as_int(m);
            const float mx2 = fmaxf(fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 0)), __int_as_float(__builtin_amdgcn_readlane(mi, 16))),
                                    fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 32)), __int_as_float(__builtin_amdgcn_readlane(mi, 48))));
            int bi = 0x7fffffff;
            if (mx2 != -INFINITY) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned long long msk = __ballot(bv == mx2 && bj == j);
                    if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (e == ln) kv[j] = -INFINITY; break; }
                }
            }
            if (e == k) { myid = bi; myw = mx2; }
            s += mx2;
        }
        if (e < K) { ids[e] = myid; wts[e] = myw / fmaxf(s, 6.103515625e-5f) * scale; }
    }
}

// ---------------------------------------------------------------- hc mixer down half for B columns (G9_HC_B, default on)
// k_q4_hcdown<3, C> / k_q4_hcup<12, C> run each column's chain (norm, q8_1, barrier, dot, barrier) one column after the
// other inside a block (B = 8: ~27 + 27 us a mixer, 81 mixers a step; hcup at 168 VGPRs is one block a CU). Here:
//  k_hc_norm_b, grid (hc, nt): k_q4_hcdown's norm + q8_1 of stream s of column t, once (hcdown did it in each of the
//    15 blocks of that stream), into yq [nt][hc][E / 32] (global) and scb;
//  k_hc_down_b, grid (down row groups, 4 m): k_q4_hcdown's weights and dots for every column on the same registers, one
//    barrier for all columns -> the same split-K partials;
//  k_hc_up_b, grid (E / 64): k_q4_hcup's prologue (partials -> silu -> q8_1) for every column, one barrier, the gate dots,
//    the epilogue (combine, norm scale, gated mix) for every column, one barrier, the stream sum + q8_1.
// Every value comes from the original kernels' operations in their order, so the step is bit-identical.
__global__ void __launch_bounds__(256) k_hc_norm_b(const float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        const float * __restrict__ w, block_q8_1 * __restrict__ yq, float * __restrict__ scb, float eps) {
    __shared__ float sh[4];
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float * xr = R + ((int64_t) t * Q4_HC + s) * Q4_E, * wr = w + (int64_t) s * Q4_E;
    const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + s]))) : 0.0f;
    const float4 * x4 = (const float4 *) xr + 2 * tid, * w4 = (const float4 *) wr + 2 * tid;
    const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
    float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    if (bo) {
        const float4 * b4 = (const float4 *) (bo + (int64_t) t * Q4_E) + 2 * tid;
        const float4 ba = b4[0], bb = b4[1];
        const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    ss = g9_block_sum256(ss, sh);
    const float sc = rsqrtf(ss / Q4_E + eps);
    if (tid == 0) scb[t * Q4_HC + s] = sc;
    float y[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
    q8_1_store8(y, yq + ((int64_t) t * Q4_HC + s) * (Q4_E / 32), tid);
}

template <int m, int NC>
__global__ void __launch_bounds__(256) k_hc_down_b(const uint8_t * __restrict__ Wd, size_t rg_bytes, const block_q8_1 * __restrict__ yq,
        float * __restrict__ part, int64_t ps, int NL, int nt) {
    constexpr int NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m);
    __shared__ float red[NC][4][64];
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64, s = blockIdx.y / m, p = blockIdx.y % m;
    uint32_t wv[NI][17];
    {
        const uint8_t * base = Wd + (size_t) blockIdx.x * rg_bytes;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]);
        }
    }
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        if (t >= nt) break;
        const int * yb = (const int *) (yq + ((int64_t) t * Q4_HC + s) * (Q4_E / 32));
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_dot(wv[i], yb + 2 * js * 9, acc);
        }
        red[t][wave][lane] = acc;
    }
    g9_lsync();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        if (row < NL) {
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                if (t >= nt) break;
                const float a = ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
                part[blockIdx.y * ps + (int64_t) t * NL + row] = a;
            }
        }
    }
}

// ---------------------------------------------------------------- hc mixer up half for B columns, 2 blocks a CU
// k_q4_hcup<12, C> keeps all 8 j of its gate rows in registers (168 VGPRs: one 256-thread block a CU; B = 8, C = 2: 128
// blocks, ~27 us a mixer). k_hc_up_h: block (x, y) runs columns y NC .. y NC + NC - 1: the prologue (partials -> silu ->
// q8_1, the new inject) for each, one barrier, then the gate dots with the rows in two halves (j 0..3 for every column,
// then j 4..7: each column's g adds the 8 dots in k_q4_hcup's order), then k_q4_hcup's epilogue for each column.
template <int ks, int NC>
__global__ void __launch_bounds__(256, 2) k_hc_up_h(const uint8_t * __restrict__ Wu, size_t rg_bytes, const float * __restrict__ part,
        int64_t ps, int NL, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj_old, float * __restrict__ inj_new,
        const float * __restrict__ w, const float * __restrict__ scb, float * __restrict__ xo, block_q8_1 * __restrict__ qo, int nt) {
    constexpr int NJ = Q4_RK / 64, NH = NJ / 2;
    __shared__ block_q8_1 yl[NC][Q4_RK / 32];
    __shared__ float gs[NC][Q4_HC][64];
    const int tid = threadIdx.x, s = tid / 64, lane = tid % 64, c = blockIdx.x * 64 + lane, t0 = blockIdx.y * NC;
    const uint32_t cpf = g9_code_pf<4>(blockIdx.x * 256 + tid);
    const uint8_t * base = Wu + (size_t) (s * (Q4_E / 64) + blockIdx.x) * rg_bytes;
    uint32_t wv[NH][17];
#pragma unroll
    for (int j = 0; j < NH; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wv[j]);
    g9_code_pf_done(cpf);
    float x[NC], bov[NC], g[NC];
    const float wc = w[(int64_t) s * Q4_E + c];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int t = t0 + i;
        x[i] = 0.0f; bov[i] = 0.0f; g[i] = 0.0f;
        if (t < nt) {
            x[i] = R[((int64_t) t * Q4_HC + s) * Q4_E + c];
            bov[i] = bo ? bo[(int64_t) t * Q4_E + c] : 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int t = t0 + i;
        if (t >= nt) break;
        const float * b = part + (int64_t) t * NL;
        float pv[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = b[q * ps + tid];
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float v = a * (1.0f / (float) Q4_HC);
        q8_1_store_f(v / (1.0f + expf(-v)), yl[i], tid);
        if (inj_new && blockIdx.x == 0 && tid < Q4_HC) {
            float ci = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) ci += b[q * ps + Q4_RK + tid];
            inj_new[t * Q4_HC + tid] = ci * (1.0f / (float) Q4_HC);
        }
    }
    g9_lsync();
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        if (t0 + i >= nt) break;
#pragma unroll
        for (int j = 0; j < NH; ++j) q8v4_dot(wv[j], (const int *) (yl[i] + 2 * j), g[i]);
    }
#pragma unroll
    for (int j = 0; j < NH; ++j) q8v4_load(base + (size_t) (NH + j) * 17 * 256, lane, wv[j]);
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        if (t0 + i >= nt) break;
#pragma unroll
        for (int j = 0; j < NH; ++j) q8v4_dot(wv[j], (const int *) (yl[i] + 2 * (NH + j)), g[i]);
    }
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int t = t0 + i;
        if (t >= nt) break;
        float xv = x[i];
        if (bo) {
            const float wi = 2.0f * (1.0f / (1.0f + expf(-inj_old[t * Q4_HC + s])));
            xv += bov[i] * wi;
            R[((int64_t) t * Q4_HC + s) * Q4_E + c] = xv;
        }
        const float xn = scb[t * Q4_HC + s] * xv * wc;
        gs[i][s][lane] = xn * (1.0f / (1.0f + expf(-g[i])));
    }
    g9_lsync();
#pragma unroll
    for (int i0 = 0; i0 < NC; i0 += Q4_HC) {
        const int i = i0 + s, t = t0 + i;
        if (i >= NC || t >= nt) break;
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[i][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[(int64_t) t * Q4_E + c] = a;
        q8_1_store_f(a, qo + (int64_t) t * (Q4_E / 32), c);
    }
}

// ---------------------------------------------------------------- experts' gate / up for B columns, each expert's rows read once
// k_q4_gu, grid (F / 64, nz + nt): block (x, z) reads expert ids[z]'s row group for token z / K alone; at B = 8 the 64 (token,
// expert) rows name ~38 distinct experts, and v4_words' nontemporal loads keep L2 from sharing them (80 MB a launch
// against ~47 for the distinct ones). k_q4_gu_g, same grid: block (x, z) runs only if z is the first row naming its
// expert; it loads the row group once and runs every row z' with ids[z'] == ids[z] (at most one a token) on it. The
// shared expert: block nz + t runs tokens t .. t + sh - 1 when t % sh == 0. Every row's sums are k_q4_gu's (same words,
// the superblocks a wave in the same order, the same 8-wave reduction), so hq / shq are bit-identical.
template <ggml_type T, int W>
static __device__ __forceinline__ void kq_sbw(const uint32_t (&w)[W], const int * __restrict__ yb, const int * __restrict__ ysum,
                                              const int * __restrict__ ys16, float & acc) {   // kq_sb on loaded words
    if constexpr (T == GGML_TYPE_Q6_K) {
        acc += q6k_blk<W, 0>(w, yb, ys16);
        acc += q6k_blk<W, 210>(w, yb + 8 * 9, ys16 + 16);
    } else acc += q4k_blk<T, W, 0>(w, yb, ysum);
}

template <ggml_type TG, ggml_type TS, int NTM>
__global__ void __launch_bounds__(512) k_q4_gu_g(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ ids, int nz, int K, const block_q8_1 * __restrict__ y, const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su,
        size_t srg_bytes, int F, block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq, int nt, int sh) {
    constexpr int NB = Q4_E / 32;   // q8_1 blocks of one token's input
    __shared__ int yi[NTM * NB * 9], ysum[NTM * NB], ys16[NTM * NB * 2];
    __shared__ float rg[8][64], ru[8][64];
    __shared__ int lst[NTM], nl;
    const int z = blockIdx.y, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const bool shx = z >= nz;
    const int e = shx ? -1 : ids[z];
    if (shx) { if ((z - nz) % sh) return; }
    else for (int q = 0; q < z; ++q) if (ids[q] == e) return;   // not the expert's first row: that block runs this one
    if (tid == 0) {
        int n = 0;
        if (shx) { for (int t = z - nz; t < nt && t < z - nz + sh && n < NTM; ++t) lst[n++] = t; }
        else for (int q = z; q < nz && n < NTM; ++q) if (ids[q] == e) lst[n++] = q;
        nl = n;
    }
    __syncthreads();
    const int n = nl;
    {   // q4_yload for each listed row's token (the same sums), token j's blocks at j NB
        const int * s = (const int *) y;
        for (int i = tid; i < n * NB * 9; i += blockDim.x) {
            const int j = i / (NB * 9), r = i % (NB * 9), t = shx ? lst[j] : lst[j] / K;
            yi[i] = s[(int64_t) t * NB * 9 + r];
        }
        __syncthreads();
        for (int b = tid; b < n * NB; b += blockDim.x) {
            int lo = 0, hi = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                lo = g9_sdot4(0x01010101, yi[b * 9 + 1 + k], lo, false);
                hi = g9_sdot4(0x01010101, yi[b * 9 + 5 + k], hi, false);
            }
            ysum[b] = lo + hi; ys16[2 * b] = lo; ys16[2 * b + 1] = hi;
        }
        __syncthreads();
    }
    float ag[NTM], au[NTM];
#pragma unroll
    for (int j = 0; j < NTM; ++j) { ag[j] = 0.0f; au[j] = 0.0f; }
    if (!shx) {
        const size_t off = (size_t) e * mat_bytes + (size_t) blockIdx.x * rg_bytes;
        constexpr int G = Q4K<TG>::G, W = Q4K<TG>::W, NSB = Q4_E / (256 * G);
        for (int sb = wave; sb < NSB; sb += 8) {
            uint32_t w[W];   // gate then up: one word array live (each row's sums unchanged)
            v4_words<W>(Wg + off + (size_t) sb * W * 256, lane, w);
#pragma unroll
            for (int j = 0; j < NTM; ++j) {
                if (j >= n) break;
                const int b0 = j * NB + sb * 8 * G;
                kq_sbw<TG, W>(w, yi + b0 * 9, ysum + b0, ys16 + 2 * j * NB + sb * 16 * G, ag[j]);
            }
            v4_words<W>(Wu + off + (size_t) sb * W * 256, lane, w);
#pragma unroll
            for (int j = 0; j < NTM; ++j) {
                if (j >= n) break;
                const int b0 = j * NB + sb * 8 * G;
                kq_sbw<TG, W>(w, yi + b0 * 9, ysum + b0, ys16 + 2 * j * NB + sb * 16 * G, au[j]);
            }
        }
    } else if constexpr (TS != GGML_TYPE_Q8_0) {
        constexpr int G = Q4K<TS>::G, W = Q4K<TS>::W, NSB = Q4_E / (256 * G);
        const size_t off = (size_t) blockIdx.x * srg_bytes;
        for (int sb = wave; sb < NSB; sb += 8) {
            uint32_t w[W];   // gate then up: one word array live (each row's sums unchanged)
            v4_words<W>(Sg + off + (size_t) sb * W * 256, lane, w);
#pragma unroll
            for (int j = 0; j < NTM; ++j) {
                if (j >= n) break;
                const int b0 = j * NB + sb * 8 * G;
                kq_sbw<TS, W>(w, yi + b0 * 9, ysum + b0, ys16 + 2 * j * NB + sb * 16 * G, ag[j]);
            }
            v4_words<W>(Su + off + (size_t) sb * W * 256, lane, w);
#pragma unroll
            for (int j = 0; j < NTM; ++j) {
                if (j >= n) break;
                const int b0 = j * NB + sb * 8 * G;
                kq_sbw<TS, W>(w, yi + b0 * 9, ysum + b0, ys16 + 2 * j * NB + sb * 16 * G, au[j]);
            }
        }
    } else {
        const size_t off = (size_t) blockIdx.x * srg_bytes;
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            uint32_t w[17];
            q8v4_load(Sg + off + (size_t) sb * 17 * 256, lane, w);
#pragma unroll
            for (int j = 0; j < NTM; ++j) {
                if (j >= n) break;
                q8v4_dot(w, yi + (j * NB + sb * 2) * 9, ag[j]);
            }
            q8v4_load(Su + off + (size_t) sb * 17 * 256, lane, w);
#pragma unroll
            for (int j = 0; j < NTM; ++j) {
                if (j >= n) break;
                q8v4_dot(w, yi + (j * NB + sb * 2) * 9, au[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NTM; ++j) {
        if (j >= n) break;
        rg[wave][lane] = ag[j]; ru[wave][lane] = au[j];
        __syncthreads();
        if (wave == 0) {
            float g = 0.0f, u = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
            q8_1_store_f((g / (1.0f + expf(-g))) * u, shx ? shq + (int64_t) lst[j] * (F / 32) : hq + (int64_t) lst[j] * (F / 32), blockIdx.x * 64 + lane);
        }
        __syncthreads();
    }
}

static void q4_gu_g(ggml_type tg, bool s8, const uint8_t * Wg, const uint8_t * Wu, size_t mat_bytes, size_t rg_bytes, const int * ids, int nz, int K,
                    const block_q8_1 * y, const uint8_t * Sg, const uint8_t * Su, size_t srg_bytes, int F, block_q8_1 * hq, block_q8_1 * shq,
                    int nt, int sh, hipStream_t st) {
    const dim3 g(F / 64, nz + nt);
#define Q4_GUG(TG_, TS_) k_q4_gu_g<TG_, TS_, 8><<<g, 512, 0, st>>>(Wg, Wu, mat_bytes, rg_bytes, ids, nz, K, y, Sg, Su, srg_bytes, F, hq, shq, nt, sh)
    if (tg == GGML_TYPE_Q4_K) { if (s8) Q4_GUG(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0); else Q4_GUG(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K); }
    else { if (s8) Q4_GUG(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0); else Q4_GUG(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K); }
#undef Q4_GUG
}
