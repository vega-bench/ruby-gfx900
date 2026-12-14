// Two-card row split (G9_RSPLIT=a,b), included by qwen35.hip after tsplit.inc (inside namespace g9).
//
// Two ranks as in tsplit.inc, but every matrix is cut by its OUTPUT rows and the halves are exchanged whole: each number is
// computed by one card with the one-card arithmetic, so the result is the one-card result bit for bit. Cut so far: the
// trunk's routed experts (most of the weights); everything else is mirrored.
//
// k_ffn is a layer's router, routed + shared experts and their sum in one launch (the arithmetic of k_q4_router, k_q4_gu
// and k_q4_down), with both exchanges inside: 60 blocks of 8 waves that pass grid barriers together, so all must be
// resident at once (one block a CU; a block that cannot start would keep the others waiting: every wait has a deadline).

namespace rs {
constexpr int BT = 512, NE = 256, KX = 8, FF = 512, FS = TS_FS;
struct FfnArgs {
    const float * Wr, * ws; const uint8_t * Wg, * Wu, * Wd, * Sg, * Su, * Sd;
    size_t gm, gr, dm, dr, sgr, sdr;        // matrix and row-group bytes: gate / up, down, shared gate, shared down
    const float * x; const block_q8_1 * y; float * lg; int * ids; float * wts, * sg; block_q8_1 * hq, * shq; float * out;
    unsigned * bar; int card, two;          // two: rows split over 2 cards
    int dcol;                               // G9_RS_FFN_COL: the routed down cut by columns (this card's 256 channels, all rows)
    int ord;                                // G9_RS_ORD: more than one column, repeats of an expert side by side, plain loads
    int * mine; const int * other; int * fm; const int * fo; int * err; unsigned long long lim; float scale;
    unsigned long long * ts;                // G9_FFN_TS: per-block phase ticks (debug), null: off
    float * shx; unsigned * shf;            // one column: the shared expert's down rows, computed by idle blocks, and their flags
};
#define RS_TS(ph) if (A.ts && threadIdx.x == 0) { const unsigned long long n_ = wall_clock64(); A.ts[blockIdx.x * 16 + (ph)] += n_ - tp_; tp_ = n_; }
__device__ __forceinline__ void gbar(const FfnArgs & A, unsigned gen) {
    unsigned * c = A.bar;
    __threadfence(); __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(c, 1u);
        const unsigned long long t0 = wall_clock64();   // a block that never starts (grid not resident at once) must not hang the card
        while ((int) (__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - gen * gridDim.x) < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}
// this block's n ints at src (LDS) to the other card's block with the same index, and its ints back into src
__device__ __forceinline__ void xswap(const FfnArgs & A, int * src, int n, int cap, int seq, int sp = -1) {
    const int b = blockIdx.x, o = (seq & 1) * (1 << 17) + b * cap;
    for (int i = threadIdx.x; i < n; i += BT) A.mine[o + i] = src[i];
    __threadfence_system(); __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(A.fm + (b * 2 + (seq & 1)) * FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const unsigned long long t0 = wall_clock64();
        while (__hip_atomic_load(A.fo + (b * 2 + (seq & 1)) * FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
        }
        if (A.ts && sp >= 0) A.ts[b * 16 + sp] += wall_clock64() - t0;
    }
    __syncthreads(); __threadfence_system();
    for (int i = threadIdx.x; i < n; i += BT) src[i] = A.other[o + i];
    __syncthreads();
}
constexpr int MR = 12;   // most rounds (items a block) of a phase

// v4_words, or with tl plain loads that stay in L2 (more than one column: the items of an expert that several columns
// picked run side by side, so the later reads of its words hit L2 instead of HBM)
template <int W>
static __device__ __forceinline__ void v4_words_tl(const uint8_t * __restrict__ sb, int lane, uint32_t (&w)[W], bool tl) {
    if (!tl) { v4_words<W>(sb, lane, w); return; }
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const q4u4 v = ((const Q4G q4u4 *) (sb + q * 1024))[lane];
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int k = 4 * Q; k < W; ++k) w[k] = ((const Q4G uint32_t *) (sb + Q * 1024 + (k - 4 * Q) * 256))[lane];
}

// gfx900: a cold instruction cache line costs about 0.25 us, and straight-line code runs once a launch, so k_ffn was bound
// by instruction fetch (the emulated sdot4 makes a K-quant superblock ~600 instructions). kq_sb_r is kq_sb for Q4_K / Q5_K
// with the same arithmetic in the same order: the words are still loaded at once, but the 8 sub-blocks run 2 a trip through
// one copy of the code, the next trip's qs words moved into place (24 v_mov a trip).
template <ggml_type T>
static __device__ __forceinline__ void kq_sb_r(const uint8_t * __restrict__ sb, int lane, const int * __restrict__ yb, const int * __restrict__ ysum,
                                               float & acc, bool tl = false) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int W = Q4K<T>::W, QS = q5 ? 12 : 4, SC = 4;   // first qs word; scale bytes
    uint32_t w[W];
    v4_words_tl<W>(sb, lane, w, tl);
    const float d = q8_h2f(w[0] & 0xFFFFu), dmin = q8_h2f(w[0] >> 16);
    uint32_t scp[2] = {0u, 0u}, mp[2] = {0u, 0u};   // q4k_blk's (sc, m) of sub-block ib in byte ib % 4 of word ib / 4
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t sc, m;
        if (ib < 4) { sc = q4rd8(w, SC + ib) & 63; m = q4rd8(w, SC + ib + 4) & 63; }
        else {
            sc = (q4rd8(w, SC + ib + 4) & 0xF) | ((q4rd8(w, SC + ib - 4) >> 6) << 4);
            m = (q4rd8(w, SC + ib + 4) >> 4) | ((q4rd8(w, SC + ib) >> 6) << 4);
        }
        scp[ib / 4] |= sc << (8 * (ib % 4)); mp[ib / 4] |= m << (8 * (ib % 4));
    }
    float sd = 0.0f, sm = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const uint32_t scw = j < 2 ? scp[0] : scp[1], mw = j < 2 ? mp[0] : mp[1];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ib = 2 * j + sub, sh = 16 * (j & 1) + 8 * sub;
            const int sc = (int) ((scw >> sh) & 0xFFu), m = (int) ((mw >> sh) & 0xFFu);
            const int * y = yb + ib * 9;
            int dot = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t q = (w[QS + k] >> (4 * sub)) & 0x0F0F0F0Fu;
                if constexpr (q5) q |= ((w[4 + k] >> ib) & 0x01010101u) << 4;
                dot = g9_sdot4((int) q, y[1 + k], dot, false);
            }
            const float d8 = q8_h2f((uint32_t) y[0] & 0xFFFFu);
            sd += d8 * (float) (dot * sc);
            sm += d8 * (float) (ysum[ib] * m);
        }
#pragma unroll
        for (int k = 0; k < 24; ++k) w[QS + k] = w[QS + 8 + k];
    }
    acc += d * sd - dmin * sm;
}
// q6k_blk<53, 0> rolled the same way: one Q6_K block in w (ql @0, qh @128, int8 scales @192, d @208), the same arithmetic in
// the same order. Trip j runs sub-blocks 2j, 2j + 1: ql words 0..15 (low nibbles on even trips, high on odd), qh words
// 32..39 (bits 4 (j & 1) + 2 s), scale word 48; the scale words move down one a trip, ql / qh by 16 / 8 after the odd ones.
// Unrolled, the down of a Q6_K layer made k_ffn 47 KB (over the 32 KB instruction cache) and spilled.
static __device__ __forceinline__ float q6k_blk_r(uint32_t (&w)[53], const int * __restrict__ yb, const int * __restrict__ ys16) {
    const float d = q8_h2f(w[52] & 0xFFFFu);
    float sf = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int ns = 4 * (j & 1);
        const uint32_t scw = w[48];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int ib = 2 * j + s;
            const int * y = yb + ib * 9;
            const float d8 = q8_h2f((uint32_t) y[0] & 0xFFFFu);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int dot = 0;
#pragma unroll
                for (int k = 4 * h; k < 4 * h + 4; ++k) {
                    const uint32_t q = ((w[8 * s + k] >> ns) & 0x0F0F0F0Fu) | (((w[32 + k] >> (ns + 2 * s)) & 0x03030303u) << 4);
                    dot = g9_sdot4((int) q, y[1 + k], dot, false);
                }
                const int sc = (int) (int8_t) ((scw >> (8 * (2 * s + h))) & 0xFFu);
                sf += d8 * (float) ((dot - 32 * ys16[2 * ib + h]) * sc);
            }
        }
        w[48] = w[49]; w[49] = w[50]; w[50] = w[51];
        if (j & 1) {
#pragma unroll
            for (int k = 0; k < 16; ++k) w[k] = w[16 + k];
#pragma unroll
            for (int k = 0; k < 8; ++k) w[32 + k] = w[40 + k];
        }
    }
    return d * sf;
}
template <ggml_type TG, ggml_type TD>
__global__ void __launch_bounds__(BT) k_ffn(FfnArgs A, int C, unsigned gen, int seq) {
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, G = gridDim.x, b = blockIdx.x;
    unsigned long long tp_ = A.ts && tid == 0 ? wall_clock64() : 0;
    const unsigned tok = gen;   // this launch's flag value (gen grows by 3 a launch)
    // ---- router logits: a wave a row, all columns (the weights read once)
    for (int n = b * 8 + wave; n < NE + 1; n += 8 * G) {
        const float4 * w4 = (const float4 *) (n < NE ? A.Wr + (size_t) n * Q4_E : A.ws);
        float4 a4[Q4_E / 256];
#pragma unroll
        for (int k = 0; k < Q4_E / 256; ++k) a4[k] = w4[k * 64 + lane];
        for (int t = 0; t < C; ++t) {
            const float4 * x4 = (const float4 *) (A.x + (size_t) t * Q4_E);
            float4 b4[Q4_E / 256];
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) b4[k] = x4[k * 64 + lane];
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
            if (lane == 0) { if (n < NE) A.lg[t * NE + n] = a; else A.sg[t] = 1.0f / (1.0f + expf(-a)); }
        }
    }
    RS_TS(0)
    gbar(A, gen++);
    RS_TS(1)
    // ---- route: block t picks column t's experts (k_q4_router's selection)
    if (b < C) {
        __shared__ float sh[9], pv[256];
        const int t = b, e = tid;
        const float l = e < NE ? A.lg[t * NE + e] : -INFINITY;
        const float mx = block_max<256>(l, sh), ex = e < NE ? expf(l - mx) : 0.0f, p = ex * (1.0f / block_sum<256>(ex, sh));
        if (e < 256) pv[e] = p;
        __syncthreads();
        if (e < 64) {
            float kv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = pv[e + 64 * j];
            int myid = 0; float myw = 0.0f, s = 0.0f;
#pragma unroll 1
            for (int k = 0; k < KX; ++k) {
                float bv = kv[0]; int bj = 0;
#pragma unroll
                for (int j = 1; j < 4; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
                float m = bv;
#pragma unroll
                for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
                int bi = 0x7fffffff;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned long long msk = __ballot(bv == m && bj == j);
                    if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (e == ln) kv[j] = -INFINITY; break; }
                }
                if (e == k) { myid = bi; myw = m; }
                s += m;
            }
            if (e < KX) { A.ids[t * KX + e] = myid; A.wts[t * KX + e] = myw / fmaxf(s, 6.103515625e-5f) * A.scale; }
        }
    }
    RS_TS(2)
    gbar(A, gen++);
    RS_TS(3)
    // ---- gate + up: items (expert row z of 9 C, row group), 8 waves each (k_q4_gu's body)
    const int nrg = A.two ? FF / 128 : FF / 64, r0 = A.two ? A.card * nrg : 0;
    const int nz = C * KX, nit = (nz + C) * nrg;
    {
        __shared__ int yi[Q4_E / 32 * 9], ysum[Q4_E / 32], ys16[Q4_E / 16];
        __shared__ float rg[8][64], ru[8][64];
        __shared__ int lh[MR * 18];
        // more than one column: the routed rows z in expert order (ties by z), so the items of an expert that several
        // columns picked run in the same round and its words, loaded plainly (tl), come from L2 after the first read.
        // Each item's sums are unchanged (the rows only move between blocks).
        __shared__ int zo[16 * KX], sid[16 * KX];
        const bool tl = C > 1 && A.ord;
        if (tl) {
            for (int z = tid; z < nz; z += BT) sid[z] = A.ids[z];
            __syncthreads();
            for (int z = tid; z < nz; z += BT) {
                const int e = sid[z];
                int rk = 0;
                for (int q = 0; q < nz; ++q) { const int f = sid[q]; rk += f < e || (f == e && q < z); }
                zo[rk] = z;
            }
            __syncthreads();
        }
        auto zof = [&](int zi) { return tl && zi < nz ? zo[zi] : zi; };
        int lt = -1, nr = 0;
        for (int i = b; i < nit; i += G, ++nr) {
            const int z = zof(i / nrg), r = r0 + i % nrg;
            const bool shx = z >= nz;
            const int t = shx ? z - nz : z / KX;
            if (t != lt) { __syncthreads(); q4_yload(A.y + (size_t) t * (Q4_E / 32), Q4_E / 32, yi, ysum, ys16); lt = t; }
            if (nr == 0) { RS_TS(10) }
            float ag = 0.0f, au = 0.0f;
            if (wave < 8) {
                if (TG == GGML_TYPE_Q8_0 || shx) {
                    const uint8_t * wg = shx ? A.Sg + (size_t) r * A.sgr : A.Wg + (size_t) A.ids[z] * A.gm + (size_t) r * A.gr;
                    const uint8_t * wu = shx ? A.Su + (size_t) r * A.sgr : A.Wu + (size_t) A.ids[z] * A.gm + (size_t) r * A.gr;
#pragma unroll 1   // rolled: straight-line code that runs once a launch is bound by instruction fetch on gfx900
                    for (int q = 0; q < Q4_E / 512; ++q) {
                        const int sb = wave + 8 * q;
                        uint32_t wv[17], wx[17];
                        v4_words_tl<17>(wg + (size_t) sb * 17 * 256, lane, wv, tl); v4_words_tl<17>(wu + (size_t) sb * 17 * 256, lane, wx, tl);
                        q8v4_dot(wv, yi + sb * 2 * 9, ag); q8v4_dot(wx, yi + sb * 2 * 9, au);
                    }
                } else if constexpr (TG != GGML_TYPE_Q8_0) {
                    constexpr int W = Q4K<TG>::W, GG = Q4K<TG>::G;
                    const size_t off = (size_t) A.ids[z] * A.gm + (size_t) r * A.gr;
                    for (int sb = wave; sb < Q4_E / (256 * GG); sb += 8) {
#pragma unroll 1   // gate then up through the same code (instruction fetch, see above); each sum as before
                        for (int m2 = 0; m2 < 2; ++m2) {
                            float a = m2 ? au : ag;
                            kq_sb_r<TG>((m2 ? A.Wu : A.Wg) + off + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, ysum + sb * 8 * GG, a, tl);
                            if (m2) au = a; else ag = a;
                        }
                    }
                }
                rg[wave][lane] = ag; ru[wave][lane] = au;
            }
            __syncthreads();
            if (nr == 0) { RS_TS(11) }
            if (wave == 0) {
                float g = 0.0f, u = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
                q8_1_store_f((g / (1.0f + expf(-g))) * u, (block_q8_1 *) (lh + nr * 18), lane);
            }
            __syncthreads();
        }
        auto put = [&](int rr) {   // the items' q8_1 blocks to VRAM; rr: their first row group (mine, then the other card's)
            for (int k = tid; k < nr * 18; k += BT) {
                const int i = b + (k / 18) * G, z = zof(i / nrg), r = rr + i % nrg;
                int * d = (int *) (z >= nz ? A.shq + (size_t) (z - nz) * (FF / 32) : A.hq + (size_t) z * (FF / 32)) + r * 18;
                d[k % 18] = lh[k];
            }
        };
        RS_TS(4)
        put(r0);
        if (A.two) { if (nr && !A.dcol) { xswap(A, lh, nr * 18, 256, seq, 12); put(nrg - r0); } ++seq; }   // dcol: the down needs only this card's half
        RS_TS(5)
    }
    gbar(A, gen++);
    RS_TS(6)
    // ---- down: items (column, row group), a wave an expert + the shared one (k_q4_down's body)
    {
        constexpr int NB = FF / 32;
        __shared__ int yi[KX * NB * 9], ysum[KX * NB], ys16[KX * NB * 2];
        __shared__ float dn[8][64];
        __shared__ float lo[MR * 64], lo2[MR * 64];
        // dcol: every row group, K = this card's half of the hidden (q8_1 blocks bo .. bo + nbl of each row; shared expert
        // q8v4 superblocks s0b .. s1b of its whole matrix)
        const bool dc = A.two && A.dcol;
        const int nbl = dc ? NB / 2 : NB, bo = dc ? A.card * (NB / 2) : 0;
        const int s0b = dc ? A.card * (FF / 128) : 0, s1b = s0b + (dc ? FF / 128 : FF / 64);
        const int ng = dc ? Q4_E / 64 : A.two ? Q4_E / 128 : Q4_E / 64, g0 = A.two && !dc ? A.card * ng : 0, k = wave;
        // more than one column: items row group major (the same rows of every column side by side: an expert that several
        // columns picked, and the shared expert, are read once from HBM and then from L2, with plain loads, tld)
        const bool tld = C > 1 && A.ord;
        auto it_t = [&](int i) { return tld ? i % C : i / ng; };
        auto it_r = [&](int i) { return tld ? i / C : i % ng; };
        // one column: blocks with no routed item compute the shared expert's rows (item i in block G - 1 - i) at the same time
        const bool hlp = A.shx && C * ng * 2 <= G;
        if (hlp && b >= G - C * ng) {
            const int i = G - 1 - b, t = i / ng, r = g0 + i % ng;
            if (wave == 0) {
                const uint8_t * base = A.Sd + (size_t) r * A.sdr;
                const int * yb = (const int *) (A.shq + (size_t) t * NB);
                float a = 0.0f;
#pragma unroll 1
                for (int sb = s0b; sb < s1b; sb += 2) {
                    uint32_t wv[17], wx[17];
                    q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                    q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
                A.shx[i * 64 + lane] = a;
                __threadfence();
                if (lane == 0) __hip_atomic_store(A.shf + i, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        int nr = 0, lt = -1;
        for (int i = b; i < C * ng; i += G, ++nr) {
            const int t = it_t(i), r = g0 + it_r(i);
            if (t != lt) {
                __syncthreads();
                const int * s0 = (const int *) (A.hq + (size_t) t * KX * NB);
                for (int q = tid; q < KX * nbl * 9; q += BT) { const int kk = q / (nbl * 9), j = q % (nbl * 9); yi[q] = s0[(kk * NB + bo) * 9 + j]; }
                __syncthreads();
                for (int q = tid; q < KX * nbl; q += BT) {
                    int l0 = 0, h0 = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { l0 = g9_sdot4(0x01010101, yi[q * 9 + 1 + j], l0, false); h0 = g9_sdot4(0x01010101, yi[q * 9 + 5 + j], h0, false); }
                    ysum[q] = l0 + h0; ys16[2 * q] = l0; ys16[2 * q + 1] = h0;
                }
                __syncthreads();
                lt = t;
            }
            if (nr == 0) { RS_TS(14) }
            float a = 0.0f;
            const int * yb = yi + k * nbl * 9;
            if (TD == GGML_TYPE_Q8_0) {
                const uint8_t * base = A.Wd + (size_t) A.ids[t * KX + k] * A.dm + (size_t) r * A.dr;
#pragma unroll 1
                for (int sb = 0; sb < nbl / 2; sb += 2) {
                    uint32_t wv[17], wx[17];
                    v4_words_tl<17>(base + (size_t) sb * 17 * 256, lane, wv, tld); v4_words_tl<17>(base + (size_t) (sb + 1) * 17 * 256, lane, wx, tld);
                    q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
            } else if constexpr (TD != GGML_TYPE_Q8_0) {
                constexpr int W = Q4K<TD>::W, GG = Q4K<TD>::G;
                const uint8_t * base = A.Wd + (size_t) A.ids[t * KX + k] * A.dm + (size_t) r * A.dr;
                if constexpr (TD == GGML_TYPE_Q6_K) {
                    // dc: one ggml block a row, v4's tail layout (a word every 256 bytes). Else the row's one v4 superblock
                    // (FF = 512: 2 blocks, 105 words, the second from byte 210), a block a trip: quads 13 bk .. + 12 and
                    // one more word, the second block moved 2 bytes down (q4rd32's alignbyte), so both blocks run
                    // through one copy of q6k_blk_r and a gets block 0 then block 1, as kq_sb added them
                    static_assert(FF == 512 && W == 105, "one v4 Q6_K superblock a row");
                    const int nbk = dc ? 1 : 2;
#pragma unroll 1
                    for (int bk = 0; bk < nbk; ++bk) {
                        uint32_t w6[53];
                        if (dc) {
                            if (tld) {
#pragma unroll
                                for (int q = 0; q < 53; ++q) w6[q] = ((const Q4G uint32_t *) (base + q * 256))[lane];
                            } else {
#pragma unroll
                                for (int q = 0; q < 53; ++q) w6[q] = __builtin_nontemporal_load((const Q4G uint32_t *) (base + q * 256) + lane);
                            }
                        } else {
                            const uint8_t * s6 = base + (size_t) bk * 13 * 1024;
#pragma unroll
                            for (int q = 0; q < 13; ++q) {
                                const q4u4 v = __builtin_nontemporal_load((const Q4G q4u4 *) (s6 + q * 1024) + lane);
                                w6[4 * q] = v.x; w6[4 * q + 1] = v.y; w6[4 * q + 2] = v.z; w6[4 * q + 3] = v.w;
                            }
                            // word 52 of block 0 is quad 13's first; word 104 (block 1's last) is v4's tail word
                            w6[52] = __builtin_nontemporal_load(bk ? (const Q4G uint32_t *) (base + 26 * 1024) + lane
                                                                   : (const Q4G uint32_t *) (base + 13 * 1024) + 4 * lane);
                            if (bk) {
#pragma unroll
                                for (int q = 0; q < 53; ++q) w6[q] = __builtin_amdgcn_alignbyte(q < 52 ? w6[q + 1] : 0u, w6[q], 2);
                            }
                        }
                        a += q6k_blk_r(w6, yb + bk * 8 * 9, ys16 + 2 * k * nbl + 16 * bk);
                    }
                } else {
#pragma unroll 1
                    for (int sb = 0; sb < nbl / 8; ++sb) kq_sb_r<TD>(base + (size_t) sb * W * 256, lane, yb + sb * 8 * 9, ysum + k * nbl + sb * 8, a, tld);
                }
            }
            dn[k][lane] = a;
            __syncthreads();
            if (k == 0) {
                float s = 0.0f;
                for (int j = 0; j < KX; ++j) s += A.wts[t * KX + j] * dn[j][lane];
                lo[nr * 64 + lane] = s;
            }
            __syncthreads();
        }
        RS_TS(7)
        if (hlp) {   // the helper's rows (nr is 0 or 1 here)
            if (nr && tid == 0) {
                const unsigned long long t0 = wall_clock64();
                while ((int) (__hip_atomic_load(A.shf + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - tok) < 0) {
                    __builtin_amdgcn_s_sleep(1);
                    if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
                }
            }
            __syncthreads();
            if (nr && wave == 0) lo[lane] += __hip_atomic_load(A.shx + b * 64 + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) * A.sg[b / ng];
        }
        // dcol: the shared expert's 4 superblocks (this card's half) of item j on waves 4 (j % 2) .. + 3, two items a pass,
        // the 4 partials added in superblock order
        else if (dc) {
            __shared__ float shp[2][4][64];
            for (int j0 = 0; j0 < nr; j0 += 2) {
                const int j = j0 + wave / 4, q = wave % 4;
                if (j < nr) {
                    const int i = b + j * G, t = it_t(i), r = it_r(i), sb = s0b + q;
                    uint32_t wv[17];
                    v4_words_tl<17>(A.Sd + (size_t) r * A.sdr + (size_t) sb * 17 * 256, lane, wv, tld);
                    float a = 0.0f;
                    q8v4_dot(wv, (const int *) (A.shq + (size_t) t * NB) + sb * 2 * 9, a);
                    shp[wave / 4][q][lane] = a;
                }
                __syncthreads();
                if (wave < 2 && j0 + wave < nr) {
                    const int jj = j0 + wave, t = it_t(b + jj * G);
                    lo[jj * 64 + lane] += (((shp[wave][0][lane] + shp[wave][1][lane]) + shp[wave][2][lane]) + shp[wave][3][lane]) * A.sg[t];
                }
                __syncthreads();
            }
        }
        // the shared expert: item j of this block in wave j % 8, all at once
        else for (int j = wave; j < nr; j += 8) {
            const int i = b + j * G, t = it_t(i), r = g0 + it_r(i);
            const uint8_t * base = A.Sd + (size_t) r * A.sdr;
            const int * yb = (const int *) (A.shq + (size_t) t * NB);
            float a = 0.0f;
#pragma unroll 1
            for (int sb = s0b; sb < s1b; sb += 2) {
                uint32_t wv[17], wx[17];
                q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
            }
            lo[j * 64 + lane] += a * A.sg[t];
        }
        __syncthreads();
        RS_TS(8)
        auto put = [&](int gg) { for (int q = tid; q < nr * 64; q += BT) { const int i = b + (q / 64) * G; A.out[(size_t) it_t(i) * Q4_E + (gg + it_r(i)) * 64 + q % 64] = lo[q]; } };
        if (dc) {   // the other card's partial of the same rows; own + other (commutative: both cards get the same floats)
            if (nr) {
                for (int q = tid; q < nr * 64; q += BT) lo2[q] = lo[q];
                xswap(A, (int *) lo, nr * 64, 1024, seq, 13);
                for (int q = tid; q < nr * 64; q += BT) { const int i = b + (q / 64) * G; A.out[(size_t) it_t(i) * Q4_E + it_r(i) * 64 + q % 64] = lo2[q] + lo[q]; }
            }
            ++seq;
        } else {
            put(g0);
            if (A.two) { if (nr) { xswap(A, (int *) lo, nr * 64, 1024, seq, 13); put(ng - g0); } ++seq; }
        }
        RS_TS(9)
        if (A.ts && tid == 0) A.ts[b * 16 + 15] += 1;
        if (A.ts && b == 0 && tid == 0) {   // debug: distinct routed experts of this launch's columns (after the timed phases)
            int nd = 0;
            for (int z = 0; z < C * KX; ++z) { bool f = true; for (int q = 0; q < z; ++q) if (A.ids[q] == A.ids[z]) { f = false; break; } nd += f; }
            A.ts[60 * 16] += nd;
        }
    }
}
} // namespace rs

// src [n][w ints, ss apart] is this rank's half of the rows of dst (ds apart): rank r's half starts at int r w. Both halves -> dst
__global__ void __launch_bounds__(256) k_rs_join(const int * __restrict__ src, int64_t ss, int * __restrict__ dst, int64_t ds, int w, int n, int rank,
        int * __restrict__ mine, const int * __restrict__ other, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int g0 = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n4 = n * w / 4, w4 = w / 4;
    const bool put = src != dst + rank * w;
    for (int i = g0; i < n4; i += gn) {
        const int r = i / w4, c = (i % w4) * 4;
        const int4 v = *(const int4 *) (src + r * ss + c);
        ((int4 *) mine)[i] = v;
        if (put) *(int4 *) (dst + r * ds + rank * w + c) = v;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = g0; i < n4; i += gn) *(int4 *) (dst + (i / w4) * ds + (rank ^ 1) * w + (i % w4) * 4) = ((const int4 *) other)[i];
}

// rows src [n][w ints, ss apart] -> dst (ds apart)
__global__ void __launch_bounds__(256) k_rs_copy(const int * __restrict__ src, int64_t ss, int * __restrict__ dst, int64_t ds, int w, int n) {
    const int w4 = w / 4;
    const int64_t n4 = (int64_t) n * w4;
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n4; i += (int64_t) gridDim.x * 256)
        *(int4 *) (dst + (i / w4) * ds + (i % w4) * 4) = *(const int4 *) (src + (i / w4) * ss + (i % w4) * 4);
}

// shares TsComm::sum's buffers, flags and sequence numbers. From G9_RS_DMA KiB (default 128; 0: never) the halves move with
// the copy engine: a kernel writes host memory at a third of the link's rate
void TsComm::join(int r, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s) {
    const int step = (int) (TS_FLOATS / w);
    for (int o = 0; o < n; o += step) {
        const int m = std::min(step, n - o);
        const uint32_t q = ++seq[r];
        const int slot = q & 1, nb = std::max(1, std::min(TS_NB, (m * w + 2047) / 2048));
        int * fm = dflags[r] + (size_t) (r * 2 + slot) * TS_NB * TS_FS, * fo = dflags[r] + (size_t) ((r ^ 1) * 2 + slot) * TS_NB * TS_FS;
        static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
        const size_t by = (size_t) m * w * 4;
        if (dma && by >= dma) {
            const int * sp = (const int *) src + o * ss;
            int * dp = (int *) dst + o * ds, * out = (int *) stg[r], * in = out + TS_FLOATS;
            const unsigned gb = (unsigned) std::min<size_t>(240, (by / 16 + 255) / 256);
            if (ss != w) { k_rs_copy<<<gb, 256, 0, s>>>(sp, ss, out, w, w, m); } else out = (int *) sp;
            G9_CK(hipMemcpyAsync(buf[r] + slot * TS_FLOATS, out, by, hipMemcpyDeviceToHost, s));
            k_rs_join<<<1, 256, 0, s>>>(sp, ss, dp, ds, w, 0, r, (int *) dbuf[r][r], (const int *) dbuf[r][r ^ 1], fm, fo, (int) q, derr[r], limit[r]);
            G9_CK(hipMemcpyAsync(in, buf[r ^ 1] + slot * TS_FLOATS, by, hipMemcpyHostToDevice, s));
            if (sp != dp + r * w) k_rs_copy<<<gb, 256, 0, s>>>(out, w, dp + r * w, ds, w, m);
            k_rs_copy<<<gb, 256, 0, s>>>(in, w, dp + (r ^ 1) * w, ds, w, m);
            continue;
        }
        k_rs_join<<<nb, 256, 0, s>>>((const int *) src + o * ss, ss, (int *) dst + o * ds, ds, w, m, r, (int *) dbuf[r][r] + slot * TS_FLOATS,
                                     (const int *) dbuf[r][r ^ 1] + slot * TS_FLOATS, fm, fo, (int) q, derr[r], limit[r]);
    }
}

// layer il's FFN on xn_ (nt columns) -> t_, both cards; false: not applicable (nothing run)
bool Qwen35::q4_moe_rs(int il, int nt) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used;
    const DevMat & Wg = M(L(il, "ffn_gate_exps.weight")), & Wu = M(L(il, "ffn_up_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
    const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
    if (K != rs::KX || F != rs::FF || E != Q4_E || c.n_expert != rs::NE || !ws || nt > 16) return false;
    auto ok = [](const DevMat & W, int64_t K_, int64_t N_, bool shared) {
        const ggml_type t = W.L.type;
        const int sb = t == GGML_TYPE_Q8_0 ? 64 : t == GGML_TYPE_Q6_K ? 512 : 256;
        return !W.L.row && (t == GGML_TYPE_Q8_0 || (!shared && (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K))) && W.L.K == K_ &&
               W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / sb && W.L.n_rg == N_ / 64 && (!shared || W.L.n_mat == 1);
    };
    const bool fcol = Wd.L.K == F / 2;   // G9_RS_FFN_COL (tsplit.inc rs_fcol): half the columns, every row
    auto okd = [&](const DevMat & W) {
        if (!fcol) return ok(W, F, E / 2, false);
        if (W.L.type == GGML_TYPE_Q6_K)   // one 210-byte block a row: v4's tail layout only (53 words)
            return !W.L.row && W.L.K == F / 2 && W.L.N == E && W.L.nsb_full == 0 && W.L.rem == 1 && W.L.W_tail == 53 && W.L.n_rg == E / 64;
        return ok(W, F / 2, E, false);
    };
    if (!ok(Wg, E, F / 2, false) || !ok(Wu, E, F / 2, false) || !okd(Wd) || !ok(Sg, E, F, true) || !ok(Su, E, F, true) || !ok(Sd, F, E, true) ||
        Wg.L.type != Wu.L.type || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes || Sg.L.rg_bytes != Su.L.rg_bytes) return false;
    const ggml_type tg = Wg.L.type, td = Wd.L.type;
    auto * kern = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>
                : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K> : nullptr;
    if (!kern) return false;
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    const int r = ts_rank_;
    TsComm & C = *comm_;
    if (!rs_bar_.p) { rs_bar_.alloc(256); G9_CK(hipMemsetAsync(rs_bar_.p, 0, 256, st_)); }
    rs::FfnArgs A{};
    A.Wr = Vv(L(il, "ffn_gate_inp.weight")); A.ws = ws;
    A.gm = Wg.L.mat_bytes; A.gr = Wg.L.rg_bytes; A.dm = Wd.L.mat_bytes; A.dr = Wd.L.rg_bytes; A.sgr = Sg.L.rg_bytes; A.sdr = Sd.L.rg_bytes;
    // the kernel counts row groups over the whole matrix; the routed experts hold this rank's half only
    A.Wg = Wg.d - (size_t) r * (F / 128) * A.gr; A.Wu = Wu.d - (size_t) r * (F / 128) * A.gr;
    A.Wd = fcol ? Wd.d : Wd.d - (size_t) r * (E / 128) * A.dr; A.dcol = fcol;
    static const int ord = getenv("G9_RS_ORD") ? atoi(getenv("G9_RS_ORD")) : 1;
    A.ord = ord;
    A.Sg = Sg.mat(0); A.Su = Su.mat(0); A.Sd = Sd.mat(0);
    A.x = x; A.y = (const block_q8_1 *) q8_.p; A.lg = mlog_.as<float>();
    A.ids = msel_.as<int>(); A.wts = (float *) (A.ids + (size_t) mnb_ * K); A.sg = A.wts + (size_t) mnb_ * K;
    A.hq = (block_q8_1 *) mhq_.p; A.shq = (block_q8_1 *) q8b_.p; A.out = t_.as<float>();
    A.bar = rs_bar_.as<unsigned>(); A.card = r; A.two = 1;
    A.mine = C.rb[r][r]; A.other = C.rb[r][r ^ 1]; A.fm = C.rf[r][r]; A.fo = C.rf[r][r ^ 1]; A.err = C.derr[r]; A.lim = C.limit[r];
    A.scale = c.expert_weights_scale;
    static const bool shh = !getenv("G9_RS_SHH") || atoi(getenv("G9_RS_SHH")) != 0;   // one column: shared expert down on idle blocks
    static float * shx[16] = {};
    if (shh && nt == 1 && ts_dev_ < 16) {
        if (!shx[ts_dev_]) { G9_CK(hipMalloc((void **) &shx[ts_dev_], 64 * 64 * 4 + 64 * 4)); G9_CK(hipMemsetAsync(shx[ts_dev_], 0, 64 * 64 * 4 + 64 * 4, st_)); }
        A.shx = shx[ts_dev_]; A.shf = (unsigned *) (shx[ts_dev_] + 64 * 64);
    }
    // G9_FFN_TS=N (debug): per-phase ticks, printed every N launches (N < 2: 4000) for each column count separately
    static const bool ts_on = getenv("G9_FFN_TS") != nullptr;
    static const long ts_every = ts_on && atoi(getenv("G9_FFN_TS")) > 1 ? atoi(getenv("G9_FFN_TS")) : 4000;
    static unsigned long long * tsb[2][9] = {};
    static long tsn[2][9] = {};
    if (ts_on && nt <= 8) {
        if (!tsb[r][nt]) { G9_CK(hipMalloc((void **) &tsb[r][nt], 64 * 16 * 8)); G9_CK(hipMemsetAsync(tsb[r][nt], 0, 64 * 16 * 8, st_)); }
        A.ts = tsb[r][nt];
    }
    kern<<<60, rs::BT, 0, st_>>>(A, nt, rs_gen_ + 1, (int) (C.seq2[r] + 1));
    rs_gen_ += 3; C.seq2[r] += 2;
    if (A.ts && ++tsn[r][nt] % ts_every == 0) {
        unsigned long long h[64 * 16];
        G9_CK(hipStreamSynchronize(st_));
        G9_CK(hipMemcpy(h, tsb[r][nt], sizeof h, hipMemcpyDeviceToHost));
        G9_CK(hipMemsetAsync(tsb[r][nt], 0, sizeof h, st_));
        int khz = 0; G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ts_dev_));
        const double us = 1e3 / khz;
        static const char * nm[16] = {"router", "gbar1", "route", "gbar2", "gu", "xswap1", "gbar3", "down", "shared", "xswap2", "gu.y", "gu.dot", "spin1", "spin2", "dn.y", "n"};
        std::string l;
        double tot0 = 0;
        for (int k = 0; k < 15; ++k) {
            if (!*nm[k]) continue;
            double mx = 0, sm = 0; int nb = 0;
            for (int bb = 0; bb < 60; ++bb) { if (!h[bb * 16 + 15]) continue; const double v = h[bb * 16 + k] * us / h[bb * 16 + 15]; mx = std::max(mx, v); sm += v; ++nb; }
            if (k != 12 && k != 13) tot0 += h[k] * us / std::max<unsigned long long>(1, h[15]);
            char c[96]; snprintf(c, 96, " %s %.1f/%.1f/%.1f", nm[k], h[k] * us / std::max<unsigned long long>(1, h[15]), nb ? sm / nb : 0, mx); l += c;
        }
        fprintf(stderr, "ffn-ts card %d nt %d, %llu calls (us: block0/mean/max):%s | block0 total %.1f | distinct experts %.2f\n", r, nt, h[15], l.c_str(), tot0,
                (double) h[60 * 16] / std::max<unsigned long long>(1, h[15]));
    }
    return true;
}
