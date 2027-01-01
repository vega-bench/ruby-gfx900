// Two-card row split (G9_RSPLIT=a,b), included by qwen35.hip after tsplit.inc (inside namespace g9).
//
// Two ranks as in tsplit.inc, but every matrix is cut by its OUTPUT rows and the halves are exchanged whole: each number is
// computed by one card with the one-card arithmetic, so the result is the one-card result bit for bit. Cut so far: the
// trunk's routed experts (most of the weights); everything else is mirrored.
//
// k_ffn is a layer's router, routed + shared experts and their sum in one launch (the arithmetic of k_q4_router, k_q4_gu
// and k_q4_down), with both exchanges inside: 64 blocks of 8 waves that pass grid barriers together, so all must be
// resident at once (one block a CU; a block that cannot start would keep the others waiting: every wait has a deadline).

// Opt-in dynamic MoE tail pruning threshold (G9_Q4_MOE_PRUNE, float default 0.0f):
// when > 0.0f, drop routed experts past top-2 whose normalized softmax weight is below threshold and renormalize,
// allowing k_ffm / k_ffm_1c / k_ffn to skip reading dropped tail experts' HBM2 weights completely.
static float q4_moe_prune() {
    static const float v = [] {
        const char * e = getenv("G9_Q4_MOE_PRUNE");
        if (!e || !*e) return 0.0f;
        const float f = (float) atof(e);
        return f > 0.0f ? f : 0.0f;
    }();
    return v;
}
// Opt-in cooperative fused Router + MoE dispatch (G9_Q4_FUSE_RFFM, default 0):
// - single-card Qwen4: fuses k_q4_router_r5 -> k_q4_gu -> k_q4_down into 1 persistent 64-block launch (rs::k_ffm_1c)
// - dual-card G9_RSPLIT=0,1: enables parallel 256-thread R5 rank-sort routing inside k_ffm
static bool q4_fuse_rffm() {
    static const bool on = getenv("G9_Q4_FUSE_RFFM") && atoi(getenv("G9_Q4_FUSE_RFFM")) != 0;
    return on;
}

namespace rs {
constexpr int RS_G = 64;   // blocks of k_ffn and k_ffm, every CU of an MI25 (one number: both count on the same barrier)
constexpr int BT = 512, NE = 256, KX = 8, FF = 512, FS = TS_FS;
enum { RS_TAG = 2 };
struct FfnArgs {
    const float * Wr, * ws; const uint8_t * Wg, * Wu, * Wd, * Sg, * Su, * Sd;
    size_t gm, gr, um, ur, dm, dr, sgr, sdr;   // matrix and row-group bytes: gate, up, down, shared gate, shared down
    const float * x; const block_q8_1 * y; float * lg; int * ids; float * wts, * sg; block_q8_1 * hq, * shq; float * out;
    unsigned * bar; int card, two;          // two: rows split over 2 cards; bit 1 (RS_TAG): xswap's data carries the exchange number
    int dcol;                               // G9_RS_FFN_COL: the routed down cut by columns (this card's 256 channels, all rows)
    int ord;                                // G9_RS_ORD: more than one column, repeats of an expert side by side, plain loads
    int * mine; const int * other; int * fm; const int * fo; int * err; unsigned long long lim; float scale;
    unsigned long long * ts;                // G9_FFN_TS: per-block phase ticks (debug), null: off
    float * shx; unsigned * shf;            // one column: the shared expert's down rows, computed by idle blocks, and their flags
    int oc0, oc1;                           // G9_HC_OWN: this card's columns, the only ones whose output it needs (0, 0: all of them)
    const uint4 * Wb;                       // Wr's rows, then ws, as BF16 (k_bf16_pack; the published weights are BF16), null: they are not
    const uint8_t * const * Wg_p, * const * Wu_p, * const * Wd_p;   // ExpCache: per-expert base pointers (null: contiguous Wg/Wu/Wd)
    uint32_t * exp_hits;                    // ExpCache: [NE] atomic hit counters (null: off)
    float prune;                            // G9_Q4_MOE_PRUNE (0.0f = off): tail expert pruning threshold (keep >= top-2)
    int fuse_r5;                            // G9_Q4_FUSE_RFFM: parallel R5 256-thread rank-sort routing in k_ffm / k_ffm_1c
    int ovl;                                // G9_RS_P2P_OVERLAP: routed-only k_ffm writing partial out (overlapped P2P + shared)
};
// phase timers, through LDS (a global load here would wait behind the weights in flight): tsl[15] is the last stamp
#define RS_TS(ph) if (A.ts) { const uint32_t n_ = (uint32_t) wall_clock64(); if (threadIdx.x == 0) { tsl[ph] += n_ - tsl[15]; tsl[15] = n_; } }
#define RS_TS0 __shared__ uint32_t tsl[16]; if (A.ts) { const uint32_t n_ = (uint32_t) wall_clock64(); if (threadIdx.x < 16) tsl[threadIdx.x] = threadIdx.x == 15 ? n_ : 0u; }
#define RS_TSW if (A.ts && threadIdx.x == 0) { for (int k = 0; k < 15; ++k) A.ts[blockIdx.x * 16 + k] += tsl[k]; A.ts[blockIdx.x * 16 + 15] += 1; }
__device__ __forceinline__ void gbar(const FfnArgs & A, unsigned gen) {
    unsigned * c = A.bar;
    __threadfence(); __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(c, 1u);
        if (!ts_failed()) {
            const unsigned long long t0 = wall_clock64();   // a block that never starts (grid not resident at once) must not hang the card
            for (unsigned p = 0; (int) (__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - gen * gridDim.x) < 0; ++p) {
                __builtin_amdgcn_s_sleep(1);
                if ((p & 63u) == 63u && ts_failed()) break;
                if (A.lim && wall_clock64() - t0 > A.lim) { ts_trip_cnt(A.err); break; }
            }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}
// this block's n ints at src (LDS) to the other card's block with the same index, and its ints back into src
// RS_TAG (G9_RS_TAG, a bit of A.two, so the kernels' arguments stay as they were): three ints and seq in one 16-byte store,
// so the data is its own flag: the reader takes a group once its fourth int is seq. One trip over the bus an exchange, not
// two (the flag, then the data). With RS_G = 64 blocks and (1 << 17) ints a slot, each block owns 2048 ints (up to 512 groups
// = 1536 ints payload, comfortably above MR * 64 = 896).
typedef int xs_i4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void xswap(const FfnArgs & A, int * src, int n, int cap, int seq, int sp = -1) {
    if (A.two & RS_TAG) {
        const int b = blockIdx.x, base = (seq & 1) * (1 << 17) + b * 2048, g = threadIdx.x, ng = (n + 2) / 3;
        if (g < ng) {
            xs_i4 v = {src[3 * g], 3 * g + 1 < n ? src[3 * g + 1] : 0, 3 * g + 2 < n ? src[3 * g + 2] : 0, seq};
            *(volatile xs_i4 *) (A.mine + base + 4 * g) = v;
        }
        __syncthreads();   // src is read
        if (g < ng) {
            const volatile xs_i4 * p = (const volatile xs_i4 *) (A.other + base + 4 * g);
            const unsigned long long t0 = wall_clock64();
            xs_i4 v = *p;
            if (!ts_failed()) {
                for (unsigned k = 0; v.w != seq; ++k) {
                    if ((k & 63u) == 63u && ts_failed()) break;
                    if (A.lim && wall_clock64() - t0 > A.lim) { ts_trip_cnt(A.err); break; }
                    v = *p;
                }
            }
            if (A.ts && sp >= 0 && g == 0) A.ts[b * 16 + sp] += wall_clock64() - t0;
            src[3 * g] = v.x;
            if (3 * g + 1 < n) src[3 * g + 1] = v.y;
            if (3 * g + 2 < n) src[3 * g + 2] = v.z;
        }
        __syncthreads();
        return;
    }
    const int b = blockIdx.x, o = (seq & 1) * (1 << 17) + b * cap;
    for (int i = threadIdx.x; i < n; i += BT) A.mine[o + i] = src[i];
    __threadfence_system(); __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(A.fm + (b * 2 + (seq & 1)) * FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (!ts_failed()) {
            const unsigned long long t0 = wall_clock64();
            for (unsigned p = 0; __hip_atomic_load(A.fo + (b * 2 + (seq & 1)) * FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq < 0; ++p) {
                __builtin_amdgcn_s_sleep(1);
                if ((p & 63u) == 63u && ts_failed()) break;
                if (A.lim && wall_clock64() - t0 > A.lim) { ts_trip_cnt(A.err); break; }
            }
            if (A.ts && sp >= 0) A.ts[b * 16 + sp] += wall_clock64() - t0;
        }
    }
    __syncthreads(); __threadfence_system();
    for (int i = threadIdx.x; i < n; i += BT) src[i] = A.other[o + i];
    __syncthreads();
}
constexpr int CM = 24;   // most columns (Qwen35::NMAX)
constexpr int MR = 24;   // most rounds (items a block) of a phase (up to G >= 36 for C = 24)
static_assert(RS_G * 2048 <= (1 << 17) && (MR * 64 + 2) / 3 * 4 <= 2048 && (MR * 64 + 2) / 3 <= BT, "xswap: the tagged form");

// v4_words, or with tl plain loads that stay in L2 (more than one column: the items of an expert that several columns
// picked run side by side, so the later reads of its words hit L2 instead of HBM)
template <int W>
static __device__ __forceinline__ void v4_words_tl(const uint8_t * __restrict__ sb, int lane, uint32_t (&w)[W], bool tl) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const Q4G q4u4 * p = (const Q4G q4u4 *) (sb + q * 1024) + lane;
        const q4u4 v = tl ? *p : g9_nt_load(p);
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int k = 4 * Q; k < W; ++k) {
        const Q4G uint32_t * p = (const Q4G uint32_t *) (sb + Q * 1024 + (k - 4 * Q) * 256) + lane;
        w[k] = tl ? *p : g9_nt_load(p);
    }
}

// gfx900: a cold instruction cache line costs about 0.25 us, and straight-line code runs once a launch, so k_ffn was bound
// by instruction fetch (the emulated sdot4 makes a K-quant superblock ~600 instructions). kq_sb_r is kq_sb for Q4_K / Q5_K
// with the same arithmetic in the same order: the words are still loaded at once, but the 8 sub-blocks run 2 a trip through
// one copy of the code, the next trip's qs words moved into place (24 v_mov a trip).
// On gfx900 (!G9_HAS_DOT), k_ffn stages q8_1 blocks as YR-word packed-16 records (fm_rec, shared with k_ffm) in LDS and runs
// v_pk_mad_u16 (kq_sb_r_pk / q6k_blk_r_pk / q8v4_dot_pk) — 100% bit-identical with smaller I-cache and fewer VALU ops.
#if !G9_HAS_DOT && !defined(G9_NO_PK16_FFN)
#define G9_PK16_FFN 1
#else
#define G9_PK16_FFN 0
#endif
constexpr int YR = 20;   // packed-16 activation record words (shared by k_ffn and k_ffm)
// one q8_1 block s (9 words) as a record: words 0 .. 15 the bytes (0, 2), (1, 3) of each word as 16-bit pairs, 16 its scale
// (float), 17 the byte sum, 18 / 19 what the dots of type T start from: Q5_K -16 (pair sums), Q6_K -32 (pair sums of each
// 16 values), so a half's true sum stays in 16 bits (q - 16, q - 32 times +-127)
template <ggml_type T> static __device__ __forceinline__ void fm_rec(const uint32_t (&s)[9], uint32_t * r) {
    uint32_t v[16], h[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t a = 0u;
#pragma unroll
        for (int k = 4 * g; k < 4 * g + 4; ++k) { v[2 * k] = g9_sx_even(s[1 + k]); v[2 * k + 1] = g9_sx_odd(s[1 + k]); a = g9_pkadd(a, g9_pkadd(v[2 * k], v[2 * k + 1])); }
        h[g] = a;
    }
    const uint32_t al = g9_pkadd(h[0], h[1]);
    const g9_us2 c = T == GGML_TYPE_Q6_K ? (g9_us2) {32, 32} : (g9_us2) {16, 16};
    auto neg = [&](uint32_t x) { return __builtin_bit_cast(uint32_t, (g9_us2) ((g9_us2) {0, 0} - __builtin_bit_cast(g9_us2, x) * c)); };
    const uint32_t i0 = T == GGML_TYPE_Q5_K ? neg(al) : T == GGML_TYPE_Q6_K ? neg(h[0]) : 0u, i1 = T == GGML_TYPE_Q6_K ? neg(h[1]) : 0u;
    uint4 * o = (uint4 *) r;
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = make_uint4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
    o[4] = make_uint4(__float_as_uint(q8_h2f(s[0] & 0xFFFFu)), (uint32_t) g9_hadd16(al), i0, i1);
}
// packed-16 Q8_0 superblock dot against 2 YR-word LDS records (bit-identical to q8v4_dot)
static __device__ __forceinline__ void q8v4_dot_pk(const uint32_t (&w)[17], const uint32_t * __restrict__ yr, float & acc) {
    const uint32_t bias = g9_pkbias_s();
    {
        const float dw = q8_h2f(w[0] & 0xFFFFu), dy = __uint_as_float(yr[16]);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t a0 = __builtin_amdgcn_alignbyte(w[2 * h + 1], w[2 * h], 2);
            const uint32_t a1 = __builtin_amdgcn_alignbyte(w[2 * h + 2], w[2 * h + 1], 2);
            const uint32_t p0 = g9_pkmadv(g9_sx_odd(a0), yr[4 * h + 1], g9_pkmadvs(g9_sx_even(a0), yr[4 * h], bias));
            const uint32_t p1 = g9_pkmadv(g9_sx_odd(a1), yr[4 * h + 3], g9_pkmadvs(g9_sx_even(a1), yr[4 * h + 2], bias));
            acc += dw * dy * (float) (int) g9_sad_u16(p0, g9_sad_u16(p1, 0xFFFE0000u));
        }
    }
    {
        const float dw = q8_h2f(w[8] >> 16), dy = __uint_as_float(yr[YR + 16]);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t a0 = w[9 + 2 * h], a1 = w[10 + 2 * h];
            const uint32_t p0 = g9_pkmadv(g9_sx_odd(a0), yr[YR + 4 * h + 1], g9_pkmadvs(g9_sx_even(a0), yr[YR + 4 * h], bias));
            const uint32_t p1 = g9_pkmadv(g9_sx_odd(a1), yr[YR + 4 * h + 3], g9_pkmadvs(g9_sx_even(a1), yr[YR + 4 * h + 2], bias));
            acc += dw * dy * (float) (int) g9_sad_u16(p0, g9_sad_u16(p1, 0xFFFE0000u));
        }
    }
}
// packed-16 kq_sb_r (Q4_K / Q5_K): loads qs in two 16-word halves and rolls sub (0, 1) so peak VGPRs stay well under 64
template <ggml_type T>
static __device__ __forceinline__ void kq_sb_r_pk(const uint8_t * __restrict__ sb, int lane, const uint32_t * __restrict__ yr,
                                                  float & acc, bool tl = false) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int SC = 4;
    auto ld4 = [&](int q) { const Q4G q4u4 * p = (const Q4G q4u4 *) (sb + (size_t) q * 1024) + lane; return tl ? *p : g9_nt_load(p); };
    uint32_t hdr[4];
    { const q4u4 v = ld4(0); hdr[0] = v.x; hdr[1] = v.y; hdr[2] = v.z; hdr[3] = v.w; }
    uint32_t qh[q5 ? 8 : 1];
    if constexpr (q5) {
#pragma unroll
        for (int q = 0; q < 2; ++q) { const q4u4 v = ld4(1 + q); qh[4 * q] = v.x; qh[4 * q + 1] = v.y; qh[4 * q + 2] = v.z; qh[4 * q + 3] = v.w; }
    }
    const float d = q8_h2f(hdr[0] & 0xFFFFu), dmin = q8_h2f(hdr[0] >> 16);
    uint32_t scp[2] = {0u, 0u}, mp[2] = {0u, 0u};
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t sc, m;
        if (ib < 4) { sc = q4rd8(hdr, SC + ib) & 63; m = q4rd8(hdr, SC + ib + 4) & 63; }
        else {
            sc = (q4rd8(hdr, SC + ib + 4) & 0xF) | ((q4rd8(hdr, SC + ib - 4) >> 6) << 4);
            m = (q4rd8(hdr, SC + ib + 4) >> 4) | ((q4rd8(hdr, SC + ib) >> 6) << 4);
        }
        scp[ib / 4] |= sc << (8 * (ib % 4)); mp[ib / 4] |= m << (8 * (ib % 4));
    }
    float sd = 0.0f, sm = 0.0f;
#pragma unroll 1
    for (int nh = 0; nh < 2; ++nh) {
        uint32_t qs[16];
        const int q0 = (q5 ? 3 : 1) + 4 * nh;
#pragma unroll
        for (int q = 0; q < 4; ++q) { const q4u4 v = ld4(q0 + q); qs[4 * q] = v.x; qs[4 * q + 1] = v.y; qs[4 * q + 2] = v.z; qs[4 * q + 3] = v.w; }
        const uint32_t scw = nh ? scp[1] : scp[0], mw = nh ? mp[1] : mp[0];
#pragma unroll 1
        for (int j0 = 0; j0 < 2; ++j0) {
            const int j = 2 * nh + j0;
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int ib = 2 * j + sub, sh = 16 * j0 + 8 * sub;
                const int sc = (int) ((scw >> sh) & 0xFFu), m = (int) ((mw >> sh) & 0xFFu);
                const uint32_t * y = yr + ib * YR;
                uint32_t a = q5 ? y[18] : 0u;
                const int s4 = 4 * sub;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t e, o;
                    if constexpr (q5) {
                        const uint32_t q = ((qs[k] >> s4) & 0x0F0F0F0Fu) | (((qh[k] >> ib) & 0x01010101u) << 4);
                        e = q & 0x00FF00FFu; o = g9_pklshr(q, 8);
                    } else {
                        e = (qs[k] >> s4) & 0x000F000Fu;
                        o = (qs[k] >> (s4 + 8)) & 0x000F000Fu;
                    }
                    a = (!q5 && k == 0) ? g9_pkmulv(e, y[2 * k]) : g9_pkmadv(e, y[2 * k], a);
                    a = g9_pkmadv(o, y[2 * k + 1], a);
                }
                const int ys = (int) y[17], dot = g9_hadd16(a) + (q5 ? 16 * ys : 0);
                const float d8 = __uint_as_float(y[16]);
                sd += d8 * (float) __mul24(dot, sc);
                sm += d8 * (float) __mul24(ys, m);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) qs[k] = qs[8 + k];
        }
    }
    acc += d * sd - dmin * sm;
}
// packed-16 Q6_K half (128 values: ql[16], qh[8], sc0, sc1), rolling s so peak VGPRs stay well below 128 (0 spills)
static __device__ __forceinline__ void q6k_half_r_pk(const uint32_t (&ql)[16], const uint32_t (&qh)[8],
                                                     uint32_t sc0, uint32_t sc1, const uint32_t * __restrict__ yr, float & sf) {
#pragma unroll 1
    for (int j = 0; j < 2; ++j) {
        const int ns = 4 * j;
        const uint32_t scw = j ? sc1 : sc0;
#pragma unroll 1
        for (int s = 0; s < 2; ++s) {
            const int ib = 2 * j + s, s8 = 16 * s;
            const uint32_t * y = yr + ib * YR;
            const float d8 = __uint_as_float(y[16]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t a = y[18 + h];
#pragma unroll
                for (int k = 4 * h; k < 4 * h + 4; ++k) {
                    const uint32_t qlw = s ? ql[8 + k] : ql[k];
                    const uint32_t q = ((qlw >> ns) & 0x0F0F0F0Fu) | (((qh[k] >> (ns + 2 * s)) & 0x03030303u) << 4);
                    a = g9_pkmadv(q & 0x00FF00FFu, y[2 * k], a);
                    a = g9_pkmadv(g9_pklshr(q, 8), y[2 * k + 1], a);
                }
                const int sc = (int) (int8_t) ((scw >> (s8 + 8 * h)) & 0xFFu);
                sf += d8 * (float) __mul24(g9_hadd16(a), sc);
            }
        }
    }
}
template <ggml_type T>
static __device__ __forceinline__ void kq_sb_r(const uint8_t * __restrict__ sb, int lane, const int * __restrict__ yb, const int * __restrict__ ysum,
                                               float & acc, bool tl = false) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int SC = 4;
    auto ld4 = [&](int q) { const Q4G q4u4 * p = (const Q4G q4u4 *) (sb + (size_t) q * 1024) + lane; return tl ? *p : g9_nt_load(p); };
    uint32_t hdr[4];
    { const q4u4 v = ld4(0); hdr[0] = v.x; hdr[1] = v.y; hdr[2] = v.z; hdr[3] = v.w; }
    uint32_t qh[q5 ? 8 : 1];
    if constexpr (q5) {
#pragma unroll
        for (int q = 0; q < 2; ++q) { const q4u4 v = ld4(1 + q); qh[4 * q] = v.x; qh[4 * q + 1] = v.y; qh[4 * q + 2] = v.z; qh[4 * q + 3] = v.w; }
    }
    const float d = q8_h2f(hdr[0] & 0xFFFFu), dmin = q8_h2f(hdr[0] >> 16);
    uint32_t scp[2] = {0u, 0u}, mp[2] = {0u, 0u};   // q4k_blk's (sc, m) of sub-block ib in byte ib % 4 of word ib / 4
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t sc, m;
        if (ib < 4) { sc = q4rd8(hdr, SC + ib) & 63; m = q4rd8(hdr, SC + ib + 4) & 63; }
        else {
            sc = (q4rd8(hdr, SC + ib + 4) & 0xF) | ((q4rd8(hdr, SC + ib - 4) >> 6) << 4);
            m = (q4rd8(hdr, SC + ib + 4) >> 4) | ((q4rd8(hdr, SC + ib) >> 6) << 4);
        }
        scp[ib / 4] |= sc << (8 * (ib % 4)); mp[ib / 4] |= m << (8 * (ib % 4));
    }
    float sd = 0.0f, sm = 0.0f;
#pragma unroll 1
    for (int nh = 0; nh < 2; ++nh) {
        uint32_t qs[16];
        const int q0 = (q5 ? 3 : 1) + 4 * nh;
#pragma unroll
        for (int q = 0; q < 4; ++q) { const q4u4 v = ld4(q0 + q); qs[4 * q] = v.x; qs[4 * q + 1] = v.y; qs[4 * q + 2] = v.z; qs[4 * q + 3] = v.w; }
        const uint32_t scw = nh ? scp[1] : scp[0], mw = nh ? mp[1] : mp[0];
#pragma unroll 1
        for (int j0 = 0; j0 < 2; ++j0) {
            const int j = 2 * nh + j0;
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int ib = 2 * j + sub, sh = 16 * j0 + 8 * sub;
                const int sc = (int) ((scw >> sh) & 0xFFu), m = (int) ((mw >> sh) & 0xFFu);
                const int * y = yb + ib * 9;
                int dot = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t q = (qs[k] >> (4 * sub)) & 0x0F0F0F0Fu;
                    if constexpr (q5) q |= ((qh[k] >> ib) & 0x01010101u) << 4;
                    dot = g9_sdot4((int) q, y[1 + k], dot, false);
                }
                const float d8 = q8_h2f((uint32_t) y[0] & 0xFFFFu);
                sd += d8 * (float) (dot * sc);
                sm += d8 * (float) (ysum[ib] * m);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) qs[k] = qs[8 + k];
        }
    }
    acc += d * sd - dmin * sm;
}
// sdot4 Q6_K half (128 values: ql[16], qh[8], sc0, sc1) — mirrors q6k_half_r_pk with zero 53-VGPR array
static __device__ __forceinline__ void q6k_half_r(const uint32_t (&ql)[16], const uint32_t (&qh)[8],
                                                  uint32_t sc0, uint32_t sc1, const int * __restrict__ yb, const int * __restrict__ ys16, float & sf) {
#pragma unroll 1
    for (int j = 0; j < 2; ++j) {
        const int ns = 4 * j;
        const uint32_t scw = j ? sc1 : sc0;
#pragma unroll 1
        for (int s = 0; s < 2; ++s) {
            const int ib = 2 * j + s, s8 = 16 * s;
            const int * y = yb + ib * 9;
            const float d8 = q8_h2f((uint32_t) y[0] & 0xFFFFu);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int dot = 0;
#pragma unroll
                for (int k = 4 * h; k < 4 * h + 4; ++k) {
                    const uint32_t qlw = s ? ql[8 + k] : ql[k];
                    const uint32_t q = ((qlw >> ns) & 0x0F0F0F0Fu) | (((qh[k] >> (ns + 2 * s)) & 0x03030303u) << 4);
                    dot = g9_sdot4((int) q, y[1 + k], dot, false);
                }
                const int sc = (int) (int8_t) ((scw >> (s8 + 8 * h)) & 0xFFu);
                sf += d8 * (float) ((dot - 32 * ys16[2 * ib + h]) * sc);
            }
        }
    }
}
// Q6_K v4 superblock (2 blocks of 210 B) streamed in two 128-value halves (27 VGPRs instead of 53)
template <bool PK>
static __device__ __forceinline__ float q6k_v4_blk(const uint8_t * __restrict__ rg, int bk, int lane,
                                                   const uint32_t * __restrict__ yr, const int * __restrict__ yb, const int * __restrict__ ys16, bool tl) {
    static_assert(Q4K<GGML_TYPE_Q6_K>::W == 105 && Q4K<GGML_TYPE_Q6_K>::G == 2, "a v4 Q6_K superblock is 2 blocks of 210 bytes");
    const uint8_t * sb = rg + (size_t) (bk / 2) * 105 * 256;
    const int odd = bk & 1;
    const uint32_t sh = 2u * (uint32_t) odd;
    const Q4G q4u4 * s = (const Q4G q4u4 *) (sb + (size_t) odd * 13 * 1024) + lane;
    const Q4G uint32_t * e = (const Q4G uint32_t *) (sb + (odd ? 26 * 1024 + 4 * lane : 13 * 1024 + 16 * lane));
    auto ld4 = [&](int q) { const Q4G q4u4 * p = s + q * 64; return tl ? *p : g9_nt_load(p); };
    auto ld1 = [&](const Q4G uint32_t * p) { return tl ? *p : g9_nt_load(p); };
    const q4u4 scq = ld4(12);
    const uint32_t w48_raw = scq.x, w52_raw = ld1(e);
    const uint32_t sc0 = __builtin_amdgcn_alignbyte(scq.y, scq.x, sh);
    const uint32_t sc1 = __builtin_amdgcn_alignbyte(scq.z, scq.y, sh);
    const uint32_t sc2 = __builtin_amdgcn_alignbyte(scq.w, scq.z, sh);
    const uint32_t sc3 = __builtin_amdgcn_alignbyte(w52_raw, scq.w, sh);
    const float d = q8_h2f(__builtin_amdgcn_alignbyte(0u, w52_raw, sh) & 0xFFFFu);
    float sf = 0.0f;
#pragma unroll 1
    for (int nh = 0; nh < 2; ++nh) {
        uint32_t ql[16], qh[8];
        const int lq = 4 * nh, hq = 8 + 2 * nh;
#pragma unroll
        for (int q = 0; q < 4; ++q) { const q4u4 v = ld4(lq + q); ql[4 * q] = v.x; ql[4 * q + 1] = v.y; ql[4 * q + 2] = v.z; ql[4 * q + 3] = v.w; }
#pragma unroll
        for (int q = 0; q < 2; ++q) { const q4u4 v = ld4(hq + q); qh[4 * q] = v.x; qh[4 * q + 1] = v.y; qh[4 * q + 2] = v.z; qh[4 * q + 3] = v.w; }
        if (odd) {
            const uint32_t lnxt = ld1((const Q4G uint32_t *) (s + (lq + 4) * 64));
            const uint32_t hnxt = nh ? w48_raw : ld1((const Q4G uint32_t *) (s + 10 * 64));
#pragma unroll
            for (int k = 0; k < 15; ++k) ql[k] = __builtin_amdgcn_alignbyte(ql[k + 1], ql[k], 2u);
            ql[15] = __builtin_amdgcn_alignbyte(lnxt, ql[15], 2u);
#pragma unroll
            for (int k = 0; k < 7; ++k) qh[k] = __builtin_amdgcn_alignbyte(qh[k + 1], qh[k], 2u);
            qh[7] = __builtin_amdgcn_alignbyte(hnxt, qh[7], 2u);
        }
        if constexpr (PK) q6k_half_r_pk(ql, qh, nh ? sc2 : sc0, nh ? sc3 : sc1, yr + nh * 4 * YR, sf);
        else              q6k_half_r(ql, qh, nh ? sc2 : sc0, nh ? sc3 : sc1, yb + nh * 4 * 9, ys16 + nh * 8, sf);
    }
    return d * sf;
}
// Q6_K v4 tail layout (dc: one 210-byte block a row, 53 strided dwords) streamed in two halves
template <bool PK>
static __device__ __forceinline__ float q6k_tail_blk(const uint8_t * __restrict__ base, int lane,
                                                     const uint32_t * __restrict__ yr, const int * __restrict__ yb, const int * __restrict__ ys16, bool tl) {
    auto ld1 = [&](int q) { const Q4G uint32_t * p = (const Q4G uint32_t *) (base + (size_t) q * 256) + lane; return tl ? *p : g9_nt_load(p); };
    const float d = q8_h2f(ld1(52) & 0xFFFFu);
    float sf = 0.0f;
#pragma unroll 1
    for (int nh = 0; nh < 2; ++nh) {
        uint32_t ql[16], qh[8];
        const int l0 = 16 * nh, h0 = 32 + 8 * nh, s0 = 48 + 2 * nh;
#pragma unroll
        for (int k = 0; k < 16; ++k) ql[k] = ld1(l0 + k);
#pragma unroll
        for (int k = 0; k < 8; ++k) qh[k] = ld1(h0 + k);
        const uint32_t sc0 = ld1(s0), sc1 = ld1(s0 + 1);
        if constexpr (PK) q6k_half_r_pk(ql, qh, sc0, sc1, yr + nh * 4 * YR, sf);
        else              q6k_half_r(ql, qh, sc0, sc1, yb + nh * 4 * 9, ys16 + nh * 8, sf);
    }
    return d * sf;
}
// Q6_K gate / up (k_ffm): the 2048 columns are 8 ggml blocks, 4 v4 superblocks of 2 blocks (105 words a lane).
static __device__ __forceinline__ void q6k_half_words(const uint8_t * __restrict__ rg, int bk, int lane, uint32_t (&w)[53], bool tl) {
    static_assert(Q4K<GGML_TYPE_Q6_K>::W == 105 && Q4K<GGML_TYPE_Q6_K>::G == 2, "a v4 Q6_K superblock is 2 blocks of 210 bytes");
    const uint8_t * sb = rg + (size_t) (bk / 2) * 105 * 256;
    const Q4G q4u4 * s = (const Q4G q4u4 *) (sb + (size_t) (bk % 2) * 13 * 1024) + lane;
    // word 52 is the first of quad 13; word 104 is v4's tail word, after the 26 quads
    const Q4G uint32_t * e = (const Q4G uint32_t *) (sb + (bk % 2 ? 26 * 1024 + 4 * lane : 13 * 1024 + 16 * lane));
#pragma unroll
    for (int q = 0; q < 13; ++q) {
        const q4u4 v = tl ? s[q * 64] : g9_nt_load(s + q * 64);
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
    w[52] = tl ? *e : g9_nt_load(e);
}
static __device__ __forceinline__ void q6k_half_shift(uint32_t (&w)[53], int bk) {
    const uint32_t sh = 2u * (uint32_t) (bk % 2);   // 0 leaves every word as it is
#pragma unroll
    for (int q = 0; q < 53; ++q) w[q] = __builtin_amdgcn_alignbyte(q < 52 ? w[q + 1] : 0u, w[q], sh);
}
// FP32 rows whose low halves are all zero as BF16: row n is 4 x 64 uint4, a lane's values of two float4 steps in each. *bad |= 1
// if a low half is set (the copy is not used then)
__global__ void __launch_bounds__(64) k_bf16_pack(const float * W, const float * ws, int nr, uint4 * dst, int * bad) {
    const int n = blockIdx.x, lane = threadIdx.x;
    const uint32_t * r = (const uint32_t *) (n < nr ? W + (size_t) n * Q4_E : ws);
    uint32_t lo = 0u;
    for (int k = 0; k < Q4_E / 512; ++k) {
        uint32_t o[4];
        for (int h = 0; h < 4; ++h) {
            const uint32_t * p = r + (size_t) ((2 * k + h / 2) * 256 + lane * 4 + 2 * (h % 2));
            lo |= (p[0] | p[1]) & 0xFFFFu; o[h] = p[0] >> 16 | (p[1] & 0xFFFF0000u);
        }
        dst[(size_t) n * (Q4_E / 8) + k * 64 + lane] = make_uint4(o[0], o[1], o[2], o[3]);
    }
    if (lo) atomicOr(bad, 1);
}
// k_ffn's first two phases, shared with k_ffm (nontemporal weight loads; B16 unpacks u4 on the fly and streams x without c4[8] to keep peak VGPRs <= 48)
template <bool B16> static __device__ __forceinline__ void ffn_router_(const FfnArgs & A, int C) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64, G = gridDim.x, b = blockIdx.x;
    // ---- router logits: a wave a row, all columns (the weights read once, nontemporally)
    for (int n = b * 8 + wave; n < NE + 1; n += 8 * G) {
        q4u4 u4[B16 ? Q4_E / 512 : 1];
        float4 a4[B16 ? 1 : Q4_E / 256];
        if constexpr (B16) {
            const Q4G q4u4 * wp = (const Q4G q4u4 *) (A.Wb + (size_t) n * (Q4_E / 8));
#pragma unroll
            for (int k = 0; k < Q4_E / 512; ++k) u4[k] = g9_nt_load(wp + k * 64 + lane);
        } else {
            const Q4G q4u4 * wp = (const Q4G q4u4 *) (n < NE ? A.Wr + (size_t) n * Q4_E : A.ws);
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) {
                const q4u4 v = g9_nt_load(wp + k * 64 + lane);
                a4[k] = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
            }
        }
        for (int t = 0; t < C; ++t) {
            const float4 * x4 = (const float4 *) (A.x + (size_t) t * Q4_E);
            float a = 0.0f;
            if constexpr (B16) {
#pragma unroll
                for (int k = 0; k < Q4_E / 512; ++k) {
                    const float4 x0 = x4[(2 * k) * 64 + lane], x1 = x4[(2 * k + 1) * 64 + lane];
                    const float4 w0 = make_float4(__uint_as_float(u4[k].x << 16), __uint_as_float(u4[k].x & 0xFFFF0000u),
                                                  __uint_as_float(u4[k].y << 16), __uint_as_float(u4[k].y & 0xFFFF0000u));
                    const float4 w1 = make_float4(__uint_as_float(u4[k].z << 16), __uint_as_float(u4[k].z & 0xFFFF0000u),
                                                  __uint_as_float(u4[k].w << 16), __uint_as_float(u4[k].w & 0xFFFF0000u));
                    a += w0.x * x0.x; a += w0.y * x0.y; a += w0.z * x0.z; a += w0.w * x0.w;
                    a += w1.x * x1.x; a += w1.y * x1.y; a += w1.z * x1.z; a += w1.w * x1.w;
                }
            } else {
#pragma unroll
                for (int k = 0; k < Q4_E / 256; ++k) {
                    const float4 xv = x4[k * 64 + lane];
                    a += a4[k].x * xv.x; a += a4[k].y * xv.y; a += a4[k].z * xv.z; a += a4[k].w * xv.w;
                }
            }
            a = g9_sum64(a);
            if (lane == 0) { if (n < NE) A.lg[t * NE + n] = a; else A.sg[t] = 1.0f / (1.0f + expf(-a)); }
        }
    }
}
static __device__ __forceinline__ void ffn_router(const FfnArgs & A, int C) { if (A.Wb) ffn_router_<true>(A, C); else ffn_router_<false>(A, C); }
static __device__ __forceinline__ void ffn_route(const FfnArgs & A, int C) {
    const int tid = threadIdx.x, wave = tid / 64, G = gridDim.x, b = blockIdx.x;
    __shared__ float sh[12], pv[256];   // sh: 4 maxima, then g9_block_sum256's 8 (every wave writes one)
    // ---- route: block b picks columns b, b + G, ... (k_q4_router's selection)
    for (int t = b; t < C; t += G) {
        const int e = tid;
        const float l = e < NE ? A.lg[t * NE + e] : -INFINITY;
        if (wave < 4) sh[wave] = g9_max64(l);   // block_max<256>
        g9_lsync();
        const float mx = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3])), ex = e < NE ? expf(l - mx) : 0.0f, p = ex * (1.0f / g9_block_sum256(ex, sh + 4));
        if (e < 256) pv[e] = p;
        g9_lsync();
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
                const float m = g9_max64(bv);
                int bi = 0x7fffffff;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned long long msk = __ballot(bv == m && bj == j);
                    if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (e == ln) kv[j] = -INFINITY; break; }
                }
                if (e == k) { myid = bi; myw = m; }
                s += m;
            }
            if (e < KX) {
                if (A.prune > 0.0f) {
                    const float inv_s = 1.0f / fmaxf(s, 6.103515625e-5f);
                    float sk = 0.0f;
                    bool keep_me = false;
#pragma unroll
                    for (int j = 0; j < KX; ++j) {
                        const float wj = __shfl(myw, j, 64);
                        const bool keep = j < 2 || (wj * inv_s) >= A.prune;
                        if (keep) sk += wj;
                        if (j == e) keep_me = keep;
                    }
                    A.ids[t * KX + e] = keep_me ? myid : -1;
                    A.wts[t * KX + e] = keep_me ? (myw / fmaxf(sk, 6.103515625e-5f) * A.scale) : 0.0f;
                    if (keep_me && A.exp_hits) atomicAdd(A.exp_hits + myid, 1u);
                } else {
                    A.ids[t * KX + e] = myid; A.wts[t * KX + e] = myw / fmaxf(s, 6.103515625e-5f) * A.scale;
                    if (A.exp_hits) atomicAdd(A.exp_hits + myid, 1u);
                }
            }
        }
        if (t + G < C) g9_lsync();
    }
}
template <ggml_type TG, ggml_type TD, ggml_type TU = TG>
__global__ void __launch_bounds__(BT) k_ffn(FfnArgs A, int C, QInt<&Q4Step::gen> gen_, QInt<&Q4Step::seq2> seq_) {
    unsigned gen = (unsigned) gen_.get();
    int seq = seq_.get();
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64, G = gridDim.x, b = blockIdx.x;
    const uint32_t cpf = g9_code_pf<(G9_PK16_FFN && (TG != GGML_TYPE_Q8_0 || TD != GGML_TYPE_Q8_0)) ? 16 : 28>(b * 64 + tid);
    RS_TS0
    const unsigned tok = gen;   // this launch's flag value (gen grows by 3 a launch)
    ffn_router(A, C);
    g9_code_pf_done(cpf);
    RS_TS(0)
    gbar(A, gen++);
    RS_TS(1)
    ffn_route(A, C);
    RS_TS(2)
    gbar(A, gen++);
    RS_TS(3)
    // ---- gate + up: items (expert row z of 9 C, row group), 8 waves each (k_q4_gu's body)
    const int nrg = A.two ? FF / 128 : FF / 64, r0 = A.two ? A.card * nrg : 0;
    const int nz = C * KX, nit = (nz + C) * nrg;
    {
        constexpr bool pk_g = G9_PK16_FFN && TG != GGML_TYPE_Q8_0;
        __shared__ int yi[pk_g ? 1 : Q4_E / 32 * 9], ysum[pk_g ? 1 : Q4_E / 32], ys16[pk_g ? 1 : Q4_E / 16];
        alignas(16) __shared__ uint32_t yr[pk_g ? Q4_E / 32 * YR : 1];
        __shared__ float rg[8][64], ru[8][64];
        __shared__ int lh[MR * 18];
        // more than one column: the routed rows z in expert order (ties by z), so the items of an expert that several
        // columns picked run in the same round and its words, loaded plainly (tl), come from L2 after the first read.
        // Each item's sums are unchanged (the rows only move between blocks).
        __shared__ int zo[CM * KX], sid[CM * KX];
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
            if (t != lt) {
                __syncthreads();
                if constexpr (pk_g) {
                    if (tid < Q4_E / 32) {
                        uint32_t s[9];
                        const uint32_t * src = (const uint32_t *) (A.y + (size_t) t * (Q4_E / 32) + tid);
#pragma unroll
                        for (int q = 0; q < 9; ++q) s[q] = src[q];
                        fm_rec<TG>(s, yr + tid * YR);
                    }
                    __syncthreads();
                } else {
                    q4_yload(A.y + (size_t) t * (Q4_E / 32), Q4_E / 32, yi, ysum, ys16);
                }
                lt = t;
            }
            if (nr == 0) { RS_TS(10) }
            float ag = 0.0f, au = 0.0f;
            if (wave < 8) {
                if (TG == GGML_TYPE_Q8_0 || shx) {
                    const int eid = shx ? 0 : A.ids[z];
                    if (shx || eid >= 0) {
                    const uint8_t * wg = shx ? A.Sg + (size_t) r * A.sgr : (A.Wg_p ? A.Wg_p[eid] + (size_t) (r - r0) * A.gr : A.Wg + (size_t) eid * A.gm + (size_t) r * A.gr);
                    const uint8_t * wu = shx ? A.Su + (size_t) r * A.sgr : (A.Wu_p ? A.Wu_p[eid] + (size_t) (r - r0) * A.gr : A.Wu + (size_t) eid * A.gm + (size_t) r * A.gr);
#pragma unroll 1   // rolled: straight-line code that runs once a launch is bound by instruction fetch on gfx900
                    for (int q = 0; q < Q4_E / 512; ++q) {
                        const int sb = wave + 8 * q;
                        uint32_t wv[17], wx[17];
                        v4_words_tl<17>(wg + (size_t) sb * 17 * 256, lane, wv, tl); v4_words_tl<17>(wu + (size_t) sb * 17 * 256, lane, wx, tl);
                        if constexpr (pk_g) {
                            q8v4_dot_pk(wv, yr + sb * 2 * YR, ag); q8v4_dot_pk(wx, yr + sb * 2 * YR, au);
                        } else {
                            q8v4_dot(wv, yi + sb * 2 * 9, ag); q8v4_dot(wx, yi + sb * 2 * 9, au);
                        }
                    }
                    }
                } else if constexpr (TG == GGML_TYPE_Q6_K) {   // a block of 256 columns a wave, streamed in two halves (27 VGPRs)
                    static_assert(Q4_E / 256 == 8, "k_ffn: one Q6_K block a wave");
                    const int eid = __builtin_amdgcn_readfirstlane(A.ids[z]);
                    if (eid >= 0) {
                    const uint8_t * wg_b = A.Wg_p ? A.Wg_p[eid] + (size_t) (r - r0) * A.gr : A.Wg + (size_t) eid * A.gm + (size_t) r * A.gr;
                    const uint8_t * wu_b = A.Wu_p ? A.Wu_p[eid] + (size_t) (r - r0) * A.gr : A.Wu + (size_t) eid * A.gm + (size_t) r * A.gr;
#pragma unroll 1   // gate then up through the same code, as below
                    for (int m2 = 0; m2 < 2; ++m2) {
                        const float a = q6k_v4_blk<pk_g>(m2 ? wu_b : wg_b, wave, lane,
                            yr + (pk_g ? wave * 8 * YR : 0), yi + (pk_g ? 0 : wave * 8 * 9), ys16 + (pk_g ? 0 : wave * 16), tl);
                        if (m2) au = a; else ag = a;
                    }
                    }
                } else if constexpr (TG != GGML_TYPE_Q8_0) {
                    constexpr int W = Q4K<TG>::W, GG = Q4K<TG>::G;
                    const int eid = __builtin_amdgcn_readfirstlane(A.ids[z]);
                    if (eid >= 0) {
                    const uint8_t * wg_b = A.Wg_p ? A.Wg_p[eid] + (size_t) (r - r0) * A.gr : A.Wg + (size_t) eid * A.gm + (size_t) r * A.gr;
                    const uint8_t * wu_b = A.Wu_p ? A.Wu_p[eid] + (size_t) (r - r0) * A.ur : A.Wu + (size_t) eid * A.um + (size_t) r * A.ur;
                    if constexpr (TU == GGML_TYPE_Q8_0) {
                        for (int sb = wave; sb < Q4_E / (256 * GG); sb += 8) {
                            if constexpr (pk_g) kq_sb_r_pk<TG>(wg_b + (size_t) sb * W * 256, lane, yr + sb * 8 * GG * YR, ag, tl);
                            else                kq_sb_r<TG>(wg_b + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, ysum + sb * 8 * GG, ag, tl);
                        }
#pragma unroll 1
                        for (int q = 0; q < Q4_E / 512; ++q) {
                            const int sb = 4 * wave + q;
                            uint32_t wv[17];
                            v4_words_tl<17>(wu_b + (size_t) sb * 17 * 256, lane, wv, tl);
                            if constexpr (pk_g) q8v4_dot_pk(wv, yr + sb * 2 * YR, au);
                            else                q8v4_dot(wv, yi + sb * 2 * 9, au);
                        }
                    } else {
                        for (int sb = wave; sb < Q4_E / (256 * GG); sb += 8) {
#pragma unroll 1   // gate then up through the same code (instruction fetch, see above); each sum as before
                            for (int m2 = 0; m2 < 2; ++m2) {
                                float a = m2 ? au : ag;
                                if constexpr (pk_g) kq_sb_r_pk<TG>((m2 ? wu_b : wg_b) + (size_t) sb * W * 256, lane, yr + sb * 8 * GG * YR, a, tl);
                                else                kq_sb_r<TG>((m2 ? wu_b : wg_b) + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, ysum + sb * 8 * GG, a, tl);
                                if (m2) au = a; else ag = a;
                            }
                        }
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
        if (A.two) { if (nr && !A.dcol) { xswap(A, lh, nr * 18, 512, seq, 12); put(nrg - r0); } ++seq; }   // dcol: the down needs only this card's half
        RS_TS(5)
    }
    gbar(A, gen++);
    RS_TS(6)
    // ---- down: items (column, row group), a wave an expert + the shared one (k_q4_down's body)
    {
        constexpr int NB = FF / 32;
        constexpr bool pk_d = G9_PK16_FFN && TD != GGML_TYPE_Q8_0;
        __shared__ int yi[pk_d ? 1 : KX * NB * 9], ysum[pk_d ? 1 : KX * NB], ys16[pk_d ? 1 : KX * NB * 2];
        alignas(16) __shared__ uint32_t yr[pk_d ? KX * NB * YR : 1];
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
                    v4_words_tl<17>(base + (size_t) sb * 17 * 256, lane, wv, false); v4_words_tl<17>(base + (size_t) (sb + 1) * 17 * 256, lane, wx, false);
                    if (dc) {   // a partial a superblock, added in their order, as the dcol path below does for several columns
                        float p = 0.0f, q = 0.0f;
                        q8v4_dot(wv, yb + sb * 2 * 9, p); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, q);
                        a = sb == s0b ? p + q : (a + p) + q;
                    } else { q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a); }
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
                if constexpr (pk_d) {
                    if (tid < KX * nbl) {
                        const int kk = tid / nbl, j = tid % nbl;
                        const uint32_t * src = (const uint32_t *) (A.hq + (size_t) t * KX * NB + kk * NB + bo + j);
                        uint32_t s[9];
#pragma unroll
                        for (int q = 0; q < 9; ++q) s[q] = src[q];
                        fm_rec<TD>(s, yr + tid * YR);
                    }
                    __syncthreads();
                } else {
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
                }
                lt = t;
            }
            if (nr == 0) { RS_TS(14) }
            float a = 0.0f;
            const int * yb = yi + k * nbl * 9;
            if (TD == GGML_TYPE_Q8_0) {
                const int eid = __builtin_amdgcn_readfirstlane(A.ids[t * KX + k]);
                if (eid >= 0) {
                const uint8_t * base = A.Wd_p ? A.Wd_p[eid] + (size_t) (dc ? r : r - g0) * A.dr : A.Wd + (size_t) eid * A.dm + (size_t) r * A.dr;
#pragma unroll 1
                for (int sb = 0; sb < nbl / 2; sb += 2) {
                    uint32_t wv[17], wx[17];
                    v4_words_tl<17>(base + (size_t) sb * 17 * 256, lane, wv, tld); v4_words_tl<17>(base + (size_t) (sb + 1) * 17 * 256, lane, wx, tld);
                    q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
                }
            } else if constexpr (TD != GGML_TYPE_Q8_0) {
                constexpr int W = Q4K<TD>::W;
                const int eid = __builtin_amdgcn_readfirstlane(A.ids[t * KX + k]);
                if (eid >= 0) {
                const uint8_t * base = A.Wd_p ? A.Wd_p[eid] + (size_t) (dc ? r : r - g0) * A.dr : A.Wd + (size_t) eid * A.dm + (size_t) r * A.dr;
                if constexpr (TD == GGML_TYPE_Q6_K) {
                    // dc: one ggml block a row (v4 tail layout). Else one v4 superblock (2 blocks, 105 words). Streamed in two 128-value halves (27 VGPRs, 0 spills).
                    static_assert(FF == 512 && W == 105, "one v4 Q6_K superblock a row");
                    if (dc) {
                        a += q6k_tail_blk<pk_d>(base, lane, yr + (pk_d ? k * nbl * YR : 0), pk_d ? nullptr : yb, pk_d ? nullptr : ys16 + 2 * k * nbl, tld);
                    } else {
#pragma unroll 1
                        for (int bk = 0; bk < 2; ++bk)
                            a += q6k_v4_blk<pk_d>(base, bk, lane, yr + (pk_d ? (k * nbl + bk * 8) * YR : 0),
                                                  pk_d ? nullptr : yb + bk * 8 * 9, pk_d ? nullptr : ys16 + 2 * k * nbl + 16 * bk, tld);
                    }
                } else {
                    if constexpr (pk_d) {
#pragma unroll 1
                        for (int sb = 0; sb < nbl / 8; ++sb) kq_sb_r_pk<TD>(base + (size_t) sb * W * 256, lane, yr + (k * nbl + sb * 8) * YR, a, tld);
                    } else {
#pragma unroll 1
                        for (int sb = 0; sb < nbl / 8; ++sb) kq_sb_r<TD>(base + (size_t) sb * W * 256, lane, yb + sb * 8 * 9, ysum + k * nbl + sb * 8, a, tld);
                    }
                }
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
            if (nr && tid == 0 && !ts_failed()) {
                const unsigned long long t0 = wall_clock64();
                for (unsigned p = 0; (int) (__hip_atomic_load(A.shf + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - tok) < 0; ++p) {
                    __builtin_amdgcn_s_sleep(1);
                    if ((p & 63u) == 63u && ts_failed()) break;
                    if (A.lim && wall_clock64() - t0 > A.lim) { ts_trip_cnt(A.err); break; }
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
                v4_words_tl<17>(base + (size_t) sb * 17 * 256, lane, wv, tld); v4_words_tl<17>(base + (size_t) (sb + 1) * 17 * 256, lane, wx, tld);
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
                xswap(A, (int *) lo, nr * 64, 2048, seq, 13);
                for (int q = tid; q < nr * 64; q += BT) { const int i = b + (q / 64) * G; A.out[(size_t) it_t(i) * Q4_E + it_r(i) * 64 + q % 64] = lo2[q] + lo[q]; }
            }
            ++seq;
        } else {
            put(g0);
            if (A.two) { if (nr) { xswap(A, (int *) lo, nr * 64, 2048, seq, 13); put(ng - g0); } ++seq; }
        }
        RS_TS(9)
        RS_TSW
        if (A.ts && b == 0 && tid == 0) {   // debug: distinct routed experts of this launch's columns (after the timed phases)
            int nd = 0;
            for (int z = 0; z < C * KX; ++z) { if (A.ids[z] < 0) continue; bool f = true; for (int q = 0; q < z; ++q) if (A.ids[q] == A.ids[z]) { f = false; break; } nd += f; }
            A.ts[64 * 16] += nd;
        }
    }
}

// ---------------------------------------------------------------- k_ffm: k_ffn for several columns, an expert read once (G9_RS_FFM)
// Columns of a pass often pick the same experts (5 columns: 40 slots, about 22 experts). k_ffn ran every slot on its own: the
// weights came from L2 but were loaded and unpacked again. Here the slots are grouped by expert into chunks of at most
// FM columns: gate + up items are (chunk, row group), the down's units (chunk, row group) on single waves, each loading and
// unpacking its weights once and running the dots of all the chunk's columns (packed 16-bit, g9_dot.h). The activations are
// staged as records in VRAM that the waves read into scalar registers, so no phase waits for an LDS staging. The slots'
// down values go to VRAM; the pair of blocks that owns an output row group sums them in k_ffn's order and swaps the halves. Column-cut down only (dcol). Every number is computed with k_ffn's operations in k_ffn's order.
constexpr int FFM_KB = 16;   // g9_code_pf: no more than the kernel's code
#ifndef G9_FFM_TWO
#define G9_FFM_TWO 1
#endif
constexpr int FMC = CM * KX + 16;   // most chunks
struct FfmBuf { uint32_t * yp, * hp, * sp; float * dn, * sd; };   // records of x [C][64], routed hidden [C KX][8], shared hidden [C][8]; down values [C KX][E], [C][E]
typedef uint32_t fm_u16 __attribute__((ext_vector_type(16), aligned(4)));
typedef uint32_t fm_u4 __attribute__((ext_vector_type(4), aligned(4)));
#define Q4C __attribute__((address_space(4)))
// LLVM takes constant-address loads for invariant: the records' pointers pass through an asm after the grid barrier that ends
// their writes, so no read of them can move above it
#if defined(__HIP_DEVICE_COMPILE__)
#define FM_PIN(p) asm volatile("" : "+s"(p));
#else
#define FM_PIN(p)
#endif
// the records of block ib of each column of a chunk, in scalar registers (yr: wave-uniform; unused columns repeat column 0)
#define FM_LOAD(ib) fm_u16 yy[FM]; fm_u4 yd[FM]; _Pragma("unroll") for (int c = 0; c < FM; ++c) { \
        const uint32_t * p_ = yr[c] + (ib) * YR; yy[c] = *(const Q4C fm_u16 *) p_; yd[c] = *(const Q4C fm_u4 *) (p_ + 16); }
// kq_sb_r for n columns: the sub-block's bytes split once, then 16 packed multiply-adds a column
template <ggml_type T, int FM> static __device__ __forceinline__ void fm_kq(uint32_t (&w)[Q4K<T>::W], const uint32_t * const (&yr)[FM], int n, float (&acc)[FM]) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int QS = q5 ? 12 : 4, SC = 4;
    const float d = q8_h2f(w[0] & 0xFFFFu), dmin = q8_h2f(w[0] >> 16);
    uint32_t scp[2] = {0u, 0u}, mp[2] = {0u, 0u};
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
    float sd[FM], sm[FM];
#pragma unroll
    for (int c = 0; c < FM; ++c) sd[c] = sm[c] = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const uint32_t scw = j < 2 ? scp[0] : scp[1], mw = j < 2 ? mp[0] : mp[1];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ib = 2 * j + sub, sh = 16 * (j & 1) + 8 * sub;
            FM_LOAD(ib)
            const int sc = (int) ((scw >> sh) & 0xFFu), m = (int) ((mw >> sh) & 0xFFu);
            uint32_t e[8], o[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if constexpr (q5) {
                    const uint32_t q = ((w[QS + k] >> (4 * sub)) & 0x0F0F0F0Fu) | (((w[4 + k] >> ib) & 0x01010101u) << 4);
                    e[k] = q & 0x00FF00FFu; o[k] = g9_pklshr(q, 8);
                } else {
                    e[k] = (w[QS + k] >> (4 * sub)) & 0x000F000Fu;
                    o[k] = sub ? g9_pklshr(w[QS + k], 12) : (w[QS + k] >> 8) & 0x000F000Fu;
                }
            }
#pragma unroll
            for (int c = 0; c < FM; ++c) if (c < n) {
                uint32_t a = q5 ? g9_pkmad(e[0], yy[c][0], yd[c][2]) : g9_pkmul(e[0], yy[c][0]);
                a = g9_pkmad(o[0], yy[c][1], a);
#pragma unroll
                for (int k = 1; k < 8; ++k) { a = g9_pkmad(e[k], yy[c][2 * k], a); a = g9_pkmad(o[k], yy[c][2 * k + 1], a); }
                const int ys = (int) yd[c][1], dot = g9_hadd16(a) + (q5 ? 16 * ys : 0);
                const float d8 = __uint_as_float(yd[c][0]);
                sd[c] += d8 * (float) __mul24(dot, sc);
                sm[c] += d8 * (float) __mul24(ys, m);
            }
        }
#pragma unroll
        for (int k = 0; k < 24; ++k) w[QS + k] = w[QS + 8 + k];
    }
#pragma unroll
    for (int c = 0; c < FM; ++c) acc[c] += d * sd[c] - dmin * sm[c];
}
// q6k_blk_r for n columns (the record's words 18 / 19 carry the - 32 sum y of each 16 values)
template <int FM> static __device__ __forceinline__ void fm_q6(uint32_t (&w)[53], const uint32_t * const (&yr)[FM], int n, float (&acc)[FM]) {
    const float d = q8_h2f(w[52] & 0xFFFFu);
    float sf[FM];
#pragma unroll
    for (int c = 0; c < FM; ++c) sf[c] = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int ns = 4 * (j & 1);
        const uint32_t scw = w[48];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int ib = 2 * j + s;
            FM_LOAD(ib)
            uint32_t e[8], o[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t q = ((w[8 * s + k] >> ns) & 0x0F0F0F0Fu) | (((w[32 + k] >> (ns + 2 * s)) & 0x03030303u) << 4);
                e[k] = q & 0x00FF00FFu; o[k] = g9_pklshr(q, 8);
            }
            const int s0 = (int) (int8_t) ((scw >> (16 * s)) & 0xFFu), s1 = (int) (int8_t) ((scw >> (16 * s + 8)) & 0xFFu);
#pragma unroll
            for (int c = 0; c < FM; ++c) if (c < n) {
                const float d8 = __uint_as_float(yd[c][0]);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t a = yd[c][2 + h];
#pragma unroll
                    for (int k = 4 * h; k < 4 * h + 4; ++k) { a = g9_pkmad(e[k], yy[c][2 * k], a); a = g9_pkmad(o[k], yy[c][2 * k + 1], a); }
                    sf[c] += d8 * (float) __mul24(g9_hadd16(a), h ? s1 : s0);
                }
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
#pragma unroll
    for (int c = 0; c < FM; ++c) acc[c] += d * sf[c];
}
// q8v4_dot for n columns: one q8_0 superblock (2 blocks, one a trip). A word's two products a half start from 0x8000 (bias,
// in a vector register), so v_sad_u16 adds both halves unsigned: + 65536 a word, taken off in the start value.
template <int FM> static __device__ __forceinline__ void fm_q8(const uint32_t (&w)[17], uint32_t bias, const uint32_t * const (&yr)[FM], int n, float (&acc)[FM]) {
    uint32_t v[16];
#pragma unroll
    for (int k = 0; k < 8; ++k) { v[k] = __builtin_amdgcn_alignbyte(w[k + 1], w[k], 2); v[8 + k] = w[9 + k]; }
    float dw = q8_h2f(w[0] & 0xFFFFu);
    const float dw1 = q8_h2f(w[8] >> 16);
#pragma unroll 1
    for (int bk = 0; bk < 2; ++bk) {
        FM_LOAD(bk)
        uint32_t e[8], o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) { e[k] = g9_sx_even(v[k]); o[k] = g9_sx_odd(v[k]); }
#pragma unroll
        for (int c = 0; c < FM; ++c) if (c < n) {
            const float dd = dw * __uint_as_float(yd[c][0]);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint32_t a = g9_pkmad(o[2 * h], yy[c][4 * h + 1], g9_pkmad(e[2 * h], yy[c][4 * h], bias));
                const uint32_t b = g9_pkmad(o[2 * h + 1], yy[c][4 * h + 3], g9_pkmad(e[2 * h + 1], yy[c][4 * h + 2], bias));
                acc[c] += dd * (float) (int) __builtin_amdgcn_sad_u16(a, 0u, __builtin_amdgcn_sad_u16(b, 0u, 0xFFFE0000u));
            }
        }
        dw = dw1;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[8 + k];
    }
}
// gbar in two halves, for loads issued between them: the block arrives once its stores are done (the caller's __threadfence,
// then g9_lsync), then loads what it needs after the barrier, then waits
static __device__ __forceinline__ void gbar_arrive(const FfnArgs & A) { if (threadIdx.x == 0) atomicAdd(A.bar, 1u); }
static __device__ __forceinline__ void gbar_wait(const FfnArgs & A, unsigned gen) {
    if (threadIdx.x == 0 && !ts_failed()) {
        const unsigned long long t0 = wall_clock64();
        for (unsigned p = 0; (int) (__hip_atomic_load(A.bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - gen * gridDim.x) < 0; ++p) {
            __builtin_amdgcn_s_sleep(1);
            if ((p & 63u) == 63u && ts_failed()) break;
            if (A.lim && wall_clock64() - t0 > A.lim) {
                if (A.err) ts_trip_cnt(A.err);
                else __hip_atomic_store(&g9_ts_fail, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                break;
            }
        }
    }
    g9_lsync();
    __builtin_amdgcn_buffer_wbinvl1();
    __builtin_amdgcn_s_dcache_inv();
}
// the block pairs' flags, after the barrier counter: block b's down values are in VRAM (unsigned, the launch's first generation or later)
constexpr int FLG_P = 64, RS_BAR = 1024;
static __device__ __forceinline__ void flag_set(const FfnArgs & A, int i, unsigned tok) { __hip_atomic_store(A.bar + i, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT); }
static __device__ __forceinline__ void flag_wait(const FfnArgs & A, int i, unsigned tok) {   // one thread; then g9_lsync and the cache invalidation
    if (ts_failed()) return;
    const unsigned long long t0 = wall_clock64();
    for (unsigned p = 0; (int) (__hip_atomic_load(A.bar + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - tok) < 0; ++p) {
        __builtin_amdgcn_s_sleep(1);
        if ((p & 63u) == 63u && ts_failed()) return;
        if (A.lim && wall_clock64() - t0 > A.lim) {
            if (A.err) ts_trip_cnt(A.err);
            else __hip_atomic_store(&g9_ts_fail, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            return;
        }
    }
}

// Parallel 256-thread R5 top-8 rank sort inside BT=512 blocks (2 columns per pass: threads 0..255 and 256..511),
// with optional dynamic MoE tail pruning (A.prune > 0.0f, always keeping >= top-2 experts).
// Bit-identical to k_q4_router_r5 when A.prune == 0.0f.
static __device__ __forceinline__ void ffm_route_r5(const FfnArgs & A, int C, int (&lid)[CM * KX], float (&lwt)[CM * KX], float (&lsg)[CM]) {
    __shared__ float sh[2][8], pv[2][256], cand[2][64], win[2][8];
    __shared__ int cid[2][64], wid[2][8];
    const int tid = threadIdx.x, g = tid >> 8, e = tid & 255, w4 = e >> 6, lane = e & 63;
#pragma unroll 1
    for (int t0 = 0; t0 < C; t0 += 2) {
        const int t = t0 + g;
        const bool act = t < C;
        const float l = act ? A.lg[t * NE + e] : -INFINITY;
        const float wmx = g9_max64(l);
        if (lane == 0) sh[g][w4] = wmx;
        g9_lsync();
        const float mx = fmaxf(fmaxf(sh[g][0], sh[g][1]), fmaxf(sh[g][2], sh[g][3]));
        const float ex = act ? expf(l - mx) : 0.0f;
        const float wsum = g9_sum64(ex);
        if (lane == 0) sh[g][4 + w4] = wsum;
        g9_lsync();
        float ps = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) ps += sh[g][4 + k];
        const float p = act ? ex * (1.0f / ps) : 0.0f;
        pv[g][e] = p;
        g9_lsync();
        if (act) {
            const int base = e & ~31;
            int r = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float v = pv[g][base + j];
                r += (base + j < e) ? !(v < p) : v > p;
            }
            if (r < 8) {
                const int i = (e >> 5) * 8 + r;
                cand[g][i] = p;
                cid[g][i] = e;
            }
        }
        g9_lsync();
        if (act) {
            const int i = e >> 2, q = e & 3;
            const float v = cand[g][i];
            int rank = 0;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int j = k * 4 + q;
                const float other = cand[g][j];
                rank += (j < i) ? !(other < v) : other > v;
            }
            rank += q4_dppi<0xB1>(rank);
            rank += q4_dppi<0x4E>(rank);
            if (q == 0 && rank < 8) { win[g][rank] = v; wid[g][rank] = cid[g][i]; }
        }
        g9_lsync();
        if (act && e < KX) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < KX; ++j) s += win[g][j];
            if (A.prune > 0.0f) {
                const float inv_s = 1.0f / fmaxf(s, 6.103515625e-5f);
                float sk = 0.0f;
                bool keep_me = false;
#pragma unroll
                for (int j = 0; j < KX; ++j) {
                    const bool keep = j < 2 || (win[g][j] * inv_s) >= A.prune;
                    if (keep) sk += win[g][j];
                    if (j == e) keep_me = keep;
                }
                lid[t * KX + e] = keep_me ? wid[g][e] : -1;
                lwt[t * KX + e] = keep_me ? (win[g][e] / fmaxf(sk, 6.103515625e-5f) * A.scale) : 0.0f;
                if (keep_me && A.exp_hits && blockIdx.x == 0) atomicAdd(A.exp_hits + wid[g][e], 1u);
            } else {
                lid[t * KX + e] = wid[g][e];
                lwt[t * KX + e] = win[g][e] / fmaxf(s, 6.103515625e-5f) * A.scale;
                if (A.exp_hits && blockIdx.x == 0) atomicAdd(A.exp_hits + wid[g][e], 1u);
            }
            if (e == 0) lsg[t] = A.sg[t];
        }
        if (t0 + 2 < C) g9_lsync();
    }
}
// FM: columns a chunk. Phases: router, x records | barrier | every block picks all columns' experts and builds the same
// chunks; gate + up; hidden records | barrier | down | pair flag | sums, swap. Loads go out before the barrier or the sums in
// front of their use: the shared expert's first words while the block waits for the router, an item's up words with its gate
// words, the next item's words before this one's sums, the first down words before the block waits for the others' hidden.
template <ggml_type TG, ggml_type TD, int FM, ggml_type TU = TG>
__global__ void __launch_bounds__(BT) k_ffm(FfnArgs A, FfmBuf B, int C, QInt<&Q4Step::gen> gen_, QInt<&Q4Step::seq2> seq_) {
    unsigned gen = (unsigned) gen_.get();
    int seq = seq_.get();
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, G = gridDim.x, b = blockIdx.x;
    const uint32_t cpf = g9_code_pf<FM == 1 ? 20 : FM == 2 ? 23 : 27>(b * 64 + tid);
    RS_TS0
    const int sw = __builtin_amdgcn_readfirstlane(wave), gw = b * 8 + sw;   // this wave's numbers in scalar registers
    constexpr int WS = FF / 128 * 17;
    constexpr int WG = TG == GGML_TYPE_Q6_K ? 53 : TG == GGML_TYPE_Q8_0 ? 17 : Q4K<TG>::W;
    constexpr int WD = TD == GGML_TYPE_Q6_K ? 53 : TD == GGML_TYPE_Q8_0 ? WS : Q4K<TD>::W;
    constexpr bool q8_stream = (TD == GGML_TYPE_Q8_0);
    constexpr int WM = q8_stream ? 1 : (WD > WS ? WD : WS);
    constexpr bool tl = FM > 2, two = G9_FFM_TWO && WG <= 36 && TG == TU;   // tl: an expert may be in several chunks (plain loads); two: gate and up words held together
    const int nz = C * KX, NS_MAX = (C + FM - 1) / FM, NS = A.ovl ? 0 : NS_MAX, r0 = A.card * 4;   // NS: shared chunks before routed (0 when overlapped)
    const unsigned tok = gen;
    uint32_t bias;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("v_mov_b32 %0, 0x80008000" : "=v"(bias));
#else
    bias = 0x80008000u;
#endif
    ffn_router(A, C);
    {   // column t's q8_1 row as records, a block a lane, on a wave past the router's rows
        const int t = gw - (NE + 1);
        if (t >= 0 && t < C) {
            static_assert(Q4_E / 32 == 64, "k_ffm: a q8_1 block of x a lane");
            uint32_t s[9];
            const uint32_t * src = (const uint32_t *) (A.y + (size_t) t * 64 + lane);
#pragma unroll
            for (int k = 0; k < 9; ++k) s[k] = src[k];
            fm_rec<TG>(s, B.yp + ((size_t) t * 64 + lane) * YR);
        }
    }
    g9_code_pf_done(cpf);
    RS_TS(0)
    // the shared expert's gate + up: items 0 .. 4 NS - 1, the first of blocks b < 4 NS; step st: superblock sw + 8 (st / 2), gate (even) or up
    const bool sh0 = !A.ovl && b < 4 * NS;
    auto lds = [&](int st, uint32_t (&w)[17]) { v4_words_tl<17>((st & 1 ? A.Su : A.Sg) + (size_t) (r0 + b % 4) * A.sgr + (size_t) (sw + 8 * (st / 2)) * 17 * 256, lane, w, tl); };
    uint32_t ws[17], wt[17];
    __threadfence();
    g9_lsync();
    gbar_arrive(A);
    if (sh0) { lds(0, ws); lds(1, wt); }
    gbar_wait(A, gen++);
    FM_PIN(B.yp)
    RS_TS(1)
    float ag[FM], au[FM];
#pragma unroll
    for (int q = 0; q < FM; ++q) ag[q] = au[q] = 0.0f;
    if (sh0) {   // the shared expert, columns c0 .. c0 + ns - 1, before the route: nothing else loads weights now
        const int c0 = b / 4 * FM, ns = C - c0 < FM ? C - c0 : FM;
        const uint32_t * yr[FM];
#pragma unroll
        for (int q = 0; q < FM; ++q) yr[q] = B.yp + (size_t) (((c0 + (q < ns ? q : 0)) * 64 + sw * 2) * YR);
        // the next gate (up) words go out when this gate's (up's) are used. The last trip loads its own again (L2): with a branch
        // around a load LLVM's waits would be for every load in flight
#pragma unroll 1
        for (int st = 0; st < 8; st += 2) {
            fm_q8<FM>(ws, bias, yr, ns, ag);
            lds(st < 6 ? st + 2 : st, ws);
            fm_q8<FM>(wt, bias, yr, ns, au);
            lds(st < 6 ? st + 3 : st + 1, wt);
#pragma unroll
            for (int q = 0; q < FM; ++q) yr[q] += 16 * YR;
        }
    }
    RS_TS(14)
    // ---- route: G9_Q4_FUSE_RFFM uses parallel 256-thread R5 rank sort; default uses wave-per-column ffn_route
    __shared__ int lid[CM * KX]; __shared__ float lwt[CM * KX], lsg[CM];
    if (A.fuse_r5) {
        ffm_route_r5(A, C, lid, lwt, lsg);
    } else {
#pragma unroll 1
    for (int t = sw; t < C; t += 8) {
        static_assert(NE == 256, "k_ffm: 4 logits a lane");
        float l[4], kv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) l[j] = A.lg[t * NE + 64 * j + lane];
        const float sgv = A.sg[t];
        const float mx = g9_max64(fmaxf(fmaxf(l[0], l[1]), fmaxf(l[2], l[3])));
        float ps = 0.0f;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {   // rotates l through slot 0
            const float ex = expf(l[0] - mx);
            ps += g9_sum64(ex);
            l[0] = l[1]; l[1] = l[2]; l[2] = l[3]; l[3] = ex;
        }
        const float ips = 1.0f / ps;
#pragma unroll
        for (int j = 0; j < 4; ++j) kv[j] = l[j] * ips;
        int myid = 0; float myw = 0.0f, s = 0.0f;
#pragma unroll 1
        for (int k = 0; k < KX; ++k) {
            float bv = kv[0]; int bj = 0;
#pragma unroll
            for (int j = 1; j < 4; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
            const float m = g9_max64(bv);
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned long long msk = __ballot(bv == m && bj == j);
                if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (lane == ln) kv[j] = -INFINITY; break; }
            }
            if (lane == k) { myid = bi; myw = m; }
            s += m;
        }
        if (lane < KX) {
            if (A.prune > 0.0f) {
                const float inv_s = 1.0f / fmaxf(s, 6.103515625e-5f);
                float sk = 0.0f;
                bool keep_me = false;
#pragma unroll
                for (int j = 0; j < KX; ++j) {
                    const float wj = __shfl(myw, j, 64);
                    const bool keep = j < 2 || (wj * inv_s) >= A.prune;
                    if (keep) sk += wj;
                    if (j == lane) keep_me = keep;
                }
                lid[t * KX + lane] = keep_me ? myid : -1;
                lwt[t * KX + lane] = keep_me ? (myw / fmaxf(sk, 6.103515625e-5f) * A.scale) : 0.0f;
                if (keep_me && A.exp_hits && b == 0) atomicAdd(A.exp_hits + myid, 1u);
            } else {
                lid[t * KX + lane] = myid; lwt[t * KX + lane] = myw / fmaxf(s, 6.103515625e-5f) * A.scale;
                if (A.exp_hits && b == 0) atomicAdd(A.exp_hits + myid, 1u);
            }
        }
        if (lane == 0) lsg[t] = sgv;
    }
    }
    RS_TS(2)
    // ---- the chunks, experts ascending, an expert's slots ascending (every block the same): ce expert, cn slots, cz the slots
    __shared__ int ce[FMC], cn[FMC], cz[FMC * FM], ncs;
    {
        constexpr int EW = CM * KX / 32;   // words of a set of slots
        __shared__ unsigned em[256][EW];
        __shared__ unsigned long long lv[16][4];
        for (int i = tid; i < 256 * EW; i += BT) em[0][i] = 0u;
        g9_lsync();
        if (tid < nz) { const int e = lid[tid]; if (e >= 0) atomicOr(&em[e][tid / 32], 1u << (tid % 32)); }
        g9_lsync();
        if (sw < 4) {
            const int L = NS_MAX;   // an expert holds at most C slots
            unsigned m[EW];
            int cnt = 0;
#pragma unroll
            for (int k = 0; k < EW; ++k) { m[k] = em[tid][k]; cnt += __popc(m[k]); }
            int at = 0;
            for (int l = 0; l < L; ++l) {
                const unsigned long long bm = __ballot(cnt > l * FM);
                if (lane == 0) lv[l][wave] = bm;
                at += __mbcnt_hi((unsigned) (bm >> 32), __mbcnt_lo((unsigned) bm, 0));
            }
            g9_lsync();
            int nc_ = 0;
            for (int l = 0; l < L; ++l)
#pragma unroll
                for (int w2 = 0; w2 < 4; ++w2) { const int q = __popcll(lv[l][w2]); nc_ += q; if (w2 < wave) at += q; }
            if (tid == 0) ncs = nc_;
            int p = 0;
#pragma unroll 1
            for (int k = 0; k < EW; ++k)
                for (unsigned rm = m[k]; rm; rm &= rm - 1u, ++p) {
                    const int c = at + p / FM;
                    cz[c * FM + p % FM] = 32 * k + __ffs((int) rm) - 1;
                    if (p % FM == 0) { ce[c] = tid; cn[c] = cnt - p < FM ? cnt - p : FM; }
                }
        } else g9_lsync();
        g9_lsync();
    }
    const int NC = NS + __builtin_amdgcn_readfirstlane(ncs);
    // chunk c: n columns, their slots z (the shared expert, c < NS: columns), its expert
#define FM_CHUNK(c) const bool shx = (c) < NS; int n, z[FM]; \
        if (shx) { n = C - (c) * FM; if (n > FM) n = FM; _Pragma("unroll") for (int q = 0; q < FM; ++q) z[q] = (c) * FM + (q < n ? q : 0); } \
        else { n = __builtin_amdgcn_readfirstlane(cn[(c) - NS]); \
               _Pragma("unroll") for (int q = 0; q < FM; ++q) z[q] = __builtin_amdgcn_readfirstlane(cz[((c) - NS) * FM + (q < n ? q : 0)]); }
    RS_TS(10)
    // ---- gate + up: items (chunk, row group of this card's half), a wave a superblock of 256 columns
    const int N = NC * 4, rd = b / 2, pw = 2 * sw + b % 2;
    uint32_t wd[WM];   // a down unit's words
    auto dead = [&](int k0) {   // words k0 .. hold nothing: else the last unit's stay in registers (or are spilled) through this one's sums
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
        for (int k = k0; k < WM; ++k) asm("" : "=v"(wd[k]));
#endif
    };
    // chunk ci, this block's output row group; this card's 256 hidden channels. ldr: not a shared one (those are a wave's first
    // only; with their branch in the down loop LLVM keeps their 34 address registers through it, and spills)
    auto ldr = [&](int ci) {
        if constexpr (q8_stream) { (void) ci; return; }
        const int e = __builtin_amdgcn_readfirstlane(ce[ci - NS]);
        const uint8_t * base = (A.Wd_p ? A.Wd_p[e] : A.Wd + (size_t) e * A.dm) + (size_t) rd * A.dr;
        if constexpr (TD == GGML_TYPE_Q6_K) {   // v4's tail layout
#pragma unroll
            for (int q = 0; q < 53; ++q) {
                const Q4G uint32_t * p = (const Q4G uint32_t *) (base + q * 256) + lane;
                wd[q] = tl ? *p : g9_nt_load(p);
            }
        } else {
            uint32_t w[WD];
            v4_words_tl<WD>(base, lane, w, tl);
#pragma unroll
            for (int k = 0; k < WD; ++k) wd[k] = w[k];
        }
        dead(WD);
    };
    auto ldd = [&](int ci) {
        if constexpr (q8_stream) { (void) ci; return; }
        if (ci >= NS) { ldr(ci); return; }
        const uint8_t * base = A.Sd + (size_t) rd * A.sdr + (size_t) (A.card * (FF / 128)) * 17 * 256;
#pragma unroll
        for (int sb = 0; sb < FF / 128; ++sb) {
            uint32_t w[17];
            v4_words_tl<17>(base + (size_t) sb * 17 * 256, lane, w, tl);
#pragma unroll
            for (int k = 0; k < 17; ++k) wd[sb * 17 + k] = w[k];
        }
        dead(WS);
    };
    {
        __shared__ float rg[FM][8][64], ru[FM][8][64];
        __shared__ int lh[FM * 18];
        uint32_t wa[WG], wb[two ? WG : 1];
        auto ldg = [&](int i) {
            const int e = __builtin_amdgcn_readfirstlane(ce[i / 4 - NS]);
            const int rq = i % 4;
            if constexpr (TG == GGML_TYPE_Q6_K) q6k_half_words(A.Wg_p ? A.Wg_p[e] + (size_t) rq * A.gr : A.Wg + (size_t) e * A.gm + (size_t) (r0 + rq) * A.gr, sw, lane, wa, tl);
            else {
                const uint8_t * wg_b = (A.Wg_p ? A.Wg_p[e] + (size_t) rq * A.gr : A.Wg + (size_t) e * A.gm + (size_t) (r0 + rq) * A.gr) + (size_t) sw * WG * 256;
                const uint8_t * wu_b = (A.Wu_p ? A.Wu_p[e] + (size_t) rq * A.gr : A.Wu + (size_t) e * A.gm + (size_t) (r0 + rq) * A.gr) + (size_t) sw * WG * 256;
                v4_words_tl<WG>(wg_b, lane, wa, tl);
                if constexpr (two) v4_words_tl<WG>(wu_b, lane, wb, tl);
            }
        };
        if (!sh0 && b < N) ldg(b);
#pragma unroll 1
        for (int i = b; i < N; i += G) {
            const int ci = i / 4, rq = i % 4;
            FM_CHUNK(ci)
            const uint32_t * yr[FM];
#pragma unroll
            for (int q = 0; q < FM; ++q) yr[q] = B.yp + (size_t) ((z[q] / KX * 64 + sw * (TG == GGML_TYPE_Q8_0 ? 2 : 8)) * YR);
            if (i != b) {
#pragma unroll
                for (int q = 0; q < FM; ++q) ag[q] = au[q] = 0.0f;
            }
            if (i != b || !sh0) {
                static_assert((Q4K<TG>::G == 1 || TG == GGML_TYPE_Q6_K) && Q4_E / 256 == 8, "k_ffm: one gate / up superblock (Q6_K: one block, Q8_0: four) a wave");
                if constexpr (TG == GGML_TYPE_Q8_0) {
                    const int e = __builtin_amdgcn_readfirstlane(ce[ci - NS]);
                    const uint8_t * wg0 = A.Wg_p ? A.Wg_p[e] + (size_t) rq * A.gr : A.Wg + (size_t) e * A.gm + (size_t) (r0 + rq) * A.gr;
                    const uint8_t * wu0 = A.Wu_p ? A.Wu_p[e] + (size_t) rq * A.ur : A.Wu + (size_t) e * A.um + (size_t) (r0 + rq) * A.ur;
#pragma unroll 1
                    for (int st = 0; st < Q4_E / 512; ++st) {
                        const int nxt = st + 1 < Q4_E / 512 ? st + 1 : st;
                        fm_q8<FM>(wa, bias, yr, n, ag);
                        v4_words_tl<17>(wg0 + (size_t) (sw + 8 * nxt) * 17 * 256, lane, wa, tl);
                        fm_q8<FM>(wb, bias, yr, n, au);
                        v4_words_tl<17>(wu0 + (size_t) (sw + 8 * nxt) * 17 * 256, lane, wb, tl);
#pragma unroll
                        for (int q = 0; q < FM; ++q) yr[q] += 16 * YR;
                    }
                } else if constexpr (TU == GGML_TYPE_Q8_0) {
                    // Mixed gate (Q5_K/Q4_K/Q6_K) + Q8_0 up (e.g. Qwen4-35B-A3B-Unbound-Q5_K_M blk.0..9):
                    // fm_rec<TG> already writes exact int16 activation pairs & d8 needed by fm_q8.
                    if constexpr (TG == GGML_TYPE_Q6_K) { q6k_half_shift(wa, sw); fm_q6<FM>(wa, yr, n, ag); }
                    else fm_kq<TG, FM>(wa, yr, n, ag);
                    const int e = __builtin_amdgcn_readfirstlane(ce[ci - NS]);
                    const uint8_t * wu0 = A.Wu_p ? A.Wu_p[e] + (size_t) rq * A.ur : A.Wu + (size_t) e * A.um + (size_t) (r0 + rq) * A.ur;
#pragma unroll 1
                    for (int st = 0; st < Q4_E / 512; ++st) {
                        uint32_t wu17[17];
                        v4_words_tl<17>(wu0 + (size_t) (4 * sw + st) * 17 * 256, lane, wu17, tl);
                        fm_q8<FM>(wu17, bias, yr, n, au);
#pragma unroll
                        for (int q = 0; q < FM; ++q) yr[q] += 2 * YR;
                    }
                } else {
#pragma unroll 1
                for (int m2 = 0; m2 < 2; ++m2) {
                    if constexpr (TG == GGML_TYPE_Q6_K) { q6k_half_shift(wa, sw); fm_q6<FM>(wa, yr, n, ag); }
                    else fm_kq<TG, FM>(wa, yr, n, ag);
#pragma unroll
                    for (int q = 0; q < FM; ++q) { const float x_ = ag[q]; ag[q] = au[q]; au[q] = x_; }
                    if (m2 == 0) {
                        if constexpr (two) {
#pragma unroll
                            for (int k = 0; k < WG; ++k) wa[k] = wb[k];
                        } else {
                            const int e = __builtin_amdgcn_readfirstlane(ce[ci - NS]);
                            const uint8_t * wu_b = (A.Wu_p ? A.Wu_p[e] + (size_t) rq * A.gr : A.Wu + (size_t) e * A.gm + (size_t) (r0 + rq) * A.gr);
                            if constexpr (TG == GGML_TYPE_Q6_K) q6k_half_words(wu_b, sw, lane, wa, tl);
                            else v4_words_tl<WG>(wu_b + (size_t) sw * WG * 256, lane, wa, tl);
                        }
                    }
                }
                }
            }
            if (i + G < N) ldg(i + G);
#pragma unroll
            for (int q = 0; q < FM; ++q) if (q < n) { rg[q][wave][lane] = ag[q]; ru[q][wave][lane] = au[q]; }
            g9_lsync();
            if (i == b) { RS_TS(11) }
            if (sw < n) {
                float g = 0.0f, u = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) { g += rg[wave][k][lane]; u += ru[wave][k][lane]; }
                q8_1_store_f((g / (1.0f + expf(-g))) * u, (block_q8_1 *) (lh + wave * 18), lane);
            }
            g9_lsync();
            if (tid < 2 * n) {   // the 2 q8_1 blocks of each slot as records (wave 0 only)
                uint32_t s[9];
#pragma unroll
                for (int k = 0; k < 9; ++k) s[k] = (uint32_t) lh[tid * 9 + k];
                int zt = z[0];
#pragma unroll
                for (int q = 1; q < FM; ++q) if (tid / 2 == q) zt = z[q];
                fm_rec<TD>(s, (shx ? B.sp : B.hp) + (size_t) ((zt * 8 + rq * 2 + tid % 2) * YR));
            }
            g9_lsync();
        }
    }
    RS_TS(4)
    if (sw == 0) { __threadfence(); gbar_arrive(A); }   // the only wave that stored
    if (pw < NC) ldd(pw);
    gbar_wait(A, gen++);
    FM_PIN(B.hp) FM_PIN(B.sp)
    RS_TS(6)
    // ---- down: blocks 2 r and 2 r + 1 compute output row group r, a chunk a wave, 16 at once
    static_assert(RS_G == 2 * (Q4_E / 64), "k_ffm: a pair of blocks a row group");
#pragma unroll 1
    for (int ci = pw; ci < NC; ci += 16) {
        FM_CHUNK(ci)
        const uint32_t * yr[FM];
        float a[FM];
#pragma unroll
        for (int q = 0; q < FM; ++q) { yr[q] = (shx ? B.sp : B.hp) + (size_t) (z[q] * 8 * YR); a[q] = 0.0f; }
        if (shx) {   // the 4 superblocks' values added in their order
            if constexpr (q8_stream) {
                const uint8_t * base = A.Sd + (size_t) rd * A.sdr + (size_t) (A.card * (FF / 128)) * 17 * 256;
#pragma unroll 1
                for (int sb = 0; sb < FF / 128; ++sb) {
                    uint32_t w17[17];
                    v4_words_tl<17>(base + (size_t) sb * 17 * 256, lane, w17, tl);
                    float p[FM];
#pragma unroll
                    for (int q = 0; q < FM; ++q) p[q] = 0.0f;
                    fm_q8<FM>(w17, bias, yr, n, p);
#pragma unroll
                    for (int q = 0; q < FM; ++q) { a[q] = sb ? a[q] + p[q] : p[q]; yr[q] += 2 * YR; }
                }
            } else {
#pragma unroll 1
                for (int sb = 0; sb < FF / 128; ++sb) {
                    float p[FM];
#pragma unroll
                    for (int q = 0; q < FM; ++q) p[q] = 0.0f;
                    fm_q8<FM>((const uint32_t (&)[17]) wd, bias, yr, n, p);
#pragma unroll
                    for (int k = 0; k + 17 < WS; ++k) wd[k] = wd[k + 17];
#pragma unroll
                    for (int q = 0; q < FM; ++q) { a[q] = sb ? a[q] + p[q] : p[q]; yr[q] += 2 * YR; }
                }
            }
        } else {
            if constexpr (TD == GGML_TYPE_Q6_K) fm_q6<FM>((uint32_t (&)[53]) wd, yr, n, a);
            else if constexpr (TD == GGML_TYPE_Q8_0) {
                const int e = __builtin_amdgcn_readfirstlane(ce[ci - NS]);
                const uint8_t * base = (A.Wd_p ? A.Wd_p[e] : A.Wd + (size_t) e * A.dm) + (size_t) rd * A.dr;
#pragma unroll 1
                for (int sb = 0; sb < FF / 128; ++sb) {
                    uint32_t w17[17];
                    v4_words_tl<17>(base + (size_t) sb * 17 * 256, lane, w17, tl);
                    fm_q8<FM>(w17, bias, yr, n, a);
#pragma unroll
                    for (int q = 0; q < FM; ++q) yr[q] += 2 * YR;
                }
            } else fm_kq<TD, FM>((uint32_t (&)[WD]) wd, yr, n, a);
        }
        if (ci + 16 < NC) ldr(ci + 16); else dead(0);
#pragma unroll
        for (int q = 0; q < FM; ++q) if (q < n) (shx ? B.sd : B.dn)[(size_t) z[q] * Q4_E + rd * 64 + lane] = a[q];
    }
    RS_TS(7)
    // the pair's other half
    __threadfence();
    g9_lsync();
    if (tid == 0) { flag_set(A, FLG_P + b, tok); flag_wait(A, FLG_P + (b ^ 1), tok); }
    g9_lsync();
    __builtin_amdgcn_buffer_wbinvl1();
    RS_TS(8)
    // ---- the columns' sums for this row group, a column a wave; the other card's half of the hidden through xswap's protocol
    if (b % 2 < C) {
        static_assert(CM <= 2 * 2 * (BT / 64) && 2 * BT <= 1024, "k_ffm: two sums a wave");
        const int row = rd * 64 + lane;
        if (A.ovl) {
            // G9_RS_P2P_OVERLAP=1: routed experts only -> write partial output to A.out; P2P all-reduce overlaps with shared expert.
#pragma unroll
            for (int h = 0; h < 2; ++h) if (const int t = pw + 16 * h; t < C) {
                float a = 0.0f;
                if (A.prune > 0.0f) {
                    for (int k = 0; k < KX; ++k) {
                        const float w = lwt[t * KX + k];
                        if (w != 0.0f) a += w * B.dn[(size_t) (t * KX + k) * Q4_E + row];
                    }
                } else {
                    float v[KX];
#pragma unroll
                    for (int k = 0; k < KX; ++k) v[k] = B.dn[(size_t) (t * KX + k) * Q4_E + row];
#pragma unroll
                    for (int k = 0; k < KX; ++k) a += lwt[t * KX + k] * v[k];
                }
                A.out[(size_t) t * Q4_E + row] = a;
            }
        } else {
        const int o = (++seq & 1) * (1 << 17) + b * 1024 + tid;
        auto mc = [&](int t) { return !A.oc1 || (t >= A.oc0 && t < A.oc1); };   // column t is wanted here; under G9_HC_OWN the others only go out
        float own[2] = {0.0f, 0.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) if (const int t = pw + 16 * h; t < C) {
            float a = 0.0f;
            const float sv = B.sd[(size_t) t * Q4_E + row], sg = lsg[t];
            if (A.prune > 0.0f) {
                for (int k = 0; k < KX; ++k) {
                    const float w = lwt[t * KX + k];
                    if (w != 0.0f) a += w * B.dn[(size_t) (t * KX + k) * Q4_E + row];
                }
            } else {
                float v[KX];
#pragma unroll
                for (int k = 0; k < KX; ++k) v[k] = B.dn[(size_t) (t * KX + k) * Q4_E + row];
#pragma unroll
                for (int k = 0; k < KX; ++k) a += lwt[t * KX + k] * v[k];
            }
            a += sv * sg;
            own[h] = a;
            if (!mc(t) || !A.oc1) A.mine[o + h * BT] = __float_as_int(a);
        }
        __threadfence_system(); __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(A.fm + (b * 2 + (seq & 1)) * FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (!ts_failed()) {
                const unsigned long long t0 = wall_clock64();
                for (unsigned p = 0; __hip_atomic_load(A.fo + (b * 2 + (seq & 1)) * FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq < 0; ++p) {
                    __builtin_amdgcn_s_sleep(1);
                    if ((p & 63u) == 63u && ts_failed()) break;
                    if (A.lim && wall_clock64() - t0 > A.lim) { ts_trip_cnt(A.err); break; }
                }
                if (A.ts) A.ts[b * 16 + 13] += wall_clock64() - t0;
            }
        }
        __syncthreads(); __threadfence_system();
#pragma unroll
        for (int h = 0; h < 2; ++h) if (const int t = pw + 16 * h; t < C && mc(t)) A.out[(size_t) t * Q4_E + row] = own[h] + __int_as_float(A.other[o + h * BT]);
        }
    }
    RS_TS(9)
    RS_TSW
    if (A.ts && b == 0 && tid == 0) {
        int nd = 0;
        for (int c = 0; c < NC - NS; ++c) nd += c == 0 || ce[c] != ce[c - 1];
        A.ts[64 * 16] += nd;
    }
#undef FM_CHUNK
#undef FM_LOAD
}

// ---------------------------------------------------------------- k_ffm_1c: single-card 64-block cooperative fused Router + MoE (G9_Q4_FUSE_RFFM=1)
// Fuses k_q4_router_r5 -> k_q4_gu -> k_q4_down into ONE 64-block cooperative launch (zero CP launch gaps, ~1-2 us L2 grid barrier).
// Full FF=512 (8 gate/up row groups, 16 hidden q8_1 blocks); streams 1 down superblock at a time (peak VGPRs <= 71, 0 spills).
// Supports BF16 router weights (A.Wb), ExpCache (Wg_p/Wu_p/Wd_p), and dynamic MoE tail pruning (A.prune).
template <ggml_type TG, ggml_type TD, int FM>
__global__ void __launch_bounds__(BT) k_ffm_1c(FfnArgs A, FfmBuf B, int C, QInt<&Q4Step::gen> gen_) {
    unsigned gen = (unsigned) gen_.get();
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, G = gridDim.x, b = blockIdx.x;
    const uint32_t cpf = g9_code_pf<FM == 1 ? 20 : FM == 2 ? 23 : 27>(b * 64 + tid);
    const int sw = __builtin_amdgcn_readfirstlane(wave), gw = b * 8 + sw;
    constexpr int WG = TG == GGML_TYPE_Q6_K ? 53 : Q4K<TG>::W, WD = TD == GGML_TYPE_Q6_K ? 53 : Q4K<TD>::W;
    constexpr bool tl = FM > 2, two = G9_FFM_TWO && WG <= 36;
    const int nz = C * KX, NS = (C + FM - 1) / FM;
    const unsigned tok = gen;
    uint32_t bias;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("v_mov_b32 %0, 0x80008000" : "=v"(bias));
#else
    bias = 0x80008000u;
#endif
    ffn_router(A, C);
    {
        const int t = gw - (NE + 1);
        if (t >= 0 && t < C) {
            static_assert(Q4_E / 32 == 64, "k_ffm_1c: a q8_1 block of x a lane");
            uint32_t s[9];
            const uint32_t * src = (const uint32_t *) (A.y + (size_t) t * 64 + lane);
#pragma unroll
            for (int k = 0; k < 9; ++k) s[k] = src[k];
            fm_rec<TG>(s, B.yp + ((size_t) t * 64 + lane) * YR);
        }
    }
    g9_code_pf_done(cpf);
    // Shared expert gate+up: 8 row groups per chunk (all FF=512 on 1 card), blocks b < 8 * NS
    const bool sh0 = b < 8 * NS;
    auto lds = [&](int st, uint32_t (&w)[17]) { v4_words_tl<17>((st & 1 ? A.Su : A.Sg) + (size_t) (b % 8) * A.sgr + (size_t) (sw + 8 * (st / 2)) * 17 * 256, lane, w, tl); };
    uint32_t ws[17], wt[17];
    __threadfence();
    g9_lsync();
    gbar_arrive(A);
    if (sh0) { lds(0, ws); lds(1, wt); }
    gbar_wait(A, gen++);
    FM_PIN(B.yp)
    float ag[FM], au[FM];
#pragma unroll
    for (int q = 0; q < FM; ++q) ag[q] = au[q] = 0.0f;
    if (sh0) {
        const int c0 = (b / 8) * FM, ns = C - c0 < FM ? C - c0 : FM;
        const uint32_t * yr[FM];
#pragma unroll
        for (int q = 0; q < FM; ++q) yr[q] = B.yp + (size_t) (((c0 + (q < ns ? q : 0)) * 64 + sw * 2) * YR);
#pragma unroll 1
        for (int st = 0; st < 8; st += 2) {
            fm_q8<FM>(ws, bias, yr, ns, ag);
            lds(st < 6 ? st + 2 : st, ws);
            fm_q8<FM>(wt, bias, yr, ns, au);
            lds(st < 6 ? st + 3 : st + 1, wt);
#pragma unroll
            for (int q = 0; q < FM; ++q) yr[q] += 16 * YR;
        }
    }
    // Parallel R5 256-thread top-8 routing + optional tail pruning
    __shared__ int lid[CM * KX]; __shared__ float lwt[CM * KX], lsg[CM];
    ffm_route_r5(A, C, lid, lwt, lsg);
    // Group active routed slots into per-expert chunks of <= FM columns (pruned slots lid == -1 skipped)
    __shared__ int ce[FMC], cn[FMC], cz[FMC * FM], ncs;
    {
        constexpr int EW = CM * KX / 32;
        __shared__ unsigned em[256][EW];
        __shared__ unsigned long long lv[16][4];
        for (int i = tid; i < 256 * EW; i += BT) em[0][i] = 0u;
        g9_lsync();
        if (tid < nz) { const int e = lid[tid]; if (e >= 0) atomicOr(&em[e][tid / 32], 1u << (tid % 32)); }
        g9_lsync();
        if (sw < 4) {
            const int L = NS;
            unsigned m[EW];
            int cnt = 0;
#pragma unroll
            for (int k = 0; k < EW; ++k) { m[k] = em[tid][k]; cnt += __popc(m[k]); }
            int at = 0;
            for (int l = 0; l < L; ++l) {
                const unsigned long long bm = __ballot(cnt > l * FM);
                if (lane == 0) lv[l][wave] = bm;
                at += __mbcnt_hi((unsigned) (bm >> 32), __mbcnt_lo((unsigned) bm, 0));
            }
            g9_lsync();
            int nc_ = 0;
            for (int l = 0; l < L; ++l)
#pragma unroll
                for (int w2 = 0; w2 < 4; ++w2) { const int q = __popcll(lv[l][w2]); nc_ += q; if (w2 < wave) at += q; }
            if (tid == 0) ncs = nc_;
            int p = 0;
#pragma unroll 1
            for (int k = 0; k < EW; ++k)
                for (unsigned rm = m[k]; rm; rm &= rm - 1u, ++p) {
                    const int c = at + p / FM;
                    cz[c * FM + p % FM] = 32 * k + __ffs((int) rm) - 1;
                    if (p % FM == 0) { ce[c] = tid; cn[c] = cnt - p < FM ? cnt - p : FM; }
                }
        } else g9_lsync();
        g9_lsync();
    }
    const int NC = NS + __builtin_amdgcn_readfirstlane(ncs);
#define FM_CHUNK1(c) const bool shx = (c) < NS; int n, z[FM]; \
        if (shx) { n = C - (c) * FM; if (n > FM) n = FM; _Pragma("unroll") for (int q = 0; q < FM; ++q) z[q] = (c) * FM + (q < n ? q : 0); } \
        else { n = __builtin_amdgcn_readfirstlane(cn[(c) - NS]); \
               _Pragma("unroll") for (int q = 0; q < FM; ++q) z[q] = __builtin_amdgcn_readfirstlane(cz[((c) - NS) * FM + (q < n ? q : 0)]); }
    // Gate + Up + SwiGLU -> 16 q8_1 records per slot (FF=512 = 8 row groups)
    const int N = NC * 8, rd = b / 2, pw = 2 * sw + b % 2;
    {
        __shared__ float rg[FM][8][64], ru[FM][8][64];
        __shared__ int lh[FM * 18];
        uint32_t wa[WG], wb[two ? WG : 1];
        auto ldg = [&](int i) {
            const int e = __builtin_amdgcn_readfirstlane(ce[i / 8 - NS]);
            const int rq = i % 8;
            if constexpr (TG == GGML_TYPE_Q6_K) q6k_half_words(A.Wg_p ? A.Wg_p[e] + (size_t) rq * A.gr : A.Wg + (size_t) e * A.gm + (size_t) rq * A.gr, sw, lane, wa, tl);
            else {
                const uint8_t * wg_b = (A.Wg_p ? A.Wg_p[e] + (size_t) rq * A.gr : A.Wg + (size_t) e * A.gm + (size_t) rq * A.gr) + (size_t) sw * WG * 256;
                const uint8_t * wu_b = (A.Wu_p ? A.Wu_p[e] + (size_t) rq * A.gr : A.Wu + (size_t) e * A.gm + (size_t) rq * A.gr) + (size_t) sw * WG * 256;
                v4_words_tl<WG>(wg_b, lane, wa, tl);
                if constexpr (two) v4_words_tl<WG>(wu_b, lane, wb, tl);
            }
        };
        if (!sh0 && b < N) ldg(b);
#pragma unroll 1
        for (int i = b; i < N; i += G) {
            const int ci = i / 8, rq = i % 8;
            FM_CHUNK1(ci)
            const uint32_t * yr[FM];
#pragma unroll
            for (int q = 0; q < FM; ++q) yr[q] = B.yp + (size_t) ((z[q] / KX * 64 + sw * 8) * YR);
            if (i != b) {
#pragma unroll
                for (int q = 0; q < FM; ++q) ag[q] = au[q] = 0.0f;
            }
            if (i != b || !sh0) {
                static_assert((Q4K<TG>::G == 1 || TG == GGML_TYPE_Q6_K) && Q4_E / 256 == 8, "k_ffm_1c: one gate / up superblock a wave");
#pragma unroll 1
                for (int m2 = 0; m2 < 2; ++m2) {
                    if constexpr (TG == GGML_TYPE_Q6_K) { q6k_half_shift(wa, sw); fm_q6<FM>(wa, yr, n, ag); }
                    else fm_kq<TG, FM>(wa, yr, n, ag);
#pragma unroll
                    for (int q = 0; q < FM; ++q) { const float x_ = ag[q]; ag[q] = au[q]; au[q] = x_; }
                    if (m2 == 0) {
                        if constexpr (two) {
#pragma unroll
                            for (int k = 0; k < WG; ++k) wa[k] = wb[k];
                        } else {
                            const int e = __builtin_amdgcn_readfirstlane(ce[ci - NS]);
                            const uint8_t * wu_b = A.Wu_p ? A.Wu_p[e] + (size_t) rq * A.gr : A.Wu + (size_t) e * A.gm + (size_t) rq * A.gr;
                            if constexpr (TG == GGML_TYPE_Q6_K) q6k_half_words(wu_b, sw, lane, wa, tl);
                            else v4_words_tl<WG>(wu_b + (size_t) sw * WG * 256, lane, wa, tl);
                        }
                    }
                }
            }
            if (i + G < N) ldg(i + G);
#pragma unroll
            for (int q = 0; q < FM; ++q) if (q < n) { rg[q][wave][lane] = ag[q]; ru[q][wave][lane] = au[q]; }
            g9_lsync();
            if (sw < n) {
                float g = 0.0f, u = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) { g += rg[wave][k][lane]; u += ru[wave][k][lane]; }
                q8_1_store_f((g / (1.0f + expf(-g))) * u, (block_q8_1 *) (lh + wave * 18), lane);
            }
            g9_lsync();
            if (tid < 2 * n) {
                uint32_t s[9];
#pragma unroll
                for (int k = 0; k < 9; ++k) s[k] = (uint32_t) lh[tid * 9 + k];
                int zt = z[0];
#pragma unroll
                for (int q = 1; q < FM; ++q) if (tid / 2 == q) zt = z[q];
                fm_rec<TD>(s, (shx ? B.sp : B.hp) + (size_t) ((zt * 16 + rq * 2 + tid % 2) * YR));
            }
            g9_lsync();
        }
    }
    if (sw == 0) { __threadfence(); gbar_arrive(A); }
    gbar_wait(A, gen++);
    FM_PIN(B.hp) FM_PIN(B.sp)
    // Down: 2 blocks per output row group rd = b / 2, streaming 1 superblock at a time (0 VGPR spills)
    static_assert(RS_G == 2 * (Q4_E / 64), "k_ffm_1c: a pair of blocks a row group");
#pragma unroll 1
    for (int ci = pw; ci < NC; ci += 16) {
        FM_CHUNK1(ci)
        const uint32_t * yr[FM];
        float a[FM];
#pragma unroll
        for (int q = 0; q < FM; ++q) { yr[q] = (shx ? B.sp : B.hp) + (size_t) (z[q] * 16 * YR); a[q] = 0.0f; }
        if (shx) {
            const uint8_t * base = A.Sd + (size_t) rd * A.sdr;
#pragma unroll 1
            for (int sb = 0; sb < FF / 64; ++sb) {
                uint32_t w17[17];
                v4_words_tl<17>(base + (size_t) sb * 17 * 256, lane, w17, tl);
                fm_q8<FM>(w17, bias, yr, n, a);
#pragma unroll
                for (int q = 0; q < FM; ++q) yr[q] += 2 * YR;
            }
        } else {
            const int e = __builtin_amdgcn_readfirstlane(ce[ci - NS]);
            const uint8_t * base = (A.Wd_p ? A.Wd_p[e] : A.Wd + (size_t) e * A.dm) + (size_t) rd * A.dr;
            if constexpr (TD == GGML_TYPE_Q6_K) {
#pragma unroll 1
                for (int bk = 0; bk < 2; ++bk) {
                    uint32_t w53[53];
                    q6k_half_words(base, bk, lane, w53, tl);
                    q6k_half_shift(w53, bk);
                    fm_q6<FM>(w53, yr, n, a);
#pragma unroll
                    for (int q = 0; q < FM; ++q) yr[q] += 8 * YR;
                }
            } else {
#pragma unroll 1
                for (int sb = 0; sb < FF / 256; ++sb) {
                    uint32_t w[WD];
                    v4_words_tl<WD>(base + (size_t) sb * WD * 256, lane, w, tl);
                    fm_kq<TD, FM>(w, yr, n, a);
#pragma unroll
                    for (int q = 0; q < FM; ++q) yr[q] += 8 * YR;
                }
            }
        }
#pragma unroll
        for (int q = 0; q < FM; ++q) if (q < n) (shx ? B.sd : B.dn)[(size_t) z[q] * Q4_E + rd * 64 + lane] = a[q];
    }
    __threadfence();
    g9_lsync();
    if (tid == 0) { flag_set(A, FLG_P + b, tok); flag_wait(A, FLG_P + (b ^ 1), tok); }
    g9_lsync();
    __builtin_amdgcn_buffer_wbinvl1();
    if (b % 2 < C) {
        const int row = rd * 64 + lane;
#pragma unroll
        for (int h = 0; h < 2; ++h) if (const int t = pw + 16 * h; t < C) {
            float a = 0.0f;
            const float sv = B.sd[(size_t) t * Q4_E + row], sg = lsg[t];
            if (A.prune > 0.0f) {
                for (int k = 0; k < KX; ++k) {
                    const float w = lwt[t * KX + k];
                    if (w != 0.0f) a += w * B.dn[(size_t) (t * KX + k) * Q4_E + row];
                }
            } else {
                float v[KX];
#pragma unroll
                for (int k = 0; k < KX; ++k) v[k] = B.dn[(size_t) (t * KX + k) * Q4_E + row];
#pragma unroll
                for (int k = 0; k < KX; ++k) a += lwt[t * KX + k] * v[k];
            }
            A.out[(size_t) t * Q4_E + row] = a + sv * sg;
        }
    }
#undef FM_CHUNK1
}

// ---------------------------------------------------------------- Standalone shared expert kernels for G9_RS_P2P_OVERLAP=1
// Run on st_ concurrently with the routed experts' P2P all-reduce on the dedicated overlap stream (zero buffer aliasing,
// bit-identical across both cards).
__global__ void __launch_bounds__(512) k_sh_gu(const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su, size_t sgr,
        const block_q8_1 * __restrict__ y, block_q8_1 * __restrict__ shq, int t0) {
    alignas(16) __shared__ uint32_t yr[G9_PK16_FFN ? Q4_E / 32 * YR : 1];
    __shared__ int yi[G9_PK16_FFN ? 1 : Q4_E / 32 * 9];
    __shared__ float rg[8][64], ru[8][64];
    const int t = t0 + blockIdx.y, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    if constexpr (G9_PK16_FFN) {
        if (tid < Q4_E / 32) {
            uint32_t s[9];
            const uint32_t * src = (const uint32_t *) (y + (int64_t) t * (Q4_E / 32) + tid);
#pragma unroll
            for (int k = 0; k < 9; ++k) s[k] = src[k];
            fm_rec<GGML_TYPE_Q8_0>(s, yr + tid * YR);
        }
    } else {
        const int * src = (const int *) (y + (int64_t) t * (Q4_E / 32));
        for (int i = tid; i < (Q4_E / 32) * 9; i += 512) yi[i] = src[i];
    }
    __syncthreads();
    const size_t off = (size_t) blockIdx.x * sgr;
    float ag = 0.0f, au = 0.0f;
#pragma unroll 1
    for (int sb = wave; sb < Q4_E / 64; sb += 8) {
        uint32_t wv[17];
        q8v4_load(Sg + off + (size_t) sb * 17 * 256, lane, wv);
        if constexpr (G9_PK16_FFN) q8v4_dot_pk(wv, yr + sb * 2 * YR, ag); else q8v4_dot(wv, yi + sb * 2 * 9, ag);
        q8v4_load(Su + off + (size_t) sb * 17 * 256, lane, wv);
        if constexpr (G9_PK16_FFN) q8v4_dot_pk(wv, yr + sb * 2 * YR, au); else q8v4_dot(wv, yi + sb * 2 * 9, au);
    }
    rg[wave][lane] = ag; ru[wave][lane] = au;
    g9_lsync();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
        q8_1_store_f((g / (1.0f + expf(-g))) * u, shq + (int64_t) t * (FF / 32), blockIdx.x * 64 + lane);
    }
}

__global__ void __launch_bounds__(512) k_sh_dn(const uint8_t * __restrict__ Sd, size_t sdr,
        const block_q8_1 * __restrict__ shq, const float * __restrict__ sg, float * __restrict__ out, int t0) {
    constexpr int NB = FF / 32;
    alignas(16) __shared__ uint32_t yr[G9_PK16_FFN ? NB * YR : 1];
    __shared__ int yi[G9_PK16_FFN ? 1 : NB * 9];
    __shared__ float red[8][64];
    const int t = t0 + blockIdx.y, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    if constexpr (G9_PK16_FFN) {
        if (tid < NB) {
            uint32_t s[9];
            const uint32_t * src = (const uint32_t *) (shq + (int64_t) t * NB + tid);
#pragma unroll
            for (int k = 0; k < 9; ++k) s[k] = src[k];
            fm_rec<GGML_TYPE_Q8_0>(s, yr + tid * YR);
        }
    } else {
        const int * src = (const int *) (shq + (int64_t) t * NB);
        for (int i = tid; i < NB * 9; i += 512) yi[i] = src[i];
    }
    uint32_t wv[17];
    q8v4_load(Sd + (size_t) blockIdx.x * sdr + (size_t) wave * 17 * 256, lane, wv);
    __syncthreads();
    float a = 0.0f;
    if constexpr (G9_PK16_FFN) q8v4_dot_pk(wv, yr + wave * 2 * YR, a);
    else                       q8v4_dot(wv, yi + wave * 2 * 9, a);
    red[wave][lane] = a;
    g9_lsync();
    if (wave == 0) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += red[k][lane];
        out[(size_t) t * Q4_E + blockIdx.x * 64 + lane] = s * sg[t];
    }
}

__global__ void __launch_bounds__(256) k_sh_add(float * __restrict__ dst, const float * __restrict__ sh, int t0) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= Q4_E / 4) return;
    const size_t off = (size_t) (t0 + blockIdx.y) * (Q4_E / 4) + i;
    const float4 a = ((const float4 *) dst)[off], b = ((const float4 *) sh)[off];
    ((float4 *) dst)[off] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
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
        if (!ts_failed()) {
            const unsigned long long t0 = wall_clock64();
            for (unsigned p = 0; *fo - seq < 0; ++p) {
                __builtin_amdgcn_s_sleep(2);
                if ((p & 63u) == 63u && ts_failed()) break;
                if (limit && wall_clock64() - t0 > limit) { ts_trip_seq(err, seq); break; }
            }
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
    nog[r] = true;
    const int step = (int) (TS_FLOATS / w);
    for (int o = 0; o < n; o += step) {
        const int m = std::min(step, n - o);
        const uint32_t q = ++seq[r];
        const int slot = q & 1, nb = std::max(1, std::min(TS_NB, (m * w + 2047) / 2048));
        int * fm = fl(r, r, slot), * fo = fl(r, r ^ 1, slot);
        static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
        const size_t by = (size_t) m * w * 4;
        if (dma && by >= dma) {
            trace_pre(r, s, "join_dma", q, (size_t) m * w);
            const int * sp = (const int *) src + o * ss;
            int * dp = (int *) dst + o * ds, * out = (int *) stg[r], * in = out + TS_FLOATS;
            const unsigned gb = (unsigned) std::min<size_t>(240, (by / 16 + 255) / 256);
            if (ss != w) { k_rs_copy<<<gb, 256, 0, s>>>(sp, ss, out, w, w, m); } else out = (int *) sp;
            G9_CK(hipMemcpyAsync(buf[r] + slot * TS_FLOATS, out, by, hipMemcpyDeviceToHost, s));
            k_rs_join<<<1, 256, 0, s>>>(sp, ss, dp, ds, w, 0, r, (int *) dbuf[r][r], (const int *) dbuf[r][r ^ 1], fm, fo, (int) q, derr[r], limit[r]);
            G9_CK(hipMemcpyAsync(in, buf[r ^ 1] + slot * TS_FLOATS, by, hipMemcpyHostToDevice, s));
            if (sp != dp + r * w) k_rs_copy<<<gb, 256, 0, s>>>(out, w, dp + r * w, ds, w, m);
            k_rs_copy<<<gb, 256, 0, s>>>(in, w, dp + (r ^ 1) * w, ds, w, m);
            trace_post(r, s, "join_dma", q, (size_t) m * w);
            continue;
        }
        trace_pre(r, s, "join", q, (size_t) m * w);
        k_rs_join<<<nb, 256, 0, s>>>((const int *) src + o * ss, ss, (int *) dst + o * ds, ds, w, m, r, (int *) dbuf[r][r] + slot * TS_FLOATS,
                                     (const int *) dbuf[r][r ^ 1] + slot * TS_FLOATS, fm, fo, (int) q, derr[r], limit[r]);
        trace_post(r, s, "join", q, (size_t) m * w);
    }
}

// layer il's FFN on xn_ (nt columns) -> t_, both cards; false: not applicable (nothing run)
bool Qwen35::q4_moe_rs(int il, int nt) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used;
    const DevMat & Wg = M(L(il, "ffn_gate_exps.weight")), & Wu = M(L(il, "ffn_up_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
    const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
    if (K != rs::KX || F != rs::FF || E != Q4_E || c.n_expert != rs::NE || !ws || nt > rs::CM) return false;
    auto ok = [](const DevMat & W, int64_t K_, int64_t N_, bool shared) {
        const ggml_type t = W.L.type;
        const int sb = t == GGML_TYPE_Q8_0 ? 64 : t == GGML_TYPE_Q6_K ? 512 : 256;
        return !W.L.row && (t == GGML_TYPE_Q8_0 || (!shared && (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K))) && W.L.K == K_ &&
               W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / sb && W.L.n_rg == N_ / 64 && (!shared || W.L.n_mat == 1);
    };
    const bool fcol = Wd.L.K == F / 2;   // G9_RS_FFN_COL (tsplit.inc rs_fcol): half the columns, every row
    const bool shcol = fcol && Sg.L.N == F / 2 && Su.L.N == F / 2 && Sd.L.K == F / 2;   // G9_RS_SHEXP: 50/50 sharded shared expert
    auto okd = [&](const DevMat & W) {
        if (!fcol) return ok(W, F, E / 2, false);
        if (W.L.type == GGML_TYPE_Q6_K)   // one 210-byte block a row: v4's tail layout only (53 words)
            return !W.L.row && W.L.K == F / 2 && W.L.N == E && W.L.nsb_full == 0 && W.L.rem == 1 && W.L.W_tail == 53 && W.L.n_rg == E / 64;
        return ok(W, F / 2, E, false);
    };
    const int64_t SF = shcol ? F / 2 : F;
    const bool gu_same = Wg.L.type == Wu.L.type && Wg.L.mat_bytes == Wu.L.mat_bytes && Wg.L.rg_bytes == Wu.L.rg_bytes;
    const bool gu_mix  = Wg.L.type == GGML_TYPE_Q5_K && Wu.L.type == GGML_TYPE_Q8_0;
    if (!ok(Wg, E, F / 2, false) || !ok(Wu, E, F / 2, false) || !okd(Wd) || !ok(Sg, E, SF, true) || !ok(Su, E, SF, true) || !ok(Sd, SF, E, true) ||
        (!gu_same && !gu_mix) || Sg.L.rg_bytes != Su.L.rg_bytes) return false;
    const ggml_type tg = Wg.L.type, tu = Wu.L.type, td = Wd.L.type;
    auto * kern = tg == GGML_TYPE_Q8_0 && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q8_0 && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q6_K>
                : tg == GGML_TYPE_Q6_K && tu == GGML_TYPE_Q6_K && td == GGML_TYPE_Q8_0 ? rs::k_ffn<GGML_TYPE_Q6_K, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q4_K && tu == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q4_K && tu == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>
                : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q5_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K>
                : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q5_K && td == GGML_TYPE_Q8_0 ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q6_K && tu == GGML_TYPE_Q6_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q6_K, GGML_TYPE_Q6_K> : nullptr;
    if (!kern) return false;
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    const int r = ts_rank_;
    TsComm & C = *comm_;
    struct RouterB16 { const void * src; uint4 * d; int st; };   // st 1: exact, -1: not (or no memory), 0: not looked at
    static RouterB16 rb[16][64] = {};
    if (!rs_bar_.p) {   // this model's first call
        rs_bar_.alloc(rs::RS_BAR); G9_CK(hipMemsetAsync(rs_bar_.p, 0, rs::RS_BAR, st_));
        if (ts_dev_ < 16) for (RouterB16 & q : rb[ts_dev_]) q.st = 0;   // another model's copies: its weights may have had the same addresses
    }
    rs::FfnArgs A{};
    const uint4 * pre_rb16 = q4_rb16(il);
    A.ws = ws;
    if (pre_rb16) {
        // Direct BF16 router loaded at startup (G9_Q4_ROUTER_BF16=1): zero lazy hipMalloc, zero FP32 duplicate.
        A.Wr = nullptr;
        A.Wb = pre_rb16;
    } else {
        A.Wr = Vv(L(il, "ffn_gate_inp.weight"));
        // G9_RS_BF16=0: the router's FP32 rows. Else a BF16 copy of them (1 MB a layer and card, made at the layer's first call) if
        // every value is one; the router reads half as much
        static const bool rb16 = !getenv("G9_RS_BF16") || atoi(getenv("G9_RS_BF16")) != 0;
        if (rb16 && ts_dev_ < 16 && il < 64) {
            RouterB16 & q = rb[ts_dev_][il];
            if (!q.st || q.src != A.Wr) {
                q.src = A.Wr; q.st = -1; ++q4_rb_gen[ts_dev_];
                if (q.d || hipMalloc((void **) &q.d, (size_t) (rs::NE + 1) * Q4_E * 2 + 256) == hipSuccess) {
                    int * bad = (int *) (q.d + (size_t) (rs::NE + 1) * (Q4_E / 8)), hb = 1;
                    G9_CK(hipMemsetAsync(bad, 0, 4, st_));
                    rs::k_bf16_pack<<<rs::NE + 1, 64, 0, st_>>>(A.Wr, ws, rs::NE, q.d, bad);
                    G9_CK(hipStreamSynchronize(st_)); G9_CK(hipMemcpy(&hb, bad, 4, hipMemcpyDeviceToHost));
                    q.st = hb ? -1 : 1;
                    if (hb) { G9_CK(hipFree(q.d)); q.d = nullptr; }
                } else q.d = nullptr;
            }
            A.Wb = q.st == 1 ? q.d : nullptr;
        }
    }
    A.gm = Wg.L.mat_bytes; A.gr = Wg.L.rg_bytes; A.um = Wu.L.mat_bytes; A.ur = Wu.L.rg_bytes; A.dm = Wd.L.mat_bytes; A.dr = Wd.L.rg_bytes; A.sgr = Sg.L.rg_bytes; A.sdr = Sd.L.rg_bytes;
    // the kernel counts row groups over the whole matrix; the routed experts (and sharded shared expert under G9_RS_SHEXP=1) hold this rank's half only
    A.Wg = Wg.d - (size_t) r * (F / 128) * A.gr; A.Wu = Wu.d - (size_t) r * (F / 128) * A.ur;
    A.Wd = fcol ? Wd.d : Wd.d - (size_t) r * (E / 128) * A.dr; A.dcol = fcol;
    A.Wg_p = Wg.exps; A.Wu_p = Wu.exps; A.Wd_p = Wd.exps;
    A.exp_hits = exp_cache_.hits_ptr(il);
    static const int ord = getenv("G9_RS_ORD") ? atoi(getenv("G9_RS_ORD")) : 1;
    A.ord = ord;
    A.Sg = shcol ? Sg.mat(0) - (size_t) r * (F / 128) * A.sgr : Sg.mat(0);
    A.Su = shcol ? Su.mat(0) - (size_t) r * (F / 128) * A.sgr : Su.mat(0);
    A.Sd = shcol ? Sd.mat(0) - (size_t) r * (F / 128) * 17 * 256 : Sd.mat(0);
    A.x = x; A.y = (const block_q8_1 *) q8_.p; A.lg = mlog_.as<float>();
    A.ids = msel_.as<int>(); A.wts = (float *) (A.ids + (size_t) mnb_ * K); A.sg = A.wts + (size_t) mnb_ * K;
    A.hq = (block_q8_1 *) mhq_.p; A.shq = (block_q8_1 *) q8b_.p; A.out = t_.as<float>();
    A.bar = rs_bar_.as<unsigned>(); A.card = r; A.two = 1;
    A.mine = C.rb[r][r]; A.other = C.rb[r][r ^ 1]; A.fm = C.rf[r][r]; A.fo = C.rf[r][r ^ 1]; A.err = C.derr[r] + 1; A.lim = C.limit[r];
    A.scale = c.expert_weights_scale;
    A.prune = q4_moe_prune();
    A.fuse_r5 = q4_fuse_rffm() ? 1 : 0;
    // G9_RS_TAG=1 (off by default on gfx900 until measured on dual-MI25; on by default upstream v2.2.3 on MI50)
    static const bool tag = getenv("G9_RS_TAG") && atoi(getenv("G9_RS_TAG")) != 0;
    if (tag) A.two |= rs::RS_TAG;
    if (hc_own_) { const int n0 = (nt + 1) / 2; A.oc0 = r ? n0 : 0; A.oc1 = r ? nt : n0; }   // k_ffm only (k_ffn swaps whole rows)
    static const bool shh = !getenv("G9_RS_SHH") || atoi(getenv("G9_RS_SHH")) != 0;   // one column: shared expert down on idle blocks
    static float * shx[16] = {};
    if (shh && nt == 1 && ts_dev_ < 16) {
        if (!shx[ts_dev_]) { G9_CK(hipMalloc((void **) &shx[ts_dev_], 64 * 64 * 4 + 64 * 4)); G9_CK(hipMemsetAsync(shx[ts_dev_], 0, 64 * 64 * 4 + 64 * 4, st_)); }
        A.shx = shx[ts_dev_]; A.shf = (unsigned *) (shx[ts_dev_] + 64 * 64);
    }
    // G9_FFN_TS=N (debug): per-phase ticks, printed every N launches (N < 2: 4000) for each column count separately
    static const bool ts_on = getenv("G9_FFN_TS") != nullptr;
    static const long ts_every = ts_on && atoi(getenv("G9_FFN_TS")) > 1 ? atoi(getenv("G9_FFN_TS")) : 4000;
    static unsigned long long * tsb[2][rs::CM + 1] = {};
    static long tsn[2][rs::CM + 1] = {};
    if (ts_on) {
        if (!tsb[r][nt]) { G9_CK(hipMalloc((void **) &tsb[r][nt], (64 * 16 + 1) * 8)); G9_CK(hipMemsetAsync(tsb[r][nt], 0, (64 * 16 + 1) * 8, st_)); }
        A.ts = tsb[r][nt];
    }
    // Common resident grid size across both cards for k_ffn (constant for the lifetime of rs_bar_ so
    // gbar's gen * gridDim.x never drifts). Cards with < 64 CUs (e.g. 56-CU MI25s) cannot keep all 64
    // blocks of k_ffm/k_ffn resident at once; sizing k_ffn to the common resident count avoids grid-barrier deadlock.
    static const auto rs_grid = [](const TsComm & CM) -> int {
        static const void * const kffn_all[] = {
            (const void *) rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q6_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q6_K, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>,
            (const void *) rs::k_ffn<GGML_TYPE_Q6_K, GGML_TYPE_Q6_K>,
        };
        int min_res = rs::RS_G;
        for (int q = 0; q < 2; ++q)
            for (const void * k : kffn_all)
                min_res = std::min(min_res, coop_max_resident(CM.dev[q], k, rs::BT));
        static const int req = getenv("G9_RS_G") ? atoi(getenv("G9_RS_G")) : 0;
        bool clamped = false;
        const int g = coop_rs_grid(min_res, rs::RS_G, req, &clamped);
        static std::mutex log_mu;
        static bool logged = false;
        if (g > 0 && g < rs::RS_G) {
            std::lock_guard<std::mutex> lk(log_mu);
            if (!logged) {
                logged = true;
                fprintf(stderr, "g9: row split: using %d-block k_ffn (min resident blocks across cards %d,%d: %d%s; k_ffm requires %d)\n",
                        g, CM.dev[0], CM.dev[1], min_res, clamped ? ", clamped from G9_RS_G" : "", rs::RS_G);
            }
        }
        return g;
    };
    const int g = rs_grid(C);
    if (g <= 0) throw std::runtime_error("row split: cannot determine resident grid size for k_ffn");
    // G9_RS_FFM=N: from N columns k_ffm (an expert several columns picked is read once), 0: k_ffn always. Same numbers.
    // k_ffm hardcodes RS_G == 64 (2 blocks per row group + pair flags), so only use it when all 64 blocks are resident on both cards.
    static const int ffm = getenv("G9_RS_FFM") ? atoi(getenv("G9_RS_FFM")) : 1;
    const bool use_ffm = ffm > 0 && nt >= ffm && g == rs::RS_G;
#define G9_FFM_K(G_, D_) (nt == 1 ? rs::k_ffm<G_, D_, 1> : nt == 2 ? rs::k_ffm<G_, D_, 2> : rs::k_ffm<G_, D_, 3>)
#define G9_FFM_K3(G_, U_, D_) (nt == 1 ? rs::k_ffm<G_, D_, 1, U_> : nt == 2 ? rs::k_ffm<G_, D_, 2, U_> : rs::k_ffm<G_, D_, 3, U_>)
    auto * kern2 = !fcol ? nullptr
                 : tg == GGML_TYPE_Q8_0 && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? G9_FFM_K(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
                 : tg == GGML_TYPE_Q8_0 && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q6_K ? G9_FFM_K(GGML_TYPE_Q8_0, GGML_TYPE_Q6_K)
                 : tg == GGML_TYPE_Q6_K && tu == GGML_TYPE_Q6_K && td == GGML_TYPE_Q8_0 ? G9_FFM_K(GGML_TYPE_Q6_K, GGML_TYPE_Q8_0)
                 : tg == GGML_TYPE_Q4_K && tu == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? G9_FFM_K(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K)
                 : tg == GGML_TYPE_Q4_K && tu == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? G9_FFM_K(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K)
                 : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? G9_FFM_K(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K)
                 : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q5_K && td == GGML_TYPE_Q6_K ? G9_FFM_K(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K)
                 : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q5_K && td == GGML_TYPE_Q8_0 ? G9_FFM_K(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0)
                 : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q5_K ? G9_FFM_K3(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q5_K)
                 : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q6_K ? G9_FFM_K3(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K)
                 : tg == GGML_TYPE_Q5_K && tu == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? G9_FFM_K3(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
                 : tg == GGML_TYPE_Q6_K && tu == GGML_TYPE_Q6_K && td == GGML_TYPE_Q6_K ? G9_FFM_K(GGML_TYPE_Q6_K, GGML_TYPE_Q6_K) : nullptr;
#undef G9_FFM_K3
#undef G9_FFM_K
    const bool ffm_ok = kern2 && use_ffm && ts_dev_ < 16 &&
                        coop_max_resident(C.dev[0], (const void *) kern2, rs::BT) >= rs::RS_G &&
                        coop_max_resident(C.dev[1], (const void *) kern2, rs::BT) >= rs::RS_G;
    static float * fmb[16] = {};
    if (ffm_ok) {
        constexpr size_t N = rs::CM, ny = N * 64 * rs::YR, nh = N * rs::KX * 8 * rs::YR, ns = N * 8 * rs::YR, nd = N * rs::KX * Q4_E, nsd = N * Q4_E;
        if (!fmb[ts_dev_]) G9_CK(hipMalloc((void **) &fmb[ts_dev_], (ny + nh + ns + nd + nsd) * 4));   // 2.1 MB
        rs::FfmBuf B;
        B.yp = (uint32_t *) fmb[ts_dev_]; B.hp = B.yp + ny; B.sp = B.hp + nh; B.dn = (float *) (B.sp + ns); B.sd = B.dn + nd;
        RsP2pOvl * const ovl = (!A.ts && !shcol && rs_p2p_overlap_on()) ? rs_p2p_ovl(&C) : nullptr;
        if (ovl) {
            // G9_RS_P2P_OVERLAP=1: routed-only k_ffm -> fork P2P all-reduce on ovl->st[r] overlapped with
            // independent shared expert (k_sh_gu + k_sh_dn) on st_ -> join -> k_sh_add.
            // HIP-graph-capturable via hipEventRecord / hipStreamWaitEvent; 100% bit-identical across ranks.
            A.ovl = 1;
            C.trace_pre(r, st_, "k_ffm_ovl", C.seq2[r], (size_t) nt, il);
            kern2<<<rs::RS_G, rs::BT, 0, st_>>>(A, B, nt, q4g_gen(rs_gen_ + 1), C.sq<&Q4Step::seq2>(r, C.seq2[r]));
            rs_gen_ += 2;
            C.trace_post(r, st_, "k_ffm_ovl", C.seq2[r], (size_t) nt, il);
            G9_CK(hipEventRecord(ovl->fork_ev[r], st_));
            G9_CK(hipStreamWaitEvent(ovl->st[r], ovl->fork_ev[r], 0));
            if (hc_own_) C.sum_own(r, t_.as<float>(), nt, E, ovl->st[r]);
            else         C.sum(r, t_.as<float>(), (size_t) nt * E, ovl->st[r]);
            G9_CK(hipEventRecord(ovl->join_ev[r], ovl->st[r]));
            const int t0 = hc_own_ ? A.oc0 : 0;
            const int nc = hc_own_ ? (A.oc1 - A.oc0) : nt;
            rs::k_sh_gu<<<dim3(F / 64, nc), 512, 0, st_>>>(A.Sg, A.Su, A.sgr, A.y, A.shq, t0);
            rs::k_sh_dn<<<dim3(E / 64, nc), 512, 0, st_>>>(A.Sd, A.sdr, A.shq, A.sg, msh_.as<float>(), t0);
            G9_CK(hipStreamWaitEvent(st_, ovl->join_ev[r], 0));
            rs::k_sh_add<<<dim3((E / 4 + 255) / 256, nc), 256, 0, st_>>>(t_.as<float>(), msh_.as<float>(), t0);
        } else {
            // one swap a call: seq2 + 1, so the two halves of the swap buffer still alternate (the other card may be reading the last)
            C.trace_pre(r, st_, "k_ffm", C.seq2[r] + 1, (size_t) nt, il);
            kern2<<<rs::RS_G, rs::BT, 0, st_>>>(A, B, nt, q4g_gen(rs_gen_ + 1), C.sq<&Q4Step::seq2>(r, C.seq2[r]));
            rs_gen_ += 2; C.seq2[r] += 1;
            C.trace_post(r, st_, "k_ffm", C.seq2[r], (size_t) nt, il);
        }
    } else {
    if (!coop_ffn_fits_mr(g, nt, fcol, rs::MR))
        throw std::runtime_error("row split: k_ffn with " + std::to_string(g) + " blocks cannot fit " + std::to_string(nt) + " columns (MR=" + std::to_string(rs::MR) + ")");
    C.trace_pre(r, st_, "k_ffn", C.seq2[r] + 1, (size_t) nt, il);
    kern<<<g, rs::BT, 0, st_>>>(A, nt, q4g_gen(rs_gen_ + 1), C.sq<&Q4Step::seq2>(r, C.seq2[r] + 1));
    rs_gen_ += 3; C.seq2[r] += 2;
    C.trace_post(r, st_, "k_ffn", C.seq2[r], (size_t) nt, il);
    }
    if (A.ts && ++tsn[r][nt] % ts_every == 0) {
        unsigned long long h[64 * 16 + 1];
        G9_CK(hipStreamSynchronize(st_));
        G9_CK(hipMemcpy(h, tsb[r][nt], sizeof h, hipMemcpyDeviceToHost));
        G9_CK(hipMemsetAsync(tsb[r][nt], 0, sizeof h, st_));
        int khz = 0; G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ts_dev_));
        const double us = 1e3 / khz;
        static const char * nm[16] = {"router", "gbar1", "route", "gbar2", "gu", "xswap1", "gbar3", "down", "shared", "xswap2", "gu.y", "gu.dot", "spin1", "spin2", "dn.y|shgu", "n"};
        std::string l;
        double tot0 = 0;
        for (int k = 0; k < 15; ++k) {
            if (!*nm[k]) continue;
            double mx = 0, sm = 0; int nb = 0;
            for (int bb = 0; bb < 64; ++bb) { if (!h[bb * 16 + 15]) continue; const double v = h[bb * 16 + k] * us / h[bb * 16 + 15]; mx = std::max(mx, v); sm += v; ++nb; }
            if (k != 12 && k != 13) tot0 += h[k] * us / std::max<unsigned long long>(1, h[15]);
            char c[96]; snprintf(c, 96, " %s %.1f/%.1f/%.1f", nm[k], h[k] * us / std::max<unsigned long long>(1, h[15]), nb ? sm / nb : 0, mx); l += c;
        }
        fprintf(stderr, "ffn-ts card %d nt %d, %llu calls (us: block0/mean/max):%s | block0 total %.1f | distinct experts %.2f\n", r, nt, h[15], l.c_str(), tot0,
                (double) h[64 * 16] / std::max<unsigned long long>(1, h[15]));
    }
    return true;
}
