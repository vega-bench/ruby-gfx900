// qwen4exp decode kernels (wt-qwen4-dec): fused launches for the one-token step and forward_n (nt <= mv_cols_), included
// at the end of qwen4.inc. decode() and forward_n() take the same kernels with the same per-column arithmetic, so check-n
// and the MTP identity hold by construction. Every fused path keeps its old one behind an env switch for the A/B.

// ---------------------------------------------------------------- Q8_0 v4 helpers
// v4 Q8_0 (repack.h): a superblock is 2 ggml blocks (68 bytes, W = 17 words); for row group rg and superblock j the 64
// lanes' words are 4 quads (lane-major, 16 B a lane, 1 KiB a quad) then word 16 (lane-major, 4 B a lane).
// Block A: d @0, qs @2..33; block B: d @34, qs @36..67.
typedef uint32_t q4u4 __attribute__((ext_vector_type(4)));
#define Q4G __attribute__((address_space(1)))
// the W words of one v4 superblock of lane `lane` (weights are read once: nontemporal, as mv_fast's load_words)
template <int W>
static __device__ __forceinline__ void v4_words(const uint8_t * __restrict__ sb, int lane, uint32_t (&w)[W]) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const q4u4 v = __builtin_nontemporal_load((const Q4G q4u4 *) (sb + q * 1024) + lane);
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int k = 4 * Q; k < W; ++k) w[k] = __builtin_nontemporal_load((const Q4G uint32_t *) (sb + Q * 1024 + (k - 4 * Q) * 256) + lane);
}
static __device__ __forceinline__ void q8v4_load(const uint8_t * __restrict__ sb, int lane, uint32_t (&w)[17]) { v4_words<17>(sb, lane, w); }

// bytes of a superblock held in registers, offsets compile-time after unrolling
template <int W> static __device__ __forceinline__ uint32_t q4rd32(const uint32_t (&w)[W], int B) {
    return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4);
}
template <int W> static __device__ __forceinline__ uint32_t q4rd8(const uint32_t (&w)[W], int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFu; }
template <int W> static __device__ __forceinline__ uint32_t q4rd16(const uint32_t (&w)[W], int B) {
    return B % 4 == 3 ? (q4rd8(w, B) | q4rd8(w, B + 1) << 8) : (w[B / 4] >> (8 * (B % 4))) & 0xFFFFu;
}

static __device__ __forceinline__ float q8_h2f(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }

// one superblock (2 q8_0 blocks) . 2 q8_1 blocks (yb: 9 ints a block, ds then 32 qs), accumulated into acc in the
// fast kernel's order (per 8 values: sumi of 2 dot4, then acc += dw dy sumi)
static __device__ __forceinline__ void q8v4_dot(const uint32_t (&w)[17], const int * __restrict__ yb, float & acc) {
    {
        const float dw = q8_h2f(w[0] & 0xFFFFu), dy = q8_h2f((uint32_t) yb[0] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int a0 = (int) __builtin_amdgcn_alignbyte(w[2 * h + 1], w[2 * h], 2);
            const int a1 = (int) __builtin_amdgcn_alignbyte(w[2 * h + 2], w[2 * h + 1], 2);
            int sumi = g9_sdot4(a0, yb[1 + 2 * h], 0, false);
            sumi = g9_sdot4(a1, yb[2 + 2 * h], sumi, false);
            acc += dw * dy * sumi;
        }
    }
    {
        const float dw = q8_h2f(w[8] >> 16), dy = q8_h2f((uint32_t) yb[9] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int sumi = g9_sdot4((int) w[9 + 2 * h], yb[10 + 2 * h], 0, false);
            sumi = g9_sdot4((int) w[10 + 2 * h], yb[11 + 2 * h], sumi, false);
            acc += dw * dy * sumi;
        }
    }
}

// ---------------------------------------------------------------- hyper-connection mixer in 2 launches (was 5)
// E = 2048, hc = 4, rank 256, Q8_0 v4 down_inject (NL = 260 or 256 rows, v4-padded to 320 / 256) and up (256 -> 8192).
//
// k_q4_hcdown, grid (down row groups, 4 m, nt), block 256: block (rg, s m + p) normalises stream s of token t itself
// (k_hc_post_norm's math: x = R + bo 2 sigmoid(inj_old), sc = rsqrt(mean x^2 + eps), q8_1 of sc x w into LDS; R is NOT
// written here: other blocks read it), then sums superblocks p, p + m, .. of the stream's 32 into split-K partial
// s m + p (the hli_ layout of k_hc_lo2: part[(s m + p) ps + t NL + row]). sc of (t, s) -> scb[t hc + s].
constexpr int Q4_E = 2048, Q4_HC = 4, Q4_RK = 256;

// 32-lane all-reduce (max of floats, sum of ints) for one q8_1 block a 32-lane half wave: DPP quad_perm xor 1 / xor 2,
// row_ror 4 / 8 (every lane of a 16-lane row has the row's), ds_swizzle xor 16 (the other row of the half). Max and
// integer sums are order-free, so the results are q8_1_store's butterflies' bit for bit, in 5 cheap steps instead of
// 5 dependent ds_bpermute round trips.
template <int CTRL> static __device__ __forceinline__ int q4_dppi(int v) { return __builtin_amdgcn_update_dpp(0, v, CTRL, 0xf, 0xf, false); }
static __device__ __forceinline__ float q4_max32(float v) {
    v = fmaxf(v, __int_as_float(q4_dppi<0xB1>(__float_as_int(v))));
    v = fmaxf(v, __int_as_float(q4_dppi<0x4E>(__float_as_int(v))));
    v = fmaxf(v, __int_as_float(q4_dppi<0x124>(__float_as_int(v))));
    v = fmaxf(v, __int_as_float(q4_dppi<0x128>(__float_as_int(v))));
    return fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
}
static __device__ __forceinline__ int q4_sum32(int v) {
    v += q4_dppi<0xB1>(v);
    v += q4_dppi<0x4E>(v);
    v += q4_dppi<0x124>(v);
    v += q4_dppi<0x128>(v);
    return v + __builtin_amdgcn_ds_swizzle(v, 0x401F);
}
// q8_1_store with the reductions above (same values; every lane of the 32-lane block must be active)
static __device__ __forceinline__ void q8_1_store_f(float v, block_q8_1 * __restrict__ row, int k) {
    const float amax = q4_max32(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    const int sum = q4_sum32(q);
    block_q8_1 * b = row + k / 32;
    b->qs[k % 32] = q;
    if (k % 32 == 0) b->ds = make_half2(d, d * sum);
}

// q8_1 of 8 consecutive values y = elements 8 g .. 8 g + 7 of row (g: the thread's group; the 4 lanes 4 b .. 4 b + 3 of a
// wave hold block b). q8_1_store's formula (d = amax / 127, q = round(y / d), ds = (d, d sum q)) with 2 + 2 lane
// shuffles a thread instead of 10 a value (q8_1_store's 5-step butterflies were 2 / 3 of k_q4_hcdown's time).
static __device__ __forceinline__ void q8_1_store8(const float (&y)[8], block_q8_1 * __restrict__ row, int g) {
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(y[k]));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
    const float d = amax / 127.0f;
    uint32_t pk[2] = {0u, 0u};
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int8_t q = amax == 0.0f ? 0 : roundf(y[k] / d);
        sum += q;
        pk[k / 4] |= (uint32_t) (uint8_t) q << (8 * (k % 4));
    }
    sum += __shfl_xor(sum, 1, 64);
    sum += __shfl_xor(sum, 2, 64);
    block_q8_1 * b = row + g / 4;
    uint32_t * qw = (uint32_t *) b->qs + (g % 4) * 2;
    qw[0] = pk[0]; qw[1] = pk[1];
    if (g % 4 == 0) b->ds = make_half2(d, d * sum);
}

// The wave's weight superblocks are loaded first (before the norm), so their latency hides behind it.
// C > 1 (decode_batch): block z runs columns z C .. z C + C - 1 (< nt) one after another on the same weight registers
// (grid z = ceil(nt / C)); each column's arithmetic is the C = 1 kernel's.
template <int m, int C = 1>
__global__ void __launch_bounds__(256) k_q4_hcdown(const uint8_t * __restrict__ Wd, size_t rg_bytes, const float * __restrict__ R,
        const float * __restrict__ bo, const float * __restrict__ inj, const float * __restrict__ w, float * __restrict__ part, int64_t ps,
        int NL, float * __restrict__ scb, float eps, int nt = 1) {
    __shared__ float sh[4];
    constexpr int NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m);   // superblocks of one stream; a wave's count (max)
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    uint32_t wv[NI][17];
    {
        const int s_ = blockIdx.y / m, p_ = blockIdx.y % m;
        const uint8_t * base = Wd + (size_t) blockIdx.x * rg_bytes;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p_ * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_load(base + (size_t) (s_ * NSB + js) * 17 * 256, lane, wv[i]);
        }
    }
    __shared__ block_q8_1 yq[Q4_E / 32];
    __shared__ float red[4][64];
    for (int ci = 0; ci < C; ++ci) {
    const int t = blockIdx.z * C + ci, s = blockIdx.y / m, p = blockIdx.y % m, tid = threadIdx.x;
    if (C > 1) { if (t >= nt) break; if (ci) __syncthreads(); }   // yq / red / sh: the previous column's readers are done
    const float * xr = R + ((int64_t) t * Q4_HC + s) * Q4_E, * wr = w + (int64_t) s * Q4_E;
    const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + s]))) : 0.0f;
    // thread tid: elements 8 tid .. 8 tid + 7 (x, bo and w all loaded before the reduction)
    static_assert(Q4_E == 8 * 256, "k_q4_hcdown: 8 values a thread");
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
    ss = block_sum<256>(ss, sh);
    const float sc = rsqrtf(ss / Q4_E + eps);
    if (blockIdx.x == 0 && p == 0 && tid == 0) scb[t * Q4_HC + s] = sc;
    {
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
        q8_1_store8(y, yq, tid);
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int js = p * 4 + wave + i * 4 * m;
        if (js < NSB) q8v4_dot(wv[i], (const int *) (yq + 2 * js), acc);
    }
    red[wave][lane] = acc;
    __syncthreads();
    if (wave == 0) {
        const float a = ((red[0][lane] + red[1][lane]) + red[2][lane]) + red[3][lane];
        const int row = blockIdx.x * 64 + lane;
        if (row < NL) part[blockIdx.y * ps + (int64_t) t * NL + row] = a;
    }
    }
}

// k_q4_hcup, grid (E / 64, nt), block 256 (wave s = stream s): lo = (the ks partials summed in order) / hc -> silu -> q8_1
// (k_hc_lo2's math, every block for itself; block 0 also writes the new inject to inj_new, a different buffer from
// inj_old); wave s: gate rows s E + c0 .. + 63 (up, K = rank); then R[t][s][c] += bo 2 sigmoid(inj_old) (the combine the
// down kernel left), xn = sc x w, and the block input x = (sum over s in order of xn sigmoid(gate)) / hc (k_hc_mix's
// math), fp32 and q8_1.
// All global loads (weights, the column's R / bo / w, the ks partials) are issued before the first sum.
// C > 1 (decode_batch): block y runs columns y C .. y C + C - 1 (< nt) on the same weight registers, as k_q4_hcdown
template <int ks, int C = 1>
__global__ void __launch_bounds__(256) k_q4_hcup(const uint8_t * __restrict__ Wu, size_t rg_bytes, const float * __restrict__ part,
        int64_t ps, int NL, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj_old, float * __restrict__ inj_new,
        const float * __restrict__ w, const float * __restrict__ scb, float * __restrict__ xo, block_q8_1 * __restrict__ qo, int nt = 1) {
    __shared__ block_q8_1 yl[Q4_RK / 32];
    __shared__ float gs[Q4_HC][64];
    const int tid = threadIdx.x;
    const int s = tid / 64, lane = tid % 64, c = blockIdx.x * 64 + lane;
    uint32_t wv[Q4_RK / 64][17];
    {
        const uint8_t * base = Wu + (size_t) (s * (Q4_E / 64) + blockIdx.x) * rg_bytes;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wv[j]);
    }
    for (int ci = 0; ci < C; ++ci) {
    const int t = blockIdx.y * C + ci;
    if (C > 1) { if (t >= nt) break; if (ci) __syncthreads(); }   // yl / gs: the previous column's readers are done
    float * xr = R + ((int64_t) t * Q4_HC + s) * Q4_E + c;
    float x = *xr;
    const float bov = bo ? bo[(int64_t) t * Q4_E + c] : 0.0f, wc = w[(int64_t) s * Q4_E + c];
    {
        const float * b = part + (int64_t) t * NL;
        float pv[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = b[q * ps + tid];
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float v = a * (1.0f / (float) Q4_HC);
        q8_1_store_f(v / (1.0f + expf(-v)), yl, tid);
        if (inj_new && blockIdx.x == 0 && tid < Q4_HC) {
            float ci = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) ci += b[q * ps + Q4_RK + tid];
            inj_new[t * Q4_HC + tid] = ci * (1.0f / (float) Q4_HC);
        }
    }
    __syncthreads();
    float g = 0.0f;
#pragma unroll
    for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wv[j], (const int *) (yl + 2 * j), g);
    if (bo) {
        const float wi = 2.0f * (1.0f / (1.0f + expf(-inj_old[t * Q4_HC + s])));
        x += bov * wi;
        *xr = x;
    }
    const float xn = scb[t * Q4_HC + s] * x * wc;
    gs[s][lane] = xn * (1.0f / (1.0f + expf(-g)));
    __syncthreads();
    if (s == 0) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[(int64_t) t * Q4_E + c] = a;
        q8_1_store_f(a, qo + (int64_t) t * (Q4_E / 32), c);
    }
    }
}

// ---------------------------------------------------------------- hc mixer in one launch (one column; G9_HC_F=0: two)
// k_q4_hcdown<m> then k_q4_hcup<4 m> in one grid of n_rg 4 m blocks (all resident: one 256-thread block a CU at most
// needs 60 CUs): block b runs hcdown's block (b % n_rg, b / n_rg), then a grid barrier (64-bit arrival counters, one a
// grid size, never reset: each launch waits for the next multiple of its grid; one shared counter hung: after a 48-block
// launch it was off a multiple of 60, so a 60-block launch waited for arrivals that never came), then blocks b < E / 64 run hcup's block b. hcup's weights
// are loaded before the hcdown part. Every value is computed with the two kernels' own operations in their order.
__device__ unsigned long long g9_hcf_arrive[65];   // indexed by gridDim.x (at most 60; a 64-block grid would need [64])
#ifndef G9_HCF_ROLL
#if defined(__gfx900__)
#define G9_HCF_ROLL 1   // gfx900: rolled dot loops (cold straight-line code is bound by instruction fetch there)
#else
#define G9_HCF_ROLL 0
#endif
#endif
// G9_HCF_XF (gfx900 default): the hc mixers load the column's activations (R, w, bo, inject) before their weights, and
// k_q4_hcf's up blocks load the up weights after they arrive at the grid barrier, not at the start. gfx900 has no
// back-off barrier: LLVM waits for every outstanding load before each s_barrier, so the norm's block sum waited for all
// 38-108 KB a block had in flight (the up weights too); now the up weights stream in while the block waits at the grid
// barrier. Same values, same operations, same order.
#ifndef G9_HCF_XF
#define G9_HCF_XF G9_HCF_ROLL
#endif

template <int m>
__global__ void __launch_bounds__(256) k_q4_hcf(const uint8_t * __restrict__ Wd, size_t rg_bytes, const uint8_t * __restrict__ Wu,
        size_t rgu_bytes, int n_rg, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        float * __restrict__ inj_new, const float * __restrict__ w, float * __restrict__ part, int64_t ps, int NL,
        float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo, unsigned long long * __restrict__ hts) {
    constexpr int ks = 4 * m;
    constexpr int NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m);
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const uint32_t cpf = g9_code_pf<10>(blockIdx.x * 256 + tid);
    // G9_HCF_TS (debug): per-block phase ticks, null: off
    unsigned long long tp_ = hts && tid == 0 ? wall_clock64() : 0;
#define HCF_TS(ph) if (hts && tid == 0) { const unsigned long long n_ = wall_clock64(); hts[blockIdx.x * 8 + (ph)] += n_ - tp_; tp_ = n_; }
    const int bx = blockIdx.x % n_rg, by = blockIdx.x / n_rg;
    const bool up = blockIdx.x < Q4_E / 64;
    uint32_t wu[Q4_RK / 64][17];
#if !G9_HCF_ROLL
    if (up) {
        const uint8_t * base = Wu + (size_t) (wave * (Q4_E / 64) + blockIdx.x) * rgu_bytes;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wu[j]);
    }
#endif
    // ---- k_q4_hcdown<m> block (bx, by), t = 0
    {
        __shared__ float sh[4];
        uint32_t wv[NI][17];
        const int s = by / m, p = by % m;
        const float * xr = R + (int64_t) s * Q4_E, * wr = w + (int64_t) s * Q4_E;
        const float4 * x4 = (const float4 *) xr + 2 * tid, * w4 = (const float4 *) wr + 2 * tid;
#if G9_HCF_XF
        const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
        float4 ba = make_float4(0.0f, 0.0f, 0.0f, 0.0f), bb = ba;
        float injs = 0.0f;
        if (bo) { const float4 * b4 = (const float4 *) bo + 2 * tid; ba = b4[0]; bb = b4[1]; injs = inj[s]; }
        __builtin_amdgcn_sched_barrier(0);
#endif
        {
            const uint8_t * base = Wd + (size_t) bx * rg_bytes;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
                const int js = p * 4 + wave + i * 4 * m;
#if G9_HCF_XF   // no branch around a load (a superblock past the end: the last one, not used below): where paths with
                // different load counts meet, LLVM waits for every load, and the norm waited for all the weights
                q8v4_load(base + (size_t) (s * NSB + (js < NSB ? js : NSB - 1)) * 17 * 256, lane, wv[i]);
#else
                if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]);
#endif
            }
        }
#if G9_HCF_ROLL && !G9_HCF_XF
        // gfx900: the down weights first (the first half needs them), the up weights stream in behind them
        if (up) {
            const uint8_t * base = Wu + (size_t) (wave * (Q4_E / 64) + blockIdx.x) * rgu_bytes;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wu[j]);
        }
#endif
        g9_code_pf_done(cpf);
        __shared__ block_q8_1 yq[Q4_E / 32];
        __shared__ float red[4][64];
#if G9_HCF_XF
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-injs))) : 0.0f;
#else
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[s]))) : 0.0f;
        const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
#endif
        float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        if (bo) {
#if !G9_HCF_XF
            const float4 * b4 = (const float4 *) bo + 2 * tid;
            const float4 ba = b4[0], bb = b4[1];
#endif
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
        }
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
        ss = g9_block_sum256(ss, sh);
        const float sc = rsqrtf(ss / Q4_E + eps);
        if (bx == 0 && p == 0 && tid == 0) scb[s] = sc;
        {
            float y[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
            q8_1_store8(y, yq, tid);
        }
        g9_lsync();
        HCF_TS(0)
        float acc = 0.0f;
#if G9_HCF_ROLL
        // gfx900: one copy of the dot code (instruction fetch), the next superblock's words moved into place; same order
#pragma unroll 1
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_dot(wv[0], (const int *) (yq + 2 * js), acc);
#pragma unroll
            for (int q = 0; q + 1 < NI; ++q)
#pragma unroll
                for (int x = 0; x < 17; ++x) wv[q][x] = wv[q + 1][x];
        }
#else
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_dot(wv[i], (const int *) (yq + 2 * js), acc);
        }
#endif
        red[wave][lane] = acc;
        g9_lsync();
        if (wave == 0) {
            const float a = ((red[0][lane] + red[1][lane]) + red[2][lane]) + red[3][lane];
            const int row = bx * 64 + lane;
            if (row < NL) part[by * ps + row] = a;
        }
    }
    HCF_TS(1)
    // ---- grid barrier
    __threadfence();
    __syncthreads();
#if G9_HCF_XF
    {
        unsigned long long target = 0;
        if (tid == 0) { const unsigned long long a = atomicAdd(&g9_hcf_arrive[gridDim.x], 1ull), G = gridDim.x; target = (a / G + 1) * G; }
        if (up) {   // arrived: the up weights load while the others finish their down part
            const uint8_t * base = Wu + (size_t) (wave * (Q4_E / 64) + blockIdx.x) * rgu_bytes;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wu[j]);
        }
        if (tid == 0)
            while (__hip_atomic_load(&g9_hcf_arrive[gridDim.x], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
    }
#else
    if (tid == 0) {
        const unsigned long long a = atomicAdd(&g9_hcf_arrive[gridDim.x], 1ull), G = gridDim.x, target = (a / G + 1) * G;
        while (__hip_atomic_load(&g9_hcf_arrive[gridDim.x], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
    }
#endif
    __syncthreads();
    HCF_TS(2)
    if (hts && tid == 0) hts[blockIdx.x * 8 + 7] += 1;
    if (!up) return;
    __builtin_amdgcn_buffer_wbinvl1();   // the partials and scb were written by other CUs
    // ---- k_q4_hcup<ks> block blockIdx.x, t = 0
    {
        __shared__ block_q8_1 yl[Q4_RK / 32];
        __shared__ float gs[Q4_HC][64];
        const int s = wave, c = blockIdx.x * 64 + lane;
        float * xr = R + (int64_t) s * Q4_E + c;
        float x = *xr;
        const float bov = bo ? bo[c] : 0.0f, wc = w[(int64_t) s * Q4_E + c];
        {
            const float * b = part;
            float pv[ks];
#pragma unroll
            for (int q = 0; q < ks; ++q) pv[q] = __hip_atomic_load(b + q * ps + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) a += pv[q];
            const float v = a * (1.0f / (float) Q4_HC);
            q8_1_store_f(v / (1.0f + expf(-v)), yl, tid);
            if (inj_new && blockIdx.x == 0 && tid < Q4_HC) {
                float ci = 0.0f;
#pragma unroll
                for (int q = 0; q < ks; ++q) ci += __hip_atomic_load(b + q * ps + Q4_RK + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                inj_new[tid] = ci * (1.0f / (float) Q4_HC);
            }
        }
        g9_lsync();
        HCF_TS(3)
        float g = 0.0f;
#if G9_HCF_ROLL
#pragma unroll 1
        for (int j = 0; j < Q4_RK / 64; ++j) {
            q8v4_dot(wu[0], (const int *) (yl + 2 * j), g);
#pragma unroll
            for (int q = 0; q + 1 < Q4_RK / 64; ++q)
#pragma unroll
                for (int x = 0; x < 17; ++x) wu[q][x] = wu[q + 1][x];
        }
#else
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wu[j], (const int *) (yl + 2 * j), g);
#endif
        if (bo) {
            const float wi = 2.0f * (1.0f / (1.0f + expf(-inj[s])));
            x += bov * wi;
            *xr = x;
        }
        const float xn = __hip_atomic_load(scb + s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) * x * wc;
        gs[s][lane] = xn * (1.0f / (1.0f + expf(-g)));
        g9_lsync();
        if (s == 0) {
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_HC; ++k) a += gs[k][lane];
            a *= 1.0f / (float) Q4_HC;
            xo[c] = a;
            q8_1_store_f(a, qo, c);
        }
        HCF_TS(4)
    }
#undef HCF_TS
}

// ---------------------------------------------------------------- hc mixer, C columns side by side (q4-200)
// k_q4_hcdown with C columns a block, 256 threads each (column group cg = threadIdx.x / 256): group 0 loads the weight
// superblocks (as k_q4_hcdown's waves) and runs the dots for all C columns from their q8_1 rows in LDS; every group runs
// its own column's norm + q8_1 (k_q4_hcdown's per-thread code; block_sum<256>'s order on the group's 4 wave sums).
// Grid (down row groups, 4 m, ceil(nt / C)), block 256 C.
template <int m, int C>
__global__ void __launch_bounds__(256 * C) k_q4_hcdown_p(const uint8_t * __restrict__ Wd, size_t rg_bytes, const float * __restrict__ R,
        const float * __restrict__ bo, const float * __restrict__ inj, const float * __restrict__ w, float * __restrict__ part, int64_t ps,
        int NL, float * __restrict__ scb, float eps, int nt) {
    constexpr int NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m);
    __shared__ float sh[C][4];
    __shared__ block_q8_1 yq[C][Q4_E / 32];
    __shared__ float red[C][4][64];
    const int cg = threadIdx.x / 256, tid = threadIdx.x % 256, wave = tid / 64, lane = tid % 64;
    const int s = blockIdx.y / m, p = blockIdx.y % m, t = blockIdx.z * C + cg;
    const bool live = t < nt;
    uint32_t wv[NI][17];
    if (cg == 0) {
        const uint8_t * base = Wd + (size_t) blockIdx.x * rg_bytes;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]);
        }
    }
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, wv8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (live) {
        const float * xr = R + ((int64_t) t * Q4_HC + s) * Q4_E, * wr = w + (int64_t) s * Q4_E;
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + s]))) : 0.0f;
        const float4 * x4 = (const float4 *) xr + 2 * tid, * w4 = (const float4 *) wr + 2 * tid;
        const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
        v[0] = xa.x; v[1] = xa.y; v[2] = xa.z; v[3] = xa.w; v[4] = xb.x; v[5] = xb.y; v[6] = xb.z; v[7] = xb.w;
        wv8[0] = wa.x; wv8[1] = wa.y; wv8[2] = wa.z; wv8[3] = wa.w; wv8[4] = wb.x; wv8[5] = wb.y; wv8[6] = wb.z; wv8[7] = wb.w;
        if (bo) {
            const float4 * b4 = (const float4 *) (bo + (int64_t) t * Q4_E) + 2 * tid;
            const float4 ba = b4[0], bb = b4[1];
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 64);
    if (lane == 0) sh[cg][wave] = ss;
    __syncthreads();
    ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss += sh[cg][i];
    const float sc = rsqrtf(ss / Q4_E + eps);
    if (live) {
        if (blockIdx.x == 0 && p == 0 && tid == 0) scb[t * Q4_HC + s] = sc;
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
        q8_1_store8(y, yq[cg], tid);
    }
    __syncthreads();
    if (cg == 0) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            if (blockIdx.z * C + c >= nt) break;
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
                const int js = p * 4 + wave + i * 4 * m;
                if (js < NSB) q8v4_dot(wv[i], (const int *) (yq[c] + 2 * js), acc);
            }
            red[c][wave][lane] = acc;
        }
    }
    __syncthreads();
    if (live && wave == 0) {
        const float a = ((red[cg][0][lane] + red[cg][1][lane]) + red[cg][2][lane]) + red[cg][3][lane];
        const int row = blockIdx.x * 64 + lane;
        if (row < NL) part[blockIdx.y * ps + (int64_t) t * NL + row] = a;
    }
}

// k_q4_hcup with C columns a block, 256 threads each: group 0 holds the up weights and runs the C gate dots; each group
// runs its column's prologue (partials -> silu -> q8_1) and epilogue (combine, norm scale, gated mix) as k_q4_hcup.
// Grid (E / 64, ceil(nt / C)), block 256 C.
template <int ks, int C>
__global__ void __launch_bounds__(256 * C) k_q4_hcup_p(const uint8_t * __restrict__ Wu, size_t rg_bytes, const float * __restrict__ part,
        int64_t ps, int NL, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj_old, float * __restrict__ inj_new,
        const float * __restrict__ w, const float * __restrict__ scb, float * __restrict__ xo, block_q8_1 * __restrict__ qo, int nt) {
    __shared__ block_q8_1 yl[C][Q4_RK / 32];
    __shared__ float gsh[C][Q4_HC][64], gs[C][Q4_HC][64];
    const int cg = threadIdx.x / 256, tid = threadIdx.x % 256;
    const int s = tid / 64, lane = tid % 64, c = blockIdx.x * 64 + lane, t = blockIdx.y * C + cg;
    const bool live = t < nt;
    uint32_t wv[Q4_RK / 64][17];
    if (cg == 0) {
        const uint8_t * base = Wu + (size_t) (s * (Q4_E / 64) + blockIdx.x) * rg_bytes;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wv[j]);
    }
    float x = 0.0f, bov = 0.0f, wc = 0.0f;
    if (live) {
        x = R[((int64_t) t * Q4_HC + s) * Q4_E + c];
        bov = bo ? bo[(int64_t) t * Q4_E + c] : 0.0f; wc = w[(int64_t) s * Q4_E + c];
        const float * b = part + (int64_t) t * NL;
        float pv[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = b[q * ps + tid];
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float v = a * (1.0f / (float) Q4_HC);
        q8_1_store_f(v / (1.0f + expf(-v)), yl[cg], tid);
        if (inj_new && blockIdx.x == 0 && tid < Q4_HC) {
            float ci = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) ci += b[q * ps + Q4_RK + tid];
            inj_new[t * Q4_HC + tid] = ci * (1.0f / (float) Q4_HC);
        }
    }
    __syncthreads();
    if (cg == 0) {
#pragma unroll
        for (int cc = 0; cc < C; ++cc) {
            if (blockIdx.y * C + cc >= nt) break;
            float g = 0.0f;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wv[j], (const int *) (yl[cc] + 2 * j), g);
            gsh[cc][s][lane] = g;
        }
    }
    __syncthreads();
    if (live) {
        const float g = gsh[cg][s][lane];
        if (bo) {
            const float wi = 2.0f * (1.0f / (1.0f + expf(-inj_old[t * Q4_HC + s])));
            x += bov * wi;
            R[((int64_t) t * Q4_HC + s) * Q4_E + c] = x;
        }
        const float xn = scb[t * Q4_HC + s] * x * wc;
        gs[cg][s][lane] = xn * (1.0f / (1.0f + expf(-g)));
    }
    __syncthreads();
    if (live && s == 0) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[cg][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[(int64_t) t * Q4_E + c] = a;
        q8_1_store_f(a, qo + (int64_t) t * (Q4_E / 32), c);
    }
}

// ---------------------------------------------------------------- MoE in 2 launches for the experts + shared expert
// (was ids2 / swiglu / ids / pair / swiglu / down / moe_out: 7). K-quant experts in the v4 layout (Q4_K / Q5_K gate and up,
// Q5_K / Q6_K down), Q8_0 v4 shared expert. Activations: q8_1 blocks in LDS as 9 ints (ds, 32 qs) plus their integer sums
// (whole block and the two 16-halves) for the min / offset terms.

// one K-quant superblock (256 G values from byte BO of the registers) . its q8_1 blocks yb (9 ints each), ysum / ys16
template <ggml_type T> struct Q4K;
template <> struct Q4K<GGML_TYPE_Q4_K> { static constexpr int W = 36, G = 1; };
template <> struct Q4K<GGML_TYPE_Q5_K> { static constexpr int W = 44, G = 1; };
template <> struct Q4K<GGML_TYPE_Q6_K> { static constexpr int W = 105, G = 2; };
template <> struct Q4K<GGML_TYPE_Q8_0> { static constexpr int W = 17, G = 1; };   // only so unused branches compile

// Q4_K / Q5_K (ggml dequant: d sc q - dmin m; q5 = low nibble | qh bit ib << 4): d sum_ib d8 sc dot - dmin sum_ib d8 m ysum
template <ggml_type T, int W, int BO>
static __device__ __forceinline__ float q4k_blk(const uint32_t (&w)[W], const int * __restrict__ yb, const int * __restrict__ ysum) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int QS = BO + (q5 ? 48 : 16), SC = BO + 4;
    const float d = q8_h2f(q4rd16(w, BO)), dmin = q8_h2f(q4rd16(w, BO + 2));
    float sd = 0.0f, sm = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int j = ib / 2, sub = ib % 2;
        int sc, m;
        if (ib < 4) { sc = q4rd8(w, SC + ib) & 63; m = q4rd8(w, SC + ib + 4) & 63; }
        else {
            sc = (q4rd8(w, SC + ib + 4) & 0xF) | ((q4rd8(w, SC + ib - 4) >> 6) << 4);
            m = (q4rd8(w, SC + ib + 4) >> 4) | ((q4rd8(w, SC + ib) >> 6) << 4);
        }
        int dot = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t q = (q4rd32(w, QS + 32 * j + 4 * k) >> (4 * sub)) & 0x0F0F0F0Fu;
            if constexpr (q5) q |= ((q4rd32(w, BO + 16 + 4 * k) >> ib) & 0x01010101u) << 4;
            dot = g9_sdot4((int) q, yb[ib * 9 + 1 + k], dot, false);
        }
        const float d8 = q8_h2f((uint32_t) yb[ib * 9] & 0xFFFFu);
        sd += d8 * (float) (dot * sc);
        sm += d8 * (float) (ysum[ib] * m);
    }
    return d * sd - dmin * sm;
}

// Q6_K (ql @0, qh @128, int8 scales @192, d @208; value d sc (q - 32)): d sum d8 sc (dot(q, y) - 32 ysum16), per 16 values
template <int W, int BO>
static __device__ __forceinline__ float q6k_blk(const uint32_t (&w)[W], const int * __restrict__ yb, const int * __restrict__ ys16) {
    const float d = q8_h2f(q4rd16(w, BO + 208));
    float sf = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int n = ib / 4, g = ib % 4;
        const int QL = BO + 64 * n + (g & 1) * 32, QH = BO + 128 + 32 * n;
        const float d8 = q8_h2f((uint32_t) yb[ib * 9] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int dot = 0;
#pragma unroll
            for (int k = 4 * h; k < 4 * h + 4; ++k) {
                const uint32_t q = ((q4rd32(w, QL + 4 * k) >> ((g >> 1) * 4)) & 0x0F0F0F0Fu) | (((q4rd32(w, QH + 4 * k) >> (2 * g)) & 0x03030303u) << 4);
                dot = g9_sdot4((int) q, yb[ib * 9 + 1 + k], dot, false);
            }
            const int sc = (int) (int8_t) q4rd8(w, BO + 192 + 8 * n + 2 * g + h);
            sf += d8 * (float) ((dot - 32 * ys16[2 * ib + h]) * sc);
        }
    }
    return d * sf;
}

// one v4 superblock (256 G values) of type T . y (8 G q8_1 blocks from yb), accumulated into acc
template <ggml_type T>
static __device__ __forceinline__ void kq_sb(const uint8_t * __restrict__ sb, int lane, const int * __restrict__ yb, const int * __restrict__ ysum,
                                             const int * __restrict__ ys16, float & acc) {
    constexpr int W = Q4K<T>::W;
    uint32_t w[W];
    v4_words<W>(sb, lane, w);
    if constexpr (T == GGML_TYPE_Q6_K) {
        acc += q6k_blk<W, 0>(w, yb, ys16);
        acc += q6k_blk<W, 210>(w, yb + 8 * 9, ys16 + 16);
    } else acc += q4k_blk<T, W, 0>(w, yb, ysum);
}

// nb q8_1 blocks from global (9 ints each) into LDS, then their sums; all threads of the block call it
static __device__ __forceinline__ void q4_yload(const block_q8_1 * __restrict__ src, int nb, int * yi, int * ysum, int * ys16) {
    const int * s = (const int *) src;
    for (int i = threadIdx.x; i < nb * 9; i += blockDim.x) yi[i] = s[i];
    __syncthreads();
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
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

// gate + up + SwiGLU -> q8_1, experts and the shared expert in one launch. Grid (F / 64, nz + nt), block 512 (8 waves).
// Row z < nz: expert ids[z] of token z / K (TG: the gate / up type, K-quant), else the shared expert (Q8_0) of token
// z - nz. h = silu(g) u (k_swiglu_q8's formula) -> hq row z (F / 32 blocks) or shq row t.
// TS: the shared expert's type, Q8_0 (v4 Q8_0, 4 superblocks a wave) or a K-quant (blk.40's Q5_K: one a wave).
template <ggml_type TG, ggml_type TS>
__global__ void __launch_bounds__(512) k_q4_gu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ ids, int nz, int K, const block_q8_1 * __restrict__ y, const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su,
        size_t srg_bytes, int F, block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq,
        const uint8_t * const * __restrict__ Wg_p = nullptr, const uint8_t * const * __restrict__ Wu_p = nullptr) {
    __shared__ int yi[Q4_E / 32 * 9], ysum[Q4_E / 32], ys16[Q4_E / 16];
    __shared__ float rg[8][64], ru[8][64];
    const int z = blockIdx.y, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const bool shx = z >= nz;
    const int t = shx ? z - nz : z / K;
    q4_yload(y + (int64_t) t * (Q4_E / 32), Q4_E / 32, yi, ysum, ys16);
    float ag = 0.0f, au = 0.0f;
    if (!shx) {
        const int eid = ids[z];
        const size_t roff = (size_t) blockIdx.x * rg_bytes;
        const uint8_t * pg = (Wg_p ? Wg_p[eid] : Wg + (size_t) eid * mat_bytes) + roff;
        const uint8_t * pu = (Wu_p ? Wu_p[eid] : Wu + (size_t) eid * mat_bytes) + roff;
        if constexpr (TG == GGML_TYPE_Q8_0) {   // Q8_0 experts (an MTP head file): v4 Q8_0, as the shared expert
            for (int sb = wave; sb < Q4_E / 64; sb += 8) {
                uint32_t wv[17];
                q8v4_load(pg + (size_t) sb * 17 * 256, lane, wv);
                q8v4_dot(wv, yi + sb * 2 * 9, ag);
                q8v4_load(pu + (size_t) sb * 17 * 256, lane, wv);
                q8v4_dot(wv, yi + sb * 2 * 9, au);
            }
        } else {
        constexpr int G = Q4K<TG>::G, W = Q4K<TG>::W, NSB = Q4_E / (256 * G);
        for (int sb = wave; sb < NSB; sb += 8) {
            kq_sb<TG>(pg + (size_t) sb * W * 256, lane, yi + sb * 8 * G * 9, ysum + sb * 8 * G, ys16 + sb * 16 * G, ag);
            kq_sb<TG>(pu + (size_t) sb * W * 256, lane, yi + sb * 8 * G * 9, ysum + sb * 8 * G, ys16 + sb * 16 * G, au);
        }
        }
    } else if constexpr (TS != GGML_TYPE_Q8_0) {
        constexpr int G = Q4K<TS>::G, W = Q4K<TS>::W, NSB = Q4_E / (256 * G);
        const size_t off = (size_t) blockIdx.x * srg_bytes;
        for (int sb = wave; sb < NSB; sb += 8) {
            kq_sb<TS>(Sg + off + (size_t) sb * W * 256, lane, yi + sb * 8 * G * 9, ysum + sb * 8 * G, ys16 + sb * 16 * G, ag);
            kq_sb<TS>(Su + off + (size_t) sb * W * 256, lane, yi + sb * 8 * G * 9, ysum + sb * 8 * G, ys16 + sb * 16 * G, au);
        }
    } else {
        const size_t off = (size_t) blockIdx.x * srg_bytes;
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            uint32_t wv[17];
            q8v4_load(Sg + off + (size_t) sb * 17 * 256, lane, wv);
            q8v4_dot(wv, yi + sb * 2 * 9, ag);
            q8v4_load(Su + off + (size_t) sb * 17 * 256, lane, wv);
            q8v4_dot(wv, yi + sb * 2 * 9, au);
        }
    }
    rg[wave][lane] = ag; ru[wave][lane] = au;
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
        q8_1_store_f((g / (1.0f + expf(-g))) * u, shx ? shq + (int64_t) t * (F / 32) : hq + (int64_t) z * (F / 32), blockIdx.x * 64 + lane);
    }
}

// down of the K experts and the shared expert + the weighted sum (k_moe_out's math). Grid (E / 64, nt), block 64 (K + 1):
// wave k < K expert ids[t K + k] (TD: Q5_K / Q6_K), wave K the shared expert (Q8_0); out[t] = sum_k w dn_k + sh sg[t].
template <ggml_type TD, ggml_type TS>
__global__ void __launch_bounds__(576) k_q4_down(const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids,
        const float * __restrict__ wts, const float * __restrict__ sg, int K, int F, const block_q8_1 * __restrict__ hq, const uint8_t * __restrict__ Sd,
        size_t srg_bytes, const block_q8_1 * __restrict__ shq, float * __restrict__ out,
        const uint8_t * const * __restrict__ Wd_p = nullptr, uint32_t * __restrict__ exp_hits = nullptr) {
    constexpr int NB = 512 / 32;   // q8_1 blocks of one F = 512 row
    __shared__ int yi[9 * NB * 9], ysum[9 * NB], ys16[9 * NB * 2];
    __shared__ float dn[9][64];
    const int t = blockIdx.y, tid = threadIdx.x, k = tid / 64, lane = tid % 64;
    {   // the K expert rows of token t are consecutive in hq; the shared row after them in LDS
        const int * s0 = (const int *) (hq + (int64_t) t * K * NB), * s1 = (const int *) (shq + (int64_t) t * NB);
        for (int i = tid; i < (K + 1) * NB * 9; i += blockDim.x) yi[i] = i < K * NB * 9 ? s0[i] : s1[i - K * NB * 9];
        __syncthreads();
        for (int b = tid; b < (K + 1) * NB; b += blockDim.x) {
            int lo = 0, hi = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                lo = g9_sdot4(0x01010101, yi[b * 9 + 1 + q], lo, false);
                hi = g9_sdot4(0x01010101, yi[b * 9 + 5 + q], hi, false);
            }
            ysum[b] = lo + hi; ys16[2 * b] = lo; ys16[2 * b + 1] = hi;
        }
        __syncthreads();
    }
    float a = 0.0f;
    const int * yb = yi + k * NB * 9;
    if (k < K) {
        const int eid = ids[t * K + k];
        if (exp_hits && blockIdx.x == 0 && lane == 0) atomicAdd(exp_hits + eid, 1u);
        const uint8_t * base = (Wd_p ? Wd_p[eid] : Wd + (size_t) eid * mat_bytes) + (size_t) blockIdx.x * rg_bytes;
        if constexpr (TD == GGML_TYPE_Q8_0) {   // Q8_0 experts: v4 Q8_0, as the shared expert
#pragma unroll
            for (int sb = 0; sb < 512 / 64; ++sb) {
                uint32_t wv[17];
                q8v4_load(base + (size_t) sb * 17 * 256, lane, wv);
                q8v4_dot(wv, yb + sb * 2 * 9, a);
            }
        } else {
        constexpr int G = Q4K<TD>::G, W = Q4K<TD>::W, NSB = 512 / (256 * G);
#pragma unroll
        for (int sb = 0; sb < NSB; ++sb)
            kq_sb<TD>(base + (size_t) sb * W * 256, lane, yb + sb * 8 * G * 9, ysum + k * NB + sb * 8 * G, ys16 + 2 * k * NB + sb * 16 * G, a);
        }
    } else if constexpr (TS != GGML_TYPE_Q8_0) {
        constexpr int G = Q4K<TS>::G, W = Q4K<TS>::W, NSB = 512 / (256 * G);
        const uint8_t * base = Sd + (size_t) blockIdx.x * srg_bytes;
#pragma unroll
        for (int sb = 0; sb < NSB; ++sb)
            kq_sb<TS>(base + (size_t) sb * W * 256, lane, yb + sb * 8 * G * 9, ysum + k * NB + sb * 8 * G, ys16 + 2 * k * NB + sb * 16 * G, a);
    } else {
        const uint8_t * base = Sd + (size_t) blockIdx.x * srg_bytes;
#pragma unroll
        for (int sb = 0; sb < 512 / 64; ++sb) {
            uint32_t wv[17];
            q8v4_load(base + (size_t) sb * 17 * 256, lane, wv);
            q8v4_dot(wv, yb + sb * 2 * 9, a);
        }
    }
    dn[k][lane] = a;
    __syncthreads();
    if (k == 0) {
        float s = 0.0f;
        for (int j = 0; j < K; ++j) s += wts[t * K + j] * dn[j][lane];
        const int c = blockIdx.x * 64 + lane;
        out[(int64_t) t * Q4_E + c] = s + dn[K][lane] * sg[t];
    }
}

// ---------------------------------------------------------------- router + route in one launch
// k_router_f32's blocks (4 rows a block, a wave a row, same sums), then the last block of token t to finish (a counter
// per token, reset by that block) runs k_moe_route2's selection on the logits (read at agent scope: other CUs wrote them).
__device__ unsigned int q4_route_cnt[128];   // two banks (cb 0 / 64): a reader instance launches beside the decoding one

// rows: a wave a row, E = Q4_E, all 8 float4 loads of the row and of x issued before the sums (the loop with a runtime
// bound waited one memory round trip an iteration); row N (when ws) is the shared-expert gate: sg[t] = sigmoid(ws . x).
// Grid ((N + (ws ? 1 : 0) + 3) / 4, nt).
__global__ void __launch_bounds__(256) k_q4_router(const float * __restrict__ W, const float * __restrict__ x, int N, float * lg, int K,
        float scale, const float * __restrict__ ws, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg, int cb) {
    const int t = blockIdx.y;
    {
        const int n = blockIdx.x * 4 + threadIdx.x / 64, l = threadIdx.x % 64;
        const float * wr = n < N ? W + (int64_t) n * Q4_E : (n == N ? ws : nullptr);
        if (wr) {
            const float4 * w4 = (const float4 *) wr, * x4 = (const float4 *) (x + (int64_t) t * Q4_E);
            float4 a4[Q4_E / 256], b4[Q4_E / 256];
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) { a4[k] = w4[k * 64 + l]; b4[k] = x4[k * 64 + l]; }
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
            if (l == 0) {
                if (n < N) lg[(int64_t) t * N + n] = a;
                else sg[t] = 1.0f / (1.0f + expf(-a));
            }
        }
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&q4_route_cnt[cb + t], 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) q4_route_cnt[cb + t] = 0;
    // k_moe_route2's body (n = N experts, block 256)
    __shared__ float sh[4];
    const int e = threadIdx.x;
    const float * lgt = lg + (int64_t) t * N;
    ids += t * K; wts += t * K;
    const float l = e < N ? __hip_atomic_load(lgt + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
    const float mx = block_max<256>(l, sh);
    const float ex = e < N ? expf(l - mx) : 0.0f;
    const float p = ex * (1.0f / block_sum<256>(ex, sh));
    // top-K in wave 0 alone (no block barriers): lane l holds experts l, l + 64, l + 128, l + 192; the same pick as
    // k_moe_route2 (largest p, the lower index on ties), the weights normalised by their sum in pick order. Each pick:
    // the wave max of the lanes' bests (DPP within rows of 16, then the 4 rows by readlane; no ds_bpermute chain),
    // then the lowest index holding it (ballot over j = 0..3, the lowest lane). kernel-lab q4router RANK=2: 23.8 -> 18.9
    // us a column (cold L2), outputs bit-identical.
    __shared__ float pv[256];
    pv[e] = e < N ? p : -INFINITY;
    __syncthreads();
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
            m = fmaxf(m, __int_as_float(q4_dppi<0xB1>(__float_as_int(m))));    // quad_perm xor 1
            m = fmaxf(m, __int_as_float(q4_dppi<0x4E>(__float_as_int(m))));    // quad_perm xor 2
            m = fmaxf(m, __int_as_float(q4_dppi<0x141>(__float_as_int(m))));   // row_half_mirror
            m = fmaxf(m, __int_as_float(q4_dppi<0x140>(__float_as_int(m))));   // row_mirror: every lane has its row max
            const int mi = __float_as_int(m);
            const float mx = fmaxf(fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 0)), __int_as_float(__builtin_amdgcn_readlane(mi, 16))),
                                   fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 32)), __int_as_float(__builtin_amdgcn_readlane(mi, 48))));
            int bi = 0x7fffffff;
            if (mx != -INFINITY) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned long long msk = __ballot(bv == mx && bj == j);
                    if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (e == ln) kv[j] = -INFINITY; break; }
                }
            }
            if (e == k) { myid = bi; myw = mx; }
            s += mx;
        }
        if (e < K) { ids[e] = myid; wts[e] = myw / fmaxf(s, 6.103515625e-5f) * scale; }
    }
}
