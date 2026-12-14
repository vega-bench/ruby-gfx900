// mv_wide.inc (included by mv.hip): 5 to 8 columns of a dense matrix in one launch, the weights read and decoded once.
// Without it mv_q8 runs 4 + 1 .. 4 columns (ROW), or 8 / 4 + n with a decode a column (v4): a second pass over the weights.
// A draft check of 5 to 8 tokens (copied text) is where it counts. Per column the sums and their order are the
// one-column kernel's, so the output is the same bit for bit. G9_MV_WIDE=0: off.
static bool g_wide = !getenv("G9_MV_WIDE") || atoi(getenv("G9_MV_WIDE")) != 0;
static bool g_q4kn = !getenv("G9_MV_Q4KN") || atoi(getenv("G9_MV_Q4KN")) != 0;   // two-column Q4_K launches, below
void mv_set_wide(bool on) { g_wide = g_q4kn = on; }

// v4 Q4_K, NT columns: vec_dot_q4_K_q8_1's arithmetic and order a column, each nibble word and scale decoded once. The
// plain kernel (k_mv_q8) decodes a column at a time and spills from 3 columns on, so mv_q8 runs it 2 + 2 + ..
template <int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FASTN_WPE))) k_mv_q4kn(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y,
        int64_t ystride, float * __restrict__ out, int64_t ostride, int N, int nsb, size_t rg_bytes, int64_t pstride) {
    constexpr int W = sizeof(block_q4_K) / 4;
    extern __shared__ float red[];
    const int S = blockDim.x / 64, wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) y;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb; j += SG) {
        uint32_t w[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, w);
        const half2 dm = *(const half2 *) w;
        const float2 dmf = __half22float2(dm);
        const uint32_t s01 = w[1], s23 = w[2], s45 = w[3];   // scales[0..5], 16 bits each
        const uint32_t sc16[6] = {s01 & 0xFFFFu, s01 >> 16, s23 & 0xFFFFu, s23 >> 16, s45 & 0xFFFFu, s45 >> 16};
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {   // sub-blocks 2p, 2p + 1
            const int jm = p & 1;
            const uint32_t a0 = sc16[jm], a2 = sc16[jm + 2], a4 = sc16[jm + 4];
            const uint32_t x0 = p < 2 ? a0 & 0x3f3f : (a4 & 0x0f0f) | ((a0 & 0xc0c0) >> 2), x1 = p < 2 ? a2 & 0x3f3f : ((a4 >> 4) & 0x0f0f) | ((a2 & 0xc0c0) >> 2);
            const int sc[2] = {(int) (x0 & 255u), (int) (x0 >> 8)}, m[2] = {(int) (x1 & 255u), (int) (x1 >> 8)};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v0 = w[4 + 8 * p + k], v1 = w[4 + 8 * p + k + 4];
                const int g[4] = {(int) (v0 & 0x0F0F0F0Fu), (int) (v1 & 0x0F0F0F0Fu), (int) ((v0 >> 4) & 0x0F0F0F0Fu), (int) ((v1 >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const CAS int * yq = y0 + (t * ystride + (int64_t) j * 8 + 2 * p) * 9;
                    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int u0 = YQ(i, k), u1 = YQ(i, k + 4);
                        const int dot1 = g9_sdot4(g[2 * i + 1], u1, g9_sdot4(g[2 * i], u0, 0, false), false);
                        const int dot2 = g9_sdot4(0x01010101, u1, g9_sdot4(0x01010101, u0, 0, false), false);
                        sumf_d += YD(i) * (dot1 * sc[i]);
                        sumf_m += YD(i) * (dot2 * m[i]);
                    }
                    s[t] += dmf.x * sumf_d - dmf.y * sumf_m;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += s[t];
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
static bool mv_q4kn(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    const V4Layout & L = W.L;
    if (!g_q4kn || g_generic || L.row || L.type != GGML_TYPE_Q4_K || L.rem || L.n_mat != 1) return false;
    const int S = waves_for(L);
    if (nt < 2) return false;
    for (; nt > 1; nt -= 2, y += 2 * ys, out += 2 * os)   // two columns a launch: wider ones spill and measured slower
        k_mv_q4kn<2><<<dim3((unsigned) L.n_rg, ks), 64 * S, 2 * S * 64 * sizeof(float), s>>>(W.mat(m), y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes, ps);
    if (nt) dispatch_q8<1>(W, m, y, ys, out, os, ks, ps, s);
    return true;
}

template <ggml_type T, int NT>
static void wide_v4(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps) {
    const V4Layout & L = W.L;
    const int S = waves_for(L);
    k_mv_fastn<T, NT, 2><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(W.mat(m), y, ys, out, os, (int) L.N, (int) L.nsb_full,
        L.rem, L.W_tail, L.rg_bytes, ps);
}

// the types and widths where one launch measured faster than the split (g9-vbench --mv on the two 27B files)
template <int NT>
static bool mv_wide8(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps) {
    const V4Layout & L = W.L;
    if (!g_wide || g_generic) return false;
    if (L.row) {
        if ((L.K / 32 + 255) / 256 != 1) return false;   // one chunk a lane: NT columns of activations in registers
#define C(T) case T: return row_launch<T, NT>(W.mat(m), y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s);
        if constexpr (NT == 5 || NT == 8) switch (r4_ptype(L)) {
            C(G9_R4X) C(G9_R4S) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_IQ2_XXS)
            default: break;
        }
        if constexpr (NT == 5 || NT == 6) switch (r4_ptype(L)) {
            C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K)
            default: break;
        }
        if constexpr (NT == 5) switch (r4_ptype(L)) {
            C(GGML_TYPE_Q3_K) C(GGML_TYPE_IQ1_S) C(GGML_TYPE_Q2_K)
            default: break;
        }
#undef C
        return false;
    }
#define C(T) case T: wide_v4<T, NT>(W, m, y, ys, out, os, s, ks, ps); return true;
    switch (L.type) {
        C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ2_XXS)
        default: break;
    }
    if constexpr (NT == 5) switch (L.type) {
        C(GGML_TYPE_IQ4_XS)
        default: break;
    }
#undef C
    return false;
}
// the widest v4 launch of a type that still fits its registers: 8 columns of the 2-bit types measured 4 times a 4-column one
static int mv_v4_max(ggml_type t, int c) {
    if (!g_wide || g_generic) return c;
    if (t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ2_XS) return std::min(c, 4);
    if (t == GGML_TYPE_IQ1_M && c >= 4) return 2;
    return c;
}

static bool mv_wide_n(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    switch (nt) {
        case 5: return mv_wide8<5>(W, m, y, ys, out, os, s, ks, ps);
        case 6: return mv_wide8<6>(W, m, y, ys, out, os, s, ks, ps);
        case 7: return mv_wide8<7>(W, m, y, ys, out, os, s, ks, ps);
        case 8: return mv_wide8<8>(W, m, y, ys, out, os, s, ks, ps);
        default: return false;
    }
}
