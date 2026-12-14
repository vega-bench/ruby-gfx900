// The hc mixer for NT = 2 .. 16 columns in one launch, every weight read once for all columns (G9_HC_FN=0: k_hc_norm_b + k_hc_down_b +
// k_hc_up_h). Each number is k_q4_hcdown<3> + k_q4_hcup<12>'s, in their order. Design after quartz's 8-row mix kernels (hc_di / hc_upq,
// https://github.com/iacopPBK/gfx906-quartz, MIT). Not while another stream uses the card: the barriers need all 60 blocks resident.
__device__ unsigned long long g9_hcfn_arrive;
static __device__ __forceinline__ void hcfn_bar() {   // every block of this launch; gridDim.x fixed at 60
    __threadfence(); __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned long long a = atomicAdd(&g9_hcfn_arrive, 1ull), G = gridDim.x, target = (a / G + 1) * G;
        while (__hip_atomic_load(&g9_hcfn_arrive, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}
// hcfn_bar in two halves: arrive (returns tid 0's target), then wait; loads issued between the two overlap the wait
// (gfx900 has no back-off barrier: every s_barrier waits for all outstanding loads, so loads before the arrival delay it)
static __device__ __forceinline__ unsigned long long hcfn_arrive() {
    __threadfence(); __syncthreads();
    unsigned long long target = 0;
    if (threadIdx.x == 0) { const unsigned long long a = atomicAdd(&g9_hcfn_arrive, 1ull), G = gridDim.x; target = (a / G + 1) * G; }
    return target;
}
static __device__ __forceinline__ void hcfn_wait(unsigned long long target) {
    if (threadIdx.x == 0)
        while (__hip_atomic_load(&g9_hcfn_arrive, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}
// G9_HC_CS (row split, qwen4_host.inc): the columns cut between the cards. This card mixes its NT columns (the pointers
// below start at its first), the other card the np columns from p0; the blocks after the norm blocks apply the other
// card's columns' inject to R (bo w, as a norm block does), and each up block swaps its xo values with the other card's
// block of the same index through the row split's buffers (block 0 the new injects too). Every number is one card's.
struct HcCs {
    int on, np, p0, seq;
    float * R; const float * bo, * inj;              // column 0 of all columns
    float * xo; block_q8_1 * qo; float * inj_new;    // column 0 of all columns
    int * mine; const int * other; int * fm; const int * fo; int * err; unsigned long long lim;
};
constexpr int HC_FS = 16, HC_CAP = 8 * 64 + 64, HC_OFF = 1 << 16;   // flag stride (TS_FS), ints a block, after k_ffn's
// 60 blocks (5 row groups of down x 12), all resident: norm + q8_1 of each stream | barrier | down, split-K 12 | barrier | partial sums,
// silu, inject | barrier | up, gate, mix. Weights are loaded while a block waits. yq: [NT][hc][E / 32], yl8: [NT][RK / 32] scratch
template <int NT> __global__ void __launch_bounds__(256) k_hcfn(const uint8_t * __restrict__ Wd, size_t rg_bytes, const uint8_t * __restrict__ Wu, size_t rgu_bytes,
        float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        block_q8_1 * yq, float * part, int64_t ps, int NL, float * scb, float eps, block_q8_1 * yl8, float * __restrict__ xo, block_q8_1 * __restrict__ qo,
        const HcCs X) {
    constexpr int m = 3, ks = 12, NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m), NY = Q4_RK / 32 * 9;
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, b = blockIdx.x;
    const int bx = b % 5, by = b / 5, s = by / m, p = by % m;
    uint32_t wv[NI][17];
    const uint8_t * base = Wd + (size_t) bx * rg_bytes;
    const bool nb = b < NT * Q4_HC;   // a norm block (column ht, stream hs)
    const int hs = b % Q4_HC, ht = b / Q4_HC;
    float4 * x4 = (float4 *) (R + ((int64_t) ht * Q4_HC + hs) * Q4_E) + 2 * tid; const float4 * w4 = (const float4 *) (w + (int64_t) hs * Q4_E) + 2 * tid;
#if G9_HCF_XF   // the norm's inputs before the down weights (k_q4_hcf's G9_HCF_XF): the norm waits for these only
    float4 xa = make_float4(0.0f, 0.0f, 0.0f, 0.0f), xb = xa, wa = xa, wb = xa, ba = xa, bb = xa;
    float injs = 0.0f;
    if (nb) {
        xa = x4[0]; xb = x4[1]; wa = w4[0]; wb = w4[1];
        if (bo) { const float4 * b4 = (const float4 *) (bo + (int64_t) ht * Q4_E) + 2 * tid; ba = b4[0]; bb = b4[1]; injs = inj[ht * Q4_HC + hs]; }
    }
    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
    for (int i = 0; i < NI; ++i) { const int js = p * 4 + wave + i * 4 * m; if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]); }
    if (nb) {
        __shared__ float sh[4];
        const int c = hs, t = ht;
#if G9_HCF_XF
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-injs))) : 0.0f;
#else
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + c]))) : 0.0f;
        const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
#endif
        float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        if (bo) {
#if !G9_HCF_XF
            const float4 * b4 = (const float4 *) (bo + (int64_t) t * Q4_E) + 2 * tid; const float4 ba = b4[0], bb = b4[1];
#endif
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
            x4[0] = make_float4(v[0], v[1], v[2], v[3]); x4[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
        ss = block_sum<256>(ss, sh);
        const float sc = rsqrtf(ss / Q4_E + eps);
        if (tid == 0) scb[t * Q4_HC + c] = sc;
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
        q8_1_store8(y, yq + ((int64_t) t * Q4_HC + c) * (Q4_E / 32), tid);
    } else if constexpr (NT <= 8) {
        if (X.on && bo && b < (NT + X.np) * Q4_HC) {   // the other card's column pt, stream b % hc: R += bo w
            const int pt = X.p0 + b / Q4_HC - NT, s2 = b % Q4_HC;
            float4 * y4 = (float4 *) (X.R + ((int64_t) pt * Q4_HC + s2) * Q4_E) + 2 * tid;
            const float4 * b4 = (const float4 *) (X.bo + (int64_t) pt * Q4_E) + 2 * tid;
            const float4 ya = y4[0], yb = y4[1], ba = b4[0], bb = b4[1];
            const float wi = 2.0f * (1.0f / (1.0f + expf(-X.inj[pt * Q4_HC + s2])));
            float v[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
            y4[0] = make_float4(v[0], v[1], v[2], v[3]); y4[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
    if constexpr (NT <= 8) {   // nt 16 split 8 + 8: 64 streams on 60 blocks, blocks 0 .. 3 also apply peer inject b + 60
        if (X.on && bo && b + 60 < (NT + X.np) * Q4_HC) {
            const int b2 = b + 60, pt = X.p0 + b2 / Q4_HC - NT, s2 = b2 % Q4_HC;
            float4 * y4 = (float4 *) (X.R + ((int64_t) pt * Q4_HC + s2) * Q4_E) + 2 * tid;
            const float4 * b4 = (const float4 *) (X.bo + (int64_t) pt * Q4_E) + 2 * tid;
            const float4 ya = y4[0], yb = y4[1], ba = b4[0], bb = b4[1];
            const float wi = 2.0f * (1.0f / (1.0f + expf(-X.inj[pt * Q4_HC + s2])));
            float v[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
            y4[0] = make_float4(v[0], v[1], v[2], v[3]); y4[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
    if constexpr (NT * Q4_HC > 60) {   // NT 16: 64 norms on 60 blocks, blocks 0 .. 3 also take norm b + 60 (the same math, plain loads)
        const int b2 = b + 60;
        if (b2 < NT * Q4_HC) {
            __shared__ float sh2[4];
            const int c = b2 % Q4_HC, t = b2 / Q4_HC;
            float4 * x4b = (float4 *) (R + ((int64_t) t * Q4_HC + c) * Q4_E) + 2 * tid;
            const float4 * w4b = (const float4 *) (w + (int64_t) c * Q4_E) + 2 * tid;
            const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + c]))) : 0.0f;
            const float4 xa2 = x4b[0], xb2 = x4b[1], wa2 = w4b[0], wb2 = w4b[1];
            float v[8] = {xa2.x, xa2.y, xa2.z, xa2.w, xb2.x, xb2.y, xb2.z, xb2.w};
            const float wv8[8] = {wa2.x, wa2.y, wa2.z, wa2.w, wb2.x, wb2.y, wb2.z, wb2.w};
            if (bo) {
                const float4 * b4 = (const float4 *) (bo + (int64_t) t * Q4_E) + 2 * tid; const float4 ba2 = b4[0], bb2 = b4[1];
                const float bv[8] = {ba2.x, ba2.y, ba2.z, ba2.w, bb2.x, bb2.y, bb2.z, bb2.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
                x4b[0] = make_float4(v[0], v[1], v[2], v[3]); x4b[1] = make_float4(v[4], v[5], v[6], v[7]);
            }
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
            ss = block_sum<256>(ss, sh2);
            const float sc = rsqrtf(ss / Q4_E + eps);
            if (tid == 0) scb[t * Q4_HC + c] = sc;
            float y[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
            q8_1_store8(y, yq + ((int64_t) t * Q4_HC + c) * (Q4_E / 32), tid);
        }
    }
    hcfn_bar();
    {
        __shared__ int yl[NT][4][NI][18];
        __shared__ float red[NT][4][64];
        for (int k = lane; k < NT * NI * 18; k += 64) {
            const int t = k / (NI * 18), i = k / 18 % NI, js = p * 4 + wave + i * 4 * m;
            if (js < NSB) yl[t][wave][i][k % 18] = ((const int *) (yq + ((int64_t) t * Q4_HC + s) * (Q4_E / 32) + 2 * js))[k % 18];
        }
        __syncthreads();
#if G9_HCF_ROLL
#pragma unroll 1   // gfx900: one copy of a column's dots (instruction fetch); each column's sum in the same order
#else
#pragma unroll
#endif
        for (int t = 0; t < NT; ++t) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < NI; ++i) if (p * 4 + wave + i * 4 * m < NSB) q8v4_dot(wv[i], yl[t][wave][i], acc);
            red[t][wave][lane] = acc;
        }
        __syncthreads();
        const int row = bx * 64 + lane;
        if (row < NL) for (int t = wave; t < NT; t += 4) part[by * ps + (int64_t) t * NL + row] = ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
    }
    const bool up = b < Q4_E / 64;
    const int c = b * 64 + lane;   // stream = wave
    uint32_t wu[Q4_RK / 64][17]; float x[NT], wc = 0;
#if G9_HCF_XF
    const unsigned long long tg2 = hcfn_arrive();
#endif
    if (up) {
        const uint8_t * bu = Wu + (size_t) (wave * (Q4_E / 64) + b) * rgu_bytes;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(bu + (size_t) j * 17 * 256, lane, wu[j]);
        wc = w[(int64_t) wave * Q4_E + c];
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = __hip_atomic_load(R + ((int64_t) t * Q4_HC + wave) * Q4_E + c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
#if G9_HCF_XF
    hcfn_wait(tg2);
#else
    hcfn_bar();
#endif
    __shared__ int yg[NT * NY];
    auto lo = [&](int t) {
        const float * q0 = part + (int64_t) t * NL;
        float pv[ks], pi[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = q0[q * ps + tid];
        const bool in = tid < Q4_HC;
        if (in) {
#pragma unroll
            for (int q = 0; q < ks; ++q) pi[q] = q0[q * ps + Q4_RK + tid];
        }
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float v = a * (1.0f / (float) Q4_HC);
        q8_1_store_f(v / (1.0f + expf(-v)), yl8 + t * (Q4_RK / 32), tid);
        if (in) {
            float e = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) e += pi[q];
            inj_new[t * Q4_HC + tid] = e * (1.0f / (float) Q4_HC);
        }
    };
    if (b >= 60 - NT) lo(59 - b);
    hcfn_bar();
    if (!up) return;
    for (int k = tid; k < NT * NY; k += 256) yg[k] = ((const int *) yl8)[k];
    float sc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) sc[t] = scb[t * Q4_HC + wave];
    __shared__ float gs[NT][Q4_HC][64];
    __syncthreads();
#if G9_HCF_ROLL
    // gfx900: one copy of a column's dots, column t's x / sc moved into slot 0 a trip (register arrays stay static)
#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        float g = 0.0f;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wu[j], yg + t * NY + j * 18, g);
        const float xn = sc[0] * x[0] * wc;
        gs[t][wave][lane] = xn * (1.0f / (1.0f + expf(-g)));
#pragma unroll
        for (int k = 0; k + 1 < NT; ++k) { x[k] = x[k + 1]; sc[k] = sc[k + 1]; }
    }
#else
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float g = 0.0f;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wu[j], yg + t * NY + j * 18, g);
        const float xn = sc[t] * x[t] * wc;
        gs[t][wave][lane] = xn * (1.0f / (1.0f + expf(-g)));
    }
#endif
    __syncthreads();
    for (int t = wave; t < NT; t += 4) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[t][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[(int64_t) t * Q4_E + c] = a;
        q8_1_store_f(a, qo + (int64_t) t * (Q4_E / 32), c);
        if constexpr (NT <= 8) if (X.on) X.mine[(X.seq & 1) * (1 << 17) + HC_OFF + b * HC_CAP + t * 64 + lane] = __float_as_int(a);
    }
    if constexpr (NT <= 8) {
        if (!X.on) return;
        const int o = (X.seq & 1) * (1 << 17) + HC_OFF + b * HC_CAP;
        if (b == 0 && tid < NT * Q4_HC) X.mine[o + NT * 64 + tid] = __float_as_int(inj_new[tid]);   // written before the last barrier
        __threadfence_system(); __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(X.fm + (b * 2 + (X.seq & 1)) * HC_FS, X.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(X.fo + (b * 2 + (X.seq & 1)) * HC_FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - X.seq < 0) {
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > X.lim) { atomicAdd(X.err, 1); break; }
            }
        }
        __syncthreads(); __threadfence_system();
        for (int t = wave; t < X.np; t += 4) {
            const float a = __int_as_float(X.other[o + t * 64 + lane]);
            X.xo[(int64_t) (X.p0 + t) * Q4_E + c] = a;
            q8_1_store_f(a, X.qo + (int64_t) (X.p0 + t) * (Q4_E / 32), c);
        }
        if (b == 0 && tid < X.np * Q4_HC) X.inj_new[X.p0 * Q4_HC + tid] = __int_as_float(X.other[o + X.np * 64 + tid]);
    }
}
