// G9_R5_ROUTER: 256 experts, K = 8, E = 2048. Like k_q4_router_b even for one column:
// 64 non-waiting blocks publish four logits each per column. Block 64 + t routes column t.
// Only the primary instance uses q4_rb_cnt, in stream order with the old batched kernel.
// G9_R5_BF16 (default 1 on gfx900): pack exact BF16 router weights to 16-bit (halves weight reads,
// 1.05 MB vs 2.1 MB, bitwise identical to FP32). Nontemporal loads, g9_sum64/g9_max64/g9_lsync.

__global__ void __launch_bounds__(64) k_q4_r5_bf16_pack(const float * __restrict__ W, const float * __restrict__ ws,
        int nr, uint4 * __restrict__ dst, int * __restrict__ bad) {
    const int n = blockIdx.x, lane = threadIdx.x;
    const uint32_t * r = (const uint32_t *) (n < nr ? W + (size_t) n * Q4_E : ws);
    uint32_t lo = 0u;
    for (int k = 0; k < Q4_E / 512; ++k) {
        uint32_t o[4];
        for (int h = 0; h < 4; ++h) {
            const uint32_t * p = r + (size_t) ((2 * k + h / 2) * 256 + lane * 4 + 2 * (h % 2));
            lo |= (p[0] | p[1]) & 0xFFFFu;
            o[h] = (p[0] >> 16) | (p[1] & 0xFFFF0000u);
        }
        dst[(size_t) n * (Q4_E / 8) + k * 64 + lane] = make_uint4(o[0], o[1], o[2], o[3]);
    }
    if (lo) atomicOr(bad, 1);
}

template <bool B16 = false>
__global__ void __launch_bounds__(256) k_q4_router_r5(const float * __restrict__ W, const uint4 * __restrict__ Wb,
        const float * __restrict__ x, float * lg, float scale, const float * __restrict__ ws, int * __restrict__ ids,
        float * __restrict__ wts, float * __restrict__ sg, int nt, float prune = 0.0f) {
    const int b = blockIdx.x, e = threadIdx.x, lane = e & 63;
    const int wave = __builtin_amdgcn_readfirstlane(e >> 6);
    const uint32_t cpf = g9_code_pf<3>(b * 256 + e);
    const bool rows = b < 64;
    // In a route block wave 1 computes the independent sigmoid while wave 0 polls.
    // Only the expert rows participate in the counter. Keep the original lane and FMA order.
    if (rows || wave == 1) {
        const int n = rows ? (4 * b + wave) : 256;
        uint4 u4[B16 ? Q4_E / 512 : 1];
        float4 a4[B16 ? 1 : Q4_E / 256];
        if constexpr (B16) {
            const Q4G q4u4 * wp = (const Q4G q4u4 *) (Wb + (size_t) n * (Q4_E / 8));
#pragma unroll
            for (int k = 0; k < Q4_E / 512; ++k) {
                const q4u4 v = g9_nt_load(wp + k * 64 + lane);
                u4[k] = make_uint4(v.x, v.y, v.z, v.w);
            }
        } else {
            const Q4G q4u4 * wp = (const Q4G q4u4 *) (rows ? W + (size_t) n * Q4_E : ws);
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) {
                const q4u4 v = g9_nt_load(wp + k * 64 + lane);
                a4[k] = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
            }
        }
        g9_code_pf_done(cpf);
        const int first = rows ? 0 : b - 64, end = rows ? nt : first + 1;
        for (int t = first; t < end; ++t) {
            const float4 * x4 = (const float4 *) (x + (size_t) t * Q4_E);
            float4 b4[Q4_E / 256];
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) b4[k] = x4[k * 64 + lane];
            float a = 0.0f;
            if constexpr (B16) {
#pragma unroll
                for (int k = 0; k < Q4_E / 512; ++k) {
                    const float4 w0 = make_float4(__uint_as_float(u4[k].x << 16), __uint_as_float(u4[k].x & 0xFFFF0000u),
                                                  __uint_as_float(u4[k].y << 16), __uint_as_float(u4[k].y & 0xFFFF0000u));
                    const float4 w1 = make_float4(__uint_as_float(u4[k].z << 16), __uint_as_float(u4[k].z & 0xFFFF0000u),
                                                  __uint_as_float(u4[k].w << 16), __uint_as_float(u4[k].w & 0xFFFF0000u));
                    const float4 x0 = b4[2 * k], x1 = b4[2 * k + 1];
                    a += w0.x * x0.x; a += w0.y * x0.y; a += w0.z * x0.z; a += w0.w * x0.w;
                    a += w1.x * x1.x; a += w1.y * x1.y; a += w1.z * x1.z; a += w1.w * x1.w;
                }
            } else {
#pragma unroll
                for (int k = 0; k < Q4_E / 256; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
            }
            a = g9_sum64(a);
            if (lane == 0) {
                if (rows) lg[t * 256 + n] = a;
                else sg[t] = 1.0f / (1.0f + expf(-a));
            }
        }
    } else {
        g9_code_pf_done(cpf);
    }
    if (rows) {
        __threadfence();
        __syncthreads();
        if (e == 0) atomicAdd(&q4_rb_cnt[0], 1u);  // no producer needs the old value
        return;
    }
    if (e == 0) {
        wait_ge(&q4_rb_cnt[0], 64u, WAIT_R5);
        // Only reset after all nt waiters saw 64. One waiter needs no second counter.
        if (nt == 1) atomicExch(&q4_rb_cnt[0], 0u);
        else if (atomicAdd(&q4_rb_cnt[1], 1u) == (unsigned) nt - 1) {
            atomicExch(&q4_rb_cnt[1], 0u);
            atomicExch(&q4_rb_cnt[0], 0u);
        }
    }
    __syncthreads();
    __threadfence();
    const int t = b - 64;
    __shared__ float sh[8], pv[256], cand[64], win[8];
    __shared__ int cid[64], wid[8];
    const float l = __hip_atomic_load(lg + t * 256 + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const float wmx = g9_max64(l);
    if (lane == 0) sh[wave] = wmx;
    g9_lsync();
    const float mx = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    const float ex = expf(l - mx);
    const float p = ex * (1.0f / g9_block_sum256(ex, sh + 4));
    pv[e] = p;
    g9_lsync();

    // Rank the rounded probabilities within eight contiguous groups of 32. Anyone
    // dropped already has eight better peers. A lower id wins unless strictly
    // worse. This also keeps ranks unique if a NaN sum makes every p unordered.
    const int base = e & ~31;
    int r = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = pv[base + j];
        r += (base + j < e) ? !(v < p) : v > p;
    }
    if (r < 8) {
        const int i = (e >> 5) * 8 + r;
        cand[i] = p;
        cid[i] = e;
    }
    g9_lsync();

    // Four consecutive lanes per candidate, 16 comparisons each. Among equal
    // probabilities the candidate slots are still in expert-id order, even within
    // one group. Sum each quad's rank with DPP xor 1, xor 2, all lanes active.
    const int i = e >> 2, q = e & 3;
    const float v = cand[i];
    int rank = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int j = k * 4 + q;
        const float other = cand[j];
        rank += (j < i) ? !(other < v) : other > v;
    }
    rank += q4_dppi<0xB1>(rank);
    rank += q4_dppi<0x4E>(rank);
    if (q == 0 && rank < 8) { win[rank] = v; wid[rank] = cid[i]; }
    g9_lsync();
    if (e < 8) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += win[j];
        if (prune > 0.0f) {
            // Dynamic MoE tail pruning (G9_Q4_MOE_PRUNE): always keep at least top-2 experts (j < 2),
            // drop tail experts whose normalized softmax weight is below threshold, and renormalize.
            // Pruned slots keep wid[0] (valid L2-warm ID for unmodified k_q4_gu/k_q4_down) with wts = 0.0f.
            const float inv_s = 1.0f / fmaxf(s, 6.103515625e-5f);
            float sk = 0.0f;
            bool keep_me = false;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bool keep = j < 2 || (win[j] * inv_s) >= prune;
                if (keep) sk += win[j];
                if (j == e) keep_me = keep;
            }
            ids[t * 8 + e] = keep_me ? wid[e] : wid[0];
            wts[t * 8 + e] = keep_me ? (win[e] / fmaxf(sk, 6.103515625e-5f) * scale) : 0.0f;
        } else {
            ids[t * 8 + e] = wid[e];
            wts[t * 8 + e] = win[e] / fmaxf(s, 6.103515625e-5f) * scale;
        }
    }
}

// Per-(device, layer) exact BF16 copy of FP32 router weights for single-card k_q4_router_r5 (G9_R5_BF16, default 1 on gfx900)
static const uint4 * q4_r5_bf16(int dev, int il, const float * W, const float * ws, hipStream_t st) {
    static const bool on = [] {
        if (const char * e = getenv("G9_R5_BF16")) return atoi(e) != 0;
        int d = 0; hipDeviceProp_t pr; G9_CK(hipGetDevice(&d)); G9_CK(hipGetDeviceProperties(&pr, d));
        return strncmp(pr.gcnArchName, "gfx900", 6) == 0;
    }();
    if (!on || dev < 0 || dev >= 16 || il < 0 || il >= 64) return nullptr;
    struct Entry { const void * src; const void * wss; uint4 * d; int st; };
    static Entry tab[16][64] = {};
    Entry & q = tab[dev][il];
    if (!q.st || q.src != W || q.wss != ws) {
        q.src = W; q.wss = ws; q.st = -1;
        if (q.d || hipMalloc((void **) &q.d, (size_t) 257 * Q4_E * 2 + 256) == hipSuccess) {
            int * bad = (int *) (q.d + (size_t) 257 * (Q4_E / 8)), hb = 1;
            G9_CK(hipMemsetAsync(bad, 0, 4, st));
            k_q4_r5_bf16_pack<<<257, 64, 0, st>>>(W, ws, 256, q.d, bad);
            G9_CK(hipStreamSynchronize(st));
            G9_CK(hipMemcpy(&hb, bad, 4, hipMemcpyDeviceToHost));
            q.st = hb ? -1 : 1;
            if (hb) { (void) hipFree(q.d); q.d = nullptr; }
        } else q.d = nullptr;
    }
    return q.st == 1 ? q.d : nullptr;
}

// Diagnostic only. The unfused shared-output buffer msh_ is idle here. Put the
// legacy result in its first 17 * nt words and compare the live entries bitwise.
static void q4_r5_check(const float * W, const float * x, float * lg, float scale, const float * ws,
        const int * ids, const float * wts, const float * sg, int * ref, int il, int nt, hipStream_t st) {
    const int nz = 8 * nt;
    float * rw = (float *) (ref + nz), * rs = rw + nz;
    if (nt == 1)
        k_q4_router<<<65, 256, 0, st>>>(W, x, 256, lg, 8, scale, ws, ref, rw, rs, 0);
    else
        k_q4_router_b<<<65 + nt, 256, 0, st>>>(W, x, 256, lg, 8, scale, ws, ref, rw, rs, 65, nt);
    unsigned int want[17 * 8], got[17 * 8];
    G9_CK(hipMemcpyAsync(want, ref, 17 * nt * sizeof(int), hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(got, ids, nz * sizeof(int), hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(got + nz, wts, nz * sizeof(float), hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(got + 2 * nz, sg, nt * sizeof(float), hipMemcpyDeviceToHost, st));
    G9_CK(hipStreamSynchronize(st));
    for (int j = 0; j < 17 * nt; ++j) if (want[j] != got[j]) {
        const char * field = j < nz ? "ids" : (j < 2 * nz ? "wts" : "sg");
        fprintf(stderr, "qwen4: R5 mismatch layer %d nt=%d %s[%d] old=%08x new=%08x\n",
                il, nt, field, j % nz, want[j], got[j]);
        throw std::runtime_error("qwen4: G9_R5_CHECK failed");
    }
}
