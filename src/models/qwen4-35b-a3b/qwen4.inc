// qwen4exp (Qwen4-35B-A3B) kernels, included by qwen35.hip after the MoE kernels. Reference: llama.cpp
// src/models/qwen4exp.cpp (build_hc_mix, build_hc_combine, build_ple, graph_mtp, the indexer cache). DRAFT (qwen4-draft
// branch): not compiled or run yet; scratch/v11/qwen4-bringup.md has the test plan and the open questions.
//
// Layouts: the residual R holds hc streams of E floats a token, [t][s][i] (ggml [n_embd, hc, T]); per-stream weights
// (hc_*_norm, ple_norm_*, nextn.hnorm) are [s][i] (hc E floats).

// ---------------------------------------------------------------- hyper-connections

// xn[t][s] = rms(R[t][s]) * w[s] (ggml_rms_norm over one stream, then the [E, hc] gamma the converter folded to 1 + w).
// Block (s, t).
template <int BS>
__global__ void __launch_bounds__(BS) k_hc_norm(const float * __restrict__ R, const float * __restrict__ w, float * __restrict__ y,
                                                int E, float eps) {
    __shared__ float sh[BS / 64];
    const int64_t r = ((int64_t) blockIdx.y * gridDim.x + blockIdx.x) * E;
    const float * xr = R + r, * wr = w + (int64_t) blockIdx.x * E;
    float s = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) s += xr[i] * xr[i];
    s = block_sum<BS>(s, sh);
    const float sc = rsqrtf(s / E + eps);
    for (int i = threadIdx.x; i < E; i += BS) y[r + i] = sc * xr[i] * wr[i];
}

// li: the down_inject (or down) matvec, NL floats a token = rank lo rows then hc inject rows. Both scaled by 1 / hc
// (ggml_scale before the split); lo2 = silu(lo) (rank floats a token); inj (hc a token; null for the final mixers,
// which have no inject rows). Block t.
__global__ void k_hc_lo(const float * __restrict__ li, int NL, int rank, int hc, float * __restrict__ lo2, float * __restrict__ inj) {
    const int t = blockIdx.x;
    const float sc = 1.0f / (float) hc;
    li += (int64_t) t * NL;
    for (int j = threadIdx.x; j < rank; j += blockDim.x) {
        const float v = li[j] * sc;
        lo2[(int64_t) t * rank + j] = v / (1.0f + expf(-v));
    }
    if (inj) for (int s = threadIdx.x; s < hc; s += blockDim.x) inj[t * hc + s] = li[rank + s] * sc;
}

// block input x[t][i] = (sum over the streams, in order, of xn[t][s][i] sigmoid(g[t][s][i])) / hc (the unfused ggml
// path: the stream views added one by one, then ggml_scale); also as q8_1 rows (q; null: none). Grid ((E + 255) / 256,
// nt), block 256; E % 32 == 0 (whole 32-groups exit together for q8_1_store).
__global__ void k_hc_mix(const float * __restrict__ xn, const float * __restrict__ g, int E, int hc, float * __restrict__ x,
                         block_q8_1 * __restrict__ q) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const int64_t b = (int64_t) t * hc * E + i;
    float a = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const float gg = g[b + (int64_t) s * E];
        a += xn[b + (int64_t) s * E] * (1.0f / (1.0f + expf(-gg)));
    }
    a *= 1.0f / (float) hc;
    x[(int64_t) t * E + i] = a;
    if (q) q8_1_store(a, q + (int64_t) t * (E / 32), i);
}

// build_hc_combine: R[t][s] += block_out[t] * 2 sigmoid(inj[t][s]). Grid ((E + 255) / 256, nt), block 256.
__global__ void k_hc_post(float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj, int E, int hc) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const float b = bo[(int64_t) t * E + i];
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f * (1.0f / (1.0f + expf(-inj[t * hc + s])));
        R[((int64_t) t * hc + s) * E + i] += b * w;
    }
}

// MTP consumes just the final residual. Write each of its streams directly
// to the persistent draft buffer after the KV updates for all rows.
__global__ void k_hc_post_last(const float * __restrict__ residual, const float * __restrict__ block,
        const float * __restrict__ inj, float * __restrict__ dst, int E) {
    const int i = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y;
    if (i >= E) return;
    const float w = 2.0f * (1.0f / (1.0f + expf(-inj[s])));
    dst[s * E + i] = residual[s * E + i] + block[i] * w;
}

// the residual at the first layer: every stream a copy of the token's embedding row. Grid ((E + 255) / 256, nt).
__global__ void k_hc_bcast(const float * __restrict__ e, float * __restrict__ R, int E, int hc) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const float v = e[(int64_t) t * E + i];
    for (int s = 0; s < hc; ++s) R[((int64_t) t * hc + s) * E + i] = v;
}

// MTP input (graph_mtp): row (t, s) of cat = [rms(e[t]) enorm ; rms(h[t][s]) hnorm[s]] (2 E floats), the eh_proj input of
// stream s. Block (s, t).
template <int BS>
__global__ void __launch_bounds__(BS) k_mtp_cat(const float * __restrict__ e, const float * __restrict__ en, const float * __restrict__ h,
                                                const float * __restrict__ hn, float * __restrict__ cat, int E, float eps) {
    __shared__ float sh[BS / 64];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const float * er = e + (int64_t) t * E, * hr = h + ((int64_t) t * hc + s) * E, * hw = hn + (int64_t) s * E;
    float * o = cat + ((int64_t) t * hc + s) * 2 * E;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) { a += er[i] * er[i]; b += hr[i] * hr[i]; }
    a = block_sum<BS>(a, sh);
    b = block_sum<BS>(b, sh);
    const float sa = rsqrtf(a / E + eps), sb = rsqrtf(b / E + eps);
    for (int i = threadIdx.x; i < E; i += BS) { o[i] = sa * er[i] * en[i]; o[E + i] = sb * hr[i] * hw[i]; }
}

// ---------------------------------------------------------------- PLE (n-gram embedding, build_ple)

// block (s, t). key (hc E a token) and val (E a token): the ple_key / ple_value matvecs of the gathered n-gram rows.
// sc = sum_i (rms(key_s) nk_s)_i (rms(R_s) nq_s)_i / sqrt(E); g = sigmoid(sgn(sc) sqrt(max(|sc|, 1e-6)));
// pg[t][s] = g val[t] (the gated value); pn[t][s] = rms(pg[t][s]) ncv_s (the conv input)
template <int BS>
__global__ void __launch_bounds__(BS) k_ple_gate(const float * __restrict__ key, const float * __restrict__ val, const float * __restrict__ R,
        const float * __restrict__ nk, const float * __restrict__ nq, const float * __restrict__ ncv, float * __restrict__ pg,
        float * __restrict__ pn, int E, float eps) {
    __shared__ float sh[BS / 64];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const int64_t r = ((int64_t) t * hc + s) * E;
    const float * kr = key + r, * xr = R + r, * vr = val + (int64_t) t * E;
    const float * wk = nk + (int64_t) s * E, * wq = nq + (int64_t) s * E, * wc = ncv + (int64_t) s * E;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) { a += kr[i] * kr[i]; b += xr[i] * xr[i]; }
    a = block_sum<BS>(a, sh);
    b = block_sum<BS>(b, sh);
    const float sa = rsqrtf(a / E + eps), sb = rsqrtf(b / E + eps);
    float d = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) d += (sa * kr[i] * wk[i]) * (sb * xr[i] * wq[i]);
    d = block_sum<BS>(d, sh) * (1.0f / sqrtf((float) E));
    const float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
    const float sg = d > 0.0f ? 1.0f : d < 0.0f ? -1.0f : 0.0f;
    const float g = 1.0f / (1.0f + expf(-(sg * mag)));
    float c = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) { const float v = vr[i] * g; pg[r + i] = v; c += v * v; }
    c = block_sum<BS>(c, sh);
    const float scn = rsqrtf(c / E + eps);
    for (int i = threadIdx.x; i < E; i += BS) pn[r + i] = scn * pg[r + i] * wc[i];
}

// depthwise causal conv over time (im2col + mul_mat in build_ple): channel c of C = hc E, kernel KC, dilation D;
// y[t] = sum_k w[c KC + k] x[t - (KC - 1 - k) D], x = pn (this chunk) or hist (the HN = (KC - 1) D rows before it, oldest
// first); R[t][c] += pg[t][c] + silu(y). One thread a channel, the chunk's tokens in order.
__global__ void k_ple_conv(const float * __restrict__ pn, const float * __restrict__ pg, const float * __restrict__ hist,
                           const float * __restrict__ w, float * __restrict__ R, int nt, int C, int KC, int D, QInt<&Q4Step::pcp> par = 0) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int HN = (KC - 1) * D;
    hist += (int64_t) par.get() * HN * C;   // a decode graph: the half of the history in use
    for (int t = 0; t < nt; ++t) {
        float y = 0.0f;
        for (int k = 0; k < KC; ++k) {
            const int o = t - (KC - 1 - k) * D;
            const float x = o >= 0 ? pn[(int64_t) o * C + c] : hist[(int64_t) (HN + o) * C + c];
            y += w[(int64_t) c * KC + k] * x;
        }
        R[(int64_t) t * C + c] += pg[(int64_t) t * C + c] + y / (1.0f + expf(-y));
    }
}

// the conv history after a committed tokens: the last HN rows of [hist ; pn[0 .. a)] into ho (a different buffer: the
// per-slot pair ping-pongs)
__global__ void k_ple_hist(const float * __restrict__ hist, const float * __restrict__ pn, int a, int C, int HN, float * __restrict__ ho) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    for (int j = 0; j < HN; ++j) {
        const int src = a + j;
        ho[(int64_t) j * C + c] = src < HN ? hist[(int64_t) src * C + c] : pn[(int64_t) (src - HN) * C + c];
    }
}

// ---------------------------------------------------------------- QSA indexer cache (phase 2 groundwork)
// The indexer cache tracks the KV rows: raw keys k_proj . x (DI = 128 floats, f16) a row; every complete block of P rows
// gets a pooled key = rope(rms(mean of the P raw keys) * k_norm, position of the first member), f16. A block's pooled key
// is (re)computed whenever its last member is written, so rows rolled back after a rejected draft are recomputed, never
// kept (open question 4 of the plan, resolved this way).
// Pooled keys are stored piece-major: blocks in groups of 64, a group = 16 pieces x 64 blocks x 8 dims, so the
// 64 lanes of a scoring wave (a block each) read piece u of their blocks as one contiguous 1 KB, where the row-major
// table had each load touch 64 separate cache lines. Piece u of group g sits in slot (u + g) % 16, so waves of
// neighbouring groups do not all hit the same HBM channels at once. Only addresses change: every value and every sum
// is the same. Allocations and chat-resume copies are whole groups (q4_ip_rows).
static __host__ __device__ __forceinline__ int64_t q4_ipo(int64_t j, int t) {   // half index of dim t of block j (DI 128)
    return (j >> 6) * 8192 + ((((t >> 3) + (int) (j >> 6)) & 15) << 9) + ((j & 63) << 3) + (t & 7);
}
static __host__ __device__ __forceinline__ int64_t q4_ipu(int64_t j, int u) {   // uint4 index of piece u of block j
    return (j >> 6) * 1024 + (((u + (int) (j >> 6)) & 15) << 6) + (j & 63);
}
static inline size_t q4_ip_rows(size_t n) { return (n + 63) / 64 * 64; }

// raw keys of nt tokens at rows pbase .. : f16, row r at r % R (host KV: a ring). Grid nt, block DI.
__global__ void k_idx_raw(const float * __restrict__ kr, __half * __restrict__ ik, QInt<&Q4Step::past> pb, int DI, int R) {
    const int pbase = pb.get();
    const int t = blockIdx.x, i = threadIdx.x;
    ik[(int64_t) ((pbase + t) % R) * DI + i] = __float2half(kr[(int64_t) t * DI + i]);
}

// pooled keys of blocks j0 .. j0 + gridDim.x - 1 (each complete: rows j P .. j P + P - 1 written). Block DI (= 128) threads.
// The position is the first row in the pool, from the image position table when present. The mean is a sum in
// member order, then / P (ggml_mean / pool_1d avg: to check against upstream's op, open question 6).
__global__ void __launch_bounds__(128) k_idx_pool(const __half * __restrict__ ik, const float * __restrict__ kn, __half * __restrict__ ip,
                                                  int j0, int P, int DI, float eps, RopeP rp, QInt<&Q4Step::poff> poff, int R, const int * pool_pos,
                                                  QInt<&Q4Step::past> pb = 0, int nt = 0) {
    // nt > 0 (a decode graph): the blocks that end among the nt rows from pb on; the grid has the most there can be
    if (nt) { const int p = pb.get(); j0 = p / P; if (j0 + (int) blockIdx.x >= (p + nt) / P) return; }
    const int pos_off = poff.get();
    __shared__ float sh[128 + 8];
    const int j = j0 + blockIdx.x, t = threadIdx.x;
    float m = 0.0f;
    for (int r = 0; r < P; ++r) m += __half2float(ik[(((int64_t) j * P + r) % R) * DI + t]);
    m *= 1.0f / (float) P;
    float s = m * m;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (t % 64 == 0) sh[DI + t / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < DI / 64; ++i) s += sh[DI + i];
    const float xn = rsqrtf(s / DI + eps) * m * kn[t];
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2, p0 = j * P + pos_off;   // text: all four M-RoPE components equal
    if (t < rp.n_dims) {   // k_attn_prep's rotation (only the first n_dims of the head rotate)
        const int i = t < half ? t : t - half;
        const int p = q4_index_position(pool_pos ? pool_pos + 4 * j : nullptr, p0, i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    ip[q4_ipo(j, t)] = __float2half(r);
}

// ---------------------------------------------------------------- decode fast path (nt <= mv_cols_): fewer launches
// The mixer as 5 launches (was 8): k_hc_post_norm (the previous block's combine + this mixer's norm + its q8_1),
// down_inject split-K (mv_q8 ks partials), k_hc_lo2 (partial sum + scale + silu -> q8_1, inject), up, k_hc_mix.
// decode() and forward_n() both take it, so check-n stays bit-exact.

// block (s, t): R[t][s] += bo[t] * 2 sigmoid(inj[t][s]) (bo null: none), then xn = rms(R[t][s]) * w[s], fp32 and as
// q8_1 (the q8 row of a token is hc E wide, stream s at block s E / 32). E % BS == 0.
template <int BS>
__global__ void __launch_bounds__(BS) k_hc_post_norm(float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        const float * __restrict__ w, float * __restrict__ y, block_q8_1 * __restrict__ q, int E, float eps) {
    __shared__ float sh[BS / 64];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const int64_t r = ((int64_t) t * hc + s) * E;
    float * xr = R + r;
    const float * wr = w + (int64_t) s * E;
    float v[16];   // E / BS values a thread (E <= 16 BS)
    const int n = E / BS;
    const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * hc + s]))) : 0.0f;
    float ss = 0.0f;
    for (int j = 0; j < n; ++j) {
        const int i = j * BS + threadIdx.x;
        float x = xr[i];
        if (bo) { x += bo[(int64_t) t * E + i] * wi; xr[i] = x; }
        v[j] = x; ss += x * x;
    }
    ss = block_sum<BS>(ss, sh);
    const float sc = rsqrtf(ss / E + eps);
    block_q8_1 * qr = q + ((int64_t) t * hc + s) * (E / 32);
    for (int j = 0; j < n; ++j) {
        const int i = j * BS + threadIdx.x;
        const float o = sc * v[j] * wr[i];
        y[r + i] = o;
        if (q) q8_1_store(o, qr, i);
    }
}

// block t, rank threads: lo = (sum of the ks partials, in order) / hc -> silu -> q8_1 (rank / 32 blocks a token);
// inject likewise (inj null: none). li partial p, token t, row j at li[p ps + t NL + j]. rank % 64 == 0.
__global__ void k_hc_lo2(const float * __restrict__ li, int ks, int64_t ps, int NL, int rank, int hc, block_q8_1 * __restrict__ q,
                         float * __restrict__ inj) {
    const int t = blockIdx.x, j = threadIdx.x;
    const float sc = 1.0f / (float) hc;
    const float * b = li + (int64_t) t * NL;
    float a = 0.0f;
    for (int p = 0; p < ks; ++p) a += b[p * ps + j];
    const float v = a * sc;
    q8_1_store(v / (1.0f + expf(-v)), q + (int64_t) t * (rank / 32), j);
    if (inj && j < hc) {
        float c = 0.0f;
        for (int p = 0; p < ks; ++p) c += b[p * ps + rank + j];
        inj[t * hc + j] = c * sc;
    }
}

// router logits, fp32 weights as raw rows [n][E] (ffn_gate_inp, not a v4 matrix for qwen4): out[t][n] = W[n] . x[t].
// A wave a row (lane k = lane + 64 j, then a shuffle tree). Grid (N / 4, nt), block 256.
__global__ void __launch_bounds__(256) k_router_f32(const float * __restrict__ W, const float * __restrict__ x, int E, int N, float * __restrict__ out) {
    const int n = blockIdx.x * 4 + threadIdx.x / 64, l = threadIdx.x % 64, t = blockIdx.y;
    if (n >= N) return;
    const float * wr = W + (int64_t) n * E, * xr = x + (int64_t) t * E;
    float a = 0.0f;
    for (int k = l; k < E; k += 64) a += wr[k] * xr[k];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
    if (l == 0) out[(int64_t) t * N + n] = a;
}

// prefill chunks: the router logits as a tiled fp32 GEMM (64 experts x 64 tokens a block, k steps of 32; 4 x 4 a
// thread). Two-level sums (32-term tile partials); not bit-equal to k_router_f32 (prefill only, G9_ROUTER_GEMM=0 turns it off; E % 32 == 0).
template <int BN, int BT, bool PF>   // tile BN experts x BT tokens, 256 threads, (BN / 16) x (BT / 16) outputs a thread; PF: prefetch
__global__ void __launch_bounds__(256) k_router_gemm(const float * __restrict__ W, const float * __restrict__ x, int E, int N, int nt,
                                                     float * __restrict__ out) {
    constexpr int RN = BN / 16, RT = BT / 16;
    __shared__ float ws[32][BN + 1], xs[32][BT + 1];
    const int n0 = blockIdx.x * BN, t0 = blockIdx.y * BT, tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    float acc[RN][RT] = {};
    // the next k tile is loaded into registers while this one is summed (a load, a barrier and a sum a tile left
    // every tile's global latency exposed); same values, same sums
    float rw[BN * 32 / 256], rx[BT * 32 / 256];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int u = 0; u < BN * 32 / 256; ++u) {
            const int l = tid + 256 * u, r = l / 32, k = l % 32;
            rw[u] = n0 + r < N ? W[(int64_t) (n0 + r) * E + k0 + k] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < BT * 32 / 256; ++u) {
            const int l = tid + 256 * u, r = l / 32, k = l % 32;
            rx[u] = t0 + r < nt ? x[(int64_t) (t0 + r) * E + k0 + k] : 0.0f;
        }
    };
    if (PF) fetch(0);
    for (int k0 = 0; k0 < E; k0 += 32) {
        float tp[RN][RT] = {};   // two-level sum: 32-term tile partials, then the running sum
        if (!PF) fetch(k0);
#pragma unroll
        for (int u = 0; u < BN * 32 / 256; ++u) { const int l = tid + 256 * u; ws[l % 32][l / 32] = rw[u]; }
#pragma unroll
        for (int u = 0; u < BT * 32 / 256; ++u) { const int l = tid + 256 * u; xs[l % 32][l / 32] = rx[u]; }
        __syncthreads();
        if (PF && k0 + 32 < E) fetch(k0 + 32);
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            float a[RN], c[RT];
#pragma unroll
            for (int i = 0; i < RN; ++i) a[i] = ws[k][tx + 16 * i];
#pragma unroll
            for (int j = 0; j < RT; ++j) c[j] = xs[k][ty + 16 * j];
#pragma unroll
            for (int i = 0; i < RN; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) tp[i][j] = fmaf(a[i], c[j], tp[i][j]);
        }
#pragma unroll
        for (int i = 0; i < RN; ++i)
#pragma unroll
            for (int j = 0; j < RT; ++j) acc[i][j] += tp[i][j];
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < RT; ++j) {
        const int t = t0 + ty + 16 * j;
        if (t >= nt) continue;
#pragma unroll
        for (int i = 0; i < RN; ++i) {
            const int n = n0 + tx + 16 * i;
            if (n < N) out[(int64_t) t * N + n] = acc[i][j];
        }
    }
}

// k_moe_route with the top K picked by K rounds of a block argmax (larger p first, equal p: lower id) in place of the
// O(n^2) rank count: the same ids, weights and order. n <= 256, K <= 32, block 256.
__global__ void __launch_bounds__(256) k_moe_route2(const float * __restrict__ lg, int n, int K, float scale, const float * __restrict__ ws,
        const float * __restrict__ x, int E, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg) {
    __shared__ float sh[4], pw[32], rv[4];
    __shared__ int pid[32], ri[4];
    const int e = threadIdx.x, t = blockIdx.x;
    lg += (int64_t) t * n; ids += t * K; wts += t * K;
    const float l = e < n ? lg[e] : -INFINITY;
    const float mx = block_max<256>(l, sh);
    const float ex = e < n ? expf(l - mx) : 0.0f;
    const float p = ex * (1.0f / block_sum<256>(ex, sh));
    float key = e < n ? p : -INFINITY;
    for (int k = 0; k < K; ++k) {
        float bv = key; int bi = e < n ? e : 0x7fffffff;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        __syncthreads();
        if ((e & 63) == 0) { rv[e >> 6] = bv; ri[e >> 6] = bi; }
        __syncthreads();
        bv = rv[0]; bi = ri[0];
        for (int w = 1; w < 4; ++w) if (rv[w] > bv || (rv[w] == bv && ri[w] < bi)) { bv = rv[w]; bi = ri[w]; }
        if (e == bi) { pid[k] = e; pw[k] = p; key = -INFINITY; }
    }
    __syncthreads();
    if (e < K) {   // slot e: each sums the weights in slot order (the same sum)
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += pw[k];
        ids[e] = pid[e]; wts[e] = pw[e] / fmaxf(s, 6.103515625e-5f) * scale;
    }
    if (ws) {
        x += (int64_t) t * E;
        float d = 0.0f;
        for (int i = e; i < E; i += 256) d += ws[i] * x[i];
        d = block_sum<256>(d, sh);
        if (e == 0) sg[t] = 1.0f / (1.0f + expf(-d));
    }
}

#include "qwen4_dec.inc"
#include "qwen4_slots.inc"   // q4-slotsmax: decode_batch B > 1 kernels
#include "qwen4_r3.inc"      // small-width expert reuse (G9_R3_MOE)
#include "qwen4_r5.inc"      // dedicated route blocks and parallel top-8 (G9_R5_ROUTER)
#include "qwen4_r6.inc"      // one-card HC producers and consumers (G9_R6_HC)
#include "qwen4_r8.inc"      // attention tiny-kernel fusion (G9_R8_FUSE)
#include "qwen4_r9.inc"      // tile-major gate/up for short verifies (G9_R9_VER)
#include "qwen4_r11.inc"     // same-size packed K experts (G9_R11_PACK)
#include "qwen4_mixn.inc"    // the mixer for 2 .. 8 columns in one launch
