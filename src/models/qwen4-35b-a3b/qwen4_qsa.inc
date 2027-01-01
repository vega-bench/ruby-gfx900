// qwen4exp QSA past the dense-exact range, and the host-RAM KV cache (ruby). Included at the end of qwen35.hip
// (namespace g9), after qwen4_host.inc.
//
// Upstream's QSA (qwen4exp.cpp build_qsa_sel / build_attn_qsa, llama-memory-hybrid-idx.cpp set_input_kpool): the token
// at row t sees nv = (t + 1) / P complete blocks of P cells. It attends to the min(nv, KB = top_k / P) blocks with the
// largest score sum_h relu(q_h . k_pool) / sqrt(DI), plus the (t + 1) % P newest cells (its incomplete block). While
// nv <= KB that is every cell (dense). Ties (equal scores, e.g. blocks every head scores <= 0): the higher block ids
// win (upstream's GPU top_k leaves the choice open).
//
// Selection, for every token t >= lim = top_k + P - 1 (earlier tokens take the dense kernels: there the selection is
// every visible block): k_idx_q (indexer queries) -> k_qsa_score (scores [query][block]) -> k_qsa_topk (a block a
// query: radix select; the picked block ids ascending + the tail) -> k_attn_sel (split attention over the list, chunks
// of 32 cells, QSA_NCH chunks always) -> k_attn_combine. A query's arithmetic depends only on its own list, so decode,
// forward_n and prefill groups give a token decode's bits (check-n), and the host-KV path gives the in-VRAM path's bits:
// only where a block's rows are read from differs.
//
// Host KV (G9_KV_HOST=1 or QwenOptions::kv_host): every attention layer's K / V rows (and the raw indexer keys) live in
// pinned host RAM, n_ctx rows. VRAM keeps per layer a ring of W = 2 H rows (the newest rows, written by k_attn_prep;
// rows [hc_, hc_ + H) are copied to the host once n_past >= hc_ + H + QSA_LAG) and a cache of S blocks (G9_KV_SLOTS)
// for the selected blocks below hc_: k_kvh_prep (one block: hit / miss per selected block, a slot for every miss,
// oldest first, skipping the slots this step uses) and k_kvh_fill (the misses' rows read from host RAM, zero-copy).
// The pooled indexer keys stay in VRAM (n_ctx / P rows a layer, 256 bytes a row).

#define QSA_NCH 65   // attention chunks of 32 cells a query: KB = 512 blocks of 4 + a tail of <= 3 cells
#define QSA_QT 8     // queries a score block
#define QSA_LAG 24   // host copy lag (rows past hc_ + H): MTP drafts rewrite rows up to n_past + NMAX

// indexer queries: per (head, token) rms(q_proj . x) q_norm, then the rotation of k_idx_pool at the token's position
// (text: all four M-RoPE components equal). Grid (heads, tokens), block DI (= 128).
__global__ void __launch_bounds__(128) k_idx_q(const float * __restrict__ qr, const float * __restrict__ qn, float * __restrict__ qo,
                                               int nh, float eps, RopeP rp, QInt<&Q4Step::pos> pos, const int * img_pos) {
    const int p0 = pos.get();
    const CodePf<54> cpf_(threadIdx.x, blockIdx.y == 0);
    constexpr int DI = 128;
    __shared__ float sh[DI + 8];
    const int h = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    const int64_t o = ((int64_t) tk * nh + h) * DI;
    const float x = qr[o + t];
    float s = x * x;
#pragma unroll
    for (int k = 32; k > 0; k >>= 1) s += __shfl_xor(s, k, 64);
    if (t % 64 == 0) sh[DI + t / 64] = s;
    __syncthreads();
    s = sh[DI] + sh[DI + 1];
    const float xn = rsqrtf(s / DI + eps) * x * qn[t];
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;
        const int p = q4_index_position(img_pos ? img_pos + 4 * tk : nullptr, p0 + tk, i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    qo[o + t] = r;
}

// scores of the visible blocks: sc[q][j] = sum_h relu(q_h . k_j) * scale for j < nv(q) = (t0 + q + 1) / P. Grid
// (blocks / 256, queries / QSA_QT), 256 threads: a thread a block (its key in registers), the queries from LDS. Every
// (query, block) is one thread's fixed loop, so a score does not depend on the launch.
template <int NH>
__global__ void __launch_bounds__(256) k_qsa_score(const float * __restrict__ qi, const __half * __restrict__ ip, float * __restrict__ sc,
                                                   int64_t ldsc, int nq, QInt<&Q4Step::past> t0_, int P, float scale) {
    const int t0 = t0_.get();
    const CodePf<104> cpf_(threadIdx.x, blockIdx.x < 2);
    constexpr int DI = 128;
    __shared__ float qs[QSA_QT][NH * DI];
    const int qb = blockIdx.y * QSA_QT, j = blockIdx.x * 256 + threadIdx.x;
    const int nqt = min(QSA_QT, nq - qb);
    for (int i = threadIdx.x; i < nqt * NH * DI; i += 256) qs[i / (NH * DI)][i % (NH * DI)] = qi[(int64_t) qb * NH * DI + i];
    __syncthreads();
    if (j >= (t0 + qb + nqt) / P) return;   // not visible to the tile's last query
    __half2 k2[DI / 2];
    const uint4 * kp = (const uint4 *) ip;
#pragma unroll
    for (int u = 0; u < DI / 8; ++u) {
        const uint4 w = kp[q4_ipu(j, u)];
        const __half2 * h2 = (const __half2 *) &w;
#pragma unroll
        for (int e = 0; e < 4; ++e) k2[4 * u + e] = h2[e];
    }
    for (int q = 0; q < nqt; ++q) {
        if (j >= (t0 + qb + q + 1) / P) continue;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float d0 = 0.0f, d1 = 0.0f;
            const float * qh = qs[q] + h * DI;
#pragma unroll
            for (int e = 0; e < DI / 2; ++e) {
                const float2 f = __half22float2(k2[e]);
                d0 += qh[2 * e] * f.x;
                d1 += qh[2 * e + 1] * f.y;
            }
            s += fmaxf(d0 + d1, 0.0f);
        }
        sc[(int64_t) (qb + q) * ldsc + j] = s * scale;
    }
}

// G9_QSA_IP_Q8=1: symmetric int8 pooled indexer scoring (136 B/block, piece-major 64-block groups).
// Identical visibility and tie-break semantics as k_qsa_score; scores sum_h relu(q_h . k_j) * scale.
template <int NH>
__global__ void __launch_bounds__(256) k_qsa_score_ip_q8(const float * __restrict__ qi, const uint8_t * __restrict__ ip, float * __restrict__ sc,
                                                         int64_t ldsc, int nq, QInt<&Q4Step::past> t0_, int P, float scale) {
    const int t0 = t0_.get();
    constexpr int DI = 128;
    __shared__ float qs[QSA_QT][NH * DI];
    const int qb = blockIdx.y * QSA_QT, j = blockIdx.x * 256 + threadIdx.x;
    const int nqt = min(QSA_QT, nq - qb);
    for (int i = threadIdx.x; i < nqt * NH * DI; i += 256) qs[i / (NH * DI)][i % (NH * DI)] = qi[(int64_t) qb * NH * DI + i];
    __syncthreads();
    if (j >= (t0 + qb + nqt) / P) return;   // not visible to the tile's last query
    const uint4 * kp = (const uint4 *) ip;
    uint4 kw[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) kw[u] = kp[q4_ipq8_u16_off(j, u)];
    const __half * ks = (const __half *) (ip + q4_ipq8_scale_off(j));
    const float kscale[4] = {__half2float(ks[0]), __half2float(ks[1]), __half2float(ks[2]), __half2float(ks[3])};
    for (int q = 0; q < nqt; ++q) {
        if (j >= (t0 + qb + q + 1) / P) continue;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float dot = 0.0f;
            const float * qh = qs[q] + h * DI;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int u = 2 * g + p;
                    const int8_t * kv = (const int8_t *) &kw[u];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        d0 += qh[16 * u + 2 * e]     * (float) kv[2 * e];
                        d1 += qh[16 * u + 2 * e + 1] * (float) kv[2 * e + 1];
                    }
                }
                dot += (d0 + d1) * kscale[g];
            }
            s += fmaxf(dot, 0.0f);
        }
        sc[(int64_t) (qb + q) * ldsc + j] = s * scale;
    }
}

// exclusive prefix count of f over the block (1024 threads, 16 waves); *tot: the block's count. wsum: 16 ints of LDS.
__device__ __forceinline__ int qsa_scan(bool f, int * wsum, int * tot) {
    const int t = threadIdx.x, lane = t & 63, w = t >> 6;
    const unsigned long long b = __ballot(f);
    const int below = __popcll(b & ((1ull << lane) - 1ull));
    __syncthreads();
    if (lane == 0) wsum[w] = __popcll(b);
    __syncthreads();
    int off = 0, all = 0;
    for (int i = 0; i < 16; ++i) { const int v = wsum[i]; off += i < w ? v : 0; all += v; }
    *tot = all;
    return off + below;
}

// top KB blocks of query q (one block of 1024 threads a query): the KB-th largest score by a 3-pass radix select on the
// score bits (scores >= 0: the bits order as the values), then the picks in block order: every score above it and
// the highest-id ties. sel[q]: KB block ids ascending, then [KB] = picks, [KB + 1] = the tail block, [KB + 2] = tail cells.
__global__ void __launch_bounds__(1024) k_qsa_topk(const float * __restrict__ sc, int64_t ldsc, QInt<&Q4Step::past> t0_, int P, int KB,
                                                   int * __restrict__ sel, int ldsel) {
    const int t0 = t0_.get();
    const CodePf<62> cpf_(threadIdx.x, blockIdx.x == 0);
    __shared__ int hist[2048], wsum[16], sh_d, sh_above;
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 63, w = t >> 6;
    const int tok = t0 + q, nv = (tok + 1) / P;
    const float * row = sc + (int64_t) q * ldsc;
    int * out = sel + (int64_t) q * ldsel;
    if (t == 0) { out[KB] = min(nv, KB); out[KB + 1] = nv; out[KB + 2] = (tok + 1) % P; }
    if (nv <= KB) { for (int j = t; j < nv; j += 1024) out[j] = j; return; }
    uint32_t prefix = 0, mask = 0;
    int need = KB, neq = 0;
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 1024;
        for (int i = t; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int j = t; j < nv; j += 1024) {
            const uint32_t u = __float_as_uint(row[j]) & 0x7fffffffu;
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> sh) & (nb - 1)], 1);
        }
        __syncthreads();
        // thread t owns the bins nb - per (t + 1) .. nb - per t - 1 (thread 0 the top ones); inclusive prefix over t
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        int x = L;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
        if (lane == 63) wsum[w] = x;
        __syncthreads();
        int off = 0;
        for (int i = 0; i < w; ++i) off += wsum[i];
        const int pin = x + off, pex = pin - L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        neq = hist[d];
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    // prefix: the KB-th largest score's bits; take every larger score and the last `need` of the neq equal ones
    int base = 0, ebase = 0;
    for (int j0 = 0; j0 < nv; j0 += 1024) {
        const int j = j0 + t;
        bool gt = false, eq = false;
        if (j < nv) { const uint32_t u = __float_as_uint(row[j]) & 0x7fffffffu; gt = u > prefix; eq = u == prefix; }
        int teq, ttk;
        const int xe = qsa_scan(eq, wsum, &teq);
        const bool take = gt || (eq && ebase + xe >= neq - need);
        const int xt = qsa_scan(take, wsum, &ttk);
        if (take) out[base + xt] = j;
        base += ttk; ebase += teq;
    }
}

// k_qsa_topk with the scores in registers: R rows of 1024 (a thread one of each), read once while the query has at most 1024 R blocks,
// else R rows at a time, their loads issued together. The histograms count the same scores, so the KB-th largest and the
// ties kept are k_qsa_topk's; the picks of R rows are written after one prefix sum over (row, wave) instead of two scans a row.
// off[i]: the entries of rows < i and of row i's lower waves (c: this wave's count of each row); *tot: all of them
template <int R>
static __device__ __forceinline__ void qsa_scan_rows(const int (&c)[R], int (&off)[R], int (*cs)[16], int * rt, int * tot) {
    const int t = threadIdx.x, lane = t & 63, w = __builtin_amdgcn_readfirstlane(t >> 6);
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < R; ++i) cs[i][w] = c[i];
    g9_lsync();
    // a lane a row: the counts of the waves below this one; wave 0 also the whole row's
    int lo = 0, al = 0;
    if (lane < R) {
#pragma unroll 1
        for (int k = 0; k < 16; ++k) { const int v = cs[lane][k]; lo += k < w ? v : 0; al += v; }
        if (w == 0) rt[lane] = al;
    }
    g9_lsync();
    int b = 0;
#pragma unroll
    for (int i = 0; i < R; ++i) {
        off[i] = b + __builtin_amdgcn_readlane(lo, i);
        b += __builtin_amdgcn_readfirstlane(rt[i]);
    }
    *tot = b;
    g9_lsync();   // cs and rt are free again
}
template <int R>
__global__ void __launch_bounds__(1024) k_qsa_topk_r(const float * __restrict__ sc, int64_t ldsc, QInt<&Q4Step::past> t0_, int P, int KB,
                                                     int * __restrict__ sel, int ldsel) {
    const int t0 = t0_.get();
    const CodePf<(R > 8 ? 10 : 6)> cpf_(threadIdx.x, blockIdx.x == 0);
    __shared__ int hist[2048], wsum[16], cs[R][16], rt[R], sh_d, sh_above;
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 63, w = t >> 6;
    const int tok = t0 + q, nv = (tok + 1) / P;
    const float * row = sc + (int64_t) q * ldsc;
    int * out = sel + (int64_t) q * ldsel;
    if (t == 0) { out[KB] = min(nv, KB); out[KB + 1] = nv; out[KB + 2] = (tok + 1) % P; }
    if (nv <= KB) { for (int j = t; j < nv; j += 1024) out[j] = j; return; }
    const int nrow = (nv + 1023) / 1024, ng = (nrow + R - 1) / R, mine = (nv - t + 1023) / 1024;   // rows; groups of R; this thread's rows
    uint32_t v[R];
    auto load = [&](int g) {
#pragma unroll
        for (int i = 0; i < R; ++i) v[i] = __float_as_uint(row[min((g * R + i) * 1024 + t, nv - 1)]) & 0x7fffffffu;
    };
    load(0);
    uint32_t prefix = 0, mask = 0;
    int need = KB, neq = 0;
#pragma unroll 1
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 1024;
        hist[t] = 0; hist[1024 + t] = 0;
        __syncthreads();
#pragma unroll 1
        for (int g = 0; g < ng; ++g) {
            if (ng > 1) load(g);
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (g * R + i < mine && (v[i] & mask) == prefix) atomicAdd(&hist[(v[i] >> sh) & (nb - 1)], 1);
        }
        __syncthreads();
        // thread t owns the bins nb - per (t + 1) .. nb - per t - 1 (thread 0 the top ones); inclusive prefix over t
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        int x = L;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
        if (lane == 63) wsum[w] = x;
        __syncthreads();
        int off = 0;
        for (int i = 0; i < w; ++i) off += wsum[i];
        const int pin = x + off, pex = pin - L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        neq = hist[d];
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    // every larger score and the last `need` of the neq equal ones, in block order
    const int skip = __builtin_amdgcn_readfirstlane(neq - need);   // the first of the ties left out
    int base = 0, ebase = 0;
#pragma unroll 1
    for (int g = 0; g < ng; ++g) {
        if (ng > 1) load(g);
        unsigned long long tk[R];
        int c[R], off[R], tot;
        if (skip > 0) {   // ties are cut: number them first
            unsigned long long eq[R];
#pragma unroll
            for (int i = 0; i < R; ++i) { eq[i] = __ballot(g * R + i < mine && v[i] == prefix); c[i] = __popcll(eq[i]); }
            qsa_scan_rows<R>(c, off, cs, rt, &tot);
#pragma unroll
            for (int i = 0; i < R; ++i)
                tk[i] = __ballot(g * R + i < mine && (v[i] > prefix || (v[i] == prefix && ebase + off[i] + (int) __popcll(eq[i] & ((1ull << lane) - 1ull)) >= skip)));
            ebase += tot;
        } else {
#pragma unroll
            for (int i = 0; i < R; ++i) tk[i] = __ballot(g * R + i < mine && v[i] >= prefix);
        }
#pragma unroll
        for (int i = 0; i < R; ++i) c[i] = __popcll(tk[i]);
        qsa_scan_rows<R>(c, off, cs, rt, &tot);
#pragma unroll
        for (int i = 0; i < R; ++i)
            if (tk[i] >> lane & 1ull) out[base + off[i] + (int) __popcll(tk[i] & ((1ull << lane) - 1ull))] = (g * R + i) * 1024 + t;
        base += tot;
    }
}
// G9_QSA_TK=0: k_qsa_topk. nb: the blocks the last query sees (the most of them)
static void qsa_topk(int nq, const float * sc, int64_t ldsc, QInt<&Q4Step::past> t0, int nb, int P, int KB, int * sel, int ldsel, hipStream_t s) {
    static const bool on = !getenv("G9_QSA_TK") || atoi(getenv("G9_QSA_TK")) != 0;
    const int rows = (nb + 1023) / 1024;
    if (!on) k_qsa_topk<<<nq, 1024, 0, s>>>(sc, ldsc, t0, P, KB, sel, ldsel);
    else if (rows <= 4) k_qsa_topk_r<4><<<nq, 1024, 0, s>>>(sc, ldsc, t0, P, KB, sel, ldsel);
    else if (rows <= 8) k_qsa_topk_r<8><<<nq, 1024, 0, s>>>(sc, ldsc, t0, P, KB, sel, ldsel);
    else k_qsa_topk_r<16><<<nq, 1024, 0, s>>>(sc, ldsc, t0, P, KB, sel, ldsel);
}

// split attention over a query's selected cells (k_attn_split's step of 32 keys, one step a chunk): block (kv head,
// chunk, query). Cell c of the list: entry c / 4 (a picked block, or the tail block for its first ntail cells), member
// c % 4. Row of block id: map null (in VRAM): id; else (host KV) id >= hcb: the ring (id % Wb), else the cache slot Wb +
// map[id]. Partials [chunk][rows][HD] + m / l, rows = queries x n_head (k_attn_combine's layout).
template <int G, bool Q8>
__global__ void __launch_bounds__(256) k_attn_sel(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
        const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map, QInt<&Q4Step::hcb> hcb_, int Wb,
        float * __restrict__ part, int n_head_kv, int rows, float scale, int n_head) {
    const int hcb = hcb_.get();
    const CodePf<140> cpf_(threadIdx.x, blockIdx.y < 2 && blockIdx.z == 0);
    constexpr int HD = 256, RB = Q8 ? 16 + HD : 2 * HD;
    __shared__ float qs[G][HD], sc[G][32], ml[G][2];
    __shared__ int prow[32];
    const int kvh = blockIdx.x, ch = blockIdx.y, qq = blockIdx.z, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    const float * qp = q + (int64_t) qq * n_head * HD;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = qp[kvh * G * HD + i];
    if (t < 32) {
        const int * ls = sel + (int64_t) qq * ldsel;
        const int nf = ls[KB], c = ch * 32 + t, e = c >> 2, r = c & 3;
        int id = -1;
        if (e < nf) id = ls[e];
        else if (e == nf && r < ls[KB + 2]) id = ls[KB + 1];
        int pr = -1;
        if (id >= 0) pr = (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
        prow[t] = pr;
    }
    __syncthreads();
    const int64_t rs = (int64_t) n_head_kv * RB;   // bytes a cache row
    const int pr = prow[key];
    float s[G];
#pragma unroll
    for (int h = 0; h < G; ++h) s[h] = 0.0f;
    const uint8_t * kr = K + (int64_t) max(pr, 0) * rs + kvh * RB;   // masked keys: row 0, a valid row
    if constexpr (!Q8) {
        const uint4 * k4 = (const uint4 *) kr;
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
    } else {
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[G];
#pragma unroll
            for (int h = 0; h < G; ++h) ps[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int h = 0; h < G; ++h) ps[h] += qs[h][i] * f;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] += ps[h] * dd[u];
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
    }
    if (part8 == 0)
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h][key] = pr >= 0 ? s[h] * scale : -INFINITY;
    __syncthreads();
    if (t < 32 * G) {   // the chunk's softmax statistics: half a wave a head
        const int h = t >> 5, k = t & 31;
        const float x = sc[h][k];
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        sc[h][k] = e;
        if (k == 0) { ml[h][0] = mx; ml[h][1] = sum; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    if constexpr (!Q8) {
        __half vh[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = ((const __half *) (V + (int64_t) max(prow[k], 0) * rs + kvh * RB))[t];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
    } else {
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) max(prow[k], 0) * rs + kvh * RB;
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * rows * HD;
    float * pm = part + (int64_t) nch * rows * HD + (int64_t) ch * rows * 2;
    const int r0 = qq * n_head + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(int64_t) (r0 + h) * HD + t] = acc[h];
    if (t < G) { pm[(r0 + t) * 2] = ml[t][0]; pm[(r0 + t) * 2 + 1] = ml[t][1]; }
}

// G9_ATTN_H: k_attn_sel with GS of a KV head's G query heads a block, and the queries of a pass along y with the chunks
// along z. A head's arithmetic is k_attn_sel's, operation for operation (the heads never mix before the partials), and the
// partials keep their layout: the same bits. Half the heads a block halves its LDS (more blocks a CU) and its serial work;
// the queries of a verify pass, which select mostly the same blocks, read a chunk's rows from L2 together.
// Decode and verify passes only (up to 8 queries).
template <int G, bool Q8, int GS>
__global__ void __launch_bounds__(256) k_attn_sel_h(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
        const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map, QInt<&Q4Step::hcb> hcb_, int Wb,
        float * __restrict__ part, int n_head_kv, int rows, float scale, int n_head) {
    const int hcb = hcb_.get();
    constexpr int HD = 256, RB = Q8 ? 16 + HD : 2 * HD;
    __shared__ float qs[GS][HD], sc[GS][32], ml[GS][2];
    __shared__ int prow[32];
    const int kvh = blockIdx.x / (G / GS), hp = blockIdx.x % (G / GS), ch = blockIdx.z, qq = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    const float * qp = q + (int64_t) qq * n_head * HD;
    for (int i = t; i < GS * HD; i += 256) qs[i / HD][i % HD] = qp[kvh * G * HD + hp * GS * HD + i];
    if (t < 32) {
        const int * ls = sel + (int64_t) qq * ldsel;
        const int nf = ls[KB], c = ch * 32 + t, e = c >> 2, r = c & 3;
        int id = -1;
        if (e < nf) id = ls[e];
        else if (e == nf && r < ls[KB + 2]) id = ls[KB + 1];
        int pr = -1;
        if (id >= 0) pr = (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
        prow[t] = pr;
    }
    __syncthreads();
    const int64_t rs = (int64_t) n_head_kv * RB;   // bytes a cache row
    const int pr = prow[key];
    float s[GS];
#pragma unroll
    for (int h = 0; h < GS; ++h) s[h] = 0.0f;
    const uint8_t * kr = K + (int64_t) max(pr, 0) * rs + kvh * RB;   // masked keys: row 0, a valid row
    if constexpr (!Q8) {
        const uint4 * k4 = (const uint4 *) kr;
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < GS; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
    } else {
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[GS];
#pragma unroll
            for (int h = 0; h < GS; ++h) ps[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int h = 0; h < GS; ++h) ps[h] += qs[h][i] * f;
            }
#pragma unroll
            for (int h = 0; h < GS; ++h) s[h] += ps[h] * dd[u];
        }
    }
#pragma unroll
    for (int h = 0; h < GS; ++h) {
        s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
    }
    if (part8 == 0)
#pragma unroll
        for (int h = 0; h < GS; ++h) sc[h][key] = pr >= 0 ? s[h] * scale : -INFINITY;
    __syncthreads();
    if (t < 32 * GS) {   // the chunk's softmax statistics: half a wave a head
        const int h = t >> 5, k = t & 31;
        const float x = sc[h][k];
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        sc[h][k] = e;
        if (k == 0) { ml[h][0] = mx; ml[h][1] = sum; }
    }
    __syncthreads();
    float acc[GS];
#pragma unroll
    for (int h = 0; h < GS; ++h) acc[h] = 0.0f;
    if constexpr (!Q8) {
        __half vh[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = ((const __half *) (V + (int64_t) max(prow[k], 0) * rs + kvh * RB))[t];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int h = 0; h < GS; ++h) acc[h] += sc[h][k] * v;
        }
    } else {
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) max(prow[k], 0) * rs + kvh * RB;
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int h = 0; h < GS; ++h) acc[h] += sc[h][k] * v;
        }
    }
    const int nch = gridDim.z;
    float * pa = part + (int64_t) ch * rows * HD;
    float * pm = part + (int64_t) nch * rows * HD + (int64_t) ch * rows * 2;
    const int r0 = qq * n_head + kvh * G + hp * GS;
#pragma unroll
    for (int h = 0; h < GS; ++h) pa[(int64_t) (r0 + h) * HD + t] = acc[h];
    if (t < GS) { pm[(r0 + t) * 2] = ml[t][0]; pm[(r0 + t) * 2 + 1] = ml[t][1]; }
}

// QSA selected-block attention over ROTOR4 K/V rows (D = 256, 144 B/head: 128 B u4 codes + 16 B hdr[4]),
// with optional fp16 sink rows (logical token < n_sink) in kf_sink / vf_sink.
// Reads rotated Q and 144-byte ROTOR4 rows from VRAM KV or G9_KV_HOST ring/cache slots; writes k_attn_combine partials.
template <int G>
__global__ void __launch_bounds__(256) k_attn_sel_rotor4(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
        const uint16_t * __restrict__ kf_sink, const uint16_t * __restrict__ vf_sink, int n_sink, int n_recent, int n_ring, QInt<&Q4Step::past> qpos0_,
        const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map, QInt<&Q4Step::hcb> hcb_, int Wb,
        float * __restrict__ part, int n_head_kv, int rows, float scale, int n_head) {
    const int hcb = hcb_.get();
    constexpr int HD = 256, RB = 144;
    __shared__ float qs[G][HD], sc[G][32], ml[G][2];
    __shared__ int prow[32], ptok[32];
    const int kvh = blockIdx.x, ch = blockIdx.y, qq = blockIdx.z, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    const int qpos = qpos0_.get() + qq;
    const int rcut = (n_ring > 0 && n_recent > 0) ? (qpos - n_recent + 1) : (qpos + 1);
    const float * qp = q + (int64_t) qq * n_head * HD;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = qp[kvh * G * HD + i];
    if (t < 32) {
        const int * ls = sel + (int64_t) qq * ldsel;
        const int nf = ls[KB], c = ch * 32 + t, e = c >> 2, r = c & 3;
        int id = -1;
        if (e < nf) id = ls[e];
        else if (e == nf && r < ls[KB + 2]) id = ls[KB + 1];
        int pr = -1, tk = -1;
        if (id >= 0) { pr = (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r; tk = id * 4 + r; }
        prow[t] = pr;
        ptok[t] = tk;
    }
    __syncthreads();
    const int64_t rs = (int64_t) n_head_kv * RB;   // bytes a cache row
    const int pr = prow[key], tk = ptok[key];
    float s[G];
#pragma unroll
    for (int h = 0; h < G; ++h) s[h] = 0.0f;
    const int kwrow = (!kf_sink || tk < 0) ? -1 : (tk < n_sink ? tk : (tk >= rcut ? n_sink + (tk % n_ring) : -1));
    if (kwrow >= 0) {
        const uint4 * k4 = (const uint4 *) (kf_sink + ((int64_t) kwrow * n_head_kv + kvh) * HD);
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
    } else {
        const uint8_t * kr = K + (int64_t) max(pr, 0) * rs + kvh * RB;   // masked keys: row 0, a valid row
        const uint4 kw = ((const uint4 *) kr)[part8];
        const uint32_t khdr = ((const uint32_t *) (kr + 128))[part8 >> 1];
        const float ks = kvr_h2f((uint16_t) khdr), kz = kvr_h2f((uint16_t) (khdr >> 16));
        const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = words[u];
            const int d0 = 32 * part8 + 8 * u;
            float kf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) kf[e] = fmaf(ks, (float) ((w >> (4 * e)) & 15u), kz);
#pragma unroll
            for (int h = 0; h < G; ++h) {
#pragma unroll
                for (int e = 0; e < 8; ++e) s[h] += qs[h][d0 + e] * kf[e];
            }
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
    }
    if (part8 == 0)
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h][key] = pr >= 0 ? s[h] * scale : -INFINITY;
    __syncthreads();
    if (t < 32 * G) {   // the chunk's softmax statistics: half a wave a head
        const int h = t >> 5, k = t & 31;
        const float x = sc[h][k];
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        sc[h][k] = e;
        if (k == 0) { ml[h][0] = mx; ml[h][1] = sum; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int vbyte = t >> 1, vsh = 4 * (t & 1), vgrp = t >> 6;
    const bool v_has_win = vf_sink && ((ptok[0] >= 0 && ptok[0] < n_sink) || (n_ring > 0 && n_recent > 0 && (ptok[31] >= rcut || ptok[0] >= rcut)));
    if (v_has_win) {
        for (int k = 0; k < 32; ++k) {
            const int ltk = ptok[k];
            const int vwrow = ltk < 0 ? -1 : (ltk < n_sink ? ltk : (ltk >= rcut ? n_sink + (ltk % n_ring) : -1));
            float v;
            if (vwrow >= 0) {
                v = kvr_h2f(vf_sink[((int64_t) vwrow * n_head_kv + kvh) * HD + t]);
            } else {
                const uint8_t * vr = V + (int64_t) max(prow[k], 0) * rs + kvh * RB;
                const uint32_t vh = ((const uint32_t *) (vr + 128))[vgrp];
                v = fmaf(kvr_h2f((uint16_t) vh), (float) ((vr[vbyte] >> vsh) & 15u), kvr_h2f((uint16_t) (vh >> 16)));
            }
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
    } else {
        for (int k0 = 0; k0 < 32; k0 += 8) {
            uint8_t vc[8]; uint32_t vhdr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t * vr = V + (int64_t) max(prow[k0 + j], 0) * rs + kvh * RB;
                vc[j] = vr[vbyte];
                vhdr[j] = ((const uint32_t *) (vr + 128))[vgrp];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = fmaf(kvr_h2f((uint16_t) vhdr[j]), (float) ((vc[j] >> vsh) & 15u), kvr_h2f((uint16_t) (vhdr[j] >> 16)));
#pragma unroll
                for (int h = 0; h < G; ++h) acc[h] += sc[h][k0 + j] * v;
            }
        }
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * rows * HD;
    float * pm = part + (int64_t) nch * rows * HD + (int64_t) ch * rows * 2;
    const int r0 = qq * n_head + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(int64_t) (r0 + h) * HD + t] = acc[h];
    if (t < G) { pm[(r0 + t) * 2] = ml[t][0]; pm[(r0 + t) * 2 + 1] = ml[t][1]; }
}

#include "qwen4_qsread.inc"

// k_qsa_topk with the row in registers (G9_QSA_FAST, below): the same picks in the same order.
// The picks are a set fixed by the scores (every score above the KB-th largest, then the highest-id ties), written
// ascending, so any exact select gives k_qsa_topk's bits. Thread t holds the cells t S .. t S + S - 1 (S = the row's
// length / 1024 rounded up to 4, at most QSA_TK2_C) in VGPRs: the row is read once instead of four times, and the picks
// are placed with one block scan instead of two for every 1024 cells. Rows of more than 1024 QSA_TK2_C blocks take qsa_topk.
#define QSA_TK2_C 32
template <bool AGG>
__global__ void __launch_bounds__(1024) k_qsa_topk2(const float * __restrict__ sc, int64_t ldsc, QInt<&Q4Step::past> t0_, int P, int KB,
                                                    int * __restrict__ sel, int ldsel) {
    const int t0 = t0_.get();
    constexpr int C = QSA_TK2_C;
    __shared__ int hist[2048], wsum[16], sh_d, sh_above;
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 63, w = t >> 6;
    const int tok = t0 + q, nv = (tok + 1) / P;
    const float * row = sc + (int64_t) q * ldsc;
    int * out = sel + (int64_t) q * ldsel;
    if (t == 0) { out[KB] = min(nv, KB); out[KB + 1] = nv; out[KB + 2] = (tok + 1) % P; }
    if (nv <= KB) { for (int j = t; j < nv; j += 1024) out[j] = j; return; }
    const int S = ((nv + 1023) / 1024 + 3) & ~3, j0 = t * S;   // this thread's cells j0 .. j0 + S - 1
    constexpr uint32_t NONE = 0xffffffffu;
    uint32_t u[C];
#pragma unroll
    for (int i = 0; i < C; i += 4) {
        if (i < S) {
            const int j = j0 + i;
            if (j + 3 < nv) {
                const float4 f = *(const float4 *) (row + j);
                u[i] = __float_as_uint(f.x) & 0x7fffffffu; u[i + 1] = __float_as_uint(f.y) & 0x7fffffffu;
                u[i + 2] = __float_as_uint(f.z) & 0x7fffffffu; u[i + 3] = __float_as_uint(f.w) & 0x7fffffffu;
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) u[i + e] = j + e < nv ? __float_as_uint(row[j + e]) & 0x7fffffffu : NONE;
            }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) u[i + e] = NONE;
        }
    }
    uint32_t prefix = 0, mask = 0;
    int need = KB, neq = 0;
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 1024;
        for (int i = t; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < C; ++i)
            if (u[i] != NONE && (u[i] & mask) == prefix) {
                // AGG (prompt groups): the lanes in the first active lane's bin add once. Scores can crowd a few bins
                // (bench_depth fill puts all of a row in one) and atomics on one LDS word serialize; decode and verify
                // (1-7 queries) go without.
                if (!AGG) { atomicAdd(&hist[(u[i] >> sh) & (nb - 1)], 1); continue; }
                const int b = (u[i] >> sh) & (nb - 1), lb = __builtin_amdgcn_readfirstlane(b);
                const unsigned long long m = __ballot(b == lb);
                if (b != lb) atomicAdd(&hist[b], 1);
                else if (lane == __ffsll((long long) m) - 1) atomicAdd(&hist[lb], (int) __popcll(m));
            }
        __syncthreads();
        // as k_qsa_topk: thread t owns the bins nb - per (t + 1) .. nb - per t - 1; inclusive prefix over t
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        int x = L;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
        if (lane == 63) wsum[w] = x;
        __syncthreads();
        int off = 0;
        for (int i = 0; i < w; ++i) off += wsum[i];
        const int pin = x + off, pex = pin - L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        neq = hist[d];
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    // prefix: the KB-th largest score's bits. Take every larger score and the last `need` of the neq equal ones (in j
    // order). Counts of this thread's larger (low 10 bits: fewer than KB <= 1023 in the whole row) and equal cells,
    // one exclusive scan over the block, then each pick's place: larger cells below it plus the ties taken below it.
    int gl = 0, el = 0;
#pragma unroll
    for (int i = 0; i < C; ++i) { gl += u[i] != NONE && u[i] > prefix; el += u[i] == prefix; }
    const int v = gl | el << 10;
    int x = v;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
    if (lane == 63) wsum[w] = x;
    __syncthreads();
    int off = 0;
    for (int i = 0; i < w; ++i) off += wsum[i];
    const int ex = x + off - v;
    int g = ex & 1023, e = ex >> 10;
    const int th = neq - need;   // ties of rank >= th are taken
#pragma unroll
    for (int i = 0; i < C; ++i) {
        if (u[i] == NONE) continue;
        if (u[i] > prefix) { out[g + max(0, e - th)] = j0 + i; ++g; }
        else if (u[i] == prefix) { if (e >= th) out[g + e - th] = j0 + i; ++e; }
    }
}

// G9_QSA_FAST (0: off [default on G9_GFX900]; 1: k_qs_score for 1..7 queries + k_qsa_topk2; 2: k_qs_score only, keeping qsa_topk).
// On 2x MI25 (gfx900, 75 W) at 50K context, our coalesced k_qsa_topk_r beats k_qsa_topk2 and k_qs_score regresses nt=3/5, so opt-in on gfx900.
static int qsa_fast() {
    static const int v = getenv("G9_QSA_FAST") ? atoi(getenv("G9_QSA_FAST")) :
#ifdef G9_GFX900
        0;
#else
        1;
#endif
    return v;
}
static void qsa_score_small(hipStream_t st, const float * qi, const __half * ip, float * sc, int64_t ldsc, int ng,
                            QInt<&Q4Step::past> t0, int nbm, int P, float scale) {
    if (ng == 1) k_qs_score<4, 1, 1><<<dim3((nbm + 63) / 64, 1), 64, 0, st>>>(qi, ip, sc, ldsc, ng, t0, P, scale);
    else if (ng == 2) k_qs_score<4, 2, 1><<<dim3((nbm + 63) / 64, 1), 64, 0, st>>>(qi, ip, sc, ldsc, ng, t0, P, scale);
    else if (ng == 5) k_qs_score<4, 5, 1><<<dim3((nbm + 63) / 64, 1), 64, 0, st>>>(qi, ip, sc, ldsc, ng, t0, P, scale);
    else k_qs_score<4, 4, 1><<<dim3((nbm + 63) / 64, (ng + 3) / 4), 64, 0, st>>>(qi, ip, sc, ldsc, ng, t0, P, scale);
}
static void qsa_topk_sel(hipStream_t st, int ng, const float * sc, int64_t ldsc, QInt<&Q4Step::past> t0, int nbm, int P, int KB, int * sel, int ldsel) {
    const bool fit = qsa_fast() == 1 && nbm <= 1024 * QSA_TK2_C && ldsc % 4 == 0;
    if (fit && ng >= 8) k_qsa_topk2<true><<<ng, 1024, 0, st>>>(sc, ldsc, t0, P, KB, sel, ldsel);
    else if (fit) k_qsa_topk2<false><<<ng, 1024, 0, st>>>(sc, ldsc, t0, P, KB, sel, ldsel);
    else qsa_topk(ng, sc, ldsc, t0, nbm, P, KB, sel, ldsel, st);
}
// G9_QSA_AUDIT=1 (testing only, slow): every selection step of a non-graph decode / verify / prompt group also runs
// k_qsa_score and k_qsa_topk and counts the scores and list entries that differ in any bit; stderr every 2000 groups.
static bool qsa_audit() { static const bool on = getenv("G9_QSA_AUDIT") && atoi(getenv("G9_QSA_AUDIT")) != 0; return on; }
__global__ void k_qsa_cmp_sc(const float * a, const float * b, int64_t ld, int t0, int P, unsigned long long * bad) {
    const int q = blockIdx.x, nv = (t0 + q + 1) / P;
    int n = 0;
    for (int j = threadIdx.x; j < nv; j += blockDim.x) n += __float_as_uint(a[q * ld + j]) != __float_as_uint(b[q * ld + j]);
    if (n) atomicAdd(bad, (unsigned long long) n);
}
__global__ void k_qsa_cmp_sel(const int * a, const int * b, int ld, int t0, int P, int KB, unsigned long long * bad) {
    const int q = blockIdx.x, nv = (t0 + q + 1) / P, m = min(nv, KB);
    int n = 0;
    for (int j = threadIdx.x; j < KB + 3; j += blockDim.x) if (j < m || j >= KB) n += a[q * ld + j] != b[q * ld + j];
    if (n) atomicAdd(bad, (unsigned long long) n);
}
struct QsaAudit {
    std::mutex mu;
    unsigned long long * cnt = nullptr;   // [0] scores, [1] list entries
    float * sc = nullptr; int * sel = nullptr;
    long calls = 0;
    void init() {
        std::lock_guard<std::mutex> lk(mu);
        if (cnt) return;
        G9_CK(hipMalloc(&cnt, 64)); G9_CK(hipMemset(cnt, 0, 64));
        G9_CK(hipMalloc(&sc, (size_t) 64 * 70000 * 4)); G9_CK(hipMalloc(&sel, (size_t) 64 * 4096 * 4));
    }
    void step(hipStream_t st, int dev) {
        if (++calls % 2000) return;
        unsigned long long h[2];
        G9_CK(hipMemcpyAsync(h, cnt, 16, hipMemcpyDeviceToHost, st)); G9_CK(hipStreamSynchronize(st));
        fprintf(stderr, "qsa audit (dev %d): %ld groups: %llu scores, %llu list entries differ\n", dev, calls, h[0], h[1]);
    }
};
static QsaAudit & qsa_audit_dev(int dev) { static QsaAudit a[16]; return a[dev & 15]; }

// host KV: the selected blocks below hcb of nq queries (one block of 1024 threads). Each distinct block once (need[id]
// = step marks it): a hit stamps its slot with step; a miss goes to the miss list. More distinct blocks than slots:
// st[3] = 1, nothing changed (the caller splits the queries). Then a slot for every miss: candidates from st[0] on,
// slots this step does not use (stamp != step), the old block's map entry dropped. st: [0] next candidate, [1] misses,
// [2] distinct blocks, [3] overflow. miss: ids [0, MM), slots [MM, 2 MM).
__global__ void __launch_bounds__(1024) k_kvh_prep(const int * __restrict__ sel, int ldsel, int KB, int nq, int * __restrict__ map,
        int * __restrict__ rev, int * __restrict__ stamp, int * __restrict__ need, QInt<&Q4Step::kstep> step_, QInt<&Q4Step::hcb> hcb_, int S, int * __restrict__ st,
        int * __restrict__ miss, int MM) {
    const int step = step_.get(), hcb = hcb_.get();
    const CodePf<26> cpf_(threadIdx.x, true);
    __shared__ int nm, nd, wsum[16];
    const int t = threadIdx.x;
    if (t == 0) { nm = 0; nd = 0; }
    __syncthreads();
    const int tot = nq * KB;
    for (int i = t; i < tot; i += 1024) {
        const int * ls = sel + (int64_t) (i / KB) * ldsel;
        const int e = i % KB;
        if (e >= ls[KB]) continue;
        const int id = ls[e];
        if (id >= hcb) continue;                              // in the ring
        if (atomicExch(&need[id], step) == step) continue;    // another entry has it
        atomicAdd(&nd, 1);
        const int s = map[id];
        if (s >= 0) stamp[s] = step;
        else { const int k = atomicAdd(&nm, 1); if (k < MM) miss[k] = id; }
    }
    __syncthreads();
    if (nd > S || nm > MM) { if (t == 0) { st[1] = 0; st[2] = nd; st[3] = 1; } return; }
    const int n = nm, rp = st[0];
    __syncthreads();
    int done = 0;
    for (int scanned = 0; done < n && scanned < S; scanned += 1024) {
        const int sl = (rp + scanned + t) % S;
        const bool ok = scanned + t < S && stamp[sl] != step;
        int tot2;
        const int m = done + qsa_scan(ok, wsum, &tot2);
        if (ok && m < n) {
            const int id = miss[m], old = rev[sl];
            if (old >= 0) map[old] = -1;
            rev[sl] = id; map[id] = sl; stamp[sl] = step; miss[MM + m] = sl;
            if (m == n - 1) st[0] = (sl + 1) % S;
        }
        done += tot2;
        __syncthreads();
    }
    if (t == 0) { st[1] = n; st[2] = nd; st[3] = 0; }
}

// host KV: copy the misses' rows (a block: 4 rows of every kv head, K and V) from host RAM into their cache slots.
// Grid any, 256 threads; blocks stride over st[1] misses.
__global__ void __launch_bounds__(256) k_kvh_fill(const uint8_t * __restrict__ hk, const uint8_t * __restrict__ hv, uint8_t * __restrict__ K,
        uint8_t * __restrict__ V, const int * __restrict__ st, const int * __restrict__ miss, int MM, int Wb, int BB) {
    const int n = st[1];
    for (int m = blockIdx.x; m < n; m += gridDim.x) {
        const int64_t src = (int64_t) miss[m] * BB, dst = (int64_t) (Wb + miss[MM + m]) * BB;
        for (int i = threadIdx.x; i < BB / 16; i += 256) {
            ((uint4 *) (K + dst))[i] = ((const uint4 *) (hk + src))[i];
            ((uint4 *) (V + dst))[i] = ((const uint4 *) (hv + src))[i];
        }
    }
}

// host KV: drop the cached blocks >= b0 (rewind) - their rows come from the ring again until they are copied back
__global__ void k_kvh_drop(int * __restrict__ map, int * __restrict__ rev, int S, int b0) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;
    const int id = rev[s];
    if (id >= b0) { map[id] = -1; rev[s] = -1; }
}

// blocks [j0, j1) are in the cache slots of their own number
__global__ void k_kvh_ident(int * __restrict__ map, int * __restrict__ rev, int j0, int j1) {
    const int j = j0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (j < j1) { map[j] = j; rev[j] = j; }
}

// ---------------------------------------------------------------- host side

// Host KV, the blocks below hc_ all in VRAM (G9_KVH_ID=0: off): while hc_ / P <= S, kvh_flush copies the rows it sends to the host into the
// cache slots too, block id in slot id, so every selected block is there and a step needs neither k_kvh_prep nor k_kvh_fill (nor a
// prompt group its wait for the overflow flag). Past S blocks the slots are k_kvh_prep's, from this full state on, until the
// sequence is cut to 0. By a slot state's first block map (kvh_swap moves it with the rest); absent: holds (an empty cache).
static bool kvh_id_on() { static const bool on = !getenv("G9_KVH_ID") || atoi(getenv("G9_KVH_ID")) != 0; return on; }
static std::mutex kvh_id_mu_;
static std::unordered_map<const void *, bool> kvh_id_;
static const void * kvh_id_key(const std::vector<DevBuf> & m) { for (auto & b : m) if (b.p) return b.p; return nullptr; }
static bool kvh_id(const std::vector<DevBuf> & m) {
    if (!kvh_id_on()) return false;
    std::lock_guard<std::mutex> l(kvh_id_mu_);
    auto it = kvh_id_.find(kvh_id_key(m));
    return it == kvh_id_.end() || it->second;
}
static void kvh_id_set(const std::vector<DevBuf> & m, bool v) { std::lock_guard<std::mutex> l(kvh_id_mu_); kvh_id_[kvh_id_key(m)] = v; }

bool Qwen35::qsa_kv_host_env() { const char * e = getenv("G9_KV_HOST"); return e && atoi(e) != 0; }
bool Qwen35::qsa_ip_q8_env() { const char * e = getenv("G9_QSA_IP_Q8"); return e && atoi(e) != 0; }

// ring rows a layer under host KV (H = half the ring: >= the longest token run of one pass + the copy lag)
int Qwen35::qsa_half(const QwenOptions & o) {
    const int pc = getenv("G9_PCHUNK") ? atoi(getenv("G9_PCHUNK")) : o.prefill_chunk;
    const int run = std::max({pc, (int) NMAX, (int) BMAX}) + QSA_LAG;
    return std::max(2048, (run + 3) / 4 * 4);
}
int Qwen35::qsa_slots() {
    static const int s = [] {
        const int def = std::max(8192, (int) NMAX * 512);   // 12288: a block a (query, selection): no pass of NMAX columns needs a look at the flags (kvh_get)
        const char * e = getenv("G9_KV_SLOTS");
        if (!e || !*e) return def;
        if (!strcmp(e, "auto")) {
            size_t free_b = 0, tot_b = 0;
            if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess && free_b < (size_t) 2 * (1ULL << 30)) {
                fprintf(stderr, "qwen4: G9_KV_SLOTS=auto: %.2f GiB VRAM free (< 2.00 GiB), sizing host-KV cache to 4096 blocks\n",
                        free_b / (double) (1ULL << 30));
                return 4096;
            }
            fprintf(stderr, "qwen4: G9_KV_SLOTS=auto: %.2f GiB VRAM free (>= 2.00 GiB), sizing host-KV cache to %d blocks\n",
                    free_b / (double) (1ULL << 30), def);
            return def;
        }
        return std::max(2048, atoi(e));
    }();
    return s;
}
int Qwen35::qsa_group() { static const int g = getenv("G9_QSA_QG") ? std::max((int) NMAX, atoi(getenv("G9_QSA_QG"))) : 64; return g; }

// G9_QSA_RD: queries a launch of the prompt attention without partials (qwen4_qsread.inc); 0: k_attn_sel + k_attn_combine.
// 0 with a q8_0 or rotor4 KV; host KV keeps groups of QG (its cache slots are planned a group)
int Qwen35::qsa_read_group() const {
    static const int g = getenv("G9_QSA_RD") ? std::max(0, atoi(getenv("G9_QSA_RD"))) : 512;
    return kvq8_ || kv_rotor_ || g == 0 ? 0 : kvh_ ? qsa_group() : std::max(g, qsa_group());
}

// rows of an attention layer's K / V buffers: n_ctx, or (host KV) the ring and the cache slots
size_t Qwen35::qsa_kv_rows(const QwenConfig & c, const QwenOptions & o) {
    if (!(c.qwen4 && c.idx_pool > 0 && (o.kv_host || qsa_kv_host_env()))) return (size_t) o.n_ctx;
    return (size_t) 2 * qsa_half(o) + (size_t) c.idx_pool * qsa_slots();
}

// constructor part (qwen4): the indexer cache, the selection buffers and the host KV
void Qwen35::qsa_init(const QwenOptions & o, size_t NB) {
    const QwenConfig & c = c_;
    const int nl = (int) kv_k_.size(), P = c.idx_pool, DI = c.idx_dim;
    const int lim = c.idx_topk + P - 1;
    qsa_on_ = o.n_ctx > lim && !qsa_dense_ && !(getenv("G9_QSA") && atoi(getenv("G9_QSA")) == 0);
    kvh_ = qsa_on_ && (o.kv_host || qsa_kv_host_env());
    if (!qsa_on_ && (o.kv_host || qsa_kv_host_env()))
        fprintf(stderr, "qwen4: host KV off (context %d fits the dense-exact range, or G9_QSA=0)\n", o.n_ctx);
    if (qsa_on_) idx_on_ = true;
    if (!idx_on_) return;
    qsa_ip_q8_ = qsa_ip_q8_env();
    if (qsa_ip_q8_ && DI != 128) throw std::runtime_error("qwen4: G9_QSA_IP_Q8=1 requires idx_dim 128");
    qsa_kb_ = c.idx_topk / P;
    qsa_H_ = kvh_ ? qsa_half(o) : 0;
    qsa_W_ = kvh_ ? 2 * qsa_H_ : o.n_ctx;
    qsa_S_ = kvh_ ? qsa_slots() : 0;
    const size_t nblk = (size_t) o.n_ctx / P + 1;
    const size_t ip_rb = qsa_ip_q8_ ? Q4_IP_Q8_BYTES : (size_t) DI * 2;
    int n_attn_cnt = 0;
    for (int il = 0; il < nl; ++il) if (kv_k_[il].n) ++n_attn_cnt;
    size_t free_b = 0, tot_b = 0;
    G9_CK(hipMemGetInfo(&free_b, &tot_b));
    const size_t ip_tot = q4_ip_total_bytes(n_attn_cnt, o.reader ? 1 : o.n_ctx, P, DI, qsa_ip_q8_);
    const Q4VramTightCfg vcfg = Q4VramTightCfg::from_env();
    qsa_ip_host_ = !o.reader && q4_should_use_ip_host(vcfg.ip_host, kvh_, free_b, ip_tot);
    for (int il = 0; il < nl; ++il)
        if (kv_k_[il].n) {
            DevScope ds(owner(il));
            ik_[il].alloc((size_t) (o.reader ? 1 : qsa_W_) * DI * 2);    // raw keys: a ring of qsa_W_ rows (n_ctx without host KV)
            if (!qsa_ip_host_) ip_[il].alloc((o.reader ? 64 : q4_ip_rows(nblk)) * ip_rb);
        }
    if (qsa_ip_host_) {
        const size_t ip_host_b = qsa_ip_alloc_host(o.n_ctx, hip_, ip_);
        if (!ts_rank_)
            fprintf(stderr, "qwen4: G9_QSA_IP_HOST=1: pooled indexer keys in zero-copy mapped host RAM (%.1f MiB host RAM, saved %.1f MiB/card VRAM; free before %.2f GiB)\n",
                    ip_host_b / (1024.0 * 1024.0), ip_host_b / (1024.0 * 1024.0), free_b / (double) (1ULL << 30));
    }
    if (qsa_ip_q8_ && !o.reader && !ts_rank_)
        fprintf(stderr, "qwen4: G9_QSA_IP_Q8=1 active (%zu B/block pooled indexer keys, %.2fx vs f16%s)\n",
                ip_rb, (double) (DI * 2) / (double) ip_rb, qsa_ip_host_ ? ", host-mapped" : "");
    if (!qsa_on_) return;
    if (c.idx_heads != 4 || DI != 128 || c.n_head / c.n_head_kv != 8 || c.head_dim != 256 || P != 4)
        throw std::runtime_error("qwen4: QSA kernels built for 4 indexer heads x 128, gqa 8, head dim 256, blocks of 4");
    const int QG = qsa_group();
    qsa_ldsc_ = (int64_t) ((nblk + 63) / 64 * 64);
    qsa_ldsel_ = qsa_kb_ + 4;
    const int AG = qsa_read_group();
    if (!qir_.aliased)   qir_.alloc(NB * c.idx_heads * DI * 4);
    if (!qiq_.aliased)   qiq_.alloc(NB * c.idx_heads * DI * 4);
    if (!qsc_.aliased)   qsc_.alloc((size_t) QG * qsa_ldsc_ * 4);
    if (!qsel_.aliased)  qsel_.alloc((size_t) std::max(QG, AG) * qsa_ldsel_ * 4);
    if (!qpart_.aliased) qpart_.alloc(std::max((size_t) QSA_NCH * QG * c.n_head * (c.head_dim + 2) * 4, (size_t) AG * c.n_head * QS_ROW * 4));
    if (!kvh_) return;
    const auto t0 = std::chrono::steady_clock::now();
    const size_t host = kvh_alloc(o.reader ? 1 : o.n_ctx);
    kneed_.alloc(nblk * 4);
    kst_.alloc(16 * 4);
    kmiss_.alloc((size_t) 2 * QG * qsa_kb_ * 4);
    G9_CK(hipHostMalloc((void **) &kflag_, 16 * 4, hipHostMallocDefault));
    if (!split_) kvh_reset();   // layer split: reset() does it once both cards' streams and scratch exist
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!o.reader) fprintf(stderr, "qwen4: host KV: %.1f GB host RAM a slot (%d ctx), VRAM ring %d rows + %d cached blocks a layer (%.2f s)\n",
            host / 1e9, o.n_ctx, qsa_W_, qsa_S_, s);
}

// Pages of this process pinned for good, as buffers registered with one io_uring (no I/O is done with it): Linux skips
// pinned pages when it compacts memory, so the driver has no reason to stop the GPU. mlock does not do that: it only keeps
// pages from being swapped. Counts against the memlock limit. G9_KV_HOST_PIN=0: off.
struct PagePins {
    static constexpr unsigned NR = 16384;          // the most buffers a ring takes
    static constexpr size_t MAX = (size_t) 1 << 30;   // the largest buffer
    int fd = -1, err = 0;
    unsigned next = 0;
    std::mutex mu;
    PagePins() {
        if (getenv("G9_KV_HOST_PIN") && atoi(getenv("G9_KV_HOST_PIN")) == 0) return;
        io_uring_params q = {};
        fd = (int) syscall(SYS_io_uring_setup, 4, &q);
        if (fd < 0) { err = errno; return; }
        io_uring_rsrc_register g = {};
        g.nr = NR; g.flags = IORING_RSRC_REGISTER_SPARSE;
        if (syscall(SYS_io_uring_register, fd, IORING_REGISTER_BUFFERS2, &g, (unsigned) sizeof g) < 0) { err = errno; ::close(fd); fd = -1; }
    }
    ~PagePins() { if (fd >= 0) ::close(fd); }
    // the first buffer number for [p, p + n), or -1: not pinned (err says why)
    int pin(void * p, size_t n) {
        std::lock_guard<std::mutex> lk(mu);
        const unsigned k = (unsigned) ((n + MAX - 1) / MAX), at = next;
        if (fd < 0 || next + k > NR) return -1;
        for (unsigned i = 0; i < k; ++i) {
            iovec v = {(uint8_t *) p + (size_t) i * MAX, std::min(MAX, n - (size_t) i * MAX)};
            if (!set(at + i, v)) { err = errno; drop(at, i); return -1; }
        }
        next += k;
        return (int) at;
    }
    void unpin(int at, size_t n) { std::lock_guard<std::mutex> lk(mu); drop((unsigned) at, (unsigned) ((n + MAX - 1) / MAX)); }
private:
    bool set(unsigned i, const iovec & v) {
        io_uring_rsrc_update2 u = {};
        u.offset = i; u.data = (uint64_t) (uintptr_t) &v; u.nr = 1;
        return syscall(SYS_io_uring_register, fd, IORING_REGISTER_BUFFERS_UPDATE, &u, (unsigned) sizeof u) == 1;
    }
    void drop(unsigned at, unsigned k) { const iovec none = {nullptr, 0}; for (unsigned i = 0; i < k; ++i) (void) set(at + i, none); }
};
static PagePins & page_pins() { static PagePins p; return p; }

// Host KV blocks: pinned driver memory while the pool for it has room, else pages of this process that the GPU may read,
// pinned when the system allows it (PagePins), else movable: Linux can move those, which stops the GPU for a moment.
struct KvhBlock { size_t n; int pin; };
static std::unordered_map<void *, KvhBlock> kvh_own_;   // the blocks outside the pool
static size_t kvh_mov_b_ = 0, kvh_pin_b_ = 0;           // of them: movable, pinned
static void * kvh_block(size_t n, bool both) {
    void * p = nullptr;
    const long long room = g9_pinned_room();
    static const bool force = getenv("G9_KV_HOST_MOVABLE") && atoi(getenv("G9_KV_HOST_MOVABLE"));
    if (!force && (room < 0 || room >= (long long) n + G9_PINNED_SPARE) &&
        hipHostMalloc(&p, n, both ? hipHostMallocPortable | hipHostMallocMapped : hipHostMallocDefault) == hipSuccess) return p;
    p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    const int pin = page_pins().pin(p, n);
    if (hipHostRegister(p, n, hipHostRegisterMapped | (both ? hipHostRegisterPortable : 0)) != hipSuccess) {
        if (pin >= 0) page_pins().unpin(pin, n);
        munmap(p, n);
        return nullptr;
    }
    kvh_own_[p] = {n, pin}; (pin >= 0 ? kvh_pin_b_ : kvh_mov_b_) += n;
    return p;
}
static void kvh_report() {   // once all slots have their rows
    if (kvh_pin_b_) fprintf(stderr, "qwen4: host KV: %.1f GB of it is outside the pool of pinned memory (half of the RAM, all cards and programs), pinned by the server itself\n", kvh_pin_b_ / 1e9);
    if (!kvh_mov_b_) return;
    const int e = page_pins().err;
    fprintf(stderr, "qwen4: host KV: %.1f GB of it is movable memory: the pool of pinned memory (half of the RAM, all cards and programs) is nearly full. "
        "Linux can move those pages, which pauses replies, at times for seconds. %s; a smaller --ctx or fewer slots fit the pool\n", kvh_mov_b_ / 1e9,
        e == ENOMEM ? "Start the container with --ulimit memlock=-1 and the server pins them itself"
        : e == EPERM || e == ENOSYS ? "The server could not pin them itself: io_uring is blocked here (--security-opt seccomp=unconfined, sysctl kernel.io_uring_disabled=0)"
        : "The server could not pin them itself");
}
static void kvh_free(void * p) {
    auto it = kvh_own_.find(p);
    if (it == kvh_own_.end()) { (void) hipHostFree(p); return; }
    const KvhBlock b = it->second;
    (void) hipHostUnregister(p);
    if (b.pin >= 0) page_pins().unpin(b.pin, b.n);
    munmap(p, b.n);
    (b.pin >= 0 ? kvh_pin_b_ : kvh_mov_b_) -= b.n;
    kvh_own_.erase(it);
}

size_t Qwen35::kvh_alloc(int n_ctx) {
    const QwenConfig & c = c_;
    const int nl = (int) kv_k_.size(), P = c.idx_pool, DI = c.idx_dim;
    const size_t nblk = (size_t) n_ctx / P + 1, rowb = (size_t) c.n_head_kv * kv_rb_;
    hk_.assign(nl, nullptr); hv_.assign(nl, nullptr); hik_.assign(nl, nullptr);
    hkd_.assign(nl, nullptr); hvd_.assign(nl, nullptr);
    kmap_.resize(nl); krev_.resize(nl); kstamp_.resize(nl);
    size_t host = 0;
    for (int il = 0; il < nl; ++il) {
        if (!kv_k_[il].n) continue;
        auto hal = [&](size_t n) {
            void * p = kvh_block(n, split_);   // split: both cards read it
            if (!p) throw std::runtime_error("qwen4: host KV: no host memory left for the GPU after " + std::to_string(host >> 20) + " MB: a smaller --ctx");
            host += n;
            return (uint8_t *) p;
        };
        hk_[il] = hal((size_t) n_ctx * rowb); hv_[il] = hal((size_t) n_ctx * rowb); hik_[il] = hal((size_t) n_ctx * DI * 2);
        DevScope ds(owner(il));   // layer split: the layer's tables on its card
        void * d = nullptr;
        G9_CK(hipHostGetDevicePointer(&d, hk_[il], 0)); hkd_[il] = (uint8_t *) d;
        G9_CK(hipHostGetDevicePointer(&d, hv_[il], 0)); hvd_[il] = (uint8_t *) d;
        kmap_[il].alloc(nblk * 4); krev_[il].alloc((size_t) qsa_S_ * 4); kstamp_[il].alloc((size_t) qsa_S_ * 4);
        G9_CK(hipMemset(kmap_[il].p, 0xff, kmap_[il].n));
        G9_CK(hipMemset(krev_[il].p, 0xff, krev_[il].n));
        G9_CK(hipMemset(kstamp_[il].p, 0xff, kstamp_[il].n));
    }
    kvh_id_set(kmap_, true);
    return host;
}

size_t Qwen35::qsa_ip_alloc_host(int n_ctx, std::vector<uint8_t *> & hip_vec, std::vector<Q4Buf> & ip_vec) {
    const QwenConfig & c = c_;
    const int nl = (int) kv_k_.size(), P = c.idx_pool, DI = c.idx_dim;
    const size_t nblk = (size_t) n_ctx / P + 1;
    const size_t ip_rb = qsa_ip_q8_ ? Q4_IP_Q8_BYTES : (size_t) DI * 2;
    const size_t ip_bytes = q4_ip_rows(nblk) * ip_rb;
    hip_vec.assign(nl, nullptr);
    ip_vec.resize(nl);
    size_t host = 0;
    for (int il = 0; il < nl; ++il) {
        if (!kv_k_[il].n) continue;
        void * p = kvh_block(ip_bytes, split_);
        if (!p) throw std::runtime_error("qwen4: G9_QSA_IP_HOST: no host memory left for pooled indexer keys after " + std::to_string(host >> 20) + " MB");
        memset(p, 0, ip_bytes);
        hip_vec[il] = (uint8_t *) p;
        DevScope ds(owner(il));
        void * d = nullptr;
        G9_CK(hipHostGetDevicePointer(&d, p, 0));
        ip_vec[il].alias((uint8_t *) d, 0, ip_bytes);
        host += ip_bytes;
    }
    return host;
}

void Qwen35::kvh_swap(SlotState & S) {
    std::swap(hk_, S.hk); std::swap(hv_, S.hv); std::swap(hik_, S.hik); std::swap(hkd_, S.hkd); std::swap(hvd_, S.hvd);
    std::swap(hip_, S.hip);
    std::swap(kmap_, S.kmap); std::swap(krev_, S.krev); std::swap(kstamp_, S.kstamp); std::swap(hc_, S.hc);
}

void Qwen35::qsa_free() {
    for (auto & S : park_) {   // the parked slots' host rows
        for (auto & b : S.ip) if (b.aliased) b.release();
        for (auto * p : S.hip) if (p) kvh_free(p);
        for (auto * p : S.hk) if (p) kvh_free(p);
        for (auto * p : S.hv) if (p) kvh_free(p);
        for (auto * p : S.hik) if (p) kvh_free(p);
        S.hip.clear(); S.hk.clear(); S.hv.clear(); S.hik.clear();
    }
    for (auto & b : ip_) if (b.aliased) b.release();
    for (auto * p : hip_) if (p) kvh_free(p);
    for (auto * p : hk_) if (p) kvh_free(p);
    for (auto * p : hv_) if (p) kvh_free(p);
    for (auto * p : hik_) if (p) kvh_free(p);
    if (kflag_) (void) hipHostFree(kflag_);
    hip_.clear(); hk_.clear(); hv_.clear(); hik_.clear(); kflag_ = nullptr;
}

void Qwen35::kvh_reset() {
    if (!kvh_) return;
    hc_ = 0;
    kvh_id_set(kmap_, true);
    for (size_t il = 0; il < kmap_.size(); ++il) {
        if (!kmap_[il].p) continue;
        hipStream_t s = lst((int) il);
        G9_CK(hipMemsetAsync(kmap_[il].p, 0xff, kmap_[il].n, s));
        G9_CK(hipMemsetAsync(krev_[il].p, 0xff, krev_[il].n, s));
        G9_CK(hipMemsetAsync(kstamp_[il].p, 0xff, kstamp_[il].n, s));
    }
    for (int side = 0; side < (split_ ? 2 : 1); ++side) {   // the scratch: each card's copy
        if (side) swap_side();
        G9_CK(hipMemsetAsync(kneed_.p, 0xff, kneed_.n, st_));
        G9_CK(hipMemsetAsync(kst_.p, 0, kst_.n, st_));
        if (side) swap_side();
    }
}

// host KV: copy the ring rows [hc_, hc_ + H) of every attention layer to host RAM once no pass rewrites them
void Qwen35::kvh_flush() {
    if (!kvh_) return;
    const size_t rowb = (size_t) c_.n_head_kv * kv_rb_, ib = (size_t) c_.idx_dim * 2;
    while (n_past_ - hc_ >= qsa_H_ + QSA_LAG) {
        const size_t r = (size_t) (hc_ % qsa_W_);
        const int P = c_.idx_pool;
        const bool held = kvh_id(kmap_), id = held && (hc_ + qsa_H_) / P <= qsa_S_;
        if (held && !id) kvh_id_set(kmap_, false);
        for (size_t il = 0; il < kv_k_.size(); ++il) {
            if (!hk_[il]) continue;
            hipStream_t s = lst((int) il);
            G9_CK(hipMemcpyAsync(hk_[il] + (size_t) hc_ * rowb, (uint8_t *) kv_k_[il].p + r * rowb, (size_t) qsa_H_ * rowb, hipMemcpyDeviceToHost, s));
            G9_CK(hipMemcpyAsync(hv_[il] + (size_t) hc_ * rowb, (uint8_t *) kv_v_[il].p + r * rowb, (size_t) qsa_H_ * rowb, hipMemcpyDeviceToHost, s));
            G9_CK(hipMemcpyAsync(hik_[il] + (size_t) hc_ * ib, (uint8_t *) ik_[il].p + r * ib, (size_t) qsa_H_ * ib, hipMemcpyDeviceToHost, s));
            if (!id) continue;
            DevScope ds(split_ ? owner((int) il) : -1);
            for (auto * b : {&kv_k_[il], &kv_v_[il]})   // slot s: rows W + P s ..
                G9_CK(hipMemcpyAsync((uint8_t *) b->p + (size_t) (qsa_W_ + hc_) * rowb, (uint8_t *) b->p + r * rowb, (size_t) qsa_H_ * rowb, hipMemcpyDeviceToDevice, s));
            k_kvh_ident<<<(qsa_H_ / P + 255) / 256, 256, 0, s>>>(kmap_[il].as<int>(), krev_[il].as<int>(), hc_ / P, (hc_ + qsa_H_) / P);
        }
        hc_ += qsa_H_;
    }
}

// host KV: the sequence was cut back to n rows (set_n_past / bench_depth): rows from hc_new = n rounded down to H
// come from the ring again (copied back from host RAM where the ring has moved on); cached blocks >= hc_new dropped
int Qwen35::rows_to_flush() const { return kvh_ ? hc_ + qsa_H_ + QSA_LAG - n_past_ : INT_MAX; }

void Qwen35::kvh_rewind(int n) {
    if (!kvh_) return;
    const int hn = std::max(0, (n - QSA_LAG) / qsa_H_ * qsa_H_);
    if (hn >= hc_) return;
    const size_t rowb = (size_t) c_.n_head_kv * kv_rb_, ib = (size_t) c_.idx_dim * 2;
    for (size_t il = 0; il < kv_k_.size(); ++il) {
        if (!hk_[il]) continue;
        hipStream_t s = lst((int) il);
        DevScope ds(split_ ? owner((int) il) : -1);   // the kernel launches on the layer's card
        // H divides W: a segment never wraps. Two segments at most (n < hn + H + LAG): a third would land on the first one's rows
        for (int r0 = hn; r0 < std::min(hc_, hn + qsa_W_); r0 += qsa_H_) {
            const size_t r = (size_t) (r0 % qsa_W_);
            G9_CK(hipMemcpyAsync((uint8_t *) kv_k_[il].p + r * rowb, hk_[il] + (size_t) r0 * rowb, (size_t) qsa_H_ * rowb, hipMemcpyHostToDevice, s));
            G9_CK(hipMemcpyAsync((uint8_t *) kv_v_[il].p + r * rowb, hv_[il] + (size_t) r0 * rowb, (size_t) qsa_H_ * rowb, hipMemcpyHostToDevice, s));
            G9_CK(hipMemcpyAsync((uint8_t *) ik_[il].p + r * ib, hik_[il] + (size_t) r0 * ib, (size_t) qsa_H_ * ib, hipMemcpyHostToDevice, s));
        }
        k_kvh_drop<<<(qsa_S_ + 255) / 256, 256, 0, s>>>(kmap_[il].as<int>(), krev_[il].as<int>(), qsa_S_, hn / c_.idx_pool);
    }
    hc_ = hn;
    if (hn == 0) kvh_id_set(kmap_, true);   // k_kvh_drop emptied the slots
    sync_both();
}

// bench_depth under QSA: n zero rows (K / V, raw and pooled indexer keys; host KV: host RAM too)
void Qwen35::qsa_bench_depth(int n) {
    for (size_t il = 0; il < ik_.size(); ++il) if (ik_[il].p) G9_CK(hipMemsetAsync(ik_[il].p, 0, ik_[il].n, lst((int) il)));
    if (!qsa_ip_host_) {
        for (size_t il = 0; il < ip_.size(); ++il) if (ip_[il].p) G9_CK(hipMemsetAsync(ip_[il].p, 0, ip_[il].n, lst((int) il)));
    }
    if (!kvh_ && !qsa_ip_host_) return;
    sync_both();
    if (qsa_ip_host_) {
        for (size_t il = 0; il < hip_.size(); ++il) if (hip_[il]) memset(hip_[il], 0, ip_[il].n);
    }
    if (!kvh_) return;
    const size_t rowb = (size_t) c_.n_head_kv * kv_rb_, ib = (size_t) c_.idx_dim * 2;
    for (size_t il = 0; il < kv_k_.size(); ++il) {
        if (!hk_[il]) continue;
        memset(hk_[il], 0, (size_t) n * rowb); memset(hv_[il], 0, (size_t) n * rowb); memset(hik_[il], 0, (size_t) n * ib);
    }
    kvh_reset();
    hc_ = std::max(0, (n - QSA_LAG) / qsa_H_ * qsa_H_);
    if (hc_) kvh_id_set(kmap_, false);
}

// host KV: the selected blocks of queries [a, a + n) of the current group into the cache. False: more distinct blocks
// than slots (nothing changed; the caller splits the queries). Checked on the host only when it can happen.
bool Qwen35::kvh_get(int il, int a, int n) {
    if (kvh_id(kmap_)) return true;
    const int KB = qsa_kb_, MM = qsa_group() * KB;
    const int * sel = qsel_.as<int>() + (size_t) a * qsa_ldsel_;
    ++kstep_;
    k_kvh_prep<<<1, 1024, 0, st_>>>(sel, qsa_ldsel_, KB, n, kmap_[il].as<int>(), krev_[il].as<int>(), kstamp_[il].as<int>(), kneed_.as<int>(),
                                    q4g_kstep(), q4g_hcb(), qsa_S_, kst_.as<int>(), kmiss_.as<int>(), MM);
    if ((size_t) n * KB > (size_t) qsa_S_) {
        G9_CK(hipMemcpyAsync(kflag_, kst_.p, 16, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        if (kflag_[3]) return false;
    }
    const int BB = c_.idx_pool * c_.n_head_kv * kv_rb_;
    k_kvh_fill<<<std::min(n * KB, 240), 256, 0, st_>>>(hkd_[il], hvd_[il], (uint8_t *) kv_k_[il].p, (uint8_t *) kv_v_[il].p, kst_.as<int>(),
                                                     kmiss_.as<int>(), MM, qsa_W_ / c_.idx_pool, BB);
    return true;
}

// attention of queries [a, a + n) of the group whose lists are in qsel_ (rows q_ / gate_ / ao_ from token qt0 + a)
static int attn_h() {
    static const int v = getenv("G9_ATTN_H") ? atoi(getenv("G9_ATTN_H")) :
#ifdef G9_GFX900
        0;
#else
        1;
#endif
    return v;
}
void Qwen35::qsa_attn_q(int il, int qt0, int a, int n, bool r8, int pbase, bool use_recent) {
    const QwenConfig & c = c_;
    if (kvh_ && !kvh_get(il, a, n)) {
        qsa_attn_q(il, qt0, a, n / 2, false, pbase, use_recent);
        qsa_attn_q(il, qt0, a + n / 2, n - n / 2, false, pbase, use_recent);
        return;
    }
    const int hd = c.head_dim, nh = c.n_head, rows = n * nh;
    const size_t qo = (size_t) (qt0 + a) * nh * hd;
    const int * sel = qsel_.as<int>() + (size_t) a * qsa_ldsel_;
    const int * map = kvh_ ? kmap_[il].as<int>() : nullptr;
    const QInt<&Q4Step::hcb> hcb = kvh_ ? q4g_hcb() : QInt<&Q4Step::hcb>(0);
    const int Wb = kvh_ ? qsa_W_ / c.idx_pool : 1;
    if (qsa_read_group() >= n && n > NMAX) {   // a prompt's: never in a decode graph
        const int hcb = kvh_ ? hc_ / c.idx_pool : 0;
        float * e = qpart_.as<float>(), * ml = e + (size_t) rows * QS_KEYS, * wd = ml + (size_t) rows * QS_LDC * 2;
        const uint8_t * K = (const uint8_t *) kv_k_[il].p, * V = (const uint8_t *) kv_v_[il].p;
        // G9_PF_ATT (default 1: k_qs_e2 / k_qs_v2, qwen4_qsread.inc; 0: k_qs_e<11> / k_qs_v<4>): the same 33 waves of 64 keys and 4 x 64 dims, same bits
        static const bool pfa = !getenv("G9_PF_ATT") || atoi(getenv("G9_PF_ATT")) != 0;
        if (pfa) k_qs_e2<1><<<dim3(QS_KEYS / 64, c.n_head_kv, n), 64, 0, st_>>>(q_.as<float>() + qo, K, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, ml, c.n_head_kv, nh, c.attn_scale);
        else k_qs_e<11><<<dim3(3, c.n_head_kv, n), 704, 0, st_>>>(q_.as<float>() + qo, K, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, ml, c.n_head_kv, nh, c.attn_scale);
        k_qs_w<<<rows, 64, 0, st_>>>(ml, wd);
        if (pfa) k_qs_v2<2><<<dim3(1, c.n_head_kv, n), 128, 0, st_>>>(V, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, wd, gate_.as<float>() + qo, ao_.as<float>() + qo, c.n_head_kv, nh);
        else k_qs_v<4><<<dim3(1, c.n_head_kv, n), 256, 0, st_>>>(V, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, e, wd, gate_.as<float>() + qo, ao_.as<float>() + qo, c.n_head_kv, nh);
        return;
    }
    const dim3 gr(c.n_head_kv, QSA_NCH, n);
    const uint8_t * Kp = (const uint8_t *) kv_k_[il].p, * Vp = (const uint8_t *) kv_v_[il].p;
    if (kv_rotor_) {
        const int nr = use_recent ? kvr_p_.n_recent : 0;
        const int nrg = use_recent ? kvr_p_.n_ring : 0;
        k_attn_sel_rotor4<8><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, kv_kf_[il].as<uint16_t>(), kv_vf_[il].as<uint16_t>(),
                                                  kvr_p_.n_sink, nr, nrg, q4g_v<&Q4Step::past>(qt0 + a, pbase + qt0 + a),
                                                  sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb,
                                                  qpart_.as<float>(), c.n_head_kv, rows, c.attn_scale, nh);
        attn_combine_nogate(st_, qpart_.as<float>(), ao_.as<float>() + qo, QSA_NCH, rows);
        q4_rotor4_unrot_gate(st_, ao_.as<float>() + qo, gate_.as<float>() + qo, nullptr, rows, 8, c.n_head_kv, kvr_seed(il), kvr_p_.n_stage);
        return;
    }
    if (kvq8_) {
        if (attn_h() > 0 && n <= 8) k_attn_sel_h<8, true, 4><<<dim3(c.n_head_kv * 2, n, QSA_NCH), 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb,
                                                       qpart_.as<float>(), c.n_head_kv, rows, c.attn_scale, nh);
        else k_attn_sel<8, true><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, qpart_.as<float>(),
                                                       c.n_head_kv, rows, c.attn_scale, nh);
    } else if (attn_h() > 0 && n <= 8) k_attn_sel_h<8, false, 4><<<dim3(c.n_head_kv * 2, n, QSA_NCH), 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb,
                                                  qpart_.as<float>(), c.n_head_kv, rows, c.attn_scale, nh);
    else k_attn_sel<8, false><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, qpart_.as<float>(),
                                                  c.n_head_kv, rows, c.attn_scale, nh);
    // Only a whole pass can publish q8_src_. Keep nondefault wide-row launch choices in attn_combine.
    if (r8 && (rows <= 48 || !getenv("G9_ATTN_CW"))) {
        q4_r8_combine(st_, qpart_.as<float>(), gate_.as<float>(), ao_.as<float>(), q8_.p, rows, Q4R8Chunks{{QSA_NCH}});
        q8_src_ = ao_.as<float>();
    } else attn_combine(st_, qpart_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, QSA_NCH, rows);
}

// layer_attn for the qwen4 attention layers once a token of the pass is past the dense-exact range (after the q / k / v
// matvecs). False: every token is in range (layer_attn's own path). Tokens before lim in a forward_n run decode()'s
// dense launch; a prefill chunk takes the selection for all its tokens (a token in range then selects every block).
bool Qwen35::q4_attn(int il, const int pos4[4], int nt, int pbase, bool r8) {
    const QwenConfig & c = c_;
    const int P = c.idx_pool, lim = c.idx_topk + P - 1;
    if (!qsa_on_ || pbase + nt <= lim) return false;
    const int E = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv, R = qsa_W_;
    const size_t rowb = (size_t) nkv * kv_rb_;
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    const float * qn = Vv(L(il, "attn_q_norm.weight")), * kn = Vv(L(il, "attn_k_norm.weight"));
    const bool dg = q4g_on();   // a decode graph's pass (t0 = 0, n = nt: it never wraps): the row and the position from the device
    auto prep = [&](int t0, int n) {   // tokens t0 .. t0 + n - 1 into ring rows (pbase + t0) % R ..
        const size_t r0 = dg ? 0 : (size_t) ((pbase + t0) % R);
        const int p4[4] = {dg ? 0 : pos4[0], dg ? 0 : pos4[1], dg ? 0 : pos4[2], dg ? 0 : pos4[3]};
        k_attn_prep<<<dim3(nh + nkv, n), hd, (hd + 8) * 4, st_>>>(qg_.as<float>() + (size_t) t0 * 2 * nh * hd, kk_.as<float>() + (size_t) t0 * nkv * hd,
            vv_.as<float>() + (size_t) t0 * nkv * hd, qn, kn, q_.as<float>() + (size_t) t0 * nh * hd, gate_.as<float>() + (size_t) t0 * nh * hd,
            (uint8_t *) kv_k_[il].p + r0 * rowb, (uint8_t *) kv_v_[il].p + r0 * rowb, nh, nkv, hd, c.eps, rp,
            p4[0] + t0, p4[1] + t0, p4[2] + t0, p4[3] + t0, kvq8_ ? 1 : 0, img_pos_ ? img_pos_ + 4 * t0 : nullptr,
            q4g_v<&Q4Step::row>(), q4g_v<&Q4Step::pos>());
    };
    const int n1 = std::min(nt, R - pbase % R);
    const bool q4_rot_recent = kv_rotor_ && nt <= (kvr_p_.n_ring - kvr_p_.n_recent);
    if (kv_rotor_) {
        k_attn_prep<<<dim3(nh + nkv, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
            qn, kn, q_.as<float>(), gate_.as<float>(), (uint8_t *) kk_.as<float>(), nullptr, nh, nkv, hd, c.eps, rp,
            dg ? 0 : pos4[0], dg ? 0 : pos4[1], dg ? 0 : pos4[2], dg ? 0 : pos4[3], 2, img_pos_,
            QInt<&Q4Step::row>(0), q4g_v<&Q4Step::pos>());
        q4_rotor4_store(st_, kk_.as<float>(), vv_.as<float>(), (uint8_t *) kv_k_[il].p, (uint8_t *) kv_v_[il].p,
                        kv_kf_[il].as<uint16_t>(), kv_vf_[il].as<uint16_t>(), kvr_p_.n_sink, kvr_p_.n_ring,
                        nt, nkv, kvr_seed(il), kvr_p_.n_stage, q4g_v<&Q4Step::past>(0, pbase), R);
        q4_rotor4_rot_q(st_, q_.as<float>(), nt * nh, nh / nkv, nkv, kvr_seed(il), kvr_p_.n_stage);
    } else if (!r8) {   // R8 has already prepared the full, non-wrapping span in layer_attn
        prep(0, n1);
        if (n1 < nt) prep(n1, nt - n1);
    }
    const int s0 = nt > NMAX ? 0 : std::max(0, lim - pbase);
    for (int tk = 0; tk < s0; ++tk) {   // decode()'s launch (layer_attn's per-token loop, gqa 8); rows 0 .. n_kv - 1 never wrap here
        const int n_kv = pbase + tk + 1;
        const size_t qo = (size_t) tk * nh * hd;
        const int CH = 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch()), nch = (n_kv + CH - 1) / CH;
        const dim3 gr(nkv, nch);
        if (kv_rotor_) {
            k_attn_split_rotor4<8><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p,
                                                        kv_kf_[il].as<uint16_t>(), kv_vf_[il].as<uint16_t>(), kvr_p_.n_sink,
                                                        q4_rot_recent ? kvr_p_.n_recent : 0, q4_rot_recent ? kvr_p_.n_ring : 0,
                                                        attn_part_.as<float>(), QInt<&Q4Step::past>(n_kv), nkv, CH, c.attn_scale, nh);
            attn_combine_nogate(st_, attn_part_.as<float>(), ao_.as<float>() + qo, nch, nh);
            q4_rotor4_unrot_gate(st_, ao_.as<float>() + qo, gate_.as<float>() + qo, nullptr, nh, 8, nkv, kvr_seed(il), kvr_p_.n_stage);
        } else if (kvq8_) {
            k_attn_split_q8<8><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const uint8_t *) kv_k_[il].p, (const uint8_t *) kv_v_[il].p,
                                                    attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh);
            attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nh);
        } else {
            k_attn_split<8><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, kv_k_[il].as<__half>(), kv_v_[il].as<__half>(), attn_part_.as<float>(),
                                                 n_kv, nkv, CH, c.attn_scale, nh);
            attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nh);
        }
    }
    const int nq = nt - s0, NHI = c.idx_heads, DI = c.idx_dim;
    if (!(m9_att_ & 2)) mv(L(il, "indexer.q_proj.weight"), xn_.as<float>() + (size_t) s0 * E, E, qir_.as<float>(), nq);   // BF16: mv_f32
    k_idx_q<<<dim3(NHI, nq), DI, 0, st_>>>(qir_.as<float>(), Vv(L(il, "indexer.q_norm.weight")), qiq_.as<float>(), NHI, c.eps, rp, q4g_v<&Q4Step::pos>(0, pos4[0] + s0), img_pos_ ? img_pos_ + 4 * s0 : nullptr);
    const int QG = qsa_group(), AG = std::max(QG, qsa_read_group());
    const float scale = 1.0f / sqrtf((float) DI);
    for (int a0 = 0; a0 < nq; a0 += AG) {
    const int na = std::min(AG, nq - a0);
    for (int g0 = a0; g0 < a0 + na; g0 += QG) {
        const int ng = std::min(QG, a0 + na - g0), t0h = pbase + s0 + g0, nbm = dg ? q4g_nblk() : (t0h + ng) / P;
        const auto t0 = q4g_v<&Q4Step::past>(g0, t0h);
        static const bool sg = !getenv("G9_QSA_SC") || atoi(getenv("G9_QSA_SC")) != 0;   // 0: k_qsa_score for prompts too
        if (qsa_ip_q8_) {
            if (sg && ng >= 8)
                k_qs_score_ip_q8<4, 4, 1><<<dim3((nbm + 63) / 64, (ng + 3) / 4), 64, 0, st_>>>(qiq_.as<float>() + (size_t) g0 * NHI * DI,
                    (const uint8_t *) ip_[il].p, qsc_.as<float>(), qsa_ldsc_, ng, t0, P, scale);
            else
                k_qsa_score_ip_q8<4><<<dim3((nbm + 255) / 256, (ng + QSA_QT - 1) / QSA_QT), 256, 0, st_>>>(qiq_.as<float>() + (size_t) g0 * NHI * DI,
                    (const uint8_t *) ip_[il].p, qsc_.as<float>(), qsa_ldsc_, ng, t0, P, scale);
        } else if (sg && ng >= 8)
            k_qs_score<4, 4, 1><<<dim3((nbm + 63) / 64, (ng + 3) / 4), 64, 0, st_>>>(qiq_.as<float>() + (size_t) g0 * NHI * DI,
                ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, ng, t0, P, scale);
        else if (sg && qsa_fast() > 0)
            qsa_score_small(st_, qiq_.as<float>() + (size_t) g0 * NHI * DI, ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, ng, t0, nbm, P, scale);
        else
            k_qsa_score<4><<<dim3((nbm + 255) / 256, (ng + QSA_QT - 1) / QSA_QT), 256, 0, st_>>>(qiq_.as<float>() + (size_t) g0 * NHI * DI,
            ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, ng, t0, P, scale);
        qsa_topk_sel(st_, ng, qsc_.as<float>(), qsa_ldsc_, t0, nbm, P, qsa_kb_, qsel_.as<int>() + (size_t) (g0 - a0) * qsa_ldsel_, qsa_ldsel_);
        if (qsa_audit() && !qsa_ip_q8_ && qsa_fast() > 0 && !dg && (int64_t) ng * qsa_ldsc_ <= (int64_t) 64 * 70000 && ng * qsa_ldsel_ <= 64 * 4096) {
            int dev = 0; G9_CK(hipGetDevice(&dev));
            QsaAudit & A = qsa_audit_dev(dev); A.init();
            k_qsa_score<4><<<dim3((nbm + 255) / 256, (ng + QSA_QT - 1) / QSA_QT), 256, 0, st_>>>(qiq_.as<float>() + (size_t) g0 * NHI * DI,
                ip_[il].as<__half>(), A.sc, qsa_ldsc_, ng, t0h, P, scale);
            k_qsa_cmp_sc<<<ng, 256, 0, st_>>>(qsc_.as<float>(), A.sc, qsa_ldsc_, t0h, P, A.cnt);
            k_qsa_topk<<<ng, 1024, 0, st_>>>(qsc_.as<float>(), qsa_ldsc_, t0h, P, qsa_kb_, A.sel, qsa_ldsel_);
            k_qsa_cmp_sel<<<ng, 256, 0, st_>>>(qsel_.as<int>() + (size_t) (g0 - a0) * qsa_ldsel_, A.sel, qsa_ldsel_, t0h, P, qsa_kb_, A.cnt + 1);
            A.step(st_, dev);
        }
    }
    qsa_attn_q(il, s0 + a0, 0, na, r8 && na == nt, pbase, q4_rot_recent);
    }
    out_attn(il, nt);
    return true;
}

// ---- Qwen4 Token-Tree Sparse QSA Kernels & Host Path (Wave 24 Track A) ----

// Indexer queries for a token tree: applies M-RoPE at pos0 + tr.depth[tk] (text: all 4 sectors equal).
__global__ void __launch_bounds__(128) k_idx_q_tree(const float * __restrict__ qr, const float * __restrict__ qn, float * __restrict__ qo,
                                                    int nh, float eps, RopeP rp, int pos0, Q4TreeDev tr, const Q4TreeMetaDev * __restrict__ tm = nullptr) {
    constexpr int DI = 128;
    __shared__ float sh[DI + 8];
    const int h = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    const int64_t o = ((int64_t) tk * nh + h) * DI;
    const float x = qr[o + t];
    float s = x * x;
#pragma unroll
    for (int k = 32; k > 0; k >>= 1) s += __shfl_xor(s, k, 64);
    if (t % 64 == 0) sh[DI + t / 64] = s;
    __syncthreads();
    s = sh[DI] + sh[DI + 1];
    const float xn = rsqrtf(s / DI + eps) * x * qn[t];
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;
        const int p = tm ? (tm->pos0 + (int) tm->tr.depth[tk]) : (pos0 + (int) tr.depth[tk]);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    qo[o + t] = r;
}

// Score all committed prefix pooled blocks j in [0, nb_pre) for every tree query q in [0, nq).
// Identical dot-product accumulation order as k_qsa_score / k_qsa_score_ip_q8.
template <int NH, bool IP_Q8>
__global__ void __launch_bounds__(256) k_qsa_score_pre(const float * __restrict__ qi, const uint8_t * __restrict__ ip, float * __restrict__ sc,
                                                       int64_t ldsc, int nq, int nb_pre, float scale, const Q4TreeMetaDev * __restrict__ tm = nullptr) {
    if (tm) nb_pre = tm->nb_pre;
    constexpr int DI = 128;
    __shared__ float qs[QSA_QT][NH * DI];
    const int qb = blockIdx.y * QSA_QT, j = blockIdx.x * 256 + threadIdx.x;
    const int nqt = min(QSA_QT, nq - qb);
    for (int i = threadIdx.x; i < nqt * NH * DI; i += 256) qs[i / (NH * DI)][i % (NH * DI)] = qi[(int64_t) qb * NH * DI + i];
    __syncthreads();
    if (j >= nb_pre) return;
    if constexpr (!IP_Q8) {
        __half2 k2[DI / 2];
        const uint4 * kp = (const uint4 *) ip;
#pragma unroll
        for (int u = 0; u < DI / 8; ++u) {
            const uint4 w = kp[q4_ipu(j, u)];
            const __half2 * h2 = (const __half2 *) &w;
#pragma unroll
            for (int e = 0; e < 4; ++e) k2[4 * u + e] = h2[e];
        }
        for (int q = 0; q < nqt; ++q) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                float d0 = 0.0f, d1 = 0.0f;
                const float * qh = qs[q] + h * DI;
#pragma unroll
                for (int e = 0; e < DI / 2; ++e) {
                    const float2 f = __half22float2(k2[e]);
                    d0 += qh[2 * e] * f.x;
                    d1 += qh[2 * e + 1] * f.y;
                }
                s += fmaxf(d0 + d1, 0.0f);
            }
            sc[(int64_t) (qb + q) * ldsc + j] = s * scale;
        }
    } else {
        const uint4 * kp = (const uint4 *) ip;
        uint4 kw[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) kw[u] = kp[q4_ipq8_u16_off(j, u)];
        const __half * ks = (const __half *) (ip + q4_ipq8_scale_off(j));
        const float kscale[4] = {__half2float(ks[0]), __half2float(ks[1]), __half2float(ks[2]), __half2float(ks[3])};
        for (int q = 0; q < nqt; ++q) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                float dot = 0.0f;
                const float * qh = qs[q] + h * DI;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int u = 2 * g + p;
                        const int8_t * kv = (const int8_t *) &kw[u];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            d0 += qh[16 * u + 2 * e]     * (float) kv[2 * e];
                            d1 += qh[16 * u + 2 * e + 1] * (float) kv[2 * e + 1];
                        }
                    }
                    dot += (d0 + d1) * kscale[g];
                }
                s += fmaxf(dot, 0.0f);
            }
            sc[(int64_t) (qb + q) * ldsc + j] = s * scale;
        }
    }
}

// Transiently pool & score path-local complete QSA blocks j = nb_pre + blockIdx.x (0..3) for tree query q = blockIdx.y
// without mutating ip_. Uses exact k_idx_pool / k_qsa_pool_ip_q8 and k_qsa_score / k_qsa_score_ip_q8 math & order.
template <int NH, bool IP_Q8>
__global__ void __launch_bounds__(128) k_idx_pool_score_tree(const float * __restrict__ qi, const __half * __restrict__ ik,
        const float * __restrict__ kn, float * __restrict__ sc, int64_t ldsc, Q4TreeDev tr, int pbase, int pos_off,
        int P, int R, float eps, RopeP rp, float scale, const int * __restrict__ pool_pos, const Q4TreeMetaDev * __restrict__ tm = nullptr) {
    constexpr int DI = 128;
    const int q = blockIdx.y, t = threadIdx.x;
    if (tm) { pbase = tm->pbase; pos_off = tm->pos_off; }
    const int q_depth = tm ? (int) tm->tr.depth[q] : (int) tr.depth[q];
    const int nb_pre = pbase / P;
    const int nv_q = (pbase + q_depth + 1) / P;
    const int j = nb_pre + (int) blockIdx.x;
    if (j >= nv_q) return;
    __shared__ float sh[DI + 8], sh_sc[4];
    __shared__ int8_t spath[16];
    if (t == 0) {
        const uint16_t mask = tm ? tm->tr.anc_mask[q] : tr.anc_mask[q];
        int k = 0;
        for (int c = 0; c < 16; ++c) if ((mask >> c) & 1u) spath[k++] = (int8_t) c;
    }
    __syncthreads();
    float m = 0.0f;
    for (int r = 0; r < P; ++r) {
        const int ltok = j * P + r;
        const int phys = ltok < pbase ? ltok : (pbase + (int) spath[ltok - pbase]);
        m += __half2float(ik[(int64_t) (phys % R) * DI + t]);
    }
    m *= 1.0f / (float) P;
    float s = m * m;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (t % 64 == 0) sh[DI + t / 64] = s;
    __syncthreads();
    s = sh[DI] + sh[DI + 1];
    const float xn = rsqrtf(s / DI + eps) * m * kn[t];
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2, p0 = j * P + pos_off;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;
        const int p = q4_index_position(pool_pos && j * P < pbase ? pool_pos + 4 * j : nullptr, p0, i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    if constexpr (!IP_Q8) {
        sh[t] = __half2float(__float2half(r));
    } else {
        float amax = fabsf(r);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 64));
        const __half hscale = __float2half(amax / 127.0f);
        const float fscale = __half2float(hscale);
        const float inv = fscale > 0.0f ? 1.0f / fscale : 0.0f;
        const int8_t qv = (int8_t) fminf(fmaxf(rintf(r * inv), -127.0f), 127.0f);
        sh[t] = (float) qv;
        if ((t & 31) == 0) sh_sc[t >> 5] = fscale;
    }
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        const float * qbase = qi + (int64_t) q * NH * DI;
        if constexpr (!IP_Q8) {
            for (int h = 0; h < NH; ++h) {
                float d0 = 0.0f, d1 = 0.0f;
                const float * qh = qbase + h * DI;
                for (int e = 0; e < DI / 2; ++e) {
                    d0 += qh[2 * e] * sh[2 * e];
                    d1 += qh[2 * e + 1] * sh[2 * e + 1];
                }
                tot += fmaxf(d0 + d1, 0.0f);
            }
        } else {
            for (int h = 0; h < NH; ++h) {
                float dot = 0.0f;
                const float * qh = qbase + h * DI;
                for (int g = 0; g < 4; ++g) {
                    float d0 = 0.0f, d1 = 0.0f;
                    for (int e = 0; e < 16; ++e) {
                        d0 += qh[32 * g + 2 * e]     * sh[32 * g + 2 * e];
                        d1 += qh[32 * g + 2 * e + 1] * sh[32 * g + 2 * e + 1];
                    }
                    dot += (d0 + d1) * sh_sc[g];
                }
                tot += fmaxf(dot, 0.0f);
            }
        }
        sc[(int64_t) q * ldsc + j] = tot * scale;
    }
}

// Top-KB block selection for tree queries: identical 3-pass radix select & tie-break to k_qsa_topk,
// using each node's logical token index tok = pbase + tr.depth[q].
__global__ void __launch_bounds__(1024) k_qsa_topk_tree(const float * __restrict__ sc, int64_t ldsc, int pbase, Q4TreeDev tr,
                                                        int P, int KB, int * __restrict__ sel, int ldsel, const Q4TreeMetaDev * __restrict__ tm = nullptr) {
    __shared__ int hist[2048], wsum[16], sh_d, sh_above;
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 63, w = t >> 6;
    const int pb = tm ? tm->pbase : pbase;
    const int qd = tm ? (int) tm->tr.depth[q] : (int) tr.depth[q];
    const int tok = pb + qd, nv = (tok + 1) / P;
    const float * row = sc + (int64_t) q * ldsc;
    int * out = sel + (int64_t) q * ldsel;
    if (t == 0) { out[KB] = min(nv, KB); out[KB + 1] = nv; out[KB + 2] = (tok + 1) % P; }
    if (nv <= KB) { for (int j = t; j < nv; j += 1024) out[j] = j; return; }
    uint32_t prefix = 0, mask = 0;
    int need = KB, neq = 0;
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 1024;
        for (int i = t; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int j = t; j < nv; j += 1024) {
            const uint32_t u = __float_as_uint(row[j]) & 0x7fffffffu;
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> sh) & (nb - 1)], 1);
        }
        __syncthreads();
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        int x = L;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
        if (lane == 63) wsum[w] = x;
        __syncthreads();
        int off = 0;
        for (int i = 0; i < w; ++i) off += wsum[i];
        const int pin = x + off, pex = pin - L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        neq = hist[d];
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    int base = 0, ebase = 0;
    for (int j0 = 0; j0 < nv; j0 += 1024) {
        const int j = j0 + t;
        bool gt = false, eq = false;
        if (j < nv) { const uint32_t u = __float_as_uint(row[j]) & 0x7fffffffu; gt = u > prefix; eq = u == prefix; }
        int teq, ttk;
        const int xe = qsa_scan(eq, wsum, &teq);
        const bool take = gt || (eq && ebase + xe >= neq - need);
        const int xt = qsa_scan(take, wsum, &ttk);
        if (take) out[base + xt] = j;
        base += ttk; ebase += teq;
    }
}

// Sparse QSA split attention for a token tree (f16 / q8_0, VRAM or host-KV ring+cache).
// Committed blocks id < nb_pre map identically to k_attn_sel; path-local blocks & tail (id >= nb_pre)
// resolve ancestor rows via spath extracted from tr.anc_mask[q_off + qq].
template <int G, bool Q8>
__global__ void __launch_bounds__(256) k_attn_sel_tree(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
        const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map, int hcb, int Wb,
        Q4TreeDev tr, int q_off, int pbase, int R, float * __restrict__ part, int n_head_kv, int rows, float scale, int n_head,
        const Q4TreeMetaDev * __restrict__ tm = nullptr) {
    constexpr int HD = 256, RB = Q8 ? 16 + HD : 2 * HD;
    __shared__ float qs[G][HD], sc[G][32], ml[G][2];
    __shared__ int prow[32];
    __shared__ int8_t spath[16];
    const int kvh = blockIdx.x, ch = blockIdx.y, qq = blockIdx.z, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    const int q_node = q_off + qq;
    if (tm) { pbase = tm->pbase; hcb = tm->hcb; }
    const int nb_pre = pbase / 4;
    const float * qp = q + (int64_t) qq * n_head * HD;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = qp[kvh * G * HD + i];
    if (t == 0) {
        const uint16_t mask = tm ? tm->tr.anc_mask[q_node] : tr.anc_mask[q_node];
        int k = 0;
        for (int c = 0; c < 16; ++c) if ((mask >> c) & 1u) spath[k++] = (int8_t) c;
    }
    __syncthreads();
    if (t < 32) {
        const int * ls = sel + (int64_t) qq * ldsel;
        const int nf = ls[KB], c = ch * 32 + t, e = c >> 2, r = c & 3;
        int id = -1;
        if (e < nf) id = ls[e];
        else if (e == nf && r < ls[KB + 2]) id = ls[KB + 1];
        int pr = -1;
        if (id >= 0) {
            if (id < nb_pre) {
                pr = (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
            } else {
                const int ltk = id * 4 + r;
                const int phys = ltk < pbase ? ltk : (pbase + (int) spath[ltk - pbase]);
                pr = phys % R;
            }
        }
        prow[t] = pr;
    }
    __syncthreads();
    const int64_t rs = (int64_t) n_head_kv * RB;
    const int pr = prow[key];
    float s[G];
#pragma unroll
    for (int h = 0; h < G; ++h) s[h] = 0.0f;
    const uint8_t * kr = K + (int64_t) max(pr, 0) * rs + kvh * RB;
    if constexpr (!Q8) {
        const uint4 * k4 = (const uint4 *) kr;
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
    } else {
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[G];
#pragma unroll
            for (int h = 0; h < G; ++h) ps[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int h = 0; h < G; ++h) ps[h] += qs[h][i] * f;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] += ps[h] * dd[u];
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
    }
    if (part8 == 0)
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h][key] = pr >= 0 ? s[h] * scale : -INFINITY;
    __syncthreads();
    if (t < 32 * G) {
        const int h = t >> 5, k = t & 31;
        const float x = sc[h][k];
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        sc[h][k] = e;
        if (k == 0) { ml[h][0] = mx; ml[h][1] = sum; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    if constexpr (!Q8) {
        __half vh[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) vh[k] = ((const __half *) (V + (int64_t) max(prow[k], 0) * rs + kvh * RB))[t];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vh[k]);
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
    } else {
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) max(prow[k], 0) * rs + kvh * RB;
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * rows * HD;
    float * pm = part + (int64_t) nch * rows * HD + (int64_t) ch * rows * 2;
    const int r0 = qq * n_head + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(int64_t) (r0 + h) * HD + t] = acc[h];
    if (t < G) { pm[(r0 + t) * 2] = ml[t][0]; pm[(r0 + t) * 2 + 1] = ml[t][1]; }
}

// Sparse QSA split attention for a token tree over ROTOR4 K/V + fp16 sink/recent ring.
template <int G>
__global__ void __launch_bounds__(256) k_attn_sel_rotor4_tree(const float * __restrict__ q, const uint8_t * __restrict__ K, const uint8_t * __restrict__ V,
        const uint16_t * __restrict__ kf_sink, const uint16_t * __restrict__ vf_sink, int n_sink, int n_recent, int n_ring,
        const int * __restrict__ sel, int ldsel, int KB, const int * __restrict__ map, int hcb, int Wb,
        Q4TreeDev tr, int q_off, int pbase, int R, float * __restrict__ part, int n_head_kv, int rows, float scale, int n_head,
        const Q4TreeMetaDev * __restrict__ tm = nullptr) {
    constexpr int HD = 256, RB = 144;
    __shared__ float qs[G][HD], sc[G][32], ml[G][2];
    __shared__ int prow[32], ptok_log[32], ptok_phys[32], sh_vwin;
    __shared__ int8_t spath[16];
    const int kvh = blockIdx.x, ch = blockIdx.y, qq = blockIdx.z, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    const int q_node = q_off + qq;
    if (tm) { pbase = tm->pbase; hcb = tm->hcb; }
    const int nb_pre = pbase / 4;
    const int qpos = pbase + (tm ? (int) tm->tr.depth[q_node] : (int) tr.depth[q_node]);
    const int rcut = (n_ring > 0 && n_recent > 0) ? (qpos - n_recent + 1) : (qpos + 1);
    const float * qp = q + (int64_t) qq * n_head * HD;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = qp[kvh * G * HD + i];
    if (t == 0) {
        const uint16_t mask = tm ? tm->tr.anc_mask[q_node] : tr.anc_mask[q_node];
        int k = 0;
        for (int c = 0; c < 16; ++c) if ((mask >> c) & 1u) spath[k++] = (int8_t) c;
    }
    __syncthreads();
    if (t < 32) {
        const int * ls = sel + (int64_t) qq * ldsel;
        const int nf = ls[KB], c = ch * 32 + t, e = c >> 2, r = c & 3;
        int id = -1;
        if (e < nf) id = ls[e];
        else if (e == nf && r < ls[KB + 2]) id = ls[KB + 1];
        int pr = -1, ltk = -1, phys = -1;
        if (id >= 0) {
            ltk = id * 4 + r;
            if (id < nb_pre) {
                pr = (!map ? id : id >= hcb ? id % Wb : Wb + map[id]) * 4 + r;
                phys = ltk;
            } else {
                phys = ltk < pbase ? ltk : (pbase + (int) spath[ltk - pbase]);
                pr = phys % R;
            }
        }
        prow[t] = pr;
        ptok_log[t] = ltk;
        ptok_phys[t] = phys;
        const bool in_win = ltk >= 0 && (ltk < n_sink || (n_ring > 0 && n_recent > 0 && ltk >= rcut));
        const unsigned long long bm = __ballot(in_win);
        if (t == 0) sh_vwin = bm != 0ull ? 1 : 0;
    }
    __syncthreads();
    const int64_t rs = (int64_t) n_head_kv * RB;
    const int pr = prow[key], ltk = ptok_log[key], phys = ptok_phys[key];
    float s[G];
#pragma unroll
    for (int h = 0; h < G; ++h) s[h] = 0.0f;
    int kwrow = -1;
    if (kf_sink && ltk >= 0) {
        if (ltk < pbase) kwrow = ltk < n_sink ? ltk : (ltk >= rcut ? n_sink + (ltk % n_ring) : -1);
        else if (ltk < n_sink || ltk >= rcut) kwrow = n_ring > 0 ? n_sink + (phys % n_ring) : (phys < n_sink ? phys : -1);
    }
    if (kwrow >= 0) {
        const uint4 * k4 = (const uint4 *) (kf_sink + ((int64_t) kwrow * n_head_kv + kvh) * HD);
        uint4 kw[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) kw[u] = k4[part8 + 8 * u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
    } else {
        const uint8_t * kr = K + (int64_t) max(pr, 0) * rs + kvh * RB;
        const uint4 kw = ((const uint4 *) kr)[part8];
        const uint32_t khdr = ((const uint32_t *) (kr + 128))[part8 >> 1];
        const float ks = kvr_h2f((uint16_t) khdr), kz = kvr_h2f((uint16_t) (khdr >> 16));
        const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = words[u];
            const int d0 = 32 * part8 + 8 * u;
            float kf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) kf[e] = fmaf(ks, (float) ((w >> (4 * e)) & 15u), kz);
#pragma unroll
            for (int h = 0; h < G; ++h) {
#pragma unroll
                for (int e = 0; e < 8; ++e) s[h] += qs[h][d0 + e] * kf[e];
            }
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
    }
    if (part8 == 0)
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h][key] = pr >= 0 ? s[h] * scale : -INFINITY;
    __syncthreads();
    if (t < 32 * G) {
        const int h = t >> 5, k = t & 31;
        const float x = sc[h][k];
        float mx = x;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
        const float e = x == -INFINITY ? 0.0f : expf(x - mx);
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
        sc[h][k] = e;
        if (k == 0) { ml[h][0] = mx; ml[h][1] = sum; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int vbyte = t >> 1, vsh = 4 * (t & 1), vgrp = t >> 6;
    const bool v_has_win = vf_sink && sh_vwin != 0;
    if (v_has_win) {
        for (int k = 0; k < 32; ++k) {
            const int ltk_v = ptok_log[k], phys_v = ptok_phys[k];
            int vwrow = -1;
            if (ltk_v >= 0) {
                if (ltk_v < pbase) vwrow = ltk_v < n_sink ? ltk_v : (ltk_v >= rcut ? n_sink + (ltk_v % n_ring) : -1);
                else if (ltk_v < n_sink || ltk_v >= rcut) vwrow = n_ring > 0 ? n_sink + (phys_v % n_ring) : (phys_v < n_sink ? phys_v : -1);
            }
            float v;
            if (vwrow >= 0) {
                v = kvr_h2f(vf_sink[((int64_t) vwrow * n_head_kv + kvh) * HD + t]);
            } else {
                const uint8_t * vr = V + (int64_t) max(prow[k], 0) * rs + kvh * RB;
                const uint32_t vh = ((const uint32_t *) (vr + 128))[vgrp];
                v = fmaf(kvr_h2f((uint16_t) vh), (float) ((vr[vbyte] >> vsh) & 15u), kvr_h2f((uint16_t) (vh >> 16)));
            }
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
        }
    } else {
        for (int k0 = 0; k0 < 32; k0 += 8) {
            uint8_t vc[8]; uint32_t vhdr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t * vr = V + (int64_t) max(prow[k0 + j], 0) * rs + kvh * RB;
                vc[j] = vr[vbyte];
                vhdr[j] = ((const uint32_t *) (vr + 128))[vgrp];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = fmaf(kvr_h2f((uint16_t) vhdr[j]), (float) ((vc[j] >> vsh) & 15u), kvr_h2f((uint16_t) (vhdr[j] >> 16)));
#pragma unroll
                for (int h = 0; h < G; ++h) acc[h] += sc[h][k0 + j] * v;
            }
        }
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * rows * HD;
    float * pm = part + (int64_t) nch * rows * HD + (int64_t) ch * rows * 2;
    const int r0 = qq * n_head + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(int64_t) (r0 + h) * HD + t] = acc[h];
    if (t < G) { pm[(r0 + t) * 2] = ml[t][0]; pm[(r0 + t) * 2 + 1] = ml[t][1]; }
}

bool Qwen35::q4_attn_tree_qsa(int il, const int pos4[4], int pbase, const Q4TreeSpec & tree) {
    const QwenConfig & c = c_;
    const int P = c.idx_pool, lim = c.idx_topk + P - 1;
    if (!qsa_on_ || pbase + tree.max_depth() < lim) return false;
    const bool dg = q4g_on();
    const int nt = tree.n, E = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv, R = qsa_W_;
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    const float * qn = Vv(L(il, "attn_q_norm.weight")), * kn = Vv(L(il, "attn_k_norm.weight"));
    const Q4TreeMetaDev * tm = dg ? d_tree_meta_.as<Q4TreeMetaDev>() : nullptr;
    const Q4TreeDev tr = dg ? Q4TreeDev{} : tree.to_dev();
    const int pos0_arg = dg ? 0 : pos4[0];
    const int pbase_arg = dg ? 0 : pbase;
    const int poff_arg = dg ? 0 : pos_off_;
    const bool q4_rot_recent = kv_rotor_ && nt <= (kvr_p_.n_ring - kvr_p_.n_recent);
    if (kv_rotor_) {
        k_attn_prep_tree<<<dim3(nh + nkv, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
            qn, kn, q_.as<float>(), gate_.as<float>(), (uint8_t *) kk_.as<float>(), nullptr,
            nh, nkv, hd, c.eps, rp, pos0_arg, 2, tr, pbase_arg, R, tm);
        q4_rotor4_store(st_, kk_.as<float>(), vv_.as<float>(), (uint8_t *) kv_k_[il].p, (uint8_t *) kv_v_[il].p,
                        kv_kf_[il].as<uint16_t>(), kv_vf_[il].as<uint16_t>(), kvr_p_.n_sink, kvr_p_.n_ring,
                        nt, nkv, kvr_seed(il), kvr_p_.n_stage, q4g_v<&Q4Step::past>(0, pbase), R);
        q4_rotor4_rot_q(st_, q_.as<float>(), nt * nh, nh / nkv, nkv, kvr_seed(il), kvr_p_.n_stage);
    } else {
        k_attn_prep_tree<<<dim3(nh + nkv, nt), hd, (hd + 8) * 4, st_>>>(qg_.as<float>(), kk_.as<float>(), vv_.as<float>(),
            qn, kn, q_.as<float>(), gate_.as<float>(), (uint8_t *) kv_k_[il].p, (uint8_t *) kv_v_[il].p,
            nh, nkv, hd, c.eps, rp, pos0_arg, kvq8_ ? 1 : 0, tr, pbase_arg, R, tm);
    }
    const int NHI = c.idx_heads, DI = c.idx_dim;
    if (!(m9_att_ & 2)) mv(L(il, "indexer.q_proj.weight"), xn_.as<float>(), E, qir_.as<float>(), nt);
    k_idx_q_tree<<<dim3(NHI, nt), DI, 0, st_>>>(qir_.as<float>(), Vv(L(il, "indexer.q_norm.weight")), qiq_.as<float>(), NHI, c.eps, rp, pos0_arg, tr, tm);
    const int nb_pre = pbase / P;
    const int nb_grid = dg ? q4g_nblk() : nb_pre;
    const float scale = 1.0f / sqrtf((float) DI);
    if (nb_grid > 0) {
        const dim3 gs((nb_grid + 255) / 256, (nt + QSA_QT - 1) / QSA_QT);
        if (qsa_ip_q8_) k_qsa_score_pre<4, true><<<gs, 256, 0, st_>>>(qiq_.as<float>(), (const uint8_t *) ip_[il].p, qsc_.as<float>(), qsa_ldsc_, nt, dg ? 0 : nb_pre, scale, tm);
        else k_qsa_score_pre<4, false><<<gs, 256, 0, st_>>>(qiq_.as<float>(), (const uint8_t *) ip_[il].p, qsc_.as<float>(), qsa_ldsc_, nt, dg ? 0 : nb_pre, scale, tm);
    }
    if (qsa_ip_q8_) {
        k_idx_pool_score_tree<4, true><<<dim3(4, nt), 128, 0, st_>>>(qiq_.as<float>(), ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")),
            qsc_.as<float>(), qsa_ldsc_, tr, pbase_arg, poff_arg, P, R, c.eps, rp, scale, dg ? nullptr : q4_pool_pos_.as<int>(), tm);
    } else {
        k_idx_pool_score_tree<4, false><<<dim3(4, nt), 128, 0, st_>>>(qiq_.as<float>(), ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")),
            qsc_.as<float>(), qsa_ldsc_, tr, pbase_arg, poff_arg, P, R, c.eps, rp, scale, dg ? nullptr : q4_pool_pos_.as<int>(), tm);
    }
    k_qsa_topk_tree<<<nt, 1024, 0, st_>>>(qsc_.as<float>(), qsa_ldsc_, pbase_arg, tr, P, qsa_kb_, qsel_.as<int>(), qsa_ldsel_, tm);
    const uint8_t * Kp = (const uint8_t *) kv_k_[il].p, * Vp = (const uint8_t *) kv_v_[il].p;
    const int * map = kvh_ ? kmap_[il].as<int>() : nullptr;
    const int hcb = dg ? 0 : (kvh_ ? hc_ / P : 0);
    const int Wb = kvh_ ? qsa_W_ / P : 1;
    std::function<void(int, int)> run_sel = [&](int a, int n) {
        if (kvh_ && !kvh_get(il, a, n)) {
            run_sel(a, n / 2);
            run_sel(a + n / 2, n - n / 2);
            return;
        }
        const int rows = n * nh;
        const size_t qo = (size_t) a * nh * hd;
        const int * sel = qsel_.as<int>() + (size_t) a * qsa_ldsel_;
        const dim3 gr(nkv, QSA_NCH, n);
        if (kv_rotor_) {
            const int nr = q4_rot_recent ? kvr_p_.n_recent : 0;
            const int nrg = q4_rot_recent ? kvr_p_.n_ring : 0;
            k_attn_sel_rotor4_tree<8><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, kv_kf_[il].as<uint16_t>(), kv_vf_[il].as<uint16_t>(),
                kvr_p_.n_sink, nr, nrg, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb, tr, a, pbase_arg, R, qpart_.as<float>(), nkv, rows, c.attn_scale, nh, tm);
            attn_combine_nogate(st_, qpart_.as<float>(), ao_.as<float>() + qo, QSA_NCH, rows);
            q4_rotor4_unrot_gate(st_, ao_.as<float>() + qo, gate_.as<float>() + qo, nullptr, rows, 8, nkv, kvr_seed(il), kvr_p_.n_stage);
        } else if (kvq8_) {
            k_attn_sel_tree<8, true><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb,
                tr, a, pbase_arg, R, qpart_.as<float>(), nkv, rows, c.attn_scale, nh, tm);
            attn_combine(st_, qpart_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, QSA_NCH, rows);
        } else {
            k_attn_sel_tree<8, false><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, Kp, Vp, sel, qsa_ldsel_, qsa_kb_, map, hcb, Wb,
                tr, a, pbase_arg, R, qpart_.as<float>(), nkv, rows, c.attn_scale, nh, tm);
            attn_combine(st_, qpart_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, QSA_NCH, rows);
        }
    };
    run_sel(0, nt);
    out_attn(il, nt);
    return true;
}
