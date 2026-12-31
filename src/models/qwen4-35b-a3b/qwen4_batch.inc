// qwen4exp decode_batch (ruby): one decode step for B (1..BMAX) slots, included at the end of qwen35.hip (inside namespace
// g9) after qwen4_host.inc. The trunk runs on B columns: embedding, hc mixers (hc_pre / hc_post), the PLE key / value
// matvecs and gate, the GDN / attention input and output matvecs, the fused MoE (q4_moe) and the lm head take all B
// columns in one launch each. Per column, on that column's slot (use_slot swaps the state buffers, O(1)): the PLE conv
// and history, the GDN head (conv window, recurrent state), the attention (KV cache, dense or QSA selection) and the
// indexer cache. Every per-column launch is decode()'s with the column's pointers, and the multi-column kernels give
// each column the same sums as one column, so a greedy request gives the same tokens alone or batched.

#include "qwen4_slots_qsa.inc"   // q4-slotsmax: the QSA selection kernels for B columns (generated copies)

// dense attention for B columns at once: the one-column kernels' bodies, a grid dimension over the columns (each
// column's own KV cache, length and position from the table), so the columns' small launches run side by side.
struct AttnBCol { uint8_t * kc, * vc; const __half * K, * V; int pos, n_kv, CH, nch; };
struct AttnBTab { AttnBCol c[24]; };   // decode_batch's B (<= BMAX) or forward_n's columns (<= NMAX)

__global__ void k_attn_prep_b(AttnBTab tab, const float * __restrict__ qg, const float * __restrict__ kin, const float * __restrict__ vin,
        const float * __restrict__ qn, const float * __restrict__ kn, float * __restrict__ qout, float * __restrict__ gate,
        int n_head, int n_head_kv, int hd, float eps, RopeP rp, int q8 = 0, bool bstep = false) {
    const int b = blockIdx.y;   // the body offsets its rows by blockIdx.y: undo it for the per-column cache rows and positions
    const int64_t rowb = (int64_t) n_head_kv * (q8 ? 16 + hd : 2 * hd);
    const int64_t back = (int64_t) b * rowb;
    const int64_t roff = bstep ? (int64_t) dint_base(g_q4_bstep.row[b]) * rowb : 0;
    const int p = (bstep ? dint_base(g_q4_bstep.pos[b]) : tab.c[b].pos) - b;
    attn_prep_body(qg, kin, vin, qn, kn, qout, gate, tab.c[b].kc + roff - back, tab.c[b].vc + roff - back, n_head, n_head_kv, hd, eps, rp, p, p, p, p, q8, nullptr);
}

template <int G>
__global__ void __launch_bounds__(256) k_attn_split_b(AttnBTab tab, const float * __restrict__ q, float * __restrict__ part,
        int64_t qs, int64_t ps, int n_head_kv, float scale, int n_head, QInt<&Q4Step::past> past = 0, bool bstep = false) {   // past: added to every column's n_kv
    const CodePf<156> cpf_(threadIdx.x, blockIdx.y == 0 && blockIdx.z == 0);
    const int b = blockIdx.z, ch = blockIdx.y;
    const AttnBCol & c = tab.c[b];
    if (ch >= c.nch) return;
    const int n_kv = bstep ? dint_base(g_q4_bstep.past[b]) + 1 : c.n_kv + past.get();
    attn_split_body<G>(q + b * qs, c.K, c.V, part + b * ps, n_kv, n_head_kv, c.CH, scale, n_head, blockIdx.x, ch, c.nch);
}

__global__ void __launch_bounds__(1024) k_attn_combine_b(AttnBTab tab, const float * __restrict__ part, const float * __restrict__ gate,
        float * __restrict__ out, int64_t qs, int64_t ps, int n_head) {
    const CodePf<44> cpf_(threadIdx.x, blockIdx.y == 0 && blockIdx.z == 0);
    const int b = blockIdx.z;
    attn_combine_body<1, 16>(part + b * ps, gate + b * qs, out + b * qs, tab.c[b].nch, n_head, blockIdx.x, blockIdx.y);
}

// Graph-safe batched indexer and QSA kernels (zero per-token bytes in kernel arguments; per-column positions/rows/hcb
// come from g_q4_bstep written by k_q4g_bcast_b at the start of the pass). Arithmetic matches qwen4_slots_qsa.inc bit for bit.
struct IdxBGTab { __half * ik[8]; __half * ip[8]; };
struct QsaBGTab { const __half * ip[8]; const uint8_t * K[8]; const uint8_t * V[8]; const int * map[8]; };

__global__ void k_idx_raw_bg(IdxBGTab it, const float * __restrict__ kr, int DI, int R) {
    const int b = blockIdx.x, i = threadIdx.x;
    const int pb = dint_base(g_q4_bstep.past[b]);
    it.ik[b][(int64_t) (pb % R) * DI + i] = __float2half(kr[(int64_t) b * DI + i]);
}

__global__ void __launch_bounds__(128) k_idx_pool_bg(IdxBGTab it, const float * __restrict__ kn,
                                                   int P, int DI, float eps, RopeP rp, int R) {
    const int cb = blockIdx.y;
    const int j0 = dint_base(g_q4_bstep.j0[cb]);
    if (j0 < 0) return;
    const __half * __restrict__ ik = it.ik[cb];
    __half * __restrict__ ip = it.ip[cb];
    const int pos_off = dint_base(g_q4_bstep.poff[cb]);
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
    const int half = rp.n_dims / 2, p0 = j * P + pos_off;
    if (t < rp.n_dims) {
        const int i = t < half ? t : t - half;
        const int p = q4_index_position(nullptr, p0, i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    ip[q4_ipo(j, t)] = __float2half(r);
}

__global__ void __launch_bounds__(128) k_idx_q_bg(const float * __restrict__ qr, const float * __restrict__ qn, float * __restrict__ qo,
                                                int nh, float eps, RopeP rp) {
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
        const int p = q4_index_position(nullptr, dint_base(g_q4_bstep.pos[tk]), i, rp);
        const float theta = p * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    qo[o + t] = r;
}

template <int NH>
__global__ void __launch_bounds__(256) k_qsa_score_bg(QsaBGTab qt, const float * __restrict__ qi0, float * __restrict__ sc0,
                                                    int64_t ldsc, int P, float scale) {
    const int cb = blockIdx.y, nq = 1, t0 = dint_base(g_q4_bstep.past[cb]);
    const float * __restrict__ qi = qi0 + (int64_t) cb * NH * 128;
    const __half * __restrict__ ip = qt.ip[cb];
    float * __restrict__ sc = sc0 + (int64_t) cb * ldsc;
    constexpr int DI = 128;
    __shared__ float qs[QSA_QT][NH * DI];
    const int qb = 0, j = blockIdx.x * 256 + threadIdx.x;
    const int nqt = min(QSA_QT, nq - qb);
    for (int i = threadIdx.x; i < nqt * NH * DI; i += 256) qs[i / (NH * DI)][i % (NH * DI)] = qi[(int64_t) qb * NH * DI + i];
    __syncthreads();
    if (j >= (t0 + qb + nqt) / P) return;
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

__global__ void __launch_bounds__(1024) k_qsa_topk_bg(const float * __restrict__ sc, int64_t ldsc, int P, int KB,
                                                    int * __restrict__ sel, int ldsel) {
    __shared__ int hist[2048], wsum[16], sh_d, sh_above;
    const int q = blockIdx.x, t = threadIdx.x, lane = t & 63, w = t >> 6;
    const int tok = dint_base(g_q4_bstep.past[q]), nv = (tok + 1) / P;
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

template <int G>
__global__ void __launch_bounds__(256) k_attn_sel_bg(const float * __restrict__ q, QsaBGTab qt,
        const int * __restrict__ sel, int ldsel, int KB, int Wb,
        float * __restrict__ part, int n_head_kv, int rows, float scale, int n_head) {
    const uint8_t * __restrict__ K = qt.K[blockIdx.z], * __restrict__ V = qt.V[blockIdx.z];
    const int * __restrict__ map = qt.map[blockIdx.z];
    const int hcb = dint_base(g_q4_bstep.hcb[blockIdx.z]);
    constexpr int HD = 256, RB = 2 * HD;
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
    const int64_t rs = (int64_t) n_head_kv * RB;
    const int pr = prow[key];
    float s[G];
#pragma unroll
    for (int h = 0; h < G; ++h) s[h] = 0.0f;
    const uint8_t * kr = K + (int64_t) max(pr, 0) * rs + kvh * RB;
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
    __half vh[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) vh[k] = ((const __half *) (V + (int64_t) max(prow[k], 0) * rs + kvh * RB))[t];
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const float v = __half2float(vh[k]);
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] += sc[h][k] * v;
    }
    const int nch = gridDim.y;
    float * pa = part + (int64_t) ch * rows * HD;
    float * pm = part + (int64_t) nch * rows * HD + (int64_t) ch * rows * 2;
    const int r0 = qq * n_head + kvh * G;
#pragma unroll
    for (int h = 0; h < G; ++h) pa[(int64_t) (r0 + h) * HD + t] = acc[h];
    if (t < G) { pm[(r0 + t) * 2] = ml[t][0]; pm[(r0 + t) * 2 + 1] = ml[t][1]; }
}

const float * Qwen35::q4_decode_batch(const int * slots, const int32_t * toks, int B) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw();
    const bool var_seg = vseg_n_ > 0;
    const int maxB = var_seg ? (int) NMAX : (int) BMAX;
    if (B < 1 || B > maxB) throw std::runtime_error("qwen4: decode_batch column count out of range");
    if (last_n_) throw std::runtime_error("qwen4: decode_batch between forward_n and commit");
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;
    if (var_seg) {
        for (int g = 0; g < vseg_n_; ++g) {
            const int s = vseg_slot_[g], len = vseg_len_[g];
            if (s < 0 || s >= (int) park_.size()) throw std::runtime_error("qwen4: verify_batch: no such slot");
            for (int j = 0; j < g; ++j) if (vseg_slot_[j] == s) throw std::runtime_error("qwen4: verify_batch: a slot twice");
            if (st_np(s) + len > o_.n_ctx) throw std::runtime_error("qwen4: context full");
            if (st_np(s) + len > lim && !qsa_dense_ && !qsa_on_)
                throw std::runtime_error("qwen4: past " + std::to_string(lim) + " tokens QSA selects blocks (G9_QSA_DENSE=1 runs dense)");
        }
    } else {
        for (int b = 0; b < B; ++b) {
            if (slots[b] < 0 || slots[b] >= (int) park_.size()) throw std::runtime_error("qwen4: decode_batch: no such slot");
            for (int j = 0; j < b / vc_ * vc_; ++j) if (slots[j] == slots[b]) throw std::runtime_error("qwen4: decode_batch: a slot twice");
            if (st_np(slots[b]) + vc_ > o_.n_ctx) throw std::runtime_error("qwen4: context full");
            if (st_np(slots[b]) + vc_ > lim && !qsa_dense_ && !qsa_on_)
                throw std::runtime_error("qwen4: past " + std::to_string(lim) + " tokens QSA selects blocks (G9_QSA_DENSE=1 runs dense)");
        }
    }
    const int keep = slot_;
    struct Slots { bool prev; Slots(bool on) : prev(g_q4_slots) { g_q4_slots = on; } ~Slots() { g_q4_slots = prev; } } slots_on(!var_seg);
    for (int b = 0; b < B; ++b) embed_row(f_, *emb_, toks[b], hrow_.data() + (size_t) b * E);
    go_far();   // layer split: the first layers' card (no-op on one card)
    struct End { Qwen35 & m; ~End() { m.q4g_end(); } } gend{*this};
    if (!var_seg && vc_ == 1) (void) q4g_begin_batch(slots, B);
    q4_embed(hrow_.data(), B);
    struct Cols { int & m; int v; Cols(int & m_, int nv) : m(m_), v(m_) { m = nv; } ~Cols() { m = v; } } cols(mv_cols_, var_seg ? (int) NMAX : (int) BMAX);
    static const int hcc = getenv("G9_HC_C") ? std::max(1, atoi(getenv("G9_HC_C"))) : 2;   // hc mixer columns a block
    Cols hcols(hcc_, hcc);
    if (c.ple_layer >= 0) {   // each column's n-gram window from its slot's token history (ple_gather reads ple_bat_)
        const int NP = c.ple_ngram - 1;
        ple_bat_.resize((size_t) B * (NP + 1));
        for (int b = 0; b < B; ++b) {
            use_slot(slots[b]);
            int64_t * w = ple_bat_.data() + (size_t) b * (NP + 1);
            const int i = var_seg ? vcol_off_[b] : (b % vc_);   // the window: the slot's history, then its columns before this one
            for (int j = 0; j < NP; ++j) w[j] = j + i < NP ? ptok_[j + i] : toks[b - NP + j];
            w[NP] = toks[b] >= 0 ? toks[b] : c.ple_img;
        }
        ple_B_ = B; ple_n_ = B;
        if (q4_ple_pf() && pemb_t_) {   // as ple_prep: ask for the table pages now, the gather runs at the PLE layer
            const GGUFFile & pf = pf_ ? *pf_ : f_;
            const uint8_t * base = pf.data(*pemb_t_);
            const size_t rb = ggml_row_size(pemb_t_->type, c.ple_dim), pg = 4096;
            const int nh = NP * c.ple_heads_per;
            int64_t rows[64];
            for (int b = 0; b < B; ++b) {
                q4_ple_rows(c, ple_bat_.data() + (size_t) b * (NP + 1), 0, rows);
                for (int h = 0; h < nh; ++h) {
                    const uintptr_t a = (uintptr_t) (base + (size_t) rows[h] * rb), a0 = a & ~(uintptr_t) (pg - 1);
                    madvise((void *) a0, (a + rb - a0 + pg - 1) & ~(uintptr_t) (pg - 1), MADV_WILLNEED);
                }
            }
        }
    }
    if (var_seg) {
        for (int g = 0; g < vseg_n_; ++g) { use_slot(vseg_slot_[g]); q4_record_pool_positions(n_past_, vseg_len_[g]); }
    } else {
        for (int b = 0; b < B; b += vc_) { use_slot(slots[b]); q4_record_pool_positions(n_past_, vc_); }
    }
    use_slot(keep);
    static const bool own_on = !getenv("G9_HC_OWN") || atoi(getenv("G9_HC_OWN")) != 0;
    const int cdev_b = comm_ ? ts_dev_ : (split_ && stage_ >= 0 ? stages_[stage_]->dev : coop_dev_);
    const CoopHcPlan hp_b = B > 1 ? q4_hc_plan(B, rs_, comm_, cdev_b) : CoopHcPlan{};
    const bool own = own_on && rs_ && comm_ && comm_->lbuf[0] && !dfl_ && !split_ && !card_shared && q4_hc_cs() >= 4 && B >= q4_hc_cs() &&
                     B <= std::min(q4_hc_fn(), hp_b.use_x ? (int) NMAX : 16) && hp_b.ok && q4_cols() && q4_hc_b() && q4_hc_fuse() && q4_hc_dm() == 3 && !getenv("G9_HC_SLOW") &&
                     rs_ko(c) && c.ple_layer >= 0;
    struct Own { bool & f; ~Own() { f = false; } } own_end{hc_own_};
    const float * pend = nullptr;
    auto run = [&](int l0, int l1) {
        for (int il = l0; il < l1; ++il) {
            if (il == c.ple_layer) { if (pend) hc_post(B); pend = nullptr; ple_apply(B, slots); }
            if (own && il >= c.ple_layer) hc_own_ = true;
            if (split_ && il == split_) {   // the combine first, then the hc residual crosses (as q4_body)
                if (pend) hc_post(B);
                pend = nullptr;
                hop(hres_, (size_t) B * HW * 4);
            }
            g_q4_yf = q4_yf_on() && B <= NMAX && (c.is_recr[il] ? B >= 5 : idx_on_);
            hc_pre(L(il, "hc_attn_"), hres_.as<float>(), B, true, pend);
            g_q4_yf = false;
            dfl_tap(il, B);
            if (c.is_recr[il]) q4_gdn_b(il, slots, B);
            else q4_attn_b(il, slots, B);
            hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), B, true, t_.as<float>());
            if (il == c.n_layer - 1 && hc_own_) hc_own_ = false;
            layer_moe(il, B);
            pend = t_.as<float>();
        }
        if (l1 < c.n_layer) { if (pend) hc_post(B); pend = nullptr; return; }
        if (own) {
            const int n0 = (B + 1) / 2, r = ts_rank_;
            const size_t a = (size_t) n0 * HW, b = (size_t) (B - n0) * HW;
            float * R = hres_.as<float>();
            comm_->xch(r, R + (r ? a : 0), r ? b : a, R + (r ? 0 : a), r ? a : b, st_, false, false);
        }
        hc_pre("output_hc_", hres_.as<float>(), B, false, pend);
        if (q4g_on()) k_q4g_copy<<<std::min(240, B * HW / 1024), 256, 0, st_>>>(hres_.as<float4>(), hbuf_.as<float4>(), B * HW / 4);
        else G9_CK(hipMemcpyAsync(hbuf_.p, hres_.p, (size_t) B * HW * 4, hipMemcpyDeviceToDevice, st_));
        mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>(), B);
    };
    const int cut = c.ple_layer;
    if (!q4g_on() || cut < 0) {
        q4g_run([&] { run(0, c.n_layer); });
    } else {
        run(0, cut);
        pend = nullptr;
        ple_in(B);
        q4g_run([&] { pend = nullptr; run(cut, c.n_layer); });
    }
    q4g_end();
    for (int b = 0; !var_seg && vc_ == 1 && b < B; ++b) {   // verify_batch: commit_col
        use_slot(slots[b]);
        if (c.ple_layer >= 0) ple_commit(&toks[b], 1, b);
        dfl_feed(b, 1, n_past_);
        ++n_past_;
        kvh_flush();   // as decode(): without it the ring wraps over rows that never reached host RAM
    }
    use_slot(keep);
    return logits_.as<float>();
}

static bool q4_batch_spec_on() {
    static const bool on = (!getenv("G9_MTP_BATCH") || atoi(getenv("G9_MTP_BATCH")) != 0) &&
                           (!getenv("G9_Q4_BATCH_SPEC") || atoi(getenv("G9_Q4_BATCH_SPEC")) != 0);
    return on;
}

bool Qwen35::can_verify_batch(int S, int C) const {
    return q4_batch_spec_on() && c_.qwen4 && mtp_on_ && !kv_rotor_ && !qsa_ip_q8_ &&
           S >= 1 && S <= BMAX && C >= 1 && S * C <= NMAX &&
           !split_ && (!comm_ || rs_) && (!kvh_ || qsa_S_ >= C * qsa_kb_);
}

bool Qwen35::can_verify_batch_n(int total, int max_c) const {
    return q4_batch_spec_on() && c_.qwen4 && mtp_on_ && !kv_rotor_ && !qsa_ip_q8_ &&
           total >= 1 && total <= NMAX && max_c >= 1 &&
           !split_ && (!comm_ || rs_) && (!kvh_ || qsa_S_ >= max_c * qsa_kb_);
}

// Multi-slot batched speculative verification (one card or G9_RSPLIT): packs sum(n[0..ns-1]) <= NMAX columns across ns
// active slots into ONE trunk forward pass so all dense/HC/GDN/MoE/lm_head weights are read once. Each column routes to
// its own (slot, n_past + i) in PLE conv, GDN head (state untouched until commit_col) and attention (dense or QSA).
void Qwen35::verify_batch(const int * slots, const int * n, const int32_t * toks, int ns) {
    if (ts_fan()) {
        ts_run([=](Qwen35 & r) { r.verify_batch(slots, n, toks, ns); });
        return;
    }
    if (ns < 1 || ns > BMAX) throw std::runtime_error("qwen4: verify_batch 1..BMAX slots");
    int total = 0, max_c = 0;
    int cs[NMAX];
    for (int g = 0; g < ns; ++g) {
        if (n[g] < 1 || total + n[g] > NMAX) throw std::runtime_error("qwen4: verify_batch column count");
        vseg_slot_[g] = slots[g];
        vseg_col_[g] = total;
        vseg_len_[g] = n[g];
        for (int i = 0; i < n[g]; ++i) {
            cs[total + i] = slots[g];
            vcol_off_[total + i] = i;
        }
        total += n[g];
        max_c = std::max(max_c, n[g]);
    }
    if (!can_verify_batch_n(total, max_c)) throw std::runtime_error("qwen4: verify_batch not supported");
    struct Vseg { int & vn; int & vc; Vseg(int & vn_, int & vc_, int ns_) : vn(vn_), vc(vc_) { vn = ns_; vc = 1; } ~Vseg() { vn = 0; vc = 1; } } vs(vseg_n_, vc_, ns);
    q4_decode_batch(cs, toks, total);
    vtoks_.assign(toks, toks + total);
    vc_last_ = max_c;
}

void Qwen35::verify_batch(const int * slots, int S, const int32_t * toks, int C) {
    int n[BMAX];
    if (S < 1 || S > BMAX) throw std::runtime_error("qwen4: verify_batch");
    for (int g = 0; g < S; ++g) n[g] = C;
    verify_batch(slots, n, toks, S);
}

// GDN layer il for the B columns: qkv + z as one multi-column matvec (decode's merged attn_qkv_gate shape, else the two
// views), the fused head per column on its slot's conv window and state, ssm_out over the B columns
void Qwen35::q4_gdn_b(int il, const int * slots, int B) {
    const QwenConfig & c = c_;
    if (vseg_n_ > 0) {
        layer_gdn_n(il, B, vseg_slot_, vseg_len_, vseg_n_);
        return;
    }
    if (vc_ > 1) {
        int s[BMAX], l[BMAX], ns = 0;
        for (int b = 0; b < B; b += vc_) { s[ns] = slots[b]; l[ns] = vc_; ++ns; }
        layer_gdn_n(il, B, s, l, ns);
        return;
    }
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state, SI = c.ssm_inner;
    const int64_t C = c.conv_dim();
    const DevMat * Wm = q4_qkvz_mat(il);
    float * qkv = qkv_.as<float>();
    const float * zb;
    int64_t qs, zs;
    if (Wm && qkv_.n >= (size_t) B * Wm->L.N * 4) {
        const float * x = xn_.as<float>();
        if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, B, st_); q8_src_ = x; }
        mvq8n(*Wm, q8_.p, E / QK8, qkv, Wm->L.N, B);
        qs = zs = Wm->L.N; zb = qkv + C;
    } else {
        mv(L(il, "attn_qkv.weight"), xn_.as<float>(), E, qkv, B);
        mv(L(il, "attn_gate.weight"), xn_.as<float>(), E, z_.as<float>(), B);
        qs = C; zs = SI; zb = z_.as<float>();
    }
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fq8 = Wa.L.type == GGML_TYPE_Q8_0 && Wb.L.type == GGML_TYPE_Q8_0, fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16,
               ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    if (!(fuse_ && Wa.L.row && Wb.L.row && (fq8 || fbf || ff32) && SV == 128 && c.ssm_conv <= 8))
        throw std::runtime_error("qwen4: decode_batch needs the fused GDN head (ROW alpha, beta)");
    if (q8_src_ != xn_.as<float>()) { quantize_q8_1(xn_.as<float>(), q8_.p, E, B, st_); q8_src_ = xn_.as<float>(); }
    const size_t half = (size_t) C * (c.ssm_conv - 1);
    static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;
    auto * kern = gpf ? ((ff32 ? k_gdn_head<128, 2, true> : fbf ? k_gdn_head<128, 1, true> : k_gdn_head<128, 0, true>))
                      : ((ff32 ? k_gdn_head<128, 2, false> : fbf ? k_gdn_head<128, 1, false> : k_gdn_head<128, 0, false>));
    static const bool one = !getenv("G9_GDN_B") || atoi(getenv("G9_GDN_B")) != 0;   // 0: a k_gdn_head launch a column (A/B)
    if (one) {   // one launch, grid (H, B): k_gdn_head's blocks on each column's own conv window and state
        const bool dg = q4g_on();
        GdnBTab tab{};
        for (int b = 0; b < B; ++b) {
            const int s = slots[b], p = st_np(s) & 1;
            float * cs = st_conv(s)[il].as<float>();
            tab.c[b] = {dg ? cs : cs + p * half, dg ? cs : cs + (p ^ 1) * half, st_ssm(s)[il].as<float>()};
        }
        // q4-slotsmax: B > 1 without the state prefetch (62 VGPRs: two 512-thread blocks a CU; the prefetching body is one;
        // B = 4 +2.7 %, bit-identical). G9_GDN_BPF=1: prefetch at B > 1 too.
        static const bool bpf = getenv("G9_GDN_BPF") && atoi(getenv("G9_GDN_BPF")) != 0;
        auto * kb = gpf && (B == 1 || bpf) ? ((ff32 ? k_gdn_head_b<128, 2, true> : fbf ? k_gdn_head_b<128, 1, true> : k_gdn_head_b<128, 0, true>))
                        : ((ff32 ? k_gdn_head_b<128, 2, false> : fbf ? k_gdn_head_b<128, 1, false> : k_gdn_head_b<128, 0, false>));
        kb<<<dim3(H, B), 512, 0, st_>>>(tab, (const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
            Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv, qs, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), zb, zs,
            Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), SI, (block_q8_1 *) q8b_.p, Hk, c.eps, 1.0f / sqrtf((float) SV), dg ? (int64_t) half : (int64_t) 0);
        out_gdn(il, B);
        return;
    }
    const int keep = slot_;
    for (int b = 0; b < B; ++b) {
        use_slot(slots[b]);
        const int p = n_past_ & 1;
        float * cs = conv_[il].as<float>();
        kern<<<H, 512, 0, st_>>>((const block_q8_1 *) q8_.p + (size_t) b * (E / 32), xn_.as<float>() + (size_t) b * E, Wa.mat(0), Wb.mat(0),
            E / 32, (int64_t) Wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv + (size_t) b * qs,
            cs + p * half, cs + (p ^ 1) * half, Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), ssm_[il].as<float>(),
            zb + (size_t) b * zs, Vv(L(il, "ssm_norm.weight")), gn_.as<float>() + (size_t) b * SI,
            (block_q8_1 *) q8b_.p + (size_t) b * (SI / 32), Hk, c.eps, 1.0f / sqrtf((float) SV), 0, (int64_t) 0);
    }
    use_slot(keep);
    out_gdn(il, B);
}

// attention layer il for the B columns: q / k / v (and the indexer's k_proj) over B columns, then per column on its slot
// the indexer cache rows, the KV rows and decode()'s attention (q4_attn_col), attn_output over B columns
void Qwen35::q4_attn_b(int il, const int * slots, int B) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, hd = c.head_dim, DI = c.idx_dim, P = c.idx_pool;
    const int lim = P > 0 ? c.idx_topk + P - 1 : o_.n_ctx;
    const bool var_seg = vseg_n_ > 0;
    const bool dg = q4g_on();
    auto col_off = [&](int b) { return var_seg ? vcol_off_[b] : (vc_ > 1 ? b % vc_ : 0); };
    const int keep = slot_;
    // all columns in the dense range on an f16 cache: their attention runs as one launch a step (G9_ATTN_B=0: off)
    static const bool ab = !getenv("G9_ATTN_B") || atoi(getenv("G9_ATTN_B")) != 0;
    bool dense = ab && !kvq8_ && !attn_old_ && !img_pos_ && c.n_head == 8 * c.n_head_kv && c.n_head <= 48;
    for (int b = 0; dense && b < B; ++b) { use_slot(slots[b]); dense = !(qsa_on_ && (n_past_ + col_off(b)) + 1 > lim); }
    // q4-slotsmax: every column past the dense range: q4_attn_col's selection launches once for all B columns (<= 8,
    // QsaBTab's size; wider verify_batch passes fall through to per-column q4_attn_col while still batching all matvecs)
    static const int qb = getenv("G9_QSA_B") ? atoi(getenv("G9_QSA_B")) : 1;
    bool selb = qb > 0 && !dense && B > 1 && B <= 8 && qsa_on_ && P > 0 && !img_pos_ && !attn_old_ && c.n_head == 8 * c.n_head_kv &&
                (qb == 1 || (!kvh_ && !kvq8_)) && (!kvh_ || qsa_S_ >= qsa_kb_);
    for (int b = 0; selb && b < B; ++b) { use_slot(slots[b]); selb = (n_past_ + col_off(b)) + 1 > lim; }
    use_slot(keep);
    struct M9Att { int & v; ~M9Att() { v = 0; } } m9a{m9_att_};
    attn_mv9(il, B, selb ? lim : 0);
    if (idx_on_ && !(m9_att_ & 1)) mv(L(il, "indexer.k_proj.weight"), xn_.as<float>(), E, kidx_.as<float>(), B);
    if (!(m9_att_ & 1))
        mvm({{L(il, "attn_q.weight"), qg_.as<float>()}, {L(il, "attn_k.weight"), kk_.as<float>()}, {L(il, "attn_v.weight"), vv_.as<float>()}},
            xn_.as<float>(), E, B);
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    // q4-slotsmax: the indexer cache rows of all B <= 8 columns in two launches, not two a column (G9_IDX_B=0: off)
    static const bool ixb = !getenv("G9_IDX_B") || atoi(getenv("G9_IDX_B")) != 0;
    const bool idxb = ixb && idx_on_ && B > 1 && B <= 8;
    if (idxb) {
        if (dg) {
            IdxBGTab itg{};
            bool pool = false;
            for (int b = 0; b < B; ++b) {
                const int s = slots[b], pb = st_np(s);
                itg.ik[b] = st_ik(s)[il].as<__half>(); itg.ip[b] = st_ip(s)[il].as<__half>();
                pool = pool || (pb + 1) / P > pb / P;
            }
            k_idx_raw_bg<<<B, DI, 0, st_>>>(itg, kidx_.as<float>(), DI, qsa_W_);
            if (pool) k_idx_pool_bg<<<dim3(1, B), 128, 0, st_>>>(itg, Vv(L(il, "indexer.k_norm.weight")), P, DI, c.eps, rp, qsa_W_);
        } else {
            IdxBTab it{};
            bool pool = false;
            for (int b = 0; b < B; ++b) {
                use_slot(slots[b]);
                const int pb = n_past_ + col_off(b), j0 = pb / P, j1 = (pb + 1) / P;
                it.ik[b] = ik_[il].as<__half>(); it.ip[b] = ip_[il].as<__half>(); it.pp[b] = q4_pool_pos_.as<int>();
                it.pb[b] = pb; it.j0[b] = j1 > j0 ? j0 : -1; it.pos_off[b] = pos_off_;
                pool = pool || j1 > j0;
            }
            use_slot(keep);
            k_idx_raw_b<<<B, DI, 0, st_>>>(it, kidx_.as<float>(), DI, qsa_W_);
            if (pool) k_idx_pool_b<<<dim3(1, B), 128, 0, st_>>>(it, Vv(L(il, "indexer.k_norm.weight")), P, DI, c.eps, rp, qsa_W_);
        }
    }
    if ((idx_on_ && !idxb) || (!dense && !selb)) {
        for (int b = 0; b < B; ++b) {
            use_slot(slots[b]);
            const int off = col_off(b), pb = n_past_ + off;
            if (idx_on_ && !idxb) {   // qsa_index for one token at row pb
                k_idx_raw<<<1, DI, 0, st_>>>(kidx_.as<float>() + (size_t) b * DI, ik_[il].as<__half>(), pb, DI, qsa_W_);
                const int j0 = pb / P, j1 = (pb + 1) / P;
                if (j1 > j0)
                    k_idx_pool<<<j1 - j0, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), ip_[il].as<__half>(), j0, P, DI,
                                                         c.eps, rp, pos_off_, qsa_W_, q4_pool_pos_.as<int>());
            }
            if (!dense && !selb) {
                struct At { int & n; int o; At(int & n_, int o_) : n(n_), o(o_) { n += o; } ~At() { n -= o; } } at(n_past_, off);
                q4_attn_col(il, b);
            }
        }
        use_slot(keep);
    }
    if (selb) {   // q4_attn_col's selection path (prep at the ring row, indexer query, scores, top-K, attention) for B columns
        const int nh = c.n_head, nkv = c.n_head_kv, NHI = c.idx_heads;
        const size_t rowb = (size_t) nkv * kv_rb_;
        const int Wb = kvh_ ? qsa_W_ / P : 1;
        if (dg) {
            AttnBTab pt{};
            QsaBGTab qtg{};
            for (int b = 0; b < B; ++b) {
                const int s = slots[b];
                pt.c[b].kc = (uint8_t *) st_kv(s, false)[il].p; pt.c[b].vc = (uint8_t *) st_kv(s, true)[il].p;
                pt.c[b].pos = 0;
                qtg.ip[b] = st_ip(s)[il].as<__half>();
                qtg.K[b] = (const uint8_t *) st_kv(s, false)[il].p; qtg.V[b] = (const uint8_t *) st_kv(s, true)[il].p;
                qtg.map[b] = kvh_ ? st_kmap(s)[il].as<int>() : nullptr;
            }
            k_attn_prep_b<<<dim3(nh + nkv, B), hd, (hd + 8) * 4, st_>>>(pt, qg_.as<float>(), kk_.as<float>(), vv_.as<float>(), Vv(L(il, "attn_q_norm.weight")),
                Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(), nh, nkv, hd, c.eps, rp, 0, true);
            if (!(m9_att_ & 2)) mv(L(il, "indexer.q_proj.weight"), xn_.as<float>(), E, qir_.as<float>(), B);
            k_idx_q_bg<<<dim3(NHI, B), DI, 0, st_>>>(qir_.as<float>(), Vv(L(il, "indexer.q_norm.weight")), qiq_.as<float>(), NHI, c.eps, rp);
            k_qsa_score_bg<4><<<dim3((q4g_nblk() + 255) / 256, B), 256, 0, st_>>>(qtg, qiq_.as<float>(), qsc_.as<float>(), qsa_ldsc_, P, 1.0f / sqrtf((float) DI));
            k_qsa_topk_bg<<<B, 1024, 0, st_>>>(qsc_.as<float>(), qsa_ldsc_, P, qsa_kb_, qsel_.as<int>(), qsa_ldsel_);
            if (kvh_) {
                for (int b = 0; b < B; ++b) {
                    use_slot(slots[b]);
                    if (!kvh_id(kmap_)) {
                        k_q4g_set_hcb<<<1, 1, 0, st_>>>(b);
                        if (!kvh_get(il, b, 1)) throw std::runtime_error("qwen4: batched QSA host KV");
                    }
                }
                use_slot(keep);
            }
            k_attn_sel_bg<8><<<dim3(nkv, QSA_NCH, B), 256, 0, st_>>>(q_.as<float>(), qtg, qsel_.as<int>(), qsa_ldsel_, qsa_kb_, Wb,
                qpart_.as<float>(), nkv, B * nh, c.attn_scale, nh);
            k_attn_combine<1, 16><<<dim3(B * nh, 4), 1024, 0, st_>>>(qpart_.as<float>(), gate_.as<float>(), ao_.as<float>(), QSA_NCH, B * nh);
        } else {
            AttnBTab pt{};
            QsaBTab qt{};
            int nbmax = 0;
            for (int b = 0; b < B; ++b) {
                use_slot(slots[b]);
                const int pb = n_past_ + col_off(b);
                const size_t row = (size_t) (pb % qsa_W_);
                pt.c[b].kc = (uint8_t *) kv_k_[il].p + row * rowb; pt.c[b].vc = (uint8_t *) kv_v_[il].p + row * rowb;
                pt.c[b].pos = pb + pos_off_;
                qt.ip[b] = ip_[il].as<__half>(); qt.K[b] = (const uint8_t *) kv_k_[il].p; qt.V[b] = (const uint8_t *) kv_v_[il].p;
                qt.pb[b] = pb; qt.pos[b] = pb + pos_off_;
                qt.map[b] = kvh_ ? kmap_[il].as<int>() : nullptr; qt.hcb[b] = kvh_ ? hc_ / P : 0;
                nbmax = std::max(nbmax, (pb + 1) / P);
            }
            use_slot(keep);
            k_attn_prep_b<<<dim3(nh + nkv, B), hd, (hd + 8) * 4, st_>>>(pt, qg_.as<float>(), kk_.as<float>(), vv_.as<float>(), Vv(L(il, "attn_q_norm.weight")),
                Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(), nh, nkv, hd, c.eps, rp, kvq8_ ? 1 : 0);
            if (!(m9_att_ & 2)) mv(L(il, "indexer.q_proj.weight"), xn_.as<float>(), E, qir_.as<float>(), B);
            k_idx_q_b<<<dim3(NHI, B), DI, 0, st_>>>(qir_.as<float>(), Vv(L(il, "indexer.q_norm.weight")), qiq_.as<float>(), NHI, c.eps, rp, qt);
            k_qsa_score_b<4><<<dim3((nbmax + 255) / 256, B), 256, 0, st_>>>(qt, qiq_.as<float>(), qsc_.as<float>(), qsa_ldsc_, P, 1.0f / sqrtf((float) DI));
            k_qsa_topk_b<<<B, 1024, 0, st_>>>(qt, qsc_.as<float>(), qsa_ldsc_, P, qsa_kb_, qsel_.as<int>(), qsa_ldsel_);
            if (kvh_) {   // each column's selected blocks into its slot's VRAM cache (S >= KB: kvh_get never splits one query)
                if (var_seg) {
                    for (int g = 0; g < vseg_n_; ++g) {
                        use_slot(vseg_slot_[g]);
                        if (!kvh_get(il, vseg_col_[g], vseg_len_[g])) throw std::runtime_error("qwen4: batched QSA host KV");
                    }
                } else {
                    for (int b = 0; b < B; b += vc_) {   // a slot's columns together: one must not evict the other's blocks
                        use_slot(slots[b]);
                        if (!kvh_get(il, b, vc_)) throw std::runtime_error("qwen4: batched QSA host KV");
                    }
                }
                use_slot(keep);
            }
            if (kvq8_) k_attn_sel_b<8, true><<<dim3(nkv, QSA_NCH, B), 256, 0, st_>>>(q_.as<float>(), qt, qsel_.as<int>(), qsa_ldsel_, qsa_kb_, Wb,
                qpart_.as<float>(), nkv, B * nh, c.attn_scale, nh);
            else k_attn_sel_b<8, false><<<dim3(nkv, QSA_NCH, B), 256, 0, st_>>>(q_.as<float>(), qt, qsel_.as<int>(), qsa_ldsel_, qsa_kb_, Wb,
                qpart_.as<float>(), nkv, B * nh, c.attn_scale, nh);
            // attn_combine picks k_attn_combine<1, 16> for one column's nh <= 48 rows: the same kernel for B nh rows
            k_attn_combine<1, 16><<<dim3(B * nh, 4), 1024, 0, st_>>>(qpart_.as<float>(), gate_.as<float>(), ao_.as<float>(), QSA_NCH, B * nh);
        }
    }
    if (dense && !q4_attn_dense_b(il, slots, B)) throw std::runtime_error("qwen4: batched attention");
    out_attn(il, B);
}

// q4_attn_col's dense path for B columns (prep, split, combine as one launch each)
bool Qwen35::q4_attn_dense_b(int il, const int * slots, int B) {
    const QwenConfig & c = c_;
    const int hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv;
    if (B > NMAX || hd != 256) return false;
    const bool dg = q4g_on(), var_seg = vseg_n_ > 0;
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    AttnBTab tab{};
    int ncm = 1;
    const int keep = slot_;
    for (int b = 0; b < B; ++b) {
        AttnBCol & a = tab.c[b];
        if (dg) {
            const int s = slots[b];
            a.kc = (uint8_t *) st_kv(s, false)[il].p; a.vc = (uint8_t *) st_kv(s, true)[il].p;
            a.K = (const __half *) a.kc; a.V = (const __half *) a.vc;
            a.pos = 0; a.n_kv = 0; a.CH = 32; a.nch = q4g_nch();
        } else {
            use_slot(slots[b]);
            const int off = var_seg ? vcol_off_[b] : (vc_ > 1 ? b % vc_ : 0);
            const size_t roff = (size_t) (n_past_ + off) * nkv * kv_rb_;
            a.kc = (uint8_t *) kv_k_[il].p + roff; a.vc = (uint8_t *) kv_v_[il].p + roff;
            a.K = (const __half *) kv_k_[il].p; a.V = (const __half *) kv_v_[il].p;
            a.pos = (n_past_ + off) + pos_off_;
            a.n_kv = (n_past_ + off) + 1;
            a.CH = 32 * (((a.n_kv + 31) / 32 + attn_nch() - 1) / attn_nch());
            a.nch = (a.n_kv + a.CH - 1) / a.CH;
        }
        ncm = std::max(ncm, a.nch);
    }
    if (!dg) use_slot(keep);
    const int64_t qs = (int64_t) nh * hd, ps = (int64_t) attn_nch() * nh * (hd + 2);
    k_attn_prep_b<<<dim3(nh + nkv, B), hd, (hd + 8) * 4, st_>>>(tab, qg_.as<float>(), kk_.as<float>(), vv_.as<float>(), Vv(L(il, "attn_q_norm.weight")),
        Vv(L(il, "attn_k_norm.weight")), q_.as<float>(), gate_.as<float>(), nh, nkv, hd, c.eps, rp, 0, dg);
    k_attn_split_b<8><<<dim3(nkv, ncm, B), 256, 0, st_>>>(tab, q_.as<float>(), attn_part_.as<float>(), qs, ps, nkv, c.attn_scale, nh, QInt<&Q4Step::past>(0), dg);
    k_attn_combine_b<<<dim3(nh, 4, B), 1024, 0, st_>>>(tab, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), qs, ps, nh);
    return true;
}

// forward_n's dense attention after its prep: every column on the keys up to its own, decode()'s chunks, one launch each for the split
// and the combine. Host KV too: up to the dense range's end the rows 0 .. pbase + nt - 1 are in the ring, unwrapped (its W >= 4096 rows).
// G9_ATTN_COLS=0: two launches a column
bool Qwen35::q4_attn_cols(int il, int nt, int pbase, bool r8) {
    const QwenConfig & c = c_;
    const int hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv;
    static const bool on = !getenv("G9_ATTN_COLS") || atoi(getenv("G9_ATTN_COLS")) != 0;
    static_assert(sizeof(AttnBTab::c) / sizeof(AttnBCol) >= (size_t) NMAX, "AttnBTab: a column a forward_n token");
    if (!on || nt < 2 || nt > NMAX || hd != 256 || nh != 8 * nkv || kvq8_ || attn_old_) return false;
    AttnBTab tab{};
    for (int b = 0; b < nt; ++b) {
        AttnBCol & a = tab.c[b];
        a.K = (const __half *) kv_k_[il].p; a.V = (const __half *) kv_v_[il].p;
        a.n_kv = pbase + b + 1;
        a.CH = 32 * (((a.n_kv + 31) / 32 + attn_nch() - 1) / attn_nch());
        a.nch = (a.n_kv + a.CH - 1) / a.CH;
        if (q4g_on()) { a.n_kv = b + 1; a.CH = 32; a.nch = q4g_nch(); }   // past the last key: empty chunks, which the combine skips
    }
    const int64_t qs = (int64_t) nh * hd, ps = (int64_t) attn_nch() * nh * (hd + 2);
    int ncm = 1;
    for (int b = 0; b < nt; ++b) ncm = std::max(ncm, tab.c[b].nch);
    k_attn_split_b<8><<<dim3(nkv, ncm, nt), 256, 0, st_>>>(tab, q_.as<float>(), attn_part_.as<float>(), qs, ps, nkv, c.attn_scale, nh, q4g_v<&Q4Step::past>());
    if (r8) {
        Q4R8Chunks chunks{};
        for (int b = 0; b < nt; ++b) chunks.n[b] = tab.c[b].nch;
        q4_r8_combine(st_, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), q8_.p, nh, chunks, nt, ps);
        q8_src_ = ao_.as<float>();
    } else k_attn_combine_b<<<dim3(nh, 4, nt), 1024, 0, st_>>>(tab, attn_part_.as<float>(), gate_.as<float>(), ao_.as<float>(), qs, ps, nh);
    return true;
}

// one token's attention (column col of qg_ / kk_ / vv_ -> q_ / gate_ / ao_) on the current slot at row n_past_: the
// launches decode() runs (layer_attn's per-token path, or q4_attn's selection past the dense-exact range)
void Qwen35::q4_attn_col(int il, int col) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_head_kv, pb = n_past_, pos = pb + pos_off_;
    const int P = c.idx_pool, lim = P > 0 ? c.idx_topk + P - 1 : o_.n_ctx;
    if (attn_old_ || nh / nkv > 8 || (attn2_on() && nh / nkv == 6)) throw std::runtime_error("qwen4: decode_batch attention path");
    RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
    const size_t qo = (size_t) col * nh * hd, rowb = (size_t) nkv * kv_rb_;
    const bool sel = qsa_on_ && pb + 1 > lim;
    const size_t row = sel ? (size_t) (pb % qsa_W_) : (size_t) pb;
    k_attn_prep<<<dim3(nh + nkv, 1), hd, (hd + 8) * 4, st_>>>(qg_.as<float>() + (size_t) col * 2 * nh * hd, kk_.as<float>() + (size_t) col * nkv * hd,
        vv_.as<float>() + (size_t) col * nkv * hd, Vv(L(il, "attn_q_norm.weight")), Vv(L(il, "attn_k_norm.weight")), q_.as<float>() + qo,
        gate_.as<float>() + qo, (uint8_t *) kv_k_[il].p + row * rowb, (uint8_t *) kv_v_[il].p + row * rowb, nh, nkv, hd, c.eps, rp,
        pos, pos, pos, pos, kvq8_ ? 1 : 0, img_pos_);
    if (!sel) {
        const int n_kv = pb + 1;
        const int CH = 32 * (((n_kv + 31) / 32 + attn_nch() - 1) / attn_nch()), nch = (n_kv + CH - 1) / CH;
        const dim3 gr(nkv, nch);
        const uint8_t * K = (const uint8_t *) kv_k_[il].p, * V = (const uint8_t *) kv_v_[il].p;
#define G9_AS(G) if (kvq8_) k_attn_split_q8<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, K, V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh); \
                 else k_attn_split<G><<<gr, 256, 0, st_>>>(q_.as<float>() + qo, (const __half *) K, (const __half *) V, attn_part_.as<float>(), n_kv, nkv, CH, c.attn_scale, nh)
        switch (nh / nkv) {
            case 1: G9_AS(1); break; case 2: G9_AS(2); break; case 3: G9_AS(3); break; case 4: G9_AS(4); break;
            case 5: G9_AS(5); break; case 6: G9_AS(6); break; case 7: G9_AS(7); break; default: G9_AS(8); break;
        }
#undef G9_AS
        attn_combine(st_, attn_part_.as<float>(), gate_.as<float>() + qo, ao_.as<float>() + qo, nch, nh);
        return;
    }
    // q4_attn for one token (s0 = 0): indexer query, block scores, top-K blocks, attention over the selection
    const int NHI = c.idx_heads, DI = c.idx_dim;
    mv(L(il, "indexer.q_proj.weight"), xn_.as<float>() + (size_t) col * E, E, qir_.as<float>(), 1);
    k_idx_q<<<dim3(NHI, 1), DI, 0, st_>>>(qir_.as<float>(), Vv(L(il, "indexer.q_norm.weight")), qiq_.as<float>(), NHI, c.eps, rp, pos, img_pos_);
    const int nbm = (pb + 1) / P;
    if (qsa_fast() > 0) qsa_score_small(st_, qiq_.as<float>(), ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, 1, pb, nbm, P, 1.0f / sqrtf((float) DI));
    else k_qsa_score<4><<<dim3((nbm + 255) / 256, 1), 256, 0, st_>>>(qiq_.as<float>(), ip_[il].as<__half>(), qsc_.as<float>(), qsa_ldsc_, 1, pb, P,
                                                                     1.0f / sqrtf((float) DI));
    qsa_topk_sel(st_, 1, qsc_.as<float>(), qsa_ldsc_, pb, nbm, P, qsa_kb_, qsel_.as<int>(), qsa_ldsel_);
    qsa_attn_q(il, col, 0, 1);
}
