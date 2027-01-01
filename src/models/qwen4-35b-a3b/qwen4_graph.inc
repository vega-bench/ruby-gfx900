// Decode graphs of the Qwen4 row split (dgraph.h, docs/dev/decode-graphs.md): a pass of the trunk (decode, forward_n: 1 .. NMAX
// columns), each card its own graphs on its own stream. Included by qwen35.hip (inside namespace g9).
//
// A graph's kernel arguments are frozen, so every value that changes from pass to pass is an int of Q4Step on the device, written by the
// pass's first kernel (k_q4g_bcast), and a kernel takes a QInt<field>: its offset within the pass, to which it adds the field
// (qwen35.hip). The sequence numbers are the dangerous ones: a frozen one does not fail, the kernel reads the other card's values of
// an earlier pass.
//
//   q4g_begin(mode, n, row)         a pass starts: is there a graph form for it (no: everything below is the plain launch), its key
//   q4g_run(f)                      f() launches the graph's kernels: plain the first two times a key is seen (the first makes buffers;
//                                   the second is captured as well, behind it), replayed from then on
//   q4g_end()                       the values are plain numbers again
//
// The trunk's graph starts at the PLE layer: the host gathers the n-gram rows while the layers before it run (launched plainly: one layer
// has too few kernels for a graph to gain), and their upload and the matvecs on them come before it (a copy right before a replayed graph
// is not ordered before it: rule 3). Left plain altogether: a pass across the end of the dense range or of the host KV's ring, image rows,
// the debug timers, DFlash2, weights whose halves are joined (TsComm::nog). And an MTP head's draft
// step: 22 kernels, as a graph it took longer (MTP auto, code: 211.3 -> 210.6 tok/s).
//
// What it is worth (two MI25s, against the code before graphs): one column 9.07 -> 8.94 ms, two 10.51 -> 10.32, 4 to 12 under 1 %, 16
// nothing. Plain decode of code 108.3 -> 110.0 tok/s. A capture takes 2 - 3 ms,
// which some 15 replays would have to win back; so it is done while the GPU is busy with the same pass.

static bool q4_cols();                                  // qwen4_host.inc
static bool kvh_id(const std::vector<DevBuf> & m);      // qwen4_qsa.inc

// one launch for k_hc_bcast and the pass's Q4Step
__global__ void k_q4g_bcast(const float * __restrict__ e, float * __restrict__ R, int E, int hc, int * m9, Q4Step v) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i == 0 && t == 0) { g_q4_step = v; if (m9) *m9 = v.m9; }
    if (i >= E) return;
    const float x = e[(int64_t) t * E + i];
    for (int s = 0; s < hc; ++s) R[((int64_t) t * hc + s) * E + i] = x;
}
// one launch for k_hc_bcast and the pass's Q4Step + Q4BStep (decode_batch graphs)
__global__ void k_q4g_bcast_b(const float * __restrict__ e, float * __restrict__ R, int E, int hc, int * m9, Q4Step v, Q4BStep bv) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i == 0 && t == 0) { g_q4_step = v; g_q4_bstep = bv; if (m9) *m9 = v.m9; }
    if (i >= E) return;
    const float x = e[(int64_t) t * E + i];
    for (int s = 0; s < hc; ++s) R[((int64_t) t * hc + s) * E + i] = x;
}
// load column b's host-KV flushed block boundary into g_q4_step.hcb before kvh_get inside a batched decode graph
__global__ void k_q4g_set_hcb(int b) {
    if (blockIdx.x == 0 && threadIdx.x == 0) g_q4_step.hcb = g_q4_bstep.hcb[b];
}
__global__ void k_q4g_copy(const float4 * __restrict__ s, float4 * __restrict__ d, int n4) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += gridDim.x * 256) d[i] = s[i];
}
// Graph-safe PLE depthwise causal conv over a DFS-preorder token tree reading fixed-address Q4TreeMetaDev.
__global__ void k_ple_conv_tree_g(const float * __restrict__ pn, const float * __restrict__ pg, const float * __restrict__ hist_base,
                                  const float * __restrict__ w, float * __restrict__ R, const Q4TreeMetaDev * __restrict__ tm,
                                  int C, int KC, int D) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int HN = (KC - 1) * D;
    const float * hist = hist_base + (int64_t) tm->pcp * HN * C;
    const int nt = tm->tr.n;
    for (int t = 0; t < nt; ++t) {
        int8_t anc[16];
        int cur = t, d = 0;
        while (cur >= 0 && d < 16) { anc[d++] = (int8_t) cur; cur = (int) tm->tr.parent[cur]; }
        float y = 0.0f;
        for (int k = 0; k < KC; ++k) {
            const int back = (KC - 1 - k) * D;
            const float x = back < d ? pn[(int64_t) anc[back] * C + c] : hist[(int64_t) (HN - (back - d + 1)) * C + c];
            y += w[(int64_t) c * KC + k] * x;
        }
        R[(int64_t) t * C + c] += pg[(int64_t) t * C + c] + y / (1.0f + expf(-y));
    }
}

// a card's BF16 router copies (q4_moe_rs) are the process's: what they hold is in a graph's key
static unsigned q4_rb_gen[16] = {};

struct Q4Graphs {
    // what a graph leaves behind on the host: how far the counters went, and the members that name what its buffers hold
    struct Seg {
        int seen = 0; bool ready = false, no = false;   // ready: captured; no: something in it has no graph form
        uint32_t seq = 0, seq2 = 0, seq3 = 0, gen = 0, m9 = 0, kstep = 0;
        const float * q8 = nullptr; uint32_t pre = 0; int inj = 0; int64_t qst = 0;
    };
    DGraphs dg;
    int * m9 = nullptr;     // mv9_step()
    int dev = -1;           // g_q4_step and *m9 are the card's: one engine has them (own)
    std::map<uint64_t, Seg> segs;
    bool on = false;        // a pass with a graph form runs
    bool batched = false;   // decode_batch graph (g_q4_bstep populated alongside g_q4_step)
    bool tree = false;      // verify_tree graph (d_tree_meta_ populated alongside g_q4_step)
    uint64_t key = 0;
    Q4Step v{};             // its values (the host's copy)
    Q4BStep bv{};           // per-column values for decode_batch graphs
    int nch = 0, nblk = 0;  // the sizes its grids are made for: key chunks (dense), blocks (QSA)
    int ch = 0;             // Qwen3.8-27B (graph27.inc): the key chunk size of decode()'s attention, the pass's key's
    bool q27 = false;       // these are Qwen3.8-27B's graphs (graph27.inc)
    long passes = 0, plain = 0, cap_us = 0;
    static Q4Graphs * own[16];
    ~Q4Graphs() {
        if (dev >= 0) own[dev] = nullptr;
        static const bool st = getenv("G9_GRAPH_STAT") != nullptr;
        if (st) fprintf(stderr, "%s graphs: %ld passes, %ld of them plain; %d graphs captured in %.1f ms, %lld launches of them\n", q27 ? "qwen3.8-27b" : "qwen4", passes, plain, dg.captures(), cap_us / 1e3, (long long) dg.replays());
    }
};
Q4Graphs * Q4Graphs::own[16] = {};
void Q4GraphsDel::operator()(Q4Graphs * p) const { delete p; }

// G9_GRAPH (all engines), G9_Q4_GRAPH (default 1; 0: every kernel launched one by one; N > 1: for passes of at most N columns)
static int q4_graph_cols() {
    static const int n = [] {
        const int v = getenv("G9_Q4_GRAPH") ? atoi(getenv("G9_Q4_GRAPH")) : 1;
        static const char * dbg[] = {"G9_PARTS", "G9_FFN_TS", "G9_HCF_TS", "G9_MOE_STAT", "G9_HC_SLOW", "G9_ATTN_PERTOK", "G9_RS_TRACE"};   // results read or events recorded inside a pass
        for (const char * e : dbg) if (getenv(e)) return 0;
        return !DGraphs::enabled() || v <= 0 ? 0 : v == 1 ? (int) Qwen35::NMAX : v;
    }();
    return n;
}
bool Qwen35::q4g_on() const { return q4g_ && q4g_->on; }
template <int Q4Step::*N> QInt<N> Qwen35::q4g_v(int off, int plain) const { return q4g_on() ? DInt::rel(off) : DInt(plain); }
QInt<&Q4Step::gen> Qwen35::q4g_gen(unsigned g) const { return q4g_v<&Q4Step::gen>(q4g_on() ? (int) (g - (unsigned) q4g_->v.gen) : 0, (int) g); }
QInt<&Q4Step::kstep> Qwen35::q4g_kstep() const { return q4g_v<&Q4Step::kstep>(q4g_on() ? kstep_ - q4g_->v.kstep : 0, kstep_); }
QInt<&Q4Step::hcb> Qwen35::q4g_hcb() const { return q4g_v<&Q4Step::hcb>(0, hc_ / c_.idx_pool); }
int Qwen35::q4g_nch() const { return q4g_->nch; }
int Qwen35::q4g_nblk() const { return q4g_->nblk; }

// a pass (mode 0 decode, 1 forward_n) of n columns from KV row `row` on
bool Qwen35::q4g_begin(int mode, int n, int row) {
    const QwenConfig & c = c_;
    if (n > q4_graph_cols() || n > NMAX || !rs_ || !comm_ || !c.qwen4) return false;
    if (!q4g_) q4g_.reset(new Q4Graphs);
    Q4Graphs & G = *q4g_;
    ++G.passes; ++G.plain;
    if (G.dev < 0) {   // the kernels' base is the card's, not an engine's: the first one that asks has it
        if (ts_dev_ < 0 || ts_dev_ >= 16 || Q4Graphs::own[ts_dev_]) return false;
        G.dev = ts_dev_; Q4Graphs::own[G.dev] = &G;
#ifdef G9_GFX900
        G.m9 = mv9_step(st_);
#endif
    }
    // the default paths have a graph form, the A/B ones do not
    auto is = [](const char * e, int def) { return !getenv(e) || atoi(getenv(e)) == def; };
    static const bool env_ok = q4_cols() && is("G9_GDN_COLS", 2) && is("G9_GDN_NB", 0) && is("G9_ATTN_COLS", 1);
    if (!env_ok || split_ || dfl_ || card_shared || img_pos_ || q4_pool_pos_.p || kvq8_ || attn_old_ || !fuse_ || prof_lm || pm_ <= 0 || !rs_ko(c) || !rs_fcol(c) ||
        !comm_->lbuf[0] || c.n_head != 8 * c.n_head_kv || c.head_dim != 256 || c.idx_pool <= 0) return false;
    const int P = c.idx_pool, lim = c.idx_topk + P - 1, end = row + n;
    if (end > o_.n_ctx) return false;   // the plain path reports it
    const bool sel = qsa_on_ && end > lim;
    int var;
    G.nch = G.nblk = 0;
    if (sel) {
        if (row < lim || row % qsa_W_ + n > qsa_W_) return false;
        int b = 256;   // a score block takes 256 blocks (or 64) of the list; those past its end exit at once
        while (b < end / P) b *= 2;
        G.nblk = b;
        var = 256 + __builtin_ctz((unsigned) b);
    } else {
        G.nch = ((end + 31) / 32 + 15) / 16 * 16;   // chunks of 32 keys (decode()'s up to 32 attn_nch() keys)
        if (G.nch > std::min(attn_nch(), 80)) return false;
        var = G.nch / 16;
    }
    if (idx_on_ && n < P && end / P > row / P) var |= 1024;   // k_idx_pool is launched (from P columns on: always)
    if (sel && kvh_ && !kvh_id(kmap_)) {                      // the cache slots are planned (kvh_get), which may have to look at a flag
        if (n * qsa_kb_ > qsa_S_) return false;
        var |= 2048;
    }
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; h ^= h >> 29; };
    mix((uint64_t) mode | (uint64_t) n << 4 | (uint64_t) var << 12);
    // the buffers: another slot's state, or one that was made again, is another graph
    mix((uintptr_t) st_); mix(ts_dev_ < 16 ? q4_rb_gen[ts_dev_] : 0);
    for (const DevBuf * b : std::initializer_list<const DevBuf *>{&xn_, &q8_, &t_, &qkv_, &z_, &gn_, &qg_, &kk_, &vv_, &q_, &gate_, &ao_, &rsj_, &q8b_, &attn_part_, &gpf_, &gsv_, &qkvs_, &mlog_, &msel_, &mhq_,
                             &hres_, &hxn_, &hli_, &hgate_, &hinj_, &kidx_, &qir_, &qiq_, &qsc_, &qsel_, &qpart_, &kneed_, &kst_, &kmiss_, &logits_, &hbuf_,
                             &pemb_, &pkey_, &pval_, &pg_, &pn_, &pconv_, &rs_bar_}) mix((uintptr_t) b->p);
    for (const std::vector<DevBuf> * b : {&kv_k_, &kv_v_, &ssm_, &conv_, &ik_, &kmap_, &krev_, &kstamp_})
        for (const DevBuf & x : *b) if (x.p) { mix((uintptr_t) x.p); break; }
    for (const Q4Buf & x : ip_) if (x.p) { mix((uintptr_t) x.p); break; }
    for (const uint4 * p : q4_rb16_) if (p) { mix((uintptr_t) p); break; }
    G.key = h;
    if (G.segs.size() > 512) { G9_CK(hipStreamSynchronize(st_)); G.dg.invalidate(); G.segs.clear(); }
    const int r = ts_rank_;
    TsComm & C = *comm_;
    Q4Step & v = G.v;
    v.seq = (int) C.seq[r]; v.seq2 = (int) C.seq2[r]; v.seq3 = (int) C.seq3[r];
    v.gen = (int) rs_gen_; v.kstep = kstep_; v.m9 = 0;
    v.past = row; v.row = sel ? row % qsa_W_ : row; v.pos = row + pos_off_; v.poff = pos_off_;
    v.conv = n_past_ & 1; v.pcp = pcp_; v.hcb = kvh_ ? hc_ / P : 0;
#ifdef G9_GFX900
    v.m9 = (int) m9_.seq; m9_.rel = true; m9_.seq0 = m9_.seq; m9_.pre = 0;
#endif
    C.dg[r] = true;
    C.q0[r][0] = C.seq[r]; C.q0[r][1] = C.seq2[r]; C.q0[r][2] = C.seq3[r];
    hinj_p_ = 0; q8_src_ = nullptr;   // a pass reads neither's old value
    G.on = true; G.batched = false; G.tree = false; --G.plain;
    return true;
}

// G9_Q4_TREE_GRAPH (default 1 when DGraphs::enabled(); 0 disables HIP graphs for Qwen4 verify_tree)
static bool q4_tree_graph_on() {
    static const bool on = [] {
        const int v = getenv("G9_Q4_TREE_GRAPH") ? atoi(getenv("G9_Q4_TREE_GRAPH")) : 1;
        static const char * dbg[] = {"G9_PARTS", "G9_FFN_TS", "G9_HCF_TS", "G9_MOE_STAT", "G9_HC_SLOW", "G9_ATTN_PERTOK", "G9_RS_TRACE", "G9_R5_CHECK"};
        for (const char * e : dbg) if (getenv(e)) return false;
        return DGraphs::enabled() && v != 0;
    }();
    return on;
}

int64_t Qwen35::tree_graph_replays() const { return tree_graph_replays_; }

// Upload per-call Q4TreeMetaDev into lazy fixed-address device buffer d_tree_meta_ via pinned H2D hipMemcpyAsync.
void Qwen35::q4_tree_meta_upload(const Q4TreeSpec & tree, int pbase) {
    const QwenConfig & c = c_;
    if (!d_tree_meta_.p) d_tree_meta_.alloc(sizeof(Q4TreeMetaDev));
    if (!tree_meta_h_) G9_CK(hipHostMalloc((void **) &tree_meta_h_, 4 * sizeof(Q4TreeMetaDev), hipHostMallocDefault));
    Q4TreeMetaDev & m = tree_meta_h_[tree_meta_i_++ & 3];
    m.tr        = tree.to_dev();
    m.pbase     = pbase;
    m.pos0      = pbase + pos_off_;
    m.pos_off   = pos_off_;
    m.conv_half = pbase & 1;
    m.pcp       = pcp_;
    m.hcb       = kvh_ && c.idx_pool > 0 ? hc_ / c.idx_pool : 0;
    m.nb_pre    = c.idx_pool > 0 ? pbase / c.idx_pool : 0;
    m.n_forks   = tree.n_forks;
    G9_CK(hipMemcpyAsync(d_tree_meta_.p, &m, sizeof(Q4TreeMetaDev), hipMemcpyHostToDevice, st_));
}

// HIP-graphed Qwen4 verify_tree pass (mode 3), keyed by (nt, tree_mode_tag, buffers) so ANY tree topology of width nt
// replays the exact same captured HIP graph with zero re-capture. Supports 1-card and 2-card G9_RSPLIT, f16/q8_0/rotor4 KV,
// G9_KV_HOST=1, G9_QSA_IP_Q8=1 / G9_QSA_IP_HOST=1, DFlash-2, and MTP.
bool Qwen35::q4g_begin_tree(const Q4TreeSpec & tree, int row) {
    const QwenConfig & c = c_;
    const int nt = tree.n;
    if (!q4_tree_graph_on() || !c.qwen4 || nt < 1 || nt > Q4TreeSpec::MAX_NODES) return false;
    if (split_ || (comm_ && !rs_) || card_shared || img_pos_ || q4_pool_pos_.p || attn_old_ || !fuse_ || prof_lm || clef_dst_) return false;
    if (c.head_dim != 256 || c.idx_pool <= 0) return false;
    if (rs_) {
        if (!comm_ || !comm_->lbuf[0] || !q4_cols() || pm_ <= 0 || !rs_ko(c) || !rs_fcol(c) || c.n_head != 8 * c.n_head_kv) return false;
    }
    const int P = c.idx_pool, lim = c.idx_topk + P - 1, end = row + nt;
    if (end > o_.n_ctx) return false;
    // Dense (end <= lim) vs sparse QSA (row >= lim). Leave the <= (nt - 1)-token transition window plain.
    const bool sel = qsa_on_ && row >= lim;
    if (qsa_on_ && !sel && end > lim) return false;
    if (!q4g_) q4g_.reset(new Q4Graphs);
    Q4Graphs & G = *q4g_;
    ++G.passes; ++G.plain;
    int dev = ts_dev_;
    if (!comm_) G9_CK(hipGetDevice(&dev));
    if (G.dev < 0) {
        if (dev < 0 || dev >= 16 || Q4Graphs::own[dev]) return false;
        G.dev = dev; Q4Graphs::own[G.dev] = &G;
#ifdef G9_GFX900
        G.m9 = mv9_step(st_);
#endif
    }
    int var = 0;
    G.nch = G.nblk = 0;
    if (sel) {
        if (kvh_ && !kvh_id(kmap_) && (size_t) nt * qsa_kb_ > (size_t) qsa_S_) return false;
        int b = 256;
        while (b < row / P) b *= 2;
        G.nblk = b;
        var = 256 + __builtin_ctz((unsigned) b);
        if (kvh_ && !kvh_id(kmap_)) var |= 1024;
    } else {
        G.nch = ((end + 31) / 32 + 15) / 16 * 16;
        if (G.nch > std::min(attn_nch(), 80)) return false;
        var = G.nch / 16;
    }
    // Lazily allocate fixed-address tree metadata & full MAX_FORKS GDN fork stack before hashing buffer pointers.
    if (!d_tree_meta_.p) d_tree_meta_.alloc(sizeof(Q4TreeMetaDev));
    const size_t need_s = (size_t) Q4TreeSpec::MAX_FORKS * c.ssm_v_heads * c.ssm_state * c.ssm_state * sizeof(float);
    const size_t need_c = (size_t) Q4TreeSpec::MAX_FORKS * c.ssm_v_heads * 3 * c.ssm_state * (c.ssm_conv - 1) * sizeof(float);
    if (gdn_tree_fork_s_.n < need_s) gdn_tree_fork_s_.alloc(need_s);
    if (gdn_tree_fork_c_.n < need_c) gdn_tree_fork_c_.alloc(need_c);

    const uint64_t mode_tag = ((uint64_t) (kvq8_ ? 1 : 0)) |
                              ((uint64_t) (kv_rotor_ ? 1 : 0) << 1) |
                              ((uint64_t) (qsa_ip_q8_ ? 1 : 0) << 2) |
                              ((uint64_t) (qsa_ip_host_ ? 1 : 0) << 3) |
                              ((uint64_t) (kvh_ ? 1 : 0) << 4) |
                              ((uint64_t) (dfl_ != nullptr ? 1 : 0) << 5) |
                              ((uint64_t) (rs_ ? 1 : 0) << 6) |
                              ((uint64_t) (idx_on_ ? 1 : 0) << 7) |
#ifdef G9_GFX900
                              ((uint64_t) (mv9_pk16_on(m9_.pk16_auto) ? 1 : 0) << 8) |
#endif
                              ((uint64_t) var << 10);

    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; h ^= h >> 29; };
    mix((uint64_t) 3 | ((uint64_t) nt << 4) | (mode_tag << 10));
    mix((uintptr_t) st_); mix(dev >= 0 && dev < 16 ? q4_rb_gen[dev] : 0);
    mix((uint64_t) slot_);
    for (const DevBuf * b : std::initializer_list<const DevBuf *>{&xn_, &q8_, &t_, &qkv_, &z_, &gn_, &qg_, &kk_, &vv_, &q_, &gate_, &ao_, &rsj_, &q8b_, &attn_part_, &gpf_, &gsv_, &qkvs_, &mlog_, &msel_, &mhq_,
                             &hres_, &hxn_, &hli_, &hgate_, &hinj_, &kidx_, &qir_, &qiq_, &qsc_, &qsel_, &qpart_, &kneed_, &kst_, &kmiss_, &logits_, &hbuf_,
                             &pemb_, &pkey_, &pval_, &pg_, &pn_, &pconv_, &rs_bar_, &d_tree_meta_, &gdn_tree_fork_s_, &gdn_tree_fork_c_, &dtap_}) mix((uintptr_t) b->p);
    for (const std::vector<DevBuf> * b : {&kv_k_, &kv_v_, &kv_kf_, &kv_vf_, &ssm_, &conv_, &ik_, &kmap_, &krev_, &kstamp_})
        for (const DevBuf & x : *b) if (x.p) { mix((uintptr_t) x.p); break; }
    for (const Q4Buf & x : ip_) if (x.p) { mix((uintptr_t) x.p); break; }
    for (const uint4 * p : q4_rb16_) if (p) { mix((uintptr_t) p); break; }
    G.key = h;
    if (G.segs.size() > 512) { G9_CK(hipStreamSynchronize(st_)); G.dg.invalidate(); G.segs.clear(); }
    const int r = ts_rank_;
    Q4Step & v = G.v;
    v = Q4Step{};
    if (comm_) {
        TsComm & C = *comm_;
        v.seq = (int) C.seq[r]; v.seq2 = (int) C.seq2[r]; v.seq3 = (int) C.seq3[r];
        C.dg[r] = true;
        C.q0[r][0] = C.seq[r]; C.q0[r][1] = C.seq2[r]; C.q0[r][2] = C.seq3[r];
    }
    v.gen = (int) rs_gen_; v.kstep = kstep_; v.m9 = 0;
    v.past = row; v.row = sel ? row % qsa_W_ : row; v.pos = row + pos_off_; v.poff = pos_off_;
    v.conv = n_past_ & 1; v.pcp = pcp_; v.hcb = kvh_ ? hc_ / P : 0;
#ifdef G9_GFX900
    v.m9 = (int) m9_.seq; m9_.rel = true; m9_.seq0 = m9_.seq; m9_.pre = 0;
#endif
    hinj_p_ = 0; q8_src_ = nullptr;
    G.on = true; G.batched = false; G.tree = true; --G.plain;
    return true;
}

// G9_Q4_BATCH_GRAPH (default 1 on gfx900, 0 elsewhere; 0 to A/B): HIP decode graphs for Qwen4 decode_batch (B = 2..8) on G9_RSPLIT
static bool q4_batch_graph_on() {
    static const bool on = [] {
        if (const char * e = getenv("G9_Q4_BATCH_GRAPH")) return atoi(e) != 0;
        int d = 0; hipDeviceProp_t pr; G9_CK(hipGetDevice(&d)); G9_CK(hipGetDeviceProperties(&pr, d));
        return strncmp(pr.gcnArchName, "gfx900", 6) == 0;
    }();
    return on && q4_graph_cols() > 0;
}

// a decode_batch pass (mode 2) of B (2..BMAX) single-token columns on G9_RSPLIT
bool Qwen35::q4g_begin_batch(const int * slots, int B) {
    const QwenConfig & c = c_;
    if (!q4_batch_graph_on() || B < 2 || B > BMAX || B > q4_graph_cols() || !rs_ || !comm_ || !c.qwen4 || vseg_n_ > 0 || vc_ != 1) return false;
    if (!q4g_) q4g_.reset(new Q4Graphs);
    Q4Graphs & G = *q4g_;
    ++G.passes; ++G.plain;
    if (G.dev < 0) {
        if (ts_dev_ < 0 || ts_dev_ >= 16 || Q4Graphs::own[ts_dev_]) return false;
        G.dev = ts_dev_; Q4Graphs::own[G.dev] = &G;
#ifdef G9_GFX900
        G.m9 = mv9_step(st_);
#endif
    }
    auto is = [](const char * e, int def) { return !getenv(e) || atoi(getenv(e)) == def; };
    static const bool env_ok = q4_cols() && is("G9_GDN_B", 1) && is("G9_ATTN_B", 1) && is("G9_QSA_B", 1) &&
                               is("G9_IDX_B", 1) && is("G9_HC_B", 1) && is("G9_HC_FUSE", 1) && is("G9_HC_DM", 3) && !getenv("G9_HC_SLOW");
    if (!env_ok || split_ || dfl_ || card_shared || img_pos_ || kvq8_ || attn_old_ || !fuse_ || prof_lm || pm_ <= 0 || !rs_ko(c) || !rs_fcol(c) ||
        !comm_->lbuf[0] || c.n_head != 8 * c.n_head_kv || c.head_dim != 256 || c.idx_pool <= 0 || c.ple_layer < 0) return false;
    const int P = c.idx_pool, lim = c.idx_topk + P - 1;
    bool all_dense = true, all_sel = true, any_pool = false;
    int max_end = 0, max_blk = 0;
    unsigned non_id_mask = 0;
    for (int b = 0; b < B; ++b) {
        const int s = slots[b];
        if (st_pool_pos(s).p) return false;
        const int pb = st_np(s), end = pb + 1;
        if (end > o_.n_ctx) return false;
        const bool is_sel = qsa_on_ && end > lim;
        if (is_sel) all_dense = false; else all_sel = false;
        max_end = std::max(max_end, end);
        max_blk = std::max(max_blk, end / P);
        if (idx_on_ && end / P > pb / P) any_pool = true;
        if (is_sel && kvh_ && !kvh_id(st_kmap(s))) non_id_mask |= (1u << b);
    }
    if (!all_dense && !all_sel) return false;   // mixed dense + QSA columns launch plainly
    if (all_sel && kvh_ && qsa_S_ < qsa_kb_) return false;
    int var = 0;
    G.nch = G.nblk = 0;
    if (all_sel) {
        int nb = 256;
        while (nb < max_blk) nb *= 2;
        G.nblk = nb;
        var = 256 + __builtin_ctz((unsigned) nb);
        if (any_pool) var |= 1024;
        var |= (int) (non_id_mask << 12);
    } else {
        G.nch = ((max_end + 31) / 32 + 15) / 16 * 16;
        if (G.nch > std::min(attn_nch(), 80)) return false;
        var = G.nch / 16;
        if (any_pool) var |= 1024;
    }
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; h ^= h >> 29; };
    mix((uint64_t) 2 | ((uint64_t) B << 4) | ((uint64_t) var << 12));
    mix((uintptr_t) st_); mix(ts_dev_ < 16 ? q4_rb_gen[ts_dev_] : 0);
    for (const DevBuf * b : std::initializer_list<const DevBuf *>{&xn_, &q8_, &t_, &qkv_, &z_, &gn_, &qg_, &kk_, &vv_, &q_, &gate_, &ao_, &rsj_, &q8b_, &attn_part_, &gpf_, &gsv_, &qkvs_, &mlog_, &msel_, &mhq_,
                             &hres_, &hxn_, &hli_, &hgate_, &hinj_, &kidx_, &qir_, &qiq_, &qsc_, &qsel_, &qpart_, &kneed_, &kst_, &kmiss_, &logits_, &hbuf_,
                             &pemb_, &pkey_, &pval_, &pg_, &pn_, &rs_bar_}) mix((uintptr_t) b->p);
    for (int b = 0; b < B; ++b) {
        const int s = slots[b];
        mix((uint64_t) s);
        mix((uintptr_t) st_pconv(s).p);
        for (const std::vector<DevBuf> * v : {&st_kv(s, false), &st_kv(s, true), &st_ssm(s), &st_conv(s), &st_ik(s), &st_kmap(s)})
            for (const DevBuf & x : *v) if (x.p) { mix((uintptr_t) x.p); break; }
        for (const Q4Buf & x : st_ip(s)) if (x.p) { mix((uintptr_t) x.p); break; }
    }
    for (const uint4 * p : q4_rb16_) if (p) { mix((uintptr_t) p); break; }
    G.key = h;
    if (G.segs.size() > 512) { G9_CK(hipStreamSynchronize(st_)); G.dg.invalidate(); G.segs.clear(); }
    const int r = ts_rank_;
    TsComm & C = *comm_;
    Q4Step & v = G.v;
    v = Q4Step{};
    v.seq = (int) C.seq[r]; v.seq2 = (int) C.seq2[r]; v.seq3 = (int) C.seq3[r];
    v.gen = (int) rs_gen_; v.kstep = kstep_; v.m9 = 0;
    Q4BStep & bv = G.bv;
    bv = Q4BStep{};
    for (int b = 0; b < B; ++b) {
        const int s = slots[b], pb = st_np(s), po = st_po(s);
        bv.past[b] = pb;
        bv.row[b] = all_sel ? pb % qsa_W_ : pb;
        bv.pos[b] = pb + po;
        bv.poff[b] = po;
        bv.conv[b] = pb & 1;
        bv.pcp[b] = st_pcp(s);
        bv.hcb[b] = kvh_ ? st_hc(s) / P : 0;
        bv.j0[b] = (pb + 1) / P > pb / P ? pb / P : -1;
    }
#ifdef G9_GFX900
    v.m9 = (int) m9_.seq; m9_.rel = true; m9_.seq0 = m9_.seq; m9_.pre = 0;
#endif
    C.dg[r] = true;
    C.q0[r][0] = C.seq[r]; C.q0[r][1] = C.seq2[r]; C.q0[r][2] = C.seq3[r];
    hinj_p_ = 0; q8_src_ = nullptr;
    G.on = true; G.batched = true; G.tree = false; --G.plain;
    return true;
}

void Qwen35::q4g_end() {
    if (!q4g_on()) return;
    q4g_->on = false;
    q4g_->batched = false;
    q4g_->tree = false;
    if (comm_) comm_->dg[ts_rank_] = false;   // (one card: Qwen3.8-27B, graph27.inc)
#ifdef G9_GFX900
    m9_.rel = false;
#endif
}

template <class F> void Qwen35::q4g_run(F f) {
    if (!q4g_on()) { f(); return; }
    Q4Graphs & G = *q4g_;
    Q4Graphs::Seg & S = G.segs[G.key];
    const int r = ts_rank_;
    // TsComm's counters of this card; one card (Qwen3.8-27B, graph27.inc) has none: zeros that nothing moves
    uint32_t q1 = 0, q2 = 0, q3 = 0;
    bool nog1 = false;
    uint32_t & cs1 = comm_ ? comm_->seq[r] : q1, & cs2 = comm_ ? comm_->seq2[r] : q2, & cs3 = comm_ ? comm_->seq3[r] : q3;
    bool & nog = comm_ ? comm_->nog[r] : nog1;
    uint32_t * const m9q =
#ifdef G9_GFX900
        &m9_.seq, * const m9p = &m9_.pre;
#else
        nullptr, * const m9p = nullptr;
#endif
    // the host's side of a pass: how far it is (get), and back there or on by as much as another (set)
    auto get = [&] {
        Q4Graphs::Seg a;
        a.seq = cs1; a.seq2 = cs2; a.seq3 = cs3; a.gen = rs_gen_; a.kstep = (uint32_t) kstep_;
        a.q8 = q8_src_; a.inj = hinj_p_; a.qst = qst_;
        if (m9q) { a.m9 = *m9q; a.pre = *m9p; }
        return a;
    };
    auto set = [&](const Q4Graphs::Seg & a) {
        cs1 = a.seq; cs2 = a.seq2; cs3 = a.seq3; rs_gen_ = a.gen; kstep_ = (int) a.kstep;
        q8_src_ = a.q8; hinj_p_ = a.inj; qst_ = a.qst;
        if (m9q) { *m9q = a.m9; *m9p = a.pre; }
    };
    const Q4Graphs::Seg a = get();
    if (S.ready && !DGraphs::checking()) {   // replayed: f does not run, this is the host's side of it
        G.dg.launch(G.key, st_, f);
        if (G.tree) ++tree_graph_replays_;
        Q4Graphs::Seg b = S;
        b.seq += a.seq; b.seq2 += a.seq2; b.seq3 += a.seq3; b.gen += a.gen; b.kstep += a.kstep; b.m9 += a.m9;
        set(b);
        return;
    }
    // plainly; a key's first pass also makes the buffers of a first use, which no graph may hold
    static const int aft = getenv("G9_Q4_GRAPH_AFTER") ? std::max(1, atoi(getenv("G9_Q4_GRAPH_AFTER"))) : 1;
    nog = false;
    if (S.seen && DGraphs::checking()) G.dg.launch(G.key, st_, f);
    else f();
    if (nog) S.no = true;
    if (S.ready || S.no || S.seen++ < aft) return;
    // and captured while the GPU runs it: the host's side once more from where the pass began, to the same end
    const auto t0 = std::chrono::steady_clock::now();
    const int seen = S.seen;
    const Q4Graphs::Seg e = get();
    set(a);
    G.dg.capture(G.key, st_, f);
    S = get();
    if (S.seq != e.seq || S.seq2 != e.seq2 || S.seq3 != e.seq3 || S.gen != e.gen || S.kstep != e.kstep || S.m9 != e.m9) throw std::runtime_error("qwen4: a decode graph's two passes differ");
    S.seq -= a.seq; S.seq2 -= a.seq2; S.seq3 -= a.seq3; S.gen -= a.gen; S.kstep -= a.kstep; S.m9 -= a.m9;
    S.seen = seen; S.ready = true;
    G.cap_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
}
