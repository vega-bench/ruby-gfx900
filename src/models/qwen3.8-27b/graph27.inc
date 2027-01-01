// Decode graphs of Qwen3.8-27B (G9_27B_GRAPH, default 0; dgraph.h, docs/dev/decode-graphs.md): decode()'s one column and forward_n()'s
// 1 .. NMAX (an MTP check), captured once a key and replayed, on one card and on each rank of the tensor split (G9_TSPLIT), each card its
// own graphs on its own stream. Included by qwen35.hip after qwen4_graph.inc (inside namespace g9): it is that file's machinery (Q4Graphs, Q4Step, QInt, q4g_run, q4g_end) with a
// begin of its own.
//
// What changes from pass to pass, and where a graph takes it from (rule 1):
//   the input row         the host's embedding, uploaded before the graph from pinned memory (q4_stage; rule 3), into xres_[cur_]
//   KV row, RoPE position k_attn_prep: Q4Step::row / ::pos (layer_attn's q4g_on path, as Qwen4's)
//   attention length      k_attn_split2 (k_attn_split with G9_ATTN2=0): n_kv from Q4Step::past + 1; the grid uses a power-of-2
//                         chunk count nch (8, 16, 32, 64, 128, 256 clamped to attn_nch(), matching k_attn_combine's power-of-2
//                         tree) with decode()'s own chunk size CH for this length (both in the key: 6 buckets below 32*attn_nch(),
//                         then CH steps every 32 attn_nch() tokens). Chunks past the last key are empty (m = -inf: k_attn_combine
//                         skips them and adds exact +0.0f only), so attention is the plain launch's bit for bit while cutting empty
//                         chunk launches and attn_part_ HBM reads by 2x-32x at short/medium contexts.
//   GDN conv window half  k_gdn_head: Q4Step::conv (n_past & 1), as Qwen4's
//   TsComm's seq          k_ts_sum / k_ts_lm_gather (G9_TS_LM=1): TsComm::sq (dg[r]: the pass's count on the device plus a fixed
//                         offset; rule 7). The pointers G9_RS_P2P moves (dbuf, dfl, lb, lf) are fixed at start: a graph may hold them
//   Mv9Buf::seq (gfx900)  counted from the pass's start as Qwen4's (covering k_mv9 and k_mv9_pk16 in forward_n)
// The host's side (rule 8): TsComm's counters, q8_src_ and the mv9 counters through q4g_run's Seg; cur_ (xres_'s ping-pong) flips twice a
// layer, so a pass leaves it where it found it (decode() checks), and the buffer it starts in is in the key.
//
// Left plain (g27_begin false): M-RoPE positions from the caller (images), image rows, the q8_0 KV cache, G9_ATTN_OLD, the layer split
// (G9_SPLIT), the row split (G9_RSPLIT: rsplit27.inc's joins and the head output joins are not audited for graphs), DFlash, a reader
// sharing the card, a queued decode group (decode_batch_begin's pinned rows), the debug envs, prefill / mtp / decode_batch; a check across a
// change of the chunk size, or of more than one column with other than 6 query heads a K / V head or G9_ATTN2=0.
// forward_n's columns go through the plain path's groups (layer_attn), its hbuf_ copy is a kernel (k_q4g_copy).
// The key: the chunk size, the state slot and every buffer the pass touches (a slot switch, a realloc: another graph).
//
// G9_GRAPH_CHECK=1 checks it as Qwen4's (tools/dgraph_check.cpp): every launch inside q4g_run against the key's first pass.

static bool attn2_on();   // qwen35.hip (G9_ATTN2), below this include

__global__ void k_g27_step(Q4Step v, int * m9) {
    if (blockIdx.x == 0 && threadIdx.x == 0) { g_q4_step = v; if (m9) *m9 = v.m9; }
}

// G9_27B_GRAPH (default 1 on gfx900, 0 elsewhere; 0 disables). G9_GRAPH=0 turns it off too
static bool g27_graph_on() {
    static const bool on = [] {
        const char * e = getenv("G9_27B_GRAPH");
#ifdef G9_GFX900
        const bool want = !e || !*e || atoi(e) != 0;
#else
        const bool want = e && atoi(e) != 0;
#endif
        if (!want || !DGraphs::enabled()) return false;
        static const char * dbg[] = {"G9_PARTS", "G9_ATTN_PERTOK", "G9_ATTN_PF_OLD", "G9_RS_TRACE"};   // results read or events recorded inside a pass
        for (const char * d : dbg) if (getenv(d)) return false;
        return true;
    }();
    return on;
}

// a pass (mode 0 decode(), 1 forward_n()) of n columns from KV row `row` on: is there a graph form for it (no: launched plainly), its key, its Q4Step
bool Qwen35::g27_begin(int mode, int n, int row) {
    const QwenConfig & c = c_;
    if (!g27_graph_on() || c.qwen4 || rs_ || split_ || dfl_ || card_shared || img_pos_ || kvq8_ || attn_old_ || prof_lm || gq_ >= 0) return false;
    if (c.head_dim != 256 || row + n > o_.n_ctx || !c.n_head_kv || c.n_head % c.n_head_kv) return false;
    const int A = attn_nch();   // decode()'s chunking of k keys (layer_attn): A chunks at most, of a multiple of 32
    auto chf = [A](int k) { return 32 * (((k + 31) / 32 + A - 1) / A); };
    const int CH = chf(row + n);
    // more columns: the multi-query kernels, whose columns share a chunk size (else layer_attn launches a column at a time)
    static const bool multi = attn2_on();
    if (n > 1 && (!multi || c.n_head / c.n_head_kv != 6 || chf(row + 1) != CH)) return false;
    if (!q4g_) q4g_.reset(new Q4Graphs);
    Q4Graphs & G = *q4g_;
    G.q27 = true;
    ++G.passes; ++G.plain;
    if (G.dev < 0) {   // g_q4_step is the card's: the first engine on it that asks has it
        int dev = ts_dev_;
        if (!comm_) G9_CK(hipGetDevice(&dev));   // one card: ts_dev_ is not set
        if (dev < 0 || dev >= 16 || Q4Graphs::own[dev]) return false;
        G.dev = dev; Q4Graphs::own[dev] = &G;
#ifdef G9_GFX900
        G.m9 = mv9_step(st_);
#endif
    }
    // Power-of-2 bucket of active chunks (min(A, 8) .. A): matches k_attn_combine's pairwise tree with exact bit-identity
    const int need_nch = (row + n + CH - 1) / CH;
    int nch = std::min(A, 8);
    while (nch < need_nch && nch < A) nch <<= 1;
    if (nch > A) nch = A;
    G.nch = nch; G.ch = CH; G.nblk = 0;
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; h ^= h >> 29; };
    mix((uint64_t) 27 | (uint64_t) (CH / 32) << 8 | (uint64_t) cur_ << 40 | (uint64_t) n << 44 | (uint64_t) mode << 52 | (uint64_t) ts_lm_ << 56);
    mix((uint64_t) nch);
    mix((uintptr_t) st_); mix((uint64_t) slot_);
    for (const DevBuf * b : std::initializer_list<const DevBuf *>{&xres_[0], &xres_[1], &xn_, &q8_, &q8b_, &t_, &qkv_, &z_, &beta_, &alpha_, &co_, &g_, &b_, &go_, &gn_, &qg_, &kk_, &vv_, &q_,
                             &gate_, &ao_, &fg_, &fu_, &fh_, &logits_, &attn_part_, &hbuf_, &qkvs_, &gsv_, &gpf_})
        mix((uintptr_t) b->p);
    for (const std::vector<DevBuf> * b : {&kv_k_, &kv_v_, &ssm_, &conv_})
        for (const DevBuf & x : *b) mix((uintptr_t) x.p);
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
    v.gen = (int) rs_gen_; v.kstep = kstep_;
    v.past = row; v.row = row; v.pos = row + pos_off_; v.poff = pos_off_;
    v.conv = n_past_ & 1;
#ifdef G9_GFX900
    v.m9 = (int) m9_.seq; m9_.rel = true; m9_.seq0 = m9_.seq; m9_.pre = 0;
#endif
    q8_src_ = nullptr;   // a pass reads no old value of it
    G.on = true; --G.plain;
    k_g27_step<<<1, 1, 0, st_>>>(v, G.m9);   // plain, before the graph: its values are arguments here
    return true;
}

int Qwen35::q4g_ch() const { return q4g_->ch; }
