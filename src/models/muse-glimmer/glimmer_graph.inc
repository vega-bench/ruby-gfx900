// Decode graphs of Glimmer (dgraph.h, docs/dev/decode-graphs.md): decode() and forward_n() (1 .. NMAX columns), each card its
// own graphs on its own stream. Included by glimmer.hip (inside namespace g9).
//
// A graph holds a pass from layer 0's matvecs to the softcap. Before it, launched plainly: the pass's values (k_gl_step ->
// g_gl_step: first position, ring wrap, all-reduce count), the upload of the input rows and the first norm, which reads them
// (a copy right before a replayed graph is not ordered before it: rule 3). After it: the drafter's ingest, argmax / top-k.
//
// The key: columns, one row's logits or all, taps, the buffers, the active slot (its KV pointers), and the key chunks of k_gl_attn(_v2)'s grids (dec_nch, rounded up:
// blocks past a column's keys write an empty partial, which k_gl_comb skips, so the sums are the plain pass's bit for bit).
// Left plain: prefill chunks, decode_batch of two or more slots and verify_batch, G9_GL_VERIFY_GEMM's verify, and passes below position 64 (one chunk: k_gl_attn writes the
// output projection's activations itself; k_gl_attn_v2 always goes through k_gl_comb).

struct GlGraphs {
    // what a graph leaves behind on the host: how far the all-reduce count went
    struct Seg { int seen = 0; bool ready = false, no = false; uint32_t seq = 0; };
    DGraphs dg;
    int dev = -1;           // g_gl_step is the card's: one engine has it (own)
    std::map<uint64_t, Seg> segs;
    bool on = false;        // a pass with a graph form runs
    uint64_t key = 0;
    int nch[2] = {0, 0};    // k_gl_attn(_v2)'s key chunks, global / sliding-window layers
    long passes = 0, plain = 0, cap_us = 0;
    static GlGraphs * own[16];
    ~GlGraphs() {
        if (dev >= 0) own[dev] = nullptr;
        static const bool st = getenv("G9_GRAPH_STAT") != nullptr;
        if (st) fprintf(stderr, "glimmer graphs (card %d): %ld passes, %ld of them plain; %d graphs captured in %.1f ms, %lld replays\n", dev, passes, plain,
                        dg.captures(), cap_us / 1e3, (long long) dg.replays());
    }
};
GlGraphs * GlGraphs::own[16] = {};
static std::mutex gl_own_mu;   // the ranks ask at the same time

bool Glimmer::graph_on() const { return gg_ && gg_->on; }
// two ranks on one card (their kernels would wait for each other), or sums on the host: nothing to record
bool Glimmer::graphs_ok() const { return !(comm_ && comm_->dev[0] == comm_->dev[1]) && !(commn_ && !commn_->c.graph_safe()); }
DInt Glimmer::gd_p0(int p0) const { return graph_on() ? DInt::rel(0) : DInt(p0); }
DInt Glimmer::gd_sb() const { return graph_on() ? DInt::rel(0) : DInt(ring_); }

void Glimmer::graph_stats(int & captured, int64_t & replayed) const {
    captured = gg_ ? gg_->dg.captures() : 0;
    replayed = gg_ ? gg_->dg.replays() : 0;
}

// chunks a grid is made for: steps of 8 to 64, then of 16
static int gl_nch_up(int n, int cap) {
    const int s = n <= 64 ? 8 : 16;
    return std::min(cap, (n + s - 1) / s * s);
}

bool Glimmer::graph_begin(int nt, int lm, const float * host, bool gemm, bool w4y_direct) {
    static const bool env = env_int("G9_GL_GRAPH", 1) != 0 && DGraphs::enabled();
    // the ranks must decide alike (the order of the head and the ingest depends on it): only on what they share
    if (!env || !gr_on_ || gemm || host || nt > NMAX || !(lm == 2 || (lm == 1 && nt == 1)) || n_past_ < 64) return false;
    if (dev_ < 0 || dev_ >= 16 || !graphs_ok()) return false;
    if (!gg_) gg_ = std::make_unique<GlGraphs>();
    GlGraphs & G = *gg_;
    if (G.dev < 0) {
        std::lock_guard<std::mutex> l(gl_own_mu);
        if (GlGraphs::own[dev_]) {
            if (tsplit()) throw std::runtime_error("glimmer: a second model on a card of the tensor split (G9_GL_GRAPH=0 runs both)");
            return false;
        }
        G.dev = dev_; GlGraphs::own[dev_] = &G;
    }
    ++G.passes;
    const int p0 = n_past_;
    const bool tr = tree_.n > 0;
    G.nch[0] = gl_nch_up(tr ? dec_nch_tree(nt, p0, 0) : dec_nch(nt, p0, 0), nchmax_);
    G.nch[1] = gl_nch_up(tr ? dec_nch_tree(nt, p0, c_.n_swa) : dec_nch(nt, p0, c_.n_swa), nchmax_);
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; h ^= h >> 29; };
    mix((uint64_t) nt | (uint64_t) lm << 8 | (uint64_t) cur_ << 12 | (uint64_t) w4y_direct << 13 | (uint64_t) tap_on_ << 14 | (uint64_t) tap_both_ << 15 |
        (uint64_t) G.nch[0] << 16 | (uint64_t) G.nch[1] << 32 | (uint64_t) slot_ << 48);   // the slot: its K and V are among the arguments
    mix(tr ? 1ull : 0ull);
    for (const DevBuf * b : {&w4y_, &tapb_, &logits_}) mix((uintptr_t) b->p);
    for (int il : taps_) mix((uint64_t) il);
    G.key = h;
    if (G.segs.size() > 512) { G9_CK(hipStreamSynchronize(st_)); G.dg.invalidate(); G.segs.clear(); }
    GlStep v{p0, ring_, 0, 0};
    if (comm_) {
        v.seq = (int) comm_->seq[rank_];
        comm_->rel[rank_] = true;
        comm_->q0[rank_] = comm_->seq[rank_];
    }
    if (commn_) {   // CommN reads the count through a pointer, not from g_gl_step
        GlTsCommN::Rank & q = commn_->r[rank_];
        q.rel = true;
        q.q0 = q.seq;
        CommN::set_seq(st_, dseq_.as<int>(), q.q0);
    }
    k_gl_step<<<1, 1, 0, st_>>>(v);
    if (tr) k_gl_tree_step<<<1, 1, 0, st_>>>(tree_);
    G.on = true;
    return true;
}

// body launches the graph's kernels: plainly the first time a key is seen (it makes buffers of a first use), plainly and captured
// behind it, while the GPU runs it, the second, replayed from then on
void Glimmer::graph_run(const std::function<void()> & body) {
    GlGraphs & G = *gg_;
    GlGraphs::Seg & S = G.segs[G.key];
    struct End { Glimmer & m; ~End() { m.gg_->on = false; if (m.comm_) m.comm_->rel[m.rank_] = false; if (m.commn_) m.commn_->r[m.rank_].rel = false; } } end{*this};
    uint32_t none = 0, & seq = comm_ ? comm_->seq[rank_] : commn_ ? commn_->r[rank_].seq : none;
    const uint32_t a = seq;
    if (S.ready && !DGraphs::checking()) {
        G.dg.launch(G.key, st_, body);
        seq = a + S.seq;   // the host's side of the pass
        return;
    }
    ++G.plain;
    rec_ok_ = true;
    if (S.seen && DGraphs::checking()) G.dg.launch(G.key, st_, body);
    else body();
    if (!rec_ok_) S.no = true;
    if (S.no || S.seen++ < 1 || DGraphs::checking()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t e = seq;
    const int cur = cur_;
    seq = a;
    G.dg.capture(G.key, st_, body);
    if (seq != e || cur_ != cur) throw std::runtime_error("glimmer: a decode graph's two passes differ");
    S.seq = e - a;
    S.ready = true;
    G.cap_us += (long) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
}
