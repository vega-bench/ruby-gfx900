// Nemotron-Labs-Cascade-3 30B-A3B (arch "nemotron_h_moe" / Arch::NEMOTRON) in g9-server.
// Included by g9-server.cpp after FlintEngine (with Cascade, CheckpointStore, NgramStack, RepoNgramIndex,
// g9-grammar-spec.h, and Metrics already visible).
//
// Features (Wave 26 Track F):
//   - Single-sequence prefix reuse + multi-stage-safe recurrent-state checkpoints (--sys-checkpoint / --edit-checkpoint)
//   - Lossless speculative verification via Cascade::verify_n() + commit_verify() (up to 16 columns)
//   - NgramStack / LookupIndex + lookup_strip + G9_REPO_INDEX drafting (G9_CASCADE_LOOKUP=0 / G9_LOOKUP=0 disables)
//   - Grammar Jump-Forward (G9_GRAMMAR_JUMP=1) & Draft Filtering (G9_GRAMMAR_FILTER=1) with live /metrics counters
//   - Thinking budget close_think support + client cancellation between prefill chunks

struct SoloModel {
    virtual ~SoloModel() = default;
    virtual const char * name() const = 0;
    virtual int n_vocab() const = 0;
    virtual int n_embd() const = 0;
    virtual int chunk() const = 0;
    virtual int n_past() const = 0;
    virtual int spec_max() const = 0;
    virtual void reset() = 0;
    virtual void read(const int32_t * ids, int n, float * logits) = 0;
    virtual void resume(const int32_t * seq, int n) = 0;
    virtual void verify_n(const int32_t * tokens, int K) = 0;
    virtual void verify_argmax(int32_t * ids) const = 0;
    virtual void verify_logits_to_host(int row, float * out) const = 0;
    virtual void commit_verify(int n_accept) = 0;
    virtual std::vector<StateRegion> regions() const = 0;
    virtual hipStream_t stream() const = 0;
    virtual void sync() const = 0;
};

struct SoloCascade final : SoloModel {
    Cascade m;
    SoloCascade(const GGUFFile & f, int n_ctx) : m(f, n_ctx) {}
    const char * name() const override { return "Cascade-3"; }
    int n_vocab() const override { return m.n_vocab(); }
    int n_embd() const override { return CASCADE_N_EMBD; }
    int chunk() const override { return m.eff_chunk(); }
    int n_past() const override { return m.n_past(); }
    int spec_max() const override { return m.spec_max(); }
    void reset() override { m.reset(); }
    void read(const int32_t * ids, int n, float * lg) override {
        m.read(ids, n, lg != nullptr);
        if (lg) m.logits_to_host(lg);
    }
    void resume(const int32_t * seq, int n) override { m.resume(seq, (size_t) n); }
    void verify_n(const int32_t * tokens, int K) override { m.verify_n(tokens, K); }
    void verify_argmax(int32_t * ids) const override { m.verify_argmax(ids); }
    void verify_logits_to_host(int row, float * out) const override { m.verify_logits_to_host(row, out); }
    void commit_verify(int n_accept) override { m.commit_verify(n_accept); }
    std::vector<StateRegion> regions() const override { return m.state_regions(); }
    hipStream_t stream() const override { return m.stream(); }
    void sync() const override { m.sync(); }
};

class SoloEngine final : public GenEngine {
public:
    SoloEngine(const std::string & path, int n_ctx, int dev = 0)
        : n_ctx_(n_ctx), dev_(dev),
          lookup_on_((!getenv("G9_CASCADE_LOOKUP") || atoi(getenv("G9_CASCADE_LOOKUP")) != 0) &&
                     (!getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0)) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev_));
        f_.open(path);
        const ModelConfig mc = load_config(f_);
        if (!Cascade::matches(mc)) throw std::runtime_error("SoloEngine: unsupported architecture");
        auto sc = std::make_unique<SoloCascade>(f_, n_ctx_);
        fprintf(stderr, "g9-server: Cascade-3: %d stage%s, %s KV, chunk %d, verify_n up to %d cols, lookup %s\n",
                sc->m.n_stages(), sc->m.n_stages() == 1 ? "" : "s", cascade_kv_name(sc->m.kv_type()),
                sc->chunk(), sc->spec_max(), lookup_on_ ? "on (NgramStack + G9_REPO_INDEX)" : "off");
        m_ = std::move(sc);
        if (lookup_on_) {
            repo_idx_ = g9_build_repo_index(*tx);
            if (repo_idx_) stack_.set_repo_index(repo_idx_.get());
        }
        ck_ = std::make_unique<CheckpointStore>(m_->regions(), 0, ckpt_host_bytes());
        warmup();
    }

    int n_slots() const override { return 1; }
    int n_embd() const override { return m_->n_embd(); }

    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        SoloModel & m = *m_;
        const int n = std::min(m.chunk() + 16, n_ctx_ - CASCADE_SPEC_MAX - 8);
        if (n < 4) return;
        std::vector<int32_t> w((size_t) n);
        for (int i = 0; i < n; ++i) w[(size_t) i] = (int32_t) ((1000 + (int64_t) i * 7 % 997) % m.n_vocab());
        std::vector<float> lg((size_t) m.n_vocab());
        m.reset();
        for (int a = 0; a < n;) {
            const int k = std::min(m.chunk(), n - a);
            m.read(&w[(size_t) a], k, a + k == n ? lg.data() : nullptr);
            a += k;
        }
        m.read(&w[0], 1, lg.data());
        if (m.spec_max() >= 2 && m.n_past() + 4 <= n_ctx_) {
            int32_t am[CASCADE_SPEC_MAX] = {};
            m.verify_n(w.data(), std::min(4, m.spec_max()));
            m.verify_argmax(am);
            m.commit_verify(1);
        }
        m.sync();
        m.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n",
                std::chrono::duration<double>(clk::now() - t0).count());
    }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r,
                    const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_)
            throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        if (!r.imgs.empty()) throw std::runtime_error("Cascade-3 takes text only");

        LookupIndex alt;
        if (lookup_on_) alt.extend(lookup_strip(*tx, T));

        const auto gone = [&] { return r.gone && r.gone->load(std::memory_order_relaxed); };
        std::lock_guard<std::mutex> lk(mu_);
        G9_CK(hipSetDevice(dev_));
        SoloModel & m = *m_;
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        if (gone()) {
            out.finish = "cancelled";
            fprintf(stderr, "g9-server: the client left before its request began (%d prompt tokens)\n", N);
            on_text(out.text, true);
            return out;
        }

        const auto t0 = clk::now();
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min<size_t>(L, (size_t) (N - 1));
        if (L < cur_.size() || m.n_past() != (int) cur_.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + L);
            const size_t rr = ck_ ? ck_->restore_longest(pre, m.stream()) : 0;
            if (rr == 0) m.reset();
            else {
                m.sync();
                m.resume(T.data(), (int) rr);
            }
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ck_ && ckpt_drop_past()) ck_->drop_after(L);
        out.n_reused = (int) L;

        std::vector<float> lg((size_t) m.n_vocab());
        try {
            auto feed = [&](int a, int e) {
                while (a < e) {
                    const int n = std::min(m.chunk(), e - a);
                    m.read(&T[(size_t) a], n, a + n == N ? lg.data() : nullptr);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    if (a < N && gone()) throw ReadGone();
                }
            };
            if (ck_ && N - 1 >= 256 && (int) L < N - 1) {
                ck_->prefill(T, (int) L, m.stream(), feed, [&] { m.sync(); }, {},
                             sys_checkpoint ? r.sys_end : 0, edit_checkpoint);
                feed(N - 1, N);
            } else {
                feed((int) L, N);
            }
            if (lookup_on_) {
                ix_.sync(cur_);
                stack_.begin_reply(cur_, alt.tok);
            }

            Sampler smp(r.sp, m.n_vocab());
            if (r.grammar) smp.set_tool_grammar(*tx, *r.grammar);
            smp.begin_reply();

            const auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
            size_t maxstop = 0;
            for (auto & s : r.stop) maxstop = std::max(maxstop, s.size());
            out.finish = "length";

            int think_budget = 0, n_think = 0;
            bool in_think = false, wrap_now = false;
            std::vector<int32_t> wrap_toks;
            if (r.think_room && r.think_end >= 0 && r.logprobs < 0) {
                think_budget = max_new >= 1024 ? max_new - std::min(std::max(512, max_new / 4), max_new / 2) : 0;
                if (r.think_max > 0) think_budget = think_budget ? std::min(think_budget, r.think_max) : r.think_max;
                in_think = r.think_open;
                if (think_budget > 0) {
                    wrap_toks = tx->tokenize("\n\n" + r.think_msg + "\n", false, false);
                    wrap_toks.push_back(r.think_end);
                }
            }

            auto pick = [&]() -> int32_t {
                int32_t y = smp.sample(lg.data());
                if (!smp.allowed(y)) y = smp.sample_allowed(lg.data(), y);
                return y;
            };
            auto took = [&](const int32_t * toks, int n) {
                cur_.insert(cur_.end(), toks, toks + n);
                if (!lookup_on_) return;
                for (int i = 0; i < n; ++i) ix_.push(toks[i]);
                stack_.observe_tokens(toks, n);
            };
            auto emit = [&](int32_t t) -> bool {
                smp.accept(t);
                if (tx->is_eog(t)) { out.finish = "stop"; return false; }
                if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), t, r.logprobs));
                const size_t before_piece = out.text.size();
                out.text += tx->piece(t, std::binary_search(r.keep.begin(), r.keep.end(), t));
                ++out.n_gen;
                if (trim_new_stop(out.text, before_piece, r.stop, out.stop_word)) { out.finish = "stop"; return false; }
                if (think_budget > 0) {
                    if (t == r.think_end) in_think = false;
                    else if (t == r.think_start) in_think = true;
                    else if (in_think) ++n_think;
                    if (in_think && n_think >= think_budget && utf8_ok(out.text) == out.text.size()) wrap_now = true;
                }
                const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; return false; }
                if (out.n_gen >= max_new) return false;
                if (gone()) { out.finish = "cancelled"; return false; }
                return true;
            };
            auto close_think = [&](int32_t & y) -> bool {
                wrap_now = false;
                const int k = (int) wrap_toks.size();
                const bool room = k > 0 && max_new - out.n_gen - k >= 1 && m.n_past() + 1 + k + 8 <= n_ctx_;
                think_budget = 0;
                if (!room) return false;
                fprintf(stderr, "g9-server: Cascade-3: thinking closed at %d tokens, %d left for the answer\n",
                        n_think, max_new - out.n_gen - k);
                in_think = false;
                m.read(&y, 1, nullptr);
                took(&y, 1);
                for (int32_t t : wrap_toks) {
                    smp.accept(t);
                    out.text += tx->piece(t, std::binary_search(r.keep.begin(), r.keep.end(), t));
                    ++out.n_gen;
                }
                for (int a = 0; a < k;) {
                    const int n = std::min(m.chunk(), k - a);
                    m.read(&wrap_toks[(size_t) a], n, a + n == k ? lg.data() : nullptr);
                    a += n;
                }
                took(wrap_toks.data(), k);
                y = pick();
                return true;
            };

            const bool spec = m.spec_max() > 1 && r.logprobs < 0 &&
                              g9_grammar_allow_spec(r.grammar != nullptr, r.grammar ? r.grammar->grammar_lazy : true);
            const bool greedy_fast = r.sp.temp <= 0.f && !r.sp.penalties() && !r.grammar && r.logprobs < 0;
            g9_grammar_stats gstats;
            long lk_cycles = 0, lk_drafts = 0, lk_acc = 0;
            bool run = false;
            int32_t y = max_new > 0 ? pick() : 0;
            bool more = max_new > 0 && emit(y);
            while (more) {
                if (wrap_now && close_think(y)) { more = emit(y); continue; }
                int32_t col[CASCADE_SPEC_MAX] = {};
                int32_t am[CASCADE_SPEC_MAX] = {};
                col[0] = y;
                const int room = spec ? std::min({m.spec_max() - 1, max_new - out.n_gen - 1, n_ctx_ - m.n_past() - 2}) : 0;
                int nd = 0;
                bool from_grammar = false;
                if (room > 0) {
                    // Forced-span grammar jump (>= 2 tokens) goes straight to verify_n.
                    if (room >= 2 && g9_grammar_spec_enabled() && smp.constrained()) {
                        const g9_grammar_stats gs0 = gstats;
                        nd = g9_grammar_try_jump(smp, col + 1, room, 2, &gstats);
                        g9_met_record_grammar(gs0, gstats);
                        if (nd >= 2) from_grammar = true;
                    }
                    // Otherwise draft via NgramStack / LookupIndex / G9_REPO_INDEX.
                    if (nd == 0 && lookup_on_) {
                        const int nh = (int) cur_.size() + 1;
                        int c = 0;
                        const int len = stack_.offer_stacked(
                            ix_, alt, [&](int i) { return i < nh - 1 ? cur_[(size_t) i] : y; },
                            nh, col + 1, room, c);
                        if (len > 0 && c > 0) {
                            nd = (!run || len < LK_WIDE) ? std::min(c, LK_FIRST) : c;
                        }
                    }
                    // Grammar draft filtering / forced-span extension (100% lossless).
                    if (!from_grammar && g9_grammar_spec_enabled() && smp.constrained()) {
                        const g9_grammar_stats gs0 = gstats;
                        nd = g9_grammar_augment_drafts(smp, col + 1, nd, room, &gstats, &from_grammar);
                        g9_met_record_grammar(gs0, gstats);
                    }
                }

                if (nd == 0) {
                    m.read(&y, 1, lg.data());
                    took(&y, 1);
                    y = pick();
                    more = emit(y);
                    run = false;
                } else {
                    m.verify_n(col, nd + 1);
                    if (greedy_fast) m.verify_argmax(am);
                    int a = 0;
                    for (;; ++a) {
                        if (greedy_fast) {
                            y = am[a];
                        } else {
                            m.verify_logits_to_host(a, lg.data());
                            y = pick();
                        }
                        const bool held = a < nd && y == col[a + 1];
                        more = emit(y);
                        if (!held || !more || wrap_now) break;
                    }
                    m.commit_verify(a + 1);
                    took(col, a + 1);
                    ++out.cycles;
                    out.accepted += a;
                    auto & by = out.by[1];
                    ++by.cycles; by.tokens += nd; by.kept += a;
                    if (!from_grammar) { ++lk_cycles; lk_drafts += nd; lk_acc += a; }
                    run = !from_grammar && a == nd;
                }
            }
            if (lk_cycles > 0)
                fprintf(stderr, "g9-server: Cascade-3 lookup: %ld of %ld drafts kept in %ld cycles\n",
                        lk_acc, lk_drafts, lk_cycles);
            gstats.log("g9-server: Cascade-3");
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        } catch (const ReadGone &) {
            if (m.n_past() == (int) cur_.size() && cur_.size() > L && ck_) {
                m.sync();
                ck_->save(cur_, m.stream());
                m.sync();
                fprintf(stderr, "g9-server: Cascade-3: the client left while its prompt was read: %zu tokens kept\n", cur_.size());
            } else {
                m.reset();
                cur_.clear();
            }
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
        } catch (...) {
            try { m.reset(); } catch (...) {}
            cur_.clear();
            if (ck_) ck_->clear();
            throw;
        }
        fprintf(stderr, "g9-server: Cascade-3 prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n",
                out.n_prompt, out.n_reused, out.t_prompt, out.n_gen, out.finish.c_str(),
                out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        on_text(out.text, true);
        return out;
    }

private:
    static constexpr int LK_FIRST = 7;
    static constexpr int LK_WIDE  = 24;

    GGUFFile f_;
    std::unique_ptr<SoloModel> m_;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;
    LookupIndex ix_;
    std::shared_ptr<NgramPools> pools_ = std::make_shared<NgramPools>();
    NgramStack stack_{pools_};
    std::shared_ptr<RepoNgramIndex> repo_idx_;
    int n_ctx_, dev_ = 0;
    bool lookup_on_ = true;
    std::mutex mu_;
};
