// Muse Glimmer 1.5 (arch "muse-glimmer") in g9-server, included by g9-server.cpp (after GenEngine, lookup_strip, ImgSpan).
//
// --slots 1: GlimmerEngine, described here. --slots 2 .. 8: GlimmerSlots (below it), the same rules for several sequences.
//
// GlimmerEngine: one sequence (requests queue on its mutex), the dense 30B on one card or both (G9_TSPLIT=a,b: Glimmer
// fans every call out to rank 1 itself). A request shares the longest prefix the state still holds (prefix reuse, as
// InkEngine) and reads the rest in prefill chunks; images enter as embedding rows (prefill_embd). Glimmer's sliding-window
// layers keep only a window (a ring): a rewind below Glimmer::min_rewind() takes a checkpoint (ckpt.h) of the rings and of
// DFlash-2's instead, the longest whose tokens and images the request shares; the global layers' rows below it are the state's
// own. Checkpoints, in pinned host RAM (G9_CKPT_HOST_MB; G9_GL_CKPT_VRAM=n: n of them in VRAM, one card only; G9_GL_CKPT=0: none):
//   - at the end of every prompt of G9_GL_CKPT_MIN (512) tokens or more
//   - --sys-checkpoint: also where the system prompt and tools end (a new conversation with the same ones starts there)
//   - --edit-checkpoint: also 128 - 255 tokens before the prompt's end (an edited last message)
//   - --chat-resume MB: a conversation the state leaves goes to host RAM whole (ConvArchive, half of the budget a card), and a
//     request that goes on with it copies it back instead of reading it again
//
// Speculative decoding, lossless: every token is drawn from the target's own logits of the accepted prefix (greedy: the
// device argmax; sampled: the sampler on that row, its counter draw as a plain decode would make it) and a draft is kept
// only while it equals that token, so the reply is plain decoding's whatever the drafts. Drafts, in this order:
//   1. a long prompt lookup (LookupCtl::find_ix, 6+ tokens matched, up to G9_GL_LOOKUP_N = 15 drafts: with the pending token
//      the 16 columns k_gl_w4 takes in one read of the weights; past GlLookGate when DFlash-2 could draft instead): the
//      longest match among the state's own tokens and lookup_strip's copy of the prompt without line numbers, the copy's of
//      two equal ones (G9_LOOKUP_STRIP; Claude Code Read -> Write: the numbered lines' match breaks at every line's end).
//      Where neither has a match: the tables of what every slot has read and written before, in host RAM (NgramStack::offer_pools,
//      ngram_pool.h; G9_NGRAM_STACK=0: not). Their drafts then take the lookup's way: GlLookGate, the verify, its counts;
//   2. else DFlash-2 (--dflash-file, or an --mtp-file whose architecture is "dflash"): up to --dflash-n-max (15) drafts from
//      the target's own hidden states (taps of layers 2/14/26/38/50, ingested after every pass). GlDflCtl (dfl_ctl.h) picks
//      how many of them to verify, 3 / 5 / 7 / 11 / 15, by their confidences and the measured times, --dflash-n-max at most
//      (G9_GL_DFL_ADAPT=0: always all of them). The draft runs on the cards while the last pass's text goes out;
//   3. else one plain step.
// G9_GL_SPEC: 0 plain decoding only, 1 lookup only, 2 lookup + DFlash-2 (default). G9_LOOKUP=0: no lookup.
// While DFlash-2 can draft, a lookup goes first only past GlLookGate (G9_GL_LK_GATE=0: always, as before): a match of
// G9_GL_LK_MIN (8) tokens or more, not inside a back-off after weak lookups, and faster by its measured rate. DFlash-2 alone
// keeps 5 - 15 tokens a pass on code and tool calls, so a weak 6-token coincidence that verifies 15 drafts to keep 1 costs
// more than it gains (an edit task, 23 drafts then: lookup 42 of 1012 drafts kept over 44 passes, DFlash-2 660 of 660).
// Grammar (GenReq::grammar: glimmer_chat's tool_grammar / json_grammar, from the reply's first token): each token is drawn from the
// full logits of its row, and one the grammar refuses is drawn again among those it allows. The grammar advances only by tokens
// drawn, never by drafts, so nothing is rolled back and the reply is the same with and without drafts.
// Thinking budget (GenReq::think_room): at that many reasoning tokens a verify takes no more drafts, and the pending token, the
// closing sentence and the next message's header are read as one prefill, the same one whatever the drafts.
// Stops on <|eot|> (200008) and <|end_of_text|> (200001), never on <|eom|> (200007): the turn goes on after a message.

#include "glimmer.h"
#include "glimmer_chat.h"
#include "glimmer_vision.h"
#include "g9-share.h"
#include "../src/models/muse-glimmer/dflash2.h"
#include "dfl_ctl.h"
#include "ngram_pool.h"
#include "hash/hash.h"
#include "stb/stb_image.h"
#include <climits>
#include <list>
#include <unordered_map>

static bool glimmer_end(int32_t t) { return t == g9::glimmer::tok::kEot || t == g9::glimmer::tok::kEos; }

// lookup drafts a pass at most (G9_GL_LOOKUP_N)
static int gl_lookup_n() {
    static const int n = std::max(1, std::min(Glimmer::NMAX - 1, getenv("G9_GL_LOOKUP_N") ? atoi(getenv("G9_GL_LOOKUP_N")) : GLW4_NT - 1));
    return n;
}

// lookup vs DFlash-2, per cycle in which both have drafts. It only picks drafts: the reply is plain decoding's either way.
//   - a match shorter than min_len (G9_GL_LK_MIN, 8) leaves the cycle to DFlash-2
//   - a lookup pass that keeps fewer than min(poor, its drafts) tokens (G9_GL_LK_POOR, a quarter of G9_GL_LOOKUP_N) starts a back-off: the next 2, 4,
//     8 .. 64 offers go to DFlash-2 (doubling while the weak passes go on, reset by a good one); a reply starts afresh
//   - past those, LookupCtl's rate test: both are timed (tokens a ms, the pass's draft + verify) by match length, the faster
//     one goes, the other every 16th offer (kept for the process, as Qwen4's lookup vs MTP)
struct GlLookGate {
    bool on = true;
    int min_len = 8, poor = std::max(2, gl_lookup_n() / 4), cool = 0, streak = 0;
    long n_short = 0, n_cool = 0, n_rate = 0;
    LookupCtl ctl;   // arms [bucket][0 DFlash-2, 1 lookup]
    GlLookGate() {
        on = !getenv("G9_GL_LK_GATE") || atoi(getenv("G9_GL_LK_GATE")) != 0;
        if (const char * e = getenv("G9_GL_LK_MIN")) min_len = std::max(LookupCtl::MIN, atoi(e));
        if (const char * e = getenv("G9_GL_LK_POOR")) poor = std::max(1, atoi(e));
    }
    void begin() { cool = streak = 0; n_short = n_cool = n_rate = 0; }
    bool offer(int len) const { return on && len >= min_len; }   // an offer both arms are timed on
    // a lookup match of len tokens is on offer and DFlash-2 can draft: take the lookup?
    bool take(int len) {
        if (!on) return true;
        if (len < min_len) { ++n_short; return false; }
        if (cool > 0) { --cool; ++n_cool; return false; }
        if (!ctl.pick(LookupCtl::bucket(len))) { ++n_rate; return false; }
        return true;
    }
    // after the verify: lk the lookup's pass (nd drafts, a kept) or DFlash-2's on a lookup's offer of len; ms the pass
    void seen(int len, bool lk, int nd, int a, double ms) {
        if (!on || len < min_len) return;
        ctl.seen(LookupCtl::bucket(len), lk, a + 1, ms);
        if (!lk) return;
        if (a < std::min(poor, nd)) { streak = std::min(streak + 1, 6); cool = 1 << streak; }
        else streak = 0;
    }
};

// The most DFlash-2 drafts ctl could choose to verify of up to n, whatever their confidences: its choice when all are 1 (each count's
// lead over a lower one only grows with every confidence), also for pick_for_load, which starts from it. The draft's lm head needs no
// more rows (DFlash2Drafter::draft_queue), and with no more the choice is the same
static int gl_most_drafts(GlDflCtl & ctl, int n) {
    float one[dfl2::P];
    std::fill(one, one + dfl2::P, 1.0f);
    return ctl.pick(one, std::min(n, dfl2::P));
}

// Token-tree speculative verification knobs (G9_GL_TREE=1, opt-in default 0; G9_GL_HYBRID_TREE=1 injects lookup Branch B)
struct GlTreeCfg {
    bool on = false;
    bool hybrid = false;
    int fixed_w = 0;         // G9_GL_TREE_W (0: adaptive over {8, 12, 16}; else clamped 2..16)
    int top_k = 3;           // G9_GL_TREE_K (1..4)
    int lk_max = 6;          // G9_GL_HYBRID_LK_N (1..14)
    GlTreeCfg() {
        const char * e = getenv("G9_GL_TREE");
#ifdef G9_GFX900
        on = !e || atoi(e) != 0;
#else
        on = e && atoi(e) != 0;
#endif
        const char * hy = getenv("G9_GL_HYBRID_TREE");
        hybrid = on && (!hy || atoi(hy) != 0);
        if (const char * w = getenv("G9_GL_TREE_W"); w && *w) fixed_w = std::max(2, std::min(GlTreeSpec::MAX_NODES, atoi(w)));
        if (const char * k = getenv("G9_GL_TREE_K"); k && *k) top_k = std::max(1, std::min(dfl2::TreeCand::MAX_K, atoi(k)));
        if (const char * l = getenv("G9_GL_HYBRID_LK_N"); l && *l) lk_max = std::max(1, std::min(GlTreeSpec::MAX_NODES - 2, atoi(l)));
    }
};

// Build an expected-acceptance optimal sparse DFlash-2 (+ optional hybrid lookup) token tree from an already-finished lattice.
static dfl2::TreeBuildResult gl_build_draft_tree(const GlTreeCfg & cfg, const GlDflCtl & ctl, const DFlash2Drafter & dft,
        int32_t root_tok, int room, const int32_t * lk_toks, int lk_n, GlTreeSpec & best_tree) {
    const int cap_w = std::min(GlTreeSpec::MAX_NODES, room + 1);
    auto make_for = [&](int w, GlTreeSpec & t) {
        dfl2::TreeBuildOpts bo;
        bo.max_nodes = std::min(w, cap_w);
        bo.max_depth = std::min(room, dft.lattice_rows());
        bo.top_k = cfg.top_k;
        bo.cal = ctl.cal;
        if (cfg.hybrid && lk_toks && lk_n > 0) {
            bo.lk_toks = lk_toks;
            bo.lk_n = lk_n;
            bo.lk_max_nodes = cfg.lk_max;
        }
        return dfl2::build_lattice_tree(dft.lattice(), dft.lattice_rows(), root_tok, bo, t);
    };
    if (cfg.fixed_w > 0 || cap_w <= 8) return make_for(cfg.fixed_w > 0 ? cfg.fixed_w : cap_w, best_tree);
    static constexpr int CAND_W[3] = {8, 12, 16};
    static constexpr int CTL_IX[3] = {2, 3, 4};   // GlDflCtl::W = {3, 5, 7, 11, 15} -> verify widths {4, 6, 8, 12, 16}
    dfl2::TreeBuildResult best_res{};
    float best_rate = -1.0f;
    for (int i = 0; i < 3; ++i) {
        const int w = std::min(CAND_W[i], cap_w);
        if (i > 0 && w == std::min(CAND_W[i - 1], cap_w)) continue;
        GlTreeSpec cand;
        const dfl2::TreeBuildResult r = make_for(w, cand);
        const float ms = ctl.td + ctl.tv(CTL_IX[i]);
        const float exp_tok = 1.0f + r.expected_acc + (r.lk_added > 0 ? 0.35f : 0.0f);
        const float rate = ms > 0.0f ? exp_tok / ms : exp_tok;
        if (rate > best_rate) { best_rate = rate; best_tree = cand; best_res = r; }
    }
    return best_res;
}

// Compact a GlTreeSpec by pruning grammar-disallowed branches (preserving topological order).
static inline int gl_tree_filter_grammar(const Sampler & smp, GlTreeSpec & tree, g9_grammar_stats & gstats) {
    if (!tree.valid() || tree.n_nodes <= 1 || !smp.constrained()) return 0;
    bool keep[GlTreeSpec::MAX_NODES] = {};
    const g9_grammar_stats gs0 = gstats;
    const int trimmed = g9_grammar_filter_tree_mask(smp, tree.n_nodes, tree.tok, tree.parent, keep, &gstats);
    g9_met_record_grammar(gs0, gstats);
    if (trimmed <= 0) return 0;
    GlTreeSpec next;
    next.init_root(tree.tok[0]);
    int remap[GlTreeSpec::MAX_NODES];
    std::fill(remap, remap + GlTreeSpec::MAX_NODES, -1);
    remap[0] = 0;
    for (int i = 1; i < tree.n_nodes; ++i) {
        if (!keep[i]) continue;
        const int p = remap[tree.parent[i]];
        if (p < 0) continue;
        remap[i] = next.add_node(tree.tok[i], p);
    }
    tree = next;
    return trimmed;
}

// the target's half of DFlash-2: its embeddings and lm head, and the two cards' hooks under the tensor split
static DFlash2Target gl_dflash_target(Glimmer * g, const GGUFFile & f) {
    DFlash2Target tg;
    tg.embed = DFlash2Target::embed_from(f, f.at("token_embd.weight"));
    tg.lm_head = [g](const float * h, const void * hq8, int rows, float * lg, int64_t ld, hipStream_t st) { g->lm_head_raw(h, hq8, rows, lg, ld, st); };
    // DFlash-2 splits over two cards at most; with more ranks it runs on the home card through lm_head_raw.
    if (g->tsplit() && g->lm_split() && g->n_ranks() == 2) {
        tg.peer.dev0 = g->home_device();
        tg.peer.dev1 = g->peer_device();
        tg.peer.st1 = g->peer_stream();
        tg.peer.lm_split = true;
        tg.peer.v_loc0 = g->lm_local_vocab(0);
        tg.peer.v_loc1 = g->lm_local_vocab(1);
        tg.peer.v_off1 = g->lm_vocab_off(1);
        tg.peer.ts_sum = [g](int r, float * x, size_t n, hipStream_t s) { g->ts_sum_rank(r, x, n, s); };
        tg.peer.ts_next_slot = [g](int r) {
            GlTsSlot gs = g->ts_next_slot(r);
            return DflTsSlot{gs.mine, gs.other, gs.f_mine, gs.f_other, gs.err, gs.limit, gs.seq};
        };
        tg.peer.ts_exec = [g](const std::function<void()> & f0, const std::function<void()> & f1) { g->ts_exec(f0, f1); };
        tg.peer.lm_head_local = [g](int r, const float * h, const void * hq8, int rows, float * lg, int64_t ld, hipStream_t st) { g->lm_head_local(r, h, hq8, rows, lg, ld, st); };
        if (g->lm_w4_ok())
            tg.peer.lm_head_local_y = [g](int r, const uint32_t * ylg, int rows, float * lg, int64_t ld, hipStream_t st) { g->lm_head_local_y(r, ylg, rows, lg, ld, st); };
        tg.peer.tap_buffer_rank = [g](int r) { return g->tap_buffer_rank(r); };
    }
    return tg;
}
// a slot of GET /slots
static json gl_slot_json(const LiveSlot & ls, int id) {
    const bool proc = ls.processing.load(std::memory_order_acquire);
    const int pt = ls.n_prompt_tokens.load(std::memory_order_relaxed);
    const int pc = ls.n_prompt_cache.load(std::memory_order_relaxed);
    const int pp = ls.n_prompt_processed.load(std::memory_order_relaxed);
    const int nd = ls.n_decoded.load(std::memory_order_relaxed);
    const int mt = ls.max_tokens.load(std::memory_order_relaxed);
    const int rem = (proc && mt > 0) ? std::max(0, mt - nd) : -1;
    return json{
        {"id", id},
        {"id_task", proc ? ls.id_task.load(std::memory_order_relaxed) : 0},
        {"n_ctx", ls.n_ctx.load(std::memory_order_relaxed)},
        {"speculative", ls.speculative.load(std::memory_order_relaxed)},
        {"is_processing", proc},
        {"n_prompt_tokens", proc ? pt : 0},
        {"n_prompt_tokens_cache", pc},
        {"n_prompt_tokens_processed", proc ? pp : 0},
        {"params", {{"n_predict", mt}}},
        {"next_token", json::array({json{{"n_decoded", proc ? nd : 0}, {"n_remain", rem}}})},
    };
}
// --sys-checkpoint: the prompt's first message is the system prompt with the tools (glimmer_chat render): it ends where the second one starts
static int gl_sys_end(const std::vector<int32_t> & T, int given) {
    if (given > 0) return given;
    for (size_t i = 0, k = 0; i < T.size(); ++i) if (T[i] == g9::glimmer::tok::kStart && ++k == 2) return (int) i;
    return 0;
}
static void gl_check_images(const std::vector<int32_t> & T, const GenReq & r, int E) {
    for (auto & im : r.imgs) {   // image rows at sequential positions, inside the prompt, never its last token
        if (!im.seq || im.ny != 1 || !im.embd) throw std::runtime_error("internal: Glimmer takes sequential image rows only");
        if (im.at < 0 || im.at + im.nx >= (int) T.size()) throw std::runtime_error("internal: an image span outside the prompt");
        if ((int) im.embd->size() != im.nx * E) throw std::runtime_error("internal: image rows are not the decoder width");
        if (im.id.empty()) throw std::runtime_error("internal: an image span without its identity");
    }
}
// G9_GL_REUSE (1); 0: every prompt is read from its first token (tests/test_glimmer_slots.py: a reused prefix is read in other chunks, whose
// last bits differ, so replies are compared from the same start)
static bool gl_reuse() { static const bool on = !getenv("G9_GL_REUSE") || atoi(getenv("G9_GL_REUSE")) != 0; return on; }
// G9_GL_CKPT_FORK (default 1): when a request diverges from a shared prefix (e.g. shared system prompt + tools across chats),
// automatically save a 512-aligned fork checkpoint at the divergence boundary (when the store fits >= 2 checkpoints) so 3rd+
// requests sharing that prefix skip redundant prefill. 0: off.
static bool gl_ckpt_fork() { static const bool on = !getenv("G9_GL_CKPT_FORK") || atoi(getenv("G9_GL_CKPT_FORK")) != 0; return on; }

class GlimmerEngine : public GenEngine {
public:
    GlimmerEngine(const std::string & path, int n_ctx, const std::string & dflash, int dfl_n_max, KvQuantType kv_type = KvQuantType::F16) : n_ctx_(n_ctx) {
        tx = std::make_unique<Text>(path);
        f_.open(path);
        mc_ = load_config(f_);
        if (mc_.arch != Arch::GLIMMER) throw std::runtime_error("internal: GlimmerEngine on another architecture");
        GlimmerOptions o;
        o.n_ctx = n_ctx;
        o.kv_type = kv_type;
        if (const char * e = getenv("G9_PCHUNK")) o.prefill_chunk = std::max(Glimmer::NMAX + 1, atoi(e));
        m_ = std::make_unique<Glimmer>(f_, mc_.glim, o);
        dev_ = m_->home_device();
        G9_CK(hipSetDevice(dev_));
        repo_idx_ = g9_build_repo_index(*tx);
        if (repo_idx_) stack_.set_repo_index(repo_idx_.get());
        if (!dflash.empty()) {
            DFlash2Drafter::Opts op;
            op.n_max = std::max(1, std::min(dfl2::P, dfl_n_max));
            if (const char * e = getenv("G9_DFL_PMIN")) op.p_min = (float) atof(e);
            dft_ = std::make_unique<DFlash2Drafter>(dflash, m_->n_vocab(), gl_dflash_target(m_.get(), f_), m_->stream(), op);
            if (!getenv("G9_DFL_GEMM") || atoi(getenv("G9_DFL_GEMM")) != 0) dft_->set_gemm(m_->gemm_ptr());   // the target's GEMM, same stream
            dctx_.reset();
            if (dft_->tsplit()) m_->set_tap_both(true);
            m_->set_tap_layers(std::vector<int>(dft_->taps(), dft_->taps() + dfl2::NTAP));
            pearl_ctl_.init_from_env();
            if ((pearl_ctl_.on || pearl_ctl_.async_feed) && dft_->pearl_supported()) {
                dft_->pearl_init();
                pearl_ready_ = true;
            }
            if (dft_->tsplit())
                m_->set_on_tap_rank([this](int r, const float * rows, int n, int pos0) {
                    if (pearl_tap_n_ > 0) dft_->pre_ingest_rank(r, dctx_, rows, std::min(n, pearl_tap_n_), pos0);
                    else if (!defer_tap_) dft_->ingest_rank(r, dctx_, rows, n, pos0);
                });
            else
                m_->on_tap = [this](const float * rows, int n, int pos0) {
                    if (pearl_tap_n_ > 0) dft_->pre_ingest(dctx_, rows, std::min(n, pearl_tap_n_), pos0);
                    else if (!defer_tap_) dft_->ingest(dctx_, rows, n, pos0);
                };
            fprintf(stderr, "g9-server: Muse Glimmer: DFlash-2 drafter %s (%.2f GB on home card, up to %d drafts a cycle%s, taps %d/%d/%d/%d/%d%s%s%s)\n",
                    dflash.c_str(), dft_->weight_bytes() / 1e9, op.n_max, ctl_.on ? " (adaptive)" : "", dft_->taps()[0], dft_->taps()[1], dft_->taps()[2], dft_->taps()[3], dft_->taps()[4],
                    dft_->tsplit() ? ", tensor-split" : "",
                    tree_cfg_.on ? (tree_cfg_.hybrid ? ", token-tree+hybrid" : ", token-tree") : "",
                    pearl_ready_ ? (pearl_ctl_.on ? ", PEARL" : ", async-feed") : "");
        }
        init_ckpt();
        live_.n_ctx.store(n_ctx_, std::memory_order_relaxed);
        live_.speculative.store(dft_ != nullptr, std::memory_order_relaxed);
        live_.processing.store(false, std::memory_order_relaxed);
        live_.n_prompt_cache.store(0, std::memory_order_relaxed);
        warmup();
    }
    // G9_WARMUP (default 1): a dummy prompt of a chunk + 40 tokens, a verify pass and (DFlash-2) one draft, then reset
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Glimmer & m = *m_;
        const int n = std::min(m.pchunk() + 40, n_ctx_ - Glimmer::NMAX - 8);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        m.reset();
        if (dft_) dctx_.reset();
        m.prefill(w.data(), n);
        int32_t id = 0;
        m.argmax_rows(1, &id);
        if (dft_) { int32_t d[dfl2::P]; dft_->draft(dctx_, id, m.n_past(), d); }
        m.forward_n(w.data(), 8);
        m.argmax_rows(8, w.data());
        m.commit(0);
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        if (dft_) dctx_.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return mc_.glim.n_embd; }
    bool has_drafter() const { return dft_ != nullptr; }
    json slots_json(int id_offset = 0) const override {
        return json::array({gl_slot_json(live_, id_offset)});
    }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        const int E = mc_.glim.n_embd;
        gl_check_images(T, r, E);
        // the prompt without its line numbers (lookup drafts), outside the lock
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        static const int spec_mode = getenv("G9_GL_SPEC") ? atoi(getenv("G9_GL_SPEC")) : 2;
        LookupIndex alt;
        if (spec_mode >= 1 && lk_on) alt.extend(lookup_strip(*tx, T));

        const auto gone = [&] { return r.gone && r.gone->load(std::memory_order_relaxed); };
        std::lock_guard<std::mutex> lk(mu_);
        if (gone()) {   // the client left while the request waited: the state stays as it is for the next one
            GenOut o;
            o.n_prompt = (int) T.size();
            o.finish = "cancelled";
            fprintf(stderr, "g9-server: the client left before its request began (%d prompt tokens)\n", o.n_prompt);
            on_text(o.text, true);
            return o;
        }
        G9_CK(hipSetDevice(dev_));   // an HTTP thread
        Glimmer & m = *m_;
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        const auto t0 = clk::now();
        auto uncut = [&](size_t n) {   // a prefix that cuts an image span: back to its start (a span is reused whole)
            for (auto & im : r.imgs) if ((size_t) im.at < n && n < (size_t) (im.at + im.nx)) return (size_t) im.at;
            return n;
        };
        std::vector<ImgKey> req;
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        // prefix reuse: the shared prefix (image spans by identity), at most N - 1 (the last token is read again for its logits)
        const size_t old_cur = cur_.size();
        const bool old_ok = m.n_past() == (int) old_cur;
        size_t L = 0;
        while (L < old_cur && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min(L, img_agree(cur_imgs_, req, L));
        L = std::min(L, (size_t) N - 1);
        if (!r.imgs.empty()) L = uncut(L);
        if (!old_ok) L = 0;   // the state is not what cur_ says (an error before): start over
        if (!gl_reuse()) L = 0;
        const size_t L_orig = L;
        const bool diverged = gl_reuse() && old_ok && L_orig < old_cur;
        if (arch_[0] && L < cur_.size()) archive(L);   // the rows past L are about to be rewritten
        const bool resumed = arch_[0] && r.imgs.empty() && gl_reuse() && resume(T, L);
        if (!resumed && (L != cur_.size() || m.n_past() != (int) cur_.size())) {
            int f = m.n_past() == (int) cur_.size() ? m.rewind_floor((int) L) : 0;
            if (f < (int) L) {
                const size_t want = L;
                const int base = m.swa_base(), lowest = m.min_rewind();
                const size_t c = restore(T, L, req);
                if (c > 0)
                    fprintf(stderr, "g9-server: Muse Glimmer: the shared prefix is %zu tokens, the sliding-window layers hold positions from %d (rewind >= %d): "
                                    "back at the checkpoint of %zu tokens\n", want, base, lowest, c);
                else {
                    fprintf(stderr, "g9-server: Muse Glimmer: the shared prefix is %zu tokens, but the sliding-window layers hold positions from %d "
                                    "only (rewind >= %d) and no checkpoint is shorter: the prompt is read again from the start\n", want, base, lowest);
                    m.reset();
                }
                f = (int) c;
            } else if (f == 0) m.reset();
            else m.set_n_past(f);
            L = (size_t) f;
            cur_.assign(T.begin(), T.begin() + L);
            if (dft_) DFlash2Drafter::trim(dctx_, (int) L);
        }
        // the rows past L are about to be rewritten: no checkpoint past it can come back (whatever G9_CKPT_DROP_PAST says, as
        // restore() counts on it)
        if (ck_) ck_->drop_after(L);
        if (dft_ && dctx_.hi > (int) L) DFlash2Drafter::trim(dctx_, (int) L);
        // G9_GL_CKPT_FORK: automatic shared-prefix fork checkpoint at divergence boundary (512-aligned when re-prefilling,
        // or immediate snapshot at L when rewound live before SWA wrapped past L_orig)
        size_t fork_cut = 0;
        if (ck_ && gl_ckpt_fork() && !resumed && diverged && ck_->max_checkpoints() >= 2) {
            size_t fc = L_orig & ~(size_t) 511;
            if (!r.imgs.empty()) fc = uncut(fc);
            if (L >= (size_t) ck_min_ && L == L_orig) {
                const size_t want_cov = std::max((size_t) ck_min_, fc);
                const size_t have_ck = ck_->longest(cur_, [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
                if (have_ck < want_cov) {
                    m.set_tap_enabled(true);
                    put_bounds();
                    ck_->save(cur_, m.stream(), img_ident(req, L));
                    fprintf(stderr, "g9-server: Muse Glimmer: fork checkpoint saved at %zu tokens\n", L);
                }
            } else if (fc >= (size_t) ck_min_ && fc > L && fc < (size_t) (N - 1)) {
                fork_cut = fc;
            }
        }
        cur_imgs_.clear();
        for (auto & k : req) if ((size_t) k.at < L) cur_imgs_.push_back(k);
        ix_.sync(cur_);
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
        live_.id_task.store(g_live_seq_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        live_.n_prompt_tokens.store(N, std::memory_order_relaxed);
        live_.n_prompt_cache.store((int) L, std::memory_order_relaxed);
        live_.n_prompt_processed.store(0, std::memory_order_relaxed);
        live_.n_decoded.store(0, std::memory_order_relaxed);
        live_.max_tokens.store(max_new, std::memory_order_relaxed);
        live_.processing.store(true, std::memory_order_release);
        g_pf.begin(0, N - (int) L, (int) L);
        struct LiveGuard {
            LiveSlot & ls;
            const std::vector<int32_t> & cur;
            bool pf_open = true;
            ~LiveGuard() {
                if (pf_open) g_pf.end(0);
                ls.n_prompt_cache.store((int) cur.size(), std::memory_order_relaxed);
                ls.processing.store(false, std::memory_order_release);
            }
        } live_guard{live_, cur_, true};
        try {
            // T[a .. e) into the state, committed, in chunks; a chunk with image rows goes in as embedding rows.
            // Skip DFlash-2 tap copies & ingest for chunks that will leave the CAP-row ring before the prompt ends.
            struct TapGuard { Glimmer & m; bool & d; ~TapGuard() { m.set_tap_enabled(true); d = false; } } tap_guard{m, defer_tap_};
            struct PearlGuard {
                DFlash2Drafter * dft;
                int & tap_n;
                dfl2::PearlController & ctl;
                ~PearlGuard() {
                    tap_n = 0;
                    if (dft && dft->pearl_active()) { try { dft->pre_draft_discard(); } catch (...) {} }
                    ctl.discard();
                }
            } pearl_guard{dft_.get(), pearl_tap_n_, pearl_ctl_};
            std::vector<float> rows;
            auto feed = [&](int a, int e) {
                const int ch = m.pchunk();
                while (a < e) {
                    const int n = std::min(ch, e - a);
                    if (dft_) m.set_tap_enabled(a + n > e - dfl2::CAP);
                    bool img = false;
                    for (auto & im : r.imgs) if (im.at < a + n && a < im.at + im.nx) img = true;
                    if (img) {
                        rows.resize((size_t) n * E);
                        for (int t = a; t < a + n; ++t) {
                            float * dst = rows.data() + (size_t) (t - a) * E;
                            const ImgSpan * sp = nullptr;
                            for (auto & im : r.imgs) if (im.at <= t && t < im.at + im.nx) sp = &im;
                            if (sp) memcpy(dst, sp->embd->data() + (size_t) (t - sp->at) * E, (size_t) E * 4);
                            else if (T[t] >= 0) m.embed_host(&T[t], 1, dst);
                            else throw std::runtime_error("internal: a negative token id outside an image span");
                        }
                        m.prefill_embd(rows.data(), n);
                    } else m.prefill(&T[a], n);
                    const int prev_sz = (int) cur_.size();
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    if (m.kv_paged() && r.imgs.empty()) m.paged_commit_tokens(0, cur_.data() + prev_sz, prev_sz, n);
                    a += n;
                    live_.n_prompt_processed.store(std::max(0, a - (int) L), std::memory_order_relaxed);
                    g_pf.mark(0, a);
                    if (a < e && gone()) throw ReadGone();
                }
            };
            if (ck_ && N - 1 >= ck_min_ && (int) L < N - 1) {   // the last token on its own, behind the checkpoint
                const int sys_cut = sys_checkpoint ? gl_sys_end(T, r.sys_end) : 0;
                const int sc = sys_cut >= ck_min_ ? sys_cut : 0;
                int fc = (int) fork_cut;
                if (fc > 0 && ((sc > 0 && std::abs(fc - sc) < 512) || (N - 1 - fc) < 128)) fc = 0;
                ck_->prefill(T, (int) L, m.stream(), feed, [&] { m.set_tap_enabled(true); put_bounds(); },
                             [&](size_t n) { return img_ident(req, n); }, sc, edit_checkpoint, fc);
                if (fc > (int) L && fc < N - 1)
                    fprintf(stderr, "g9-server: Muse Glimmer: fork checkpoint saved at %d tokens (diverged at %zu)\n", fc, L_orig);
                feed(N - 1, N);
            } else feed((int) L, N);
            m.set_tap_enabled(true);
            live_guard.pf_open = false;
            g_pf.end(0);
            cur_imgs_ = req;
            ix_.extend(cur_);
            const bool learn = spec_mode >= 1 && lk_on;   // the n-gram tables: the prompt here, then each pass's tokens
            if (learn) stack_.begin_reply(cur_, alt.tok);

            const int V = m.n_vocab();
            Sampler smp(r.sp, V);
            const bool lp = r.logprobs >= 0;
            bool gr = r.grammar && smp.set_tool_grammar(*tx, *r.grammar);
            const int tkK = !lp && !gr ? smp.topk_needed() : 0;   // 1: greedy, 2..64: GPU top-k, 0: full logits
            const bool greedy = tkK == 1;
            const int spec = lp ? 0 : spec_mode;
            // whether this reply drafts with DFlash-2; if not, its tokens' taps are not ingested: the drafter's context ends where
            // the prompt did (dctx_.hi) and the next request's prompt starts a new one there (DFlash2Drafter::ingest: a gap)
            const bool use_dfl = spec >= 2 && dft_;
            std::vector<float> lg(tkK > 0 ? 0 : V);
            std::vector<int32_t> ki(tkK > 1 ? (size_t) Glimmer::NMAX * tkK : 0);
            std::vector<float> kv(tkK > 1 ? (size_t) Glimmer::NMAX * tkK : 0);
            std::vector<int32_t> in(Glimmer::NMAX), ids(Glimmer::NMAX);
            int32_t d[Glimmer::NMAX], lkd[Glimmer::NMAX];
            float conf[dfl2::P] = {};
            const int lk_n = gl_lookup_n();
            namespace gl = g9::glimmer;
            gl::ThinkBudget tb;   // counts by the tokens drawn, so ahead of take() inside a pass
            if (r.think_room && !lp && !r.gl_wrap.empty()) tb = gl::ThinkBudget(gl::think_budget(max_new, r.think_max), r.gl_recipient);
            std::string said;     // the tokens drawn so far as text (a grammar's reply only)
            // a stop token; with a grammar also the vocabulary's other ones, which it allows where the reply may end
            auto ends = [&](int32_t y) { return glimmer_end(y) || (r.grammar && tx->is_eog(y)); };
            // the reply goes on with y: the sampler, the grammar and the budget know it
            auto note = [&](int32_t y) {
                smp.accept(y);
                const std::string pc = tx->piece(y, true);
                if (gr) said += pc;
                tb.feed(y, pc);
            };
            // the last pass's first n rows, as far as the card reads them for all at once
            auto rows_in = [&](int n) {
                if (greedy) m.argmax_rows(n, ids.data());
                else if (tkK > 1) m.topk_rows(m.logits_n(0), n, tkK, ki.data(), kv.data());
            };
            // the token row i of the last pass (rows_in) gives, noted: full logits when tkK == 0
            auto draw = [&](int i) {
                int32_t y;
                if (greedy) y = ids[i];
                else if (tkK > 1) y = smp.sample_topk(&ki[(size_t) i * tkK], &kv[(size_t) i * tkK], tkK);
                else {
                    m.row_to_host(m.logits_n(i), lg.data());
                    y = smp.sample(lg.data());
                    if (gr && !smp.allowed(y)) {
                        if (gl::grammar_release(said, tx->piece(y, true))) {
                            gr = false;
                            fprintf(stderr, "g9-server: Muse Glimmer: a parameter value holds the format's own markup: grammar off for this reply\n");
                        } else {
                            y = smp.sample_allowed(lg.data(), y);
                        }
                    }
                    if (lp && !ends(y)) out.lps.push_back(token_logprob(lg.data(), V, y, r.logprobs));
                }
                note(y);
                return y;
            };
            rows_in(1);
            int32_t pend = draw(0);
            const auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            // one token into the reply: false when it ends here (a stop token or string, max_tokens)
            auto take = [&](int32_t y) {
                if (ends(y)) { out.finish = "stop"; return false; }
                out.text += tx->piece(y, true);   // <|start|>, <|message|>, <|eom|> are the parser's delimiters
                ++out.n_gen;
                live_.n_decoded.store(out.n_gen, std::memory_order_relaxed);
                for (auto & s : r.stop) {
                    if (s.empty()) continue;
                    const size_t from = out.text.size() > s.size() + 64 ? out.text.size() - s.size() - 64 : 0;
                    const size_t p = out.text.find(s, from);
                    if (p != std::string::npos) { out.text.resize(p); out.stop_word = s; out.finish = "stop"; return false; }
                }
                return out.n_gen < max_new;
            };
            // the text so far to the client, once a pass (each call parses the reply again); what may begin a stop string waits
            auto flush = [&] {
                const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                return on_text(out.text.substr(0, safe), false);
            };
            long n_lk = 0, n_dfl = 0, n_plain = 0, acc_lk = 0, acc_dfl = 0, dr_lk = 0, dr_dfl = 0;
            long n_pool = 0, acc_pool = 0, dr_pool = 0;   // of the lookup's: the n-gram tables'
            long n_tree = 0, tree_nodes_sum = 0, tree_acc_sum = 0, tree_branch_hits = 0, tree_hyb_inj = 0;
            g9_grammar_stats gstats;
            double dfl_ms = 0;
            bool warned = false;
            auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            // a cycle's drafts after pend, which is not in the state yet (it is the next pass's first column)
            struct Cycle {
                int room = 0, nd = 0, src = 0, ask = 0;   // src: 1 lookup, 2 DFlash-2, 3 grammar jump; ask: drafts asked of DFlash-2
                int lk_len = 0, lk_c = 0;        // the lookup's match on offer (0: none); its drafts (in lkd) when DFlash-2 goes first
                bool pool = false;               // ... is the n-gram tables'
                bool from_grammar = false;       // forced-span grammar jump skipped DFlash-2/lookup
                bool dfl_ok = false, queued = false, pearl_hit = false;   // DFlash-2 can draft; its draft is on the stream (or PEARL hit)
                clk::time_point t0, tq;          // the cycle's start, the draft's
            } cy;
            GlDraftLen dlen;
            GlDraftWorth dworth;
            const bool use_dlen = ctl_.on && GlDraftLen::enabled();
            const bool use_dworth = ctl_.on && GlDraftWorth::enabled();
            const bool use_pearl = use_dfl && pearl_ready_ && (pearl_ctl_.on || pearl_ctl_.async_feed);
            pearl_ctl_.reset_reply();
            // the lookup's drafts (in d), else DFlash-2's queued: the cards draft while the host sends the last pass's text
            auto plan = [&] {
                cy = Cycle();
                cy.t0 = clk::now();
                cy.room = std::min({Glimmer::NMAX - 1, max_new - out.n_gen, n_ctx_ - m.n_past() - 2});
                cy.dfl_ok = use_dfl && cy.room > 0 && dctx_.hi == m.n_past();
                const bool have_pearl_hit = use_pearl && pearl_ctl_.state == dfl2::PearlController::State::HitReady && dft_->has_pre_draft();
                // Wave 26 Track F: deterministic grammar forced-span jump (>= 2 tokens) goes straight to verify_n without burning a DFlash-2 pass!
                if (spec >= 1 && cy.room >= 2 && gr && g9_grammar_spec_enabled() && smp.constrained()) {
                    const g9_grammar_stats gs0 = gstats;
                    const int gj = g9_grammar_try_jump(smp, d, cy.room, 2, &gstats);
                    g9_met_record_grammar(gs0, gstats);
                    if (gj >= 2) {
                        if (have_pearl_hit) { dft_->pre_draft_discard(); pearl_ctl_.discard(); }
                        cy.nd = gj; cy.src = 3; cy.from_grammar = true;
                        return;
                    }
                }
                if (spec >= 1 && cy.room > 0 && lk_on) {
                    const int nh = (int) cur_.size() + 1, nmax = std::min(cy.room, lk_n);
                    auto h = [&](int i) { return i < nh - 1 ? cur_[i] : pend; };
                    int c = 0, at = -1;
                    int len = LookupCtl::find_ix(ix_, true, h, nh, d, nmax, c, at);
                    if (!alt.tok.empty()) {   // the lines without their numbers: a match as long goes on past the line's end
                        int32_t d2[Glimmer::NMAX];
                        int c2 = 0;
                        const int l2 = LookupCtl::find_ix(alt, false, h, nh, d2, nmax, c2, at);
                        if (l2 > 0 && l2 >= len) { len = l2; c = c2; std::copy(d2, d2 + c2, d); }
                    }
                    if (len <= 0) {
                        len = stack_.offer_pools(h, nh, d, nmax, c);
                        cy.pool = len > 0;
                    }
                    if (len > 0 && c > 0) {
                        cy.lk_len = len;
                        if (!cy.dfl_ok || (!have_pearl_hit && gate_.take(len))) { cy.nd = c; cy.src = 1; }
                        else { cy.lk_c = c; std::copy(d, d + c, lkd); }   // DFlash-2 goes first; these if it drafts nothing
                    }
                }
                if (cy.nd > 0 || !use_dfl || cy.room <= 0) {
                    if (have_pearl_hit) { dft_->pre_draft_discard(); pearl_ctl_.discard(); }
                    return;
                }
                if (cy.dfl_ok) {
                    if (have_pearl_hit) {
                        // PEARL hit: pre-draft for (pend, m.n_past()) is ALREADY running/finished on pearl_st_ (~0 ms draft latency!).
                        cy.ask = pearl_ctl_.pred_ask;
                        cy.tq = clk::now();
                        cy.queued = true;
                        cy.pearl_hit = true;
                        pearl_ctl_.consume_hit();
                        return;
                    }
                    if (use_dworth && !dworth.draft()) return;
                    const int most = gl_most_drafts(ctl_, cy.room);
                    cy.ask = use_dlen ? std::min(most, dlen.next()) : most;
                    if (tree_cfg_.on && tree_cfg_.fixed_w > 1)
                        cy.ask = std::min({cy.room, dfl2::P, std::max(cy.ask, tree_cfg_.fixed_w - 1)});
                    cy.tq = clk::now();
                    dft_->draft_queue(dctx_, pend, m.n_past(), cy.ask);
                    cy.queued = true;
                } else {
                    if (have_pearl_hit) { dft_->pre_draft_discard(); pearl_ctl_.discard(); }
                    if (!warned) {
                        warned = true;
                        fprintf(stderr, "g9-server: Muse Glimmer: the drafter holds positions to %d, the state %d: no DFlash-2 drafts this reply\n", dctx_.hi, m.n_past());
                    }
                }
            };
            bool live = take(pend);
            // the reasoning reached its budget at pend: pend, the closing sentence and the next header go into the state together
            // (their taps to DFlash-2, as a prompt's), and the next token is drawn behind them. No room for that: the reply goes on
            auto close_think = [&] {
                if (dft_ && dft_->pearl_active()) { dft_->pre_draft_discard(); pearl_ctl_.discard(); }
                const int k = (int) r.gl_wrap.size(), left = max_new - out.n_gen - k;
                tb.clear();
                if (left < 1) return;
                fprintf(stderr, "g9-server: Muse Glimmer: thinking closed at %d tokens, %d left for the answer\n", tb.tokens(), left);
                std::vector<int32_t> v(1, pend);
                v.insert(v.end(), r.gl_wrap.begin(), r.gl_wrap.end());
                defer_tap_ = !use_dfl;
                m.prefill(v.data(), (int) v.size());
                cur_.insert(cur_.end(), v.begin(), v.end());
                ix_.extend(cur_);
                if (learn) stack_.observe_tokens(v);
                if (dft_ && dctx_.hi > m.n_past()) DFlash2Drafter::trim(dctx_, m.n_past());
                for (int32_t t : r.gl_wrap) { note(t); if (!(live = take(t))) return; }
                rows_in(1);
                live = take(pend = draw(0));
            };
            gate_.begin();
            ctl_.begin();
            while (live) {
                if (gone()) { out.finish = "cancelled"; break; }   // before the next draft is queued
                if (tb.due()) { close_think(); if (!live) break; }
                plan();
                const bool sent = flush();
                int nd = cy.nd, src = cy.src;
                double t_draft = 0;
                GlTreeSpec tree;
                dfl2::TreeBuildResult tres{};
                bool use_tree = false;
                if (cy.queued) {   // also when the client has left: nothing of this reply stays on the stream
                    nd = cy.pearl_hit ? dft_->pre_draft_finish(d, conf) : dft_->draft_finish(d, conf);
                    t_draft = ms(cy.tq, clk::now());
                    if (tree_cfg_.on) {
                        tres = gl_build_draft_tree(tree_cfg_, ctl_, *dft_, pend, cy.room, cy.lk_c > 0 ? lkd : nullptr, cy.lk_c, tree);
                        if (tree.n_nodes > 1 && !tree.is_linear()) {
                            use_tree = true;
                            nd = tree.n_nodes - 1;
                        } else if (tree.n_nodes > 1) {
                            nd = tree.n_nodes - 1;
                            for (int k = 0; k < nd; ++k) d[k] = tree.tok[1 + k];
                        } else {
                            nd = 0;
                        }
                    } else {
                        nd = ctl_.pick(conf, std::min(nd, cy.room));
                    }
                    src = 2;
                }
                if (!sent) { out.finish = "cancelled"; break; }
                // Wave 26 Track F: filter DFlash-2 / lookup / tree drafts through the active grammar stepper before verify.
                if (!cy.from_grammar && gr && g9_grammar_spec_enabled() && smp.constrained()) {
                    if (use_tree) {
                        gl_tree_filter_grammar(smp, tree, gstats);
                        if (tree.n_nodes <= 1) {
                            use_tree = false;
                            nd = 0;
                        } else if (tree.is_linear()) {
                            use_tree = false;
                            nd = tree.n_nodes - 1;
                            for (int k = 0; k < nd; ++k) d[k] = tree.tok[1 + k];
                        } else {
                            nd = tree.n_nodes - 1;
                        }
                    }
                    if (!use_tree) {
                        if (nd == 0 && cy.lk_c > 0) { nd = cy.lk_c; src = 1; std::copy(lkd, lkd + nd, d); }
                        bool from_g = false;
                        const g9_grammar_stats gs0 = gstats;
                        nd = g9_grammar_augment_drafts(smp, d, nd, cy.room, &gstats, &from_g);
                        g9_met_record_grammar(gs0, gstats);
                        if (from_g) src = 3;
                    }
                }
                if (!use_tree) {
                    if (nd == 0 && cy.lk_c > 0 && !cy.from_grammar && !(gr && g9_grammar_spec_enabled() && smp.constrained())) { nd = cy.lk_c; src = 1; std::copy(lkd, lkd + nd, d); }
                    for (int k = 0; k < nd; ++k) if (d[k] < 0) { nd = k; break; }   // never an image row's placeholder
                    if (nd == 0) src = 0;
                    in[0] = pend;
                    for (int k = 0; k < nd; ++k) in[1 + k] = d[k];
                }
                // Wave 24 Track E: arm PEARL tail-overlap tap ingestion + speculative next-block pre-drafting before verify.
                bool pearl_armed = false;
                bool pearl_do_predraft = false;
                int pearl_pos0 = m.n_past();
                int pearl_pred_pos = 0;
                int pearl_pred_ask = 0;
                int32_t pearl_pred_next = -1;
                DFlash2Ctx::Bounds pearl_orig_bounds{};
                if (use_pearl && dctx_.hi == m.n_past() && (use_tree || nd > 0)) {
                    dft_->alloc_ctx(dctx_);
                    pearl_orig_bounds = dctx_.bounds();
                    float pred_prob = 0.0f;
                    int pred_depth = 0;
                    if (src == 2) {
                        pred_depth = dfl2::predict_pearl_continuation(dft_->lattice(), dft_->lattice_rows(),
                            use_tree ? &tree : nullptr, nd, d, ctl_.cal, pearl_pred_next, pred_prob);
                    } else {
                        pred_depth = nd;
                    }
                    // For full-length linear chains (nd == lattice_rows), check 1-token prompt lookup continuation.
                    if (pearl_pred_next < 0 && !use_tree && nd > 0 && lk_on) {
                        const int cur_sz = (int) cur_.size();
                        const int nh_p = cur_sz + 1 + nd;
                        auto hp = [&](int i) {
                            if (i < cur_sz) return cur_[i];
                            if (i == cur_sz) return pend;
                            return d[i - cur_sz - 1];
                        };
                        int32_t nxt1[2] = {};
                        int c1 = 0, at1 = -1;
                        if (LookupCtl::find_ix(ix_, true, hp, nh_p, nxt1, 1, c1, at1) > 0 && c1 >= 1 && nxt1[0] >= 0) {
                            pearl_pred_next = nxt1[0];
                            pred_prob = 0.85f;
                        }
                    }
                    const int max_tap_n = use_tree ? tree.n_nodes : (1 + nd);
                    pred_depth = std::max(0, std::min(pred_depth, max_tap_n - 1));
                    pearl_pred_pos = pearl_pos0 + 1 + pred_depth;
                    const int next_room = std::min({Glimmer::NMAX - 1, max_new - out.n_gen - (1 + pred_depth), n_ctx_ - pearl_pred_pos - 2});
                    const bool has_pred = pearl_pred_next >= 0 && !ends(pearl_pred_next) && next_room > 0;
                    pearl_do_predraft = pearl_ctl_.should_pre_draft(has_pred, pred_prob);
                    if (pearl_do_predraft) {
                        const int most_next = gl_most_drafts(ctl_, next_room);
                        pearl_pred_ask = use_dlen ? std::min(most_next, dlen.next()) : most_next;
                        if (tree_cfg_.on && tree_cfg_.fixed_w > 1)
                            pearl_pred_ask = std::min({next_room, dfl2::P, std::max(pearl_pred_ask, tree_cfg_.fixed_w - 1)});
                    }
                    pearl_tap_n_ = 1 + pred_depth;
                    pearl_ctl_.begin_cycle(pearl_pos0, pred_depth, pearl_pred_next, pearl_do_predraft, pearl_pred_ask);
                    pearl_armed = true;
                }
                const auto tv = clk::now();
                int32_t next;
                int a = 0;
                bool path_contiguous = true;
                if (use_tree) {
                    defer_tap_ = true;
                    m.verify_tree(tree, m.n_past());
                    pearl_tap_n_ = 0;
                    if (pearl_armed) {
                        if (!dft_->pearl_ingest_ready()) { pearl_ctl_.discard(); pearl_armed = false; pearl_do_predraft = false; }
                        else if (pearl_do_predraft) dft_->pre_draft_start(dctx_, pearl_pred_next, pearl_pred_pos, pearl_pred_ask);
                    }
                    rows_in(tree.n_nodes);
                    int acc_nodes[GlTreeSpec::MAX_NODES];
                    a = gl_tree_verify(tree, draw, [&](int32_t y) { return ends(y) || tb.due(); }, acc_nodes, in.data(), next);
                    for (int j = 1; j <= a; ++j) if (acc_nodes[j] != j) { path_contiguous = false; break; }
                    if (pearl_armed) dft_->pre_ingest_wait_on(m.stream(), m.peer_stream());
                    m.commit_tree(tree, acc_nodes, 1 + a, m.n_past());
                    ++n_tree; tree_nodes_sum += tree.n_nodes; tree_acc_sum += a;
                    g_met.tree_verify_cycles.fetch_add(1, std::memory_order_relaxed);
                    if (tres.lk_added > 0) ++tree_hyb_inj;
                    if (!path_contiguous) {
                        ++tree_branch_hits;
                        g_met.tree_alt_recoveries.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    if (nd == 0) {
                        defer_tap_ = !use_dfl;
                        m.decode(pend);
                    } else {
                        defer_tap_ = true;   // ingest only the 1 + a accepted rows after verify (or overlapped via PEARL)
                        m.forward_n(in.data(), 1 + nd);
                    }
                    pearl_tap_n_ = 0;
                    if (pearl_armed) {
                        if (!dft_->pearl_ingest_ready()) { pearl_ctl_.discard(); pearl_armed = false; pearl_do_predraft = false; }
                        else if (pearl_do_predraft) dft_->pre_draft_start(dctx_, pearl_pred_next, pearl_pred_pos, pearl_pred_ask);
                    }
                    // verify: drafts 0 .. a - 1 equal the tokens drawn from the rows before them. A stop token is never one of them: it
                    // is `next`, which ends the reply outside the state, as in a plain decode; so is the token that reaches the budget
                    rows_in(1 + nd);
                    a = gl::verify_drafts(in.data() + 1, nd, draw, [&](int32_t y) { return ends(y) || tb.due(); }, next);
                    if (nd > 0) {
                        if (pearl_armed) dft_->pre_ingest_wait_on(m.stream(), m.peer_stream());
                        m.commit(1 + a);
                    }
                }
                if (pearl_armed) {
                    const bool can_use_next = !ends(next) && !tb.due() && (out.n_gen + a + 1 < max_new);
                    const auto pout = pearl_ctl_.resolve_verify(path_contiguous, a, next, can_use_next, (double) ctl_.td);
                    if (pout == dfl2::PearlController::Outcome::Hit) {
                        // PEARL HIT: dctx_ already holds [pearl_pos0 .. pearl_pos0 + a] and pre-draft is live on pearl_st_!
                    } else if (pout == dfl2::PearlController::Outcome::IngestHitOnly) {
                        if (dft_->has_pre_draft()) dft_->pre_draft_discard();
                        else dft_->pre_ingest_finish();
                        const int target_hi = pearl_pos0 + 1 + a;
                        dctx_.hi = target_hi;
                        dctx_.lo = std::max(pearl_orig_bounds.lo, target_hi - dfl2::CAP);
                        if (dft_->tsplit()) {
                            dctx_.hi1 = target_hi;
                            dctx_.lo1 = std::max(pearl_orig_bounds.lo1, target_hi - dfl2::CAP);
                        }
                    } else {
                        dft_->pre_draft_discard();
                        dctx_.set_bounds(pearl_orig_bounds);
                        if (use_dfl) dft_->ingest(dctx_, m.tap_buffer(), 1 + a, m.tap_pos0());
                    }
                } else if (use_dfl && (use_tree || nd > 0)) {
                    dft_->ingest(dctx_, m.tap_buffer(), 1 + a, m.tap_pos0());
                }
                const auto te = clk::now();
                const int prev_cur = (int) cur_.size();
                cur_.insert(cur_.end(), in.begin(), in.begin() + 1 + a);
                if (m.kv_paged() && r.imgs.empty()) m.paged_commit_tokens(0, in.data(), prev_cur, 1 + a);
                ix_.extend(cur_);
                if (learn) stack_.observe_tokens(in.data(), 1 + a);
                if (dft_ && dctx_.hi > m.n_past()) DFlash2Drafter::trim(dctx_, m.n_past());
                ++out.cycles; out.accepted += a;
                if (src == 1) { ++n_lk; dr_lk += nd; acc_lk += a; } else if (src == 2) { ++n_dfl; dr_dfl += nd; acc_dfl += a; } else ++n_plain;
                if (src == 1 && cy.pool) { ++n_pool; dr_pool += nd; acc_pool += a; }
                dfl_ms += t_draft;
                const double t_ver = ms(tv, te);
                if (src == 2) {
                    ctl_.observe(cy.pearl_hit ? 0.0f : (float) t_draft, (float) t_ver, nd, a, conf);
                    if (use_dlen) dlen.seen(cy.ask, a);
                    if (use_dworth) dworth.observe_draft(a, t_draft, t_ver, ctl_.tv(0) * 0.85, true);
                } else if (src == 0 && use_dworth) {
                    dworth.observe_plain(t_ver);
                }
                if (use_pearl && (use_tree || nd > 0)) {
                    const int max_d = use_tree ? tree.max_depth() : nd;
                    pearl_ctl_.observe_verify(max_d, a, max_d > 0 && a >= max_d);
                }
                if (cy.dfl_ok && cy.lk_len > 0 && (src == 1 || src == 2)) gate_.seen(cy.lk_len, src == 1, nd, a, ms(cy.t0, clk::now()));
                for (int j = 0; j < a && live; ++j) live = take(in[1 + j]);
                if (live) live = take(pend = next);
            }
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
            if (n_lk + n_dfl > 0)
                fprintf(stderr, "g9-server: Muse Glimmer drafts: lookup %ld cycles %ld/%ld kept, DFlash-2 %ld cycles %ld/%ld kept (%.2f ms a draft), "
                                "plain %ld; %.2f tokens a pass; lookups left to DFlash-2: %ld short, %ld backing off, %ld by rate\n",
                        n_lk, acc_lk, dr_lk, n_dfl, acc_dfl, dr_dfl, n_dfl ? dfl_ms / n_dfl : 0.0, n_plain,
                        out.cycles ? (double) (out.cycles + out.accepted) / out.cycles : 0.0, gate_.n_short, gate_.n_cool, gate_.n_rate);
            if (n_pool > 0)
                fprintf(stderr, "g9-server: Muse Glimmer drafts: %ld of the lookup's cycles from the n-gram tables, %ld/%ld kept\n", n_pool, acc_pool, dr_pool);
            if (n_tree > 0)
                fprintf(stderr, "g9-server: Muse Glimmer token-tree: %ld cycles, avg %.1f nodes, avg %.2f accepted drafts, %ld off-spine branch hits, %ld hybrid lookup injections\n",
                        n_tree, (double) tree_nodes_sum / n_tree, (double) tree_acc_sum / n_tree, tree_branch_hits, tree_hyb_inj);
            if (pearl_ctl_.pearl_attempts > 0 || pearl_ctl_.pearl_ingest_hits > 0)
                fprintf(stderr, "g9-server: Muse Glimmer PEARL: %ld attempts, %ld hits (%.1f%% hit rate), %ld ingest hits, saved %.1f ms (skipped: %ld cool, %ld low-acc)\n",
                        pearl_ctl_.pearl_attempts, pearl_ctl_.pearl_hits, 100.0 * pearl_ctl_.hit_rate(),
                        pearl_ctl_.pearl_ingest_hits, pearl_ctl_.saved_ms,
                        pearl_ctl_.pearl_skipped_cool, pearl_ctl_.pearl_skipped_low_acc);
            if (n_dfl > 0 && ctl_.on)
                fprintf(stderr, "g9-server: Muse Glimmer DFlash-2 passes by drafts verified: 3: %ld, 5: %ld, 7: %ld, 11: %ld, 15: %ld; verify %.1f / %.1f / %.1f / %.1f / %.1f ms, "
                                "draft %.1f ms, confidence x %.2f\n", ctl_.picked[0], ctl_.picked[1], ctl_.picked[2], ctl_.picked[3], ctl_.picked[4],
                        ctl_.tv(0), ctl_.tv(1), ctl_.tv(2), ctl_.tv(3), ctl_.tv(4), ctl_.td, ctl_.cal);
            gstats.log("g9-server: Muse Glimmer");
        } catch (const ReadGone &) {   // the client left while its prompt was read: what was read is kept
            if (m.n_past() != (int) cur_.size()) { reset_state(); }
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
            fprintf(stderr, "g9-server: the client left while its prompt was read: the %zu tokens read so far are kept\n", cur_.size());
        } catch (...) {
            reset_state();   // the state is unknown after an error: the next request starts over
            throw;
        }
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused, out.t_prompt,
                out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        if (!r.imgs.empty())
            fprintf(stderr, "g9-server: images %zu, rows %d: encoder cache hits %d, decoder prefix reused %d of %d image rows (%d of %d tokens)\n",
                    r.imgs.size(), out.img_rows, out.enc_hits, out.img_rows_reused, out.img_rows, out.n_reused, out.n_prompt);
        on_text(out.text, true);
        return out;
    }

private:
    void reset_state() {
        pearl_tap_n_ = 0;
        if (dft_ && dft_->pearl_active()) { try { dft_->pre_draft_discard(); } catch (...) {} }
        pearl_ctl_.discard();
        try { m_->reset(); } catch (...) {}
        cur_.clear(); cur_imgs_.clear(); ix_.clear();
        if (dft_) dctx_.reset();
        if (ck_) ck_->clear();   // the global layers' rows may be anything
    }

    // ---- checkpoints: rank 0's rings, DFlash-2's ring, its bounds (a small buffer, so they travel with the bytes); then rank 1's
    void init_ckpt() {
        if (getenv("G9_GL_CKPT") && atoi(getenv("G9_GL_CKPT")) == 0) return;
        if (const char * e = getenv("G9_GL_CKPT_MIN")) ck_min_ = std::max(1, atoi(e));
        part_[0] = m_->state_regions(0);
        part_[1] = m_->state_regions(1);
        if (dft_) {
            dft_->alloc_ctx(dctx_);
            part_[0].push_back({dctx_.ring.p, dctx_.ring.n});
            if (dft_->tsplit()) part_[1].push_back({dctx_.ring1.p, dctx_.ring1.n, m_->peer_stream()});
        }
        G9_CK(hipSetDevice(dev_));
        bounds_.alloc(sizeof(DFlash2Ctx::Bounds));
        part_[0].push_back({bounds_.p, sizeof(DFlash2Ctx::Bounds)});
        std::vector<StateRegion> all = part_[0];
        all.insert(all.end(), part_[1].begin(), part_[1].end());
        size_t b[2] = {0, 0};
        for (int k = 0; k < 2; ++k) for (auto & x : part_[k]) b[k] += x.bytes;
        ck_ = std::make_unique<CheckpointStore>(all, getenv("G9_GL_CKPT_VRAM") ? std::max(0, atoi(getenv("G9_GL_CKPT_VRAM"))) : 0, ckpt_host_bytes());
        fprintf(stderr, "g9-server: Muse Glimmer: %.0f MB a checkpoint%s%s%s\n", (b[0] + b[1]) / 1048576.0,
                sys_checkpoint ? ", one where the system prompt ends" : "", edit_checkpoint ? ", one before the last message's end" : "",
                (gl_ckpt_fork() && ck_->max_checkpoints() >= 2) ? ", automatic fork checkpoints" : "");
        if (chat_resume_mb > 0 && m_->kv_paged()) {
            fprintf(stderr, "g9-server: Muse Glimmer: --chat-resume skipped under G9_GL_KV_PAGED=1 (in-VRAM paged CoW active)\n");
        } else if (chat_resume_mb > 0) {
            const int ranks = part_[1].empty() ? 1 : 2;
            for (int k = 0; k < ranks; ++k) arch_[k] = std::make_unique<ConvArchive>((chat_resume_mb << 20) / ranks, b[k]);
            part_bytes_ = b[0];
            fprintf(stderr, "g9-server: Muse Glimmer: chat resume: up to %zu MB of host RAM\n", chat_resume_mb);
        }
    }
    hipStream_t part_stream(int k) const { return k ? m_->peer_stream() : m_->stream(); }
    void put_bounds() {   // before a copy of the state
        const DFlash2Ctx::Bounds b = dctx_.bounds();
        G9_CK(hipMemcpyWithStream(bounds_.p, &b, sizeof(b), hipMemcpyHostToDevice, m_->stream()));
    }
    void got_state(int n) {   // the regions hold the state at n tokens again
        DFlash2Ctx::Bounds b{};
        G9_CK(hipMemcpyWithStream(&b, bounds_.p, sizeof(b), hipMemcpyDeviceToHost, m_->stream()));
        m_->set_restored(n);
        if (dft_) dctx_.set_bounds(b);
    }
    // the longest checkpoint within T[0 .. L), its images the request's; its length (0: none, the state as it was)
    size_t restore(const std::vector<int32_t> & T, size_t L, const std::vector<ImgKey> & req) {
        if (!ck_ || L == 0) return 0;
        const size_t n = ck_->restore_longest(std::vector<int32_t>(T.begin(), T.begin() + L), m_->stream(),
                                              [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
        if (n > 0) got_state((int) n);
        return n;
    }

    // ---- chat resume (as Engine::archive): the conversation the state holds, past `keep` tokens about to be rewritten. Its
    // checkpoints there and the state itself, with the global layers' rows; each card's part in its own archive
    void archive(size_t keep) {
        Glimmer & m = *m_;
        const size_t lim = cur_.size(), least = keep + (size_t) std::max(1, chat_resume_min);
        if (m.n_past() != (int) lim || lim < least) return;
        std::vector<ConvArchive::Point> pts[2];
        size_t n = 0;
        ck_->each_prefix_of(cur_, least - 1, lim, [&](size_t k, const void * p, bool host) {
            pts[0].push_back({k, p, host});
            pts[1].push_back({k, (const uint8_t *) p + part_bytes_, host});
            n = std::max(n, k);
        });
        if (n < lim) { put_bounds(); for (auto & p : pts) p.push_back({lim, nullptr, false}); n = lim; }
        if (std::any_of(cur_.begin(), cur_.begin() + n, [](int32_t t) { return t < 0; })) return;   // image rows
        const auto ta = clk::now();
        bool ok = true;
        for (int k = 0; k < 2 && ok; ++k)
            if (arch_[k]) ok = arch_[k]->put(cur_, m.seq_regions(k, (int) n), pts[k], part_stream(k), part_[k]);
        fprintf(stderr, "g9-server: Muse Glimmer: chat resume: %s %zu tokens (%zu states) in %.1f ms; %zu kept, %.0f MB\n", ok ? "kept" : "could not keep", n,
                pts[0].size(), std::chrono::duration<double, std::milli>(clk::now() - ta).count(), arch_[0]->entries(),
                (arch_[0]->bytes_used() + (arch_[1] ? arch_[1]->bytes_used() : 0)) / 1048576.0);
    }
    // a kept conversation that covers more of T than the L tokens (or the checkpoint below them) this state can give; L: what it then holds
    bool resume(const std::vector<int32_t> & T, size_t & L) {
        Glimmer & m = *m_;
        const bool here = m.n_past() == (int) cur_.size() && (L == cur_.size() || m.rewind_floor((int) L) == (int) L);
        const size_t have = here ? L : ck_->longest(std::vector<int32_t>(T.begin(), T.begin() + L));
        ConvArchive::Ref ref[2];
        size_t n = arch_[0]->find(T, T.size() - 1, ref[0]);
        while (n > 0 && arch_[1]) {   // the longest both cards have
            const size_t n1 = arch_[1]->find(T, n, ref[1]);
            if (n1 == n) break;
            n = n1 > 0 ? arch_[0]->find(T, n1, ref[0]) : 0;
        }
        if (n <= have) return false;
        const auto ta = clk::now();
        for (int k = 0; k < 2; ++k)
            if (arch_[k]) arch_[k]->load(ref[k], m.seq_regions(k, (int) n), part_[k], part_stream(k));
        got_state((int) n);
        cur_.assign(T.begin(), T.begin() + n);
        cur_imgs_.clear();
        ck_->clear();   // taken over the rows just replaced
        ck_->save(cur_, m.stream());
        L = n;
        fprintf(stderr, "g9-server: Muse Glimmer: chat resume: %zu tokens restored from host RAM in %.1f ms\n", n,
                std::chrono::duration<double, std::milli>(clk::now() - ta).count());
        return true;
    }
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Glimmer> m_;
    std::unique_ptr<DFlash2Drafter> dft_;
    DFlash2Ctx dctx_;
    std::vector<int32_t> cur_;      // the tokens the state holds
    std::vector<ImgKey> cur_imgs_;  // its image spans by identity
    LookupIndex ix_;                // cur_, for lookup drafts
    std::shared_ptr<NgramPools> pools_ = std::make_shared<NgramPools>();   // every reply's text (host RAM, made at the first token)
    NgramStack stack_{pools_};
    std::shared_ptr<RepoNgramIndex> repo_idx_;
    GlLookGate gate_;               // lookup vs DFlash-2
    GlDflCtl ctl_;                  // how many of DFlash-2's drafts to verify (its times hold for the process)
    GlTreeCfg tree_cfg_;            // G9_GL_TREE / G9_GL_HYBRID_TREE
    dfl2::PearlController pearl_ctl_;   // Wave 24 Track E: G9_DFL_PEARL / G9_DFL_PEARL_THRESH
    bool pearl_ready_ = false;
    int pearl_tap_n_ = 0;
    std::vector<StateRegion> part_[2];   // a checkpoint's regions, by card
    size_t part_bytes_ = 0;              // ... of card 0
    DevBuf bounds_;                      // DFlash2Ctx::Bounds, as a region
    int ck_min_ = 512;                   // G9_GL_CKPT_MIN
    std::unique_ptr<CheckpointStore> ck_;
    std::unique_ptr<ConvArchive> arch_[2];
    int n_ctx_, dev_ = 0;
    bool defer_tap_ = false;
    LiveSlot live_;
    std::mutex mu_;
};

// Muse Glimmer with --slots N (2 .. 8): N sequences on one Glimmer (GlimmerOptions::n_slots), each with its own KV cache of --ctx tokens,
// checkpoints, DFlash-2 context and lookup index. One engine thread owns the cards:
// - a waiting request takes the idle slot that has the most of its prompt (live state, else a checkpoint), else the least recently
//   used one. Every prompt starts with the same few header tokens: under SHARE of them are no reason to take a chat's slot
// - one slot busy: GlimmerEngine's cycle (lookup or DFlash-2 drafts, the same rules), at its speed
// - several replies being written: one pass for all of them (Glimmer::verify_batch, the weights read once), each with its pending token
//   and its lookup drafts (G9_GL_BATCH_SPEC, 1; 0: no drafts), G9_GL_BATCH_COLS (12, at most 16) columns in all: a further draft
//   goes to the slot whose drafts held best lately, none to one whose drafts mostly failed. Each slot keeps its own number of them
// - two of them (G9_GL_SLOT_SPEC, 1; 0: not): DFlash-2 drafts too, a draft pass each in turn, then the shared verify with as many as
//   GlDflCtl::pick_for_load finds worth their columns there (G9_DFL_LOAD_SCALE); without G9_GL_BATCH_SPEC a cycle each in turn. Only
//   while that makes more tokens a ms than the shared pass alone: both are measured (DraftSwitch), the other one tried now and then.
//   Every pass of two keeps their DFlash-2 contexts going. After passes of three or more a context has a gap and starts over from there
//   (DFlash2Drafter::ingest)
// - a prompt is read in the chunks GlimmerEngine reads it in; between two of them the replies being written get G9_DECODE_SHARE (0.5) of
//   the time (one of them: with its drafts, as if alone), and a waiting prompt with less to read than what is left of this one is read first
// Every way gives decode()'s logits bit for bit and each token is one draw of its request's sampler, so a reply is what the
// request gets with --slots 1 from the same reused prefix, whatever the other slots do.
class GlimmerSlots : public GenEngine {
public:
    GlimmerSlots(const std::string & path, int n_ctx, const std::string & dflash, int dfl_n_max, int n_slots, KvQuantType kv_type = KvQuantType::F16) : n_ctx_(n_ctx) {
        tx = std::make_unique<Text>(path);
        f_.open(path);
        mc_ = load_config(f_);
        if (mc_.arch != Arch::GLIMMER) throw std::runtime_error("internal: GlimmerSlots on another architecture");
        GlimmerOptions o;
        o.n_ctx = n_ctx;
        o.n_slots = n_slots;
        o.kv_type = kv_type;
        if (const char * e = getenv("G9_PCHUNK")) o.prefill_chunk = std::max(Glimmer::NMAX + 1, atoi(e));
        m_ = std::make_unique<Glimmer>(f_, mc_.glim, o);
        dev_ = m_->home_device();
        G9_CK(hipSetDevice(dev_));
        repo_idx_ = g9_build_repo_index(*tx);
        for (int s = 0; s < m_->n_slots(); ++s) {
            auto & S = S_.emplace_back();
            S.stack.share(pools_);
            if (repo_idx_) S.stack.set_repo_index(repo_idx_.get());
        }
        if (!dflash.empty()) {
            DFlash2Drafter::Opts op;
            op.n_max = std::max(1, std::min(dfl2::P, dfl_n_max));
            if (const char * e = getenv("G9_DFL_PMIN")) op.p_min = (float) atof(e);
            dft_ = std::make_unique<DFlash2Drafter>(dflash, m_->n_vocab(), gl_dflash_target(m_.get(), f_), m_->stream(), op);
            if (!getenv("G9_DFL_GEMM") || atoi(getenv("G9_DFL_GEMM")) != 0) dft_->set_gemm(m_->gemm_ptr());
            if (dft_->tsplit()) m_->set_tap_both(true);
            m_->set_tap_layers(std::vector<int>(dft_->taps(), dft_->taps() + dfl2::NTAP));
            // the taps of a pass are the active slot's (use())
            if (dft_->tsplit())
                m_->set_on_tap_rank([this](int r, const float * rows, int n, int pos0) { if (!defer_tap_) dft_->ingest_rank(r, S_[at_].dctx, rows, n, pos0); });
            else
                m_->on_tap = [this](const float * rows, int n, int pos0) { if (!defer_tap_) dft_->ingest(S_[at_].dctx, rows, n, pos0); };
            fprintf(stderr, "g9-server: Muse Glimmer: DFlash-2 drafter %s (%.2f GB on home card, up to %d drafts a cycle%s, while %s%s)\n",
                    dflash.c_str(), dft_->weight_bytes() / 1e9, op.n_max, ctl_.on ? " (adaptive)" : "", slot_spec_ ? "one or two replies are written" : "one reply is written",
                    dft_->tsplit() ? ", tensor-split" : "");
        }
        lg_.resize(m_->n_vocab());
        init_ckpt();
        init_share();
        for (Slot & S : S_) {
            S.live.n_ctx.store(n_ctx_, std::memory_order_relaxed);
            S.live.speculative.store(dft_ != nullptr, std::memory_order_relaxed);
        }
        warmup();
        fprintf(stderr, "g9-server: Muse Glimmer: %d slots of %d tokens%s\n", n_slots_(), n_ctx_,
                m_->batch_one_pass() ? "" : "; these weights or settings decode them one after the other, not in one pass");
        th_ = std::thread([this] { G9_CK(hipSetDevice(dev_)); loop(); });
    }
    ~GlimmerSlots() {
        { std::lock_guard<std::mutex> lk(qm_); stop_ = true; }
        qcv_.notify_all();
        if (th_.joinable()) th_.join();   // it answers every request it still has
        (void) hipSetDevice(dev_);
    }
    int n_slots() const override { return n_slots_(); }
    int n_embd() const override { return mc_.glim.n_embd; }
    json slots_json(int id_offset = 0) const override {
        json a = json::array();
        for (size_t s = 0; s < S_.size(); ++s) a.push_back(gl_slot_json(S_[s].live, id_offset + (int) s));
        return a;
    }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        gl_check_images(T, r, mc_.glim.n_embd);
        auto j = std::make_shared<Job>();
        j->T = T; j->r = r;
        if (spec_mode_ >= 1 && lk_on_) j->alt.extend(lookup_strip(*tx, T));
        {
            std::lock_guard<std::mutex> lk(qm_);
            if (stop_) throw std::runtime_error("the server is shutting down");
            q_.push_back(j);
        }
        qcv_.notify_one();
        try {
            for (;;) {
                std::string t;
                bool fin;
                {
                    std::unique_lock<std::mutex> lk(j->mu);
                    j->cv.wait(lk, [&] { return j->fresh || j->fin; });
                    t.swap(j->text); fin = j->fin; j->fresh = false;
                }
                if (fin) break;
                if (!j->cancel && !on_text(t, false)) j->cancel = true;
            }
        } catch (...) { j->cancel = true; throw; }   // nobody waits for this reply any more: its slot is freed
        if (!j->err.empty()) throw std::runtime_error(j->err);
        const GenOut & o = j->out;
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", o.n_prompt, o.n_reused, o.t_prompt,
                o.n_gen, o.finish.c_str(), o.t_gen > 0 ? o.n_gen / o.t_gen : 0.0);
        if (!r.imgs.empty())
            fprintf(stderr, "g9-server: images %zu, rows %d: encoder cache hits %d, decoder prefix reused %d of %d image rows (%d of %d tokens)\n",
                    r.imgs.size(), o.img_rows, o.enc_hits, o.img_rows_reused, o.img_rows, o.n_reused, o.n_prompt);
        on_text(o.text, true);
        return j->out;
    }

private:
    static constexpr size_t SHARE = 256;
    struct Slot {
        // ---- what the model's slot holds
        std::vector<int32_t> cur;            // its tokens
        std::vector<ImgKey> cur_imgs;        // its image spans by identity
        std::string owner;                   // X-Ruby-Session key of the last request that took this slot (G9_GL_PREFIX_SHARE)
        LookupIndex ix;                      // cur, for lookup drafts
        NgramStack stack;                    // on the engine's tables (pools_)
        DFlash2Ctx dctx;
        std::vector<StateRegion> part[2];    // a checkpoint's regions, by card
        DevBuf bounds;                       // DFlash2Ctx::Bounds, as a region
        std::unique_ptr<CheckpointStore> ck;
        uint64_t used = 0;
        LiveSlot live;
        // ---- its request
        std::shared_ptr<Job> job;
        bool reading = false, ready = false; // its prompt is being read (perhaps behind a shorter one); is read
        size_t need = 0;                     // prompt tokens to read, as far as admit() can tell
        int skips = 0;                       // prompts read before it
        std::unique_ptr<Sampler> smp;
        bool gr = false, lp = false, use_dfl = false, warned = false;
        int tkK = 0, spec = 0;               // tkK 1: greedy, 2 .. 64: GPU top-k, 0: full logits
        g9::glimmer::ThinkBudget tb;
        std::string said;                    // the tokens drawn as text (a grammar's reply only)
        g9_grammar_stats gstats;
        int32_t pend = -1;                   // the last token of the reply, not in the state yet
        int max_new = 0;
        size_t maxstop = 0;
        GlDraftLen dlen;
        GlDraftWorth dworth;
        clk::time_point t1;                  // the prompt's end
        long n_lk = 0, n_dfl = 0, n_plain = 0, n_shared = 0, acc_lk = 0, acc_dfl = 0, dr_lk = 0, dr_dfl = 0;
        long n_pool = 0, acc_pool = 0, dr_pool = 0;   // of the lookup's: the n-gram tables'
        double dfl_ms = 0;
        int cool = 0, streak = 0;            // GlLookGate's back-off, this reply's
        float hold = HOLD;                   // the share of its lookup drafts that held lately (drafts whose predecessors all did)
        void held(int nd, int a) { for (int k = 0; k < nd && k <= a; ++k) hold += ((k < a ? 1.0f : 0.0f) - hold) * 0.15f; }
    };
    static constexpr float HOLD = 0.7f;      // before any was tried
    // a slot's part of a shared pass: columns off .. off + nd have its pending token and nd drafts (in); a of them held, then came next
    struct Part {
        int s = 0, off = 0, nd = 0, src = 0, a = 0;   // src: 1 lookup, 2 DFlash-2
        bool pool = false, ok = true;
        double t_draft = 0;
        int32_t next = -1, in[Glimmer::NMAX] = {};
        float conf[dfl2::P] = {};
        std::string err;
    };

    int n_slots_() const { return (int) S_.size(); }
    void use(int s) { m_->set_slot(s); at_ = s; }
    static bool gone(const Slot & S) { return S.job->cancel || S.job->gone(); }
    void publish(Job & j, std::string t, bool fin) {
        { std::lock_guard<std::mutex> lk(j.mu); if (fin) j.fin = true; else { j.text = std::move(t); j.fresh = true; } }
        j.cv.notify_one();
    }
    std::vector<int> writing() const {   // the slots whose reply is being written
        std::vector<int> v;
        for (int s = 0; s < n_slots_(); ++s) if (S_[s].job && S_[s].ready) v.push_back(s);
        return v;
    }

    // G9_WARMUP (default 1): GlimmerEngine's (a prompt, a verify, a draft) in slot 0, then a shared step of each size
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Glimmer & m = *m_;
        const int n = std::min(m.pchunk() + 40, n_ctx_ - Glimmer::NMAX - 8);
        if (n < 2) return;
        std::vector<int32_t> w(n), id(Glimmer::NMAX);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        use(0);
        m.reset();
        m.prefill(w.data(), n);
        m.argmax_rows(1, id.data());
        if (dft_) { int32_t d[dfl2::P]; dft_->draft(S_[0].dctx, id[0], m.n_past(), d); }
        m.forward_n(w.data(), 8);
        m.argmax_rows(8, id.data());
        m.commit(0);
        std::vector<int> sl(n_slots_());
        for (int s = 0; s < n_slots_(); ++s) sl[s] = s;
        for (int nb = 2; nb <= n_slots_(); ++nb) { m.decode_batch(sl.data(), w.data(), nb); m.argmax_rows(nb, id.data()); }
        for (int s = n_slots_() - 1; s >= 0; --s) { use(s); m.reset(); S_[s].dctx.reset(); }
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }

    // ---- the engine thread
    void loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(qm_);
                qcv_.wait(lk, [&] { return stop_ || !q_.empty() || std::any_of(S_.begin(), S_.end(), [](const Slot & S) { return S.job != nullptr; }); });
            }
            if (stop_) break;
            admit();
            if (const int s = next_prompt((size_t) -1); s >= 0) { mark_ = clk::now(); owed_ = 0; read_prompt(s); continue; }
            if (const std::vector<int> act = writing(); !act.empty()) write(act);
        }
        // shutting down: every request that waits gets an answer (generate() takes no more: stop_ is set under qm_)
        for (int s = 0; s < n_slots_(); ++s) if (S_[s].job) { S_[s].job->err = "the server is shutting down"; finish(s); }
        std::lock_guard<std::mutex> lk(qm_);
        for (auto & j : q_) { j->err = "the server is shutting down"; publish(*j, "", true); }
        q_.clear();
    }

    // the prompt's tokens slot s would not read again: its live state (as far back as it can go), else its longest checkpoint
    size_t held(int s, const Job & j) {
        Slot & S = S_[s];
        size_t L = 0;
        while (L < S.cur.size() && L < j.T.size() && S.cur[L] == j.T[L]) ++L;
        std::vector<ImgKey> req;
        for (auto & im : j.r.imgs) req.push_back({im.at, im.nx, im.id});
        L = std::min({L, img_agree(S.cur_imgs, req, L), j.T.size() - 1});
        if (L == 0 || L == S.cur.size() || !gl_reuse()) return gl_reuse() ? L : 0;
        use(s);
        if (m_->rewind_floor((int) L) == (int) L) return L;
        return S.ck ? S.ck->longest(std::vector<int32_t>(j.T.begin(), j.T.begin() + L)) : 0;
    }
    void admit() {   // waiting requests into idle slots
        std::lock_guard<std::mutex> lk(qm_);
        while (!q_.empty()) {
            const std::shared_ptr<Job> j = q_.front();
            if (j->cancel || j->gone()) {   // its client left while it waited: it takes no slot from a chat
                j->out.n_prompt = (int) j->T.size();
                j->out.finish = "cancelled";
                fprintf(stderr, "g9-server: the client left before its request began (%d prompt tokens)\n", j->out.n_prompt);
                publish(*j, "", true);
                q_.pop_front();
                continue;
            }
            int best = -1;
            size_t bl = 0, bk = 0;
            for (int s = 0; s < n_slots_(); ++s) {
                if (S_[s].job) continue;
                const size_t L = held(s, *j), k = L < SHARE && L < S_[s].cur.size() ? 0 : L;
                if (best < 0 || k > bk || (k == bk && S_[s].used < S_[best].used)) { best = s; bk = k; bl = L; }
            }
            if (best < 0) return;
            Slot & S = S_[best];
            S.job = j;
            S.need = j->T.size() - bl;
            S.reading = S.ready = false; S.skips = 0;
            q_.pop_front();
        }
    }
    // the admitted prompt with the least to read, under `limit` tokens (one passed over 8 times goes first); -1: none
    int next_prompt(size_t limit) {
        int best = -1;
        const auto waits = [&](int s) { return S_[s].job && !S_[s].ready && !S_[s].reading; };
        for (int s = 0; s < n_slots_(); ++s) {
            if (!waits(s) || S_[s].need >= limit) continue;
            const bool o = S_[s].skips >= 8, bo = best >= 0 && S_[best].skips >= 8;
            if (best < 0 || (o && !bo) || (o == bo && S_[s].need < S_[best].need)) best = s;
        }
        for (int s = 0; best >= 0 && s < n_slots_(); ++s) if (s != best && waits(s)) ++S_[s].skips;
        return best;
    }
    void read_prompt(int s) {
        Slot & S = S_[s];
        S.reading = true;
        try { start(s); }
        catch (const std::exception & e) { fail(s, e.what()); }
        S.reading = false;
    }
    // the replies being written go on: one alone with its drafts, several together
    void write(const std::vector<int> & act) {
        if (act.size() > 1) step(act); else solo(act[0]);
    }
    int solo(int s) {   // the tokens it gained
        try { return cycle(s); }
        catch (const std::exception & e) { fail(s, e.what()); }
        return 0;
    }
    // the replies being written get their share of the time since mark_ (reading)
    void pay() {
        std::vector<int> act = writing();
        if (act.empty()) { mark_ = clk::now(); owed_ = 0; return; }
        G9_CK(hipStreamSynchronize(m_->stream()));
        const auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
        owed_ += ms(mark_) * share_ / (1 - share_);
        if (dft_) m_->set_tap_enabled(true);   // off for a long prompt's first chunks; the replies keep their drafter going
        while (owed_ > 0 && !act.empty() && !stop_) {
            const auto t0 = clk::now();
            write(act);
            owed_ -= ms(t0);
            act = writing();
        }
        mark_ = clk::now();
    }
    // between two chunks of slot s's prompt, `left` tokens before its end
    void breathe(int s, size_t left) {
        pay();
        admit();
        if (const int p = next_prompt(left); p >= 0) { read_prompt(p); pay(); }
        use(s);
    }

    void reset_state(int s) {
        Slot & S = S_[s];
        try { use(s); m_->reset(); } catch (...) {}
        S.cur.clear(); S.cur_imgs.clear(); S.owner.clear(); S.ix.clear(); S.dctx.reset();
        if (S.ck) S.ck->clear();
    }
    void fail(int s, const std::string & what) {   // this request only: the other slots' states are their own
        fprintf(stderr, "g9-server: slot %d: %s\n", s, what.c_str());
        reset_state(s);
        if (!S_[s].job) return;
        S_[s].job->err = what.empty() ? "internal error" : what;
        finish(s);
    }
    void finish(int s) {
        Slot & S = S_[s];
        GenOut & out = S.job->out;
        if (S.ready) out.t_gen = std::chrono::duration<double>(clk::now() - S.t1).count();
        if (S.n_lk + S.n_dfl + S.n_shared > 0)
            fprintf(stderr, "g9-server: slot %d: lookup %ld cycles %ld/%ld kept, DFlash-2 %ld cycles %ld/%ld kept (%.2f ms a draft), plain %ld, shared steps %ld\n",
                    s, S.n_lk, S.acc_lk, S.dr_lk, S.n_dfl, S.acc_dfl, S.dr_dfl, S.n_dfl ? S.dfl_ms / S.n_dfl : 0.0, S.n_plain, S.n_shared);
        if (S.n_pool > 0)
            fprintf(stderr, "g9-server: slot %d: %ld of the lookup's cycles from the n-gram tables, %ld/%ld kept\n", s, S.n_pool, S.acc_pool, S.dr_pool);
        S.gstats.log("g9-server: Muse Glimmer");
        S.live.n_prompt_cache.store((int) S.cur.size(), std::memory_order_relaxed);
        S.live.processing.store(false, std::memory_order_release);
        publish(*S.job, "", true);
        S.job.reset(); S.smp.reset();
        S.ready = false;
        S.used = ++tick_;
    }

    // ---- a request's prompt into slot s, as GlimmerEngine::generate reads it (the same reuse, cuts and chunks), and its first token
    void start(int s) {
        Slot & S = S_[s];
        const std::shared_ptr<Job> job = S.job;
        const std::vector<int32_t> & T = job->T;
        const GenReq & r = job->r;
        GenOut & out = job->out;
        Glimmer & m = *m_;
        const int N = (int) T.size(), E = mc_.glim.n_embd;
        const auto t0 = clk::now();
        S.gr = S.lp = S.use_dfl = S.warned = false;
        S.tb = {}; S.said.clear(); S.gstats = g9_grammar_stats();
        S.n_lk = S.n_dfl = S.n_plain = S.n_shared = S.acc_lk = S.acc_dfl = S.dr_lk = S.dr_dfl = S.n_pool = S.acc_pool = S.dr_pool = 0; S.dfl_ms = 0;
        S.cool = S.streak = 0; S.hold = HOLD;
        S.dlen.reset(); S.dworth.reset();
        out.n_prompt = N;
        out.finish = "length";
        use(s);
        std::vector<ImgKey> req;
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        // the slot is this request's session's from here: before start() ends, cur is cut back to tokens of T (or reset)
        S.owner = r.session;
        auto uncut = [&](size_t n) {
            for (auto & im : r.imgs) if ((size_t) im.at < n && n < (size_t) (im.at + im.nx)) return (size_t) im.at;
            return n;
        };
        const size_t old_cur = S.cur.size();
        const bool old_ok = m.n_past() == (int) old_cur;
        size_t L = 0;
        while (L < old_cur && L < T.size() && S.cur[L] == T[L]) ++L;
        L = std::min({L, img_agree(S.cur_imgs, req, L), (size_t) N - 1});
        if (!r.imgs.empty()) L = uncut(L);   // a span is reused whole
        if (!old_ok || !gl_reuse()) L = 0;
        const size_t L_orig = L;
        const bool diverged = gl_reuse() && old_ok && L_orig < old_cur;
        if (arch_[0] && L < S.cur.size()) archive(S, L);
        bool resumed = arch_[0] && r.imgs.empty() && gl_reuse() && resume(S, T, L);
        if (!resumed && m.kv_paged() && r.imgs.empty() && gl_reuse()) resumed = paged_reuse(s, T, r.session, L);
        if (!resumed && gl_reuse()) resumed = borrow(s, T, r.session, L);
        if (!resumed && (L != S.cur.size() || m.n_past() != (int) S.cur.size())) {
            int f = m.n_past() == (int) S.cur.size() ? m.rewind_floor((int) L) : 0;
            if (f < (int) L) {
                f = (int) restore(S, T, L, req);
                fprintf(stderr, "g9-server: Muse Glimmer: slot %d: the shared prefix is %zu tokens, past the sliding window: %s %d\n", s, L,
                        f ? "back at the checkpoint of" : "no checkpoint is shorter, read again from", f);
                if (f == 0) m.reset();
            } else if (f == 0) m.reset();
            else m.set_n_past(f);
            L = (size_t) f;
            S.cur.assign(T.begin(), T.begin() + L);
        }
        if (S.ck) S.ck->drop_after(L);   // the rows past L are rewritten
        if (S.dctx.hi > (int) L) DFlash2Drafter::trim(S.dctx, (int) L);
        // G9_GL_CKPT_FORK: automatic shared-prefix fork checkpoint at divergence boundary
        size_t fork_cut = 0;
        if (S.ck && gl_ckpt_fork() && !resumed && diverged && S.ck->max_checkpoints() >= 2) {
            size_t fc = L_orig & ~(size_t) 511;
            if (!r.imgs.empty()) fc = uncut(fc);
            if (L >= (size_t) ck_min_ && L == L_orig) {
                const size_t want_cov = std::max((size_t) ck_min_, fc);
                const size_t have_ck = S.ck->longest(S.cur, [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
                if (have_ck < want_cov) {
                    m.set_tap_enabled(true);
                    put_bounds(S);
                    S.ck->save(S.cur, m.stream(), img_ident(req, L));
                    fprintf(stderr, "g9-server: Muse Glimmer: slot %d: fork checkpoint saved at %zu tokens\n", s, L);
                }
            } else if (fc >= (size_t) ck_min_ && fc > L && fc < (size_t) (N - 1)) {
                fork_cut = fc;
            }
        }
        S.cur_imgs.clear();
        for (auto & k : req) if ((size_t) k.at < L) S.cur_imgs.push_back(k);
        S.ix.sync(S.cur);
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        S.max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
        LiveSlot & lv = S.live;
        lv.id_task.store(g_live_seq_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        lv.n_prompt_tokens.store(N, std::memory_order_relaxed);
        lv.n_prompt_cache.store((int) L, std::memory_order_relaxed);
        lv.n_prompt_processed.store(0, std::memory_order_relaxed);
        lv.n_decoded.store(0, std::memory_order_relaxed);
        lv.max_tokens.store(S.max_new, std::memory_order_relaxed);
        lv.processing.store(true, std::memory_order_release);
        g_pf.begin(s, N - (int) L, (int) L);
        struct Gauge { int s; ~Gauge() { g_pf.end(s); } } gauge{s};
        struct TapGuard { Glimmer & m; ~TapGuard() { try { m.set_tap_enabled(true); } catch (...) {} } } tap_guard{m};
        try {
            std::vector<float> rows;
            const int from = (int) L;
            auto feed = [&](int a, int e) {
                while (a < e) {
                    if (a > from) {   // between chunks
                        if (gone(S) || stop_) throw ReadGone();
                        breathe(s, (size_t) (N - a));
                    }
                    const int n = std::min(m.pchunk(), e - a);
                    defer_tap_ = false;
                    if (dft_) m.set_tap_enabled(a + n > e - dfl2::CAP);   // not the chunks that leave the drafter's window
                    bool img = false;
                    for (auto & im : r.imgs) if (im.at < a + n && a < im.at + im.nx) img = true;
                    if (img) {
                        rows.resize((size_t) n * E);
                        for (int t = a; t < a + n; ++t) {
                            float * dst = rows.data() + (size_t) (t - a) * E;
                            const ImgSpan * sp = nullptr;
                            for (auto & im : r.imgs) if (im.at <= t && t < im.at + im.nx) sp = &im;
                            if (sp) memcpy(dst, sp->embd->data() + (size_t) (t - sp->at) * E, (size_t) E * 4);
                            else if (T[t] >= 0) m.embed_host(&T[t], 1, dst);
                            else throw std::runtime_error("internal: a negative token id outside an image span");
                        }
                        m.prefill_embd(rows.data(), n);
                    } else m.prefill(&T[a], n);
                    const int prev_sz = (int) S.cur.size();
                    S.cur.insert(S.cur.end(), T.begin() + a, T.begin() + a + n);
                    if (m.kv_paged() && r.imgs.empty()) m.paged_commit_tokens(s, S.cur.data() + prev_sz, prev_sz, n);
                    a += n;
                    lv.n_prompt_processed.store(a - from, std::memory_order_relaxed);
                    g_pf.mark(s, a);
                }
            };
            if (S.ck && N - 1 >= ck_min_ && from < N - 1) {   // the last token on its own, behind the checkpoint
                const int sys_cut = sys_checkpoint ? gl_sys_end(T, r.sys_end) : 0;
                int sc = sys_cut >= ck_min_ ? sys_cut : 0;
                if (m.kv_paged() && r.imgs.empty() && sc > 0) {
                    const int aligned_sc = sc & ~GL_KV_PAGE_MASK;
                    sc = aligned_sc >= ck_min_ ? aligned_sc : 0;
                }
                int fc = (int) fork_cut;
                if (m.kv_paged() && r.imgs.empty() && fc == 0) {
                    const int aligned_end = (N - 1) & ~GL_KV_PAGE_MASK;
                    if (aligned_end > from && aligned_end >= ck_min_ && aligned_end < N - 1) fc = aligned_end;
                }
                if (fc > 0 && ((sc > 0 && std::abs(fc - sc) < 512) || (!m.kv_paged() && (N - 1 - fc) < 128))) fc = 0;
                S.ck->prefill(T, from, m.stream(), feed, [&] { m.set_tap_enabled(true); put_bounds(S); },
                              [&](size_t n) { return img_ident(req, n); }, sc, edit_checkpoint, fc);
                if (fc > from && fc < N - 1)
                    fprintf(stderr, "g9-server: Muse Glimmer: slot %d: %s checkpoint saved at %d tokens\n", s,
                            fork_cut > 0 ? "fork" : "paged-aligned", fc);
                feed(N - 1, N);
            } else feed(from, N);
        } catch (const ReadGone &) {   // the client left while its prompt was read: what was read is kept
            use(s);
            if (m.n_past() != (int) S.cur.size()) reset_state(s);
            S.ix.sync(S.cur);
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
            fprintf(stderr, "g9-server: slot %d: the client left while its prompt was read: the %zu tokens read so far are kept\n", s, S.cur.size());
            finish(s);
            return;
        }
        S.cur_imgs = req;
        S.ix.extend(S.cur);
        if (learn_) S.stack.begin_reply(S.cur, job->alt.tok);

        const int V = m.n_vocab();
        S.smp = std::make_unique<Sampler>(r.sp, V);
        S.lp = r.logprobs >= 0;
        S.gr = r.grammar && S.smp->set_tool_grammar(*tx, *r.grammar);
        S.tkK = !S.lp && !S.gr ? S.smp->topk_needed() : 0;
        S.spec = S.lp ? 0 : spec_mode_;
        S.use_dfl = S.spec >= 2 && dft_;
        if (r.think_room && !S.lp && !r.gl_wrap.empty()) S.tb = g9::glimmer::ThinkBudget(g9::glimmer::think_budget(S.max_new, r.think_max), r.gl_recipient);
        S.maxstop = 0;
        for (auto & x : r.stop) S.maxstop = std::max(S.maxstop, x.size());
        rows_in(1, S.tkK, S.tkK == 1);
        S.pend = draw(S, 0);
        S.t1 = clk::now();
        out.t_prompt = std::chrono::duration<double>(S.t1 - t0).count();
        S.ready = true;
        after(s, take(S, S.pend));
    }

    // ---- a token of slot S's reply (GlimmerEngine::generate's rules)
    // a stop token; with a grammar also the vocabulary's other ones, which it allows where the reply may end
    bool ends(const Slot & S, int32_t y) const { return glimmer_end(y) || (S.job->r.grammar && tx->is_eog(y)); }
    void note(Slot & S, int32_t y) {   // the reply goes on with y: the sampler, the grammar and the budget know it
        S.smp->accept(y);
        const std::string pc = tx->piece(y, true);
        if (S.gr) S.said += pc;
        S.tb.feed(y, pc);
    }
    // the last pass's first n rows, as far as the card reads them for all at once: the largest K logits (K > 1: they are sorted,
    // so a row's first k are its top k, and the first the argmax), else the argmax
    void rows_in(int n, int K, bool greedy) {
        k_ = K > 1 ? K : 0;
        ids_.resize(n);
        if (k_) {
            ki_.resize((size_t) n * K); kv_.resize((size_t) n * K);
            m_->topk_rows(m_->logits_n(0), n, K, ki_.data(), kv_.data());
        } else if (greedy) m_->argmax_rows(n, ids_.data());
    }
    int32_t draw(Slot & S, int i) {   // the token row i of the last pass (rows_in) gives, noted
        int32_t y;
        if (S.tkK == 1) y = k_ ? ki_[(size_t) i * k_] : ids_[i];
        else if (S.tkK > 1) y = S.smp->sample_topk(&ki_[(size_t) i * k_], &kv_[(size_t) i * k_], S.tkK);
        else {
            m_->row_to_host(m_->logits_n(i), lg_.data());
            y = S.smp->sample(lg_.data());
            if (S.gr && !S.smp->allowed(y)) {
                if (g9::glimmer::grammar_release(S.said, tx->piece(y, true))) {
                    S.gr = false;
                    fprintf(stderr, "g9-server: Muse Glimmer: a parameter value holds the format's own markup: grammar off for this reply\n");
                } else {
                    y = S.smp->sample_allowed(lg_.data(), y);
                }
            }
            if (S.lp && !ends(S, y)) S.job->out.lps.push_back(token_logprob(lg_.data(), (int) lg_.size(), y, S.job->r.logprobs));
        }
        note(S, y);
        return y;
    }
    bool take(Slot & S, int32_t y) {   // into the reply: false when it ends here (a stop token or string, max_tokens)
        GenOut & out = S.job->out;
        if (ends(S, y)) { out.finish = "stop"; return false; }
        out.text += tx->piece(y, true);
        ++out.n_gen;
        S.live.n_decoded.store(out.n_gen, std::memory_order_relaxed);
        for (auto & x : S.job->r.stop) {
            if (x.empty()) continue;
            const size_t from = out.text.size() > x.size() + 64 ? out.text.size() - x.size() - 64 : 0;
            const size_t p = out.text.find(x, from);
            if (p != std::string::npos) { out.text.resize(p); out.stop_word = x; out.finish = "stop"; return false; }
        }
        return out.n_gen < S.max_new;
    }
    // after a pass: the text so far to the client (what may begin a stop string waits), or the reply's end
    void after(int s, bool live) {
        Slot & S = S_[s];
        if (!live) { finish(s); return; }
        const std::string & t = S.job->out.text;
        publish(*S.job, t.substr(0, utf8_ok(t.substr(0, t.size() - std::min(t.size(), S.maxstop ? S.maxstop - 1 : 0)))), false);
    }
    // before a pass: false when the slot takes no part in it (its client has left, or closing its reasoning ended the reply)
    bool goes_on(int s) {
        Slot & S = S_[s];
        if (gone(S)) { S.job->out.finish = "cancelled"; finish(s); return false; }
        if (!S.tb.due() || close_think(s)) return true;
        finish(s);
        return false;
    }
    // the reasoning reached its budget at pend: pend, the closing sentence and the next header are read as one prefill
    bool close_think(int s) {
        Slot & S = S_[s];
        const GenReq & r = S.job->r;
        const int k = (int) r.gl_wrap.size(), left = S.max_new - S.job->out.n_gen - k;
        S.tb.clear();
        if (left < 1) return true;   // no room for that: the reply goes on
        fprintf(stderr, "g9-server: Muse Glimmer: thinking closed at %d tokens, %d left for the answer\n", S.tb.tokens(), left);
        std::vector<int32_t> v(1, S.pend);
        v.insert(v.end(), r.gl_wrap.begin(), r.gl_wrap.end());
        use(s);
        defer_tap_ = !S.use_dfl;
        m_->prefill(v.data(), (int) v.size());
        S.cur.insert(S.cur.end(), v.begin(), v.end());
        S.ix.extend(S.cur);
        if (learn_) S.stack.observe_tokens(v);
        for (int32_t t : r.gl_wrap) { note(S, t); if (!take(S, t)) return false; }
        rows_in(1, S.tkK, S.tkK == 1);
        return take(S, S.pend = draw(S, 0));
    }

    // the lookup's drafts after pend, at most room: from the longest match among the slot's own tokens and the prompt's lines without their
    // numbers, else from the n-gram tables (pool). The match's length (0: none), the c drafts in d
    int lookup(Slot & S, int room, int32_t * d, int & c, bool & pool) {
        c = 0; pool = false;
        if (S.spec < 1 || room <= 0 || !lk_on_) return 0;
        const int nh = (int) S.cur.size() + 1, nmax = std::min(room, gl_lookup_n());
        auto h = [&](int i) { return i < nh - 1 ? S.cur[i] : S.pend; };
        int at = -1;
        int len = LookupCtl::find_ix(S.ix, true, h, nh, d, nmax, c, at);
        if (!S.job->alt.tok.empty()) {
            int32_t d2[Glimmer::NMAX];
            int c2 = 0;
            const int l2 = LookupCtl::find_ix(S.job->alt, false, h, nh, d2, nmax, c2, at);
            if (l2 > 0 && l2 >= len) { len = l2; c = c2; std::copy(d2, d2 + c2, d); }
        }
        if (len <= 0) {
            len = S.stack.offer_pools(h, nh, d, nmax, c);
            pool = len > 0;
        }
        return len > 0 && c > 0 ? len : 0;
    }
    // a pass's counts: src 1 the lookup's drafts, 2 DFlash-2's, 0 none; a of the nd held
    static void count(Slot & S, int src, int nd, int a, bool pool) {
        ++S.job->out.cycles; S.job->out.accepted += a;
        if (src == 1) {
            ++S.n_lk; S.dr_lk += nd; S.acc_lk += a;
            if (pool) { ++S.n_pool; S.dr_pool += nd; S.acc_pool += a; }
            S.held(nd, a);
        } else if (src == 2) { ++S.n_dfl; S.dr_dfl += nd; S.acc_dfl += a; }
    }

    // The drafts of a shared pass, into its parts. dfl: DFlash-2's too (two slots), for a slot without a lookup that is likely to hold: a
    // draft pass each, then as many as pick_for_load finds worth it in a pass of nb slots. The lookups share the columns left: the
    // next one goes to the draft most likely to hold by its slot's record, none to one under LEAST (a column more costs a pass of
    // several slots about a quarter of what a token of it does)
    void plan(Part * pt, int nb, bool dfl) {
        constexpr float LEAST = 0.25f;
        int want[Glimmer::MAX_SLOTS] = {}, left = dfl ? Glimmer::BMAX - nb : std::max(0, batch_cols_ - nb);
        float p[Glimmer::MAX_SLOTS] = {};   // that the slot's next draft holds
        for (int b = 0; b < nb; ++b) {
            Part & q = pt[b];
            Slot & S = S_[q.s];
            const int pos = (int) S.cur.size(), room = std::min({Glimmer::BMAX - nb, S.max_new - S.job->out.n_gen, n_ctx_ - pos - 2});
            if (room <= 0) continue;
            // Wave 26 Track F: deterministic forced-span grammar jump (>= 2 tokens) skips lookup & DFlash-2 in shared passes too.
            bool jumped = false;
            if (S.spec >= 1 && room >= 2 && S.gr && g9_grammar_spec_enabled() && S.smp && S.smp->constrained()) {
                const g9_grammar_stats gs0 = S.gstats;
                const int gj = g9_grammar_try_jump(*S.smp, q.in + 1, room, 2, &S.gstats);
                g9_met_record_grammar(gs0, S.gstats);
                if (gj >= 2) {
                    q.src = 3; q.pool = false; want[b] = gj; q.nd = gj; left -= q.nd;
                    jumped = true;
                }
            }
            if (!jumped) {
                const int len = lookup(S, room, q.in + 1, want[b], q.pool);
                if (len > 0) { q.src = 1; p[b] = S.hold; }
                if (dfl && S.dctx.hi == pos && !(len >= gate_.min_len && S.hold >= 0.5f)) {
                    int32_t d[dfl2::P];
                    const auto t = clk::now();
                    dft_->draft_queue(S.dctx, S.pend, pos, gl_most_drafts(ctl_, room));
                    int n = dft_->draft_finish(d, q.conf);
                    q.t_draft = std::chrono::duration<double, std::milli>(clk::now() - t).count();
                    n = ctl_.pick_for_load(q.conf, std::min(n, room), nb);
                    if (n > 0) { q.src = 2; q.pool = false; want[b] = n; std::copy(d, d + n, q.in + 1); }
                }
                if (S.gr && g9_grammar_spec_enabled() && S.smp && S.smp->constrained()) {
                    bool from_g = false;
                    const g9_grammar_stats gs0 = S.gstats;
                    want[b] = g9_grammar_augment_drafts(*S.smp, q.in + 1, want[b], room, &S.gstats, &from_g);
                    g9_met_record_grammar(gs0, S.gstats);
                    if (from_g) { q.src = 3; q.pool = false; }
                    else if (want[b] == 0) { q.src = 0; q.pool = false; }
                }
                for (int k = 0; k < want[b]; ++k) if (q.in[1 + k] < 0) { want[b] = k; break; }   // never an image row's placeholder
                if (q.src == 2 || q.src == 3) { q.nd = want[b]; left -= q.nd; }
            }
        }
        for (; left < 0; ++left) {
            Part * w = pt;
            for (int b = 1; b < nb; ++b) if (pt[b].nd > w->nd) w = pt + b;
            --w->nd;
        }
        for (; left > 0; --left) {
            int best = -1;
            for (int b = 0; b < nb; ++b)
                if (pt[b].src == 1 && pt[b].nd < want[b] && p[b] >= LEAST && (best < 0 || p[b] > p[best])) best = b;
            if (best < 0) break;
            ++pt[best].nd; p[best] *= S_[pt[best].s].hold;
        }
        for (int b = 0; b < nb; ++b) {
            if (pt[b].nd > 0) continue;
            if (pt[b].src == 1) { float & h = S_[pt[b].s].hold; h += (HOLD - h) * 0.05f; }   // passed over: tried again some offers later
            pt[b].src = 0;
        }
    }

    // ---- several replies: one pass, each slot's pending token and its drafts
    void step(const std::vector<int> & act) {
        Part pt[Glimmer::MAX_SLOTS];
        int nb = 0;
        for (int s : act) {
            try { if (!goes_on(s)) continue; }
            catch (const std::exception & e) { fail(s, e.what()); continue; }
            pt[nb].s = s; pt[nb++].in[0] = S_[s].pend;
        }
        if (nb == 0) return;
        if (nb == 1) { solo(pt[0].s); return; }
        const auto t0 = clk::now();
        const auto since = [&] { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); };
        const bool one = m_->batch_one_pass(), spec = one && batch_spec_;
        const bool duo = nb == 2 && slot_spec_ && dft_ && S_[pt[0].s].use_dfl && S_[pt[1].s].use_dfl;
        if (duo) {
            int id[2];
            for (int b = 0; b < 2; ++b) id[b] = S_[pt[b].s].live.id_task.load(std::memory_order_relaxed);
            if (!std::equal(id, id + 2, duo_id_)) { std::copy(id, id + 2, duo_id_); duo_ = DraftSwitch(); duo_.on = true; }
        }
        const bool dfl = duo && (!one || duo_.dflash());
        if (dfl && !spec) {   // a cycle each
            int n = 0;
            for (int b = 0; b < nb; ++b) n += solo(pt[b].s);
            if (one) duo_.seen(n, since());
            return;
        }
        int sl[Glimmer::MAX_SLOTS], n[Glimmer::MAX_SLOTS], keep[Glimmer::MAX_SLOTS], cols = 0;
        const auto fail_all = [&](const std::string & what) { for (int b = 0; b < nb; ++b) fail(pt[b].s, what); };
        try {
            if (spec) plan(pt, nb, dfl);
            int32_t tk[Glimmer::BMAX];
            int K = 0;
            bool greedy = false;
            for (int b = 0; b < nb; ++b) {
                Part & q = pt[b];
                sl[b] = q.s; n[b] = 1 + q.nd; q.off = cols;
                std::copy(q.in, q.in + n[b], tk + cols);
                cols += n[b];
                K = std::max(K, S_[q.s].tkK); greedy |= S_[q.s].tkK == 1;
            }
            defer_tap_ = true;
            if (one) m_->verify_batch(sl, n, tk, nb, duo);
            else m_->decode_batch(sl, tk, nb);
            rows_in(cols, K, greedy);
        } catch (const std::exception & e) { fail_all(std::string(e.what())); return; }   // the pass was all of theirs
        for (int b = 0; b < nb; ++b) {   // cycle()'s verify, on the slot's own rows
            Part & q = pt[b];
            Slot & S = S_[q.s];
            try {
                q.a = g9::glimmer::verify_drafts(q.in + 1, q.nd, [&](int i) { return draw(S, q.off + i); },
                                                 [&](int32_t y) { return ends(S, y) || S.tb.due(); }, q.next);
            } catch (const std::exception & e) { q.ok = false; q.err = e.what(); }
            keep[b] = q.ok ? 1 + q.a : 0;
        }
        try { if (one) m_->commit_batch(keep); }
        catch (const std::exception & e) { fail_all(std::string(e.what())); return; }
        const bool taps = duo && one && m_->tap_rows() == cols;
        int got = 0;
        for (int b = 0; b < nb; ++b) {
            Part & q = pt[b];
            Slot & S = S_[q.s];
            if (!q.ok) { fail(q.s, q.err); continue; }
            try {
                if (taps) dft_->ingest(S.dctx, m_->tap_buffer() + (size_t) q.off * dfl2::TW, 1 + q.a, (int) S.cur.size());
                const int prev_cur = (int) S.cur.size();
                S.cur.insert(S.cur.end(), q.in, q.in + 1 + q.a);
                if (m_->kv_paged() && S.cur_imgs.empty()) m_->paged_commit_tokens(q.s, q.in, prev_cur, 1 + q.a);
                S.ix.extend(S.cur);
                if (learn_) S.stack.observe_tokens(q.in, 1 + q.a);
                count(S, q.src, q.nd, q.a, q.pool);
                ++S.n_shared; S.dfl_ms += q.t_draft;
                if (q.src == 2) ctl_.observe((float) q.t_draft, 0, q.nd, q.a, q.conf);   // the pass's time is not one slot's
                got += 1 + q.a;
                bool live = true;
                for (int j = 0; j < q.a && live; ++j) live = take(S, q.in[1 + j]);
                if (live) live = take(S, S.pend = q.next);
                after(q.s, live);
            } catch (const std::exception & e) { fail(q.s, e.what()); }
        }
        if (duo && one) duo_.seen(got, since());
    }

    // ---- one reply alone: GlimmerEngine's cycle (its drafts, their choice and the verify)
    int cycle(int s) {   // the tokens it gained
        Slot & S = S_[s];
        Glimmer & m = *m_;
        use(s);
        if (!goes_on(s)) return 0;
        gate_.cool = S.cool; gate_.streak = S.streak;   // the other slots' cycles may come between this reply's
        GenOut & out = S.job->out;
        const auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        int32_t d[Glimmer::NMAX], lkd[Glimmer::NMAX], in[Glimmer::NMAX];
        float conf[dfl2::P] = {};
        const auto tc = clk::now();
        const int room = std::min({Glimmer::NMAX - 1, S.max_new - out.n_gen, n_ctx_ - m.n_past() - 2});
        const bool dfl_ok = S.use_dfl && room > 0 && S.dctx.hi == m.n_past();   // not after shared steps: the next pass's taps start it again
        bool pool = false;                           // the lookup's match is the n-gram tables'
        bool from_grammar = false;
        int nd = 0, src = 0, lk_len = 0, lk_c = 0;   // src: 1 lookup, 2 DFlash-2, 3 grammar jump; lk_*: the match on offer, its drafts (in lkd) when DFlash-2 goes first
        double t_draft = 0;
        int c = 0;
        // Wave 26 Track F: forced-span grammar jump (>= 2 tokens) skips lookup & DFlash-2 completely.
        if (S.spec >= 1 && room >= 2 && S.gr && g9_grammar_spec_enabled() && S.smp && S.smp->constrained()) {
            const g9_grammar_stats gs0 = S.gstats;
            const int gj = g9_grammar_try_jump(*S.smp, d, room, 2, &S.gstats);
            g9_met_record_grammar(gs0, S.gstats);
            if (gj >= 2) { nd = gj; src = 3; from_grammar = true; }
        }
        if (!from_grammar) {
            if (const int len = lookup(S, room, d, c, pool); len > 0) {
                lk_len = len;
                if (!dfl_ok || gate_.take(len)) { nd = c; src = 1; }
                else { lk_c = c; std::copy(d, d + c, lkd); }
            }
        }
        const bool use_dlen = ctl_.on && GlDraftLen::enabled();
        const bool use_dworth = ctl_.on && GlDraftWorth::enabled();
        int ask = 0;
        GlTreeSpec tree;
        bool use_tree = false;
        if (!from_grammar && nd == 0 && dfl_ok && (!use_dworth || S.dworth.draft())) {
            const int most = gl_most_drafts(ctl_, room);
            ask = use_dlen ? std::min(most, S.dlen.next()) : most;
            if (tree_cfg_.on && tree_cfg_.fixed_w > 1)
                ask = std::min({room, dfl2::P, std::max(ask, tree_cfg_.fixed_w - 1)});
            const auto tq = clk::now();
            dft_->draft_queue(S.dctx, S.pend, m.n_past(), ask);
            nd = dft_->draft_finish(d, conf);
            t_draft = ms(tq, clk::now());
            if (tree_cfg_.on) {
                (void) gl_build_draft_tree(tree_cfg_, ctl_, *dft_, S.pend, room, lk_c > 0 ? lkd : nullptr, lk_c, tree);
                if (tree.n_nodes > 1 && !tree.is_linear()) {
                    use_tree = true;
                    nd = tree.n_nodes - 1;
                } else if (tree.n_nodes > 1) {
                    nd = tree.n_nodes - 1;
                    for (int k = 0; k < nd; ++k) d[k] = tree.tok[1 + k];
                } else {
                    nd = 0;
                }
            } else {
                nd = ctl_.pick(conf, std::min(nd, room));
            }
            src = 2;
        }
        // Wave 26 Track F: filter tree / linear drafts through grammar stepper before verify.
        if (!from_grammar && S.gr && g9_grammar_spec_enabled() && S.smp && S.smp->constrained()) {
            if (use_tree) {
                gl_tree_filter_grammar(*S.smp, tree, S.gstats);
                if (tree.n_nodes <= 1) {
                    use_tree = false;
                    nd = 0;
                } else if (tree.is_linear()) {
                    use_tree = false;
                    nd = tree.n_nodes - 1;
                    for (int k = 0; k < nd; ++k) d[k] = tree.tok[1 + k];
                } else {
                    nd = tree.n_nodes - 1;
                }
            }
            if (!use_tree) {
                if (nd == 0 && lk_c > 0) { nd = lk_c; src = 1; std::copy(lkd, lkd + nd, d); }
                bool from_g = false;
                const g9_grammar_stats gs0 = S.gstats;
                nd = g9_grammar_augment_drafts(*S.smp, d, nd, room, &S.gstats, &from_g);
                g9_met_record_grammar(gs0, S.gstats);
                if (from_g) src = 3;
            }
        }
        if (!use_tree) {
            if (nd == 0 && lk_c > 0 && !from_grammar && !(S.gr && g9_grammar_spec_enabled() && S.smp && S.smp->constrained())) { nd = lk_c; src = 1; std::copy(lkd, lkd + nd, d); }
            for (int k = 0; k < nd; ++k) if (d[k] < 0) { nd = k; break; }   // never an image row's placeholder
            if (nd == 0) src = 0;
            in[0] = S.pend;
            std::copy(d, d + nd, in + 1);
        }
        const auto tv = clk::now();
        int32_t next;
        int a = 0;
        if (use_tree) {
            defer_tap_ = true;
            m.verify_tree(tree, m.n_past());
            rows_in(tree.n_nodes, S.tkK, S.tkK == 1);
            int acc_nodes[GlTreeSpec::MAX_NODES];
            a = gl_tree_verify(tree, [&](int i) { return draw(S, i); }, [&](int32_t y) { return ends(S, y) || S.tb.due(); }, acc_nodes, in, next);
            bool path_contiguous = true;
            for (int j = 1; j <= a; ++j) if (acc_nodes[j] != j) { path_contiguous = false; break; }
            m.commit_tree(tree, acc_nodes, 1 + a, m.n_past());
            g_met.tree_verify_cycles.fetch_add(1, std::memory_order_relaxed);
            if (!path_contiguous) g_met.tree_alt_recoveries.fetch_add(1, std::memory_order_relaxed);
            if (S.use_dfl) dft_->ingest(S.dctx, m.tap_buffer(), 1 + a, m.tap_pos0());
        } else {
            if (nd == 0) {
                defer_tap_ = !S.use_dfl;
                m.decode(S.pend);
            } else {
                defer_tap_ = true;   // only the 1 + a accepted rows are ingested, after the verify
                m.forward_n(in, 1 + nd);
            }
            rows_in(1 + nd, S.tkK, S.tkK == 1);
            a = g9::glimmer::verify_drafts(in + 1, nd, [&](int i) { return draw(S, i); }, [&](int32_t y) { return ends(S, y) || S.tb.due(); }, next);
            if (nd > 0) {
                m.commit(1 + a);
                if (S.use_dfl) dft_->ingest(S.dctx, m.tap_buffer(), 1 + a, m.tap_pos0());
            }
        }
        const auto te = clk::now();
        const int prev_cur = (int) S.cur.size();
        S.cur.insert(S.cur.end(), in, in + 1 + a);
        if (m.kv_paged() && S.cur_imgs.empty()) m.paged_commit_tokens(s, in, prev_cur, 1 + a);
        S.ix.extend(S.cur);
        if (learn_) S.stack.observe_tokens(in, 1 + a);
        if (S.dctx.hi > m.n_past()) DFlash2Drafter::trim(S.dctx, m.n_past());
        count(S, src, nd, a, pool);
        if (src == 0) ++S.n_plain;
        S.dfl_ms += t_draft;
        const double t_ver = ms(tv, te);
        if (src == 2) {
            ctl_.observe((float) t_draft, (float) t_ver, nd, a, conf);
            if (use_dlen) S.dlen.seen(ask, a);
            if (use_dworth) S.dworth.observe_draft(a, t_draft, t_ver, ctl_.tv(0) * 0.85, true);
        } else if (src == 0 && use_dworth) {
            S.dworth.observe_plain(t_ver);
        }
        if (dfl_ok && lk_len > 0 && (src == 1 || src == 2)) gate_.seen(lk_len, src == 1, nd, a, ms(tc, clk::now()));
        S.cool = gate_.cool; S.streak = gate_.streak;
        bool live = true;
        for (int j = 0; j < a && live; ++j) live = take(S, in[1 + j]);
        if (live) live = take(S, S.pend = next);
        after(s, live);
        return 1 + a;
    }

    // ---- checkpoints (GlimmerEngine's regions and rules), a store a slot; the host RAM shared out over them
    void init_ckpt() {
        if (dft_) for (Slot & S : S_) dft_->alloc_ctx(S.dctx);
        if (getenv("G9_GL_CKPT") && atoi(getenv("G9_GL_CKPT")) == 0) return;
        if (const char * e = getenv("G9_GL_CKPT_MIN")) ck_min_ = std::max(1, atoi(e));
        const int nv = getenv("G9_GL_CKPT_VRAM") ? std::max(0, atoi(getenv("G9_GL_CKPT_VRAM"))) / n_slots_() : 0;
        size_t b[2] = {0, 0};
        for (int s = 0; s < n_slots_(); ++s) {
            Slot & S = S_[s];
            use(s);
            for (int k = 0; k < 2; ++k) S.part[k] = m_->state_regions(k);
            if (dft_) {
                S.part[0].push_back({S.dctx.ring.p, S.dctx.ring.n});
                if (dft_->tsplit()) S.part[1].push_back({S.dctx.ring1.p, S.dctx.ring1.n, m_->peer_stream()});
            }
            G9_CK(hipSetDevice(dev_));
            S.bounds.alloc(sizeof(DFlash2Ctx::Bounds));
            S.part[0].push_back({S.bounds.p, sizeof(DFlash2Ctx::Bounds)});
            std::vector<StateRegion> all = S.part[0];
            all.insert(all.end(), S.part[1].begin(), S.part[1].end());
            S.ck = std::make_unique<CheckpointStore>(all, nv, ckpt_host_bytes() / S_.size());
            for (int k = 0; k < 2; ++k) { b[k] = 0; for (auto & x : S.part[k]) b[k] += x.bytes; }
        }
        use(0);
        fprintf(stderr, "g9-server: Muse Glimmer: %.0f MB a checkpoint, room for %zu a slot (G9_CKPT_HOST_MB)%s%s%s\n", (b[0] + b[1]) / 1048576.0,
                ckpt_host_bytes() / S_.size() / std::max<size_t>(1, b[0] + b[1]),
                sys_checkpoint ? ", one where the system prompt ends" : "", edit_checkpoint ? ", one before the last message's end" : "",
                (gl_ckpt_fork() && S_[0].ck->max_checkpoints() >= 2) ? ", automatic fork checkpoints" : "");
        part_bytes_ = b[0];
        if (chat_resume_mb > 0 && m_->kv_paged()) {
            fprintf(stderr, "g9-server: Muse Glimmer: --chat-resume skipped under G9_GL_KV_PAGED=1 (in-VRAM paged CoW active)\n");
        } else if (chat_resume_mb > 0) {   // one archive: any slot goes on with a conversation another one let go
            const int ranks = S_[0].part[1].empty() ? 1 : 2;
            for (int k = 0; k < ranks; ++k) arch_[k] = std::make_unique<ConvArchive>((chat_resume_mb << 20) / ranks, b[k]);
            fprintf(stderr, "g9-server: Muse Glimmer: chat resume: up to %zu MB of host RAM\n", chat_resume_mb);
        }
    }
    hipStream_t part_stream(int k) const { return k ? m_->peer_stream() : m_->stream(); }
    void put_bounds(Slot & S) {   // before a copy of the state
        const DFlash2Ctx::Bounds b = S.dctx.bounds();
        G9_CK(hipMemcpyWithStream(S.bounds.p, &b, sizeof(b), hipMemcpyHostToDevice, m_->stream()));
    }
    void got_state(Slot & S, int n) {   // the regions hold the (active) slot's state at n tokens again
        DFlash2Ctx::Bounds b{};
        G9_CK(hipMemcpyWithStream(&b, S.bounds.p, sizeof(b), hipMemcpyDeviceToHost, m_->stream()));
        m_->set_restored(n);
        if (dft_) S.dctx.set_bounds(b);
    }
    size_t restore(Slot & S, const std::vector<int32_t> & T, size_t L, const std::vector<ImgKey> & req) {
        if (!S.ck || L == 0) return 0;
        const size_t n = S.ck->restore_longest(std::vector<int32_t>(T.begin(), T.begin() + L), m_->stream(),
                                               [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
        if (n > 0) got_state(S, (int) n);
        return n;
    }
    // chat resume, as GlimmerEngine::archive / resume; the slot is the active one
    void archive(Slot & S, size_t keep) {
        const size_t lim = S.cur.size(), least = keep + (size_t) std::max(1, chat_resume_min);
        if (m_->n_past() != (int) lim || lim < least) return;
        std::vector<ConvArchive::Point> pts[2];
        size_t n = 0;
        S.ck->each_prefix_of(S.cur, least - 1, lim, [&](size_t k, const void * p, bool host) {
            pts[0].push_back({k, p, host});
            pts[1].push_back({k, (const uint8_t *) p + part_bytes_, host});
            n = std::max(n, k);
        });
        if (n < lim) { put_bounds(S); for (auto & p : pts) p.push_back({lim, nullptr, false}); n = lim; }
        if (std::any_of(S.cur.begin(), S.cur.begin() + n, [](int32_t t) { return t < 0; })) return;   // image rows
        const auto ta = clk::now();
        bool ok = true;
        for (int k = 0; k < 2 && ok; ++k)
            if (arch_[k]) ok = arch_[k]->put(S.cur, m_->seq_regions(k, (int) n), pts[k], part_stream(k), S.part[k]);
        fprintf(stderr, "g9-server: Muse Glimmer: chat resume: %s %zu tokens (%zu states) in %.1f ms; %zu kept, %.0f MB\n", ok ? "kept" : "could not keep", n,
                pts[0].size(), std::chrono::duration<double, std::milli>(clk::now() - ta).count(), arch_[0]->entries(),
                (arch_[0]->bytes_used() + (arch_[1] ? arch_[1]->bytes_used() : 0)) / 1048576.0);
    }
    bool resume(Slot & S, const std::vector<int32_t> & T, size_t & L) {
        const bool here = m_->n_past() == (int) S.cur.size() && (L == S.cur.size() || m_->rewind_floor((int) L) == (int) L);
        const size_t have = here ? L : S.ck->longest(std::vector<int32_t>(T.begin(), T.begin() + L));
        ConvArchive::Ref ref[2];
        size_t n = arch_[0]->find(T, T.size() - 1, ref[0]);
        while (n > 0 && arch_[1]) {   // the longest both cards have
            const size_t n1 = arch_[1]->find(T, n, ref[1]);
            if (n1 == n) break;
            n = n1 > 0 ? arch_[0]->find(T, n1, ref[0]) : 0;
        }
        if (n <= have) return false;
        const auto ta = clk::now();
        for (int k = 0; k < 2; ++k)
            if (arch_[k]) arch_[k]->load(ref[k], m_->seq_regions(k, (int) n), S.part[k], part_stream(k));
        got_state(S, (int) n);
        S.cur.assign(T.begin(), T.begin() + n);
        S.cur_imgs.clear();
        S.ck->clear();   // taken over the rows just replaced
        S.ck->save(S.cur, m_->stream());
        L = n;
        fprintf(stderr, "g9-server: Muse Glimmer: chat resume: %zu tokens restored from host RAM in %.1f ms\n", n,
                std::chrono::duration<double, std::milli>(clk::now() - ta).count());
        return true;
    }

    // ---- Wave 26 Track F: G9_GL_KV_PAGED=1 automatic CoW prefix reuse (live fork + 64-aligned checkpoint page match)
    bool paged_reuse(int self, const std::vector<int32_t> & T, const std::string & key, size_t & L) {
        Glimmer & m = *m_;
        if (!m.kv_paged() || T.size() <= (size_t) GL_KV_PAGE_SIZE) return false;
        const char * env_share = getenv("G9_GL_PREFIX_SHARE");
        if (env_share && *env_share && pfx_mode_ == g9share::Mode::off) return false;   // user explicitly disabled sharing
        const bool require_owner = (pfx_mode_ == g9share::Mode::session);
        const size_t min_tok = env_share && *env_share ? (size_t) pfx_min_ : (size_t) GL_KV_PAGE_SIZE;

        Slot & S = S_[self];
        const bool here = m.n_past() == (int) S.cur.size() && (L == S.cur.size() || m.rewind_floor((int) L) == (int) L);
        const size_t have = here ? L : (S.ck ? S.ck->longest(std::vector<int32_t>(T.begin(), T.begin() + L)) : 0);

        struct CkRef { const void * bytes = nullptr; bool host = false; size_t n = 0; };
        std::vector<g9_paged_reuse_slot> sv(S_.size());
        std::vector<CkRef> ck_best(S_.size());
        const size_t cap = T.size() - 1;
        for (size_t s = 0; s < S_.size(); ++s) {
            const Slot & A = S_[s];
            auto & v = sv[s];
            v.ok = A.cur_imgs.empty() && m.n_past_of((int) s) == (int) A.cur.size();
            v.same_owner = !key.empty() && A.owner == key;
            size_t c = 0;
            while (c < A.cur.size() && c < cap && A.cur[c] == T[c]) ++c;
            v.common = c;
            v.min_rewind = (size_t) m.min_rewind_of((int) s);
            if (A.ck && S.ck) {
                A.ck->each_prefix_of(std::vector<int32_t>(T.begin(), T.begin() + cap), have, cap,
                                     [&](size_t n, const void * p, bool h) {
                                         if ((n & (size_t) GL_KV_PAGE_MASK) == 0 && n > ck_best[s].n) {
                                             ck_best[s] = {p, h, n};
                                         }
                                     });
                v.aligned_ck = ck_best[s].n;
            }
        }
        const g9_paged_reuse_plan plan = g9_paged_kv_pick_reuse(self, have, min_tok, (size_t) GL_KV_PAGE_SIZE, require_owner, sv);
        if (plan.kind == g9_paged_reuse_kind::none || plan.donor < 0) return false;

        const auto ta = clk::now();
        if (plan.kind == g9_paged_reuse_kind::live_fork) {
            Slot & A = S_[(size_t) plan.donor];
            const int n = (int) plan.tokens;
            if (!m.paged_fork_slot(self, plan.donor)) return false;
            if (n < (int) A.cur.size()) m.set_n_past(n);
            if (dft_) {
                G9_CK(hipMemcpyWithStream(S.dctx.ring.p, A.dctx.ring.p, S.dctx.ring.n, hipMemcpyDeviceToDevice, m.stream()));
                if (dft_->tsplit() && S.dctx.ring1.p && A.dctx.ring1.p)
                    G9_CK(hipMemcpyWithStream(S.dctx.ring1.p, A.dctx.ring1.p, S.dctx.ring1.n, hipMemcpyDeviceToDevice, m.peer_stream()));
                S.dctx.set_bounds(A.dctx.bounds());
                DFlash2Drafter::trim(S.dctx, n);
            }
            S.cur.assign(T.begin(), T.begin() + n);
            S.cur_imgs.clear();
            if (S.ck) S.ck->clear();
            L = (size_t) n;
            g_met.paged_kv_prefix_tokens.fetch_add((uint64_t) n, std::memory_order_relaxed);
            fprintf(stderr, "g9-server: slot %d: Muse Glimmer paged CoW fork from slot %d: %d tokens shared in %.1f ms\n",
                    self, plan.donor, n, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
            return true;
        }
        if (plan.kind == g9_paged_reuse_kind::ckpt_match) {
            const CkRef & cr = ck_best[(size_t) plan.donor];
            if (!cr.bytes || cr.n != plan.tokens || !S.ck) return false;
            const int want = (int) plan.tokens;
            const int matched = m.paged_match_prefix(self, T.data(), want);
            if (matched != want) {
                if (matched > 0) m.reset();
                return false;
            }
            S.ck->load_bytes(cr.bytes, cr.host, m.stream());
            got_state(S, matched);
            S.cur.assign(T.begin(), T.begin() + matched);
            S.cur_imgs.clear();
            S.ck->clear();
            S.ck->save(S.cur, m.stream());
            L = (size_t) matched;
            g_met.paged_kv_prefix_tokens.fetch_add((uint64_t) matched, std::memory_order_relaxed);
            fprintf(stderr, "g9-server: slot %d: Muse Glimmer paged CoW prefix match (slot %d ckpt): %d tokens reused in %.1f ms\n",
                    self, plan.donor, matched, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
            return true;
        }
        return false;
    }

    // ---- cross-slot prefix sharing (G9_GL_PREFIX_SHARE, default off; g9-share.h)
    void init_share() {
        bool known = true;
        const char * v = getenv("G9_GL_PREFIX_SHARE");
        pfx_mode_ = g9share::parse_mode(v, &known);
        if (!known) fprintf(stderr, "g9-server: G9_GL_PREFIX_SHARE=%s is not off, session or all: ignored (off)\n", v);
        if (const char * e = getenv("G9_GL_PREFIX_SHARE_MIN")) pfx_min_ = std::max(1, atoi(e));
        if (pfx_mode_ == g9share::Mode::off) return;
        if (!S_[0].ck) {
            fprintf(stderr, "g9-server: G9_GL_PREFIX_SHARE=%s needs checkpoints (G9_GL_CKPT=0 turns it off)\n", g9share::mode_name(pfx_mode_));
            pfx_mode_ = g9share::Mode::off;
            return;
        }
        fprintf(stderr, "g9-server: Muse Glimmer: a chat that starts as another slot's does copies that prefix (%d tokens or more): %s\n", pfx_min_,
                pfx_mode_ == g9share::Mode::all ? "between all requests (G9_GL_PREFIX_SHARE=all: a client can learn how another client's prompt starts)"
                                                : "between requests with the same X-Ruby-Session key only; a request without one shares with nobody");
    }
    bool borrow(int self, const std::vector<int32_t> & T, const std::string & key, size_t & L) {
        Glimmer & m = *m_;
        Slot & S = S_[self];
        if (pfx_mode_ == g9share::Mode::off || S_.size() < 2 || !S.ck) return false;
        const bool here = m.n_past() == (int) S.cur.size() && (L == S.cur.size() || m.rewind_floor((int) L) == (int) L);
        const size_t have = here ? L : S.ck->longest(std::vector<int32_t>(T.begin(), T.begin() + L));
        std::vector<g9share::DonorView> v(S_.size());
        for (size_t s = 0; s < S_.size(); ++s) {
            const Slot & A = S_[s];
            v[s].ok = A.ck && m.n_past_of((int) s) == (int) A.cur.size();
            v[s].owner = &A.owner; v[s].cur = &A.cur; v[s].min_rewind = (size_t) m.min_rewind_of((int) s);
        }
        auto ckpt = [&](int s, size_t c, size_t above, const void ** bytes = nullptr, bool * host = nullptr) {
            size_t k = 0;
            S_[(size_t) s].ck->each_prefix_of(std::vector<int32_t>(T.begin(), T.begin() + c), above, c, [&](size_t n, const void * p, bool h) {
                if (n > k) { k = n; if (bytes) { *bytes = p; *host = h; } }
            });
            return k;
        };
        const g9share::Pick pk = g9share::pick_donor(pfx_mode_, key, T, self, have, (size_t) pfx_min_, v,
                                                     [&](int s, size_t c, size_t above) { return ckpt(s, c, above); });
        if (pk.slot < 0) return false;
        const auto ta = clk::now();
        Slot & A = S_[(size_t) pk.slot];
        const int n = (int) pk.n;
        if (pk.live) {
            m.copy_seq(pk.slot, n);
            if (dft_) {   // the drafter's ring as the other slot's is, cut back to n
                G9_CK(hipMemcpyWithStream(S.dctx.ring.p, A.dctx.ring.p, S.dctx.ring.n, hipMemcpyDeviceToDevice, m.stream()));
                if (dft_->tsplit() && S.dctx.ring1.p && A.dctx.ring1.p)
                    G9_CK(hipMemcpyWithStream(S.dctx.ring1.p, A.dctx.ring1.p, S.dctx.ring1.n, hipMemcpyDeviceToDevice, m.peer_stream()));
                S.dctx.set_bounds(A.dctx.bounds());
                DFlash2Drafter::trim(S.dctx, n);
            }
        } else {
            const void * bytes = nullptr;
            bool host = false;
            if (ckpt(pk.slot, pk.n, pk.n - 1, &bytes, &host) != pk.n) throw std::runtime_error("internal: a slot's checkpoint is gone inside a turn");
            m.copy_seq(pk.slot, n, false);
            S.ck->load_bytes(bytes, host, m.stream());
            got_state(S, n);   // the rings and the drafter's bounds are the checkpoint's
        }
        S.cur.assign(T.begin(), T.begin() + n);
        S.cur_imgs.clear();
        S.ck->clear();   // taken over the rows just replaced
        if (!pk.live) S.ck->save(S.cur, m.stream());   // the state is a checkpoint's again: this slot's own from here
        L = pk.n;
        fprintf(stderr, "g9-server: slot %d: Muse Glimmer: %d tokens of the prompt copied from slot %d (%s) in %.1f ms\n", self, n, pk.slot,
                pk.live ? "its live state" : "its checkpoint there", std::chrono::duration<double, std::milli>(clk::now() - ta).count());
        return true;
    }

    g9share::Mode pfx_mode_ = g9share::Mode::off;   // G9_GL_PREFIX_SHARE
    int pfx_min_ = 512;                             // G9_GL_PREFIX_SHARE_MIN
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Glimmer> m_;
    std::unique_ptr<DFlash2Drafter> dft_;    // its weights and buffers serve every slot (S.dctx: a context each)
    std::shared_ptr<NgramPools> pools_ = std::make_shared<NgramPools>();
    std::shared_ptr<RepoNgramIndex> repo_idx_;   // every slot's text (host RAM, made at the first token)
    std::deque<Slot> S_;
    std::unique_ptr<ConvArchive> arch_[2];
    size_t part_bytes_ = 0;                  // a checkpoint's bytes on card 0
    int ck_min_ = 512;                       // G9_GL_CKPT_MIN
    int n_ctx_, dev_ = 0;
    int at_ = 0;                             // the active slot (use())
    bool defer_tap_ = false;                 // a pass's taps are not ingested by the pass
    const bool lk_on_ = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
    const int spec_mode_ = getenv("G9_GL_SPEC") ? atoi(getenv("G9_GL_SPEC")) : 2;
    const bool learn_ = spec_mode_ >= 1 && lk_on_;   // the n-gram tables are fed (and asked)
    const double share_ = std::min(0.95, std::max(0.0, getenv("G9_DECODE_SHARE") ? atof(getenv("G9_DECODE_SHARE")) : 0.5));
    double owed_ = 0;                        // decode time owed for reading time spent, ms
    clk::time_point mark_;
    GlLookGate gate_;                        // cycle()'s: lookup vs DFlash-2 (its back-off is the slot's: Slot::cool, streak)
    GlDflCtl ctl_;                           // how many of DFlash-2's drafts to verify
    GlTreeCfg tree_cfg_;                     // G9_GL_TREE / G9_GL_HYBRID_TREE
    const bool batch_spec_ = !getenv("G9_GL_BATCH_SPEC") || atoi(getenv("G9_GL_BATCH_SPEC")) != 0;   // drafts in shared passes
    const bool slot_spec_ = !getenv("G9_GL_SLOT_SPEC") || atoi(getenv("G9_GL_SLOT_SPEC")) != 0;      // DFlash-2 for two replies at once
    const int batch_cols_ = std::max(1, std::min(Glimmer::BMAX, getenv("G9_GL_BATCH_COLS") ? atoi(getenv("G9_GL_BATCH_COLS")) : 12));
    DraftSwitch duo_;                        // two replies: 0 the shared pass, 1 DFlash-2's drafts besides; tokens a ms of both
    int duo_id_[2] = {-1, -1};               // the requests it is about (LiveSlot::id_task)
    int k_ = 0;                              // rows_in: logits a row in ki_ / kv_ (0: argmax in ids_)
    std::vector<int32_t> ids_, ki_;
    std::vector<float> kv_, lg_;
    uint64_t tick_ = 0;
    std::mutex qm_;
    std::condition_variable qcv_;
    std::deque<std::shared_ptr<Job>> q_;
    std::atomic<bool> stop_{false};
    std::thread th_;                         // last: it uses all of the above
};

// --mmproj with a Muse Glimmer projector (clip.vision.projector_type muse-glimmer-1.5): GlimmerVisionEncoder, its tower on the home
// card (glimmer_vision_gpu.inc; the CPU when the card has no room) or all of it on the CPU: G9_VISION_GPU=1 or auto the card, 0
// the CPU, unset the card on gfx900 and the CPU elsewhere. An image takes at most G9_GL_IMAGE_MAX_TOKENS rows (else
// G9_VISION_MAX_TOKENS, the other models' name for it). An encoder cache keyed by the image file's SHA-256
// (G9_GL_VCACHE_MB, default 1024: Claude Code sends every image of a chat with every turn). Encoding is serialised (each call
// already uses every OpenMP thread, or the card) under a lock of its own, so a cached image never waits for it.
struct GlimmerImages {
    std::unique_ptr<g9::GlimmerVisionEncoder> enc;
    std::mutex mu, enc_mu;   // the cache's; the encoder's (taken first)
    struct Ent { std::shared_ptr<const std::vector<float>> rows; int n = 0; };
    std::list<std::string> lru;
    std::unordered_map<std::string, std::pair<Ent, std::list<std::string>::iterator>> cache;
    size_t held = 0, cap = (size_t) (getenv("G9_GL_VCACHE_MB") ? std::max(0, atoi(getenv("G9_GL_VCACHE_MB"))) : 1024) << 20;

    explicit GlimmerImages(const std::string & path) {
        g9::GlimmerVisionEncoder::Options o;
        if (const char * e = getenv("G9_GL_VTHREADS")) o.n_threads = atoi(e);
        const char * mt = getenv("G9_GL_IMAGE_MAX_TOKENS");
        if (!mt || !*mt) mt = getenv("G9_VISION_MAX_TOKENS");
        if (mt && atoi(mt) > 0) o.max_tokens = std::max(16, std::min(4096, atoi(mt)));
        enc = std::make_unique<g9::GlimmerVisionEncoder>(path, o);
        std::string where = "CPU";
        const char * ts = getenv("G9_TSPLIT");
        const int dev = ts && *ts ? atoi(ts) : 0;
        if (want_gpu(dev)) {   // made after the engine: the first card's room is what is left
            where = "";
            if (enc->enable_gpu(dev, where)) where = "GPU: " + where;
            else where = "CPU, as the GPU encoder is not possible: " + where;
        }
        fprintf(stderr, "g9-server: Muse Glimmer vision: %s (%zu tensors, %.2f GB, %s, at most %d rows an image)\n", path.c_str(),
                enc->n_tensors_bound(), enc->weight_bytes() / 1e9, where.c_str(), o.max_tokens);
    }
    // G9_VISION_GPU: 0 no, 1 / auto yes, unset: on gfx900 (probed directly on the selected card)
    static bool want_gpu(int dev) {
        if (const char * e = getenv("G9_VISION_GPU"); e && *e) return !strcmp(e, "auto") || atoi(e) != 0;
        hipDeviceProp_t p;
        return hipGetDeviceProperties(&p, dev) == hipSuccess && strncmp(p.gcnArchName, "gfx900", 6) == 0;
    }
    static bool is_glimmer(const std::string & mmproj) {
        const std::string t = g9::GlimmerVisionEncoder::probe_projector_type(mmproj);
        return t == "muse-glimmer-1.5" || t == "muse-glimmer";
    }
    // a content part (image_url / input_image / image, OpenAI or converted Anthropic) -> the file's bytes
    static std::string part_bytes(const json & part) {
        const std::string type = part.value("type", "");
        if (type == "video" || type == "video_url" || type == "input_video")
            throw std::invalid_argument("video input is not supported for Muse Glimmer yet (images only)");
        std::string url;
        auto from = [&](const json & v) {
            if (v.is_string()) url = v.get<std::string>();
            else if (v.is_object() && v.contains("url") && v["url"].is_string()) url = v["url"].get<std::string>();
        };
        if (part.contains("image_url")) from(part["image_url"]);
        else if (part.contains("image")) from(part["image"]);
        else if (part.contains("url")) from(part["url"]);
        if (url.empty() && part.contains("source") && part["source"].is_object() && part["source"].contains("data"))
            return b64_decode(part["source"]["data"].get<std::string>());
        const size_t comma = url.find(',');
        if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
            throw std::invalid_argument("image_url: only base64 data: URLs are supported");
        return b64_decode(url.substr(comma + 1));
    }
    // the rows of an image file (cached), its SHA-256; hit: from the cache
    Ent rows(const std::string & file, std::string & id, bool & hit, double & ms) {
        id = hash_sha256_hex(file.data(), file.size());
        ms = 0;
        const auto cached = [&](Ent & e) {
            std::lock_guard<std::mutex> lk(mu);
            const auto it = cache.find(id);
            if (it == cache.end()) return false;
            lru.splice(lru.begin(), lru, it->second.second);
            e = it->second.first;
            return true;
        };
        Ent e;
        if ((hit = cached(e))) return e;
        // the size its header gives, before the pixels get memory
        int w = 0, h = 0, ch = 0;
        const auto bad = [] { return std::invalid_argument(std::string("cannot decode an image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown format")); };
        if (file.size() > (size_t) INT_MAX) throw std::invalid_argument("cannot decode an image: the file is too large");
        if (!stbi_info_from_memory((const unsigned char *) file.data(), (int) file.size(), &w, &h, &ch)) throw bad();
        if (w < 1 || h < 1 || w > 16384 || h > 16384 || (int64_t) w * h > 100000000)
            throw std::invalid_argument("an image of " + std::to_string(w) + " x " + std::to_string(h) + " pixels is too large (at most 16384 a side, 100 million in all)");
        std::lock_guard<std::mutex> el(enc_mu);
        if ((hit = cached(e))) return e;   // another request encoded it while this one waited
        unsigned char * px = stbi_load_from_memory((const unsigned char *) file.data(), (int) file.size(), &w, &h, &ch, 3);
        if (!px) throw bad();
        const auto t0 = clk::now();
        g9::GlimmerVisionOutput o;
        try { o = enc->encode_rgb(px, w, h); } catch (...) { stbi_image_free(px); throw; }
        stbi_image_free(px);
        ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        e.n = o.n_tokens;
        e.rows = std::make_shared<const std::vector<float>>(std::move(o.embd));
        fprintf(stderr, "g9-server: Muse Glimmer image %dx%d -> %dx%d px, %d rows (%dx%d), encoded in %.0f ms (%s)\n", w, h, o.in_w, o.in_h, o.n_tokens, o.nx, o.ny, ms, o.gpu ? "GPU" : "CPU");
        const size_t b = e.rows->size() * 4;
        std::lock_guard<std::mutex> lk(mu);
        if (cap > 0 && b <= cap) {
            lru.push_front(id);
            cache[id] = {e, lru.begin()};
            held += b;
            while (held > cap && !lru.empty()) {
                auto it = cache.find(lru.back());
                held -= it->second.first.rows->size() * 4;
                cache.erase(it);
                lru.pop_back();
            }
        }
        return e;
    }
};
