// g9-gen MODEL.gguf [-p PROMPT] [--chat] [--no-think] [-n N] [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--show-prompt]
//                 [--chat-template TEXT|FILE|chatml | --chat-template-file F] [--chat-template-kwargs JSON]
// Generate text with our engine (plain decode graph). --chat wraps PROMPT as a user turn with the model's template, or the one given.
// Prints prefill and decode speed (prefill is token-at-a-time until the prefill GEMM lands).
// Parity checks: --check-n (check passes of every width against decode(), bit for bit) with G9_LOGIT_HASH=1 (one hash of the decode() logits: Qwen,
// NemoChonk, Muse Glimmer); --mtp with G9_MTP_VERIFY_CHECK=1 (Qwen: a hash of the logits of the real MTP check passes) or 2 (also runs a wrong
// proposal before each of the first 4 passes and drops it: the hash must stay the one of 1).
#include "gguf_file.h"
#include "config.h"
#include "qwen35.h"
#include "../src/models/qwen4-35b-a3b/qwen4_tree_runner.h"
#include "inkling.h"
#include "gemma4.h"
#include "glimmer.h"
#include "glimmer_chat.h"
#include "../src/models/muse-glimmer/dflash2.h"
#include "flint.h"
#include "flint_spec.h"
#include "nemochonk.h"
#include "cascade.h"
#include "text.h"
#include "fit.h"
#include "cards.h"
#include "mtp_head.h"
#include "spec_ctl.h"
#include "ngram_pool.h"
#include "dfl_ctl.h"
#include "vision.h"
#include "chat.h"
#include <fstream>
#include <memory>
#include <optional>
#include <sys/stat.h>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstdlib>

using namespace g9;
using clk = std::chrono::steady_clock;

// --check-pf: decode() logits of every prompt position vs the batched prefill's (Qwen: prefill(all_logits); Inkling:
// forward(all) chunks): mean / max KLD(decode || prefill) and the same-top-1 share. Different arithmetic (fp16 GEMM vs
// q8_1 matvecs), so not bit for bit: a broken prefill kernel shows as a KLD far above the calibrated level.
static int check_pf(const std::vector<std::vector<float>> & la, const std::vector<float> & all, int V) {
    double s = 0, mx = 0; int same = 0;
    const int P = (int) la.size();
    for (int j = 0; j < P; ++j) {
        const float * a = la[j].data(), * b = all.data() + (size_t) j * V;
        double ma = -1e30, mb = -1e30; int ia = 0, ib = 0;
        for (int v = 0; v < V; ++v) { if (a[v] > ma) { ma = a[v]; ia = v; } if (b[v] > mb) { mb = b[v]; ib = v; } }
        double za = 0, zb = 0;
        for (int v = 0; v < V; ++v) { za += std::exp(a[v] - ma); zb += std::exp(b[v] - mb); }
        const double la_ = std::log(za), lb_ = std::log(zb);
        double k = 0;
        for (int v = 0; v < V; ++v) {
            const double pa = a[v] - ma - la_, pb = b[v] - mb - lb_;
            k += std::exp(pa) * (pa - pb);
        }
        if (!std::isfinite(k)) k = 1e30;
        s += k; mx = std::max(mx, k); same += ia == ib;
    }
    const double mean = P ? s / P : 1e30, top = P ? 100.0 * same / P : 0;
    // a sanity check, not a quality gate: decode (mv, f32 activations) and batched prefill (MMQ, q8_1 activations) differ by
    // quantisation noise (Qwen4 UD-Q4_K_XL unsliced: mean 0.031, same top 89.8 %; a 20-layer Qwen3.8 slice: 0.10, 67.7 %).
    // A wrong layout or a broken kernel gives garbage, far past these bounds. Quality is the KLD gate in tests/.
    const bool ok = P > 0 && mean <= 0.25 && top >= 50.0;
    printf("check-pf: %d positions, mean KLD %.6f, max %.6f, same top %.1f %% -> %s\n", P, mean, mx, top, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// the cards of the split variable that is set (Muse Glimmer: G9_TSPLIT only); none: one card, the current one
static std::vector<int> split_cards(bool glimmer) {
    const auto set = [](const char * v) { const char * e = getenv(v); return e && *e ? e : nullptr; };
    if (const char * e = set("G9_TSPLIT")) return parse_card_list("G9_TSPLIT", e, 0, true);
    if (glimmer) return {};
    if (const char * e = set("G9_RSPLIT")) return parse_card_list("G9_RSPLIT", e, 0, true);
    if (const char * e = set("G9_SPLIT")) return parse_pipeline_spec(e, 0, true).devs;
    return {};
}
static void print_vram(const std::vector<int> & devs) {   // a line for each card in use
    if (devs.empty()) print_vram_use("g9-gen"); else print_vram_use("g9-gen", devs);
}

static bool g_check_copy = false;   // --check-copy: Glimmer's copy_seq, a prefix from another slot, vs that slot

// the tokens after the latest earlier occurrence of the last k (4 .. 2) tokens of h, at most nmax (prompt lookup)
static int glimmer_lookup(const std::vector<int32_t> & h, int32_t * out, int nmax) {
    const int n = (int) h.size();
    for (int k = std::min(4, n - 1); k >= 2; --k)
        for (int i = n - k - 1; i >= 0; --i) {
            int q = 0;
            while (q < k && h[i + q] == h[n - k + q]) ++q;
            if (q < k) continue;
            int c = 0;
            while (c < nmax && i + k + c < n) { out[c] = h[i + k + c]; ++c; }
            if (c > 0) return c;
        }
    return 0;
}

// Muse Glimmer: plain decode (sampler), --lookup and / or --dflash-file F (prompt-lookup drafts, else DFlash-2's, as many as
// GlDflCtl picks (G9_GL_DFL_ADAPT=0: all), verified by forward_n: a draft is kept while it is the token greedy decoding, or with
// --temp the sampler's own draw for that place, gives; so the text is plain decoding's of the same --seed), --check-n (forward_n passes of every width vs decode, bit for bit),
// --check-pf (decode vs batched prefill, KLD), --pp N (prefill bench). Ends at <|eot|> / <|end_of_text|>, never <|eom|>.
static int run_glimmer(GGUFFile & f, const GlimmerConfig & gc, Text & tx, const std::vector<int32_t> & toks, const std::string & prompt,
                       const char * path, bool chat, bool pfile, int n_gen, int n_ctx, SamplerParams sp, bool check_n, bool check_pf_, int pp,
                       bool lookup, const std::string & dflash, int dfl_n_max, const std::string & kv_arg, bool unsupported) {
    if (unsupported) { fprintf(stderr, "g9-gen: Muse Glimmer runs plain decode, --lookup, --dflash-file, --kv, --check-n, --check-pf, --check-copy and --pp (no --batch, --depth, --image)\n"); return 1; }
    auto is_end = [](int32_t t) { return t == glimmer::tok::kEot || t == glimmer::tok::kEos; };
    try {
        GlimmerOptions go;
        go.n_ctx = std::max(n_ctx, (int) toks.size() + n_gen + Glimmer::NMAX);
        go.kv_type = fit_glimmer_kv(kv_arg);
        if (g_check_copy) go.n_slots = 2;
        if (pp > 0) go.n_ctx = std::max(go.n_ctx, pp + 64);
        if (!dflash.empty()) {   // the drafter beside the model on the home card
            struct stat sd;
            if (stat(dflash.c_str(), &sd) != 0) { fprintf(stderr, "g9-gen: cannot read %s\n", dflash.c_str()); return 1; }
            fit_extra = (size_t) sd.st_size + DFlash2Drafter::scratch_bytes(gc.n_vocab) + (size_t) go.n_slots * DFlash2Ctx::bytes() + ((size_t) 64 << 20);
        }
        go.n_ctx = fit_glimmer_ctx(f, gc, go.prefill_chunk, dflash.empty() ? 0 : dfl2::NTAP, go.n_ctx, true, go.n_slots, path, (int) go.kv_type);
        Glimmer m(f, gc, go);
        const std::vector<int> devs = split_cards(true);
        G9_CK(hipSetDevice(m.home_device()));
        std::unique_ptr<DFlash2Drafter> dft;
        DFlash2Ctx dctx;
        bool defer_tap = false;
        if (!dflash.empty()) {
            DFlash2Target tg;
            tg.embed = DFlash2Target::embed_from(f, f.at("token_embd.weight"));
            tg.lm_head = [&m](const float * h, const void * hq8, int rows, float * lg, int64_t ld, hipStream_t st) { m.lm_head_raw(h, hq8, rows, lg, ld, st); };
            // the drafter splits over two cards at most; with more it runs on the home card and takes the target's lm head whole (lm_head_raw)
            if (m.tsplit() && m.lm_split() && devs.size() == 2) {
                tg.peer.dev0 = m.home_device();
                tg.peer.dev1 = m.peer_device();
                tg.peer.st1 = m.peer_stream();
                tg.peer.lm_split = true;
                tg.peer.v_loc0 = m.lm_local_vocab(0);
                tg.peer.v_loc1 = m.lm_local_vocab(1);
                tg.peer.v_off1 = m.lm_vocab_off(1);
                tg.peer.ts_sum = [&m](int r, float * x, size_t n, hipStream_t s) { m.ts_sum_rank(r, x, n, s); };
                tg.peer.ts_next_slot = [&m](int r) {
                    GlTsSlot gs = m.ts_next_slot(r);
                    return DflTsSlot{gs.mine, gs.other, gs.f_mine, gs.f_other, gs.err, gs.limit, gs.seq};
                };
                tg.peer.ts_exec = [&m](const std::function<void()> & f0, const std::function<void()> & f1) { m.ts_exec(f0, f1); };
                tg.peer.lm_head_local = [&m](int r, const float * h, const void * hq8, int rows, float * lg, int64_t ld, hipStream_t st) { m.lm_head_local(r, h, hq8, rows, lg, ld, st); };
                if (m.lm_w4_ok())
                    tg.peer.lm_head_local_y = [&m](int r, const uint32_t * ylg, int rows, float * lg, int64_t ld, hipStream_t st) { m.lm_head_local_y(r, ylg, rows, lg, ld, st); };
                tg.peer.tap_buffer_rank = [&m](int r) { return m.tap_buffer_rank(r); };
            }
            DFlash2Drafter::Opts op;
            op.n_max = std::max(1, std::min(dfl2::P, dfl_n_max));
            dft = std::make_unique<DFlash2Drafter>(dflash, m.n_vocab(), tg, m.stream(), op);
            if (!getenv("G9_DFL_GEMM") || atoi(getenv("G9_DFL_GEMM")) != 0) dft->set_gemm(m.gemm_ptr());
            if (dft->tsplit()) m.set_tap_both(true);
            m.set_tap_layers(std::vector<int>(dft->taps(), dft->taps() + dfl2::NTAP));
            if (dft->tsplit())
                m.set_on_tap_rank([&](int r, const float * rows, int n, int pos0) { if (!defer_tap) dft->ingest_rank(r, dctx, rows, n, pos0); });
            else
                m.on_tap = [&](const float * rows, int n, int pos0) { if (!defer_tap) dft->ingest(dctx, rows, n, pos0); };
            fprintf(stderr, "g9-gen: DFlash-2 drafter %s, up to %d drafts a cycle%s\n", dflash.c_str(), op.n_max, dft->tsplit() ? " (tensor-split)" : "");
        }
        print_vram(devs);
        const int V = m.n_vocab();
        if (pp > 0) {   // prefill bench: random tokens, a warm-up then 2 timed runs
            std::vector<int32_t> r(pp);
            uint32_t s = 12345;
            for (auto & t : r) { s = s * 1664525u + 1013904223u; t = (int32_t) (s % 100000u) + 1000; }
            for (int it = 0; it < 3; ++it) {
                m.reset();
                auto t0 = clk::now();
                m.prefill(r.data(), pp);
                G9_CK(hipStreamSynchronize(m.stream()));
                const double dt = std::chrono::duration<double>(clk::now() - t0).count();
                if (it) fprintf(stderr, "pp %d: %.2f s (%.1f tok/s)\n", pp, dt, pp / dt);
            }
            return 0;
        }
        if (check_pf_) {
            std::vector<std::vector<float>> la;
            std::vector<float> row(V), all(toks.size() * (size_t) V);
            for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
            m.reset();
            m.prefill(toks.data(), (int) toks.size(), all.data());
            return check_pf(la, all, V);
        }
        if (check_n) {
            // decode() logits of the prompt and of n greedy tokens after it, then the same tokens through forward_n passes of every width
            // NMAX .. 1 with alternating partial commits, logits compared bit for bit. Up to WHOLE tokens all are checked from position 0
            // on; of a longer prompt (its logits would fill the host's RAM) the last ones are, the rest read by the batched prefill
            constexpr int WHOLE = 4096;
            const int P = (int) toks.size(), ng = std::max(1, n_gen);
            if (P < 1) { fprintf(stderr, "g9-gen: --check-n needs a prompt\n"); return 1; }
            const int tail = P + ng <= WHOLE ? P : std::min(P, std::max(1, std::max(m.pchunk(), Glimmer::NMAX) - ng));
            const int base = P - tail, n = tail + (base ? std::min(ng, std::max(m.pchunk(), Glimmer::NMAX) - tail) : ng);
            defer_tap = true;   // the passes are not one sequence: nothing for a drafter to read
            if (base) m.prefill(toks.data(), base);
            std::vector<int32_t> seq(toks.begin() + base, toks.end());
            std::vector<std::vector<float>> la;
            std::vector<float> row(V);
            for (int i = 0; i < n; ++i) {
                m.decode(seq[i]);
                m.logits_to_host(row.data());
                la.push_back(row);
                if ((int) seq.size() < n && i + 1 == (int) seq.size()) seq.push_back((int32_t) (std::max_element(row.begin(), row.end()) - row.begin()));
            }
            const char * logit_hash = getenv("G9_LOGIT_HASH");
            if (logit_hash && !strcmp(logit_hash, "1")) {   // as for Qwen: the same prompt with other flags or another build must print the same number
                uint64_t h = 1469598103934665603ull;
                for (auto & r : la) for (float x : r) { uint32_t u; memcpy(&u, &x, 4); h = (h ^ u) * 1099511628211ull; }
                printf("decode logits: %zu rows, hash %016llx\n", la.size(), (unsigned long long) h);
            }
            if (base) m.set_n_past(base); else m.reset();   // at most a prefill chunk back: the sliding-window rows are still held
            int it = 0, bad = 0, cols = 0;
            double md = 0;
            for (int s = 0; s < n;) {
                const int w = std::min(Glimmer::NMAX - it % Glimmer::NMAX, n - s);   // NMAX, NMAX - 1, .. 1, NMAX, ..
                m.forward_n(&seq[s], w);
                for (int i = 0; i < w; ++i, ++cols) {
                    m.row_to_host(m.logits_n(i), row.data());
                    const std::vector<float> & want = la[s + i];
                    if (!memcmp(row.data(), want.data(), (size_t) V * sizeof(float))) continue;
                    if (!bad++) fprintf(stderr, "check-n: first difference at position %d (column %d of a pass of %d)\n", base + s + i, i, w);
                    for (int v = 0; v < V; ++v) md = std::max(md, (double) std::fabs(row[v] - want[v]));
                }
                const int a = (it++ & 1) ? std::max(1, w / 2) : w;
                m.commit(a);
                s += a;
            }
            fprintf(stderr, "check-n: positions %d .. %d, %d passes\n", base, base + n - 1, it);
            printf("check-n: %d of %d columns differ from decode() (max |diff| %.3g) -> %s\n", bad, cols, md, bad ? "FAIL" : "PASS");
            return bad ? 1 : 0;
        }
        if (g_check_copy) {
            // Slot 0 reads the prompt up to a cut and goes on by decode() over its last K tokens: the reference rows.
            // Slot 1 then takes the prefix from it (copy_seq; slot 0 is K tokens further by then, so its rings are taken
            // as they are and wound back) and decodes the same K tokens. The global layers' rows [0, cut) must be slot 0's
            // bytes on every card, and every logit row behind them too.
            const int N = (int) toks.size(), K = std::max(2, std::min({16, n_gen, N / 2}));
            if (N < 8) { fprintf(stderr, "g9-gen: --check-copy needs a prompt of 8+ tokens\n"); return 1; }
            const int cut = N - K;
            std::vector<float> row(V);
            std::vector<std::vector<float>> ref;
            m.set_slot(0);
            m.prefill(toks.data(), cut);
            for (int i = cut; i < N; ++i) { m.decode(toks[i]); m.logits_to_host(row.data()); ref.push_back(row); }
            if (cut < m.min_rewind()) { fprintf(stderr, "check-copy: the sliding-window rings cannot go back %d tokens here: use a smaller -n\n", K); return 1; }
            auto rows_of = [&](int sl) {   // rows [0, cut) of the global layers, card by card
                std::vector<uint8_t> h;
                m.set_slot(sl);
                for (int k = 0; k < 2; ++k) {
                    const hipStream_t def_st = k ? m.peer_stream() : m.stream();
                    size_t at = h.size(), all = 0;
                    const auto rg = m.seq_regions(k, cut);
                    for (auto & r : rg) all += r.bytes;
                    h.resize(at + all);
                    for (auto & r : rg) { G9_CK(hipMemcpyAsync(h.data() + at, r.dev, r.bytes, hipMemcpyDeviceToHost, r.s ? r.s : def_st)); at += r.bytes; }
                    if (all) {
                        if (def_st) G9_CK(hipStreamSynchronize(def_st));
                        for (auto & r : rg) if (r.s && r.s != def_st) G9_CK(hipStreamSynchronize(r.s));
                    }
                }
                return h;
            };
            m.set_slot(1);
            const auto t0 = clk::now();
            m.copy_seq(0, cut);
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            int bad = 0;
            double md = 0;
            if (m.n_past() != cut || m.n_past_of(0) != N) { ++bad; fprintf(stderr, "check-copy: n_past %d and %d, expected %d and %d\n", m.n_past(), m.n_past_of(0), cut, N); }
            const std::vector<uint8_t> r0 = rows_of(0), r1 = rows_of(1);   // set_slot(1) last: slot 1 goes on
            size_t rows_bad = 0;
            for (size_t i = 0; i < r0.size(); ++i) rows_bad += r0[i] != r1[i];
            if (r0.empty() || r0.size() != r1.size() || rows_bad) { ++bad; fprintf(stderr, "check-copy: %zu of %zu bytes of the copied rows DIFFER\n", rows_bad, r0.size()); }
            for (int i = cut; i < N; ++i) {
                m.decode(toks[i]);
                m.logits_to_host(row.data());
                const std::vector<float> & rf = ref[(size_t) (i - cut)];
                if (memcmp(row.data(), rf.data(), (size_t) V * 4)) {
                    ++bad;
                    double d = 0;
                    for (int v = 0; v < V; ++v) d = std::max(d, (double) fabsf(row[v] - rf[v]));
                    md = std::max(md, d);
                    fprintf(stderr, "check-copy: token %d: logits DIFFER (max |diff| %.3g)\n", i, d);
                }
            }
            fprintf(stderr, "check-copy: %d tokens copied in %.1f ms (%.0f MB of rows), then %d decoded: %zu row bytes and %d logit rows compared, max |diff| %.3g -> %s\n",
                    cut, ms, r0.size() / 1048576.0, K, r0.size(), K, md, bad ? "FAIL" : "PASS");
            return bad ? 2 : 0;
        }
        Sampler smp(sp, V);
        const int tkK = smp.topk_needed();
        std::vector<float> lg(tkK > 0 ? 0 : V);
        std::vector<int32_t> ki((size_t) Glimmer::NMAX * tkK);   // a row a column of a verify
        std::vector<float> kv((size_t) Glimmer::NMAX * tkK);
        auto t0 = clk::now();
        const int ntok = (int) toks.size();
        if (dft && ntok > dfl2::CAP) {
            const int ch = m.pchunk();
            for (int a = 0; a < ntok; a += ch) {
                const int cnt = std::min(ch, ntok - a);
                m.set_tap_enabled(a + cnt > ntok - dfl2::CAP);
                m.prefill(toks.data() + a, cnt);
            }
            m.set_tap_enabled(true);
        } else {
            m.prefill(toks.data(), ntok);
        }
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
        int32_t first_tok = -1;
        if (tkK == 1) m.argmax_rows(1, &first_tok);
        else if (tkK > 1) { m.topk_rows(m.logits_n(0), 1, tkK, ki.data(), kv.data()); first_tok = smp.sample_topk(ki.data(), kv.data(), tkK); }
        else { m.logits_to_host(lg.data()); first_tok = smp.sample(lg.data()); }
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        int n = 0;
        long cycles = 0, drafted = 0, accepted = 0, c_lk = 0, c_dfl = 0, a_lk = 0, a_dfl = 0;
        double dfl_ms = 0;
        GlDflCtl ctl;
        GlDraftLen dlen;
        GlDraftWorth dworth;
        const bool use_dlen = ctl.on && GlDraftLen::enabled();
        const bool use_dworth = ctl.on && GlDraftWorth::enabled();
        if (lookup || dft) {   // pending token + drafts (lookup first, else DFlash-2) through forward_n; keep the agreed ones
            std::vector<int32_t> hist(toks.begin(), toks.end());
            int32_t pend = first_tok;
            std::vector<int32_t> in(Glimmer::NMAX), ids(Glimmer::NMAX);
            int32_t dd[dfl2::P];
            float conf[dfl2::P];
            smp.accept(pend);
            while (n < n_gen && !is_end(pend)) {
                printf("%s", tx.piece(pend).c_str()); fflush(stdout); ++n;
                hist.push_back(pend);
                const int room = std::min({Glimmer::NMAX - 1, n_gen - n, m.n_ctx() - m.n_past() - 2});
                in[0] = pend;
                int nd = room > 0 && lookup ? glimmer_lookup(hist, in.data() + 1, room) : 0, src = nd > 0 ? 1 : 0, ask = 0;
                double t_draft = 0;
                if (nd == 0 && dft && room > 0 && dctx.hi == m.n_past() && (!use_dworth || dworth.draft())) {
                    ask = use_dlen ? std::min(room, dlen.next()) : room;
                    const auto ta = clk::now();
                    nd = std::min(ask, dft->draft(dctx, pend, m.n_past(), dd, conf, ask));
                    t_draft = std::chrono::duration<double, std::milli>(clk::now() - ta).count();
                    dfl_ms += t_draft;
                    nd = ctl.pick(conf, std::min(room, nd));
                    std::copy(dd, dd + nd, in.begin() + 1);
                    src = nd > 0 ? 2 : 0;
                }
                defer_tap = (dft != nullptr);
                const auto tv = clk::now();
                m.forward_n(in.data(), 1 + nd);
                int a = 0;   // drafts 0 .. a - 1 verified; an end token is never one of them, it is `next`
                int32_t next;
                if (tkK == 1) {
                    m.argmax_rows(1 + nd, ids.data());
                    while (a < nd && ids[a] == in[1 + a] && !is_end(ids[a])) ++a;
                    next = ids[a];
                    for (int j = 0; j <= a; ++j) smp.accept(ids[j]);
                } else {
                    if (tkK > 1) m.topk_rows(m.logits_n(0), 1 + nd, tkK, ki.data(), kv.data());
                    for (;; ++a) {
                        if (tkK > 1) next = smp.sample_topk(&ki[(size_t) a * tkK], &kv[(size_t) a * tkK], tkK);
                        else { m.row_to_host(m.logits_n(a), lg.data()); next = smp.sample(lg.data()); }
                        smp.accept(next);
                        if (a >= nd || next != in[1 + a] || is_end(next)) break;
                    }
                }
                const double t_ver = std::chrono::duration<double, std::milli>(clk::now() - tv).count();
                if (src == 2) {
                    ctl.observe((float) t_draft, (float) t_ver, nd, a, conf);
                    if (use_dlen) dlen.seen(ask, a);
                    if (use_dworth) dworth.observe_draft(a, t_draft, t_ver, ctl.tv(0) * 0.85, true);
                } else if (src == 0 && use_dworth) {
                    dworth.observe_plain(t_ver);
                }
                m.commit(1 + a);
                defer_tap = false;
                if (dft) dft->ingest(dctx, m.tap_buffer(), 1 + a, m.tap_pos0());
                ++cycles; drafted += nd; accepted += a;
                if (src == 1) { ++c_lk; a_lk += a; } else if (src == 2) { ++c_dfl; a_dfl += a; }
                for (int j = 0; j < a; ++j) {
                    printf("%s", tx.piece(in[1 + j]).c_str()); fflush(stdout); ++n;
                    hist.push_back(in[1 + j]);
                }
                pend = next;
            }
        } else {
            int32_t t = first_tok;
            for (; n < n_gen; ++n) {
                smp.accept(t);
                if (is_end(t)) break;
                printf("%s", tx.piece(t).c_str());
                fflush(stdout);
                if (n + 1 >= n_gen) { ++n; break; }
                m.decode(t);
                if (tkK == 1) m.argmax_rows(1, &t);
                else if (tkK > 1) { m.topk_rows(m.logits_n(0), 1, tkK, ki.data(), kv.data()); t = smp.sample_topk(ki.data(), kv.data(), tkK); }
                else { m.logits_to_host(lg.data()); t = smp.sample(lg.data()); }
            }
        }
        auto t2 = clk::now();
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
                toks.size() / tp, n, tg, n / tg);
        if (lookup || dft) fprintf(stderr, "spec: %ld passes, %ld drafts, %ld accepted (%.2f tokens a pass); lookup %ld passes %ld kept, "
                                   "DFlash-2 %ld passes %ld kept (%.2f ms a draft)\n", cycles, drafted, accepted, cycles ? (double) n / cycles : 0.0,
                                   c_lk, a_lk, c_dfl, a_dfl, c_dfl ? dfl_ms / c_dfl : 0.0);
        if (c_dfl > 0 && ctl.on)
            fprintf(stderr, "spec: DFlash-2 passes by drafts verified: 3: %ld, 5: %ld, 7: %ld, 11: %ld, 15: %ld; verify %.1f / %.1f / %.1f / %.1f / %.1f ms, "
                            "draft %.1f ms, confidence x %.2f\n", ctl.picked[0], ctl.picked[1], ctl.picked[2], ctl.picked[3], ctl.picked[4],
                    ctl.tv(0), ctl.tv(1), ctl.tv(2), ctl.tv(3), ctl.tv(4), ctl.td, ctl.cal);
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-gen MODEL.gguf [-p PROMPT] [--chat] [--no-think] [-n N] [--temp T] ...\n"); return 1; }
    std::string prompt = "The capital of France is";
    bool chat = false, think = true, show = false;
    int n_gen = 128, n_ctx = 4096, mtp_d = -1;   // -1: not given (the head file's depth, else off); -2: --mtp auto
    bool check_n = false, check_tree = false, tree_bench = false, check_pf_ = false;
    float mtp_gap = -1;
    int draft_vocab = -1;
    std::string mtp_file, image, mmproj, dflash;
    int depth = 0, pp = 0, batch = 0;
    bool pipe = false;
    std::string kv_arg;
    bool kv_q8 = false, kv_host = false, pfile = false, lookup = false;
    int dfl_n_max = 15;
    SamplerParams sp;
    std::optional<std::string> tmpl, tmpl_file, tmpl_kwargs;   // --chat-template, --chat-template-file, --chat-template-kwargs
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "-p") prompt = next();
        else if (a == "-f") {   // the prompt from a file (long contexts: argv caps an argument at 128 KB)
            std::ifstream fp(next(), std::ios::binary);
            if (!fp) { fprintf(stderr, "g9-gen: cannot read the prompt file\n"); return 1; }
            std::stringstream ss; ss << fp.rdbuf(); prompt = ss.str(); pfile = true;
        }
        else if (a == "--kv-host") kv_host = true;   // qwen4exp: K / V in host RAM, a VRAM cache of the selected blocks
        else if (a == "--chat") chat = true;
        else if (a == "--no-think") think = false;
        else if (a == "--chat-template" || a == "--chat-template-file" || a == "--chat-template-kwargs") {   // as g9-server's
            if (i + 1 >= argc) { fprintf(stderr, "g9-gen: %s needs a value\n", a.c_str()); return 1; }
            (a == "--chat-template" ? tmpl : a == "--chat-template-file" ? tmpl_file : tmpl_kwargs) = next();
        }
        else if (a == "--show-prompt") show = true;
        else if (a == "-n") n_gen = std::stoi(next());
        else if (a == "--mtp") { const std::string v = next(); mtp_d = v == "auto" ? -2 : std::stoi(v); }   // MTP draft depth 1..4 (greedy)
        else if (a == "--mtp-gap") mtp_gap = std::stof(next());       // adaptive depth (as G9_MTP_GAP)
        else if (a == "--draft-vocab") draft_vocab = std::stoi(next());   // the draft lm_head scores ids 0 .. N - 1 (as G9_MTP_VOCAB)
        else if (a == "--check-n") check_n = true;
        else if (a == "--check-tree") check_tree = true;   // Qwen4: verify_tree / commit_tree vs decode(), bit for bit
        else if (a == "--tree-bench") tree_bench = true;   // Qwen4: paired linear vs graphed-tree A/B benchmark (MTP or DFlash-2)
        else if (a == "--check-pf") check_pf_ = true;   // decode vs batched prefill logits (KLD), every prompt position
        else if (a == "--check-copy") g_check_copy = true;   // Muse Glimmer: copy_seq vs source slot, bit for bit
        else if (a == "--depth") depth = std::stoi(next());
        else if (a == "--pp") pp = std::stoi(next());   // bench: prefill of pp random tokens (warm-up + 2 timed runs), then exit
        else if (a == "--kv") { kv_arg = next(); kv_q8 = kv_arg == "q8_0"; }   // KV cache type: f16 (default) or q8_0 (NemoChonk: rotor4 too)   // bench: start at KV depth N (zero rows), tg at depth
        else if (a == "--mtp-file") mtp_file = next();       // MTP head from another GGUF; "none": no auto-pickup (mtp_head.h)            // forward_n / commit vs decode(), logits bit for bit
        else if (a == "--dflash") dflash = next();   // Qwen4, greedy: drafts from a DFlash2 GGUF (Muse Glimmer: as --dflash-file)
        else if (a == "--dflash-file") dflash = next();   // Muse Glimmer: DFlash-2 drafts (dflash-Muse-Glimmer-1.5-*.gguf)
        else if (a == "--dflash-n-max") dfl_n_max = std::stoi(next());   // Muse Glimmer: DFlash-2 drafts a pass at most (1 .. 15)
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--image") image = next();     // with --mmproj: the prompt is a user turn with this image before it
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--pipe") pipe = true;   // with --batch: the batched run as two groups in flight (decode_batch_begin / _end)   // test: B prompts in B slots, decode_batch vs each alone (greedy)
        else if (a == "--temp") sp.temp = std::stof(next());
        else if (a == "--top-k") sp.top_k = std::stoi(next());
        else if (a == "--top-p") sp.top_p = std::stof(next());
        else if (a == "--min-p") sp.min_p = std::stof(next());
        else if (a == "--seed") sp.seed = (uint32_t) std::stoul(next());
        else if (a == "--lookup") lookup = true;   // Glimmer: prompt-lookup drafts verified by forward_n (up to 24 columns); NemoChonk: by verify_n
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    std::unique_ptr<Text> txp;
    try {   // a flag wins over G9_CHAT_TEMPLATE_FILE, G9_CHAT_TEMPLATE and G9_CHAT_TEMPLATE_KWARGS, a file over a text
        const auto env = [](const char * k) { const char * v = getenv(k); return std::string(v ? v : ""); };
        if (tmpl_file) set_chat_template_override(*tmpl_file, true);
        else if (tmpl) set_chat_template_override(*tmpl);
        else if (const std::string v = env("G9_CHAT_TEMPLATE_FILE"); !v.empty()) set_chat_template_override(v, true);
        else if (const std::string t = env("G9_CHAT_TEMPLATE"); !t.empty()) set_chat_template_override(t);
        set_default_template_kwargs(tmpl_kwargs ? *tmpl_kwargs : env("G9_CHAT_TEMPLATE_KWARGS"));
        txp = std::make_unique<Text>(argv[1]);
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    Text & tx = *txp;
    std::vector<int32_t> toks;
    std::string rendered;
    if (chat) toks = tx.chat_tokens({{"user", prompt}}, true, think, &rendered);
    else { toks = tx.tokenize(prompt, true, true); rendered = prompt; }
    if (getenv("G9_PROMPT_MAX")) {   // bench: the first N prompt tokens (long-context runs from a text file)
        const size_t mx = (size_t) std::max(1, atoi(getenv("G9_PROMPT_MAX")));
        if (toks.size() > mx) toks.resize(mx);
    }
    if (show) fprintf(stderr, "--- prompt (%zu tokens) ---\n%s\n---\n", toks.size(), rendered.c_str());
    if (getenv("G9_DUMP_IDS")) {   // the prompt token ids, comma separated (feeds other engines the same prompt)
        for (size_t i = 0; i < toks.size(); ++i) fprintf(stderr, "%s%d", i ? "," : "ids: ", (int) toks[i]);
        fprintf(stderr, "\n");
    }

    GGUFFile f;
    f.open(argv[1]);
    ModelConfig mc = load_config(f);
    if (Cascade::matches(mc)) {
        try {
            if (mtp_d > 0 || check_n || check_pf_ || batch || depth || pp || !image.empty() || kv_q8 || kv_host ||
                n_gen < 1 || n_ctx <= 0 || toks.size() + (size_t) n_gen > (size_t) n_ctx)
                throw std::runtime_error("Cascade-3 needs one text sequence within context, f16 KV, no speculation");
            Cascade m(f, n_ctx);
            Sampler smp(sp, m.n_vocab());
            std::vector<float> lg(m.n_vocab());
            auto t0 = clk::now();
            m.prefill(toks);
            for (auto id : toks) smp.accept(id);
            smp.begin_reply();
            m.logits_to_host(lg.data());
            auto t1 = clk::now();
            int n = 0;
            if (!chat && !pfile) printf("%s", prompt.c_str());
            for (; n < n_gen; ++n) {
                auto id = smp.sample(lg.data());
                if (!n) t1 = clk::now();
                smp.accept(id);
                if (tx.is_eog(id)) break;
                printf("%s", tx.piece(id).c_str());
                fflush(stdout);
                m.decode(id);
                m.logits_to_host(lg.data());
            }
            const double sec = std::chrono::duration<double>(clk::now() - t1).count();
            fprintf(stderr, "\nCascade prompt %zu TTFT %.3f ms decode %d %.3f tok/s\n", toks.size(),
                    std::chrono::duration<double, std::milli>(t1 - t0).count(), n, sec > 0 ? n / sec : 0.0);
            return 0;
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    }
    if (mc.arch == Arch::GEMMA4) {
        try {
            if (check_n || check_pf_ || batch || depth || pp || !image.empty() || kv_q8 || kv_host || !dflash.empty())
                throw std::runtime_error("Gemma 4: one text sequence, f16 KV, optional --mtp-file PATH and --mtp N");
            if (n_gen < 1 || n_ctx < 1 || toks.empty() || toks.size() + n_gen + Gemma4::few > size_t(n_ctx))
                throw std::runtime_error("Gemma 4: the prompt and the reply do not fit the context");
            const std::string head = mtp_d == 0 ? "" : Gemma4::find_draft(argv[1], mc.gemma, mtp_file);
            GGUFFile df;
            if (!head.empty()) df.open(head);
            Gemma4 m(f, mc.gemma, n_ctx, head.empty() ? nullptr : &df);
            print_vram_use("g9-gen");
            const int most = head.empty() ? 0 : std::min(mtp_d > 0 ? mtp_d : Gemma4::draft_depth, Gemma4::few - 1);
            const float gap = mtp_gap >= 0 ? mtp_gap : Gemma4::draft_gap;
            Sampler smp(sp, m.n_vocab());
            const int K = smp.topk_needed();
            std::vector<float> lg(K ? 0 : m.n_vocab()), tv(size_t(Gemma4::few) * std::max(K, 1));
            std::vector<int32_t> ti(tv.size());
            auto rows = [&](int n) { if (K) m.topk(n, K, ti.data(), tv.data()); };
            auto pick = [&](int row) {
                if (K) return smp.sample_topk(&ti[size_t(row) * K], &tv[size_t(row) * K], K);
                m.logits_to_host(lg.data(), row);
                return smp.sample(lg.data());
            };
            const auto t0 = clk::now();
            m.prefill(toks);
            for (auto id : toks) smp.accept(id);
            smp.begin_reply();
            rows(1);
            int32_t y = pick(0);
            const auto t1 = clk::now();
            int n = 0, cycles = 0, drafted = 0, kept = 0, copied = 0;
            Gemma4Drafts drafts;
            std::vector<int32_t> seen(toks.begin(), toks.end());
            double t_draft = 0;
            if (!chat && !pfile) printf("%s", prompt.c_str());
            auto emit = [&](int32_t id) {   // false: the reply ends here
                smp.accept(id);
                if (tx.is_eog(id)) return false;
                printf("%s", tx.piece(id).c_str());
                return ++n < n_gen;
            };
            for (bool more = emit(y); more;) {
                int32_t col[Gemma4::few] = {y};
                const auto a = clk::now();
                const int k = drafts.propose(m, seen, y, n_gen - n, most, gap, col + 1);
                t_draft += std::chrono::duration<double>(clk::now() - a).count();
                m.check(col, k + 1);
                rows(k + 1);
                int i = 0;
                for (;; ++i) {   // row i is what follows col[i]
                    y = pick(i);
                    more = emit(y);
                    if (!more || i == k || y != col[i + 1]) break;
                }
                m.keep(i + 1);
                seen.insert(seen.end(), col, col + i + 1);
                drafts.result(k, i);
                ++cycles; drafted += k; kept += i; copied += drafts.from_text ? i : 0;
            }
            const double s = std::chrono::duration<double>(clk::now() - t1).count();
            fprintf(stderr, "\nGemma 4 prompt %zu: %.3f s, %.1f tok/s; reply %d: %.2f tok/s; %d cycles, drafts %d, kept %d (%.0f %%), %d of them copied from the text, %.2f ms drafting a cycle\n", toks.size(),
                    std::chrono::duration<double>(t1 - t0).count(), toks.size() / std::chrono::duration<double>(t1 - t0).count(), n, n / s, cycles, drafted, kept,
                    drafted ? 100.0 * kept / drafted : 0.0, copied, cycles ? 1e3 * t_draft / cycles : 0.0);
            return 0;
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    }
    if (mc.arch == Arch::NEMOCHONK) {
        // --mtp D|auto: the MTP block's drafts (--mtp-file, or found next to the model) and copies from the context, as g9-server
        // (G9_LOOKUP=0: no copies); --lookup: the copies alone. Neither: plain decode, unless the MTP file records a depth
        if (batch || depth || !image.empty() || !dflash.empty()) {
            fprintf(stderr, "g9-gen: NemoChonk runs plain decode, --mtp, --lookup, --kv, --check-n, --check-pf and --pp (no --batch, --depth, --image, --dflash)\n");
            return 1;
        }
        NemoOptions no;
        const int need = std::max((int) toks.size() + n_gen + 16, pp > 0 ? pp + 64 : 0);
        no.n_ubatch = fit_nemo_ubatch();   // G9_NEMO_UB
        try {
            vram_limit_from_env();
            const bool want = mtp_d > 0 || mtp_d == -2;   // --mtp was given and is not 0
            MtpSettings ms{};
            FitNemoOpts fo;
            fo.kv = no.kv_type = fit_nemo_kv(kv_arg);
            if (mtp_d != 0) {
                const MtpHead hd = resolve_nemo_mtp_head(argv[1], mc.nemo, mtp_file);
                const bool batchy = check_n || check_pf_ || pp > 0;   // runs that take --mtp literally
                fprintf(stderr, "g9-gen: %s\n", mtp_settings(hd, !hd.path.empty(), batchy && mtp_d < 0 && !want ? 0 : mtp_d, mtp_gap, draft_vocab, false, true, ms).c_str());
                ms.depth = std::min(ms.depth, NEMO_SPEC_COLS - 1);
                if (ms.depth > 0) fo.mtp_path = no.mtp_path = hd.path;
            }
            const bool copies = lookup || ((want || ms.depth > 0) && SpecCtl::envi("G9_LOOKUP", 1) != 0);
            fo.spec_max = no.spec_max = check_n || copies || ms.depth > 0 ? NEMO_SPEC_COLS : 0;
            fprintf(stderr, "g9-gen: %s KV cache, drafts: MTP %d, copies %s\n", fit_nemo_kv_name(fo.kv), ms.depth, copies ? "on" : "off");
            no.n_ctx = fit_nemo_ctx(f, mc.nemo, no.n_ubatch, std::max(n_ctx, need), true, argv[1], fo);
            if (no.n_ctx < need) throw std::runtime_error("prompt + n (" + std::to_string(need) + " tokens) exceeds the model's context " + std::to_string(no.n_ctx));
            NemoChonk m(f, mc.nemo, no);
            int nd = 0;
            G9_CK(hipGetDeviceCount(&nd));
            print_vram_use("g9-gen", fit_nemo_devs(nd));
            const int V = m.n_vocab();
            if (check_pf_) {
                std::vector<std::vector<float>> la;
                std::vector<float> row(V), all((size_t) toks.size() * V);
                for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
                m.reset();
                m.forward(toks.data(), (int) toks.size(), true, all.data());
                return check_pf(la, all, V);
            }
            if (check_n) {   // decode() logits of every prompt position vs verify_n passes of every width with alternating partial commits
                std::vector<std::vector<float>> la;
                std::vector<float> row(V);
                for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
                const char * logit_hash = getenv("G9_LOGIT_HASH");
                if (logit_hash && !strcmp(logit_hash, "1")) {   // as for Qwen below: one number for all decode() logits
                    uint64_t h = 1469598103934665603ull;
                    for (auto & r : la) for (float x : r) { uint32_t u; memcpy(&u, &x, 4); h = (h ^ u) * 1099511628211ull; }
                    printf("decode logits: %zu rows, hash %016llx\n", la.size(), (unsigned long long) h);
                }
                m.reset();
                const int NM = m.spec_max();
                int it = 0, bad = 0, cols = 0;
                double md = 0;
                for (size_t s = 0; s < toks.size();) {
                    const int n = (int) std::min<size_t>(NM - it % NM, toks.size() - s);   // NMAX, NMAX - 1, .. 1, NMAX, ..
                    m.verify_n(&toks[s], n);
                    for (int i = 0; i < n; ++i, ++cols) {
                        m.verify_logits_to_host(i, row.data());
                        const std::vector<float> & want_row = la[s + i];
                        if (!memcmp(row.data(), want_row.data(), (size_t) V * sizeof(float))) continue;
                        ++bad;
                        for (int v = 0; v < V; ++v) md = std::max(md, (double) std::fabs(row[v] - want_row[v]));
                    }
                    const int a = (it++ & 1) ? std::max(1, n / 2) : n;
                    m.commit_verify(a);
                    s += a;
                }
                printf("check-n: %d of %d columns differ from decode() (max |diff| %.3g) -> %s\n", bad, cols, md, bad ? "FAIL" : "PASS");
                return bad ? 1 : 0;
            }
            if (pp > 0) {
                std::vector<int32_t> r(pp);
                uint32_t s = 12345;
                for (auto & t : r) { s = s * 1664525u + 1013904223u; t = (int32_t) (s % 100000u) + 1000; }
                for (int it = 0; it < 2; ++it) {
                    m.reset();
                    auto ta = clk::now();
                    m.forward(r.data(), pp, true);
                    int32_t id = 0; float val = 0;
                    m.topk_to_host(1, &id, &val);
                    const double dt = std::chrono::duration<double>(clk::now() - ta).count();
                    fprintf(stderr, "pp %d run %d: %.2f s (%.1f tok/s)\n", pp, it, dt, pp / dt);
                }
                return 0;
            }
            Sampler smp(sp, V);
            const int tkK = smp.topk_needed();
            std::vector<float> lg(tkK > 0 ? 0 : V);
            std::vector<int32_t> ki(std::max(1, tkK));
            std::vector<float> kv(std::max(1, tkK));
            // the sampler's draw from the current logits, or (row >= 0) from that row of the last verify_n
            auto pick = [&](int row = -1) -> int32_t {
                if (tkK > 0) {
                    if (row < 0) m.topk_to_host(tkK, ki.data(), kv.data()); else m.verify_topk_to_host(row, tkK, ki.data(), kv.data());
                    return tkK == 1 ? ki[0] : smp.sample_topk(ki.data(), kv.data(), tkK);
                }
                if (row < 0) m.logits_to_host(lg.data()); else m.verify_logits_to_host(row, lg.data());
                return smp.sample(lg.data());
            };
            auto t0 = clk::now();
            m.forward(toks.data(), (int) toks.size(), true);
            for (int32_t t : toks) smp.accept(t);
            smp.begin_reply();
            int32_t tok = pick();
            auto t1 = clk::now();
            if (!chat && !pfile) printf("%s", prompt.c_str());
            fflush(stdout);
            int n = 0;
            auto emit = [&]() {   // tok joins the reply: false when it ends there
                smp.accept(tok);
                if (tx.is_eog(tok)) return false;
                printf("%s", tx.piece(tok).c_str());
                fflush(stdout);
                return ++n < n_gen;
            };
            // a cycle as in g9-server's NemoEngine: the pending token and its drafts in one verify_n, a draft kept while it is the
            // sampler's own draw, so the reply is plain decode's at any temperature
            constexpr int LK_FIRST = 7, LK_WIDE = 24;   // NemoEngine's
            LookupIndex ix, alt;
            NgramStack stack;
            LookupCtl lkc;
            DraftStop stop;
            stop.init(mtp_gap < 0 && !getenv("G9_MTP_GAP"));
            if (copies) { ix.extend(toks); stack.begin_reply(toks); }
            long lk_n = 0, lk_dr = 0, lk_acc = 0, mt_n = 0, mt_dr = 0, mt_acc = 0, plain = 0;
            bool run = false, more = n_gen > 0 && emit();
            uint32_t timed = 0;   // widths seen: a width's first pass captures its HIP graph and is not timed
            while (more) {
                int32_t t[NEMO_SPEC_COLS];
                float lead[NEMO_SPEC_COLS];
                t[0] = tok;
                const auto ta = clk::now();
                const int room = std::min(m.spec_max(), n_gen - n) - 1;
                int nd = 0, lb = -1, a = 0;
                bool lk = false;
                if (copies && room > 0) {
                    const int len_h = (int) ix.tok.size() + 1;
                    int c = 0;
                    const int len = stack.offer_stacked(ix, alt, [&](int i) { return i < len_h - 1 ? ix.tok[i] : tok; }, len_h, t + 1, room, c);
                    if (!run || len < LK_WIDE) c = std::min(c, LK_FIRST);
                    if (len > 0 && c > 0) { lb = LookupCtl::bucket(len); lk = lkc.pick(lb); nd = lk ? c : 0; }
                }
                if (!lk && ms.depth > 0 && room > 0) {
                    const int got = m.mtp_draft(tok, std::min(room, ms.depth), t + 1, lead);
                    for (int go = 2; nd < got && go == 2;) {
                        go = stop.on ? stop.see(nd, lead[nd]) : lead[nd] >= ms.gap ? 2 : 1;
                        nd += go > 0;
                    }
                }
                if (nd == 0) {
                    m.decode(tok);
                    tok = pick();
                    more = emit();
                    ++plain;
                } else {
                    int32_t am[NEMO_SPEC_COLS];
                    m.verify_n(t, nd + 1);
                    if (tkK == 1) m.verify_argmax(am);
                    for (;; ++a) {
                        tok = tkK == 1 ? am[a] : pick(a);
                        const bool held = a < nd && tok == t[a + 1];
                        more = emit();
                        if (!held || !more) break;
                    }
                    m.commit_verify(a + 1);
                    if (lk) { ++lk_n; lk_dr += nd; lk_acc += a; } else { ++mt_n; mt_dr += nd; mt_acc += a; }
                }
                if (copies) {
                    for (int i = 0; i <= a; ++i) ix.push(t[i]);
                    stack.observe_tokens(t, a + 1);
                }
                run = lk && a == nd;
                if (lb >= 0 && more && (timed >> nd & 1)) lkc.seen(lb, lk, a + 1, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
                timed |= 1u << nd;
            }
            auto t2 = clk::now();
            const double tp = std::chrono::duration<double>(t1 - t0).count();
            const double tg = std::chrono::duration<double>(t2 - t1).count();
            fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n",
                    toks.size(), tp, toks.size() / tp, n, tg, n / tg);
            if (m.spec_max() > 1)
                fprintf(stderr, "spec: %ld plain steps; copies %ld of %ld kept in %ld passes, MTP %ld of %ld in %ld (%.2f tokens a step)\n", plain, lk_acc, lk_dr, lk_n,
                        mt_acc, mt_dr, mt_n, (double) n / std::max(1L, plain + lk_n + mt_n));
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
        return 0;
    }
    if (mc.arch == Arch::FLINT) {   // Flint: plain decode, the prompt in chunks of G9_FLINT_UB tokens
        if (mtp_d < 0) mtp_d = 0;
        if (mtp_d || check_n || batch || !image.empty()) { fprintf(stderr, "g9-gen: Flint runs plain decode, --pp, --depth and --check-pf only\n"); return 1; }
        // In --pp mode the file contains multiple distinct prompt windows.
        const int64_t needed = pp > 0 && !check_pf_ ? (int64_t) pp : (int64_t) toks.size() + n_gen;
        if (depth < 0 || (int64_t) depth + needed > n_ctx) { fprintf(stderr, "depth + prompt + n exceeds ctx %d\n", n_ctx); return 1; }
        FlintOptions fo; fo.n_ctx = n_ctx;
        if (getenv("G9_FLINT_UB")) fo.n_ubatch = atoi(getenv("G9_FLINT_UB"));
        FlintSpec fs; fs.init(0);   // G9_FLINT_SPEC=k: drafts copied from the context, k a cycle at most (flint_spec.h)
        fs.dmax = std::max(0, std::min(fs.dmax, fo.n_ubatch - 1));
        if (fs.dmax > 0) fo.spec_rows = fs.dmax + 1;
        if (check_pf_) fo.all_logits = true;
        try {
        Flint m(f, mc.flint, fo);
        if (check_pf_) {
            const int V = m.n_vocab();
            std::vector<std::vector<float>> la;
            std::vector<float> row(V), all((size_t) toks.size() * V);
            for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
            m.reset();
            for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
                const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
                m.forward(toks.data() + j0, n, true);
                for (int t = 0; t < n; ++t) m.logits_to_host(all.data() + (j0 + t) * V, t);
            }
            return check_pf(la, all, V);
        }
        print_vram_use("g9-gen");
        auto fill = [&](int n, uint32_t r) {   // n random tokens through forward in n_ubatch chunks
            std::vector<int32_t> rt(n);
            for (auto & t : rt) { r = r * 1664525u + 1013904223u; t = (int32_t) (r % (uint32_t) m.n_vocab()); }
            for (int j0 = 0; j0 < n; j0 += m.n_ubatch()) m.forward(rt.data() + j0, std::min(m.n_ubatch(), n - j0), false);
        };
        if (pp > 0) {   // warm-up + 2 timed runs, after depth tokens (untimed)
            const bool text = getenv("G9_PP_TEXT") && atoi(getenv("G9_PP_TEXT"));
            const bool server = getenv("G9_PP_SERVER") && atoi(getenv("G9_PP_SERVER"));
            const int off = text && getenv("G9_PP_OFF") ? atoi(getenv("G9_PP_OFF")) : 0;
            if (off < 0 || (text && (int64_t) depth + pp + 2LL * off > (int64_t) toks.size())) {
                fprintf(stderr, "Flint: invalid prefill offset or insufficient prompt text\n");
                return 1;
            }
            auto read_text = [&](size_t start, int count) {
                for (int i = 0; i < count; i += m.n_ubatch())
                    m.forward(toks.data() + start + i, std::min(m.n_ubatch(), count - i), false);
            };
            for (int run = 0; run < 3; ++run) {
                m.reset();
                if (depth > 0) {
                    if (text) read_text(0, depth); else fill(depth, 777u);
                    G9_CK(hipStreamSynchronize(m.stream()));
                }
                auto a = clk::now();
                if (text) {
                    const size_t pos = depth + (size_t)(2 - run) * off;
                    read_text(pos, pp - int(server));
                    if (server) m.decode(toks[pos + pp - 1]);
                } else fill(pp, 12345u);
                G9_CK(hipStreamSynchronize(m.stream()));
                const double s = std::chrono::duration<double>(clk::now() - a).count();
                fprintf(stderr, "pp%d @ depth %d run %d: %.3f s (%.1f tok/s)\n", pp, depth, run, s, pp / s);
            }
            return 0;
        }
        if (depth > 0) { fill(depth, 777u); G9_CK(hipStreamSynchronize(m.stream())); }
        Sampler smp(sp, m.n_vocab());
        std::vector<float> lg(m.n_vocab());
        auto t0 = clk::now();
        for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
            const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
            m.forward(toks.data() + j0, n, false);
        }
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
        m.logits_to_host(lg.data());
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        int n = 0;
        if (fs.dmax > 0) {   // speculative: the pending token and the drafts copied from the context in one forward
            std::vector<int32_t> hist(toks.begin(), toks.end());
            fs.begin();
            int32_t t = smp.sample(lg.data());
            for (bool done = false; !done;) {
                smp.accept(t);
                fs.tok(t);
                if (tx.is_eog(t)) break;
                printf("%s", tx.piece(t).c_str());
                fflush(stdout);
                if (++n >= n_gen) break;
                hist.push_back(t);
                int32_t dr[8], rows[8];
                const int nd = fs.choose(dr, std::min({fs.find(hist.data(), (int) hist.size(), dr), n_gen - n, m.verify_rows(fs.dmax + 1) - 1}));
                ++fs.steps;
                const auto ta = clk::now();
                if (nd == 0) {
                    m.decode(t); m.logits_to_host(lg.data()); t = smp.sample(lg.data());
                    fs.time(0, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
                    continue;
                }
                rows[0] = t;
                std::copy(dr, dr + nd, rows + 1);
                const int p0 = m.n_past();
                m.forward(rows, nd + 1, true);
                int j = 0;
                for (;;) {
                    m.logits_to_host(lg.data(), j);
                    const int32_t u = smp.sample(lg.data());
                    if (j < nd && u == dr[j]) {   // the draft is the sampler's own pick: kept
                        smp.accept(u);
                        fs.tok(u);
                        ++j;
                        if (tx.is_eog(u)) { done = true; break; }
                        printf("%s", tx.piece(u).c_str());
                        hist.push_back(u);
                        if (++n >= n_gen) { done = true; break; }
                        continue;
                    }
                    t = u;
                    break;
                }
                fflush(stdout);
                fs.seen(nd, j);
                m.set_n_past(p0 + j + 1);
                if (!done) fs.time(nd, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
            }
        } else
        for (; n < n_gen; ++n) {
            const int32_t t = smp.sample(lg.data());
            smp.accept(t);
            if (tx.is_eog(t)) break;
            printf("%s", tx.piece(t).c_str());
            fflush(stdout);
            m.decode(t);
            m.logits_to_host(lg.data());
        }
        auto t2 = clk::now();
        if (fs.dmax > 0)
            fprintf(stderr, "\n\nspec: %ld steps, %ld verifies, %ld drafts, %ld kept (%.0f %%), %.2f tokens a step, copy rate %.2f, ms %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n",
                    fs.steps, fs.cyc, fs.drafted, fs.kept, fs.drafted ? 100.0 * fs.kept / fs.drafted : 0.0, fs.steps ? (double) n / fs.steps : 0.0, fs.rate(),
                    fs.ms[0], fs.ms[1], fs.ms[2], fs.ms[3], fs.ms[4], fs.ms[5], fs.ms[6], fs.ms[7]);
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
                toks.size() / tp, n, tg, n / tg);
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
        return 0;
    }
    if (mc.arch == Arch::INKLING) {   // Inkling 2 Mini: plain decode only (prompt token by token)
        if (mtp_d < 0) mtp_d = 0;
        if (mtp_d || check_n || batch || depth || pp || !image.empty()) {
            fprintf(stderr, "g9-gen: Inkling runs plain decode and --check-pf only (no --mtp, --check-n, --batch, --depth, --pp, --image)\n");
            return 1;
        }
        if ((int) toks.size() + n_gen > n_ctx) { fprintf(stderr, "prompt + n exceeds ctx %d\n", n_ctx); return 1; }
        InkOptions io; io.n_ctx = n_ctx; io.kv_q8 = kv_q8;   // the prompt in chunks of G9_INK_UB (1024) tokens; 1: token by token
        if (getenv("G9_INK_UB")) io.n_ubatch = atoi(getenv("G9_INK_UB"));
        if (check_pf_) io.all_logits = true;
        try {
        vram_limit_from_env();
        Inkling m(f, mc.ink, io);
        if (check_pf_) {
            const int V = m.n_vocab();
            std::vector<std::vector<float>> la;
            std::vector<float> row(V), all((size_t) toks.size() * V);
            for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
            m.reset();
            for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
                const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
                m.forward(toks.data() + j0, n, true);
                for (int t = 0; t < n; ++t) m.logits_to_host(all.data() + (j0 + t) * V, t);
            }
            return check_pf(la, all, V);
        }
        print_vram_use("g9-gen");
        Sampler smp(sp, m.n_vocab());
        std::vector<float> lg(m.n_vocab());
        auto t0 = clk::now();
        for (size_t j0 = 0; j0 < toks.size(); j0 += m.n_ubatch()) {
            const int n = (int) std::min(toks.size() - j0, (size_t) m.n_ubatch());
            m.forward(toks.data() + j0, n, false);
        }
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
        m.logits_to_host(lg.data());
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        int n = 0;
        if (m.chain_ok() && smp.topk_needed() == 1) {
            // greedy chain: the token is the device argmax; decode n + 2 is queued before the host reads token n, so the
            // printing and the graph launch overlap the GPU (the same decodes as below: n_gen of them, the last unused)
            int launched = 0;
            m.argmax_async(0);
            if (launched < n_gen) { m.decode_next(); m.argmax_async(1); ++launched; }
            for (; n < n_gen; ++n) {
                const int32_t t = m.argmax_wait(n & 1);
                if (launched < n_gen) { m.decode_next(); m.argmax_async(n & 1); ++launched; }
                smp.accept(t);
                if (tx.is_eog(t)) break;
                printf("%s", tx.piece(t).c_str());
                if (chat && tx.piece(t, true) == "<|end_message|>") printf("\n\n");
                fflush(stdout);
            }
            G9_CK(hipStreamSynchronize(m.stream()));
            n_gen = 0;   // the loop below is skipped
        }
        for (; n < n_gen; ++n) {
            const int32_t t = smp.sample(lg.data());
            smp.accept(t);
            if (tx.is_eog(t)) break;
            printf("%s", tx.piece(t).c_str());
            if (chat && tx.piece(t, true) == "<|end_message|>") printf("\n\n");   // between the thinking and the answer
            fflush(stdout);
            m.decode(t);
            m.logits_to_host(lg.data());
        }
        auto t2 = clk::now();
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
                toks.size() / tp, n, tg, n / tg);
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
        return 0;
    }
    if (mc.arch == Arch::GLIMMER) {
        if (dflash.empty() && !mtp_file.empty() && mtp_file != "none") {   // --mtp-file of architecture dflash: the drafter
            GGUFFile df;
            df.open(mtp_file);
            if (df.arch() == "dflash") dflash = mtp_file;
            else { fprintf(stderr, "g9-gen: Muse Glimmer has no MTP head: --mtp-file %s is %s, not dflash\n", mtp_file.c_str(), df.arch().c_str()); return 1; }
        }
        if (mtp_d == 0) dflash.clear();   // --mtp 0: no drafter (A/B)
        else if (mtp_d > 0) dfl_n_max = std::min(dfl_n_max, mtp_d);
        return run_glimmer(f, mc.glim, tx, toks, prompt, argv[1], chat, pfile, n_gen, n_ctx, sp, check_n, check_pf_, pp, lookup, dflash,
                           dfl_n_max, kv_arg, batch || depth || !image.empty());
    }
    if (mc.arch != Arch::QWEN35) { fprintf(stderr, "g9-gen: unsupported architecture\n"); return 1; }
    if (kv_host) setenv("G9_KV_HOST", "1", 1);   // fit_qwen and the constructor read it
    MtpSettings ms{};
    bool joint = false;   // the gap is a Qwen4 head file's
    try {   // the MTP head (built-in, --mtp-file, or a matching mtp-*.gguf next to the model) and its draft settings
        const MtpHead hd = resolve_mtp_head(argv[1], f, mc.qwen, mtp_file);
        const bool batchy = check_n || batch || depth || pp || !image.empty();   // runs that take --mtp literally
        fprintf(stderr, "g9-gen: %s\n", mtp_settings(hd, mc.qwen.has_mtp || !hd.path.empty(), batchy && mtp_d < 0 ? 0 : mtp_d,
                                                      mtp_gap, draft_vocab, true, sp.temp <= 0, ms).c_str());
        joint = mc.qwen.qwen4 && !hd.path.empty() && hd.gap > 0 && mtp_gap < 0 && !getenv("G9_MTP_GAP");
        mtp_d = ms.depth; mtp_file = mtp_d > 0 ? hd.path : "";
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    if (pp > 0) {
        if (depth < 0 || (int64_t) depth + pp > n_ctx) {
            fprintf(stderr, "g9-gen: depth + pp (%d + %d) exceeds --ctx %d (pass --ctx %lld or larger)\n",
                    depth, pp, n_ctx, (long long) depth + pp);
            return 1;
        }
    } else if (batch == 0 && image.empty()) {
        const int64_t need = (check_n || check_pf_) ? (int64_t) toks.size() : (int64_t) toks.size() + n_gen;
        if (depth < 0 || (int64_t) depth + need > n_ctx) {
            fprintf(stderr, "g9-gen: depth + prompt%s exceeds --ctx %d\n", (check_n || check_pf_) ? "" : " + n", n_ctx);
            return 1;
        }
    }
    try {
        vram_limit_from_env();
        const char * sl = getenv("G9_LAYERS");
        if (sl && *sl) {   // the slice is checked here too, so a bad combination exits cleanly before any GPU work
            if (mc.qwen.qwen4) throw std::runtime_error("G9_LAYERS: Qwen3.8 only (Qwen4 loads whole)");
            for (const char * v : {"G9_SPLIT", "G9_TSPLIT"})
                if (const char * x = getenv(v); x && *x) throw std::runtime_error(std::string("G9_LAYERS and ") + v + " exclude each other");
        }
        if (!sl || !*sl)   // a slice is smaller than the whole model fit_qwen sizes
            fit_qwen_ctx(f, mc.qwen, mtp_d > 0, kv_q8, 0, mtp_file, n_ctx, true, batch > 0 ? batch : 1, argv[1]);
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
    QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = mtp_d > 0; o.mtp_path = mtp_file; o.kv_q8 = kv_q8;
    if (batch > 0) o.n_slots = batch;
    o.dflash_path = dflash;
    try {
    Qwen35 m(f, mc.qwen, o);
    print_vram(split_cards(false));
    if (!image.empty()) {   // image + text prompt: vision encoder (mtmd, CPU), our prefill_embd, plain decode
        if (mmproj.empty()) { fprintf(stderr, "g9-gen: --image needs --mmproj\n"); return 1; }
        Vision vis(mmproj, tx);
        std::ifstream fi(image, std::ios::binary);
        if (!fi) { fprintf(stderr, "g9-gen: cannot read %s\n", image.c_str()); return 1; }
        std::stringstream ss; ss << fi.rdbuf();
        const auto p = tx.chat_params({{"user", std::string(vis.marker()) + prompt}}, true, think);
        const auto t0 = clk::now();
        const auto segs = vis.segments(p, {ss.str()}, mc.qwen.n_embd);
        const auto t1 = clk::now();
        const float * lg = nullptr;
        int ntok = 0, nimg = 0;
        for (auto & s : segs) {
            if (s.image) { lg = m.prefill_embd(s.embd.data(), s.nx, s.ny, mtp_d > 0); ntok += s.nx * s.ny; ++nimg;
                           fprintf(stderr, "image: %d x %d = %d rows, position advances %d\n", s.nx, s.ny, s.nx * s.ny, std::max(s.nx, s.ny)); }
            else if (!s.toks.empty()) { lg = m.prefill(s.toks.data(), (int) s.toks.size(), mtp_d > 0); ntok += (int) s.toks.size(); }
        }
        G9_CK(hipStreamSynchronize(m.stream()));
        const auto t2 = clk::now();
        Sampler smp(sp, m.n_vocab());
        std::vector<float> row(m.n_vocab());
        std::string out;
        int n = 0;
        const auto t3 = clk::now();
        for (; n < n_gen; ++n) {
            int32_t t;
            if (sp.temp <= 0) { float v; m.topk_rows(lg, 0, 1, 1, &t, &v); }
            else { m.row_to_host(lg, row.data()); t = smp.sample(row.data()); smp.accept(t); }
            if (tx.is_eog(t)) break;
            const std::string pc = tx.piece(t);
            out += pc; fputs(pc.c_str(), stdout); fflush(stdout);
            lg = m.decode(t);
        }
        const auto t4 = clk::now();
        auto sec = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        fprintf(stderr, "\n\nimage encode %.2f s (%d image%s, CPU)   prefill %d rows %.2f s   decode %d tokens %.2f s (%.1f tok/s)\n",
                vis.encode_ms / 1e3, nimg, nimg == 1 ? "" : "s", ntok, sec(t1, t2), n, sec(t3, t4), n / sec(t3, t4));
        (void) t0;
        return 0;
    }
    if (batch > 0) {   // B prompts (the prompt + " (variant b)"): each decoded alone in slot 0, then all B together
        if (batch > Qwen35::BMAX) { fprintf(stderr, "g9-gen: --batch 1..%d\n", Qwen35::BMAX); return 1; }
        const int B = batch, V = m.n_vocab();
        std::vector<std::vector<int32_t>> P(B), ref(B), got(B);
        std::vector<std::vector<float>> refv(B), gotv(B);   // the top-1 logit of every step: bit for bit
        for (int b = 0; b < B; ++b) P[b] = tx.tokenize(b ? prompt + " (variant " + std::to_string(b) + ")" : prompt, true, true);
        std::vector<int32_t> ids(B); std::vector<float> vals(B);
        auto argmax = [&](const float * lg, int rows) { m.topk_rows(lg, V, rows, 1, ids.data(), vals.data()); };
        double t_alone = 0;
        for (int b = 0; b < B; ++b) {
            m.use_slot(0); m.reset();
            argmax(m.prefill(P[b].data(), (int) P[b].size(), false), 1);
            int32_t y = ids[0];
            auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < n_gen; ++i) { ref[b].push_back(y); argmax(m.decode(y), 1); y = ids[0]; refv[b].push_back(vals[0]); }
            t_alone += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        }
        std::vector<int> sl(B); std::vector<int32_t> y(B);
        for (int b = 0; b < B; ++b) {
            sl[b] = b; m.use_slot(b); m.reset();
            argmax(m.prefill(P[b].data(), (int) P[b].size(), false), 1);
            y[b] = ids[0];
        }
        auto a = std::chrono::steady_clock::now();
        if (pipe && B >= 2) {   // group 0: the first (B + 1) / 2 slots, group 1 the rest; each group's next step queued at once
            const int h = (B + 1) / 2, gb[2] = {0, h}, gn[2] = {h, B - h};
            std::vector<int32_t> gi(B); std::vector<float> gv(B);
            for (int g = 0; g < 2; ++g) {
                for (int b = gb[g]; b < gb[g] + gn[g]; ++b) got[b].push_back(y[b]);
                m.decode_batch_begin(g, &sl[gb[g]], &y[gb[g]], gn[g], 1);
            }
            for (int i = 0; i < n_gen; ++i)
                for (int g = 0; g < 2; ++g) {
                    m.decode_batch_end(g, &gi[gb[g]], &gv[gb[g]]);
                    for (int b = gb[g]; b < gb[g] + gn[g]; ++b) { y[b] = gi[b]; gotv[b].push_back(gv[b]); }
                    if (i + 1 < n_gen) {
                        for (int b = gb[g]; b < gb[g] + gn[g]; ++b) got[b].push_back(y[b]);
                        m.decode_batch_begin(g, &sl[gb[g]], &y[gb[g]], gn[g], 1);
                    }
                }
        } else
        for (int i = 0; i < n_gen; ++i) {
            for (int b = 0; b < B; ++b) got[b].push_back(y[b]);
            argmax(m.decode_batch(sl.data(), y.data(), B), B);
            for (int b = 0; b < B; ++b) { y[b] = ids[b]; gotv[b].push_back(vals[b]); }
        }
        const double t_b = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        int same = 0;
        for (int b = 0; b < B; ++b) {
            int k = 0;
            while (k < n_gen && ref[b][k] == got[b][k]) ++k;
            int kv = 0;
            while (kv < k && !memcmp(&refv[b][kv], &gotv[b][kv], 4)) ++kv;
            same += k == n_gen && kv == n_gen;
            if (k < n_gen) fprintf(stderr, "slot %d: first difference at token %d\n", b, k);
            else if (kv < n_gen) fprintf(stderr, "slot %d: tokens identical, first top-1 logit difference at step %d (%.9g vs %.9g)\n", b, kv, refv[b][kv], gotv[b][kv]);
        }
        fprintf(stderr, "batch %d%s: %d tokens a slot; alone %.1f tok/s, batched %.1f tok/s total (%.1f a slot, %.2fx); %d of %d slots token- and logit-identical\n",
                B, pipe ? " (2 groups in flight)" : "", n_gen, B * n_gen / t_alone, B * n_gen / t_b, n_gen / t_b, t_alone / t_b, same, B);
        // kmap reads the last decode line: here a batched step is one "token" (B tokens, one a slot)
        fprintf(stderr, "decode %d tokens %.2f s (%.2f tok/s) (batched steps of %d slots)\n", n_gen, t_b, n_gen / t_b, B);
        return same == B ? 0 : 2;
    }
    if (pp > 0) {
        std::vector<int32_t> rt(pp);
        uint32_t r = 12345;
        for (auto & t : rt) { r = r * 1664525u + 1013904223u; t = (int32_t) (r % (uint32_t) m.n_vocab()); }
        for (int run = 0; run < 3; ++run) {
            m.reset();
            if (depth > 0) m.bench_depth(depth);
            auto a = std::chrono::steady_clock::now();
            m.prefill(rt.data(), pp, o.load_mtp);
            G9_CK(hipStreamSynchronize(m.stream()));
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            fprintf(stderr, "pp%d @ depth %d run %d: %.3f s (%.1f tok/s)\n", pp, depth, run, s, pp / s);
        }
        return 0;
    }
    if (depth + (int) toks.size() + n_gen > n_ctx) { fprintf(stderr, "depth + prompt + n exceeds ctx %d\n", n_ctx); return 1; }
    if (depth > 0) m.bench_depth(depth);

    const int V = m.n_vocab(), E = mc.qwen.n_embd, NM = Qwen35::NMAX, NL = getenv("G9_LOOKUP_MAX") ? std::min(NM - 1, atoi(getenv("G9_LOOKUP_MAX"))) : 4;
    if (check_pf_) {
        std::vector<std::vector<float>> la;
        std::vector<float> row(V), all((size_t) toks.size() * V);
        for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
        m.reset();
        m.prefill(toks.data(), (int) toks.size(), false, all.data());
        if (const char * dp = getenv("G9_PF_DUMP")) {   // debug: [P][V] decode logits then [P][V] prefill logits, fp32
            FILE * fo = fopen(dp, "wb");
            if (fo) { for (auto & r : la) fwrite(r.data(), 4, V, fo); fwrite(all.data(), 4, all.size(), fo); fclose(fo); }
        }
        return check_pf(la, all, V);
    }
    if (check_n) {   // decode() logits of every prompt position vs forward_n chunks of every width 2 .. NMAX with alternating partial commits
        std::vector<std::vector<float>> la;
        std::vector<float> row(V);
        for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
        const char * logit_hash = getenv("G9_LOGIT_HASH");
        if (logit_hash && !strcmp(logit_hash, "1")) {   // the same prompt with other flags or another build must print the same number
            uint64_t h = 1469598103934665603ull;
            for (auto & r : la) for (float f : r) { uint32_t u; memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
            printf("decode logits: %zu rows, hash %016llx\n", la.size(), (unsigned long long) h);
        }
        m.reset();
        size_t s = 0; int it = 0, bad = 0, cols = 0; double md = 0;
        while (s < toks.size()) {
            const int n = (int) std::min<size_t>(NM - it % (NM - 1), toks.size() - s);   // NMAX, NMAX - 1, .. 2, NMAX, ..
            m.forward_n(&toks[s], n);
            G9_CK(hipStreamSynchronize(m.stream()));
            for (int i = 0; i < n; ++i) {
                m.row_to_host(m.logits_n(i), row.data());
                int nb = 0;
                for (int v = 0; v < V; ++v) if (row[v] != la[s + i][v]) { ++nb; md = std::max(md, (double) std::fabs(row[v] - la[s + i][v])); }
                bad += nb != 0; ++cols;
            }
            const int a = (it++ & 1) ? std::max(1, n / 2) : n;
            m.commit(a);
            s += a;
        }
        printf("check-n: %d of %d columns differ from decode() (max |diff| %.3g) -> %s\n", bad, cols, md, bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    if (check_tree) {   // Qwen4 Wave 24/26: verify_tree (plain + graphed multi-topology replay) + commit_tree vs sequential decode(), bit for bit
        if (!m.cfg().qwen4) { fprintf(stderr, "g9-gen: --check-tree is for Qwen4-35B-A3B\n"); return 1; }
        const int P = (int) toks.size();
        if (P < 12) { fprintf(stderr, "g9-gen: --check-tree needs a prompt of >= 12 tokens\n"); return 1; }
        std::vector<std::vector<float>> ref_rows(P, std::vector<float>(V));
        for (int i = 0; i < P; ++i) { m.decode(toks[i]); m.logits_to_host(ref_rows[i].data()); }
        const int base = std::max(4, P - 16);
        auto eval_path_ref = [&](int prefix_len, const std::vector<int32_t> & path_toks) {
            m.reset();
            for (int i = 0; i < prefix_len; ++i) m.decode(toks[i]);
            std::vector<std::vector<float>> out(path_toks.size(), std::vector<float>(V));
            for (size_t k = 0; k < path_toks.size(); ++k) { m.decode(path_toks[k]); m.logits_to_host(out[k].data()); }
            return out;
        };
        const int rem = P - base;
        const int len_a = std::min(5, rem - 1);
        std::vector<int32_t> br_a(toks.begin() + base + 1, toks.begin() + base + 1 + len_a);
        // Build 3 distinct branching topologies of the EXACT SAME width W to exercise plain -> capture -> graph replay across topologies!
        auto make_tree = [&](int variant, int target_w) {
            TokenTree tt;
            tt.add_root(toks[base]);
            int cur = 0;
            for (int32_t tk : br_a) cur = tt.add_child(cur, tk, 0.9f, TokenTree::SRC_NEURAL);
            if (variant == 0) {
                std::vector<int32_t> b1 = {(toks[base + 1] + 17) % V, (toks[base + 1] + 31) % V, (toks[base + 1] + 47) % V};
                std::vector<int32_t> b2 = {br_a[0], (toks[base + 1] + 73) % V, (toks[base + 1] + 89) % V};
                merge_hybrid_branch(tt, b1.data(), (int) b1.size(), target_w, 0.8f);
                merge_hybrid_branch(tt, b2.data(), (int) b2.size(), target_w, 0.7f);
            } else if (variant == 1) {
                // Deeper alt branch off root + shallow alt off depth 2
                std::vector<int32_t> b1 = {(toks[base + 1] + 23) % V, (toks[base + 1] + 41) % V, (toks[base + 1] + 59) % V, (toks[base + 1] + 79) % V};
                std::vector<int32_t> b2 = {br_a[0], br_a.size() > 1 ? br_a[1] : (toks[base + 1] + 3) % V, (toks[base + 1] + 97) % V};
                merge_hybrid_branch(tt, b1.data(), (int) b1.size(), target_w, 0.8f);
                merge_hybrid_branch(tt, b2.data(), (int) b2.size(), target_w, 0.7f);
            } else {
                // 3-way fork at root + second fork at depth 1
                std::vector<int32_t> b1 = {(toks[base + 1] + 11) % V, (toks[base + 1] + 29) % V};
                std::vector<int32_t> b2 = {(toks[base + 1] + 61) % V, (toks[base + 1] + 83) % V};
                std::vector<int32_t> b3 = {br_a[0], (toks[base + 1] + 101) % V};
                merge_hybrid_branch(tt, b1.data(), (int) b1.size(), target_w, 0.8f);
                merge_hybrid_branch(tt, b2.data(), (int) b2.size(), target_w, 0.75f);
                merge_hybrid_branch(tt, b3.data(), (int) b3.size(), target_w, 0.7f);
            }
            // Pad deterministically to exact target_w if any sibling collision occurred
            int pad_tok = (toks[base] + 131) % V;
            while (tt.n < target_w) {
                int p = tt.n - 1;
                if (tt.add_child(p, pad_tok, 0.5f, TokenTree::SRC_NEURAL) < 0) pad_tok = (pad_tok + 7) % V;
                else pad_tok = (pad_tok + 13) % V;
            }
            return Q4TreeSpec::from_token_tree_clamped(tt, target_w);
        };
        const int W = std::min(11, 1 + len_a + 5);
        const Q4TreeSpec trees[3] = {make_tree(0, W), make_tree(1, W), make_tree(2, W)};
        for (int ti = 0; ti < 3; ++ti) {
            if (!trees[ti].valid() || trees[ti].n != W) { fprintf(stderr, "check-tree: failed to build multi-branch tree %d\n", ti); return 1; }
        }
        std::vector<std::vector<std::vector<float>>> node_ref(3);
        for (int ti = 0; ti < 3; ++ti) {
            node_ref[ti].resize(trees[ti].n, std::vector<float>(V));
            for (int nid = 0; nid < trees[ti].n; ++nid) {
                std::vector<int32_t> ptoks;
                for (int x = nid; x >= 0; x = trees[ti].parent[x]) ptoks.push_back(trees[ti].tokens[x]);
                std::reverse(ptoks.begin(), ptoks.end());
                auto res = eval_path_ref(base, ptoks);
                node_ref[ti][nid] = std::move(res.back());
            }
        }
        m.reset();
        for (int i = 0; i < base; ++i) m.decode(toks[i]);
        const int64_t rep0 = m.tree_graph_replays();
        std::vector<float> row(V);
        int bad_nodes = 0, total_nodes = 0; double max_d = 0.0;
        // Run all 3 distinct topologies of width W without resetting between them: pass 0 plain, pass 1 capture, pass 2 graph replay!
        for (int ti = 0; ti < 3; ++ti) {
            m.verify_tree(trees[ti]);
            G9_CK(hipStreamSynchronize(m.stream()));
            for (int nid = 0; nid < trees[ti].n; ++nid) {
                m.row_to_host(m.logits_n(nid), row.data());
                int nb = 0;
                for (int v = 0; v < V; ++v) if (row[v] != node_ref[ti][nid][v]) { ++nb; max_d = std::max(max_d, (double) std::fabs(row[v] - node_ref[ti][nid][v])); }
                if (nb) ++bad_nodes;
                ++total_nodes;
            }
        }
        const int64_t rep_delta = m.tree_graph_replays() - rep0;
        const Q4TreeSpec & tree = trees[2];
        std::vector<int> acc_path = {0};
        for (int32_t tk : br_a) {
            int nxt_n = -1;
            for (int i = 1; i < tree.n; ++i) if (tree.parent[i] == acc_path.back() && tree.tokens[i] == tk) { nxt_n = i; break; }
            if (nxt_n < 0) break;
            acc_path.push_back(nxt_n);
        }
        m.commit_tree(tree, acc_path.data(), (int) acc_path.size());
        int bad_post = 0, post_n = 0;
        for (int i = base + (int) acc_path.size(); i < P; ++i) {
            m.decode(toks[i]);
            m.logits_to_host(row.data());
            int nb = 0;
            for (int v = 0; v < V; ++v) if (row[v] != ref_rows[i][v]) { ++nb; max_d = std::max(max_d, (double) std::fabs(row[v] - ref_rows[i][v])); }
            if (nb) ++bad_post;
            ++post_n;
        }
        printf("check-tree: W=%d (%d forks, 3 topologies, graph_replays=%lld), verify diffs %d/%d, post-commit diffs %d/%d (max |diff| %.3g) -> %s\n",
               W, tree.n_forks, (long long) rep_delta, bad_nodes, total_nodes, bad_post, post_n, max_d, (bad_nodes || bad_post) ? "FAIL" : "PASS");
        return (bad_nodes || bad_post) ? 1 : 0;
    }
    if (tree_bench) {   // Qwen4 Wave 26 Track C: paired linear vs graphed hybrid-tree A/B benchmark (MTP or DFlash-2) with 0-diff hash check
        if (!m.cfg().qwen4) { fprintf(stderr, "g9-gen: --tree-bench is for Qwen4-35B-A3B\n"); return 1; }
        const bool use_dfl = !dflash.empty();
        if (!use_dfl && mtp_d <= 0) {
            if (!m.has_mtp()) { fprintf(stderr, "g9-gen: --tree-bench needs --dflash FILE or --mtp N\n"); return 1; }
            mtp_d = 2;
        }
        auto ms_of = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        auto fnv_toks = [](const std::vector<int32_t> & tv) {
            uint64_t h = 1469598103934665603ull;
            for (int32_t t : tv) h = (h ^ (uint32_t) t) * 1099511628211ull;
            return h;
        };
        const int P = (int) toks.size();
        const int dv = draft_vocab >= 0 ? draft_vocab : 98304;
        Q4TreeCfg tcfg = Q4TreeCfg::from_env();
        tcfg.enabled = true;
        std::vector<int32_t> lin_out, tree_out;
        double lin_ms = 0.0, tree_ms = 0.0;
        int64_t lin_cy = 0, lin_acc = 0;
        Q4HybridTreeBuilder builder(tcfg);
        int64_t tree_rep_v = 0, tree_rep_d = 0;

        if (use_dfl) {
            // --- Pass A: Linear DFlash-2 baseline ---
            m.reset();
            if (depth > 0) m.bench_depth(depth);
            m.prefill(toks.data(), P, false);
            int32_t y; float yv;
            m.topk_rows(m.logits_n(0), 0, 1, 1, &y, &yv);
            auto t0 = clk::now();
            bool done = false;
            auto emit_lin = [&](int32_t t) {
                if (done) return;
                if (tx.is_eog(t) || (int) lin_out.size() >= n_gen) { done = true; return; }
                lin_out.push_back(t);
            };
            emit_lin(y);
            DflCtl ctl;
            int32_t d[8], in[8], ys[16]; float conf[8], vs[16];
            const int s0 = 0;
            while (!done && m.n_past() + NM < n_ctx) {
                const auto a0 = clk::now();
                m.dfl_draft(&s0, &y, 1, d, conf, dv);
                const auto a1 = clk::now();
                const int w = ctl.pick(conf);
                in[0] = y; std::copy(d, d + w, in + 1);
                m.forward_n(in, w + 1);
                m.topk_rows(m.logits_n(0), V, w + 1, 1, ys, vs);
                int a = 0;
                while (a < w && d[a] == ys[a]) ++a;
                m.commit(a + 1);
                const auto a2 = clk::now();
                ctl.time(w + 1, (float) ms_of(a0, a1), (float) ms_of(a1, a2));
                ctl.seen(conf, w, a);
                ++lin_cy; lin_acc += a;
                for (int k = 0; k < a; ++k) emit_lin(d[k]);
                y = ys[a]; emit_lin(y);
            }
            lin_ms = ms_of(t0, clk::now());

            // --- Pass B: Graphed Hybrid Token-Tree DFlash-2 ---
            m.reset();
            if (depth > 0) m.bench_depth(depth);
            m.prefill(toks.data(), P, false);
            m.topk_rows(m.logits_n(0), 0, 1, 1, &y, &yv);
            const int64_t vr0 = m.tree_graph_replays(), dr0 = m.dfl_graph_replays();
            auto t1 = clk::now();
            done = false;
            auto emit_tr = [&](int32_t t) {
                if (done) return;
                if (tx.is_eog(t) || (int) tree_out.size() >= n_gen) { done = true; return; }
                tree_out.push_back(t);
            };
            emit_tr(y);
            LookupIndex ix, ia;
            for (int32_t t : toks) ix.push(t);
            std::vector<int32_t> hist(toks.begin(), toks.end());
            hist.push_back(y);
            NgramStack ngs;
            ngs.begin_reply(toks);
            int32_t tids[DflCtl::P * 4], lk_buf[16];
            float tprobs[DflCtl::P * 4];
            while (!done && m.n_past() + Q4TreeSpec::MAX_NODES < n_ctx) {
                const auto a0 = clk::now();
                m.dfl_draft_tree(s0, y, tcfg.branch_k, tids, tprobs, dv);
                int lk_n = 0;
                if (tcfg.hybrid) {
                    (void) ngs.offer_stacked(ix, ia, [&](int i) { return hist[(size_t) i]; }, (int) hist.size(), lk_buf, 12, lk_n);
                }
                const Q4TreeBuildResult built = builder.build_dflash(y, tids, tprobs, DflCtl::P, tcfg.branch_k,
                                                                     lk_n > 0 ? lk_buf : nullptr, lk_n);
                const auto a1 = clk::now();
                m.verify_tree(built.spec);
                m.topk_rows(m.logits_n(0), V, built.spec.n, 1, ys, vs);
                const Q4TreeVerifyOut ver = Q4HybridTreeBuilder::verify_greedy(built, ys);
                const auto a2 = clk::now();
                m.commit_tree(built.spec, ver.res.accepted_nodes, ver.res.n_nodes);
                const auto a3 = clk::now();
                builder.stats.record_cycle(built, ver, ms_of(a0, a1), ms_of(a1, a2), ms_of(a2, a3));
                const auto em = ver.res.emitted_tokens();
                for (int32_t t : em) {
                    ix.push(hist.back());
                    hist.push_back(t);
                }
                ngs.observe_tokens(em);
                for (int32_t t : em) emit_tr(t);
                y = ver.res.bonus_token;
            }
            tree_ms = ms_of(t1, clk::now());
            tree_rep_v = m.tree_graph_replays() - vr0;
            tree_rep_d = m.dfl_graph_replays() - dr0;
            builder.stats.graph_replays = tree_rep_v + tree_rep_d;
        } else {
            // --- Pass A: Linear MTP baseline ---
            const hipStream_t st = m.stream();
            const int HW = m.h_width();
            auto prefill_mtp = [&]() -> int32_t {
                m.reset();
                if (depth > 0) m.bench_depth(depth);
                int nl = 0;
                const float * lg0 = nullptr;
                if (m.pchunk() > 0 && P > NM && !getenv("G9_PREFILL_N")) lg0 = m.prefill(toks.data(), P, true);
                for (int s = lg0 ? P : 0; s < P;) {
                    const int n = std::min(NM, P - s);
                    m.forward_n(&toks[s], n);
                    m.commit(n);
                    G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), HW * 4, hipMemcpyDeviceToDevice, st));
                    if (n > 1) G9_CK(hipMemcpyAsync(m.hcat() + HW, m.h_n(0), (size_t) (n - 1) * HW * 4, hipMemcpyDeviceToDevice, st));
                    G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(n - 1), HW * 4, hipMemcpyDeviceToDevice, st));
                    m.mtp(m.hcat(), &toks[s], n, s, false);
                    nl = n; s += n;
                }
                int32_t y0; float yv0;
                m.topk_rows(lg0 ? lg0 : m.logits_n(nl - 1), 0, 1, 1, &y0, &yv0);
                return y0;
            };
            int32_t y = prefill_mtp();
            auto t0 = clk::now();
            bool done = false;
            auto emit_lin = [&](int32_t t) {
                if (done) return;
                if (tx.is_eog(t) || (int) lin_out.size() >= n_gen) { done = true; return; }
                lin_out.push_back(t);
            };
            emit_lin(y);
            const float * ph = m.hpend();
            std::vector<int32_t> pt{y};
            std::vector<int32_t> d(NM), in(NM), ys(NM), nd(NM);
            std::vector<float> vs(NM);
            SpecCtl ctl;
            ctl.init(mtp_d, mc.qwen.qwen4 && ms.spec, ms.vocab);
            ctl.toks(toks.begin(), toks.end()); ctl.tok(y);
            std::vector<int32_t> hs;
            if (ctl.ngk > 0) { hs.assign(toks.begin(), toks.end()); hs.push_back(y); }
            const float gap = ms.gap;
            DraftStop stop; stop.init(joint);
            int32_t tk2[2]; float tv2[2];
            auto draft_lin = [&](const float * lg, int k) {
                if (gap <= 0) { m.topk_rows(lg, 0, 1, 1, &d[k], &vs[0], m.mtp_nlog()); return 2; }
                m.topk_rows(lg, 0, 1, 2, tk2, tv2, m.mtp_nlog()); d[k] = tk2[0];
                const float lead = tv2[0] - tv2[1];
                return stop.on ? stop.see(k, lead) : lead >= gap ? 2 : 1;
            };
            while (!done && m.n_past() + mtp_d + 1 <= n_ctx) {
                const int np = (int) pt.size();
                int ng = ctl.lookup([&](int i) { return hs[i]; }, (int) hs.size(), nd.data(), NL);
                if (ng > 0 && m.n_past() + ng + 1 > n_ctx) ng = 0;
                const bool d0 = ng == 0 || ctl.mtp_first();
                m.mtp_vocab = ctl.draft_vocab();
                const float * lgd = m.mtp(ph, pt.data(), np, m.n_past() - np + 1, d0);
                int more = d0 ? draft_lin(lgd, 0) : 0;
                const int32_t md0 = d0 ? d[0] : -1;
                ng = ctl.take(ng, nd.data(), md0);
                if (ng > 0) std::copy(nd.begin(), nd.begin() + ng, d.begin());
                int dd = ng > 0 ? ng : more > 0;
                for (int k = 1; ng == 0 && k < ctl.mtp_depth() && more == 2; ++k) {
                    lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
                    more = draft_lin(lgd, k); dd += more > 0;
                }
                in[0] = y;
                for (int k = 0; k < dd; ++k) in[k + 1] = d[k];
                m.forward_n(in.data(), dd + 1);
                m.topk_rows(m.logits_n(0), V, dd + 1, 1, ys.data(), vs.data());
                int a = 0;
                while (a < dd && d[a] == ys[a]) ++a;
                m.commit(a + 1);
                ctl.seen(md0, md0 >= 0 && md0 == ys[0], ng, a);
                ++lin_cy; lin_acc += a;
                for (int k = 0; k < a; ++k) emit_lin(d[k]);
                y = ys[a]; emit_lin(y);
                if (ctl.ngk > 0) { for (int k = 0; k < a; ++k) hs.push_back(d[k]); hs.push_back(y); }
                for (int k = 0; k < a; ++k) ctl.tok(d[k]);
                ctl.tok(y);
                ph = m.h_n(0);
                pt.assign(d.begin(), d.begin() + a); pt.push_back(y);
            }
            lin_ms = ms_of(t0, clk::now());

            // --- Pass B: Graphed Hybrid Token-Tree MTP + top-2 alt forks + Lookup Branch B ---
            y = prefill_mtp();
            const int64_t vr0 = m.tree_graph_replays();
            auto t1 = clk::now();
            done = false;
            auto emit_tr = [&](int32_t t) {
                if (done) return;
                if (tx.is_eog(t) || (int) tree_out.size() >= n_gen) { done = true; return; }
                tree_out.push_back(t);
            };
            emit_tr(y);
            ph = m.hpend();
            pt.assign(1, y);
            LookupIndex ix, ia;
            for (int32_t t : toks) ix.push(t);
            std::vector<int32_t> hist(toks.begin(), toks.end());
            hist.push_back(y);
            NgramStack ngs;
            ngs.begin_reply(toks);
            int32_t lk_buf[16];
            Q4MtpStepCand msteps[8];
            const int m_depth = std::max(1, std::min(mtp_d, 6));
            while (!done && m.n_past() + Q4TreeSpec::MAX_NODES <= n_ctx) {
                const auto a0 = clk::now();
                const int np = (int) pt.size();
                m.mtp_vocab = ms.vocab > 0 ? ms.vocab : dv;
                const float * lgd = m.mtp(ph, pt.data(), np, m.n_past() - np + 1, true);
                m.topk_rows(lgd, 0, 1, 2, tk2, tv2, m.mtp_nlog());
                msteps[0] = Q4MtpStepCand::from_top2_logits(tk2[0], tv2[0], tk2[1], tv2[1]);
                int ns = 1;
                for (int k = 1; k < m_depth; ++k) {
                    lgd = m.mtp(m.mtp_h(), &msteps[k - 1].tok0, 1, m.n_past() + k, true);
                    m.topk_rows(lgd, 0, 1, 2, tk2, tv2, m.mtp_nlog());
                    msteps[ns++] = Q4MtpStepCand::from_top2_logits(tk2[0], tv2[0], tk2[1], tv2[1]);
                }
                int lk_n = 0;
                if (tcfg.hybrid) {
                    (void) ngs.offer_stacked(ix, ia, [&](int i) { return hist[(size_t) i]; }, (int) hist.size(), lk_buf, 12, lk_n);
                }
                const Q4TreeBuildResult built = builder.build_mtp(y, msteps, ns, lk_n > 0 ? lk_buf : nullptr, lk_n);
                const auto a1 = clk::now();
                m.verify_tree(built.spec);
                m.topk_rows(m.logits_n(0), V, built.spec.n, 1, ys.data(), vs.data());
                const Q4TreeVerifyOut ver = Q4HybridTreeBuilder::verify_greedy(built, ys.data());
                const auto a2 = clk::now();
                m.commit_tree(built.spec, ver.res.accepted_nodes, ver.res.n_nodes);
                // Gather winning path h_n rows contiguously into hcat() for the next MTP step
                for (int k = 0; k < ver.res.n_nodes; ++k) {
                    G9_CK(hipMemcpyAsync(m.hcat() + (size_t) k * HW, m.h_n(ver.res.accepted_nodes[k]),
                                         (size_t) HW * sizeof(float), hipMemcpyDeviceToDevice, st));
                }
                const auto a3 = clk::now();
                builder.stats.record_cycle(built, ver, ms_of(a0, a1), ms_of(a1, a2), ms_of(a2, a3));
                const auto em = ver.res.emitted_tokens();
                for (int32_t t : em) {
                    ix.push(hist.back());
                    hist.push_back(t);
                }
                ngs.observe_tokens(em);
                for (int32_t t : em) emit_tr(t);
                y = ver.res.bonus_token;
                ph = m.hcat();
                pt = em;
            }
            tree_ms = ms_of(t1, clk::now());
            tree_rep_v = m.tree_graph_replays() - vr0;
            builder.stats.graph_replays = tree_rep_v;
        }

        const size_t n_cmp = std::max(lin_out.size(), tree_out.size());
        int diffs = 0;
        for (size_t i = 0; i < n_cmp; ++i) {
            if (i >= lin_out.size() || i >= tree_out.size() || lin_out[i] != tree_out[i]) ++diffs;
        }
        const uint64_t h_lin = fnv_toks(lin_out), h_tree = fnv_toks(tree_out);
        const double lin_tps = lin_ms > 0 ? lin_out.size() * 1e3 / lin_ms : 0.0;
        const double tree_tps = tree_ms > 0 ? tree_out.size() * 1e3 / tree_ms : 0.0;
        const double lin_tpp = lin_cy > 0 ? (double) (lin_acc + lin_cy) / (double) lin_cy : 0.0;
        const double speedup = lin_tps > 0 ? tree_tps / lin_tps : 0.0;
        printf("tree-bench (%s, n=%zu, hybrid=%d):\n", use_dfl ? "dflash" : "mtp", lin_out.size(), (int) tcfg.hybrid);
        printf("  linear: %.2f s (%.1f tok/s), %.2f tok/pass, %lld cycles, hash=%016llx\n",
               lin_ms / 1e3, lin_tps, lin_tpp, (long long) lin_cy, (unsigned long long) h_lin);
        printf("  tree:   %.2f s (%.1f tok/s, %.2fx), %.2f tok/pass, %.2f nodes/cyc, %lld cycles, alt_recoveries=%lld (lookup=%lld), graph_replays=%lld (verify=%lld, dfl=%lld), hash=%016llx\n",
               tree_ms / 1e3, tree_tps, speedup, builder.stats.tok_per_pass(), builder.stats.mean_nodes(),
               (long long) builder.stats.cycles, (long long) builder.stats.alt_recoveries, (long long) builder.stats.lookup_recoveries,
               (long long) builder.stats.graph_replays, (long long) tree_rep_v, (long long) tree_rep_d, (unsigned long long) h_tree);
        printf("  parity: diffs=%d/%zu (%s) -> %s\n", diffs, n_cmp, h_lin == h_tree ? "hash-match" : "hash-mismatch",
               (diffs == 0 && h_lin == h_tree) ? "PASS" : "FAIL");
        return (diffs == 0 && h_lin == h_tree) ? 0 : 1;
    }
    if (!dflash.empty()) {   // greedy: a DFlash2 block of drafts a cycle, verified in one forward_n (or verify_tree when G9_Q4_TREE=1)
        if (sp.temp > 0) fprintf(stderr, "g9-gen: --dflash decodes greedy (temp ignored)\n");
        auto ms_of = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const int P = (int) toks.size(), DP = DflCtl::P;
        const int dv = draft_vocab >= 0 ? draft_vocab : 98304;
        auto t0 = clk::now();
        m.prefill(toks.data(), P, false);
        int32_t y; float yv;
        m.topk_rows(m.logits_n(0), 0, 1, 1, &y, &yv);
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        int n_out = 0; bool done = false;
        auto emit = [&](int32_t t) {
            if (done) return;
            if (tx.is_eog(t) || n_out >= n_gen) { done = true; return; }
            printf("%s", tx.piece(t).c_str()); fflush(stdout); ++n_out;
        };
        emit(y);
        const Q4TreeCfg tcfg = Q4TreeCfg::from_env();
        const bool use_tree = tcfg.enabled && m.cfg().qwen4 && !m.split();
        Q4HybridTreeBuilder tree_builder(tcfg);
        LookupIndex tree_ix, tree_ia;
        std::vector<int32_t> tree_hist;
        NgramStack tree_ngs;
        if (use_tree && tcfg.hybrid) {
            for (int32_t t : toks) tree_ix.push(t);
            tree_hist.assign(toks.begin(), toks.end());
            tree_hist.push_back(y);
            tree_ngs.begin_reply(toks);
        }
        const int64_t tree_vr0 = m.tree_graph_replays(), tree_dr0 = m.dfl_graph_replays();
        DflCtl ctl;
        int32_t d[8], in[8], ys[16]; float conf[8], vs[16];
        const int s0 = 0;
        double msd = 0, msv = 0;
        while (!done && m.n_past() + NM < n_ctx) {
            if (use_tree) {
                int32_t tids[DflCtl::P * 4], lk_buf[16];
                float tprobs[DflCtl::P * 4];
                const auto a0 = clk::now();
                m.dfl_draft_tree(s0, y, tcfg.branch_k, tids, tprobs, dv);
                int lk_n = 0;
                if (tcfg.hybrid) {
                    (void) tree_ngs.offer_stacked(tree_ix, tree_ia, [&](int i) { return tree_hist[(size_t) i]; },
                                                  (int) tree_hist.size(), lk_buf, 12, lk_n);
                }
                const Q4TreeBuildResult built = tree_builder.build_dflash(y, tids, tprobs, DflCtl::P, tcfg.branch_k,
                                                                          lk_n > 0 ? lk_buf : nullptr, lk_n);
                const auto a1 = clk::now();
                m.verify_tree(built.spec);
                m.topk_rows(m.logits_n(0), V, built.spec.n, 1, ys, vs);
                const Q4TreeVerifyOut ver = Q4HybridTreeBuilder::verify_greedy(built, ys);
                m.commit_tree(built.spec, ver.res.accepted_nodes, ver.res.n_nodes);
                const auto a2 = clk::now();
                msd += ms_of(a0, a1); msv += ms_of(a1, a2);
                tree_builder.stats.record_cycle(built, ver, ms_of(a0, a1), ms_of(a1, a2), 0.0);
                const auto em = ver.res.emitted_tokens();
                if (tcfg.hybrid) {
                    for (int32_t t : em) { tree_ix.push(tree_hist.back()); tree_hist.push_back(t); }
                    tree_ngs.observe_tokens(em);
                }
                for (int32_t t : em) emit(t);
                y = ver.res.bonus_token;
                continue;
            }
            const auto a0 = clk::now();
            m.dfl_draft(&s0, &y, 1, d, conf, dv);
            const auto a1 = clk::now();
            const int w = ctl.pick(conf);
            in[0] = y; std::copy(d, d + w, in + 1);
            m.forward_n(in, w + 1);
            m.topk_rows(m.logits_n(0), V, w + 1, 1, ys, vs);
            int a = 0;
            while (a < w && d[a] == ys[a]) ++a;
            m.commit(a + 1);
            const auto a2 = clk::now();
            msd += ms_of(a0, a1); msv += ms_of(a1, a2);
            ctl.time(w + 1, (float) ms_of(a0, a1), (float) ms_of(a1, a2));
            ctl.seen(conf, w, a);
            for (int k = 0; k < a; ++k) emit(d[k]);
            y = ys[a]; emit(y);
        }
        auto t2 = clk::now();
        const double tp = ms_of(t0, t1) / 1e3, tg = ms_of(t1, t2) / 1e3;
        fprintf(stderr, "\n\nprefill %d tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", P, tp, P / tp, n_out, tg, n_out / tg);
        if (use_tree) {
            const double cy = std::max(1.0, (double) tree_builder.stats.cycles);
            const int64_t v_rep = m.tree_graph_replays() - tree_vr0;
            const int64_t d_rep = m.dfl_graph_replays() - tree_dr0;
            fprintf(stderr, "dflash-tree: %lld cycles, %.2f nodes/cyc, %.2f accepted/cyc (%.2f tok/pass), alt_recoveries=%lld (lookup=%lld), graph_replays=%lld (verify=%lld, dfl=%lld), draft %.2f ms, verify %.2f ms\n",
                    (long long) tree_builder.stats.cycles, tree_builder.stats.mean_nodes(), tree_builder.stats.mean_accepted(),
                    tree_builder.stats.tok_per_pass(), (long long) tree_builder.stats.alt_recoveries, (long long) tree_builder.stats.lookup_recoveries,
                    (long long) (v_rep + d_rep), (long long) v_rep, (long long) d_rep, msd / cy, msv / cy);
            return 0;
        }
        const double cy = std::max(1L, ctl.n_cyc);
        fprintf(stderr, "dflash: %ld cycles, %.2f drafts and %.2f accepted a cycle; draft %.2f ms, verify %.2f ms a cycle; confidence scale %.2f\naccepted:", ctl.n_cyc,
                ctl.n_dr / cy, ctl.n_acc / cy, msd / cy, msv / cy, ctl.cal);
        for (int k = 0; k <= DP; ++k) fprintf(stderr, " %ld", ctl.hist[k]);
        fprintf(stderr, "\nby place (tried, held, mean confidence):");
        for (int k = 0; k < DP; ++k) fprintf(stderr, " %ld %.2f %.2f |", ctl.tried[k], ctl.ok[k] / std::max(1.0, (double) ctl.tried[k]), ctl.cs[k] / std::max(1.0, (double) ctl.tried[k]));
        fprintf(stderr, "\nverify ms by columns:");
        for (int k = 1; k <= DP + 1; ++k) fprintf(stderr, " %.1f", ctl.tv[k]);
        fprintf(stderr, "\n");
        return 0;
    }
    Sampler smp(sp, m.n_vocab());
    std::vector<float> lg(m.n_vocab());
    if (mtp_d > 0) {   // greedy MTP: draft mtp_d tokens with the nextn head, verify them in one forward_n
        if (!m.has_mtp()) { fprintf(stderr, "g9-gen: this file has no MTP head\n"); return 1; }
        if (mtp_d > NM - 1) { fprintf(stderr, "g9-gen: --mtp 1..%d\n", NM - 1); return 1; }
        if (sp.temp > 0) fprintf(stderr, "g9-gen: --mtp decodes greedy (temp ignored)\n");
        const hipStream_t st = m.stream();
        auto t0 = clk::now();
        const int P = (int) toks.size();
        int nl = 0;
        const float * lg0 = nullptr;
        if (m.pchunk() > 0 && P > NM && !getenv("G9_PREFILL_N")) lg0 = m.prefill(toks.data(), P, true);   // GEMM prefill (+ MTP pairs)
        for (int s = lg0 ? P : 0; s < P;) {   // prefill: forward_n chunks; MTP pairs (h_{j-1}, x_j) at MTP position j
            const int n = std::min(NM, P - s);
            m.forward_n(&toks[s], n);
            m.commit(n);
            const int HW = m.h_width();   // qwen4exp: the hc-wide residual
            G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), HW * 4, hipMemcpyDeviceToDevice, st));
            if (n > 1) G9_CK(hipMemcpyAsync(m.hcat() + HW, m.h_n(0), (size_t) (n - 1) * HW * 4, hipMemcpyDeviceToDevice, st));
            G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(n - 1), HW * 4, hipMemcpyDeviceToDevice, st));
            m.mtp(m.hcat(), &toks[s], n, s, false);
            nl = n; s += n;
        }
        int32_t y; float yv;
        m.topk_rows(lg0 ? lg0 : m.logits_n(nl - 1), 0, 1, 1, &y, &yv);
        auto t1 = clk::now();
        if (!chat && !pfile) printf("%s", prompt.c_str());
        fflush(stdout);
        // pending MTP pairs: h rows (device, contiguous) and their tokens; the last pair's logits give draft 0
        const float * ph = m.hpend();
        std::vector<int32_t> pt{y};
        int n_out = 0, cycles = 0, acc_tot = 0;
        std::vector<int> hist(NM, 0);   // accepted drafts a cycle (lookup cycles: up to NM - 1)
        bool done = false;
        auto emit = [&](int32_t t) {
            if (tx.is_eog(t) || n_out >= n_gen) { done = true; return; }
            printf("%s", tx.piece(t).c_str()); fflush(stdout); ++n_out;
        };
        emit(y);
        std::vector<int32_t> d(NM), in(NM), ys(NM), nd(NM); std::vector<float> vs(NM);
        // spec_ctl.h: the depth (1 .. --mtp) from the acceptance so far, and lookup drafts (Qwen4 default; G9_SPEC_ADAPT)
        SpecCtl ctl;
        ctl.init(mtp_d, mc.qwen.qwen4 && ms.spec, ms.vocab);
        ctl.toks(toks.begin(), toks.end()); ctl.tok(y);
        std::vector<int32_t> hs;   // prompt + output, the pending token last (the lookup's history)
        if (ctl.ngk > 0) { hs.assign(toks.begin(), toks.end()); hs.push_back(y); }
        // G9_MTP_PROF=1: GPU time a cycle by phase (events; every phase ends in its top-k's stream sync):
        // draft body, draft lm_head, draft top-k, verify body, verify lm_head, verify top-k, commit + host
        const bool prof = getenv("G9_MTP_PROF") != nullptr;
        // Correctness only: fingerprint real MTP verification rows. Mode 2
        // also verifies a different proposal and discards it before retrying.
        const char * verify_check = getenv("G9_MTP_VERIFY_CHECK");
        const bool cancel_verify = verify_check && !strcmp(verify_check, "2");
        const bool hash_verify = cancel_verify || (verify_check && !strcmp(verify_check, "1"));
        // drop_n() clears rank 0 only: under a row or tensor split a commit() after it throws there and really commits on the other
        // ranks, so the "nothing left to commit" probe is for one card and the layer split. The retry's forward_n sets every rank again.
        const auto env_on = [](const char * v) { const char * e = getenv(v); return e && *e; };
        const bool probe_commit = !env_on("G9_RSPLIT") && !env_on("G9_TSPLIT");
        std::vector<float> verify_row(hash_verify ? V : 0);
        std::vector<int32_t> trial(cancel_verify ? NM : 0);
        uint64_t verify_hash = 1469598103934665603ull;
        int verified_rows = 0, max_width = 0, cancelled = 0, partial = 0, full = 0;
        m.mtp_vocab = ms.vocab;   // reduced draft vocab (first N ids); --draft-vocab, G9_MTP_VOCAB or the head file
        // gap g (--mtp-gap, G9_MTP_GAP or the head file): adaptive depth - draft k + 1 only while draft k's top-1 logit leads its top-2 by >= g
        // (a Qwen4 head file's gap: DraftStop in its place, as g9-server)
        const float gap = ms.gap;
        DraftStop stop;
        stop.init(joint);
        int32_t tk2[2]; float tv2[2]; long dsum = 0;
        auto draft = [&](const float * lg, int k) {   // top-1 into d[k]. 0: leave it out, 1: it is the last, 2: go on
            if (gap <= 0) { m.topk_rows(lg, 0, 1, 1, &d[k], &vs[0], m.mtp_nlog()); return 2; }
            m.topk_rows(lg, 0, 1, 2, tk2, tv2, m.mtp_nlog()); d[k] = tk2[0];
            const float lead = tv2[0] - tv2[1];
            return stop.on ? stop.see(k, lead) : lead >= gap ? 2 : 1;
        };
        hipEvent_t pe[4] = {}; double pms[7] = {}; bool p3 = false;
        if (prof) { for (auto & e : pe) G9_CK(hipEventCreate(&e)); G9_CK(hipEventCreate(&m.prof_lm)); }
        auto el = [](hipEvent_t a, hipEvent_t b) { float ms; G9_CK(hipEventElapsedTime(&ms, a, b)); return (double) ms; };
        auto pbeg = [&]() { if (prof) { G9_CK(hipEventRecord(pe[0], st)); if (p3) { G9_CK(hipEventSynchronize(pe[0])); pms[6] += el(pe[3], pe[0]); p3 = false; } } };
        auto pmid = [&]() { if (prof) G9_CK(hipEventRecord(pe[1], st)); };
        auto pend = [&](int s) {
            if (!prof) return;
            G9_CK(hipEventRecord(pe[2], st)); G9_CK(hipEventSynchronize(pe[2]));
            pms[s] += el(pe[0], m.prof_lm); pms[s + 1] += el(m.prof_lm, pe[1]); pms[s + 2] += el(pe[1], pe[2]);
            if (s == 3) { G9_CK(hipEventRecord(pe[3], st)); p3 = true; }
        };
        while (!done) {
            if (m.n_past() + mtp_d + 1 > n_ctx) break;
            const int np = (int) pt.size();
            int ng = ctl.lookup([&](int i) { return hs[i]; }, (int) hs.size(), nd.data(), NL);
            if (ng > 0 && m.n_past() + ng + 1 > n_ctx) ng = 0;
            const bool d0 = ng == 0 || ctl.mtp_first();   // the MTP head drafts token 0 (else it only takes the pairs)
            m.mtp_vocab = ctl.draft_vocab();
            pbeg();
            const float * lgd = m.mtp(ph, pt.data(), np, m.n_past() - np + 1, d0);
            pmid();
            int more = d0 ? draft(lgd, 0) : 0;
            pend(0);
            const int32_t md0 = d0 ? d[0] : -1;
            ng = ctl.take(ng, nd.data(), md0);
            if (ng > 0) std::copy(nd.begin(), nd.begin() + ng, d.begin());
            int dd = ng > 0 ? ng : more > 0;   // drafts this cycle
            for (int k = 1; ng == 0 && k < ctl.mtp_depth() && more == 2; ++k) {
                pbeg();
                lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
                pmid();
                more = draft(lgd, k); dd += more > 0;
                pend(0);
            }
            dsum += dd;
            in[0] = y;
            for (int k = 0; k < dd; ++k) in[k + 1] = d[k];
            if (cancel_verify && cancelled < 4) {
                const int before = m.n_past();
                std::copy_n(in.begin(), dd + 1, trial.begin());
                trial[0] = (trial[0] + 1) % V;
                m.forward_n(trial.data(), dd + 1);
                int32_t ignored_id; float ignored_value;
                m.topk_rows(m.logits_n(dd), V, 1, 1, &ignored_id, &ignored_value);
                m.drop_n();
                if (m.n_past() != before) throw std::runtime_error("MTP cancellation moved the committed cursor");
                if (probe_commit) {
                    bool rejected = false;
                    try { m.commit(1); }
                    catch (const std::runtime_error & ex) {
                        if (strcmp(ex.what(), "qwen35: commit count")) throw;
                        rejected = true;
                    }
                    if (!rejected) throw std::runtime_error("MTP cancellation left a committable proposal");
                }
                ++cancelled;
            }
            pbeg();
            m.forward_n(in.data(), dd + 1);
            pmid();
            m.topk_rows(m.logits_n(0), V, dd + 1, 1, ys.data(), vs.data());
            pend(3);
            int a = 0;
            while (a < dd && d[a] == ys[a]) ++a;
            if (hash_verify) {
                max_width = std::max(max_width, dd + 1);
                for (int col = 0; col <= dd; ++col) {
                    m.row_to_host(m.logits_n(col), verify_row.data());
                    for (float f : verify_row) {
                        if (!std::isfinite(f)) throw std::runtime_error("nonfinite MTP verification logit");
                        uint32_t bits;
                        memcpy(&bits, &f, sizeof bits);
                        verify_hash = (verify_hash ^ bits) * 1099511628211ull;
                    }
                    ++verified_rows;
                }
                if (a < dd) ++partial; else ++full;
            }
            m.commit(a + 1);
            ctl.seen(md0, md0 >= 0 && md0 == ys[0], ng, a);
            ++cycles; acc_tot += a; ++hist[std::min(a, NM - 1)];
            for (int k = 0; k < a && !done; ++k) emit(d[k]);
            y = ys[a];
            if (!done) emit(y);
            if (ctl.ngk > 0) { for (int k = 0; k < a; ++k) hs.push_back(d[k]); hs.push_back(y); }
            for (int k = 0; k < a; ++k) ctl.tok(d[k]);
            ctl.tok(y);
            ph = m.h_n(0);
            pt.assign(d.begin(), d.begin() + a); pt.push_back(y);
        }
        auto t2 = clk::now();
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %d tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", P, tp, P / tp, n_out, tg, n_out / tg);
        fprintf(stderr, "mtp depth %d: %d cycles, %.2f drafts accepted a cycle (%.1f %%), %.2f tokens a cycle; accepted-count histogram:",
                mtp_d, cycles, (double) acc_tot / std::max(1, cycles), 100.0 * acc_tot / std::max(1, cycles * mtp_d),
                (double) (acc_tot + cycles) / std::max(1, cycles));
        for (int k = 0; k < NM; ++k) fprintf(stderr, " %d", hist[k]);
        fprintf(stderr, "\n");
        if (ctl.adapt || ctl.ngk > 0)
            fprintf(stderr, "spec: depth 2 in %ld of %ld cycles (adapt %d), draft vocab %d in %ld; lookup (k >= %d) %ld cycles, %ld drafts, %ld accepted (%.1f %%)\n",
                    ctl.n_d2, ctl.n_cyc, (int) ctl.adapt, ctl.vfix > 0 ? ctl.vfix : ctl.vcut, ctl.n_vcut, ctl.ngk, ctl.n_ng, ctl.n_ng_dr, ctl.n_ng_acc, 100.0 * ctl.n_ng_acc / std::max(1L, ctl.n_ng_dr));
        if (gap > 0) fprintf(stderr, "adaptive depth (gap %.2f): %.2f drafts a cycle\n", gap, (double) dsum / std::max(1, cycles));
        if (hash_verify)
            fprintf(stderr, "mtp verification: cycles=%d rows=%d width=%d cancelled=%d partial=%d full=%d hash=%016llx\n",
                    cycles, verified_rows, max_width, cancelled, partial, full, (unsigned long long) verify_hash);
        if (prof) {
            const char * nm[7] = {"draft body", "draft lm_head", "draft top-k", "verify body", "verify lm_head", "verify top-k", "commit + host"};
            double tot = 0;
            for (double v : pms) tot += v;
            fprintf(stderr, "mtp prof, ms a cycle:");
            for (int i = 0; i < 7; ++i) fprintf(stderr, " %s %.2f |", nm[i], pms[i] / std::max(1, cycles));
            fprintf(stderr, " total %.2f (wall %.2f)\n", tot / std::max(1, cycles), tg * 1e3 / std::max(1, cycles));
        }
        return 0;
    }
    auto t0 = clk::now();
    {   // prefill: forward_n chunks (bit-identical to decode(), several columns a matvec), the last token by decode()
        static const bool one = getenv("G9_PREFILL_1") != nullptr;
        const int P = (int) toks.size();
        int s = 0;
        try {
            if (!one && m.pchunk() > 0 && P > NM && !getenv("G9_PREFILL_N")) { m.prefill(toks.data(), P, false); s = P; }   // GEMM prefill
            while (!one && s + 1 < P) { const int n = std::min(NM, P - 1 - s); m.forward_n(&toks[s], n); m.commit(n); s += n; }
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: chunked prefill off (%s)\n", e.what()); m.reset(); s = 0; }
        for (; s < P; ++s) m.decode(toks[s]);
        for (int32_t t : toks) smp.accept(t);
        smp.begin_reply();
    }
    const int K = smp.topk_needed();
    std::vector<int32_t> tki(64); std::vector<float> tkv(64);
    auto next = [&]() { if (K) m.topk_to_host(K, tki.data(), tkv.data()); else m.logits_to_host(lg.data()); };
    next();
    auto t1 = clk::now();
    if (!chat && !pfile) printf("%s", prompt.c_str());
    fflush(stdout);
    int n = 0;
    for (; n < n_gen; ++n) {
        const int32_t t = K ? smp.sample_topk(tki.data(), tkv.data(), K) : smp.sample(lg.data());
        smp.accept(t);
        if (tx.is_eog(t)) break;
        printf("%s", tx.piece(t).c_str());
        fflush(stdout);
        m.decode(t);
        next();
    }
    auto t2 = clk::now();
    const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
            toks.size() / tp, n, tg, n / tg);
    return 0;
    } catch (const std::exception & e) { fprintf(stderr, "g9-gen: %s\n", e.what()); return 1; }
}
