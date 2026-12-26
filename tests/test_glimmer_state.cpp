// Muse Glimmer 1.5 on the GPU: the sliding-window ring, decode / verify graphs, DFlash-2 draft graphs, checkpoints. All by bits.
//
//   test_glimmer_state MODEL.gguf [DFLASH.gguf] [--n LEN (6500)] [--only PART[:DEPTH,..]] [--widths 1,2,..]     (G9_TSPLIT=0,1 or 0,1,2,3 or one card, as g9-gen)
//
// Four ranks on two cards: G9_ALLOW_DUP_DEVS=1 G9_TSPLIT=0,1,0,1. The sums then go through the host (comm_n.h's host-sync mode): the same bits
// as four cards, much slower, and no decode graphs, so "graphs on = off" is a repeat there and says so.
//
// --only: one part (mirror, graphs, slots, prefill, rewind, ckpt, archive, draft), and of graphs / slots / prefill / ckpt / draft some depths (--widths: the columns of graphs): everything in one run heats two
// air-cooled cards past 80 C HBM (a prefill of 3000 tokens alone reaches 76), so on a shared bench machine each part is a run of
// its own, the deep ones with G9_PCHUNK=256 (a ring of 2303 rows wraps sooner than one of 3071).
//
// The CMake target test_glimmer_state (G9_GLIMMER_TESTS); it needs a card and the model. A comparison a run leaves out says SKIP and why:
// "ok" always has a number of rows behind it.
//   mirror:   (a split) the residual stream of every rank after a prefill, decodes and verifies: the same bits on all of them
//   graphs:   decode() and forward_n() of several widths at depths below, across and past the ring's wrap: graphs on = off
//   slots:    four sequences at four depths, one of them crossing the ring's wrap, decode_batch of 1 .. 4 of them in changing orders =
//             each one alone by decode(), and what decode() gives after it; ms a step of 1, 2, 3 and 4 slots
//   prefill:  tokens read as a chunk = the same tokens decoded, at depths around the wrap (KLD; both paths round differently)
//   rewind:   min_rewind() / rewind_floor() after a wrap, and a rewind by the ring gives the first pass's logits again
//   ckpt:     state_regions() saved at n, the state read on past the window, restored: the same logits and drafts as before, and
//             the same again after 200 more tokens
//   archive:  the same through ConvArchive (state + global rows) after another conversation overwrote everything
//   draft:    drafts and their probabilities at many anchors: graphs on = off
#include "glimmer.h"
#include "../src/models/muse-glimmer/dflash2.h"
#include "ckpt.h"
#include "config.h"
#include "model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace g9;
static int g_fail = 0;
static void skip(const std::string & what) { printf("  SKIP %s\n", what.c_str()); fflush(stdout); }
static void check(bool ok, const std::string & what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fflush(stdout); g_fail += !ok; }
using Rows = std::vector<std::vector<float>>;

// between steps: wait while a card is warm (G9_TEST_COOL: HBM / junction C to stop at, default 66; back on 12 below), so that a long gate
// stays inside a bench machine's limits
static void cool() {
    static const int lim = getenv("G9_TEST_COOL") ? atoi(getenv("G9_TEST_COOL")) : 66;
    auto hottest = [] {
        int m = 0;
        for (int c = 0; c < 8; ++c)
            for (int h = 0; h < 16; ++h)
                for (int t = 2; t <= 3; ++t) {
                    const std::string p = "/sys/class/drm/card" + std::to_string(c) + "/device/hwmon/hwmon" + std::to_string(h) + "/temp" + std::to_string(t) + "_input";
                    if (FILE * f = fopen(p.c_str(), "r")) { int v = 0; if (fscanf(f, "%d", &v) == 1) m = std::max(m, v / 1000); fclose(f); }
                }
        return m;
    };
    if (lim <= 0 || hottest() < lim) return;
    for (int i = 0; i < 600 && hottest() >= lim - 12; ++i) std::this_thread::sleep_for(std::chrono::seconds(1));
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_glimmer_state MODEL.gguf [DFLASH.gguf] [--n LEN]\n"); return 2; }
    std::string dfl, only;
    int LEN = 6500;
    std::vector<int> only_d, widths = {1, 2, 5, 8, 9, 16, 17, 24};
    auto list = [](const char * p) { std::vector<int> v; for (std::string s = std::string(p) + ","; !s.empty(); s.erase(0, s.find(',') + 1)) v.push_back(atoi(s.c_str())); return v; };
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--n") && i + 1 < argc) LEN = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--widths") && i + 1 < argc) widths = list(argv[++i]);
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) {
            only = argv[++i];
            const size_t c = only.find(':');
            if (c != std::string::npos) {
                only_d = list(only.c_str() + c + 1);
                only.resize(c);
            }
        }
        else dfl = argv[i];
    }
    auto part = [&](const char * p) { return only.empty() || only == p; };
    auto depths = [&](std::vector<int> all) { return only_d.empty() ? all : only_d; };
    GGUFFile f;
    f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    GlimmerOptions go;
    go.n_ctx = LEN + 600;
    if (part("slots")) go.n_slots = 4;
    Glimmer m(f, mc.glim, go);
    G9_CK(hipSetDevice(m.home_device()));
    const int V = m.n_vocab(), W = m.swa_rows();
    // text-like tokens: a phrase book, repeated with changes
    std::vector<int32_t> T(LEN + 600);
    uint32_t s = 7;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return s >> 8; };
    for (size_t i = 0; i < T.size(); ++i) T[i] = i > 300 && rnd() % 8 ? T[i - 200 - (i / 1000) % 3] : 1000 + (int32_t) (rnd() % 60000);

    std::unique_ptr<DFlash2Drafter> dft;
    DFlash2Ctx dc;
    if (!dfl.empty()) {   // as g9-gen
        DFlash2Target tg;
        tg.embed = DFlash2Target::embed_from(f, f.at("token_embd.weight"));
        tg.lm_head = [&m](const float * h, const void * hq8, int rows, float * lg, int64_t ld, hipStream_t st) { m.lm_head_raw(h, hq8, rows, lg, ld, st); };
        if (m.tsplit() && m.lm_split()) {
            tg.peer.dev0 = m.home_device(); tg.peer.dev1 = m.peer_device(); tg.peer.st1 = m.peer_stream(); tg.peer.lm_split = true;
            tg.peer.v_loc0 = m.lm_local_vocab(0); tg.peer.v_loc1 = m.lm_local_vocab(1); tg.peer.v_off1 = m.lm_vocab_off(1);
            tg.peer.ts_sum = [&m](int r, float * x, size_t n, hipStream_t st) { m.ts_sum_rank(r, x, n, st); };
            tg.peer.ts_next_slot = [&m](int r) { GlTsSlot g = m.ts_next_slot(r); return DflTsSlot{g.mine, g.other, g.f_mine, g.f_other, g.err, g.limit, g.seq}; };
            tg.peer.ts_exec = [&m](const std::function<void()> & a, const std::function<void()> & b) { m.ts_exec(a, b); };
            tg.peer.lm_head_local = [&m](int r, const float * h, const void * q, int rows, float * lg, int64_t ld, hipStream_t st) { m.lm_head_local(r, h, q, rows, lg, ld, st); };
            if (m.lm_w4_ok()) tg.peer.lm_head_local_y = [&m](int r, const uint32_t * y, int rows, float * lg, int64_t ld, hipStream_t st) { m.lm_head_local_y(r, y, rows, lg, ld, st); };
            tg.peer.tap_buffer_rank = [&m](int r) { return m.tap_buffer_rank(r); };
        }
        dft = std::make_unique<DFlash2Drafter>(dfl, V, tg, m.stream());
        dft->set_gemm(m.gemm_ptr());
        if (dft->tsplit()) m.set_tap_both(true);
        m.set_tap_layers(std::vector<int>(dft->taps(), dft->taps() + dfl2::NTAP));
        if (dft->tsplit()) m.set_on_tap_rank([&](int r, const float * rows, int n, int p) { dft->ingest_rank(r, dc, rows, n, p); });
        else m.on_tap = [&](const float * rows, int n, int p) { dft->ingest(dc, rows, n, p); };
        dft->alloc_ctx(dc);
    }
    printf("%s, %s: window ring of %d rows, %d tokens%s\n", argv[1], m.tsplit() ? ("tensor split over " + std::to_string(m.n_ranks()) + " ranks").c_str() : "one card",
           W, LEN, m.graphs_ok() ? "" : ", no decode graphs (two ranks on a card, or sums on the host)");

    auto rewind = [&](int n) { m.set_n_past(n); if (dft) DFlash2Drafter::trim(dc, n); };
    auto dec = [&](int at, int n) {   // n decodes of T[at ..]
        Rows r;
        for (int i = 0; i < n; ++i) { m.decode(T[at + i]); r.emplace_back(V); m.logits_to_host(r.back().data()); }
        return r;
    };
    auto ver = [&](int at, int n) {   // one verify
        Rows r;
        m.forward_n(&T[at], n);
        for (int i = 0; i < n; ++i) { r.emplace_back(V); m.row_to_host(m.logits_n(i), r.back().data()); }
        m.commit(0);
        return r;
    };
    auto diff = [&](const Rows & a, const Rows & b) { int d = a.size() != b.size(); for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) d += memcmp(a[i].data(), b[i].data(), (size_t) V * 4) != 0; return d; };

    // ---- the ranks hold the same residual stream: the last layers' inputs carry every sum before them
    if (part("mirror") && m.tsplit()) {
        const std::vector<int> was = m.tap_layers();
        const int nl = m.cfg().n_layer;
        if (was.empty()) m.set_tap_layers({0, 1, nl / 2, nl - 1});
        m.set_tap_both(true);
        std::vector<int> devs = m.peer_devices();
        devs.insert(devs.begin(), m.home_device());
        int bad = 0, n_rows = 0;
        auto same = [&] {
            const size_t row = m.tap_layers().size() * (size_t) m.n_embd(), n = m.tap_rows() * row;
            std::vector<uint32_t> a(n), b(n);
            for (size_t r = 0; r < devs.size(); ++r) {
                G9_CK(hipSetDevice(devs[r]));
                G9_CK(hipDeviceSynchronize());
                G9_CK(hipMemcpy((r ? b : a).data(), m.tap_buffer_rank((int) r), n * 4, hipMemcpyDeviceToHost));
                for (int k = 0; r && k < m.tap_rows(); ++k, ++n_rows) bad += memcmp(&a[k * row], &b[k * row], row * 4) != 0;
            }
            G9_CK(hipSetDevice(m.home_device()));
        };
        m.reset(); dc.reset();
        cool(); m.prefill(T.data(), 600); same();                          // fp16 sums
        for (int i = 0; i < 4; ++i) { m.decode(T[600 + i]); same(); }      // fp32 sums, plain and by graph
        for (int n : {2, 5, 16, 24}) for (int k = 0; k < 3; ++k) { m.forward_n(&T[604], n); same(); rewind(604); }
        m.set_tap_both(dft && dft->tsplit());
        if (was.empty()) m.set_tap_layers({});
        check(n_rows > 0 && bad == 0, "the residual stream of ranks 1 .. " + std::to_string(devs.size() - 1) + " = rank 0's, by bits (" + std::to_string(bad) + " of " +
              std::to_string(n_rows) + " rows differ)");
        m.reset(); dc.reset();
    } else if (only == "mirror") skip("mirror: one card");
    // ---- graphs and the rewind by the ring, at depths around the wrap
    if (part("graphs")) {
    int bad_g = 0, bad_v = 0, bad_c = 0, rows_g = 0, n_wrap = 0;
    int cmp_g = 0, cmp_v = 0, cmp_c = 0, cmp_past = 0, n_depth = 0;   // rows compared; of verify = decode, those past the ring's wrap
    bool okr = true;
    m.reset(); dc.reset();
    int at = 0;
    for (int d : depths({70, 900, W - 30, W + 5, 2 * W - 12, LEN - 40})) {
        if (d <= at || d + 40 > LEN) { skip("graphs at " + std::to_string(d) + ": not past the last depth, or no 40 tokens after it (--n " + std::to_string(LEN) + ")"); continue; }
        cool(); m.prefill(&T[at], d - at); at = d; ++n_depth; n_wrap += d > W;
        for (int pass = 0; pass < (widths[0] != 1 ? 0 : only.empty() ? 2 : 1); ++pass) {   // seen, captured, then replays
            m.set_graphs(false);
            const Rows a = dec(d, 24); rewind(d);
            m.set_graphs(true);
            const Rows b = dec(d, 24); rewind(d);
            bad_g += diff(a, b); rows_g += 24; cmp_g += 24;
        }
        for (int n : widths) {
            cool();
            m.set_graphs(false);
            const Rows a = n > 1 ? ver(d, n) : dec(d, 1); rewind(d);
            if (n > 1) {   // on both sides of the wrap (a column alone is a decode already)
                const Rows c = dec(d, n); rewind(d);
                bad_c += diff(a, c); cmp_c += n; cmp_past += std::max(0, std::min(n, d + n - W));
            }
            m.set_graphs(true);
            for (int k = 0; k < 4; ++k) { bad_v += diff(a, n > 1 ? ver(d, n) : dec(d, 1)); rewind(d); rows_g += n; cmp_v += n; }
        }
        if (d > W) okr = okr && m.min_rewind() > 0 && m.rewind_floor(m.min_rewind()) == m.min_rewind() && m.rewind_floor(m.min_rewind() - 1) == 0;
        else okr = okr && m.min_rewind() == 0;
    }
    int cap = 0; int64_t rep = 0;
    m.graph_stats(cap, rep);
    auto rows = [&](int bad, int n, const std::string & what, const std::string & why) {   // no row compared is not a pass
        if (n) check(bad == 0, what + ", by bits (" + std::to_string(bad) + " of " + std::to_string(n) + " rows differ)");
        else skip(what + ": 0 rows compared, " + why);
    };
    const std::string none = n_depth ? "" : "no depth was run";
    rows(bad_g, cmp_g, "decode: graphs on = off", n_depth ? "--widths does not start at 1" : none);
    rows(bad_v, cmp_v, "verify of the widths: graphs on = off", none);
    rows(bad_c, cmp_c, "verify columns = decode, " + std::to_string(cmp_past) + " rows past the ring's wrap", n_depth ? "no width above 1" : none);
    check(n_depth > 0, std::to_string(n_depth) + " depths run");
    if (!m.graphs_ok()) skip("graphs captured and replayed: this split has none, graphs on = off compared plain passes");
    else check(getenv("G9_GRAPH") || getenv("G9_GL_GRAPH") || (cap > 0 && rep > 0), std::to_string(cap) + " graphs captured, " + std::to_string(rep) + " replays, " + std::to_string(rows_g) + " rows");
    if (n_depth) check(okr, "min_rewind() and rewind_floor() at " + std::to_string(n_depth) + " depths, " + std::to_string(n_wrap) + " past the wrap");
    }
    if (part("slots")) {
        constexpr int NS = 4;
        std::vector<int> dep = depths({70, 900, W - 6, W + 700});
        dep.resize(NS, 70);
        for (int & d : dep) if (d < 1 || d + 60 > LEN) { skip("slots at " + std::to_string(d) + ": no 60 tokens after it (--n " + std::to_string(LEN) + "), 70 instead"); d = 70; }
        // the steps: slots in the order of their columns
        std::vector<std::vector<int>> plan(12, {0, 1, 2, 3});
        for (const std::vector<int> & x : std::vector<std::vector<int>>{{3, 1}, {2, 0, 3}, {2}, {1, 0, 3, 2}, {0, 2}, {3, 2, 1, 0}, {1}, {2, 3}, {0, 1, 2}, {3, 0, 1, 2}}) plan.push_back(x);
        int n_of[NS] = {};
        for (auto & x : plan) for (int s : x) ++n_of[s];
        constexpr int AFTER = 4;
        auto tok = [&](int s, int i) { return T[(size_t) (i + 97 * s) % T.size()] + 13 * s; };   // four texts
        m.set_tap_enabled(false);
        Rows ref[NS];
        for (int s = 0; s < NS; ++s) {
            cool(); m.set_slot(s); m.reset();
            std::vector<int32_t> x(dep[s]);
            for (int i = 0; i < dep[s]; ++i) x[i] = tok(s, i);
            m.prefill(x.data(), dep[s]);
            for (int i = 0; i < n_of[s] + AFTER; ++i) { m.decode(tok(s, dep[s] + i)); ref[s].emplace_back(V); m.logits_to_host(ref[s].back().data()); }
            // other tokens over the rows just written: decode_batch must write its own, in the right place
            m.set_n_past(dep[s]);
            for (int i = 0; i < n_of[s] + AFTER; ++i) m.decode(500 + 7 * i + s);
            m.set_n_past(dep[s]);
        }
        int bad = 0, n = 0, past = 0, bad_id = 0, bad_after = 0, n_after = 0, at[NS] = {};
        double worst = 0;
        std::vector<float> g(V);
        auto against = [&](const std::vector<float> & want) {
            if (!memcmp(g.data(), want.data(), (size_t) V * 4)) return 0;
            for (int v = 0; v < V; ++v) worst = std::max(worst, (double) std::fabs(g[v] - want[v]));
            return 1;
        };
        for (auto & x : plan) {
            const int nb = (int) x.size();
            int32_t tk[NS], id[NS];
            for (int b = 0; b < nb; ++b) tk[b] = tok(x[b], dep[x[b]] + at[x[b]]);
            m.decode_batch(x.data(), tk, nb);
            m.argmax_rows(nb, id);
            for (int b = 0; b < nb; ++b) {
                const int s = x[b];
                const std::vector<float> & want = ref[s][at[s]];
                m.row_to_host(m.logits_n(b), g.data());
                bad += against(want); ++n; past += dep[s] + at[s] >= W;
                bad_id += id[b] != (int32_t) (std::max_element(want.begin(), want.end()) - want.begin());
                ++at[s];
            }
        }
        char ds[64];
        snprintf(ds, sizeof ds, "max |diff| %g", worst);
        check(n > 0 && bad == 0, "decode_batch of 1 .. 4 slots = decode() in each: " + std::to_string(bad) + " of " + std::to_string(n) + " rows differ (" + ds + "), " +
              std::to_string(past) + " of them past the ring's wrap");
        if (!past) skip("slots past the ring's wrap: no depth reached it");
        check(bad_id == 0, "argmax_rows of a shared step: each slot's own (" + std::to_string(bad_id) + " differ)");
        for (int s = 0; s < NS; ++s) {   // the slots' lengths and rows are what a decode() goes on from
            m.set_slot(s);
            bad_after += m.n_past() != dep[s] + n_of[s];
            for (int i = 0; i < AFTER; ++i, ++n_after) { m.decode(tok(s, dep[s] + n_of[s] + i)); m.logits_to_host(g.data()); bad_after += against(ref[s][n_of[s] + i]); }
        }
        check(bad_after == 0, "decode() in each slot after the shared steps: " + std::to_string(bad_after) + " of " + std::to_string(n_after) + " rows differ");
        auto throws = [&](std::vector<int> x) { int32_t tk[8] = {1, 1, 1, 1, 1, 1, 1, 1}; try { m.decode_batch(x.data(), tk, (int) x.size()); } catch (const std::exception &) { return true; } return false; };
        m.set_slot(0);
        const int np = m.n_past();
        check(throws({1, 1}) && throws({0, 4}) && throws({}) && throws({0, 1, 2, 3, 0}) && m.n_past() == np, "decode_batch refuses a slot twice, none, too many, one there is not");
        check(m.batch_one_pass() || getenv("G9_GL_W4") || getenv("G9_GL_V4") || getenv("G9_GL_VERIFY_GEMM"), "the slots share one pass over the weights");
        double ms1 = 0;
        for (int nb = 1; nb <= NS; ++nb) {
            cool();
            const std::vector<int> x = {0, 1, 2, 3};
            int32_t tk[NS] = {1000, 1001, 1002, 1003};
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 24; ++i) {
                if (i == 8) t0 = std::chrono::steady_clock::now();
                m.decode_batch(x.data(), tk, nb); m.argmax_rows(nb, tk);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 16;
            if (nb == 1) ms1 = ms;
            printf("  %d slot%s: %.2f ms a step, %.1f tok/s together (%.2f x one)\n", nb, nb == 1 ? " " : "s", ms, 1000 * nb / ms, nb * ms1 / ms);
        }
        for (int s = NS - 1; s >= 0; --s) { m.set_slot(s); m.reset(); }   // slot 0 for the other parts
        m.set_tap_enabled(true);
        dc.reset();
    }
    if (part("prefill")) {
        m.reset(); dc.reset();
        int p = 0;
        for (int d : depths({W - 1024, W - 20, W + 5, 2 * W - 20, LEN - 60})) {
            if (d <= p || d + 48 > LEN) { skip("prefill at " + std::to_string(d) + ": not past the last depth, or no 48 tokens after it (--n " + std::to_string(LEN) + ")"); continue; }
            cool(); m.prefill(&T[p], d - p); p = d;
            const Rows a = dec(d, 48); rewind(d);
            std::vector<float> b((size_t) 48 * V);
            m.prefill(&T[d], 48, b.data()); rewind(d);
            double sum = 0, mx = 0;
            int same = 0;
            for (int i = 0; i < 48; ++i) {
                const float * x = a[i].data(), * y = &b[(size_t) i * V];
                double lx = 0, ly = 0, k = 0;
                const float mx_x = *std::max_element(x, x + V), mx_y = *std::max_element(y, y + V);
                for (int v = 0; v < V; ++v) { lx += std::exp((double) x[v] - mx_x); ly += std::exp((double) y[v] - mx_y); }
                for (int v = 0; v < V; ++v) {
                    const double px = std::exp((double) x[v] - mx_x) / lx;
                    if (px > 0) k += px * (((double) x[v] - mx_x - std::log(lx)) - ((double) y[v] - mx_y - std::log(ly)));
                }
                sum += k; mx = std::max(mx, k);
                same += std::max_element(x, x + V) - x == std::max_element(y, y + V) - y;
            }
            check(sum / 48 < 5e-3, "prefill of 48 tokens at " + std::to_string(d) + " (ring of " + std::to_string(W) + "): KLD against decode mean " + std::to_string(sum / 48) +
                  " max " + std::to_string(mx) + ", top-1 the same " + std::to_string(same) + " / 48");
        }
    }
    if (part("rewind")) {   // back by the whole slack of the ring, then on again
        cool(); m.reset(); dc.reset();
        const int n = W + 100, more = m.pchunk() * 6 / 10;   // inside the ring's slack (a chunk)
        m.prefill(T.data(), n);
        const Rows a = dec(n, 4);
        m.prefill(&T[n + 4], more);
        const int lo = m.min_rewind();
        check(lo > 0 && lo <= n, "min_rewind() " + std::to_string(lo) + " after " + std::to_string(m.n_past()) + " tokens");
        rewind(n);
        check(diff(a, dec(n, 4)) == 0, "a rewind of " + std::to_string(more + 4) + " tokens inside a wrapped ring: the same logits");
        bool threw = false;
        try { m.set_n_past(std::max(1, lo - 1)); } catch (const std::exception &) { threw = true; }
        check(threw || m.min_rewind() == 0, "a rewind below min_rewind() throws");
    }
    // ---- checkpoints
    if (part("ckpt") || part("archive")) {
        auto regs = m.state_regions(0);
        if (dft) regs.push_back({dc.ring.p, dc.ring.n});
        const size_t n0 = regs.size();
        for (auto & x : m.state_regions(1)) regs.push_back(x);
        if (dft && dft->tsplit()) regs.push_back({dc.ring1.p, dc.ring1.n, m.peer_stream()});
        CheckpointStore ck(regs, 0, (size_t) 4 << 30);
        printf("  a checkpoint: %.0f MB\n", ck.bytes_per_checkpoint() / 1048576.0);
        const auto ident = [](const std::vector<int32_t> &, const std::string &) { return true; };
        for (int n : part("ckpt") ? depths({1500, W + 333}) : std::vector<int>{}) {
            cool(); m.reset(); dc.reset();
            m.prefill(T.data(), n);
            const std::vector<int32_t> pre(T.begin(), T.begin() + n);
            const auto bd = dc.bounds();
            const auto t0 = std::chrono::steady_clock::now();
            ck.save(pre, m.stream());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            // the first read of these tokens is the fresh one: n, then 200 more
            int32_t d0[dfl2::P], d1[dfl2::P];
            const int k0 = dft ? dft->draft(dc, T[n], n, d0) : 0;
            const Rows a = dec(n, 6);
            rewind(n);
            const Rows b = (m.prefill(&T[n], 200), dec(n + 200, 3));
            cool();
            int p = n + 203;
            while (p < LEN && m.rewind_floor(n) != 0) { const int k = std::min(256, LEN - p); m.prefill(&T[p], k); p += k; }
            cool();
            check(m.rewind_floor(n) == 0, "length " + std::to_string(n) + " is past the ring's reach after " + std::to_string(p) + " tokens");
            const auto t1 = std::chrono::steady_clock::now();
            const size_t r = ck.restore_longest(T, m.stream(), ident);
            m.set_restored((int) r); dc.set_bounds(bd);
            const double mr = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            const int k1 = dft ? dft->draft(dc, T[n], n, d1) : 0;
            check((int) r == n && diff(a, dec(n, 6)) == 0, "checkpoint at " + std::to_string(n) + ": the same logits (saved in " + std::to_string((int) ms) + " ms, back in " + std::to_string((int) mr) + " ms)");
            if (dft) check(k0 == k1 && !memcmp(d0, d1, (size_t) k0 * 4), "checkpoint at " + std::to_string(n) + ": the same drafts");
            rewind(n);
            m.prefill(&T[n], 200);
            check(diff(b, dec(n + 200, 3)) == 0, "checkpoint at " + std::to_string(n) + " + 200 tokens = the fresh read of them");
        }
        // ---- the archive: conversation A, then B over it, then A again
        if (part("archive")) {
        const int n = W + 100;
        const int ranks = m.tsplit() ? 2 : 1;   // archives, as g9-server: the home card's, and all the other cards' on rank 1's stream
        std::unique_ptr<ConvArchive> ar[2];
        std::vector<StateRegion> own[2] = {{regs.begin(), regs.begin() + n0}, {regs.begin() + n0, regs.end()}};
        hipStream_t st[2] = {m.stream(), m.peer_stream()};
        m.reset(); dc.reset();
        m.prefill(T.data(), n);
        const auto bd = dc.bounds();
        ConvArchive::Ref ref[2];
        bool ok = true;
        for (int k = 0; k < ranks; ++k) {
            size_t b = 0;
            for (auto & x : own[k]) b += x.bytes;
            ar[k] = std::make_unique<ConvArchive>((size_t) 4 << 30, b);
            ok = ok && ar[k]->put(std::vector<int32_t>(T.begin(), T.begin() + n), m.seq_regions(k, n), {{(size_t) n, nullptr, false}}, st[k], own[k]);
        }
        const Rows a = dec(n, 6);
        std::vector<int32_t> B(T.rbegin(), T.rbegin() + std::min(LEN, 1200));   // over the first rows of the global layers and of the ring
        m.reset(); dc.reset();
        cool(); m.prefill(B.data(), (int) B.size()); cool();
        for (int k = 0; k < ranks; ++k) {
            ok = ok && ar[k]->find(T, T.size() - 1, ref[k]) == (size_t) n;
            if (ok) ar[k]->load(ref[k], m.seq_regions(k, n), own[k], st[k]);
        }
        m.set_restored(n); dc.set_bounds(bd);
        check(ok && diff(a, dec(n, 6)) == 0, "archive: a conversation of " + std::to_string(n) + " tokens back after another one, the same logits");
        }
    }
    // ---- draft graphs
    if (dft && part("draft")) {
        if (!dft->tsplit() && m.lm_split()) skip("draft graphs: a whole drafter with a split lm head has none, graphs on = off compares plain drafts");
        int bad = 0, nd = 0;
        double ms[2] = {0, 0};
        m.reset(); dc.reset();
        int p = 0;
        for (int d : depths({40, 700, 2000, 2290, 2600, W + 50, LEN - 100})) {
            if (d <= p || d + 24 > LEN) { skip("drafts at " + std::to_string(d) + ": not past the last depth, or no 24 tokens after it (--n " + std::to_string(LEN) + ")"); continue; }
            cool(); m.prefill(&T[p], d - p); p = d;
            for (int k = 0; k < 24; ++k, ++p) {
                int32_t x[2][dfl2::P]; float c[2][dfl2::P]; int n[2];
                for (int g = 0; g < 2; ++g) {
                    dft->set_graphs(g);
                    const auto t0 = std::chrono::steady_clock::now();
                    n[g] = dft->draft(dc, T[p], p, x[g], c[g]);
                    if (k >= 8) ms[g] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
                nd += k >= 8;
                bad += n[0] != n[1] || memcmp(x[0], x[1], (size_t) n[0] * 4) || memcmp(c[0], c[1], (size_t) n[0] * 4);
                m.decode(T[p]);
            }
        }
        if (!nd) skip("drafts and their probabilities: 0 drafts compared, no depth was run");
        else check(bad == 0, "drafts and their probabilities: graphs on = off, by bits (" + std::to_string(bad) + " differ)");
        if (nd) printf("  a draft: %.3f ms plain, %.3f ms by graph (%d each)\n", ms[0] / nd, ms[1] / nd, nd);
    }
    printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
