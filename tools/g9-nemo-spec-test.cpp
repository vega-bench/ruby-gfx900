// g9-nemo-spec-test MODEL.gguf [--mtp-file mtp-NemoChonk-*.gguf] [--prompt TEXT | --prompt-file F] [--raw] [--n-gen N] [--ctx N]
//                   [--depth D] [--width K] [--stress N] [--seed S] [--save-ref F | --cmp-ref F]
// g9-nemo-spec-test [MODEL.gguf ..] --test-topk    g9-nemo-spec-test MODEL.gguf .. --test-ckpt
// NemoChonk's speculative decoding against plain decode(), greedy, on 1, 2, 4 or 8 cards (G9_RSPLIT=0,1 / 0,1,2,3 / ..). 4 ranks on two
// cards: G9_ALLOW_DUP_DEVS=1 G9_RSPLIT=0,1,0,1 (sums on the host, no graphs: slow). Without a prompt: two built-in
// ones, a file to write out again (copies) and prose (none). For each prompt:
//   plain   decode() token by token: the reference ids and a hash of every step's logits; once more: is plain decode itself repeatable
//   stress  verify_n of widths 1 .. K on the reference text with a wrong token put in at a random place, so that every accepted count
//           is seen, then commit_verify: the logits of each kept row against plain decode's, by bits (this covers sampled replies too)
//   lookup  drafts copied from the context (LookupTrail; numbered lines also without their numbers: G9_LOOKUP_STRIP, 0: off)
//   mtp     the MTP block's drafts, mtp+lookup: a copy when there is one, else the block's (both with --mtp-file)
// --save-ref F writes plain decode's ids and logits, --cmp-ref F compares this run's with them, decode() fed the file's ids: two card
// counts, or two ways to exchange (G9_NEMO_COMM=1). The first need not agree by bits (nemochonk.h: another split adds up in another
// order), so what fails is a mean KL divergence over 0.01, a wrong split; bits, top-1 flips and the largest logit difference are printed.
// --need-bits: any other bit fails too (the same card count).
// --test-topk, --test-ckpt: these tests alone (without a prompt: a short one and one past the indexer's top-K).
//   topk    the indexer's top-K by the radix search against the plain one (G9_NEMO_TOPK_RADIX) and a CPU's: the kernels on made-up scores
//           (ties, zeros of both signs, any bits), which needs no model; with one, plain decode's logits with either, and verify_n's
//   ckpt    state_regions() / set_restored() in a CheckpointStore and, with seq_regions(), a ConvArchive a card: the logits (bits) and the
//           MTP block's drafts after a restore are those of a run that never stopped. Run it with G9_KV=rotor4 too (the fp16 window)
// Prints diffs, acceptance by draft position and tok/s (a mode's second run: the first one captures its graphs). Exit code 1: a diff.
#include "ckpt.h"
#include "config.h"
#include "fit.h"
#include "gguf_file.h"
#include "nemochonk.h"
#include "spec_ctl.h"
#include "text.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace g9;
using clk = std::chrono::steady_clock;

static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

static uint64_t hash_row(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) { uint32_t u; memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    return h;
}

// The numbered runs of a prompt ("  12<arrow>text" or "    12<tab>text", 3 or more lines) without their numbers, -1 between two:
// the part of g9-server's lookup_strip() this test's prompts need
static std::vector<int32_t> strip_numbers(const Text & tx, const std::string & s) {
    std::vector<int32_t> alt;
    const char * e = getenv("G9_LOOKUP_STRIP");
    if (e && atoi(e) == 0) return alt;
    static const std::string arrow = "\xe2\x86\x92";   // U+2192
    std::string seg, line;
    int nl = 0;
    long prev = -2;
    auto flush = [&] {
        if (nl >= 3) {
            const std::vector<int32_t> v = tx.tokenize(seg, false, false);
            if (!alt.empty()) alt.push_back(-1);
            alt.insert(alt.end(), v.begin(), v.end());
        }
        seg.clear(); nl = 0; prev = -2;
    };
    std::istringstream in(s);
    while (std::getline(in, line)) {
        const size_t k = line.find_first_not_of(' ');
        size_t d = k == std::string::npos ? 0 : line.find_first_not_of("0123456789", k), body = 0;
        if (k != std::string::npos && d != std::string::npos && d > k && d - k <= 9) {
            if (line.compare(d, arrow.size(), arrow) == 0) body = d + arrow.size();
            else if (line[d] == '\t') body = d + 1;
        }
        const long num = body ? atol(line.c_str() + k) : -1;
        if (num < 0 || num != prev + 1) flush();
        if (num < 0) continue;
        if (nl++) seg += '\n';
        seg += line.substr(body);
        prev = num;
    }
    flush();
    return alt;
}

struct Stats {
    double sec = 0;
    double draft_ms = 0, verify_ms = 0;
    long passes = 0, plain = 0;                   // verify passes, plain decode steps
    long lk_n = 0, lk_dr = 0, lk_acc = 0;         // lookups taken, their drafts, the accepted ones
    long ext_n = 0;                               // short lookups extended with compound HBM_MTP
    long hbm_n = 0, hbm_dr = 0, hbm_acc = 0;      // HBM2 self-draft bursts, drafts, accepted ones
    long mtp_n = 0, mtp_dr = 0, mtp_acc = 0;      // MTP drafts when stacked with HBM2
    long d_n[NEMO_SPEC_COLS] = {}, d_acc[NEMO_SPEC_COLS] = {};   // draft and accepted counts by position
    double adapt_avg_k = 0.0;
    int adapt_end_k = 0;
    NemoHbmDraftStats hbm_stats{};
    NemoVerGrpStats vg_stats{};
};

struct Test {
    NemoChonk & m;
    const std::vector<int32_t> & prompt;
    int n_gen;
    LookupIndex alt;

    int32_t start() {
        m.reset();
        m.forward(prompt.data(), (int) prompt.size(), true);
        return best();
    }
    int32_t best() { int32_t id; float v; m.topk_to_host(1, &id, &v); return id; }

    // out[i]: token i of the reply; hs[i]: the logits it was taken from (rows: written there too)
    std::vector<int32_t> plain(double & sec, std::vector<uint64_t> * hs, std::ostream * rows = nullptr) {
        std::vector<float> lg(hs ? m.n_vocab() : 0);
        auto note = [&] {
            if (!hs) return;
            m.logits_to_host(lg.data());
            hs->push_back(hash_row(lg));
            if (rows) rows->write((const char *) lg.data(), (std::streamsize) (lg.size() * sizeof(float)));
        };
        std::vector<int32_t> out{start()};
        note();
        const auto t0 = clk::now();
        while ((int) out.size() < n_gen) { m.decode(out.back()); out.push_back(best()); note(); }
        sec = since(t0);
        return out;
    }

    std::vector<int32_t> spec(bool lookup, bool mtp, int depth, int width, Stats & S) {
        std::vector<int32_t> out{start()};
        LookupIndex ix;
        ix.extend(prompt);
        LookupTrail trail;
        const int np = (int) prompt.size();
        auto h = [&](int i) { return i < np ? prompt[i] : out[i - np]; };
        m.reset_ver_grp_stats();
        const auto t0 = clk::now();
        while ((int) out.size() < n_gen) {
            int32_t t[NEMO_SPEC_COLS], am[NEMO_SPEC_COLS];
            const int room = std::min(width - 1, n_gen - (int) out.size() - 1), n = np + (int) out.size();
            t[0] = out.back();
            int nd = 0;
            bool lk = false;
            const auto td0 = clk::now();
            if (lookup) {
                while ((int) ix.tok.size() < n - 1) ix.push(h((int) ix.tok.size()));
                if (room > 0) lk = trail.offer(ix, alt, h, n, t + 1, room, nd) > 0;
                if (!lk) nd = 0;
            }
            if (!lk && mtp && room > 0) nd = m.mtp_draft(t[0], std::min(depth, room), t + 1, nullptr);
            S.draft_ms += since(td0) * 1000.0;
            if (nd == 0) { m.decode(t[0]); out.push_back(best()); ++S.plain; continue; }
            const auto tv0 = clk::now();
            m.verify_n(t, nd + 1);
            m.verify_argmax(am);
            int a = 0;   // drafts accepted
            while (a < nd && t[a + 1] == am[a]) ++a;
            m.commit_verify(a + 1);
            S.verify_ms += since(tv0) * 1000.0;
            out.insert(out.end(), t + 1, t + 1 + a);
            out.push_back(am[a]);
            ++S.passes;
            if (lk) { ++S.lk_n; S.lk_dr += nd; S.lk_acc += a; }
            else for (int k = 0; k < nd; ++k) { ++S.d_n[k]; S.d_acc[k] += k < a; }
        }
        S.sec = since(t0);
        S.vg_stats = m.ver_grp_stats();
        return out;
    }

    // HBM2-only self-speculation ("Resident-Expert Drafting") + exact verify_n, optionally stacked with lookup and/or MTP-3.
    // When `use_hybrid` is true (or `compound_mtp && lookup`), routes through NemoChonk::draft_hybrid_burst() up to W = width - 1 (<= 15)
    // and feeds acceptance back into NemoChonk::observe_hbm_accept() for G9_NEMO_HBM_ADAPT=1.
    std::vector<int32_t> hbm_spec(bool lookup, bool mtp, int depth, int hbm_k, int width, Stats & S,
                                  bool compound_mtp = false, bool use_hybrid = false) {
        std::vector<int32_t> out{start()};
        LookupIndex ix;
        ix.extend(prompt);
        LookupTrail trail;
        const int np = (int) prompt.size();
        auto h = [&](int i) { return i < np ? prompt[i] : out[i - np]; };
        std::vector<int32_t> drafts;
        NemoHybridBurst hb;
        m.reset_hbm_draft_stats();
        m.reset_ver_grp_stats();
        m.reset_hbm_adapt();
        const bool adapt_on = m.hbm_adapt_enabled();
        const auto t0 = clk::now();
        while ((int) out.size() < n_gen) {
            int32_t t[NEMO_SPEC_COLS], am[NEMO_SPEC_COLS], lk_buf[NEMO_SPEC_COLS];
            const int room = std::min(width - 1, n_gen - (int) out.size() - 1), n = np + (int) out.size();
            t[0] = out.back();
            int nd = 0, n_lk = 0;
            bool lk = false, used_mtp = false, used_hybrid_hbm = false;
            if (lookup) {
                while ((int) ix.tok.size() < n - 1) ix.push(h((int) ix.tok.size()));
                if (room > 0 && trail.offer(ix, alt, h, n, lk_buf, room, n_lk) <= 0) n_lk = 0;
            }
            if (use_hybrid && room > 0) {
                const auto td0 = clk::now();
                const int k_ovr = adapt_on ? 0 : hbm_k;
                nd = m.draft_hybrid_burst(t[0], room, n_lk > 0 ? lk_buf : nullptr, n_lk, hb,
                                          compound_mtp, /*want_leads=*/false, k_ovr);
                S.draft_ms += since(td0) * 1000.0;
                for (int k = 0; k < nd; ++k) t[1 + k] = hb.drafts[(size_t) k];
                lk = (hb.n_lookup > 0 && hb.n_hbm == 0);
                used_hybrid_hbm = (hb.n_hbm > 0);
                if (hb.extended_lookup) ++S.ext_n;
            } else {
                if (n_lk > 0) {
                    lk = true;
                    nd = n_lk;
                    for (int k = 0; k < nd; ++k) t[1 + k] = lk_buf[k];
                }
                if (!lk && room > 0) {
                    const auto td0 = clk::now();
                    const int k_req = adapt_on ? m.hbm_draft_k_eff(room) : std::min(hbm_k, room);
                    if (compound_mtp) {
                        nd = m.draft_hbm_mtp_burst(t[0], k_req, drafts);
                        for (int k = 0; k < nd; ++k) t[1 + k] = drafts[(size_t) k];
                    } else {
                        if (mtp) {
                            float mlead[NEMO_SPEC_COLS] = {};
                            const int md = std::min(depth, room);
                            const int got = m.mtp_draft(t[0], md, t + 1, mlead);
                            // Use MTP-3 when confident (lead[0] >= 2.0), else fall back to deeper 40-layer HBM2 self-draft + oracle prefetch.
                            if (got > 0 && mlead[0] >= 2.0f) {
                                nd = got;
                                used_mtp = true;
                            }
                        }
                        if (!used_mtp) {
                            nd = m.draft_hbm_burst(t[0], k_req, drafts);
                            for (int k = 0; k < nd; ++k) t[1 + k] = drafts[(size_t) k];
                        }
                    }
                    S.draft_ms += since(td0) * 1000.0;
                }
            }
            if (nd == 0) { m.decode(t[0]); out.push_back(best()); ++S.plain; continue; }
            const auto tv0 = clk::now();
            m.verify_n(t, nd + 1);
            m.verify_argmax(am);
            int a = 0;   // drafts accepted
            while (a < nd && t[a + 1] == am[a]) ++a;
            m.commit_verify(a + 1);
            S.verify_ms += since(tv0) * 1000.0;
            out.insert(out.end(), t + 1, t + 1 + a);
            out.push_back(am[a]);
            ++S.passes;
            if (use_hybrid && used_hybrid_hbm) {
                const int lk_acc = std::min(a, hb.n_lookup);
                const int hbm_acc = std::max(0, a - hb.n_lookup);
                if (hb.n_lookup > 0) { ++S.lk_n; S.lk_dr += hb.n_lookup; S.lk_acc += lk_acc; }
                ++S.hbm_n; S.hbm_dr += hb.n_hbm; S.hbm_acc += hbm_acc;
                for (int k = 0; k < nd; ++k) { ++S.d_n[k]; S.d_acc[k] += k < a; }
                // Feed acceptance back into adaptive K controller when HBM drafted tokens were evaluated.
                if (hb.n_lookup == 0 || lk_acc == hb.n_lookup) m.observe_hbm_accept(hb.n_hbm, hbm_acc);
            } else if (lk) {
                ++S.lk_n; S.lk_dr += nd; S.lk_acc += a;
            } else if (used_mtp) {
                ++S.mtp_n; S.mtp_dr += nd; S.mtp_acc += a;
            } else {
                ++S.hbm_n; S.hbm_dr += nd; S.hbm_acc += a;
                for (int k = 0; k < nd; ++k) { ++S.d_n[k]; S.d_acc[k] += k < a; }
                m.observe_hbm_accept(nd, a);
            }
        }
        S.sec = since(t0);
        S.hbm_stats = m.hbm_draft_stats();
        S.vg_stats = m.ver_grp_stats();
        S.adapt_avg_k = m.hbm_adapt().avg_k();
        S.adapt_end_k = m.hbm_adapt().k_eff;
        return out;
    }

    // Verify 0-diff bit-exact logit + MTP draft parity across draft_hbm_mtp_burst + verify_n + commit_verify vs plain decode().
    int mtp_burst_parity(const std::vector<int32_t> & ref, const std::vector<uint64_t> & hs, int hbm_k, int width, long & checked_rows, long & checked_mtp) {
        if (!m.has_mtp()) return 0;
        const int n_chk = std::min<int>((int) ref.size() - 1, 32);
        if (n_chk < 2) return 0;
        // 1. Reference MTP drafts at every position 0 .. n_chk - 1 along plain decode().
        std::vector<std::array<int32_t, 3>> ref_mtp((size_t) n_chk);
        start();
        for (int i = 0; i < n_chk; ++i) {
            int32_t d[3] = {-1, -1, -1};
            m.mtp_draft(ref[i], 3, d, nullptr);
            ref_mtp[(size_t) i] = {d[0], d[1], d[2]};
            m.decode(ref[i]);
        }
        // 2. Run draft_hbm_mtp_burst + verify_n + commit_verify, checking logits AND mtp_draft() after each commit!
        std::vector<float> lg(m.n_vocab());
        std::vector<int32_t> drafts;
        int bad = 0, i = 0;
        start();
        while (i < n_chk) {
            const int kd = std::min({hbm_k, width - 1, n_chk - i});
            if (kd <= 0) break;
            int32_t t[NEMO_SPEC_COLS], am[NEMO_SPEC_COLS];
            t[0] = ref[i];
            const int nd = m.draft_hbm_mtp_burst(t[0], kd, drafts);
            for (int k = 0; k < nd; ++k) t[1 + k] = drafts[(size_t) k];
            m.verify_n(t, nd + 1);
            m.verify_argmax(am);
            int a = 0;
            while (a < nd && t[a + 1] == am[a]) ++a;
            const int keep = std::min(a + 1, n_chk - i);
            for (int k = 0; k < keep; ++k) {
                m.verify_logits_to_host(k, lg.data());
                const bool ok = hash_row(lg) == hs[(size_t) (i + 1 + k)] && am[k] == ref[(size_t) (i + 1 + k)];
                if (!ok && bad < 5) fprintf(stderr, "  hbm-mtp parity: token %d logit/argmax differs from plain decode\n", i + 1 + k);
                bad += !ok;
                ++checked_rows;
            }
            m.commit_verify(keep);
            i += keep;
            if (i < n_chk) {
                int32_t d[3] = {-1, -1, -1};
                m.mtp_draft(ref[i], 3, d, nullptr);
                const bool mok = (d[0] == ref_mtp[(size_t) i][0] && d[1] == ref_mtp[(size_t) i][1] && d[2] == ref_mtp[(size_t) i][2]);
                if (!mok && bad < 5)
                    fprintf(stderr, "  hbm-mtp parity: MTP drafts after commit at pos %d differ ([%d,%d,%d] vs [%d,%d,%d])\n",
                            i, d[0], d[1], d[2], ref_mtp[(size_t) i][0], ref_mtp[(size_t) i][1], ref_mtp[(size_t) i][2]);
                bad += !mok;
                ++checked_mtp;
            }
        }
        return bad;
    }

    // ref / hs: plain()'s. Wrong logits rows (their hash), of `rows` compared
    int stress(const std::vector<int32_t> & ref, const std::vector<uint64_t> & hs, int width, uint32_t seed, bool mtp, long & rows) {
        std::mt19937 rng(seed);
        std::vector<float> lg(m.n_vocab());
        int bad = 0, i = 0, widths[NEMO_SPEC_COLS + 1] = {};
        start();
        while (i + 1 < (int) ref.size()) {   // ref[i] is the pending token
            int32_t t[NEMO_SPEC_COLS], am[NEMO_SPEC_COLS], md[3];
            const int K = std::min<int>(1 + (int) (rng() % (uint32_t) width), (int) ref.size() - 1 - i);
            const int wrong = 1 + (int) (rng() % (uint32_t) (K + 1));   // K, K + 1: every draft is right
            for (int k = 0; k < K; ++k) t[k] = ref[i + k];
            if (wrong < K) t[wrong] = (t[wrong] + 1 + (int32_t) (rng() % 1000u)) % m.n_vocab();
            if (mtp && rng() % 2u) m.mtp_draft(t[0], 3, md, nullptr);   // it must leave the trunk alone
            if (K == 1 && rng() % 2u) {   // a plain step between two passes
                m.decode(t[0]);
                m.logits_to_host(lg.data());
                bad += hash_row(lg) != hs[i + 1]; ++rows; ++i;
                continue;
            }
            m.verify_n(t, K);
            m.verify_argmax(am);
            const int a = std::min(wrong, K);
            for (int k = 0; k < a; ++k) {
                m.verify_logits_to_host(k, lg.data());
                const bool ok = hash_row(lg) == hs[i + 1 + k] && am[k] == ref[i + 1 + k];
                if (!ok && bad < 5) fprintf(stderr, "  stress: token %d (column %d of %d, %d kept) differs from plain decode\n", i + 1 + k, k, K, a);
                bad += !ok; ++rows;
            }
            m.commit_verify(a);
            ++widths[K];
            i += a;
        }
        fprintf(stderr, "  stress: passes by width");
        for (int k = 1; k <= width; ++k) fprintf(stderr, " %d", widths[k]);
        fprintf(stderr, "\n");
        return bad;
    }
};

// A --save-ref file: REF_MAGIC, n_vocab, prompts; then for each prompt its length, the reply's, its ids, the reply's logits and ids
constexpr int32_t REF_MAGIC = 0x4e523147;
static void put_ints(std::ostream & o, const std::vector<int32_t> & v) { o.write((const char *) v.data(), (std::streamsize) (v.size() * 4)); }
static std::vector<int32_t> get_ints(std::istream & in, size_t n) {
    std::vector<int32_t> v(n);
    in.read((char *) v.data(), (std::streamsize) (n * 4));
    if (!in) throw std::runtime_error("--cmp-ref: the file is too short");
    return v;
}

// decode() along the file's reply; false: too far from its logits
static bool cmp_ref(Test & T, std::istream & in, bool need_bits, size_t p) {
    const size_t V = T.m.n_vocab();
    const std::vector<int32_t> h = get_ints(in, 2);
    if (h[0] != (int32_t) T.prompt.size() || h[1] < 1 || get_ints(in, h[0]) != T.prompt) throw std::runtime_error("--cmp-ref: the file is of another prompt");
    const int n = h[1];
    if (h[0] + n > T.m.n_ctx()) throw std::runtime_error("--cmp-ref: the file's reply does not fit the context (--ctx)");
    const std::streamoff at = in.tellg();   // the logits, then the ids
    in.seekg(at + (std::streamoff) n * (std::streamoff) (V * 4));
    const std::vector<int32_t> ids = get_ints(in, n);
    const std::streamoff end = in.tellg();
    in.seekg(at);
    std::vector<float> a(V), b(V);
    int bits = 0, flips = 0;
    double kl = 0, kl_max = 0, d_max = 0;
    T.start();
    for (int i = 0; i < n; ++i) {
        if (i) T.m.decode(ids[i - 1]);
        T.m.logits_to_host(b.data());
        in.read((char *) a.data(), (std::streamsize) (V * 4));
        if (!in) throw std::runtime_error("--cmp-ref: the file is too short");
        bits += memcmp(a.data(), b.data(), V * 4) != 0;
        flips += std::max_element(b.begin(), b.end()) - b.begin() != ids[i];
        const double ma = *std::max_element(a.begin(), a.end()), mb = *std::max_element(b.begin(), b.end());
        double za = 0, zb = 0, k = 0;
        for (size_t j = 0; j < V; ++j) { za += std::exp(a[j] - ma); zb += std::exp(b[j] - mb); d_max = std::max(d_max, std::fabs((double) a[j] - b[j])); }
        for (size_t j = 0; j < V; ++j) k += std::exp(a[j] - ma) / za * ((a[j] - ma - std::log(za)) - (b[j] - mb - std::log(zb)));
        kl += k / n;
        kl_max = std::max(kl_max, k);
    }
    in.seekg(end);
    const bool ok = kl <= 0.01 && !(need_bits && bits);   // a NaN is not
    printf("prompt %zu reference    %d/%d logits rows differ (bits), %d top-1 flips, largest logit difference %.3g, KL mean %.3g max %.3g   %s\n", p + 1, bits, n,
           flips, d_max, kl, kl_max, ok ? "ok" : "FAIL");
    return ok;
}

static int diffs(const std::vector<int32_t> & a, const std::vector<int32_t> & b, const char * what) {
    int n = (int) std::max(a.size(), b.size()) - (int) std::min(a.size(), b.size()), first = -1;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) if (a[i] != b[i]) { ++n; if (first < 0) first = (int) i; }
    if (first >= 0) fprintf(stderr, "  %s: first diff at token %d: %d, plain decode %d\n", what, first, b[first], a[first]);
    return n;
}

static std::string builtin_edit() {
    static const char * src[] = {"import json", "import sys", "", "def load_config(path):", "    with open(path) as handle:", "        return json.load(handle)", "",
        "def merge(base, extra):", "    result = dict(base)", "    for key, value in extra.items():", "        if isinstance(value, dict) and isinstance(result.get(key), dict):",
        "            result[key] = merge(result[key], value)", "        else:", "            result[key] = value", "    return result", "", "def main():",
        "    base = load_config(sys.argv[1])", "    for path in sys.argv[2:]:", "        base = merge(base, load_config(path))",
        "    print(json.dumps(base, indent=2, sort_keys=True))", "", "if __name__ == \"__main__\":", "    main()"};
    std::string s = "Here is merge.py as a Read tool shows it, with line numbers:\n\n";
    int n = 0;
    for (const char * l : src) { char b[32]; snprintf(b, sizeof b, "%6d\xe2\x86\x92", ++n); s += b; s += l; s += '\n'; }
    return s + "\nWrite the whole file out again without the line numbers, and rename load_config to read_config. Reply with one code block only.";
}

// ---- --test-topk

// k_nemo_idx_topk's contract on the CPU: the keys above the K-th largest, by (index % 256, index), then those equal to it
static std::vector<int32_t> topk_ref(const float * sc, int n, int K) {
    std::vector<uint32_t> k(n);
    for (int i = 0; i < n; ++i) { uint32_t u; memcpy(&u, sc + i, 4); k[i] = u >> 31 ? ~u : u ^ 0x80000000u; }
    uint32_t th = 0;
    if (n >= K) {
        std::vector<uint32_t> s = k;
        std::nth_element(s.begin(), s.begin() + (K - 1), s.end(), std::greater<uint32_t>());
        th = s[K - 1];
    }
    std::vector<int32_t> o;
    for (int eq = 0; eq < 2; ++eq)
        for (int t = 0; t < 256; ++t)
            for (int i = t; i < n; i += 256) if (eq ? k[i] == th : k[i] > th) o.push_back(i);
    o.resize(K, -1);   // places nothing is written to
    return o;
}

static int topk_kernels(uint32_t seed) {
    constexpr int K = 2048;
    static const char * kinds[] = {"normal", "all zero", "mostly zero", "negative ties", "special values", "any bits", "last bits"};
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    int bad = 0, n_case = 0;
    for (int kind = 0; kind < 7; ++kind)
        for (int n : {1, 2040, 2048, 2049, 5104, 16384, 50000})
            for (int rows : {1, 16}) {
                const int stride = n + rows - 1;
                std::vector<float> sc((size_t) rows * stride);
                for (float & v : sc) {
                    const uint32_t r = rng();
                    static const float sp[5] = {0.0f, -0.0f, INFINITY, -INFINITY, 1e-42f};
                    if (kind == 0) v = nd(rng);
                    else if (kind == 1) v = 0.0f;
                    else if (kind == 2) v = r % 3 ? 0.0f : nd(rng);
                    else if (kind == 3) v = -(float) (r % 7);
                    else if (kind == 4) v = sp[r % 5] * (float) (1 + r / 5 % 50);
                    else if (kind == 5) memcpy(&v, &r, 4);
                    else v = 1.0f + (float) (r % 1000) * 1.1920929e-7f;
                }
                std::vector<int32_t> a((size_t) rows * K), b(a.size());
                nemo_topk_rows(sc.data(), rows, stride, n, K, false, a.data());
                nemo_topk_rows(sc.data(), rows, stride, n, K, true, b.data());
                for (int r = 0; r < rows; ++r, ++n_case) {
                    const std::vector<int32_t> w = topk_ref(sc.data() + (size_t) r * stride, n + r, K);
                    const bool pa = std::equal(w.begin(), w.end(), a.begin() + (size_t) r * K), pb = std::equal(w.begin(), w.end(), b.begin() + (size_t) r * K);
                    if ((!pa || !pb) && bad < 10) fprintf(stderr, "  topk: %s, %d keys, row %d of %d: %s%s\n", kinds[kind], n + r, r, rows, pa ? "" : "plain wrong ", pb ? "" : "radix wrong");
                    bad += !pa || !pb;
                }
            }
    printf("topk kernels          %d/%d rows of scores differ (radix, plain, CPU)\n", bad, n_case);
    return bad;
}

// decode and verify_n with the radix search against decode with the plain one
static int topk_model(Test & T, int width, uint32_t seed, size_t p) {
    std::vector<uint64_t> h0, h1;
    double sec[2] = {};
    T.m.set_topk_radix(false);
    const std::vector<int32_t> ref = T.plain(sec[0], &h0);
    T.m.set_topk_radix(true);
    int bad = diffs(ref, T.plain(sec[1], &h1), "radix");
    for (size_t i = 0; i < h0.size(); ++i) bad += h0[i] != h1[i];
    long rows = 0;
    const int b = T.stress(ref, h0, width, seed, T.m.has_mtp(), rows);
    printf("prompt %zu topk         decode: %d diffs (ids, logits rows) in %d tokens; verify_n: %d/%ld logits rows differ\n", p + 1, bad, T.n_gen, b, rows);
    return bad + b;
}

// ---- --test-ckpt

struct Run {
    std::vector<int32_t> ids, drafts;
    std::vector<uint64_t> hs;   // of the logits after each token
    // positions at which b differs, and whether the drafts do
    int diff(const Run & b, const char * what) const {
        int n = 0;
        for (size_t i = 0; i < hs.size(); ++i) n += i >= b.hs.size() || hs[i] != b.hs[i];
        const bool d = drafts != b.drafts, t = ids != b.ids;
        printf("  %-46s %d/%zu logits rows differ, tokens %s, MTP drafts %s\n", what, n, hs.size(), t ? "DIFFER" : "same",
               drafts.empty() ? "none" : d ? "DIFFER" : "same");
        return n + d + t;
    }
};

// n greedy decode steps from tok (< 0: from the current logits). Every third step the MTP block drafts first: its rows wait in between
static Run go_on(NemoChonk & m, int n, int32_t tok = -1) {
    Run R;
    std::vector<float> lg(m.n_vocab());
    auto note = [&] { m.logits_to_host(lg.data()); R.hs.push_back(hash_row(lg)); tok = (int32_t) (std::max_element(lg.begin(), lg.end()) - lg.begin()); };
    if (tok < 0) note();
    for (int i = 0; i < n; ++i) {
        if (m.has_mtp() && i % 3 == 2) {
            int32_t d[3];
            const int k = m.mtp_draft(tok, 3, d, nullptr);
            R.drafts.insert(R.drafts.end(), d, d + k);
        }
        R.ids.push_back(tok);
        m.decode(tok);
        note();
    }
    return R;
}

static int test_ckpt(Test & T, size_t p) {
    NemoChonk & m = T.m;
    const std::vector<int32_t> & P = T.prompt;
    const int N = (int) P.size(), ub = m.n_ubatch(), n_gen = T.n_gen;
    if (N < 4) throw std::runtime_error("--test-ckpt: the prompt is too short");
    const int cut = N * 2 / 3 >= ub ? N * 2 / 3 / ub * ub : N / 2;
    CheckpointStore ck(m.state_regions(), 0, 0);   // for the size
    const size_t per = ck.bytes_per_checkpoint();
    CheckpointStore store(m.state_regions(), m.n_cards() == 1 ? 1 : 0, 4 * per);
    printf("prompt %zu ckpt         %d tokens, checkpoint at %d, %d generated, %.1f MiB a checkpoint\n", p + 1, N, cut, n_gen, (double) per / (1 << 20));
    if (N - cut + n_gen < 97) printf("  note: under 97 tokens after the checkpoint do not write over all of a low-bit KV cache's fp16 window (--n-gen)\n");
    int bad = 0;
    auto rest = [&] { m.forward(P.data() + cut, N - cut, true); };
    auto save = [&](const std::vector<int32_t> & t) { m.prepare_checkpoint(); store.save(t, m.stream()); };
    auto restore = [&](const std::vector<int32_t> & t, int want) {
        const int n = (int) store.restore_longest(t, m.stream());
        if (n != want) throw std::runtime_error("--test-ckpt: restored " + std::to_string(n) + " tokens, not " + std::to_string(want) + " (no room for a checkpoint?)");
        m.set_restored(n);
    };

    m.reset(); m.forward(P.data(), cut, false); rest();
    const Run ref = go_on(m, n_gen);
    m.reset(); m.forward(P.data(), cut, false); save({P.begin(), P.begin() + cut}); rest();
    bad += ref.diff(go_on(m, n_gen), "a checkpoint taken on the way");
    restore(P, cut); rest();
    bad += ref.diff(go_on(m, n_gen), "restored after the reply");
    if (m.spec_max() > 1) {
        const int32_t t[2] = {ref.ids[0], ref.ids[0]};
        m.verify_n(t, 2);   // not committed
        restore(P, cut); rest();
        bad += ref.diff(go_on(m, n_gen), "restored after a pass that was not committed");
    }

    // in the middle of a reply, right after a pass whose drafts were partly refused
    restore(P, cut); rest();
    std::vector<int32_t> seq = P;
    if (const int K = std::min({m.spec_max(), 8, n_gen}); K > 2) {
        std::vector<int32_t> t(ref.ids.begin(), ref.ids.begin() + K);
        t[K - 1] = (t[K - 1] + 1) % m.n_vocab();
        m.verify_n(t.data(), K);
        m.commit_verify(K - 1);
        seq.insert(seq.end(), t.begin(), t.end() - 1);
    }
    const int at = m.n_past();
    const int32_t tok = ref.ids[at - N];
    save(seq);
    const Run mid = go_on(m, n_gen, tok);
    Run tail;   // the reference's part
    tail.hs.assign(ref.hs.begin() + (at - N) + 1, ref.hs.end());
    bad += tail.diff(Run{tail.ids, tail.drafts, {mid.hs.begin(), mid.hs.begin() + (long) tail.hs.size()}}, "a checkpoint after verify_n, against the reply");
    restore(seq, at);
    bad += mid.diff(go_on(m, n_gen, tok), "restored to the middle of the reply");

    // chat resume: another conversation has written over the rows
    restore(seq, at);
    std::vector<std::unique_ptr<ConvArchive>> arch;
    for (int k = 0; k < m.n_cards(); ++k) {
        const std::vector<StateRegion> st = m.state_regions(k), rows = m.seq_regions(k, at);
        size_t sb = 0, rb = 0;
        for (auto & x : st) sb += x.bytes;
        for (auto & x : rows) rb += x.bytes;
        arch.push_back(std::make_unique<ConvArchive>(sb + rb + ((size_t) 64 << 20), sb));
        if (!arch[k]->put(seq, rows, {{(size_t) at, nullptr, false}}, m.stream(k), st)) throw std::runtime_error("--test-ckpt: no pinned memory for the conversation's rows");
    }
    m.reset();
    m.forward(std::vector<int32_t>(P.rbegin(), P.rend()).data(), N, true);
    (void) go_on(m, std::min(n_gen, 16));
    for (int k = 0; k < m.n_cards(); ++k) {
        ConvArchive::Ref ref_k;
        if (arch[k]->find(seq, seq.size(), ref_k) != (size_t) at) throw std::runtime_error("--test-ckpt: the archive lost the conversation");
        arch[k]->load(ref_k, m.seq_regions(k, at), m.state_regions(k), m.stream(k));
    }
    m.set_restored(at);
    bad += mid.diff(go_on(m, n_gen, tok), "rows and state from a ConvArchive");
    printf("prompt %zu ckpt         %s\n", p + 1, bad ? "FAIL" : "ok");
    return bad;
}

// a log of more than min_tok tokens, no two lines the same
static std::string builtin_long(const Text & tx, int min_tok) {
    static const char * what[] = {"pump", "valve", "fan", "boiler", "sensor", "door"}, * how[] = {"was replaced", "ran hot", "was found open", "lost power", "passed its test"};
    std::string s = "This is the log of a plant:\n\n";
    std::mt19937 rng(5);
    for (int i = 1; i % 32 || (int) tx.tokenize(s, false, false).size() <= min_tok; ++i)
        s += "Entry " + std::to_string(i) + ": the " + what[rng() % 6u] + " in hall " + std::to_string(rng() % 90u + 10u) + " " + how[rng() % 5u] + " after " + std::to_string(rng() % 900u + 100u) + " hours.\n";
    return s + "\nWhich hall had the most trouble, and what should be looked at first? Explain in detail.";
}

int main(int argc, char ** argv) {
    std::string model, mtp_file, text, save_ref, cmp_file;
    bool raw = false, need_bits = false, t_topk = false, t_ckpt = false;
    bool hbm_draft_cli = false, ver_grp_cli = false, hbm_mtp_cli = false;
    bool ver_graph_check_cli = false, hbm_adapt_cli = false;
    int n_gen = 256, n_ctx = 0, depth = 3, width = NEMO_SPEC_COLS, n_stress = -1, hbm_k_cli = 0, hbm_topk_cli = -1, hbm_mtp_stride_cli = 0;
    uint32_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--mtp-file") mtp_file = next();
        else if (a == "--prompt") text = next();
        else if (a == "--prompt-file") {
            const char * p = next();
            std::ifstream in(p, std::ios::binary);
            if (!in) { fprintf(stderr, "cannot read %s\n", p); return 2; }
            std::ostringstream o; o << in.rdbuf(); text = o.str();
        }
        else if (a == "--raw") raw = true;
        else if (a == "--save-ref") save_ref = next();
        else if (a == "--cmp-ref") cmp_file = next();
        else if (a == "--need-bits") need_bits = true;
        else if (a == "--test-topk") t_topk = true;
        else if (a == "--test-ckpt") t_ckpt = true;
        else if (a == "--hbm-draft") hbm_draft_cli = true;
        else if (a == "--hbm-k") hbm_k_cli = atoi(next());
        else if (a == "--hbm-topk") hbm_topk_cli = atoi(next());
        else if (a == "--ver-grp") ver_grp_cli = true;
        else if (a == "--ver-graph-check") ver_graph_check_cli = true;
        else if (a == "--hbm-adapt") hbm_adapt_cli = true;
        else if (a == "--hbm-mtp") hbm_mtp_cli = true;
        else if (a == "--hbm-mtp-stride") hbm_mtp_stride_cli = atoi(next());
        else if (a == "--n-gen") n_gen = atoi(next());
        else if (a == "--ctx") n_ctx = atoi(next());
        else if (a == "--depth") depth = atoi(next());
        else if (a == "--width") width = atoi(next());
        else if (a == "--stress") n_stress = atoi(next());
        else if (a == "--seed") seed = (uint32_t) strtoul(next(), nullptr, 10);
        else if (a[0] != '-' && model.empty()) model = a;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (hbm_draft_cli) setenv("G9_NEMO_HBM_DRAFT", "1", 0);
    if (hbm_k_cli > 0) setenv("G9_NEMO_HBM_DRAFT_K", std::to_string(hbm_k_cli).c_str(), 1);
    if (hbm_topk_cli >= 0) setenv("G9_NEMO_HBM_TOPK", std::to_string(hbm_topk_cli).c_str(), 1);
    if (ver_grp_cli) setenv("G9_NEMO_VER_GRP", "1", 0);
    if (ver_graph_check_cli) setenv("G9_NEMO_VER_GRAPH", "1", 0);
    if (hbm_mtp_cli) setenv("G9_NEMO_HBM_MTP", "1", 0);
    if (hbm_adapt_cli) {
        setenv("G9_NEMO_HBM_ADAPT", "1", 1);
        if (!mtp_file.empty()) setenv("G9_NEMO_HBM_MTP", "1", 0);
        else                   setenv("G9_NEMO_HBM_DRAFT", "1", 0);
    }
    if (hbm_mtp_stride_cli > 0) setenv("G9_NEMO_HBM_MTP_STRIDE", std::to_string(hbm_mtp_stride_cli).c_str(), 1);
    if (model.empty() && t_topk && !t_ckpt) {
        const int bad = topk_kernels(seed);
        printf("%s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    if (model.empty() || n_gen < 2 || ((t_topk || t_ckpt) && !(save_ref.empty() && cmp_file.empty())) || width < 2 || width > NEMO_SPEC_COLS || depth < 1 || depth >= width ||
        (!save_ref.empty() && !cmp_file.empty()) || (need_bits && cmp_file.empty())) {
        fprintf(stderr, "usage: g9-nemo-spec-test MODEL.gguf [--mtp-file F] [--prompt TEXT | --prompt-file F] [--raw] [--n-gen N >= 2] [--ctx N]\n"
                        "       [--depth D < K] [--width K 2..%d] [--stress N tokens, 0: skip] [--seed S]\n"
                        "       [--ver-grp] [--ver-graph-check] [--hbm-draft [--hbm-k K] [--hbm-topk K]]\n"
                        "       [--hbm-mtp [--hbm-mtp-stride 1..3]] [--hbm-adapt]\n"
                        "       [--save-ref F | --cmp-ref F [--need-bits]] | [--test-topk] [--test-ckpt]\n"
                        "       g9-nemo-spec-test --test-topk (the kernels alone, no model)\n", NEMO_SPEC_COLS);
        return 2;
    }
    try {
        Text tx(model);
        GGUFFile f;
        f.open(model);
        const ModelConfig mc = load_config(f);
        if (mc.arch != Arch::NEMOCHONK) throw std::runtime_error("not a NemoChonk model: " + f.arch());
        std::vector<std::string> texts;
        if (!text.empty()) texts = {text};
        else if (t_topk || t_ckpt) texts = {builtin_edit(), builtin_long(tx, mc.nemo.idx_topk + 300)};
        else if (ver_grp_cli || hbm_mtp_cli || ver_graph_check_cli || hbm_adapt_cli) texts = {builtin_edit(), builtin_long(tx, std::max(mc.nemo.idx_topk + 1200, 3300))};
        else texts = {builtin_edit(), "Explain in a few paragraphs why the sky is blue at noon and red at sunset."};
        std::vector<std::vector<int32_t>> prompts;
        int longest = 0;
        for (auto & s : texts) {
            prompts.push_back(raw ? tx.tokenize(s, true, false) : tx.chat_tokens({{"user", s}}, true, false));
            longest = std::max(longest, (int) prompts.back().size());
        }
        NemoOptions o;
        o.n_ctx = std::max({n_ctx, longest + (t_ckpt ? 2 : 1) * n_gen + 32, 4096});
        o.n_ubatch = fit_nemo_ubatch();
        o.mtp_path = mtp_file;
        o.spec_max = width;
        // the files first: a wrong path should not cost the load
        std::ofstream ref_out;
        std::ifstream ref_in;
        const std::vector<int32_t> head = {REF_MAGIC, mc.nemo.n_vocab, (int32_t) prompts.size()};
        if (!save_ref.empty()) {
            ref_out.open(save_ref, std::ios::binary);
            if (!ref_out) throw std::runtime_error("cannot write " + save_ref);
            put_ints(ref_out, head);
        }
        if (!cmp_file.empty()) {
            ref_in.open(cmp_file, std::ios::binary);
            if (!ref_in) throw std::runtime_error("cannot read " + cmp_file);
            if (get_ints(ref_in, head.size()) != head) throw std::runtime_error("--cmp-ref: " + cmp_file + " is not of this model and these prompts");
        }
        NemoChonk m(f, mc.nemo, o);
        printf("%d card%s, exchange: %s, graphs %s, ver_graph %s, ver_grp %s, hbm_draft %s, hbm_mtp %s, hbm_adapt %s [%d..%d]\n",
               m.n_cards(), m.n_cards() > 1 ? "s" : "", m.exchange(), m.graphs_on() ? "on" : "off",
               m.ver_graph_enabled() ? "on" : "off", m.ver_grp_enabled() ? "on" : "off",
               m.hbm_draft_enabled() ? "on" : "off", m.hbm_mtp_enabled() ? "on" : "off",
               m.hbm_adapt_enabled() ? "on" : "off", m.hbm_adapt().cfg.min_k, m.hbm_adapt().cfg.max_k);

        int bad = t_topk ? topk_kernels(seed) : 0;
        for (size_t p = 0; p < prompts.size(); ++p) {
            fprintf(stderr, "\n== prompt %zu: %zu tokens, %d generated (positions %s the indexer's top %d)\n", p + 1, prompts[p].size(), n_gen,
                    (int) prompts[p].size() + n_gen > mc.nemo.idx_topk ? "past" : "within", mc.nemo.idx_topk);
            Test T{m, prompts[p], n_gen, {}};
            if (t_topk || t_ckpt) {
                if (t_topk) bad += topk_model(T, width, seed, p);
                if (t_ckpt) bad += test_ckpt(T, p);
                fflush(stdout);
                continue;
            }
            T.alt.sync(strip_numbers(tx, texts[p]));
            std::vector<uint64_t> h1, h2;
            double sec = 0, dummy = 0;
            if (ref_out.is_open()) { put_ints(ref_out, {(int32_t) prompts[p].size(), n_gen}); put_ints(ref_out, prompts[p]); }
            const std::vector<int32_t> ref = T.plain(dummy, &h1, ref_out.is_open() ? &ref_out : nullptr);
            if (ref_out.is_open()) {
                put_ints(ref_out, ref);
                if (!ref_out.flush()) throw std::runtime_error("cannot write " + save_ref);
            }
            const int d0 = diffs(ref, T.plain(dummy, &h2), "plain again");
            int dh = 0;
            for (size_t i = 0; i < h1.size(); ++i) dh += h1[i] != h2[i];
            const int d1 = diffs(ref, T.plain(sec, nullptr), "plain, timed");
            const double tps = (n_gen - 1) / sec;
            printf("prompt %zu plain        %d/%d token diffs, %d/%d logits rows differ between two runs   %.1f tok/s\n", p + 1, d0 + d1, n_gen, dh, n_gen, tps);
            bad += d0 + d1 + dh;
            if (ref_in.is_open()) bad += !cmp_ref(T, ref_in, need_bits, p);

            const bool hbm_only_cli = (hbm_draft_cli || hbm_mtp_cli || hbm_adapt_cli) && !ver_grp_cli && !ver_graph_check_cli;
            const int ns = hbm_only_cli ? 0 : (n_stress < 0 ? n_gen : std::min(n_stress, n_gen));
            if (ver_graph_check_cli && ns >= 2) {
                // Paired A/B stress test: G9_NEMO_VER_GRAPH=0 vs G9_NEMO_VER_GRAPH=1 bit-exact logit + argmax parity across widths 1..width
                const bool orig_vgr = m.ver_graph_enabled();
                double ms_ab[2] = {};
                for (int vgr = 0; vgr <= 1; ++vgr) {
                    m.set_ver_graph(vgr != 0);
                    m.reset_ver_grp_stats();
                    long rows = 0;
                    const auto ts0 = clk::now();
                    const int b = T.stress({ref.begin(), ref.begin() + ns}, h1, width, seed, m.has_mtp(), rows);
                    ms_ab[vgr] = since(ts0) * 1000.0;
                    const NemoVerGrpStats vgs = m.ver_grp_stats();
                    printf("prompt %zu stress[vgr=%d] %d/%ld logits rows differ from plain decode (bits)   %.1f ms   ver_graph_replays=%llu (cap=%llu)",
                           p + 1, vgr, b, rows, ms_ab[vgr],
                           (unsigned long long) vgs.ver_graph_replays, (unsigned long long) vgs.ver_graph_captures);
                    if (vgs.total_groups > 0)
                        printf("   grp=%.2fx", vgs.compression());
                    if (vgr == 1 && ms_ab[1] > 0.0 && ms_ab[0] > 0.0)
                        printf("   A/B=%.2fx", ms_ab[0] / ms_ab[1]);
                    printf("\n");
                    bad += b;
                }
                m.set_ver_graph(orig_vgr);
            } else if (ver_grp_cli && ns >= 2) {
                // Paired A/B stress test: ver_grp=0 vs ver_grp=1 bit-exact logit + argmax parity across widths 1..width
                const bool orig_vg = m.ver_grp_enabled();
                for (int vg = 0; vg <= 1; ++vg) {
                    m.set_ver_grp(vg != 0);
                    m.reset_ver_grp_stats();
                    long rows = 0;
                    const auto ts0 = clk::now();
                    const int b = T.stress({ref.begin(), ref.begin() + ns}, h1, width, seed, m.has_mtp(), rows);
                    const double ms = since(ts0) * 1000.0;
                    const NemoVerGrpStats vgs = m.ver_grp_stats();
                    printf("prompt %zu stress[vg=%d] %d/%ld logits rows differ from plain decode (bits)   %.1f ms",
                           p + 1, vg, b, rows, ms);
                    if (vg && vgs.total_groups > 0)
                        printf("   grp_ratio=%.2fx (%llu -> %llu)", vgs.compression(),
                               (unsigned long long) vgs.total_items, (unsigned long long) vgs.total_groups);
                    printf("\n");
                    bad += b;
                }
                m.set_ver_grp(orig_vg);
            } else if (ns >= 2) {
                long rows = 0;
                m.reset_ver_grp_stats();
                const int b = T.stress({ref.begin(), ref.begin() + ns}, h1, width, seed, m.has_mtp(), rows);
                const NemoVerGrpStats vgs = m.ver_grp_stats();
                printf("prompt %zu stress       %d/%ld logits rows differ from plain decode (bits)", p + 1, b, rows);
                if (m.ver_grp_enabled() && vgs.total_groups > 0)
                    printf("   grp_ratio=%.2fx (%llu -> %llu)", vgs.compression(),
                           (unsigned long long) vgs.total_items, (unsigned long long) vgs.total_groups);
                printf("\n");
                bad += b;
            }
            if (!hbm_only_cli) {
                struct Mode { const char * name; bool lk, mtp; };
                for (const Mode & M : {Mode{"lookup", true, false}, Mode{"mtp", false, true}, Mode{"mtp+lookup", true, true}}) {
                    if (M.mtp && !m.has_mtp()) continue;
                    if (ver_graph_check_cli) {
                        // Paired A/B: G9_NEMO_VER_GRAPH=0 vs G9_NEMO_VER_GRAPH=1
                        const bool orig_vgr = m.ver_graph_enabled();
                        double ts_ab[2] = {};
                        for (int vgr = 0; vgr <= 1; ++vgr) {
                            m.set_ver_graph(vgr != 0);
                            int d = 0;
                            Stats S;
                            for (int it = 0; it < 2; ++it) { S = Stats(); d += diffs(ref, T.spec(M.lk, M.mtp, depth, width, S), M.name); }
                            bad += d;
                            ts_ab[vgr] = (n_gen - 1) / S.sec;
                            printf("prompt %zu %-10s[vgr=%d] %d/%d token diffs   %.1f tok/s (%.2fx)   draft=%.1fms verify=%.1fms   ver_graph_replays=%llu (cap=%llu)",
                                   p + 1, M.name, vgr, d, 2 * n_gen, ts_ab[vgr], ts_ab[vgr] / tps, S.draft_ms, S.verify_ms,
                                   (unsigned long long) S.vg_stats.ver_graph_replays, (unsigned long long) S.vg_stats.ver_graph_captures);
                            if (vgr == 1 && ts_ab[0] > 0.0) printf("   A/B=%.2fx", ts_ab[1] / ts_ab[0]);
                            printf("\n");
                        }
                        m.set_ver_graph(orig_vgr);
                    } else if (ver_grp_cli) {
                        // Paired A/B: ver_grp=0 vs ver_grp=1
                        const bool orig_vg = m.ver_grp_enabled();
                        double ts_ab[2] = {};
                        for (int vg = 0; vg <= 1; ++vg) {
                            m.set_ver_grp(vg != 0);
                            int d = 0;
                            Stats S;
                            for (int it = 0; it < 2; ++it) { S = Stats(); d += diffs(ref, T.spec(M.lk, M.mtp, depth, width, S), M.name); }
                            bad += d;
                            ts_ab[vg] = (n_gen - 1) / S.sec;
                            printf("prompt %zu %-10s[vg=%d] %d/%d token diffs   %.1f tok/s (%.2fx)   draft=%.1fms verify=%.1fms   %ld passes + %ld plain",
                                   p + 1, M.name, vg, d, 2 * n_gen, ts_ab[vg], ts_ab[vg] / tps, S.draft_ms, S.verify_ms, S.passes, S.plain);
                            if (vg && S.vg_stats.total_groups > 0)
                                printf("   grp=%.2fx (%llu->%llu)", S.vg_stats.compression(),
                                       (unsigned long long) S.vg_stats.total_items, (unsigned long long) S.vg_stats.total_groups);
                            if (vg && ts_ab[0] > 0.0) printf("   A/B=%.2fx", ts_ab[1] / ts_ab[0]);
                            printf("\n");
                        }
                        m.set_ver_grp(orig_vg);
                    } else {
                        int d = 0;
                        Stats S;
                        for (int it = 0; it < 2; ++it) { S = Stats(); d += diffs(ref, T.spec(M.lk, M.mtp, depth, width, S), M.name); }
                        bad += d;
                        const double ts = (n_gen - 1) / S.sec;
                        printf("prompt %zu %-12s %d/%d token diffs   %.1f tok/s (%.2fx)   draft=%.1fms verify=%.1fms   %ld passes + %ld plain steps",
                               p + 1, M.name, d, 2 * n_gen, ts, ts / tps, S.draft_ms, S.verify_ms, S.passes, S.plain);
                        if (S.lk_n) printf(", lookup %ld/%ld accepted in %ld", S.lk_acc, S.lk_dr, S.lk_n);
                        if (m.ver_grp_enabled() && S.vg_stats.total_groups > 0)
                            printf(", grp %.2fx", S.vg_stats.compression());
                        for (int k = 0; k < NEMO_SPEC_COLS && S.d_n[k]; ++k) printf(", d%d %.1f%% (%ld/%ld)", k, 100.0 * (double) S.d_acc[k] / (double) S.d_n[k], S.d_acc[k], S.d_n[k]);
                        printf("\n");
                    }
                }
            }
            if (hbm_draft_cli || m.hbm_draft_enabled() || hbm_mtp_cli || m.hbm_mtp_enabled() || hbm_adapt_cli || m.hbm_adapt_enabled()) {
                const int hbm_k = std::min(m.hbm_draft_cfg().draft_k, width - 1);
                if (m.has_mtp() && (hbm_mtp_cli || m.hbm_mtp_enabled())) {
                    long crow = 0, cmtp = 0;
                    const int pb = T.mtp_burst_parity(ref, h1, hbm_k, width, crow, cmtp);
                    printf("prompt %zu hbm-mtp-par  %d diffs (%ld logit rows, %ld MTP checkpoints bit-exact)\n",
                           p + 1, pb, crow, cmtp);
                    bad += pb;
                }
                struct HMode { const char * name; bool lk, mtp, compound, hybrid; };
                std::vector<HMode> hmodes;
                hmodes.push_back({"hbm-draft", false, false, false, false});
                if (m.has_mtp() && (hbm_mtp_cli || m.hbm_mtp_enabled() || hbm_adapt_cli)) {
                    hmodes.push_back({"hbm-mtp", false, false, true, false});
                    hmodes.push_back({"hbm-mtp+lk", true, false, true, true});
                } else {
                    hmodes.push_back({"hbm+lookup", true, false, false, true});
                    if (m.has_mtp()) hmodes.push_back({"hbm+mtp", true, true, false, false});
                }
                for (const HMode & M : hmodes) {
                    const bool ab_vgr = ver_graph_check_cli;
                    const bool ab_adapt = !ab_vgr && hbm_adapt_cli;
                    const bool ab_vg = !ab_vgr && !ab_adapt && ver_grp_cli;
                    const int lo = (ab_vgr || ab_adapt || ab_vg) ? 0 : 1;
                    const int hi = 1;
                    const bool orig_vg = m.ver_grp_enabled();
                    const bool orig_vgr = m.ver_graph_enabled();
                    const bool orig_ad = m.hbm_adapt_enabled();
                    double ts_ab[2] = {};
                    for (int arm = lo; arm <= hi; ++arm) {
                        if (ab_vgr) m.set_ver_graph(arm != 0);
                        else if (ab_adapt) m.set_hbm_adapt(arm != 0);
                        else if (ab_vg) m.set_ver_grp(arm != 0);
                        int d = 0;
                        Stats S;
                        for (int it = 0; it < 2; ++it) {
                            S = Stats();
                            d += diffs(ref, T.hbm_spec(M.lk, M.mtp, depth, hbm_k, width, S, M.compound, M.hybrid), M.name);
                        }
                        bad += d;
                        const double ts = (n_gen - 1) / S.sec;
                        ts_ab[arm] = ts;
                        const double avg_acc = S.hbm_n ? (double) S.hbm_acc / (double) S.hbm_n : 0.0;
                        const double tok_per_pass = S.passes ? (double) (S.hbm_acc + S.lk_acc + S.mtp_acc + S.passes) / (double) S.passes : 0.0;
                        if (ab_vgr)
                            printf("prompt %zu %-10s[vgr=%d] %d/%d token diffs   %.1f tok/s (%.2fx)", p + 1, M.name, arm, d, 2 * n_gen, ts, ts / tps);
                        else if (ab_adapt)
                            printf("prompt %zu %-10s[adp=%d] %d/%d token diffs   %.1f tok/s (%.2fx)", p + 1, M.name, arm, d, 2 * n_gen, ts, ts / tps);
                        else if (ab_vg)
                            printf("prompt %zu %-10s[vg=%d] %d/%d token diffs   %.1f tok/s (%.2fx)", p + 1, M.name, arm, d, 2 * n_gen, ts, ts / tps);
                        else
                            printf("prompt %zu %-12s %d/%d token diffs   %.1f tok/s (%.2fx)", p + 1, M.name, d, 2 * n_gen, ts, ts / tps);
                        printf("   avg_acc=%.2f (%.2f tok/pass)   draft=%.1fms verify=%.1fms   ver_graph_replays=%llu   cold_saved=%llu oracle=%llu/%llu/%llu/%llu",
                               avg_acc, tok_per_pass, S.draft_ms, S.verify_ms,
                               (unsigned long long) S.vg_stats.ver_graph_replays,
                               (unsigned long long) S.hbm_stats.draft_cold_saved,
                               (unsigned long long) S.hbm_stats.oracle_enqueued,
                               (unsigned long long) S.hbm_stats.oracle_reused,
                               (unsigned long long) S.hbm_stats.oracle_bound,
                               (unsigned long long) S.hbm_stats.oracle_hits);
                        if (m.hbm_adapt_enabled())
                            printf("   avg_k=%.2f(end=%d)", S.adapt_avg_k, S.adapt_end_k);
                        if (M.compound)
                            printf("   trunk_batches=%llu mtp_steps=%llu",
                                   (unsigned long long) S.hbm_stats.trunk_batches,
                                   (unsigned long long) S.hbm_stats.mtp_draft_steps);
                        if (S.vg_stats.total_groups > 0)
                            printf("   grp=%.2fx (%llu->%llu)", S.vg_stats.compression(),
                                   (unsigned long long) S.vg_stats.total_items, (unsigned long long) S.vg_stats.total_groups);
                        if ((ab_vgr || ab_adapt || ab_vg) && arm == 1 && ts_ab[0] > 0.0)
                            printf("   A/B=%.2fx", ts_ab[1] / ts_ab[0]);
                        if (S.lk_n) printf("   lookup=%ld/%ld%s", S.lk_acc, S.lk_dr, S.ext_n ? ("(ext=" + std::to_string(S.ext_n) + ")").c_str() : "");
                        if (S.mtp_n) printf("   mtp=%ld/%ld", S.mtp_acc, S.mtp_dr);
                        for (int k = 0; k < NEMO_SPEC_COLS && S.d_n[k]; ++k) printf(", d%d %.1f%% (%ld/%ld)", k, 100.0 * (double) S.d_acc[k] / (double) S.d_n[k], S.d_acc[k], S.d_n[k]);
                        printf("\n");
                    }
                    if (ab_vgr) m.set_ver_graph(orig_vgr);
                    else if (ab_adapt) m.set_hbm_adapt(orig_ad);
                    else if (ab_vg) m.set_ver_grp(orig_vg);
                }
            }
            fflush(stdout);
        }
        printf("%s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-nemo-spec-test: %s\n", e.what());
        return 1;
    }
}
