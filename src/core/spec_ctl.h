#pragma once
// Speculative decoding controller for greedy / sampled MTP (g9-gen and g9-server): the draft depth and whether to
// take prompt-lookup drafts, chosen per request from what the verify accepted so far. On by default for Qwen4 at
// --mtp >= 2 (--mtp auto there is 2): G9_SPEC_ADAPT=0 turns it off (fixed depth, no lookup); G9_SPEC_ADAPT=1 turns it
// on for other models. It only picks drafts: the verify
// and the accept rule are unchanged, so the output is the same as without it (greedy: plain decode's text; sampled:
// the same distribution, every draft being a fixed token).
//
// Depth: starts at 1; goes to 2 while the running acceptance of the MTP head's first draft is >= G9_SPEC_UP (0.85)
// and back to 1 below G9_SPEC_DOWN (0.75); the gap between the two keeps it from flapping. Measured on Qwen4-35B-A3B
// (scratch/q4brink/spec s1): depth 2 beat depth 1 where draft 0 was accepted 93-100 % (code, tool calls, edits,
// rewrites) and lost where it was accepted 63-67 % (chat).
// Lookup: the tokens that followed the latest earlier occurrence of the last 4..k tokens (G9_NGRAM = k: 3 with the
// controller on, else 0 = off) are
// the drafts (up to nmax) when their first token is the MTP head's draft 0 (agree) and the running acceptance of
// lookup drafts is >= G9_NGRAM_GATE (0.4); below the gate, one eligible cycle in 8 still tries them so it can recover.
// G9_NGRAM_FULL=f (0.7; 0: off): while that acceptance is below f, at most 2 lookup drafts a cycle.
// Draft vocab: with the controller on and no fixed draft vocab (--draft-vocab, G9_MTP_VOCAB, the head file), the
// draft lm_head scores ids below G9_SPEC_VOCAB (98304; 0: full) while fewer than 5 % of the recent tokens (prompt tail
// and reply) are at or above it, else the full vocab. Qwen4 greedy, --mtp auto (scratch/q4brink/spec e1 / e2), tok/s
// full -> 98304 / 65536: chat 140.9 -> 144.5 / 144.8, code 166.7 -> 174.1 / 172.3, German 145.3 -> 147.7 / 145.8,
// Chinese 160.2 -> 149.8 / 131.3 (CJK ids are high: hence the fall-back to the full vocab). With the fall-back (e3), full ->
// adaptive 98304: chat 140.3 -> 144.0, code 166.3 -> 173.4, edit 202.8 -> 207.6, tool 183.6 -> 188.5, Chinese 159.5 ->
// 160.5, German 145.4 -> 145.9; same text.
// Qwen4-35B-A3B UD-Q4_K_XL, greedy, B=1, 512 tokens (scratch/q4brink/spec s4), tok/s fixed depth 1 -> this at --mtp 2:
// chat 140.3 -> 140.8, chat with thinking 144.0 -> 143.5, code 165.2 -> 166.7, file edit 170.1 -> 203.4, tool calls
// 171.1 -> 183.6, proofreading 170.3 -> 216.4; every output byte-identical to plain decode.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace g9 {

struct SpecCtl {
    int dmax = 1, ngk = 0, depth = 1, probe = 0;
    bool adapt = false, agree = true;
    float up = 0.85f, down = 0.75f, gate = 0.4f, full = 0.0f, a0 = 0.8f, gng = 0.5f;
    long n_ng = 0, n_ng_dr = 0, n_ng_acc = 0, n_d2 = 0, n_cyc = 0, n_vcut = 0;
    int vfix = 0, vcut = 0;   // fixed draft vocab (0: none) / the adaptive cut (0: off)
    float hi = 0.0f;          // running share of tokens at or above vcut

    static float envf(const char * n, float d) { const char * v = getenv(n); return v ? (float) atof(v) : d; }
    static int envi(const char * n, int d) { const char * v = getenv(n); return v ? atoi(v) : d; }

    // dmax: --mtp depth; on: the controller's default for this model (Qwen4: on), G9_SPEC_ADAPT overrides
    // fixed_vocab: the draft vocab from --draft-vocab / G9_MTP_VOCAB / the head file (0: none, the controller may cut)
    void init(int dmax_, bool on, int fixed_vocab = 0) {
        dmax = dmax_; adapt = envi("G9_SPEC_ADAPT", on ? 1 : 0) != 0 && dmax_ >= 2;
        depth = adapt ? 1 : dmax;
        ngk = std::max(0, envi("G9_NGRAM", adapt ? 3 : 0));
        agree = envi("G9_NGRAM_AGREE", 1) != 0;
        up = envf("G9_SPEC_UP", 0.85f); down = envf("G9_SPEC_DOWN", 0.75f); gate = envf("G9_NGRAM_GATE", 0.4f);
        full = envf("G9_NGRAM_FULL", 0.7f);
        vfix = std::max(0, fixed_vocab);
        vcut = vfix == 0 && adapt ? std::max(0, envi("G9_SPEC_VOCAB", 98304)) : 0;
    }
    // tokens of the context (prompt tail, then each emitted token) for the draft vocab choice
    void tok(int32_t t) { if (vcut > 0) hi += ((t >= vcut ? 1.0f : 0.0f) - hi) * (1.0f / 32.0f); }
    template <class It> void toks(It b, It e) { if (vcut > 0) for (It i = (e - b > 256 ? e - 256 : b); i != e; ++i) tok(*i); }
    // the draft lm_head's vocab this cycle (0: full)
    int draft_vocab() { if (vfix > 0) return vfix; if (vcut > 0 && hi < 0.05f) { ++n_vcut; return vcut; } return 0; }
    // MTP drafts this cycle
    int mtp_depth() const { return depth; }
    // lookup drafts of a history h(0 .. n - 1) (its last token is the pending one) into out, at most nmax; 0: none
    template <class H> int lookup(const H & h, int n, int32_t * out, int nmax) const {
        if (ngk <= 0) return 0;
        for (int k = std::min(4, n - 1); k >= ngk; --k)
            for (int i = n - k - 1; i >= 0; --i) {
                int q = 0;
                while (q < k && h(i + q) == h(n - k + q)) ++q;
                if (q < k) continue;
                int c = 0;
                while (c < nmax && i + k + c < n) { out[c] = h(i + k + c); ++c; }
                if (c > 0) return c;
            }
        return 0;
    }
    // does the MTP head draft token 0 this cycle even when lookup drafts are on offer (agree needs it)
    bool mtp_first() const { return agree; }
    // how many of the ng lookup drafts (nd) to take given the MTP head's draft 0 (md0, -1 when it was not drafted); 0: none.
    // Below G9_NGRAM_FULL (0: off) running lookup acceptance, at most 2 (a weak lookup costs a shorter verify)
    int take(int ng, const int32_t * nd, int32_t md0) {
        if (ng <= 0) return 0;
        if (agree && md0 >= 0 && nd[0] != md0) return 0;
        if (gng < gate && ++probe % 8 != 0) return 0;
        return full > 0 && gng < full ? std::min(ng, 2) : ng;
    }
    // after the verify: MTP draft 0 (md0 >= 0) and whether the target's token was it; lookup drafts taken (ng) and accepted
    void seen(int32_t md0, bool md0_ok, int ng, int acc) {
        ++n_cyc;
        if (depth >= 2) ++n_d2;
        if (md0 >= 0) {
            a0 += ((md0_ok ? 1.0f : 0.0f) - a0) * (1.0f / 16.0f);
            if (adapt) {
                if (depth == 1 && a0 >= up) depth = 2;
                else if (depth >= 2 && a0 < down) depth = 1;
            }
        }
        if (ng > 0) { ++n_ng; n_ng_dr += ng; n_ng_acc += acc; gng += ((float) acc / ng - gng) * (1.0f / 8.0f); }
    }
};

// Long lookups by measured rate (Qwen4, one reply writing; G9_LOOKUP, default on): when the end of the context repeats an
// earlier stretch of MIN or more tokens, what followed there (up to 7 tokens) can be the drafts. Whether that beats the
// MTP head's own drafts depends on the text (a file edit: yes, tool calls: often not), so both are timed on just those
// cycles, by match length, and the faster one is used; the other is tried again every 16th time. The figures are kept
// for the whole process (a start from a few cycles a reply chose worse: rewrites lost their gain). It only picks drafts: the replies are the same.
struct LookupCtl {
    static constexpr int MIN = 6, CAP = 48, NB = 3;
    struct Arm { double tok = 0, ms = 0; long n = 0; double rate() const { return ms > 0 ? tok / ms : 0; } };
    Arm arm[NB][2];   // [match length][0 the head's drafts, 1 the lookup's]
    long offers[NB] = {};
    static int bucket(int len) { return len < 12 ? 0 : len < 24 ? 1 : 2; }
    // the longest earlier match of the end of h(0 .. n - 1) (the latest of equals): its length, the tokens after it in out
    // (c: how many, at most nmax). 0: shorter than MIN
    template <class H> static int find(const H & h, int n, int32_t * out, int nmax, int & c) {
        c = 0;
        if (n < MIN + 1) return 0;
        const int32_t l0 = h(n - 1), l1 = h(n - 2);
        int best = 0, at = -1;
        for (int i = n - 2; i >= MIN - 1 && best < CAP; --i) {
            if (h(i) != l0 || h(i - 1) != l1) continue;
            int q = 2;
            while (q < CAP && q <= i && h(i - q) == h(n - 1 - q)) ++q;
            if (q > best) { best = q; at = i; }
        }
        if (best < MIN) return 0;
        while (c < nmax && at + 1 + c < n) { out[c] = h(at + 1 + c); ++c; }
        return best;
    }
    // the same match of the end of h(0 .. n - 1) in another array a (a's -1 entries end a stretch: no match or draft crosses
    // them); the latest of equals
    template <class H> static int find_in(const std::vector<int32_t> & a, const H & h, int n, int32_t * out, int nmax, int & c) {
        c = 0;
        const int na = (int) a.size();
        if (n < MIN + 1 || na < MIN + 1) return 0;
        const int32_t l0 = h(n - 1), l1 = h(n - 2);
        int best = 0, at = -1;
        for (int i = na - 2; i >= MIN - 1 && best < CAP; --i) {
            if (a[i] != l0 || a[i - 1] != l1) continue;
            int q = 2;
            while (q < CAP && q <= i && q < n && a[i - q] == h(n - 1 - q)) ++q;
            if (q > best) { best = q; at = i; }
        }
        if (best < MIN) return 0;
        while (c < nmax && at + 1 + c < na && a[at + 1 + c] >= 0) { out[c] = a[at + 1 + c]; ++c; }
        return c > 0 ? best : 0;
    }
    // a match is on offer (and the head's first draft agrees with it): take it?
    bool pick(int b) {
        const long k = offers[b]++;
        if (arm[b][1].n < 2) return true;
        if (arm[b][0].n < 2) return false;
        const bool lk = arm[b][1].rate() > arm[b][0].rate();
        return k % 16 == 15 ? !lk : lk;
    }
    void seen(int b, bool lk, int tok, double ms) {
        Arm & a = arm[b][lk ? 1 : 0];
        a.tok = a.tok * 0.95 + tok; a.ms = a.ms * 0.95 + ms; ++a.n;
    }
};

// The choice for a dense model (Qwen3.8-27B), where a wrong copied token costs more: how many of the copied tokens to
// check, 0: the MTP head's drafts. Every match is compared with what the reply then says, whether its tokens were used or
// not, so the reply's own rate of broken copies is known without trying them (tool calls break often, file edits hardly
// ever), and the length with the most expected tokens a ms is taken. It only picks drafts: the replies are the same.
struct CopyCtl {
    struct Reply {   // one reply's copies: tokens that came true, copies that broke (older ones count less)
        double ok = 0, bad = 0;
        std::vector<int32_t> c; int at = -1;   // the last match's tokens and their place in the text
        template <class H> void score(const H & h, int n) {
            if (at < 0) return;
            int k = 0;
            const int m = std::min((int) c.size(), n - at);
            while (k < m && h(at + k) == c[k]) ++k;
            if (m > 0) { ok = ok * 0.98 + k; bad = bad * 0.98 + (k < m ? 1 : 0); }
            at = -1;
        }
        void match(const int32_t * t, int n, int at_) { c.assign(t, t + n); at = at_; }
        double keep() const { return (ok + 20.0) / (ok + bad + 22.0); }   // the chance that the next copied token is right
    };
    // ms of a cycle by tokens checked, [0] after the head's drafts, [1] copied; the UD-IQ3_XXS times until measured
    double ms[2][9] = {{0, 26, 34, 43, 54, 66, 81, 94, 101}, {0, 26, 34, 41, 50, 59, 72, 82, 87}};
    long n[2][9] = {};
    void seen(bool copy, int cols, double t) {
        if (cols < 1 || cols > 8) return;
        double & m = ms[copy][cols];
        m += (t - m) * (n[copy][cols]++ < 4 ? 0.5 : 0.1);
    }
    // lc copied tokens on offer, the head drafts up to dmax
    int pick(const Reply & r, int lc, int dmax) const {
        double e = 1, p = 1;
        dmax = std::min(dmax, 7);
        for (int k = 0; k < dmax; ++k) e += p *= 0.95;
        double best = 1.04 * e / ms[0][dmax + 1], q = r.keep();   // 4 % better, or the head's
        int c = 0;
        e = 1; p = 0.98;   // the head's own first draft is the copy's first token here
        for (int k = 1; k <= std::min(lc, 7); ++k, p *= q) {
            e += p;
            if ((k == 3 || k == 4 || k == 7 || k == lc) && e / ms[1][k + 1] > best) { best = e / ms[1][k + 1]; c = k; }
        }
        return c;
    }
};

} // namespace g9
