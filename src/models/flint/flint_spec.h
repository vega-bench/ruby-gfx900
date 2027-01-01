// Speculative decoding for Flint, which has no MTP head: the drafts are copied from the context. When the end of the
// text (prompt, then reply; its last token is the pending one) repeats an earlier stretch of at least `mn` tokens, the
// tokens that followed the latest such stretch are the drafts. One Flint::forward(all) of the pending token and n drafts
// (FlintOptions.spec_rows = dmax + 1) gives a logits row each; the reply keeps a draft while the sampler, run on the row
// before it, picks that very token (Sampler's counter draw: the same text as one token a step, given the same logits),
// then the token it picked instead; Flint::set_n_past drops the rest.
// How many drafts (0: a plain step): the n with the most expected tokens a ms, (1 + a + .. + a^n) / ms[n], from the
// running chance a that a copied token comes true (every offer is scored against what the reply then says, checked or
// not, so a reply where copies break stops paying for checks) and the running ms of each kind of step.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace g9 {

struct FlintSpec {
    int dmax = 0;     // drafts a cycle at most (G9_FLINT_SPEC, 0 .. 7; 0: off)
    int mn = 3;       // the shortest repeated stretch that gives drafts (G9_FLINT_SPEC_MIN)
    bool fixed = false;   // G9_FLINT_SPEC_FIXED=1: always every draft on offer (measures)
    long cyc = 0, drafted = 0, kept = 0, steps = 0;
    double ms[8] = {8.2, 11.9, 14.4, 16.9, 19.4, 21.9, 24.4, 26.9};   // a step's ms by drafts checked (MI50 UD-Q4, first measures)
    long nms[8] = {};
    double ok = 0, tri = 0;           // scored copies: tokens that came true, tokens compared (older ones count less)
    int32_t sc[8]; int sn = 0, si = 0;  // the offer being scored and how far it came true

    static int envi(const char * n, int d) { const char * v = getenv(n); return v ? atoi(v) : d; }
    void init(int def) {
        dmax = std::max(0, std::min(7, envi("G9_FLINT_SPEC", def))); mn = std::max(2, envi("G9_FLINT_SPEC_MIN", 3));
        fixed = envi("G9_FLINT_SPEC_FIXED", 0) != 0;
    }
    void begin() { ok = tri = 0; sn = si = 0; }   // a new reply: its own rate of broken copies

    // drafts for the text h[0 .. n) into out: the latest longest match of its end (>= mn tokens), the tokens after it
    int find(const int32_t * h, int n, int32_t * out) const {
        if (dmax <= 0 || n <= mn) return 0;
        constexpr int CAP = 32;
        const int32_t last = h[n - 1];
        int best = 0, at = -1;
        for (int i = n - 2; i >= mn - 1; --i) {
            if (h[i] != last) continue;
            int q = 1;
            while (q < CAP && q <= i && h[i - q] == h[n - 1 - q]) ++q;
            if (q > best) { best = q; at = i; if (q >= CAP) break; }
        }
        if (best < mn) return 0;
        int c = 0;
        while (c < dmax && at + 1 + c < n && h[at + 1 + c] >= 0) { out[c] = h[at + 1 + c]; ++c; }   // < 0: a picture's row, not a token
        return c;
    }
    double rate() const { return (ok + 1.4) / (tri + 2.0); }   // the chance a copied token comes true (prior 0.7)
    // c drafts on offer (dr): how many to check, 0: a plain step. The offer is scored from here on unless one still is
    int choose(const int32_t * dr, int c) {
        if (c <= 0) return 0;
        if (sn == 0) { std::copy(dr, dr + c, sc); sn = c; si = 0; }
        if (fixed) return c;
        const double a = rate();
        int best = 0;
        double e = 1.0, p = 1.0, br = 1.0 / ms[0];
        for (int n = 1; n <= c; ++n) {
            p *= a; e += p;
            if (e / ms[n] > br) { br = e / ms[n]; best = n; }
        }
        return best;
    }
    // every token the reply takes, in order (scores the offer)
    void tok(int32_t t) {
        if (sn == 0) return;
        ok *= 0.97; tri *= 0.97;
        tri += 1.0;
        if (t == sc[si]) { ok += 1.0; if (++si == sn) sn = 0; }
        else sn = 0;
    }
    void time(int n, double t) { double & m = ms[n]; m += (t - m) * (nms[n]++ < 4 ? 0.5 : 0.1); }
    void seen(int nd, int k) { ++cyc; drafted += nd; kept += k; }
};

} // namespace g9
