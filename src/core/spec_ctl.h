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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace g9 {

// G9_LOOKUP_IMG (default 1; audit 2): lookup drafts end before an image row. A prompt's image rows are negative ids in the
// slot's tokens: as a draft, forward_n's embedding throws and the reply ends in an error (a greedy retry meets the same
// drafts). 0: as 2.1.2
inline bool lookup_img_stop() {
    static const bool on = !getenv("G9_LOOKUP_IMG") || atoi(getenv("G9_LOOKUP_IMG")) != 0;
    return on;
}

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
                while (c < nmax && i + k + c < n && !(h(i + k + c) < 0 && lookup_img_stop())) { out[c] = h(i + k + c); ++c; }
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

// How far to draft with a Qwen4 head file that records a gap (the 12-07 head), in place of that gap (G9_MTP_JOINT, default
// on; 0: the gap). A draft whose best logit leads the next by `lead` is right with probability 1 / (1 + exp(a - b lead)) (a
// logistic fit over the head's chain at 7,000 places of 24 texts, the lead capped), and it only counts when the ones before
// it are right too: the product is the chance that checking it gains a token. Below G9_MTP_PDROP it is not worth its column
// and is left out; below G9_MTP_PMIN it is checked, but another draft after it is not worth the head's pass.
struct DraftStop {
    bool on = false;
    float a = 0.83f, b = 0.50f, cap = 10, pmin = 0.5f, pdrop = 0.3f, pj = 1;
    void init(bool def) {
        on = def && joint();
        pmin = SpecCtl::envf("G9_MTP_PMIN", pmin); pdrop = SpecCtl::envf("G9_MTP_PDROP", pdrop);
    }
    static bool joint() { return SpecCtl::envi("G9_MTP_JOINT", 1) != 0; }
    // the next draft of this cycle (k: 0 first): 0 leave it out and stop, 1 check it and stop, 2 go on
    int see(int k, float lead) {
        if (k == 0) pj = 1;
        pj /= 1 + std::exp(a - b * std::min(lead, cap));
        return pj < pdrop ? 0 : pj < pmin ? 1 : 2;
    }
};

// The places in a token array by the 4 tokens that end there (LookupCtl::find_ix): a long lookup then reads only those,
// latest first, not the whole context (196K tokens: 200 - 400 us a cycle on a Xeon W-2125). Tokens go in and out at the
// end, so a chat's next turn indexes only what is new.
struct LookupIndex {
    static constexpr int K = 4, BITS = 17;
    std::vector<int32_t> tok;          // the tokens indexed
    std::vector<int32_t> head, prev;   // [key]: the latest place with it; [place]: the one before with the same key
    std::vector<uint32_t> key;
    static uint32_t hash(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t x = (uint64_t) (uint32_t) a << 32 | (uint32_t) b, y = (uint64_t) (uint32_t) c << 32 | (uint32_t) d;
        x = (x * 0x9E3779B97F4A7C15ull) ^ (y * 0xC2B2AE3D27D4EB4Full);
        return (uint32_t) ((x ^ (x >> 29)) * 0xBF58476D1CE4E5B9ull >> (64 - BITS));
    }
    void push(int32_t t) {
        if (head.empty()) head.assign((size_t) 1 << BITS, -1);
        tok.push_back(t);
        const int i = (int) tok.size() - 1;
        uint32_t k = 0; int32_t pv = -1;
        if (i >= K - 1) { k = hash(tok[i - 3], tok[i - 2], tok[i - 1], t); pv = head[k]; head[k] = i; }
        key.push_back(k); prev.push_back(pv);
    }
    void cut(size_t n) {   // keep the first n
        if (n < tok.size() / 2) { const std::vector<int32_t> t(tok.begin(), tok.begin() + n); clear(); for (int32_t x : t) push(x); return; }
        while (tok.size() > n) {
            const int i = (int) tok.size() - 1;
            if (i >= K - 1) head[key[i]] = prev[i];
            tok.pop_back(); key.pop_back(); prev.pop_back();
        }
    }
    void clear() { tok.clear(); key.clear(); prev.clear(); std::fill(head.begin(), head.end(), -1); }
    void extend(const std::vector<int32_t> & a) { for (size_t i = tok.size(); i < a.size(); ++i) push(a[i]); }   // a: tok and more
    void sync(const std::vector<int32_t> & a) {   // any a: what it shares with tok stays
        size_t n = 0;
        while (n < a.size() && n < tok.size() && a[n] == tok[n]) ++n;
        cut(n); extend(a);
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
    // the longest earlier match of the end of h(0 .. n - 1) (the latest of equals) among ix's tokens (its -1 entries end a
    // stretch: no match or draft crosses them): its length, 0: shorter than MIN. The tokens after it in out (c: how many, at
    // most nmax), the first of them from place `at`. own: ix holds h(0 .. n - 2), else another array
    template <class H> static int find_ix(const LookupIndex & ix, bool own, const H & h, int n, int32_t * out, int nmax, int & c, int & at) {
        c = 0; at = -1;
        const std::vector<int32_t> & a = ix.tok;
        const int na = (int) a.size();
        if (n < MIN + 1 || na < MIN + (own ? 0 : 1)) return 0;
        int best = 0;
        for (int i = ix.head[LookupIndex::hash(h(n - 4), h(n - 3), h(n - 2), h(n - 1))]; i >= MIN - 1 && best < CAP; i = ix.prev[i]) {
            if (!own && i == na - 1) continue;   // nothing after it
            int q = 0;
            while (q < CAP && q <= i && q < n && a[i - q] == h(n - 1 - q)) ++q;
            if (q > best) { best = q; at = i + 1; }
        }
        if (best < MIN) { at = -1; return 0; }
        for (; c < nmax; ++c) {
            const int p = at + c;
            const int32_t t = p < na ? a[p] : own && p == na ? h(n - 1) : -1;
            if (t < 0) break;   // a stretch's end, or an image's row
            out[c] = t;
        }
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

// A long lookup's copy followed through the reply (Qwen4). LookupCtl::find_ix starts it; then
// - a copy that breaks (a renamed call, a line put in) goes on nearby, so once 2 tokens match there it goes on with what
//   follows them, where a match elsewhere needs 6 (G9_LOOKUP_ANCHOR, default on; n: that many tokens)
// - what the reply wrote in place of some tokens is kept (a rename), and the copies after it have it (G9_LOOKUP_SUBST, default on)
// - of two matches of the same length the stripped lines' (Job::alt) is taken, not the numbered ones', which break at the
//   next line (G9_LOOKUP_TIE, default on)
// It only picks drafts: the replies are the same.
struct LookupTrail {
    static constexpr int G = 16, SPAN = 48, BACK = 8, AHEAD = 48, ARM = 12;   // ARM: only a copy of this many tokens leaves a place to go on from
   
    struct Rule { int32_t p; std::vector<int32_t> x, y; };   // after p (-1: any token) the reply has y for x
    std::vector<Rule> rules;   // the latest last
    // the last offer: from history place n0, gen[k] copied from place src[k] (rule[k]: by that rule, else -1)
    int own = 0, n0 = -1, ng = 0, len = 0;
    int32_t gen[G]; int src[G], rule[G];
    int bown = -1, bat = 0, bn = 0;   // the break: place `bat` of array bown held what history place bn did not repeat
    bool told = false;                // learned from that break
    long n_near = 0, n_rule = 0;      // offers after a break, copied tokens a rule changed

    static int opt(const char * n, int d) { const char * v = getenv(n); return v ? atoi(v) : d; }

    // the copy from place p of a on, with the rules
    template <class H> void make(const std::vector<int32_t> & a, bool own_, const H & h, int n, int p) {
        const int na = (int) a.size();
        const auto at = [&](int i) { return i < na ? a[i] : own_ && i == na ? h(n - 1) : -1; };
        own = own_; n0 = n; ng = 0;
        while (ng < G) {
            int r = -1;
            for (int i = (int) rules.size() - 1; i >= 0 && r < 0; --i) {
                const Rule & R = rules[i];
                if (R.p >= 0 && (p == 0 || at(p - 1) != R.p)) continue;
                size_t k = 0;
                while (k < R.x.size() && at(p + (int) k) == R.x[k]) ++k;
                if (k == R.x.size()) r = i;
            }
            if (r >= 0) {
                for (int32_t t : rules[r].y) if (ng < G) { gen[ng] = t; src[ng] = p; rule[ng++] = r; ++n_rule; }
                p += (int) rules[r].x.size();
            } else {
                const int32_t t = at(p);
                if (t < 0) break;   // a stretch's end, or an image's row
                gen[ng] = t; src[ng] = p++; rule[ng++] = -1;
            }
        }
    }
    // did the text go on as the last offer had it: if not, the break is there
    template <class H> void check(const H & h, int n) {
        if (n0 < 0) return;
        int k = 0;
        while (k < ng && n0 + k < n && gen[k] == h(n0 + k)) ++k;
        if (k < ng && n0 + k < n) {
            if (len + k >= ARM) { bown = own; bat = src[k]; bn = n0 + k; told = false; }
            if (rule[k] >= 0) rules.erase(rules.begin() + rule[k]);
        }
        n0 = -1;
    }
    // what stood between the break and where the copy goes on (the q tokens before place p and before history place n match)
    template <class H> void learn(const std::vector<int32_t> & a, const H & h, int n, int p, int q) {
        q = std::min({q, p - bat, n - bn});
        const int nx = p - q - bat, ny = n - q - bn;
        if (nx < 1 || ny < 1 || nx > 4 || ny > 4 || bat < 1 || a[bat - 1] < 0) return;
        Rule R{a[bat - 1], {a.begin() + bat, a.begin() + bat + nx}, {}};
        for (int i = 0; i < ny; ++i) R.y.push_back(h(bn + i));
        for (int32_t t : R.x) if (t < 0) return;
        if (nx >= 2) R.p = -1;
        for (size_t i = 0; i < rules.size(); ++i)
            if (rules[i].x == R.x && (rules[i].y == R.y || rules[i].p == R.p)) {
                if (rules[i].y == R.y && rules[i].p != R.p) R.p = -1;   // the same after two tokens: after any
                rules.erase(rules.begin() + i); break;
            }
        rules.push_back(R);
        if (rules.size() > 32) rules.erase(rules.begin());
    }
    // the copy to draft after h(0 .. n - 1) into out (c: how many, at most nmax): the length of the match it stands on (one
    // that goes on after a break counts as LookupCtl::CAP), 0: none. ic: h(0 .. n - 2); ia: the stripped lines
    template <class H> int offer(const LookupIndex & ic, const LookupIndex & ia, const H & h, int n, int32_t * out, int nmax, int & c) {
        static const int lmin = opt("G9_LOOKUP_ANCHOR", 1) == 1 ? 2 : opt("G9_LOOKUP_ANCHOR", 1), sub = opt("G9_LOOKUP_SUBST", 1), tie = opt("G9_LOOKUP_TIE", 1);
        int32_t t[2];
        int at = -1, a2 = -1, cc = 0;
        c = 0;
        check(h, n);
        bool ow = true;
        len = LookupCtl::find_ix(ic, true, h, n, t, 1, cc, at);
        if (!ia.tok.empty() && (tie || len < LookupCtl::CAP)) {
            const int l2 = LookupCtl::find_ix(ia, false, h, n, t, 1, cc, a2);
            if (l2 > 0 && l2 >= len + (tie ? 0 : 1)) { len = l2; at = a2; ow = false; }
        }
        if (lmin > 0 && bown >= 0 && n - bn <= SPAN) {
            const std::vector<int32_t> & a = bown ? ic.tok : ia.tok;
            const int w = bat + (n - 1 - bn);   // where the last token would be had the reply replaced token for token
            int best = 0, bi = -1;
            for (int i = std::max(lmin - 1, bat - BACK); i <= std::min((int) a.size() - 2, bat + AHEAD); ++i) {
                int q = 0;
                while (q < LookupCtl::CAP && q <= i && q < n && a[i - q] == h(n - 1 - q)) ++q;
                if (q >= lmin && (q > best || (q == best && std::abs(i - w) < std::abs(bi - w)))) { best = q; bi = i; }
            }
            if (best && best >= len && a[bi + 1] >= 0) {
                ow = bown; at = bi + 1; len = LookupCtl::CAP;
                if (sub && !told) learn(a, h, n, at, best);
                told = true;
                ++n_near;
            }
        }
        if (len == 0) return 0;
        make(ow ? ic.tok : ia.tok, ow, h, n, at);
        c = std::min(ng, nmax);
        std::copy(gen, gen + c, out);
        return c > 0 ? len : 0;
    }
    // offer(), and where it has nothing the drafts of `pools` (NgramStack in ngram_pool.h, whose offer_stacked calls this one:
    // offer_pools(h, n, out, nmax, c) returns the length matched, 0: none). offer() runs every time, as it follows the copy
    // from cycle to cycle. No draft is a negative id
    template <class Pools, class H> int offer_stacked(Pools & pools, const LookupIndex & ic, const LookupIndex & ia, const H & h, int n, int32_t * out, int nmax, int & c) {
        nmax = std::max(0, nmax);
        const int l = offer(ic, ia, h, n, out, nmax, c);
        c = (int) (std::find_if(out, out + c, [](int32_t t) { return t < 0; }) - out);
        return l > 0 && c > 0 ? l : pools.offer_pools(h, n, out, nmax, c);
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
