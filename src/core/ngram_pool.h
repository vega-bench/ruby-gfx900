#pragma once
// Lookup drafts from what the engine has read and written before, in host RAM only (no VRAM, no kernel). LookupTrail
// (spec_ctl.h) copies from the reply's own context; these two tables also know the other turns, replies and slots:
// - NgramModPool: the token that last followed each run of N (12) tokens. One token a key, chained: each token found makes
//   the next key, so a draft is as long as the text it remembers (up to nmax).
// - NgramMapK4v: a shorter key (K = 8) with up to 4 continuations and their counts. It drafts only where one of them
//   clearly wins (seen twice or more, and at least twice as often as the others together).
// - NgramStack: one slot's front end: LookupTrail, then NgramModPool, then NgramMapK4v; the first with a draft has it.
// It only picks drafts: the verify and the accept rule are unchanged, so the replies are the same.
//
// Negative ids (image rows, the -1 between the stretches of lookup_strip) are in no key and are never stored, whatever
// G9_LOOKUP_IMG says: a run of tokens ends before one and a new one starts after it, so no draft can hold one.
//
// G9_NGRAM_STACK (1; 0: LookupTrail only, no table is allocated), G9_NGRAM_MOD_MB (16; 0: no such pool), G9_NGRAM_MOD_K
// (12; 8 .. 24), G9_NGRAM_MAP_MB (8; 0: no such table), G9_NGRAM_MAP_K (8; 6 .. 12). Read when the tables are made.
//
// In an engine: one std::shared_ptr<NgramPools> for all slots and one NgramStack a slot on it.
//   stack.begin_reply(prompt, alt.tok)                       a reply starts: `prompt` is all of the slot's tokens
//   stack.offer_stacked(ix, alt, h, n, out, nmax, c)         a cycle's drafts, in place of LookupTrail::offer
//   stack.observe_tokens(tokens, n)                          the tokens a pass committed
#include "spec_ctl.h"
#include "repo_index.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace g9 {

// the hash of the last n tokens pushed, a token in and one out at a time: a polynomial in an LCG's multiplier over the
// tokens' SplitMix64 values, mixed once more when it is read
struct NgramKey {
    static constexpr int NMAX = 24;
    static constexpr uint64_t A = 6364136223846793005ull;
    static uint64_t mix(uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    int n, have = 0, at = 0;      // at: the oldest token's place in w once there are n
    uint64_t sum = 0, An = 1;     // An: A^n, the weight of the token that leaves
    uint64_t w[NMAX] = {};

    explicit NgramKey(int n_) : n(std::max(1, std::min(n_, NMAX))) { for (int i = 0; i < n; ++i) An *= A; }
    void reset() { have = at = 0; sum = 0; }
    bool full() const { return have == n; }
    void push(int32_t t) {
        if (t < 0) { reset(); return; }   // an image's row or a stretch's end: no key spans it
        const uint64_t v = mix((uint64_t) t);
        sum = sum * A + v;
        if (have == n) sum -= w[at] * An; else ++have;
        w[at] = v;
        at = at + 1 == n ? 0 : at + 1;
    }
    uint64_t hash() const { return mix(sum); }
    // the key of the last n tokens of h(0 .. len - 1); not full() when there are fewer, or a negative one among them
    template <class H> static NgramKey tail(int n, const H & h, int len) {
        NgramKey k(n);
        for (int i = std::max(0, len - k.n); i < len; ++i) k.push(h(i));
        return k;
    }
};

// drafts from `key` on, a token at a time: next(hash) is the token after that key, negative: none. Ends there, at nmax, and
// where a key comes back (from then on the chain would only go round)
template <class Next> int ngram_chain(NgramKey key, int32_t * out, int nmax, const Next & next) {
    constexpr int LONGEST = 64;
    uint64_t been[LONGEST];
    int c = 0;
    if (!key.full()) return 0;
    for (nmax = std::min(nmax, LONGEST); c < nmax; ++c) {
        const uint64_t k = key.hash();
        if (std::find(been, been + c, k) != been + c) break;
        const int32_t t = next(k);
        if (t < 0) break;
        been[c] = k; out[c] = t;
        key.push(t);
    }
    return c;
}

// the largest power of two of entries that fits mb (0: none)
inline size_t ngram_entries(int mb, size_t entry_bytes) {
    const size_t most = ((size_t) std::max(0, std::min(mb, 1024)) << 20) / entry_bytes;
    size_t n = most ? 1 : 0;
    while (n && n * 2 <= most) n *= 2;
    return n;
}

// Direct mapped, the latest token wins. 8 bytes an entry: the upper half of the key's hash (so another key's entry is not
// taken for this one's) and the token + 1 (0: empty). Not locked: see NgramPools.
struct NgramModPool {
    int N;
    size_t cap;                    // entries, a power of two (0: off)
    std::vector<uint64_t> tab;     // made at the first token learned

    explicit NgramModPool(int mb = SpecCtl::envi("G9_NGRAM_MOD_MB", 16), int n = SpecCtl::envi("G9_NGRAM_MOD_K", 12))
        : N(std::max(8, std::min(n, 24))), cap(ngram_entries(mb, sizeof(uint64_t))) {}
    size_t bytes() const { return cap * sizeof(uint64_t); }
    NgramKey key() const { return NgramKey(N); }
    // t followed the tokens of k; k goes on to it
    void learn(NgramKey & k, int32_t t) {
        if (t >= 0 && k.full() && cap) {
            if (tab.empty()) tab.assign(cap, 0);
            const uint64_t x = k.hash();
            tab[x & (cap - 1)] = (x >> 32 << 32) | ((uint32_t) t + 1u);
        }
        k.push(t);
    }
    int32_t next(uint64_t x) const {   // -1: not known
        if (tab.empty()) return -1;
        const uint64_t e = tab[x & (cap - 1)];
        return (uint32_t) e != 0 && e >> 32 == x >> 32 ? (int32_t) ((uint32_t) e - 1u) : -1;
    }
    // the drafts after h(0 .. n - 1) in out, at most nmax: how many
    template <class H> int offer(const H & h, int n, int32_t * out, int nmax) const {
        if (tab.empty() || nmax <= 0) return 0;
        return ngram_chain(NgramKey::tail(N, h, n), out, nmax, [&](uint64_t x) { return next(x); });
    }
    void clear() { std::fill(tab.begin(), tab.end(), 0); }
};

// 4-way sets of 32-byte entries. A fifth continuation takes the rarest one's place and its count + 1 (space-saving), so the
// counts still sum to what was seen and a key with many continuations is not mistaken for a clear one. In a full set the
// entry with the fewest counts goes, counts being worth half for each table's worth of tokens since the key was last
// seen: what was common once does not stay for good. Not locked: see NgramPools.
struct NgramMapK4v {
    static constexpr int WAYS = 4, CAND = 4;
    struct Entry { uint32_t tag, seen; int32_t tok[CAND]; uint16_t cnt[CAND]; };   // cnt 0: no such candidate; all 0: empty
    static_assert(sizeof(Entry) == 32, "NgramMapK4v::Entry");
    int K;
    size_t cap;                    // entries, a power of two (0: off)
    std::vector<Entry> tab;        // made at the first token learned
    uint32_t now = 0;              // tokens learned
    long n_evict = 0;

    explicit NgramMapK4v(int mb = SpecCtl::envi("G9_NGRAM_MAP_MB", 8), int k = SpecCtl::envi("G9_NGRAM_MAP_K", 8))
        : K(std::max(6, std::min(k, 12))), cap(ngram_entries(mb, sizeof(Entry))) {}
    size_t bytes() const { return cap * sizeof(Entry); }
    NgramKey key() const { return NgramKey(K); }
    static uint32_t total(const Entry & e) { uint32_t s = 0; for (uint16_t c : e.cnt) s += c; return s; }

    // t followed the tokens of k; k goes on to it
    void learn(NgramKey & k, int32_t t) {
        if (t >= 0 && k.full() && cap) {
            if (tab.empty()) tab.assign(cap, Entry{});
            ++now;
            add(entry(k.hash()), t);
        }
        k.push(t);
    }
    const Entry * find(uint64_t x) const {
        if (tab.empty()) return nullptr;
        const Entry * s = &tab[set(x)];
        for (int i = 0; i < WAYS; ++i) if (s[i].tag == (uint32_t) (x >> 32) && total(s[i])) return s + i;
        return nullptr;
    }
    int32_t next(uint64_t x) const {   // the clear winner, -1: none
        const Entry * e = find(x);
        if (!e) return -1;
        const int b = (int) (std::max_element(e->cnt, e->cnt + CAND) - e->cnt);
        const uint32_t top = e->cnt[b], other = total(*e) - top;
        return top >= 2 && top >= 2 * other ? e->tok[b] : -1;
    }
    // the drafts after h(0 .. n - 1) in out, at most nmax: how many. Each of them won clearly
    template <class H> int offer(const H & h, int n, int32_t * out, int nmax) const {
        if (tab.empty() || nmax <= 0) return 0;
        return ngram_chain(NgramKey::tail(K, h, n), out, nmax, [&](uint64_t x) { return next(x); });
    }
    void clear() { std::fill(tab.begin(), tab.end(), Entry{}); now = 0; n_evict = 0; }

private:
    size_t set(uint64_t x) const { return (size_t) (x & (cap / WAYS - 1)) * WAYS; }
    Entry & entry(uint64_t x) {   // the key's entry, made if need be
        const uint32_t tag = (uint32_t) (x >> 32);
        Entry * s = &tab[set(x)], * out = s;
        uint64_t least = UINT64_MAX;
        for (int i = 0; i < WAYS; ++i) {
            const uint32_t n = total(s[i]), age = now - s[i].seen;
            if (n && s[i].tag == tag) return s[i];
            // an empty one first, then by the counts' worth, the oldest of equals
            const uint64_t v = n ? (uint64_t) (n >> std::min<size_t>(31, age / cap)) << 32 | (UINT32_MAX - age) : 0;
            if (v < least) { least = v; out = s + i; }
        }
        if (total(*out)) ++n_evict;
        *out = Entry{};
        out->tag = tag;
        return *out;
    }
    void add(Entry & e, int32_t t) {
        e.seen = now;
        int i = 0;
        while (i < CAND && !(e.cnt[i] && e.tok[i] == t)) ++i;
        if (i == CAND) i = (int) (std::min_element(e.cnt, e.cnt + CAND) - e.cnt);   // a free place, else the rarest
        e.tok[i] = t;
        if (e.cnt[i] == UINT16_MAX) for (uint16_t & c : e.cnt) c /= 2;
        ++e.cnt[i];
    }
};

// both tables of an engine, for all its slots. Every NgramStack call takes the lock once (a cycle's: well under a
// microsecond of work), so slots may be on different threads
struct NgramPools {
    std::mutex mu;
    NgramModPool mod;
    NgramMapK4v map;
};

// One slot's lookup drafts. Not for two threads at once itself; the pools it shares are
struct NgramStack {
    enum Source { NONE, TRAIL, MOD, MAP, REPO };
    bool on = SpecCtl::envi("G9_NGRAM_STACK", 1) != 0;
    LookupTrail trail;                     // this reply's copy
    Source src = NONE;                     // where the last offer's drafts are from
    long n_offer[5] = {};                  // offers by source

    explicit NgramStack(std::shared_ptr<NgramPools> p = nullptr) { share(std::move(p)); }
    // the engine's pools (none: its own)
    void share(std::shared_ptr<NgramPools> p) {
        if (!on) return;
        pools_ = p ? std::move(p) : std::make_shared<NgramPools>();
        text_.reset(*pools_); alt_.reset(*pools_);
    }
    const NgramPools * pools() const { return pools_.get(); }
    // optional shared whole-repo / cross-session index queried after local pools miss (non-owning; null: off)
    void set_repo_index(const RepoNgramIndex * r) { repo_ = r; }
    const RepoNgramIndex * repo_index() const { return repo_; }

    // a reply starts: the slot's tokens so far, and the prompt's lines without their numbers (Job::alt.tok, lookup_strip)
    void begin_reply(const std::vector<int32_t> & prompt, const std::vector<int32_t> & alt = {}) {
        trail = LookupTrail();
        observe_history(prompt);
        observe_shadow(alt);
    }
    // the next n tokens of the slot's text, as they are committed
    void observe_tokens(const int32_t * t, int n) {
        if (!on || n <= 0) return;
        std::lock_guard<std::mutex> lk(pools_->mu);
        for (int i = 0; i < n; ++i) text_.push(*pools_, t[i], true);
    }
    void observe_tokens(const std::vector<int32_t> & t) { observe_tokens(t.data(), (int) t.size()); }
    // all of the slot's text: only what follows the part it shares with the text known is learned, so a chat's next turn
    // does not count its earlier ones again (one passage seen once must not look like one seen twice to NgramMapK4v)
    void observe_history(const std::vector<int32_t> & all) { sync(text_, all, true); }
    // the stripped lines, -1 between stretches. For NgramModPool only: their text is in the prompt as well, and counting
    // it a second time would let NgramMapK4v draft what was seen once
    void observe_shadow(const std::vector<int32_t> & alt) { sync(alt_, alt, false); }

    // The drafts after h(0 .. n - 1) (its last token is the pending one) in out (c: how many, at most nmax). Returns the
    // length of the match they stand on, 0: none: the trail's, else the key's length of the table (NgramModPool: N,
    // NgramMapK4v: K). ic: h(0 .. n - 2); ia: the stripped lines
    template <class H> int offer_stacked(const LookupIndex & ic, const LookupIndex & ia, const H & h, int n, int32_t * out, int nmax, int & c) {
        src = NONE;
        const int len = trail.offer_stacked(*this, ic, ia, h, n, out, nmax, c);
        if (len > 0 && src == NONE) { src = TRAIL; ++n_offer[TRAIL]; }
        return len;
    }
    // the tables alone (LookupTrail::offer_stacked's fallback; for an engine with a long lookup of its own)
    template <class H> int offer_pools(const H & h, int n, int32_t * out, int nmax, int & c) {
        c = 0; src = NONE;
        if (on) {
            std::lock_guard<std::mutex> lk(pools_->mu);
            int len = pools_->mod.N;
            if ((c = pools_->mod.offer(h, n, out, nmax)) > 0) src = MOD;
            else if ((c = pools_->map.offer(h, n, out, nmax)) > 0) { src = MAP; len = pools_->map.K; }
            if (c > 0) {
                ++n_offer[src];
                return len;
            }
        }
        if (repo_ && nmax > 0) {
            const int rlen = repo_->offer(h, n, out, nmax, c);
            if (rlen > 0 && c > 0) {
                src = REPO;
                ++n_offer[REPO];
                return rlen;
            }
        }
        return 0;
    }

private:
    struct Feed {   // a text learned so far and the keys at its end
        std::vector<int32_t> tok;
        NgramKey mod{1}, map{1};
        void reset(const NgramPools & p) { tok.clear(); mod = p.mod.key(); map = p.map.key(); }
        void push(NgramPools & p, int32_t t, bool count) {
            tok.push_back(t);
            p.mod.learn(mod, t);
            if (count) p.map.learn(map, t);
        }
        void cut(size_t n) {   // keep the first n
            if (n >= tok.size()) return;
            tok.resize(n);
            const auto at = [&](int i) { return tok[i]; };
            mod = NgramKey::tail(mod.n, at, (int) n);
            map = NgramKey::tail(map.n, at, (int) n);
        }
    };
    std::shared_ptr<NgramPools> pools_;
    const RepoNgramIndex * repo_ = nullptr;
    Feed text_, alt_;

    void sync(Feed & f, const std::vector<int32_t> & all, bool count) {
        if (!on) return;
        const size_t m = std::min(f.tok.size(), all.size());
        const size_t n = (size_t) (std::mismatch(all.begin(), all.begin() + (std::ptrdiff_t) m, f.tok.begin()).first - all.begin());
        std::lock_guard<std::mutex> lk(pools_->mu);
        f.cut(n);
        for (size_t i = n; i < all.size(); ++i) f.push(*pools_, all[i], count);
    }
};

} // namespace g9
