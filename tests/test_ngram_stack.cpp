// The stacked lookup drafts (src/core/ngram_pool.h, LookupTrail::offer_stacked) and the verify widths under load
// (DflCtl / GlDflCtl::pick_for_load). Host only, no HIP: g++ -std=c++17 -O2 -Wall -Wextra -Isrc/core tests/test_ngram_stack.cpp
#include "spec_ctl.h"
#include "ngram_pool.h"
#include "dfl_ctl.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace g9;
using Toks = std::vector<int32_t>;

static int checks = 0, fails = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++fails; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

static Toks seq(int from, int n) { Toks v; for (int i = 0; i < n; ++i) v.push_back(from + i); return v; }
static Toks cat(std::initializer_list<Toks> l) { Toks v; for (auto & x : l) v.insert(v.end(), x.begin(), x.end()); return v; }
template <class P> static void teach(P & p, const Toks & t) { auto k = p.key(); for (int32_t x : t) p.learn(k, x); }
template <class P> static Toks ask(const P & p, const Toks & h, int nmax) {
    Toks out((size_t) nmax + 1, -777);
    const int c = p.offer([&](int i) { return h[i]; }, (int) h.size(), out.data(), nmax);
    CHECK(c >= 0 && c <= nmax && out[nmax] == -777);
    out.resize(c);
    return out;
}
// a slot's cycle: the history h, its last token pending
static Toks offer(NgramStack & s, const Toks & h, int nmax, int * len = nullptr, const Toks & alt = {}) {
    LookupIndex ic, ia;
    for (size_t i = 0; i + 1 < h.size(); ++i) ic.push(h[i]);
    for (int32_t t : alt) ia.push(t);
    Toks out((size_t) nmax + 1, -777);
    int c = -1;
    const int l = s.offer_stacked(ic, ia, [&](int i) { return h[i]; }, (int) h.size(), out.data(), nmax, c);
    CHECK(c >= 0 && c <= nmax && (l > 0) == (c > 0) && out[nmax] == -777);
    if (len) *len = l;
    out.resize(c);
    return out;
}

static void test_key() {
    std::mt19937 g(1);
    Toks t;
    for (int i = 0; i < 400; ++i) t.push_back((int32_t) (g() % 50));
    t[150] = -1; t[151] = -5000; t[300] = INT32_MAX; t[301] = 0;
    for (int n : {1, 6, 8, 12, 24}) {
        NgramKey k(n);
        for (int i = 0; i < (int) t.size(); ++i) {   // rolled = made afresh, at every place
            k.push(t[i]);
            const NgramKey f = NgramKey::tail(n, [&](int j) { return t[j]; }, i + 1);
            CHECK(k.full() == f.full());
            if (k.full()) CHECK(k.hash() == f.hash());
            if (i >= 150 && i < 151 + n) CHECK(!k.full());   // no key over a negative id
        }
    }
    NgramKey a(8), b(8);   // the order counts
    for (int32_t x : {1, 2, 3, 4, 5, 6, 7, 8}) a.push(x);
    for (int32_t x : {2, 1, 3, 4, 5, 6, 7, 8}) b.push(x);
    CHECK(a.hash() != b.hash());
}

static void test_mod() {
    {   // sizes and options
        NgramModPool d;
        CHECK(d.N == 12 && d.bytes() == (size_t) 16 << 20 && d.tab.empty());
        CHECK(NgramModPool(5).cap == (size_t) 1 << 19);   // 4 of the 5 MB
        CHECK(NgramModPool(1, 3).N == 8 && NgramModPool(1, 99).N == 24);
        setenv("G9_NGRAM_MOD_MB", "2", 1); setenv("G9_NGRAM_MOD_K", "9", 1);
        NgramModPool e;
        CHECK(e.N == 9 && e.bytes() == (size_t) 2 << 20);
        unsetenv("G9_NGRAM_MOD_MB"); unsetenv("G9_NGRAM_MOD_K");
        NgramModPool off(0);
        teach(off, seq(1, 50));
        CHECK(off.tab.empty() && ask(off, seq(1, 20), 8).empty());
    }
    NgramModPool p(1);
    CHECK(ask(p, seq(100, 12), 8).empty());   // nothing known
    teach(p, seq(100, 40));                   // a turn: 100 .. 139
    CHECK(ask(p, cat({{7, 8, 9}, seq(110, 12)}), 5) == seq(122, 5));    // another turn, another context before it
    CHECK(ask(p, seq(100, 12), 28) == seq(112, 28));                    // chained to the end of what it knows
    CHECK(ask(p, seq(100, 12), 60) == seq(112, 28));
    CHECK(ask(p, seq(100, 11), 8).empty());                             // shorter than the key
    CHECK(ask(p, cat({seq(100, 5), {1}, seq(106, 6)}), 8).empty());     // one token of the key differs
    CHECK(ask(p, seq(100, 12), 0).empty());
    teach(p, cat({seq(108, 12), {500, 501}}));                          // the latest continuation wins
    CHECK(ask(p, seq(108, 12), 2) == (Toks{500, 501}));
    {   // token 0 and the largest id are tokens like others
        NgramModPool q(1);
        teach(q, cat({seq(1, 12), {0, INT32_MAX, 5}}));
        CHECK(ask(q, seq(1, 12), 8) == (Toks{0, INT32_MAX, 5}));
    }
    {   // cycles: each key once, then the chain ends
        NgramModPool q(1);
        teach(q, Toks(50, 42));
        CHECK(ask(q, Toks(12, 42), 32) == Toks(1, 42));
        Toks r;
        for (int i = 0; i < 60; ++i) r.push_back(1 + i % 3);
        teach(q, r);
        CHECK(ask(q, Toks(r.begin(), r.begin() + 12), 32) == (Toks{1, 2, 3}));
    }
    {   // image rows: never stored, never in a key, nothing learned across them
        NgramModPool q(1);
        const Toks t = cat({seq(1, 15), {-1001, -2001}, seq(16, 15)});
        teach(q, t);
        CHECK(ask(q, seq(1, 12), 8) == seq(13, 3));                     // ends before the image
        CHECK(ask(q, seq(4, 12), 8).empty());
        CHECK(ask(q, seq(16, 12), 8) == seq(28, 3));                    // goes on after it
        CHECK(ask(q, Toks(t.begin(), t.begin() + 17), 8).empty());      // the image is the end of the context
        CHECK(ask(q, Toks(t.begin(), t.begin() + 24), 8).empty());      // ... is within the key
        long used = 0;
        for (uint64_t e : q.tab) used += e != 0;
        CHECK(used == 3 + 3);
    }
    {   // far more keys than entries: bounded, and what is given is what followed (the hash's upper half tells keys apart)
        NgramModPool q(1);
        std::mt19937 g(3);
        Toks t;
        for (int i = 0; i < 400000; ++i) t.push_back((int32_t) (g() % 100000));
        teach(q, t);
        CHECK(q.tab.size() == q.cap && q.bytes() == (size_t) 1 << 20);
        int hit = 0, wrong = 0;
        for (int i = 0; i + 13 < (int) t.size(); i += 37) {
            const Toks d = ask(q, Toks(t.begin() + i, t.begin() + i + 12), 1);
            if (!d.empty()) { ++hit; wrong += d[0] != t[i + 12]; }
        }
        CHECK(hit > 1000 && wrong == 0);
    }
}

static void test_map() {
    {
        NgramMapK4v d;
        CHECK(d.K == 8 && d.bytes() == (size_t) 8 << 20 && d.tab.empty());
        CHECK(NgramMapK4v(1, 2).K == 6 && NgramMapK4v(1, 50).K == 12);
        setenv("G9_NGRAM_MAP_MB", "4", 1); setenv("G9_NGRAM_MAP_K", "7", 1);
        NgramMapK4v e;
        CHECK(e.K == 7 && e.bytes() == (size_t) 4 << 20);
        unsetenv("G9_NGRAM_MAP_MB"); unsetenv("G9_NGRAM_MAP_K");
        NgramMapK4v off(0);
        teach(off, seq(1, 50));
        CHECK(off.tab.empty() && ask(off, seq(1, 20), 8).empty());
    }
    const Toks key = seq(10, 8);
    // the drafts after `key` when it was followed by these tokens, in this order
    auto after = [&](const Toks & next) {
        NgramMapK4v m(1);
        for (int32_t t : next) teach(m, cat({key, {t}}));
        return ask(m, key, 1);
    };
    CHECK(after({1}).empty());                              // once is not enough
    CHECK(after({1, 1}) == Toks{1});
    CHECK(after({1, 2}).empty());
    CHECK(after({1, 2, 1, 2, 1, 2}).empty());               // 50 / 50
    CHECK(after({1, 1, 2}) == Toks{1});                     // 2 : 1
    CHECK(after({2, 1, 1}) == Toks{1});                     // ... in any order
    CHECK(after({1, 1, 1, 2, 2}).empty());                  // 3 : 2
    CHECK(after({1, 1, 1, 1, 2, 2}) == Toks{1});            // 4 : 2
    CHECK(after({1, 1, 1, 1, 2, 2, 3}).empty());            // 4 : 2 + 1, against the others together
    CHECK(after({1, 1, 1, 1, 1, 2, 3, 4}).empty());         // 5 : 3
    CHECK(after({1, 1, 1, 1, 1, 1, 2, 3, 4}) == Toks{1});   // 6 : 3
    {   // four candidates kept, and the total stays right when there are more
        NgramMapK4v m(1);
        for (int32_t t : {1, 2, 3, 4}) for (int k = 0; k < t; ++k) teach(m, cat({key, {t}}));
        NgramKey k = m.key();
        for (int32_t t : key) k.push(t);
        const NgramMapK4v::Entry * e = m.find(k.hash());
        CHECK(e != nullptr);
        if (e) for (int i = 0; i < 4; ++i) CHECK(e->tok[i] == i + 1 && e->cnt[i] == i + 1);
        teach(m, cat({key, {5}}));
        e = m.find(k.hash());
        CHECK(e && NgramMapK4v::total(*e) == 11 && e->tok[0] == 5 && e->cnt[0] == 2);
        // 8 of one among 20 others: a table that forgot the others would take it for a clear winner
        Toks v(8, 1);
        for (int i = 0; i < 20; ++i) v.push_back(100 + i);
        CHECK(after(v).empty());
    }
    {   // counts at their limit are halved, not wrapped
        NgramMapK4v m(1);
        for (int i = 0; i < 70000; ++i) teach(m, cat({key, {i % 10 == 9 ? 2 : 1}}));
        CHECK(ask(m, key, 1) == Toks{1});
    }
    {   // a chain goes on while every step wins clearly
        NgramMapK4v m(1);
        teach(m, seq(1, 20)); teach(m, seq(1, 20));
        CHECK(ask(m, seq(1, 8), 32) == seq(9, 12));
        CHECK(ask(m, seq(1, 8), 5) == seq(9, 5));
        teach(m, cat({seq(1, 13), {99}})); teach(m, cat({seq(1, 13), {99}}));   // 14 or 99, 2 : 2
        CHECK(ask(m, seq(1, 8), 32) == seq(9, 5));
        CHECK(ask(m, seq(7, 8), 32) == seq(15, 6));
        NgramMapK4v q(1);
        teach(q, Toks(50, 42));
        CHECK(ask(q, Toks(8, 42), 32) == Toks(1, 42));     // a cycle
    }
    {   // image rows
        NgramMapK4v m(1);
        for (int i = 0; i < 3; ++i) teach(m, cat({seq(1, 10), {-7, -8}, seq(20, 10)}));
        CHECK(ask(m, seq(1, 8), 8) == seq(9, 2));
        CHECK(ask(m, cat({seq(1, 10), {-7}}), 8).empty());
        for (const auto & e : m.tab) for (int32_t t : e.tok) CHECK(t >= 0);
    }
    {   // bounded: a key in use outlives a flood of others, one that is not gives its place up in the end
        NgramMapK4v m(1);
        const Toks hot = seq(1000001, 9), old = seq(2000001, 9);
        for (int i = 0; i < 200; ++i) teach(m, old);
        std::mt19937 g(5);
        NgramKey k = m.key();
        size_t cap = m.cap;
        for (int i = 0; i < 1500000; ++i) {
            m.learn(k, (int32_t) (g() % 1000000));
            if (i % 5000 == 0) teach(m, hot);
        }
        CHECK(m.tab.size() == cap && m.bytes() == (size_t) 1 << 20 && m.n_evict > 1000000);
        CHECK(ask(m, Toks(hot.begin(), hot.end() - 1), 1) == Toks{hot.back()});
        CHECK(ask(m, Toks(old.begin(), old.end() - 1), 1).empty());
        m.clear();
        CHECK(ask(m, Toks(hot.begin(), hot.end() - 1), 1).empty());
    }
}

static void test_stack() {
    const Toks A = seq(1000, 40), sep = {1, 2, 3};
    {   // another turn's text, then this reply's own
        NgramStack s;
        CHECK(s.on && s.pools());
        s.begin_reply(A);
        int len = 0;
        const Toks h = cat({{5, 6, 7}, seq(1010, 12)});    // another conversation repeats a piece of A
        s.begin_reply({5, 6, 7});
        CHECK(offer(s, h, 6, &len) == seq(1022, 6) && s.src == NgramStack::MOD && len == 12);
        // the same end of the text also in the context, with another continuation: the trail goes first
        const Toks h2 = cat({seq(1010, 12), {77, 78, 79}, sep, seq(1010, 12)});
        CHECK(offer(s, h2, 3, &len) == (Toks{77, 78, 79}) && s.src == NgramStack::TRAIL && len == 12);
        CHECK(offer(s, cat({{5, 6, 7}, seq(3000, 12)}), 6, &len).empty() && s.src == NgramStack::NONE && len == 0);
        CHECK(offer(s, h, 0).empty());
        CHECK(s.n_offer[NgramStack::MOD] == 1 && s.n_offer[NgramStack::TRAIL] == 1 && s.n_offer[NgramStack::MAP] == 0);
    }
    {   // the mod pool before the map, the map where the pool's longer key has no match
        NgramStack s;
        const Toks K = seq(10, 8);
        for (int i = 0; i < 3; ++i) s.begin_reply(cat({seq(100 * (i + 1), 6), K, {50, 51, 52}}));
        int len = 0;
        s.begin_reply({900});
        CHECK(offer(s, cat({seq(700, 6), K}), 3, &len) == (Toks{50, 51, 52}) && s.src == NgramStack::MAP && len == 8);
        s.begin_reply(cat({seq(700, 6), K, {60, 61}}));    // now the longer key is known: 60, where the map still says 50
        s.begin_reply({900});
        CHECK(offer(s, cat({seq(700, 6), K}), 2, &len) == (Toks{60, 61}) && s.src == NgramStack::MOD && len == 12);
        CHECK(offer(s, cat({seq(800, 6), K}), 3) == (Toks{50, 51, 52}) && s.src == NgramStack::MAP);
    }
    {   // a chat's turns: the text it shares with the last one is not counted again, nor are the stripped lines
        NgramStack s;
        Toks chat = seq(1, 30);
        for (int turn = 0; turn < 5; ++turn) {
            s.begin_reply(chat, seq(1, 30));
            const Toks r = seq(10000 * (turn + 1), 10);
            s.observe_tokens(r);
            chat.insert(chat.end(), r.begin(), r.end());
        }
        CHECK(ask(s.pools()->map, seq(5, 8), 4).empty());
        CHECK(ask(s.pools()->mod, seq(5, 12), 4) == seq(17, 4));
        CHECK(ask(s.pools()->mod, cat({seq(26, 5), seq(10000, 7)}), 4) == (Toks{10007, 10008, 10009, 20000}));   // from one turn into the next
        CHECK(ask(s.pools()->mod, cat({seq(10003, 7), seq(20000, 5)}), 3) == seq(20005, 3));
        // an edited turn: the part kept is known, the key goes on from there
        s.begin_reply(cat({seq(1, 20), {501, 502}}));
        CHECK(ask(s.pools()->mod, seq(9, 12), 4) == (Toks{501, 502}));
    }
    {   // the stripped lines: across their line ends, not across a stretch's end
        NgramStack s;
        Toks num;
        for (int i = 0; i < 6; ++i) num = cat({num, {9000 + i}, seq(100 + 4 * i, 4)});   // numbered lines of 4 tokens
        const Toks alt = cat({seq(100, 24), {-1}, seq(300, 14)});
        s.begin_reply(num, alt);
        int len = 0;
        CHECK(offer(s, cat({num, seq(100, 14)}), 5, &len, alt) == seq(114, 5) && s.src == NgramStack::TRAIL);   // now: the trail
        s.begin_reply({4});                                                                                   // later: the pool
        CHECK(offer(s, cat({{4}, seq(100, 14)}), 32, &len) == seq(114, 10) && s.src == NgramStack::MOD);
        CHECK(offer(s, cat({{4}, seq(300, 12)}), 32) == seq(312, 2));
    }
    {   // image rows through the whole stack
        NgramStack s;
        const Toks t = cat({seq(1, 14), {-1001, -2001, -3001}, seq(20, 14)});
        for (int i = 0; i < 3; ++i) { s.begin_reply({900}); s.begin_reply(t); }
        const Toks h = cat({t, sep, seq(1, 12)});
        CHECK(offer(s, h, 8) == seq(13, 2) && s.src == NgramStack::TRAIL);
        for (size_t n = 1; n <= t.size(); ++n) for (int32_t x : offer(s, Toks(t.begin(), t.begin() + n), 8)) CHECK(x >= 0);
        s.begin_reply({900});
        CHECK(offer(s, seq(1, 12), 8) == seq(13, 2) && s.src == NgramStack::MOD);
        // a rule of the trail with a negative id in it does not get out either
        const Toks c = cat({seq(1, 20), sep, seq(1, 12)});
        s.begin_reply({900});
        s.trail.rules.push_back({-1, {14}, {-9}});
        CHECK(offer(s, c, 8) == Toks{13});
    }
    {   // slots on one engine's pools, on their own threads
        auto pools = std::make_shared<NgramPools>();
        std::vector<std::thread> th;
        int bad[4] = {};
        for (int k = 0; k < 4; ++k) th.emplace_back([&, k] {
            NgramStack s(pools);
            const Toks mine = seq(100000 * (k + 1), 2000);
            for (size_t i = 0; i < mine.size(); i += 10) {
                s.observe_tokens(&mine[i], 10);
                if (i < 20) continue;
                int32_t out[8]; int c = 0;
                s.offer_pools([&](int j) { return mine[i - 12 + j]; }, 12, out, 8, c);
                bad[k] += c != 8 || out[0] != mine[i] || out[7] != mine[i + 7];
            }
        });
        for (auto & t : th) t.join();
        CHECK(!bad[0] && !bad[1] && !bad[2] && !bad[3]);
        NgramStack other(pools);
        CHECK(offer(other, seq(200100, 12), 4) == seq(200112, 4) && other.src == NgramStack::MOD);
    }
    {   // G9_NGRAM_STACK=0: LookupTrail's own offers, cycle by cycle, and no table
        setenv("G9_NGRAM_STACK", "0", 1);
        NgramStack s;
        unsetenv("G9_NGRAM_STACK");
        CHECK(!s.on && !s.pools());
        s.begin_reply(A, A);
        s.observe_tokens(A);
        CHECK(offer(s, cat({{5, 6, 7}, seq(1010, 12)}), 6).empty() && s.src == NgramStack::NONE);
        // a reply that copies its prompt with a rename; the stack that is on gives the trail's offers wherever it has one
        NgramStack st;
        LookupTrail t;
        Toks h = cat({seq(1, 60), sep});
        s.begin_reply(h); st.begin_reply(h);
        int offers = 0;
        LookupIndex ic, ia;
        for (int i = 1; i <= 60; ++i) {
            for (size_t k = ic.tok.size(); k < h.size(); ++k) ic.push(h[k]);
            h.push_back(i % 20 == 0 ? 777 : i);
            const auto H = [&](int j) { return h[j]; };
            int32_t o[3][8]; int c[3], l[3];
            l[0] = t.offer(ic, ia, H, (int) h.size(), o[0], 7, c[0]);
            l[1] = s.offer_stacked(ic, ia, H, (int) h.size(), o[1], 7, c[1]);
            l[2] = st.offer_stacked(ic, ia, H, (int) h.size(), o[2], 7, c[2]);
            CHECK(l[1] == l[0] && c[1] == c[0] && std::equal(o[0], o[0] + c[0], o[1]));
            if (l[0]) CHECK(l[2] == l[0] && c[2] == c[0] && std::equal(o[0], o[0] + c[0], o[2]) && st.src == NgramStack::TRAIL);
            offers += l[0] > 0;
            st.observe_tokens(&h.back(), 1);
        }
        CHECK(offers > 40);
    }
}

// the widths at 1, 2, 4 and 8 slots
template <class C> static std::vector<int> widths(C & c, const std::vector<float> & conf, int n) {
    std::vector<int> w;
    for (int s : {1, 2, 4, 8}) w.push_back(c.pick_for_load(conf.data(), n, s));
    return w;
}
static bool falling(const std::vector<int> & w) { for (size_t i = 1; i < w.size(); ++i) if (w[i] > w[i - 1]) return false; return true; }
static void show(const char * name, const std::vector<int> & w) { printf("  %-28s %2d %2d %2d %2d\n", name, w[0], w[1], w[2], w[3]); }

static void test_load() {
    std::mt19937 g(7);
    std::uniform_real_distribution<float> u(0, 1);
    auto block = [&](int n) {   // drafts of any confidence, some blocks good, some bad
        std::vector<float> c(n);
        const float lo = u(g), hi = lo + (1 - lo) * u(g);
        for (float & x : c) x = lo + (hi - lo) * u(g);
        return c;
    };
    printf("drafts to verify at 1 / 2 / 4 / 8 slots\n");
    {
        DflCtl a, b;
        for (int i = 0; i < 20000; ++i) {
            const auto c = block(DflCtl::P);
            const int w = a.pick(c.data());
            CHECK(b.pick_for_load(c.data(), DflCtl::P, 1) == w && std::memcmp(&a.rate, &b.rate, sizeof(float)) == 0);
            CHECK(b.pick_for_load(c.data(), 99, 0) == w);
            const int n = 1 + (int) (g() % DflCtl::P);
            const auto l = widths(b, c, n);
            CHECK(falling(l) && l[0] <= n && l[3] >= 1);
            // times and a confidence scale as they are learned
            a.time(w + 1, 2 + 2 * u(g), a.tv[w + 1] * (0.6f + u(g))); a.seen(c.data(), w, (int) (g() % (w + 1)));
            b = a;
        }
        DflCtl d;
        const auto low = widths(d, std::vector<float>(7, 0.5f), 7), mid = widths(d, std::vector<float>(7, 0.85f), 7), high = widths(d, std::vector<float>(7, 0.97f), 7);
        show("DflCtl, confidence 0.5", low); show("DflCtl, 0.85", mid); show("DflCtl, 0.97", high);
        CHECK(falling(low) && falling(mid) && falling(high));
        CHECK(low[3] == 1 && low[0] > 1 && mid[3] < mid[0]);
        CHECK(high[0] == 7 && high[3] >= 2);
        CHECK(mid == (std::vector<int>{5, 3, 1, 1}) && high == (std::vector<int>{7, 4, 4, 4}));   // at the seeded times
        for (int i = 0; i < 4; ++i) CHECK(low[i] <= mid[i] && mid[i] <= high[i]);
        const std::vector<float> head = {0.99f, 0.98f, 0.97f, 0.2f, 0.2f, 0.2f, 0.2f};   // a good start, a doubtful tail
        const auto h = widths(d, head, 7);
        show("DflCtl, 3 good then 0.2", h);
        CHECK(h[1] == 3 && h[2] == 3 && h[3] >= 2 && h[3] <= 3);
        CHECK(d.pick_for_load(head.data(), 0, 4) == 0 && d.pick_for_load(head.data(), -3, 4) == 0);
        CHECK(d.pick_for_load(head.data(), 2, 1) == 2);
        d.fixed = 5;   // G9_DFLASH_W
        CHECK(d.pick_for_load(head.data(), 7, 8) == 5 && d.pick_for_load(head.data(), 3, 8) == 3);
    }
    {
        GlDflCtl a, b;
        for (int i = 0; i < 20000; ++i) {
            const auto c = block(GlDflCtl::P);
            const int n = (int) (g() % (GlDflCtl::P + 1));
            const int w = a.pick(c.data(), n);
            CHECK(b.pick_for_load(c.data(), n, 1) == w && std::memcmp(&a.rate, &b.rate, sizeof(float)) == 0);
            const auto l = widths(b, c, n);
            CHECK(falling(l) && l[0] == w && (n == 0) == (l[3] == 0));
            for (int x : l) CHECK(x <= 1 || x == n || GlDflCtl::index(x) >= 0);   // the counts a pass is made for
            a.observe(6 + 4 * u(g), w ? 30 + 30 * u(g) : 0, w, w ? (int) (g() % (w + 1)) : 0, c.data());
            b = a;
        }
        GlDflCtl d;
        const auto low = widths(d, std::vector<float>(15, 0.4f), 15), mid = widths(d, std::vector<float>(15, 0.9f), 15), high = widths(d, std::vector<float>(15, 0.99f), 15);
        show("GlDflCtl, confidence 0.4", low); show("GlDflCtl, 0.9", mid); show("GlDflCtl, 0.99", high);
        CHECK(falling(low) && falling(mid) && falling(high));
        CHECK(low[3] == 1 && low[0] >= 3 && mid[3] < mid[0] && mid[3] >= 3 && high[0] == 15 && high[3] >= 5);
        CHECK(low == (std::vector<int>{5, 3, 1, 1}) && mid == (std::vector<int>{11, 7, 5, 5}));   // at the seeded times
        for (int i = 0; i < 4; ++i) CHECK(low[i] <= mid[i] && mid[i] <= high[i]);
        std::vector<float> head(15, 0.2f);
        head[0] = 0.99f; head[1] = 0.98f; head[2] = 0.97f;
        const auto h = widths(d, head, 15);
        show("GlDflCtl, 3 good then 0.2", h);
        CHECK(h[1] == 3 && h[2] == 3 && h[3] == 3);
        d.on = false;   // G9_GL_DFL_ADAPT=0
        CHECK(d.pick_for_load(head.data(), 15, 8) == 15);
    }
    {   // G9_DFL_LOAD_SCALE=0: as with one slot
        setenv("G9_DFL_LOAD_SCALE", "0", 1);
        DflCtl a; GlDflCtl b;
        unsetenv("G9_DFL_LOAD_SCALE");
        CHECK(!a.load && !b.load && DflCtl().load && GlDflCtl().load);
        for (int i = 0; i < 1000; ++i) {
            const auto c = block(GlDflCtl::P);
            const int wa = a.pick(c.data()), wb = b.pick(c.data(), 15);
            CHECK(widths(a, c, 7) == std::vector<int>(4, wa) && widths(b, c, 15) == std::vector<int>(4, wb));
        }
    }
}

int main() {
    for (const char * v : {"G9_NGRAM_STACK", "G9_NGRAM_MOD_MB", "G9_NGRAM_MOD_K", "G9_NGRAM_MAP_MB", "G9_NGRAM_MAP_K", "G9_DFL_LOAD_SCALE",
                           "G9_DFLASH_W", "G9_GL_DFL_ADAPT", "G9_LOOKUP_ANCHOR", "G9_LOOKUP_SUBST", "G9_LOOKUP_TIE"}) unsetenv(v);
    test_key(); test_mod(); test_map(); test_stack(); test_load();
    printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails ? 1 : 0;
}
