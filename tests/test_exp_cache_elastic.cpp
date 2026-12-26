// The MoE expert cache: settings, frequency profiles, HBM2 slots a layer, elastic chunks (src/core/exp_cache_plan.h), and on a
// card the ExpCache itself (src/core/exp_cache.hip).
//
//   test_exp_cache_elastic            no model file: it writes a small random GGUF for the card part
//
// CPU only, without ROCm:  g++ -std=c++17 -Wall -Wextra -Isrc/core tests/test_exp_cache_elastic.cpp -o test_exp_cache_elastic
// The CMake target defines G9_EXP_CACHE_GPU_TEST and links g9core: the same checks, then the card part (SKIP without a
// card). Its row splits are 2 to 8 caches, spread over the cards there are, so one is enough. It needs about 1 GiB of VRAM and as
// much pinned memory, and for a moment it fills a card's VRAM (the test of a card without room).
#include "exp_cache_plan.h"
#include <map>
#include <random>
#ifdef G9_EXP_CACHE_GPU_TEST
#include "exp_cache.h"
#include "ggml.h"
#include "gguf.h"
#include "repack.h"
#include <memory>
#include <stdexcept>
#endif

using namespace g9;

static int g_fail = 0;
static void check(bool ok, const std::string & what) {
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    fflush(stdout);
    g_fail += !ok;
}

static ExpCacheCfg cfg_of(const std::map<std::string, std::string> & env) {
    return exp_cache_cfg_from([&](const char * n) -> const char * {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    });
}

static void test_cfg() {
    printf("settings\n");
    const ExpCacheCfg d = cfg_of({});
    check(!d.enabled() && !d.elastic && d.profile.empty() && d.profile_save && d.profile_weight && d.stats == 0 && d.promote_every == 16 &&
          d.max_swaps == 16, "defaults: no cache, not elastic, no profile");
    check(cfg_of({{"G9_EXP_CACHE", "auto"}}).auto_fit && cfg_of({{"G9_EXP_CACHE", "1"}}).auto_fit, "G9_EXP_CACHE=auto and =1 fill the card");
    const std::map<std::string, std::string> all = {{"G9_EXP_CACHE_PCT", "50"}, {"G9_EXP_CACHE_GB", "4"}, {"G9_EXP_ELASTIC", "1"},
                                                    {"G9_EXP_ELASTIC_GB", "2"}, {"G9_EXP_PROFILE", "/x"}, {"G9_EXP_STATS", "2"}};
    const ExpCacheCfg on = cfg_of(all);
    check(on.enabled() && on.pct == 50.0 && on.hbm_gb == 4.0 && on.elastic && on.elastic_gb == 2.0 && on.profile == "/x" && on.stats == 2,
          "every variable is read");
    for (const char * v : {"0", "off", "OFF", "00"}) {
        auto e = all;
        e["G9_EXP_CACHE"] = v;
        const ExpCacheCfg c = cfg_of(e);
        check(!c.enabled() && !c.elastic && c.elastic_gb < 0.0 && c.profile.empty(), std::string("G9_EXP_CACHE=") + v + " wins over all of them");
    }
    { auto e = all; e["G9_EXP_CACHE"] = ""; check(cfg_of(e).enabled(), "an empty G9_EXP_CACHE is not an off"); }
    check(cfg_of({{"G9_EXP_ELASTIC_GB", "3"}}).elastic, "G9_EXP_ELASTIC_GB alone turns elastic on");
    const ExpCacheCfg off = cfg_of({{"G9_EXP_ELASTIC", "0"}, {"G9_EXP_ELASTIC_GB", "3"}});
    check(!off.elastic && off.elastic_gb < 0.0, "G9_EXP_ELASTIC=0 wins over G9_EXP_ELASTIC_GB");
    const ExpCacheCfg n = cfg_of({{"G9_EXP_PROFILE_SAVE", "0"}, {"G9_EXP_PROFILE_WEIGHT", "0"}, {"G9_EXP_MAX_SWAPS", "999"}, {"G9_EXP_CACHE_PCT", "150"}});
    check(!n.profile_save && !n.profile_weight && n.max_swaps == 64 && n.pct == 100.0, "switches off, values clamped");
}

static std::string slurp(const std::string & p) {
    std::string b;
    if (FILE * f = fopen(p.c_str(), "rb")) {
        char c[4096];
        for (size_t n; (n = fread(c, 1, sizeof c, f)) > 0;) b.append(c, n);
        fclose(f);
    }
    return b;
}
static void spit(const std::string & p, const std::string & b) {
    FILE * f = fopen(p.c_str(), "wb");
    if (!f || fwrite(b.data(), 1, b.size(), f) != b.size()) { fprintf(stderr, "cannot write %s\n", p.c_str()); exit(1); }
    fclose(f);
}

static void test_profile(const std::string & path) {
    printf("profile file\n");
    ExpProfile p, q;
    p.layer_idx = {0, 2, 5};
    p.score = {{1.5f, 0.0f, 3.25f, 1e-30f}, {7.0f, 7.0f}, {0.0f, 2.0f, 4.0f}};
    std::string why;
    check(exp_profile_read(path, q) == ExpProfileRead::missing, "no file: missing, not bad");
    check(exp_profile_write(path, p, &why) && exp_profile_read(path, q, &why) == ExpProfileRead::ok && q.score == p.score && q.layer_idx == p.layer_idx,
          "written and read back: the same bits");
    check(slurp(path + ".tmp").empty(), "no .tmp left behind");
    check(exp_profile_mismatch(q, {0, 2, 5}, {4, 2, 3}).empty(), "the model it was written for");
    check(!exp_profile_mismatch(q, {0, 2}, {4, 2}).empty(), "another layer count is a mismatch");
    check(!exp_profile_mismatch(q, {0, 2, 5}, {4, 2, 4}).empty(), "another expert count is a mismatch");
    check(!exp_profile_mismatch(q, {0, 1, 5}, {4, 2, 3}).empty(), "other layer numbers are a mismatch");

    const std::string good = slurp(path);
    int taken = 0;
    for (size_t n = 0; n < good.size(); ++n) { spit(path, good.substr(0, n)); taken += exp_profile_read(path, q) != ExpProfileRead::bad; }
    check(taken == 0, "cut at any of its " + std::to_string(good.size()) + " bytes: refused");
    for (size_t i = 0; i < good.size(); ++i) {
        std::string b = good;
        b[i] = (char) (b[i] ^ 0x10);
        spit(path, b);
        taken += exp_profile_read(path, q) != ExpProfileRead::bad;
    }
    check(taken == 0, "a bit flipped in any byte: refused");
    spit(path, good + "x");
    check(exp_profile_read(path, q) == ExpProfileRead::bad, "bytes behind the end: refused");
    ExpProfile nan = p;
    nan.score[0][0] = NAN;
    spit(path, good);
    check(exp_profile_write(path, nan) && exp_profile_read(path, q) == ExpProfileRead::bad, "a NaN score with a right checksum: refused");
    check(q.score == p.score, "a refused file leaves the caller's profile alone");
    check(exp_profile_write(path, p) && exp_profile_read(path, q) == ExpProfileRead::ok, "a damaged profile is replaced");
    spit(path, "GGUF, somebody's model");
    check(!exp_profile_write(path, p, &why) && slurp(path) == "GGUF, somebody's model", "a file that is no profile is never replaced");
    remove(path.c_str());
    check(!exp_profile_write(path + ".no/such/dir", p, &why) && !why.empty(), "a path that cannot be written: false and why");
}

static size_t bytes_of(const std::vector<int> & n, const std::vector<size_t> & slot) {
    size_t b = 0;
    for (size_t i = 0; i < n.size(); ++i) b += (size_t) n[i] * slot[i];
    return b;
}
static std::string str(const std::vector<int> & v) {
    std::string s;
    for (int x : v) s += (s.empty() ? "" : " ") + std::to_string(x);
    return s;
}

static void test_counts() {
    printf("HBM2 experts a layer\n");
    const std::vector<int> ne = {64, 64, 64, 64};
    const std::vector<size_t> slot(4, 1000);
    std::vector<std::vector<float>> s(4, std::vector<float>(64, 1.0f));
    check(exp_weighted_counts(ne, slot, s, 128 * 1000) == std::vector<int>(4, 32), "flat profiles: the same count everywhere");
    check(exp_weighted_counts(ne, slot, std::vector<std::vector<float>>(4, std::vector<float>(64, 0.0f)), 128 * 1000) == std::vector<int>(4, 32),
          "an empty profile: the same count everywhere");
    // layer 0 keeps to 4 experts, layer 1 to 16, 2 and 3 use all 64
    for (int e = 0; e < 64; ++e) { s[0][e] = e < 4 ? 100.0f : 0.0f; s[1][e] = e < 16 ? 25.0f : 0.0f; }
    const std::vector<int> n = exp_weighted_counts(ne, slot, s, 128 * 1000);
    check(n[0] < n[1] && n[1] < n[2] && n[0] >= 8 && n[1] >= 16 && std::abs(n[2] - n[3]) <= 1, "spread out layers get more slots: " + str(n));
    check(bytes_of(n, slot) == 128 * 1000, "the budget is used up");
    check(exp_weighted_counts(ne, slot, s, 256 * 1000) == ne && exp_weighted_counts(ne, slot, s, (size_t) 1 << 40) == ne, "room for all: all");
    check(exp_weighted_counts(ne, slot, s, 0) == std::vector<int>(4, 0) && exp_weighted_counts(ne, slot, s, 999) == std::vector<int>(4, 0), "no room: none");

    std::mt19937 r(1);
    bool fits = true, floors = true, full = true, better = true;
    for (int t = 0; t < 300; ++t) {
        const int nl = 1 + (int) (r() % 12);
        std::vector<int> e((size_t) nl);
        std::vector<size_t> b((size_t) nl);
        std::vector<std::vector<float>> sc((size_t) nl);
        size_t total = 0;
        const int one = 8 << (r() % 6);
        for (int i = 0; i < nl; ++i) {
            e[i] = t % 2 ? one : 1 + (int) (r() % 256);
            b[i] = t % 2 ? 4096 : 256 * (1 + r() % 64);
            const double skew = 0.1 * (r() % 60);
            for (int k = 0; k < e[i]; ++k) sc[i].push_back((float) (1000.0 * std::pow((1 + r() % 100) / 100.0, skew)));
            total += (size_t) e[i] * b[i];
        }
        const size_t budget = (size_t) ((double) total * (r() % 1001) / 1000.0);
        const std::vector<int> c = exp_weighted_counts(e, b, sc, budget);
        fits &= bytes_of(c, b) <= budget;
        double avg = 0.0;
        std::vector<int> u((size_t) nl);
        for (int i = 0; i < nl; ++i) { u[i] = (int) std::floor(e[i] * std::min(1.0, (double) budget / (double) total)); avg += (double) u[i] / nl; }
        for (int i = 0; i < nl; ++i) {
            floors &= c[i] >= 0 && c[i] <= e[i] && c[i] >= std::min((double) u[i], 0.25 * avg);
            full &= c[i] == e[i] || bytes_of(c, b) + b[i] > budget;
        }
        if (t % 2) {   // equal layers: never fewer expected hits than the even split (of the smoothed shares it goes by)
            double hw = 0.0, hu = 0.0;
            for (int i = 0; i < nl; ++i) {
                std::vector<float> v = sc[i];
                std::sort(v.begin(), v.end(), std::greater<float>());
                const double sum = std::accumulate(v.begin(), v.end(), 0.0);
                for (int k = 0; k < e[i]; ++k) { const double p = 0.8 * v[k] / sum + 0.2 / e[i]; hw += k < c[i] ? p : 0.0; hu += k < u[i] ? p : 0.0; }
            }
            better &= hw >= hu - 1e-9;
        }
    }
    check(fits, "300 random models: never over the budget");
    check(floors, "every layer keeps a quarter of the average");
    check(full, "no slot that fits is left out");
    check(better, "expected hits never below the even split's");
}

// what the copies do, on expert numbers instead of weights
struct Mem {
    std::vector<int> hbm, gtt;
    void init(const ExpSlots & s) {
        hbm.assign((size_t) s.n_hbm, -1);
        gtt.assign((size_t) s.gtt_cap, -1);
        for (int e = 0; e < s.ne; ++e) at(s.loc[(size_t) e]) = e;
    }
    int & at(int loc) { return loc >= 0 ? hbm.at((size_t) loc) : gtt.at((size_t) (-loc - 1)); }
    void run(const std::vector<ExpMove> & mv) { for (const ExpMove & m : mv) at(m.to) = at(m.from); }
};
static bool sound(const ExpSlots & s, Mem & mem) {   // each expert's bytes are where loc says, and the free list is the rest of GTT
    std::vector<int> used((size_t) s.gtt_cap, 0);
    int nh = 0;
    for (int e = 0; e < s.ne; ++e) {
        const int l = s.loc[(size_t) e];
        if (l >= s.n_hbm || -l > s.gtt_cap || mem.at(l) != e) return false;
        if (l >= 0) ++nh; else ++used[(size_t) (-l - 1)];
    }
    for (int g : s.gfree) ++used[(size_t) g];
    for (int u : used) if (u != 1) return false;
    if (std::accumulate(s.chunks.begin(), s.chunks.end(), 0) != s.n_hbm || nh != s.n_hbm) return false;
    return s.n_hbm == 0 || s.n_gtt() == 0 || !s.gfree.empty();
}

static void test_placement() {
    printf("placement\n");
    const std::vector<float> cold(10, 0.0f), hot = {0, 5, 1, 9, 0, 7, 0, 9, 2, 0};
    ExpSlots s;
    s.place(exp_hot_order(cold), 4, 0, 0);
    bool same = s.gtt_cap == 7 && s.gfree == std::vector<int>{6} && s.chunks == std::vector<int>{4};
    for (int e = 0; e < 10; ++e) same &= s.loc[(size_t) e] == (e < 4 ? e : -(e - 4 + 1));
    check(same, "no profile, not elastic: experts 0 .. n - 1 in HBM2, the rest and one spare slot in GTT, as before");
    s.place(exp_hot_order(hot), 4, 0, 0);
    check(s.loc[3] == 0 && s.loc[7] == 1 && s.loc[5] == 2 && s.loc[1] == 3 && s.loc[8] < 0, "with a profile: the 4 hottest");
    s.place(exp_hot_order(hot), 10, 0, 0);
    check(s.gtt_cap == 0 && s.gfree.empty(), "all in HBM2, not elastic: no GTT");
    s.place(exp_hot_order(hot), 0, 0, 0);
    check(s.gtt_cap == 10 && s.gfree.empty() && s.chunks.empty(), "all in GTT: no spare slot");
    s.place(exp_hot_order(hot), 10, 4, 10);
    check(s.gtt_cap == 10 && s.gfree.size() == 10, "all in HBM2, elastic: GTT room for all");
    s.place(exp_hot_order(hot), 8, 4, 4);
    check(s.gtt_cap == 7 && s.gfree.size() == 5 && s.can_evict(4) && !s.can_evict(8), "limited room: 4 may leave, 8 may not");
    int h, g, x;
    check(!s.swap(8, 1, h, g, x), "two experts of the same side do not swap");
}

static void test_chunks() {
    printf("elastic chunks\n");
    bool split = true, slots = true;
    for (int per = 1; per <= 40; ++per)
        for (int n = 0; n <= 300; ++n) {
            const std::vector<int> c = exp_split_chunks(n, per);
            split &= std::accumulate(c.begin(), c.end(), 0) == n;
            for (int k : c) split &= k >= std::min(n, exp_chunk_min(per)) && k < per + exp_chunk_min(per) + (per == 1);
        }
    check(split, "chunks add up, with no slivers");
    for (size_t b = 256; b < (80u << 20); b = b * 5 / 4 / 256 * 256 + 256) {
        const int k = exp_chunk_slots(b);
        slots &= k >= 1 && (k == 1 || (size_t) k * b <= EXP_CHUNK_MAX) && exp_chunk_bytes(k, b) >= (size_t) k * b && exp_chunk_bytes(k, b) % EXP_CHUNK_ALIGN == 0;
        size_t sum = 0;
        for (int c : exp_split_chunks(256, k)) sum += exp_chunk_bytes(c, b);
        slots &= sum <= 256 * b + exp_chunk_slack(256, b, k);
    }
    check(slots, "chunk sizes: at most 32 MiB or one expert, rounding within the reserve");

    // random swaps, shrinks and growths of a model on two cards
    std::mt19937 r(7);
    bool ok = true, coldest = true, enough = true, room_kept = true, same = true, once = true, even = true;
    int n_shrink = 0, n_grow = 0;
    for (int t = 0; t < 60; ++t) {
        const int nl = 1 + (int) (r() % 6);
        const size_t slot = 256 * (1 + r() % 8192);
        const int per = exp_chunk_slots(slot);
        std::vector<int> ne, nh;
        for (int i = 0; i < nl; ++i) { ne.push_back(16 << (r() % 5)); nh.push_back((int) (r() % (unsigned) (ne[i] + 1))); }
        const double gb = t % 3 ? -1.0 : 0.05 * (r() % 20);
        const std::vector<int> spill = exp_elastic_spill(ne, nh, std::vector<size_t>((size_t) nl, slot), std::vector<int>((size_t) nl, per), gb);
        std::vector<ExpSlots> a((size_t) nl), b((size_t) nl);
        std::vector<Mem> mem((size_t) nl);
        std::vector<std::vector<float>> sc((size_t) nl);
        for (int i = 0; i < nl; ++i) {
            for (int e = 0; e < ne[i]; ++e) sc[i].push_back((float) (r() % 50));
            a[i].place(exp_hot_order(sc[i]), nh[i], per, spill[i]);
            b[i] = a[i];
            mem[i].init(a[i]);
            ok &= sound(a[i], mem[i]);
        }
        auto active = [&] { size_t n = 0; for (auto & s : a) for (int k : s.chunks) n += exp_chunk_bytes(k, slot); return n; };
        auto plan = [&] { std::vector<ExpPlanLayer> L; for (int i = 0; i < nl; ++i) L.push_back(ExpPlanLayer{&a[i], &sc[i], slot, per}); return L; };
        if (gb >= 0.0) {
            size_t can = 0;
            (void) exp_plan_shrink(plan(), SIZE_MAX, &can);
            enough &= can >= std::min((size_t) (gb * (double) (1ull << 30)), active());
        }
        for (int it = 0; it < 40; ++it) {
            for (auto & v : sc) for (float & x : v) if (r() % 4 == 0) x = (float) (r() % 50);
            const size_t before = active(), want = r() % (before / 2 + (8u << 20));
            const int what = (int) (r() % 3);
            if (what == 0) {
                const int i = (int) (r() % (unsigned) nl), h = (int) (r() % (unsigned) ne[i]), c = (int) (r() % (unsigned) ne[i]);
                int hs, gs, ss;
                if (a[i].swap(h, c, hs, gs, ss)) {
                    ok &= b[i].swap(h, c, hs, gs, ss);
                    mem[i].gtt[(size_t) ss] = mem[i].hbm[(size_t) hs];
                    mem[i].hbm[(size_t) hs] = mem[i].gtt[(size_t) gs];
                }
            } else if (what == 1) {
                size_t freed = 0;
                const std::vector<int> take = exp_plan_shrink(plan(), want, &freed);
                n_shrink += freed > 0;
                for (int i = 0; i < nl; ++i) {
                    const std::vector<ExpMove> mv = a[i].pop_chunks(take[i], sc[i]);
                    once &= (take[i] > 0) == !mv.empty();
                    (void) b[i].pop_chunks(take[i], sc[i]);
                    mem[i].run(mv);
                    mem[i].hbm.resize((size_t) a[i].n_hbm);   // the chunk is freed: a stale home throws in at()
                    std::vector<int> seen((size_t) ne[i], 0);
                    float worst = 1e9f, best = -1.0f;
                    for (const ExpMove & m : mv) { once &= ++seen[(size_t) m.e] == 1; if (m.to < 0) best = std::max(best, sc[i][(size_t) m.e]); }
                    for (int e = 0; e < ne[i]; ++e) if (a[i].loc[(size_t) e] >= 0) worst = std::min(worst, sc[i][(size_t) e]);
                    coldest &= best <= worst;
                }
                enough &= before - active() == freed;
                if (gb < 0.0) enough &= freed >= std::min(want, before);
            } else {
                size_t got = 0;
                std::vector<std::vector<int>> sizes((size_t) nl);
                for (const ExpGrow & g : exp_plan_grow(plan(), want)) { sizes[(size_t) g.li].push_back(g.slots); got += exp_chunk_bytes(g.slots, slot); }
                n_grow += got > 0;
                for (int i = 0; i < nl; ++i) {
                    const std::vector<ExpMove> mv = a[i].push_chunks(sizes[i], sc[i]);
                    once &= sizes[i].empty() == mv.empty();
                    (void) b[i].push_chunks(sizes[i], sc[i]);
                    mem[i].hbm.resize((size_t) a[i].n_hbm, -1);
                    mem[i].run(mv);
                    float in = 1e9f, out = -1.0f;
                    for (const ExpMove & m : mv) in = std::min(in, sc[i][(size_t) m.e]);
                    for (int e = 0; e < ne[i]; ++e) if (a[i].loc[(size_t) e] < 0) out = std::max(out, sc[i][(size_t) e]);
                    coldest &= mv.empty() || in >= out;
                }
                room_kept &= got <= want && active() == before + got;
            }
            for (int i = 0; i < nl; ++i) { ok &= sound(a[i], mem[i]); same &= a[i].same(b[i]); }
        }
    }
    check(ok, "2400 random steps: every expert's bytes stay where the table says");
    check(n_shrink > 100 && n_grow > 100, std::to_string(n_shrink) + " shrinks and " + std::to_string(n_grow) + " growths among them");
    check(coldest, "the coldest experts leave, the hottest come back");
    check(once, "an expert moves at most once a call");
    check(enough, "a shrink frees what was asked, or all it can");
    check(room_kept, "a growth stays within its room");
    check(same, "the second card ends every step in the same state");

    // no lookups yet: the layers shrink evenly, and everything can go and come back
    std::vector<ExpSlots> s(4);
    const std::vector<std::vector<float>> zero(4, std::vector<float>(128, 0.0f));
    std::vector<ExpPlanLayer> L;
    const size_t slot = 1u << 20;
    const int per = exp_chunk_slots(slot);
    for (int i = 0; i < 4; ++i) { s[i].place(exp_hot_order(zero[i]), 128, per, 128); L.push_back(ExpPlanLayer{&s[i], &zero[i], slot, per}); }
    const std::vector<int> t = exp_plan_shrink(L, (size_t) 4 * (size_t) per * slot);
    for (int k : t) even &= k == 1;
    check(even, "without scores one chunk leaves each layer: " + str(t));
    size_t freed = 0;
    const std::vector<int> all = exp_plan_shrink(L, SIZE_MAX, &freed);
    for (int i = 0; i < 4; ++i) (void) s[i].pop_chunks(all[i], zero[i]);
    check(freed == 512 * slot && s[0].n_hbm == 0 && s[0].gfree.empty(), "everything can leave");
    std::vector<std::vector<int>> back(4);
    for (const ExpGrow & g : exp_plan_grow(L, freed)) back[(size_t) g.li].push_back(g.slots);
    for (int i = 0; i < 4; ++i) (void) s[i].push_chunks(back[i], zero[i]);
    check(s[0].n_hbm == 128 && s[3].n_hbm == 128, "and come back into the same bytes");
}

// One simulated card of an N-card row split. Its experts' bytes are its own shard, so they carry the rank; its pointer table is
// written only by the moves, as the kernel does it, and holds places relative to the card's own allocations.
struct Rank {
    std::vector<ExpSlots> s;
    std::vector<Mem> mem;
    std::vector<std::vector<int>> d_ptrs;   // [layer][expert]: >= 0 an HBM2 slot, < 0 a GTT slot
    size_t vram = 0, allocs = 0;            // bytes of the chunks held, hipMallocs not freed
};
static int shard(int rank, int e) { return rank * 1000 + e; }

static bool ranks_agree(std::vector<Rank> & c, size_t slot) {
    for (size_t k = 0; k < c.size(); ++k) {
        size_t bytes = 0, n = 0;
        for (size_t i = 0; i < c[k].s.size(); ++i) {
            const ExpSlots & s = c[k].s[i];
            if (!s.same(c[0].s[i]) || s.loc != c[0].s[i].loc || c[k].d_ptrs[i] != c[0].d_ptrs[i] || c[k].d_ptrs[i] != s.loc) return false;
            for (int e = 0; e < s.ne; ++e) if (c[k].mem[i].at(c[k].d_ptrs[i][(size_t) e]) != shard((int) k, e)) return false;
            if (s.n_hbm > 0 && s.n_gtt() > 0 && s.gfree.empty()) return false;
            for (int n_slots : s.chunks) { bytes += exp_chunk_bytes(n_slots, slot); ++n; }
        }
        if (bytes != c[k].vram || n != c[k].allocs) return false;   // nothing leaked by a chunk that was refused
    }
    return true;
}

// the protocol of step_n / shrink_hbm_by_n / reclaim_hbm_n: rank 0 plans once, every rank does the same
static void test_ranks(int n_cards) {
    std::mt19937 r(100 + (unsigned) n_cards);
    bool same = true, freed_all = true, none_kept = true;
    int n_steps = 0, n_swap = 0, n_shrink = 0, n_grow = 0, n_refused = 0;
    for (int t = 0; t < 40; ++t) {
        const int nl = 1 + (int) (r() % 5);
        const size_t slot = 256 * (1 + r() % 8192);
        const int per = exp_chunk_slots(slot);
        std::vector<int> ne, nh;
        for (int i = 0; i < nl; ++i) { ne.push_back(16 << (r() % 5)); nh.push_back((int) (r() % (unsigned) (ne[(size_t) i] + 1))); }
        std::vector<std::vector<float>> sc((size_t) nl);
        for (int i = 0; i < nl; ++i) for (int e = 0; e < ne[(size_t) i]; ++e) sc[(size_t) i].push_back((float) (r() % 50));
        std::vector<Rank> c((size_t) n_cards);
        for (int k = 0; k < n_cards; ++k) {
            Rank & R = c[(size_t) k];
            R.s.resize((size_t) nl);
            R.mem.resize((size_t) nl);
            for (size_t i = 0; i < (size_t) nl; ++i) {
                R.s[i].place(exp_hot_order(sc[i]), nh[i], per, nh[i]);
                R.mem[i].init(R.s[i]);
                for (auto * v : {&R.mem[i].hbm, &R.mem[i].gtt}) for (int & x : *v) if (x >= 0) x = shard(k, x);
                R.d_ptrs.push_back(R.s[i].loc);
                for (int n : R.s[i].chunks) { R.vram += exp_chunk_bytes(n, slot); ++R.allocs; }
            }
        }
        same &= ranks_agree(c, slot);
        auto plan = [&] { std::vector<ExpPlanLayer> L; for (size_t i = 0; i < (size_t) nl; ++i) L.push_back(ExpPlanLayer{&c[0].s[i], &sc[i], slot, per}); return L; };
        auto moved = [&](Rank & R, size_t i, const std::vector<ExpMove> & mv) {
            R.mem[i].run(mv);
            for (const ExpMove & m : mv) R.d_ptrs[i][(size_t) m.e] = m.to;
        };
        for (int it = 0; it < 60; ++it, ++n_steps) {
            for (auto & v : sc) for (float & x : v) if (r() % 4 == 0) x = (float) (r() % 50);
            const size_t before = c[0].vram, want = r() % (before / 2 + (24u << 20));
            const int what = (int) (r() % 3);
            if (what == 0) {   // a promotion cycle: several swaps, picked on rank 0
                struct Sw { size_t i; int h, c; };
                std::vector<Sw> sw;
                for (int k = 0; k < 8; ++k) {
                    const size_t i = r() % (unsigned) nl;
                    sw.push_back(Sw{i, (int) (r() % (unsigned) ne[i]), (int) (r() % (unsigned) ne[i])});
                }
                for (Rank & R : c)
                    for (const Sw & w : sw) {
                        int hs, gs, ss;
                        if (!R.s[w.i].swap(w.h, w.c, hs, gs, ss)) continue;
                        n_swap += &R == &c[0];
                        R.mem[w.i].gtt[(size_t) ss] = R.mem[w.i].hbm[(size_t) hs];
                        R.mem[w.i].hbm[(size_t) hs] = R.mem[w.i].gtt[(size_t) gs];
                        R.d_ptrs[w.i][(size_t) w.h] = -(ss + 1);
                        R.d_ptrs[w.i][(size_t) w.c] = hs;
                    }
            } else if (what == 1) {
                size_t freed = 0;
                const std::vector<int> take = exp_plan_shrink(plan(), want, &freed);
                n_shrink += freed > 0;
                for (Rank & R : c) {
                    for (size_t i = 0; i < (size_t) nl; ++i) {
                        const std::vector<int> old = R.s[i].chunks;
                        moved(R, i, R.s[i].pop_chunks(take[i], sc[i]));
                        R.mem[i].hbm.resize((size_t) R.s[i].n_hbm);   // freed: a stale pointer throws in at()
                        for (size_t k = R.s[i].chunks.size(); k < old.size(); ++k) { R.vram -= exp_chunk_bytes(old[k], slot); --R.allocs; }
                    }
                    freed_all &= R.vram == before - freed;
                }
            } else {   // now and then one card, any of them, has room for less than the others
                const std::vector<ExpGrow> grow = exp_plan_grow(plan(), want);
                const size_t full = r() % (unsigned) n_cards;
                const size_t room = r() % 2 ? SIZE_MAX : r() % (want + 1);
                std::vector<std::vector<int>> sizes((size_t) nl);
                size_t got = 0, asked = 0;
                for (const ExpGrow & g : grow) asked += exp_chunk_bytes(g.slots, slot);
                for (const ExpGrow & g : grow) {
                    const size_t n = exp_chunk_bytes(g.slots, slot);
                    size_t k = 0;
                    for (; k < c.size() && !(k == full && got + n > room); ++k) { c[k].vram += n; ++c[k].allocs; }
                    if (k < c.size()) {
                        while (k-- > 0) { c[k].vram -= n; --c[k].allocs; }
                        ++n_refused;
                        break;
                    }
                    sizes[(size_t) g.li].push_back(g.slots);
                    got += n;
                }
                n_grow += got > 0;
                none_kept &= got <= std::min(room, want) && (asked <= room ? got == asked : got < asked);
                for (Rank & R : c) {
                    for (size_t i = 0; i < (size_t) nl; ++i) {
                        const std::vector<ExpMove> mv = R.s[i].push_chunks(sizes[i], sc[i]);
                        R.mem[i].hbm.resize((size_t) R.s[i].n_hbm, -1);
                        moved(R, i, mv);
                    }
                    none_kept &= R.vram == before + got;
                }
            }
            same &= ranks_agree(c, slot);
        }
    }
    const std::string n = std::to_string(n_cards) + " cards: ";
    check(same, n + std::to_string(n_steps) + " random steps: every rank has the same loc[] and d_ptrs[], and its own bytes behind them");
    check(n_steps >= 2000 && n_swap > 100 && n_shrink > 100 && n_grow > 100 && n_refused > 50,
          n + std::to_string(n_swap) + " swaps, " + std::to_string(n_shrink) + " shrinks, " + std::to_string(n_grow) + " growths, " +
          std::to_string(n_refused) + " cut short by one full card");
    check(freed_all, n + "a shrink frees the same bytes on each");
    check(none_kept, n + "a chunk one card has no room for stays on none");

    std::vector<ExpSlots> s((size_t) n_cards);
    bool no_gtt = true;
    for (ExpSlots & x : s) {
        x.place(exp_hot_order(std::vector<float>(256, 0.0f)), 256, 0, 0);
        int hs, gs, ss;
        no_gtt &= x.gtt_cap == 0 && x.n_gtt() == 0 && x.gfree.empty() && x.same(s[0]) && !x.swap(0, 255, hs, gs, ss);
    }
    check(no_gtt, n + "every expert in HBM2, not elastic: no GTT slot, nothing to swap");
}

#ifdef G9_EXP_CACHE_GPU_TEST
constexpr int G_NL = 3, G_NE = 96, G_K = 1024, G_N = 256;
constexpr int S_K = 768, S_N = 192;   // the model that is cut: in 2, 3, 4, 6 and 8

static std::string gname(int il, int m) { return "blk." + std::to_string(il) + (m == 0 ? ".ffn_gate_exps.weight" : m == 1 ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight"); }

static void write_model(const std::string & path, int K, int N) {
    const size_t mat = ggml_row_size(GGML_TYPE_Q8_0, K) * (size_t) N * G_NE;
    ggml_context * c = ggml_init({(mat + 4096) * G_NL * 3 + (1u << 20), nullptr, false});
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "g9-exp-cache-test");
    std::mt19937 r(3);
    for (int il = 0; il < G_NL; ++il)
        for (int m = 0; m < 3; ++m) {
            ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, K, N, G_NE);
            ggml_set_name(t, gname(il, m).c_str());
            uint32_t * d = (uint32_t *) t->data;
            for (size_t i = 0; i < ggml_nbytes(t) / 4; ++i) d[i] = r();
            gguf_add_tensor(g, t);
        }
    if (!gguf_write_to_file(g, path.c_str(), false)) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    gguf_free(g);
    ggml_free(c);
}

// The row split's cut: gate and up by rows, down by row elements
static TensorSlice cut_slice(const TensorInfo & t) {
    return t.name.find("ffn_down") != std::string::npos ? TensorSlice{0, t.ne[0], true, false} : TensorSlice{1, t.ne[1], true, false};
}
// part `part` of n of every expert of t, straight from the file
static std::vector<uint8_t> cut_part(const GGUFFile & f, const TensorInfo & t, int part, int n) {
    const size_t rb = ggml_row_size(t.type, t.ne[0]);
    const int64_t rows = t.ne[1] * t.ne[2];
    const uint8_t * p = f.data(t);
    std::vector<uint8_t> o;
    o.reserve((size_t) rows * rb / (size_t) n);
    const bool cols = cut_slice(t).dim == 0;
    const size_t w = cols ? rb / (size_t) n : rb;
    for (int64_t r = 0; r < rows; ++r) {
        if (!cols && (r % t.ne[1]) / (t.ne[1] / n) != part) continue;
        const uint8_t * b = p + (size_t) r * rb + (cols ? (size_t) part * w : 0);
        o.insert(o.end(), b, b + w);
    }
    return o;
}

// a cache with its weights: what a model holds of it
struct Card {
    Weights w;
    ExpCache ec;
    hipStream_t st = nullptr;
    int part = 0, n_parts = 1;   // what it holds of each expert (cut_part)
    Card() { G9_CK(hipStreamCreate(&st)); }
    ~Card() { (void) hipStreamDestroy(st); }
    std::vector<const uint8_t *> table(int il, int m) const {
        std::vector<const uint8_t *> t((size_t) G_NE);
        G9_CK(hipMemcpy(t.data(), (const void *) w.mat(gname(il, m)).exps, t.size() * sizeof t[0], hipMemcpyDeviceToHost));
        return t;
    }
    bool in_hbm(int il, int e) const {
        hipMemoryType t{};
        G9_CK(hipPointerGetAttribute(&t, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE, (hipDeviceptr_t) table(il, 0)[(size_t) e]));
        return t == hipMemoryTypeDevice;
    }
    // every expert, read through the table as a kernel does, against the file
    bool intact(const GGUFFile & f) const {
        std::vector<uint8_t> want, got;
        for (int il = 0; il < G_NL; ++il)
            for (int m = 0; m < 3; ++m) {
                const TensorInfo & t = f.at(gname(il, m));
                const V4Layout & L = w.mat(t.name).L;
                want.resize(L.bytes);
                got.resize(L.mat_bytes);
                if (n_parts == 1) v4_pack(L, f.data(t), want.data());
                else v4_pack(L, cut_part(f, t, part, n_parts).data(), want.data());
                const std::vector<const uint8_t *> p = table(il, m);
                for (int e = 0; e < G_NE; ++e) {
                    G9_CK(hipMemcpy(got.data(), p[(size_t) e], L.mat_bytes, hipMemcpyDeviceToHost));
                    if (memcmp(got.data(), want.data() + (size_t) e * L.mat_bytes, L.mat_bytes) != 0) return false;
                }
            }
        return true;
    }
    void hit(int il, const std::vector<uint32_t> & n) { G9_CK(hipMemcpy(ec.hits_ptr(il), n.data(), n.size() * sizeof n[0], hipMemcpyHostToDevice)); }
};

// the cards of a row split, on the devices there are (several to a device when they are fewer)
struct Fleet {
    std::vector<std::unique_ptr<Card>> c;
    std::vector<ExpCache *> peers;
    std::vector<hipStream_t> sts;
    Fleet(int n, int nd, const GGUFFile & f, const std::vector<ExpLayerSpec> & specs, bool cut, size_t reserve_hbm = 0) {
        std::vector<int> devs, counts;
        for (int k = 1; k < n; ++k) devs.push_back(k % nd);
        const std::function<TensorSlice(const TensorInfo &)> slice = cut ? cut_slice : std::function<TensorSlice(const TensorInfo &)>();
        for (int k = 0; k < n; ++k) {
            G9_CK(hipSetDevice(k % nd));
            c.push_back(std::make_unique<Card>());
            Card & x = *c.back();
            if (cut) { x.part = k; x.n_parts = n; }
            x.ec.load_n(f, x.w, specs, slice, k, reserve_hbm, k == 0, k ? &counts : nullptr, k ? std::vector<int>{} : devs, n);
            if (k == 0) counts = x.ec.hbm_counts();
            else { peers.push_back(&x.ec); sts.push_back(x.st); }
        }
        G9_CK(hipSetDevice(0));
    }
    Card & lead() { return *c[0]; }
    void sync() { for (auto & x : c) G9_CK(hipStreamSynchronize(x->st)); }
    void step(int n) { lead().ec.step_n(n, lead().st, peers, sts); sync(); }
    size_t shrink(size_t n) { return lead().ec.shrink_hbm_by_n(n, lead().st, peers, sts); }
    size_t reclaim(size_t n) { return lead().ec.reclaim_hbm_n(n, lead().st, peers, sts); }
    bool intact(const GGUFFile & f) const { for (auto & x : c) if (!x->intact(f)) return false; return true; }
    // each layer's pointer table, without the addresses that are the card's own: GTT places from the start of its slab, HBM2 as -1
    static std::vector<int64_t> places(const Card & x) {
        std::vector<int64_t> r;
        const uint8_t * lo = nullptr;
        std::vector<const uint8_t *> all;
        std::vector<char> hbm;
        for (int il = 0; il < G_NL; ++il)
            for (int m = 0; m < 3; ++m)
                for (const uint8_t * p : x.table(il, m)) {
                    hipMemoryType t{};
                    G9_CK(hipPointerGetAttribute(&t, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE, (hipDeviceptr_t) p));
                    all.push_back(p);
                    hbm.push_back(t == hipMemoryTypeDevice);
                    if (!hbm.back() && (!lo || p < lo)) lo = p;
                }
        for (size_t i = 0; i < all.size(); ++i) r.push_back(hbm[i] ? -1 : all[i] - lo);
        return r;
    }
    bool same() const {
        const std::vector<int64_t> p = places(*c[0]);
        for (auto & x : c)
            if (places(*x) != p || x->ec.hbm_counts() != c[0]->ec.hbm_counts() || x->ec.active_hbm_bytes() != c[0]->ec.active_hbm_bytes() ||
                x->ec.total_hbm_experts() != c[0]->ec.total_hbm_experts()) return false;
        return true;
    }
};

template <class F> static bool throws(F && fn) {
    try { fn(); } catch (const std::runtime_error &) { return true; }
    return false;
}

// N ranks through random hits, promotions, shrinks and growths
static void test_fleet(int n, int nd, const GGUFFile & f, const std::vector<ExpLayerSpec> & specs, bool cut) {
    const std::string who = std::to_string(n) + (cut ? " cards, cut: " : " cards: ");
    Fleet a(n, nd, f, specs, cut);
    check(a.intact(f) && a.same() && a.lead().ec.elastic(), who + "loaded, each its part, the same experts in HBM2");
    std::mt19937 r((unsigned) n);
    bool same = true, intact = true, bytes = true;
    int n_shrink = 0, n_grow = 0, n_swap = 0;
    for (int it = 0; it < 60; ++it) {
        std::vector<uint32_t> h((size_t) G_NE);
        for (uint32_t & x : h) x = r() % 8 ? r() % 3 : r() % 500;
        const int il = (int) (r() % G_NL);
        for (auto & x : a.c) x->hit(il, h);
        const size_t was = a.lead().ec.active_hbm_bytes(), want = r() % (was / 2 + (24u << 20));
        size_t d = 0;
        if (it % 3 == 0) {
            const std::vector<int64_t> p = Fleet::places(a.lead());
            a.step(32);   // not 16: with nothing to swap, the counters are read every 32 tokens
            n_swap += Fleet::places(a.lead()) != p;
            for (auto & x : a.c) {   // every card's counters start again
                std::vector<uint32_t> left((size_t) G_NE, 1);
                G9_CK(hipMemcpy(left.data(), x->ec.hits_ptr(il), left.size() * sizeof left[0], hipMemcpyDeviceToHost));
                bytes &= left == std::vector<uint32_t>((size_t) G_NE, 0);
            }
        } else if (r() % 2) { d = a.shrink(want); n_shrink += d > 0; bytes &= a.lead().ec.active_hbm_bytes() == was - d; }
        else { d = a.reclaim(want); n_grow += d > 0; bytes &= d <= want && a.lead().ec.active_hbm_bytes() == was + d; }
        same &= a.same();
        if (it % 10 == 9) intact &= a.intact(f);
    }
    check(same && intact, who + "60 random steps: the same places on every card, no byte changed");
    check(bytes && n_shrink > 0 && n_grow > 0 && n_swap > 0,
          who + std::to_string(n_swap) + " promotions, " + std::to_string(n_shrink) + " shrinks, " + std::to_string(n_grow) + " growths, counters cleared");
}

// takes the VRAM of `dev` until about `leave` bytes are free
static std::vector<DevBuf> fill_card(int dev, size_t leave) {
    std::vector<DevBuf> hog;
    G9_CK(hipSetDevice(dev));
    // Prefer one large allocation first so the remaining `leave` bytes stay contiguous on ROCm.
    const size_t free0 = device_free_bytes();
    if (free0 > leave + (16u << 20)) {
        void * p = nullptr;
        const size_t want = (free0 - leave) & ~((size_t) (2u << 20) - 1);
        if (want > 0 && hipMalloc(&p, want) == hipSuccess) {
            hog.emplace_back();
            hog.back().p = p;
            hog.back().n = want;
        }
    }
    for (size_t n = 1ull << 30; n >= (2u << 20); n /= 2)
        while (device_free_bytes() >= leave + n) {
            void * p = nullptr;
            if (hipMalloc(&p, n) != hipSuccess) break;
            hog.emplace_back();
            hog.back().p = p;
            hog.back().n = n;
        }
    G9_CK(hipSetDevice(0));
    return hog;
}

// G9_EXP_CACHE=auto with one card fuller than the others: its room decides for all
static void test_least_room(int nd, const GGUFFile & f, const std::vector<ExpLayerSpec> & specs) {
    if (nd < 2) { printf("  SKIP the card with the least room decides: needs 2 devices\n"); return; }
    const int n = std::min(nd, 8);
    const size_t leave = 220u << 20, reserve = 64u << 20;
    const std::vector<DevBuf> hog = fill_card(n - 1, leave);
    Fleet a(n, nd, f, specs, false, reserve);
    const ExpCache & ec = a.lead().ec;
    check(ec.total_hbm_experts() > 0 && ec.total_hbm_experts() < ec.total_experts() && ec.hbm_bytes() <= leave - reserve && a.same() && a.intact(f),
          std::to_string(n) + " cards, the last with " + std::to_string(leave >> 20) + " MiB free: " + std::to_string(ec.hbm_bytes() >> 20) + " MiB of experts on each");
}

// a card without room for a chunk, and calls that must be refused
static void test_full_card(int nd, const GGUFFile & f, const std::vector<ExpLayerSpec> & specs) {
    Fleet a(4, nd, f, specs, false);
    check(a.shrink(SIZE_MAX) > 0 && a.lead().ec.active_hbm_bytes() == 0 && a.same(), "4 cards: all of HBM2 given up");
    const int last = 3 % nd;   // rank 3's card gets full: with fewer cards than ranks, after others there took their chunk
    size_t got = 0;
    const size_t chunk = 32u << 20;
    {
        const std::vector<DevBuf> hog = fill_card(last, chunk + chunk / 2);
        G9_CK(hipSetDevice(last));
        const size_t free0 = device_free_bytes();
        G9_CK(hipSetDevice(0));
        got = a.reclaim(SIZE_MAX);
        G9_CK(hipSetDevice(last));
        const size_t free1 = device_free_bytes();
        G9_CK(hipSetDevice(0));
        size_t here = 0;
        for (int k = 0; k < 4; ++k) here += k % nd == last;
        check(a.same() && a.lead().ec.active_hbm_bytes() == got && a.intact(f), "4 cards, one full: stopped after " + std::to_string(got >> 20) + " MiB on each, no byte changed");
        check(free1 + here * got + (4u << 20) >= free0, "4 cards, one full: the refused chunk was freed everywhere");
    }
    const size_t more = a.reclaim(SIZE_MAX);
    check(more > 0 && a.same() && a.intact(f), "4 cards: with room again, " + std::to_string(more >> 20) + " MiB more");

    const size_t was = a.lead().ec.active_hbm_bytes();
    ExpCache & ec = a.lead().ec;
    auto two = a.peers;
    auto two_st = a.sts;
    two.pop_back();
    two_st.pop_back();
    auto null = a.peers, twice = a.peers, self = a.peers;
    null[1] = nullptr;
    twice[1] = twice[0];
    self[2] = &ec;
    int ok = 0;
    for (const auto & bad : {null, twice, self}) {
        ok += throws([&] { (void) ec.shrink_hbm_by_n(1, a.lead().st, bad, a.sts); });
        ok += throws([&] { (void) ec.reclaim_hbm_n(SIZE_MAX, a.lead().st, bad, a.sts); });
        ok += throws([&] { ec.step_n(16, a.lead().st, bad, a.sts); });
    }
    ok += throws([&] { (void) ec.shrink_hbm_by_n(1, a.lead().st, two, two_st); });
    ok += throws([&] { (void) ec.reclaim_hbm_n(SIZE_MAX, a.lead().st, {}, {}); });
    ok += throws([&] { ec.step_n(16, a.lead().st, two, two_st); });
    ok += throws([&] { ec.step_n(16, a.lead().st, a.peers, two_st); });
    ok += throws([&] { (void) a.peers[0]->shrink_hbm_by_n(1, a.sts[0], {}, {}); });
    check(ok == 14 && ec.active_hbm_bytes() == was && a.same(), "4 cards: a missing, null or repeated peer, a missing stream, rank 1 alone: refused, nothing moved");
    // rank 2 parts from the others
    std::vector<uint32_t> h((size_t) G_NE, 0);
    for (int e = 0; e < G_NE; ++e) if (!a.lead().in_hbm(0, e)) h[(size_t) e] = 1000;
    a.c[2]->hit(0, h);
    a.peers[1]->step_n(16, a.sts[1], {}, {});
    a.sync();
    check(!a.same() && throws([&] { (void) a.shrink(1); }) && throws([&] { (void) a.reclaim(SIZE_MAX); }) && ec.active_hbm_bytes() == was,
          "4 cards: one that holds other experts: refused");
}

static void test_all_in_hbm(int nd, const GGUFFile & f, const std::vector<ExpLayerSpec> & specs) {
    Fleet a(4, nd, f, specs, true);
    bool none = true;
    const std::vector<uint32_t> h((size_t) G_NE, 7);
    for (auto & x : a.c) {
        none &= x->ec.gtt_bytes() == 0 && x->ec.total_hbm_experts() == x->ec.total_experts() && x->ec.total_experts() == G_NL * G_NE;
        x->hit(0, h);
    }
    check(none && a.intact(f), "4 cards, cut, G9_EXP_CACHE_PCT=100: every expert in HBM2, 0 bytes of GTT");
    const std::vector<int64_t> p = Fleet::places(a.lead());
    a.step(1000);
    bool idle = Fleet::places(a.lead()) == p;
    for (auto & x : a.c) {
        std::vector<uint32_t> left((size_t) G_NE);
        G9_CK(hipMemcpy(left.data(), x->ec.hits_ptr(0), left.size() * sizeof left[0], hipMemcpyDeviceToHost));
        idle &= left == h;
    }
    check(idle, "4 cards: with all in HBM2 a step does nothing, not even read the counters");
}

static void test_cards(const std::string & dir) {
    int nd = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) return;   // test_card said so
    G9_CK(hipSetDevice(0));
    printf("%d device(s) as 3 to 8 cards\n", nd);
    const std::string whole = dir + ".whole.gguf", small = dir + ".small.gguf";
    write_model(whole, G_K, G_N);
    write_model(small, S_K, S_N);
    std::vector<ExpLayerSpec> specs;
    for (int il = 0; il < G_NL; ++il) specs.push_back(ExpLayerSpec{il, {gname(il, 0), gname(il, 1), gname(il, 2)}});
    setenv("G9_EXP_CACHE_PCT", "50", 1);
    setenv("G9_EXP_ELASTIC", "1", 1);
    unsetenv("G9_EXP_STATS");
    unsetenv("G9_EXP_PROFILE");
    {
        GGUFFile f, s;
        f.open(whole);
        s.open(small);
        test_fleet(4, nd, f, specs, false);
        for (int n : {2, 3, 4, 6, 8}) test_fleet(n, nd, s, specs, true);
        test_full_card(nd, f, specs);
        unsetenv("G9_EXP_ELASTIC");
        setenv("G9_EXP_CACHE_PCT", "100", 1);
        test_all_in_hbm(nd, s, specs);
        unsetenv("G9_EXP_CACHE_PCT");
        setenv("G9_EXP_CACHE", "auto", 1);
        test_least_room(nd, f, specs);
        Card c;
        check(throws([&] { c.ec.load_n(s, c.w, specs, cut_slice, 0, 0, false, nullptr, {0, 0, 0, 0}, 5); }), "192 rows do not cut into 5 parts: refused");
        Card d;
        check(throws([&] { d.ec.load_n(s, d.w, specs, cut_slice, 0, 0, false, nullptr, {0, 0, 0}); }), "4 cards with halves (n_parts not passed): refused");
        Card e;
        check(throws([&] { e.ec.load_n(s, e.w, specs, cut_slice, 4, 0, false, nullptr, {}, 4); }), "part 4 of 4: refused");
    }
    remove(whole.c_str());
    remove(small.c_str());
}

static void test_card(const std::string & dir) {
    printf("card\n");
    int nd = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) { printf("  SKIP no card\n"); return; }
    G9_CK(hipSetDevice(0));
    const std::string model = dir + ".gguf", prof = dir + ".prof";
    remove(prof.c_str());
    write_model(model, G_K, G_N);
    GGUFFile f;
    f.open(model);
    std::vector<ExpLayerSpec> specs;
    for (int il = 0; il < G_NL; ++il) specs.push_back(ExpLayerSpec{il, {gname(il, 0), gname(il, 1), gname(il, 2)}});
    for (const char * v : {"G9_EXP_CACHE", "G9_EXP_CACHE_GB", "G9_EXP_ELASTIC", "G9_EXP_ELASTIC_GB", "G9_EXP_PROMOTE", "G9_EXP_MAX_SWAPS",
                           "G9_EXP_PROFILE_SAVE", "G9_EXP_PROFILE_WEIGHT", "G9_EXP_PROFILE"}) unsetenv(v);
    setenv("G9_EXP_CACHE_PCT", "50", 1);
    setenv("G9_EXP_STATS", "2", 1);
    auto load = [&](Card & c, const std::vector<int> * force, int peer_dev) { c.ec.load(f, c.w, specs, nullptr, 0, 0, true, force, peer_dev); };
    std::vector<uint32_t> hits((size_t) G_NE, 0);
    for (int e = 60; e < 70; ++e) hits[(size_t) e] = 100 + (uint32_t) e;   // in GTT at first

    {   // as before: one slab, swaps only
        Card c;
        load(c, nullptr, -1);
        check(c.intact(f) && c.ec.hbm_counts() == std::vector<int>(G_NL, G_NE / 2), "not elastic: loaded, half of each layer in HBM2");
        check(c.in_hbm(0, 0) && c.in_hbm(0, G_NE / 2 - 1) && !c.in_hbm(0, G_NE / 2), "the first half of the experts");
        c.hit(1, hits);
        c.ec.step(16, c.st);
        G9_CK(hipStreamSynchronize(c.st));
        check(c.in_hbm(1, 65) && c.intact(f), "hot experts were swapped in, no byte changed");
        const size_t n = c.ec.hbm_bytes();
        check(c.ec.shrink_hbm_by(64u << 20, c.st) == 0 && c.ec.reclaim_hbm(64u << 20, c.st) == 0 && c.ec.hbm_bytes() == n, "shrink and reclaim do nothing");
    }

    setenv("G9_EXP_ELASTIC", "1", 1);
    setenv("G9_EXP_PROFILE", prof.c_str(), 1);
    {   // two cards (here: one) in lockstep
        Card a, b;
        load(a, nullptr, 0);
        const std::vector<int> n = a.ec.hbm_counts();
        load(b, &n, -1);
        check(a.intact(f) && b.intact(f) && a.ec.elastic(), "elastic: both halves loaded");
        const uint8_t * const * tab = a.w.mat(gname(0, 0)).exps;
        a.hit(0, hits);
        a.ec.step(16, a.st, &b.ec, b.st);
        G9_CK(hipStreamSynchronize(a.st));
        G9_CK(hipStreamSynchronize(b.st));
        const size_t was = a.ec.active_hbm_bytes();
        a.hit(2, hits);   // not read by a step yet
        const size_t free0 = device_free_bytes(), freed = a.ec.shrink_hbm_by(48u << 20, a.st, &b.ec, b.st), free1 = device_free_bytes();
        check(freed >= (48u << 20) && a.ec.active_hbm_bytes() == was - freed && b.ec.active_hbm_bytes() == was - freed, "shrunk both by " + std::to_string(freed >> 20) + " MiB");
        check(free1 >= free0 + 2 * freed - (4u << 20), "the card has " + std::to_string((free1 - free0) >> 20) + " MiB more free");
        check(a.intact(f) && b.intact(f), "no expert's bytes changed");
        check(a.in_hbm(0, 65) && b.in_hbm(0, 65), "the hot experts stayed");
        check(a.w.mat(gname(0, 0)).exps == tab && a.ec.hbm_counts() == b.ec.hbm_counts(), "the pointer table did not move, both cards agree");
        const size_t got = a.ec.reclaim_hbm(SIZE_MAX, a.st, &b.ec, b.st);
        check(got > 0 && a.ec.active_hbm_bytes() <= was + EXP_CHUNK_ALIGN * G_NL, "took back " + std::to_string(got >> 20) + " MiB, not past G9_EXP_CACHE_PCT");
        check(a.intact(f) && b.intact(f) && a.in_hbm(2, 65) && b.in_hbm(2, 65), "every expert intact, the ones used since are in HBM2");
        check(a.ec.shrink_hbm_by(SIZE_MAX, a.st, &b.ec, b.st) > 0 && a.ec.active_hbm_bytes() == 0 && b.ec.total_hbm_experts() == 0 && a.intact(f) && b.intact(f),
              "all of HBM2 given up");
        a.ec.step(32, a.st, &b.ec, b.st);
        check(a.ec.reclaim_hbm(SIZE_MAX, a.st, &b.ec, b.st) > 0 && a.intact(f) && b.intact(f) && a.ec.hbm_counts() == b.ec.hbm_counts(), "and taken back");
        int threw = 0;
        const size_t before = a.ec.active_hbm_bytes();
        try { (void) a.ec.shrink_hbm_by(1, a.st); } catch (const std::runtime_error &) { ++threw; }
        try { (void) b.ec.shrink_hbm_by(1, b.st); } catch (const std::runtime_error &) { ++threw; }
        a.hit(1, hits);
        a.ec.step(16, a.st);   // rank 0 alone: the cards part
        try { (void) a.ec.reclaim_hbm(SIZE_MAX, a.st, &b.ec, b.st); } catch (const std::runtime_error &) { ++threw; }
        try { (void) a.ec.shrink_hbm_by(1, a.st, &b.ec, b.st); } catch (const std::runtime_error &) { ++threw; }
        check(threw >= 3 && a.ec.active_hbm_bytes() == before, "rank 0 without its peer, rank 1 alone, two cards that differ: refused");
        G9_CK(hipStreamSynchronize(a.st));
    }
    ExpProfile p;
    check(exp_profile_read(prof, p) == ExpProfileRead::ok && (int) p.score.size() == G_NL && p.score[1][69] > p.score[1][60], "the profile was saved on destruction");

    unsetenv("G9_EXP_ELASTIC");
    {   // a warm start
        const std::string bytes = slurp(prof);
        {
            Card a, b;
            load(a, nullptr, 0);
            const std::vector<int> n = a.ec.hbm_counts();
            remove(prof.c_str());   // rank 1 must go by what rank 0 read
            load(b, &n, -1);
            bool hot = true, same = true;
            for (int il = 0; il < G_NL; ++il) {
                for (int e = 60; e < 70; ++e) hot &= a.in_hbm(il, e);
                for (int e = 0; e < G_NE; ++e) same &= a.in_hbm(il, e) == b.in_hbm(il, e);
            }
            check(hot && a.intact(f), "the hottest experts are in HBM2 from the start");
            check(same && b.intact(f), "rank 1 holds the same ones");
        }
        check(slurp(prof).empty(), "no lookups: no profile written");
        spit(prof, bytes);
    }
    spit(prof, slurp(prof).substr(0, 100));
    { Card c; load(c, nullptr, -1); check(c.intact(f) && c.in_hbm(0, 0) && !c.in_hbm(0, 65), "a damaged profile: a cold start"); }
    remove(prof.c_str());
    remove(model.c_str());
}
#endif

int main(int argc, char ** argv) {
    const std::string base = (argc > 1 ? argv[1] : "test_exp_cache_elastic") + std::string(".scratch");   // files made and removed here
    test_cfg();
    test_profile(base);
    test_counts();
    test_placement();
    test_chunks();
    printf("row splits of N cards\n");
    test_ranks(4);
    test_ranks(8);
#ifdef G9_EXP_CACHE_GPU_TEST
    test_card(base);
    test_cards(base);
#endif
    printf(g_fail ? "%d FAILED\n" : "all ok\n", g_fail);
    return g_fail != 0;
}
