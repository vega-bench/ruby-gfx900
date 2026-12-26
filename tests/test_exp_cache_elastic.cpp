// The MoE expert cache: settings, frequency profiles, HBM2 slots a layer, elastic chunks (src/core/exp_cache_plan.h), and on a
// card the ExpCache itself (src/core/exp_cache.hip).
//
//   test_exp_cache_elastic            no model file: it writes a small random GGUF for the card part
//
// CPU only, without ROCm:  g++ -std=c++17 -Wall -Wextra -Isrc/core tests/test_exp_cache_elastic.cpp -o test_exp_cache_elastic
// The CMake target defines G9_EXP_CACHE_GPU_TEST and links g9core: the same checks, then the card part on device 0 (SKIP without a
// card). Its row split is two caches on the one card. It needs about 700 MiB of VRAM and as much pinned memory.
#include "exp_cache_plan.h"
#include <map>
#include <random>
#ifdef G9_EXP_CACHE_GPU_TEST
#include "exp_cache.h"
#include "ggml.h"
#include "gguf.h"
#include "repack.h"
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

#ifdef G9_EXP_CACHE_GPU_TEST
constexpr int G_NL = 3, G_NE = 96, G_K = 1024, G_N = 256;

static std::string gname(int il, int m) { return "blk." + std::to_string(il) + (m == 0 ? ".ffn_gate_exps.weight" : m == 1 ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight"); }

static void write_model(const std::string & path) {
    const size_t mat = ggml_row_size(GGML_TYPE_Q8_0, G_K) * G_N * G_NE;
    ggml_context * c = ggml_init({(mat + 4096) * G_NL * 3 + (1u << 20), nullptr, false});
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "g9-exp-cache-test");
    std::mt19937 r(3);
    for (int il = 0; il < G_NL; ++il)
        for (int m = 0; m < 3; ++m) {
            ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, G_K, G_N, G_NE);
            ggml_set_name(t, gname(il, m).c_str());
            uint32_t * d = (uint32_t *) t->data;
            for (size_t i = 0; i < ggml_nbytes(t) / 4; ++i) d[i] = r();
            gguf_add_tensor(g, t);
        }
    if (!gguf_write_to_file(g, path.c_str(), false)) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    gguf_free(g);
    ggml_free(c);
}

// a cache with its weights: what a model holds of it
struct Card {
    Weights w;
    ExpCache ec;
    hipStream_t st = nullptr;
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
                v4_pack(L, f.data(t), want.data());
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

static void test_card(const std::string & dir) {
    printf("card\n");
    int nd = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) { printf("  SKIP no card\n"); return; }
    G9_CK(hipSetDevice(0));
    const std::string model = dir + ".gguf", prof = dir + ".prof";
    remove(prof.c_str());
    write_model(model);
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
#ifdef G9_EXP_CACHE_GPU_TEST
    test_card(base);
#endif
    printf(g_fail ? "%d FAILED\n" : "all ok\n", g_fail);
    return g_fail != 0;
}
