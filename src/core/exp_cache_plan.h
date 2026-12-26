// ExpCache's host-only half: settings, frequency profile files, HBM2 slot allocation and the elastic shrink / grow plans.
// Plain C++17 (no HIP, no ggml), so tests/test_exp_cache_elastic.cpp checks all of it without a card.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <queue>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace g9 {

// ---- settings ----

struct ExpCacheCfg {
    double pct = -1.0;        // G9_EXP_CACHE_PCT (0..100): explicit % of experts/layer kept in HBM2
    double hbm_gb = -1.0;     // G9_EXP_CACHE_GB: explicit per-card GiB budget for HBM2 expert slab
    bool auto_fit = false;    // G9_EXP_CACHE=1|auto: fill the free HBM2 with experts; G9_EXP_CACHE=0|off: no cache, whatever the others say
    int promote_every = 16;   // G9_EXP_PROMOTE: decode tokens between LFU promotion checks (0 = static)
    int max_swaps = 16;       // G9_EXP_MAX_SWAPS: max expert swaps per promotion cycle across all layers
    int stats = 0;            // G9_EXP_STATS=1: log hit rate and swap stats on destruction; 2: and a line per layer
    std::string profile;      // G9_EXP_PROFILE: expert frequency profile, read by load() and written on destruction
    bool profile_save = true;     // G9_EXP_PROFILE_SAVE=0: never write it
    bool profile_weight = true;   // G9_EXP_PROFILE_WEIGHT=0: the same HBM2 share for every layer even with a profile
    bool elastic = false;     // G9_EXP_ELASTIC=1: HBM2 experts in releasable chunks, with pinned room for all that may leave
    double elastic_gb = -1.0; // G9_EXP_ELASTIC_GB: pinned room for only this many GiB a card of evictions (> 0 turns elastic on)
    bool enabled() const { return pct >= 0.0 || hbm_gb >= 0.0 || auto_fit; }
};

// the settings from `get` (getenv, or a test's table)
inline ExpCacheCfg exp_cache_cfg_from(const std::function<const char * (const char *)> & get) {
    ExpCacheCfg c;
    auto env = [&](const char * name) { const char * e = get(name); return e && *e ? e : nullptr; };
    if (const char * e = env("G9_EXP_CACHE_PCT")) c.pct = std::max(0.0, std::min(100.0, atof(e)));
    if (const char * e = env("G9_EXP_CACHE_GB")) c.hbm_gb = std::max(0.0, atof(e));
    if (const char * e = env("G9_EXP_PROMOTE")) c.promote_every = std::max(0, atoi(e));
    if (const char * e = env("G9_EXP_MAX_SWAPS")) c.max_swaps = std::max(1, std::min(64, atoi(e)));
    if (const char * e = env("G9_EXP_STATS")) c.stats = std::max(0, atoi(e));
    if (const char * e = env("G9_EXP_PROFILE")) c.profile = e;
    if (const char * e = env("G9_EXP_PROFILE_SAVE")) c.profile_save = atoi(e) != 0;
    if (const char * e = env("G9_EXP_PROFILE_WEIGHT")) c.profile_weight = atoi(e) != 0;
    if (const char * e = env("G9_EXP_ELASTIC_GB"); e && atof(e) > 0.0) { c.elastic_gb = atof(e); c.elastic = true; }
    if (const char * e = env("G9_EXP_ELASTIC")) c.elastic = atoi(e) != 0;   // an explicit 0 wins over _GB
    if (const char * e = env("G9_EXP_CACHE")) {
        c.auto_fit = (strcmp(e, "auto") == 0 || strcmp(e, "AUTO") == 0 || atoi(e) != 0);
        char * end = nullptr;
        const bool zero = strtol(e, &end, 10) == 0 && end != e && !*end;
        if (zero || strcmp(e, "off") == 0 || strcmp(e, "OFF") == 0) {   // an explicit off wins over every other variable
            c.pct = c.hbm_gb = c.elastic_gb = -1.0;
            c.elastic = false;
            c.profile.clear();
        }
    }
    if (!c.elastic) c.elastic_gb = -1.0;
    return c;
}

// ---- frequency profile files ----
// Little-endian: "G9EXPROF", u32 version, u32 layers; a layer: i32 layer_idx, i32 ne, float score[ne]; then the u64 FNV-1a
// hash of everything before it.

struct ExpProfile {
    std::vector<int> layer_idx;
    std::vector<std::vector<float>> score;   // [layer][expert]: decaying LFU scores
};

enum class ExpProfileRead { ok, missing, bad };

constexpr char EXP_PROFILE_MAGIC[9] = "G9EXPROF";
constexpr uint32_t EXP_PROFILE_VERSION = 1;

inline uint64_t exp_fnv1a(const char * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t) p[i]) * 1099511628211ull;
    return h;
}

// Atomic: written to path + ".tmp", then renamed. An existing file that is not a profile is never replaced (a mistyped path
// may name a model). false: *why says what failed.
inline bool exp_profile_write(const std::string & path, const ExpProfile & p, std::string * why = nullptr) {
    auto fail = [&](const std::string & w) { if (why) *why = w; return false; };
    if (path.empty()) return fail("no path");
    if (p.layer_idx.size() != p.score.size()) return fail("inconsistent profile");
    if (FILE * f = fopen(path.c_str(), "rb")) {
        char m[8];
        const size_t n = fread(m, 1, sizeof m, f);
        fclose(f);
        if (n != 0 && (n != sizeof m || memcmp(m, EXP_PROFILE_MAGIC, sizeof m) != 0))
            return fail("the file exists and is not an expert profile: not replaced");
    }
    std::string b(EXP_PROFILE_MAGIC, 8);
    auto put = [&](const void * v, size_t n) { b.append((const char *) v, n); };
    const uint32_t version = EXP_PROFILE_VERSION, nl = (uint32_t) p.score.size();
    put(&version, 4);
    put(&nl, 4);
    for (size_t i = 0; i < p.score.size(); ++i) {
        const int32_t il = p.layer_idx[i], ne = (int32_t) p.score[i].size();
        put(&il, 4);
        put(&ne, 4);
        put(p.score[i].data(), p.score[i].size() * sizeof(float));
    }
    const uint64_t h = exp_fnv1a(b.data(), b.size());
    put(&h, 8);

    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return fail("cannot write " + tmp);
    bool ok = fwrite(b.data(), 1, b.size(), f) == b.size();
    ok = (fflush(f) == 0) && ok;
    ok = (fclose(f) == 0) && ok;
    if (ok && rename(tmp.c_str(), path.c_str()) == 0) return true;
    remove(tmp.c_str());
    return fail(ok ? "cannot rename " + tmp : "cannot write " + tmp);
}

inline ExpProfileRead exp_profile_read(const std::string & path, ExpProfile & out, std::string * why = nullptr) {
    auto bad = [&](const char * w) { if (why) *why = w; return ExpProfileRead::bad; };
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { if (why) *why = "no such file"; return ExpProfileRead::missing; }
    std::string b(16, '\0');
    if (fread(&b[0], 1, 16, f) != 16 || memcmp(b.data(), EXP_PROFILE_MAGIC, 8) != 0) { fclose(f); return bad("not an expert profile"); }
    char buf[65536];
    for (size_t n; b.size() < (256u << 20) && (n = fread(buf, 1, sizeof buf, f)) > 0;) b.append(buf, n);
    fclose(f);

    uint32_t version = 0, nl = 0;
    memcpy(&version, b.data() + 8, 4);
    memcpy(&nl, b.data() + 12, 4);
    if (version != EXP_PROFILE_VERSION) return bad("written by another version");
    if (b.size() < 24) return bad("truncated");
    const size_t end = b.size() - 8;
    uint64_t h = 0;
    memcpy(&h, b.data() + end, 8);
    if (h != exp_fnv1a(b.data(), end)) return bad("truncated or corrupted");
    ExpProfile p;
    size_t at = 16;
    for (uint32_t i = 0; i < nl; ++i) {
        int32_t il = 0, ne = 0;
        if (end - at < 8) return bad("truncated");
        memcpy(&il, b.data() + at, 4);
        memcpy(&ne, b.data() + at + 4, 4);
        at += 8;
        if (ne < 0 || (end - at) / sizeof(float) < (size_t) ne) return bad("truncated");
        std::vector<float> s((size_t) ne);
        if (ne) memcpy(s.data(), b.data() + at, s.size() * sizeof(float));
        at += s.size() * sizeof(float);
        for (float v : s) if (!std::isfinite(v) || v < 0.0f) return bad("a score is not a count");
        p.layer_idx.push_back(il);
        p.score.push_back(std::move(s));
    }
    if (at != end) return bad("trailing data");
    out = std::move(p);
    return ExpProfileRead::ok;
}

// "" when the profile has exactly these layers and expert counts, else why not
inline std::string exp_profile_mismatch(const ExpProfile & p, const std::vector<int> & layer_idx, const std::vector<int> & ne) {
    if (p.score.size() != ne.size())
        return "it has " + std::to_string(p.score.size()) + " layers, the model " + std::to_string(ne.size());
    for (size_t i = 0; i < ne.size(); ++i) {
        if (p.layer_idx[i] != layer_idx[i])
            return "its layer " + std::to_string(p.layer_idx[i]) + " is the model's layer " + std::to_string(layer_idx[i]);
        if ((int) p.score[i].size() != ne[i])
            return "layer " + std::to_string(layer_idx[i]) + " has " + std::to_string(p.score[i].size()) + " experts, the model " +
                   std::to_string(ne[i]);
    }
    return "";
}

// ---- which experts, and how many a layer ----

// experts by falling score; ties by index, so that without a profile it is 0, 1, 2, ...
inline std::vector<int> exp_hot_order(const std::vector<float> & score) {
    std::vector<int> o(score.size());
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return score[a] > score[b]; });
    return o;
}

// HBM2 experts a layer by the profile's skew: every layer gets `floor_frac` of the average count, then each further slot goes
// where it adds the most expected hits a byte. Every layer routes the same number of lookups a token, so its scores are taken
// as shares of its own sum; a fifth of the weight is spread evenly, as a profile is a short sample. A layer whose lookups are
// spread out ends up with more slots than one that keeps hitting a few experts. sum(count * slot_bytes) <= budget.
inline std::vector<int> exp_weighted_counts(const std::vector<int> & ne, const std::vector<size_t> & slot_bytes,
                                            const std::vector<std::vector<float>> & score, size_t budget, double floor_frac = 0.25) {
    const size_t nl = ne.size();
    double total = 0.0, avg = 0.0;
    for (size_t i = 0; i < nl; ++i) total += (double) ne[i] * (double) slot_bytes[i];
    const double frac = total > 0.0 ? std::min(1.0, (double) budget / total) : 0.0;
    std::vector<int> n(nl);
    for (size_t i = 0; i < nl; ++i) { n[i] = (int) std::floor(ne[i] * frac); avg += (double) n[i] / (double) nl; }
    size_t used = 0;
    std::vector<std::vector<double>> share(nl);   // falling
    using Item = std::tuple<double, double, int>;   // hits a byte, -(fill), -(layer): the largest first
    std::priority_queue<Item> q;
    auto push = [&](size_t i) {
        if (n[i] < ne[i]) q.push(Item{share[i][(size_t) n[i]] / (double) slot_bytes[i], -(double) n[i] / ne[i], -(int) i});
    };
    for (size_t i = 0; i < nl; ++i) {
        n[i] = std::min(n[i], (int) std::ceil(floor_frac * avg));   // never above the uniform count, so the floors fit the budget
        used += (size_t) n[i] * slot_bytes[i];
        double sum = 0.0;
        for (float v : score[i]) sum += v;
        for (float v : score[i]) share[i].push_back(sum > 0.0 ? 0.8 * v / sum + 0.2 / ne[i] : 1.0 / ne[i]);
        std::sort(share[i].begin(), share[i].end(), std::greater<double>());
        push(i);
    }
    while (!q.empty()) {
        const size_t i = (size_t) -std::get<2>(q.top());
        q.pop();
        if (slot_bytes[i] > budget - used) continue;   // no room for this layer's size; a smaller one may still fit
        used += slot_bytes[i];
        ++n[i];
        push(i);
    }
    return n;
}

// ---- elastic chunks ----
// A layer's HBM2 slots 0 .. n_hbm - 1 are cut into chunks, one device allocation each; only the last one is ever freed, and new
// ones go behind it, so slot numbers never change.

constexpr size_t EXP_CHUNK_ALIGN = 2ull << 20;    // allocation sizes: whole 2 MiB, so that the bytes counted are the bytes freed
constexpr size_t EXP_CHUNK_MAX = 32ull << 20;

inline size_t exp_chunk_bytes(int slots, size_t slot_bytes) {
    return ((size_t) slots * slot_bytes + EXP_CHUNK_ALIGN - 1) / EXP_CHUNK_ALIGN * EXP_CHUNK_ALIGN;
}

// slots of a full chunk: 16 .. 32 MiB (at least one slot), the count that wastes least to the rounding
inline int exp_chunk_slots(size_t slot_bytes) {
    const int hi = (int) std::max<size_t>(1, EXP_CHUNK_MAX / slot_bytes), lo = (int) std::max<size_t>(1, EXP_CHUNK_MAX / 2 / slot_bytes);
    int best = hi;
    double waste = 1e300;
    for (int k = hi; k >= lo; --k) {
        const double w = (double) (exp_chunk_bytes(k, slot_bytes) - (size_t) k * slot_bytes) / k;
        if (w < waste) { waste = w; best = k; }
    }
    return best;
}

// the most a layer of ne experts can lose to the rounding of its chunks
inline size_t exp_chunk_slack(int ne, size_t slot_bytes, int per) {
    return (size_t) (ne / per) * (exp_chunk_bytes(per, slot_bytes) - (size_t) per * slot_bytes) + EXP_CHUNK_ALIGN;
}

// the smallest chunk worth an allocation, unless it is all that is left
inline int exp_chunk_min(int per) { return std::max(1, per / 4); }

inline std::vector<int> exp_split_chunks(int n, int per) {
    std::vector<int> c;
    while (n > 0) {
        int k = std::min(per, n);
        if (n - k < exp_chunk_min(per)) k = n;   // a sliver joins the chunk before it
        c.push_back(k);
        n -= k;
    }
    return c;
}

struct ExpMove { int e, from, to; };   // expert e's home as in ExpSlots::loc

// Where one layer's experts are. An expert is in exactly one place: an HBM2 slot or a GTT slot.
struct ExpSlots {
    int ne = 0;
    int n_hbm = 0;              // experts resident in HBM2
    int gtt_cap = 0;            // GTT slots allocated
    std::vector<int> loc;       // loc[e] >= 0: HBM2 slot index; loc[e] < 0: -(gtt_slot + 1)
    std::vector<int> gfree;     // free GTT slots; one is left for swaps whenever experts are on both sides
    std::vector<int> chunks;    // slots of each HBM2 allocation, in slot order (not elastic: one, inside the shared slab)
    int n_gtt() const { return ne - n_hbm; }

    // The first nh experts of `order` go to HBM2 slots 0 .. nh - 1, the rest to GTT slots 0 .. per 0: not elastic. `spill`:
    // HBM2 slots that may leave later and need GTT room (elastic).
    void place(const std::vector<int> & order, int nh, int per, int spill) {
        ne = (int) order.size();
        n_hbm = std::max(0, std::min(ne, nh));
        spill = per > 0 ? std::max(0, std::min(n_hbm, spill)) : 0;
        const bool spare = n_hbm > 0 && (n_gtt() > 0 || spill > 0);
        gtt_cap = std::min(ne, n_gtt() + spill + (spare ? 1 : 0));
        loc.assign((size_t) ne, 0);
        for (int i = 0; i < ne; ++i) loc[(size_t) order[(size_t) i]] = i < n_hbm ? i : -(i - n_hbm + 1);
        gfree.clear();
        for (int g = gtt_cap - 1; g >= n_gtt(); --g) gfree.push_back(g);
        chunks.clear();
        if (per > 0) chunks = exp_split_chunks(n_hbm, per);
        else if (n_hbm > 0) chunks.push_back(n_hbm);
    }

    // hot (in HBM2) and cold (in GTT) trade places through a free GTT slot: hslot -> sslot, then gslot -> hslot. false: they
    // are not on those sides, or no slot is free; nothing changed.
    bool swap(int hot, int cold, int & hslot, int & gslot, int & sslot) {
        hslot = loc[(size_t) hot];
        gslot = -loc[(size_t) cold] - 1;
        if (hslot < 0 || gslot < 0 || gfree.empty()) return false;
        sslot = gfree.back();
        gfree.back() = gslot;
        loc[(size_t) hot] = -(sslot + 1);
        loc[(size_t) cold] = hslot;
        return true;
    }

    int tail_slots(int n_chunks) const {
        int k = 0;
        for (int i = 0; i < n_chunks; ++i) k += chunks[chunks.size() - 1 - (size_t) i];
        return k;
    }
    // whether GTT has room for the k slots of the last chunks, and a slot for swaps after that
    bool can_evict(int k) const { return k <= n_hbm && (int) gfree.size() >= k + (k < n_hbm ? 1 : 0); }

    // Gives up the last n_chunks chunks: the layer's coldest experts go to GTT, then hotter ones that sat in those chunks move
    // into the slots this freed below. In this order the copies overwrite nothing still needed. Every expert moves at most once.
    std::vector<ExpMove> pop_chunks(int n_chunks, const std::vector<float> & score) {
        std::vector<ExpMove> mv;
        if (n_chunks <= 0 || n_chunks > (int) chunks.size()) return mv;
        const int k = tail_slots(n_chunks), keep = n_hbm - k;
        if (!can_evict(k)) return mv;
        std::vector<int> res;
        for (int e = 0; e < ne; ++e) if (loc[(size_t) e] >= 0) res.push_back(e);
        std::sort(res.begin(), res.end(), [&](int a, int b) {
            const bool ta = loc[(size_t) a] < keep, tb = loc[(size_t) b] < keep;   // ties: one already in the tail needs no second copy
            return std::make_tuple(score[(size_t) a], ta, -a) < std::make_tuple(score[(size_t) b], tb, -b);
        });
        std::vector<int> holes;
        for (int i = 0; i < k; ++i) {
            const int e = res[(size_t) i], from = loc[(size_t) e], g = gfree.back();
            gfree.pop_back();
            if (from < keep) holes.push_back(from);
            loc[(size_t) e] = -(g + 1);
            mv.push_back(ExpMove{e, from, -(g + 1)});
        }
        for (size_t i = (size_t) k; i < res.size(); ++i) {
            const int e = res[i], from = loc[(size_t) e];
            if (from < keep) continue;
            loc[(size_t) e] = holes.back();
            holes.pop_back();
            mv.push_back(ExpMove{e, from, loc[(size_t) e]});
        }
        n_hbm = keep;
        chunks.resize(chunks.size() - (size_t) n_chunks);
        return mv;
    }

    // Adds chunks of these sizes: the hottest experts in GTT take their slots.
    std::vector<ExpMove> push_chunks(const std::vector<int> & sizes, const std::vector<float> & score) {
        std::vector<ExpMove> mv;
        const int k = std::accumulate(sizes.begin(), sizes.end(), 0);
        if (k <= 0 || k > n_gtt()) return mv;
        std::vector<int> cold;
        for (int e = 0; e < ne; ++e) if (loc[(size_t) e] < 0) cold.push_back(e);
        std::stable_sort(cold.begin(), cold.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
        for (int i = 0; i < k; ++i) {
            const int e = cold[(size_t) i], from = loc[(size_t) e];
            loc[(size_t) e] = n_hbm + i;
            gfree.push_back(-from - 1);
            mv.push_back(ExpMove{e, from, n_hbm + i});
        }
        n_hbm += k;
        chunks.insert(chunks.end(), sizes.begin(), sizes.end());
        return mv;
    }

    bool same(const ExpSlots & o) const {
        return ne == o.ne && n_hbm == o.n_hbm && gtt_cap == o.gtt_cap && loc == o.loc && gfree == o.gfree && chunks == o.chunks;
    }
};

// one layer as the plans see it
struct ExpPlanLayer {
    const ExpSlots * s = nullptr;
    const std::vector<float> * score = nullptr;
    size_t slot_bytes = 0;
    int per = 1;    // slots of a full chunk
};

// How many of its last chunks each layer gives up so that `need` bytes come free (less when GTT has no room for more). The next
// chunk is the one whose experts are used least a byte, ties: from the layer with the largest part in HBM2. A layer is taken
// below a quarter of the average count only when no other can give.
inline std::vector<int> exp_plan_shrink(const std::vector<ExpPlanLayer> & L, size_t need, size_t * freed = nullptr) {
    std::vector<int> take(L.size(), 0), gone(L.size(), 0);
    std::vector<std::vector<double>> sum(L.size());   // sum[i][k]: the k coldest resident scores
    double avg = 0.0;
    for (size_t i = 0; i < L.size(); ++i) {
        const ExpSlots & s = *L[i].s;
        avg += (double) s.n_hbm / (double) L.size();
        std::vector<float> r;
        for (int e = 0; e < s.ne; ++e) if (s.loc[(size_t) e] >= 0) r.push_back((*L[i].score)[(size_t) e]);
        std::sort(r.begin(), r.end());
        sum[i].push_back(0.0);
        for (float v : r) sum[i].push_back(sum[i].back() + v);
    }
    size_t got = 0;
    while (got < need) {
        using Key = std::tuple<bool, double, double, size_t>;
        Key best{};
        int bk = 0;
        for (size_t i = 0; i < L.size(); ++i) {
            const ExpSlots & s = *L[i].s;
            if (take[i] >= (int) s.chunks.size()) continue;
            const int k = s.chunks[s.chunks.size() - 1 - (size_t) take[i]], left = s.n_hbm - gone[i] - k;
            if (!s.can_evict(gone[i] + k)) continue;
            const double cost = (sum[i][(size_t) (gone[i] + k)] - sum[i][(size_t) gone[i]]) / (double) exp_chunk_bytes(k, L[i].slot_bytes);
            const Key key{left < 0.25 * avg, cost, -(double) (s.n_hbm - gone[i]) / s.ne, i};
            if (!bk || key < best) { best = key; bk = k; }
        }
        if (!bk) break;
        const size_t i = std::get<3>(best);
        ++take[i];
        gone[i] += bk;
        got += exp_chunk_bytes(bk, L[i].slot_bytes);
    }
    if (freed) *freed = got;
    return take;
}

struct ExpGrow { int li, slots; };   // a new chunk for layer li

// New chunks within `room` bytes, in the order to allocate them: the next one goes where the hottest experts outside HBM2 are used
// most a byte, ties: to the layer with the smallest part in HBM2.
inline std::vector<ExpGrow> exp_plan_grow(const std::vector<ExpPlanLayer> & L, size_t room) {
    std::vector<ExpGrow> plan;
    std::vector<int> add(L.size(), 0);
    std::vector<std::vector<double>> sum(L.size());   // sum[i][k]: the k hottest scores in GTT
    for (size_t i = 0; i < L.size(); ++i) {
        const ExpSlots & s = *L[i].s;
        std::vector<float> r;
        for (int e = 0; e < s.ne; ++e) if (s.loc[(size_t) e] < 0) r.push_back((*L[i].score)[(size_t) e]);
        std::sort(r.begin(), r.end(), std::greater<float>());
        sum[i].push_back(0.0);
        for (float v : r) sum[i].push_back(sum[i].back() + v);
    }
    for (;;) {
        using Key = std::tuple<double, double, size_t>;
        Key best{};
        int bk = 0;
        for (size_t i = 0; i < L.size(); ++i) {
            const ExpSlots & s = *L[i].s;
            const int left = s.n_gtt() - add[i];
            const size_t fits = room / EXP_CHUNK_ALIGN * EXP_CHUNK_ALIGN / L[i].slot_bytes;
            const int k = (int) std::min<size_t>((size_t) std::min(left, L[i].per), fits);
            if (k < 1 || k < std::min(left, exp_chunk_min(L[i].per))) continue;
            const double gain = (sum[i][(size_t) (add[i] + k)] - sum[i][(size_t) add[i]]) / (double) exp_chunk_bytes(k, L[i].slot_bytes);
            const Key key{-gain, (double) (s.n_hbm + add[i]) / s.ne, i};
            if (!bk || key < best) { best = key; bk = k; }
        }
        if (!bk) break;
        const size_t i = std::get<2>(best);
        plan.push_back(ExpGrow{(int) i, bk});
        add[i] += bk;
        room -= exp_chunk_bytes(bk, L[i].slot_bytes);
    }
    return plan;
}

// HBM2 slots of each layer that get GTT room to leave: all of them, or with G9_EXP_ELASTIC_GB an even cut of whole chunks that
// adds up to `bytes` (or everything, when that is less)
inline std::vector<int> exp_elastic_spill(const std::vector<int> & ne, const std::vector<int> & n_hbm, const std::vector<size_t> & slot_bytes,
                                          const std::vector<int> & per, double elastic_gb) {
    if (elastic_gb < 0.0) return n_hbm;
    std::vector<ExpSlots> s(ne.size());
    std::vector<std::vector<float>> zero(ne.size());
    std::vector<ExpPlanLayer> L(ne.size());
    for (size_t i = 0; i < ne.size(); ++i) {
        zero[i].assign((size_t) ne[i], 0.0f);
        s[i].place(exp_hot_order(zero[i]), n_hbm[i], per[i], n_hbm[i]);
        L[i] = ExpPlanLayer{&s[i], &zero[i], slot_bytes[i], per[i]};
    }
    const std::vector<int> take = exp_plan_shrink(L, (size_t) std::min(elastic_gb * (double) (1ull << 30), 1e18));
    std::vector<int> r(ne.size());
    for (size_t i = 0; i < ne.size(); ++i) r[i] = s[i].tail_slots(take[i]);
    return r;
}

} // namespace g9
