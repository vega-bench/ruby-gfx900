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
    bool async_swap = true;   // G9_EXP_ASYNC=1 (default 1): overlap promotion H2D/D2H on a dedicated copy stream
    bool lookahead = false;   // G9_EXP_LOOKAHEAD=1: prefetch predicted cold experts onto copy_st_ into dedicated HBM2 slots
    int lookahead_slots = 4;  // G9_EXP_LOOKAHEAD_SLOTS: dedicated HBM2 prefetch slots per active layer window (1..32)
    bool cpu_tier = false;    // G9_CPU_TIER=1: execute cold expert misses on host CPU OpenMP pool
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
    if (const char * e = env("G9_EXP_ASYNC")) c.async_swap = atoi(e) != 0;
    if (const char * e = env("G9_EXP_LOOKAHEAD")) c.lookahead = atoi(e) != 0;
    if (const char * e = env("G9_EXP_LOOKAHEAD_SLOTS")) c.lookahead_slots = std::max(1, std::min(32, atoi(e)));
    if (const char * e = env("G9_CPU_TIER")) c.cpu_tier = atoi(e) != 0;
    if (const char * e = env("G9_EXP_CACHE")) {
        c.auto_fit = (strcmp(e, "auto") == 0 || strcmp(e, "AUTO") == 0 || atoi(e) != 0);
        char * end = nullptr;
        const bool zero = strtol(e, &end, 10) == 0 && end != e && !*end;
        if (zero || strcmp(e, "off") == 0 || strcmp(e, "OFF") == 0) {   // an explicit off wins over every other variable
            c.pct = c.hbm_gb = c.elastic_gb = -1.0;
            c.elastic = false;
            c.lookahead = false;
            c.profile.clear();
        }
    }
    if (!c.elastic) c.elastic_gb = -1.0;
    return c;
}

// ---- NemoChonk HBM2-only self-speculation ("Resident-Expert Drafting") + Oracle Prefetch + Tail Pruning ----

struct NemoHbmDraftCfg {
    bool enabled = false;        // G9_NEMO_HBM_DRAFT=1 (opt-in default 0)
    int draft_k = 6;             // G9_NEMO_HBM_DRAFT_K (default 6, range 1..15)
    int hbm_topk = 0;            // G9_NEMO_HBM_TOPK (default 0 = full model top-K; >0 caps draft top-K)
    bool oracle_prefetch = true; // G9_NEMO_ORACLE_PREFETCH (default 1 when HBM_DRAFT=1)
    int oracle_slots = 48;       // G9_NEMO_ORACLE_SLOTS (default 48, range 0..128)
    float prune_thresh = 0.0f;   // G9_NEMO_PRUNE_THRESH (default 0.0f; >0 zeros routed experts with norm weight < thresh)
};

inline NemoHbmDraftCfg nemo_hbm_draft_cfg_from(const std::function<const char * (const char *)> & get) {
    NemoHbmDraftCfg c;
    auto env = [&](const char * name) { const char * e = get(name); return e && *e ? e : nullptr; };
    if (const char * e = env("G9_NEMO_HBM_DRAFT")) c.enabled = atoi(e) != 0;
    if (const char * e = env("G9_NEMO_HBM_DRAFT_K")) c.draft_k = std::max(1, std::min(15, atoi(e)));
    if (const char * e = env("G9_NEMO_HBM_TOPK")) c.hbm_topk = std::max(0, atoi(e));
    c.oracle_prefetch = c.enabled;
    if (const char * e = env("G9_NEMO_ORACLE_PREFETCH")) c.oracle_prefetch = atoi(e) != 0;
    if (const char * e = env("G9_NEMO_ORACLE_SLOTS")) c.oracle_slots = std::max(0, std::min(128, atoi(e)));
    if (const char * e = env("G9_NEMO_PRUNE_THRESH")) {
        const float v = (float) atof(e);
        c.prune_thresh = (std::isfinite(v) && v > 0.0f) ? std::min(0.99f, v) : 0.0f;
    }
    return c;
}

// Oracle prefetch candidate selected from true unmasked draft-burst routing.
struct ExpOracleReq {
    int layer_idx = 0;
    int expert_id = -1;
    int count = 0;       // appearances across draft steps
    int first_step = 0;  // earliest draft step (0 = committed tok0, guaranteed verified)
};

// Deduplicate and prioritize cold experts recorded across draft steps for async oracle prefetch.
// `step_ids` holds `n_steps * n_layers * top_k` expert IDs (stride per step = n_layers * top_k; negative IDs ignored).
// Prioritizes multi-step cold experts first (most verify_n reads saved per DMA), then earliest step, then forward layer order.
inline std::vector<ExpOracleReq> exp_oracle_select(const int * step_ids, int n_steps, int n_layers, int top_k,
                                                   const std::vector<int> & layer_indices,
                                                   const std::function<bool(int layer_idx, int expert_id)> & is_cold,
                                                   int max_slots) {
    std::vector<ExpOracleReq> out;
    if (!step_ids || n_steps <= 0 || n_layers <= 0 || top_k <= 0 || max_slots <= 0 ||
        (int) layer_indices.size() != n_layers) return out;

    std::vector<ExpOracleReq> uniq;
    uniq.reserve((size_t) std::min(n_steps * n_layers * top_k, 1024));
    for (int s = 0; s < n_steps; ++s) {
        const int * s_base = step_ids + (size_t) s * (size_t) n_layers * (size_t) top_k;
        for (int k = 0; k < top_k; ++k) {
            for (int li = 0; li < n_layers; ++li) {
                const int e = s_base[(size_t) li * (size_t) top_k + (size_t) k];
                if (e < 0) continue;
                const int layer_idx = layer_indices[(size_t) li];
                if (is_cold && !is_cold(layer_idx, e)) continue;
                int found = -1;
                for (size_t i = 0; i < uniq.size(); ++i) {
                    if (uniq[i].layer_idx == layer_idx && uniq[i].expert_id == e) { found = (int) i; break; }
                }
                if (found >= 0) {
                    ++uniq[(size_t) found].count;
                } else {
                    uniq.push_back(ExpOracleReq{layer_idx, e, 1, s});
                }
            }
        }
    }
    std::stable_sort(uniq.begin(), uniq.end(), [](const ExpOracleReq & a, const ExpOracleReq & b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.first_step != b.first_step) return a.first_step < b.first_step;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_id < b.expert_id;
    });
    if ((int) uniq.size() > max_slots) uniq.resize((size_t) max_slots);
    return uniq;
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

// ---- online cross-layer Markov routing predictor (zero VRAM, O(1) update) ----
// Tracks the top-M decaying co-occurring successor experts in layer (l+1) for each active expert in layer l.
// Any MoE model can predict next-layer cold experts immediately without extra router weight matrices.
class ExpTransitionPredictor {
public:
    static constexpr int kTopTrack = 16;

    ExpTransitionPredictor() = default;
    ExpTransitionPredictor(int n_layers, int n_experts, float decay = 0.96f) { init(n_layers, n_experts, decay); }

    void init(int n_layers, int n_experts, float decay = 0.96f) {
        n_layers_ = std::max(0, n_layers);
        n_experts_ = std::max(0, n_experts);
        decay_ = std::max(0.5f, std::min(0.9999f, decay));
        const size_t n_trans = n_layers_ > 1 ? (size_t) (n_layers_ - 1) * (size_t) n_experts_ : 0;
        table_.assign(n_trans, Row{});
        prev_ids_.clear();
        prev_li_ = -1;
        obs_count_ = 0;
    }

    void reset() {
        for (Row & r : table_) r = Row{};
        prev_ids_.clear();
        prev_li_ = -1;
        obs_count_ = 0;
    }

    bool active() const { return n_layers_ > 1 && n_experts_ > 0; }
    int n_layers() const { return n_layers_; }
    int n_experts() const { return n_experts_; }
    uint64_t observations() const { return obs_count_; }
    size_t memory_bytes() const { return table_.size() * sizeof(Row); }

    // O(1) per (src, dst) pair: updates P(e_{src_li + 1} | e_{src_li}) from co-occurring active experts.
    void observe(int src_li, const int * src_ids, int n_src, const int * dst_ids, int n_dst) {
        if (!active() || src_li < 0 || src_li >= n_layers_ - 1 || !src_ids || !dst_ids || n_src <= 0 || n_dst <= 0) return;
        const size_t base = (size_t) src_li * (size_t) n_experts_;
        for (int i = 0; i < n_src; ++i) {
            const int s = src_ids[i];
            if (s < 0 || s >= n_experts_) continue;
            Row & row = table_[base + (size_t) s];
            // Decay existing entries once per visit to source expert s so the table adapts to domain/topic shifts.
            for (int m = 0; m < kTopTrack; ++m) {
                if (row.dst[m] >= 0) {
                    row.w[m] *= decay_;
                    if (row.w[m] < 1e-4f) { row.dst[m] = -1; row.w[m] = 0.0f; }
                }
            }
            for (int j = 0; j < n_dst; ++j) {
                const int d = dst_ids[j];
                if (d < 0 || d >= n_experts_) continue;
                int hit = -1, empty = -1, min_i = 0;
                float min_w = row.w[0];
                for (int m = 0; m < kTopTrack; ++m) {
                    if (row.dst[m] == d) { hit = m; break; }
                    if (row.dst[m] < 0 && empty < 0) empty = m;
                    if (row.w[m] < min_w) { min_w = row.w[m]; min_i = m; }
                }
                if (hit >= 0) {
                    row.w[hit] += 1.0f;
                } else if (empty >= 0) {
                    row.dst[empty] = (int16_t) d;
                    row.w[empty] = 1.0f;
                } else if (min_w <= 1.0f) {
                    row.dst[min_i] = (int16_t) d;
                    row.w[min_i] = 1.0f;
                } else {
                    // Frequent-items decrement so new strong transitions eventually replace stale ones.
                    row.w[min_i] -= 0.5f;
                }
            }
        }
        ++obs_count_;
    }

    // Convenience streaming observer: call sequentially for layers 0, 1, ..., n_layers - 1 on each token.
    void observe_layer(int li, const int * ids, int k) {
        if (!active() || li < 0 || li >= n_layers_ || !ids || k <= 0) return;
        if (prev_li_ == li - 1 && !prev_ids_.empty()) {
            observe(prev_li_, prev_ids_.data(), (int) prev_ids_.size(), ids, k);
        }
        prev_li_ = li;
        prev_ids_.assign(ids, ids + k);
    }

    void reset_stream() {
        prev_li_ = -1;
        prev_ids_.clear();
    }

    // Predict top `max_out` experts for layer `src_li + 1` given active experts `src_ids[0..n_src)` in layer `src_li`.
    // Optional `filter(e)` restricts candidates (e.g. only cold experts currently in GTT). Zero heap allocations.
    int predict(int src_li, const int * src_ids, int n_src, int * out_ids, int max_out,
                const std::function<bool(int)> & filter = {}, float min_score = 0.0f, float * out_scores = nullptr) const {
        if (!active() || src_li < 0 || src_li >= n_layers_ - 1 || !src_ids || !out_ids || n_src <= 0 || max_out <= 0) return 0;
        constexpr int kMaxCand = 256;
        int cand_id[kMaxCand];
        float cand_sc[kMaxCand];
        int n_cand = 0;
        const size_t base = (size_t) src_li * (size_t) n_experts_;
        for (int i = 0; i < n_src; ++i) {
            const int s = src_ids[i];
            if (s < 0 || s >= n_experts_) continue;
            const Row & row = table_[base + (size_t) s];
            float row_sum = 0.0f;
            for (int m = 0; m < kTopTrack; ++m) {
                if (row.dst[m] >= 0 && row.w[m] > 0.0f) row_sum += row.w[m];
            }
            if (row_sum <= 0.0f) continue;
            // Laplace-smoothed conditional probability P(dst | src) so high-frequency generic experts
            // do not drown out high-specificity Markov transitions.
            const float inv_norm = 1.0f / (row_sum + 1.0f);
            for (int m = 0; m < kTopTrack; ++m) {
                const int d = row.dst[m];
                if (d < 0 || row.w[m] <= 0.0f) continue;
                if (filter && !filter(d)) continue;
                const float prob = row.w[m] * inv_norm;
                int pos = -1;
                for (int c = 0; c < n_cand; ++c) {
                    if (cand_id[c] == d) { pos = c; break; }
                }
                if (pos >= 0) {
                    cand_sc[pos] += prob;
                } else if (n_cand < kMaxCand) {
                    cand_id[n_cand] = d;
                    cand_sc[n_cand] = prob;
                    ++n_cand;
                }
            }
        }
        int out_n = 0;
        const int lim = std::min(max_out, n_cand);
        for (int k = 0; k < lim; ++k) {
            int best = k;
            for (int c = k + 1; c < n_cand; ++c) {
                if (cand_sc[c] > cand_sc[best] || (cand_sc[c] == cand_sc[best] && cand_id[c] < cand_id[best])) best = c;
            }
            if (cand_sc[best] <= min_score) break;
            if (best != k) {
                std::swap(cand_id[k], cand_id[best]);
                std::swap(cand_sc[k], cand_sc[best]);
            }
            out_ids[out_n] = cand_id[k];
            if (out_scores) out_scores[out_n] = cand_sc[k];
            ++out_n;
        }
        return out_n;
    }

private:
    struct Row {
        int16_t dst[kTopTrack] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        float w[kTopTrack] = {};
    };
    int n_layers_ = 0;
    int n_experts_ = 0;
    float decay_ = 0.96f;
    std::vector<Row> table_;
    std::vector<int> prev_ids_;
    int prev_li_ = -1;
    uint64_t obs_count_ = 0;
};

// ---- layer-major prefill staging planner ----
// Groups prefill tokens across multiple attention sub-chunks for cold experts in a layer so each cold expert is DMA-staged
// ONCE per prompt (or per activation-bounded window) rather than once per chunk, respecting NEMO_STAGE_RESERVE / HBM2 budget.

constexpr size_t EXP_STAGE_RESERVE = size_t{2} << 30;   // matches NEMO_STAGE_RESERVE (2 GiB safety reserve)

struct ExpStageItem {
    int expert_id = -1;
    int stage_slot = -1;                 // HBM2 staging slot index in [0, stage_slots)
    std::vector<int> token_slots;        // packed (token_idx * top_k + slot_idx) across all chunks in the window
};

struct ExpStageWave {
    int buf_idx = 0;                     // 0 or 1 for double-buffered async DMA / compute overlap
    std::vector<ExpStageItem> experts;   // cold experts staged in this wave (sorted by expert_id for coalesced DMA)
    size_t dma_bytes = 0;                // exact bytes staged in this wave
};

struct ExpLayerMajorWindow {
    int token_begin = 0;
    int token_end = 0;
    int chunk_begin = 0;
    int chunk_end = 0;
    int hot_items = 0;                   // (token, k) assignments served directly from HBM2
    int cold_items = 0;                  // (token, k) assignments served via staged waves
    int unique_cold_experts = 0;
    std::vector<ExpStageWave> waves;
    size_t dma_bytes = 0;
};

struct ExpLayerMajorResult {
    size_t usable_hbm_bytes = 0;         // HBM2 bytes available after reserve_bytes
    int stage_slots = 0;                 // total HBM2 staging slots fitting inside usable_hbm_bytes
    int wave_slots = 0;                  // slots per wave (stage_slots / 2 when double-buffered)
    bool double_buffered = false;
    int n_chunks = 0;
    std::vector<ExpLayerMajorWindow> windows;
    size_t chunk_major_dma_bytes = 0;    // baseline: staging unique cold experts independently per chunk
    size_t layer_major_dma_bytes = 0;    // actual: staging unique cold experts once per grouped window
    size_t bytes_saved = 0;

    double reduction_ratio() const {
        return layer_major_dma_bytes > 0 ? (double) chunk_major_dma_bytes / (double) layer_major_dma_bytes : 1.0;
    }
};

struct ExpLayerMajorPlan {
    // Compute usable staging slot count respecting reserve_bytes (default EXP_STAGE_RESERVE = 2 GiB).
    static int capacity_slots(size_t hbm_free_bytes, size_t slot_bytes, size_t reserve_bytes = EXP_STAGE_RESERVE,
                              size_t extra_scratch_bytes = 0) {
        if (slot_bytes == 0 || hbm_free_bytes <= reserve_bytes) return 0;
        const size_t after_res = hbm_free_bytes - reserve_bytes;
        if (after_res <= extra_scratch_bytes) return 0;
        return (int) ((after_res - extra_scratch_bytes) / slot_bytes);
    }

    // Build a layer-major staging schedule across `n_tokens` grouped from `chunk_size` attention chunks.
    // `is_cold[e] != 0` marks experts resident in GTT (not HBM2). `routed_ids` has `n_tokens * top_k` expert IDs.
    // Optional `act_bytes_per_token` + `max_act_bytes` splits huge prompts into maximal multi-chunk windows that fit VRAM.
    static ExpLayerMajorResult plan(int n_experts, const uint8_t * is_cold, size_t slot_bytes,
                                    size_t hbm_free_bytes, int chunk_size, int n_tokens, int top_k,
                                    const int * routed_ids, size_t reserve_bytes = EXP_STAGE_RESERVE,
                                    size_t act_bytes_per_token = 0, size_t max_act_bytes = 0,
                                    bool allow_double_buffer = true) {
        ExpLayerMajorResult res;
        if (n_experts <= 0 || !is_cold || slot_bytes == 0 || chunk_size <= 0 || n_tokens <= 0 || top_k <= 0 || !routed_ids) return res;

        res.n_chunks = (n_tokens + chunk_size - 1) / chunk_size;

        // Determine maximum chunks per layer-major window respecting activation memory budget.
        int chunks_per_win = res.n_chunks;
        size_t win_act_bytes = 0;
        if (act_bytes_per_token > 0) {
            const size_t cap = max_act_bytes > 0
                ? max_act_bytes
                : (hbm_free_bytes > reserve_bytes ? (hbm_free_bytes - reserve_bytes) / 2 : 0);
            const size_t chunk_act = (size_t) chunk_size * act_bytes_per_token;
            if (chunk_act > 0) {
                chunks_per_win = std::max(1, (int) (cap / chunk_act));
                chunks_per_win = std::min(chunks_per_win, res.n_chunks);
            }
            win_act_bytes = (size_t) std::min(n_tokens, chunks_per_win * chunk_size) * act_bytes_per_token;
        }

        const size_t after_res = hbm_free_bytes > reserve_bytes ? hbm_free_bytes - reserve_bytes : 0;
        res.usable_hbm_bytes = after_res > win_act_bytes ? after_res - win_act_bytes : 0;
        res.stage_slots = (int) (res.usable_hbm_bytes / slot_bytes);
        if (res.stage_slots <= 0) return res;

        res.double_buffered = allow_double_buffer && res.stage_slots >= 2;
        res.wave_slots = res.double_buffered ? (res.stage_slots / 2) : res.stage_slots;

        // Baseline chunk-major DMA bytes: each chunk independently stages every cold expert it touches.
        std::vector<uint8_t> seen((size_t) n_experts, 0);
        for (int c = 0; c < res.n_chunks; ++c) {
            const int t0 = c * chunk_size;
            const int t1 = std::min(n_tokens, t0 + chunk_size);
            std::fill(seen.begin(), seen.end(), 0);
            int uniq = 0;
            for (int t = t0; t < t1; ++t) {
                const int * row = routed_ids + (size_t) t * top_k;
                for (int k = 0; k < top_k; ++k) {
                    const int e = row[k];
                    if (e >= 0 && e < n_experts && is_cold[e] && !seen[(size_t) e]) {
                        seen[(size_t) e] = 1;
                        ++uniq;
                    }
                }
            }
            res.chunk_major_dma_bytes += (size_t) uniq * slot_bytes;
        }

        // Layer-major grouped windows: each cold expert touched in a window is DMA-staged ONCE across all chunks in that window.
        std::vector<std::vector<int>> buckets((size_t) n_experts);
        for (int c0 = 0; c0 < res.n_chunks; c0 += chunks_per_win) {
            const int c1 = std::min(res.n_chunks, c0 + chunks_per_win);
            const int t0 = c0 * chunk_size;
            const int t1 = std::min(n_tokens, c1 * chunk_size);

            ExpLayerMajorWindow win;
            win.token_begin = t0;
            win.token_end = t1;
            win.chunk_begin = c0;
            win.chunk_end = c1;

            for (auto & b : buckets) b.clear();
            for (int t = t0; t < t1; ++t) {
                const int * row = routed_ids + (size_t) t * top_k;
                for (int k = 0; k < top_k; ++k) {
                    const int e = row[k];
                    if (e < 0 || e >= n_experts) continue;
                    if (is_cold[e]) {
                        buckets[(size_t) e].push_back(t * top_k + k);
                        ++win.cold_items;
                    } else {
                        ++win.hot_items;
                    }
                }
            }

            std::vector<int> cold_order;
            cold_order.reserve((size_t) n_experts);
            for (int e = 0; e < n_experts; ++e) {
                if (!buckets[(size_t) e].empty()) cold_order.push_back(e);
            }
            win.unique_cold_experts = (int) cold_order.size();
            win.dma_bytes = (size_t) win.unique_cold_experts * slot_bytes;

            // Partition into staging waves of <= wave_slots (ping-ponging buf 0 / buf 1 when double-buffered).
            int wave_idx = 0;
            for (size_t i0 = 0; i0 < cold_order.size(); i0 += (size_t) res.wave_slots, ++wave_idx) {
                const size_t i1 = std::min(cold_order.size(), i0 + (size_t) res.wave_slots);
                ExpStageWave wave;
                wave.buf_idx = res.double_buffered ? (wave_idx & 1) : 0;
                const int slot_base = wave.buf_idx * res.wave_slots;
                wave.experts.reserve(i1 - i0);
                for (size_t i = i0; i < i1; ++i) {
                    const int e = cold_order[i];
                    ExpStageItem item;
                    item.expert_id = e;
                    item.stage_slot = slot_base + (int) (i - i0);
                    item.token_slots = std::move(buckets[(size_t) e]);
                    wave.experts.push_back(std::move(item));
                }
                wave.dma_bytes = wave.experts.size() * slot_bytes;
                win.waves.push_back(std::move(wave));
            }

            res.layer_major_dma_bytes += win.dma_bytes;
            res.windows.push_back(std::move(win));
        }

        res.bytes_saved = res.chunk_major_dma_bytes > res.layer_major_dma_bytes
                              ? (res.chunk_major_dma_bytes - res.layer_major_dma_bytes)
                              : 0;
        return res;
    }
};

// ---- unified VRAM capacity & elastic prefill/KV coordination planner ----

constexpr int VRAM_CAP_MAX_HOST_LAYERS = 256;
constexpr int VRAM_CAP_MAX_WORKSPACE_MB = 512;
constexpr size_t VRAM_CAP_AUTO_TIGHT_THRESHOLD = 2048ULL << 20;   // 2.0 GiB headroom floor for auto-tight

// Explicit-override bitmask recorded by vram_cap_cfg_from() so vram_cap_apply_tight()
// never overrides a knob the user explicitly configured (e.g. G9_GEMM_1SLOT=0).
constexpr uint32_t VRAM_CAP_SET_GEMM_TRANSIENT  = 1u << 0;
constexpr uint32_t VRAM_CAP_SET_GEMM_1SLOT      = 1u << 1;
constexpr uint32_t VRAM_CAP_SET_GEMM_NOFUSE_FFN = 1u << 2;
constexpr uint32_t VRAM_CAP_SET_GL_VISION_LAZY  = 1u << 3;
constexpr uint32_t VRAM_CAP_SET_GL_SWA_KV       = 1u << 4;
constexpr uint32_t VRAM_CAP_SET_NEMO_PF_SLIM    = 1u << 5;
constexpr uint32_t VRAM_CAP_SET_RS_SHEXP        = 1u << 6;
constexpr uint32_t VRAM_CAP_SET_Q4_SCRATCH_ALIAS = 1u << 7;
constexpr uint32_t VRAM_CAP_SET_PCHUNK          = 1u << 8;
constexpr uint32_t VRAM_CAP_SET_ROCBLAS_WS      = 1u << 9;

struct VramCapCfg {
    bool gemm_transient = false; // G9_GEMM_TRANSIENT=1 (default 0): release Gemm prefill scratch after prefill
    bool gemm_1slot = false;     // G9_GEMM_1SLOT=1 (default 0): single Gemm weight slot (halves peak prefill weight scratch)
    bool gl_vision_lazy = false; // G9_GL_VISION_LAZY=1 (default 0): lazy-load/release Glimmer vision tower
    bool gl_swa_q8 = false;      // G9_GL_SWA_KV=q8_0 (default false): quantize Glimmer SWA KV rings to q8_0
    int gl_host_layers = 0;      // G9_GL_HOST_LAYERS: 0 default, -1 for "auto", >0 explicit host-offloaded layers
    bool nemo_kv_host = false;   // G9_NEMO_KV_HOST=1 (default 0): offload NemoChonk KV cache to host RAM
    bool nemo_ik_q8 = false;     // G9_NEMO_IK_Q8=1 (default 0): quantize NemoChonk indexer keys to q8_0
    bool nemo_ik_host = false;   // G9_NEMO_IK_HOST=1 (default 0): offload NemoChonk indexer keys to host RAM
    bool nemo_pf_slim = false;   // G9_NEMO_PF_SLIM=1|2 (default 0): slim NemoChonk prefill scratch buffers
    int nemo_pf_slim_level = 0;  // G9_NEMO_PF_SLIM level: 0=off (640 MiB), 1=slim (384 MiB), 2=ultra-slim (160 MiB)
    bool qsa_ip_q8 = false;      // G9_QSA_IP_Q8=1 (default 0): quantize Qwen4 QSA indexer projections/keys to q8_0

    // Wave 25 unified auto-tight VRAM controls
    bool vram_tight = false;         // G9_VRAM_TIGHT=1 (or activated via auto-tight)
    bool vram_tight_auto = false;    // G9_VRAM_TIGHT=auto (auto-detect tight headroom)
    bool vram_tight_explicit_off = false; // G9_VRAM_TIGHT=0|off (forbid auto-tight)
    bool gemm_nofuse_ffn = false;    // G9_GL_GEMM_NOFUSE / G9_GEMM_NOFUSE_FFN (auto-ON when vram_tight)
    bool qsa_ip_host = false;        // G9_QSA_IP_HOST=1 (off by default unless explicitly set)
    bool q4_router_bf16 = true;      // G9_Q4_ROUTER_BF16 (default 1 on Qwen4)
    bool q4_scratch_alias = false;   // G9_Q4_SCRATCH_ALIAS=1 (auto-ON when vram_tight)
    bool rs_shexp = false;           // G9_RS_SHEXP (auto-ON when vram_tight)
    bool ts_lm = true;               // G9_TS_LM (default 1 matching G9_GL_TS_LM)
    int prefill_chunk_override = 0;  // G9_PCHUNK, or 256 when vram_tight and G9_PCHUNK unset
    int rocblas_ws_mb = 0;           // G9_GEMM_WORKSPACE_MB: 0 = rocBLAS default, 8 when vram_tight

    uint32_t explicit_mask = 0;      // VRAM_CAP_SET_* bits for user-specified overrides
};

inline bool vram_cap_ieq(const char * a, const char * b) {
    if (!a || !b) return false;
    while (*a && *b) {
        const unsigned char ca = (unsigned char) *a++;
        const unsigned char cb = (unsigned char) *b++;
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? (unsigned char) (ca - 'A' + 'a') : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? (unsigned char) (cb - 'A' + 'a') : cb;
        if (la != lb) return false;
    }
    return *a == '\0' && *b == '\0';
}

inline bool vram_cap_parse_bool(const char * e) {
    if (!e || !*e) return false;
    char * end = nullptr;
    const long v = strtol(e, &end, 10);
    if (end != e && *end == '\0') return v != 0;
    return vram_cap_ieq(e, "true") || vram_cap_ieq(e, "on") || vram_cap_ieq(e, "yes");
}

inline int vram_cap_parse_nonneg_int(const char * e, int max_val) {
    if (!e || !*e) return 0;
    char * end = nullptr;
    const long v = strtol(e, &end, 10);
    if (end == e || *end != '\0' || v <= 0) return 0;
    return (int) std::min<long>(v, max_val);
}

inline int vram_cap_parse_host_layers(const char * e) {
    if (!e || !*e) return 0;
    if (vram_cap_ieq(e, "auto")) return -1;
    char * end = nullptr;
    const long v = strtol(e, &end, 10);
    if (end == e || *end != '\0') return 0;
    if (v == -1) return -1;
    if (v < 0) return 0;
    return (int) std::min<long>(v, VRAM_CAP_MAX_HOST_LAYERS);
}

// Composes tight-VRAM defaults ONLY for knobs the user did not explicitly set.
inline void vram_cap_apply_tight(VramCapCfg & c) {
    c.vram_tight = true;
    if (!(c.explicit_mask & VRAM_CAP_SET_GEMM_TRANSIENT))   c.gemm_transient = true;
    if (!(c.explicit_mask & VRAM_CAP_SET_GEMM_1SLOT))       c.gemm_1slot = true;
    if (!(c.explicit_mask & VRAM_CAP_SET_GEMM_NOFUSE_FFN))  c.gemm_nofuse_ffn = true;
    if (!(c.explicit_mask & VRAM_CAP_SET_GL_VISION_LAZY))   c.gl_vision_lazy = true;
    if (!(c.explicit_mask & VRAM_CAP_SET_GL_SWA_KV))        c.gl_swa_q8 = true;
    if (!(c.explicit_mask & VRAM_CAP_SET_NEMO_PF_SLIM)) {
        c.nemo_pf_slim = true;
        if (c.nemo_pf_slim_level < 2) c.nemo_pf_slim_level = 2;
    }
    if (!(c.explicit_mask & VRAM_CAP_SET_RS_SHEXP))         c.rs_shexp = true;
    if (!(c.explicit_mask & VRAM_CAP_SET_Q4_SCRATCH_ALIAS)) c.q4_scratch_alias = true;
    if (!(c.explicit_mask & VRAM_CAP_SET_PCHUNK))           c.prefill_chunk_override = 256;
    if (!(c.explicit_mask & VRAM_CAP_SET_ROCBLAS_WS))       c.rocblas_ws_mb = 8;
}

// Returns true when free VRAM headroom above weights is below threshold_bytes (default 2.0 GiB).
// Returns false when free_bytes == 0 (offline/no-GPU estimation).
inline bool vram_cap_should_auto_tight(size_t weights_bytes, size_t free_bytes,
                                       size_t threshold_bytes = VRAM_CAP_AUTO_TIGHT_THRESHOLD) {
    if (free_bytes == 0) return false;
    if (weights_bytes >= free_bytes) return true;
    return (free_bytes - weights_bytes) < threshold_bytes;
}

inline VramCapCfg vram_cap_cfg_from(const std::function<const char * (const char *)> & get) {
    VramCapCfg c;
    auto env = [&](const char * name) -> const char * {
        if (!get) return nullptr;
        const char * e = get(name);
        return e && *e ? e : nullptr;
    };
    if (const char * e = env("G9_GEMM_TRANSIENT")) {
        c.gemm_transient = vram_cap_parse_bool(e);
        c.explicit_mask |= VRAM_CAP_SET_GEMM_TRANSIENT;
    }
    if (const char * e = env("G9_GEMM_1SLOT")) {
        c.gemm_1slot = vram_cap_parse_bool(e);
        c.explicit_mask |= VRAM_CAP_SET_GEMM_1SLOT;
    }
    if (const char * e = env("G9_GEMM_NOFUSE_FFN")) {
        c.gemm_nofuse_ffn = vram_cap_parse_bool(e);
        c.explicit_mask |= VRAM_CAP_SET_GEMM_NOFUSE_FFN;
    }
    if (const char * e = env("G9_GL_GEMM_NOFUSE")) {
        c.gemm_nofuse_ffn = vram_cap_parse_bool(e);
        c.explicit_mask |= VRAM_CAP_SET_GEMM_NOFUSE_FFN;
    }
    if (const char * e = env("G9_GL_VISION_LAZY")) {
        c.gl_vision_lazy = vram_cap_parse_bool(e);
        c.explicit_mask |= VRAM_CAP_SET_GL_VISION_LAZY;
    }
    if (const char * e = env("G9_GL_SWA_KV")) {
        c.gl_swa_q8 = vram_cap_ieq(e, "q8_0");
        c.explicit_mask |= VRAM_CAP_SET_GL_SWA_KV;
    }
    if (const char * e = env("G9_GL_HOST_LAYERS")) c.gl_host_layers = vram_cap_parse_host_layers(e);
    if (const char * e = env("G9_NEMO_KV_HOST"))   c.nemo_kv_host   = vram_cap_parse_bool(e);
    if (const char * e = env("G9_NEMO_IK_Q8"))     c.nemo_ik_q8     = vram_cap_parse_bool(e);
    if (const char * e = env("G9_NEMO_IK_HOST"))   c.nemo_ik_host   = vram_cap_parse_bool(e);
    if (const char * e = env("G9_NEMO_PF_SLIM")) {
        char * end = nullptr;
        const long v = strtol(e, &end, 10);
        if (end != e && *end == '\0') {
            c.nemo_pf_slim_level = v > 0 ? (int) std::min<long>(v, 2) : 0;
            c.nemo_pf_slim = c.nemo_pf_slim_level > 0;
        } else {
            c.nemo_pf_slim = vram_cap_parse_bool(e);
            c.nemo_pf_slim_level = c.nemo_pf_slim ? 1 : 0;
        }
        c.explicit_mask |= VRAM_CAP_SET_NEMO_PF_SLIM;
    }
    if (const char * e = env("G9_QSA_IP_Q8"))      c.qsa_ip_q8      = vram_cap_parse_bool(e);
    if (const char * e = env("G9_QSA_IP_HOST"))    c.qsa_ip_host    = vram_cap_parse_bool(e);
    if (const char * e = env("G9_Q4_ROUTER_BF16")) c.q4_router_bf16 = vram_cap_parse_bool(e);
    if (const char * e = env("G9_Q4_SCRATCH_ALIAS")) {
        c.q4_scratch_alias = vram_cap_parse_bool(e);
        c.explicit_mask |= VRAM_CAP_SET_Q4_SCRATCH_ALIAS;
    }
    if (const char * e = env("G9_RS_SHEXP")) {
        c.rs_shexp = vram_cap_parse_bool(e);
        c.explicit_mask |= VRAM_CAP_SET_RS_SHEXP;
    }
    if (const char * e = env("G9_TS_LM")) c.ts_lm = vram_cap_parse_bool(e);
    if (const char * e = env("G9_PCHUNK")) {
        c.prefill_chunk_override = vram_cap_parse_nonneg_int(e, 1 << 20);
        c.explicit_mask |= VRAM_CAP_SET_PCHUNK;
    }
    if (const char * e = env("G9_GEMM_WORKSPACE_MB")) {
        c.rocblas_ws_mb = vram_cap_parse_nonneg_int(e, VRAM_CAP_MAX_WORKSPACE_MB);
        c.explicit_mask |= VRAM_CAP_SET_ROCBLAS_WS;
    }
    if (const char * e = env("G9_VRAM_TIGHT")) {
        if (vram_cap_ieq(e, "auto")) {
            c.vram_tight_auto = true;
        } else if (vram_cap_parse_bool(e)) {
            vram_cap_apply_tight(c);
        } else {
            c.vram_tight = false;
            c.vram_tight_auto = false;
            c.vram_tight_explicit_off = true;
        }
    }
    return c;
}

inline VramCapCfg vram_cap_cfg() {
    return vram_cap_cfg_from([](const char * name) -> const char * { return getenv(name); });
}

inline int vram_cap_gemm_slot_factor(const VramCapCfg & cfg) {
    return cfg.gemm_1slot ? 1 : 2;
}

inline int vram_cap_gemm_persistent_factor(const VramCapCfg & cfg) {
    return cfg.gemm_transient ? 0 : 1;
}

inline size_t vram_cap_spare_bytes(const VramCapCfg & cfg) {
    return cfg.vram_tight ? (256ULL << 20) : (512ULL << 20);
}

inline size_t vram_cap_misc_bytes(const VramCapCfg & cfg) {
    return cfg.vram_tight ? (192ULL << 20) : (384ULL << 20);
}

inline size_t vram_cap_nemo_margin_bytes(const VramCapCfg & cfg) {
    if (cfg.nemo_pf_slim_level >= 2) return 160ULL << 20;
    if (cfg.nemo_pf_slim || cfg.nemo_pf_slim_level == 1) return 384ULL << 20;
    return 640ULL << 20;
}

inline int vram_cap_adaptive_chunk(int requested_chunk, const VramCapCfg & cfg, size_t headroom_bytes = SIZE_MAX) {
    if (cfg.explicit_mask & VRAM_CAP_SET_PCHUNK) {
        return cfg.prefill_chunk_override > 0 ? cfg.prefill_chunk_override : requested_chunk;
    }
    if (cfg.prefill_chunk_override > 0) return std::min(requested_chunk, cfg.prefill_chunk_override);
    if (cfg.vram_tight) return std::min(requested_chunk, 256);
    if (headroom_bytes < (1536ULL << 20)) return std::min(requested_chunk, 256);
    if (headroom_bytes < (2560ULL << 20)) return std::min(requested_chunk, 512);
    return requested_chunk;
}

// Export non-overriding env vars (overwrite=0) when auto-tight activates so engine constructors
// (Qwen35, Glimmer, NemoChonk, Gemm) immediately inherit the exact same tight configuration.
inline void vram_cap_export_tight_env(const VramCapCfg & cfg) {
    if (!cfg.vram_tight) return;
    auto put_if = [](const char * name, const char * val, bool cond) {
        if (cond) (void) setenv(name, val, 0);
    };
    put_if("G9_GEMM_TRANSIENT", "1", cfg.gemm_transient && !(cfg.explicit_mask & VRAM_CAP_SET_GEMM_TRANSIENT));
    put_if("G9_GEMM_1SLOT", "1", cfg.gemm_1slot && !(cfg.explicit_mask & VRAM_CAP_SET_GEMM_1SLOT));
    put_if("G9_GEMM_NOFUSE_FFN", "1", cfg.gemm_nofuse_ffn && !(cfg.explicit_mask & VRAM_CAP_SET_GEMM_NOFUSE_FFN));
    put_if("G9_GL_GEMM_NOFUSE", "1", cfg.gemm_nofuse_ffn && !(cfg.explicit_mask & VRAM_CAP_SET_GEMM_NOFUSE_FFN));
    put_if("G9_GL_VISION_LAZY", "1", cfg.gl_vision_lazy && !(cfg.explicit_mask & VRAM_CAP_SET_GL_VISION_LAZY));
    put_if("G9_GL_SWA_KV", "q8_0", cfg.gl_swa_q8 && !(cfg.explicit_mask & VRAM_CAP_SET_GL_SWA_KV));
    if (cfg.nemo_pf_slim && !(cfg.explicit_mask & VRAM_CAP_SET_NEMO_PF_SLIM)) {
        (void) setenv("G9_NEMO_PF_SLIM", cfg.nemo_pf_slim_level >= 2 ? "2" : "1", 0);
    }
    put_if("G9_RS_SHEXP", "1", cfg.rs_shexp && !(cfg.explicit_mask & VRAM_CAP_SET_RS_SHEXP));
    put_if("G9_Q4_SCRATCH_ALIAS", "1", cfg.q4_scratch_alias && !(cfg.explicit_mask & VRAM_CAP_SET_Q4_SCRATCH_ALIAS));
    if (cfg.prefill_chunk_override > 0 && !(cfg.explicit_mask & VRAM_CAP_SET_PCHUNK)) {
        const std::string s = std::to_string(cfg.prefill_chunk_override);
        (void) setenv("G9_PCHUNK", s.c_str(), 0);
    }
    if (cfg.rocblas_ws_mb > 0 && !(cfg.explicit_mask & VRAM_CAP_SET_ROCBLAS_WS)) {
        const std::string s = std::to_string(cfg.rocblas_ws_mb);
        (void) setenv("G9_GEMM_WORKSPACE_MB", s.c_str(), 0);
    }
}

struct VramElasticTarget {
    size_t shrink_bytes = 0;   // bytes ExpCache should release so kv_bytes_needed + min_free_bytes fit
    size_t reclaim_bytes = 0;  // surplus bytes ExpCache may grow into while keeping kv_bytes_needed + min_free_bytes free
    bool needs_shrink() const { return shrink_bytes > 0; }
    bool can_reclaim() const { return reclaim_bytes > 0; }
};

inline VramElasticTarget vram_cap_elastic_target(size_t free_bytes, size_t kv_bytes_needed, size_t min_free_bytes) {
    VramElasticTarget t;
    const size_t required = (kv_bytes_needed > SIZE_MAX - min_free_bytes) ? SIZE_MAX : (kv_bytes_needed + min_free_bytes);
    if (free_bytes < required) {
        t.shrink_bytes = required - free_bytes;
    } else if (free_bytes > required) {
        t.reclaim_bytes = free_bytes - required;
    }
    return t;
}

} // namespace g9
