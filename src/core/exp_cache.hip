#include "exp_cache.h"
#include "repack.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace g9 {

static size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

ExpCacheCfg exp_cache_cfg() {
    return exp_cache_cfg_from([](const char * name) -> const char * { return getenv(name); });
}

double exp_cache_fit_fraction(size_t total_expert_bytes, size_t free_after_trunk_and_fixed) {
    const ExpCacheCfg c = exp_cache_cfg();
    if (!c.enabled() || total_expert_bytes == 0) return 1.0;
    if (c.pct >= 0.0) return c.pct / 100.0;
    if (c.hbm_gb >= 0.0) {
        const double b = c.hbm_gb * (double) (1ULL << 30);
        return std::max(0.0, std::min(1.0, b / (double) total_expert_bytes));
    }
    // auto_fit: fill whatever HBM2 remains after trunk + fixed buffers
    return std::max(0.0, std::min(1.0, (double) free_after_trunk_and_fixed / (double) total_expert_bytes));
}

struct ExpPatchBatch {
    ExpPatchOp ops[64];
    int n;
};

__global__ void __launch_bounds__(64) k_exp_patch(ExpPatchBatch b) {
    const int i = threadIdx.x;
    if (i < b.n) *b.ops[i].dst = b.ops[i].val;
}

struct ScopedDev {
    int prev = -1;
    explicit ScopedDev(int d) {
        if (d >= 0) { (void) hipGetDevice(&prev); if (prev != d) G9_CK(hipSetDevice(d)); }
    }
    ~ScopedDev() { if (prev >= 0) (void) hipSetDevice(prev); }
};

static size_t hbm_free(int dev) {
    ScopedDev ds(dev);
    size_t fr = 0, tot = 0;
    G9_CK(hipMemGetInfo(&fr, &tot));
    return fr;
}

static double gib(double b) { return b / (double) (1ULL << 30); }

// The GTT slabs of `cards` cards against the driver's pool of pinned memory, before hipHostMalloc (as ckpt.cpp and the host KV)
static void check_pinned(size_t slab, int cards, bool elastic) {
    const long long room = g9_pinned_room();   // -1: unknown
    const double need = (double) slab * cards;
    if (room < 0 || (double) room >= need + (double) G9_PINNED_SPARE) return;
    char msg[1024];
    snprintf(msg, sizeof msg,
             "exp_cache: the experts kept outside VRAM need %.2f GiB of pinned host memory%s, but only %.2f GiB is available "
             "(%.2f GiB free in the driver's GTT pool, by default half of the RAM for all cards and programs, less %.2f GiB kept for "
             "the runtime). Keep more experts in VRAM if the card has room (a higher G9_EXP_CACHE_PCT or G9_EXP_CACHE_GB, a smaller "
             "context), close other GPU programs, or enlarge the pool (kernel parameters amdgpu.gttsize, ttm.pages_limit)%s",
             gib(need), cards == 2 ? " (both cards)" : cards > 2 ? (" (all " + std::to_string(cards) + " cards)").c_str() : "", gib((double) std::max(0ll, room - G9_PINNED_SPARE)), gib((double) room),
             gib((double) G9_PINNED_SPARE),
             elastic ? ". G9_EXP_ELASTIC keeps pinned room for the experts in VRAM too: G9_EXP_ELASTIC_GB limits it" : "");
    throw std::runtime_error(msg);
}

// The profile rank 0 placed its experts by (or none), for the other ranks' load
static std::mutex g_lead_mu;
static bool g_lead_ok = false;
static ExpProfile g_lead_profile;

static bool try_alloc(int dev, size_t bytes, DevBuf & b);   // defined below (also used for async/lookahead staging)
static std::vector<ExpCache *> one_peer(ExpCache * p);      // defined below

ExpCache::~ExpCache() {
    if (cfg_.stats && active() && ptrs_buf_.p) print_stats();   // not after a load that threw
    if (!cfg_.profile.empty() && cfg_.profile_save && !peer_ && stat_lookups_ > 0) (void) save_profile(cfg_.profile);
    if (dev_ >= 0) {
        ScopedDev ds(dev_);
        if (copy_st_) (void) hipStreamSynchronize(copy_st_);
        for (PrefetchSlot & ps : prefetch_ring_) {
            if (ps.dma_ev) (void) hipEventDestroy(ps.dma_ev);
            if (ps.done_ev) (void) hipEventDestroy(ps.done_ev);
            ps.dma_ev = nullptr;
            ps.done_ev = nullptr;
        }
        if (copy_ev_) { (void) hipEventDestroy(copy_ev_); copy_ev_ = nullptr; }
        if (comp_ev_) { (void) hipEventDestroy(comp_ev_); comp_ev_ = nullptr; }
        if (copy_st_) { (void) hipStreamDestroy(copy_st_); copy_st_ = nullptr; }
        if (gtt_host_) {
            (void) hipHostFree(gtt_host_);
            gtt_host_ = nullptr;
            gtt_dev_ = nullptr;
        }
    } else if (gtt_host_) {
        (void) hipHostFree(gtt_host_);
        gtt_host_ = nullptr;
        gtt_dev_ = nullptr;
    }
}

void ExpCache::print_stats() const {
    fprintf(stderr, "exp_cache(dev %d): hbm=%d/%d experts (%.1f%%, %.2f GiB HBM + %.2f GiB GTT) | ",
            dev_, tot_hbm_exps_, tot_exps_, tot_exps_ ? 100.0 * tot_hbm_exps_ / tot_exps_ : 0.0,
            gib((double) hbm_bytes()), gib((double) gtt_bytes_));
    if (peer_) { fprintf(stderr, "peer: hits and swaps are rank 0's\n"); return; }
    if (stat_lookups_)
        fprintf(stderr, "lookups=%llu hits=%llu (%.2f%%)", (unsigned long long) stat_lookups_, (unsigned long long) stat_hits_,
                100.0 * (double) stat_hits_ / (double) stat_lookups_);
    else fprintf(stderr, "no lookups read");
    fprintf(stderr, " | swaps=%llu (async=%llu, %.1f ms)", (unsigned long long) stat_swaps_,
            (unsigned long long) stat_async_swaps_, stat_promote_ms_);
    if (stat_la_enqueued_)
        fprintf(stderr, " | lookahead: %llu enq, %llu bound, %llu late",
                (unsigned long long) stat_la_enqueued_, (unsigned long long) stat_la_bound_, (unsigned long long) stat_la_late_);
    if (stat_oracle_enqueued_)
        fprintf(stderr, " | oracle: %llu enq, %llu bound",
                (unsigned long long) stat_oracle_enqueued_, (unsigned long long) stat_oracle_bound_);
    if (cfg_.elastic)
        fprintf(stderr, " | elastic: %.2f GiB released, %.2f GiB reclaimed (%.1f ms)", gib((double) stat_freed_), gib((double) stat_reclaimed_),
                stat_elastic_ms_);
    fprintf(stderr, "\n");
    if (cfg_.stats < 2) return;
    fprintf(stderr, "  layer   hbm/ne     hit%%    lookups   swaps\n");
    for (const Layer & L : layers_) {
        char hit[16] = "-";
        if (L.lookups) snprintf(hit, sizeof hit, "%.2f", 100.0 * (double) L.hits / (double) L.lookups);
        fprintf(stderr, "  %5d %4d/%-4d %7s %10llu %7llu\n", L.layer_idx, L.s.n_hbm, L.ne, hit, (unsigned long long) L.lookups,
                (unsigned long long) L.swaps);
    }
}

bool ExpCache::save_profile(const std::string & path) const {
    std::string why = "no expert cache";
    if (peer_) why = "only rank 0 counts hits";
    else if (active()) {
        ExpProfile p;
        for (const Layer & L : layers_) { p.layer_idx.push_back(L.layer_idx); p.score.push_back(L.score); }
        if (exp_profile_write(path, p, &why)) return true;
    }
    fprintf(stderr, "exp_cache: profile %s not saved: %s\n", path.c_str(), why.c_str());
    return false;
}

uint32_t * ExpCache::hits_ptr(int layer_idx) const {
    if (layer_idx < 0 || layer_idx >= (int) layer_map_.size()) return nullptr;
    const int li = layer_map_[layer_idx];
    return li >= 0 ? layers_[li].d_hits : nullptr;
}

int ExpCache::layer_num_experts(int layer_idx) const {
    if (layer_idx < 0 || layer_idx >= (int) layer_map_.size()) return 0;
    const int li = layer_map_[(size_t) layer_idx];
    return li >= 0 ? layers_[(size_t) li].ne : 0;
}

size_t ExpCache::layer_slot_bytes(int layer_idx) const {
    if (layer_idx < 0 || layer_idx >= (int) layer_map_.size()) return 0;
    const int li = layer_map_[(size_t) layer_idx];
    return li >= 0 ? layers_[(size_t) li].slot_bytes : 0;
}

bool ExpCache::is_hbm(int layer_idx, int expert_id) const {
    if (layer_idx < 0 || layer_idx >= (int) layer_map_.size()) return false;
    const int li = layer_map_[(size_t) layer_idx];
    if (li < 0) return false;
    const Layer & L = layers_[(size_t) li];
    return expert_id >= 0 && expert_id < L.ne && L.s.loc[(size_t) expert_id] >= 0;
}

bool ExpCache::is_cold(int layer_idx, int expert_id) const {
    if (layer_idx < 0 || layer_idx >= (int) layer_map_.size()) return false;
    const int li = layer_map_[(size_t) layer_idx];
    if (li < 0) return false;
    const Layer & L = layers_[(size_t) li];
    return expert_id >= 0 && expert_id < L.ne && L.s.loc[(size_t) expert_id] < 0;
}

const uint8_t * ExpCache::gtt_host_ptr(int layer_idx, int expert_id, int mat) const {
    if (!gtt_host_ || layer_idx < 0 || layer_idx >= (int) layer_map_.size()) return nullptr;
    const int li = layer_map_[(size_t) layer_idx];
    if (li < 0) return nullptr;
    const Layer & L = layers_[(size_t) li];
    if (expert_id < 0 || expert_id >= L.ne || mat < 0 || mat >= L.n_mats) return nullptr;
    const int loc = L.s.loc[(size_t) expert_id];
    if (loc >= 0) return nullptr;
    const int gslot = -loc - 1;
    return gtt_host_ + L.gtt_off + (size_t) gslot * L.slot_bytes + L.mat_off[mat];
}

void ExpCache::ensure_copy_stream() {
    if (copy_st_) return;
    ScopedDev ds(dev_);
    G9_CK(hipStreamCreateWithFlags(&copy_st_, hipStreamNonBlocking));
    G9_CK(hipEventCreateWithFlags(&copy_ev_, hipEventDisableTiming));
    G9_CK(hipEventCreateWithFlags(&comp_ev_, hipEventDisableTiming));
}

void ExpCache::load_n(const GGUFFile & f, Weights & w, const std::vector<ExpLayerSpec> & specs,
                      const std::function<TensorSlice(const TensorInfo &)> & slice, int part,
                      size_t reserve_hbm, bool verbose, const std::vector<int> * force_n_hbm, const std::vector<int> & peer_devs, int n_parts) {
    for (int d : peer_devs) if (d < 0) throw std::runtime_error("exp_cache: a peer card has no device number");
    const int n_cards = 1 + (int) peer_devs.size();
    cfg_ = exp_cache_cfg();
    peer_ = force_n_hbm != nullptr;
    n_peers_ = peer_devs.size();
    if (specs.empty()) return;
    auto t0 = std::chrono::steady_clock::now();
    G9_CK(hipGetDevice(&dev_));

    struct MatPrep {
        const TensorInfo * orig = nullptr;
        TensorInfo sh{};
        TensorSlice cut{};
        V4Layout L{};
    };
    struct LayerPrep {
        int layer_idx = 0;
        int ne = 0;
        std::vector<MatPrep> mats;
        size_t off[4] = {};
        size_t slot_bytes = 0;
    };

    std::vector<LayerPrep> preps;
    preps.reserve(specs.size());
    size_t total_all_bytes = 0;
    size_t max_slot_bytes = 0;
    size_t total_ptrs = 0;
    size_t total_hits = 0;
    int max_layer_idx = -1;

    for (const ExpLayerSpec & sp : specs) {
        if (sp.names.empty() || sp.names.size() > 4)
            throw std::runtime_error("exp_cache: layer spec must have 1..4 matrices");
        LayerPrep lp;
        lp.layer_idx = sp.layer_idx;
        max_layer_idx = std::max(max_layer_idx, sp.layer_idx);
        size_t cur_off = 0;
        for (size_t m = 0; m < sp.names.size(); ++m) {
            const TensorInfo & orig = f.at(sp.names[m]);
            MatPrep mp;
            mp.orig = &orig;
            mp.sh = orig;
            if (slice) mp.cut = slice(orig);
            if (mp.cut.dim >= 0) {
                const int d = mp.cut.dim;
                const int64_t C = mp.cut.chunk, blk = ggml_blck_size(orig.type);
                if (n_parts < 1 || part < 0 || part >= n_parts || (n_cards > 1 && n_parts != n_cards))
                    throw std::runtime_error("exp_cache: part " + std::to_string(part) + " of " + std::to_string(n_parts) + " of " + orig.name +
                                             " asked for on " + std::to_string(n_cards) + " card(s)");
                if (d > 1 || C < n_parts || C % n_parts || orig.ne[d] % C || (d == 0 && (C / n_parts) % blk))
                    throw std::runtime_error("exp_cache: cannot cut " + orig.name + " into " + std::to_string(n_parts) + " equal parts");
                mp.sh.ne[d] = orig.ne[d] / n_parts;
            }
            mp.L = weight_layout(mp.sh);
            if (mp.cut.dim == 1 && mp.cut.full && mp.sh.ne[1] > 64) {
                const V4Layout F = weight_layout(orig);
                const int64_t nm = mp.sh.ne[2] * mp.sh.ne[3];
                mp.L = F.r4 ? row4_layout(mp.sh.type, mp.sh.ne[0], mp.sh.ne[1], nm)
                     : F.row ? row_layout(mp.sh.type, mp.sh.ne[0], mp.sh.ne[1], nm)
                     : v4_layout(mp.sh.type, mp.sh.ne[0], mp.sh.ne[1], nm);
            }
            if (mp.cut.dim == 1 && mp.cut.same) mp.L.cut = n_parts;
            const int ne = (int) mp.L.n_mat;
            if (m == 0) lp.ne = ne;
            else if (ne != lp.ne) throw std::runtime_error("exp_cache: expert count mismatch in layer");
            lp.off[m] = cur_off;
            cur_off += align256(mp.L.mat_bytes);
            lp.mats.push_back(mp);
        }
        lp.slot_bytes = cur_off + 256;   // 256B slack past final matrix superblock
        total_all_bytes += (size_t) lp.ne * lp.slot_bytes;
        max_slot_bytes = std::max(max_slot_bytes, lp.slot_bytes);
        total_ptrs += (size_t) lp.ne * lp.mats.size();
        total_hits += (size_t) lp.ne;
        preps.push_back(std::move(lp));
    }

    // The experts' use in earlier runs (G9_EXP_PROFILE): the initial scores, and which experts start in HBM2
    ExpProfile prof;
    bool have_prof = false;
    if (!cfg_.profile.empty()) {
        std::lock_guard<std::mutex> lock(g_lead_mu);
        if (peer_) {
            if ((have_prof = g_lead_ok)) prof = g_lead_profile;
        } else {
            std::vector<int> idx, ne;
            for (const LayerPrep & lp : preps) { idx.push_back(lp.layer_idx); ne.push_back(lp.ne); }
            std::string why;
            const ExpProfileRead r = exp_profile_read(cfg_.profile, prof, &why);
            if (r == ExpProfileRead::ok) why = exp_profile_mismatch(prof, idx, ne);
            have_prof = r == ExpProfileRead::ok && why.empty();
            if (r == ExpProfileRead::missing) {
                if (verbose) fprintf(stderr, "exp_cache: no profile at %s yet: starting cold\n", cfg_.profile.c_str());
            } else if (!have_prof) {
                fprintf(stderr, "exp_cache: warning: profile %s ignored: %s%s\n", cfg_.profile.c_str(), why.c_str(),
                        r == ExpProfileRead::ok && cfg_.profile_save ? " (replaced by this model's on exit; G9_EXP_PROFILE_SAVE=0 keeps it)" : "");
            }
            g_lead_ok = have_prof;
            g_lead_profile = have_prof ? prof : ExpProfile{};
        }
        if (have_prof && prof.score.size() != preps.size()) throw std::runtime_error("exp_cache: the cards of the row split have different layers");
    }

    // Decide HBM2 budget across all layers, for the card with the least free memory: auto_fit takes what is left beside reserve_hbm,
    // an explicit _PCT / _GB what it asks for, or auto_fit's size when the card cannot hold that at all.
    max_slot_bytes_ = max_slot_bytes;
    const int stage_cap_est = (cfg_.async_swap && max_slot_bytes > 0)
        ? std::min(cfg_.max_swaps, std::max(1, std::min(8, (int) ((16ULL << 20) / max_slot_bytes))))
        : 0;
    const int la_cap_est = (cfg_.lookahead && max_slot_bytes > 0) ? (2 * cfg_.lookahead_slots) : 0;

    size_t hbm_budget = total_all_bytes;
    const bool explicit_size = cfg_.pct >= 0.0 || cfg_.hbm_gb >= 0.0;
    if (cfg_.pct >= 0.0) hbm_budget = (size_t) ((double) total_all_bytes * (cfg_.pct / 100.0));
    else if (cfg_.hbm_gb >= 0.0) hbm_budget = (size_t) std::min((double) total_all_bytes, cfg_.hbm_gb * (double) (1ULL << 30));
    const size_t asked = hbm_budget;
    if (!force_n_hbm) {
        size_t free_b = hbm_free(dev_);
        for (int d : peer_devs) free_b = std::min(free_b, hbm_free(d));
        const bool may_spill = (hbm_budget < total_all_bytes) || cfg_.elastic || !explicit_size;
        size_t keep = total_ptrs * sizeof(uint8_t *) + total_hits * sizeof(uint32_t) + (16ULL << 20);
        if (may_spill) keep += (size_t) (stage_cap_est + la_cap_est) * max_slot_bytes;
        if (cfg_.elastic)
            for (const LayerPrep & lp : preps) keep += exp_chunk_slack(lp.ne, lp.slot_bytes, exp_chunk_slots(lp.slot_bytes));
        const size_t room = free_b > keep ? free_b - keep : 0, fit = room > reserve_hbm ? room - reserve_hbm : 0;
        if (hbm_budget > (explicit_size ? room : fit)) {
            if (explicit_size)
                fprintf(stderr, "exp_cache: %s asks for %.2f GiB of experts in VRAM%s, but only %.2f GiB is free: using %.2f GiB\n",
                        cfg_.pct >= 0.0 ? "G9_EXP_CACHE_PCT" : "G9_EXP_CACHE_GB", gib((double) hbm_budget), n_cards > 1 ? " a card" : "",
                        gib((double) room), gib((double) fit));
            hbm_budget = fit;
        }
    }

    const double frac = total_all_bytes ? std::max(0.0, std::min(1.0, (double) hbm_budget / (double) total_all_bytes)) : 1.0;

    // HBM2 experts a layer: rank 0's counts, or by need with a profile, or the same share of every layer
    std::vector<int> n_ne, n_hbm, n_per;
    std::vector<size_t> n_slot;
    for (const LayerPrep & lp : preps) {
        n_ne.push_back(lp.ne);
        n_slot.push_back(lp.slot_bytes);
        n_per.push_back(cfg_.elastic ? exp_chunk_slots(lp.slot_bytes) : 0);
    }
    const bool weighted = have_prof && !force_n_hbm && cfg_.profile_weight;
    if (weighted) n_hbm = exp_weighted_counts(n_ne, n_slot, prof.score, std::min(hbm_budget, total_all_bytes));
    else
        for (size_t li = 0; li < preps.size(); ++li) {
            const int nh = (force_n_hbm && li < force_n_hbm->size()) ? (*force_n_hbm)[li]
                                                                     : (int) std::floor((double) n_ne[li] * frac + 1e-6);
            n_hbm.push_back(std::max(0, std::min(n_ne[li], nh)));
        }
    std::vector<int> spill(preps.size(), 0);   // HBM2 slots with GTT room to leave
    if (cfg_.elastic) spill = exp_elastic_spill(n_ne, n_hbm, n_slot, n_per, cfg_.elastic_gb);

    layers_.resize(preps.size());
    layer_map_.assign((size_t) std::max(0, max_layer_idx + 1), -1);
    size_t hbm_total = 0;
    size_t gtt_total = 0;
    tot_hbm_exps_ = 0;
    tot_exps_ = 0;

    for (size_t li = 0; li < preps.size(); ++li) {
        const LayerPrep & lp = preps[li];
        Layer & L = layers_[li];
        L.layer_idx = lp.layer_idx;
        L.ne = lp.ne;
        L.n_mats = (int) lp.mats.size();
        L.slot_bytes = lp.slot_bytes;
        for (int m = 0; m < L.n_mats; ++m) L.mat_off[m] = lp.off[m];
        L.score.assign(L.ne, 0.0f);
        if (have_prof) L.score = prof.score[li];
        if ((int) L.score.size() != L.ne) throw std::runtime_error("exp_cache: the cards of the row split have different expert counts");
        L.per = n_per[li];
        L.s.place(exp_hot_order(L.score), n_hbm[li], L.per, spill[li]);
        L.gtt_off = gtt_total;
        hbm_total += (size_t) L.s.n_hbm * L.slot_bytes;
        gtt_total += (size_t) L.s.gtt_cap * L.slot_bytes;
        tot_hbm_exps_ += L.s.n_hbm;
        tot_exps_ += L.ne;
        layer_map_[L.layer_idx] = (int) li;
    }

    // Allocate pinned non-coherent mapped GTT slab (includes per-layer 1-slot spare areas for lossless swaps).
    const bool need_gtt = gtt_total > 0;
    if (need_gtt) {
        check_pinned(gtt_total, n_cards, cfg_.elastic);   // rank 0 of a row split checks for all cards, before any packing
        unsigned hflags = hipHostMallocMapped | hipHostMallocPortable;
#ifdef hipHostMallocNonCoherent
        hflags |= hipHostMallocNonCoherent;
#endif
        void * hp = nullptr, * dp = nullptr;
        if (const hipError_t e = hipHostMalloc(&hp, gtt_total, hflags); e != hipSuccess) {
            char msg[256];
            snprintf(msg, sizeof msg, "exp_cache: could not allocate %.2f GiB of pinned host memory for the experts kept outside VRAM (%s)",
                     gib((double) gtt_total), hipGetErrorString(e));
            throw std::runtime_error(msg);
        }
        gtt_host_ = (uint8_t *) hp;
        gtt_bytes_ = gtt_total;
        G9_CK(hipHostGetDevicePointer(&dp, hp, 0));
        gtt_dev_ = (uint8_t *) dp;
    }

    if (cfg_.elastic) {
        for (Layer & L : layers_)
            for (int k : L.s.chunks) add_chunk(L, DevBuf(exp_chunk_bytes(k, L.slot_bytes)), k);
        hbm_limit_ = explicit_size ? std::max(asked, active_hbm_bytes()) : SIZE_MAX;
    } else if (hbm_total > 0) {
        hbm_slab_.alloc(hbm_total);
        uint8_t * p = hbm_slab_.as<uint8_t>();
        for (Layer & L : layers_)
            for (int i = 0; i < L.s.n_hbm; ++i, p += L.slot_bytes) L.hslot.push_back(p);
    }
    ptrs_buf_.alloc(total_ptrs * sizeof(const uint8_t *));
    hits_buf_.alloc(total_hits * sizeof(uint32_t));
    G9_CK(hipMemset(hits_buf_.p, 0, hits_buf_.n));
    h_hits_.resize(total_hits, 0);

    // Allocate async swap staging HBM2 slots and optional lookahead prefetch ring when GTT tier is active.
    stage_cap_ = 0;
    if (need_gtt && cfg_.async_swap && stage_cap_est > 0 && max_slot_bytes_ > 0) {
        for (int cap = stage_cap_est; cap >= 1; cap /= 2) {
            if (try_alloc(dev_, (size_t) cap * max_slot_bytes_, stage_buf_)) {
                stage_cap_ = cap;
                ensure_copy_stream();
                break;
            }
        }
    }
    if (need_gtt && cfg_.lookahead && la_cap_est > 0 && max_slot_bytes_ > 0) {
        (void) enable_lookahead(la_cap_est);
    }

    // Pack and upload every layer's experts into the slots ExpSlots::place gave them (without a profile: 0 .. n_hbm - 1 in HBM2).
    std::vector<const uint8_t *> h_ptrs(total_ptrs, nullptr);
    size_t ptr_cursor = 0;
    size_t hit_cursor = 0;

    // Reusable pinned staging buffer for HBM2 experts: at most 64 MiB (a larger expert: one expert), a layer goes up in chunks.
    size_t max_hbm_layer = 0;
    for (const Layer & L : layers_) max_hbm_layer = std::max(max_hbm_layer, (size_t) L.s.n_hbm * L.slot_bytes);
    const size_t stage_bytes = std::min(max_hbm_layer, std::max((size_t) 64 << 20, max_slot_bytes));
    void * stage_p = nullptr;
    if (stage_bytes > 0) G9_CK(hipHostMalloc(&stage_p, stage_bytes));
    uint8_t * stage = (uint8_t *) stage_p;

    std::vector<uint8_t> cutbuf;
    std::vector<uint8_t> packbuf[4];   // the layer's matrices, packed (pageable)

    for (size_t li = 0; li < preps.size(); ++li) {
        const LayerPrep & lp = preps[li];
        Layer & L = layers_[li];
        L.d_hits = hits_buf_.as<uint32_t>() + hit_cursor;
        hit_cursor += (size_t) L.ne;

        std::vector<int> in_slot(L.hslot.size());   // expert of each HBM2 slot
        for (int e = 0; e < L.ne; ++e) if (L.s.loc[e] >= 0) in_slot[(size_t) L.s.loc[e]] = e;
        const uint8_t * gtt_base_dev = gtt_dev_ ? gtt_dev_ + L.gtt_off : nullptr;
        uint8_t * gtt_base_host = gtt_host_ ? gtt_host_ + L.gtt_off : nullptr;

        for (int m = 0; m < L.n_mats; ++m) {
            L.d_ptrs[m] = ptrs_buf_.as<const uint8_t *>() + ptr_cursor;
            const MatPrep & mp = lp.mats[m];
            const TensorInfo & full = *mp.orig;
            const TensorInfo & sh = mp.sh;
            const uint8_t * src = f.data(full);

            if (mp.cut.dim >= 0) {
                const size_t rb = ggml_row_size(full.type, full.ne[0]);
                const size_t orb = ggml_row_size(sh.type, sh.ne[0]);
                const int64_t nmat = full.ne[2] * full.ne[3];
                const int64_t own = mp.cut.chunk / n_parts;   // rows or row elements kept of each chunk
                cutbuf.resize(orb * (size_t) (sh.ne[1] * nmat));
                uint8_t * o = cutbuf.data();
                for (int64_t em = 0; em < nmat; ++em) {
                    const uint8_t * mp_src = src + (size_t) (em * full.ne[1]) * rb;
                    if (mp.cut.dim == 1) {
                        for (int64_t c0 = 0; c0 < full.ne[1]; c0 += mp.cut.chunk, o += (size_t) own * rb)
                            memcpy(o, mp_src + (size_t) (c0 + part * own) * rb, (size_t) own * rb);
                    } else {
                        const size_t hb = ggml_row_size(full.type, own);
                        for (int64_t r = 0; r < full.ne[1]; ++r)
                            for (int64_t c0 = 0; c0 < full.ne[0]; c0 += mp.cut.chunk, o += hb)
                                memcpy(o, mp_src + (size_t) r * rb + ggml_row_size(full.type, c0 + part * own), hb);
                    }
                }
                src = cutbuf.data();
            }

            // Pack all NE matrices in parallel with OpenMP, then scatter the GTT experts into their bundled slots.
            packbuf[m].resize(mp.L.bytes);
            v4_pack(mp.L, src, packbuf[m].data());

            for (int e = 0; e < L.ne; ++e) {
                const uint8_t * packed_e = packbuf[m].data() + (size_t) e * mp.L.mat_bytes;
                if (L.s.loc[e] >= 0) {   // uploaded below
                    h_ptrs[ptr_cursor + e] = L.hslot[(size_t) L.s.loc[e]] + L.mat_off[m];
                } else {
                    const int g = -L.s.loc[e] - 1;
                    memcpy(gtt_base_host + (size_t) g * L.slot_bytes + L.mat_off[m], packed_e, mp.L.mat_bytes);
                    h_ptrs[ptr_cursor + e] = gtt_base_dev + (size_t) g * L.slot_bytes + L.mat_off[m];
                }
            }
            ptr_cursor += (size_t) L.ne;

            // Register DevMat into Weights with exps pointing to the fixed HBM2 pointer table.
            w.add_mat(full.name, DevMat{mp.L, nullptr, L.d_ptrs[m]});
        }

        const int per = (int) std::min<size_t>((size_t) L.ne, stage_bytes / L.slot_bytes);   // experts a chunk (>= 1 when n_hbm > 0)
        int s0 = 0;
        for (int left : L.s.chunks)   // a copy stays inside one allocation
            for (int n = 0; left > 0; left -= n, s0 += n) {
                n = std::min(per, left);
                for (int m = 0; m < L.n_mats; ++m) {
                    const size_t mb = lp.mats[m].L.mat_bytes;
                    for (int i = 0; i < n; ++i)
                        memcpy(stage + (size_t) i * L.slot_bytes + L.mat_off[m], packbuf[m].data() + (size_t) in_slot[(size_t) (s0 + i)] * mb, mb);
                }
                G9_CK(hipMemcpy(L.hslot[(size_t) s0], stage, (size_t) n * L.slot_bytes, hipMemcpyHostToDevice));
            }
    }

    if (stage_p) G9_CK(hipHostFree(stage_p));
    G9_CK(hipMemcpy(ptrs_buf_.p, h_ptrs.data(), total_ptrs * sizeof(const uint8_t *), hipMemcpyHostToDevice));

    if (verbose) {
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr,
                "exp_cache(dev %d): %zu layers, %d/%d experts in HBM2 (%.1f%%: %.2f GiB HBM2 + %.2f GiB pinned GTT), promote=%d, async=%d%s, %.1f s\n",
                dev_, layers_.size(), tot_hbm_exps_, tot_exps_,
                tot_exps_ ? 100.0 * tot_hbm_exps_ / tot_exps_ : 0.0,
                hbm_bytes() / (double) (1ULL << 30), gtt_bytes_ / (double) (1ULL << 30),
                cfg_.promote_every, async_enabled() ? stage_cap_ : 0,
                lookahead_enabled() ? (", lookahead=" + std::to_string(lookahead_cap_)).c_str() : "", sec);
        if (have_prof) {
            const auto mm = std::minmax_element(n_hbm.begin(), n_hbm.end());
            fprintf(stderr, "exp_cache(dev %d): hottest experts of %s in HBM2, %d to %d a layer\n", dev_, cfg_.profile.c_str(), *mm.first, *mm.second);
        }
        if (cfg_.elastic) {
            size_t nc = 0, can = 0;
            for (size_t li = 0; li < layers_.size(); ++li) { nc += layers_[li].bufs.size(); can += (size_t) spill[li] * layers_[li].slot_bytes; }
            fprintf(stderr, "exp_cache(dev %d): elastic: %zu HBM2 chunks, %.2f GiB can move to GTT\n", dev_, nc, gib((double) can));
        }
    }
}

static void patch_ptrs(const std::vector<ExpPatchOp> & ops, hipStream_t st) {
    for (size_t i0 = 0; i0 < ops.size(); i0 += 64) {
        ExpPatchBatch b{};
        b.n = (int) std::min<size_t>(64, ops.size() - i0);
        for (int i = 0; i < b.n; ++i) b.ops[i] = ops[i0 + i];
        k_exp_patch<<<1, 64, 0, st>>>(b);
    }
}

void ExpCache::apply_swaps(const std::vector<SwapReq> & swaps, hipStream_t st) {
    if (swaps.empty() || !gtt_host_ || !tot_hbm_exps_) return;
    ScopedDev ds(dev_);
    std::vector<ExpPatchOp> ops;
    ops.reserve(swaps.size() * 2 * 4);

    for (const SwapReq & sw : swaps) {
        Layer & L = layers_[sw.li];
        // Residency bookkeeping: evicted hot_e takes sslot, cold_e takes hslot, old gslot becomes free.
        int hslot = 0, gslot = 0, sslot = 0;
        if (!L.s.swap(sw.hot_e, sw.cold_e, hslot, gslot, sslot)) continue;

        uint8_t * hbm_p = L.hslot[(size_t) hslot];
        uint8_t * gtt_cold_host = gtt_host_ + L.gtt_off + (size_t) gslot * L.slot_bytes;
        uint8_t * gtt_spare_host = gtt_host_ + L.gtt_off + (size_t) sslot * L.slot_bytes;
        const uint8_t * gtt_spare_dev = gtt_dev_ + L.gtt_off + (size_t) sslot * L.slot_bytes;

        // Exclusive lossless swap via a free GTT slot of this layer (all stream-ordered on `st`).
        G9_CK(hipMemcpyAsync(gtt_spare_host, hbm_p, L.slot_bytes, hipMemcpyDeviceToHost, st));
        G9_CK(hipMemcpyAsync(hbm_p, gtt_cold_host, L.slot_bytes, hipMemcpyHostToDevice, st));

        for (int m = 0; m < L.n_mats; ++m) {
            ops.push_back(ExpPatchOp{L.d_ptrs[m] + sw.hot_e, gtt_spare_dev + L.mat_off[m]});
            ops.push_back(ExpPatchOp{L.d_ptrs[m] + sw.cold_e, hbm_p + L.mat_off[m]});
        }
    }
    patch_ptrs(ops, st);
}

// ---- async DMA swap stream (G9_EXP_ASYNC=1) ----
// Phase 1 (begin_async_swaps): copies hot_e (HBM2 -> free GTT slot) and cold_e (GTT -> HBM2 staging slot) on copy_st_
// while the GPU runs decode on compute_st. Neither destination is referenced by any d_ptrs entry, so there are zero data races.
// Phase 2 (commit_async_swaps): once copy_ev_ completes, compute_st waits on copy_ev_ (no-op if already done), executes a fast
// 484 GB/s HBM2 D2D copy stage -> hslot, and patches fixed-address d_ptrs in place (k_exp_patch), keeping HIP decode graphs valid.
size_t ExpCache::begin_async_swaps(const std::vector<SwapReq> & swaps, size_t start_idx, hipStream_t compute_st) {
    if (start_idx >= swaps.size() || !gtt_host_ || !tot_hbm_exps_ || !copy_st_ || stage_cap_ <= 0) return 0;
    ScopedDev ds(dev_);
    G9_CK(hipEventRecord(comp_ev_, compute_st));
    G9_CK(hipStreamWaitEvent(copy_st_, comp_ev_, 0));

    std::vector<int> used_gfree(layers_.size(), 0);
    size_t consumed = 0;
    for (size_t i = start_idx; i < swaps.size() && (int) pending_swaps_.size() < stage_cap_; ++i) {
        const SwapReq & sw = swaps[i];
        Layer & L = layers_[(size_t) sw.li];
        const int hslot = L.s.loc[(size_t) sw.hot_e];
        const int gslot = -L.s.loc[(size_t) sw.cold_e] - 1;
        if (hslot < 0 || gslot < 0) { ++consumed; continue; }
        if (used_gfree[(size_t) sw.li] >= (int) L.s.gfree.size()) break;

        bool dup = false;
        for (const PendingSwap & p : pending_swaps_) {
            if (p.li == sw.li && (p.hot_e == sw.hot_e || p.cold_e == sw.cold_e)) { dup = true; break; }
        }
        if (dup) break;

        const int sslot = L.s.gfree[L.s.gfree.size() - 1 - (size_t) used_gfree[(size_t) sw.li]];
        ++used_gfree[(size_t) sw.li];
        const int stage_idx = (int) pending_swaps_.size();

        uint8_t * hbm_p = L.hslot[(size_t) hslot];
        uint8_t * gtt_cold_host = gtt_host_ + L.gtt_off + (size_t) gslot * L.slot_bytes;
        uint8_t * gtt_spare_host = gtt_host_ + L.gtt_off + (size_t) sslot * L.slot_bytes;
        uint8_t * stage_p = stage_buf_.as<uint8_t>() + (size_t) stage_idx * max_slot_bytes_;

        G9_CK(hipMemcpyAsync(gtt_spare_host, hbm_p, L.slot_bytes, hipMemcpyDeviceToHost, copy_st_));
        G9_CK(hipMemcpyAsync(stage_p, gtt_cold_host, L.slot_bytes, hipMemcpyHostToDevice, copy_st_));

        pending_swaps_.push_back(PendingSwap{sw.li, sw.hot_e, sw.cold_e, hslot, gslot, sslot, stage_idx});
        ++consumed;
    }
    if (!pending_swaps_.empty()) {
        G9_CK(hipEventRecord(copy_ev_, copy_st_));
    }
    return consumed;
}

bool ExpCache::async_swaps_ready() const {
    if (pending_swaps_.empty()) return true;
    ScopedDev ds(dev_);
    const hipError_t e = hipEventQuery(copy_ev_);
    if (e == hipSuccess) return true;
    if (e == hipErrorNotReady) return false;
    G9_CK(e);
    return false;
}

void ExpCache::commit_async_swaps(hipStream_t compute_st, bool count_stats) {
    if (pending_swaps_.empty()) return;
    ScopedDev ds(dev_);
    G9_CK(hipStreamWaitEvent(compute_st, copy_ev_, 0));

    std::vector<ExpPatchOp> ops;
    ops.reserve(pending_swaps_.size() * 2 * 4);
    for (const PendingSwap & ps : pending_swaps_) {
        Layer & L = layers_[(size_t) ps.li];
        // Update ExpSlots residency identically to ExpSlots::swap, handling multiple slots per layer cleanly.
        for (auto it = L.s.gfree.rbegin(); it != L.s.gfree.rend(); ++it) {
            if (*it == ps.sslot) { *it = ps.gslot; break; }
        }
        L.s.loc[(size_t) ps.hot_e] = -(ps.sslot + 1);
        L.s.loc[(size_t) ps.cold_e] = ps.hslot;

        uint8_t * hbm_p = L.hslot[(size_t) ps.hslot];
        const uint8_t * stage_p = stage_buf_.as<uint8_t>() + (size_t) ps.stage_idx * max_slot_bytes_;
        const uint8_t * gtt_spare_dev = gtt_dev_ + L.gtt_off + (size_t) ps.sslot * L.slot_bytes;

        G9_CK(hipMemcpyAsync(hbm_p, stage_p, L.slot_bytes, hipMemcpyDeviceToDevice, compute_st));
        for (int m = 0; m < L.n_mats; ++m) {
            ops.push_back(ExpPatchOp{L.d_ptrs[m] + ps.hot_e, gtt_spare_dev + L.mat_off[m]});
            ops.push_back(ExpPatchOp{L.d_ptrs[m] + ps.cold_e, hbm_p + L.mat_off[m]});
        }
        if (count_stats) {
            ++L.swaps;
            ++stat_swaps_;
            ++stat_async_swaps_;
        }
    }
    patch_ptrs(ops, compute_st);
    G9_CK(hipEventRecord(comp_ev_, compute_st));
    pending_swaps_.clear();
}

bool ExpCache::poll_async_swaps(hipStream_t st, ExpCache * peer, hipStream_t peer_st) {
    const std::vector<ExpCache *> p = one_peer(peer);
    return poll_async_swaps_n(st, p, std::vector<hipStream_t>(p.size(), peer_st));
}

bool ExpCache::poll_async_swaps_n(hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) {
    if (pending_swaps_.empty()) return false;
    check_peers(peers, peer_sts);
    if (!async_swaps_ready()) return false;
    for (ExpCache * p : peers) {
        if (!p->async_swaps_ready()) return false;
    }
    commit_async_swaps(st, true);
    for (size_t i = 0; i < peers.size(); ++i) peers[i]->commit_async_swaps(peer_sts[i], false);
    return true;
}

void ExpCache::flush_async_swaps(hipStream_t st, ExpCache * peer, hipStream_t peer_st) {
    const std::vector<ExpCache *> p = one_peer(peer);
    flush_async_swaps_n(st, p, std::vector<hipStream_t>(p.size(), peer_st));
}

void ExpCache::flush_async_swaps_n(hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) {
    if (pending_swaps_.empty()) return;
    check_peers(peers, peer_sts);
    commit_async_swaps(st, true);
    for (size_t i = 0; i < peers.size(); ++i) peers[i]->commit_async_swaps(peer_sts[i], false);
}

// ---- routing lookahead prefetch queue (G9_EXP_LOOKAHEAD=1) ----

int ExpCache::enable_lookahead(int ring_slots) {
    if (!active() || !gtt_host_ || max_slot_bytes_ == 0) return 0;
    const int want = ring_slots > 0 ? ring_slots : std::max(2, 2 * cfg_.lookahead_slots);
    if (lookahead_cap_ >= want && copy_st_) return lookahead_cap_;
    if (lookahead_cap_ > 0) return lookahead_cap_;   // keep existing ring intact
    ScopedDev ds(dev_);
    for (int cap = want; cap >= 1; cap /= 2) {
        if (try_alloc(dev_, (size_t) cap * max_slot_bytes_, lookahead_buf_)) {
            ensure_copy_stream();
            lookahead_cap_ = cap;
            prefetch_ring_.resize((size_t) cap);
            uint8_t * base = lookahead_buf_.as<uint8_t>();
            for (int i = 0; i < cap; ++i) {
                PrefetchSlot & ps = prefetch_ring_[(size_t) i];
                ps.ptr = base + (size_t) i * max_slot_bytes_;
                G9_CK(hipEventCreateWithFlags(&ps.dma_ev, hipEventDisableTiming));
                G9_CK(hipEventCreateWithFlags(&ps.done_ev, hipEventDisableTiming));
            }
            return lookahead_cap_;
        }
    }
    return 0;
}

int ExpCache::prefetch_layer(int target_layer_idx, const int * expert_ids, int count) {
    if (!lookahead_enabled() || !gtt_host_ || !expert_ids || count <= 0) return 0;
    if (target_layer_idx < 0 || target_layer_idx >= (int) layer_map_.size()) return 0;
    const int li = layer_map_[(size_t) target_layer_idx];
    if (li < 0) return 0;
    const Layer & L = layers_[(size_t) li];
    ScopedDev ds(dev_);

    int enqueued = 0;
    for (int k = 0; k < count; ++k) {
        const int e = expert_ids[k];
        if (e < 0 || e >= L.ne || L.s.loc[(size_t) e] >= 0) continue;   // already resident in HBM2
        bool already = false;
        for (const PrefetchSlot & ps : prefetch_ring_) {
            if (ps.li == li && ps.expert == e && (ps.in_flight || ps.patched)) { already = true; break; }
        }
        if (already) continue;

        int chosen = -1;
        for (int tries = 0; tries < lookahead_cap_; ++tries) {
            const int idx = (prefetch_cursor_ + tries) % lookahead_cap_;
            const PrefetchSlot & cand = prefetch_ring_[(size_t) idx];
            if (!cand.in_flight && !cand.patched) {
                chosen = idx;
                prefetch_cursor_ = (idx + 1) % lookahead_cap_;
                break;
            }
        }
        if (chosen < 0) break;   // ring full

        PrefetchSlot & ps = prefetch_ring_[(size_t) chosen];
        if (ps.has_done_ev) {
            G9_CK(hipStreamWaitEvent(copy_st_, ps.done_ev, 0));
            ps.has_done_ev = false;
        }
        const int gslot = -L.s.loc[(size_t) e] - 1;
        const uint8_t * gtt_cold_host = gtt_host_ + L.gtt_off + (size_t) gslot * L.slot_bytes;
        G9_CK(hipMemcpyAsync(ps.ptr, gtt_cold_host, L.slot_bytes, hipMemcpyHostToDevice, copy_st_));
        G9_CK(hipEventRecord(ps.dma_ev, copy_st_));
        ps.li = li;
        ps.expert = e;
        ps.in_flight = true;
        ps.patched = false;
        ++enqueued;
        ++stat_la_enqueued_;
    }
    return enqueued;
}

int ExpCache::bind_prefetch(int target_layer_idx, hipStream_t compute_st, bool wait_for_dma) {
    if (!lookahead_enabled() || target_layer_idx < 0 || target_layer_idx >= (int) layer_map_.size()) return 0;
    const int li = layer_map_[(size_t) target_layer_idx];
    if (li < 0) return 0;
    const Layer & L = layers_[(size_t) li];
    ScopedDev ds(dev_);

    std::vector<ExpPatchOp> ops;
    int bound = 0;
    for (PrefetchSlot & ps : prefetch_ring_) {
        if (ps.li != li || !ps.in_flight || ps.patched) continue;
        if (!wait_for_dma) {
            const hipError_t e = hipEventQuery(ps.dma_ev);
            if (e == hipErrorNotReady) { ++stat_la_late_; continue; }
            if (e != hipSuccess) G9_CK(e);
        }
        G9_CK(hipStreamWaitEvent(compute_st, ps.dma_ev, 0));
        if (L.s.loc[(size_t) ps.expert] < 0) {
            for (int m = 0; m < L.n_mats; ++m) {
                ops.push_back(ExpPatchOp{L.d_ptrs[m] + ps.expert, ps.ptr + L.mat_off[m]});
            }
            ps.patched = true;
            ++bound;
            ++stat_la_bound_;
        }
        ps.in_flight = false;
    }
    if (!ops.empty()) patch_ptrs(ops, compute_st);
    return bound;
}

void ExpCache::release_prefetch(int layer_idx, hipStream_t compute_st) {
    if (!lookahead_enabled() || layer_idx < 0 || layer_idx >= (int) layer_map_.size()) return;
    const int li = layer_map_[(size_t) layer_idx];
    if (li < 0) return;
    const Layer & L = layers_[(size_t) li];
    ScopedDev ds(dev_);

    std::vector<ExpPatchOp> ops;
    std::vector<int> released_patched;
    for (int i = 0; i < lookahead_cap_; ++i) {
        PrefetchSlot & ps = prefetch_ring_[(size_t) i];
        if (ps.li != li) continue;
        if (ps.patched) {
            const int loc = L.s.loc[(size_t) ps.expert];
            const uint8_t * home = loc >= 0
                ? L.hslot[(size_t) loc]
                : (gtt_dev_ + L.gtt_off + (size_t) (-loc - 1) * L.slot_bytes);
            for (int m = 0; m < L.n_mats; ++m) {
                ops.push_back(ExpPatchOp{L.d_ptrs[m] + ps.expert, home + L.mat_off[m]});
            }
            released_patched.push_back(i);
        }
        ps.li = -1;
        ps.expert = -1;
        ps.in_flight = false;
        ps.patched = false;
    }
    if (!ops.empty()) {
        patch_ptrs(ops, compute_st);
        for (int idx : released_patched) {
            G9_CK(hipEventRecord(prefetch_ring_[(size_t) idx].done_ev, compute_st));
            prefetch_ring_[(size_t) idx].has_done_ev = true;
        }
    }
}

void ExpCache::flush_lookahead(hipStream_t compute_st) {
    if (!lookahead_enabled()) return;
    for (const Layer & L : layers_) release_prefetch(L.layer_idx, compute_st);
}

int ExpCache::prefetch_layer_n(int target_layer_idx, const int * expert_ids, int count, const std::vector<ExpCache *> & peers) {
    const int n = prefetch_layer(target_layer_idx, expert_ids, count);
    for (ExpCache * p : peers) {
        if (p && p->lookahead_enabled()) (void) p->prefetch_layer(target_layer_idx, expert_ids, count);
    }
    return n;
}

int ExpCache::bind_prefetch_n(int target_layer_idx, hipStream_t st, const std::vector<ExpCache *> & peers,
                              const std::vector<hipStream_t> & peer_sts, bool wait_for_dma) {
    if (!peers.empty()) check_peers(peers, peer_sts);
    const int n = bind_prefetch(target_layer_idx, st, wait_for_dma);
    for (size_t i = 0; i < peers.size(); ++i) {
        if (peers[i]->lookahead_enabled()) (void) peers[i]->bind_prefetch(target_layer_idx, peer_sts[i], wait_for_dma);
    }
    return n;
}

void ExpCache::release_prefetch_n(int layer_idx, hipStream_t st, const std::vector<ExpCache *> & peers,
                                  const std::vector<hipStream_t> & peer_sts) {
    if (!peers.empty()) check_peers(peers, peer_sts);
    release_prefetch(layer_idx, st);
    for (size_t i = 0; i < peers.size(); ++i) peers[i]->release_prefetch(layer_idx, peer_sts[i]);
}

void ExpCache::flush_lookahead_n(hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) {
    if (!peers.empty()) check_peers(peers, peer_sts);
    flush_lookahead(st);
    for (size_t i = 0; i < peers.size(); ++i) peers[i]->flush_lookahead(peer_sts[i]);
}

int ExpCache::oracle_prefetch(int target_layer_idx, const int * cold_ids, int count) {
    if (!active() || !gtt_host_ || !cold_ids || count <= 0) return 0;
    if (!lookahead_enabled()) {
        if (enable_lookahead(std::max(16, 2 * cfg_.lookahead_slots)) <= 0) return 0;
    }
    const int enq = prefetch_layer(target_layer_idx, cold_ids, count);
    stat_oracle_enqueued_ += (uint64_t) enq;
    return enq;
}

int ExpCache::oracle_prefetch_n(int target_layer_idx, const int * cold_ids, int count, const std::vector<ExpCache *> & peers) {
    const int n = oracle_prefetch(target_layer_idx, cold_ids, count);
    for (ExpCache * p : peers) {
        if (p) (void) p->oracle_prefetch(target_layer_idx, cold_ids, count);
    }
    return n;
}

int ExpCache::oracle_prefetch_batch_n(const std::vector<ExpOracleReq> & reqs, const std::vector<ExpCache *> & peers) {
    if (reqs.empty()) return 0;
    int total = 0;
    for (const ExpOracleReq & r : reqs) {
        if (r.expert_id < 0) continue;
        total += oracle_prefetch_n(r.layer_idx, &r.expert_id, 1, peers);
    }
    return total;
}

int ExpCache::bind_oracle_all(hipStream_t compute_st, bool wait_for_dma) {
    if (!lookahead_enabled()) return 0;
    int bound = 0;
    for (const Layer & L : layers_) bound += bind_prefetch(L.layer_idx, compute_st, wait_for_dma);
    stat_oracle_bound_ += (uint64_t) bound;
    return bound;
}

int ExpCache::bind_oracle_all_n(hipStream_t st, const std::vector<ExpCache *> & peers,
                                const std::vector<hipStream_t> & peer_sts, bool wait_for_dma) {
    if (!peers.empty()) check_peers(peers, peer_sts);
    const int n = bind_oracle_all(st, wait_for_dma);
    for (size_t i = 0; i < peers.size(); ++i) {
        if (peers[i]->lookahead_enabled()) (void) peers[i]->bind_oracle_all(peer_sts[i], wait_for_dma);
    }
    return n;
}

void ExpCache::release_oracle_all(hipStream_t compute_st) {
    flush_lookahead(compute_st);
}

void ExpCache::release_oracle_all_n(hipStream_t st, const std::vector<ExpCache *> & peers,
                                    const std::vector<hipStream_t> & peer_sts) {
    flush_lookahead_n(st, peers, peer_sts);
}

void ExpCache::check_peers(const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) const {
    if (peers.size() != peer_sts.size()) throw std::runtime_error("exp_cache: every peer card needs its stream");
    for (size_t i = 0; i < peers.size(); ++i)
        if (!peers[i] || peers[i] == this || !peers[i]->active() || std::find(peers.begin(), peers.begin() + (std::ptrdiff_t) i, peers[i]) != peers.begin() + (std::ptrdiff_t) i)
            throw std::runtime_error("exp_cache: the peers of a row split must be the other cards' loaded caches, each once");
}

// a two-card call's peer as a list: an absent or empty cache is no peer
static std::vector<ExpCache *> one_peer(ExpCache * p) { return p && p->active() ? std::vector<ExpCache *>{p} : std::vector<ExpCache *>{}; }

void ExpCache::collect_hits(hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts, float decay) {
    {
        ScopedDev ds(dev_);
        G9_CK(hipMemcpyAsync(h_hits_.data(), hits_buf_.p, hits_buf_.n, hipMemcpyDeviceToHost, st));
        G9_CK(hipMemsetAsync(hits_buf_.p, 0, hits_buf_.n, st));
        G9_CK(hipStreamSynchronize(st));
    }
    for (size_t i = 0; i < peers.size(); ++i) {
        ScopedDev ds(peers[i]->dev_);
        G9_CK(hipMemsetAsync(peers[i]->hits_buf_.p, 0, peers[i]->hits_buf_.n, peer_sts[i]));
    }
    const uint32_t * h = h_hits_.data();
    for (Layer & L : layers_) {
        uint64_t n = 0, in_hbm = 0;
        for (int e = 0; e < L.ne; ++e) {
            n += h[e];
            if (L.s.loc[e] >= 0) in_hbm += h[e];
            L.score[e] = L.score[e] * decay + (float) h[e];
        }
        L.lookups += n;
        L.hits += in_hbm;
        stat_lookups_ += n;
        stat_hits_ += in_hbm;
        h += L.ne;
    }
}

// ---- elastic HBM2 ----

void ExpCache::add_chunk(Layer & L, DevBuf && b, int slots) {
    for (int i = 0; i < slots; ++i) L.hslot.push_back(b.as<uint8_t>() + (size_t) i * L.slot_bytes);
    L.bufs.push_back(std::move(b));
}

void ExpCache::free_chunks(hipStream_t st) {
    ScopedDev ds(dev_);
    G9_CK(hipStreamSynchronize(st));   // the copies out of these chunks and the pointers to the new places are done
    for (Layer & L : layers_) {
        L.hslot.resize((size_t) L.s.n_hbm);
        while (L.bufs.size() > L.s.chunks.size()) L.bufs.pop_back();
    }
}

void ExpCache::check_elastic_peers(const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) const {
    if (peer_) throw std::runtime_error("exp_cache: resize the expert cache of a row split on rank 0, which passes the other ranks");
    if (n_peers_ && peers.size() != n_peers_)
        throw std::runtime_error("exp_cache: resizing the expert cache of a row split needs all " + std::to_string(1 + n_peers_) + " cards, not " +
                                 std::to_string(1 + peers.size()));
    check_peers(peers, peer_sts);
    for (size_t i = 0; i < peers.size(); ++i) {
        const ExpCache & p = *peers[i];
        bool same = p.cfg_.elastic && p.layers_.size() == layers_.size() && p.pending_swaps_ == pending_swaps_;
        for (size_t li = 0; same && li < layers_.size(); ++li)
            same = layers_[li].s.same(p.layers_[li].s) && layers_[li].slot_bytes == p.layers_[li].slot_bytes;
        if (!same) throw std::runtime_error("exp_cache: rank " + std::to_string(i + 1) + " of the row split does not hold the same experts as rank 0");
    }
}

std::vector<ExpPlanLayer> ExpCache::plan_layers() const {
    std::vector<ExpPlanLayer> r;
    r.reserve(layers_.size());
    for (const Layer & L : layers_) r.push_back(ExpPlanLayer{&L.s, &L.score, L.slot_bytes, L.per});
    return r;
}

void ExpCache::copy_moves(const Layer & L, const std::vector<ExpMove> & mv, std::vector<ExpPatchOp> & ops, hipStream_t st) {
    for (const ExpMove & x : mv) {
        const size_t gfrom = L.gtt_off + (size_t) (x.from < 0 ? -x.from - 1 : 0) * L.slot_bytes;
        const size_t gto = L.gtt_off + (size_t) (x.to < 0 ? -x.to - 1 : 0) * L.slot_bytes;
        void * dst = x.to < 0 ? gtt_host_ + gto : L.hslot[(size_t) x.to];
        const void * src = x.from < 0 ? gtt_host_ + gfrom : L.hslot[(size_t) x.from];
        const hipMemcpyKind kind = x.to < 0 ? hipMemcpyDeviceToHost : x.from < 0 ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice;
        G9_CK(hipMemcpyAsync(dst, src, L.slot_bytes, kind, st));
        const uint8_t * at = x.to < 0 ? gtt_dev_ + gto : L.hslot[(size_t) x.to];
        for (int m = 0; m < L.n_mats; ++m) ops.push_back(ExpPatchOp{L.d_ptrs[m] + x.e, at + L.mat_off[m]});
    }
}

void ExpCache::evict_coldest_to_gtt(const std::vector<int> & take, const ExpCache & lead, hipStream_t st) {
    ScopedDev ds(dev_);
    std::vector<ExpPatchOp> ops;   // each expert at most once: the ops of a batch run in any order
    for (size_t li = 0; li < layers_.size(); ++li) {
        Layer & L = layers_[li];
        tot_hbm_exps_ -= L.s.n_hbm;
        copy_moves(L, L.s.pop_chunks(take[li], lead.layers_[li].score), ops, st);
        tot_hbm_exps_ += L.s.n_hbm;
    }
    patch_ptrs(ops, st);
}

void ExpCache::promote_hottest(const std::vector<std::vector<int>> & sizes, const ExpCache & lead, hipStream_t st) {
    ScopedDev ds(dev_);
    std::vector<ExpPatchOp> ops;
    for (size_t li = 0; li < layers_.size(); ++li) {
        Layer & L = layers_[li];
        tot_hbm_exps_ -= L.s.n_hbm;
        copy_moves(L, L.s.push_chunks(sizes[li], lead.layers_[li].score), ops, st);
        tot_hbm_exps_ += L.s.n_hbm;
    }
    patch_ptrs(ops, st);
}

size_t ExpCache::shrink_hbm_by(size_t bytes_needed, hipStream_t st, ExpCache * peer, hipStream_t peer_st) {
    const std::vector<ExpCache *> p = one_peer(peer);
    return shrink_hbm_by_n(bytes_needed, st, p, std::vector<hipStream_t>(p.size(), peer_st));
}

size_t ExpCache::shrink_hbm_by_n(size_t bytes_needed, hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) {
    if (!elastic() || bytes_needed == 0) return 0;
    check_elastic_peers(peers, peer_sts);
    flush_async_swaps_n(st, peers, peer_sts);
    flush_lookahead_n(st, peers, peer_sts);
    const auto t0 = std::chrono::steady_clock::now();
    collect_hits(st, peers, peer_sts, 1.0f);   // what ran since the last step() counts too; step() does the decay
    size_t freed = 0;
    const std::vector<int> take = exp_plan_shrink(plan_layers(), bytes_needed, &freed);
    if (freed) {
        evict_coldest_to_gtt(take, *this, st);
        for (size_t i = 0; i < peers.size(); ++i) peers[i]->evict_coldest_to_gtt(take, *this, peer_sts[i]);
        free_chunks(st);
        for (size_t i = 0; i < peers.size(); ++i) peers[i]->free_chunks(peer_sts[i]);
        stat_freed_ += freed;
    }
    stat_elastic_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return freed;
}

static bool try_alloc(int dev, size_t bytes, DevBuf & b) {   // DevBuf::alloc ends the program when the card is full
    ScopedDev ds(dev);
    void * p = nullptr;
    const hipError_t e = hipMalloc(&p, bytes);
    if (e == hipErrorOutOfMemory) return false;
    G9_CK(e);
    b.release();
    b.p = p;
    b.n = bytes;
    return true;
}

size_t ExpCache::reclaim_hbm(size_t bytes_available, hipStream_t st, ExpCache * peer, hipStream_t peer_st) {
    const std::vector<ExpCache *> p = one_peer(peer);
    return reclaim_hbm_n(bytes_available, st, p, std::vector<hipStream_t>(p.size(), peer_st));
}

size_t ExpCache::reclaim_hbm_n(size_t bytes_available, hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) {
    if (!elastic()) return 0;
    check_elastic_peers(peers, peer_sts);
    flush_async_swaps_n(st, peers, peer_sts);
    flush_lookahead_n(st, peers, peer_sts);
    const size_t have = active_hbm_bytes();
    const size_t room = std::min(bytes_available, hbm_limit_ > have ? hbm_limit_ - have : 0);
    if (room < EXP_CHUNK_ALIGN || tot_hbm_exps_ == tot_exps_) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    collect_hits(st, peers, peer_sts, 1.0f);
    size_t got = 0;
    std::vector<std::vector<int>> sizes(layers_.size());
    for (const ExpGrow & g : exp_plan_grow(plan_layers(), room)) {
        const size_t n = exp_chunk_bytes(g.slots, layers_[(size_t) g.li].slot_bytes);
        std::vector<DevBuf> b(1 + peers.size());   // every card or none: what a refused chunk already has is freed here
        bool room_on_all = try_alloc(dev_, n, b[0]);
        for (size_t i = 0; room_on_all && i < peers.size(); ++i) room_on_all = try_alloc(peers[i]->dev_, n, b[i + 1]);
        if (!room_on_all) break;
        add_chunk(layers_[(size_t) g.li], std::move(b[0]), g.slots);
        for (size_t i = 0; i < peers.size(); ++i) peers[i]->add_chunk(peers[i]->layers_[(size_t) g.li], std::move(b[i + 1]), g.slots);
        sizes[(size_t) g.li].push_back(g.slots);
        got += n;
    }
    if (got) {
        promote_hottest(sizes, *this, st);
        for (size_t i = 0; i < peers.size(); ++i) peers[i]->promote_hottest(sizes, *this, peer_sts[i]);
        // a replayed graph's first kernels must find the copies done
        { ScopedDev ds(dev_); G9_CK(hipStreamSynchronize(st)); }
        for (size_t i = 0; i < peers.size(); ++i) { ScopedDev ds(peers[i]->dev_); G9_CK(hipStreamSynchronize(peer_sts[i])); }
        stat_reclaimed_ += got;
    }
    stat_elastic_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return got;
}

void ExpCache::step(int n_tokens, hipStream_t st, ExpCache * peer, hipStream_t peer_st) {
    const std::vector<ExpCache *> p = one_peer(peer);
    step_n(n_tokens, st, p, std::vector<hipStream_t>(p.size(), peer_st));
}

void ExpCache::step_n(int n_tokens, hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) {
    step_impl(n_tokens, st, peers, peer_sts, false);
}

void ExpCache::step_async_n(int n_tokens, hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) {
    step_impl(n_tokens, st, peers, peer_sts, true);
}

void ExpCache::step_impl(int n_tokens, hipStream_t st, const std::vector<ExpCache *> & peers,
                         const std::vector<hipStream_t> & peer_sts, bool force_defer) {
    if (!active() || n_tokens <= 0) return;
    check_peers(peers, peer_sts);
    if (n_peers_ && peers.size() != n_peers_ && !(n_peers_ == 1 && peers.empty()))   // two cards: rank 0 alone has always been let through
        throw std::runtime_error("exp_cache: a step of a row split needs all " + std::to_string(1 + n_peers_) + " cards, not " +
                                 std::to_string(1 + peers.size()));

    // Non-blocking poll: if a previous async swap batch finished on every rank, patch DevMat::exps now.
    if (has_pending_swaps()) {
        (void) poll_async_swaps_n(st, peers, peer_sts);
    }

    // nothing to swap when every expert is in HBM2 or every one in GTT: then only the statistics, a profile to write and the
    // next shrink_hbm_by() need the counters
    const bool can_swap = cfg_.promote_every > 0 && tot_hbm_exps_ > 0 && tot_hbm_exps_ < tot_exps_;
    const bool count = cfg_.stats || cfg_.elastic || (!cfg_.profile.empty() && cfg_.profile_save);
    const int cadence = can_swap ? cfg_.promote_every : (count ? 32 : 0);
    if (cadence <= 0) return;
    tok_acc_ += n_tokens;
    if (tok_acc_ < cadence) return;
    tok_acc_ = 0;

    const auto t0 = std::chrono::steady_clock::now();
    // Ensure any previous in-flight swap or active lookahead slot is settled before reading hits and selecting new swaps.
    if (has_pending_swaps()) flush_async_swaps_n(st, peers, peer_sts);
    if (lookahead_enabled()) flush_lookahead_n(st, peers, peer_sts);

    collect_hits(st, peers, peer_sts, 0.75f);

    struct Cand {
        int li, hot_e, cold_e;
        float gain;
    };
    std::vector<Cand> cands;

    size_t cursor = 0;
    for (size_t li = 0; li < layers_.size(); ++li) {
        Layer & L = layers_[li];
        const uint32_t * h = h_hits_.data() + cursor;
        cursor += (size_t) L.ne;

        if (cfg_.promote_every <= 0 || L.s.n_hbm == 0 || L.s.n_gtt() == 0) continue;

        // Collect hot experts (ascending score) and cold experts with >= 2 recent/decayed hits (descending score).
        std::vector<int> hots, colds;
        hots.reserve((size_t) L.s.n_hbm);
        colds.reserve((size_t) L.s.n_gtt());
        for (int e = 0; e < L.ne; ++e) {
            if (L.s.loc[e] >= 0) hots.push_back(e);
            else if (h[e] >= 2 || L.score[e] >= 2.0f) colds.push_back(e);
        }
        if (colds.empty()) continue;

        std::sort(hots.begin(), hots.end(), [&](int a, int b) { return L.score[a] < L.score[b]; });
        std::sort(colds.begin(), colds.end(), [&](int a, int b) { return L.score[a] > L.score[b]; });

        const int lim = std::min((int) hots.size(), (int) colds.size());
        for (int i = 0; i < lim; ++i) {
            const int v = hots[i], c = colds[i];
            const float sv = L.score[v], sc = L.score[c];
            // Hysteresis gate: require 25% margin (and at least +0.5) over victim to prevent thrashing.
            if (sc > sv * 1.25f + 0.5f) {
                cands.push_back(Cand{(int) li, v, c, sc - sv});
            } else {
                break;
            }
        }
    }

    if (!cands.empty()) {
        std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.gain > b.gain; });
        if ((int) cands.size() > cfg_.max_swaps) cands.resize((size_t) cfg_.max_swaps);

        std::vector<SwapReq> swaps;
        swaps.reserve(cands.size());
        for (const Cand & c : cands) swaps.push_back(SwapReq{c.li, c.hot_e, c.cold_e});

        bool all_async = async_enabled();
        for (ExpCache * p : peers) all_async &= p->async_enabled();

        if (all_async) {
            // Streaming decode / verify steps (n_tokens < cadence or <= 8) defer commit so copy_st_ overlaps with compute_st.
            // Bulk post-prefill / single-shot steps stream-order commit via hipStreamWaitEvent on st (zero host sync).
            const bool defer = force_defer || (n_tokens < cadence || n_tokens <= 8);
            if (defer) {
                // Pick one race-free wave across layers (at most gfree.size() per layer and stage_cap_ total).
                std::vector<int> used_gfree(layers_.size(), 0);
                std::vector<SwapReq> wave;
                int cap = stage_cap_;
                for (ExpCache * p : peers) cap = std::min(cap, p->stage_cap_);
                for (const SwapReq & sw : swaps) {
                    if ((int) wave.size() >= cap) break;
                    const Layer & L = layers_[(size_t) sw.li];
                    if (used_gfree[(size_t) sw.li] >= (int) L.s.gfree.size()) continue;
                    ++used_gfree[(size_t) sw.li];
                    wave.push_back(sw);
                }
                if (!wave.empty()) {
                    (void) begin_async_swaps(wave, 0, st);
                    for (size_t i = 0; i < peers.size(); ++i) (void) peers[i]->begin_async_swaps(wave, 0, peer_sts[i]);
                }
            } else {
                // Execute all swaps via copy_st_ -> hipEventRecord -> hipStreamWaitEvent(st) -> D2D + k_exp_patch.
                int cap = stage_cap_;
                for (ExpCache * p : peers) cap = std::min(cap, p->stage_cap_);
                std::vector<uint8_t> done(swaps.size(), 0);
                size_t remaining = swaps.size();
                while (remaining > 0) {
                    std::vector<int> used_gfree(layers_.size(), 0);
                    std::vector<SwapReq> wave;
                    for (size_t i = 0; i < swaps.size() && (int) wave.size() < cap; ++i) {
                        if (done[i]) continue;
                        const SwapReq & sw = swaps[i];
                        const Layer & L = layers_[(size_t) sw.li];
                        if (used_gfree[(size_t) sw.li] >= (int) L.s.gfree.size()) continue;
                        ++used_gfree[(size_t) sw.li];
                        wave.push_back(sw);
                        done[i] = 1;
                        --remaining;
                    }
                    if (wave.empty()) break;
                    (void) begin_async_swaps(wave, 0, st);
                    for (size_t i = 0; i < peers.size(); ++i) (void) peers[i]->begin_async_swaps(wave, 0, peer_sts[i]);
                    flush_async_swaps_n(st, peers, peer_sts);
                }
            }
        } else {
            for (const SwapReq & sw : swaps) ++layers_[(size_t) sw.li].swaps;
            apply_swaps(swaps, st);
            for (size_t i = 0; i < peers.size(); ++i) peers[i]->apply_swaps(swaps, peer_sts[i]);
            stat_swaps_ += swaps.size();
        }
    }

    stat_promote_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ---- ExpLookahead ----

void ExpLookahead::attach(ExpCache * cache, const std::vector<ExpCache *> & peers, float decay) {
    cache_ = cache;
    peers_ = peers;
    layer_indices_.clear();
    last_pred_ids_.clear();
    last_pred_li_ = -1;
    total_enqueued_ = 0;
    total_bound_ = 0;
    total_predicted_hits_ = 0;
    if (!cache_ || !cache_->active()) return;
    const int nl = cache_->n_layers();
    int max_ne = 0;
    layer_indices_.reserve((size_t) nl);
    for (int li = 0; li < nl; ++li) {
        const int idx = cache_->layer_idx_at(li);
        layer_indices_.push_back(idx);
        max_ne = std::max(max_ne, cache_->layer_num_experts(idx));
    }
    predictor_.init(nl, max_ne, decay);
}

int ExpLookahead::map_layer(int layer_idx) const {
    for (size_t i = 0; i < layer_indices_.size(); ++i) {
        if (layer_indices_[i] == layer_idx) return (int) i;
    }
    return -1;
}

int ExpLookahead::observe_and_prefetch(int cur_layer_idx, const int * active_ids, int k, int max_prefetch) {
    if (!cache_ || !active_ids || k <= 0) return 0;
    const int li = map_layer(cur_layer_idx);
    if (li < 0) return 0;

    // Score prior prediction accuracy on the current layer before updating.
    if (last_pred_li_ == li && !last_pred_ids_.empty()) {
        for (int j = 0; j < k; ++j) {
            if (std::find(last_pred_ids_.begin(), last_pred_ids_.end(), active_ids[j]) != last_pred_ids_.end()) {
                ++total_predicted_hits_;
            }
        }
    }

    predictor_.observe_layer(li, active_ids, k);

    last_pred_ids_.clear();
    last_pred_li_ = -1;
    if (!cache_->lookahead_enabled() || li + 1 >= (int) layer_indices_.size() || max_prefetch <= 0) return 0;

    const int next_layer_idx = layer_indices_[(size_t) (li + 1)];
    std::vector<int> pred((size_t) max_prefetch);
    const int n_pred = predictor_.predict(
        li, active_ids, k, pred.data(), max_prefetch,
        [&](int e) { return cache_->is_cold(next_layer_idx, e); });
    if (n_pred <= 0) return 0;

    pred.resize((size_t) n_pred);
    last_pred_ids_ = pred;
    last_pred_li_ = li + 1;
    const int enq = cache_->prefetch_layer_n(next_layer_idx, pred.data(), n_pred, peers_);
    total_enqueued_ += (uint64_t) enq;
    return enq;
}

int ExpLookahead::enqueue_predicted(int target_layer_idx, const int * predicted_ids, int count) {
    if (!cache_ || !cache_->lookahead_enabled() || !predicted_ids || count <= 0) return 0;
    const int enq = cache_->prefetch_layer_n(target_layer_idx, predicted_ids, count, peers_);
    total_enqueued_ += (uint64_t) enq;
    return enq;
}

int ExpLookahead::bind(int layer_idx, hipStream_t st, const std::vector<hipStream_t> & peer_sts, bool wait_for_dma) {
    if (!cache_ || !cache_->lookahead_enabled()) return 0;
    const int b = cache_->bind_prefetch_n(layer_idx, st, peers_, peer_sts, wait_for_dma);
    total_bound_ += (uint64_t) b;
    return b;
}

void ExpLookahead::release(int layer_idx, hipStream_t st, const std::vector<hipStream_t> & peer_sts) {
    if (!cache_ || !cache_->lookahead_enabled()) return;
    cache_->release_prefetch_n(layer_idx, st, peers_, peer_sts);
}

void ExpLookahead::reset_token() {
    predictor_.reset_stream();
    last_pred_ids_.clear();
    last_pred_li_ = -1;
}

} // namespace g9
