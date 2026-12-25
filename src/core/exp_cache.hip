#include "exp_cache.h"
#include "repack.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g9 {

static size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

ExpCacheCfg exp_cache_cfg() {
    ExpCacheCfg c;
    if (const char * e = getenv("G9_EXP_CACHE_PCT"); e && *e) {
        c.pct = std::max(0.0, std::min(100.0, atof(e)));
    }
    if (const char * e = getenv("G9_EXP_CACHE_GB"); e && *e) {
        c.hbm_gb = std::max(0.0, atof(e));
    }
    if (const char * e = getenv("G9_EXP_CACHE"); e && *e) {
        c.auto_fit = (strcmp(e, "auto") == 0 || strcmp(e, "AUTO") == 0 || atoi(e) != 0);
        char * end = nullptr;
        const bool zero = strtol(e, &end, 10) == 0 && end != e && !*end;
        if (zero || strcmp(e, "off") == 0 || strcmp(e, "OFF") == 0) c.pct = c.hbm_gb = -1.0;   // an explicit off wins over _PCT / _GB
    }
    if (const char * e = getenv("G9_EXP_PROMOTE"); e && *e) {
        c.promote_every = std::max(0, atoi(e));
    }
    if (const char * e = getenv("G9_EXP_MAX_SWAPS"); e && *e) {
        c.max_swaps = std::max(1, std::min(64, atoi(e)));
    }
    if (const char * e = getenv("G9_EXP_STATS"); e && *e) {
        c.stats = atoi(e) != 0;
    }
    return c;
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
static void check_pinned(size_t slab, int cards) {
    const long long room = g9_pinned_room();   // -1: unknown
    const double need = (double) slab * cards;
    if (room < 0 || (double) room >= need + (double) G9_PINNED_SPARE) return;
    char msg[768];
    snprintf(msg, sizeof msg,
             "exp_cache: the experts kept outside VRAM need %.2f GiB of pinned host memory%s, but only %.2f GiB is available "
             "(%.2f GiB free in the driver's GTT pool, by default half of the RAM for all cards and programs, less %.2f GiB kept for "
             "the runtime). Keep more experts in VRAM if the card has room (a higher G9_EXP_CACHE_PCT or G9_EXP_CACHE_GB, a smaller "
             "context), close other GPU programs, or enlarge the pool (kernel parameters amdgpu.gttsize, ttm.pages_limit)",
             gib(need), cards > 1 ? " (both cards)" : "", gib((double) std::max(0ll, room - G9_PINNED_SPARE)), gib((double) room),
             gib((double) G9_PINNED_SPARE));
    throw std::runtime_error(msg);
}

ExpCache::~ExpCache() {
    if (cfg_.stats && active() && ptrs_buf_.p) print_stats();   // not after a load that threw
    if (gtt_host_) {
        if (dev_ >= 0) { ScopedDev ds(dev_); (void) hipHostFree(gtt_host_); }
        else (void) hipHostFree(gtt_host_);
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
    fprintf(stderr, " | swaps=%llu (%.1f ms)\n", (unsigned long long) stat_swaps_, stat_promote_ms_);
}

uint32_t * ExpCache::hits_ptr(int layer_idx) const {
    if (layer_idx < 0 || layer_idx >= (int) layer_map_.size()) return nullptr;
    const int li = layer_map_[layer_idx];
    return li >= 0 ? layers_[li].d_hits : nullptr;
}

void ExpCache::load(const GGUFFile & f, Weights & w, const std::vector<ExpLayerSpec> & specs,
                    const std::function<TensorSlice(const TensorInfo &)> & slice, int part,
                    size_t reserve_hbm, bool verbose, const std::vector<int> * force_n_hbm, int peer_dev) {
    cfg_ = exp_cache_cfg();
    peer_ = force_n_hbm != nullptr;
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
                if (d > 1 || C < 2 || C % 2 || orig.ne[d] % C || (d == 0 && (C / 2) % blk))
                    throw std::runtime_error("exp_cache: cannot halve " + orig.name);
                mp.sh.ne[d] = orig.ne[d] / 2;
            }
            mp.L = weight_layout(mp.sh);
            if (mp.cut.dim == 1 && mp.cut.full && mp.sh.ne[1] > 64) {
                const V4Layout F = weight_layout(orig);
                const int64_t nm = mp.sh.ne[2] * mp.sh.ne[3];
                mp.L = F.r4 ? row4_layout(mp.sh.type, mp.sh.ne[0], mp.sh.ne[1], nm)
                     : F.row ? row_layout(mp.sh.type, mp.sh.ne[0], mp.sh.ne[1], nm)
                     : v4_layout(mp.sh.type, mp.sh.ne[0], mp.sh.ne[1], nm);
            }
            if (mp.cut.dim == 1 && mp.cut.same) mp.L.cut = 2;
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

    // Decide HBM2 budget across all layers, for the card with less free memory: auto_fit takes what is left beside reserve_hbm,
    // an explicit _PCT / _GB what it asks for, or auto_fit's size when the card cannot hold that at all.
    size_t hbm_budget = total_all_bytes;
    const bool explicit_size = cfg_.pct >= 0.0 || cfg_.hbm_gb >= 0.0;
    if (cfg_.pct >= 0.0) hbm_budget = (size_t) ((double) total_all_bytes * (cfg_.pct / 100.0));
    else if (cfg_.hbm_gb >= 0.0) hbm_budget = (size_t) std::min((double) total_all_bytes, cfg_.hbm_gb * (double) (1ULL << 30));
    if (!force_n_hbm) {
        size_t free_b = hbm_free(dev_);
        if (peer_dev >= 0) free_b = std::min(free_b, hbm_free(peer_dev));
        const size_t keep = total_ptrs * sizeof(uint8_t *) + total_hits * sizeof(uint32_t) + (16ULL << 20);
        const size_t room = free_b > keep ? free_b - keep : 0, fit = room > reserve_hbm ? room - reserve_hbm : 0;
        if (hbm_budget > (explicit_size ? room : fit)) {
            if (explicit_size)
                fprintf(stderr, "exp_cache: %s asks for %.2f GiB of experts in VRAM%s, but only %.2f GiB is free: using %.2f GiB\n",
                        cfg_.pct >= 0.0 ? "G9_EXP_CACHE_PCT" : "G9_EXP_CACHE_GB", gib((double) hbm_budget), peer_dev >= 0 ? " a card" : "",
                        gib((double) room), gib((double) fit));
            hbm_budget = fit;
        }
    }

    const double frac = total_all_bytes ? std::max(0.0, std::min(1.0, (double) hbm_budget / (double) total_all_bytes)) : 1.0;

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
        const int nh = (force_n_hbm && li < force_n_hbm->size()) ? (*force_n_hbm)[li]
                                                                 : (int) std::floor((double) L.ne * frac + 1e-6);
        L.n_hbm = std::max(0, std::min(L.ne, nh));
        L.n_gtt = L.ne - L.n_hbm;
        L.spare_gslot = (L.n_hbm > 0 && L.n_gtt > 0) ? L.n_gtt : -1;
        L.hbm_off = hbm_total;
        L.gtt_off = gtt_total;
        hbm_total += (size_t) L.n_hbm * L.slot_bytes;
        gtt_total += (size_t) (L.n_gtt + (L.spare_gslot >= 0 ? 1 : 0)) * L.slot_bytes;
        tot_hbm_exps_ += L.n_hbm;
        tot_exps_ += L.ne;
        L.loc.resize(L.ne);
        L.score.assign(L.ne, 0.0f);
        layer_map_[L.layer_idx] = (int) li;
    }

    // Allocate pinned non-coherent mapped GTT slab (includes per-layer 1-slot spare areas for lossless swaps).
    const bool need_gtt = gtt_total > 0;
    if (need_gtt) {
        check_pinned(gtt_total, peer_dev >= 0 ? 2 : 1);   // rank 0 of a row split checks for both cards, before any packing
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

    if (hbm_total > 0) hbm_slab_.alloc(hbm_total);
    ptrs_buf_.alloc(total_ptrs * sizeof(const uint8_t *));
    hits_buf_.alloc(total_hits * sizeof(uint32_t));
    G9_CK(hipMemset(hits_buf_.p, 0, hits_buf_.n));
    h_hits_.resize(total_hits, 0);

    // Pack and upload every layer's experts into HBM2 [0..n_hbm) and GTT [n_hbm..ne).
    std::vector<const uint8_t *> h_ptrs(total_ptrs, nullptr);
    size_t ptr_cursor = 0;
    size_t hit_cursor = 0;

    // Reusable pinned staging buffer for HBM2 experts: at most 64 MiB (a larger expert: one expert), a layer goes up in chunks.
    size_t max_hbm_layer = 0;
    for (const Layer & L : layers_) max_hbm_layer = std::max(max_hbm_layer, (size_t) L.n_hbm * L.slot_bytes);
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

        const uint8_t * hbm_base_dev = hbm_slab_.as<uint8_t>() + L.hbm_off;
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
                const int64_t half = mp.cut.chunk / 2;
                cutbuf.resize(orb * (size_t) (sh.ne[1] * nmat));
                uint8_t * o = cutbuf.data();
                for (int64_t em = 0; em < nmat; ++em) {
                    const uint8_t * mp_src = src + (size_t) (em * full.ne[1]) * rb;
                    if (mp.cut.dim == 1) {
                        for (int64_t c0 = 0; c0 < full.ne[1]; c0 += mp.cut.chunk, o += (size_t) half * rb)
                            memcpy(o, mp_src + (size_t) (c0 + part * half) * rb, (size_t) half * rb);
                    } else {
                        const size_t hb = ggml_row_size(full.type, half);
                        for (int64_t r = 0; r < full.ne[1]; ++r)
                            for (int64_t c0 = 0; c0 < full.ne[0]; c0 += mp.cut.chunk, o += hb)
                                memcpy(o, mp_src + (size_t) r * rb + ggml_row_size(full.type, c0 + part * half), hb);
                    }
                }
                src = cutbuf.data();
            }

            // Pack all NE matrices in parallel with OpenMP, then scatter the GTT experts into their bundled slots.
            packbuf[m].resize(mp.L.bytes);
            v4_pack(mp.L, src, packbuf[m].data());

            for (int e = 0; e < L.ne; ++e) {
                const uint8_t * packed_e = packbuf[m].data() + (size_t) e * mp.L.mat_bytes;
                if (e < L.n_hbm) {
                    L.loc[e] = e;   // uploaded below
                    h_ptrs[ptr_cursor + e] = hbm_base_dev + (size_t) e * L.slot_bytes + L.mat_off[m];
                } else {
                    const int g = e - L.n_hbm;
                    L.loc[e] = -(g + 1);
                    memcpy(gtt_base_host + (size_t) g * L.slot_bytes + L.mat_off[m], packed_e, mp.L.mat_bytes);
                    h_ptrs[ptr_cursor + e] = gtt_base_dev + (size_t) g * L.slot_bytes + L.mat_off[m];
                }
            }
            ptr_cursor += (size_t) L.ne;

            // Register DevMat into Weights with exps pointing to the fixed HBM2 pointer table.
            w.add_mat(full.name, DevMat{mp.L, nullptr, L.d_ptrs[m]});
        }

        const int per = (int) std::min<size_t>((size_t) L.ne, stage_bytes / L.slot_bytes);   // experts a chunk (>= 1 when n_hbm > 0)
        for (int e0 = 0; e0 < L.n_hbm; e0 += per) {
            const int n = std::min(per, L.n_hbm - e0);
            for (int m = 0; m < L.n_mats; ++m) {
                const size_t mb = lp.mats[m].L.mat_bytes;
                for (int i = 0; i < n; ++i)
                    memcpy(stage + (size_t) i * L.slot_bytes + L.mat_off[m], packbuf[m].data() + (size_t) (e0 + i) * mb, mb);
            }
            G9_CK(hipMemcpy(hbm_slab_.as<uint8_t>() + L.hbm_off + (size_t) e0 * L.slot_bytes, stage, (size_t) n * L.slot_bytes, hipMemcpyHostToDevice));
        }
    }

    if (stage_p) G9_CK(hipHostFree(stage_p));
    G9_CK(hipMemcpy(ptrs_buf_.p, h_ptrs.data(), total_ptrs * sizeof(const uint8_t *), hipMemcpyHostToDevice));

    if (verbose) {
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr,
                "exp_cache(dev %d): %zu layers, %d/%d experts in HBM2 (%.1f%%: %.2f GiB HBM2 + %.2f GiB pinned GTT), promote=%d, %.1f s\n",
                dev_, layers_.size(), tot_hbm_exps_, tot_exps_,
                tot_exps_ ? 100.0 * tot_hbm_exps_ / tot_exps_ : 0.0,
                hbm_bytes() / (double) (1ULL << 30), gtt_bytes_ / (double) (1ULL << 30),
                cfg_.promote_every, sec);
    }
}

void ExpCache::apply_swaps(const std::vector<SwapReq> & swaps, hipStream_t st) {
    if (swaps.empty() || !gtt_host_ || !hbm_slab_.p) return;
    ScopedDev ds(dev_);
    std::vector<ExpPatchOp> ops;
    ops.reserve(swaps.size() * 2 * 4);

    for (const SwapReq & sw : swaps) {
        Layer & L = layers_[sw.li];
        const int hslot = L.loc[sw.hot_e];
        const int gslot = -L.loc[sw.cold_e] - 1;
        if (hslot < 0 || gslot < 0 || L.spare_gslot < 0) continue;

        const int sslot = L.spare_gslot;
        uint8_t * hbm_p = hbm_slab_.as<uint8_t>() + L.hbm_off + (size_t) hslot * L.slot_bytes;
        uint8_t * gtt_cold_host = gtt_host_ + L.gtt_off + (size_t) gslot * L.slot_bytes;
        uint8_t * gtt_spare_host = gtt_host_ + L.gtt_off + (size_t) sslot * L.slot_bytes;
        const uint8_t * gtt_spare_dev = gtt_dev_ + L.gtt_off + (size_t) sslot * L.slot_bytes;

        // Exclusive lossless swap via this layer's spare GTT slot (all stream-ordered on `st`).
        G9_CK(hipMemcpyAsync(gtt_spare_host, hbm_p, L.slot_bytes, hipMemcpyDeviceToHost, st));
        G9_CK(hipMemcpyAsync(hbm_p, gtt_cold_host, L.slot_bytes, hipMemcpyHostToDevice, st));

        // Update host residency bookkeeping: evicted hot_e takes sslot, cold_e takes hslot, old gslot becomes spare.
        L.loc[sw.hot_e] = -(sslot + 1);
        L.loc[sw.cold_e] = hslot;
        L.spare_gslot = gslot;

        for (int m = 0; m < L.n_mats; ++m) {
            ops.push_back(ExpPatchOp{L.d_ptrs[m] + sw.hot_e, gtt_spare_dev + L.mat_off[m]});
            ops.push_back(ExpPatchOp{L.d_ptrs[m] + sw.cold_e, hbm_p + L.mat_off[m]});
        }
    }

    for (size_t i0 = 0; i0 < ops.size(); i0 += 64) {
        ExpPatchBatch b{};
        b.n = (int) std::min<size_t>(64, ops.size() - i0);
        for (int i = 0; i < b.n; ++i) b.ops[i] = ops[i0 + i];
        k_exp_patch<<<1, 64, 0, st>>>(b);
    }
}

void ExpCache::step(int n_tokens, hipStream_t st, ExpCache * peer, hipStream_t peer_st) {
    if (!active() || n_tokens <= 0) return;
    // nothing to swap when every expert is in HBM2 or every one in GTT: then only the statistics read the counters
    const bool can_swap = cfg_.promote_every > 0 && tot_hbm_exps_ > 0 && tot_hbm_exps_ < tot_exps_;
    const int cadence = can_swap ? cfg_.promote_every : (cfg_.stats ? 32 : 0);
    if (cadence <= 0) return;
    tok_acc_ += n_tokens;
    if (tok_acc_ < cadence) return;
    tok_acc_ = 0;

    const auto t0 = std::chrono::steady_clock::now();
    {
        ScopedDev ds(dev_);
        G9_CK(hipMemcpyAsync(h_hits_.data(), hits_buf_.p, hits_buf_.n, hipMemcpyDeviceToHost, st));
        G9_CK(hipMemsetAsync(hits_buf_.p, 0, hits_buf_.n, st));
        G9_CK(hipStreamSynchronize(st));
    }
    if (peer && peer->active()) {
        ScopedDev ds(peer->dev_);
        G9_CK(hipMemsetAsync(peer->hits_buf_.p, 0, peer->hits_buf_.n, peer_st));
    }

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

        for (int e = 0; e < L.ne; ++e) {
            const uint32_t c = h[e];
            stat_lookups_ += c;
            if (L.loc[e] >= 0) stat_hits_ += c;
            L.score[e] = L.score[e] * 0.75f + (float) c;
        }

        if (cfg_.promote_every <= 0 || L.n_hbm == 0 || L.n_gtt == 0) continue;

        // Collect hot experts (ascending score) and cold experts with >= 2 recent/decayed hits (descending score).
        std::vector<int> hots, colds;
        hots.reserve(L.n_hbm);
        colds.reserve(L.n_gtt);
        for (int e = 0; e < L.ne; ++e) {
            if (L.loc[e] >= 0) hots.push_back(e);
            else if (h[e] >= 2 || L.score[e] >= 2.0f) colds.push_back(e);
        }
        if (colds.empty()) continue;

        std::sort(hots.begin(), hots.end(), [&](int a, int b) { return L.score[a] < L.score[b]; });
        std::sort(colds.begin(), colds.end(), [&](int a, int b) { return L.score[a] > L.score[b]; });

        const int lim = std::min((int) hots.size(), (int) colds.size());
        for (int i = 0; i < lim; ++i) {
            const int v = hots[i], c = colds[i];
            const float sv = L.score[v], sc = L.score[c];
            // Hysteresis gate: require 25% margin (and at least +1.0) over victim to prevent thrashing.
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

        apply_swaps(swaps, st);
        if (peer && peer->active()) peer->apply_swaps(swaps, peer_st);
        stat_swaps_ += swaps.size();
    }

    stat_promote_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace g9
