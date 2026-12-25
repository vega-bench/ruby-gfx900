// Bundled MoE expert cache: hot experts in HBM2, cold experts in mapped non-coherent pinned GTT (zero-copy PCIe reads).
// Each cached DevMat carries a fixed-address HBM2 pointer table (`DevMat::exps`) updated in-place between decode steps,
// keeping HIP decode graphs (dgraph.hip) 100% valid across promotions/evictions.
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "device.h"
#include "gguf_file.h"
#include "model.h"
#include "mv.h"

namespace g9 {

struct ExpCacheCfg {
    double pct = -1.0;        // G9_EXP_CACHE_PCT (0..100): explicit % of experts/layer kept in HBM2
    double hbm_gb = -1.0;     // G9_EXP_CACHE_GB: explicit per-card GiB budget for HBM2 expert slab
    bool auto_fit = false;    // G9_EXP_CACHE=1|auto: fill the free HBM2 with experts; G9_EXP_CACHE=0|off: no cache, whatever _PCT / _GB say
    int promote_every = 16;   // G9_EXP_PROMOTE: decode tokens between LFU promotion checks (0 = static)
    int max_swaps = 16;       // G9_EXP_MAX_SWAPS: max expert swaps per promotion cycle across all layers
    bool stats = false;       // G9_EXP_STATS=1: log hit rate and swap stats on destruction
    bool enabled() const { return pct >= 0.0 || hbm_gb >= 0.0 || auto_fit; }
};

ExpCacheCfg exp_cache_cfg();

// Per-layer specification passed to ExpCache::load: M matrices (e.g. gate/up/down for Qwen4, up/down for NemoChonk)
// sharing the same expert count NE.
struct ExpLayerSpec {
    int layer_idx = 0;
    std::vector<std::string> names;
};

struct ExpPatchOp {
    const uint8_t ** dst;
    const uint8_t * val;
};

class ExpCache {
public:
    ExpCache() = default;
    ~ExpCache();
    ExpCache(const ExpCache &) = delete;
    ExpCache & operator=(const ExpCache &) = delete;

    // Load and bundle all experts for `specs`, placing the hot subset in HBM2 and the rest in mapped pinned GTT.
    // Registers each matrix into `w` with `DevMat::exps` pointing to its fixed HBM2 pointer table.
    // `reserve_hbm`: bytes to leave free in HBM2 for what is allocated later: VRAM checkpoints, prefill scratch, margin (auto_fit).
    // Row split: rank 0 passes `peer_dev`, the other card, so that the HBM2 count fits both cards and the pinned pool both
    // GTT slabs; rank 1 then takes rank 0's per-layer counts as `force_n_hbm`. Both cards must hold all else by then.
    // Throws std::runtime_error when the pool of pinned memory has no room for the GTT slab.
    void load(const GGUFFile & f, Weights & w, const std::vector<ExpLayerSpec> & specs,
              const std::function<TensorSlice(const TensorInfo &)> & slice, int part,
              size_t reserve_hbm, bool verbose = true, const std::vector<int> * force_n_hbm = nullptr, int peer_dev = -1);

    bool active() const { return !layers_.empty(); }
    int device() const { return dev_; }
    std::vector<int> hbm_counts() const {
        std::vector<int> r; r.reserve(layers_.size());
        for (const Layer & L : layers_) r.push_back(L.n_hbm);
        return r;
    }
    size_t hbm_bytes() const { return hbm_slab_.n + ptrs_buf_.n + hits_buf_.n; }
    size_t gtt_bytes() const { return gtt_bytes_; }
    int total_hbm_experts() const { return tot_hbm_exps_; }
    int total_experts() const { return tot_exps_; }

    // Fixed HBM2 uint32_t[NE] atomic hit-counter array for model layer `layer_idx` (or nullptr if not cached).
    uint32_t * hits_ptr(int layer_idx) const;

    // Called between decode / verify steps on rank 0. Periodically reads hit counters, updates decaying LFU scores,
    // and executes symmetric HBM2 <-> GTT swaps on `*this` (and `*peer` if dual-card G9_RSPLIT).
    void step(int n_tokens, hipStream_t st, ExpCache * peer = nullptr, hipStream_t peer_st = nullptr);

    void print_stats() const;

private:
    struct Layer {
        int layer_idx = 0;
        int ne = 0;                        // experts per layer (e.g. 256 or 512)
        int n_mats = 0;                    // matrices bundled per expert (2 or 3)
        int n_hbm = 0;                     // experts resident in HBM2
        int n_gtt = 0;                     // experts resident in GTT
        int spare_gslot = -1;              // per-layer spare GTT slot index (n_gtt) for lossless swaps
        size_t slot_bytes = 0;             // aligned bundle size of one expert (with 256B tail slack)
        size_t mat_off[4] = {};            // byte offset of matrix m inside an expert bundle
        size_t hbm_off = 0;                // byte offset of this layer's HBM2 slots inside hbm_slab_
        size_t gtt_off = 0;                // byte offset of this layer's GTT slots inside gtt_slab_
        const uint8_t ** d_ptrs[4] = {};   // [ne] device pointer table per matrix m
        uint32_t * d_hits = nullptr;       // [ne] device hit counter array
        std::vector<int> loc;              // loc[e] >= 0: HBM2 slot index; loc[e] < 0: -(gtt_slot + 1)
        std::vector<float> score;          // decaying LFU score per expert (rank 0)
    };

    struct SwapReq {
        int li;       // index into layers_
        int hot_e;    // victim currently in HBM2
        int cold_e;   // promoted expert currently in GTT
    };

    void apply_swaps(const std::vector<SwapReq> & swaps, hipStream_t st);

    ExpCacheCfg cfg_{};
    int dev_ = -1;
    bool peer_ = false;                    // rank 1 of a row split: rank 0 counts the hits and picks the swaps
    std::vector<Layer> layers_;
    std::vector<int> layer_map_;           // layer_idx -> index in layers_ (-1 if absent)
    DevBuf hbm_slab_;
    DevBuf ptrs_buf_;
    DevBuf hits_buf_;
    uint8_t * gtt_host_ = nullptr;         // host pointer to pinned mapped GTT slab
    uint8_t * gtt_dev_ = nullptr;          // GPU device pointer to the same GTT slab
    size_t gtt_bytes_ = 0;
    int tot_hbm_exps_ = 0;
    int tot_exps_ = 0;
    int tok_acc_ = 0;
    uint64_t stat_lookups_ = 0;
    uint64_t stat_hits_ = 0;
    uint64_t stat_swaps_ = 0;
    double stat_promote_ms_ = 0.0;
    std::vector<uint32_t> h_hits_;         // host scratch for reading d_hits
};

// Estimate total HBM2 weight bytes for cached expert tensors (used by fit.cpp before loading).
// Returns fraction in [0, 1] of routed experts to count in HBM2 (1.0 when ExpCache is disabled).
double exp_cache_fit_fraction(size_t total_expert_bytes, size_t free_after_trunk_and_fixed);

} // namespace g9
