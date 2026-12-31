// Bundled MoE expert cache: hot experts in HBM2, cold experts in mapped non-coherent pinned GTT (zero-copy PCIe reads).
// Each cached DevMat carries a fixed-address HBM2 pointer table (`DevMat::exps`) updated in-place between decode steps,
// keeping HIP decode graphs (dgraph.hip) 100% valid across promotions/evictions.
//
// G9_EXP_PROFILE=<path>: the experts' use is kept from run to run, so the hottest ones start in HBM2 and layers get HBM2 by need.
// G9_EXP_ELASTIC=1: the HBM2 part is many small allocations instead of one slab, and shrink_hbm_by() / reclaim_hbm() trade them
// against other buffers (a growing KV cache) between steps. The pointer tables stay where they are, so graphs stay valid here too.
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "device.h"
#include "exp_cache_plan.h"
#include "gguf_file.h"
#include "model.h"
#include "mv.h"

namespace g9 {

ExpCacheCfg exp_cache_cfg();   // from the environment (exp_cache_plan.h)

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
    // Row split over N cards: rank 0 passes `peer_devs`, the N - 1 other cards, so that the HBM2 count fits the fullest card and
    // the pinned pool all N GTT slabs; every other rank then takes rank 0's per-layer counts as `force_n_hbm`, with no
    // `peer_devs`. All cards must hold all else by then. The other ranks place the experts by the profile rank 0 read, not by
    // the file (another process may replace it in between).
    // `slice` says how a tensor is cut: every `chunk` rows or row elements into `n_parts` equal parts, of which this card keeps
    // number `part`. Every rank passes the same `n_parts`: the number of cards.
    // Throws std::runtime_error when the pool of pinned memory has no room for the GTT slabs, or a tensor has no such cut.
    void load_n(const GGUFFile & f, Weights & w, const std::vector<ExpLayerSpec> & specs,
                const std::function<TensorSlice(const TensorInfo &)> & slice, int part,
                size_t reserve_hbm, bool verbose = true, const std::vector<int> * force_n_hbm = nullptr,
                const std::vector<int> & peer_devs = {}, int n_parts = 2);
    // load_n for one card, or two with `peer_dev`
    void load(const GGUFFile & f, Weights & w, const std::vector<ExpLayerSpec> & specs,
              const std::function<TensorSlice(const TensorInfo &)> & slice, int part,
              size_t reserve_hbm, bool verbose = true, const std::vector<int> * force_n_hbm = nullptr, int peer_dev = -1, int n_parts = 2) {
        load_n(f, w, specs, slice, part, reserve_hbm, verbose, force_n_hbm, peer_dev >= 0 ? std::vector<int>{peer_dev} : std::vector<int>{}, n_parts);
    }

    bool active() const { return !layers_.empty(); }
    int device() const { return dev_; }
    std::vector<int> hbm_counts() const {
        std::vector<int> r; r.reserve(layers_.size());
        for (const Layer & L : layers_) r.push_back(L.s.n_hbm);
        return r;
    }
    size_t hbm_bytes() const { return active_hbm_bytes() + ptrs_buf_.n + hits_buf_.n + stage_buf_.n + lookahead_buf_.n; }
    size_t active_hbm_bytes() const {   // allocated for experts now
        size_t n = hbm_slab_.n;
        for (const Layer & L : layers_) for (const DevBuf & b : L.bufs) n += b.n;
        return n;
    }
    bool elastic() const { return cfg_.elastic && active(); }
    bool async_enabled() const { return cfg_.async_swap && copy_st_ != nullptr && stage_cap_ > 0; }
    bool lookahead_enabled() const { return lookahead_cap_ > 0 && copy_st_ != nullptr; }
    bool has_pending_swaps() const { return !pending_swaps_.empty(); }
    size_t gtt_bytes() const { return gtt_bytes_; }
    int total_hbm_experts() const { return tot_hbm_exps_; }
    int total_experts() const { return tot_exps_; }
    int n_layers() const { return (int) layers_.size(); }
    int layer_idx_at(int li) const { return (li >= 0 && li < (int) layers_.size()) ? layers_[(size_t) li].layer_idx : -1; }
    int layer_num_experts(int layer_idx) const;
    size_t layer_slot_bytes(int layer_idx) const;
    bool is_hbm(int layer_idx, int expert_id) const;
    bool is_cold(int layer_idx, int expert_id) const;
    const uint8_t * gtt_host_ptr(int layer_idx, int expert_id, int mat = 0) const;
    hipStream_t copy_stream() const { return copy_st_; }
    uint64_t async_swap_count() const { return stat_async_swaps_; }
    uint64_t lookahead_enqueued() const { return stat_la_enqueued_; }
    uint64_t lookahead_bound() const { return stat_la_bound_; }
    uint64_t lookahead_late() const { return stat_la_late_; }
    uint64_t oracle_enqueued() const { return stat_oracle_enqueued_; }
    uint64_t oracle_bound() const { return stat_oracle_bound_; }

    // Fixed HBM2 uint32_t[NE] atomic hit-counter array for model layer `layer_idx` (or nullptr if not cached).
    uint32_t * hits_ptr(int layer_idx) const;

    // Called between decode / verify steps on rank 0. Periodically reads hit counters, updates decaying LFU scores,
    // and executes the same HBM2 <-> GTT swaps on `*this` and on every peer (ranks 1 .. N - 1 of a row split, with a stream each).
    // With G9_EXP_ASYNC=1 (default), streaming decode/verify steps overlap PCIe DMA on copy_st_ with the next decode step and
    // commit pointer patches via hipStreamWaitEvent + k_exp_patch once DMA completes.
    // Throws std::runtime_error when `peers` are not N - 1 different loaded caches: the cards would part.
    void step_n(int n_tokens, hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts);
    // step_n for one card, or two with an active `peer`
    void step(int n_tokens, hipStream_t st, ExpCache * peer = nullptr, hipStream_t peer_st = nullptr);

    // Explicit non-blocking async swap control (graph-safe; multi-card lockstep):
    // - step_async_n: like step_n, but always defers commit when async_enabled() so DMA overlaps with compute even for bulk n_tokens.
    // - poll_async_swaps_n: non-blocking check; commits pending swaps across all ranks once every rank's DMA event completes.
    // - flush_async_swaps_n: stream-ordered commit (hipStreamWaitEvent on st / peer_sts + D2D + k_exp_patch; no CPU stall).
    void step_async_n(int n_tokens, hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts);
    bool poll_async_swaps_n(hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts);
    void flush_async_swaps_n(hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts);
    bool poll_async_swaps(hipStream_t st, ExpCache * peer = nullptr, hipStream_t peer_st = nullptr);
    void flush_async_swaps(hipStream_t st, ExpCache * peer = nullptr, hipStream_t peer_st = nullptr);

    // Routing Lookahead Prefetch Queue (G9_EXP_LOOKAHEAD=1, or enabled dynamically via enable_lookahead):
    // Enqueues non-blocking H2D prefetches of cold experts onto copy_st_ into dedicated HBM2 ring slots, patching DevMat::exps
    // before the target layer runs and restoring GTT pointers when the layer completes.
    int enable_lookahead(int ring_slots = 0);
    int prefetch_layer(int target_layer_idx, const int * expert_ids, int count);
    int bind_prefetch(int target_layer_idx, hipStream_t compute_st, bool wait_for_dma = false);
    void release_prefetch(int layer_idx, hipStream_t compute_st);
    void flush_lookahead(hipStream_t compute_st);
    int prefetch_layer_n(int target_layer_idx, const int * expert_ids, int count, const std::vector<ExpCache *> & peers);
    int bind_prefetch_n(int target_layer_idx, hipStream_t st, const std::vector<ExpCache *> & peers,
                        const std::vector<hipStream_t> & peer_sts, bool wait_for_dma = false);
    void release_prefetch_n(int layer_idx, hipStream_t st, const std::vector<ExpCache *> & peers,
                            const std::vector<hipStream_t> & peer_sts);
    void flush_lookahead_n(hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts);

    // Oracle Async Prefetch (used by HBM2-only self-speculation):
    // Enqueues non-blocking H2D copies of true unmasked cold expert IDs recorded during HBM2 drafting onto copy_st_,
    // automatically enabling the HBM2 prefetch ring if needed, then binds all ready slots across layers before verify_n
    // and releases them afterward (graph-safe via k_exp_patch).
    int oracle_prefetch(int target_layer_idx, const int * cold_ids, int count);
    int oracle_prefetch_n(int target_layer_idx, const int * cold_ids, int count, const std::vector<ExpCache *> & peers);
    int oracle_prefetch_batch_n(const std::vector<ExpOracleReq> & reqs, const std::vector<ExpCache *> & peers);
    int bind_oracle_all(hipStream_t compute_st, bool wait_for_dma = false);
    int bind_oracle_all_n(hipStream_t st, const std::vector<ExpCache *> & peers,
                          const std::vector<hipStream_t> & peer_sts, bool wait_for_dma = false);
    void release_oracle_all(hipStream_t compute_st);
    void release_oracle_all_n(hipStream_t st, const std::vector<ExpCache *> & peers,
                              const std::vector<hipStream_t> & peer_sts);

    // Elastic HBM2 (G9_EXP_ELASTIC=1; else both do nothing and return 0). Call on rank 0 between steps, with all peers of a row
    // split: every card then moves the same experts and frees or allocates the same bytes. No other stream may be reading the
    // experts (a prefill on a reader's stream). Both wait for `st` and every one of `peer_sts`. They throw std::runtime_error,
    // with nothing changed, when a peer is missing, not elastic, or holds other experts than rank 0.
    //
    // shrink_hbm_by_n: moves the coldest experts to GTT and frees at least `bytes_needed` on each card with hipFree. Returns the
    // bytes freed on each: less than asked when every chunk that has GTT room is gone.
    // reclaim_hbm_n: allocates chunks within `bytes_available` (of each card's free memory) and brings the hottest experts of GTT
    // back. Never past an explicit G9_EXP_CACHE_PCT / _GB. Returns the bytes allocated on each; a hipMalloc refused on any card
    // ends it early, and no card keeps that chunk.
    size_t shrink_hbm_by_n(size_t bytes_needed, hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts);
    size_t reclaim_hbm_n(size_t bytes_available, hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts);
    // the same for one card, or two with an active `peer`
    size_t shrink_hbm_by(size_t bytes_needed, hipStream_t st, ExpCache * peer = nullptr, hipStream_t peer_st = nullptr);
    size_t reclaim_hbm(size_t bytes_available, hipStream_t st, ExpCache * peer = nullptr, hipStream_t peer_st = nullptr);

    // Writes the current scores as a profile (rank 0; exp_cache_plan.h has the format), atomically. false: not written, and a
    // line on stderr says why. The destructor calls it for G9_EXP_PROFILE once lookups were counted (G9_EXP_PROFILE_SAVE=0: never).
    bool save_profile(const std::string & path) const;

    void print_stats() const;

private:
    struct Layer {
        int layer_idx = 0;
        int ne = 0;                        // experts per layer (e.g. 256 or 512)
        int n_mats = 0;                    // matrices bundled per expert (2 or 3)
        size_t slot_bytes = 0;             // aligned bundle size of one expert (with 256B tail slack)
        size_t mat_off[4] = {};            // byte offset of matrix m inside an expert bundle
        size_t gtt_off = 0;                // byte offset of this layer's GTT slots inside gtt_slab_
        const uint8_t ** d_ptrs[4] = {};   // [ne] device pointer table per matrix m
        uint32_t * d_hits = nullptr;       // [ne] device hit counter array
        ExpSlots s;                        // which slot each expert is in
        std::vector<uint8_t *> hslot;      // [n_hbm] device address of each HBM2 slot
        std::vector<DevBuf> bufs;          // elastic: the allocation of each of s.chunks (else empty: hbm_slab_)
        int per = 0;                       // elastic: slots of a full chunk
        std::vector<float> score;          // decaying LFU score per expert (rank 0)
        uint64_t lookups = 0, hits = 0, swaps = 0;   // rank 0
    };

    struct SwapReq {
        int li;       // index into layers_
        int hot_e;    // victim currently in HBM2
        int cold_e;   // promoted expert currently in GTT
    };

    struct PendingSwap {
        int li = 0;
        int hot_e = 0;
        int cold_e = 0;
        int hslot = 0;
        int gslot = 0;
        int sslot = 0;
        int stage_idx = 0;
        bool operator==(const PendingSwap & o) const {
            return li == o.li && hot_e == o.hot_e && cold_e == o.cold_e &&
                   hslot == o.hslot && gslot == o.gslot && sslot == o.sslot && stage_idx == o.stage_idx;
        }
    };

    struct PrefetchSlot {
        uint8_t * ptr = nullptr;           // HBM2 ring slot address
        int li = -1;                       // target layer index in layers_ (-1 = free)
        int expert = -1;                   // cold expert id (-1 = free)
        bool in_flight = false;            // H2D copy enqueued on copy_st_
        bool patched = false;              // d_ptrs currently points to ptr
        bool has_done_ev = false;          // done_ev was recorded on compute_st
        hipEvent_t dma_ev = nullptr;       // signaled on copy_st_ when H2D finishes
        hipEvent_t done_ev = nullptr;      // signaled on compute_st when release_prefetch finishes
    };

    void step_impl(int n_tokens, hipStream_t st, const std::vector<ExpCache *> & peers,
                   const std::vector<hipStream_t> & peer_sts, bool force_defer);
    void ensure_copy_stream();
    void apply_swaps(const std::vector<SwapReq> & swaps, hipStream_t st);
    size_t begin_async_swaps(const std::vector<SwapReq> & swaps, size_t start_idx, hipStream_t compute_st);
    bool async_swaps_ready() const;
    void commit_async_swaps(hipStream_t compute_st, bool count_stats);
    // reads and clears the hit counters into h_hits_, the scores and the statistics (the peers' are cleared: the same hits)
    void collect_hits(hipStream_t st, const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts, float decay);
    // throw unless there is a stream a peer and every peer is another active cache / and the cards can be resized together
    void check_peers(const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) const;
    void check_elastic_peers(const std::vector<ExpCache *> & peers, const std::vector<hipStream_t> & peer_sts) const;
    std::vector<ExpPlanLayer> plan_layers() const;
    // launch the copies and pointer updates of a shrink (each layer's last take[li] chunks) or of a growth (chunk sizes a layer,
    // already allocated), choosing by rank 0's scores
    void evict_coldest_to_gtt(const std::vector<int> & take, const ExpCache & lead, hipStream_t st);
    void promote_hottest(const std::vector<std::vector<int>> & sizes, const ExpCache & lead, hipStream_t st);
    void copy_moves(const Layer & L, const std::vector<ExpMove> & mv, std::vector<ExpPatchOp> & ops, hipStream_t st);
    void add_chunk(Layer & L, DevBuf && b, int slots);
    void free_chunks(hipStream_t st);      // waits for st, then frees every allocation behind s.chunks

    ExpCacheCfg cfg_{};
    int dev_ = -1;
    bool peer_ = false;                    // rank 1 .. N - 1 of a row split: rank 0 counts the hits and picks the swaps
    size_t n_peers_ = 0;                   // rank 0 of a row split: the other cards
    std::vector<Layer> layers_;
    std::vector<int> layer_map_;           // layer_idx -> index in layers_ (-1 if absent)
    DevBuf hbm_slab_;                      // not elastic: every HBM2 slot
    DevBuf ptrs_buf_;
    DevBuf hits_buf_;
    DevBuf stage_buf_;                     // async swap staging HBM2 slots
    DevBuf lookahead_buf_;                 // lookahead prefetch ring HBM2 slots
    size_t max_slot_bytes_ = 0;
    int stage_cap_ = 0;
    int lookahead_cap_ = 0;
    hipStream_t copy_st_ = nullptr;        // dedicated non-blocking async DMA stream
    hipEvent_t copy_ev_ = nullptr;         // signaled on copy_st_ when pending_swaps_ DMA finishes
    hipEvent_t comp_ev_ = nullptr;         // signaled on compute_st before copy_st_ reuses slots
    std::vector<PendingSwap> pending_swaps_;
    std::vector<PrefetchSlot> prefetch_ring_;
    int prefetch_cursor_ = 0;
    uint8_t * gtt_host_ = nullptr;         // host pointer to pinned mapped GTT slab
    uint8_t * gtt_dev_ = nullptr;          // GPU device pointer to the same GTT slab
    size_t gtt_bytes_ = 0;
    int tot_hbm_exps_ = 0;
    int tot_exps_ = 0;
    int tok_acc_ = 0;
    uint64_t stat_lookups_ = 0;
    uint64_t stat_hits_ = 0;
    uint64_t stat_swaps_ = 0;
    uint64_t stat_async_swaps_ = 0;
    uint64_t stat_la_enqueued_ = 0;
    uint64_t stat_la_bound_ = 0;
    uint64_t stat_la_late_ = 0;
    uint64_t stat_oracle_enqueued_ = 0;
    uint64_t stat_oracle_bound_ = 0;
    double stat_promote_ms_ = 0.0;
    size_t hbm_limit_ = 0;                 // elastic: expert bytes reclaim_hbm may reach
    size_t stat_freed_ = 0, stat_reclaimed_ = 0;   // elastic: bytes in all
    double stat_elastic_ms_ = 0.0;
    std::vector<uint32_t> h_hits_;         // host scratch for reading d_hits
};

// High-level graph-safe routing lookahead controller pairing ExpCache with an online cross-layer Markov predictor.
// Models can either call observe_and_prefetch() on layer l's active experts (zero extra weights) or enqueue_predicted()
// from an auxiliary lightweight router.
class ExpLookahead {
public:
    ExpLookahead() = default;

    // Attach to a loaded ExpCache (and optional row-split peers). Automatically initializes the Markov transition table
    // across all cached layers (zero VRAM).
    void attach(ExpCache * cache, const std::vector<ExpCache *> & peers = {}, float decay = 0.96f);
    bool active() const { return cache_ != nullptr && cache_->lookahead_enabled() && predictor_.active(); }

    // Observe layer `cur_layer_idx`'s active experts, update P(e_l | e_{l-1}) in O(1), predict top `max_prefetch`
    // cold experts for the next cached layer, and enqueue non-blocking H2D prefetches onto copy_st_.
    int observe_and_prefetch(int cur_layer_idx, const int * active_ids, int k, int max_prefetch = 4);

    // Enqueue explicit predicted expert IDs (e.g. from an auxiliary router) for `target_layer_idx`.
    int enqueue_predicted(int target_layer_idx, const int * predicted_ids, int count);

    // Bind prefetched experts into DevMat::exps before `layer_idx` runs, and release after it completes.
    int bind(int layer_idx, hipStream_t st, const std::vector<hipStream_t> & peer_sts = {}, bool wait_for_dma = false);
    void release(int layer_idx, hipStream_t st, const std::vector<hipStream_t> & peer_sts = {});
    void reset_token();

    const ExpTransitionPredictor & predictor() const { return predictor_; }
    ExpTransitionPredictor & predictor() { return predictor_; }
    uint64_t total_enqueued() const { return total_enqueued_; }
    uint64_t total_bound() const { return total_bound_; }
    uint64_t total_predicted_hits() const { return total_predicted_hits_; }

private:
    int map_layer(int layer_idx) const;

    ExpCache * cache_ = nullptr;
    std::vector<ExpCache *> peers_;
    std::vector<int> layer_indices_;
    ExpTransitionPredictor predictor_;
    std::vector<int> last_pred_ids_;
    int last_pred_li_ = -1;
    uint64_t total_enqueued_ = 0;
    uint64_t total_bound_ = 0;
    uint64_t total_predicted_hits_ = 0;
};

// Estimate total HBM2 weight bytes for cached expert tensors (used by fit.cpp before loading).
// Returns fraction in [0, 1] of routed experts to count in HBM2 (1.0 when ExpCache is disabled).
double exp_cache_fit_fraction(size_t total_expert_bytes, size_t free_after_trunk_and_fixed);

} // namespace g9
