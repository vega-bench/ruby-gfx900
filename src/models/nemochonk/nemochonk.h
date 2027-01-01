// NemoChonk-Nano-95B-A7B-Preview (arch "nemochonk", llama.cpp src/models/nemochonk.cpp) forward pass for gfx900.
// 1, 2, 4 or 8 cards (G9_RSPLIT=0,1 / 0,1,2,3 / 0,..,7) + bundled HBM2/GTT zero-copy MXFP4 ExpCache + pk_vperm (v_pk_fma_f16) MoE kernels.
//
// How the cards add their parts up:
//   CommN (comm_n.h)     an all-reduce kernel before the one that needs the sum, recorded into the decode graphs, one host thread a card:
//                        4 and 8 cards, and 2 cards that write each other's VRAM both ways
//   the fused exchange   2 cards without that: the kernel that needs a sum trades halves with the other card itself, through mapped host memory
//   G9_NEMO_COMM=0 / 1   two cards: always the fused exchange / always CommN (unset, -1, auto: as above). The same bits
//   G9_ALLOW_DUP_DEVS=1  a card listed more than once (0,1,0,1: 4 ranks on 2 cards, for tests): CommN adds on the host, no graphs, slow
// Another number of cards cuts the matrices' sums in other places, so its logits differ from this one's in the last bits, as 1 card's do
// from 2 cards'. On one number of cards decode() and verify_n() agree bit for bit.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#ifndef G9_NEMO_HOST_ONLY
#include <hip/hip_runtime.h>
#include "cards.h"
#include "ckpt.h"
#include "config.h"
#include "device.h"
#include "exp_cache_plan.h"
#include "gguf_file.h"
#include "kv_rotor.h"
#include "model.h"
#endif

namespace g9 {

#ifndef G9_NEMO_HOST_ONLY
bool nemochonk_is_mat(const TensorInfo & t);

struct NemoOptions {
    int n_ctx = 16384;
    int n_ubatch = 512;
    // Speculative decoding. mtp_path: a GGUF holding the MTP block (mtp-NemoChonk-*.gguf, blk.<n_layer>); its token_embd and
    // output.weight are not loaded, the model's own are used. spec_max: the widest verify_n() (1 .. NEMO_SPEC_COLS); 0: none and
    // no memory for it; -1: NEMO_SPEC_COLS with an MTP block, else 0 (prompt lookup alone: set it)
    std::string mtp_path;
    int spec_max = -1;
    KvQuantType kv_type = KvQuantType::F16;   // F16 (default), Q8_0 (1.88x smaller), ROTOR4 (3.56x smaller + FP16 sink/recent)
};
#endif

constexpr int NEMO_SPEC_COLS = 16;
constexpr int NEMO_VER_GRP_SIZE = 8;

// Exact upper bound on the number of NemoExpGrp groups produced by k_nemo_moe_group_ver for `nt` columns, `top_k` routed
// experts/column, and `n_exp` total experts. Used as the fixed gridDim.y in HIP-graphed grouped verify_n (G9_NEMO_VER_GRAPH=1)
// so k_nemo_mxfp4_{up,down}_ver_grp execute with zero host syncs and early-exit blocks where blockIdx.y >= *d_ngrp.
inline int nemo_ver_grp_max_groups(int nt, int top_k, int n_exp) {
    if (nt <= 0 || top_k <= 0 || n_exp <= 0) return 0;
    const int nz = nt * top_k;
    return (nz <= n_exp) ? nz : (n_exp + (nz - n_exp) / NEMO_VER_GRP_SIZE);
}

struct NemoHbmDraftStats {
    uint64_t bursts = 0;
    uint64_t draft_steps = 0;
    uint64_t draft_cold_saved = 0;   // cold GTT expert reads skipped during HBM2-only drafting
    uint64_t oracle_enqueued = 0;    // unique cold experts asynchronously DMA'd on copy_st
    uint64_t oracle_reused = 0;      // cold experts reused directly from persistent oracle_pool (zero PCIe DMA)
    uint64_t oracle_bound = 0;       // oracle-prefetched experts bound into HBM2 for verify_n
    uint64_t oracle_hits = 0;        // (token, slot) verify_n MoE lookups that hit an oracle-prefetched expert
    double draft_ms = 0.0;           // cumulative HBM2 draft burst wall time (ms)
    double oracle_bind_ms = 0.0;     // cumulative oracle bind/unbind time (ms)
    uint64_t mtp_draft_steps = 0;    // compound HBM2-MTP3 draft steps (blk.40) inside draft_hbm_mtp_burst
    uint64_t trunk_batches = 0;      // batched HBM2-only trunk passes inside draft_hbm_mtp_burst
};

struct NemoVerGrpStats {
    uint64_t total_items = 0;        // active (token, slot) MoE items routed in grouped verify_n
    uint64_t total_groups = 0;       // unique NemoExpGrp groups launched in grouped verify_n
    uint64_t ver_graph_captures = 0; // verify_n HIP graph captures
    uint64_t ver_graph_replays = 0;  // verify_n HIP graph replays
    uint64_t ver_ungraphed_calls = 0;// verify_n ungraphed invocations
    double compression() const { return total_groups ? (double) total_items / (double) total_groups : 1.0; }
};

// ---- Adaptive HBM_DRAFT_K Controller (G9_NEMO_HBM_ADAPT=1, zero VRAM, pure C++17) ----
// Tracks EMA of acceptance ratio (accepted / drafted) and live HBM2 cold-miss pressure, steering k_eff in [min_k, max_k]
// (default [2, 15]) for both plain HBM2 self-drafting and compound HBM2-MTP3 (G9_NEMO_HBM_MTP=1).
struct NemoHbmAdaptCfg {
    bool enabled = false;        // G9_NEMO_HBM_ADAPT=1 (opt-in default 0)
    int min_k = 2;               // G9_NEMO_HBM_MIN_K (default 2, clamped to 1..NEMO_SPEC_COLS-1)
    int max_k = 15;              // G9_NEMO_HBM_MAX_K (default 15, clamped to min_k..NEMO_SPEC_COLS-1)
    int init_k = 6;              // initial k_eff (seeded from G9_NEMO_HBM_DRAFT_K)
    float ema_alpha = 0.25f;     // EMA smoothing factor for acceptance & cold-miss rate
    float up_thresh = 0.68f;     // effective acceptance >= up_thresh -> grow k_eff
    float down_thresh = 0.42f;   // effective acceptance <= down_thresh -> shrink k_eff
    float cold_weight = 0.25f;   // cold-miss pressure damping above 0.50 miss rate
};

inline NemoHbmAdaptCfg nemo_hbm_adapt_cfg_from(const std::function<const char * (const char *)> & get, int default_init_k = 6) {
    NemoHbmAdaptCfg c;
    auto env = [&](const char * name) { const char * e = get ? get(name) : nullptr; return e && *e ? e : nullptr; };
    c.init_k = std::max(1, std::min(NEMO_SPEC_COLS - 1, default_init_k));
    if (const char * e = env("G9_NEMO_HBM_ADAPT")) c.enabled = std::atoi(e) != 0;
    if (const char * e = env("G9_NEMO_HBM_MIN_K")) c.min_k = std::max(1, std::min(NEMO_SPEC_COLS - 1, std::atoi(e)));
    if (const char * e = env("G9_NEMO_HBM_MAX_K")) c.max_k = std::max(1, std::min(NEMO_SPEC_COLS - 1, std::atoi(e)));
    if (c.max_k < c.min_k) c.max_k = c.min_k;
    c.init_k = std::max(c.min_k, std::min(c.max_k, c.init_k));
    return c;
}

struct NemoHbmAdapt {
    NemoHbmAdaptCfg cfg{};
    bool compound = false;       // true when steering G9_NEMO_HBM_MTP=1 bursts
    int k_eff = 6;               // active adaptive draft count in [min_k, max_k]
    float acc_ema = 0.55f;       // EMA of accepted / drafted
    float cold_miss_ema = 0.40f; // EMA of cold-expert miss fraction in [0, 1]
    int full_streak = 0;         // consecutive bursts with accepted == drafted
    int zero_streak = 0;         // consecutive bursts with accepted == 0
    uint64_t updates = 0;
    uint64_t grows = 0;
    uint64_t shrinks = 0;
    uint64_t sum_k = 0;

    void init(const NemoHbmAdaptCfg & c, bool is_compound = false) {
        cfg = c;
        cfg.min_k = std::max(1, std::min(NEMO_SPEC_COLS - 1, cfg.min_k));
        cfg.max_k = std::max(cfg.min_k, std::min(NEMO_SPEC_COLS - 1, cfg.max_k));
        cfg.init_k = std::max(cfg.min_k, std::min(cfg.max_k, cfg.init_k));
        cfg.ema_alpha = std::max(0.05f, std::min(0.80f, cfg.ema_alpha));
        compound = is_compound;
        reset();
    }

    void reset() {
        k_eff = std::max(cfg.min_k, std::min(cfg.max_k, cfg.init_k));
        acc_ema = 0.55f;
        cold_miss_ema = 0.40f;
        full_streak = 0;
        zero_streak = 0;
        updates = 0;
        grows = 0;
        shrinks = 0;
        sum_k = 0;
    }

    int next_k(int room = NEMO_SPEC_COLS - 1) const {
        if (room <= 0) return 0;
        const int base = cfg.enabled ? k_eff : cfg.init_k;
        return std::max(1, std::min(base, room));
    }

    int observe(int drafted, int accepted, float cold_miss_rate = -1.0f) {
        if (drafted <= 0) return k_eff;
        const int acc = std::max(0, std::min(drafted, accepted));
        const float ratio = (float) acc / (float) drafted;
        const float a = cfg.ema_alpha;
        acc_ema += (ratio - acc_ema) * a;
        if (cold_miss_rate >= 0.0f && std::isfinite(cold_miss_rate)) {
            const float cm = std::max(0.0f, std::min(1.0f, cold_miss_rate));
            cold_miss_ema += (cm - cold_miss_ema) * a;
        }
        if (acc == drafted) {
            ++full_streak;
            zero_streak = 0;
        } else if (acc == 0) {
            ++zero_streak;
            full_streak = 0;
        } else {
            full_streak = 0;
            zero_streak = 0;
        }

        ++updates;
        sum_k += (uint64_t) k_eff;
        if (!cfg.enabled) return k_eff;

        const float cold_excess = std::max(0.0f, cold_miss_ema - 0.50f);
        const float eff_acc = acc_ema - cfg.cold_weight * cold_excess;
        // Compound HBM_MTP amortizes drafting across stride-4 rounds, so its grow threshold is slightly friendlier.
        const float up_th = compound ? (cfg.up_thresh - 0.04f) : cfg.up_thresh;
        const float dn_th = cfg.down_thresh;
        const bool severe_cold = (cold_miss_ema > 0.65f && acc_ema < 0.80f);

        int next = k_eff;
        if (zero_streak >= 2 || eff_acc <= dn_th) {
            const int step = (zero_streak >= 2 || eff_acc <= dn_th * 0.65f) ? 2 : 1;
            next = std::max(cfg.min_k, k_eff - step);
        } else if (!severe_cold && (eff_acc >= up_th || (acc == drafted && acc_ema >= dn_th + 0.12f))) {
            const int step = ((acc == drafted && (compound || full_streak >= 2)) || eff_acc >= 0.85f) ? 2 : 1;
            next = std::min(cfg.max_k, k_eff + step);
        }

        if (next > k_eff) ++grows;
        else if (next < k_eff) ++shrinks;
        k_eff = next;
        return k_eff;
    }

    double avg_k() const { return updates ? (double) sum_k / (double) updates : (double) k_eff; }
};

// ---- Persistent Zero-Copy Oracle Prefetch Pool (zero VRAM overhead, pure C++17) ----
// Keeps recently DMA'd cold experts resident in the dedicated HBM2 oracle_pool across bursts (avoiding redundant PCIe re-copies)
// and prioritizes experts appearing >= 2 times across the current draft burst while overlapping step-0 copies immediately on copy_st.
struct NemoOraclePool {
    struct Slot {
        int m = -1;
        int e = -1;
        uint64_t lru = 0;
        bool active = false;  // selected for current burst's verify_n
        bool bound = false;   // patched into d_up_ptrs / d_dn_ptrs
    };
    struct Action {
        int m = -1;
        int e = -1;
        int slot = -1;
        bool needs_dma = false;  // false -> already cached in HBM2 oracle_pool (zero PCIe copy!)
    };

    int cap = 0;
    int n_layers = 0;
    int n_exp = 0;
    int active_count = 0;
    uint64_t tick = 0;
    std::vector<Slot> slots;
    std::vector<int16_t> slot_of;        // [n_layers * n_exp] -> slot index or -1
    std::vector<uint8_t> burst_cnt;      // [n_layers * n_exp] appearances in current burst
    std::vector<uint16_t> burst_first;   // [n_layers * n_exp] earliest step index
    std::vector<uint8_t> burst_rank;     // [n_layers * n_exp] best (lowest) router rank k
    std::vector<int> burst_touched;      // touched flat ids in current burst for O(touched) reset

    void init(int cap_, int n_layers_, int n_exp_) {
        cap = std::max(0, cap_);
        n_layers = std::max(0, n_layers_);
        n_exp = std::max(0, n_exp_);
        active_count = 0;
        tick = 0;
        slots.assign((size_t) cap, Slot{});
        const size_t tot = (size_t) n_layers * (size_t) n_exp;
        slot_of.assign(tot, (int16_t) -1);
        burst_cnt.assign(tot, 0u);
        burst_first.assign(tot, 0xFFFFu);
        burst_rank.assign(tot, 0xFFu);
        burst_touched.clear();
        burst_touched.reserve(512);
    }

    void begin_burst() {
        for (int id : burst_touched) {
            burst_cnt[(size_t) id] = 0u;
            burst_first[(size_t) id] = 0xFFFFu;
            burst_rank[(size_t) id] = 0xFFu;
        }
        burst_touched.clear();
        for (auto & s : slots) s.active = false;
        active_count = 0;
    }

    void clear_active() {
        for (auto & s : slots) s.active = false;
        active_count = 0;
    }

    // Observe `n_keep` valid steps from `step_ids` (stride = n_layers * top_k) starting at burst step `step_base`.
    // Returns ordered Actions to execute:
    //   - Cached hits in `oracle_pool` emit `needs_dma = false` immediately (zero PCIe copy).
    //   - Cold misses emit `needs_dma = true` up to `max_new_dma`, strictly prioritizing `burst_cnt >= 2` first,
    //     then highest count, earliest step, best router rank, and forward layer order.
    //   - When `repeat_only == true`, only experts with `burst_cnt >= 2` are eligible for new DMA (used mid-burst
    //     so spare slots stay reserved for repeated cold experts while step 0 already overlaps on copy_st).
    std::vector<Action> observe_steps(const int * step_ids, int n_keep, int top_k, int step_base,
                                      const int8_t * in_hbm, int max_new_dma, bool repeat_only) {
        std::vector<Action> out;
        if (cap <= 0 || !step_ids || n_keep <= 0 || top_k <= 0 || n_layers <= 0 || n_exp <= 0) return out;
        const size_t step_stride = (size_t) n_layers * (size_t) top_k;
        for (int s = 0; s < n_keep; ++s) {
            const int * sb = step_ids + (size_t) s * step_stride;
            const uint16_t stp = (uint16_t) std::min(65534, step_base + s);
            for (int m = 0; m < n_layers; ++m) {
                const int * row = sb + (size_t) m * (size_t) top_k;
                for (int k = 0; k < top_k; ++k) {
                    const int e = row[k];
                    if (e < 0 || e >= n_exp) continue;
                    const int id = m * n_exp + e;
                    if (in_hbm && in_hbm[id]) continue;
                    if (burst_cnt[(size_t) id] == 0u) burst_touched.push_back(id);
                    if (burst_cnt[(size_t) id] < 255u) ++burst_cnt[(size_t) id];
                    if (stp < burst_first[(size_t) id]) burst_first[(size_t) id] = stp;
                    if ((uint8_t) k < burst_rank[(size_t) id]) burst_rank[(size_t) id] = (uint8_t) k;
                }
            }
        }
        return select_from_touched(in_hbm, max_new_dma, repeat_only);
    }

    // Backfill any remaining inactive oracle slots at end of burst (prioritizing >= 2x experts first, then step-0 rank order).
    std::vector<Action> backfill(const int8_t * in_hbm) {
        if (cap <= 0 || active_count >= cap) return {};
        return select_from_touched(in_hbm, cap - active_count, /*repeat_only=*/false);
    }

private:
    int pick_victim(const int8_t * in_hbm) const {
        int best = -1;
        int best_tier = 99;  // 0: empty, 1: permanently promoted into HBM2, 2: LRU inactive
        uint64_t best_lru = ~uint64_t{0};
        for (int i = 0; i < cap; ++i) {
            const Slot & s = slots[(size_t) i];
            if (s.active || s.bound) continue;
            int tier = 2;
            if (s.m < 0 || s.e < 0) tier = 0;
            else if (in_hbm && in_hbm[(size_t) s.m * n_exp + s.e]) tier = 1;
            if (tier < best_tier || (tier == best_tier && s.lru < best_lru)) {
                best = i;
                best_tier = tier;
                best_lru = s.lru;
                if (tier == 0) break;
            }
        }
        return best;
    }

    std::vector<Action> select_from_touched(const int8_t * in_hbm, int max_new_dma, bool repeat_only) {
        std::vector<Action> out;
        if (cap <= 0 || active_count >= cap) return out;
        struct Cand {
            int id;
            int m;
            int e;
            uint8_t cnt;
            uint16_t first;
            uint8_t rank;
            bool cached;
        };
        std::vector<Cand> cands;
        cands.reserve(burst_touched.size());
        for (int id : burst_touched) {
            if (in_hbm && in_hbm[id]) continue;
            const int16_t cur_slot = slot_of[(size_t) id];
            const bool cached = (cur_slot >= 0);
            if (cached && slots[(size_t) cur_slot].active) continue;
            const uint8_t cnt = burst_cnt[(size_t) id];
            if (!cached && repeat_only && cnt < 2u) continue;
            cands.push_back(Cand{id, id / n_exp, id % n_exp, cnt, burst_first[(size_t) id], burst_rank[(size_t) id], cached});
        }
        // Order: cached zero-DMA hits first (highest count first), then DMA candidates with count >= 2 strictly before count == 1,
        // then higher count, earlier first_step, better router rank, forward layer order, expert id.
        std::stable_sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
            if (a.cached != b.cached) return a.cached;
            const bool a_rep = a.cnt >= 2u, b_rep = b.cnt >= 2u;
            if (a_rep != b_rep) return a_rep;
            if (a.cnt != b.cnt) return a.cnt > b.cnt;
            if (a.first != b.first) return a.first < b.first;
            if (a.rank != b.rank) return a.rank < b.rank;
            if (a.m != b.m) return a.m < b.m;
            return a.e < b.e;
        });

        int dma_issued = 0;
        for (const Cand & c : cands) {
            if (active_count >= cap) break;
            if (c.cached) {
                const int s = (int) slot_of[(size_t) c.id];
                slots[(size_t) s].active = true;
                slots[(size_t) s].lru = ++tick;
                ++active_count;
                out.push_back(Action{c.m, c.e, s, /*needs_dma=*/false});
            } else {
                if (dma_issued >= max_new_dma) continue;
                const int v = pick_victim(in_hbm);
                if (v < 0) break;
                Slot & vs = slots[(size_t) v];
                if (vs.m >= 0 && vs.e >= 0) {
                    const size_t old_id = (size_t) vs.m * n_exp + vs.e;
                    if (slot_of[old_id] == (int16_t) v) slot_of[old_id] = (int16_t) -1;
                }
                vs.m = c.m;
                vs.e = c.e;
                vs.active = true;
                vs.bound = false;
                vs.lru = ++tick;
                slot_of[(size_t) c.id] = (int16_t) v;
                ++active_count;
                ++dma_issued;
                out.push_back(Action{c.m, c.e, v, /*needs_dma=*/true});
            }
        }
        return out;
    }
};

struct NemoHybridBurst {
    std::vector<int32_t> drafts;    // up to W <= NEMO_SPEC_COLS - 1 (15) drafted tokens
    std::vector<float> leads;       // optional logit leads (populated when want_leads == true)
    int n_lookup = 0;               // leading tokens sourced from prompt/n-gram lookup
    int n_hbm = 0;                  // tokens sourced from HBM2 / compound HBM_MTP burst
    bool used_compound_mtp = false; // true if blk.40 MTP-3 participated in this burst
    bool extended_lookup = false;   // true if a short 1..3-token lookup was extended with HBM_MTP
};

#ifndef G9_NEMO_HOST_ONLY
struct NemoCard;
class CommN;
class CpuExpTier;
struct MoeBufs;

// The indexer's top-K kernels alone, on the current card (tests). Row r of scores [rows][stride] has n_kv0 + r keys; out [rows][topk], -1
// where nothing was written. rows 1: decode()'s kernel, else the batched one. radix: G9_NEMO_TOPK_RADIX's
void nemo_topk_rows(const float * scores, int rows, int stride, int n_kv0, int topk, bool radix, int32_t * out);

class NemoChonk {
public:
    NemoChonk(const GGUFFile & f, const NemoChonkConfig & c, const NemoOptions & o);
    ~NemoChonk();

    const NemoChonkConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_ubatch() const { return o_.n_ubatch; }
    int n_past() const { return n_past_; }
    int n_cards() const { return n_cards_; }
    bool graphs_on() const;          // steps are replayed as HIP graphs: G9_GRAPH, and not with CommN's host-sync mode
    const char * exchange() const;   // how the cards' parts are added up, for logs
    bool kv_host() const { return kv_host_; }
    bool ik_q8() const { return ik_q8_; }
    bool ik_host() const { return ik_host_; }
    bool pf_slim() const { return pf_slim_; }
    int pf_slim_level() const { return pf_slim_level_; }
    bool router_bf16() const { return router_bf16_layers_ > 0; }
    int router_bf16_layers() const { return router_bf16_layers_; }
    bool shard_lat_down() const { return shard_lat_down_; }
    bool shard_lat_up() const { return shard_lat_up_; }
    int mtp_hbm_experts() const { return mtp_hbm_experts_; }
    bool hq_tier_on() const { return hq_tier_on_; }
    int hq_experts_total() const { return hq_experts_total_; }
    static bool self_test_hq_tier(double * max_err = nullptr);

    void reset();
    // Single-token decode step (HIP-graphed).
    const float * decode(int token);
    // Batched prefill of n tokens (chunks of n_ubatch). If all_logits != nullptr, writes n * n_vocab floats on host;
    // otherwise computes logits only for the final token when need_logits is true.
    void forward(const int32_t * tokens, int n, bool need_logits = true, float * all_logits = nullptr);
    void logits_to_host(float * out) const;   // n_vocab floats, synchronous
    void topk_to_host(int K, int32_t * ids, float * vals) const;
    void print_stats() const;

    // ---- Speculative decoding: every number is decode()'s bit for bit, whatever the width and whatever was rejected before.
    //   verify_n(t, K)     t[0] the committed last token (what decode() would get), t[1 .. K - 1] drafts: one pass over K columns
    //   verify_*(..)       row i: decode()'s logits after t[0 .. i]
    //   commit_verify(a)   keep t[0 .. a - 1] (1 <= a <= K): KV / indexer rows by position, GDP states recomputed for a < K. Then
    //                      n_past() has moved by a, and logits_to_host() / topk_to_host() read row a - 1
    // Between verify_n and commit_verify nothing else may run (reset() may).
    int spec_max() const { return vmax_; }
    void verify_n(const int32_t * tokens, int K);
    void verify_argmax(int32_t * ids, float * lead = nullptr) const;   // K values each; lead: the best logit minus the next one
    void verify_logits_to_host(int row, float * out) const;            // n_vocab floats
    void verify_topk_to_host(int row, int k, int32_t * ids, float * vals) const;
    void commit_verify(int n_accept);

    // ---- Checkpoints (ckpt.h: CheckpointStore, ConvArchive) of a state at n_past(), as Glimmer's: a rewind cannot get back the GDP states,
    // the fp16 window of a low-bit KV cache, and the trunk state the MTP block's next row is made of. In this order:
    //   save       prepare_checkpoint(), then copy state_regions()
    //   restore    copy them back, then set_restored(n), n = the length they were saved at. The KV and indexer rows [0, n) must still be
    //              that sequence's: rows past n may have been written over, else copy seq_regions(rank, n) back too (chat resume)
    // The next forward() / decode() then gives the bits it gave after the save. The current logits are not part of it: feed a token first.
    // Region order: card after card; a region of a card past the first has its stream (CheckpointStore then keeps checkpoints in host RAM).
    // A ConvArchive copies on one stream: one a card, with state_regions(rank), seq_regions(rank, n) and stream(rank)
    std::vector<StateRegion> state_regions() const;
    std::vector<StateRegion> state_regions(int rank) const;
    std::vector<StateRegion> seq_regions(int rank, int n) const;   // K, V and indexer rows [0, n) of every attention layer, the MTP block's too
    hipStream_t stream(int rank = 0) const;
    void prepare_checkpoint();        // the MTP block's waiting rows but the last are made (no output changes)
    void set_restored(int n);

    void set_topk_radix(bool on);     // G9_NEMO_TOPK_RADIX for this object from here on (tests, A/B in one process)

    // The MTP block. Row p of its KV cache is made of (token p + 1, the trunk's state at p). decode(), forward() and
    // commit_verify() keep the rows of committed tokens up to date, so a caller only drafts.
    bool has_mtp() const { return mtp_ != nullptr; }
    // drafts for the tokens after tok (sampled, not run yet), each from the one before: how many (depth, less at the end of the
    // context). lead (may be null): the best logit minus the next one, what DraftStop::see() and a --mtp-gap take
    int mtp_draft(int32_t tok, int depth, int32_t * out, float * lead);
    // rows pos0 .. pos0 + n - 1 (n <= the prefill chunk): next[i] = token pos0 + i + 1, h[r] = card r's n rows of n_embd floats
    void mtp_ingest(int pos0, const int32_t * next, const float * const * h, int n);

    // ---- HBM2-only self-speculation ("Resident-Expert Drafting") + Oracle Prefetch + Compound MTP-3 + Grouped Verify ----
    // Controlled by G9_NEMO_HBM_DRAFT=1 (default 0), G9_NEMO_HBM_DRAFT_K (default 6, 1..15),
    // G9_NEMO_HBM_TOPK (default 0 = full model top-K), G9_NEMO_ORACLE_PREFETCH (default 1 when HBM_DRAFT=1 or HBM_MTP=1),
    // G9_NEMO_ORACLE_SLOTS (default 48), G9_NEMO_PRUNE_THRESH (default 0.0f),
    // G9_NEMO_VER_GRP=1 (opt-in default 0: bit-exact expert-grouped verify_n), and
    // G9_NEMO_HBM_MTP=1 (opt-in default 0: compound HBM2-only trunk + blk.40 MTP-3 self-speculation).
    const NemoHbmDraftCfg & hbm_draft_cfg() const { return hbm_draft_cfg_; }
    bool hbm_draft_enabled() const { return hbm_draft_cfg_.enabled; }
    bool hbm_mtp_enabled() const { return hbm_mtp_ && mtp_ != nullptr; }
    bool ver_grp_enabled() const { return ver_grp_; }
    bool ver_graph_enabled() const;   // G9_NEMO_VER_GRAPH=1 (default ON when graphs_on() && !cpu_tier_ && !host_stage)
    bool hbm_adapt_enabled() const { return hbm_adapt_.cfg.enabled; }
    const NemoHbmAdapt & hbm_adapt() const { return hbm_adapt_; }
    void set_ver_grp(bool on);        // toggle G9_NEMO_VER_GRP at runtime (paired A/B tests in one process)
    void set_ver_graph(bool on);      // toggle G9_NEMO_VER_GRAPH at runtime (paired A/B tests in one process)
    void set_hbm_mtp(bool on);        // toggle G9_NEMO_HBM_MTP at runtime (paired A/B tests in one process)
    void set_hbm_adapt(bool on);      // toggle G9_NEMO_HBM_ADAPT at runtime (paired A/B tests in one process)
    void reset_hbm_adapt();
    int hbm_draft_k_eff(int room = NEMO_SPEC_COLS - 1) const;
    void observe_hbm_accept(int drafted, int accepted);
    uint64_t ver_graph_replays() const { return ver_graph_replays_; }
    uint64_t ver_graph_captures() const { return ver_graph_captures_; }
    void reset_ver_graph_stats();
    // Single HBM2-only draft step at current n_past_ (advances n_past_ by 1; zero GTT/PCIe reads).
    int32_t decode_hbm_draft(int32_t token, float * lead = nullptr);
    // Snapshot GDP state, run up to k_max HBM2-only draft steps from tok0 (recording true unmasked cold experts
    // for async copy_st oracle prefetch), then roll back GDP state and n_past_ to pre-draft.
    // Returns drafts.size() (<= k_max). Follow with exact verify_n([tok0, drafts...]) + commit_verify() for 0-diff output.
    int draft_hbm_burst(int32_t tok0, int k_max, std::vector<int32_t> & drafts, std::vector<float> * leads = nullptr);
    // Compound HBM2-only trunk + blk.40 MTP-3 self-speculation burst: drafts up to k_max tokens in 1-3 HBM2 trunk passes
    // interleaved with HBM2-only MTP-3 bursts, fires Oracle Prefetch for true unmasked cold experts, and cleanly restores
    // GDP + MTP state before returning. Falls back to draft_hbm_burst when !has_mtp() or n_past_ == 0 or k_max <= 1.
    int draft_hbm_mtp_burst(int32_t tok0, int k_max, std::vector<int32_t> & drafts, std::vector<float> * leads = nullptr);
    // Zero-waste hybrid compound HBM_MTP + Lookup burst (up to W = min(room, vmax_ - 1) <= 15 drafted tokens):
    //   - Long lookup hits (>= 4 tokens or >= k_target) are returned directly with zero draft compute.
    //   - Short lookup hits (1..3 tokens) are validated/extended in 1 batched HBM2 trunk pass + compound MTP-3 up to k_target.
    //   - Lookup misses run adaptive-K compound HBM_MTP (when allow_compound_mtp && has_mtp()) or plain HBM2 burst.
    // Follow with exact graphed verify_n([tok0, out.drafts...]) + verify_argmax() + commit_verify() + observe_hbm_accept().
    int draft_hybrid_burst(int32_t tok0, int room, const int32_t * lookup_drafts, int n_lookup,
                           NemoHybridBurst & out, bool allow_compound_mtp = true,
                           bool want_leads = false, int k_override = 0);
    NemoHbmDraftStats hbm_draft_stats() const;
    void reset_hbm_draft_stats();
    NemoVerGrpStats ver_grp_stats() const;
    void reset_ver_grp_stats();

private:
    const GGUFFile & f_;
    NemoChonkConfig c_;
    NemoOptions o_;
    const TensorInfo * emb_ = nullptr;
    int n_cards_ = 1;
    int devs_[G9_MAX_CARDS] = {};
    int n_past_ = 0;
    std::vector<float> h_emb_;
    std::unique_ptr<CommN> comm_;                 // the all-reduces; null: one card, or two with the fused exchange. Outlives card_'s streams
    size_t comm_floats_ = 0;                      // the largest one
    std::unique_ptr<NemoCard> card_[G9_MAX_CARDS];
    struct Pool;                                  // with comm_: a host thread for each card but the first
    std::unique_ptr<Pool> pool_;
    // f on every card, its device current: at the same time with pool_ (what CommN's host-sync mode needs), else one after the other
    void each_card(const std::function<void(NemoCard &)> & f);

    // The fused exchange of two cards: 3072-float trunk / MoE sums (mapped coherent). And the pinned host embedding
    bool fused_ = false;
    float * h_xchg_[2] = {nullptr, nullptr};
    int * h_flag_[2] = {nullptr, nullptr};
    int * h_xchg_err_ = nullptr;
    float * h_emb_pin_ = nullptr;
    float * h_pf_xchg_[2] = {nullptr, nullptr};   // [PF_SLOTS][n_ubatch * n_embd] pinned for batched cross-card sums
    int * h_pf_flag_[2] = {nullptr, nullptr};     // [2][PF_XCHG_NB * 16] mapped flags for GPU-side lock-free prefill exchange
    uint32_t pf_xchg_seq_ = 0;
    bool pf_f16_ = true;                          // G9_NEMO_PF_F16: end-to-end fp16 prefill GEMMs
    bool pf_x16_ = true;                          // G9_NEMO_PF_X16: fp16 cross-card exchange in prefill
    bool pf_dev_xchg_ = true;                     // G9_NEMO_PF_DEV_XCHG: GPU-side lock-free fused prefill exchange
    bool pf_moe_dev_ = true;                      // G9_NEMO_MOE_DEV: device-side MoE grouping
    bool pf_stage_gtt_ = true;                    // G9_NEMO_PF_STAGE_GTT: device-side cold GTT staging in prefill
    bool pf_gdp_ = true;                          // G9_NEMO_GDP_PF: tile-parallel GDP prefill
    bool mqa_v2_ = true;                          // G9_NEMO_MQA_V2: v_pk_fma_f16 FA2 prefill + multi-head verify MQA
    bool kv_host_ = false;                        // G9_NEMO_KV_HOST: shared mapped pinned host RAM for Sparse-MQA K/V rows
    bool ik_q8_ = false;                          // G9_NEMO_IK_Q8: symmetric int8 (136 B/row) indexer key cache
    bool ik_host_ = false;                        // G9_NEMO_IK_HOST: shared mapped pinned host RAM for indexer key cache
    bool pf_slim_ = false;                        // G9_NEMO_PF_SLIM: aliased prefill phase arena + 384/160 MiB EXP_MARGIN
    int pf_slim_level_ = 0;                       // 0=off, 1=slim(384 MiB), 2=tight(160 MiB + ub<=256 + transient Gemm)
    bool pf_slim_tight_ = false;                  // PF_SLIM>=2 or (PF_SLIM>=1 && G9_VRAM_TIGHT=1)
    int router_bf16_mode_ = 1;                    // G9_NEMO_ROUTER_BF16: 0=FP32, 1=exact BF16(default), 2=force RNE BF16
    int router_bf16_layers_ = 0;                  // number of MoE routers packed in compact BF16
    bool shard_lat_down_ = false;                 // G9_NEMO_SHARD_LAT=1: shard ffn_latent_down dim 1 across n_cards
    bool shard_lat_up_ = false;                   // G9_NEMO_SHARD_LAT=1|up: shard ffn_latent_up dim 1 across n_cards
    int mtp_hbm_experts_ = 0;                     // HBM2 expert slots assigned to blk.40 MTP (G9_NEMO_MTP_HBM_FRAC)
    bool hq_tier_on_ = false;                     // G9_NEMO_HQ_HBM=<overlay.gguf>: two-zone mixed-quant HBM2 hot-expert tier
    int hq_experts_total_ = 0;                    // total Zone-0 pinned HQ experts across all MoE layers
    bool ver_grp_ = false;                        // G9_NEMO_VER_GRP: bit-exact expert-grouped verify_n (default ON on gfx900)
    bool ver_graph_ = true;                       // G9_NEMO_VER_GRAPH: device-side HIP-graphed verify_n (default ON when graphs_on)
    bool hbm_mtp_ = false;                        // G9_NEMO_HBM_MTP: compound HBM2-only trunk + MTP-3 drafting (opt-in default 0)
    int hbm_mtp_stride_ = 3;                      // G9_NEMO_HBM_MTP_STRIDE: MTP steps per trunk round (default 3, 1..3)
    uint64_t ver_graph_captures_ = 0;
    uint64_t ver_graph_replays_ = 0;
    uint64_t ver_ungraphed_calls_ = 0;
    uint8_t * h_k_cache_ = nullptr;               // shared host K cache (owned on rank 0 when kv_host_)
    uint8_t * h_v_cache_ = nullptr;               // shared host V cache (owned on rank 0 when kv_host_)
    uint8_t * h_mt_kc_ = nullptr;                 // shared host MTP K cache (owned on rank 0 when kv_host_ && mtp_)
    uint8_t * h_mt_vc_ = nullptr;                 // shared host MTP V cache (owned on rank 0 when kv_host_ && mtp_)
    uint8_t * h_ik_cache_ = nullptr;              // shared host indexer key cache (owned on rank 0 when ik_host_)
    uint8_t * h_mt_ikc_ = nullptr;                // shared host MTP indexer key cache (owned on rank 0 when ik_host_ && mtp_)
    mutable bool emb_busy_ = false;
    // Dynamic LFU ExpCache host state (shared across symmetric cards)
    struct ExpState;
    std::unique_ptr<ExpState> exp_;
    // Host CPU cold-expert execution tier (G9_CPU_TIER=1, opt-in default 0)
    std::unique_ptr<CpuExpTier> cpu_tier_;
    int * h_cpu_ids_ = nullptr;                   // pinned [VX * n_expert_used] router ids for CPU tier
    const float * d_cpu_lat_out_ = nullptr;       // mapped device alias of cpu_tier_->mailbox().outputs (rank 0)
    struct PfScratch;                             // reusable host buffers of forward_chunk
    std::unique_ptr<PfScratch> pf_;
    int vmax_ = 0;                                // widest verify_n
    std::vector<int32_t> vf_tok_;                 // the tokens of a verify_n that is not committed yet
    int logits_row_ = -1;                         // the row of the last verify the current logits are (-1: NemoCard::logits)
    void * h_top_[G9_MAX_CARDS] = {};             // mapped: top-2 parts of verify_n's rows, then of an MTP draft
    NemoHbmDraftCfg hbm_draft_cfg_{};
    NemoHbmAdapt hbm_adapt_{};
    float last_burst_cold_miss_rate_ = -1.0f;
    int * h_oracle_ids_ = nullptr;                // mapped pinned [n_trunk * n_expert_used] true unmasked router ids (rank 0)
    bool oracle_bound_ = false;
    bool oracle_has_done_ev_ = false;
    NemoHbmDraftStats hbm_stats_{};
    uint64_t oracle_hits_base_ = 0;
    uint64_t ver_grp_items_base_ = 0;
    uint64_t ver_grp_groups_base_ = 0;
    struct Mtp;                                   // host state of the MTP block
    std::unique_ptr<Mtp> mtp_;
    void no_verify(const char * what) const;      // throws between verify_n and commit_verify
    void mtp_feed(const int32_t * tokens, int n, bool batched);   // n tokens were committed; their streams are still on the cards
    void row_to_host(int row, float * out) const;
    void topk_row(int row, int k, int32_t * ids, float * vals) const;
    void top2_rows(int row0, int n, int32_t * ids, float * lead) const;
    int32_t decode_hbm_draft_step(int32_t token, int pos, bool record_oracle, float * lead);
    void verify_hbm_draft_batch(const int32_t * tokens, int B, int pos0, bool record_oracle, int32_t * out_ids, float * out_leads);
    int draft_hbm_mtp_burst_impl(int32_t tok0, int k_max, const int32_t * prefix_lookup, int n_prefix,
                                 std::vector<int32_t> & drafts, std::vector<float> * leads);
    int mtp_run_steps(int pos0, int32_t tok0, int depth, int32_t * out, float * lead, bool force_hbm);
    void oracle_prefetch_begin();
    void oracle_execute_actions(const std::vector<NemoOraclePool::Action> & actions);
    void oracle_prefetch_step(int step_idx, int max_new_dma, bool repeat_only);
    void oracle_prefetch_steps(int n_steps, int n_keep, int step_base, int max_new_dma, bool repeat_only);
    void oracle_prefetch_backfill();
    void bind_oracle_slots();
    void unbind_oracle_slots();
    // one step of all cards: rec's kernels, captured once a key and replayed (DGraphs), d_pos = pos
    void launch_step(uint64_t key, int pos, const std::function<void(NemoCard &)> & rec, bool use_graph = true);
    void run_moe_cpu_tier(int il, int T, const std::function<MoeBufs(const NemoCard &)> & get_bufs);
    void decode_cpu_tier(int pos, int var);
    void verify_cpu_tier(int K, int pos0, int var, int n_plain);
    void mtp_settle();
    void finish_async_swaps(bool wait);
    void maybe_promote(int n_tok, bool force_stats = false, bool force_promo = false);
    void sync_all() const;
    void forward_chunk(const int32_t * tokens, int T, bool need_logits, float * all_logits);
};
#endif // G9_NEMO_HOST_ONLY

} // namespace g9
