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
#include <hip/hip_runtime.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "cards.h"
#include "ckpt.h"
#include "config.h"
#include "device.h"
#include "exp_cache_plan.h"
#include "gguf_file.h"
#include "kv_rotor.h"
#include "model.h"

namespace g9 {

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

constexpr int NEMO_SPEC_COLS = 16;

struct NemoHbmDraftStats {
    uint64_t bursts = 0;
    uint64_t draft_steps = 0;
    uint64_t draft_cold_saved = 0;   // cold GTT expert reads skipped during HBM2-only drafting
    uint64_t oracle_enqueued = 0;    // unique cold experts asynchronously DMA'd on copy_st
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
    double compression() const { return total_groups ? (double) total_items / (double) total_groups : 1.0; }
};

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
    void set_ver_grp(bool on);        // toggle G9_NEMO_VER_GRP at runtime (paired A/B tests in one process)
    void set_hbm_mtp(bool on);        // toggle G9_NEMO_HBM_MTP at runtime (paired A/B tests in one process)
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
    bool ver_grp_ = false;                        // G9_NEMO_VER_GRP: bit-exact expert-grouped verify_n (opt-in default 0)
    bool hbm_mtp_ = false;                        // G9_NEMO_HBM_MTP: compound HBM2-only trunk + MTP-3 drafting (opt-in default 0)
    int hbm_mtp_stride_ = 3;                      // G9_NEMO_HBM_MTP_STRIDE: MTP steps per trunk round (default 3, 1..3)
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
    int mtp_run_steps(int pos0, int32_t tok0, int depth, int32_t * out, float * lead, bool force_hbm);
    void oracle_prefetch_step();
    void oracle_prefetch_steps(int n_steps, int n_keep = -1);
    void bind_oracle_slots();
    void unbind_oracle_slots();
    // one step of all cards: rec's kernels, captured once a key and replayed (DGraphs), d_pos = pos
    void launch_step(uint64_t key, int pos, const std::function<void(NemoCard &)> & rec);
    void run_moe_cpu_tier(int il, int T, const std::function<MoeBufs(const NemoCard &)> & get_bufs);
    void decode_cpu_tier(int pos, int var);
    void verify_cpu_tier(int K, int pos0, int var, int n_plain);
    void mtp_settle();
    void finish_async_swaps(bool wait);
    void maybe_promote(int n_tok, bool force_stats = false, bool force_promo = false);
    void sync_all() const;
    void forward_chunk(const int32_t * tokens, int T, bool need_logits, float * all_logits);
};

} // namespace g9
