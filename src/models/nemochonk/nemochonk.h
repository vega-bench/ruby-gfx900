// NemoChonk-Nano-95B-A7B-Preview (arch "nemochonk", llama.cpp src/models/nemochonk.cpp) forward pass for gfx900.
// Dual-MI25 (G9_RSPLIT=0,1) + bundled HBM2/GTT zero-copy MXFP4 ExpCache + pk_vperm (v_pk_fma_f16) MoE kernels.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "config.h"
#include "device.h"
#include "gguf_file.h"
#include "kv_rotor.h"
#include "model.h"

namespace g9 {

bool nemochonk_is_mat(const TensorInfo & t);

struct NemoOptions {
    int n_ctx = 16384;
    int n_ubatch = 128;
    // Speculative decoding. mtp_path: a GGUF holding the MTP block (mtp-NemoChonk-*.gguf, blk.<n_layer>); its token_embd and
    // output.weight are not loaded, the model's own are used. spec_max: the widest verify_n() (1 .. NEMO_SPEC_COLS); 0: none and
    // no memory for it; -1: NEMO_SPEC_COLS with an MTP block, else 0 (prompt lookup alone: set it)
    std::string mtp_path;
    int spec_max = -1;
    KvQuantType kv_type = KvQuantType::F16;   // F16 (default), Q8_0 (1.88x smaller), ROTOR4 (3.56x smaller + FP16 sink/recent)
};

constexpr int NEMO_SPEC_COLS = 16;

struct NemoCard;

class NemoChonk {
public:
    NemoChonk(const GGUFFile & f, const NemoChonkConfig & c, const NemoOptions & o);
    ~NemoChonk();

    const NemoChonkConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_ubatch() const { return o_.n_ubatch; }
    int n_past() const { return n_past_; }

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

    // The MTP block. Row p of its KV cache is made of (token p + 1, the trunk's state at p). decode(), forward() and
    // commit_verify() keep the rows of committed tokens up to date, so a caller only drafts.
    bool has_mtp() const { return mtp_ != nullptr; }
    // drafts for the tokens after tok (sampled, not run yet), each from the one before: how many (depth, less at the end of the
    // context). lead (may be null): the best logit minus the next one, what DraftStop::see() and a --mtp-gap take
    int mtp_draft(int32_t tok, int depth, int32_t * out, float * lead);
    // rows pos0 .. pos0 + n - 1 (n <= the prefill chunk): next[i] = token pos0 + i + 1, h[r] = card r's n rows of n_embd floats
    void mtp_ingest(int pos0, const int32_t * next, const float * const * h, int n);

private:
    const GGUFFile & f_;
    NemoChonkConfig c_;
    NemoOptions o_;
    const TensorInfo * emb_ = nullptr;
    int n_cards_ = 1;
    int devs_[2] = {0, 1};
    int n_past_ = 0;
    uint32_t xchg_seq_ = 0;
    std::vector<float> h_emb_;
    std::unique_ptr<NemoCard> card_[2];

    // Cross-card 3072-float trunk / MoE reduction & pinned host embedding (mapped coherent)
    float * h_xchg_[2] = {nullptr, nullptr};
    int * h_flag_[2] = {nullptr, nullptr};
    int * h_xchg_err_ = nullptr;
    float * h_emb_pin_ = nullptr;
    float * h_pf_xchg_[2] = {nullptr, nullptr};   // [PF_SLOTS][n_ubatch * n_embd] pinned for batched cross-card sums
    mutable bool emb_busy_ = false;
    // Dynamic LFU ExpCache host state (shared across symmetric cards)
    struct ExpState;
    std::unique_ptr<ExpState> exp_;
    struct PfScratch;                             // reusable host buffers of forward_chunk
    std::unique_ptr<PfScratch> pf_;
    int vmax_ = 0;                                // widest verify_n
    std::vector<int32_t> vf_tok_;                 // the tokens of a verify_n that is not committed yet
    int logits_row_ = -1;                         // the row of the last verify the current logits are (-1: NemoCard::logits)
    void * h_top_[2] = {nullptr, nullptr};        // mapped: top-2 parts of verify_n's rows, then of an MTP draft
    struct Mtp;                                   // host state of the MTP block
    std::unique_ptr<Mtp> mtp_;
    void no_verify(const char * what) const;      // throws between verify_n and commit_verify
    void mtp_feed(const int32_t * tokens, int n, bool batched);   // n tokens were committed; their streams are still on the cards
    void row_to_host(int row, float * out) const;
    void topk_row(int row, int k, int32_t * ids, float * vals) const;
    void top2_rows(int row0, int n, int32_t * ids, float * lead) const;
    // one step of both cards: rec's kernels, captured once a key and replayed (DGraphs), d_pos = pos
    void launch_step(uint64_t key, int pos, const std::function<void(NemoCard &)> & rec);
    void maybe_promote(bool force_stats = false);
    void sync_all() const;
    void forward_chunk(const int32_t * tokens, int T, bool need_logits, float * all_logits);
};

} // namespace g9
