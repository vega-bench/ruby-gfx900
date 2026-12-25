// NemoChonk-Nano-95B-A7B-Preview (arch "nemochonk", llama.cpp src/models/nemochonk.cpp) forward pass for gfx900.
// Dual-MI25 (G9_RSPLIT=0,1) + bundled HBM2/GTT zero-copy MXFP4 ExpCache + pk_vperm (v_pk_fma_f16) MoE kernels.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "config.h"
#include "device.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

bool nemochonk_is_mat(const TensorInfo & t);

struct NemoOptions {
    int n_ctx = 16384;
    int n_ubatch = 128;
};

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
    void maybe_promote(bool force_stats = false);
    void sync_all() const;
    void forward_chunk(const int32_t * tokens, int T, bool need_logits, float * all_logits);
};

} // namespace g9
