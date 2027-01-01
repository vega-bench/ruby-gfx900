// DFlash2 block drafter for Qwen4-35B-A3B (RadixArk's GGUF, arch dflash with a selector): 7 drafts from one pass of 5 small
// layers over [last token, MASK x 7]. Its context is not tokens but the target's own states: what the hyper-connection
// mixer hands to layers 20, 24, 28, 32, 36 (one row of E each, as quartz reads them), turned into K / V rows of a 2048-row ring a slot.
// It has no embedding and no LM head of its own (the target's). Drafts only: every token is still verified by the target.
#pragma once
#include <hip/hip_runtime.h>
#include <memory>
#include <string>
#include <vector>
#include "device.h"
#include "dgraph.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

struct DflState {            // a slot's ring: K / V rows of positions [lo, hi), position p at row p % 2048
    DevBuf ring;             // f16 [layer][kv head][K, V][2048][128]
    int lo = 0, hi = 0;
    void clear() { lo = hi = 0; }
};

class DFlash2 {
public:
    static constexpr int T = 8, P = T - 1, E = 2048, F = 6144, NL = 5, NH = 16, NKV = 2, HD = 128, WIN = 2048, RK = 256, TOP = 16, GRP = 128;
    static constexpr int NTAP = 5, ZMAX = 4, NSPL = 15;
    static constexpr int TW = NTAP * E;                 // floats a tap row
    // Fixed-address device metadata for HIP-graphed DFlash2::body() (G9_Q4_DFL_GRAPH=1).
    struct StepMeta {
        const void * ring[ZMAX];
        int pos[ZMAX];
        int lo[ZMAX];
        int hist_len[ZMAX];
        int cks[ZMAX];
    };
    static bool graph_enabled();
    int64_t graph_replays() const { return dg_.replays(); }
    int graph_captures() const { return dg_.captures(); }
    // share: another instance's weights (a reader on the same card). n_vocab: the target's
    DFlash2(const std::string & path, int n_vocab, hipStream_t st, const DFlash2 * share = nullptr);
    ~DFlash2();
    void set_stream(hipStream_t s) { st_ = s; }
    // VRAM for a drafter of `weights` bytes: those, a ring a slot, the tap rows of a 4096-token chunk (two sets) and the pass buffers
    static size_t vram_bytes(size_t weights, int slots) { return weights + (size_t) slots * ring_bytes() + (size_t) 2 * 4096 * TW * 4 + ((size_t) 128 << 20); }
    static size_t ring_bytes() { return (size_t) NL * NKV * 2 * WIN * HD * 2; }
    int tap_index(int il) const { for (int i = 0; i < NTAP; ++i) if (tap_[i] == il) return i; return -1; }
    int mask_token() const { return mask_; }
    // the target's residual R [nt][hc][E] at the input of layer tap k -> rows [nt][NTAP][E] of taps
    void tap(const float * R, int hc, int nt, int k, float * taps);
    // n committed rows of taps at positions pos .. of one sequence / one row each of n (<= 8) sequences
    void feed(DflState & s, const float * taps, int n, int pos);
    void feed_rows(DflState * const * s, const int * pos, const float * taps, int n);
    // queue the draft pass of Z (1..ZMAX) blocks: rows [Z] embedding rows (host, E floats) of the last tokens, at pos[z] =
    // the slot's n_past (its ring must end there). Leaves the normed hidden rows in h() / hq8(), and queues gate rows to the host.
    void body(DflState * const * s, const int * pos, const float * const * erow, const float * mask_row, int Z);
    const float * h() const { return xn_.as<float>(); }        // [Z * T][E]
    const void * hq8() const { return qa_.p; }                  // the same as q8_1
    // host, after the stream is idle: the walk over block z's top-TOP candidates of rows 1 .. P (ids / vals [P][TOP]);
    // out [P] tokens, conf [P] the probability the selector gives each among its candidates
    void walk(int z, int32_t last, const int32_t * ids, const float * vals, int32_t * out, float * conf);
private:
    void mvn(const std::string & n, const void * q, int K, float * out, int nt);
    const DevMat & M(const std::string & n) const { return w_.mat(n); }
    const float * V(const std::string & n) const { return w_.vec(n); }
    hipStream_t st_;
    int tap_[NTAP] = {}, mask_ = -1, nv_ = 0;
    float eps_ = 1e-6f, base_ = 1e7f;
    Weights w_;
    std::shared_ptr<std::vector<uint8_t>> sel_;             // host: selector_predecessor, then selector_successor (q8_0 rows)
    DevBuf x_, xn_, qa_, qb_, dyn_, q_, k_, v_, junk_, part_, o_, g_, u_, fx_, fq_, fk_, fv_, mrow_;
    std::shared_ptr<DevBuf> cb_;                            // conv bases [layer][attention, FFN][side][tap][E]
    bool mask_up_ = false;
    const float * last_mask_ = nullptr;
    float * gate_h_ = nullptr, * erow_h_ = nullptr;         // pinned
    DevBuf gate_;
    int eri_ = 0;
    DGraphs dg_;
    DevBuf d_meta_;                                         // fixed-address StepMeta on device (lazy)
    StepMeta * meta_h_ = nullptr;                           // 4-slot pinned host ring for async H2D
    int metai_ = 0;
};

} // namespace g9
