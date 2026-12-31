// Qwen3.8 (arch qwen35) forward pass, plain (unfused) decode graph: one token at a time per sequence. Also arch qwen35moe
// (QwenConfig::moe): the same blocks with layer_moe as the FFN.
// Blocks (attention, gated delta net, MLP, MTP) are separate functions so a new release can reuse what matches.
#pragma once
#include <atomic>
#include <functional>
#include <thread>
#include <memory>
#include <initializer_list>
#include <string>
#include <utility>
#include <set>
#include <map>
#include <vector>
#include "config.h"
#include "gguf_file.h"
#include "model.h"
#include "ckpt.h"
#include "exp_cache.h"
#include "mv_gfx900.h"
#include "dgraph.h"
#include "kv_rotor.h"

namespace g9 {

namespace clef { struct Record; }
class DFlash2;
struct DflState;

struct QwenOptions {
    int n_ctx = 4096;
    bool load_mtp = true;
    std::string mtp_path;   // a GGUF holding blk.<n_layer> (nextn), for files without one
    std::string dflash_path;   // Qwen4 on one card or the row split: a DFlash2 drafter GGUF (dflash2.h)
    bool kv_q8 = false;     // q8_0 KV cache (272-byte rows; G9_KV=q8_0 also turns it on)
    bool kv_host = false;   // qwen4exp: K / V in pinned host RAM, a VRAM cache of the selected blocks (G9_KV_HOST=1 also)
    int prefill_chunk = 1024;  // batched GEMM prefill: tokens a chunk, halved until it fits in memory (0: off; G9_PCHUNK sets it exactly)
    int n_slots = 1;        // independent sequences, each with its own KV cache, GDN / conv state and MTP h (use_slot)
    const class Qwen35 * share = nullptr;   // another Qwen35 of the same file on the same card: its weights, no second copy
    bool reader = false;    // with share: prefills slots lent to it (lend); no KV cache or host rows of its own
    std::string ple_path;   // qwen4exp: the GGUF holding per_layer_token_embd (default: G9_PLE, else the model's split siblings)
};

class Gemm;

bool qwen35_is_mat(const TensorInfo & t, bool qwen4);   // the tensors Qwen35 uploads as matrices (Weights::load is_mat)
struct TsGroup;
struct TsComm;

// a pass's values on the device, for the kernels of a decode graph (qwen4_graph.inc)
struct Q4Step {
    int seq, seq2, seq3;    // TsComm's counters of this card as the pass starts
    int gen, m9, kstep;     // rs_gen_, Mv9Buf::seq, kstep_
    int past, row, pos, poff;   // the pass's first KV row, the same in the ring, its RoPE position, pos_off_
    int conv, pcp;          // the halves in use of the GDN conv windows and of the PLE conv history
    int hcb;                // host KV: blocks below are in host RAM
};
// per-column values on the device for Qwen4 decode_batch HIP graphs (qwen4_graph.inc, qwen4_batch.inc)
struct Q4BStep {
    int past[8];            // each column's slot n_past (KV row to write; dense n_kv = past + 1)
    int row[8];             // KV ring row to write (sel ? past % qsa_W_ : past)
    int pos[8];             // RoPE position (past + pos_off)
    int poff[8];            // pos_off (for k_idx_pool_bg)
    int conv[8];            // GDN conv half (past & 1)
    int pcp[8];             // PLE conv history half (st_pcp)
    int hcb[8];             // host KV flushed block count (hc_ / P)
    int j0[8];              // completing pool block index ((past + 1) / P > past / P ? past / P : -1)
};
template <int Q4Step::*N> struct QInt;   // an argument that counts from field N (qwen35.hip)
struct Q4Graphs;
struct Q4GraphsDel { void operator()(Q4Graphs * p) const; };

class Qwen35 {
public:
    static double table_ms();   // Qwen4: host time spent in the n-gram table so far (all instances)
    Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o);
    ~Qwen35();

    const QwenConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }
    // RoPE position of KV row i is i + pos_off() for text. An image of n embedding rows on an nx x ny grid advances
    // the position by max(nx, ny), not n (llama.cpp mtmd M-RoPE), so pos_off() <= 0 after images. Per slot.
    int pos_off() const { return pos_off_; }
    void set_pos_off(int o);

    // Captures normalized rows in order. Scoped to one model and one request.
    void clef_rows(const clef::Record & record, float * device_rows);
    void reset();                                   // empty sequence: zero GDN/conv state, KV length 0 (the current slot)
    // slots (QwenOptions::n_slots): every call below works on the current slot's sequence. Switching is O(1) (the
    // state buffers swap) and stream-ordered; not between a forward_n and its commit.
    int n_slots() const { return (int) park_.size(); }
    int slot() const { return slot_; }
    void use_slot(int s);
    // one decode step for B (1..BMAX) different slots: token toks[b] of slot slots[b]. The matvecs run B columns at
    // once; the GDN and attention steps run per column on that slot's state. Returns device logits, row b for slot
    // slots[b]. Per column the arithmetic is decode()'s (the multi-column matvecs are bit-identical per column).
    static constexpr int BMAX = 8;
    const float * decode_batch(const int * slots, const int32_t * toks, int B);
    // two groups of slots in flight (layer split: the far card runs one group's next step while the home card finishes
    // the other's). begin queues group g's step (g 0 / 1; B 1..BMAX slots, decode() for B = 1, else decode_batch()) and
    // its top K (1..64, B K <= 512) into g's own logits and host buffers; end waits for it: ids / vals [B][K], returns
    // its logits rows (valid until g's next begin). The same arithmetic as decode_batch() a column. Nothing else may run
    // on the model between a begin and its end except the other group's begin / end.
    void decode_batch_begin(int g, const int * slots, const int32_t * toks, int B, int K);
    const float * decode_batch_end(int g, int32_t * ids, float * vals);
    // one decode step; token >= 0 looks up the embedding, else embd (n_embd floats, host) is the input row.
    // pos4: M-RoPE (t, h, w, e) position; nullptr = text (all four = n_past). Returns device logits.
    const float * decode(int token, const float * embd = nullptr, const int * pos4 = nullptr);
    void logits_to_host(float * out) const;         // n_vocab floats, synchronous
    void row_to_host(const float * row, float * out) const;   // a logits row of decode / forward_n / mtp (n_vocab floats), synchronous
    // the K (1..64) largest logits, ids and values, largest first (equal values: lower id first), synchronous
    void topk_to_host(int K, int32_t * ids, float * vals);
    hipStream_t stream() const { return st_; }
    // layer split over 2 to G9_MAX_CARDS cards (G9_SPLIT=d0,d1,..,home[:c1,c2,..]): layers [0, c1) on card d0, [c1, c2) on d1, .., the
    // rest and the head on card home. c1; 0: one card
    int split() const { return cuts_.empty() ? 0 : cuts_[0]; }
    // tensor split (G9_TSPLIT=a,b[,..]; tsplit.inc): this object is card a's part and drives the other cards'
    bool tsplit() const { return ts_ != nullptr; }
    bool rsplit() const { return rs_; }

    // ---- multi-token forward (MTP verify, chunked prefill) and the MTP head (ruby)
    // tokens a forward_n (MTP draft depth <= 4, DFlash2 7 drafts, lookup runs up to NMAX - 1). Past CMAX columns the
    // matvecs run as launches of at most CMAX columns each (mvq8n; mv.hip's kernels are written for <= 8): each column's
    // sums are those of one column, so a forward_n of any width still matches decode() bit for bit
    static constexpr int NMAX = 24;
    static constexpr int CMAX = 8;
    static constexpr int VMAX = NMAX;               // columns a verify_batch (up to NMAX across active slots); the saved GDN rows hold this many
    // feed n (1..NMAX) tokens at positions n_past .. n_past + n - 1 WITHOUT committing the recurrent state: logits
    // of every token (logits_n(i), device), the output-normed hidden of every token (h_n(i), device); KV rows are
    // written for all n. Per token the arithmetic is decode()'s, so the logits match decode() bit for bit.
    void forward_n(const int32_t * toks, int n);
    void commit(int a);                             // keep the first a tokens of the last forward_n (GDN / conv, n_past)
    const float * logits_n(int i) const { return logits_.as<float>() + (size_t) i * c_.n_vocab; }
    const float * h_n(int i) const { return hbuf_.as<float>() + (size_t) i * h_width(); }
    int h_width() const { return c_.qwen4 ? c_.hcw() : c_.n_embd; }   // floats an MTP h row (qwen4exp: the hc-wide residual)
    bool has_mtp() const { return mtp_on_; }
    std::vector<StateRegion> state_regions();       // recurrent state + the pending MTP h (CheckpointStore)
    // chat resume (g9-server): the current slot's per-row buffers for rows [0, n), each a prefix of its buffer: K and V of
    // every attention layer (the MTP head's too) and, qwen4, the indexer's raw keys and the pooled keys of complete
    // blocks. Empty when they are not plain prefixes on one card: host KV, or a layer or tensor split.
    std::vector<StateRegion> seq_regions(int n);
    // chat resume: rows [0, n) were just restored through seq_regions(n) and are text (RoPE position = row). A slot that
    // has read an image takes the position of a pool's first row from its table: those of the pools that begin in the
    // restored rows are the slot's previous conversation's until they are written again here.
    void seq_restored(int n);
    void prepare_checkpoint();
    void restore_checkpoint_prefix(const int32_t * tokens, int n);
    void set_n_past(int n);   // host KV: rows past n come from the ring again
    void bench_depth(int n);                        // bench only: n zero KV rows before the prompt (attention cost of depth n)   // after restoring a checkpoint taken at n tokens
    // the MTP head on n (1..NMAX) pairs (h rows on the device, n_embd apart; tokens) at MTP positions pos0 ..
    // pos0 + n - 1 (its own KV cache). Leaves the last pair's shared-head-normed hidden in mtp_h(); returns the
    // last pair's device logits (nullptr unless want_logits).
    const float * mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd = nullptr);   // embd (host): input rows instead of toks
    const float * mtp_h() const { return mtph_.as<float>(); }
    // ---- the DFlash2 drafter (Qwen4, one card; dflash2.h): its context rows follow every commit by themselves
    bool has_dflash() const { return dfl_ != nullptr; }
    bool dfl_ready(int s);                 // slot s has context rows up to its n_past
    // 7 drafts and the drafter's confidence in each ([Z][7]) after the last token of each of Z (1..4) slots (not yet fed to
    // the model); nv > 0: only ids below nv. Synchronous. Like mtp(): not between a forward_n and its commit
    void dfl_draft(const int * slots, const int32_t * last, int Z, int32_t * out, float * conf, int nv);
    hipEvent_t prof_lm = nullptr;                   // G9_MTP_PROF (g9-gen): recorded before the lm_head of forward_n / mtp
    int mtp_vocab = 0;                              // > 0: the draft lm_head scores only ids 0 .. mtp_vocab - 1 (BPE merge order)
    int mtp_nlog() const { return mtp_nlog_; }      // logits the last mtp() call wrote (n_vocab, or the reduced count)
    const float * draft_head(const DevMat & Wo, const float * x);   // the MTP lm_head (reduced vocab: mtp_vocab)
    float * hpend() { return hpend_.as<float>(); }  // a device row for the caller's pending h (zeroed by reset)
    float * hcat() { return hcat_.as<float>(); }    // NMAX device rows for the caller to assemble pairs in
    // the K largest of each of nrows device rows (stride floats apart), nrows * K <= 512; ids / vals [row][K]
    void topk_rows(const float * src, int64_t stride, int nrows, int K, int32_t * ids, float * vals, int nv = 0);   // nv: logits a row (0: n_vocab)
    // the logits ids[0 .. n) of the same rows, [row][n], in host memory: penalties (G9_PEN_MTP) need the window's tokens beside the top
    // K, not whole rows. Queued: read them after the next topk_rows (it waits for the stream, of both cards on a row split)
    // and before the next gather_rows. ids must be ones the row holds (an MTP row: below mtp_nlog()). null: not possible (no ids,
    // more than GATHER, more than NMAX rows, no pinned memory); take the whole rows (row_to_host)
    static constexpr int GATHER = 2048;
    const float * gather_rows(const float * src, int64_t stride, int nrows, const int32_t * ids, int n);

    // ---- batched prefill (ruby): n tokens at n_past .. n_past + n - 1, committed, in chunks of pchunk() tokens
    // (GEMM matmuls). mtp_pairs: also run the MTP head over the (h_{j-1}, x_j) pairs (its KV cache) and leave the
    // last h in hpend(). all_logits (host, n x n_vocab floats, optional): every token's logits. Returns the last
    // token's device logits.
    int pchunk() const { return pm_; }
    // g9-server's slots: prefill() calls yield_fn while it runs, so the other slots' decode steps go in between and the
    // prefill's chunks (its arithmetic) stay as they are. yield_fn(false): before a chunk (not the first); any call is
    // allowed, another slot's prefill too. yield_fn(true): between two layers of a chunk, only when yield_want() is true
    // (one card, no image rows): decode / decode_batch / forward_n + commit / mtp of at most NMAX pairs on other slots,
    // no prefill. It must leave this prefill's slot current. Not called with a tensor split; a row split calls only
    // yield_fn(false) (both cards wait at the chunk boundary meanwhile).
    std::function<void(bool)> yield_fn;
    std::function<bool()> yield_want;
    std::function<void()> chunk_done;      // prefill(): after each chunk, n_past() moved on
    // a row / tensor split (G9_SPLIT_CANCEL, default 1), where yield_fn is not called: at a chunk's start (not the first) rank
    // 0 asks split_stop() (cheap, no side effects). true: once rank 1 waits at the same start (every earlier chunk queued on
    // both cards), split_edge() runs on this thread; it may save a checkpoint (both cards' state is still) and what it
    // throws stops the prefill on both ranks, n_past() the chunks done. Not called for the first chunk. On a tensor split an
    // image's chunks ask too (prefill_embd): a stop there leaves part of its rows, pos_off() not moved, nothing to resume from.
    std::function<bool()> split_stop;
    std::function<void()> split_edge;
    const float * h_dec(int b) const { return (c_.qwen4 ? hbuf_ : xn_).as<float>() + (size_t) b * h_width(); }   // after decode / decode_batch, before any other call: column b's MTP h row
    const float * h_pipe(int g, int b) const { return gh_[g].as<float>() + (size_t) b * h_width(); }   // the same for group g's last step, until its next begin
    int rows_to_flush() const;             // host KV: tokens until commit / decode copies ring rows to the host (INT_MAX without)
    // ---- a second instance that reads prompts while this one decodes (one card; the reader: QwenOptions share + reader).
    // lend: slot s's state (not the current slot) moves into r, whose calls then work on it; take_back returns it. Both
    // streams must be idle for it. Until take_back nothing here may touch slot s.
    void lend(int s, Qwen35 & r);
    void take_back(int s, Qwen35 & r);
    size_t reader_bytes() const { return scratch_b_ + ((size_t) 128 << 20); }   // what a reader allocates (measured, Qwen4 after full chunks: 1.25 GB, scratch_b_ 1.1 to 1.2)
    void set_cus(int n);                   // the stream runs on the card's first n CUs (0: all); waits for the old stream
    bool card_shared = false;              // another stream runs kernels: no kernel that needs all its blocks resident at once
    // ---- elastic expert cache (Qwen4, G9_EXP_ELASTIC=1; else both do nothing and return 0). shrink: moves the coldest experts
    // to GTT until at least bytes_needed of HBM2 came free on the card (row split: on each card); reclaim: brings the hottest
    // ones back within bytes_available. Both return the bytes a card, wait for the stream and leave the decode graphs valid.
    // Between steps, on the thread that runs the model. 0 too while the reader runs (card_shared) or inside a fanned-out call.
    // reset(), prefill() and the decode steps call them by themselves to keep G9_EXP_ELASTIC_MIN_FREE_MB free. Room a caller
    // shrank for must be in use before the next reset(): what is still free then goes back to the experts.
    size_t exp_cache_shrink(size_t bytes_needed);
    size_t exp_cache_reclaim(size_t bytes_available);
    // MTP verify for S slots in one pass (qwen4, one card or row split): C tokens a slot (toks [S][C]), or variable n[i]
    // tokens for slot slots[i] (sum(n) <= NMAX). Column off + i is slots[g]'s token i: logits_n() / h_n() of it are
    // forward_n's. Then one commit_col a slot (a of its tokens), in any order, before any other step.
    bool can_verify_batch(int S, int C) const;
    bool can_verify_batch_n(int total, int max_c) const;
    void verify_batch(const int * slots, int S, const int32_t * toks, int C);
    void verify_batch(const int * slots, const int * n, const int32_t * toks, int ns);
    void commit_col(int s, int col, int a);
    void drop_n();                         // after an error between forward_n and commit: forget the forward_n, on all ranks
    const float * prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits = nullptr);
    // an image: n = nx * ny embedding rows (host, n_embd floats each, row-major over the grid) at KV rows n_past ..
    // n_past + n - 1, M-RoPE positions (p, p + row, p + col, 0) with p = n_past + pos_off; then pos_off += max(nx, ny)
    // - n. mtp_pairs: the MTP head gets the image rows as its embedding input. Committed. Returns the last row's
    // device logits.
    const float * prefill_embd(const float * embd, int nx, int ny, bool mtp_pairs);

private:
    // ---- tensor split. ts_ (rank 0 only) holds the other rank; comm_ is set on both
    struct TsRankArg { TsComm * comm; int rank, dev; bool rs; };
    Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o, const TsRankArg * peer_of);
    std::unique_ptr<TsGroup> ts_;
    TsGroup * ts_home_ = nullptr;          // a rank past 0: rank 0's group (its worker threads run their calls; pf_yield)
    Qwen35 * ts_root_ = nullptr;           // a rank past 0: rank 0's engine (mid-chunk pf_yield decision atomic)
    bool pf_hand_ = false;                 // split: the running fanned prefill meets rank 0's yield_fn (pf_yield)
    int pf_mid_t_ = 0;                     // split mid-chunk pf_yield step counter
    std::atomic<int> pf_mid_dec_{0};       // rank 0 -> peer mid-chunk pf_yield decision ((t << 2) | act, INT_MAX on abort)
    TsComm * comm_ = nullptr;
    int ts_rank_ = 0, ts_dev_ = 0;
    std::shared_ptr<struct PartProf> parts_;   // G9_PARTS=1 (measurement only): where a Qwen4 pass's time goes, both cards of a row split too
    void part(int kind, bool end = false);
    DevBuf rsj_;                           // row split: both cards' head outputs, joined
    DevBuf rsg_;                           // qwen4_rsgdn.inc (G9_RS_GDN_P4): k_rsg_head's counters and step outputs
    void rsg_alloc();                      // at load: rsg_ (none unless G9_RS_GDN_P4 and the row split with 16 heads a card)
    bool rsg_head(int il, float * zp);     // layer_gdn's head as k_rsg_head (64 blocks); false: k_gdn_head
    void out_gdn(int il, int nt);          // ssm_out on the GDN heads' q8_1 output (q8b_) -> t_
    void out_gdn_f(int il, int nt);        // the same from fp32 (gn_)
    bool rs_out_i8(const std::string & name, const float * x, int kd, int nt, float * out = nullptr);   // out null: t_
    void ffn_dense_rs(int il, int nt, const char * gate, const char * up, const char * down, float * out);   // rsplit27.inc
    const float * rs_draft_head(const float * x);
    void out_attn(int il, int nt);         // attn_output on ao_ -> t_
    bool rs_kcut(const DevMat & W, int64_t k_mine) const;   // G9_RS_KO: W cut by columns (K = this card's heads' half)
    void rs_ksum(int nt);                  // G9_RS_KO: t_ (nt x n_embd) += the other card's partial (hc_own_: of this card's columns only)
    bool hc_own_ = false;                  // q4_body: a card keeps its own columns of the residual and of t_ only (G9_HC_OWN, qwen4_host.inc)
    bool rs_ = false;                      // row split (G9_RSPLIT; qwen4_rsplit.inc): block outputs are whole on both cards
    DevBuf rs_bar_;                        // its kernels' grid barrier counter, and the next arrival round
    unsigned rs_gen_ = 0;
    int coop_dev_ = 0;                     // device for cooperative grid-barrier occupancy checks (single-card / stage home)
    void q4_coop_warmup();                 // pre-warm cooperative occupancy cache at load (avoids HIP queries in graph capture)
    bool q4_moe_rs(int il, int nt);
    // decode graphs (qwen4_graph.inc)
    std::unique_ptr<Q4Graphs, Q4GraphsDel> q4g_;
    bool q4g_begin(int mode, int n, int row);
    bool q4g_begin_batch(const int * slots, int B);
    void q4g_end();
    template <class F> void q4g_run(F f);
    bool q4g_on() const;                                         // between q4g_begin and q4g_end of a pass with a graph form
    template <int Q4Step::*N> QInt<N> q4g_v(int off = 0, int plain = 0) const;   // the pass's value N + off, from the device; outside a graph's pass: plain
    QInt<&Q4Step::gen> q4g_gen(unsigned g) const;                // the host's value as it is, or as an offset from the pass's
    QInt<&Q4Step::kstep> q4g_kstep() const;
    QInt<&Q4Step::hcb> q4g_hcb() const;
    int q4g_nch() const;
    int q4g_nblk() const;
    bool g27_begin(int mode, int n, int row);                    // G9_27B_GRAPH (graph27.inc): q4g_begin for Qwen3.8-27B (mode 0 decode, 1 forward_n)
    int q4g_ch() const;                                          // graph27.inc: the pass's key chunk size
    // row split: the lm head's rows are cut too; each card has its half of every logits row, at its place in the row
    // the head's rows are dealt out in runs of RS_RUN (so the draft's first mtp_vocab ids are halved too): rank r's j-th logit is
    // id rs_id(r, j); in a logits row it sits at r V / 2 + j
public:
    static constexpr int RS_RUN = 256;
private:
    static int rs_id(int r, int j) { return j / RS_RUN * (2 * RS_RUN) + r * RS_RUN + j % RS_RUN; }
    static void rs_merge(const float * va, const float * vb, int nrows, int K, int32_t * ids, float * vals);
    void dfl_top(const int * slots, const int32_t * last, int Z, int nv);   // dfl_draft up to the blocks' top-K tables in dtk_
    void rs_lm(const float * x, float * out, int nt, int64_t ids = 0);   // ids: only the first ids of them
    void rs_row(bool mtp, int64_t off, float * out) const;     // this card's half of a row -> its places in out
    bool q4_attn_cols(int il, int nt, int pbase, bool r8);     // forward_n's dense attention, all columns in one launch
    bool ts_fan() const;                   // a public call to run on both ranks
    template <class F> auto ts_run(F f);   // f(rank r) on rank r's worker thread, f(*this) here
    void ts_sum(float * x, size_t n);      // the ranks' partial block outputs, added (no-op without tensor split)
    const float * ts_h(const float * h, size_t n);   // the MTP head's input: rank 0's rows, on every rank
    void rs_mtp_tag(const float * h);                // qwen4_rsmtph.inc (G9_RS_MTP_H): rank 0 tags h's engine buffer before a fanned mtp()
    const float * rs_mtp_hin(const float * h, size_t n);   // q4_mtp's h: this rank's own copy when tagged, else ts_h
    DevBuf ts_hin_;

    std::unique_ptr<DFlash2> dfl_;
    std::unique_ptr<DflState> dst_;        // the current slot's drafter context
    DevBuf dtap_, dlog_;                   // the last pass's tap rows; draft logits
    float * dtk_ = nullptr;                // pinned: top-16 of the 7 draft rows of 4 blocks
    std::vector<float> dmask_;
    void dfl_init(const DFlash2 * share);
    void dfl_tap(int il, int nt);
    void dfl_feed(int row, int n, int pos);   // tap rows row .. of the last pass: the current slot's tokens at pos ..

    void pf_yield(bool in_chunk);          // prefill(): yield_fn, with the chunk's live rows set aside
    void pf_split_edge();                  // pf_yield(false) on a split: G9_SPLIT_CANCEL's chunk-start handshake
    DevBuf yb_[5];                         // the rows the other slots' steps use meanwhile
    void layer_gdn(int il);
    void layer_gdn_n(int il, int nt, const int * seg_slots = nullptr, const int * seg_lens = nullptr, int nseg = 0);   // seg_slots: verify_batch per-slot segments
    void layer_gdn_pf(int il, int nt);             // prefill: the chunk's tokens, state committed
    void layer_attn(int il, const int pos4[4], int nt, int pbase);
    void layer_ffn(int il, int nt = 1);
    // SwiGLU on xn_ (nt rows) into out: the dense FFN (ffn_gate / up / down) or qwen35moe's shared expert (*_shexp)
    void ffn_dense(int il, int nt, const char * gate, const char * up, const char * down, float * out);
    void layer_moe(int il, int nt);                // qwen35moe FFN into t_: routed experts + the gated shared expert
    void layer_gdn_b(int il, const int * slots, int B);                     // decode_batch: per-slot GDN state
    void layer_attn_b(int il, const int * slots, int B);                    // decode_batch: per-slot KV cache
    std::vector<DevBuf> & st_kv(int s, bool v) { return s == slot_ ? (v ? kv_v_ : kv_k_) : (v ? park_[s].kv_v : park_[s].kv_k); }
    std::vector<DevBuf> & st_ssm(int s) { return s == slot_ ? ssm_ : park_[s].ssm; }
    std::vector<DevBuf> & st_conv(int s) { return s == slot_ ? conv_ : park_[s].conv; }
    int & st_np(int s) { return s == slot_ ? n_past_ : park_[s].n_past; }
    int & st_po(int s) { return s == slot_ ? pos_off_ : park_[s].pos_off; }
    DevBuf & st_pconv(int s) { return s == slot_ ? pconv_ : park_[s].pconv; }
    int & st_pcp(int s) { return s == slot_ ? pcp_ : park_[s].pcp; }
    std::vector<DevBuf> & st_ik(int s) { return s == slot_ ? ik_ : park_[s].ik; }
    std::vector<DevBuf> & st_ip(int s) { return s == slot_ ? ip_ : park_[s].ip; }
    std::vector<DevBuf> & st_kmap(int s) { return s == slot_ ? kmap_ : park_[s].kmap; }
    int & st_hc(int s) { return s == slot_ ? hc_ : park_[s].hc; }
    DevBuf & st_pool_pos(int s) { return s == slot_ ? q4_pool_pos_ : park_[s].pool_pos; }
    int mv_cols_ = NMAX;                   // matvec (not GEMM) up to this many columns (decode_batch: BMAX)
    void mv(const std::string & name, const float * x, int64_t K, float * out, int nt = 1);   // quantise x (if needed) + matvec
    // several matrices on the same x; a prefill chunk runs them as one GEMM (G9_GEMM_NOFUSE=1: separately)
    void mvm(std::initializer_list<std::pair<std::string, float *>> mo, const float * x, int64_t K, int nt);
    void mvq(const DevMat & W, float * out);
    int mv_split(const std::string & name, const float * x, int64_t K, float * out);   // split-K partials; returns their count
    // mv_q8 of nt (1..NMAX) columns in launches of at most CMAX (as even as possible: 12 -> 6 + 6, 16 -> 8 + 8); y: nt rows of
    // ys q8_1 blocks, out: os floats apart (ks > 1: split-K partials ps floats apart, as mv_q8)
    void mvq8n(const DevMat & W, const void * y, int64_t ys, float * out, int64_t os, int nt, int ks = 1, int64_t ps = 0);
    void norm_q8(const float * add, const float * w, int nt = 1);                              // x += add; xn = rms(x) * w (+ q8)                                       // matvec on the current q8 buffer

    const DevMat & M(const std::string & n) const;     // trunk weights, else the drafter file's
    const float * Vv(const std::string & n) const;

    const GGUFFile & f_;
    std::unique_ptr<GGUFFile> mf_;         // drafter file (QwenOptions::mtp_path)
    Weights mw_;
    QwenConfig c_;
    QwenOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    float * clef_dst_ = nullptr;
    int clef_left_ = 0;
    void clef_append(int n);
    hipStream_t st_ = nullptr;
    int n_past_ = 0;
    int pos_off_ = 0;                      // RoPE position - KV row (images)
    const int * img_pos_ = nullptr;        // device, 4 ints a token: per-token M-RoPE positions of the current chunk (prefill_embd)
    DevBuf posb_;                          // img_pos_ storage
    void set_img_pos(const void * host, size_t bytes);   // upload a chunk's positions (every stage's card on a layer split)

    // per layer state
    std::vector<DevBuf> kv_k_, kv_v_;      // f16 / q8_0 / rotor4 [n_ctx][n_head_kv][kv_rb_], attention layers
    std::vector<DevBuf> kv_kf_, kv_vf_;    // G9_KV=rotor4: fp16 sink + recent ring window per attention layer
    std::vector<DevBuf> ssm_, conv_;       // fp32 [v_heads][128][128], [conv_dim][kernel-1], recurrent layers
    // scratch
    DevBuf xres_[2];                       // residual stream, ping-pong (the fused add+norm writes the other one)
    int cur_ = 0;
    DevBuf xn_, q8_, t_, qkv_, z_, beta_, alpha_, co_, g_, b_, go_, gn_, qg_, kk_, vv_, q_, gate_, ao_, fg_, fu_, fh_, logits_, scores_;
    std::vector<float> hrow_;
    // decode_batch_begin / _end: per group its logits rows, pinned top-K (512 values, 512 ids) and input rows, its event
    DevBuf glog_[2], gh_[2];               // gh_: its MTP h rows
    float * gtk_[2] = {nullptr, nullptr}, * gin_[2] = {nullptr, nullptr};
    hipEvent_t gev_[2] = {nullptr, nullptr};
    int gB_[2] = {0, 0}, gK_[2] = {0, 0}, gq_ = -1;   // gq_: the group being queued (its input rows go through gin_)
    const float * up_rows(const float * rows, int n);   // rows for an upload: gin_[gq_] (pinned) while a group is queued
    void topk_enqueue(const float * src, int64_t stride, int nrows, int K, float * host, int nv = 0);
    // the MTP head's input rows (host) into mtpe_: more than NMAX (a prefill chunk's pairs) through two pinned buffers,
    // each reused once its last upload is done. A pageable copy of MBs holds the host until the stream gets there, and on
    // a layer split the far card would wait for its next chunk meanwhile.
    void mtp_upload(const float * rows, int n);
    float * mpin_[2] = {nullptr, nullptr};
    hipEvent_t mpev_[2] = {nullptr, nullptr};
    int mpi_ = 0;
    DevBuf q8b_;                           // a second q8_1 buffer (fused kernels write it while q8_ is still read)
    DevBuf tkv_, tki_;                     // top-K: per-block candidates (topk_to_host)
    float * tk_mapped_ = nullptr;          // device alias of tk_host_ for small synchronous results
    float * tk_host_ = nullptr;            // pinned: K values then K ids
    float * ga_host_ = nullptr;            // gather_rows (pinned, made at its first call): GATHER ids, then NMAX rows of values
    DevBuf attn_part_;                     // split-K attention partials (k_attn_split)
    bool attn_old_ = false;                // G9_ATTN_OLD=1: the one-block-a-head kernel
    bool kvq8_ = false;                    // q8_0 KV rows (QwenOptions::kv_q8)
    bool kv_rotor_ = false;                // G9_KV=rotor4: rotated 4-bit KV rows + fp16 window (kv_rotor.h)
    KvRotorParams kvr_p_{};
    int kvr_seed(int il) const { return il + (comm_ ? ts_rank_ * c_.n_head_kv : 0); }
    KvRotorCache kvr_cache(int il, int s = -1) const;
    int64_t kv_rb_ = 0;                    // bytes a (position, kv head) KV row
    DevBuf gpf_;   // GDN prefill scratch
    DevBuf hbuf_, gsv_, qkvs_, cl_, mtpe_, cat_, mtph_, mtplog_, hpend_, hcat_;   // forward_n / commit / MTP
    int mtp_nlog_ = 0;
    size_t gsv_per_ = 0, qkvs_per_ = 0;
    int64_t qst_ = 0;                      // floats between forward_n's saved qkv rows (k_gdn_commit); 0: conv_dim
    int n_recr_ = 0, last_n_ = 0;
    bool mtp_on_ = false;
    bool fuse_ = true;                     // fused small-op kernels (G9_NO_FUSE=1: the separate kernels, for A/B)
    const float * q8_src_ = nullptr;       // what q8_ currently holds (to reuse a quantisation)
    int pm_ = 0;                           // prefill chunk (0: no GEMM prefill)
    int pf_min_ = 26;                      // prefill() below this many tokens: forward_n chunks (G9_PF_MIN)
    std::unique_ptr<Gemm> gemm_;
    // qwen35moe scratch: router logits [NB][n_expert]; ids [NB][K], weights [NB][K], shared gate [NB] (msel_); expert rows
    // (decode / forward_n: the (token, slot) pairs z = t K + k; a prefill chunk: rows grouped by expert, padded to 8):
    // q8_1 input (myq_), gate / up out, h (q8_1), down out; the shared expert's out; the row tables (prefill)
    DevBuf mlog_, msel_, myq_, mg_, mu_, mhq_, mdn_, msh_, mrow_;
    std::vector<int> mids_h_, mrow_h_;
    int mrows_max_ = 0, mnb_ = 0;
    bool moe_check_ = false;               // G9_MOE_CHECK=1 (debug): grouped expert matvecs vs one mv_q8 an expert, first decode step
    std::set<int> moe_checked_;            // the layers G9_MOE_CHECK has checked
    struct SlotState {                     // a parked slot's sequence state (the current slot's lives in the members)
        std::vector<DevBuf> kv_k, kv_v, kv_kf, kv_vf, ssm, conv;
        DevBuf hpend, cl;
        std::vector<DevBuf> stage_cl, stage_pool;   // layer split: the other stages' commit tables; every stage's pool_pos
        int n_past = 0, pos_off = 0;
        // qwen4: the PLE conv history (+ its half) and token history, the QSA indexer cache, the image pool positions
        DevBuf pconv, pool_pos;
        int pcp = 0;
        std::vector<int32_t> ptok;
        std::vector<DevBuf> ik, ip;
        // qwen4 host KV: the pinned host rows and their device views, the VRAM block cache tables, rows already on the host
        std::vector<uint8_t *> hk, hv, hik, hkd, hvd;
        std::vector<DevBuf> kmap, krev, kstamp;
        int hc = 0;
        std::unique_ptr<DflState> dst;
        SlotState(); SlotState(SlotState &&) noexcept; ~SlotState();   // DflState is complete in qwen35.hip only
    };
    std::vector<SlotState> park_;          // n_slots entries; park_[slot_] is empty while slot_ is current
    int slot_ = 0;
    void swap_state(SlotState & S);        // the current sequence's state <-> S
    size_t scratch_b_ = 0;
    std::vector<std::pair<int, hipStream_t>> cu_st_;   // set_cus: a stream a CU count
    int cus_ = 0;
    int build_commit_table(const std::vector<DevBuf> & ssm, const std::vector<DevBuf> & conv, DevBuf & cl, int lo = 0, int hi = 1 << 30);
    int nr_home_ = 0;                      // recurrent layers in cl_ (all of them on one card)

    // ---- layer split over N = 2 .. G9_MAX_CARDS stages. One object drives all of them: stage s runs layers [cuts_[s - 1], cuts_[s]) (from
    // 0, to n_layer) on its card; the last stage, home, also has the head and the MTP block. Every scratch buffer in reg_ has a copy a
    // stage: the members are the active stage's set (with the stream and the GEMM), Stage holds the others', go_to() exchanges them.
    // Weights and per-layer state live on the card that runs the layer. Home is active between calls, so stream() and every device
    // pointer the callers read are home's. The residual crosses through pinned host memory (no peer copies).
    // Two stages may be on one card (G9_ALLOW_DUP_DEVS=1, testing): each still has its own stream and buffers.
    struct Stage {
        int dev = -1, lo = 0, hi = 0;      // its card and layers
        Weights w;                         // its layers' weights (home's are w_); this and the next five: empty while it is active
        hipStream_t st = nullptr;
        std::unique_ptr<Gemm> gemm;
        std::vector<DevBuf> reg;           // its copies of reg_
        DevBuf pool_pos;                   // .. of q4_pool_pos_
        Mv9Buf m9;
        int nr = 0;                        // recurrent layers in its commit table (stage_cl_)
        float * xfer = nullptr;            // pinned: the residual rows on their way to the next stage
        hipEvent_t ev_out = nullptr, ev_in = nullptr;   // they are in xfer (this card's event) / read from it (the next card's)
    };
    std::vector<std::unique_ptr<Stage>> stages_;   // empty: no layer split
    std::vector<int> cuts_;
    int stage_ = 0, home_ = 0;             // the active stage; the last one
    // != 0: a layer split, and the layer where the residual leaves the active stage: `split_ && il == split_` in a pass over the layers is
    // a hop. On home, which no hop leaves, the last cut: il < split_ is another stage's layer
    int split_ = 0, dev_home_ = -1;
    bool far_ = false;                     // the active stage is not home
    Weights wf_;                           // the active stage's weights when it is not home, else empty
    std::vector<DevBuf *> reg_;
    std::vector<DevBuf> stage_cl_;         // the current slot's commit tables of the stages before home (home's: cl_)
    int stage_of(int il) const { int s = 0; while (s < home_ && il >= cuts_[s]) ++s; return s; }
    int owner(int il) const { return split_ ? stages_[stage_of(il)]->dev : dev_home_; }
    hipStream_t stage_st(int s) const { return s == stage_ ? st_ : stages_[s]->st; }
    void go_to(int s);
    void go_far() { if (split_) go_to(0); }        // the first layers' stage (the PLE layer's too)
    void go_home() { if (split_) go_to(home_); }
    void swap_side() { go_to(far_ ? home_ : 0); }  // between the first stage and home (qwen4_qsa.inc, qwen4_vision.inc: `side`)
    template <class F> void each_stage(F f) {      // f() with every stage active in turn, the active one first; it is active again after
        const int at = stage_;
        f();
        for (int s = 0; s < (int) stages_.size(); ++s) if (s != at) { go_to(s); f(); }
        if (split_) go_to(at);
    }
    hipStream_t far_st() const { return stage_st(0); }
    hipStream_t lst(int il) const { return split_ ? stage_st(stage_of(il)) : st_; }   // layer il's card's stream
    void sync_both() { G9_CK(hipStreamSynchronize(st_)); for (auto & s : stages_) if (s->st) G9_CK(hipStreamSynchronize(s->st)); }   // every stage's
    void hop(DevBuf & b, size_t bytes);    // b's first bytes to the next stage's b, which becomes the active one
    void hop_x(const float * pend, int nt); // qwen35: add the pending FFN output, hop xres_
    void mid_pool_positions(int nt);       // qwen4 images, in a stage between the first and home: this pass's rows in its q4_pool_pos_
    void mid_kvh_reset();                  // host KV: kvh_reset() for the scratch of those stages
    void zero_state(std::vector<DevBuf> & v);   // per-layer buffers on their cards (stream-ordered on one card)

    // ---- qwen4exp (QwenConfig::qwen4): qwen4.inc (kernels), qwen4_host.inc (these). DRAFT: one slot, dense QSA (phase 1)
    const float * q4_decode(int token, const float * embd, const int * pos4);
    // decode_batch for qwen4: the trunk on B columns (hc mixers, MoE, matvecs batched); per column on its slot's state:
    // the PLE conv / history, the GDN head, the attention (dense or QSA) and the indexer cache (q4_gdn_b, q4_attn_b)
    const float * q4_decode_batch(const int * slots, const int32_t * toks, int B);
    void q4_gdn_b(int il, const int * slots, int B);
    int vc_ = 1;                           // decode_batch's columns a slot (verify_batch: C, the slot repeated)
    int vc_last_ = 0;
    int vseg_n_ = 0;                       // > 0: verify_batch pass with variable per-slot column counts
    int vseg_slot_[BMAX] = {};
    int vseg_col_[BMAX] = {};
    int vseg_len_[BMAX] = {};
    int vcol_off_[NMAX] = {};              // offset of column b within its slot (0 .. vseg_len_[g] - 1)
    std::vector<int32_t> vtoks_;
    std::map<std::pair<int, int>, DevBuf> vcl_;   // (slot, first column): its k_gdn_commit table
    void q4_attn_b(int il, const int * slots, int B);
    bool q4_attn_dense_b(int il, const int * slots, int B);
    void q4_attn_col(int il, int col);                           // column col's attention on the current slot (decode()'s launches)
    std::vector<int64_t> ple_bat_;                               // decode_batch: per column its n-gram window (ngram - 1 history + the token)
    int ple_B_ = 0;                                              // > 0: ple_gather reads ple_bat_ (B columns), else ple_all_
    void q4_forward_n(const int32_t * toks, int n);
    const float * q4_prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits);
    const float * q4_mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd);
    void q4_embed(const float * rows, int nt);                   // host embedding rows -> hres_ (hc copies)
    void q4_body(int nt, const int pos4[4], int pbase, int mode, bool lm = false); // the trunk on hres_ (mode 0 decode, 1 forward_n, 2 prefill; lm: the logits too):
                                                                 // h -> hbuf_, the final mixer's output -> xn_
    bool hcp_on(int nt);                                         // qwen4_hcpf.inc: a prefill chunk's mixers split by tokens over the two cards
    void q4_body_pf(int nt, const int pos4[4], int pbase);       // q4_body's mode 2 with them
    // mixer p ("blk.N.hc_attn_", "output_hc_", ..) on R -> xn_ (+ q8_), hinj_; bo (not null): first R += bo x 2 sigmoid(hinj_)
    // (the previous block's combine, fused into the mixer's norm on the decode path)
    void hc_pre(const std::string & p, float * R, int nt, bool inject, const float * bo = nullptr);
    float * q4_stage(int which, int n);   // pinned host rows (which 0: embedding, 1: PLE) for n <= pin_cap_ tokens, else null
    float * pin_ = nullptr;               // 2 pin_cap_ E floats; the last upload from it is pin_ev_ (waited before a refill)
    hipEvent_t pin_ev_ = nullptr;
    int pin_cap_ = 0;
    void hc_post(int nt);                                        // hres_ += t_ x 2 sigmoid(hinj_)
    float * q4_inj();                                            // the hinj_ half with the latest inject
    int hcc_ = 1;                                                // hc mixer columns a block (decode_batch sets it; G9_HC_C)
    int hinj_p_ = 0;                                             // hinj_ ping-pong (fused mixer: reads one half, writes the other)
    bool q4_moe(int il, int nt);                                 // the fused decode MoE (qwen4_host.inc); false: not applicable
    float * q4_qkvz(int il);                                     // GDN decode qkv + z in one matvec; returns z (null: not applicable)
    const DevMat * q4_qkvz_mat(int il);                          // its checks + tune entry: the merged qkv+z matrix, or null
    void ple_prep(const int32_t * toks, int n);                  // host: the n-gram windows (ple_all_); ple_apply gathers
    void ple_gather();                                           // host: hash + gather of ple_all_ -> pemb_ (overlaps layer 0)
    struct PleAhead { std::thread t; std::atomic<int> at{0}; std::atomic<bool> stop{false}; std::vector<int64_t> all; ~PleAhead() { stop = true; if (t.joinable()) t.join(); } };
    bool ple_ahead(const int32_t * toks, int n, PleAhead & a);   // prefill: a host thread asks for the pages of the whole prompt's rows; false: off
    const PleAhead * pla_ = nullptr;                             // the running prefill call's (calls nest: a prompt read between two chunks of another)
    int pla_need_ = 0;                                           // the pending chunk's end in it: ple_gather waits for that
    std::vector<int64_t> ple_all_;                               // ngram - 1 history tokens + the ple_n_ pending ones
    int ple_n_ = 0;
    void ple_apply(int nt, const int * slots = nullptr);         // pemb_ -> hres_ (gate, dilated causal conv); slots: decode_batch columns
    void ple_in(int nt);                                         // its first part: the rows gathered, uploaded and multiplied
    void ple_commit(const int32_t * toks, int a, int col = 0);   // conv history + token history after a committed tokens (pn_ from column col)
    const float * q4_prefill_image(const float * embd, int nx, int ny, bool mtp_pairs);
    void q4_record_pool_positions(int pbase, int nt);
    DevBuf q4_pool_pos_;   // position of each QSA pool’s first KV row; allocated on first image
    void qsa_index(int il, int nt, int pbase, bool defer);       // indexer cache: raw + pooled keys (phase 2 groundwork)
    std::unique_ptr<GGUFFile> pf_;                               // the file holding per_layer_token_embd (null: the model file)
    const TensorInfo * pemb_t_ = nullptr;
    DevBuf hres_, hxn_, hli_, hlo2_, hgate_, hinj_;              // hc residual [NB][hc E]; mixer: norms, down_inject out, silu(lo), gate, inject
    DevBuf pemb_, pkey_, pval_, pg_, pn_, pconv_;                // PLE: n-gram rows, key, value, gated value, conv input; conv history (2 halves)
    int pcp_ = 0;                                                // the current pconv_ half
    std::vector<int32_t> ptok_;                                  // the last ngram - 1 committed tokens, oldest first (-1: none)
    std::vector<int32_t> fwd_toks_;                              // the last forward_n's tokens (commit feeds the PLE history)
    std::vector<float> prow_;                                    // host n-gram rows
    std::vector<DevBuf> ik_, ip_;                                // per attention layer: raw [n_ctx][DI], pooled [n_ctx / P][DI] indexer keys (f16)
    DevBuf kidx_;
    bool idx_on_ = false;                                        // G9_QSA_IDX=1: fill the indexer cache (unused until phase 2)
    bool qsa_dense_ = false;                                     // G9_QSA_DENSE=1: dense past the exact range (not upstream's math)
    // QSA selection past the dense-exact range and the host-RAM KV cache (qwen4_qsa.inc)
    bool q4_attn(int il, const int pos4[4], int nt, int pbase, bool r8);  // false for a fully dense pass
    void qsa_init(const QwenOptions & o, size_t NB);
    void qsa_free();
    void qsa_attn_q(int il, int qt0, int a, int n, bool r8 = false, int pbase = 0, bool use_recent = false);
    void qsa_bench_depth(int n);
    bool kvh_get(int il, int a, int n);
    void kvh_reset();
    size_t kvh_alloc(int n_ctx);           // host rows + cache tables of one slot into hk_ .. kstamp_; returns host bytes
    void kvh_swap(SlotState & S);
    void kvh_flush();
    void kvh_rewind(int n);
    static bool qsa_kv_host_env();
    static bool qsa_ip_q8_env();
    static int qsa_half(const QwenOptions & o);
    static int qsa_slots();
    static int qsa_group();
    int qsa_read_group() const;
public:
    static size_t qsa_kv_rows(const QwenConfig & c, const QwenOptions & o);   // rows of an attention layer's K / V buffers
    bool kv_host() const { return kvh_; }
    bool kv_rotor() const { return kv_rotor_; }
    bool qsa_ip_q8() const { return qsa_ip_q8_; }
private:
    bool qsa_on_ = false;                                        // selection past the dense-exact range (n_ctx > top_k + P - 1; G9_QSA=0: off)
    bool kvh_ = false;                                           // host KV (G9_KV_HOST=1, QwenOptions::kv_host)
    bool qsa_ip_q8_ = false;                                     // G9_QSA_IP_Q8=1: symmetric int8 pooled indexer keys (136 B/block)
    int qsa_kb_ = 0, qsa_H_ = 0, qsa_W_ = 0, qsa_S_ = 0;         // blocks picked; host KV ring half / ring rows (n_ctx without host KV) / cache slots
    int64_t qsa_ldsc_ = 0;
    int qsa_ldsel_ = 0;
    DevBuf qir_, qiq_, qsc_, qsel_, qpart_;                      // indexer q (raw, normed + rotated), scores, lists, attention partials
    std::vector<uint8_t *> hk_, hv_, hik_, hkd_, hvd_;           // host KV: pinned K / V / raw indexer rows (n_ctx), device views
    std::vector<DevBuf> kmap_, krev_, kstamp_;                   // host KV per layer: block -> slot, slot -> block, slot's last step
    DevBuf kneed_, kst_, kmiss_;
    int * kflag_ = nullptr;                                      // pinned copy of kst_
    int kstep_ = 0, hc_ = 0;                                     // host KV: step counter; rows [0, hc_) are in host RAM
    // gfx900 (mv_gfx900.hip; empty on other targets)
    Mv9Buf m9_;                                                  // scratch (layer split: the active stage's)
    ExpCache exp_cache_;                                         // optional HBM2 + GTT MoE expert cache (G9_EXP_CACHE_*)
    void exp_cache_step(int n_tokens);
    struct ExpPeers { std::vector<ExpCache *> ec; std::vector<hipStream_t> st; };
    ExpPeers exp_peers() const;                                  // row split: ranks 1 .. n - 1's caches and streams
    bool exp_elastic_ok() const;                                 // the experts may move now, and this is the rank that says so
    size_t exp_elastic_keep() const;                             // HBM2 to keep free now
    void exp_elastic_fit(size_t keep, bool grow);                // under `keep` free: shrink; grow: else reclaim what was shed
    size_t exp_shed_ = 0;                                        // bytes a card that shrinks took and no reclaim brought back
    int exp_tick_ = 0;                                           // decoded tokens since the last look at the free memory
    bool exp_pf_ = false;                                        // a GEMM prefill ran: its buffers exist
    bool exp_said_ = false;
    bool lm9_ = false;                                           // the lm head's rows are in lm9_pack's layout (row split)
    int m9_att_ = 0;                                             // the attention layer's matvecs already done: 1 q k v and the indexer's k, 2 its q
    void lm9_load(const Qwen35 * share);
    void attn_mv9(int il, int nt, int pbase);                    // an attention layer's matvecs on xn_ in one launch
    bool ple_mv9(const DevMat & key, const DevMat & val, int nt);   // ple_key and ple_value on pemb_ in one launch; false: not here
};

} // namespace g9
