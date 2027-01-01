// Inkling 2 Mini (arch inkling2 / inkling2_loop) forward pass: decode one token, or a chunk of up to n_ubatch tokens
// (prefill) through the same kernels with a token dimension.
// The arithmetic is llama.cpp's (src/models/inkling2.cpp + inkling2-loop.cpp, the KLD reference) and the float64
// spec's (ref/inkling2.py): attention residuals over the depth, short convs with state, relative-bias attention with
// a sink logit, a sigmoid-routed MoE with the SiTU activation, the core layers looped with gated messages.
#pragma once
#include <cstdlib>
#include <memory>
#include <string>
#include "ckpt.h"
#include <vector>
#include "config.h"
#include "dgraph.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

class Gemm;

bool inkling_is_mat(const TensorInfo & t);   // the tensors Inkling uploads as matrices (Weights::load is_mat)

struct InkOptions {
    int n_ctx = 4096;
    int n_ubatch = 1024;   // the most tokens forward() takes at once (G9_INK_UB in the tools)
    bool all_logits = false;   // forward(all) of more than one token (g9-kld): a logits row a chunk token; otherwise one row
    bool kv_q8 = false;   // q8_0 KV cache (also G9_INK_KV=q8_0); default f16
    // independent sequences (1 .. 8), each with its own conv states and KV cache of n_ctx rows (use_slot); decode_batch
    // decodes up to 8 of them in one step
    int n_slots = 1;
    int n_verify = 0;     // most tokens of one verify_seq (0: off, at most 8)
};

// G9_INK_KV=q8_0: the q8_0 KV cache without --kv (g9-kld, scripts); read by the constructor and fit_ink
inline bool ink_kv_q8_env() { const char * e = getenv("G9_INK_KV"); return e && std::string(e) == "q8_0"; }

class Inkling {
public:
    Inkling(const GGUFFile & f, const InklingConfig & c, const InkOptions & o);
    ~Inkling();

    const InklingConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab_unpadded; }   // logits past this (padding) are never returned
    int n_ctx() const { return o_.n_ctx; }
    int n_ubatch() const { return T_; }
    int n_past() const { return n_past_; }
    void reset();                                          // empty sequence: conv state zero, KV length 0
    std::vector<StateRegion> state_regions();              // what a rewind needs (CheckpointStore): conv states, SWA rings
    void set_n_past(int n) { n_past_ = n; }                // after a restore: full-attention rows past n are overwritten
    const float * decode(int token) { return forward(&token, 1, false); }
    // slots (InkOptions::n_slots): every single-sequence call (forward, decode, reset, set_n_past, state_regions, the
    // greedy chain) works on the current slot. Switching is O(1): each slot's state has its own buffers (fixed addresses,
    // so a CheckpointStore a slot). The greedy chain (decode_next) continues the current slot's last forward only.
    int n_slots() const { return S_; }
    int slot() const { return slot_; }
    void use_slot(int s);
    int n_past_of(int s) const { return s == slot_ ? n_past_ : npast_[s]; }
    // one decode step of B (1 .. 8) distinct slots, column b token toks[b] at its slot's next position: device logits,
    // softcapped, [B][n_vocab_padded] (logits_to_host(out, b) reads row b). Each slot's n_past grows by one. B 1: the
    // single-sequence decode of that slot (bit-identical). B > 1: one graph a B (dgraph.h), positions and slots from
    // the step struct; the MoE runs the decode kernels a column (per-column arithmetic of decode), the dense matvecs and
    // norms their multi-token kernels (sums in another order: G9 KL check, g9-inkbatch-test).
    const float * decode_batch(const int * slots, const int * toks, int B);
    // T (2 .. n_verify) tokens of the current sequence in one step, through decode_batch's kernels: a logits row a token
    // (topk_rows / logits_to_host(out, t) read them). verify_keep(n): the sequence keeps the first n (1 .. T) of them; the
    // conv states go back to those n inputs (kept before the step, with each conv's rows), the cache rows past them are
    // written again by the next tokens.
    const float * verify_seq(const int * toks, int T);
    void verify_keep(int n);
    // the K (1 .. 64) largest logits of each row 0 .. B - 1 of the last decode_batch, one sync: ids / vals [B][K]
    void topk_rows(int B, int K, int32_t * ids, float * vals);
    // nt <= n_ubatch tokens at n_past ..: device logits, softcapped, of the last token, or (all) of each token
    // ([nt] rows of n_vocab_padded floats)
    const float * forward(const int * toks, int nt, bool all);
    // a prefill chunk with image rows: rows[t] non-null is token t's raw projected image row (n_embd floats, host),
    // which enters the stream after token_embd_norm (the reference normalizes token embeddings only); toks[t] is
    // ignored there. Never the captured one-token graph. Last token's logits, as forward(toks, nt, false).
    const float * forward_rows(const int * toks, const float * const * rows, int nt);
    // greedy chain (G9_INK_CHAIN, default on; needs the q8_0 embedding, kept on the device): every forward of one
    // logits row also takes its argmax on the device (the lowest index among equal maxima, as llama.cpp's greedy
    // sampler). decode_next() decodes that token without the host: the next decode can be queued before the host has
    // read the token, so the host's work and the graph launch overlap the GPU. argmax_async(slot) queues the token's
    // copy to a pinned slot (0 .. 3) after the last forward; argmax_wait(slot) waits for it.
    bool chain_ok() const { return chain_; }
    void decode_next();
    // the K (1 .. 64) largest logits of the last forward's last row, sorted, ties to the lower id (Qwen35's k_topk)
    void topk_to_host(int K, int32_t * ids, float * vals);
    void argmax_async(int slot);
    int argmax_wait(int slot);
    int n_vocab_padded() const { return c_.n_vocab; }
    void logits_to_host(float * out) const;                // the last forward's last token: n_vocab() floats, synchronous
    void logits_to_host(float * out, int t) const;         // token t of the last forward(all): n_vocab() floats
    hipStream_t stream() const { return st_; }

private:
    struct Visit {            // a layer evaluation: its block's weights, its own state
        int block = 0;
        bool swa = false;
        int kv_rows = 0;      // ring of n_swa + n_ubatch rows (swa) or n_ctx rows
        DevBuf k, v;          // f16 [n_head_kv][kv_rows][head_dim] (head-major); q8_0: int8 in that order, then f16
                              // scales [n_head_kv][kv_rows][head_dim / 32] (kv_put_q8 in inkling.hip)
        DevBuf conv;          // fp32 [3 taps][k | v | attn out | ffn out channels]
        size_t kvb = 0;       // bytes of one slot's K (or V); slot s at s kvb (conv: s convn_ floats)
    };
    int S_ = 1, slot_ = 0;     // slots, the current one
    std::vector<int> npast_;  // each slot's n_past (npast_[slot_] stale while slot_ is current: n_past_)
    size_t convn_ = 0;        // floats of one slot's conv state (every visit the same)
    bool seq_ = false;        // verify_seq running: bat_ with the columns one sequence (convs in order, one slot)
    int C_ = 1, vt_ = 0;      // columns a step can have (max(n_slots, n_verify)); tokens of the last verify_seq
    DevBuf cbak_;             // verify_seq: every visit's conv state before the step
    DevBuf chist_;            // verify_seq: each conv's input rows of the step
    struct SeqConv { size_t off; float * st; int C; };
    std::vector<SeqConv> sconv_;
    size_t chist_n_ = 0;
    void seq_note(const float * x, float * st, int C);   // keeps x ([T][C]) for verify_keep
    bool bat_ = false;        // decode_batch running: kernels take their slot and position from step_ (column t)
    void layer(int vi, const float * const * msgs);
    const float * const * img_rows_ = nullptr;   // forward_rows: this chunk's image rows (null: text only)
    void flush();                                           // launch a pending post conv (pend_)
    void launch_decode();                                   // the decode graph for n_past_ (its input staged)
    void run(const float * in, int nt, bool all);           // the forward pass on the embedded rows in (device), n_past_ unchanged        // curp_ <- visit vi on curp_ (msgs: 4 messages or null)
    float * pool_new();                                    // fresh [T][n_embd] rows for this chunk (stream / block states)
    void attn_res(const std::vector<const float *> & states, const float * q, int nq, float * out);   // out [nq][T][n]
    void control(int nc, const float * const * x, const float * const * msg, const std::string * pre, float * const * out);   // nc <= 4 at once
    void mvx(const DevMat & W, const float * x, float * out);                 // quantizes x ([T][K])
    void mvq(const DevMat & W, const float * x, const void * xq, float * out);   // x's q8_1 given (K = n_embd)
    // prefill (8+ tokens): out = W . xq through the MMQ kernel (one matrix, items of up to mv_mmq_cols(W) token rows,
    // the row count padded to 8: rows nt_ .. of out are scratch). False (nothing run): not a MMQ type, or off
    // (G9_INK_DMMQ=0). Rounding differs from the matvec (sequential K): prefill KLD gate.
    bool mmq_dense(const DevMat & W, const void * xq, float * out);
    DevBuf dit_;                  // mmq_dense items for every chunk size 1 .. T_ (dit_sl_ slots each), built for dit_nc_ rows an item
    std::vector<int> dit_h_;
    int dit_nc_ = 0, dit_sl_ = 0;
    // prefill chunks of G9_INK_GEMM_MIN (32) tokens or more: the attention projections (q, gate, k, v, output) as fp16 GEMMs
    // (Gemm: the weights dequantised a chunk, the next matmul's while one runs) instead of mmq_dense / mv_q8. G9_INK_GEMM_PF
    // (default 1 on gfx900, else 0). Other rounding (fp16 activations and sums): prefill KLD gate. Not the logits: output.weight
    // in fp16 is 0.9 GB. Made at the first such chunk, if the card has the room (gemm_need); else the paths above, with a note.
    std::unique_ptr<Gemm> gemm_;
    bool gemm_tried_ = false, gpf_ = false;   // gpf_: this chunk runs its projections on gemm_
    size_t gemm_need() const;                 // device bytes of gemm_'s two weight slots and its fp16 activations / outputs
    bool gemm_chunk(int nt);                  // gpf_ for a chunk of nt tokens
    void rms_q8(int nr, const float * const * x, const float * const * w, float * y, void * yq);   // nr <= 3 [T][n_embd] inputs
    void mvd(const float * W, int K, int N, const float * x, float * out);   // fp32 dense [N][K], T tokens
    void conv(const float * x, const float * w, float * st, int C, const float * dyn, int heads, float * out, const float * res);   // out = res + conv
    void moe(int blk, const float * x, const void * xq, float * out);
    const DevMat & M(const std::string & n) const { return w_.mat(n); }
    const float * V(const std::string & n) const { return w_.vec(n); }
    const float * Vf(const std::string & n) const { return w_.find_vec(n); }

    const GGUFFile & f_;
    InklingConfig c_;
    InkOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    hipStream_t st_ = nullptr;
    int n_past_ = 0;
    int T_ = 1;     // capacity (n_ubatch)
    int nt_ = 1;    // tokens in the current forward
    bool all_ = false;
    std::vector<Visit> vis_;
    // scratch (device), each sized for T_ tokens
    DevBuf rvb_;   // prefill: the clipped r of each (token, head) for k_rtbl
    DevBuf inp_, in3_, xn3_, q_, rr_, gate_, sink_, dk_, dv_, kc_, vc_, tbl_, att_, ao_, xm_;
    DevBuf logit_, route_, sel_, gu_, hh_, dn_, moe_, cg_, ctl_, msg_, pool_, q8_, ares_, q8h_, q8n_, ctl3_;
    DevBuf taus_;                    // tau of every position (full layers), host-computed once
    // decode attention split over the keys (flash decoding): G9_ATT_SPLIT blocks a head (default 8) once a layer has
    // more than G9_ATT_SMIN keys (default 2048), the last block to finish merges; fewer keys: one block a head, the
    // unsplit path (bit-identical). G9_ATT_SPLIT=1: off (A/B).
    DevBuf apart_, acnt_;
    DevBuf tkv_, tki_;         // topk_to_host candidates
    float * tkh_ = nullptr;    // pinned: values at 0, ids at 64
    int att_sp_ = getenv("G9_ATT_SPLIT") ? atoi(getenv("G9_ATT_SPLIT")) : 8;
    int att_smin_ = getenv("G9_ATT_SMIN") ? atoi(getenv("G9_ATT_SMIN")) : 2048;
    bool asplit_ = false;
    bool dsl_ = false;   // this decode step runs k_attn_dec   // this decode step splits (chosen on the host from n_past_: short contexts run the unsplit kernel)
    // KV cache: 0 f16; q8_0 (InkOptions::kv_q8 / G9_INK_KV=q8_0): 1 (q.k in f32 on the int8 K, the default), or 2 with
    // G9_INK_KV_DOT=int8 (q quantized too, sdot4). k_attn's KQ.
    int kvq_ = 0;
    DevBuf yg_, rows_;               // prefill MoE: inputs gathered by expert; row -> token, row -> expert, slot -> row
    std::vector<int> hids_, hrow_tok_;
    int pool_n_ = 0, pool_rows_ = 0, rows_max_ = 0;
    const float * curp_ = nullptr;   // the stream (pool rows)
    std::vector<const float *> blocks_;   // this chunk's block states (pool rows), for the depth mixing
    std::vector<float> hrow_;
    // decode as one graph: the embedded row and the position (int bits after it) go to stg_ before each replay;
    // k_kv / k_qr / k_attn read the position from dpos_ while it is set (capture), else take n_past_ as an argument
    DevBuf stg_;
    const int * dpos_ = nullptr;
    // decode's k_ctl_out as k_ctl_out16 (bit-identical); G9_INK_SMALL=0: k_ctl_out (A/B)
    bool small_ = !getenv("G9_INK_SMALL") || atoi(getenv("G9_INK_SMALL")) != 0;
    // decode launches merged: q + gate and k + v pairs (mv_q8_pair), k_kv + k_qr (k_kvqr), the attn_output q8_1 written
    // by k_attn. G9_INK_FUSE=0: separate launches (A/B). All bit-identical.
    bool fuse_ = !getenv("G9_INK_FUSE") || atoi(getenv("G9_INK_FUSE")) != 0;
    // decode post convs (attn / ffn, C = n_embd) left pending and computed inside the next depth mix's dot kernel (the
    // blocks of its last state, which is the conv output); anything else flushes it first. G9_INK_CONVF=0: off (A/B).
    // decode: the expert sum (k_moe_sum) left pending too; the next conv whose input it is takes it (computed in the
    // same depth-mix blocks, k_moe_sum's arithmetic, before the conv); anything else launches it. G9_INK_MOESF=0: off.
    struct PendMoe { const float * dn = nullptr; const int * ids = nullptr; const float * w = nullptr; const float * sc = nullptr; int K = 0; float * out = nullptr; };
    struct PendConv { const float * x = nullptr; const float * w = nullptr; float * st = nullptr; const float * res = nullptr; float * out = nullptr; float scale = 0.0f; PendMoe m; };
    PendConv pend_;
    PendMoe pmoe_;
    bool moesf_ = !getenv("G9_INK_MOESF") || atoi(getenv("G9_INK_MOESF")) != 0;
    void moe_sum(const PendMoe & m);
    bool convf_ = !getenv("G9_INK_CONVF") || atoi(getenv("G9_INK_CONVF")) != 0;
    // [0]: unsplit attention, [1]: split (decode past G9_ATT_SMIN keys), each captured when first needed
    static constexpr int NGRAPH = 3;   // 0 / 1: k_attn unsplit / split; 2: k_attn_dec
    // greedy chain: emb_dev_ the q8_0 embedding, step_ slot 0 {token, position} the next decode embeds (written by the last
    // forward's argmax, or from the host), amp_ the argmax partials and their counter, hst_ pinned token slots
    bool chain_ = false;
    DevBuf emb_dev_, amp_;
    DStepBuf step_;   // the decode step's per-token values (slot 0: {token, position}, written by the host or the argmax)
    int * hst_ = nullptr;      // [4] tokens read back, [16][2] staged {token, position} from the host (a ring)
    int hin_ = 0;
    hipEvent_t ev_[4] = {};
    DGraphs dg_;   // the decode step graphs: key (1, attention variant (+ 8: the chain's step, which embeds on the device))
};

} // namespace g9
