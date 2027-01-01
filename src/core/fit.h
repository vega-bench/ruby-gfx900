// VRAM fit check, run before a model is loaded: the exact repacked weight size, the per-token KV cache, per-slot
// state and the prefill buffers, against the free memory on the card. Picks a context that fits (or says why not)
// instead of failing half-way through loading.
#pragma once
#include <algorithm>
#include <functional>
#include <string>
#include <vector>
#include "config.h"
#include "gguf_file.h"

namespace g9 {

enum class KvQuantType;   // kv_rotor.h

struct FitPlan {
    size_t weights = 0;        // repacked weights (and the MTP head when loaded)
    size_t per_token = 0;      // KV cache bytes per context token, one slot
    size_t per_token_all = 0;  // per context token, independent of slots (attention scores)
    size_t per_slot = 0;       // recurrent state per slot (+ VRAM checkpoints in the server)
    size_t fixed = 0;          // prefill and decode buffers at the full prefill chunk, plus the engine spare
    size_t free = 0, total = 0;
    size_t ckpt_vram = 0;      // of per_slot: the server's VRAM checkpoints (G9_CKPT_VRAM=0 moves them to host RAM)
    bool ink = false;          // Inkling: no MTP head, no q8_0 KV, one sequence (the hints change)
    size_t need(int n_ctx, int n_slots) const;
    int max_ctx(int n_slots) const;   // largest context (a multiple of 1024) that fits; 0: not even the weights fit
};

// Recurrent-state checkpoints g9-server keeps in VRAM for each of `n_slots` slots: G9_CKPT_VRAM when set (0 = all in
// pinned host RAM, ~11 ms a restore instead of 0.4 ms), else max(1, 4 / n_slots). The rest spill to host RAM.
int ckpt_vram_per_slot(int n_slots);

// The VRAM checkpoints the fit check counts for a Qwen slot: ckpt_vram_per_slot(n_slots), or 0 under a row, tensor or
// layer split (G9_RSPLIT, G9_TSPLIT, G9_SPLIT), where CheckpointStore keeps every checkpoint in host RAM. Inkling has
// no split (ink_card in g9-server): its engines and fit_ink use ckpt_vram_per_slot itself.
bool ckpt_split_host();
int fit_ckpt_vram(int n_slots);

// ckpt_per_slot: recurrent-state checkpoints a slot keeps in VRAM (g9-server); mtp_path: a separate MTP GGUF (--mtp-file)
FitPlan fit_qwen(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path = "");

// fit_qwen_part's figures without the card (free / total 0): no GPU needed (g9-info --fit)
FitPlan fit_qwen_est(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                     int lo, int hi, bool head);

// rank `rank` (0: the first card, with the head) of the tensor split G9_TSPLIT=a,b[,...] over n_cards, without the card (free /
// total 0): its share of each tensor the loader cuts (tsplit_cut.h), the rest whole, the narrower config's KV, state and buffers.
// Fewer KV heads than cards (n_cards a multiple of them): every card keeps a copy of one
FitPlan fit_qwen_ts_est(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                        int rank, int n_cards = 2);

// one card of a layer split: trunk layers [lo, hi), head: the embeddings, output and MTP block; dev: the card (-1: current)
FitPlan fit_qwen_part(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                      int lo, int hi, bool head, int dev);

// One card of a run and what it must hold (dev -1: the current card)
struct FitCard {
    int dev = -1;
    std::string role;
    FitPlan p;
    std::vector<int> ranks;   // the ranks (layer split: stages) it runs: one, or more where a card is listed twice
};

// The cards of a run: one, or the 2 to 8 of G9_RSPLIT=a,b[,...] (row split), G9_TSPLIT=a,b[,...] (tensor split) or
// G9_SPLIT=d0,d1[,...][:c1[,...]] (layer split: stage s on card ds holds layers [c(s), c(s + 1)), the last card is home: it also
// has the head and the MTP block). A context fits when it fits on every card. G9_ALLOW_DUP_DEVS=1 (testing) lets a card be
// listed more than once: it is one entry of c, with the sum of its ranks' plans.
struct FitCards {
    const char * kind = "one card";   // or "row split", "tensor split", "layer split"
    std::vector<FitCard> c;           // layer split: the first stage's card first, home last; else rank 0 (home), rank 1, ..
    int split_k = 0;                  // layer split: split_cuts[0], layers [0, K) are on the first card; else 0
    bool k_chosen = false;            // the cuts were not given: these fit the most context
    std::vector<int> split_cuts;      // layer split: the stages' first layers from the second stage on; else empty
    std::vector<int> devs;            // the card of each rank or stage, as listed
    int n_layer = 0;                  // layer split: trunk layers
    bool auto_tight = false;          // true when G9_VRAM_TIGHT auto-tight mode activated during planning
    int n_ranks() const { return (int) std::max(devs.size(), c.size()); }
    std::string layers(const FitCard & x) const;   // layer split: "[0, 16)", the layers x holds; else ""
    int tight(int n_slots) const;     // the card with the least room (ties: the first)
    int max_ctx(int n_slots) const;
};
using FitRoom = std::function<void(int dev, FitPlan & p)>;   // sets p.free and p.total of a card
void fit_room_gpu(int dev, FitPlan & p);                     // from the card itself

// The cards g9-server and g9-gen use for this model under the split variables set, sized as fit_qwen_ctx checks them. Throws
// what the engine would refuse. n_dev: the visible cards (0: not checked, no GPU needed unless `room` reads one). Counts
// fit_extra (the DFlash2 drafter) on the home card. Does not write G9_SPLIT.
FitCards fit_qwen_cards(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                        int n_slots, int n_dev, const FitRoom & room);

// fit_ctx over fit_qwen_cards with the cards' own free memory: the card with the least room decides. A layer split without
// cuts writes those it picked back into G9_SPLIT (0,1,2:15,30) for the model constructor.
extern size_t fit_left;    // VRAM the last fit found free beyond what the model will need at its context (SIZE_MAX: no fit was made); embed.hip grows into it
extern size_t fit_extra;   // VRAM fit_qwen_ctx keeps free on one card for what is loaded beside the model (the DFlash2 drafter)
int fit_qwen_ctx(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path,
                 int n_ctx, bool ctx_given, int n_slots, const std::string & model_path);

// Inkling: n_ubatch the prefill chunk (InkOptions), ckpt the checkpoints kept in VRAM (g9-server), kv_q8 the q8_0 KV
// cache (G9_INK_KV=q8_0 counts too)
FitPlan fit_ink(const GGUFFile & f, const InklingConfig & c, int n_ubatch, int ckpt, bool kv_q8 = false);

// Muse Glimmer (glimmer.hip). chunk: the prefill chunk (GlimmerOptions::prefill_chunk), n_taps: DFlash2 feature taps (0: none).
// rank -1: one card; else that rank of the tensor split G9_TSPLIT=a,b[,...] over n_cards (its share of each tensor
// glimmer_ts_slice cuts; an lm head that is not cut is on rank 0 only). No card needed (free / total 0). The plan's per_token (the
// global layers' rows) and per_slot (the sliding-window layers' rings) are one slot's: need() and max_ctx() take the slots.
// kv_type < 0: resolved from G9_GL_KV / G9_KV / f16 (fit_glimmer_kv("")).
KvQuantType fit_glimmer_kv(const std::string & arg);   // --kv (empty: G9_GL_KV, else G9_KV, else f16): f16, q8_0, f16-q8_0 or rotor4
const char * fit_glimmer_kv_name(KvQuantType t);
FitPlan fit_glimmer_est(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int rank, int n_cards = 2, int kv_type = -1);
// the cards of a Glimmer run: one, or the ranks of G9_TSPLIT=a,b[,...] (as fit_qwen_cards)
FitCards fit_glimmer_cards(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int n_dev, const FitRoom & room, int kv_type = -1);
// fit_ctx over fit_glimmer_cards (the card with the least room decides); n_ctx: a slot's
int fit_glimmer_ctx(const GGUFFile & f, const GlimmerConfig & c, int chunk, int n_taps, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path, int kv_type = -1);

// Flint: n_ubatch the prefill chunk, swa_keep the extra ring rows (FlintOptions), ckpt the checkpoints kept in VRAM (g9-server). Sets G9_LAYOUT=v4
// (unless set) as Flint's constructor does, so the sizes are the ones it loads.
FitPlan fit_flint(const GGUFFile & f, const FlintConfig & c, int n_ubatch, int ckpt, int swa_keep);

// NemoChonk (nemochonk.hip). Trunk weights, recurrent state, KV + indexer cache, decode and prefill scratch and the expert
// tables of one card, as its constructor allocates them, plus the 640 MiB it leaves for the prefill GEMM and the runtime.
// n_cards 2, 4 or 8: rank's share of the tensor split (G9_RSPLIT=a,b[,...]). The routed MXFP4 experts count only where G9_EXP_CACHE_PCT or
// G9_EXP_CACHE_GB fixes their HBM2 pool; else they take what is left and the rest are read from pinned host memory (GTT), so
// they never decide whether a context fits: fit_nemo_experts says what is left for them. No card needed (free / total 0).
// FitNemoOpts: the NemoOptions of the run that take memory. The default: f16 KV, no speculative decoding, no MTP block
struct FitNemoOpts {
    KvQuantType kv{};       // the K and V rows; the indexer's keys and the MTP block's own rows are counted as f16
    int spec_max = 0;       // the widest verify_n (NemoOptions::spec_max; -1: as there)
    std::string mtp_path;   // the MTP block's file, empty: none
};
FitPlan fit_nemo_est(const GGUFFile & f, const NemoChonkConfig & c, int n_ubatch, int rank, int n_cards, const FitNemoOpts & o = {});
KvQuantType fit_nemo_kv(const std::string & arg);   // --kv (empty: G9_KV, else f16): f16, q8_0 or rotor4; throws on another name
const char * fit_nemo_kv_name(KvQuantType t);
int fit_nemo_ubatch();                         // the prefill chunk: G9_NEMO_UB, else NemoOptions::n_ubatch
std::vector<int> fit_nemo_devs(int n_dev);     // the cards NemoChonk runs on, a rank each: G9_RSPLIT=a[,b,...], else 0,1 with two visible cards, else 0
// the cards of a NemoChonk run (as fit_qwen_cards; n_dev also picks one or two cards when G9_RSPLIT is not set)
FitCards fit_nemo_cards(const GGUFFile & f, const NemoChonkConfig & c, int n_ubatch, int n_dev, const FitRoom & room, const FitNemoOpts & o = {});
// where the routed experts go with a context of n_ctx. Every rank holds its share of the same experts: the fullest card decides.
struct FitNemoExperts {
    int n_moe = 0, n_expert = 0;               // MoE layers that share the HBM2 pool (the MTP block is one more), experts a layer
    int hbm = 0;                               // of n_expert: in HBM2
    size_t hbm_bytes = 0, gtt_bytes = 0;       // a rank (a card, unless G9_ALLOW_DUP_DEVS puts several on one)
    bool set = false;                          // G9_EXP_CACHE_PCT / G9_EXP_CACHE_GB: hbm_bytes is part of the plan's weights
    double pct() const { return n_expert ? 100.0 * hbm / n_expert : 0.0; }
};
FitNemoExperts fit_nemo_experts(const NemoChonkConfig & c, const FitCards & fc, int n_ctx, const FitNemoOpts & o = {});
// fit_ctx over fit_nemo_cards (the card with the least room decides); says where the experts go
int fit_nemo_ctx(const GGUFFile & f, const NemoChonkConfig & c, int n_ubatch, int n_ctx, bool ctx_given, const std::string & model_path,
                 const FitNemoOpts & o = {});

// The context to run with. ctx_given: the user passed --ctx (then too big is an error; the default is lowered to
// what fits, with a note). Throws std::runtime_error with a readable message when nothing fits.
int fit_ctx(const FitPlan & p, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path);

// G9_VRAM_LIMIT_GB=16: allocate the rest of the card first, so a bigger card behaves like a 16 GB one (testing).
void vram_limit_from_env();

// "VRAM: 14.1 of 16.0 GB in use" after loading
void print_vram_use(const char * tool);
void print_vram_use(const char * tool, const std::vector<int> & devs);   // a line for each of these cards

} // namespace g9
